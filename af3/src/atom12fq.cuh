// atom12fq.cuh - sm_120/sm_121 (>=114 SMs) exact-16-bit W8 (M=64, 2 CTAs/SM) fused Atom Diffusion kernels.
// Included inside af3/src/atom.cuh immediately after atom80.cuh.
// -DLF_ATOM12_FQ=0 : disabled (pure-SASS bit-exact opt-out).
#pragma once
#include "kshard.h"

#ifndef LF_ATOM12_FQ
#define LF_ATOM12_FQ 1
#endif
#ifndef LF_ATOM12_FQ_ADALN2R
#define LF_ATOM12_FQ_ADALN2R 1
#endif
#ifndef LF_ATOM12_FQ_START2R
#define LF_ATOM12_FQ_START2R 1
#endif

#if LF_ATOM12_FQ

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LF_ATOM12_FQ_ARCH 1
#else
#define LF_ATOM12_FQ_ARCH 0
#endif

namespace atom12fq {

using atom80::adaEps;
using atom80::f4u2;
using atom80::freshBid;
using atom80::freshTid;
using atom80::ld4h;
using atom80::packQkvW;
using atom80::QKV80_SMEM;
using atom80::u2f4;
using atom80::xSw128;

struct StartQkvW8Args {
  float* act;
  const float *qScale, *qShift, *kScale, *kShift;
  const half* wQkv;
  half *qg, *kv;
  const float *stQ, *stX;
  const int* stIdx;
  const float *stGm, *stQm, *stWp;
  size_t stN;
  int A, q1, stDense;
};

// 8-warp (M=64, 256 threads) fused Start (encoderStart or broadcastSkip) + AdaLN + 4-matrix QKV GEMM
// for sm_120/sm_121 (43,008 B SMEM -> 2 CTAs/SM = 16 warps/SM, 0 B spills, exact-16-bit).
template <bool RAW, bool CHAINED, int START_SRC>
__global__ void __launch_bounds__(256, fitBlocks(3, QKV80_SMEM))
atomStartQkv12K(const StartQkvW8Args p)
#if LF_OWN_AF3(2, 12)
{
#if defined(__CUDA_ARCH__) && LF_ATOM12_FQ_ARCH
  extern __shared__ __align__(16) uint8_t smem[];
  half* sXq = reinterpret_cast<half*>(smem);
  half* sXk = sXq + 64 * 128;
  half* sOutAll = reinterpret_cast<half*>(smem + 32768);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int row0 = (int)blockIdx.x * 64;
  const int c4 = lane << 2;

  float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
  if constexpr (START_SRC == 1) {
    wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp + c4));
    wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128 + c4));
    wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256 + c4));
  }
  PDL_WAIT();
  PDL_TRIGGER();

#if LF_ATOM12_FQ_START2R
  {
    const int rStart = row0 + warp * 8;
    int samp0 = 0, qr0 = 0;
    if (rStart < p.A) {
      const unsigned ru = (unsigned)rStart, q1u = (unsigned)p.q1;
      samp0 = (rStart < p.q1) ? 0 : (int)(ru / q1u);
      qr0 = (rStart < p.q1) ? rStart : (int)(ru - (unsigned)samp0 * q1u);
    }
    auto doLn = [&](bool ok, int row, float4 v, float4 qs, float4 qh, float4 ks, float4 kh, uint2& hq, uint2& hk) {
      hq = make_uint2(0u, 0u); hk = make_uint2(0u, 0u);
      if (!ok) return;
      *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
      float n0, n1, n2, n3;
      if constexpr (!RAW && !CHAINED) {
        // Matches encoderStart2DK / broadcastSkip2DK one-pass LayerNorm bit-for-bit.
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + 1e-5f), mi = -mean * inv;
        n0 = fmaf(v.x, inv, mi); n1 = fmaf(v.y, inv, mi); n2 = fmaf(v.z, inv, mi); n3 = fmaf(v.w, inv, mi);
      } else {
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
        n0 = d0 * inv; n1 = d1 * inv; n2 = d2 * inv; n3 = d3 * inv;
      }
      const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
      hq = f4u2(q0v, q1v, q2v, q3v);
      if constexpr (CHAINED) {
        float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
        const float m2 = s2 * (1.f / 128.f);
        const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
        float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        const float inv2 = rsqrtf(v2 * (1.f / 128.f) + adaEps<RAW>());
        hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
      } else {
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
    };
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int srow0 = warp * 8 + bi * 2, srow1 = srow0 + 1;
      const int rowA = row0 + srow0, rowB = row0 + srow1;
      const int sampA = samp0, qrA = qr0;
      if (++qr0 >= p.q1) { qr0 = 0; ++samp0; }
      const int sampB = samp0, qrB = qr0;
      if (++qr0 >= p.q1) { qr0 = 0; ++samp0; }
      const bool okA = rowA < p.A, okB = rowB < p.A;

      float gmA = 0.f, qmA = 0.f, gmB = 0.f, qmB = 0.f;
      if (okA) { gmA = __ldg(p.stGm + qrA); qmA = __ldg(p.stQm + qrA); }
      if (okB) { gmB = __ldg(p.stGm + qrB); qmB = __ldg(p.stQm + qrB); }

      const bool nzA = okA && (gmA != 0.f), nzB = okB && (gmB != 0.f);
      int idxA = 0, idxB = 0;
      if (nzA) idxA = __ldg(p.stIdx + qrA);
      if (nzB) idxB = __ldg(p.stIdx + qrB);

      float4 qA{}, qB{};
      if (okA) qA = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)(START_SRC == 1 ? qrA : rowA) * 128 + c4));
      if (okB) qB = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)(START_SRC == 1 ? qrB : rowB) * 128 + c4));

      float4 vA{}, vB{};
      if constexpr (START_SRC == 1) {
        float p0A = 0.f, p1A = 0.f, p2A = 0.f, p0B = 0.f, p1B = 0.f, p2B = 0.f;
        if (nzA) {
          const float* pp = p.stX + ((size_t)idxA + (size_t)sampA * p.stN) * 3;
          p0A = __ldg(pp); p1A = __ldg(pp + 1); p2A = __ldg(pp + 2);
        }
        if (nzB) {
          const float* pp = p.stX + ((size_t)idxB + (size_t)sampB * p.stN) * 3;
          p0B = __ldg(pp); p1B = __ldg(pp + 1); p2B = __ldg(pp + 2);
        }
        if (okA) {
          float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
          if (nzA) {
            u.x = fmaf(p0A, wp0.x, fmaf(p1A, wp1.x, p2A * wp2.x));
            u.y = fmaf(p0A, wp0.y, fmaf(p1A, wp1.y, p2A * wp2.y));
            u.z = fmaf(p0A, wp0.z, fmaf(p1A, wp1.z, p2A * wp2.z));
            u.w = fmaf(p0A, wp0.w, fmaf(p1A, wp1.w, p2A * wp2.w));
          }
          vA = make_float4(fmaf(u.x, qmA, qA.x), fmaf(u.y, qmA, qA.y), fmaf(u.z, qmA, qA.z), fmaf(u.w, qmA, qA.w));
        }
        if (okB) {
          float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
          if (nzB) {
            u.x = fmaf(p0B, wp0.x, fmaf(p1B, wp1.x, p2B * wp2.x));
            u.y = fmaf(p0B, wp0.y, fmaf(p1B, wp1.y, p2B * wp2.y));
            u.z = fmaf(p0B, wp0.z, fmaf(p1B, wp1.z, p2B * wp2.z));
            u.w = fmaf(p0B, wp0.w, fmaf(p1B, wp1.w, p2B * wp2.w));
          }
          vB = make_float4(fmaf(u.x, qmB, qB.x), fmaf(u.y, qmB, qB.y), fmaf(u.z, qmB, qB.z), fmaf(u.w, qmB, qB.w));
        }
      } else {
        float4 uA = make_float4(0.f, 0.f, 0.f, 0.f), uB = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nzA) {
          const int tokA = (p.stDense == 24) ? (int)((unsigned)idxA / 24u) : (int)((unsigned)idxA / (unsigned)p.stDense);
          uA = __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)tokA + (size_t)sampA * p.stN) * 128 + c4));
        }
        if (nzB) {
          const int tokB = (p.stDense == 24) ? (int)((unsigned)idxB / 24u) : (int)((unsigned)idxB / (unsigned)p.stDense);
          uB = __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)tokB + (size_t)sampB * p.stN) * 128 + c4));
        }
        if (okA) vA = make_float4((uA.x + qA.x) * qmA, (uA.y + qA.y) * qmA, (uA.z + qA.z) * qmA, (uA.w + qA.w) * qmA);
        if (okB) vB = make_float4((uB.x + qB.x) * qmB, (uB.y + qB.y) * qmB, (uB.z + qB.z) * qmB, (uB.w + qB.w) * qmB);
      }

      float4 qsA{}, qhA{}, ksA{}, khA{};
      if (okA) {
        qsA = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)qrA * 128 + c4));
        qhA = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)qrA * 128 + c4));
        ksA = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)qrA * 128 + c4));
        khA = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)qrA * 128 + c4));
      }
      uint2 hqA, hkA, hqB, hkB;
      doLn(okA, rowA, vA, qsA, qhA, ksA, khA, hqA, hkA);
      float4 qsB{}, qhB{}, ksB{}, khB{};
      if (okB) {
        qsB = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)qrB * 128 + c4));
        qhB = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)qrB * 128 + c4));
        ksB = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)qrB * 128 + c4));
        khB = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)qrB * 128 + c4));
      }
      doLn(okB, rowB, vB, qsB, qhB, ksB, khB, hqB, hkB);
      *reinterpret_cast<uint2*>(sXq + xSw128(srow0, c4)) = hqA;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow0, c4)) = hkA;
      *reinterpret_cast<uint2*>(sXq + xSw128(srow1, c4)) = hqB;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow1, c4)) = hkB;
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int srow = warp * 8 + i;
    const int row = row0 + srow;
    uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
    if (row < p.A) {
      const unsigned ru = (unsigned)row, q1u = (unsigned)p.q1;
      const int samp = (row < p.q1) ? 0 : (int)(ru / q1u);
      const int qr = (row < p.q1) ? row : (int)(ru - (unsigned)samp * q1u);
      float4 v;
      if constexpr (START_SRC == 1) {
        const float gm = __ldg(p.stGm + qr);
        const float qm = __ldg(p.stQm + qr);
        const float4 qs0 = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)qr * 128 + c4));
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm != 0.f) {
          const int ai = __ldg(p.stIdx + qr);
          const float* pp = p.stX + ((size_t)ai + (size_t)samp * p.stN) * 3;
          const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
          u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
          u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
          u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
          u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
        }
        v = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
      } else {
        const float gm = __ldg(p.stGm + qr);
        const float qm = __ldg(p.stQm + qr);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm != 0.f) {
          const int raw = __ldg(p.stIdx + qr);
          const int tok = (p.stDense == 24) ? (int)((unsigned)raw / 24u) : (int)((unsigned)raw / (unsigned)p.stDense);
          u = __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)tok + (size_t)samp * p.stN) * 128 + c4));
        }
        const float4 sk = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)row * 128 + c4));
        v = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
      }
      *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
      float n0, n1, n2, n3;
      if constexpr (!RAW && !CHAINED) {
        // Matches encoderStart2DK / broadcastSkip2DK one-pass LayerNorm bit-for-bit.
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + 1e-5f), mi = -mean * inv;
        n0 = fmaf(v.x, inv, mi); n1 = fmaf(v.y, inv, mi); n2 = fmaf(v.z, inv, mi); n3 = fmaf(v.w, inv, mi);
      } else {
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
        n0 = d0 * inv; n1 = d1 * inv; n2 = d2 * inv; n3 = d3 * inv;
      }
      const float4 qs = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)qr * 128 + c4));
      const float4 qh = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)qr * 128 + c4));
      const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
      hq = f4u2(q0v, q1v, q2v, q3v);
      const float4 ks = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)qr * 128 + c4));
      const float4 kh = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)qr * 128 + c4));
      if constexpr (CHAINED) {
        float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
        const float m2 = s2 * (1.f / 128.f);
        const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
        float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        const float inv2 = rsqrtf(v2 * (1.f / 128.f) + adaEps<RAW>());
        hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
      } else {
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
    }
    *reinterpret_cast<uint2*>(sXq + xSw128(srow, c4)) = hq;
    *reinterpret_cast<uint2*>(sXk + xSw128(srow, c4)) = hk;
  }
#endif
  __syncthreads();

  const int side = warp >> 2, mw = warp & 3;
  const half* myX = side ? sXk : sXq;
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], myX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
  auto issue = [&](int ch, int st) {
    const half* srcBase = p.wQkv + (size_t)ch * 8192;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 256 + tid;
      const int sd = idx >> 9, rem = idx & 511;
      cpAsync16(sW(st, sd) + stageSw<32>(rem >> 2, (rem & 3) * 8), srcBase + (size_t)idx * 8, true);
    }
    cpCommit();
  };
  issue(0, 0);
  issue(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  half* myOut = sOutAll + warp * 16 * 40;
  half* dstBase = side ? p.kv : p.qg;
  const int rl0 = lane >> 2, col8 = (lane & 3) * 8;
#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    const int st = ch & 1;
    if (ch < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const half* wSide = sW(st, side);
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t kb[4];
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, cl8));
      mma16816(acc[0], xa[ks], kb[0], kb[1]);
      mma16816(acc[1], xa[ks], kb[2], kb[3]);
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
      mma16816(acc[2], xa[ks], kb[0], kb[1]);
      mma16816(acc[3], xa[ks], kb[2], kb[3]);
    }
    if (ch + 2 < 8) { __syncthreads(); issue(ch + 2, st); }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c2 = nt * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const int outOff = ch * 32 + col8;
    const int rA = row0 + mw * 16 + rl0, rB = rA + 8;
    if (rA < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)rA * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
    if (rB < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)rB * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
    __syncwarp();
  }
#else
  (void)p;
#endif
}
#else
;
#endif

struct FfnQkvW8Args {
  float* act;
  const half* y;
  const float *gate, *scale, *shift;
  const half *wTr2, *w1t, *w2;
  const float *tg, *postMask;
  const float *nextQScale, *nextQShift, *nextKScale, *nextKShift;
  const half* nextWQkv;
  half *qg, *kv;
  int A, q1, I;
};

static constexpr int FFN_QKV_W8_SMEM = 49152;

// 8-warp (M=64, 256 threads) fused Transition2 + AdaLN + SwiGLU FFN + Residual + Next-Block AdaLN + QKV GEMM
// for sm_120/sm_121 (49,152 B SMEM -> 2 CTAs/SM = 16 warps/SM, 0 B spills, exact-16-bit).
template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool CHAINED>
__global__ void __launch_bounds__(256, fitBlocks(2, FFN_QKV_W8_SMEM))
atomFfnQkv12K(const FfnQkvW8Args p)
#if LF_OWN_AF3(2, 12)
{
#if defined(__CUDA_ARCH__) && LF_ATOM12_FQ_ARCH
  static_assert(!(NO_RES && HAS_TR2), "NO_RES W8 fused path requires !HAS_TR2");
  constexpr int NC = UP ? 16 : 32;
  constexpr int STG_B = UP ? 16384 : 24576;
  extern __shared__ __align__(16) uint8_t smem[];

  PDL_WAIT();
  PDL_TRIGGER();

  // Phase 1 (optional): Transition2 = y [64, 128] @ wTr2 [128, 128] -> sAtt [64, 128] at smem + 16384
  if constexpr (HAS_TR2) {
    const int tid = freshTid(), row0 = freshBid() * 64;
    const int warp = tid >> 5, lane = tid & 31, mw = warp >> 1, nw = warp & 1;
    half* sX = reinterpret_cast<half*>(smem);
    half* sAtt = sX + 64 * 128;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int piece = it * 256 + tid;
      const int r = piece >> 4, c = (piece & 15) * 8, row = row0 + r;
      cpAsync16(sX + xSw128(r, c), p.y + (size_t)(row < p.A ? row : 0) * 128 + c, row < p.A);
    }
    cpCommit(); cpWait<0>(); __syncthreads();
    uint32_t ga[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(ga[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    __syncthreads();
    half* sW0 = reinterpret_cast<half*>(smem);
    half* sW1 = sW0 + 64 * 128;
    auto loadTr2 = [&](half* dst, int kBase) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        cpAsync16(dst + w2Sw<128>(idx >> 4, (idx & 15) * 8), p.wTr2 + (size_t)(kBase + (idx >> 4)) * 128 + (idx & 15) * 8, true);
      }
      cpCommit();
    };
    loadTr2(sW0, 0); loadTr2(sW1, 64);
    float att[8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8, nCol = nw * 64;
    cpWait<1>(); __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW0 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = step >> 2, e2 = step & 3;
        if (step + 1 < 16) ldsm4t(wb[cur ^ 1], sW0 + w2Sw<128>(((step + 1) >> 2) * 16 + kl, nCol + ((step + 1) & 3) * 16 + cl8));
        mma16816(att[2 * e2], ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    cpWait<0>(); __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW1 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = 4 + (step >> 2), e2 = step & 3;
        if (step + 1 < 16) ldsm4t(wb[cur ^ 1], sW1 + w2Sw<128>(((step + 1) >> 2) * 16 + kl, nCol + ((step + 1) & 3) * 16 + cl8));
        mma16816(att[2 * e2], ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    __syncthreads();
    const int g = lane >> 2, tig = lane & 3, rA = mw * 16 + g, rB = rA + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rA, c2)) = pack2(att[et][0], att[et][1]);
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rB, c2)) = pack2(att[et][2], att[et][3]);
    }
    __syncthreads();
  }

  // Phase 2: AdaLN (and residual add when !NO_RES) -> sX [64, 128]
  {
    const int tid = freshTid(), row0 = freshBid() * 64;
    const int warp = tid >> 5, lane = tid & 31, c4 = lane << 2;
    half* sX = reinterpret_cast<half*>(smem);
    half* sAtt = sX + 64 * 128;
#if LF_ATOM12_FQ_ADALN2R
    const int rStart = row0 + warp * 8;
    int pr0 = (rStart < p.q1) ? rStart : (int)((unsigned)rStart % (unsigned)p.q1);
    auto doRow = [&](bool ok, int srow, int row, float4 v, uint2 ayG, float4 gv, float4 sc, float4 sh) -> uint2 {
      if (!ok) return make_uint2(0u, 0u);
      if constexpr (!NO_RES) {
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4)) : ayG;
        const float4 dv = u2f4(ay);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
      }
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      return f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
    };
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int srow0 = warp * 8 + bi * 2, srow1 = srow0 + 1;
      const int rowA = row0 + srow0, rowB = row0 + srow1;
      const int prA = pr0; if (++pr0 >= p.q1) pr0 = 0;
      const int prB = pr0; if (++pr0 >= p.q1) pr0 = 0;
      const bool okA = rowA < p.A, okB = rowB < p.A;
      float4 vA{}, vB{}, gvA{}, gvB{}, scA{}, scB{}, shA{}, shB{};
      uint2 ayA{}, ayB{};
      if (okA) {
        vA = *reinterpret_cast<const float4*>(p.act + (size_t)rowA * 128 + c4);
        if constexpr (!NO_RES) {
          if constexpr (!HAS_TR2) ayA = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowA * 128 + c4));
          gvA = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)prA * 128 + c4));
        }
        scA = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)prA * 128 + c4));
        shA = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)prA * 128 + c4));
      }
      if (okB) {
        vB = *reinterpret_cast<const float4*>(p.act + (size_t)rowB * 128 + c4);
        if constexpr (!NO_RES) {
          if constexpr (!HAS_TR2) ayB = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowB * 128 + c4));
          gvB = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)prB * 128 + c4));
        }
        scB = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)prB * 128 + c4));
        shB = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)prB * 128 + c4));
      }
      *reinterpret_cast<uint2*>(sX + xSw128(srow0, c4)) = doRow(okA, srow0, rowA, vA, ayA, gvA, scA, shA);
      *reinterpret_cast<uint2*>(sX + xSw128(srow1, c4)) = doRow(okB, srow1, rowB, vB, ayB, gvB, scB, shB);
    }
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int srow = warp * 8 + i, row = row0 + srow;
      uint2 htn = make_uint2(0u, 0u);
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (int)((unsigned)row % (unsigned)p.q1);
        float4 v = *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c4);
        if constexpr (!NO_RES) {
          const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4))
                                   : __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128 + c4));
          const float4 dv = u2f4(ay);
          const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128 + c4));
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
        }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
        const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128 + c4));
        const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128 + c4));
        htn = f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
      }
      *reinterpret_cast<uint2*>(sX + xSw128(srow, c4)) = htn;
    }
#endif
    __syncthreads();
  }

  // Phase 3: Double-buffered FFN (UP=true: NC=16, 32 KB; UP=false: NC=32, 48 KB)
  float acc[8][4] = {};
  {
    const int tid = freshTid(), warp = tid >> 5, lane = tid & 31, mw = warp >> 1, nw = warp & 1;
    half* sX = reinterpret_cast<half*>(smem);
    uint32_t xa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(xa[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    __syncthreads();

    auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(smem + st * STG_B); };
    auto W1b = [&](int st) -> half* { return W1a(st) + 128 * NC; };
    auto W1u = [&](int st) -> half* { return W1b(st) + 128 * NC; };
    auto W2s = [&](int st) -> half* { return W1b(st) + (UP ? 2 : 1) * 128 * NC; };
    const int chunks = p.I / NC;
    auto issue = [&](int j, int st) {
      half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
      const size_t base1 = (size_t)j * 128 * NC, base2 = (size_t)j * NC * 128;
      if constexpr (UP) {
        const int sw1 = stageSw<16>(tid >> 1, (tid & 1) * 8);
        const size_t so = (size_t)tid * 8;
        cpAsync16(a + sw1, p.w1t + base1 + so, true);
        cpAsync16(b + sw1, p.w1t + (size_t)128 * p.I + base1 + so, true);
        cpAsync16(u + sw1, p.w1t + (size_t)2 * 128 * p.I + base1 + so, true);
        cpAsync16(w2p + w2Sw<128>(tid >> 4, (tid & 15) * 8), p.w2 + base2 + so, true);
      } else {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int idx = q * 256 + tid;
          const size_t so = (size_t)idx * 8;
          const int sw1 = stageSw<32>(idx >> 2, (idx & 3) * 8);
          cpAsync16(a + sw1, p.w1t + base1 + so, true);
          cpAsync16(b + sw1, p.w1t + (size_t)128 * p.I + base1 + so, true);
          cpAsync16(w2p + w2Sw<128>(idx >> 4, (idx & 15) * 8), p.w2 + base2 + so, true);
        }
      }
      cpCommit();
    };
    issue(0, 0);
    if (chunks > 1) issue(1, 1);
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8, nCol = nw * 64;
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
      const int st = j & 1;
      if (j + 1 < chunks) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
      if constexpr (UP) {
        float ha[4] = {}, hb[4] = {}, hu[4] = {};
        uint32_t fa[2][4], fb[2][4], fu[2][4];
        ldsm4t(fa[0], a + stageSw<16>(kl, cl8));
        ldsm4t(fb[0], b + stageSw<16>(kl, cl8));
        ldsm4t(fu[0], u + stageSw<16>(kl, cl8));
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int cur = ks & 1;
          if (ks + 1 < 8) {
            ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl8));
            ldsm4t(fb[cur ^ 1], b + stageSw<16>((ks + 1) * 16 + kl, cl8));
            ldsm4t(fu[cur ^ 1], u + stageSw<16>((ks + 1) * 16 + kl, cl8));
          }
          const uint32_t fa0 = nw ? fa[cur][2] : fa[cur][0], fa1 = nw ? fa[cur][3] : fa[cur][1];
          const uint32_t fb0 = nw ? fb[cur][2] : fb[cur][0], fb1 = nw ? fb[cur][3] : fb[cur][1];
          const uint32_t fu0 = nw ? fu[cur][2] : fu[cur][0], fu1 = nw ? fu[cur][3] : fu[cur][1];
          mma16816(ha, xa[ks], fa0, fa1); mma16816(hb, xa[ks], fb0, fb1); mma16816(hu, xa[ks], fu0, fu1);
        }
        auto gt = [&](int e) { const float v = ha[e]; return v * sigmH(v) * hb[e] * hu[e]; };
        const uint32_t p0 = pack2(gt(0), gt(1)), p1 = pack2(gt(2), gt(3));
        __syncthreads();
        uint32_t* exch = reinterpret_cast<uint32_t*>(a);
        exch[((mw * 2 + nw) * 2 + 0) * 32 + lane] = p0;
        exch[((mw * 2 + nw) * 2 + 1) * 32 + lane] = p1;
        __syncthreads();
        uint32_t pa[4];
        pa[0] = (nw == 0) ? p0 : exch[((mw * 2 + 0) * 2 + 0) * 32 + lane];
        pa[1] = (nw == 0) ? p1 : exch[((mw * 2 + 0) * 2 + 1) * 32 + lane];
        pa[2] = (nw == 1) ? p0 : exch[((mw * 2 + 1) * 2 + 0) * 32 + lane];
        pa[3] = (nw == 1) ? p1 : exch[((mw * 2 + 1) * 2 + 1) * 32 + lane];
        uint32_t vb[2][4];
        ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
          const int cur = e2 & 1;
          if (e2 + 1 < 4) ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(kl, nCol + (e2 + 1) * 16 + cl8));
          mma16816(acc[2 * e2], pa, vb[cur][0], vb[cur][1]);
          mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
        }
      } else {
        float ha[2][4] = {}, hb[2][4] = {};
        uint32_t fa[2][4], fb[2][4];
        const int upCol = nw * 16;
        ldsm4t(fa[0], a + stageSw<32>(kl, upCol + cl8));
        ldsm4t(fb[0], b + stageSw<32>(kl, upCol + cl8));
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int cur = ks & 1;
          if (ks + 1 < 8) {
            ldsm4t(fa[cur ^ 1], a + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
            ldsm4t(fb[cur ^ 1], b + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
          }
          mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
          mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]);
        }
        auto gt = [&](int nt, int e) { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
        const uint32_t pm[4] = { pack2(gt(0, 0), gt(0, 1)), pack2(gt(0, 2), gt(0, 3)),
                                 pack2(gt(1, 0), gt(1, 1)), pack2(gt(1, 2), gt(1, 3)) };
        __syncthreads();
        uint32_t* exch = reinterpret_cast<uint32_t*>(a);
#pragma unroll
        for (int r = 0; r < 4; ++r) exch[((mw * 2 + nw) * 4 + r) * 32 + lane] = pm[r];
        __syncthreads();
        uint32_t pa0[4], pa1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pa0[r] = (nw == 0) ? pm[r] : exch[((mw * 2 + 0) * 4 + r) * 32 + lane];
          pa1[r] = (nw == 1) ? pm[r] : exch[((mw * 2 + 1) * 4 + r) * 32 + lane];
        }
        uint32_t vb[2][4];
        ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
        for (int step = 0; step < 8; ++step) {
          const int cur = step & 1, t = step >> 2, e2 = step & 3;
          if (step + 1 < 8) ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(((step + 1) >> 2) * 16 + kl, nCol + ((step + 1) & 3) * 16 + cl8));
          const uint32_t* pa = (t == 0) ? pa0 : pa1;
          mma16816(acc[2 * e2], pa, vb[cur][0], vb[cur][1]);
          mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
        }
      }
      if (j + 2 < chunks) { __syncthreads(); issue(j + 2, st); }
    }
  }

  // Phase 4 + 5: Residual update + Next-Block AdaLN + 4-matrix QKV GEMM
  __syncthreads();
  const int tid = freshTid(), row0 = freshBid() * 64;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int mw = warp >> 1, nw = warp & 1, nCol = nw * 64, c4 = lane << 2;
  half* sFfnH = reinterpret_cast<half*>(smem);
  half* sXk = sFfnH + 64 * 128;
  {
    const int rA = mw * 16 + g, rB = rA + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sFfnH + xSw128(rA, c2)) = pack2(acc[et][0], acc[et][1]);
      *reinterpret_cast<uint32_t*>(sFfnH + xSw128(rB, c2)) = pack2(acc[et][2], acc[et][3]);
    }
  }
  __syncthreads();
#if LF_ATOM12_FQ_ADALN2R
  {
    const int rStart = row0 + warp * 8;
    int pr0 = (rStart < p.q1) ? rStart : (int)((unsigned)rStart % (unsigned)p.q1);
    auto doRow2 = [&](bool ok, int srow, int row, float4 xv, float4 ya, float4 ga, float4 tgv, float pm,
                      float4 qs, float4 qh, float4 ks, float4 kh, uint2& hq, uint2& hk) {
      hq = make_uint2(0u, 0u); hk = make_uint2(0u, 0u);
      if (!ok) return;
      if constexpr (NO_RES) {
        xv.x += ya.x * ga.x; xv.y += ya.y * ga.y; xv.z += ya.z * ga.z; xv.w += ya.w * ga.w;
      }
      const float4 a4 = u2f4(*reinterpret_cast<const uint2*>(sFfnH + xSw128(srow, c4)));
      xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
      if (p.postMask) {
        xv.x *= pm; xv.y *= pm; xv.z *= pm; xv.w *= pm;
      }
      *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = xv;
      float sum = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
      const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
      hq = f4u2(q0v, q1v, q2v, q3v);
      if constexpr (CHAINED) {
        float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
        const float m2 = s2 * (1.f / 128.f);
        const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
        float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        const float inv2 = rsqrtf(v2 * (1.f / 128.f) + adaEps<RAW>());
        hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
      } else {
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
    };
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int srow0 = warp * 8 + bi * 2, srow1 = srow0 + 1;
      const int rowA = row0 + srow0, rowB = row0 + srow1;
      const int prA = pr0; if (++pr0 >= p.q1) pr0 = 0;
      const int prB = pr0; if (++pr0 >= p.q1) pr0 = 0;
      const bool okA = rowA < p.A, okB = rowB < p.A;
      float4 xvA{}, xvB{}, yaA{}, yaB{}, gaA{}, gaB{}, tgA{}, tgB{}, qsA{}, qhA{}, ksA{}, khA{};
      float pmA = 1.f, pmB = 1.f;
      if (okA) {
        xvA = *reinterpret_cast<const float4*>(p.act + (size_t)rowA * 128 + c4);
        if constexpr (NO_RES) {
          yaA = ld4h(p.y + (size_t)rowA * 128 + c4);
          gaA = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)prA * 128 + c4));
        }
        tgA = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)prA * 128 + c4));
        if (p.postMask) pmA = __ldg(p.postMask + prA);
        qsA = __ldg(reinterpret_cast<const float4*>(p.nextQScale + (size_t)prA * 128 + c4));
        qhA = __ldg(reinterpret_cast<const float4*>(p.nextQShift + (size_t)prA * 128 + c4));
        ksA = __ldg(reinterpret_cast<const float4*>(p.nextKScale + (size_t)prA * 128 + c4));
        khA = __ldg(reinterpret_cast<const float4*>(p.nextKShift + (size_t)prA * 128 + c4));
      }
      if (okB) {
        xvB = *reinterpret_cast<const float4*>(p.act + (size_t)rowB * 128 + c4);
        if constexpr (NO_RES) {
          yaB = ld4h(p.y + (size_t)rowB * 128 + c4);
          gaB = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)prB * 128 + c4));
        }
        tgB = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)prB * 128 + c4));
        if (p.postMask) pmB = __ldg(p.postMask + prB);
      }
      uint2 hqA, hkA, hqB, hkB;
      doRow2(okA, srow0, rowA, xvA, yaA, gaA, tgA, pmA, qsA, qhA, ksA, khA, hqA, hkA);
      float4 qsB{}, qhB{}, ksB{}, khB{};
      if (okB) {
        qsB = __ldg(reinterpret_cast<const float4*>(p.nextQScale + (size_t)prB * 128 + c4));
        qhB = __ldg(reinterpret_cast<const float4*>(p.nextQShift + (size_t)prB * 128 + c4));
        ksB = __ldg(reinterpret_cast<const float4*>(p.nextKScale + (size_t)prB * 128 + c4));
        khB = __ldg(reinterpret_cast<const float4*>(p.nextKShift + (size_t)prB * 128 + c4));
      }
      doRow2(okB, srow1, rowB, xvB, yaB, gaB, tgB, pmB, qsB, qhB, ksB, khB, hqB, hkB);
      *reinterpret_cast<uint2*>(sFfnH + xSw128(srow0, c4)) = hqA;
      *reinterpret_cast<uint2*>(sXk   + xSw128(srow0, c4)) = hkA;
      *reinterpret_cast<uint2*>(sFfnH + xSw128(srow1, c4)) = hqB;
      *reinterpret_cast<uint2*>(sXk   + xSw128(srow1, c4)) = hkB;
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int srow = warp * 8 + i, row = row0 + srow;
    uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
    if (row < p.A) {
      const int pr = (row < p.q1) ? row : (int)((unsigned)row % (unsigned)p.q1);
      float4 xv = *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c4);
      if constexpr (NO_RES) {
        const float4 ya = ld4h(p.y + (size_t)row * 128 + c4);
        const float4 ga = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128 + c4));
        xv.x += ya.x * ga.x; xv.y += ya.y * ga.y; xv.z += ya.z * ga.z; xv.w += ya.w * ga.w;
      }
      const float4 a4 = u2f4(*reinterpret_cast<const uint2*>(sFfnH + xSw128(srow, c4)));
      const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128 + c4));
      xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
      if (p.postMask) {
        const float m = __ldg(p.postMask + pr);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = xv;
      float sum = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
      const float4 qs = __ldg(reinterpret_cast<const float4*>(p.nextQScale + (size_t)pr * 128 + c4));
      const float4 qh = __ldg(reinterpret_cast<const float4*>(p.nextQShift + (size_t)pr * 128 + c4));
      const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
      hq = f4u2(q0v, q1v, q2v, q3v);
      const float4 ks = __ldg(reinterpret_cast<const float4*>(p.nextKScale + (size_t)pr * 128 + c4));
      const float4 kh = __ldg(reinterpret_cast<const float4*>(p.nextKShift + (size_t)pr * 128 + c4));
      if constexpr (CHAINED) {
        float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
        const float m2 = s2 * (1.f / 128.f);
        const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
        float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        const float inv2 = rsqrtf(v2 * (1.f / 128.f) + adaEps<RAW>());
        hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
      } else {
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
    }
    *reinterpret_cast<uint2*>(sFfnH + xSw128(srow, c4)) = hq;
    *reinterpret_cast<uint2*>(sXk   + xSw128(srow, c4)) = hk;
  }
#endif
  __syncthreads();
  const int side = warp >> 2, mwq = warp & 3;
  const half* myX = side ? sXk : sFfnH;
  uint32_t xq[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) ldsm4(xq[ks], myX + xSw128(mwq * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  __syncthreads();
  auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
  half* myOut = reinterpret_cast<half*>(smem + 32768) + warp * 16 * 40;
  auto issueQ = [&](int ch, int st) {
    const half* srcBase = p.nextWQkv + (size_t)ch * 8192;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 256 + tid, sd = idx >> 9, rem = idx & 511;
      cpAsync16(sW(st, sd) + stageSw<32>(rem >> 2, (rem & 3) * 8), srcBase + (size_t)idx * 8, true);
    }
    cpCommit();
  };
  issueQ(0, 0); issueQ(1, 1);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  half* dstBase = side ? p.kv : p.qg;
  const int rl0 = lane >> 2, col8 = (lane & 3) * 8;
#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    const int st = ch & 1;
    if (ch < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const half* wSide = sW(st, side);
    float oq[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t kb[4];
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, cl8));
      mma16816(oq[0], xq[ks], kb[0], kb[1]); mma16816(oq[1], xq[ks], kb[2], kb[3]);
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
      mma16816(oq[2], xq[ks], kb[0], kb[1]); mma16816(oq[3], xq[ks], kb[2], kb[3]);
    }
    if (ch + 2 < 8) { __syncthreads(); issueQ(ch + 2, st); }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c2 = nt * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(oq[nt][0], oq[nt][1]);
      *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(oq[nt][2], oq[nt][3]);
    }
    __syncwarp();
    const int outOff = ch * 32 + col8;
    const int rA = row0 + mwq * 16 + rl0, rB = rA + 8;
    if (rA < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)rA * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
    if (rB < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)rB * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
    __syncwarp();
  }
#else
  (void)p;
#endif
}
#else
;
#endif

inline bool sm12Ready() {
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, atomStartQkv12K<false, false, 1>) != cudaSuccess) {
      (void)cudaGetLastError();
      ready = 0;
    } else {
      ready = (a.ptxVersion == 120 || a.ptxVersion == 121) ? 1 : 0;
    }
  }
  return ready == 1;
}

inline bool useFq12(size_t A, size_t q1) {
  return LF_ATOM80 && sm12Ready() && !hopperKernels() && bf16Kernels() &&
         tri90::smCount() >= 114 && q1 >= 16 && A >= 64 && fitsSmem((size_t)FFN_QKV_W8_SMEM);
}

inline bool blockOk(bool up, bool hasTr2, bool noRes, bool raw, bool chained, int I) {
  if (noRes) return !up && !hasTr2 && !chained && I >= 32 && (I % 32) == 0;
  if (up) return hasTr2 && !raw && !chained && I >= 16 && (I % 16) == 0;
  if (raw) return false;
  return hasTr2 && I >= 32 && (I % 32) == 0;
}

template <bool RAW, bool CHAINED, int START_SRC>
inline void launchStartQkvW8(const StartQkvW8Args& p, bool fresh) {
  static LF_TLS bool attr = false;
  if (!attr) {
    CaptureRelaxed scope;
    smemAttr((atomStartQkv12K<RAW, CHAINED, START_SRC>), QKV80_SMEM);
    attr = true;
  }
  const unsigned nb = (unsigned)((p.A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomStartQkv12K<RAW, CHAINED, START_SRC>, dim3(nb), dim3(256), (size_t)QKV80_SMEM, p);
  } else {
    atomStartQkv12K<RAW, CHAINED, START_SRC><<<nb, 256, QKV80_SMEM, STREAM>>>(p);
  }
}

inline void runStartQkv12(int src, float* act,
                          const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                          half* qg, half* kv,
                          const half* wq, const half* wg, const half* wk, const half* wv,
                          const float* stQ, const float* stX, const int* stIdx,
                          const float* stGm, const float* stQm, const float* stWp,
                          int A, int q1, size_t stN, int stDense, bool raw, bool chained) {
  bool fresh = false;
  const half* wQkv = packQkvW(wq, wg, wk, wv, fresh);
  StartQkvW8Args p{act, qScale, qShift, kScale, kShift, wQkv, qg, kv, stQ, stX, stIdx, stGm, stQm, stWp, stN, A, q1, stDense};
  if (src == 0) {
    if (chained)  launchStartQkvW8<false, true, 1>(p, fresh);
    else if (raw) launchStartQkvW8<true, false, 1>(p, fresh);
    else          launchStartQkvW8<false, false, 1>(p, fresh);
  } else {
    if (chained)  launchStartQkvW8<false, true, 2>(p, fresh);
    else if (raw) launchStartQkvW8<true, false, 2>(p, fresh);
    else          launchStartQkvW8<false, false, 2>(p, fresh);
  }
}

template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool CHAINED>
inline void launchFfnQkvW8(const FfnQkvW8Args& p, bool fresh) {
  static LF_TLS bool attr = false;
  if (!attr) {
    CaptureRelaxed scope;
    smemAttr((atomFfnQkv12K<UP, HAS_TR2, NO_RES, RAW, CHAINED>), FFN_QKV_W8_SMEM);
    attr = true;
  }
  const unsigned nb = (unsigned)((p.A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomFfnQkv12K<UP, HAS_TR2, NO_RES, RAW, CHAINED>, dim3(nb), dim3(256), (size_t)FFN_QKV_W8_SMEM, p);
  } else {
    atomFfnQkv12K<UP, HAS_TR2, NO_RES, RAW, CHAINED><<<nb, 256, FFN_QKV_W8_SMEM, STREAM>>>(p);
  }
}

LF_ONCE_H void runFfnQkv12(float* act, const half* y,
                        const float* gate, const float* scale, const float* shift,
                        const half* wTr2, const half* w1, const half* w2,
                        const float* tg, const float* postMask,
                        const float* nextQScale, const float* nextQShift,
                        const float* nextKScale, const float* nextKShift,
                        const half* nWq, const half* nWg, const half* nWk, const half* nWv,
                        half* qg, half* kv, int A, int q1, int I,
                        bool up, bool noRes, bool raw, bool nextChained)
#if LF_BODY_H
{
  static LF_TLS std::set<const half*> seenW1;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { seenW1.clear(); });
    hooked = true;
  }
  bool fresh = seenW1.insert(w1).second;
  const half* w1t = up ? upW1Tiles(w1, 128, I, 16) : transitionW1Tiles<false>(w1, 128, I, 32);
  if (fresh && pdlOn()) pdlMarkPack();
  bool qFresh = false;
  const half* wQkv = packQkvW(nWq, nWg, nWk, nWv, qFresh);
  fresh = fresh || qFresh;
  FfnQkvW8Args p{act, y, gate, scale, shift, wTr2, w1t, w2, tg, postMask,
                 nextQScale, nextQShift, nextKScale, nextKShift, wQkv, qg, kv, A, q1, I};
  if (noRes) {
    if (raw) launchFfnQkvW8<false, false, true, true, false>(p, fresh);
    else     launchFfnQkvW8<false, false, true, false, false>(p, fresh);
  } else if (up) {
    launchFfnQkvW8<true, true, false, false, false>(p, fresh);
  } else if (nextChained) {
    launchFfnQkvW8<false, true, false, false, true>(p, fresh);
  } else {
    launchFfnQkvW8<false, true, false, false, false>(p, fresh);
  }
}
#else
;
#endif

}  // namespace atom12fq
#endif  // LF_ATOM12_FQ
