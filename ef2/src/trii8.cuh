// The triangle's input kernel on an Ampere card's INT8 tensor cores: triIn256K's work at 256 channels (LN, the projection
// and its gate, the gating linear; a and b masked into their padded channel-major planes, t2 the gating linear's raw rows)
// with the LayerNormed rows s8 at a scale a row and the weight tiles s8 at a scale an output column, as transi8.cuh's.
// The rows s8 are 64 registers for a warp's two 16-row tiles where f16 took 128, and normed a round a tile (34 KB) where
// the f16 form staged all 128 (68 KB): FOUR blocks an SM where that held two.
// Every channel a launch; a, b or t2 may be null (the blocked triangle writes b whole, then a and t2 a rectangle - rm's
// i0, J, j0 and size, triIn256K's meaning; no transposed or strided rectangle).
#pragma once
#include "i8mma.cuh"

namespace tri8 {
constexpr int MT = 2, NC = 16, CH = NC / 2;
// WARPS: 4 (128 rows a block), or 2 for a pair too small to fill the card with those (64 rows a block)
template <int C, int WARPS = 4> struct Sz {
  static constexpr int R = 16 * WARPS * MT, NTH = 32 * WARPS, LDT = R + 8, XR = 16 * WARPS;
  static constexpr int LDX = C + 8, LDW = C + 16, TILES = 5 * C / NC;
  static constexpr size_t TILE = (size_t)NC * C + NC * 4;                 // global: [NC][C] s8, then [NC] f32 inverse scales
  static constexpr size_t TSM = (size_t)NC * LDW + NC * 4;                // in shared memory (rows padded)
  static constexpr size_t STAGE = 2 * TSM;
  static constexpr size_t XS = (size_t)XR * LDX * 2;
  static constexpr size_t TAIL = (size_t)2 * CH * LDT * 2 > (size_t)WARPS * 16 * 32 * 2 ? (size_t)2 * CH * LDT * 2 : (size_t)WARPS * 16 * 32 * 2;
  static constexpr size_t smem = XS > 2 * STAGE + TAIL ? XS : 2 * STAGE + TAIL;
};
template <int C = 256, int WARPS = 4> constexpr size_t smem() { return Sz<C, WARPS>::smem; }

// ONE: a launch that writes one plane (a or b null - the blocked triangle's): Wq is that plane's own tiles (packOne: a tile's
// 16 columns sixteen of ITS channels, column 2c channel 16 j + c and 2c + 1 channel 16 j + 8 + c), half the a/b steps
template <class PT, class TA, int C = 256, int WARPS = 4, bool ONE = false>
__global__ void __launch_bounds__(32 * WARPS, C <= 256 ? 4 : 2)      // (512 channels: the rows' fragments alone are 128 registers)
triInI8K(const float* __restrict__ pair, const float* __restrict__ mask, const float* __restrict__ lnScale,
         const float* __restrict__ lnOffset, const unsigned char* __restrict__ Wq, TA* __restrict__ a, TA* __restrict__ b,
         half* __restrict__ t2, int n, int np, size_t cs, RectMap rm) {
    constexpr int LDX = Sz<C>::LDX, LDW = Sz<C>::LDW, R = Sz<C, WARPS>::R, NTH = Sz<C, WARPS>::NTH, LDT = Sz<C, WARPS>::LDT, XR = Sz<C, WARPS>::XR;
  constexpr size_t TILE = Sz<C>::TILE, TSM = Sz<C>::TSM, STAGE = Sz<C>::STAGE;
  static_assert(CH * R / 8 == NTH, "a 16-byte piece of a and b a thread");
  static_assert(C % 32 == 0 && (NC * C / 16) % NTH == 0 && Sz<C>::TILE % 16 == 0 && Sz<C>::TSM % 16 == 0, "whole k32 steps; whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  TA* Ta = (TA*)(smem + 2 * STAGE);
  TA* Tb = Ta + CH * LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const unsigned row0 = blockIdx.x * R, pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np, Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned iq = q / Jr, i = rm.i0 + iq, j = rm.j0 + (q - iq * Jr);
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  constexpr int abSteps = ONE ? C / NC : C / CH;
  TA* const one = a ? a : b;
  const int steps = t2 ? abSteps + C / NC / 2 : abSteps;          // (no t2: the gating linear's steps are not run)
  // step j's two tiles: a/b's projection columns and their gate's, or two of the gating linear's
  auto issue = [&](int j, int st) {
    const int tp = j < abSteps ? j : 2 * abSteps + 2 * (j - abSteps), tq = j < abSteps ? j + abSteps : tp + 1;
    unsigned char* dst = smem + st * STAGE;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned char* src = Wq + (size_t)(h ? tq : tp) * TILE;
      unsigned char* d = dst + h * TSM;
#pragma unroll
      for (int it = 0; it < (NC * C / 16) / NTH; ++it) {
        int piece = it * NTH + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
        cpAsync16(d + row * LDW + col, src + (size_t)row * C + col, true);
      }
      if (threadIdx.x < NC * 4 / 16) cpAsync16(d + NC * LDW + threadIdx.x * 16, src + (size_t)NC * C + threadIdx.x * 16, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][C / 32][4];
  float invR[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lnRowsToShared<C, XR, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + ((r >> 4) * MT + mt) * 16 + (r & 15)); },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    const half* ra = Xs + (warp * 16 + g) * LDX;
    const half* rb = ra + 8 * LDX;
    float ma = 0.f, mb = 0.f;
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
      int k = ks * 32 + tig * 4;
      ma = fmaxf(ma, fmaxf(ti8::absMax4(ra + k), ti8::absMax4(ra + k + 16)));
      mb = fmaxf(mb, fmaxf(ti8::absMax4(rb + k), ti8::absMax4(rb + k + 16)));
    }
    ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 1)); ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 2));
    mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 1)); mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 2));
    const float sa = ma > 0.f ? 127.f / ma : 0.f, sb = mb > 0.f ? 127.f / mb : 0.f;
    invR[mt][0] = ma * (1.f / 127.f); invR[mt][1] = mb * (1.f / 127.f);
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
      int k = ks * 32 + tig * 4;
      xa[mt][ks][0] = ti8::s8x4(ra + k, sa); xa[mt][ks][1] = ti8::s8x4(rb + k, sb);
      xa[mt][ks][2] = ti8::s8x4(ra + k + 16, sa); xa[mt][ks][3] = ti8::s8x4(rb + k + 16, sb);
    }
    __syncthreads();                  // the round's rows are fragments: the next round, or the stages, take the memory
  }
  issue(0, 0);
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f; m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int j = 0; j < steps; ++j) {
    const int st = j & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    const unsigned char* P = smem + st * STAGE;
    const unsigned char* Q = P + TSM;
    int pI[MT][NC / 8][4] = {}, qI[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
      // one ldmatrix.x4 a tile: matrix m is n-tile m >> 1, k bytes [0, 16) or [16, 32) of the step
      const int off = ((m >> 1) * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
      uint32_t f[4], h[4];
      ldsm4(f, reinterpret_cast<const half*>(P + off));
      ldsm4(h, reinterpret_cast<const half*>(Q + off));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ti8::mmaS8(pI[mt][0], xa[mt][ks], f[0], f[1]); ti8::mmaS8(pI[mt][1], xa[mt][ks], f[2], f[3]);
        ti8::mmaS8(qI[mt][0], xa[mt][ks], h[0], h[1]); ti8::mmaS8(qI[mt][1], xa[mt][ks], h[2], h[3]);
      }
    }
    float p[MT][NC / 8][4], q[MT][NC / 8][4];
    const float* invP = reinterpret_cast<const float*>(P + NC * LDW);
    const float* invQ = reinterpret_cast<const float*>(Q + NC * LDW);
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const float2 ip = *reinterpret_cast<const float2*>(invP + nt * 8 + tig * 2), iq = *reinterpret_cast<const float2*>(invQ + nt * 8 + tig * 2);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float ri = invR[mt][e >> 1];
          p[mt][nt][e] = ti8::fi(pI[mt][nt][e]) * (ri * ((e & 1) ? ip.y : ip.x));
          q[mt][nt][e] = ti8::fi(qI[mt][nt][e]) * (ri * ((e & 1) ? iq.y : iq.x));
        }
      }
    }
    if (gating) {
      // (triIn256K's: a warp's 16 x 32 tile staged swizzled, 16-byte stores)
      const int c0 = 2 * (j - abSteps) * NC;
      half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
      const int sw0 = (g >> 1) & 3;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
          *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
          *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
          *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
          *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
          unsigned qa = row0 + (warp * MT + mt) * 16 + r;
          if (qa < pp) *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
        }
        __syncwarp();
      }
    } else {
      // column 2ch is a's channel ch, 2ch+1 b's: the thread's columns nt*8 + 2 tig are channel nt*4 + tig
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          int ch = nt * 4 + tig;
          Ta[ch * LDT + lr0] = TA(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt]);
          Tb[ch * LDT + lr0] = TA(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt]);
          Ta[ch * LDT + lr1] = TA(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt]);
          Tb[ch * LDT + lr1] = TA(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt]);
        }
      }
      __syncthreads();
      {
        int ch = ch0;                                  // (CH * R / 8 = NTH pieces: one a thread)
        unsigned row = row0 + r8;
        if (row < cs) {
          size_t at = (size_t)(j * CH + ch) * cs + row;
          if constexpr (ONE) {
            *reinterpret_cast<uint4*>(one + (size_t)(j * NC + ch) * cs + row) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
            *reinterpret_cast<uint4*>(one + (size_t)(j * NC + CH + ch) * cs + row) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
          } else {
            if (a) *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
            if (b) *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
          }
        }
      }
    }
  }
}

// the f16 tiles (tileTriIn's at 16 columns: [tile][C][NC]) into s8 tiles, on the device: a block an output column
template <int C>
__global__ void packK(const half* __restrict__ wt, unsigned char* __restrict__ q) {
  const int col = blockIdx.x, T = col / NC, nn = col % NC, k = threadIdx.x;
  __shared__ float mx_[C];
  const float w = __half2float(wt[((size_t)T * C + k) * NC + nn]);
  mx_[k] = fabsf(w);
  __syncthreads();
  for (int s = C / 2; s > 0; s >>= 1) { if (k < s) mx_[k] = fmaxf(mx_[k], mx_[k + s]); __syncthreads(); }
  const float mx = mx_[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* t = q + (size_t)T * Sz<C>::TILE;
  t[(size_t)nn * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(t + (size_t)NC * C)[nn] = mx / 127.f;
}
// one plane's tiles from the f16 tiles: which = 0 a, 1 b
template <int C>
__global__ void packOneK(const half* __restrict__ wt, unsigned char* __restrict__ q, int which) {
  constexpr int ab = C / CH, ab1 = C / NC;
  const int col = blockIdx.x, T = col / NC, nn = col % NC, k = threadIdx.x;
  int srcT, srcN;
  if (T < 2 * ab1) { const int kind = T / ab1, ch = (T % ab1) * NC + (nn & 1) * CH + nn / 2; srcT = kind * ab + ch / CH; srcN = 2 * (ch % CH) + which; }
  else { srcT = 2 * ab + (T - 2 * ab1); srcN = nn; }
  __shared__ float mx_[C];
  const float w = __half2float(wt[((size_t)srcT * C + k) * NC + srcN]);
  mx_[k] = fabsf(w);
  __syncthreads();
  for (int s = C / 2; s > 0; s >>= 1) { if (k < s) mx_[k] = fmaxf(mx_[k], mx_[k + s]); __syncthreads(); }
  const float mx = mx_[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* t = q + (size_t)T * Sz<C>::TILE;
  t[(size_t)nn * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(t + (size_t)NC * C)[nn] = mx / 127.f;
}
template <int C = 256> constexpr size_t packedOneBytes() { return (size_t)(3 * C / NC) * Sz<C>::TILE; }
template <int C = 256> inline void packOne(const half* wt, unsigned char* q, bool planeB) { packOneK<C><<<(3 * C / NC) * NC, C, 0, STREAM>>>(wt, q, planeB ? 1 : 0); }
template <int C = 256> constexpr size_t packedBytes() { return (size_t)Sz<C>::TILES * Sz<C>::TILE; }
template <int C = 256> inline void pack(const half* wt, unsigned char* q) { packK<C><<<Sz<C>::TILES * NC, C, 0, STREAM>>>(wt, q); }
// 512 channels: a block's time is its weight's 768 KB through shared memory whatever its rows hold, two blocks an SM - so a
// launch costs 0.24 ms a wave of blocks (A100: 0.24 ms to 166 tokens, 0.48 from 167, 0.72 at 256), where the GEMM-shaped f16
// kernel grows with the rows (0.12 ms at 96 tokens, 0.32 at 160). True where the waves are at least 0.63 full on average
// (IntelliFold-2, the trunk under this rule against always: 262 -> 236 ms at 80 tokens, 336 -> 294 at 96, 479 -> 465 at 128, 845 -> 822 at 176; at 0.7 it gave back 1% at 192 and 4% at 240)
inline bool wavesFilled512(size_t pp) {
  static const int sms = [] { int dev, v; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev)); return v; }();
  const size_t blocks = (pp + 127) / 128, per = (size_t)2 * sms, waves = (blocks + per - 1) / per;
  return blocks * 100 >= waves * per * 63;
}
template <class PT, class TA, int C = 256>
inline void run(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const unsigned char* Wq,
                TA* a, TA* b, half* t2, int n, int np, size_t cs, RectMap rm = {}, const unsigned char* WqOne = nullptr) {
  // WqOne: packOne's tiles of the one plane this launch writes (a or b null); without it such a launch runs both planes' columns
  static const int sms = [] { int dev, v; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev)); return v; }();
  const size_t pp = rm.J ? rm.size : (size_t)np * np;
  if (rm.J) cs = rm.size;
  auto launch = [&](auto w) {
    constexpr int W = decltype(w)::value;
    static LF_TLS bool attr = false;
    constexpr int bytes = (int)Sz<C, W>::smem;
    if (!attr) { smemAttr((triInI8K<PT, TA, C, W>), bytes); attr = true; }
    triInI8K<PT, TA, C, W><<<(unsigned)((pp + Sz<C, W>::R - 1) / Sz<C, W>::R), Sz<C, W>::NTH, bytes, STREAM>>>(
      pair, mask, lnScale, lnOffset, Wq, a, b, t2, n, np, cs, rm);
  };
  // a pair whose 128-row blocks would not fill the card (to ~1.25 an SM: 128 residues on an A100) in 64-row blocks -
  // 0.095 -> 0.086 ms at 128 residues, 0.073 -> 0.063 at 96; from 160 the 128-row form is ahead (0.099 against 0.118)
  if (WqOne && (!a || !b)) {
    static LF_TLS bool attr1 = false;
    constexpr int bytes = (int)Sz<C, 4>::smem;
    if (!attr1) { smemAttr((triInI8K<PT, TA, C, 4, true>), bytes); attr1 = true; }
    triInI8K<PT, TA, C, 4, true><<<(unsigned)((pp + Sz<C, 4>::R - 1) / Sz<C, 4>::R), Sz<C, 4>::NTH, bytes, STREAM>>>(
      pair, mask, lnScale, lnOffset, WqOne, a, b, t2, n, np, cs, rm);
    return;
  }
  if ((pp + 127) / 128 * 4 <= (size_t)sms * 5) launch(std::integral_constant<int, 2>{});
  else launch(std::integral_constant<int, 4>{});
}
}  // namespace tri8
