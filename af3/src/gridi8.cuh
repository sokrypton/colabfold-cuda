// The pair attention's input projection on the INT8 tensor cores, for the family's 256-channel pairs (Protenix-2, Chai-1) on
// an Ampere card whose SM holds four of its blocks: LN of the pair's rows, q/k/v/gate (N = 4 Wd columns) and the bias
// heads in one kernel - ESMFold2's triangle-input form (ef2/src/trii8.cuh: the LayerNormed rows s8 at a scale a row, the
// weight tiles s8 at a scale an output column, int32 accumulators), every step's 32 columns written row-major.
// It reads the pair in the attention's own order (tr: the column direction, pair (j, i) at position i n + j), so no
// normed copy of the pair is written and none gathered. A launch covers positions [q0, q0 + count); q/k/v/gate are
// written for the window [w0, w1) alone (to out + (q - w0) N), and with a bias tile the heads' raw bias of every
// position (raw[pair][heads], the pair's natural order) - gridInK's arrangement: the first chunk's launch reads every
// pair once for the bias, the others their own rows.
#pragma once
#include "../../ef2/src/trii8.cuh"

namespace gi8 {
using tri8::MT; using tri8::NC;
template <int C, int WARPS = 4> using Sz = tri8::Sz<C, WARPS>;
template <int C = 256> constexpr size_t smem() { return Sz<C, 4>::smem; }
// blocks an SM: the rows' fragments are C / 8 registers a tile, so 128 registers (four blocks) hold 256 channels' two tiles,
// 170 (three) 384's, 255 (two) 512's
template <int C> constexpr int minBlocks() { return C <= 256 ? 4 : C <= 384 ? 3 : 2; }

template <class PT, int C = 256, int WARPS = 4>
__global__ void __launch_bounds__(32 * WARPS, minBlocks<C>())
rowsI8K(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
        const unsigned char* __restrict__ Wq, half* __restrict__ out, float* __restrict__ raw, int heads, int n, int tr,
        unsigned q0, unsigned count, unsigned w0, unsigned w1, int N) {
  constexpr int LDX = Sz<C>::LDX, LDW = Sz<C>::LDW, R = Sz<C, WARPS>::R, NTH = Sz<C, WARPS>::NTH, XR = Sz<C, WARPS>::XR;
  constexpr size_t TILE = Sz<C>::TILE, TSM = Sz<C>::TSM, STAGE = Sz<C>::STAGE;
  static_assert(C % 32 == 0 && (NC * C / 16) % NTH == 0 && TILE % 16 == 0 && TSM % 16 == 0, "whole k32 steps; whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const unsigned row0 = q0 + blockIdx.x * R, qEnd = q0 + count;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= qEnd) return SIZE_MAX;
    if (!tr) return q;
    unsigned i = q / (unsigned)n, j = q - i * (unsigned)n;
    return (size_t)j * n + i;
  };
  const int qSteps = N / (2 * NC), steps = qSteps + (raw ? 1 : 0);
  const int jStart = (row0 < w1 && row0 + R > w0) ? 0 : qSteps;       // (a block outside the window: the bias step alone)
  if (jStart >= steps) return;
  auto issue = [&](int j, int st) {
    unsigned char* dst = smem + st * STAGE;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned char* src = Wq + (size_t)(2 * j + h) * TILE;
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
  issue(jStart, 0);
  half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
  const int sw0 = (g >> 1) & 3;
  for (int j = jStart; j < steps; ++j) {
    const int st = (j - jStart) & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    const unsigned char* P = smem + st * STAGE;
    const unsigned char* Q = P + TSM;
    int pI[MT][NC / 8][4] = {}, qI[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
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
    const float* invP = reinterpret_cast<const float*>(P + NC * LDW);
    const float* invQ = reinterpret_cast<const float*>(Q + NC * LDW);
    if (j == qSteps) {
      // the bias heads: the tile's first `heads` columns (column nt 8 + 2 tig + (e & 1)), rows g and g + 8 - up to the tile's 16
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt * 8 + 2 * tig >= heads) continue;
        const float2 ip = *reinterpret_cast<const float2*>(invP + nt * 8 + tig * 2);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const unsigned lr = (warp * MT + mt) * 16 + g;
          const size_t pa = pairOf(row0 + lr), pb = pairOf(row0 + lr + 8);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int hd = nt * 8 + 2 * tig + e;
            if (hd >= heads) continue;
            const float sc = e ? ip.y : ip.x;
            if (pa != SIZE_MAX) raw[pa * heads + hd] = ti8::fi(pI[mt][nt][e]) * (invR[mt][0] * sc);
            if (pb != SIZE_MAX) raw[pb * heads + hd] = ti8::fi(pI[mt][nt][2 + e]) * (invR[mt][1] * sc);
          }
        }
      }
      continue;
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const float2 ip = *reinterpret_cast<const float2*>(invP + nt * 8 + tig * 2), iq = *reinterpret_cast<const float2*>(invQ + nt * 8 + tig * 2);
        const float r0 = invR[mt][0], r1 = invR[mt][1];
        int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
        *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(ti8::fi(pI[mt][nt][0]) * (r0 * ip.x), ti8::fi(pI[mt][nt][1]) * (r0 * ip.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(ti8::fi(pI[mt][nt][2]) * (r1 * ip.x), ti8::fi(pI[mt][nt][3]) * (r1 * ip.y));
        *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(ti8::fi(qI[mt][nt][0]) * (r0 * iq.x), ti8::fi(qI[mt][nt][1]) * (r0 * iq.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(ti8::fi(qI[mt][nt][2]) * (r1 * iq.x), ti8::fi(qI[mt][nt][3]) * (r1 * iq.y));
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
        unsigned q = row0 + (warp * MT + mt) * 16 + r;
        if (q >= w0 && q < w1 && q < qEnd) *reinterpret_cast<uint4*>(out + (size_t)(q - w0) * N + j * 32 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
      }
      __syncwarp();
    }
  }
}

// W [C][N] (f16, row k column n) and, with heads, the bias projection [C][16] (its columns padded) -> s8 tiles of 16
// columns ([16][C] s8 then 16 f32 inverse scales, tri8's), the bias tile and a zero one after the N / 16 of W
template <int C>
__global__ void packK(const half* __restrict__ W, int N, const half* __restrict__ Wb, unsigned char* __restrict__ q) {
  const int col = blockIdx.x, T = col / NC, nn = col % NC, k = threadIdx.x, wTiles = N / NC;
  __shared__ float mx_[C];
  const float w = T < wTiles ? __half2float(W[(size_t)k * N + col]) : (T == wTiles && Wb) ? __half2float(Wb[(size_t)k * NC + nn]) : 0.f;
  mx_[k] = fabsf(w);
  __syncthreads();
  for (int len = C; len > 1;) {       // (any width: 384 is not a power of two)
    const int s = (len + 1) / 2;
    if (k + s < len) mx_[k] = fmaxf(mx_[k], mx_[k + s]);
    __syncthreads();
    len = s;
  }
  const float mx = mx_[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* t = q + (size_t)T * Sz<C>::TILE;
  t[(size_t)nn * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(t + (size_t)NC * C)[nn] = mx / 127.f;
}
template <int C = 256> inline size_t packedBytes(int N) { return (size_t)(N / NC + 2) * Sz<C>::TILE; }
template <int C = 256> inline void pack(const half* W, int N, const half* Wb, unsigned char* q) {
  packK<C><<<(N / NC + 2) * NC, C, 0, STREAM>>>(W, N, Wb, q);
}
template <class PT, int C = 256>
inline void run(const float* pair, const float* lnScale, const float* lnOffset, const unsigned char* Wq, half* out, float* raw,
                int heads, int n, bool tr, size_t q0, size_t count, size_t w0, size_t w1, int N) {
  static LF_TLS bool attr = false;
  constexpr int bytes = (int)Sz<C, 4>::smem;
  if (!attr) { smemAttr((rowsI8K<PT, C, 4>), bytes); attr = true; }
  rowsI8K<PT, C, 4><<<(unsigned)((count + Sz<C, 4>::R - 1) / Sz<C, 4>::R), Sz<C, 4>::NTH, bytes, STREAM>>>(
    pair, lnScale, lnOffset, Wq, out, raw, heads, n, tr ? 1 : 0, (unsigned)q0, (unsigned)count, (unsigned)w0, (unsigned)w1, N);
}
// a launch of at least one full wave of blocks: below it the f16 path is ahead (Protenix-2's trunk at 128 tokens 188 ms
// against 194, Chai-1's 136 against 142), from 256 tokens this one (575 against 581, 2161 against 2253 at 512)
template <int C> inline bool fills(size_t rows) {
  static const int sms = [] { int dev, v; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev)); return v; }();
  return (rows + 127) / 128 >= (size_t)sms * (i8AtTwo() ? 2 : minBlocks<C>());
}
// the widths it is taken at: Protenix-2's and Chai-1's 256 and IntelliFold-2's 512 (trunk 1741 -> 1666 ms at 256 tokens,
// 7169 -> 6797 at 512). Not OpenDDE's 384: three blocks an SM, 0.57 ms against the GEMM's 0.45 - its trunk unmoved.
inline bool width(int C) { return C == 256 || C == 512; }
template <class F> inline auto byWidth(int C, F f) { return C == 256 ? f(std::integral_constant<int, 256>{}) : f(std::integral_constant<int, 512>{}); }
}  // namespace gi8
