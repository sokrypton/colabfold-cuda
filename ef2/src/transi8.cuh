// The pair transition's widening on an Ampere card's INT8 tensor cores (mma.sync m16n8k32 s8, sm_80 on): gated[r] =
// SwiGLU(LN(x[r]) W1). An A100 has no FP8 tensor instruction, but its integer one runs at twice the f16 rate (measured
// here, registers only: 620 TOP/s against 310 TFLOP/s) - this card's form of the trade transf8.cuh makes on e4m3.
// transf8.cuh's kernel with the operands int8:
//   the LN'd rows   a row at its own scale, 127 / max|x| over the row (a quad of lanes holds a whole row: two shuffles),
//                   rounded to nearest - a row's scale is exact in the product, so nothing saturates
//   W1              at a scale an output column (127 / max|w| down the column, a and b halves each), the inverse scales
//                   riding in the chunk the weights stream in
//   the products    int32 accumulators (256 products of at most 127^2: 4.1e6), widened to float in the epilogue
// The gated rows leave as transitionUpK writes them (bf16 here), so the second GEMM is unchanged.
// A block is 8 warps of 16 rows, the rows normed 32 at a time (four rounds); the weight chunks double-buffered, 35 KB a
// block.
#pragma once
#include "i8mma.cuh"

namespace ti8 {
constexpr int C = 256, WARPS = 8, R = 16 * WARPS, XR = 32, ROUNDS = R / XR, LDX = C + 8, NC = 32, LDW = C + 16;
constexpr size_t XS = (size_t)XR * LDX * 2;
constexpr size_t WBYTES = (size_t)2 * NC * LDW;                 // a chunk's weights in shared memory (rows padded)
constexpr size_t STAGE = WBYTES + (size_t)2 * NC * 4;           // ...and its 2 NC inverse column scales
constexpr size_t CHUNK = (size_t)2 * NC * C + (size_t)2 * NC * 4;   // a chunk in global memory: [a, b][NC][C] s8, then [a, b][NC] f32
constexpr size_t smem() { return 2 * STAGE; }                   // (the rows reuse stage 1, issued only once they are fragments)
static_assert(XS <= WBYTES, "the normed rows fit in a stage");
static_assert(CHUNK % 16 == 0 && STAGE % 16 == 0, "16-byte pieces");

// W1q: [I / NC chunks] of CHUNK bytes (above). PT: the pair's type (bf16 under PAIR16); TG: the gated rows' (bf16 or f16)
template <class PT, class TG, int MINB = 2>
__global__ void __launch_bounds__(WARPS * 32, MINB)
transitionUpI8K(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const unsigned char* __restrict__ W1q, TG* __restrict__ gated, size_t rows, int I) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* stages = sm;
  half* Xs = (half*)(sm + STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    // a chunk's weights are 2 * NC rows of C bytes: C / 16 pieces a row, 2 * NC * C / 16 = 1,024 pieces, four a thread
    const unsigned char* src = W1q + (size_t)j * CHUNK;
    unsigned char* dst = stages + st * STAGE;
#pragma unroll
    for (int it = 0; it < (2 * NC * C / 16) / (WARPS * 32); ++it) {
      int piece = it * WARPS * 32 + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16(dst + row * LDW + col, src + (size_t)row * C + col, true);
    }
    // ...and the 2 NC inverse scales, 16 pieces
    if (threadIdx.x < 2 * NC * 4 / 16) cpAsync16(dst + WBYTES + threadIdx.x * 16, src + (size_t)2 * NC * C + threadIdx.x * 16, true);
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C / 32][4];
  float invA = 0.f, invB = 0.f;                     // this thread's two rows' inverse scales (rows g and g + 8 of the warp's 16)
#pragma unroll 1
  for (int rd = 0; rd < ROUNDS; ++rd) {
    lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    if (warp * 16 / XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * XR + g) * LDX;
      const half* rb = ra + 8 * LDX;
      float ma = 0.f, mb = 0.f;
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        ma = fmaxf(ma, fmaxf(absMax4(ra + k), absMax4(ra + k + 16)));
        mb = fmaxf(mb, fmaxf(absMax4(rb + k), absMax4(rb + k + 16)));
      }
      ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 1)); ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 2));
      mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 1)); mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 2));
      const float sa = ma > 0.f ? 127.f / ma : 0.f, sb = mb > 0.f ? 127.f / mb : 0.f;
      invA = ma * (1.f / 127.f); invB = mb * (1.f / 127.f);
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        xa[ks][0] = s8x4(ra + k, sa); xa[ks][1] = s8x4(rb + k, sb); xa[ks][2] = s8x4(ra + k + 16, sa); xa[ks][3] = s8x4(rb + k + 16, sb);
      }
    }
    __syncthreads();
  }
  const size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * STAGE;
    const unsigned char* Wb = Wa + NC * LDW;
    const float* inv = reinterpret_cast<const float*>(Wa + WBYTES);          // [a: NC][b: NC]
    int ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        // one ldmatrix.x4 for both halves' fragments: matrix m (lanes 8m..8m+7 address its rows) is the a (m < 2) or b
        // half, k bytes [0, 16) or [16, 32) of the step - a lane then holds column g, bytes tig*4.. of each: B fragments
        const int m = lane >> 3;
        const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
        uint32_t f[4];
        ldsm4(f, reinterpret_cast<const half*>(src));
        mmaS8(ha[nt], xa[ks], f[0], f[1]);
        mmaS8(hb[nt], xa[ks], f[2], f[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int cn = nt * 8 + tig * 2;
      const float2 ia = *reinterpret_cast<const float2*>(inv + cn), ib = *reinterpret_cast<const float2*>(inv + NC + cn);
      auto gate = [&](int e) {
        const float ri = e < 2 ? invA : invB;
                auto fi = [](int n) { return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f; };   // (float(n), |n| < 2^22)
        const float va = fi(ha[nt][e]) * (ri * ((e & 1) ? ia.y : ia.x)), vb = fi(hb[nt][e]) * (ri * ((e & 1) ? ib.y : ib.x));
        return va * sigmH(va) * vb;
      };
      const int c = j * NC + cn;
      if constexpr (std::is_same_v<TG, half>) {
        if (r0 < rows) *reinterpret_cast<uint32_t*>(gated + r0 * I + c) = pack2(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<uint32_t*>(gated + r1 * I + c) = pack2(gate(2), gate(3));
      } else {
        if (r0 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r0 * I + c) = __floats2bfloat162_rn(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r1 * I + c) = __floats2bfloat162_rn(gate(2), gate(3));
      }
    }
  }
}

// W1 [C][2I] f16 (the a half's I columns, then b's) quantised into the kernel's chunks: once a weight
__global__ void quantiseW1K(const half* __restrict__ w1h, unsigned char* __restrict__ q, int I) {
  // a block an output column (C threads, one a k): the column's max |w| by a shared-memory reduction, then its s8 codes
  const int col = blockIdx.x, k = threadIdx.x, h = col / I, j = (col % I) / NC, n = (col % I) % NC;
  __shared__ float m[C];
  const float w = __half2float(w1h[(size_t)k * 2 * I + col]);
  m[k] = fabsf(w);
  __syncthreads();
  for (int s = C / 2; s > 0; s >>= 1) { if (k < s) m[k] = fmaxf(m[k], m[k + s]); __syncthreads(); }
  const float mx = m[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* ch = q + (size_t)j * CHUNK;
  ch[((size_t)h * NC + n) * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(ch + (size_t)2 * NC * C)[h * NC + n] = mx / 127.f;
}
// W1 ([C][2I] f16 on the device: the gate half's columns, then b's) into `q` ((I / NC) * CHUNK bytes), on the device
inline void quantiseW1(const half* w1h, unsigned char* q, int I) {
  quantiseW1K<<<2 * I, C, 0, STREAM>>>(w1h, q, I);
}
}  // namespace ti8

// ti8's widening at any power-of-two width CW (IntelliFold-2's 512): the same kernel, its geometry a template - WARPS warps
// of 16 rows, chunks of NC hidden columns, the rows normed XR a round into the second stage's room
namespace ti8w {
using ti8::absMax4; using ti8::s8x4; using ti8::mmaS8;
template <int CW, int WARPS, int NC> struct Geo {
  static constexpr int R = 16 * WARPS, XR = 32, ROUNDS = R / XR, LDX = CW + 8, LDW = CW + 16;
  static constexpr size_t XS = (size_t)XR * LDX * 2, WBYTES = (size_t)2 * NC * LDW, STAGE = WBYTES + (size_t)2 * NC * 4;
  static constexpr size_t CHUNK = (size_t)2 * NC * CW + (size_t)2 * NC * 4;
  static constexpr size_t smem() { return STAGE + (XS > STAGE ? XS : STAGE); }
};
// W1q: [I / NC chunks] of CHUNK bytes (above). PT: the pair's type (bf16 under PAIR16); TG: the gated rows' (bf16 or f16)
template <class PT, class TG, int CW, int WARPS, int NC, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
transitionUpI8WK(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const unsigned char* __restrict__ W1q, TG* __restrict__ gated, size_t rows, int I) {
  using G = Geo<CW, WARPS, NC>;
  constexpr int C = CW, R = G::R, XR = G::XR, ROUNDS = G::ROUNDS, LDX = G::LDX, LDW = G::LDW;
  constexpr size_t STAGE = G::STAGE, CHUNK = G::CHUNK, WBYTES = G::WBYTES;
  static_assert(R % XR == 0 && XR % WARPS == 0 && (2 * NC * C / 16) % (WARPS * 32) == 0 && CHUNK % 16 == 0 && STAGE % 16 == 0, "whole rounds; whole pieces a thread");
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* stages = sm;
  half* Xs = (half*)(sm + STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    // a chunk's weights are 2 * NC rows of C bytes: C / 16 pieces a row, 2 * NC * C / 16 = 1,024 pieces, four a thread
    const unsigned char* src = W1q + (size_t)j * CHUNK;
    unsigned char* dst = stages + st * STAGE;
#pragma unroll
    for (int it = 0; it < (2 * NC * C / 16) / (WARPS * 32); ++it) {
      int piece = it * WARPS * 32 + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16(dst + row * LDW + col, src + (size_t)row * C + col, true);
    }
    // ...and the 2 NC inverse scales, 16 pieces
    if (threadIdx.x < 2 * NC * 4 / 16) cpAsync16(dst + WBYTES + threadIdx.x * 16, src + (size_t)2 * NC * C + threadIdx.x * 16, true);
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C / 32][4];
  float invA = 0.f, invB = 0.f;                     // this thread's two rows' inverse scales (rows g and g + 8 of the warp's 16)
#pragma unroll 1
  for (int rd = 0; rd < ROUNDS; ++rd) {
    lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    if (warp * 16 / XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * XR + g) * LDX;
      const half* rb = ra + 8 * LDX;
      float ma = 0.f, mb = 0.f;
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        ma = fmaxf(ma, fmaxf(absMax4(ra + k), absMax4(ra + k + 16)));
        mb = fmaxf(mb, fmaxf(absMax4(rb + k), absMax4(rb + k + 16)));
      }
      ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 1)); ma = fmaxf(ma, __shfl_xor_sync(~0u, ma, 2));
      mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 1)); mb = fmaxf(mb, __shfl_xor_sync(~0u, mb, 2));
      const float sa = ma > 0.f ? 127.f / ma : 0.f, sb = mb > 0.f ? 127.f / mb : 0.f;
      invA = ma * (1.f / 127.f); invB = mb * (1.f / 127.f);
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        xa[ks][0] = s8x4(ra + k, sa); xa[ks][1] = s8x4(rb + k, sb); xa[ks][2] = s8x4(ra + k + 16, sa); xa[ks][3] = s8x4(rb + k + 16, sb);
      }
    }
    __syncthreads();
  }
  const size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * STAGE;
    const unsigned char* Wb = Wa + NC * LDW;
    const float* inv = reinterpret_cast<const float*>(Wa + WBYTES);          // [a: NC][b: NC]
    int ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        // one ldmatrix.x4 for both halves' fragments: matrix m (lanes 8m..8m+7 address its rows) is the a (m < 2) or b
        // half, k bytes [0, 16) or [16, 32) of the step - a lane then holds column g, bytes tig*4.. of each: B fragments
        const int m = lane >> 3;
        const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
        uint32_t f[4];
        ldsm4(f, reinterpret_cast<const half*>(src));
        mmaS8(ha[nt], xa[ks], f[0], f[1]);
        mmaS8(hb[nt], xa[ks], f[2], f[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int cn = nt * 8 + tig * 2;
      const float2 ia = *reinterpret_cast<const float2*>(inv + cn), ib = *reinterpret_cast<const float2*>(inv + NC + cn);
      auto gate = [&](int e) {
        const float ri = e < 2 ? invA : invB;
                auto fi = [](int n) { return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f; };   // (float(n), |n| < 2^22)
        const float va = fi(ha[nt][e]) * (ri * ((e & 1) ? ia.y : ia.x)), vb = fi(hb[nt][e]) * (ri * ((e & 1) ? ib.y : ib.x));
        return va * sigmH(va) * vb;
      };
      const int c = j * NC + cn;
      if constexpr (std::is_same_v<TG, half>) {
        if (r0 < rows) *reinterpret_cast<uint32_t*>(gated + r0 * I + c) = pack2(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<uint32_t*>(gated + r1 * I + c) = pack2(gate(2), gate(3));
      } else {
        if (r0 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r0 * I + c) = __floats2bfloat162_rn(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r1 * I + c) = __floats2bfloat162_rn(gate(2), gate(3));
      }
    }
  }
}

// W1 [C][2I] f16 (the a half's I columns, then b's) quantised into the kernel's chunks: once a weight
template <int CW, int NC> __global__ void quantiseW1K(const half* __restrict__ w1h, unsigned char* __restrict__ q, int I) {
  constexpr int C = CW; constexpr size_t CHUNK = (size_t)2 * NC * CW + (size_t)2 * NC * 4;
  static_assert(CW <= 1024, "a block a column, a thread a k");
  // a block an output column (C threads, one a k): the column's max |w| by a shared-memory reduction, then its s8 codes
  const int col = blockIdx.x, k = threadIdx.x, h = col / I, j = (col % I) / NC, n = (col % I) % NC;
  __shared__ float m[C];
  const float w = __half2float(w1h[(size_t)k * 2 * I + col]);
  m[k] = fabsf(w);
  __syncthreads();
  for (int len = C; len > 1;) { const int up = (len + 1) / 2; if (k < len / 2) m[k] = fmaxf(m[k], m[k + up]); __syncthreads(); len = up; }   // (any width: 384 is not a power of two)
  const float mx = m[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* ch = q + (size_t)j * CHUNK;
  ch[((size_t)h * NC + n) * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(ch + (size_t)2 * NC * C)[h * NC + n] = mx / 127.f;
}
// W1 ([C][2I] f16 on the device: the gate half's columns, then b's) into `q` ((I / NC) * CHUNK bytes), on the device
template <int CW, int NC> inline void quantiseW1(const half* w1h, unsigned char* q, int I) {
  quantiseW1K<CW, NC><<<2 * I, CW, 0, STREAM>>>(w1h, q, I);
}
template <class PT, class TG, int CW, int WARPS, int NC, int MINB>
inline void run(const float* x, const float* lnScale, const float* lnOffset, const unsigned char* W1q, TG* gated, size_t rows, int I) {
  using G = Geo<CW, WARPS, NC>;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((transitionUpI8WK<PT, TG, CW, WARPS, NC, MINB>), (int)G::smem()); attr = true; }
  transitionUpI8WK<PT, TG, CW, WARPS, NC, MINB><<<(unsigned)((rows + G::R - 1) / G::R), 32 * WARPS, G::smem(), STREAM>>>(x, lnScale, lnOffset, W1q, gated, rows, I);
}
}  // namespace ti8w

// The WHOLE transition in one kernel: pair[r] += SwiGLU(LN(pair[r]) W1) W2, the widened rows never written (they were
// rows x I bf16 out and back in: 537 MB a call at 512 residues - a quarter of the widening kernel's time was that store, and
// the second GEMM read it again). The rows s8 in registers leave room for the output's accumulators there too, which an
// f16 form of this at C 256 has not: a chunk of NC = 16 hidden columns is gated straight from its int32 accumulators into
// one m16n8k16 A fragment, and multiplied into the 16 x C output (f16 accumulators: 64 registers) against W2's chunk.
// A block is 4 warps of 16 rows, three an SM (34 KB, 167 registers of the 170 that leaves). Of the shapes measured on
// 262,144 rows (the two kernels 1.98 ms): this one 1.72; 6 warps (two an SM) with 32-column chunks and padded W2 rows 1.85,
// swizzled 1.94; 4 warps with padded rows (42 KB) 2.02; 4 warps at four an SM (128 registers: spills) 1.82; 12 warps (one
// block an SM) 1.92-2.07; 8 warps at one block 2.13-2.46; 2 warps at six 2.89. 1.3x at 16,384 rows, where the second GEMM
// was a small cuBLAS call.
namespace ti8f {
using ti8::C;
constexpr int WARPS = 4, R = 16 * WARPS, XR = 32, ROUNDS = R / XR, LDX = C + 8, NC = 16, LDW = C + 16, LD2 = NC * 2;
constexpr size_t W1B = (size_t)2 * NC * LDW, INVB = (size_t)2 * NC * 4, W2B = (size_t)C * LD2;
constexpr size_t STAGE = W1B + INVB + W2B;
constexpr size_t CHUNK = (size_t)2 * NC * C + INVB + (size_t)C * NC * 2;   // global: [a, b][NC][C] s8; [a, b][NC] f32; W2 [C][NC] f16
constexpr size_t XS = (size_t)XR * LDX * 2;
constexpr size_t smem() { return 2 * STAGE; }                   // (the rows reuse stage 1, as ti8's)
static_assert(XS <= STAGE && CHUNK % 16 == 0 && STAGE % 16 == 0 && R % XR == 0 && XR % 16 == 0 && XR % WARPS == 0, "16-byte pieces; whole tiles a round");

// W2's rows (an output column's NC halves, unpadded) hold their 16-byte pieces swizzled, so ldmatrix's eight rows land in
// eight banks (fused256.cuh's stageSw idea)
__host__ __device__ constexpr int swz(int n) { return NC == 16 ? (n >> 2) & 1 : (n >> 1) & 3; }
template <class PT>
__global__ void __launch_bounds__(WARPS * 32, 3)
transitionI8K(const float* x, float* dst, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const unsigned char* __restrict__ Wq, size_t rows, int I) {
  // dst: the rows the update is added to - x itself, or another pair's (Chai-1's parallel updates read the block's input)
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* stages = sm;
  half* Xs = (half*)(sm + STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    const unsigned char* src = Wq + (size_t)j * CHUNK;
    unsigned char* dst = stages + st * STAGE;
#pragma unroll
    for (int piece = threadIdx.x; piece < 2 * NC * C / 16; piece += WARPS * 32) {
      int row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16(dst + row * LDW + col, src + (size_t)row * C + col, true);
    }
    if (threadIdx.x < INVB / 16) cpAsync16(dst + W1B + threadIdx.x * 16, src + (size_t)2 * NC * C + threadIdx.x * 16, true);
#pragma unroll
    for (int piece = threadIdx.x; piece < C * NC * 2 / 16; piece += WARPS * 32) {     // W2: a row an output column, NC halves (two pieces)
      cpAsync16(dst + W1B + INVB + (piece / (NC / 8)) * LD2 + ((piece % (NC / 8)) ^ swz(piece / (NC / 8))) * 16, src + (size_t)2 * NC * C + INVB + (size_t)piece * 16, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C / 32][4];
  float invA = 0.f, invB = 0.f;
#pragma unroll 1
  for (int rd = 0; rd < ROUNDS; ++rd) {
    lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    if (warp * 16 / XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * XR + g) * LDX;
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
      invA = ma * (1.f / 127.f); invB = mb * (1.f / 127.f);
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        xa[ks][0] = ti8::s8x4(ra + k, sa); xa[ks][1] = ti8::s8x4(rb + k, sb); xa[ks][2] = ti8::s8x4(ra + k + 16, sa); xa[ks][3] = ti8::s8x4(rb + k + 16, sb);
      }
    }
    __syncthreads();
  }
  uint32_t acc[C / 8][2] = {};                                            // the 16 x C output, f16 pairs: [n-tile][row g, row g + 8]
  const int m = lane >> 3;
#pragma unroll 1
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * STAGE;
    const unsigned char* Wb = Wa + NC * LDW;
    const float* inv = reinterpret_cast<const float*>(Wa + W1B);
    const unsigned char* W2s = Wa + W1B + INVB;
    int ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
        uint32_t f[4];
        ldsm4(f, reinterpret_cast<const half*>(src));
        ti8::mmaS8(ha[nt], xa[ks], f[0], f[1]);
        ti8::mmaS8(hb[nt], xa[ks], f[2], f[3]);
      }
    }
    // the chunk gated: an m16n8k16 A fragment (rows g and g + 8; hidden columns 2 tig.., 8 + 2 tig..)
    uint32_t ga[NC / 16][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int cn = nt * 8 + tig * 2;
      const float2 ia = *reinterpret_cast<const float2*>(inv + cn), ib = *reinterpret_cast<const float2*>(inv + NC + cn);
      auto gate = [&](int e) {
        const float ri = e < 2 ? invA : invB;
        auto fi = [](int n) { return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f; };
        const float va = fi(ha[nt][e]) * (ri * ((e & 1) ? ia.y : ia.x)), vb = fi(hb[nt][e]) * (ri * ((e & 1) ? ib.y : ib.x));
        return va * sigmH(va) * vb;
      };
      ga[nt / 2][(nt & 1) * 2] = pack2(gate(0), gate(1)); ga[nt / 2][(nt & 1) * 2 + 1] = pack2(gate(2), gate(3));
    }
#pragma unroll
    for (int t = 0; t < C / 8; t += 2) {
      uint32_t f[4];                                 // matrix m: n-tile t + (m >> 1), hidden [0, 8) or [8, 16)
#pragma unroll
      for (int k2 = 0; k2 < NC / 16; ++k2) {
        ldsm4(f, reinterpret_cast<const half*>(W2s + ((t + (m >> 1)) * 8 + (lane & 7)) * LD2 + ((k2 * 2 + (m & 1)) ^ swz(lane & 7)) * 16));
        mma16816h(acc[t], ga[k2], f[0], f[1]);
        mma16816h(acc[t + 1], ga[k2], f[2], f[3]);
      }
    }
  }
  const size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int t = 0; t < C / 8; ++t) {
    const int c = t * 8 + tig * 2;
    const float2 a0 = __half22float2(*reinterpret_cast<half2*>(&acc[t][0])), a1 = __half22float2(*reinterpret_cast<half2*>(&acc[t][1]));
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(dst);
      if (r0 < rows) { const float2 v = __bfloat1622float2(p[(r0 * C + c) >> 1]); p[(r0 * C + c) >> 1] = __floats2bfloat162_rn(v.x + a0.x, v.y + a0.y); }
      if (r1 < rows) { const float2 v = __bfloat1622float2(p[(r1 * C + c) >> 1]); p[(r1 * C + c) >> 1] = __floats2bfloat162_rn(v.x + a1.x, v.y + a1.y); }
    } else {
      float2* p = reinterpret_cast<float2*>(dst);
      if (r0 < rows) { float2 v = p[(r0 * C + c) >> 1]; v.x += a0.x; v.y += a0.y; p[(r0 * C + c) >> 1] = v; }
      if (r1 < rows) { float2 v = p[(r1 * C + c) >> 1]; v.x += a1.x; v.y += a1.y; p[(r1 * C + c) >> 1] = v; }
    }
  }
}
// W1 [C][2I] f16 and W2 [I][C] f16 into the kernel's chunks, on the device: once a weight
__global__ void packW1K(const half* __restrict__ w1h, unsigned char* __restrict__ q, int I) {
  const int col = blockIdx.x, k = threadIdx.x, h = col / I, j = (col % I) / NC, n = (col % I) % NC;
  __shared__ float mx_[C];
  const float w = __half2float(w1h[(size_t)k * 2 * I + col]);
  mx_[k] = fabsf(w);
  __syncthreads();
  for (int s = C / 2; s > 0; s >>= 1) { if (k < s) mx_[k] = fmaxf(mx_[k], mx_[k + s]); __syncthreads(); }
  const float mx = mx_[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* ch = q + (size_t)j * CHUNK;
  ch[((size_t)h * NC + n) * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(ch + (size_t)2 * NC * C)[h * NC + n] = mx / 127.f;
}
__global__ void packW2K(const half* __restrict__ w2h, unsigned char* __restrict__ q, int I) {
  const int i = blockIdx.x, n = threadIdx.x;                               // hidden row i, output column n
  half* d = reinterpret_cast<half*>(q + (size_t)(i / NC) * CHUNK + (size_t)2 * NC * C + INVB);
  d[n * NC + i % NC] = w2h[(size_t)i * C + n];
}
inline size_t packedBytes(int I) { return (size_t)(I / NC) * CHUNK; }
inline void pack(const half* w1h, const half* w2h, unsigned char* q, int I) {
  packW1K<<<2 * I, C, 0, STREAM>>>(w1h, q, I);
  packW2K<<<I, C, 0, STREAM>>>(w2h, q, I);
}
template <class PT> inline void run(float* x, const float* lnScale, const float* lnOffset, const unsigned char* Wq, size_t rows, int I, float* dst = nullptr) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((transitionI8K<PT>), (int)smem()); attr = true; }
  transitionI8K<PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem(), STREAM>>>(x, dst ? dst : x, lnScale, lnOffset, Wq, rows, I);
}
}  // namespace ti8f
