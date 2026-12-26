// Fused kernels for a 256-channel pair track (ESMFold2's, protenix2's), on the f16 tensor cores (mma.sync m16n8k16).
// af3's fused kernels hold a whole 256-wide output tile or weight on the chip, which at 256
// channels is 255 registers a thread or more shared memory than a block gets; these stream instead.
//
//   transitionUpK:   gated[r] = SwiGLU(LN(x[r]) W1)            the [P, 2I] widening never leaves the chip
//   triangleOutK:    pair[r] += (LN_c(prod[:, r]) Wout) * sigmoid(t2[r])
//                    the centre norm, the output projection, the gate and the residual in one pass,
//                    the product read channel-major (the contraction's layout) and Wout streamed
//                    through shared memory 32 output columns at a time
#pragma once
#include "fusedtriangle.cuh"

// ---------------------------------------------------------------- the transition's widening
// A block is 16 WARPS rows; the LN'd rows stay in registers as MMA A fragments; W1's [gate | value]
// halves are walked 32 columns at a time (each chunk and its SwiGLU partner), double-buffered.
// W1t: W1 [C][2I] as tileTransitionUp lays it out - the gate half's 32-column tiles, then the value half's
// NC, XROUNDS: the output columns a stage holds (W1t's tiles stay 32 wide; a 16-column stage is half of
// one) and, past 1, triIn256K's rounds - a T4's form: 16 warps, their rows normed 32 at a time beside 16-column
// stages, ~49 KB where the 8-warp form is 67.6 KB. Every output's sum over k runs in the same order in all
// forms, so they are byte-identical.
// TG: the gated rows' type (bf16 for a second GEMM that accumulates straight into a bf16 pair)
// MINB: blocks an SM the registers are held to. The 8-warp form at 256 channels is 67.6 KB of shared memory, two
// blocks an SM on an A100 - as transitionUpWaveRows and the launchers were written for - but it had grown to 160
// registers, so the registers held it to ONE (Nsight Compute at 988 tokens: occupancy 12.5%, the tensor pipe 48%).
// Held to 128 (no spills: LOCAL 0) it runs two: ESMFold2's 676 -> 601 ms of a 988-token fold, byte-identical.
// Not past 256 channels (the rows' fragments alone are 96-128 registers there, and two blocks do not fit anyway).
template <int C, int WARPS, int NC = 32, int XROUNDS = 1, class PT = float, class TG = half,
          int MINB = (C <= 256 && WARPS == 8 && XROUNDS == 1) ? 2 : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
transitionUpK(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, TG* __restrict__ gated, size_t rows, int I) {
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, KS = C / 16;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  extern __shared__ __align__(16) unsigned char smem[];
  // the LN'd rows and the weight stages share memory: the rows go into registers (A fragments) before
  // the first stage is issued, so a block's footprint is the larger of the two, not their sum (in rounds,
  // only stage 0 is issued before the round loop, so the rows share stage 1's memory at smem + STAGE)
  half* Xs = XROUNDS == 1 ? (half*)smem : (half*)(smem + STAGE);
  unsigned char* stages = smem;
  auto Wa = [&](int s) { return (half*)(stages + s * STAGE); };
  auto Wb = [&](int s) { return Wa(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  int chunks = I / NC;
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8, sw0 = sw(k0, c0_);
  auto stage = [&](int j, int st, auto&& op) {
    half *a = Wa(st) + sw0, *b = Wb(st) + sw0;
    const half* base = W1t + ((size_t)(j * NC / 32) * C + k0) * 32 + (j * NC) % 32 + c0_;   // (32-column tiles)
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      const half* src = base + (size_t)it * (NTH / (NC / 8)) * 32;
      int off = it * (NTH / (NC / 8)) * NC;
      op(2 * it, a + off, src);
      op(2 * it + 1, b + off, src + (size_t)C * I);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<2 * ITER> next;            // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  uint32_t xa[KS][4];
  if constexpr (XROUNDS == 1) {
    lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    __syncthreads();                    // every warp has its fragments: the stages may overwrite the rows
    issue(0, 0);
  } else {
    static_assert(R % XROUNDS == 0 && (R / XROUNDS) % 16 == 0 && (R / XROUNDS) % WARPS == 0, "whole warps' rows a round");
    constexpr int XR = R / XROUNDS;
    issue(0, 0);
#pragma unroll 1
    for (int rd = 0; rd < XROUNDS; ++rd) {
      lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                   lnScale, lnOffset, Xs, LDX, warp, lane);
      __syncthreads();
      if (warp * 16 / XR == rd) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 - rd * XR + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
      }
      __syncthreads();
    }
  }
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
    __syncthreads();
#else
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
#endif
    const half *a = Wa(st), *b = Wb(st);
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        uint32_t fa[4], fb[4];
        int k = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), c = n2 * 16 + (lane >> 4) * 8;
        ldsm4t(fa, a + sw(k, c));
        ldsm4t(fb, b + sw(k, c));
        mma16816(ha[2 * n2], xa[ks], fa[0], fa[1]); mma16816(ha[2 * n2 + 1], xa[ks], fa[2], fa[3]);
        mma16816(hb[2 * n2], xa[ks], fb[0], fb[1]); mma16816(hb[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
    // (staging these through shared memory for 16-byte stores measured SLOWER, 92.6 -> 112 ms: it took
    // the block past the 82 KB at which two fit an SM, and added a barrier a chunk)
    size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      auto gate = [&](int e) { float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };   // rounded to f16 next
      int c = j * NC + nt * 8 + tig * 2;
      if constexpr (std::is_same_v<TG, half>) {
        if (r0 < rows) *reinterpret_cast<uint32_t*>(gated + r0 * I + c) = pack2(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<uint32_t*>(gated + r1 * I + c) = pack2(gate(2), gate(3));
      } else if constexpr (std::is_same_v<TG, __nv_fp8_e4m3>) {     // (e4m3 for an FP8 second GEMM: saturating)
        if (r0 < rows) *reinterpret_cast<__nv_fp8x2_e4m3*>(gated + r0 * I + c) = __nv_fp8x2_e4m3(make_float2(gate(0), gate(1)));
        if (r1 < rows) *reinterpret_cast<__nv_fp8x2_e4m3*>(gated + r1 * I + c) = __nv_fp8x2_e4m3(make_float2(gate(2), gate(3)));
      } else {
        if (r0 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r0 * I + c) = __floats2bfloat162_rn(gate(0), gate(1));
        if (r1 < rows) *reinterpret_cast<__nv_bfloat162*>(gated + r1 * I + c) = __floats2bfloat162_rn(gate(2), gate(3));
      }
    }
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
    __syncthreads();
#endif
  }
}

// transitionUpK for a small pair, in warp sets (triInSK's reason): a block is RW row tiles of 16 and SETS sets of RW
// warps - the rows LayerNorm'd once by all of them, then set k takes the intermediate's 16-column chunks k, k + SETS, ...
// through stages of its own and writes their gated columns itself. W1t: tileTransitionUp's 32-column tiles.
template <int C, int RW, int SETS> __host__ __device__ constexpr size_t transitionUpSSmem() {
  const size_t stage = (size_t)2 * C * 16 * 2, rows = (size_t)16 * RW * (C + 8) * 2;
  return SETS * stage + (rows > SETS * stage ? rows : SETS * stage);
}
template <int C, int RW, int SETS, class PT, class TG>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
transitionUpSK(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, TG* __restrict__ gated, size_t rows, int I) {
  constexpr int NC = 16, WARPS = RW * SETS, R = 16 * RW, NTS = 32 * RW, LDX = C + 8, KS = C / 16;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;
  static_assert((C * (NC / 8)) % NTS == 0 && R % WARPS == 0, "whole pieces a thread, whole rows a warp");
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)(smem + SETS * STAGE);              // (the rows, then every set's second stage)
  auto Wa = [&](int s) { return (half*)(smem + (s * SETS + set) * STAGE); };
  auto Wb = [&](int s) { return Wa(s) + C * NC; };
  const size_t row0 = (size_t)blockIdx.x * R;
  const int steps = I / NC / SETS;
  constexpr int ITER = C * (NC / 8) / NTS;
  const int k0 = tix / (NC / 8), c0_ = (tix % (NC / 8)) * 8, sw0 = sw(k0, c0_);
  auto issue = [&](int j, int st) {
    half *a = Wa(st) + sw0, *b = Wb(st) + sw0;
    const half* base = W1t + ((size_t)(j * NC / 32) * C + k0) * 32 + (j * NC) % 32 + c0_;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const half* src = base + (size_t)it * (NTS / (NC / 8)) * 32;
      const int off = it * (NTS / (NC / 8)) * NC;
      cpAsync16(a + off, src, true);
      cpAsync16(b + off, src + (size_t)C * I, true);
    }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                  lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const size_t r0 = row0 + rw * 16 + g, r1 = r0 + 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    const half *a = Wa(st), *b = Wb(st);
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fa[4], fb[4];
      ldsm4t(fa, a + sw(ks * 16 + kl, cl));
      ldsm4t(fb, b + sw(ks * 16 + kl, cl));
      mma16816(ha[0], xa[ks], fa[0], fa[1]); mma16816(ha[1], xa[ks], fa[2], fa[3]);
      mma16816(hb[0], xa[ks], fb[0], fb[1]); mma16816(hb[1], xa[ks], fb[2], fb[3]);
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      auto gate = [&](int e) { float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
      const int c = j * NC + nt * 8 + tig * 2;
      if constexpr (std::is_same_v<TG, half>) {
        if (r0 < rows) { *reinterpret_cast<uint32_t*>(gated + r0 * I + c) = pack2(gate(0), gate(1)); }
        if (r1 < rows) { *reinterpret_cast<uint32_t*>(gated + r1 * I + c) = pack2(gate(2), gate(3)); }
      } else {
        if (r0 < rows) { *reinterpret_cast<__nv_bfloat162*>(gated + r0 * I + c) = __floats2bfloat162_rn(gate(0), gate(1)); }
        if (r1 < rows) { *reinterpret_cast<__nv_bfloat162*>(gated + r1 * I + c) = __floats2bfloat162_rn(gate(2), gate(3)); }
      }
    }
  }
}
// transitionUpK's weights as it streams them (see tileColumns): 2 C I halves, each half's
// 32-column tiles [C][32] contiguous
inline void tileTransitionUp(const half* W1, int C, int I, half* out) {
  tileColumns(W1, C, 2 * I, 0, I, 32, out);
  tileColumns(W1, C, 2 * I, I, I, 32, out + (size_t)C * I);
}
// transitionUpK's dynamic shared memory: the larger of the LN'd rows and the two weight stages
// (in rounds, Xs shares stage 1 at smem + STAGE while stage 0 is in flight during the prologue)
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
constexpr size_t transitionUpSmem() {
  constexpr size_t stage = (size_t)2 * C * NC * 2, rows = (size_t)16 * WARPS / XROUNDS * (C + 8) * 2;
  if constexpr (XROUNDS > 1) return stage + (rows > stage ? rows : stage);
  else return rows > 2 * stage ? rows : 2 * stage;
}

// The rows one full wave of transitionUpK<C, WARPS> covers - the blocks every multiprocessor holds at
// once, times the multiprocessors, times a block's 16 * WARPS rows - so a caller that chunks its rows can
// chunk in whole waves. A chunk of 32768 rows was 256 blocks on an A100 at two a multiprocessor, 1.19
// waves: two rounds with the second nearly empty, then a 25-block tail at 0.12 waves - five rounds of the
// device where three do (Nsight Compute, ESMFold2 at 262 tokens).
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
size_t transitionUpWaveRows(size_t smem) {
  static LF_TLS size_t rows = [smem] {
    smemAttr((transitionUpK<C, WARPS, NC, XROUNDS>), (int)smem);
    int perSm = 0, dev = 0, sms = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, transitionUpK<C, WARPS, NC, XROUNDS>, 32 * WARPS, smem));
    CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return (size_t)std::max(1, perSm) * sms * 16 * WARPS;
  }();
  return rows;
}
// ...and the largest whole number of those waves inside a budget of rows (at least one wave)
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
size_t transitionUpChunkRows(size_t smem, size_t budgetRows) {
  size_t wave = transitionUpWaveRows<C, WARPS, NC, XROUNDS>(smem);
  return std::max<size_t>(1, budgetRows / wave) * wave;
}

// ---------------------------------------------------------------- the triangle's output side
// RectMap: the kernels' rows as a RECTANGLE of the padded pair space (triangleBlocked's blocks) - rows [i0, i0 + size / J),
// columns [j0, j0 + J), q = (i - i0) J + (j - j0) a row's own index, and every operand and output plane `size` long; J 0:
// the whole padded plane, as before
// T (the input kernel): its rows read the pair TRANSPOSED - row (u, v) takes pair (v, u) - so the
// incoming triangle's operands come out with the contraction's index contiguous, as the outgoing one's do (an FP8 GEMM
// takes only that layout); its t2 rows still land at their own pair's place, where the output kernel reads them
// ab0, ab1: the input kernel's a/b steps [ab0, ab1) alone (triIn256K; -1 all of them)
// stride: the output kernel's product planes' length where it is not `size` (a chunk of a rectangle's rows, its product
// handed from the chunk's first row: sharded.cuh's gate made a chunk at a time)
struct RectMap { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; size_t stride = 0; };
// prod: channel-major [C][Lp][Lp] f32 (the padded contraction's output); t2: the gating linear's raw
// output, [Lp * Lp][C] f16 (triInK's); pair: [L * L][C] f32. A block is 16 WARPS pairs: the product
// tile is staged channel-major (stride R + 1: the per-row reductions read a column, conflict-free), the
// centre norm's statistics taken per row, and each warp's A fragments built straight from the tile,
// normalised on the way; the tile's memory then holds Wout's stages, 32 output columns at a time.
// TT, NC: the tile's type and the output columns a weight stage holds. A float tile at 32 columns is 66.5 KB a
// block (two an SM on an A100); a bf16 tile at 16 is 34 KB (four, the registers' limit) - the product held
// at AF3's activation precision, which is what AF3's own triangle runs in
template <int C, int WARPS, class TT = float, int NC = 32, class TP = float>
__host__ __device__ constexpr size_t triangleOutSmem() {
  constexpr int R = 16 * WARPS;
  constexpr bool VEC = sizeof(TT) == 2 && sizeof(TP) == 2;      // (triangleOutK's 16-byte product loads)
  constexpr size_t tile = (size_t)C * (R + (VEC ? 8 : 0)) * sizeof(TT), stages = (size_t)2 * C * NC * 2 + (size_t)R * (NC + 4) * 4;
  return (tile > stages ? tile : stages) + (VEC ? 2 * (size_t)R * 4 + 2 * (size_t)C * 4 : 0);
}
// The triangle's output gate t2 in memory: f16, or e4m3 (T2 = __nv_fp8_e4m3: ESMFold2's FP8 triangle, half the bytes
// of the [rows, C] gate written by the input kernel and read by the output one). Four channels load as a G4.
template <class T2> using G4 = std::conditional_t<sizeof(T2) == 1, uint32_t, uint2>;
template <class T2> __device__ __forceinline__ void t2St2(T2* p, float x, float y) {
  if constexpr (sizeof(T2) == 1) *reinterpret_cast<__nv_fp8x2_e4m3*>(p) = __nv_fp8x2_e4m3(make_float2(x, y));
  else *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
}
template <class T2> __device__ __forceinline__ void t2Dec4(G4<T2> w, float2& g01, float2& g23) {
  if constexpr (sizeof(T2) == 1) {
    __nv_fp8x2_e4m3 lo, hi; lo.__x = (__nv_fp8x2_storage_t)(w & 0xffffu); hi.__x = (__nv_fp8x2_storage_t)(w >> 16);
    g01 = float2(lo); g23 = float2(hi);
  } else {
    g01 = __half22float2(*reinterpret_cast<half2*>(&w.x)); g23 = __half22float2(*reinterpret_cast<half2*>(&w.y));
  }
}
// TP: the product's type in memory - f32, or bf16 (ESMFold2's: the contraction writes half the bytes and
// this reads half; the tile is bf16 either way)
template <int C, int WARPS, class TT = float, int NC = 32, class TP = float, bool BIAS = false, class PT = float,
          int MINB = (C <= 128 && WARPS == 4 && NC == 16) ? 4 : (C == 256 && WARPS == 4 && NC == 16) ? 3 : (C <= 128 && WARPS == 4) ? 2 : 1,
          class T2 = half>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C <= 128 && WARPS == 4) ? 2 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
triangleOutK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Woutt, const T2* __restrict__ t2,
    float* __restrict__ pair, int L, int Lp, const float* __restrict__ ob = nullptr, RectMap rm = {},
    bool m8tile = false) {   // ob: AF2's output bias; m8tile: Woutt is laid [col][k] by tileRowsM8
  // Woutt: Wout's NC-column tiles (tileColumns), the stages unpadded and swizzled (stageSw)
  // VEC (a 16-bit product into a 16-bit tile - ESMFold2's and protenix2's bf16): the block's rows are the
  // PADDED pair space, so eight consecutive rows are 16 contiguous, aligned bytes of a channel and the tile
  // fills by cp.async - where an unpadded row's product was two bytes a thread (Nsight Compute: long
  // scoreboard 41% of the kernel's stalls, on those loads); a padding row computes and stores nothing
  constexpr bool VEC = sizeof(TT) == 2 && sizeof(TP) == 2;
  static_assert(!VEC || std::is_same_v<TT, TP>, "the tile takes the product's bytes as they are");
  // M8T: the arm Volta's m8n8k4 takes (AF2's pair track: 64 channels, a float product, the output bias). Its
  // tile is laid [col][k] by tileRowsM8, which is why it is a template-level fact and not a runtime one.
  constexpr bool M8T = C == 64 && sizeof(TP) == 4 && BIAS;
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + (VEC ? 8 : 0), KS = C / 16;
  static_assert(VEC || (R & 31) == 0, "the unpadded tile's XOR swizzle permutes 32-row banks");
  constexpr size_t STAGE = (size_t)C * NC * 2;
  constexpr size_t PS = triangleOutSmem<C, WARPS, TT, NC, TP>() - (VEC ? 2 * (size_t)R * 4 + 2 * (size_t)C * 4 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  TT* Ps = (TT*)smem;                                         // [C][LDP], then the weight stages
  float* stat = VEC ? (float*)(smem + PS) : nullptr;          // [R] mean, [R] 1/sd (VEC; !VEC keeps them in registers per warp)
  // the centre norm's scale and offset, staged once for VEC (when !VEC, Ps is 32.0 KB at C=128 so two blocks fit a 64 KB T4 SM)
  float* nsc = VEC ? stat + 2 * R : nullptr;                  // [C] scale, [C] offset
  if constexpr (VEC) {
    for (int c = threadIdx.x; c < C; c += NTH) { nsc[c] = cnScale[c]; nsc[C + c] = cnOffset[c]; }
  }
  auto pIdx = [&](int c, int r) { return c * LDP + (VEC ? r : (r ^ (c & 31))); };
  auto Ws = [&](int s) { return (half*)(smem + s * STAGE); };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t P = (size_t)L * L, plane = rm.J ? rm.size : (size_t)Lp * Lp, stride = rm.J && rm.stride ? rm.stride : plane;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  size_t row0 = (size_t)blockIdx.x * R;
  auto padded = [&](size_t r) { unsigned u = (unsigned)r, i = u / (unsigned)L; return (size_t)i * Lp + (u - i * L); };
  // a row's pair (the unpadded index) and its padded index, in whichever space the rows are
  auto pairAt = [&](size_t row) -> size_t {
    if constexpr (VEC) {
      if (row >= plane) return SIZE_MAX;
      unsigned u = (unsigned)row, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
      return i < (unsigned)L && j < (unsigned)L ? (size_t)i * L + j : SIZE_MAX;
    } else return row < P ? row : SIZE_MAX;
  };
  auto paddedAt = [&](size_t row) -> size_t { if constexpr (VEC) return row; else return padded(row); };
  if constexpr (VEC) {
#pragma unroll
    for (int t0_ = 0; t0_ < C * (R / 8); t0_ += NTH) {
      int t = t0_ + (int)threadIdx.x, c = t / (R / 8), r = (t % (R / 8)) * 8;
      size_t row = row0 + r;
      cpAsync16(Ps + c * LDP + r, prod + (size_t)c * stride + (row < plane ? row : 0), row < plane);
    }
    cpCommit(); cpWait<0>();
  } else {
    static_assert(NTH % R == 0, "a thread keeps one pair of the tile");
    int r = threadIdx.x % R;   // a thread keeps one pair (its padded index computed once) and walks the channels
    size_t row = row0 + r;
    bool live = row < P;
    const TP* src = prod + (live ? padded(row) : 0);
#pragma unroll 32
    for (int c = threadIdx.x / R; c < C; c += NTH / R) Ps[pIdx(c, r)] = TT(live ? (float)src[(size_t)c * stride] : 0.f);
  }
  __syncthreads();
  // the centre norm's mean and 1/sd, a warp a row; at VEC's LDP (R + 8) a warp's reads across one row
  // conflict four ways, so it takes two rows a word (a bf16 pair) - the same sums in the same order, so
  // byte-identical (a thread pair a row reads conflict-free and sums in another order: 0.7% more of the
  // trunk, and a different fold). ESMFold2 trunk 3462 -> 3415 ms at 1,044 tokens, 223.6 -> 220.5 at 261
  auto rowStats = [&](int r, float (&v)[C / 32]) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < C / 32; ++k) s += v[k];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, q = 0.f;
#pragma unroll
    for (int k = 0; k < C / 32; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) { stat[r] = mean; stat[R + r] = rsqrtf(q / C + 1e-5f); }
  };
  int ra = warp * 16 + g, rb = ra + 8;
  float ma = 0.f, ia = 0.f, mb = 0.f, ib = 0.f;
  if constexpr (VEC) {
    for (int r = 2 * warp; r < R; r += 2 * WARPS) {
      float va[C / 32], vb[C / 32];
#pragma unroll
      for (int k = 0; k < C / 32; ++k) {
        uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
        va[k] = (float)reinterpret_cast<const TT*>(&w)[0]; vb[k] = (float)reinterpret_cast<const TT*>(&w)[1];
      }
      rowStats(r, va); rowStats(r + 1, vb);
    }
    __syncthreads();
    ma = stat[ra]; ia = stat[R + ra]; mb = stat[rb]; ib = stat[R + rb];
  } else {
    for (int m = 0; m < 16; ++m) {
      int r = warp * 16 + m;
      float s = 0.f, v[C / 32];
#pragma unroll
      for (int k = 0; k < C / 32; ++k) { int c = lane + 32 * k; v[k] = (float)Ps[pIdx(c, r)]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < C / 32; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + 1e-5f);
      if (g == m) { ma = mean; ia = inv; }
      if (g + 8 == m) { mb = mean; ib = inv; }
    }
  }
  // A fragments of m16n8k16: a0 (row g, k 2tig..+1), a1 (row g+8, ...), a2 (row g, k+8), a3 (row g+8, k+8)
  // (the gate computed here instead of read - sigmoid(LN(pair row) Wg) on a second set of A fragments, the input kernel
  // writing no t2 - was measured on the A100: the input kernel -1% (256 channels) / -17% (128), this one +31% / +41%,
  // the folds +4.7% / +1.4%; not taken)
  // (the centre norm's scale folded into Wout's rows and its offset into an output bias, the tile then read by
  // ldmatrix.trans - four 8x8 matrices an instruction for these 2-byte loads and the scale/offset reads - was measured:
  // -1% of this kernel at 988 tokens in AF3, +3.7% in ESMFold2's 256-channel one; not taken)
  auto nrm = [&](int r, float m, float inv, int k) {
    float sc = VEC ? nsc[k] : __ldg(cnScale + k), of = VEC ? nsc[C + k] : __ldg(cnOffset + k);
    return ((float)Ps[pIdx(k, r)] - m) * inv * sc + of;
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks0 = 0; ks0 < KS; ks0 += 8) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      int ks = ks0 + d, k = ks * 16 + 2 * tig;
      xa[ks][0] = pack2(nrm(ra, ma, ia, k), nrm(ra, ma, ia, k + 1));
      xa[ks][1] = pack2(nrm(rb, mb, ib, k), nrm(rb, mb, ib, k + 1));
      xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
      xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
    }
    if constexpr (C == 512) __syncwarp();
  }
#if LF_M8N8K4
  // Volta's A fragments: a 16-k group of xa (a0 row g, a1 row g+8, a2 row g at k+8, a3 row g+8 at k+8) is
  // four 4-k chunks of m8n8k4, which register of which lane each needs being decided by the DESTINATION's row
  // - so compile-time shuffles, exactly as the D-32 column attention builds Q (flash.cuh). A does not depend
  // on the output chunk, so this happens once.
  uint32_t qm8[M8T ? KS * 4 : 1][2] = {};
  const int mrb8 = (lane >> 2) & 1, Lb8 = ((lane & 3) << 2) | ((lane >> 4) << 4);
  const int dcol8 = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  if constexpr (M8T) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t p4[4] = {xa[ks][0], xa[ks][1], xa[ks][2], xa[ks][3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kb = ks * 4 + j, r = (j >> 1) * 2, ta = (2 * j) & 3, tb = (ta + 1) & 3;
        uint32_t lo = __shfl_sync(~0u, p4[r], Lb8 | ta), hi = __shfl_sync(~0u, p4[r + 1], Lb8 | ta);
        qm8[kb][0] = mrb8 ? hi : lo;
        lo = __shfl_sync(~0u, p4[r], Lb8 | tb); hi = __shfl_sync(~0u, p4[r + 1], Lb8 | tb);
        qm8[kb][1] = mrb8 ? hi : lo;
      }
    }
  }
#endif
  __syncthreads();                                            // Ps is dead from here: the weight stages take it
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  // the m8 tile is already laid out the way its read wants it (tileRowsM8), so its stage copies identically -
  // the piece arithmetic below is the same either way, only this base offset differs. m8tile (the runtime flag that
  // travels with the tile) is part of the test: the staging must follow whichever READER runs, and the reader is
  // chosen by m8tile, not by the compile-time M8T - else a false flag identity-copies into a swizzled read.
  const int sw0 = (LF_M8N8K4 && M8T && m8tile) ? (int)threadIdx.x * 8 : stageSw<NC>(k0, c0_);
  auto stage = [&](int n, int st, auto&& op) {
    half* w = Ws(st) + sw0;
    const half* s = Woutt + ((size_t)n * C + k0) * NC + c0_;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      op(it, w + it * (NTH / (NC / 8)) * NC, s + (size_t)it * (NTH / (NC / 8)) * NC);
    }
  };
  auto issue = [&](int n, int st) { stage(n, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<ITER> next;                // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  issue(0, 0);
  // the output chunk, staged so the gate and the residual go out 16 bytes a thread, a row's 32 columns
  // contiguous (a fragment's own stores are 8 bytes a row, eight rows a warp)
  constexpr int LDO = NC + 4, LPR = 32 / (NC / 4), PER = 16 / LPR;
  static_assert(R * (NC / 4) % NTH == 0, "whole items a thread");
  float* Os = (float*)(smem + 2 * STAGE) + warp * 16 * LDO;
  const int q0_ = (lane % (NC / 4)) * 4;
  size_t pr_[C < 512 ? PER : 1], pad_[C < 512 ? PER : 1];
  if constexpr (C < 512) {
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      int r = warp * 16 + i * LPR + lane / (NC / 4);
      size_t row = row0 + r;
      pr_[i] = pairAt(row);
      pad_[i] = pr_[i] != SIZE_MAX ? paddedAt(row) : 0;
    }
  }
  constexpr int chunks = C / NC;
  for (int n = 0; n < chunks; ++n) {
    int st = n & 1;
#if LF_REG_STAGES
    if (n + 1 < chunks) stage(n + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
#endif
    // the chunk's residual and gate, loaded before its MMAs so they cover the latency (ncu: long scoreboard
    // 39% of the kernel's stalls, on these loads issued after the GEMM)
    float4 pv[C < 512 ? PER : 1]; G4<T2> gv[C < 512 ? PER : 1];
    if constexpr (C < 512) {
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        if (pr_[i] != SIZE_MAX) {
          gv[i] = *reinterpret_cast<const G4<T2>*>(t2 + pad_[i] * C + n * NC + q0_);
          pv[i] = pairLd4<PT>(pair, pr_[i] * C + n * NC + q0_);
        }
      }
    }
#if LF_REG_STAGES
    __syncthreads();
#else
    cpWait<0>();
    __syncthreads();
    if (n + 1 < chunks) issue(n + 1, st ^ 1);
#endif
    const half* w = Ws(st);
    float acc[NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    auto gemmGeneric = [&]() {          // (kept a callable so the m8 arm below replaces it rather than duplicating it)
    if constexpr (C == 512 && N2 == 1) {
      uint32_t f0, f1, f2, f3;
      uint32_t fb[4];
      ldsm4t(fb, w + stageSw<NC>(kl, cl));
      f0 = fb[0]; f1 = fb[1]; f2 = fb[2]; f3 = fb[3];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        mma16816(acc[0], xa[ks], f0, f1);
        if (ks + 1 < KS) {
          ldsm4t(fb, w + stageSw<NC>((ks + 1) * 16 + kl, cl));
          f0 = fb[0]; f1 = fb[1];
        }
        mma16816(acc[1], xa[ks], f2, f3);
        f2 = fb[2]; f3 = fb[3];
      }
    } else {
      uint32_t fb[2][4];
      ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
#pragma unroll
      for (int s = 0; s < STEPS; ++s) {
        const int cur = s & 1, ks = s / N2, n2 = s % N2;
        if (s + 1 < STEPS) {
          const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
          ldsm4t(fb[cur ^ 1], w + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
        }
        mma16816(acc[2 * n2], xa[ks], fb[cur][0], fb[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
      }
    }
    };
#if LF_M8N8K4
    if constexpr (M8T) {
      // m8tile rides WITH the tile: fast.cuh lays Wout [col][k] and passes the flag down, so this arm and the prepack
      // cannot disagree. (A runtime flag and not a compile-time one, because the host took the old [k][NC] tile through
      // the wtIn path while this arm read [col][k]: the fold came out 0.24 A off with pLDDT +0.21 - wrong, not better.)
      if (m8tile) {
        // B out of the [col][k] stage: a lane holds one output column (dcol8, two lanes a column - the m8n8k4
        // operand's redundancy) and reads its four contiguous k as one 8-byte word. D comes back as a 16x16 grid
        // per 16-column group, so NC 32 is two accumulators, retiled onto the m16n8k16 layout afterwards.
        float d8[NC / 16][8] = {};
#pragma unroll
        for (int n2 = 0; n2 < NC / 16; ++n2) {
          const int col = dcol8 + 16 * n2;
#pragma unroll
          for (int kb = 0; kb < KS * 4; ++kb) {
            const uint2 bb = *reinterpret_cast<const uint2*>(w + (size_t)col * C + (((kb ^ ((col >> 2) & 3)) << 2)));
            mmaM8N8K4(d8[n2], qm8[kb][0], qm8[kb][1], bb.x, bb.y);
          }
        }
#pragma unroll
        for (int n2 = 0; n2 < NC / 16; ++n2) { m8Retile(d8[n2], 0, acc[2 * n2]); m8Retile(d8[n2], 1, acc[2 * n2 + 1]); }
      } else {
        gemmGeneric();
      }
    } else {
      gemmGeneric();
    }
#else
    gemmGeneric();
#endif
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      int c = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + c) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    int c = n * NC + q0_;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      size_t row = row0 + warp * 16 + i * LPR + lane / (NC / 4);
      size_t pr = C < 512 ? pr_[i] : pairAt(row);
      if (pr == SIZE_MAX) continue;
      int rl = i * LPR + lane / (NC / 4);
      float4 o = *reinterpret_cast<const float4*>(Os + rl * LDO + q0_);
      G4<T2> gw = C < 512 ? gv[i] : *reinterpret_cast<const G4<T2>*>(t2 + paddedAt(row) * C + c);
      float2 g01, g23; t2Dec4<T2>(gw, g01, g23);
      float4 v = C < 512 ? pv[i] : pairLd4<PT>(pair, pr * C + c);
      if constexpr (BIAS) {
        float4 b4 = *reinterpret_cast<const float4*>(ob + c);
        o.x += b4.x; o.y += b4.y; o.z += b4.z; o.w += b4.w;
      }
      v.x += o.x * sigmH(g01.x); v.y += o.y * sigmH(g01.y); v.z += o.z * sigmH(g23.x); v.w += o.w * sigmH(g23.y);
      pairSt4<PT>(pair, pr * C + c, v);
    }
    __syncwarp();
#if LF_REG_STAGES
    if (n + 1 < chunks) stage(n + 1, st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
#endif
  }
}

// ---------------------------------------------------------------- the triangle's input side
// af3's triInK, re-laid for 256 channels: at its 32-column steps the weight stages (82 KB) sit
// beside the LN'd rows (68 KB), one block an SM. Here the steps are 16 columns and the stages take the
// rows' memory once they are A fragments, so a block is the rows' 68 KB and two fit an SM.
// Output as triInK's: a, b channel-major padded planes (interleaved split, masked), t2 the gating
// linear's raw output over the padded rows.
// TA: a and b's type - f16, or bf16 so the contraction can write a bf16 product (an f16 one overflows)

// its dynamic shared memory: the LN'd rows, or the two weight stages and the a/b/t2 staging after them;
// in ROUNDS (xrounds > 1), one round's 16 * warps / xrounds rows share smem + 2 * STAGE with Ta/Tb/Ys
// (Xs is consumed during the prologue's round loop before the main step loop ever writes Ta/Tb/Ys),
// keeping triIn256Smem(256, 16, 8) at 49,664 B (<= 64 KB on T4 sm_75, and 2 blocks/SM in 100 KB on sm_89/sm_120)
template <class TA = half> constexpr size_t triIn256Smem(int C, int warps, int xrounds = 1, int mt = 1) {
  size_t stage = (size_t)2 * C * 16 * 2;
  size_t rows = (size_t)16 * (warps * mt / xrounds) * (C + 8) * 2;
  size_t ab = (size_t)2 * 8 * (16 * warps * mt + 8) * sizeof(TA), t2s = (size_t)warps * 16 * 32 * 2;
  size_t tail = ab > t2s ? ab : t2s;
  if (mt > 1 && xrounds == mt) {
    size_t pro = stage + rows, main = 2 * stage + tail;
    return pro > main ? pro : main;
  }
  size_t stages = 2 * stage + (xrounds > 1 && rows > tail ? rows : tail);
  return xrounds == 1 && rows > stages ? rows : stages;
}
// Wt: tileTriIn's layout at 16 columns a tile
// XROUNDS > 1: the block's rows LayerNorm'd a round at a time into a buffer of their own, each round's warps
// taking their fragments from it before the next - so a block of 16 warps needs one round's rows, not all of
// them, beside its stages. On a T4 (64 KB an SM) the 4-warp form held a whole SM for 4 warps; this holds it
// for 16. Every row is normed exactly as before (lnRowsToShared's per-row arithmetic), so byte-identical.
// BIAS: AlphaFold 2's projections carry biases (triInK's layout: [4C, projection | gate in Wpg's order][C, the
// gating linear's]); without it the kernel is the one AF3's lineage and ESMFold2 run
// MT: a warp's row tiles of 16 (its LN'd rows held as MT tiles of A fragments): each weight fragment read from
// shared memory then feeds MT MMAs where it fed one - the kernel was shared-memory bound (Nsight Compute at 988
// tokens: the LSU's shared wavefronts 68% of peak, the tensor pipe 57%). Each output's k order is unchanged.
template <int C, int WARPS, class TA = half, int XROUNDS = 1, bool BIAS = false, class PT = float, int MT = 1,
          int MINB = ((C == 128 && WARPS == 4 && MT == 2) || (C == 256 && WARPS == 4 && XROUNDS == 1 && MT == 1)) ? 4
                   : (C == 256 && WARPS == 8 && XROUNDS == 1 && MT == 1) ? 2 : 1,
          class T2 = half>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, fitBlocks((C == 128 && WARPS == 4 && MT == 2) ? 2 : 1, triIn256Smem<TA>(C, WARPS, XROUNDS, MT)))
#else
__global__ void __launch_bounds__(WARPS * 32, fitBlocks(MINB, triIn256Smem<TA>(C, WARPS, XROUNDS, MT)))
#endif
triIn256K(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wt,
    TA* __restrict__ a, TA* __restrict__ b, T2* __restrict__ t2, int n, int np, size_t cs,
    const float* __restrict__ bias = nullptr, RectMap rm = {}, bool m8tile = false) {   // m8tile: Wt is [col][k]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
  // [rm.ab0, rm.ab1): the a/b steps (8 channels each) this launch makes - a and b written at their channels' places, so
  // a caller holding a few channels hands planes based that many channels back (sharded.cuh's rounds); -1, all of them
  // mask: null for every pair real (ESMFold2's sharded trunk: a whole pair of ones is 1.1 GB a rank at 16,549 tokens)
  // rm: a rectangle's rows (RectMap), its planes `size` long; a null a, b or t2 is not written (the blocks' passes each
  // want one operand)
  // the weight stage is unpadded, [k][NC], its two 16-byte halves swapped on rows with bit 2 of k set
  // (sw): the padded 48-byte rows kept ldmatrix conflict-free but serialised the cp.async writes ~6.7x
  // (ncu: 40% of the kernel's shared wavefronts excessive, all of them those four LDGSTS); swizzled,
  // both are conflict-free - 87.9 -> 84.7 ms of ESMFold2's 5CAJ trunk, byte-identical
  static_assert(MT == 1 || XROUNDS == 1 || XROUNDS == MT, "row tiles a warp, or rounds");
  constexpr int NC = 16, CH = NC / 2, R = 16 * WARPS * MT, NTH = 32 * WARPS, LDX = C + 8, LDW = NC, KS = C / 16, LDT = R + 8;
  // M8T: the arm Volta's m8n8k4 takes - AF2's 64-channel half-weight projection with its biases. Its weights are
  // laid [col][k] per stage by tileTriInM8, and m8tile (a runtime flag that travels with the tile) says so.
  constexpr bool M8T = C == 64 && sizeof(TA) == 2 && BIAS;
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  constexpr size_t STAGE = (size_t)2 * C * LDW * 2;
  // (the stages and the a/b staging take the rows' memory once the rows are fragments: the launch gives the
  // larger of the two - at 8 warps the rows, at 4 the stages, triIn256Smem)
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  // (a t2 row's place: its own pair's padded row - transposed under rm.T)
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr; return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = XROUNDS == 1 ? (half*)smem : (MT > 1 && XROUNDS == MT) ? (half*)(smem + STAGE) : (half*)(smem + 2 * STAGE);
  auto W0 = [&](int s) { return (half*)(smem + s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * LDW; };
  TA* Ta = (TA*)(smem + 2 * STAGE);
  TA* Tb = Ta + CH * LDT;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  // the gating linear's steps take TWO of its tiles, one a stage (w1 idles there otherwise): four accumulator
  // chains a step where they had two, and half the steps (ncu had the kernel waiting on its MMA chains)
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);                          // (no t2: the gating linear skipped)
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };   // (the weight tiles' step)
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  // the m8 tile is already laid out the way its read wants it (tileTriInM8), so its stage copies identically - and
  // m8tile rides the test for the same reason as triOut256K's: the reader is chosen by the runtime flag, so the
  // staging has to be too
  const int sw0 = (LF_M8N8K4 && M8T && m8tile) ? (int)threadIdx.x * 8 : sw(k0, c0_);
  // step j's two weight tiles, each 16-byte piece handed to op(index, its place in stage st, its source)
  auto stage = [&](int j, int st, auto&& op) {
    half *w0 = W0(st) + sw0, *w1 = W1(st) + sw0;
    const half* base = j < abSteps ? Wt + ((size_t)j * C + k0) * NC + c0_
                                   : Wt + ((size_t)(abSteps + 2 * (j - abSteps)) * C + k0) * NC + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < abSteps ? (size_t)2 * C * C : (size_t)C * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      int off = it * (NTH / (NC / 8)) * NC;
      const half* src = base + off;
      op(2 * it, w0 + off, src);
      op(2 * it + 1, w1 + off, src + w1Off);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<2 * ITER> next;            // (sm_75: the next step's tiles held in registers across this step's MMAs)
#endif
  uint32_t xa[MT][KS][4];
  if constexpr (XROUNDS == 1) {
    lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm4(xa[mt][ks], Xs + ((warp * MT + mt) * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    }
    __syncthreads();                    // every warp has its fragments: the stages take the rows' memory
    issue(stepOf(0), 0);
  } else if constexpr (MT > 1 && XROUNDS == MT) {
    constexpr int XR = 16 * WARPS;
    issue(stepOf(0), 0);                // stage 0 sits at smem[0 .. STAGE); Xs sits at smem + STAGE (25.0 KB total at C=128)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lnRowsToShared<C, XR, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + ((r >> 4) * MT + mt) * 16 + (r & 15)); }, lnScale, lnOffset, Xs, LDX, warp, lane);
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm4(xa[mt][ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
      __syncthreads();                  // the round's fragments are in registers: the next round or stage 1 takes Xs
    }
  } else {
    static_assert(R % XROUNDS == 0 && (R / XROUNDS) % 16 == 0 && (R / XROUNDS) % WARPS == 0, "whole warps' rows a round");
    constexpr int XR = R / XROUNDS;
    issue(stepOf(0), 0);                // (the stages have memory of their own here)
#pragma unroll 1
    for (int rd = 0; rd < XROUNDS; ++rd) {
      lnRowsToShared<C, XR, WARPS, PT, false, 1>(pair, [&](int r) { return pairOf(row0 + rd * XR + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
      __syncthreads();
      if (warp * 16 / XR == rd) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldsm4(xa[0][ks], Xs + (warp * 16 - rd * XR + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
      }
      __syncthreads();                  // the round's warps have their fragments: the next round's rows go there
    }
  }
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f; m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    bool gating = j >= abSteps;
#if LF_REG_STAGES
    if (it + 1 < steps) stage(stepOf(it + 1), st ^ 1, [&](int i, half*, const half* s) { next.load(i, s); });
#endif
#if LF_REG_STAGES
    __syncthreads();
#else
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
#endif
    const half *w0 = W0(st), *w1 = W1(st);
    float p[MT][NC / 8][4] = {}, q[MT][NC / 8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    // each k step's weight fragment loaded ahead of the previous half-step's MMAs (8 regs instead of 16,
    // keeping 4-warp MT=2 at C=128 and 16-warp XROUNDS=8 at C=256 inside 128 registers); each sum's k order unchanged
    auto gemmGeneric16 = [&]() {
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + sw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + sw(ks * 16 + kl, cl));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma16816(p[mt][0], xa[mt][ks], f0[0], f0[1]); mma16816(p[mt][1], xa[mt][ks], f0[2], f0[3]); }
      if (ks + 1 < KS) ldsm4t(f0, w0 + sw((ks + 1) * 16 + kl, cl));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma16816(q[mt][0], xa[mt][ks], f1[0], f1[1]); mma16816(q[mt][1], xa[mt][ks], f1[2], f1[3]); }
    }
    };
#if LF_M8N8K4
    if constexpr (M8T) {
      // m8tile rides WITH the tile (fast.cuh's prepack says which layout it wrote), so this arm and the prepack
      // cannot disagree - the lesson the C 64 float arm's 0.24 A was paid for.
      if (m8tile) {
        // BOTH B streams out of their [col][k] stages, one 8-byte read a lane each; A off the 16-k group xa holds,
        // through the same compile-time shuffles the other Volta arms use; each plane is one 16x16 grid that
        // m8Retile puts back on p/q, leaving the epilogue (a/b, and t2's half or e4m3 path) untouched
        float d8p[MT][8] = {}, d8q[MT][8] = {};
        const int mrbq = (lane >> 2) & 1, Lbq = ((lane & 3) << 2) | ((lane >> 4) << 4);
        const int dcolq = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
        const int dqOff = (dcolq >> 2) & 3;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t q4[4][2];
            const uint32_t p4[4] = {xa[mt][ks][0], xa[mt][ks][1], xa[mt][ks][2], xa[mt][ks][3]};
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
              const int r = (jb >> 1) * 2, ta_ = (2 * jb) & 3, tb_ = (ta_ + 1) & 3;
              uint32_t lo = __shfl_sync(~0u, p4[r], Lbq | ta_), hi = __shfl_sync(~0u, p4[r + 1], Lbq | ta_);
              q4[jb][0] = mrbq ? hi : lo;
              lo = __shfl_sync(~0u, p4[r], Lbq | tb_); hi = __shfl_sync(~0u, p4[r + 1], Lbq | tb_);
              q4[jb][1] = mrbq ? hi : lo;
            }
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
              const int kb = ks * 4 + jb, off = (kb ^ dqOff) << 2;
              const uint2 b0 = *reinterpret_cast<const uint2*>(w0 + (size_t)dcolq * C + off);
              mmaM8N8K4(d8p[mt], q4[jb][0], q4[jb][1], b0.x, b0.y);
              const uint2 b1 = *reinterpret_cast<const uint2*>(w1 + (size_t)dcolq * C + off);
              mmaM8N8K4(d8q[mt], q4[jb][0], q4[jb][1], b1.x, b1.y);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          m8Retile(d8p[mt], 0, p[mt][0]); m8Retile(d8p[mt], 1, p[mt][1]);
          m8Retile(d8q[mt], 0, q[mt][0]); m8Retile(d8q[mt], 1, q[mt][1]);
        }
      } else {
        gemmGeneric16();
      }
    } else {
      gemmGeneric16();
    }
#else
    gemmGeneric16();
#endif
    if constexpr (BIAS) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        int col = gating ? 4 * C + 2 * (j - abSteps) * NC + nt * 8 + tig * 2 : j * NC + nt * 8 + tig * 2;
        int qcol = gating ? col + NC : 2 * C + col;          // the second gating tile, or the gate's columns
        float2 bp = __ldg(reinterpret_cast<const float2*>(bias + col));
        float2 bq = __ldg(reinterpret_cast<const float2*>(bias + qcol));
        float b0 = bp.x, b1 = bp.y, g0 = bq.x, g1 = bq.y;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          p[mt][nt][0] += b0; p[mt][nt][1] += b1; p[mt][nt][2] += b0; p[mt][nt][3] += b1;
          q[mt][nt][0] += g0; q[mt][nt][1] += g1; q[mt][nt][2] += g0; q[mt][nt][3] += g1;
        }
      }
    }
    if (gating) {
      int c0 = 2 * (j - abSteps) * NC;                         // p the first tile's columns, q the second's
      if (!rm.T) {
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
            if constexpr (sizeof(T2) == 1) {         // (eight staged halves to eight e4m3: one 8-byte store)
              if (qa < pp) {
                const half2* y2 = reinterpret_cast<const half2*>(Ys + r * 32 + csw);
                __nv_fp8x2_e4m3 e[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) e[k] = __nv_fp8x2_e4m3(__half22float2(y2[k]));
                *reinterpret_cast<uint2*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint2*>(e);
              }
            } else {
              if (qa < pp) *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            int c = c0 + nt * 8 + tig * 2;
            unsigned qa = row0 + lr0, qb = row0 + lr1;
            if (!t2) continue;
            size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St2<T2>(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St2<T2>(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St2<T2>(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St2<T2>(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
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
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        int ch = ch0 + it_ * (NTH / (R / 8));
        unsigned row = row0 + r8;
        if (row < cs) {
          size_t at = (size_t)(j * CH + ch) * cs + row;
          // (8 rows: 16 bytes of a 16-bit operand, 8 of an FP8 one)
          using V8 = std::conditional_t<sizeof(TA) == 1, uint2, uint4>;
          if (a) *reinterpret_cast<V8*>(a + at) = *reinterpret_cast<const V8*>(Ta + ch * LDT + r8);
          if (b) *reinterpret_cast<V8*>(b + at) = *reinterpret_cast<const V8*>(Tb + ch * LDT + r8);
        }
      }
    }
#if LF_REG_STAGES
    if (it + 1 < steps) stage(stepOf(it + 1), st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });   // (stage st^1 was
    __syncthreads();
#endif                                                                         // last read before this step's barrier)
  }
}

// The triangle's input kernel for a SMALL pair, where the card is idle and a call is one block's latency (68 residues:
// 81 blocks on 108 SMs, each warp stalled three cycles in four on its own chain of MMAs): a block is RW row tiles of
// 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of them (16 / SETS rows a warp), then set k takes the
// weight's steps k, k + SETS, ... through stages of its own, so a warp's chain is 20 / SETS steps where it was 20.
// triIn256K's weight tiles, outputs and arithmetic (C 128, the whole plane; bias: AF2's, or none).
// its shared memory: each set's first stage, then a region that is the rows until they are fragments and after that
// each set's second stage and the a/b and t2 staging
template <int C, int RW, int SETS, class TA> __host__ __device__ constexpr size_t triInSTail() {
  return (size_t)SETS * 2 * 8 * (16 * RW + 8) * sizeof(TA) + (size_t)RW * SETS * 16 * 32 * 2;
}
template <int C, int RW, int SETS, class TA> __host__ __device__ constexpr size_t triInSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, stage = (size_t)2 * C * 16 * 2, late = SETS * stage + triInSTail<C, RW, SETS, TA>();
  return SETS * stage + (rows > late ? rows : late);
}
template <int C, int RW, int SETS, class TA, class PT, bool BIAS = false>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
triInSK(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wt,
    TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2, int n, int np, size_t cs,
    const float* __restrict__ bias) {
  constexpr int NC = 16, CH = NC / 2, WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, NTS = 32 * RW, LDX = C + 8, LDW = NC, KS = C / 16, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * C * LDW * 2, XB = (size_t)R * LDX * 2, TB = (size_t)2 * CH * LDT * sizeof(TA);
  constexpr int abSteps = C / CH, allSteps = abSteps + C / NC / 2, steps = allSteps / SETS;
  static_assert(allSteps % SETS == 0 && abSteps % SETS == 0, "the sets reach the gating linear's steps together");
  static_assert((C * (NC / 8)) % NTS == 0 && R % WARPS == 0, "whole pieces a thread, whole rows a warp");
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  const unsigned pp = (unsigned)np * (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned i = q / (unsigned)np, j = q - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)(smem + SETS * STAGE);
  auto W0 = [&](int s) { return (half*)(smem + (s * SETS + set) * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * LDW; };
  unsigned char* tail = smem + 2 * SETS * STAGE;
  TA* Ta = (TA*)(tail + set * TB);
  TA* Tb = Ta + CH * LDT;
  half* Ys = (half*)(tail + SETS * TB) + warp * 16 * 32;
  const unsigned row0 = blockIdx.x * R;
  constexpr int ITER = C * (NC / 8) / NTS;
  const int k0 = tix / (NC / 8), c0_ = (tix % (NC / 8)) * 8, swk = sw(k0, c0_);
  auto issue = [&](int j, int st) {
    half *w0 = W0(st) + swk, *w1 = W1(st) + swk;
    const half* base = j < abSteps ? Wt + ((size_t)j * C + k0) * NC + c0_
                                   : Wt + ((size_t)(abSteps + 2 * (j - abSteps)) * C + k0) * NC + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < abSteps ? (size_t)2 * C * C : (size_t)C * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      int off = it * (NTS / (NC / 8)) * NC;
      cpAsync16(w0 + off, base + off, true);
      cpAsync16(w1 + off, base + off + w1Off, true);
    }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  const int lr0 = rw * 16 + g, lr1 = lr0 + 8;
  const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  const float m0 = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f, m1 = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  const int ch0 = tix / (R / 8), r8 = (tix % (R / 8)) * 8;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    const half *w0 = W0(st), *w1 = W1(st);
    float p[NC / 8][4] = {}, q[NC / 8][4] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + sw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + sw(ks * 16 + kl, cl));
      mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) { ldsm4t(f0, w0 + sw((ks + 1) * 16 + kl, cl)); }
      mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      int col = gating ? 4 * C + 2 * (j - abSteps) * NC + nt * 8 + tig * 2 : j * NC + nt * 8 + tig * 2;
      int qcol = gating ? col + NC : 2 * C + col;
      if constexpr (BIAS) {
        float2 bp = __ldg(reinterpret_cast<const float2*>(bias + col));
        float2 bq = __ldg(reinterpret_cast<const float2*>(bias + qcol));
        p[nt][0] += bp.x; p[nt][1] += bp.y; p[nt][2] += bp.x; p[nt][3] += bp.y;
        q[nt][0] += bq.x; q[nt][1] += bq.y; q[nt][2] += bq.x; q[nt][3] += bq.y;
      }
    }
    if (gating) {
      int c0 = 2 * (j - abSteps) * NC;                         // p the first tile's columns, q the second's
      const int sy = (g >> 1) & 3;
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        int c8p = (nt ^ sy) * 8 + tig * 2, c8q = ((nt + 2) ^ sy) * 8 + tig * 2;
        *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[nt][0], p[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[nt][2], p[nt][3]);
        *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[nt][0], q[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[nt][2], q[nt][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int r = i * 8 + g, c = tig * 8, csw = (tig ^ sy) * 8;
        unsigned qa = row0 + rw * 16 + r;
        if (qa < pp) { *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw); }
      }
      __syncwarp();
    } else {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = TA(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = TA(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = TA(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = TA(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (tix < CH * (R / 8)) {
        unsigned row = row0 + r8;
        if (row < cs) {
          size_t at = (size_t)(j * CH + ch0) * cs + row;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
        }
      }
    }
  }
}

// The triangle's output kernel for a small pair at ANY width, the weight streamed: triOutSK holds Wout whole (35 KB at
// 128 channels; 135 KB at 256, ESMFold2's). A block is RW row tiles of 16 and SETS sets of RW warps: the product tile
// centre-normed once by all of them into A fragments, then set k streams Wout's 16-column tiles k, k + SETS, ... through
// stages of its own and finishes each tile's columns (gate, residual) itself. Unbiased; a 16-bit product, the padded plane.
template <int C, int RW, int SETS, class TP> __host__ __device__ constexpr size_t triOutWSmem() {
  const size_t stage = (size_t)C * 16 * 2, early = (size_t)C * (16 * RW + 16 / sizeof(TP)) * sizeof(TP) + (size_t)16 * RW * (C + 8) * 2 + (size_t)2 * C * 4,
               late = SETS * stage + (size_t)RW * SETS * 16 * 20 * 4;
  return SETS * stage + (early > late ? early : late);
}
template <int C, int RW, int SETS, class TP, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1) triOutWK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Woutt, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs) {
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP), NC = 16, WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, NTS = 32 * RW, LDP = R + PV, LDX = C + 8, KS = C / 16;
  constexpr int TPR = NTH / R, CPT = C / TPR, steps = C / NC / SETS;
  constexpr size_t STAGE = (size_t)C * NC * 2;
  static_assert(sizeof(TP) == 2 && (C / NC) % SETS == 0 && CPT % 8 == 0 && (C * (NC / 8)) % NTS == 0 && (C * (R / PV)) % NTH == 0, "whole pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* B = smem + SETS * STAGE;
  TP* Ps = (TP*)B;                                                  // [C][LDP]
  half* Xs = (half*)(B + (size_t)C * LDP * sizeof(TP));             // [R][LDX]
  float* Ns = (float*)(Xs + R * LDX);                               // [2][C]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  auto Wst = [&](int s) { return (half*)((s ? B : smem) + set * STAGE); };
  float* Ys = (float*)(B + SETS * STAGE) + warp * 16 * 20;
  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  const size_t tile = blockIdx.x;
  const int k0 = tix / (NC / 8), c0 = (tix % (NC / 8)) * 8;
  auto issue = [&](int j, int st) {
    half* w = Wst(st);
#pragma unroll
    for (int it = 0; it < C * (NC / 8) / NTS; ++it) {
      const int k = k0 + it * (NTS / (NC / 8));
      cpAsync16(w + stageSw<NC>(k, c0), Woutt + ((size_t)j * C + k) * NC + c0, true);
    }
    cpCommit();
  };
  issue(set, 0);
  {
    const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
    const size_t row = tile * R + r0_p;
    const bool ok = row < cs;
    const TP* srcBase = prod + (ok ? row : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      const int c = c0_p + it * (NTH / (R / PV));
      cpAsync16(Ps + c * LDP + r0_p, srcBase + (size_t)c * cs, ok);
    }
    cpCommit();
  }
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  cpWait<0>();
  __syncthreads();
  {
    const int r = threadIdx.x / TPR, cb = ((int)threadIdx.x % TPR) * CPT;
    float s = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { s += (float)Ps[c * LDP + r]; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { s += __shfl_xor_sync(~0u, s, o); }
    const float mean = s / C;
    float q = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { const float d = (float)Ps[c * LDP + r] - mean; q += d * d; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { q += __shfl_xor_sync(~0u, q, o); }
    const float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
    for (int cc = cb; cc < cb + CPT; cc += 8) {
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = cc + 2 * e;
        w[e] = pack2(((float)Ps[c * LDP + r] - mean) * inv * Ns[c] + Ns[C + c],
                     ((float)Ps[(c + 1) * LDP + r] - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
      }
      *reinterpret_cast<uint4*>(Xs + r * LDX + cc) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
  __syncthreads();
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + cl); }
  // a tile's 16 columns of the warp's 16 rows, as the epilogue takes them: piece i - rows i * 8 + lane / 4, four columns
  const int er = lane >> 2, ec4 = (lane & 3) * 4;
  size_t pe[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) { pe[i] = pairOf(tile * R + rw * 16 + i * 8 + er); }
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1, ec = j * NC + ec4;
    float4 pv[2]; uint2 gv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (pe[i] != SIZE_MAX) {
        pv[i] = pairLd4<PT>(pair, pe[i] * C + ec);
        gv[i] = *reinterpret_cast<const uint2*>(t2 + (tile * R + rw * 16 + i * 8 + er) * C + ec);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    const half* w = Wst(st);
    float acc[2][4] = {};
    {
      uint32_t f[2][4];
      ldsm4t(f[0], w + stageSw<NC>(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], w + stageSw<NC>((ks + 1) * 16 + kl, cl)); }
        mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * 20 + c) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * 20 + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (pe[i] == SIZE_MAX) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + (i * 8 + er) * 20 + ec4);
      float4 v = pv[i];
      const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].x));
      const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].y));
      v.x += a4.x * sigmH(g01.x); v.y += a4.y * sigmH(g01.y);
      v.z += a4.z * sigmH(g23.x); v.w += a4.w * sigmH(g23.y);
      pairSt4<PT>(pair, pe[i] * C + ec, v);
    }
    __syncwarp();
  }
}

// Volta's m8n8k4 takes its B operand as four CONTIGUOUS k of one output column, which a [k][NC] tile cannot
// give (four rows, a stride apart) - so on a V100 the output projection's weights are laid [col][k] per
// stage instead, the 4-k groups XOR'd by the column so that a lane's 8-byte read does not land whole on one
// bank pair. The stage then copies the chunk identically (no swizzle at staging, unlike stageSw's [k][NC])
// and the kernel's read is one uint2 a fragment.
// (The alternative - four ld.shared.u16 out of the [k][NC] tile - costs what the emulated ldmatrix costs,
// 4 shuffles + 4 loads per four fragments: a wash, which is not what this port is for.)
__global__ void tileRowsM8K(const half* __restrict__ W, int K, int col0, int cols, int NC, int ld,
                            half* __restrict__ out) {
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;      // one (stage, column, 4-k group)
  if (e >= (size_t)K * cols) return;
  const int kb = (int)((e % (size_t)K) >> 2);
  const size_t rest = e / (size_t)K;
  const int col = (int)(rest % (size_t)cols), colL = col % NC, n = col / NC;
  // the destination group: a stage is [column][k], its k read four at a time, the group XOR'd by the column
  half* d = out + (size_t)n * K * NC + (size_t)colL * K + (((kb ^ ((colL >> 2) & 3)) << 2));
  const half* s = W + (size_t)(4 * kb) * ld + col0 + col;
  d[0] = s[0]; d[1] = s[ld]; d[2] = s[2 * ld]; d[3] = s[3 * ld];
}
inline void tileRowsM8(const half* W, int K, int ld, int col0, int cols, int NC, half* out) {
  size_t n4 = (size_t)K * cols / 4;
  tileRowsM8K<<<(unsigned)((n4 + 255) / 256), 256, 0, STREAM>>>(W, K, col0, cols, NC, ld, out);
}

inline const half* triangleOutTiles(const half* Wout, int C, int NC, bool m8 = false) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  const int key = NC | (m8 ? 0x100 : 0);          // the m8 layout is a different tile of the same bytes
  auto it = tiles.find({Wout, key});
  if (it != tiles.end()) return it->second;
  size_t n = ((size_t)C * C + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  if (m8) tileRowsM8(Wout, C, C, 0, C, NC, out);
  else tileColumns(Wout, C, C, 0, C, NC, out);
  return tiles[{Wout, key}] = out;
}

// the triangle's output side, launched: the bf16 tile at 16-column stages (the float tile's arm removed in 40aeaf6)
// NCO: the output columns a weight stage holds on the bf16 tile's unbiased form (the last block): 16, or 32 (half the
// stage barriers for twice the stage bytes - a card's choice, ef2/src/trunk.cuh)
template <int C, int WARPS, class TP = float, class T2 = half, int NCO = 16>
void triangleOutRun(const TP* prod, const float* sc, const float* of, const half* Wout, const T2* t2, float* pair,
                    int L, int Lp, const float* ob = nullptr, RectMap rm = {}, const half* wtIn = nullptr, bool tc = true,
                    bool wtM8 = false) {   // wtM8: the wtIn tile is the m8 [col][k] layout (fast.cuh's prepack says so)
  // (a B200: pair_tc5.cuh; tc false: the mma.sync forms there too - test_pair_tc5 compares the two)
  if constexpr (C == 128 && std::is_same_v<TP, __nv_bfloat16> && std::is_same_v<T2, half>)
    if (tc && !rm.J && !wtIn && ptc::triOutTcRun(PAIR16, prod, sc, of, Wout, t2, pair, L, Lp, ob)) return;
  if constexpr (!std::is_same_v<T2, half>)          // (an e4m3 gate: the bf16 tile's forms, below, alone take one)
    if (sizeof(TP) != 2) { fprintf(stderr, "triangleOutRun: an e4m3 gate wants the bf16 tile and product\n"); lfExit(1); }
  if (rm.J && sizeof(TP) != 2) { fprintf(stderr, "triangleOutRun: a rectangle wants the bf16 product and tile\n"); lfExit(1); }
  constexpr int R = 16 * WARPS;
  size_t P = (size_t)L * L;
  // Volta: triangleOutK's m8 arm reads the tile lane a column of, so the tile is laid [col][k] (tileRowsM8).
  // Only the C 64 float+bias arm takes it (that is AF2's pair track); every other shape keeps tileColumns.
  // The flag is decided once and then travels WITH the tile: a wtIn tile came from fast.cuh's prepack, which knows
  // which layout it wrote, and the kernel is told the same bool. (It used to be "compile-time in the kernel,
  // !wtIn on the host", and AF2 passes wtIn - so the two disagreed and the fold was 0.24 A wrong.)
  constexpr bool M8T = C == 64 && sizeof(TP) == 4;
  const bool m8t = M8T && ob != nullptr && m8Runnable() && (wtIn ? wtM8 : true);
  const half* wt = wtIn ? wtIn : triangleOutTiles(Wout, C, ob && sizeof(TP) == 4 ? 32 : 16, m8t);
  if constexpr (C <= 128) {
    if (ob) {
      // AF2's output bias - and its f32 product kept f32 in the tile, as AF2's own kernels keep it (the bf16 tile
      // read the triangle's update 2e-3 off theirs; a float tile at 128 channels is ~34 KB, inside a T4)
      if constexpr (sizeof(TP) == 4 && !std::is_same_v<T2, half>) { fprintf(stderr, "triangleOutRun: an e4m3 gate wants the bf16 product\n"); lfExit(1); }
      else if constexpr (sizeof(TP) == 4) {
        constexpr size_t smem = triangleOutSmem<C, WARPS, float, 32, TP>();
        WITH_PAIR_T(
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((triangleOutK<C, WARPS, float, 32, TP, true, PT>), (int)smem); attr = true; }
          triangleOutK<C, WARPS, float, 32, TP, true, PT><<<(unsigned)((P + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
            prod, sc, of, wt, t2, pair, L, Lp, ob, rm, m8t));
      } else {
        // ...or a bf16 product (AF2's streaming triangle on an A100, as AF3's: its narrow path's product is bf16 too) - the
        // bf16 tile at 16-column stages, the bias in the same epilogue
        // (T2: AF2's e4m3 gate on an FP8 card - fp8pair.cu's triIn8K writes it - decoded as the half one is)
        constexpr size_t smem = triangleOutSmem<C, WARPS, __nv_bfloat16, 16, TP>();
        constexpr bool vec = sizeof(TP) == 2;
        constexpr int MB = WARPS == 4 ? 4 : 1;                       // (the kernel's own default at NC 16, C <= 128)
        size_t rows = rm.J ? rm.size : vec ? (size_t)Lp * Lp : P;
        WITH_PAIR_T(
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((triangleOutK<C, WARPS, __nv_bfloat16, 16, TP, true, PT, MB, T2>), (int)smem); attr = true; }
          triangleOutK<C, WARPS, __nv_bfloat16, 16, TP, true, PT, MB, T2><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
            prod, sc, of, wt, t2, pair, L, Lp, ob, rm));
      }
      return;
    }
  }
  {
    constexpr size_t smem = triangleOutSmem<C, WARPS, __nv_bfloat16, NCO, TP>();
    constexpr bool vec = sizeof(TP) == 2;                       // the padded rows (triangleOutK's VEC)
    constexpr int MB = NCO != 16 ? (C == 256 && WARPS == 4 ? 2 : 1) : (C <= 128 && WARPS == 4) ? 4 : (C == 256 && WARPS == 4) ? 3 : 1;   // (the kernel's own default at NC 16)
    const half* wtG = NCO == 16 ? wt : triangleOutTiles(Wout, C, NCO);
    size_t rows = rm.J ? rm.size : vec ? (size_t)Lp * Lp : P;
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((triangleOutK<C, WARPS, __nv_bfloat16, NCO, TP, false, PT, MB, T2>), (int)smem); attr = true; }
      triangleOutK<C, WARPS, __nv_bfloat16, NCO, TP, false, PT, MB, T2><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(prod, sc, of, wtG, t2, pair, L, Lp, nullptr, rm));
  }
}

// The triangle's input kernel while its 64-row blocks fit the card in ONE wave (triInSK, a bf16 pair's a and b at 128
// channels): four warp sets a block where every block has an SM to itself (to 83 residues on an A100), two sets where
// an SM holds three (to 144). false: not taken - past that the streaming kernels. A100, the fold: 68 residues
// 55.0 -> 52.8 ms, 88 70.2 -> 63.7, 112 77.7 -> 71.4, 128 92.3 -> 88.3, 144 104.1 -> 100.8. (128-row blocks of two
// sets lose to both: 128 residues 94.2, 160 118.8 against the streaming kernel's 116.8.)
inline bool triInSets(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt,
                      __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int L, int Lp, size_t plane, const float* bias) {
  using B = __nv_bfloat16;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static const int perSm = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return n; }();
  if (!smallSetsCard()) return false;
  const size_t nb64 = (plane + 63) / 64;
  const size_t s44 = triInSSmem<128, 4, 4, B>(), s42 = triInSSmem<128, 4, 2, B>();
  const auto seats = [&](size_t smem) { return (size_t)sms * ((size_t)perSm / (smem + 1024)); };
#define TRI_IN_SETS(RW, SETS, smem, nb) \
  WITH_PAIR_T( \
    if (bias) { \
      static LF_TLS bool attr = false; \
      if (!attr) { smemAttr((triInSK<128, RW, SETS, B, PT, true>), (int)(smem)); attr = true; } \
      triInSK<128, RW, SETS, B, PT, true><<<(unsigned)(nb), 32 * RW * SETS, smem, STREAM>>>(pair, mask, lnS, lnO, wt, a, b, t2, L, Lp, plane, bias); \
    } else { \
      static LF_TLS bool attr = false; \
      if (!attr) { smemAttr((triInSK<128, RW, SETS, B, PT, false>), (int)(smem)); attr = true; } \
      triInSK<128, RW, SETS, B, PT, false><<<(unsigned)(nb), 32 * RW * SETS, smem, STREAM>>>(pair, mask, lnS, lnO, wt, a, b, t2, L, Lp, plane, bias); \
    })
  if (nb64 <= (size_t)sms && fitsSmem(s44)) { TRI_IN_SETS(4, 4, s44, nb64); return true; }
  if (nb64 <= seats(s42)) { TRI_IN_SETS(4, 2, s42, nb64); return true; }
#undef TRI_IN_SETS
  return false;
}

// The triangle's output kernel where every 64-row block has an SM to itself (triOutSK, two warp sets - a set a half of
// the output columns: a call at 68 residues 12.9 -> 12.0 us, the fold 50.2 -> 49.7 ms; four sets 50.6). false: not taken.
inline bool triOutSets(const __nv_bfloat16* prod, const float* cnS, const float* cnO, const half* Wout, const float* bias,
                       const half* t2, float* pair, int L, int Lp, size_t plane) {
  using B = __nv_bfloat16;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const size_t nb = (plane + 63) / 64, smem = triOutSSmem<128, 4, 2, B>();
  if (!smallSetsCard() || nb > (size_t)sms || !fitsSmem(smem)) return false;   // (bias: AF2's, or none)
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triOutSK<128, 4, 2, B, PT>), (int)smem); attr = true; }
    triOutSK<128, 4, 2, B, PT><<<(unsigned)nb, 32 * 4 * 2, smem, STREAM>>>(prod, cnS, cnO, Wout, t2, pair, L, Lp, plane, bias));
  return true;
}

// The triangle attention's input projection while its 64-row blocks fit the card in ONE wave (gridInSK), as
// triInSets below: four warp sets a block where every block has an SM to itself, two to 2.5 blocks an SM (128 residues;
// at 144 the two-set form is 101.3 ms against 100.8). A call at 68 residues 16.3 -> 12.0 us; the fold 68 / 96 / 112 /
// 128 residues 52.7 -> 51.2, 65.7 -> 65.3, 71.4 -> 71.1, 88.3 -> 87.2 ms.
inline bool gridInSets(const float* pair, const float* lnS, const float* lnO, const half* Wq, const float* qb, half* out,
                       int L, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, const uint8_t* kv8,
                       int C, int NQ, bool swap) {
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static const int perSm = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return n; }();
  if (!smallSetsCard() || C != 128 || NQ != 512 || kv8 || heads > 8) return false;
  const size_t nb = (rows + 63) / 64, s4 = gridInSSmem<128, 512, 4, 4>(), s2 = gridInSSmem<128, 512, 4, 2>();
  const auto seats = [&](size_t smem) { return (size_t)sms * ((size_t)perSm / (smem + 1024)); };
#define GRID_IN_SETS(SETS, smem) \
  WITH_PAIR_T( \
    static LF_TLS bool attr = false; \
    if (!attr) { smemAttr((gridInSK<128, 512, 4, SETS, PT>), (int)(smem)); attr = true; } \
    gridInSK<128, 512, 4, SETS, PT><<<(unsigned)nb, 32 * 4 * SETS, smem, STREAM>>>(pair, lnS, lnO, Wq, out, L, rows, tr, Wb, bias, heads, stride, qb, swap))
  if (nb <= (size_t)sms && fitsSmem(s4)) { GRID_IN_SETS(4, s4); return true; }
  if (nb <= std::min(seats(s2), (size_t)5 * sms / 2)) { GRID_IN_SETS(2, s2); return true; }
#undef GRID_IN_SETS
  return false;
}
