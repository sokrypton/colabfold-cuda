// The pair transition in one kernel on the f16 path: x += SwiGLU(LN(x) W1) W2, with the 4C-wide
// intermediate never leaving the chip. The unfused form writes and reads it (2 KB a pair at C 128,
// most of the transition's HBM traffic): LN -> GEMM -> SwiGLU -> GEMM is four passes over bytes
// this keeps in registers.
//
// A block is 64 rows on 4 warps, a warp 16 rows: its LayerNorm'd rows stay in registers as MMA A
// fragments for the whole kernel; the intermediate is walked in chunks of 32 columns (and their 32
// SwiGLU partners), each chunk's a and b computed on the tensor cores, gated in f32, packed
// straight into A fragments of the second GEMM (the flash kernel's P trick), and accumulated into
// the 16 x C output. The weights stream through shared memory, double-buffered.
#pragma once
#include "fusedtriangle.cuh"

constexpr int FT_NC = 32;

template <int C, int NC = FT_NC, bool RELU = false>
__host__ __device__ constexpr size_t ftStage() {   // W1 a (and b) chunks [C][NC] (stageSw), W2 chunk [NC][C] (w2Sw)
  return (size_t)(RELU ? 1 : 2) * C * NC * 2 + (size_t)NC * C * 2;
}
// a W2 stage row is C halves unpadded (128 or 256: 16 or 32 16-byte chunks), the chunk index XOR-swizzled by
// the row's low three bits: ldmatrix.trans reads eight consecutive rows at one chunk
template <int C>
__device__ __forceinline__ int w2Sw(int k, int c) {
  static_assert(C == 64 || C == 128 || C == 256, "8, 16 or 32 chunks a row");
  return k * C + (c ^ ((k & 7) << 3));
}
// W1 as fusedTransitionK streams it: NC-column tiles [C][NC] contiguous (tileColumns), a's then b's
// (RELU: the one half). From W1 itself each 16-byte piece of a stage was a row from its neighbour's,
// and a cp.async write takes a shared wavefront per global row: 50% of the kernel's shared wavefronts
// were excess, nearly all of them those writes (Nsight Compute, AF3 at 1,044 tokens)
// Made once a weight and kept (128-256 KB each): tiled per call it was two launches a transition, 1.2 ms
// of a 68-token AF3 fold's 117. Forgotten with the derived weights (FORGET_HOOKS), which rebuild W1 itself.
template <bool RELU>
inline const half* transitionW1Tiles(const half* W1, int C, int I, int NC) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({W1, NC});
  if (it != tiles.end()) return it->second;
  size_t n = ((size_t)C * I * (RELU ? 1 : 2) + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  if constexpr (RELU) tileColumns(W1, C, I, 0, I, NC, out);
  else { tileColumns(W1, C, 2 * I, 0, I, NC, out); tileColumns(W1, C, 2 * I, I, I, NC, out + (size_t)C * I); }
  return tiles[{W1, NC}] = out;
}

// Volta's own tensor core (fusedTransitionK8, sm_70) wants four contiguous k of B under one column - one 8-byte
// read a B fragment - where these stage tiles are [k][n]. sm_80 managed it with ldmatrix.trans, sm_70 has no
// equivalent, so the transpose is made once here: a chunk's tile as [k/4][n][4], at one k4 the four k of a
// column, so the 16-byte piece cp.async copies is two columns - the same bytes, moved. BYROW false: the chunk
// NC of W's COLUMNS and k its rows (W1: k = C, n = NC); true: NC of its ROWS and n all of them (W2: k = NC,
// n = C). Kept and forgotten with transitionW1Tiles' tiles (the weights it derives from).
__global__ void ftTileM8K(const half* __restrict__ W, int ld, int K, int NC, int cols, int nchunks, bool byRow,
                          half* __restrict__ out) {
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (e >= (size_t)nchunks * K * cols) return;
  const int n4 = K / 4;
  size_t u = e >> 2;
  const int n = (int)(u % cols); u /= cols;
  const int k4 = (int)(u % n4); const size_t chunk = u / n4;
  const size_t r0 = byRow ? chunk * K + (size_t)4 * k4 : (size_t)4 * k4;
  const half* src = W + r0 * ld + (byRow ? n : chunk * cols + n);
  half v[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) v[q] = src[(size_t)q * ld];
  *reinterpret_cast<uint2*>(out + e) = *reinterpret_cast<const uint2*>(v);
}
inline const half* ftWeightsM8(const half* W, int ld, int K, int NC, int cols, int nchunks, bool byRow) {
  static LF_TLS std::map<std::tuple<const half*, int, int, int, int, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto key = std::make_tuple(W, ld, K, NC, cols, byRow ? 1 : 0);
  auto it = tiles.find(key);
  if (it != tiles.end()) return it->second;
  const size_t n = ((size_t)nchunks * K * cols + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  const size_t threads = ((size_t)nchunks * K * cols / 4 + 255) / 256;
  ftTileM8K<<<(unsigned)threads, 256, 0, STREAM>>>(W, ld, K, NC, cols, nchunks, byRow, out);
  return tiles[key] = out;
}

// RELU: AlphaFold 2's transition - x += ReLU(LN(x) W1 + b1) W2 + b2, W1 [C][I] (one half, not SwiGLU's two);
// without it the kernel is AF3's. MT: 16-row tiles a warp - at 2 every weight fragment read from shared
// memory feeds two MMAs instead of one (the kernel is bound by those reads at MT 1); NC: intermediate
// columns a chunk (16 keeps MT 2's registers in bounds)
// NST 1: ONE weight stage, a barrier before each chunk's store into it - for a T4, whose register-staged prefetch (LF_REG_STAGES)
// holds the next chunk in registers anyway: the second stage was 12 KB that kept its 64 KB SM to ONE block (4 warps)
template <int C, int WARPS, bool RELU = false, int MT = 1, int NC = FT_NC, class PT = float, int NST = 2,
          int MINB = ((C == 128 || C == 64) && WARPS == 4 && MT == 1 && NC == 16 && NST == 2) ? (LF_ACC16 && RELU && C == 128 ? 4 : 3) : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C == 64 && WARPS == 4 && MT == 1 && NC == 16) ? 3 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
fusedTransitionK(float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1 = nullptr, const float* __restrict__ b2 = nullptr) {
  constexpr int FT_ROWS = 16 * WARPS * MT, NTH = 32 * WARPS;
  constexpr int LDX = C + 8, KS = C / 16, NT = C / 8;
  constexpr size_t STAGE = ftStage<C, NC, RELU>();
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;                                    // [FT_ROWS][LDX]
  unsigned char* stages = smem + (size_t)FT_ROWS * LDX * 2;
  auto W1a = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W1b = [&](int s) { return W1a(s) + (RELU ? 0 : C * NC); };
  auto W2s = [&](int s) { return W1b(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * FT_ROWS;
  int chunks = I / NC;
  constexpr int IT1 = (C * (NC / 8) + NTH - 1) / NTH, IT2 = (NC * (C / 8) + NTH - 1) / NTH;
  static_assert((NTH / (NC / 8)) % 8 == 0 && (NTH / (C / 8)) % 8 == 0, "stage row steps preserve swizzle bits");
  const int k0_1 = (int)threadIdx.x / (NC / 8), c0_1 = ((int)threadIdx.x % (NC / 8)) * 8, sw1 = stageSw<NC>(k0_1, c0_1);
  const int k0_2 = (int)threadIdx.x / (C / 8), c0_2 = ((int)threadIdx.x % (C / 8)) * 8, sw2 = w2Sw<C>(k0_2, c0_2);
  auto stage = [&](int j, int st, auto&& op) {
    half *a = W1a(st) + sw1, *b = W1b(st) + sw1, *w2 = W2s(st) + sw2;
    const half* src1 = W1t + ((size_t)j * C + k0_1) * NC + c0_1;
    const half* src2 = W2 + (size_t)(j * NC + k0_2) * C + c0_2;
#pragma unroll
    for (int it = 0; it < IT1; ++it) {                            // W1 rows k, NC columns each half
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      int off = it * (NTH / (NC / 8)) * NC;
      const half* src = src1 + off;
      op(it, a + off, src);
      if constexpr (!RELU) op(IT1 + it, b + off, src + (size_t)C * I);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) {                            // W2 rows j*NC .. , all C columns
      if ((NC * (C / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= NC * (C / 8)) break;
      int off = it * (NTH / (C / 8)) * C;
      op(2 * IT1 + it, w2 + off, src2 + off);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<2 * IT1 + IT2> next;       // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  issue(0, 0);
  // LayerNorm, a warp a row (C / 32 floats a lane), into shared memory as f16
  lnRowsToShared<C, FT_ROWS, WARPS, PT, (!RELU && C == 64)>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
#if !LF_REG_STAGES
  cpWait<0>();
#endif
  __syncthreads();
#if !LF_REG_STAGES
  if (NST == 2 && 1 < chunks) issue(1, 1);
#endif
  uint32_t xa[MT][KS][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
      ldsm4(xa[m][ks], Xs + ((warp * MT + m) * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  }
  // (LF_ACC16, AF2's ReLU form at one tile a warp: the 16 x C output accumulated in f16 over the I-wide intermediate -
  // 32 registers where f32 took 64, four blocks an SM where three fit)
  constexpr bool A16 = LF_ACC16 && RELU && MT == 1 && C == 128;
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[MT][NT][A16 ? 2 : 4] = {};
  for (int j = 0; j < chunks; ++j) {
    int st = NST == 1 ? 0 : j & 1;
    // chunk j has landed; the barrier also says every warp is done with the stage the next issue
    // overwrites (chunk j - 1's), so one barrier a chunk
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
    __syncthreads();
#else
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (NST == 2 && j + 1 < chunks) issue(j + 1, st ^ 1);
    }
#endif
    const half *a = W1a(st), *b = W1b(st), *w2 = W2s(st);
    float2 b1v[NC / 8];
    if constexpr (RELU) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) b1v[nt] = *reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2);
    }
    float ha[MT][NC / 8][4] = {}, hb[MT][NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS1 = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    if constexpr (MT == 1) {
      uint32_t fa[2][4], fb[2][4];
      ldsm4t(fa[0], a + stageSw<NC>(kl, cl));
      if constexpr (!RELU) ldsm4t(fb[0], b + stageSw<NC>(kl, cl));
#pragma unroll
      for (int s = 0; s < STEPS1; ++s) {
        const int cur = s & 1, ks = s / N2, n2 = s % N2;
        if (s + 1 < STEPS1) {
          const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
          ldsm4t(fa[cur ^ 1], a + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
          if constexpr (!RELU) ldsm4t(fb[cur ^ 1], b + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
        }
        mma16816(ha[0][2 * n2], xa[0][ks], fa[cur][0], fa[cur][1]); mma16816(ha[0][2 * n2 + 1], xa[0][ks], fa[cur][2], fa[cur][3]);
        if constexpr (!RELU) {
          mma16816(hb[0][2 * n2], xa[0][ks], fb[cur][0], fb[cur][1]); mma16816(hb[0][2 * n2 + 1], xa[0][ks], fb[cur][2], fb[cur][3]);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < N2; ++n2) {
          uint32_t fa[4], fb[4];
          ldsm4t(fa, a + stageSw<NC>(ks * 16 + kl, n2 * 16 + cl));
          if constexpr (!RELU) ldsm4t(fb, b + stageSw<NC>(ks * 16 + kl, n2 * 16 + cl));
#pragma unroll
          for (int m = 0; m < MT; ++m) { mma16816(ha[m][2 * n2], xa[m][ks], fa[0], fa[1]); mma16816(ha[m][2 * n2 + 1], xa[m][ks], fa[2], fa[3]); }
          if constexpr (!RELU) {
#pragma unroll
            for (int m = 0; m < MT; ++m) { mma16816(hb[m][2 * n2], xa[m][ks], fb[0], fb[1]); mma16816(hb[m][2 * n2 + 1], xa[m][ks], fb[2], fb[3]); }
          }
        }
      }
    }
    // SwiGLU in f32, straight into the second GEMM's A fragments
#pragma unroll
    for (int t = 0; t < NC / 16; ++t) {
      uint32_t vb[2][4];
      if constexpr (MT == 1) ldsm4t(vb[0], w2 + w2Sw<C>(t * 16 + kl, cl));
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        auto gate = [&](int nt, int e) {
          if constexpr (RELU) return fmaxf(ha[m][nt][e] + ((e & 1) ? b1v[nt].y : b1v[nt].x), 0.f);
          else { float v = ha[m][nt][e]; return v * sigmH(v) * hb[m][nt][e]; }   // packed to f16 next
        };
        pa[m][0] = pack2(gate(2 * t, 0), gate(2 * t, 1)); pa[m][1] = pack2(gate(2 * t, 2), gate(2 * t, 3));
        pa[m][2] = pack2(gate(2 * t + 1, 0), gate(2 * t + 1, 1)); pa[m][3] = pack2(gate(2 * t + 1, 2), gate(2 * t + 1, 3));
      }
      if constexpr (MT == 1) {
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          const int cur = (et >> 1) & 1;
          if (et + 2 < NT) ldsm4t(vb[cur ^ 1], w2 + w2Sw<C>(t * 16 + kl, (et + 2) * 8 + cl));
          if constexpr (A16) { mma16816h(acc[0][et], pa[0], vb[cur][0], vb[cur][1]); mma16816h(acc[0][et + 1], pa[0], vb[cur][2], vb[cur][3]); }
          else { mma16816(acc[0][et], pa[0], vb[cur][0], vb[cur][1]); mma16816(acc[0][et + 1], pa[0], vb[cur][2], vb[cur][3]); }
        }
      } else {
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          uint32_t vb[4];
          ldsm4t(vb, w2 + w2Sw<C>(t * 16 + kl, et * 8 + cl));
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            if constexpr (A16) { mma16816h(acc[m][et], pa[m], vb[0], vb[1]); mma16816h(acc[m][et + 1], pa[m], vb[2], vb[3]); }
            else { mma16816(acc[m][et], pa[m], vb[0], vb[1]); mma16816(acc[m][et + 1], pa[m], vb[2], vb[3]); }
          }
        }
      }
    }
    if constexpr (NST == 1) __syncthreads();      // (every warp done with the one stage before the next chunk takes it)
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, NST == 1 ? 0 : st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
#else
    if (NST == 1 && j + 1 < chunks) issue(j + 1, 0);
#endif
  }
  // the residual, through the warp's own Xs rows (only it read them, as its A fragments; the loop's
  // barriers are behind every warp) 64 f32 columns at a time, so the read-modify-write is 16 bytes a lane
  // of whole rows, where a fragment's layout was 8 bytes in each of 8 rows
  constexpr int RW = 16 * MT, LDY = C / 2 + 4, LPR = 32 / (C / 8);
  static_assert((C == 64 || C == 128) && RW * LDY * 4 <= RW * LDX * 2, "a half of the warp's accumulators fits in its rows");
  float* Ys = reinterpret_cast<float*>(Xs + warp * RW * LDX);
  const int rl0 = lane / (C / 8), cl = (lane % (C / 8)) * 4;
  const size_t baseRow = row0 + warp * RW + rl0;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + cl;
    float4 pv[MT == 1 ? RW / LPR : 1];
    if constexpr (MT == 1) {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row < rows) pv[i] = pairLd4<PT>(x, row * C + c);
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
        if constexpr (A16) {
          *reinterpret_cast<float2*>(Ys + (m * 16 + g) * LDY + c8) = __half22float2(asH2(acc[m][et][0]));
          *reinterpret_cast<float2*>(Ys + (m * 16 + g + 8) * LDY + c8) = __half22float2(asH2(acc[m][et][1]));
        } else {
          *reinterpret_cast<float2*>(Ys + (m * 16 + g) * LDY + c8) = make_float2(acc[m][et][0], acc[m][et][1]);
          *reinterpret_cast<float2*>(Ys + (m * 16 + g + 8) * LDY + c8) = make_float2(acc[m][et][2], acc[m][et][3]);
        }
      }
    }
    __syncwarp();
    if constexpr (MT == 1) {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl);
        float4 v = pv[i];
        if constexpr (RELU) {
          float4 b4 = *reinterpret_cast<const float4*>(b2 + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w; pairSt4<PT>(x, row * C + c, v);
      }
    } else {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl);
        float4 v = pairLd4<PT>(x, row * C + c);
        if constexpr (RELU) {
          float4 b4 = *reinterpret_cast<const float4*>(b2 + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w; pairSt4<PT>(x, row * C + c, v);
      }
    }
    if (hh == 0) __syncwarp();
  }
}

// AF2's ReLU transition on Volta's OWN tensor core (sm_70's mma.m8n8k4), on the form fusedTransitionRaw picks for a
// V100: one 16-row tile a warp, 16-column chunks of the intermediate, one weight stage. An m8n8k4 computes 16 rows
// x 16 columns over four of k - the MACs of an m16n8k8 and the same grid m8Retile hands back in the m16n8k8
// accumulators - so the emulation's shuffles, half2 converts and FMAs become 32 instructions a side of the gate a
// chunk. What it needs is four contiguous k of both operands at one row (A) and one column (B): A is read straight
// out of the LN'd rows, whose k is the contiguous channel, and both weight tiles arrive transposed (ftWeightsM8),
// so a B fragment is one uint2 and neither operand goes through ldmatrix - which sm_70 has only as an emulation.
// The first GEMM's 16 x 16 a chunk is retiled into the m16n8k8 ha the gate reads; the output's is retiled ONCE when
// the loop ends, so the accumulation carries the m8n8k4 grid the whole way (f32 throughout: LF_ACC16's f16 form is
// the emulated path's). sm_80+ compiles the body away - nothing there launches it.
template <int C, int WARPS, class PT>
__global__ void __launch_bounds__(WARPS * 32, 1)
fusedTransitionK8(float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ W1t, const half* __restrict__ W2t, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
#if LF_M8N8K4
  constexpr int NC = 16, MT = 1, NST = 1;
  constexpr int FT_ROWS = 16 * WARPS * MT, NTH = 32 * WARPS;
  constexpr int LDX = C + 8, NT = C / 8, N2 = NT / 2;
  constexpr size_t STAGE = (size_t)C * NC * 2 + (size_t)NC * C * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;                                    // [FT_ROWS][LDX]
  unsigned char* stages = smem + (size_t)FT_ROWS * LDX * 2;
  auto W1a = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W2s = [&](int s) { return W1a(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, hi = lane >> 4;
  size_t row0 = (size_t)blockIdx.x * FT_ROWS;
  int chunks = I / NC;
  // whole 16-byte pieces with no swizzle: a stage is the [k/4][n][4] tile verbatim, so the copy is the identity and
  // the reads below already spread over the banks (two columns at one k4 is what a piece is)
  constexpr int IT1 = C * NC / 8 / NTH, IT2 = NC * C / 8 / NTH;
  static_assert((C * NC / 8) % NTH == 0 && (NC * C / 8) % NTH == 0, "whole stage loads");
  auto stage = [&](int j, int st, auto&& op) {
    half* a = W1a(st); half* w2 = W2s(st);
    const half* src1 = W1t + (size_t)j * C * NC;
    const half* src2 = W2t + (size_t)j * NC * C;
#pragma unroll
    for (int it = 0; it < IT1; ++it) { const int p = it * NTH + (int)threadIdx.x; op(it, a + p * 8, src1 + p * 8); }
#pragma unroll
    for (int it = 0; it < IT2; ++it) { const int p = it * NTH + (int)threadIdx.x; op(IT1 + it, w2 + p * 8, src2 + p * 8); }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<IT1 + IT2> next;
#endif
  issue(0, 0);
  lnRowsToShared<C, FT_ROWS, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                        lnScale, lnOffset, Xs, LDX, warp, lane);
#if !LF_REG_STAGES
  cpWait<0>();
#endif
  __syncthreads();
  // the operands' indices are the same every chunk: A's row 8 rb + t + 4 hi, B's column 8 cbc + t + 4 hi
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * hi;
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * hi;
  const int mrb = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);   // the gate's gather onto A
  const half* Xw = Xs + (size_t)(warp * 16 + arow) * LDX;
  float acc[NT][4] = {};
  float d8o[N2][8] = {};                                     // [16 output columns][the m8n8k4 grid]
  for (int j = 0; j < chunks; ++j) {
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, 0, [&](int i, half*, const half* src) { next.load(i, src); });
    __syncthreads();
#else
    if (j > 0) { cpWait<0>(); __syncthreads(); }
#endif
    const half *a = W1a(0), *w2 = W2s(0);
    float2 b1v[NC / 8];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) b1v[nt] = *reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2);
    float d8[8] = {};                                        // the chunk's 16 x 16: rows x 16 of the intermediate
#pragma unroll
    for (int k4 = 0; k4 < C / 4; ++k4) {
      const uint2 av = *reinterpret_cast<const uint2*>(Xw + 4 * k4);
      const uint2 bv = *reinterpret_cast<const uint2*>(a + (k4 * NC + bcol) * 4);
      mmaM8N8K4(d8, av.x, av.y, bv.x, bv.y);
    }
    float ha[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) m8Retile(d8, nt, ha[nt]);
    // ReLU in f32, packed straight into A fragments of the second GEMM (the m16n8k8 layout, as the other forms do)
    uint32_t pa[NC / 4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      pa[2 * nt] = pack2(fmaxf(ha[nt][0] + b1v[nt].x, 0.f), fmaxf(ha[nt][1] + b1v[nt].y, 0.f));
      pa[2 * nt + 1] = pack2(fmaxf(ha[nt][2] + b1v[nt].x, 0.f), fmaxf(ha[nt][3] + b1v[nt].y, 0.f));
    }
    // ...and from there onto the m8n8k4's A grid (a row's four k from the quads that hold them: flashGrid2R's PV
    // gather, the same map), each fragment feeding all C / 16 of the output's column blocks
    const half* wb = w2 + bcol * 4;
#pragma unroll
    for (int k4 = 0; k4 < NC / 4; ++k4) {
      const int r = (k4 >> 1) * 2, ta = (2 * k4) & 3, tb = (ta + 1) & 3;
      uint32_t lo = __shfl_sync(~0u, pa[r], Lb | ta), hh = __shfl_sync(~0u, pa[r + 1], Lb | ta);
      const uint32_t A0 = mrb ? hh : lo;
      lo = __shfl_sync(~0u, pa[r], Lb | tb); hh = __shfl_sync(~0u, pa[r + 1], Lb | tb);
      const uint32_t A1 = mrb ? hh : lo;
#pragma unroll
      for (int e = 0; e < N2; ++e) {
        const uint2 bb = *reinterpret_cast<const uint2*>(wb + (k4 * C + e * 16) * 4);
        mmaM8N8K4(d8o[e], A0, A1, bb.x, bb.y);
      }
    }
    if constexpr (NST == 1) __syncthreads();     // (every warp done with the one stage before the next chunk takes it)
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, 0, [&](int i, half* d, const half*) { next.store(i, d); });
#else
    if (j + 1 < chunks) issue(j + 1, 0);
#endif
  }
  // the m8n8k4's grids back onto the m16n8k8 accumulators the residual is written on - once, not a chunk
#pragma unroll
  for (int e = 0; e < N2; ++e) { m8Retile(d8o[e], 0, acc[2 * e]); m8Retile(d8o[e], 1, acc[2 * e + 1]); }
  // the residual, through the warp's own Xs rows (fusedTransitionK's: 64 f32 columns at a time)
  constexpr int RW = 16 * MT, LDY = C / 2 + 4, LPR = 32 / (C / 8);
  static_assert((C == 64 || C == 128) && RW * LDY * 4 <= RW * LDX * 2, "a half of the warp's accumulators fits in its rows");
  float* Ys = reinterpret_cast<float*>(Xs + warp * RW * LDX);
  const int rl0 = lane / (C / 8), cl4 = (lane % (C / 8)) * 4;
  const size_t baseRow = row0 + warp * RW + rl0;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + cl4;
    float4 pv[RW / LPR];
#pragma unroll
    for (int i = 0; i < RW / LPR; ++i) {
      size_t row = baseRow + i * LPR;
      if (row < rows) pv[i] = pairLd4<PT>(x, row * C + c);
    }
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c8) = make_float2(acc[et][0], acc[et][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c8) = make_float2(acc[et][2], acc[et][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < RW / LPR; ++i) {
      size_t row = baseRow + i * LPR;
      if (row >= rows) continue;
      float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl4);
      float4 v = pv[i];
      float4 b4 = *reinterpret_cast<const float4*>(b2 + c);
      a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
      v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w; pairSt4<PT>(x, row * C + c, v);
    }
    if (hh == 0) __syncwarp();
  }
#else
  (void)x; (void)lnScale; (void)lnOffset; (void)W1t; (void)W2t; (void)rows; (void)I; (void)b1; (void)b2;
#endif
}

// AF2's pair transition (ReLU, C 128, 16-column chunks of the intermediate) for a SMALL pair, in warp sets (triInSK's
// reason, fused256.cuh): a block is RW row tiles of 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of
// them, then set k takes chunks k, k + SETS, ... of the I-wide intermediate through stages of its own, into f16
// accumulators of its own; the sets' sums are added in f32 with the bias and the residual (so not the one-set kernel's
// bits: each set's f16 running sum is a quarter or half as long).
// (the sets' sums handed over in the accumulators' own type: f16 for AF2's f16 accumulators, f32 for AF3's - rounded to
// f16 there they took an extra rounding the one-set kernel never made, and an overflow past 65504)
template <int C, int RW, int SETS, bool RELU = true> __host__ __device__ constexpr size_t ftSTail() {
  return (size_t)RW * SETS * 16 * (C / 2 + 4) * (LF_ACC16 && RELU ? 2 : 4);
}
template <int C, int RW, int SETS, bool RELU = true> constexpr size_t ftSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, tail = ftSTail<C, RW, SETS, RELU>();
  return rows + (size_t)SETS * 2 * ftStage<C, 16, RELU>() + (tail <= rows ? 0 : tail);
}
// RELU false: AF3's SwiGLU form - W1's two halves, no biases, the sets' sums accumulated and handed over in f32
template <int C, int RW, int SETS, class PT, bool RELU = true>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
fusedTransitionSK(float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
  constexpr int NC = 16, WARPS = RW * SETS, R = 16 * RW, NTS = 32 * RW, LDX = C + 8, KS = C / 16, NT = C / 8, LDY = C / 2 + 4;
  constexpr size_t STAGE = ftStage<C, NC, RELU>(), XB = (size_t)R * LDX * 2;
  static_assert(C == 128 && (C * (NC / 8)) % NTS == 0 && (NC * (C / 8)) % NTS == 0 && R % WARPS == 0, "whole pieces a thread, whole rows a warp");
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)smem;
  auto W1a = [&](int s) { return (half*)(smem + XB + (set * 2 + s) * STAGE); };
  auto W1b = [&](int s) { return W1a(s) + (RELU ? 0 : C * NC); };
  auto W2s = [&](int s) { return W1b(s) + C * NC; };
  constexpr bool A16 = LF_ACC16 && RELU;
  using YT = std::conditional_t<A16, half, float>;
  YT* Y = (YT*)(ftSTail<C, RW, SETS, RELU>() <= XB ? smem : smem + XB + SETS * 2 * STAGE);      // [WARPS][16][LDY]
  const size_t row0 = (size_t)blockIdx.x * R;
  const int steps = I / NC / SETS;
  constexpr int IT1 = C * (NC / 8) / NTS, IT2 = NC * (C / 8) / NTS;
  const int k0_1 = tix / (NC / 8), c0_1 = (tix % (NC / 8)) * 8, sw1 = stageSw<NC>(k0_1, c0_1);
  const int k0_2 = tix / (C / 8), c0_2 = (tix % (C / 8)) * 8, sw2 = w2Sw<C>(k0_2, c0_2);
  auto issue = [&](int j, int st) {
    half *a = W1a(st) + sw1, *w2 = W2s(st) + sw2;
    const half* src1 = W1t + ((size_t)j * C + k0_1) * NC + c0_1;
    const half* src2 = W2 + (size_t)(j * NC + k0_2) * C + c0_2;
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int off = it * (NTS / (NC / 8)) * NC;
      cpAsync16(a + off, src1 + off, true);
      if constexpr (!RELU) { cpAsync16(W1b(st) + sw1 + off, src1 + off + (size_t)C * I, true); }
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) { const int off = it * (NTS / (C / 8)) * C; cpAsync16(w2 + off, src2 + off, true); }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[NT][A16 ? 2 : 4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    float2 b1v[NC / 8];
    if constexpr (RELU) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { b1v[nt] = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2)); }
    }
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    const half *a = W1a(st), *bw = W1b(st), *w2 = W2s(st);
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
    {
      uint32_t fa[2][4], fb[2][4];
      ldsm4t(fa[0], a + stageSw<NC>(kl, cl));
      if constexpr (!RELU) { ldsm4t(fb[0], bw + stageSw<NC>(kl, cl)); }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) {
          ldsm4t(fa[cur ^ 1], a + stageSw<NC>((ks + 1) * 16 + kl, cl));
          if constexpr (!RELU) { ldsm4t(fb[cur ^ 1], bw + stageSw<NC>((ks + 1) * 16 + kl, cl)); }
        }
        mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
        if constexpr (!RELU) { mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]); }
      }
    }
    auto relu = [&](int nt, int e) {
      if constexpr (RELU) { return fmaxf(ha[nt][e] + ((e & 1) ? b1v[nt].y : b1v[nt].x), 0.f); }
      else { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; }
    };
    uint32_t pa[4];
    pa[0] = pack2(relu(0, 0), relu(0, 1)); pa[1] = pack2(relu(0, 2), relu(0, 3));
    pa[2] = pack2(relu(1, 0), relu(1, 1)); pa[3] = pack2(relu(1, 2), relu(1, 3));
    uint32_t vb[2][4];
    ldsm4t(vb[0], w2 + w2Sw<C>(kl, cl));
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < NT) { ldsm4t(vb[cur ^ 1], w2 + w2Sw<C>(kl, (et + 2) * 8 + cl)); }
      if constexpr (A16) { mma16816h(acc[et], pa, vb[cur][0], vb[cur][1]); mma16816h(acc[et + 1], pa, vb[cur][2], vb[cur][3]); }
      else { mma16816(acc[et], pa, vb[cur][0], vb[cur][1]); mma16816(acc[et + 1], pa, vb[cur][2], vb[cur][3]); }
    }
  }
  // every set's sums a half of the columns at a time through Y; set 0's warps add them, the bias and the residual
  constexpr int LPR = 32 / (C / 8);
  const int rl0 = lane / (C / 8), c4 = (lane % (C / 8)) * 4;
  const size_t baseRow = row0 + rw * 16 + rl0;
  YT* Yw = Y + warp * 16 * LDY;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + c4;
    float4 pv[16 / LPR];
    if (set == 0) {
#pragma unroll
      for (int i = 0; i < 16 / LPR; ++i) {
        const size_t row = baseRow + i * LPR;
        if (row < rows) { pv[i] = pairLd4<PT>(x, row * C + c); }
      }
    }
    __syncthreads();                         // (the stages, or the half before, are read)
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      const int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
      if constexpr (A16) {
        *reinterpret_cast<uint32_t*>(Yw + g * LDY + c8) = acc[et][0];
        *reinterpret_cast<uint32_t*>(Yw + (g + 8) * LDY + c8) = acc[et][1];
      } else {
        *reinterpret_cast<float2*>(Yw + g * LDY + c8) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Yw + (g + 8) * LDY + c8) = make_float2(acc[et][2], acc[et][3]);
      }
    }
    __syncthreads();
    if (set == 0) {
      const float4 b4 = b2 ? *reinterpret_cast<const float4*>(b2 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 16 / LPR; ++i) {
        const size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 v = pv[i];
        v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
          const YT* y = Y + ((s * RW + rw) * 16 + rl0 + i * LPR) * LDY + c4;
          if constexpr (A16) {
            const uint2 h = *reinterpret_cast<const uint2*>(y);
            const float2 lo = __half22float2(asH2(h.x)), hi = __half22float2(asH2(h.y));
            v.x += lo.x; v.y += lo.y; v.z += hi.x; v.w += hi.y;
          } else {
            const float4 f = *reinterpret_cast<const float4*>(y);
            v.x += f.x; v.y += f.y; v.z += f.z; v.w += f.w;
          }
        }
        pairSt4<PT>(x, row * C + c, v);
      }
    }
  }
}

// AlphaFold 2's transition at C 256 (its MSA, bf16 rows - the MSA16 stack's) in one kernel. fusedTransitionK holds a
// warp's whole 16 x C output, which at C 256 is 128 accumulators a lane beside the 64 of its LayerNorm'd rows (255
// registers). Here a PAIR of warps shares 16 rows and splits the output's columns: each computes half of a 32-column
// chunk of the intermediate (ReLU'd, into shared memory), the pair meets at a named barrier, and each takes the whole
// chunk against its half of W2 - 64 accumulators a lane. WM row tiles (2 * WM warps). The LayerNorm'd rows go to
// registers once; their shared memory then holds the chunk's intermediate, and all of it the residual's staging.
// On an RTX PRO 6000 (sm_120) at WM 4, 1,000 residues x 508 rows: 2.41 -> 2.00 ms a call against the LayerNorm and two
// cuBLASLt GEMMs it replaces; on an A100 3.78 against 3.57, so it is sm_12x's (af2 evoformer.cuh)
constexpr int FTS_NC = 32;
template <int C, int WM>
__host__ __device__ constexpr size_t ftSplitSmem() {
  constexpr size_t xs = (size_t)16 * WM * (C + 8) * 2, hs = (size_t)2 * 16 * WM * (FTS_NC + 8) * 2;
  return (xs > hs ? xs : hs) + 2 * (size_t)2 * C * FTS_NC * 2;
}
template <int C, int WM, class PT>
__global__ void __launch_bounds__(WM * 64) fusedTransitionSplitK(float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
  constexpr int NC = FTS_NC, WARPS = 2 * WM, NTH = 32 * WARPS, R = 16 * WM, LDX = C + 8, KS = C / 16, NTO = C / 16, LDH = NC + 8;
  constexpr size_t XS = (size_t)R * LDX * 2 > (size_t)2 * R * LDH * 2 ? (size_t)R * LDX * 2 : (size_t)2 * R * LDH * 2;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;                                    // [R][LDX], then the intermediate [2][R][LDH]
  unsigned char* stages = smem + XS;
  auto W1s = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W2s = [&](int s) { return W1s(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  size_t row0 = (size_t)blockIdx.x * R;
  int chunks = I / NC;
  constexpr int IT1 = C * (NC / 8) / NTH, IT2 = NC * (C / 8) / NTH;
  static_assert(C * (NC / 8) % NTH == 0 && NC * (C / 8) % NTH == 0, "whole stage loads");
  auto issue = [&](int j, int st) {
    half *a = W1s(st), *w2 = W2s(st);
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int t = it * NTH + (int)threadIdx.x, k = t / (NC / 8), c = (t % (NC / 8)) * 8;
      cpAsync16(a + stageSw<NC>(k, c), W1t + ((size_t)j * C + k) * NC + c, true);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) {
      const int t = it * NTH + (int)threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      cpAsync16(w2 + w2Sw<C>(k, c), W2 + (size_t)(j * NC + k) * C + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                  lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (wm * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  float acc[NTO][4] = {};
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
    // chunk j's weights have landed, every warp has its rows (j 0) and is done with chunk j - 1's stage and the
    // intermediate buffer the chunk after next writes
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const half *a = W1s(st), *w2 = W2s(st);
    half* Hs = Xs + st * R * LDH;
    float ha[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {           // this warp's 16 of the chunk's 32 columns
      uint32_t fa[4];
      ldsm4t(fa, a + stageSw<NC>(ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), wn * 16 + (lane >> 4) * 8));
      mma16816(ha[0], xa[ks], fa[0], fa[1]); mma16816(ha[1], xa[ks], fa[2], fa[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int c = wn * 16 + nt * 8 + tig * 2;
      float bb0 = b1[j * NC + c], bb1 = b1[j * NC + c + 1];
      *reinterpret_cast<half2*>(Hs + (wm * 16 + g) * LDH + c) = __floats2half2_rn(fmaxf(ha[nt][0] + bb0, 0.f), fmaxf(ha[nt][1] + bb1, 0.f));
      *reinterpret_cast<half2*>(Hs + (wm * 16 + g + 8) * LDH + c) = __floats2half2_rn(fmaxf(ha[nt][2] + bb0, 0.f), fmaxf(ha[nt][3] + bb1, 0.f));
    }
    asm volatile("barrier.cta.sync %0, 64;" ::"r"(1 + wm) : "memory");     // the pair's two halves
#pragma unroll
    for (int t = 0; t < NC / 16; ++t) {
      uint32_t pa[4];
      ldsm4(pa, Hs + (wm * 16 + (lane & 15)) * LDH + t * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int et = 0; et < NTO; et += 2) {
        uint32_t vb[4];
        ldsm4t(vb, w2 + w2Sw<C>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), wn * (C / 2) + (et + (lane >> 4)) * 8));
        mma16816(acc[et], pa, vb[0], vb[1]); mma16816(acc[et + 1], pa, vb[2], vb[3]);
      }
    }
  }
  // the residual, 64 columns a pass through the shared memory (free once every warp is past its last chunk)
  __syncthreads();
  constexpr int LDY = 64 + 4;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
  static_assert((size_t)WARPS * 16 * LDY * 4 <= XS + 2 * STAGE, "the staging fits");
#pragma unroll
  for (int q = 0; q < C / 128; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 8; ++e8) {
      int c = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[q * 8 + e8][0], acc[q * 8 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[q * 8 + e8][2], acc[q * 8 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int rl = i * 2 + (lane >> 4), cl = (lane & 15) * 4, c = wn * (C / 2) + q * 64 + cl;
      size_t row = row0 + wm * 16 + rl;
      if (row >= rows) continue;
      float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
      float4 v = pairLd4<PT>(x, row * C + c);
      v.x += a4.x + b2[c]; v.y += a4.y + b2[c + 1]; v.z += a4.z + b2[c + 2]; v.w += a4.w + b2[c + 3];
      pairSt4<PT>(x, row * C + c, v);
    }
    __syncwarp();
  }
}
// x += ReLU(LN(x) W1 + b1) W2 + b2 at C 256 on bf16 rows, the split form above at WM 4; false where the device cannot
// hold its block (99 KB)
inline bool fusedTransitionSplit256(float* x, size_t rows, int I, const float* lnScale, const float* lnOffset, const half* W1,
                                    const half* W2, const float* b1, const float* b2) {
  constexpr int C = 256, WM = 4, R = 16 * WM;
  constexpr size_t smem = ftSplitSmem<C, WM>();
  if (I % FTS_NC || !fitsSmem(smem)) return false;
  using PT = __nv_bfloat16;
  const half* w1t = transitionW1Tiles<true>(W1, C, I, FTS_NC);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((fusedTransitionSplitK<C, WM, PT>), (int)smem); attr = true; }
  fusedTransitionSplitK<C, WM, PT><<<(unsigned)((rows + R - 1) / R), 64 * WM, smem, STREAM>>>(x, lnScale, lnOffset, w1t, W2, rows, I, b1, b2);
  return true;
}

// The pair transition where every 64-row block has an SM to itself (fusedTransitionSK, four warp sets: to 83 residues
// on an A100): a call at 68 residues 23.9 -> 18.6 us, the fold 51.2 -> 50.5 ms. false: not taken. (Two sets where an
// SM holds two or three blocks lose: 96 / 112 / 128 / 144 residues 65.3 -> 66.5, 71.1 -> 71.9, 87.2 -> 89.9,
// 100.9 -> 103.1 ms.)
#ifndef FT_SWIGLU_SETS
#define FT_SWIGLU_SETS 2
#endif
template <bool RELU>
inline bool transitionSets(float* x, size_t rows, int C, int I, const float* lnS, const float* lnO, const half* W1,
                           const half* W2, const float* b1, const float* b2) {
  constexpr int SETS = RELU ? 4 : FT_SWIGLU_SETS;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const size_t nb = (rows + 63) / 64, smem = ftSSmem<128, 4, SETS, RELU>();
  if (!smallSetsCard() || C != 128 || I != 512 || (RELU && !LF_ACC16) || nb > (size_t)sms || !fitsSmem(smem)) return false;
  const half* w1t = transitionW1Tiles<RELU>(W1, C, I, 16);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((fusedTransitionSK<128, 4, SETS, PT, RELU>), (int)smem); attr = true; }
    fusedTransitionSK<128, 4, SETS, PT, RELU><<<(unsigned)nb, 32 * 4 * SETS, smem, STREAM>>>(x, lnS, lnO, w1t, W2, rows, I, b1, b2));
  return true;
}

// one launch of a given form (the bench's arms; fusedTransitionRaw picks the form)
template <int WARPS, bool RELU = false, int MT = 1, int NC = FT_NC, int NST = 2, int C = 128>
void fusedTransitionAt(float* x, size_t rows, int I, const float* lnScale, const float* lnOffset, const half* W1,
                       const half* W2, const float* b1, const float* b2) {
  constexpr int R = 16 * WARPS * MT;
  // a V100 (sm_70): the one-tile/one-stage form AF2's ReLU transition picks there runs on Volta's own tensor core,
  // which needs both weights transposed - ftWeightsM8 makes those once. Every other device takes the form below.
  if constexpr (RELU && C == 128 && MT == 1 && NC == 16 && NST == 1) {
    if (m8Runnable()) {
      const size_t smem8 = (size_t)R * (C + 8) * 2 + (size_t)C * NC * 2 + (size_t)NC * C * 2;
      WITH_PAIR_T(
        const half* w1t8 = ftWeightsM8(W1, I, C, NC, NC, I / NC, false);
        const half* w2t8 = ftWeightsM8(W2, C, NC, NC, C, I / NC, true);
        static LF_TLS bool attr8 = false;
        if (!attr8) { smemAttr((fusedTransitionK8<C, WARPS, PT>), (int)smem8); attr8 = true; }
        fusedTransitionK8<C, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem8, STREAM>>>(
          x, lnScale, lnOffset, w1t8, w2t8, rows, I, b1, b2););
      return;
    }
  }
  size_t smem = (size_t)R * (C + 8) * 2 + NST * ftStage<C, NC, RELU>();
  const half* w1t = transitionW1Tiles<RELU>(W1, C, I, NC);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((fusedTransitionK<C, WARPS, RELU, MT, NC, PT, NST>), (int)smem); attr = true; }
    fusedTransitionK<C, WARPS, RELU, MT, NC, PT, NST><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      x, lnScale, lnOffset, w1t, W2, rows, I, b1, b2));
}
#ifndef FT_ONE_STAGE
#define FT_ONE_STAGE 1
#endif
// x += transition(x) for C = 128, f16 weights, on raw pointers (AlphaFold 2 calls it with RELU and its
// biases); false if the shape is not this kernel's or the device cannot hold its blocks
// whether fusedTransitionRaw has a form for this shape on this device (the two-tile form, else the one-tile at 4 warps)
inline bool fusedTransitionFits(size_t rows, int C, int I) {
  // (64: priced as the SwiGLU form, 21 KB, the larger of the two)
  if (C == 64) return (I % 16 == 0) && fitsSmem((size_t)16 * 4 * (64 + 8) * 2 + 2 * ftStage<64, 16>());
  if (C != 128 || I % FT_NC) return false;
  if ((rows + 127) / 128 >= MIN_BLOCKS && fitsSmem((size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16>())) return true;
  return fitsSmem((size_t)16 * 4 * (128 + 8) * 2 + 2 * ftStage<128>());
}
template <bool RELU = false>
inline bool fusedTransitionRaw(float* x, size_t rows, int C, int I, const float* lnScale, const float* lnOffset,
                               const half* W1, const half* W2, const float* b1 = nullptr, const float* b2 = nullptr) {
  if (!fusedTransitionFits(rows, C, I)) return false;
  if (C == 64) {
    // a V100 (sm_70): the tensor-core substitution the C = 128 form below takes, on the one-stage kernel. C = 64
    // (the extra MSA stack's transition) keeps its two-stage emulated path on every other device.
    if constexpr (RELU) {
      if (m8Runnable()) {
        const size_t smem8 = (size_t)64 * (64 + 8) * 2 + (size_t)64 * 16 * 2 + (size_t)16 * 64 * 2;
        WITH_PAIR_T(
          const half* w1t8 = ftWeightsM8(W1, I, 64, 16, 16, I / 16, false);
          const half* w2t8 = ftWeightsM8(W2, 64, 16, 16, 64, I / 16, true);
          static LF_TLS bool attr8 = false;
          if (!attr8) { smemAttr((fusedTransitionK8<64, 4, PT>), (int)smem8); attr8 = true; }
          fusedTransitionK8<64, 4, PT><<<(unsigned)((rows + 63) / 64), 128, smem8, STREAM>>>(
            x, lnScale, lnOffset, w1t8, w2t8, rows, I, b1, b2););
        return true;
      }
    }
    fusedTransitionAt<4, RELU, 1, 16, 2, 64>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  // two 16-row tiles a warp on 4 warps (128-row blocks, 68 KB): 1.14x the 8-warp one-tile form at 1,044
  // tokens (--bench-trans), bit-identical; where it does not fit (a T4) or the input is small, the one-tile forms
  // AF2's (ReLU) on sm_12x: one tile a warp on SIXTEEN warps, 256 rows a block (94 KB), each weight stage spread over
  // twice the rows - an RTX PRO 6000's 1,000-residue pair transition 1.20 -> 0.94 ms a call (--bench-pair: two tiles
  // on 4 warps 1.19, one tile on 8 1.03), bit-identical. AF3's SwiGLU form there is unmeasured and keeps the rule below
  if constexpr (RELU) {
    if (ccMajor() == 12 && (rows + 255) / 256 >= MIN_BLOCKS && fitsSmem((size_t)256 * (128 + 8) * 2 + 2 * ftStage<128, 16, RELU>())) {
      fusedTransitionAt<16, RELU, 1, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
      return true;
    }
  }
  // a part without cp.async (a T4: register-staged, LF_REG_STAGES): ONE weight stage, so two 64-row blocks of the one-tile
  // form fit its 64 KB SM (29 KB each) where every two-stage form held one block - 4 warps an SM
  // (a V100 takes small inputs here too: MIN_BLOCKS is an occupancy threshold, not a correctness floor, and below it
  // the two-stage form would keep an emulated MMA reachable. `m8Runnable()` limits the relaxation to Volta, so a T4
  // and every other pre-Ampere part keep the behaviour they have today.)
  if (FT_ONE_STAGE && ccMajor() < 8 && ((rows + 63) / 64 >= MIN_BLOCKS || m8Runnable()) &&
      fitsSmem((size_t)64 * (128 + 8) * 2 + ftStage<128, 16, RELU>())) {
    fusedTransitionAt<4, RELU, 1, 16, 1>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  if ((rows + 127) / 128 >= MIN_BLOCKS && fitsSmem((size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16, RELU>())) {
    static const bool oneTile = [] {
      int dev, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      // ...and where an SM holds ONE block of the two-tile form (59 KB: a GB10's 100 KB an SM), the one-tile form's two
      // (42 KB each): AF3's SwiGLU transition, OpenBind-0 with 1,536 rows on the DGX Spark, trunk 4763 -> 4703 ms at 512
      // tokens and 19072 -> 18713 at 1024, byte-identical (the 16-warp form AF2's ReLU takes on sm_12x: 4734 / 18742)
      const size_t twoTile = (size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16>();
      return (size_t)perSm >= 3 * ((size_t)64 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) || (size_t)perSm < 2 * (twoTile + 1024);
    }();
    if (oneTile) fusedTransitionAt<4, RELU, 1, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    else fusedTransitionAt<4, RELU, 2, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  int warps = (rows + 127) / 128 < MIN_BLOCKS ? 4 : 8;   // a small input: more, smaller blocks
  // no more than the device's shared memory (a T4's 64 KB takes the 4-warp form, or the unfused one)
  auto smemFor = [](int w) { return (size_t)16 * w * (128 + 8) * 2 + 2 * ftStage<128>(); };
  while (warps > 4 && !fitsSmem(smemFor(warps))) warps /= 2;
  if (!fitsSmem(smemFor(warps))) return false;
  if (warps == 4) fusedTransitionAt<4, RELU>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
  else fusedTransitionAt<8, RELU>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
  return true;
}
inline bool fusedTransition(float* x, size_t rows, int C, int I, const std::string& pre) {
  // (64 channels - the MSA's and the templates' transition: the one-tile form, on every card with cp.async)
  if (C == 64 && !PAIR16 && ccMajor() >= 8)
    return fusedTransitionRaw<false>(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                     Wh(pre + ".transition1"), Wh(pre + ".transition2"));
  if (C != 128 || I % FT_NC) return false;
  // a B200: the AF3 form on tcgen05 (pair_tc5.cuh)
  if (ptc::transTcRun(PAIR16, x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                      Wh(pre + ".transition1"), Wh(pre + ".transition2"))) return true;
  // (a small pair: four warp sets - transitionSets)
  if (transitionSets<false>(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                            Wh(pre + ".transition1"), Wh(pre + ".transition2"), nullptr, nullptr)) return true;
  return fusedTransitionRaw(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                            Wh(pre + ".transition1"), Wh(pre + ".transition2"));
}
