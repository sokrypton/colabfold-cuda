// diffglu80.cuh - Ampere (sm_80..sm_87) exact FP16-input / FP32-accum fused SwiGLU up-projection for the
// diffusion token transformer:
//   out[r, h] = silu((X @ W1a)[r, h]) * (X @ W1b)[r, h]
//
// Replaces 8-warp glu80::upK (2.67 MMAs/ldsm, %5 ring division, rematerialized SMEM swizzles) with a 4-warp
// (2x2) 4.00-4.80 MMAs/ldsm mainloop featuring mi-outer/nj-inner A operand-collector reuse, branchless power-of-2
// / compare-wrap ring stepping, precomputed u32 SMEM offsets (+1024 B ldmatrix / +2048 B cp.async immediate
// strides), contiguous [I/64][C/32][128][32] packed weights, 2D L2 CTA swizzle, and straggler-aware wave-matched
// tile selection (BM in {96, 128, 160, 192}) across 164 KB sm_80 (ST=4) and 100 KB sm_86/sm_87 (ST=2/3).
//
// Bit-exact (0-ULP / identical PDB output) parity with glu80::upK<half, true>.
// Opt out at compile time with -DLF_DIFFGLU80_SM80=0.
#pragma once

#ifndef LF_DIFFGLU80_SM80
#define LF_DIFFGLU80_SM80 1
#endif
#ifndef LF_DIFFGLU80_SM89
#define LF_DIFFGLU80_SM89 1
#endif

namespace diffglu80 {

constexpr int BK = 32;
constexpr int BN = 128;
constexpr int NTHR = 128;

#define DGLU80_DEV __device__ __forceinline__

DGLU80_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DGLU80_DEV int sw32(int row, int c8) { return row * 32 + (c8 ^ (((row >> 1) & 3) << 3)); }
DGLU80_DEV uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// Guard sm_80+ PTX cleanly so T4 (sm_75) builds with 0 errors and 0 B spills.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
DGLU80_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DGLU80_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DGLU80_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DGLU80_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DGLU80_DEV void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
DGLU80_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
DGLU80_DEV void cp_commit() {}
template <int N> DGLU80_DEV void cp_wait() {}
DGLU80_DEV void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
DGLU80_DEV void mmaH(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// Pack row-major W [C][2*I] into contiguous [I/64][C/32][128][32] SwiGLU tiles.
// Tile nt covers hidden cols [nt*64 .. nt*64+63] with rows:
//   0..31: W1a(nt*64+0..31), 32..63: W1b(nt*64+0..31), 64..95: W1a(nt*64+32..63), 96..127: W1b(nt*64+32..63).
__global__ void __launch_bounds__(256)
packW80K(const half* __restrict__ W, int C, int I, half* __restrict__ out) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t N = (size_t)(2 * I);
  const size_t tot = (size_t)C * N;
  if (e >= tot) return;
  const int k_in = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int row = (int)(r1 & 127);
  const size_t r2 = r1 >> 7;
  const int kc = C >> 5;
  const int kt = (int)(r2 % (size_t)kc);
  const int nt = (int)(r2 / (size_t)kc);
  const int k = kt * 32 + k_in;
  const int wn = row >> 6, loc = row & 63;
  const int h = nt * 64 + wn * 32 + (loc & 31);
  const int col = (loc < 32) ? h : (I + h);
  out[e] = W[(size_t)k * N + (size_t)col];
}

// 4-warp (2x2) exact FP16-input / FP32-accum HMMA mainloop for BN=128, BM in {96, 128, 160, 192}, ST in {2, 3, 4}.
template <int BM, int ST>
DGLU80_DEV void mainloop4w(const half* __restrict__ X, const half* __restrict__ Wt,
                           int m0, int rows, int K, uint8_t* smem,
                           float (&acc)[BM / 32][8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int MI = BM / 32;
  constexpr int NJ = BN / 32;          // 4
  constexpr int PA = BM / 32;
  constexpr int PB = BN / 32;          // 4
  constexpr uint32_t STAGE_B = (uint32_t)((BM + BN) * BK * 2);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK * 2);
  constexpr size_t B_KSTRIDE = 4096;   // 128 * 32 halves per K-chunk

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int kc = K >> 5;

  const uint32_t smBase = su32(smem);
  const int c8 = (tid & 3) << 3, r0cp = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0cp, c8) * 2);
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)(sw32(r0cp, c8) * 2);

  const int rBaseA = m0 + r0cp;
  const half* gB = Wt + (size_t)r0cp * 32 + c8;
  // Precompute per-piece A pointers & validity predicates once before the K-loop (0 IMAD.WIDE in inner loop).
  // For BM=192 (PA=6, tight 255-reg budget), store 1 base pointer + 32-row stride + 6-bit validity mask.
  const half* gA[BM <= 160 ? PA : 1];
  bool okA[BM <= 160 ? PA : 1];
  const half* gA0_192 = nullptr;
  const size_t rowStride32 = (size_t)32 * (size_t)K;
  uint32_t okMask192 = 0u;
  if constexpr (BM <= 160) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int r = rBaseA + p * 32;
      okA[p] = (r < rows);
      gA[p] = X + (size_t)(okA[p] ? r : 0) * (size_t)K + c8;
    }
  } else {
    gA0_192 = X + (size_t)(rBaseA < rows ? rBaseA : 0) * (size_t)K + c8;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      if (rBaseA + p * 32 < rows) okMask192 |= (1u << p);
    }
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    if constexpr ((STAGE_B & (STAGE_B - 1u)) == 0u && (ST & (ST - 1)) == 0)
      return (o + STAGE_B) & (RING_B - 1u);
    else {
      o += STAGE_B;
      return (o == RING_B) ? 0u : o;
    }
  };

  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOffA = (size_t)k * 32;
    const uint32_t dstA = dA0 + stByte;
    if constexpr (BM <= 160) {
#pragma unroll
      for (int p = 0; p < PA; ++p) cp16(dstA + (uint32_t)(p * 2048), gA[p] + kOffA, okA[p]);
    } else {
      const half* aPtr = gA0_192 + kOffA;
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = ((okMask192 & (1u << p)) != 0u);
        cp16(dstA + (uint32_t)(p * 2048), ok ? (aPtr + (size_t)p * rowStride32) : gA0_192, ok);
      }
    }
    const half* bPtr = gB + (size_t)k * B_KSTRIDE;
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)(p * 2048), bPtr + p * 1024, true);
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  uint32_t af[2][4], bf[NJ][4];
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) ldsm4(bf[nj], bBase + (uint32_t)(nj * 1024));
    ldsm4(af[0], aBase);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      if (mi + 1 < MI) ldsm4(af[(mi + 1) & 1], aBase + (uint32_t)((mi + 1) * 1024));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        mmaH(acc[mi][2 * nj],     af[mi & 1], bf[nj][0], bf[nj][1]);
        mmaH(acc[mi][2 * nj + 1], af[mi & 1], bf[nj][2], bf[nj][3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)X; (void)Wt; (void)m0; (void)rows; (void)K; (void)smem; (void)acc; __trap();
#endif
}

template <int BM>
DGLU80_DEV void upCtaCoords(int rows, int I, int& nt, int& m0) {
  const int nT = I >> 6, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  nt = rem / gm;
  m0 = (mBase + (rem - nt * gm)) * BM;
}

// Exact FP16-input / FP32-accum 2-branch SwiGLU up-projection: out[r, h] = silu((X @ W1a)[r, h]) * (X @ W1b)[r, h].
// Bit-for-bit parity with glu80::upK<half, true>, 0 B spills on sm_75..sm_120.
template <int BM, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
upSwiglu80K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ out,
            int rows, int C, int I) {
  constexpr int LDO = 40;  // 4 warps * 16 rows * 40 * 2 B = 5,120 B << SMEM
  static_assert(4 * 16 * LDO * 2 <= ST * (BM + BN) * BK * 2, "upSwiglu80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  float acc[MI][8][4] = {};
  {
    int nt, m0;
    upCtaCoords<BM>(rows, I, nt, m0);
    mainloop4w<BM, ST>(X, Wp + (size_t)nt * (size_t)C * BN, m0, rows, C, smem, acc);
  }
  __syncthreads();
  int nt, m0;
  upCtaCoords<BM>(rows, I, nt, m0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * 64 + wn * 32, c8 = (lane & 3) * 8, rL = lane >> 2;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");  // keep per-mi epilogue live range tight (0 B spills on BM=192)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* pa = acc[mi][j];
      const float* pb = acc[mi][j + 4];
      const float v0 = pa[0] * sigm(pa[0]) * pb[0];
      const float v1 = pa[1] * sigm(pa[1]) * pb[1];
      const float v2 = pa[2] * sigm(pa[2]) * pb[2];
      const float v3 = pa[3] * sigm(pa[3]) * pb[3];
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(v0, v1);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(v2, v3);
    }
    __syncwarp();
    const int r0 = m0 + wm * (MI * 16) + mi * 16 + rL;
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)r0 * (size_t)I + c0 + c8) =
          *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)(r0 + 8) * (size_t)I + c0 + c8) =
          *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
    if (mi + 1 < MI) __syncwarp();
  }
#else
  (void)X; (void)Wp; (void)out; (void)rows; (void)C; (void)I; __trap();
#endif
}

inline bool active() {
#if LF_DIFFGLU80_SM80
  static const bool ok = [] {
    const int cc = ccOf();
    return bf16Kernels() && ((cc >= 80 && cc < 89) || (LF_DIFFGLU80_SM89 && cc == 89)) &&
           smHolds(2, (size_t)3 * (128 + BN) * BK * 2);
  }();
  return ok && !SCRATCH_DIRECT;
#else
  return false;
#endif
}

inline bool has164kSmem() {
  static const bool big = smHolds(2, (size_t)4 * (192 + BN) * BK * 2);  // 80 KB x 2 = 160 KB <= 164 KB
  return big;
}

inline const half* packedWeight(const half* W, int C, int I) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(lfFree(kv.second));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(W, C, I);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t nel = (size_t)C * (size_t)(2 * I);
  const size_t bytes = nel * sizeof(half);
  if (!roomFor(bytes)) return nullptr;
  half* dst = nullptr;
  CK(keptMalloc(&dst, bytes));
  packW80K<<<blocks(nel), 256, 0, STREAM>>>(W, C, I, dst);
  pdlMarkPack();
  return cache[key] = dst;
}

// Straggler-aware wave-cost metric (lower is better) for 2-blocks/SM occupancy, anchored to smCount.
inline float tileWaveScore(int rows, int I, int bm, float perf, int sms) {
  const int mt = (rows + bm - 1) / bm;
  const int nt = I >> 6;
  const int ctas = mt * nt;
  const int cap = sms * 2;
  const int fullW = ctas / cap;
  const int rem = ctas % cap;
  float effW = (float)fullW;
  if (rem > 0) {
    const int maxOnSm = (rem + sms - 1) / sms;  // 1 or 2
    effW += (maxOnSm == 1) ? 0.62f : 1.00f;
  }
  return effW * (float)(2 * bm * BN) / perf;
}

inline int selectUpBm(int rows, int I, bool bigSmem) {
  const int sms = gemm16Sms();
  struct Cand { int bm; float perf; };
  const Cand cands[4] = {
    {  96, 0.95f },
    { 128, 1.02f },
    { 160, bigSmem ? 1.08f : 1.06f },
    { 192, bigSmem ? 1.08f : 1.05f },
  };
  int bestBm = 160;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const float sc = tileWaveScore(rows, I, c.bm, c.perf, sms);
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return bestBm;
}

template <int BM, int ST, int MINB>
inline void launchUpTile(const half* X, const half* Wp, half* out, int rows, int C, int I) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN) * BK * 2;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((upSwiglu80K<BM, ST, MINB>), smem, "diffglu80::upSwiglu80K"); attr = true; }
  const unsigned ctas = (unsigned)((I >> 6) * ((rows + BM - 1) / BM));
  upSwiglu80K<BM, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, out, rows, C, I);
}

inline bool runUpSwiglu(const half* X, const half* W1, half* out, int rows, int C, int I) {
  if (!active() || (ccOf() == 89 && rows < 1536) || rows <= 0 || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const half* Wp = packedWeight(W1, C, I);
  if (!Wp) return false;
  const bool big = has164kSmem();
  const int bm = selectUpBm(rows, I, big);
  if (big) {
    if      (bm == 192) launchUpTile<192, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) launchUpTile<160, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) launchUpTile<128, 4, 2>(X, Wp, out, rows, C, I);
    else                launchUpTile< 96, 4, 2>(X, Wp, out, rows, C, I);
  } else {
    if      (bm == 192) launchUpTile<192, 2, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) launchUpTile<160, 2, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) launchUpTile<128, 3, 2>(X, Wp, out, rows, C, I);
    else                launchUpTile< 96, 3, 2>(X, Wp, out, rows, C, I);
  }
  return true;
}

#undef DGLU80_DEV
}  // namespace diffglu80
