// The outer product's front end in one kernel: LayerNorm of an alignment row's 64 channels, both projections on the
// tensor cores, the row's mask, and the f16 layout the contraction reads - where there were a LayerNorm, the projection
// GEMMs and a mask / layout pass. A block's tiles are 64 rows: the normed rows f16 in shared memory, the two weights
// [k][O] side by side as one [64][2 O] B tile. (Ported from fable-52-opt-a100 d7deaafc + 5bf946de.)
//   GROUPED (chai-1's grouped outer product, 64 -> 64 + 64, Lg, Rg [g][row][k]): 🔴 THE PROJECTIONS AT F32 ACCURACY, as
//     merge review R47 found they must be - a weight's rounding is the same in every alignment row, so it adds up
//     coherently over the thousands of rows the contraction sums and the product's LayerNorm amplifies it (TF32
//     projections put chai-1's pair 24-27% off the --f32 fold's). So each operand is split hi + lo in f16 (lo scaled by
//     2^11, its own f32 accumulator), and acc = hi*hi + (hi*lo + lo*hi) / 2^11 - an f32 product to ~2^-21. Only L and R
//     themselves are stored f16: a per-element rounding the contraction's f32 sum averages (R47: a TF32 contraction,
//     the same rounding of its operands, left the pair no farther from --f32). The weights are read in f32, the split
//     made once a block, which takes GT tiles to spread it.
//   plain (AlphaFold 3's / Boltz-2's 64 -> 32 + 32, L and R row-major [row][O]): f16 weights and normed rows, f32
//     accumulation, f16 L and R - main's own arithmetic (its stacked projection is f16 on the fast path).
#pragma once
namespace gopm {
constexpr int CM = 64, K = 8, R = 64, LDA = CM * 2 + 16;
constexpr int GT = 4;                       // (64-row tiles a grouped block: the weights' split once per 256 rows)
template <int O, bool GROUPED> constexpr int TILES = GROUPED ? GT : 1;
template <int O, bool GROUPED> constexpr size_t SMEM = (GROUPED ? 2 : 1) * ((size_t)R * LDA + (size_t)CM * (2 * O * 2 + 16));
constexpr float LO_SCALE = 2048.f, LO_INV = 1.f / 2048.f;
// GROUPED: wl, wr f32 [CM][O]; plain: f16
template <int O, bool GROUPED>
__global__ void __launch_bounds__(128, GROUPED ? 2 : 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const void* __restrict__ wlv,
    const void* __restrict__ wrv, const float* __restrict__ mask, half* __restrict__ Lg, half* __restrict__ Rg, size_t rows) {
  constexpr int NC = 2 * O, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  unsigned char* Asl = Bs + (size_t)CM * LDB; unsigned char* Bsl = Asl + (size_t)R * LDA;   // (GROUPED: the lo halves)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  if constexpr (GROUPED) {     // the weights' hi / lo split, f32 read once a block
    const float* wl = (const float*)wlv; const float* wr = (const float*)wrv;
    for (int p = threadIdx.x; p < CM * NC / 4; p += 128) {
      const int k = p / (NC / 4), q = p % (NC / 4), c = q * 4, cc = c & (O - 1);
      const float4 w = *reinterpret_cast<const float4*>((c < O ? wl : wr) + (size_t)k * O + cc);
      const __half2 h0 = __floats2half2_rn(w.x, w.y), h1 = __floats2half2_rn(w.z, w.w);
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      __half2* dh = reinterpret_cast<__half2*>(Bs + k * LDB + c * 2);
      __half2* dl = reinterpret_cast<__half2*>(Bsl + k * LDB + c * 2);
      dh[0] = h0; dh[1] = h1;
      dl[0] = __floats2half2_rn((w.x - f0.x) * LO_SCALE, (w.y - f0.y) * LO_SCALE);
      dl[1] = __floats2half2_rn((w.z - f1.x) * LO_SCALE, (w.w - f1.y) * LO_SCALE);
    }
  } else {
    const half* wl = (const half*)wlv; const half* wr = (const half*)wrv;
#pragma unroll
    for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
      const int k = p / (NC / 8), q = p % (NC / 8);
      cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
    }
    cpCommit();
  }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int tile = 0; tile < TILES<O, GROUPED>; ++tile) {
    const size_t row0 = ((size_t)blockIdx.x * TILES<O, GROUPED> + tile) * R;
    if (row0 >= rows) break;
    // LayerNorm (layerNormK's arithmetic, eps 1e-5): two adjacent lanes a row, 32 channels each - a warp writes its own
    // 16 rows of As, the rows its MMAs read, so a warp barrier orders them
    __syncwarp();
    {
      const int lr = threadIdx.x >> 1, hf = threadIdx.x & 1;
      const size_t r = row0 + lr;
      float xv[32], s = 0.f, ss = 0.f;
      const float4* x = reinterpret_cast<const float4*>(msa + (r < rows ? r : 0) * CM + hf * 32);
#pragma unroll
      for (int q = 0; q < 8; ++q) { const float4 v = x[q]; xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w; }
#pragma unroll
      for (int c = 0; c < 32; ++c) { s += xv[c]; ss += xv[c] * xv[c]; }
      s += __shfl_xor_sync(~0u, s, 1); ss += __shfl_xor_sync(~0u, ss, 1);
      const float mean = s / CM, inv = r < rows ? rsqrtf(ss / CM - mean * mean + 1e-5f) : 0.f;
      half2* y = reinterpret_cast<half2*>(As + lr * LDA + hf * 64);
      half2* yl = reinterpret_cast<half2*>(Asl + lr * LDA + hf * 64);
#pragma unroll
      for (int c = 0; c < 32; c += 2) {
        const int ch = hf * 32 + c;
        const float v0 = r < rows ? (xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch) : 0.f;
        const float v1 = r < rows ? (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1) : 0.f;
        const __half2 h = __floats2half2_rn(v0, v1);
        y[c >> 1] = h;
        if constexpr (GROUPED) {
          const float2 f = __half22float2(h);
          yl[c >> 1] = __floats2half2_rn((v0 - f.x) * LO_SCALE, (v1 - f.y) * LO_SCALE);
        }
      }
    }
    if (tile == 0) {
      if constexpr (!GROUPED) cpWait<0>();
      __syncthreads();       // (the B tile, whole)
    } else __syncwarp();
    float acc[NC / 8][4], accl[GROUPED ? NC / 8 : 1][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    if constexpr (GROUPED) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { accl[nt][0] = 0.f; accl[nt][1] = 0.f; accl[nt][2] = 0.f; accl[nt][3] = 0.f; }
    }
#pragma unroll
    for (int ks = 0; ks < CM / 16; ++ks) {
      uint32_t a[4], al[4];
      const size_t ao = (size_t)(warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16;
      ldsm4(a, As + ao);
      if constexpr (GROUPED) ldsm4(al, Asl + ao);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        const size_t bo = (size_t)(ks * 16 + kl) * LDB + (nt * 8 + cl) * 2;
        uint32_t vb[4];
        ldsm4t(vb, Bs + bo);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
        if constexpr (GROUPED) {
          uint32_t vl[4];
          ldsm4t(vl, Bsl + bo);
          mma16816(accl[nt], a, vl[0], vl[1]); mma16816(accl[nt + 1], a, vl[2], vl[3]);
          mma16816(accl[nt], al, vb[0], vb[1]); mma16816(accl[nt + 1], al, vb[2], vb[3]);
        }
      }
    }
    const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
    const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      if constexpr (GROUPED) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] += accl[nt][e] * LO_INV;
      }
      const int c = nt * 8 + tig * 2, cc = c & (O - 1);
      half* dst = (c < O ? Lg : Rg) + (GROUPED ? (size_t)(cc / K) * rows * K + (cc % K) : (size_t)cc);
      constexpr int LD = GROUPED ? K : O;
      if (ra < rows) *reinterpret_cast<half2*>(dst + ra * LD) = __floats2half2_rn(acc[nt][0] * ma, acc[nt][1] * ma);
      if (rb < rows) *reinterpret_cast<half2*>(dst + rb * LD) = __floats2half2_rn(acc[nt][2] * mb, acc[nt][3] * mb);
    }
  }
}
#ifndef LF_GOPM_IN
#define LF_GOPM_IN 1
#endif
// whether the fused front end takes this shape on this card (sm_80+: cp.async, ldmatrix; 52 KB a grouped block, 26 KB
// a plain one - every sm_80+ card's shared memory)
inline bool has(int Cm, int o, int k) { return LF_GOPM_IN && ccMajor() >= 8 && Cm == CM && o == 64 && k == K && fitsSmem(SMEM<64, true>); }
inline bool hasPlain(int Cm, int o) { return LF_GOPM_IN && ccMajor() >= 8 && Cm == CM && o == 32 && fitsSmem(SMEM<32, false>); }
template <int O, bool GROUPED>
inline void launch(const float* msa, const float* lnS, const float* lnO, const void* wl, const void* wr, const float* mask,
                   half* L, half* Rr, size_t rows) {
  constexpr size_t smem = SMEM<O, GROUPED>;
  if constexpr (smem > 48 * 1024) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((inK<O, GROUPED>), (int)smem); attr = true; }
  }
  const size_t per = (size_t)R * TILES<O, GROUPED>;
  inK<O, GROUPED><<<(unsigned)((rows + per - 1) / per), 128, smem, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}
// chai-1's: wl, wr f32 [64][64]; Lg, Rg [8][rows][8] f16
inline void run(const float* msa, const float* lnS, const float* lnO, const float* wl, const float* wr, const float* mask,
                half* Lg, half* Rg, size_t rows) {
  launch<64, true>(msa, lnS, lnO, wl, wr, mask, Lg, Rg, rows);
}
// the plain outer product's: wl, wr f16 [64][32]; L, R [rows][32] f16
inline void runPlain(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                     half* L, half* Rr, size_t rows) {
  launch<32, false>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
}
}  // namespace gopm
