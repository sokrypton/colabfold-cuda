// The grouped outer product's front end in one kernel (chai-1's): LayerNorm of an alignment row's 64 channels, both
// projections (64 -> 64 left, 64 -> 64 right) on the tensor cores, the row's mask, and the group-major f16 layout
// Lg, Rg [g][row][k] the product reads - where there were a float LayerNorm, two TF32 GEMMs over float rows and a layout
// pass (51 ms of chai-1's trunk at 261 tokens x 7,907 rows on an A100; this 1.x ms a call).
// A block is 64 rows: the normed rows f16 in shared memory, their A fragments held; the two weights [k][64] side by
// side as one [64][128] B tile.
#pragma once
namespace gopm {
// (GROUPED false: the plain outer product mean's front end - AlphaFold 3's and Boltz-2's 64 -> 32 + 32 - L and R row-major
// [row][O], masked: its LayerNorm, stacked projection and mask pass in one)
constexpr int CM = 64, K = 8, R = 64, LDA = CM * 2 + 16;
template <int O> constexpr size_t SMEM = (size_t)R * LDA + (size_t)CM * (2 * O * 2 + 16);
template <int O, bool GROUPED>
__global__ void __launch_bounds__(128, 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ wl,
    const half* __restrict__ wr, const float* __restrict__ mask, half* __restrict__ Lg, half* __restrict__ Rg, size_t rows) {
  constexpr int NC = 2 * O, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  cpCommit();
  {  // LayerNorm: two adjacent lanes a row, 32 channels each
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
#pragma unroll
    for (int c = 0; c < 32; c += 2) {
      const int ch = hf * 32 + c;
      y[c >> 1] = r < rows ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                               (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                           : __floats2half2_rn(0.f, 0.f);
    }
  }
  cpWait<0>();
  __syncthreads();
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? Lg : Rg) + (GROUPED ? (size_t)(cc / K) * rows * K + (cc % K) : (size_t)cc);
    constexpr int LD = GROUPED ? K : O;
    if (ra < rows) *reinterpret_cast<half2*>(dst + ra * LD) = __floats2half2_rn(acc[nt][0] * ma, acc[nt][1] * ma);
    if (rb < rows) *reinterpret_cast<half2*>(dst + rb * LD) = __floats2half2_rn(acc[nt][2] * mb, acc[nt][3] * mb);
  }
}
inline bool has(int Cm, int o, int k) { return ccMajor() >= 8 && Cm == CM && o == 64 && k == K; }
inline bool hasPlain(int Cm, int o) { return ccMajor() >= 8 && Cm == CM && o == 32; }
inline void run(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                half* Lg, half* Rg, size_t rows) {
  inK<64, true><<<(unsigned)((rows + R - 1) / R), 128, SMEM<64>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, Lg, Rg, rows);
  CK(cudaGetLastError());
}
inline void runPlain(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                     half* L, half* Rr, size_t rows) {
  inK<32, false><<<(unsigned)((rows + R - 1) / R), 128, SMEM<32>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}
}  // namespace gopm
