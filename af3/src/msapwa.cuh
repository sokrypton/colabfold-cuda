// msapwa.cuh - the MSA's pair-weighted averaging in one kernel (sm_80 and later, f16 rows).
//   gated[s][i][h D + e] = sigmoid(gate[s][i][h D + e]) * sum_j w[h][i][j] v[s][j][h D + e]
// It was a permute of the values to head-major (msaVToHeads), a cuBLAS product a head whose long operand is strided
// across the alignment's rows (~56 TFLOP/s on an A100 at 7,907 rows x 261 tokens), and a second permute with the gate
// (msaFromHeads): 8.9 ms a block there, three passes over a [rows, tokens, heads D] tensor and two more written.
// Here a block is one head, 64 tokens i (four warps of 16) and 256 / D alignment rows s - 256 output columns (s, e) in
// its registers (128 under 32-wide heads) - and walks the keys j in chunks of 32: the weights' rows by cp.async (they stay
// in L2: heads n^2 halves), the values' rows as they lie ([s][j][D], one head's 2 D bytes of each), read for the tensor
// cores by ldmatrix.trans. The gate is read and the gated sum written in the values' own layout; no head-major copy
// exists. Measured (A100, that shape, in the fold): 4.6 ms a block. Standalone its arithmetic alone is 1.9 ms, the
// operands' stream 1.0 and the gate and the store 1.3, each near the card's memory rate.
#pragma once
namespace pwa {
constexpr int R = 64, KC = 32;
// NARROW: 128 output columns a block under 32-wide heads too - 30 KB a block where the 256-column block is 50. An sm_12x
// SM has 100 KB: it holds ONE 256-column block (Boltz-2's and Chai-1's heads; has() refused it and they kept the three-
// kernel cuBLAS path, and forced on at one block an SM it was 1% slower than that) and three of the narrow ones.
template <int D, bool NARROW = false> struct Geo {
  // (the output columns a block: 256, or 128 under 32-wide heads - their rows' padding would not leave three blocks an SM)
  static constexpr int N = D >= 32 && !NARROW ? 256 : 128, SG = N / D, NT = N / 8, LDA = KC * 2 + 16, LDB = D * 2 + 16;
  static constexpr size_t STAGE = (size_t)R * LDA + (size_t)SG * KC * LDB;
  static constexpr size_t smem() { return 2 * STAGE; }
};
template <int D, bool NARROW = false>
__global__ void __launch_bounds__(128, 3) pwaK(const half* __restrict__ v, const half* __restrict__ gate, const half* __restrict__ w,
    half* __restrict__ out, int S, int n, int ldw, int heads) {
  using G = Geo<D, NARROW>;
  constexpr int N = G::N, SG = G::SG, NT = G::NT, LDA = G::LDA, LDB = G::LDB;
  static_assert(D % 8 == 0 && N % D == 0 && (R * KC / 8) % 128 == 0 && (SG * KC * D / 8) % 128 == 0, "whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char sm[];
  const int Wd = heads * D, it = (n + R - 1) / R;
  const int b = blockIdx.x, h = b % heads, ti = (b / heads) % it, sg = b / (heads * it);
  const int i0 = ti * R, s0 = sg * SG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const half* wh = w + (size_t)h * n * ldw;
  auto issue = [&](int k0, int st) {
    unsigned char* dst = sm + st * G::STAGE;
#pragma unroll
    for (int p = threadIdx.x; p < R * KC / 8; p += 128) {
      const int r = p / (KC / 8), q = p % (KC / 8), j = k0 + q * 8;
      const bool ok = i0 + r < n && j < ldw;
      cpAsync16(dst + r * LDA + q * 16, wh + (size_t)(ok ? i0 + r : 0) * ldw + (ok ? j : 0), ok);
    }
    unsigned char* db = dst + R * LDA;
#pragma unroll
    for (int p = threadIdx.x; p < SG * KC * D / 8; p += 128) {
      const int q = p % (D / 8), row = p / (D / 8), j = k0 + row % KC, s = s0 + row / KC;
      const bool ok = s < S && j < n;
      cpAsync16(db + row * LDB + q * 16, v + ((size_t)(ok ? s : 0) * n + (ok ? j : 0)) * Wd + h * D + q * 8, ok);
    }
    cpCommit();
  };
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int chunks = (n + KC - 1) / KC;
  const bool live = i0 + warp * 16 < n;                 // (a tile's warps past the last token: no products)
  // ldmatrix's four 8x8 matrices: lanes 0-15 the k halves of one output tile, 16-31 of the next (another row s where D is 8)
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), nl = lane >> 4;
  issue(0, 0);
#pragma unroll 1
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch & 1;
    cpWait<0>();
    __syncthreads();
    if (ch + 1 < chunks) issue((ch + 1) * KC, st ^ 1);
    const unsigned char* As = sm + st * G::STAGE; const unsigned char* Bs = As + R * LDA;
    if (live) {
#pragma unroll
      for (int ks = 0; ks < KC / 16; ++ks) {
        uint32_t a[4];
        ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
          const int c = (nt + nl) * 8;
          uint32_t vb[4];
          ldsm4t(vb, Bs + ((c / D) * KC + ks * 16 + kl) * LDB + (c % D) * 2);
          mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
        }
      }
    }
  }
  if (!live) return;
  const int r0 = i0 + warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int s = s0 + (nt * 8) / D, c = h * D + (nt * 8) % D + tig * 2;
    if (s < S) {
      if (r0 < n) {
        const size_t at = ((size_t)s * n + r0) * Wd + c;
        const float2 gf = __half22float2(*reinterpret_cast<const half2*>(gate + at));
        *reinterpret_cast<half2*>(out + at) = __floats2half2_rn(acc[nt][0] * ::sigmH(gf.x), acc[nt][1] * ::sigmH(gf.y));
      }
      if (r1 < n) {
        const size_t at = ((size_t)s * n + r1) * Wd + c;
        const float2 gf = __half22float2(*reinterpret_cast<const half2*>(gate + at));
        *reinterpret_cast<half2*>(out + at) = __floats2half2_rn(acc[nt][2] * ::sigmH(gf.x), acc[nt][3] * ::sigmH(gf.y));
      }
    }
  }
}
// (32-wide heads in narrow blocks where the SM does not hold the wide ones' - an sm_12x card; PWA_NARROW=0 for the wide form)
inline bool narrow32() {
  static const bool on = ccMajor() == 12 && !(getenv("PWA_NARROW") && !atoi(getenv("PWA_NARROW")));
  return on;
}
// whether this card and head width have the kernel (three blocks an SM)
inline bool has(int d) {
  // (not on a Hopper card: the GH200 measured it behind cuBLAS there - Boltz-2's trunk 281.5 -> 284.5-286.4 ms)
  if (ccMajor() < 8 || hopperKernels() || (d != 8 && d != 16 && d != 32 && d != 64)) return false;
  const size_t bytes = d == 8 ? Geo<8>::smem() : d == 16 ? Geo<16>::smem() : d == 32 ? (narrow32() ? Geo<32, true>::smem() : Geo<32>::smem()) : Geo<64>::smem();
  return smHolds(3, bytes);
}
template <int D, bool NARROW = false>
inline void launch(const half* v, const half* gate, const half* w, half* out, int S, int n, int ldw, int heads) {
  using G = Geo<D, NARROW>;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((pwaK<D, NARROW>), (int)G::smem()); attr = true; }
  const size_t nb = (size_t)heads * ((n + R - 1) / R) * ((S + G::SG - 1) / G::SG);
  if (nb >= (1ull << 31)) { fprintf(stderr, "pwa: %zu blocks\n", nb); lfExit(1); }
  pwaK<D, NARROW><<<(unsigned)nb, 128, G::smem(), STREAM>>>(v, gate, w, out, S, n, ldw, heads);
}
// v, gate, out: [S][n][heads d]; w: [heads][n][ldw], its columns from n zero
inline void run(const half* v, const half* gate, const half* w, half* out, int S, int n, int ldw, int heads, int d) {
  if (d == 8) launch<8>(v, gate, w, out, S, n, ldw, heads);
  else if (d == 16) launch<16>(v, gate, w, out, S, n, ldw, heads);
  else if (d == 32 && narrow32()) launch<32, true>(v, gate, w, out, S, n, ldw, heads);
  else if (d == 32) launch<32>(v, gate, w, out, S, n, ldw, heads);
  else launch<64>(v, gate, w, out, S, n, ldw, heads);
}
}  // namespace pwa
