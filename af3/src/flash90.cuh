// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#pragma once
#include <cuda.h>

namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
constexpr int BQ = 64, BK = 64;
constexpr int BIAS_B = BQ * BK * 2;                           // a bias tile 8 KB
// D: the head's width - 32 (the trunk's), or 16 (the template stack's): a K or V tile is 64 keys of D halves, 4 KB or 2
template <int R, int NST, int D = 32> struct Lay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int STAGE = BIAS_B + R * 2 * KV_B;          // bias | K r, V r ...
  static constexpr int QG = R * 2 * KV_B;                      // a work item's queries and gates: Q r, G r ... (two slots)
  static constexpr int ONES = NST * STAGE, QGS = ONES + 2048, YS = QGS + 2 * QG, BARS = YS + R * BQ * D * 2;
  static constexpr int BYTES = BARS + (2 * NST + 4) * 8 + 1024;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(Lay<4, 3>::BYTES <= 232448, "flash90 shared memory");
static_assert(Lay<2, 3, 64>::BYTES <= 232448, "flash90 shared memory, 64-wide heads");

// The gate taken OUT of the attention, for a chunk whose three kernels are all Hopper's: the caller arms `want`; gin90 then writes no
// gate quarter (a quarter of qkvg's bytes, and of its own products) and says so (`in`, leaving what the gate is made of); flash90
// then reads no gate tiles and leaves O ungated (`att`); and gout90 makes the gate itself - LN(pair) Wg from the pair tile it
// already loads for the residual - and applies it to its gathered tile before the output product (`out`). A kernel that did not
// run its Hopper form leaves its flag down: the caller checks the chain is whole.
struct GateOut {
  bool want = false, in = false, att = false, out = false;
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
inline LF_TLS GateOut GATE_OUT;

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale;
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
};

#define FL90_DEVI __device__ __forceinline__
#if LF_FL90
FL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
FL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
FL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
FL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> FL90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> FL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptors: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart); the same
// tile read N-major (the transposed B: its 8-key groups 512 B apart along K); and 128-byte rows under the 128B swizzle
FL90_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
// ...and of 32 bytes (a 16-wide head's), the 32B swizzle
FL90_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
FL90_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// S[64 x 64, f16] += A[64 x 32 e4m3, registers] B[32 x 64 e4m3, K-major rows of 32 bytes] (K8)
FL90_DEVI void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, K-major]
FL90_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 32, f32] += P[64 x 16 f16, registers] V[16 x 32 f16, N-major: the transposed B]
FL90_DEVI void mmaO(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 64, f32] += P[64 x 16 f16, registers] V[16 x 64 f16, N-major] (a 64-wide head: chai-1's)
FL90_DEVI void mmaO64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 16, f32] += P[64 x 16 f16, registers] V[16 x 16 f16, N-major] (a 16-wide head)
FL90_DEVI void mmaO16(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// l[64 x 8, f32] += P[64 x 16] 1[16 x 8]
FL90_DEVI void mmaL(float (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#endif

// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  static constexpr int RR = QQ ? R / 2 : R;
  static constexpr int TQ = QQ ? 2 : 1;
  static constexpr int STG = (RB ? 0 : TQ * BIAS_B) + RR * KV_ROW;
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || !K8) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  static constexpr int QSLOTS = (RB && !K8) ? 1 : 2;
  static constexpr int O_ONES = NST * STG;
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr int O_BIASR = O_YS + R * BQ * D * 2;
  static constexpr int BIASR_T = TQ * 8;
  static constexpr int O_BARS = RB ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr int BYTES = O_BARS + (2 * NST + 2 * QSLOTS + 2) * 8;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(RBLay<4, 4, 32, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s (Q8) smem");
static_assert(RBLay<4, 3, 32, true, false, true, true>::BYTES <= 232448, "flash90 RB 1Q (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false>::BYTES <= 232448, "flash90 QQ 4s (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, false, true>::BYTES <= 232448, "flash90 RB 4s (AF2) smem");
static_assert(RBLay<4, 4, 32, true, true, false, false>::BYTES <= 232448, "flash90 QQ 4s (AF2) smem");
static_assert(RBLay<4, 3, 32, false, true, false, true>::BYTES <= 232448, "flash90 RB (D=32 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 1Q 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false, true>::BYTES <= 232448, "flash90 QQ 4s (D=32 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=64 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, false, true>::BYTES <= 232448, "flash90 4s (D=64 Q8/G8 gated) smem");

template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false>
__global__ void __launch_bounds__(R * 128 + 32, MB) flash90K(const __grid_constant__ Params p) {
#if LF_FL90
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED>;
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (SPLIT_TAIL) barInit(bEmpty, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  {   // the ones operand (any layout: every element is 1)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x3C003C00u;
  }
  __syncthreads();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
  const int G = SPLIT_TAIL ? ((int)gridDim.x / QT) : 1;
  const int qtFix = SPLIT_TAIL ? ((int)blockIdx.x % QT) : 0;
  const int grp = SPLIT_TAIL ? ((int)blockIdx.x / QT) : 0;
  const int Q = SPLIT_TAIL ? (G / p.heads) : 1;
  const int rem = SPLIT_TAIL ? (G - Q * p.heads) : 0;
  const int mainPerF = (SPLIT_TAIL && rem > 0) ? (int)(((long long)p.heads * RG) / G) : 0;
  const int mainPerC = (SPLIT_TAIL && rem > 0) ? ((mainPerF + 1 <= RG / Q) ? (mainPerF + 1) : mainPerF) : 0;
  const int tailMaxF = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerF) + rem - 1) / rem : 0;
  const int tailMaxC = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerC) + rem - 1) / rem : 0;
  const int mainPer = (SPLIT_TAIL && rem > 0) ? ((mainPerC > tailMaxC ? mainPerC : tailMaxC) < (mainPerF > tailMaxF ? mainPerF : tailMaxF) ? mainPerC : mainPerF) : 0;
  const int mainEnd = (SPLIT_TAIL && rem > 0) ? (Q * mainPer) : RG;
  const int tailPerH = (SPLIT_TAIL && rem > 0) ? (RG - mainEnd) : 0;
  const int tailTot = (SPLIT_TAIL && rem > 0) ? (p.heads * tailPerH) : 0;
  const int tIdx = SPLIT_TAIL ? (grp - Q * p.heads) : 0;
  const int tIt0 = (SPLIT_TAIL && rem > 0) ? (tailTot * tIdx) / rem : 0;
  const int tIt1 = (SPLIT_TAIL && rem > 0) ? (tailTot * (tIdx + 1)) / rem : 0;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (RB && SPLIT_TAIL) {
      if (grp >= G) return false;
      if (rem == 0) {
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int r0 = (RG * set) / Q, r1 = (RG * (set + 1)) / Q;
        const int rg = r0 + (int)kk;
        if (rg >= r1) return false;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
      if (grp < Q * p.heads) {
        if ((int)kk >= mainPer) return false;
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int rg = set * mainPer + (int)kk;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      } else {
        const int it = tIt0 + (int)kk;
        if (it >= tIt1) return false;
        h = it / tailPerH;
        const int rg = mainEnd + (it - h * tailPerH);
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      row0 = (rest % RG) * RR; h = rest / RG; cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    if (lane == 0) {
      uint32_t u = 0, k = 0, bPhase = 0;
      int curCmb = -1;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!itemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, (GATED || (!K8 && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if constexpr (Q8) tma3(qg + r * QSTR, &p.mq8, qFull + qs, h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          else tma3(qg + r * QSTR, &p.mg, qFull + qs, h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          } else if constexpr (!K8) {
            if (!p.noGate) tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !SPLIT_TAIL) {   // the pair's bias, once
        if (itemAt(0, qt, row0, h, cmb)) {
          barExpect(bBar, TQ * tiles * BIAS_B);
          for (int tq = 0; tq < TQ; ++tq)
            for (int t = 0; t < tiles; ++t) tma3(su(smem) + L::O_BIASR + (tq * tiles + t) * BIAS_B, &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
        }
      }
      issueQG(0);
      const int tIssueQ = (tiles > 2) ? 2 : (tiles - 1);
      for (; itemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && SPLIT_TAIL) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, TQ * tiles * BIAS_B);
            for (int tq = 0; tq < TQ; ++tq)
              for (int t = 0; t < tiles; ++t) tma3(su(smem) + L::O_BIASR + (tq * tiles + t) * BIAS_B, &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = u % NST;
          if (u >= NST) barWait(empty + s, ((u / NST) - 1) & 1);
          const uint32_t st = su(smem) + s * STG;
          barExpect(full + s, STG);
          constexpr int KVO = RB ? 0 : TQ * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
#pragma unroll
          for (int r = 0; r < RR; ++r) {
            if constexpr (K8) tma3(st + KVO + r * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            else tma3(st + KVO + r * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
            tma3(st + KVO + r * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        }
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const uint64_t dOnes = desc128(su(smem + L::O_ONES));
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * 16 * D;
  uint32_t u = 0, k = 0, bPhase = 0;
  int curCmb = -1;
  bool biasIn = false;
  for (;; ++k) {
    const int wr = wg % RR, wq = wg / RR;                              // this warpgroup's row and query tile of the item
    int qt, row0, h, cmb;
    if (!itemAt(k, qt, row0, h, cmb)) break;
    if constexpr (RB && SPLIT_TAIL) {
      if (cmb != curCmb) { barWait(bBar, bPhase & 1u); curCmb = cmb; ++bPhase; }
    } else if constexpr (RB) {
      if (!biasIn) { barWait(bBar, 0); biasIn = true; }
    }
    const int q0 = (qt * TQ + wq) * BQ;
    const bool live = row0 + wr < p.rows;
    // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
    const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
    if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
      if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
        const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
        }
      } else {
        auto q8 = [&](int r, int e0) -> uint32_t {
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
          float v[4] = {f0.x, f0.y, f1.x, f1.y};
          if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
          const float s4 = qs * 0.25f;
          const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
          return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
        };
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    uint32_t ga[D / 8], gb[D / 8];
    if constexpr (GATED && K8 && Q8) {
      const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
        gb[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
      }
    } else if constexpr (GATED || !K8) {
      if (GATED || !p.noGate) {
        const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
          gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
        }
      }
    }
    if constexpr (QSLOTS == 1) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
    }
    if (lane == 0) barArrive(qEmpty + qsl);
    float o[D / 2 < 16 ? 16 : D / 2], l[4];
#pragma unroll
    for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) l[i] = 0.f;
    float mx0 = -INFINITY, mx1 = -INFINITY;
    for (int t = 0; t < tiles; ++t, ++u) {
      const int s = u % NST;
      barWait(full + s, (u / NST) & 1);
      const uint32_t st = su(smem) + s * STG;
      const uint32_t bt = RB ? su(smem) + (uint32_t)(L::O_BIASR + (wq * tiles + t) * BIAS_B) : st + (uint32_t)(wq * BIAS_B);
      uint32_t S[16];
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if (t == tiles - 1) {                 // keys past n: -inf
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      const uint32_t kS = st + (RB ? 0 : TQ * BIAS_B) + wr * KV_ROW, vS = kS + K_B;
      fenceR(S);
      wgFence();
      if constexpr (K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      }
      wgCommit();
      wgWait0();
      fenceR(S);
      // the speculative softmax (flashGrid2R's SPEC): a tile whose rows stay within 2^8 of the warp's running maximum keeps it
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      float t0 = fmaxf(__low2float(x0), __high2float(x0)), t1 = fmaxf(__low2float(x1), __high2float(x1));
      bool fullStep = true;
      __half2 hn0, hn1;
      if (t > 0) {
        fullStep = __any_sync(~0u, t0 > mx0 + 8.f || t1 > mx1 + 8.f);
        if (!fullStep) { hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1); }
      }
      if (fullStep) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (t == 0) {
          mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
        } else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
#pragma unroll
          for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
        S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
      }
      fenceR(S); fenceF(o); fenceF(l);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        if constexpr (D == 64) mmaO64(o, S + 4 * kk, desc128(vS + kk * 2048));
        else if constexpr (D == 32) mmaO(o, S + 4 * kk, desc64(vS + kk * 1024)); else mmaO16(o, S + 4 * kk, desc32(vS + kk * 512));
        mmaL(l, S + 4 * kk, dOnes);
      }
      wgCommit();
      wgWait0();
      fenceF(o); fenceF(l);
      if (lane == 0) barArrive(empty + s);
    }
    if constexpr (RB && SPLIT_TAIL) {
      int nqt, nrow0, nh, ncmb;
      if (!itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(bEmpty);
      }
    }
    // o / l under the gate, staged in the warp's slice and stored as whole 16-byte pieces
    const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y); else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      if constexpr (K8 && !GATED) {
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
      } else if constexpr (GATED && K8 && Q8) {
        auto e4toF2 = [](uint32_t u16) -> float2 {
          uint32_t h2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
          return __half22float2(asH2(h2));
        };
        auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
        const float2 a = e4toF2(ga[et]), b = e4toF2(gb[et]);
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg16(a.x), o[4 * et + 1] * inv0 * sg16(a.y));
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg16(b.x), o[4 * et + 3] * inv1 * sg16(b.y));
      } else {
        // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
        // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if (!GATED && p.noGate) {
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
        } else {
          const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg(a.x), o[4 * et + 1] * inv0 * sg(a.y));
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg(b.x), o[4 * et + 3] * inv1 * sg(b.y));
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {       // (a row is D / 8 pieces of 16 bytes)
      const int uu = kk * 32 + lane, r = uu / (D / 8), c = (uu % (D / 8)) * 8, i = q0 + warp * 16 + r;
      if (live && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    __syncwarp();
  }
#endif
}

// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }

template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops) {
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, OT, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const size_t per = (size_t)1 << 20;                  // (rows a launch: the work items stay well inside an int)
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.out = out + at * ors; p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale;
    p.noGate = false;
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (rb && n <= 512) {
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
                using L1 = RBLay<4, 3, 32, true, false, true, true>;
                static LF_TLS bool attrRB1 = false;
                if (!attrRB1) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, true, false, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L1::BYTES)); attrRB1 = true; }
                flash90K<4, 3, OT, 1, 32, true, false, true, true, true><<<(unsigned)(g1 * qt1), L1::THREADS, L1::BYTES, STREAM>>>(p);
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
                using L4 = RBLay<4, 4, 32, true, true, true, true>;
                static LF_TLS bool attrRB4 = false;
                if (!attrRB4) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L4::BYTES)); attrRB4 = true; }
                flash90K<4, 4, OT, 1, 32, true, true, true, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), L4::THREADS, L4::BYTES, STREAM>>>(p);
                continue;
              }
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages (tightened K8 slot + 0 dead gate regs)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            static LF_TLS bool attrQ8S = false;
            if (!attrQ8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); attrQ8S = true; }
            flash90K<4, 4, OT, 1, 32, true, true, true, false, false><<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, OT, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, OT, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            using LG1 = RBLay<4, 4, 32, true, false, true, true, true>;
            static LF_TLS bool attrG1 = false;
            if (!attrG1) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, false, true, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LG1::BYTES)); attrG1 = true; }
            flash90K<4, 4, OT, 1, 32, true, false, true, true, true, true><<<(unsigned)(g1 * qt1), LG1::THREADS, LG1::BYTES, STREAM>>>(p);
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            using LG4 = RBLay<4, 4, 32, true, true, true, true, true>;
            static LF_TLS bool attrG4 = false;
            if (!attrG4) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LG4::BYTES)); attrG4 = true; }
            flash90K<4, 4, OT, 1, 32, true, true, true, true, false, true><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LG4::THREADS, LG4::BYTES, STREAM>>>(p);
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        static LF_TLS bool attrGS = false;
        if (!attrGS) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); attrGS = true; }
        flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true><<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        continue;
      }
      // Gated f16 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1, both half and bf16 out): resident bias to 512 tokens (1-slot QG, bit-exact!)
      // (...at an EVEN count of query tiles: this form takes them in pairs, and at an odd count the padded tile costs what the
      // resident bias saves. Protenix-2's trunk on a GH200, with / without: 144 tokens (3 tiles) 92.1 / 89.0 ms, 176 102.4 / 99.0,
      // 272 (5) 244.3 / 240.1, level at 192, 304 and 320; 208 (4) 140.9 / 146.4, 256 177.7 / 187.5, 336 (6) 343.0 / 358.7. It
      // had put OpenDDE v2 with 5CAJ's alignment BEHIND main: 996 -> 962 ms)
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, OT, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
            static LF_TLS bool attr64R = false;
            if (!attr64R) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); attr64R = true; }
            flash90K<2, 4, OT, 1, 64, true, false, true, true, true, true><<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
    }
    flash90K<R, NST, OT, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}
}  // namespace fl90
