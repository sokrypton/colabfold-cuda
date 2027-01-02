#pragma once
#include "../../af3/src/kshard.h"
// ESMFold2's trunk across several GPUs (--gpus=N): af3's ranks and shared buffers (multigpu.cuh) and its sharded
// triangle (sharded.cuh's triangleOn, ESMFold2's weight names through sh::WNAME). A trunk block is two triangle
// multiplications and a transition - no attention - so each rank holds its rows of the pair (bf16, as EF2_Z16 holds it
// whole), the recycle and the streamed z_init are row-local, the transition runs on the rank's own rows, and only the
// triangles exchange. The pair stays sharded for the distogram and denoiser setup. Each rank keeps its
// share on the device or parks it on the host while sampling. confidenceHeadSharded uses the shares
// again. After scoring the last sample, finishSplit() releases the buffers and the nonzero ranks leave.
#include <utility>
#include "inference.cuh"
#include "trunk.cuh"
#include "msa.cuh"
#include "../../af3/src/multigpu.cuh"
#include "../../af3/src/sharded.cuh"

// this rank's rows of the trunk's pair (the shared buffer the trunk leaves them in)
inline mg::Shared* EF2_ZS = nullptr;
struct B16Host { void* p = nullptr; size_t have = 0, bytes = 0; };
// this rank's share in pinned host memory: through the sampler (parkShareEf2), and through the released models'
// language-model blocks on a card short of room (shardedParcaeEf2)
inline B16Host EF2_SHARE_HOST{};
// ONE rank with room (--define=LF_EF2_SPLIT1_ROOM=1): from the second pass the alignment encoder's pair stays on the
// device instead of a pinned host buffer, and z is parked through a later pass's encoders only if the first pass had to park it. The first
// pass already holds z, the injection, the encoder's pair and the blocks' scratch together, and cudaMemGetInfo does not
// count the scratch pool's bytes - so from the second pass the room test parked every pass of a 4,096-token fold on
// 80 GB (38 GB free against 48 asked). 157.9 -> 137.3 s trunk there, the same files
#ifndef LF_EF2_SPLIT1_ROOM
#define LF_EF2_SPLIT1_ROOM 0
#endif
inline __nv_bfloat16* EF2_ZI_DEV = nullptr;
inline size_t EF2_ZI_DEV_HAVE = 0;
inline void freeEf2ZiDev() { if (EF2_ZI_DEV) CK(cudaFree(EF2_ZI_DEV)); EF2_ZI_DEV = nullptr; EF2_ZI_DEV_HAVE = 0; }
inline bool ef2ZiOnDevice(size_t bytes) { return bytes && EF2_ZI_DEV_HAVE >= bytes; }
inline void* shareHost(size_t bytes) {
  if (EF2_SHARE_HOST.have < bytes) {
    if (EF2_SHARE_HOST.p) { void* old = EF2_SHARE_HOST.p; EF2_SHARE_HOST.p = nullptr; EF2_SHARE_HOST.have = 0; CK(cudaFreeHost(old)); }
    if (cudaMallocHost(&EF2_SHARE_HOST.p, std::max<size_t>(bytes, 1)) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory to park this GPU's share of the pair\n", bytes / 1e9); lfExit(1);
    }
    EF2_SHARE_HOST.have = bytes;
  }
  return EF2_SHARE_HOST.p;
}
inline std::string ef2WeightName(const std::string& pre, const char* leaf) { return "f/" + pre + "/" + leaf; }

// a run of trunk blocks (two triangles and a transition each) on a sharded pair: S's rows, `held` of them on this rank
// (bf16 operands on every card, here and below: the FP8 form has neither the incoming direction nor the rounds)
#ifndef LF_EF2_SPLIT1_FAST
#define LF_EF2_SPLIT1_FAST 0
#endif
inline void shardedBlocksEf2(mg::Shared& S, size_t held, int T, int C, const std::string& prefix, int from, int to) {
#if LF_EF2_SPLIT1_FAST
  // ONE rank holds every row: its share is the whole bf16 pair [T][T][C] (rowsOf's rows from 0, stride T C - EF2_Z16's
  // form), so the ordinary trunk's blocks run on it in place (their Hopper and FP8 kernels, their own room checks),
  // where the sharded triangle's portable kernels ran 2.7x the ordinary trunk at 2,048 tokens
  // (only where the ordinary blocks take a bf16 pair - the fast fused forms at C = 256, as ef2.cu's bf16 admission:
  //  below them, or under --f32, a forced split would reach float paths that read the share as f32)
  if (mg::WORLD == 1 && held == (size_t)T * T && from < to && FAST && C == 256 && T >= fused256MinTokens() && fused256Fits()) {
    const size_t P = (size_t)T * T;
    float* ones = scratch<float>("split1.mask", P);
    fillK<<<blocks(P), 256, 0, STREAM>>>(ones, 1.f, P);
    struct Restore {       // (restored however the blocks return, a failed job's throw included)
      const float* ones; bool z16;
      ~Restore() { tri90::ONES_MASK = ones; EF2_Z16 = z16; }
    } restore{ tri90::ONES_MASK, EF2_Z16 };
    tri90::ONES_MASK = ones; EF2_Z16 = true;
    trunkBlocks(reinterpret_cast<float*>(S.local), ones, T, C, prefix, from, to);
    return;
  }
#endif
  PAIR16 = true;
  for (int b = from; b < to; ++b) {
    const std::string B = prefix + "/" + std::to_string(b) + "/";
    sh::triangleOn<__nv_bfloat16>(S, nullptr, T, C, B + "triangleMultiplicationOutgoing", false, false);
    sh::triangleOn<__nv_bfloat16>(S, nullptr, T, C, B + "triangleMultiplicationIncoming", false, true);
    if (held) transition256(reinterpret_cast<float*>(S.local), held, C, B + "pairTransition/");
    mg::fence();                                     // (the next block's triangle reads every rank's rows)
  }
  PAIR16 = false;
}

// ---- the full ESMFold2's alignment encoder across the ranks (msa.cuh's msaEncode, the pair sharded) ----
// The alignment's own state m [S][T][Cm] is small beside the pair (1,024 rows at most) and every rank holds it whole,
// computing the same m; the pair is this rank's rows (bf16). A block: the outer product mean onto this rank's rows (m is
// all it reads); the pair-weighted averaging of this rank's TOKENS (their rows of the pair give their weights over every
// j), those tokens' new m all-gathered so every rank has the whole m again, the MSA transition on it; the pair block
// as the trunk's (the sharded triangles, the transition on own rows).
inline const float* EF2_MG_SINPUTS = nullptr;
inline int EF2_MG_SI = 0;
inline B16Host EF2_ZI_HOST{};                 // this rank's rows of the encoder's pair, pinned: added into the injection every pass
// At a boundary where both old contents are dead, borrow the larger pinned
// allocation. If both are short, grow the larger one and retain the smaller.
inline void preferEf2Host(B16Host& dst, B16Host& spare, size_t bytes) {
  if (dst.have < bytes && spare.have > dst.have) std::swap(dst, spare);
}
__global__ void opmAddClamped16K(__nv_bfloat16* pair, const float* X, const float* b, const float* count, int bi, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  pair[t] = __float2bfloat16(__bfloat162float(pair[t]) + (X[t] + b[c]) / fmaxf(count[ij], 1.f));
}
#else
;
#endif
// o [h][il][s][e] (this rank's tokens lo + il), gate [s][T][Wd] -> out [s][il][h d + e], times sigmoid(gate)
__global__ void pwaFromHeadsRowsK(const float* o, const float* gate, float* out, int S, int T, int lo, int rowsN, int heads, int d)
#if LF_OWN(0)
{
  const int Wd = heads * d;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * rowsN * Wd) return;
  int c = (int)(t % Wd); size_t si = t / Wd; int il = (int)(si % rowsN), s = (int)(si / rowsN);
  int h = c / d, e = c % d;
  out[t] = o[(((size_t)h * rowsN + il) * S + s) * d + e] / (1.f + expf(-gate[((size_t)s * T + lo + il) * Wd + c]));
}
#else
;
#endif
// G [token][s][c] = m [s][token][c] + delta [s][il][c], this rank's tokens
__global__ void pwaScatterK(const float* m, const float* delta, float* G, int s0, int sc, int S, int T, int lo, int rowsN, int Cm)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)sc * rowsN * Cm) return;
  int c = (int)(t % Cm); size_t si = t / Cm; int il = (int)(si % rowsN), s = (int)(si / rowsN);
  G[((size_t)(lo + il) * S + s0 + s) * Cm + c] = m[((size_t)(s0 + s) * T + lo + il) * Cm + c] + delta[t];
}
#else
;
#endif
__global__ void msaFromGatherK(const float* G, float* m, int S, int T, int Cm)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * Cm) return;
  int c = (int)(t % Cm); size_t st = t / Cm; int tok = (int)(st % T), s = (int)(st / T);
  m[t] = G[((size_t)tok * S + s) * Cm + c];
}
#else
;
#endif
__global__ void addBf16K(__nv_bfloat16* x, const __nv_bfloat16* y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = __float2bfloat16(__bfloat162float(x[t]) + __bfloat162float(y[t]));
}
#else
;
#endif
// msaOuterProductMean's, onto this rank's rows [lo, lo + rowsN) of the bf16 pair (pl: those rows)
inline void msaOuterProductMeanShare(__nv_bfloat16* pl, const float* m, const float* mask, int S, int T, int Cm, int C,
                                     int lo, int rowsN, const std::string& Bn) {
  const int Hh = (int)M.meta("meta/opmHidden");
  size_t rows = (size_t)S * T;
  float* ln = scratch<float>("msa.ln", rows * Cm);
  layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* x = scratch<float>("msa.opmx", rows * 2 * Hh);
  gemm(ln, F(Bn + "projection"), x, rows, Cm, 2 * Hh);
  float* a = scratch<float>("msa.opma", rows * Hh); float* b = scratch<float>("msa.opmb", rows * Hh);
  opmSplitK<<<blocks(rows * Hh), 256, 0, STREAM>>>(x, mask, a, b, rows, Hh);
  const float one = 1.f, zero = 0.f;
  size_t per = (size_t)T * (2 * Hh * Hh + C) * 4;
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / per));
  float* count = scratch<float>("msa.count", (size_t)Bi * T);      // count[i][j] = sum_s mask[s][i] mask[s][j], a block of i
  float* P = scratch<float>("msa.opmP", (size_t)Bi * T * Hh * Hh);
  float* Pp = scratch<float>("msa.opmPp", (size_t)Bi * T * Hh * Hh);
  float* X = scratch<float>("msa.opmX", (size_t)Bi * T * C);
  for (int i0 = lo; i0 < lo + rowsN; i0 += Bi) {
    int bi = std::min(Bi, lo + rowsN - i0);
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, bi, S, &one, mask, T, mask + i0, T, &zero, count, T));
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &one, b, T * Hh, a + (size_t)i0 * Hh, T * Hh, &zero,
                   P, T * Hh));
    opmPermuteEf2K<<<blocks((size_t)bi * T * Hh * Hh), 256, 0, STREAM>>>(P, Pp, bi, T, Hh);
    gemm(Pp, F(Bn + "output"), X, (size_t)bi * T, Hh * Hh, C);
    opmAddClamped16K<<<blocks((size_t)bi * T * C), 256, 0, STREAM>>>(pl + (size_t)(i0 - lo) * T * C, X, F(Bn + "outputBias"), count, bi, T, C);
  }
}
// msaPairWeightedAveraging's for this rank's tokens: their new m rows into G [token][s][c] (the caller gathers it)
inline void msaPairWeightedAveragingShare(const float* m, const __nv_bfloat16* pl, float* G, int S, int T, int Cm, int C,
                                          int lo, int rowsN, const std::string& Bn) {
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  size_t rows = (size_t)S * T, held = (size_t)rowsN * T;
  float* ln = scratch<float>("msa.ln", rows * Cm);
  layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* flat = scratch<float>("msa.flat", held * heads);
  size_t chunk = std::min<size_t>(held, ((size_t)64 << 20) / (4 * (size_t)C));
  float* pc = scratch<float>("msa.pc", chunk * C); float* pln = scratch<float>("msa.pln", chunk * C);
  for (size_t r0 = 0; r0 < held; r0 += chunk) {
    size_t r = std::min(chunk, held - r0);
    ef2FromBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(pl + r0 * C, pc, r * C);
    layerNorm(pc, pln, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
    gemm(pln, F(Bn + "pairLogits"), flat + r0 * heads, r, C, heads);
  }
  float* w = scratch<float>("msa.w", (size_t)heads * held);
  pwaSoftmaxK<<<(unsigned)(heads * rowsN), 128, 0, STREAM>>>(flat, w, T, heads, rowsN);
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * Wd * 4)));
  float* v = scratch<float>("msa.v", (size_t)Sc * T * Wd); float* vh = scratch<float>("msa.vh", (size_t)Sc * T * Wd);
  float* oh = scratch<float>("msa.oh", (size_t)Sc * rowsN * Wd); float* g = scratch<float>("msa.g", (size_t)Sc * T * Wd);
  float* vo = scratch<float>("msa.vo", (size_t)Sc * rowsN * Wd); float* dm = scratch<float>("msa.dm", (size_t)Sc * rowsN * Cm);
  const float one = 1.f, zero = 0.f;
  for (int s0 = 0; s0 < S; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T, co = (size_t)sc * rowsN;
    const float* lnc = ln + (size_t)s0 * T * Cm;
    gemm(lnc, F(Bn + "value"), v, cr, Cm, Wd);
    pwaToHeadsK<<<blocks(cr * Wd), 256, 0, STREAM>>>(v, vh, sc, T, heads, d);
    // per head: O_h (rowsN x sc d) = W_h (rowsN x T) V_h (T x sc d); col-major O^T = V^T W^T
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, rowsN, T, &one, vh, sc * d, (long long)T * sc * d, w, T,
                                 (long long)held, &zero, oh, sc * d, (long long)rowsN * sc * d, heads));
    gemm(lnc, F(Bn + "gate"), g, cr, Cm, Wd);
    pwaFromHeadsRowsK<<<blocks(co * Wd), 256, 0, STREAM>>>(oh, g, vo, sc, T, lo, rowsN, heads, d);
    gemm(vo, F(Bn + "output"), dm, co, Wd, Cm);
    pwaScatterK<<<blocks(co * Cm), 256, 0, STREAM>>>(m, dm, G, s0, sc, S, T, lo, rowsN, Cm);
  }
}
// z_init through the encoder on this rank's rows, in the shared buffer eS (the injection's, free at a pass's start); the
// result left in this rank's pinned host buffer (EF2_ZI_HOST)
#ifndef LF_EF2_SPLIT1_MSA16
#define LF_EF2_SPLIT1_MSA16 0
#endif
inline void shardedMsaEncodeEf2(mg::Shared& eS, int T, int C, uint64_t seed, int pass, const InferenceOptions& opts) {
  using B16 = __nv_bfloat16;
  int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi);
  const int rowsN = sh::storedRows(T, mg::RANK);
  const size_t held = (size_t)rowsN * T, off = (size_t)lo * T * C, heldBytes = held * C * 2;
  const ZInitStream& zs = ZINIT_STREAM;
  const int Cm = (int)M.meta("meta/msaChannels"), Si = EF2_MG_SI;
  B16* el = (B16*)eS.local;
  if (held) CK(cudaMemsetAsync(el, 0, heldBytes, STREAM));
  const int bi = lmPairBlock(T, C);
  for (int i0 = lo; i0 < lo + rowsN; i0 += bi) {       // z_init, without the language model's term
    const int b = std::min(bi, lo + rowsN - i0); const size_t cells = (size_t)b * T;
    zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(el - off, zs.rows, zs.cols, relIdx(), BONDS,
                                                         F("featuriser/tokenBonds"), (const float*)nullptr, T, C, (size_t)i0 * T, cells);
  }
  MsaDraw dr = msaDraw(T, seed, false, pass, opts.msaDepth, opts.msaMask);
  const int S = dr.S; const size_t R = (size_t)S * T;
  int* rowsD = scratch<int>("msak.rows", R); float* delD = scratch<float>("msak.del", R); float* maskD = scratch<float>("msak.mask", R);
  CK(cudaMemcpyAsync(rowsD, dr.rows.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(delD, dr.del.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(maskD, dr.mask.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));                 // (dr's vectors are this call's)
  float* fromInputs = scratch<float>("msak.fromInputs", (size_t)T * Cm);
  gemm(EF2_MG_SINPUTS, F("msaEncoder/projectInputs"), fromInputs, T, Si, Cm);
#if LF_EF2_SPLIT1_MSA16
  // ONE rank: its rows are the whole bf16 pair (EF2_Z16's layout), so the one-GPU bf16 encoder's blocks (msa16: the fused
  // outer product mean, its pair-weighted averaging and transition, the ordinary trunk blocks) run on it in place - as
  // msa16::on() would choose but for ef2Pair16, which is what sent the fold here. The f32 encoder below spent ~10 s of a
  // 2,048-token fold's 39 in its outer products' TF32 GEMMs and permutes
  {
    const int Hh = (int)M.meta("meta/opmHidden"), d = (int)M.meta("meta/msaHeadWidth"), Wd = (int)M.meta("meta/msaHeads") * d;
    const size_t P = (size_t)T * T;
    // (ef2Pair16's own conditions but its room vote: the fused forms' length and size, bf16 tensor cores - encodeBlocks'
    //  trunk blocks and its pair-weighted averaging's bf16 GEMMs need them)
    if (mg::WORLD == 1 && lo == 0 && rowsN == T && LF_EF2_MSA_BF16 && msaUseF16() && C == 256 && Cm == 128 && Hh == 32 &&
        T >= fused256MinTokens() && fused256Fits() && fused256Big() && bf16Mma() &&
        (d == 16 || d == 32) && (Wd & 7) == 0 && fitsSmem(PH_SMEM) && P * Hh * (Hh >> 3) < (1ull << 32)) {
      B16* m16 = scratch<B16>("msak.m16", R * Cm);
      msa16::msaEmbedEf2Bf16V<<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs, m16, R, T, Cm);
      float* count = scratch<float>("msak.count", P);          // count[i][j] = sum_s mask[s][i] mask[s][j]
      const float one = 1.f, zero = 0.f;
      CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, S, &one, maskD, T, maskD, T, &zero, count, T));
      float* pmask = scratch<float>("msak.pmask", P);
      fillK<<<blocks(P), 256, 0, STREAM>>>(pmask, 1.f, P);
      msa16::encodeBlocks(el, el, m16, maskD, count, pmask, S, T, Cm, C);
      goto encoded;
    }
  }
#endif
  {
  float* m = scratch<float>("msak.m", R * Cm);       // (the f32 encoder's rows: only where msa16 declines)
  msaEmbedEf2K<<<blocks(R * Cm), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs, m, R, T, Cm);
  mg::Shared& gS = mg::shared("ef2.msa.g", std::max<size_t>((size_t)sh::padded(T) * S * Cm * 4, 16));
  float* G = (float*)gS.local;
  const int blocksN = (int)M.meta("meta/msaBlocks");
  for (int b = 0; b < blocksN; ++b) {
    std::string Bn = "msaEncoder/blocks/" + std::to_string(b) + "/";
    if (rowsN) msaOuterProductMeanShare(el, m, maskD, S, T, Cm, C, lo, rowsN, Bn + "outerProductMean/");
    if (M.has("f/" + Bn + "pairWeightedAveraging/value")) {
      if (rowsN) msaPairWeightedAveragingShare(m, el, G, S, T, Cm, C, lo, rowsN, Bn + "pairWeightedAveraging/");
      mg::allGather(gS, (size_t)lo * S * Cm * 4, (size_t)rowsN * S * Cm * 4);
      mg::fence();                                   // (every rank's tokens of G written)
      msaFromGatherK<<<blocks(R * Cm), 256, 0, STREAM>>>(G, m, S, T, Cm);
      msaTransition(m, R, Cm, Bn + "msaTransition/");
    }
    mg::fence();                                     // (every rank's rows of the pair written: the triangle reads them all)
    shardedBlocksEf2(eS, held, T, C, "msaEncoder/blocks", b, b + 1);
  }
  mg::release({ "ef2.msa.g" }, mg::FREE);
  }
#if LF_EF2_SPLIT1_MSA16
encoded:
#endif
  releaseScratch({ "msa.", "msak.", "msah." });
  const bool zdev = ef2ZiOnDevice(heldBytes);
  if (!zdev && EF2_ZI_HOST.have < heldBytes) {
    if (EF2_ZI_HOST.p) { void* old = EF2_ZI_HOST.p; EF2_ZI_HOST.p = nullptr; EF2_ZI_HOST.have = 0; CK(cudaFreeHost(old)); }
    if (cudaMallocHost(&EF2_ZI_HOST.p, std::max<size_t>(heldBytes, 1)) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory for this GPU's rows of the alignment encoder's pair\n", heldBytes / 1e9); lfExit(1);
    }
    EF2_ZI_HOST.have = heldBytes;
  }
  if (zdev) CK(cudaMemcpyAsync(EF2_ZI_DEV, el, heldBytes, cudaMemcpyDeviceToDevice, STREAM));
  else if (heldBytes) CK(cudaMemcpyAsync(EF2_ZI_HOST.p, el, heldBytes, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
}

// The released models' recycle (trunk.cuh's foldingTrunk, its parcae branch) on this rank's rows: z starts as the same
// truncated noise one GPU draws there; each pass the language model's pair - made a block of rows at a time from the
// per-token states, as the streamed z_init makes it - is dropped out (the same draws) into a second share, the
// injection, refined by the language model's own pair blocks, given z_init, LayerNorm'd, projected and folded into a
// per-channel decay of z, and the trunk's blocks run; after the last pass the readout and the coda. The injection is a
// share of its own beside z (17.5 GB a rank at 16,549 tokens on 8): z and the injection bf16, their arithmetic f32
// (the injection a share only from a pass's start to its decay update - the trunk's blocks run beside z alone - and, where
// every rank cannot hold the triangle's whole form beside the two, z in pinned host memory while the language model's
// blocks run on the injection: three shares a rank, 30.6 GB each at 21,874 tokens on 8, do not fit 80 GB)
inline void shardedParcaeEf2(int T, int C, int loops, uint64_t seed, const InferenceOptions& opts) {
  using B16 = __nv_bfloat16;
  int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi);
  const int rows = sh::storedRows(T, mg::RANK);
  const size_t held = (size_t)rows * T, off = (size_t)lo * T * C;
  const ZInitStream& zs = ZINIT_STREAM;
  if (zs.P != C) { fprintf(stderr, "the parcae recycle injects the language model's pair: %d channels, the trunk's %d\n", zs.P, C); lfExit(1); }
  const float p = opts.lmDropout;
  const int blocksN = (int)M.meta("meta/blocks"), lmBlocks = (int)M.meta("meta/lmEncoderBlocks"),
            codaBlocks = (int)M.meta("meta/codaBlocks");
  const size_t shareBytes = mg::sharedBuffers().at("sh.z").bytes, heldBytes = held * C * 2;
  B16* zl = (B16*)mg::sharedBuffers().at("sh.z").local;
  if (held) truncNormalK<B16><<<blocks(held * C), 256, 0, STREAM>>>(zl, held * C, sqrtf(2.f / (5.f * C)), seed ^ 0x5eedull, off);
  const int bi = lmPairBlock(T, C);
  const size_t chunk = std::min<size_t>(std::max<size_t>(held, 1), ((size_t)64 << 20) / (4 * (size_t)C));
  float* xn = scratch<float>("trunk.xn", chunk * C); float* y = scratch<float>("trunk.y", chunk * C);
  // the full model: the alignment encoder's pair, made before the first pass (and every pass, where the alignment is
  // deeper than a draw - each pass's own rows, as EF2_PASS_MSA on one GPU) and added into the injection from host memory
  const bool msa = hasMsaEncoder();
  const bool msaEveryPass = msa && (int)M.meta("meta/msa_depth") > opts.msaDepth;
  bool parkedFirst = true;
  for (int loop = 0; loop < loops; ++loop) {
    size_t f = 0, t = 0; CK(cudaMemGetInfo(&f, &t));
    const bool park = (LF_EF2_SPLIT1_ROOM && mg::WORLD == 1 && loop > 0 && !parkedFirst)
                          ? false : !mg::everyRankHas(shareBytes + sh::wholeFormBytes(T, C, 2) + t / 16);
    if (loop == 0) parkedFirst = park;
    // Only move an MSA allocation before its first use. A later pass may
    // need that first result, even when it does not call the encoder.
    if (msa && loop == 0 && !park) preferEf2Host(EF2_ZI_HOST, EF2_SHARE_HOST, heldBytes);
    if (!msa && park) preferEf2Host(EF2_SHARE_HOST, EF2_ZI_HOST, heldBytes);
    if (park) {                                        // z waits in host memory through the encoders' blocks
      if (heldBytes) CK(cudaMemcpyAsync(shareHost(heldBytes), zl, heldBytes, cudaMemcpyDeviceToHost, STREAM));
      mg::release({ "sh.z" }, mg::FREE);
    }
    mg::Shared& iS = mg::shared("sh.inj", shareBytes);
#if LF_EF2_SPLIT1_ROOM
    // The previous pass released sh.inj. Count its new allocation before
    // spending any spare memory on the optional device copy.
    if (mg::WORLD == 1 && msa && loop == 1 && !park && heldBytes) {
      freeEf2ZiDev();
      CK(cudaMemGetInfo(&f, &t));
      if (f > t / 8 && heldBytes < f - t / 8) {
        if (cudaMalloc(&EF2_ZI_DEV, heldBytes) == cudaSuccess) {
          EF2_ZI_DEV_HAVE = heldBytes;
          if (!msaEveryPass) CK(cudaMemcpyAsync(EF2_ZI_DEV, EF2_ZI_HOST.p, heldBytes, cudaMemcpyHostToDevice, STREAM));
          fprintf(stderr, "  the alignment encoder's pair kept on the device from pass 2 (%.2f GB)\n", heldBytes / 1e9);
        } else { (void)cudaGetLastError(); EF2_ZI_DEV = nullptr; }
      }
    }
#endif
    B16* il = (B16*)iS.local;
    if (msa && (loop == 0 || msaEveryPass)) shardedMsaEncodeEf2(iS, T, C, seed, loop, opts);
    // 🔴 ASKED FOR EVERY PASS, NEVER HELD ACROSS THE BLOCKS: zi. is a shared scratch family, so its slot is the other
    // modules' too, and one of them growing it frees these bytes - a pointer kept from the pass before writes into
    // whatever the pool gave them next (a cached bf16 weight: 1BRS on 2 ranks folded to NaN)
    float* lm = scratch<float>("zi.lmRows", (size_t)bi * T * C);
    for (int i0 = lo; i0 < lo + rows; i0 += bi) {      // the injection's rows: the language model's pair, dropped out
      const int b = std::min(bi, lo + rows - i0); const size_t cells = (size_t)b * T, at = (size_t)(i0 - lo) * T * C;
      lmPairRows(zs.s, T, C, i0, b, lm);
      dropoutK<B16><<<blocks(cells * C), 256, 0, STREAM>>>(lm, il + at, cells * C, p, seed, 1000 + loop, (size_t)i0 * T * C);
    }
    shardedBlocksEf2(iS, held, T, C, "lmEncoder/blocks", 0, lmBlocks);
    if (park) {
      // (the triangle's product share and slots given back first: beside the injection they left no room for z - three
      //  shares a rank, 25.8 GB each at 20,000 tokens on 8 x 80 GB, where two and the slots fit; the trunk's blocks make them again)
      mg::release({ "sh.tp", "sh.tsa", "sh.tsb", "sh.bias", "sh.bg", "sh.zTc" }, mg::FREE);
      releaseScratch({ "trib.", "ftr.", "ftri." });
      zl = (B16*)mg::shared("sh.z", shareBytes).local;
      if (heldBytes) CK(cudaMemcpyAsync(zl, EF2_SHARE_HOST.p, heldBytes, cudaMemcpyHostToDevice, STREAM));
    }
    if (msa) {                                         // + the alignment encoder's pair (z_init through it), from host memory
      // LayerNorm overwrites xn after the last add on STREAM.
      // Its private float buffer can stage two BF16 chunks at a time.
      B16* zh = reinterpret_cast<B16*>(xn);
      const size_t stage = 2 * chunk;
      if (ef2ZiOnDevice(heldBytes)) addBf16K<<<blocks(held * C), 256, 0, STREAM>>>(il, EF2_ZI_DEV, held * C);
      else
      for (size_t r0 = 0; r0 < held; r0 += stage) {
        const size_t r = std::min(stage, held - r0);
        CK(cudaMemcpyAsync(zh, (const B16*)EF2_ZI_HOST.p + r0 * C, r * C * 2, cudaMemcpyHostToDevice, STREAM));
        addBf16K<<<blocks(r * C), 256, 0, STREAM>>>(il + r0 * C, zh, r * C);
      }
    } else
    for (int i0 = lo; i0 < lo + rows; i0 += bi) {      // + z_init (its language-model term is the injection's own)
      const int b = std::min(bi, lo + rows - i0); const size_t cells = (size_t)b * T;
      zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(il - off, zs.rows, zs.cols, relIdx(), BONDS,
                                                           F("featuriser/tokenBonds"), (const float*)nullptr, T, C, (size_t)i0 * T, cells);
    }
    for (size_t r0 = 0; r0 < held; r0 += chunk) {     // z = decay * z + projection(LN(injection))
      const size_t r = std::min(chunk, held - r0);
      ef2FromBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(il + r0 * C, y, r * C);
      layerNorm(y, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
      gemm(xn, F("recycle/projection"), y, r, C, C);
      decayUpdate16K<<<blocks(r * C), 256, 0, STREAM>>>(zl + r0 * C, y, F("recycle/decay"), r, C);
    }
    mg::release({ "sh.inj" }, mg::FREE);
    shardedBlocksEf2(mg::sharedBuffers().at("sh.z"), held, T, C, "blocks", 0, blocksN);
  }
  freeEf2ZiDev();
  for (size_t r0 = 0; r0 < held; r0 += chunk) {       // the readout, in place
    const size_t r = std::min(chunk, held - r0);
    ef2FromBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(zl + r0 * C, xn, r * C);
    gemm(xn, F("readout"), y, r, C, C);
    ef2ToBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(y, zl + r0 * C, r * C);
  }
  mg::fence();
  shardedBlocksEf2(mg::sharedBuffers().at("sh.z"), held, T, C, "coda/blocks", 0, codaBlocks);
}

// the trunk on this rank's rows: returns them bf16, indexed by the global pair (EF2_ZS the buffer)
inline float* shardedTrunkEf2(int T, int C, int loops, uint64_t seed, const InferenceOptions& opts) {
  using B16 = __nv_bfloat16;
  sh::WNAME = ef2WeightName;
  const size_t P = (size_t)T * T;
  int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi);
  const int rows = sh::storedRows(T, mg::RANK);
  const size_t held = (size_t)rows * T;                          // this rank's pairs, from pair lo * T
  mg::Shared& zS = mg::shared("sh.z", std::max<size_t>((size_t)sh::maxStored(T) * T * C * 2, 16));
  if (parcaeRecycle()) {                       // (the released models' own loop: sh.z may be made anew in it)
    // truncNormalK initializes every live element. Keep the empty rank's dummy byte.
    if (!held) CK(cudaMemsetAsync(zS.local, 0, 1, STREAM));
    shardedParcaeEf2(T, C, loops, seed, opts);
    mg::release({ "sh.tp", "sh.tsa", "sh.tsb", "sh.bias", "sh.bg", "sh.zTc" }, mg::FREE);
    releaseScratch(); trimPool();
    EF2_ZS = &mg::sharedBuffers().at("sh.z");
    return reinterpret_cast<float*>((B16*)EF2_ZS->local - (size_t)lo * T * C);
  }
  B16* zl = (B16*)zS.local;
  B16* base = zl - (size_t)lo * T * C;                           // (indexed by the global pair)
  CK(cudaMemsetAsync(zl, 0, std::max<size_t>(held * C * 2, 1), STREAM));
  const float* mask = nullptr;                                   // (every pair real: the triangle reads null as ones)
  const size_t chunk = std::min<size_t>(std::max<size_t>(held, 1), ((size_t)64 << 20) / (4 * (size_t)C));
  float* xn = scratch<float>("trunk.xn", chunk * C); float* zc = scratch<float>("trunk.zc", chunk * C);
  const ZInitStream& zs = ZINIT_STREAM;
  const int bi = lmPairBlock(T, zs.P);
  const int blocksN = (int)M.meta("meta/blocks");
  for (int loop = 0; loop < loops; ++loop) {
    // the recycle, f32 a chunk of this rank's rows at a time
    for (size_t r0 = 0; r0 < held; r0 += chunk) {
      size_t r = std::min(chunk, held - r0);
      ef2FromBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(zl + r0 * C, zc, r * C);
      layerNorm(zc, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
      gemm(xn, F("recycle/projection"), zc, r, C, C);
      ef2ToBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(zc, zl + r0 * C, r * C);
    }
    // z_init on this rank's token rows (zInitAddStreamed's, the language model's pair made a block of rows at a time;
    // its rows asked for every pass, as the parcae loop's above: zi. shares a slot with the blocks' scratch)
    float* lm = scratch<float>("zi.lmRows", (size_t)bi * T * zs.P);
    for (int i0 = lo; i0 < lo + rows; i0 += bi) {
      int b = std::min(bi, lo + rows - i0); size_t cells = (size_t)b * T;
      lmPairRows(zs.s, T, zs.P, i0, b, lm);
      zInitLmDropout(lm, cells * zs.P, (size_t)i0 * T * zs.P);
      zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(base, zs.rows, zs.cols, relIdx(), BONDS,
                                                           F("featuriser/tokenBonds"), lm, T, C, (size_t)i0 * T, cells);
    }
    PAIR16 = true;
    for (int b = 0; b < blocksN; ++b) {
      const std::string B = "blocks/" + std::to_string(b) + "/";
      sh::triangleOn<__nv_bfloat16>(zS, mask, T, C, B + "triangleMultiplicationOutgoing", false, false);
      sh::triangleOn<__nv_bfloat16>(zS, mask, T, C, B + "triangleMultiplicationIncoming", false, true);
      if (held) transition256(reinterpret_cast<float*>(zl), held, C, B + "pairTransition/");
      mg::fence();                                   // (the next block's triangle reads every rank's rows)
    }
    PAIR16 = false;
  }
  // (the triangle's exchange buffers given back: its product share alone is a share - 12.5 GB a rank at 9,880 tokens on
  // 4, which the contacts' transposed share then could not find)
  mg::release({ "sh.tp", "sh.tsa", "sh.tsb", "sh.bias", "sh.bg", "sh.zTc" }, mg::FREE);
  releaseScratch(); trimPool();
  EF2_ZS = &zS;
  return reinterpret_cast<float*>(base);
}

// this rank's share in its own pinned host buffer through the sampler (which never reads it), and back - or kept on the
// device where every rank has the room for it to stay through the sampler and the confidence head beside it: the head's
// residual (a share's size) and the sharded triangle's whole form (its own estimate) past an eighth of the card. Parking was
// pinning alone: 1.1 s for a 1.58 GB share at 4,940 tokens on 8, where a rank holds under 7 GB
// (returns whether it was kept: unparkShareEf2 and confidenceHeadSharded take it)
inline bool parkShareEf2(int T, int C) {
  const size_t bytes = (size_t)sh::storedRows(T, mg::RANK) * T * C * 2;
  size_t f = 0, t = 0; CK(cudaMemGetInfo(&f, &t));
  if (mg::everyRankHas(bytes + sh::wholeFormBytes(T, C, 2) + t / 8)) return true;
  // The last MSA read has been enqueued on STREAM. Parking writes on
  // that same stream, and overwrites the share size below.
  preferEf2Host(EF2_SHARE_HOST, EF2_ZI_HOST, bytes);
  shareHost(bytes);
  EF2_SHARE_HOST.bytes = EF2_ZS->bytes;
  if (bytes) CK(cudaMemcpyAsync(EF2_SHARE_HOST.p, EF2_ZS->local, bytes, cudaMemcpyDeviceToHost, STREAM));
  mg::release({ "sh.z" }, mg::FREE);
  EF2_ZS = nullptr;
  return false;
}
inline void unparkShareEf2(int T, int C, bool kept) {
  releaseScratch(); trimPool();
  if (kept) return;
  EF2_ZS = &mg::shared("sh.z", EF2_SHARE_HOST.bytes);
  const size_t bytes = (size_t)sh::storedRows(T, mg::RANK) * T * C * 2;
  if (bytes) CK(cudaMemcpyAsync(EF2_ZS->local, EF2_SHARE_HOST.p, bytes, cudaMemcpyHostToDevice, STREAM));
}

#ifndef LF_EF2_PAE_SLAB
#define LF_EF2_PAE_SLAB 1   // rank 0 reads contiguous PAE rows from each device
#endif
#ifndef LF_EF2_CONTACT_SLAB
#define LF_EF2_CONTACT_SLAB 1   // gather the contact map on the writer only
#endif
// Every rank writes its own real rows starting at offset zero. Keep all slabs live and
// unchanged until the writer has completed the blocking host copies, also between samples.
inline void readPairSlabsEf2(const mg::Shared& slab, int T, std::vector<float>& out) {
  if (mg::WORLD == 1) CK(cudaStreamSynchronize(STREAM));
  else mg::hostFence();
  if (mg::RANK == 0) {
    out.resize((size_t)T * T);
    for (int rank = 0; rank < mg::WORLD; ++rank) {
      int first, end; sh::rowsOf(T, rank, first, end);
      const size_t count = (size_t)sh::storedRows(T, rank) * T;
      if (count) CK(cudaMemcpy(out.data() + (size_t)first * T, slab.peer[rank], count * sizeof(float), cudaMemcpyDefault));
    }
  }
  mg::barrier();
}

// A local range of z + z^T on a rank. Both inputs start at this rank's first pair.
__global__ void symmetriseShareK(const __nv_bfloat16* z, const __nv_bfloat16* zT, float* out, size_t p0, size_t n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * C) return;
  out[t] = __bfloat162float(z[p0 * C + t]) + __bfloat162float(zT[p0 * C + t]);
}
#else
;
#endif
// the contact probabilities of every pair (rank 0's; the others return nothing): each rank's rows off its rows of z and
// of z^T (a transposed share made for this and given back), in contiguous slabs or via the padded all-gather
template <class ContactsK>
inline std::vector<float> shardedContactsEf2(int T, int C, int bins, bool needContacts, ContactsK contacts,
                                             const std::function<void(const float*, size_t)>& save) {
  using B16 = __nv_bfloat16;
  const size_t P = (size_t)T * T;
  int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi);
  const size_t p0 = (size_t)lo * T;
  mg::Shared& zTS = mg::shared("sh.zT", EF2_ZS->bytes);
  PAIR16 = true; sh::transpose(*EF2_ZS, zTS, T, C); PAIR16 = false;
  const B16* zb = (const B16*)EF2_ZS->local; const B16* zTb = (const B16*)zTS.local;
  // (rows padded to 4 floats in the gathered buffer: allGather moves 16-byte pieces)
  const int rowsHere = sh::storedRows(T, mg::RANK), Tp = (T + 3) / 4 * 4;
  const size_t count = LF_EF2_CONTACT_SLAB ? (size_t)sh::maxStored(T) * T : (size_t)T * Tp;
  mg::Shared* probsS = needContacts ? &mg::shared("ef2.contacts", count * sizeof(float)) : nullptr;
  float* probs = probsS ? (float*)probsS->local : nullptr;
  const int rb = (int)std::max<size_t>(1, ((size_t)64 << 20) / ((size_t)T * std::max(C, bins)));    // token rows a chunk
  const size_t per = std::max<size_t>(1, (size_t)std::min(rb, rowsHere) * T);
  // After the symmetrization reads a chunk on STREAM, the projection can reuse its transposed rows.
  // Packed logits end at (local + n) * bins floats, within the prefix already read, even without a file.
  const bool inTranspose = bins <= C / 2;
  if (save && !inTranspose) { fprintf(stderr, "the distogram logits do not fit the transposed pair\n"); lfExit(1); }
  float* zs = scratch<float>("dg.symRows", per * C);
  float* block = inTranspose ? nullptr : scratch<float>("dg.logitRows", per * bins);
  float* pr = probs && !LF_EF2_CONTACT_SLAB ? scratch<float>("dg.probRows", per) : nullptr;
  for (int i0 = lo; i0 < lo + rowsHere; i0 += rb) {
    const int b = std::min(rb, lo + rowsHere - i0); const size_t n = (size_t)b * T, q0 = (size_t)i0 * T;
    const size_t local = q0 - p0;
    symmetriseShareK<<<blocks(n * C), 256, 0, STREAM>>>(zb, zTb, zs, local, n, C);
    float* dg = inTranspose ? (float*)zTS.local + local * bins : block;
    gemm(zs, F("distogram/weights"), dg, n, C, bins);
    addBias(dg, distogramBias(), n, bins);
    if (!probs) continue;
    if (LF_EF2_CONTACT_SLAB) contacts(dg, q0, n, probs + local);
    else {
      contacts(dg, q0, n, pr);
      CK(cudaMemcpy2DAsync(probs + (size_t)i0 * Tp, (size_t)Tp * 4, pr, (size_t)T * 4, (size_t)T * 4, b, cudaMemcpyDeviceToDevice, STREAM));
    }
  }
  if (probsS && !LF_EF2_CONTACT_SLAB) mg::allGather(*probsS, (size_t)lo * Tp * 4, (size_t)rowsHere * Tp * 4);
  if (save) {
    mg::hostFence();
    if (mg::RANK == 0)
      for (int r = 0; r < mg::WORLD; ++r) save(zTS.at<float>(r), (size_t)sh::storedRows(T, r) * T);
  }
  std::vector<float> out;
  if (probsS && LF_EF2_CONTACT_SLAB) readPairSlabsEf2(*probsS, T, out);
  else if (probs && mg::RANK == 0) {
    out.resize(P);
    CK(cudaMemcpy2D(out.data(), (size_t)T * 4, probs, (size_t)Tp * 4, (size_t)T * 4, T, cudaMemcpyDeviceToHost));
  }
  mg::release({ "sh.zT", "ef2.contacts" }, mg::FREE);
  releaseScratch({ "dg." });
  return out;
}

#ifndef LF_EF2_SHARD_NORM
#define LF_EF2_SHARD_NORM 2    // 1: fused C=256, 2: the scale product rounded before the offset is added, the ordinary norm's bytes
#endif
#ifndef LF_EF2_SHARD_CONF_SHARED
#define LF_EF2_SHARD_CONF_SHARED 0
#endif
#if LF_EF2_SHARD_CONF_SHARED != 0 && LF_EF2_SHARD_CONF_SHARED != 1
#error "LF_EF2_SHARD_CONF_SHARED must be 0 or 1"
#endif

#if LF_EF2_SHARD_CONF_SHARED
// Immutable FP32 base + per-sample distance embedding rounded once to BF16 into zl (0-ULP).
__global__ void distanceEmbedShard16K(const float* __restrict__ base, __nv_bfloat16* __restrict__ out16,
                                      const float* __restrict__ x, const int* __restrict__ rep,
                                      const float* __restrict__ edges, int nEdges,
                                      const float* __restrict__ table, size_t q0, size_t n, int T, int C)
#if LF_OWN(0)
{
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (q >= n) return;
  const size_t ij = q0 + q;
  const int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
  const float* a = x + (size_t)rep[i] * 3;
  const float* b = x + (size_t)rep[j] * 3;
  const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  const float d = sqrtf(dx * dx + dy * dy + dz * dz);
  int bucket = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32)
    bucket += __popc(__ballot_sync(~0u, e0 + lane < nEdges && d > edges[e0 + lane]));
  const float4* src = reinterpret_cast<const float4*>(base + q * (size_t)C);
  const float4* tb = reinterpret_cast<const float4*>(table + (size_t)bucket * (size_t)C);
  uint2* dst = reinterpret_cast<uint2*>(out16 + q * (size_t)C);
  for (int c = lane; c < C / 4; c += 32) {
    float4 v = src[c], w = tb[c];
    v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    dst[c] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
  }
}
#else
;
#endif

// Post-trunk residual add from immutable FP32 base + per-sample distance embedding:
// zc = float(stack) + float(bf16_rn(base + distTable[bucket])), bit-identical to
// buildRows + confPairSumK<true> without rebuilding base or holding a BF16 residual copy.
__global__ void confPairSumDistShardK(const __nv_bfloat16* __restrict__ stack,
                                      const float* __restrict__ base,
                                      float* __restrict__ zc,
                                      const float* __restrict__ x, const int* __restrict__ rep,
                                      const float* __restrict__ edges, int nEdges,
                                      const float* __restrict__ table,
                                      size_t q0, size_t n, int T, int C)
#if LF_OWN(0)
{
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (q >= n) return;
  const size_t ij = q0 + q;
  const int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
  const float* a = x + (size_t)rep[i] * 3;
  const float* b = x + (size_t)rep[j] * 3;
  const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  const float d = sqrtf(dx * dx + dy * dy + dz * dz);
  int bucket = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32)
    bucket += __popc(__ballot_sync(~0u, e0 + lane < nEdges && d > edges[e0 + lane]));
  const uint2* st = reinterpret_cast<const uint2*>(stack + q * (size_t)C);
  const float4* src = reinterpret_cast<const float4*>(base + q * (size_t)C);
  const float4* tb = reinterpret_cast<const float4*>(table + (size_t)bucket * (size_t)C);
  float4* dst = reinterpret_cast<float4*>(zc + q * (size_t)C);
  for (int c = lane; c < C / 4; c += 32) {
    const uint2 sraw = st[c];
    const __nv_bfloat162 s0 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.x);
    const __nv_bfloat162 s1 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.y);
    const float2 a0 = __bfloat1622float2(s0);
    const float2 a1 = __bfloat1622float2(s1);
    float4 v = src[c], w = tb[c];
    v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
    const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
    const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
    dst[c] = make_float4(a0.x + f0.x, a0.y + f0.y, a1.x + f1.x, a1.y + f1.y);
  }
}
#else
;
#endif

// Owned outside SCRATCH so releaseScratch() / trimPool() never evict it across samples.
struct SharedShardConf {
  float* base = nullptr;
  bool active = false;
  bool built = false;
  bool itmReady = false;
  bool atomReady = false;
  InterfaceTm itm;
  std::vector<int> a2t;
  int* dSlot = nullptr;
  std::vector<float> atomMask;

  void resetFields() noexcept {
    a2t.clear();
    atomMask.clear();
    active = false;
    built = false;
    itmReady = false;
    atomReady = false;
  }
  // Checked normal release before finishSplit(): report any sync or free failure.
  void release() {
    const bool hasDev = base || itm.chainOf || itm.tables || dSlot;
    cudaError_t firstErr = hasDev ? cudaStreamSynchronize(STREAM) : cudaSuccess;
    auto freeChecked = [&](auto*& p) {
      if (!p) return;
      const cudaError_t e = cudaFree(p);
      p = nullptr;
      if (firstErr == cudaSuccess && e != cudaSuccess) firstErr = e;
    };
    freeChecked(base);
    freeChecked(itm.chainOf);
    freeChecked(itm.tables);
    freeChecked(dSlot);
    resetFields();
    if (firstErr != cudaSuccess) {
      if (mg::WORLD > 1) mg::abortAll();
      CK(firstErr);
    }
  }
  // Best-effort destructor cleanup (early exit / stack unwind): never throws or aborts.
  void releaseBestEffort() noexcept {
    if (base || itm.chainOf || itm.tables || dSlot) (void)cudaStreamSynchronize(STREAM);
    if (base)        { (void)cudaFree(base);        base = nullptr; }
    if (itm.chainOf) { (void)cudaFree(itm.chainOf); itm.chainOf = nullptr; }
    if (itm.tables)  { (void)cudaFree(itm.tables);  itm.tables = nullptr; }
    if (dSlot)       { (void)cudaFree(dSlot);       dSlot = nullptr; }
    resetFields();
  }
  ~SharedShardConf() noexcept { releaseBestEffort(); }

  void prepare(int T, int C, int samples) {
    if (!LF_EF2_CONF_SHARED || samples < 2 || T <= 0 || C <= 0 || (C & 3) != 0) return;
    const int maxRows = sh::maxStored(T);
    if ((size_t)maxRows > SIZE_MAX / (size_t)T) return;
    const size_t maxHeld = (size_t)maxRows * (size_t)T;
    if (maxHeld > SIZE_MAX / ((size_t)C * sizeof(float))) return;
    const size_t maxBaseBytes = maxHeld * (size_t)C * sizeof(float);
    const int rows = sh::storedRows(T, mg::RANK);
    const size_t baseBytes = (size_t)rows * (size_t)T * (size_t)C * sizeof(float);
    const size_t np = (size_t)sh::padded(T);
    size_t triNeed = 0;
    if (LF_SH_TRI_LOCAL && mg::WORLD == 1) {
      if (np > SIZE_MAX / np) return;
      const size_t plane = np * np;
      if (plane > (SIZE_MAX - ((size_t)1 << 30)) / ((size_t)C * 8)) return;
      triNeed = plane * (size_t)C * 8 + ((size_t)1 << 30);
    } else {
      triNeed = sh::wholeFormBytes(T, C, 2);
    }
    const size_t confWork = (size_t)T * (size_t)C * 4 + maxHeld * 4 + ((size_t)384 << 20);
    if (maxBaseBytes > SIZE_MAX - triNeed || maxBaseBytes + triNeed > SIZE_MAX - confWork) return;
    const size_t need = baseBytes + triNeed + confWork;
    if (!mg::everyRankHas(need)) {
      if (mg::RANK == 0 && proc().mem)
        fprintf(stderr, "  sharded confidence shared base: skipped (need %.2f GB for %.2f GB base)\n",
                need / 1e9, baseBytes / 1e9);
      return;
    }
    // Vote collectively across ranks before branching:
    //   0 = fatal non-OOM cudaMalloc error (coordinated failure via CK / lfExit)
    //   1 = cudaErrorMemoryAllocation (clean stock fallback after freeing peer buffers)
    //   2 = success or zero-row rank (no allocation needed)
    cudaError_t err = cudaSuccess;
    size_t status = 2;
    if (baseBytes > 0) {
      err = cudaMalloc(&base, baseBytes);
      if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        base = nullptr;
        status = 1;
      } else if (err != cudaSuccess) {
        base = nullptr;
        status = 0;
      }
    }
    const size_t collective = mg::minOverRanks(status);
    if (collective == 0) {
      if (mg::WORLD > 1) mg::abortAll();
      if (base) { (void)cudaFree(base); base = nullptr; }
      if (err != cudaSuccess && err != cudaErrorMemoryAllocation) CK(err);
      fprintf(stderr, "CUDA non-OOM allocation failure on peer rank in sharded confidence shared base\n");
      lfExit(1);
    }
    if (collective == 1) {
      if (base) {
        const cudaError_t fe = cudaFree(base);
        base = nullptr;
        if (fe != cudaSuccess) {
          if (mg::WORLD > 1) mg::abortAll();
          CK(fe);
        }
      }
      if (mg::RANK == 0 && proc().mem)
        fprintf(stderr, "  sharded confidence shared base: skipped (allocation OOM for %.2f GB base)\n",
                baseBytes / 1e9);
      return;
    }
    active = true;
    if (mg::RANK == 0 && proc().mem)
      fprintf(stderr, "  sharded confidence shared base: active (%.2f GB)\n", baseBytes / 1e9);
  }
};
#endif

// The confidence head across the ranks (confidence.cuh's, its EF2_Z16 form sharded): each rank builds the head's pair
// on its rows of the trunk's - in place, a chunk of token rows at a time, the result kept as the residual (bf16, where the
// trunk's share waited through the sampler) - the head's blocks run as the trunk's do (the sharded triangle, the transition on own rows), and the
// pooling and pTM rows are all-gathered. With LF_EF2_PAE_SLAB only rank 0 assembles the PAE matrix.
// shareKept: the trunk's share stayed on the device through the sampler (parkShareEf2's answer)
// keepPair (--samples, ef2.cu): this rank's trunk share is the same on return, for the next sample's call. The blocks
// must run on the share itself (the sharded triangle reads every rank's), so the residual's buffer holds the trunk's
// rows instead of the residual - free where the share was parked, its pinned host copy untouched since - the residual is
// rebuilt from them a chunk at a time where it is added back (the same kernels on the same chunks: the same bits), and
// the share is put back from them at the end
inline Confidence confidenceHeadSharded(int T, int A, const float* sInputs, int Si, const float* xDevice, bool shareKept, bool pairScores,
                                        bool keepPair = false
#if LF_EF2_SHARD_CONF_SHARED
                                        , SharedShardConf* shared = nullptr
#endif
) {
  using B16 = __nv_bfloat16;
  const int C = (int)dimOf("f/confidence/sToZ", 1), Cs = (int)dimOf("f/confidence/poolingOutput", 1);
  const size_t P = (size_t)T * T;
  int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi);
  const int rows = sh::storedRows(T, mg::RANK);
  const size_t held = (size_t)rows * T;
  B16* zl = (B16*)EF2_ZS->local;
#if LF_EF2_SHARD_CONF_SHARED
  const bool shardShared = keepPair && shared && shared->active;
#else
  constexpr bool shardShared = false;
#endif
  float* s = nullptr; float* r = nullptr; float* c = nullptr; float* l = nullptr; float* rr = nullptr;
  auto singles = [&] {          // (again before keepPair's rebuild: cf.* may share a slot with the blocks')
    s = scratch<float>("cf.s", (size_t)T * Si);
    layerNorm(sInputs, s, T, Si, F("confidence/sInputsNorm/scale"), F("confidence/sInputsNorm/offset"));
    r = scratch<float>("cf.r", (size_t)T * C); c = scratch<float>("cf.c", (size_t)T * C);
    l = scratch<float>("cf.l", (size_t)T * C); rr = scratch<float>("cf.rr", (size_t)T * C);
    gemm(s, F("confidence/sToZ"), r, T, Si, C);
    gemm(s, F("confidence/sToZTranspose"), c, T, Si, C);
    gemm(s, F("confidence/sToZProdIn1"), l, T, Si, C);
    gemm(s, F("confidence/sToZProdIn2"), rr, T, Si, C);
  };
#if LF_EF2_SHARD_CONF_SHARED
  if (!shardShared || !shared->built) singles();
#else
  singles();
#endif
  const int rb = (int)std::max<size_t>(1, ((size_t)64 << 20) / ((size_t)T * C * 4));   // token rows a chunk
  const size_t per = std::max<size_t>(1, std::min(held, (size_t)rb * T));
  // the residual: the head's pair rows as its blocks take them (bf16) - on the device where the trunk's share stayed
  // through the sampler, else in the share's pinned host buffer, free again once the share is back (an f32 copy pinned
  // of its own was 2.1 s of a 3.3 s head at 4,940 tokens on 8, and 35 GB of host memory a rank at 16,549)
  B16* resid = shardShared ? nullptr : (shareKept ? dallocT<B16>(std::max<size_t>(held * C, 1)) : (B16*)EF2_SHARE_HOST.p);
  // (keepPair: resid holds the trunk's rows - copied there where the share was kept; the parked copy already is them)
  if (!shardShared && keepPair && shareKept && held) CK(cudaMemcpyAsync(resid, zl, held * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  // the head's input rows [i0, i0 + b) into zc (f32) off the trunk's rows at src: normalised, the single and bond terms,
  // the outer product and the distance embedding
  // The ordinary norm finishes reading prodc on STREAM before the outer product fills it.
  const bool fuseNorm = LF_EF2_SHARD_NORM && C == 256;
  auto buildBaseRows = [&](const B16* src, size_t n, size_t q0, float* zc, float* prodc) {
    if (fuseNorm) {
      confZNorm256K<(LF_EF2_SHARD_NORM == 2)><<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
          reinterpret_cast<const float*>(src), zc, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"),
          relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, q0, n, T, true);
#if defined(LF_EF2_SHARD_NORM_CHECK) && LF_EF2_SHARD_NORM_CHECK
      // Diagnostic only. Keep zc for the actual fold. prodc is dead until outerProductK.
      // The ordinary C=256 norm loads each lane's eight inputs before any stores to the same row.
      ef2FromBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(src, prodc, n * C);
      layerNorm(prodc, prodc, n, C, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"));
      confZRowsK<<<blocks(n * C), 256, 0, STREAM>>>(prodc, relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, q0, n, T, C);
      const auto ref = download(prodc, n * C);
      auto compare = [&](const char* mode, const float* got) {
        const auto a = download(got, n * C);
        size_t mismatches = 0, first = 0;
        for (size_t t = 0; t < a.size(); ++t) {
          if (!std::memcmp(&a[t], &ref[t], sizeof(float))) continue;
          if (mismatches == 0) first = t;
          ++mismatches;
        }
        if (mismatches == 0) fprintf(stderr, "EF2 norm rank %d %s q0=%zu matched all %zu\n", mg::RANK, mode, q0, a.size());
        else fprintf(stderr, "EF2 norm rank %d %s q0=%zu differences=%zu/%zu first=(%zu,%zu) ref=%.9g got=%.9g\n",
                     mg::RANK, mode, q0, mismatches, a.size(), q0 + first / C, first % C, ref[first], a[first]);
      };
      compare(LF_EF2_SHARD_NORM == 2 ? "rounded" : "fused", zc);
      confZNorm256K<(LF_EF2_SHARD_NORM != 2)><<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
          reinterpret_cast<const float*>(src), prodc, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"),
          relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, q0, n, T, true);
      compare(LF_EF2_SHARD_NORM == 2 ? "fused" : "rounded", prodc);
#endif
    } else {
      ef2FromBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(src, prodc, n * C);
      layerNorm(prodc, zc, n, C, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"));
      confZRowsK<<<blocks(n * C), 256, 0, STREAM>>>(zc, relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, q0, n, T, C);
    }
    outerProductK<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(l, rr, prodc, q0, n, T, C);
    gemm(prodc, F("confidence/sToZProdOut"), zc, n, C, C, 1.f);
  };
  auto buildRows = [&](const B16* src, size_t n, size_t q0, float* zc, float* prodc) {
    buildBaseRows(src, n, q0, zc, prodc);
    distanceEmbedRowsK<<<blocks(n * 32), 256, 0, STREAM>>>(zc, xDevice, Idev("distogram_atom_idx"), F("confidence/boundaries"),
      (int)M.len("f/confidence/boundaries"), F("confidence/distanceEmbedding"), q0, n, T, C);
  };
#if LF_EF2_SHARD_CONF_SHARED
  if (shardShared) {
    if (!shared->built) {
      if (held) {
        float* prodc = scratch<float>("cf.prodc", per * C);
        for (int i0 = lo; i0 < lo + rows; i0 += rb) {
          const int b = std::min(rb, lo + rows - i0);
          const size_t n = (size_t)b * T, q0 = (size_t)i0 * T, ql = (size_t)(i0 - lo) * T;
          buildBaseRows(zl + ql * C, n, q0, shared->base + ql * C, prodc);
        }
        releaseScratchStream({ "cf.prodc" });
      }
      shared->built = true;
    }
    if (held) {
      distanceEmbedShard16K<<<(unsigned)((held + 7) / 8), 256, 0, STREAM>>>(
          shared->base, zl, xDevice, Idev("distogram_atom_idx"), F("confidence/boundaries"),
          (int)M.len("f/confidence/boundaries"), F("confidence/distanceEmbedding"), (size_t)lo * T, held, T, C);
    }
  } else
#endif
  {
    float* zc = scratch<float>("cf.zc", per * C);
    float* prodc = scratch<float>("cf.prodc", per * C);
    for (int i0 = lo; i0 < lo + rows; i0 += rb) {
      const int b = std::min(rb, lo + rows - i0); const size_t n = (size_t)b * T, q0 = (size_t)i0 * T, ql = (size_t)(i0 - lo) * T;
      buildRows(zl + ql * C, n, q0, zc, prodc);
      ef2ToBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(zc, zl + ql * C, n * C);
    }
    releaseScratch({ "cf.zc", "cf.prodc" });
    if (held && !keepPair) CK(cudaMemcpyAsync(resid, zl, held * C * 2, cudaMemcpyDefault, STREAM));
  }
  const float* mask = nullptr;                                   // (every pair real)
  PAIR16 = true;
  for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b) {
    const std::string B = "confidence/blocks/" + std::to_string(b) + "/";
    mg::fence();                                       // (every rank's rows of the head's pair written)
    sh::triangleOn<__nv_bfloat16>(*EF2_ZS, mask, T, C, B + "triangleMultiplicationOutgoing", false, false);
    sh::triangleOn<__nv_bfloat16>(*EF2_ZS, mask, T, C, B + "triangleMultiplicationIncoming", false, true);
    if (held) transition256(reinterpret_cast<float*>(zl), held, C, B + "pairTransition/");
  }
  PAIR16 = false;
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
  {
    bool ovf = ef2tr12::overflowed();
    if (mg::WORLD > 1) ovf = mg::minOverRanks(ovf ? 0 : 1) == 0;
    if (ovf) {
      if (mg::RANK == 0) fprintf(stderr, "warning: EF2 projection overflowed in confidence head, retrying with float sums\n");
      ef2tr12::OVF_OFF = true;
#if LF_EF2_SHARD_CONF_SHARED
      if (shardShared) {
        if (held) {
          distanceEmbedShard16K<<<(unsigned)((held + 7) / 8), 256, 0, STREAM>>>(
              shared->base, zl, xDevice, Idev("distogram_atom_idx"), F("confidence/boundaries"),
              (int)M.len("f/confidence/boundaries"), F("confidence/distanceEmbedding"), (size_t)lo * T, held, T, C);
        }
      } else
#endif
      {
        if (held) CK(cudaMemcpyAsync(zl, resid, held * C * 2, cudaMemcpyDefault, STREAM));
        if (keepPair) {
          releaseScratch({ "ftri.", "ftr.", "trib." });
          singles();
          float* rzc = scratch<float>("cf.zc", per * C);
          float* rprod = scratch<float>("cf.prodc", per * C);
          for (int i0 = lo; i0 < lo + rows; i0 += rb) {
            const int b = std::min(rb, lo + rows - i0); const size_t n = (size_t)b * T, q0 = (size_t)i0 * T, ql = (size_t)(i0 - lo) * T;
            buildRows(zl + ql * C, n, q0, rzc, rprod);
            ef2ToBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(rzc, zl + ql * C, n * C);
          }
          releaseScratch({ "cf.zc", "cf.prodc" });
        }
      }
      PAIR16 = true;
      for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b) {
        const std::string B = "confidence/blocks/" + std::to_string(b) + "/";
        mg::fence();
        sh::triangleOn<__nv_bfloat16>(*EF2_ZS, mask, T, C, B + "triangleMultiplicationOutgoing", false, false);
        sh::triangleOn<__nv_bfloat16>(*EF2_ZS, mask, T, C, B + "triangleMultiplicationIncoming", false, true);
        if (held) transition256(reinterpret_cast<float*>(zl), held, C, B + "pairTransition/");
      }
      PAIR16 = false;
    }
  }
#endif
  releaseScratch({ "ftri.", "ftr.", "trib." });
  // The fallback all-gather moves 16-byte pieces. The local slabs need no row padding.
  const int pb = (int)dimOf("f/confidence/pae", 1), Tp = (T + 3) / 4 * 4;
  mg::Shared& pooledS = mg::shared("ef2.cf.pooled", (size_t)T * C * 4);
  mg::Shared& tmS = mg::shared("ef2.cf.tmrows", (size_t)T * 2 * 8);
  const size_t paeCount = LF_EF2_PAE_SLAB ? (size_t)sh::maxStored(T) * T : (size_t)T * Tp;
  mg::Shared& paeS = mg::shared("ef2.cf.pae", paeCount * sizeof(float));
  float* pooled = (float*)pooledS.local; double* rowsD = (double*)tmS.local; float* paeBase = (float*)paeS.local;
  // ...and each anchor's AF3 INTERFACE TM terms summed per chain, for the chain-level scores (tmInterfaceK, tmChainRowsK)
  const double width = 32.0 / pb, d0 = 1.24 * cbrt(std::max(T, 19) - 15.0) - 1.8;
  InterfaceTm localItm;
#if LF_EF2_SHARD_CONF_SHARED
  if (shardShared) {
    if (!shared->itmReady) {
      std::vector<int> asymH(T);
      CK(cudaMemcpy(asymH.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
      shared->itm = interfaceTm(asymH, pb, width);
      shared->itmReady = true;
    }
  } else
#endif
  {
    std::vector<int> asymH(T);
    CK(cudaMemcpy(asymH.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
    localItm = interfaceTm(asymH, pb, width);
  }
  const InterfaceTm& itm =
#if LF_EF2_SHARD_CONF_SHARED
      shardShared ? shared->itm :
#endif
      localItm;
  const int nc = itm.L.nc();
  // (padded to whole 16-row shares and gathered so: a row is nc doubles, and a rank's stored rows times an odd nc is not
  // on the 16 bytes allGather moves - 117 rows of one chain at 261 tokens on 2; a share of [lo, hi) always is)
  const size_t chainBytes = (size_t)sh::padded(T) * nc * 8;
  mg::Shared& chainS = mg::shared("ef2.cf.tmchain", chainBytes);
  mg::Shared* globalS = pairScores ? &mg::shared("ef2.cf.global", chainBytes) : nullptr;
  double* chainRows = (double*)chainS.local;
  int* dChainOf = itm.chainOf;
  {
    float* zc = scratch<float>("cf.zc", per * C); float* xn = scratch<float>("cf.xn", per * C);
    float* score = scratch<float>("cf.scoreRows", per); float* paeL = scratch<float>("cf.paeRows", per * pb);
    float* paeTmp = LF_EF2_PAE_SLAB ? nullptr : scratch<float>("cf.paeOutRows", per);
    float* tmD = scratch<float>("cf.tmRows1", per);
    float* tmI = scratch<float>("cf.tmInterfaceRows", per);
    // Stage in xn whenever the first reader writes zc directly. On a fused rebuild xn stays
    // idle through buildRows, then confPairSum reads the rebuilt result rather than this input.
    const bool rebuildResid = keepPair && !shardShared;
    const bool stageInXn = rebuildResid ? fuseNorm : LF_EF2_CONF_SUM;
    B16* rh = (shareKept || shardShared) ? nullptr : reinterpret_cast<B16*>(stageInXn ? xn : zc);
    float* prodR = nullptr; B16* r16 = nullptr;
    if (rebuildResid) { singles(); prodR = scratch<float>("cf.prodc", per * C); r16 = reinterpret_cast<B16*>(prodR); }
    for (int i0 = lo; i0 < lo + rows; i0 += rb) {
      const int b = std::min(rb, lo + rows - i0); const size_t n = (size_t)b * T, ql = (size_t)(i0 - lo) * T;
#if LF_EF2_SHARD_CONF_SHARED
      if (shardShared) {
        confPairSumDistShardK<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
            zl + ql * C, shared->base + ql * C, zc, xDevice, Idev("distogram_atom_idx"),
            F("confidence/boundaries"), (int)M.len("f/confidence/boundaries"),
            F("confidence/distanceEmbedding"), (size_t)i0 * T, n, T, C);
      } else
#endif
      {
        const B16* rs = resid + ql * C;
        if (rh) { CK(cudaMemcpyAsync(rh, rs, n * C * 2, cudaMemcpyHostToDevice, STREAM)); rs = rh; }
        if (rebuildResid) buildRows(rs, n, (size_t)i0 * T, zc, prodR);
        confPairSum(zl + ql * C, rs, zc, xn, r16, n * C);
      }
      gemm(zc, F("confidence/poolingAttention"), score, n, C, 1);
      rowPoolK<<<(unsigned)b, 256, 0, STREAM>>>(zc, score, pooled + (size_t)i0 * C, T, C);
      if (M.has("f/confidence/paeNorm/scale")) {
        layerNorm(zc, xn, n, C, F("confidence/paeNorm/scale"), F("confidence/paeNorm/offset"));
        gemm(xn, F("confidence/pae"), paeL, n, C, pb);
      } else gemm(zc, F("confidence/pae"), paeL, n, C, pb);
      float* paeD = LF_EF2_PAE_SLAB ? paeBase + ql : paeTmp;
      if (LF_EF2_FUSE_PAE_TM) {
        paeInterfaceK<<<blocks(n), 256, 0, STREAM>>>(paeL, paeD, tmD, tmI, n, (size_t)i0 * T, T, pb, width, d0, dChainOf, nc, itm.tables);
      } else {
        paeK<<<blocks(n), 256, 0, STREAM>>>(paeL, paeD, tmD, n, pb, width, d0);
        tmInterfaceK<<<blocks(n), 256, 0, STREAM>>>(paeL, tmI, n, (size_t)i0 * T, T, pb, dChainOf, nc, itm.tables);
      }
      tmRowsAtK<<<(unsigned)b, 256, 0, STREAM>>>(tmD, Idev("asym_id"), rowsD, T, i0);
      if (globalS) tmChainRowsK<<<b, 256, nc * sizeof(double), STREAM>>>(tmD, dChainOf, (double*)globalS->local, T, nc, i0);
      tmChainRowsK<<<(unsigned)b, 256, nc * sizeof(double), STREAM>>>(tmI, dChainOf, chainRows, T, nc, i0);
      if (!LF_EF2_PAE_SLAB)
        CK(cudaMemcpy2DAsync(paeBase + (size_t)i0 * Tp, (size_t)Tp * 4, paeD, (size_t)T * 4, (size_t)T * 4, b, cudaMemcpyDeviceToDevice, STREAM));
    }
#if LF_EF2_SHARD_CONF_SHARED
    if (shardShared)
      releaseScratchStream({ "cf.zc", "cf.xn", "cf.scoreRows", "cf.paeRows", "cf.paeOutRows", "cf.tmRows1", "cf.tmInterfaceRows",
                             "cf.prodc" });
    else
#endif
    releaseScratch({ "cf.zc", "cf.xn", "cf.scoreRows", "cf.paeRows", "cf.paeOutRows", "cf.tmRows1", "cf.tmInterfaceRows",
                     "cf.prodc" });
    if (!shardShared && keepPair && held) CK(cudaMemcpyAsync(zl, resid, held * C * 2, cudaMemcpyDefault, STREAM));   // (the trunk's share again)
    if (!shardShared && shareKept) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(resid)); }
  }
  mg::allGather(pooledS, (size_t)lo * C * 4, (size_t)rows * C * 4);
  mg::allGather(tmS, (size_t)lo * 16, (size_t)rows * 16);
  mg::allGather(chainS, (size_t)lo * nc * 8, (size_t)(hi - lo) * nc * 8);
  if (globalS) mg::allGather(*globalS, (size_t)lo * nc * 8, (size_t)(hi - lo) * nc * 8);
  if (!shardShared) { CK(cudaFree(dChainOf)); CK(cudaFree(itm.tables)); }
  if (!LF_EF2_PAE_SLAB) mg::allGather(paeS, (size_t)lo * Tp * 4, (size_t)rows * Tp * 4);
  // the single and the per-atom pLDDT (confidenceHead's, on the gathered pooling) - every rank alike
  float* single = scratch<float>("cf.single", (size_t)T * Cs);
  gemm(pooled, F("confidence/poolingOutput"), single, T, C, Cs);
  int bins = (int)dimOf("f/confidence/plddtWeight", 2), slots = (int)dimOf("f/confidence/plddtWeight", 0);
  std::vector<int> localA2t;
  int* dSlot = nullptr;
#if LF_EF2_SHARD_CONF_SHARED
  if (shardShared) {
    if (!shared->atomReady) {
      shared->a2t.resize(A);
      std::vector<int> slot(A);
      CK(cudaMemcpy(shared->a2t.data(), Idev("atom_to_token"), A * 4, cudaMemcpyDeviceToHost));
      for (int a = 0, k = 0; a < A; ++a) { if (a > 0 && shared->a2t[a] != shared->a2t[a - 1]) k = 0; slot[a] = std::min(k++, slots - 1); }
      shared->dSlot = upload(slot.data(), A);
      shared->atomMask = download(W("atom_mask"), A);
      shared->atomReady = true;
    }
    dSlot = shared->dSlot;
  } else
#endif
  {
    localA2t.resize(A);
    std::vector<int> slot(A);
    CK(cudaMemcpy(localA2t.data(), Idev("atom_to_token"), A * 4, cudaMemcpyDeviceToHost));
    for (int a = 0, k = 0; a < A; ++a) { if (a > 0 && localA2t[a] != localA2t[a - 1]) k = 0; slot[a] = std::min(k++, slots - 1); }
    dSlot = upload(slot.data(), A);
  }
  const std::vector<int>& a2t =
#if LF_EF2_SHARD_CONF_SHARED
      shardShared ? shared->a2t :
#endif
      localA2t;
  float* pa = scratch<float>("cf.pa", A);
  layerNorm(single, single, T, Cs, F("confidence/plddtNorm/scale"), F("confidence/plddtNorm/offset"));
  plddtAtomK<<<A, 64, 0, STREAM>>>(single, Idev("atom_to_token"), dSlot, F("confidence/plddtWeight"), pa, A, Cs, bins);
  Confidence out;
  out.plddtAtom = download(pa, A);
  std::vector<float> mask_ =
#if LF_EF2_SHARD_CONF_SHARED
      shardShared ? shared->atomMask :
#endif
      download(W("atom_mask"), A);
  out.plddtToken.assign(T, 0.f);
  std::vector<float> cnt(T, 0.f);
  double wsum = 0, wtot = 0;
  for (int a = 0; a < A; ++a) {
    out.plddtToken[a2t[a]] += out.plddtAtom[a] * mask_[a]; cnt[a2t[a]] += mask_[a];
    wsum += out.plddtAtom[a] * mask_[a]; wtot += mask_[a];
  }
  for (int t = 0; t < T; ++t) out.plddtToken[t] /= std::max(cnt[t], 1e-6f);
  out.meanPlddt = wsum / (wtot + 1e-8);
  out.atomToken = a2t; out.atomMask = mask_;
  if (globalS && mg::RANK == 0) out.pairChainsIptm = pairChainsIptm(itm.L, (double*)globalS->local);
  out.tmChainRows.resize((size_t)T * nc);
  CK(cudaMemcpy(out.tmChainRows.data(), chainRows, out.tmChainRows.size() * 8, cudaMemcpyDeviceToHost));
  if (LF_EF2_PAE_SLAB) readPairSlabsEf2(paeS, T, out.pae);
  else {
    out.pae.resize(P);
    CK(cudaMemcpy2D(out.pae.data(), (size_t)T * 4, paeBase, (size_t)Tp * 4, (size_t)T * 4, T, cudaMemcpyDeviceToHost));
  }
  std::vector<double> rowsH(2 * (size_t)T);
  CK(cudaMemcpy(rowsH.data(), rowsD, rowsH.size() * 8, cudaMemcpyDeviceToHost));
  double ptm = -1e30, iptm = -1e30;
  for (int i = 0; i < T; ++i) { ptm = std::max(ptm, rowsH[2 * i]); iptm = std::max(iptm, rowsH[2 * i + 1]); }
  out.ptm = ptm; out.iptm = iptm;
  if (!shardShared) CK(cudaFree(dSlot));
  return out;
}
