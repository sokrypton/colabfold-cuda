// z_init, the recycle and the 24-block pair trunk, and the distogram (webgpu/esmfold2/fold.js and
// cpu/esmfold2/pair-features.js are the reading):
//
//   z_init = z_init_1(s)[i] + z_init_2(s)[j] + rel_pos + token_bonds + lm_z
//   z = 0;  num_loops + 1 times:  z = z_init + Linear(LN(z));  z = trunk(z)
//   trunk block: z += triangle out(z); z += triangle in(z); z += transition(z)      (no biases anywhere)
//   distogram = (z + z^T) @ W + b
// The trunk is AF3's pairformer block with its grid attentions and single track removed, and the
// bundle carries it in AF3's shapes: a triangle's projection and gate interleave a and b per channel,
// the transition's widening is [gate | value].
#pragma once
#include "fused256.cuh"
#include <functional>

// relative position bins (residue 66, token 66, same entity 1, chain 6 = 139), one-hot rows summed;
// computed where it is read (z_init, the diffusion's conditioning, the confidence head), never stored
struct RelIdx { const int *ri, *asym, *sym, *ent, *ti; const float* Wt; };
// token_bonds as each row's bonded columns: the input's [T, T] is nearly all zeros and stays on the host (Model::hostOnly)
// - 1.1 GB a GPU at 16,549 tokens. Built per fold (buildBonds), read through bondAt
struct Bonds { const int* start; const int* col; const float* val; };
inline Bonds BONDS{};
__device__ __forceinline__ float bondAt(const Bonds& b, int i, int j) {
  for (int k = b.start[i]; k < b.start[i + 1]; ++k) if (b.col[k] == j) return b.val[k];
  return 0.f;
}
inline void buildBonds(int T) {
  static int* start = nullptr; static int* col = nullptr; static float* val = nullptr;
  for (void* p : { (void*)start, (void*)col, (void*)val }) if (p) CK(cudaFree(p));
  const float* d = M.f("token_bonds");
  std::vector<int> s(T + 1, 0), c; std::vector<float> v;
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) if (d[(size_t)i * T + j] != 0.f) { c.push_back(j); v.push_back(d[(size_t)i * T + j]); }
    s[i + 1] = (int)c.size();
  }
  CK(cudaMalloc(&start, s.size() * 4)); CK(cudaMalloc(&col, std::max<size_t>(c.size(), 1) * 4)); CK(cudaMalloc(&val, std::max<size_t>(v.size(), 1) * 4));
  CK(cudaMemcpy(start, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  if (!c.empty()) { CK(cudaMemcpy(col, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(val, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
  BONDS = { start, col, val };
}
inline RelIdx relIdx() {
  return {Idev("residue_index"), Idev("asym_id"), Idev("sym_id"), Idev("entity_id"), Idev("token_index"), F("featuriser/relPos")};
}
__device__ __forceinline__ float relPosAt(const RelIdx& r, int i, int j, int c, int C) {
  const int rb = 32, cb = 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  bool sameChain = r.asym[i] == r.asym[j], sameRes = r.ri[i] == r.ri[j];
  int b0 = sameChain ? clip(r.ri[i] - r.ri[j] + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(r.ti[i] - r.ti[j] + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(r.sym[i] - r.sym[j] + cb, 2 * cb);
  const int w = 2 * rb + 2;
  float v = r.Wt[(size_t)b0 * C + c] + r.Wt[(size_t)(w + b1) * C + c] + r.Wt[(size_t)(2 * w + 1 + b3) * C + c];
  if (r.ent[i] == r.ent[j]) v += r.Wt[(size_t)(2 * w) * C + c];
  return v;
}
__global__ void relPosK(RelIdx r, float* out, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per (pair, channel)
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  out[t] = relPosAt(r, (int)(ij / T), (int)(ij % T), c, C);
}
// z_init = rows[i] + cols[j] + relpos + bonds * w_bond + lm_z
__global__ void zInitK(const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                       const float* lmZ, float* z, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  z[t] = rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lmZ ? lmZ[t] : 0.f);
}

// a STREAMED z_init (a card short of room): neither it nor the language model's pair is kept - each loop
// makes its rows a block at a time from the per-token states and adds them in (zInitK's sum, in its order)
struct ZInitStream { const float* rows; const float* cols; const float* s; int P; };
inline ZInitStream ZINIT_STREAM{};
template <class TZ>
__global__ void zInitAddRowsK(TZ* z, const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                              const float* lm, int T, int C, size_t r0, size_t cnt) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; int i = (int)(ij / T), j = (int)(ij % T);
  // (lm null: z_init without the language model's term - the released models' recycle, which injects that pair itself)
  const float add = rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lm ? lm[t] : 0.f);
  if constexpr (std::is_same_v<TZ, float>) z[r0 * C + t] += add;
  else z[r0 * C + t] = __float2bfloat16(__bfloat162float(z[r0 * C + t]) + add);
}
// the trunk's pair held in bf16 from the recycle on (a card short of room, where every block takes the fused bf16
// forms): half the bytes of the f32 z the trunk and every reader after it held - 25 GB at 4,940 tokens, where ESMFold2
// ran out in the trunk's triangle. The recycle's arithmetic stays f32 a chunk of rows at a time; set by ef2.cu
inline bool EF2_Z16 = false;
inline void zInitAddStreamed(float* z, int T, int C) {
  const ZInitStream& zs = ZINIT_STREAM;
  int bi = lmPairBlock(T, zs.P);
  float* lm = scratch<float>("zi.lmRows", (size_t)bi * T * zs.P);
  for (int i0 = 0; i0 < T; i0 += bi) {
    int b = std::min(bi, T - i0); size_t cells = (size_t)b * T;
    lmPairRows(zs.s, T, zs.P, i0, b, lm);
    if (EF2_Z16) zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(z), zs.rows, zs.cols, relIdx(),
                   BONDS, F("featuriser/tokenBonds"), lm, T, C, (size_t)i0 * T, cells);
    else zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(z, zs.rows, zs.cols, relIdx(), BONDS, F("featuriser/tokenBonds"),
                                                              lm, T, C, (size_t)i0 * T, cells);
  }
}
inline void zInit(int T, int C, const float* sInputs, int Si, const float* lmZ, float* z, bool check) {
  size_t P = (size_t)T * T;
  float* rows = scratch<float>("zi.rows", (size_t)T * C); float* cols = scratch<float>("zi.cols", (size_t)T * C);
  gemm(sInputs, F("featuriser/zInit1"), rows, T, Si, C);
  gemm(sInputs, F("featuriser/zInit2"), cols, T, Si, C);
  if (check) {
    checkOracle("z_init_1", rows, (size_t)T * C, "o/z_init_1");
    checkOracle("z_init_2", cols, (size_t)T * C, "o/z_init_2");
    float* rel = scratch<float>("zi.rel", P * C);
    relPosK<<<blocks(P * C), 256, 0, STREAM>>>(relIdx(), rel, T, C);
    checkOracle("rel_pos", rel, P * C, "o/rel_pos");
  }
  zInitK<<<blocks(P * C), 256, 0, STREAM>>>(rows, cols, relIdx(), BONDS, F("featuriser/tokenBonds"), lmZ, z, T, C);
}

// ---------------------------------------------------------------- the trunk, float32
__global__ void triSplitInterleavedK(const float* __restrict__ proj, const float* __restrict__ gate,
                                     const float* __restrict__ mask, float* __restrict__ a, float* __restrict__ b,
                                     size_t pairs, int C) {
  __shared__ float tileA[32][33], tileB[32][33];
  size_t r0 = (size_t)blockIdx.x * 32;
  int c0 = (int)blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  int cLoad = c0 + tx;
  #pragma unroll
  for (int ry = ty; ry < 32; ry += 8) {
    size_t r = r0 + ry;
    float va = 0.f, vb = 0.f;
    if (r < pairs && cLoad < C) {
      float m = __ldg(mask + r);
      float2 pr = __ldg(reinterpret_cast<const float2*>(proj + r * 2 * C) + cLoad);
      float2 gt = __ldg(reinterpret_cast<const float2*>(gate + r * 2 * C) + cLoad);
      va = pr.x * m / (1.f + expf(-gt.x));
      vb = pr.y * m / (1.f + expf(-gt.y));
    }
    tileA[ry][tx] = va;
    tileB[ry][tx] = vb;
  }
  __syncthreads();
  size_t rStore = r0 + tx;
  if (rStore < pairs) {
    #pragma unroll
    for (int cy = ty; cy < 32; cy += 8) {
      int c = c0 + cy;
      if (c < C) {
        size_t at = (size_t)c * pairs + rStore;
        a[at] = tileA[tx][cy];
        b[at] = tileB[tx][cy];
      }
    }
  }
}
__global__ void fillK(float* out, float v, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = v;
}

inline void triangle(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  size_t P = (size_t)L * L;
  float* xn = scratch<float>("tri.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"));
  float* proj = scratch<float>("tri.proj", P * 2 * C); float* gate = scratch<float>("tri.gate", P * 2 * C);
  gemm(xn, F(Tn + "projection"), proj, P, C, 2 * C);
  gemm(xn, F(Tn + "gate"), gate, P, C, 2 * C);
  float* a = scratch<float>("tri.a", P * C); float* b = scratch<float>("tri.b", P * C);
  triSplitInterleavedK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
      proj, gate, mask, a, b, P, C);
  float* prod = scratch<float>("tri.prod", P * C);
  const float one = 1.f, zero = 0.f;
  // per channel (row-major [i][k] planes): outgoing out[i,j] = sum_k a[i,k] b[j,k]; incoming sum_k a[k,j] b[k,i]
  if (outgoing)
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, L, L, L, &one, b, L, P, a, L, P, &zero, prod, L, P, C));
  else
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, L, &one, a, L, P, b, L, P, &zero, prod, L, P, C));
  float* rowsP = scratch<float>("tri.rows", P * C);
  if ((C == 256 || C == 128) && (size_t)C * 33 * 4 <= 48 * 1024) {
    centerNormHK<float><<<(unsigned)((P + 31) / 32), 256, (size_t)C * 33 * 4, STREAM>>>(
        prod, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), L, L);
  } else {
    channelMajorToRowsTileK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
        prod, rowsP, P, C);
    layerNorm(rowsP, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"));
  }
  float* out = scratch<float>("tri.out", P * C);
  gemm(rowsP, F(Tn + "outputProjection"), out, P, C, C);
  float* g = scratch<float>("tri.g", P * C);
  gemm(xn, F(Tn + "gatingLinear"), g, P, C, C);
  gateMulAddK<<<blocks((C & 3) == 0 ? P * (size_t)(C >> 2) : P * C), 256, 0, STREAM>>>(pair, out, g, P * C);
}
// the SwiGLU transition over any rows (the MSA encoder's MSA track too), residual added
inline void rowsTransition(float* x, size_t P, int C, const std::string& Tn) {
  if (FAST) { transitionFast(x, P, C, Tn); return; }
  float* pair = x; int I = (int)dimOf("f/" + Tn + "transition2", 0);
  float* xn = scratch<float>("tr.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
  // a chunk of rows at a time: the widened rows are 2I per pair
  size_t chunk = std::max<size_t>(1, ((size_t)64 << 20) / (2 * (size_t)I));
  float* h = scratch<float>("tr.h", std::min(P, chunk) * 2 * I); float* g = scratch<float>("tr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    gemm(xn + r0 * C, F(Tn + "transition1"), h, r, C, 2 * I);
    swigluK<<<blocks((I & 3) == 0 ? r * (size_t)(I >> 2) : r * I), 256, 0, STREAM>>>(h, g, r, I);
    gemm(g, F(Tn + "transition2"), pair + r0 * C, r, I, C, 1.f);
  }
}
inline void pairTransition(float* pair, int L, int C, const std::string& Tn) { rowsTransition(pair, (size_t)L * L, C, Tn); }
// the 256-channel block on the fused kernels (fused256.cuh): triInK -> the f16 contraction -> triangleOutK,
// and transitionUpK -> the second GEMM (cuBLASLt, the residual as beta)
#include "../../af3/src/tricontract.cuh"
#include "fp8tri.cuh"
#include "pair90.cuh"      // (Hopper: the triangle's input and output kernels and the pair transition on wgmma and TMA)
template <class TA, class TP>
inline bool triangle256As(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing,
                          cudaDataType ta, cudaDataType tp, const std::string& fuseTrans = "") {
  int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
  // the Hopper path's planes padded to 16 tokens: cuBLAS's contraction is up to 5% faster on rows of a multiple of 32 bytes (a GH200 at
  // 1,410 MHz: 3,000 tokens 21.64 ms a call on 3,000-wide planes, 20.50 on 3,008; 2,500: 12.43 on 2,504, 12.19 on 2,512)
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    if (C == tri90::CZ && tri90::use(L) && !fp8Tensor()) {
      // (...and to the next 32 at the sizes where cuBLASLt's FP8 contraction is faster on it than on the 16 below - measured on
      // a GH200 over every 16 from 64 to 1,040, 256 planes, us a call: 272 37 / 288 33, 304 44 / 320 37, 400 82 / 416 68, 432 92 /
      // 448 75, 528 154 / 544 120, 688 296 / 704 203, 784 319 / 800 276, 1,008 491 / 1,024 440; at the others (464 / 480 79 / 79,
      // 336 / 352, 208 / 224) the wider plane buys nothing and costs its bytes - 450 residues were 2% slower padded to 480. The
      // library's tiles decide, so it is a table, not a rule. The input kernel does not run the padding rows. EF2_LP32=0 for 16)
      static const bool lp32 = !(getenv("EF2_LP32") && !atoi(getenv("EF2_LP32")));
      static const int faster32[] = { 80, 112, 272, 304, 400, 432, 528, 624, 688, 752, 784, 816, 848, 880, 976, 1008 };
      Lp = (L + 15) / 16 * 16;
      if (lp32 && PAIR16 && fp8TriHopper())
        for (int v : faster32) if (v == Lp) { Lp += 16; break; }
      plane = (size_t)Lp * Lp;
    }
  }
  // (the Hopper path on a bf16 pair computes the output gate in its output kernel: no t2)
  const bool hopGated = std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16> && C == tri90::CZ && tri90::use(L) && PAIR16 && !fp8Tensor();
  half* t2 = hopGated ? nullptr : scratch<half>("ftri.t2", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // FP8 operands where the card has FP8 tensor instructions (fp8Tensor): both directions in the outgoing layout - the
    // incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3 GEMM into the bf16 product
    if (fp8Tensor()) {
      using F8 = __nv_fp8_e4m3;
      // (an FP8 GEMM's leading dimensions are whole multiples of 16 elements: the padded plane to 16, not 8)
      Lp = (L + 15) / 16 * 16; plane = (size_t)Lp * Lp;
      F8* a = scratch<F8>("ftri.a8", plane * C);
      F8* b = scratch<F8>("ftri.b8", plane * C);
      RectMap rm; rm.T = !outgoing;
      // ...and the output gate t2 e4m3 as well (an approximation: the sigmoid's argument to 3 mantissa bits; half the
      // bytes of the [rows, C] gate the input kernel writes and the output kernel reads)
      F8* t2q = scratch<F8>("ftri.t28", plane * C);
      // ...and the input kernel itself on e4m3 MMAs where the card has them (fp8tri.cuh: triIn256K's form, half its
      // fragments and stage bytes), the f16-MMA kernel where that form does not apply
      if (!f8t::triIn(Tn, pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), a, b, t2q, L, Lp, plane, rm, C))
        triIn256<F8, F8>(pair, mask, Tn, a, b, t2q, L, Lp, plane, rm);
      TP* prod = scratch<TP>("ftri.prod", plane * C);
      // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with a', b' the transposed operands, sum_k b'[i][k] a'[j][k])
      if (outgoing) triContractTN(Lp, plane, C, 1.f, a, b, prod, true);
      else triContractTN(Lp, plane, C, 1.f, b, a, prod, true);
      // (the output kernel's weight stages 32 columns wide on sm_12x - half the stage barriers for twice the stage bytes,
      // two 44 KB blocks an SM where the 16-column form's 37 KB fit two as well: on a Colab RTX PRO 6000 the kernel 159 ->
      // 152 ms of a 783-token fold, the fold 684 -> 674; 8-warp blocks lost, 167. dev/ef2.md)
      if (ccMajor() == 12) triangleOut<4, TP, F8, 32>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
      else triangleOut<4, TP, F8>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
      return false;
    }
  }
  TA *a, *b;
  bool done = false, transposed = false;
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // an H100/H200 from 256 tokens: the input and output kernels on wgmma, a and b in one allocation (triin90.cuh, pair90.cuh)
    // ...its planes e4m3 and the contraction cuBLASLt's FP8 GEMM where the pair is bf16 (fp8TriHopper, af3/src/common.cuh: the one FP8
    // form ahead on this card; both directions in the outgoing layout, the incoming one's pair read transposed)
    if (C == tri90::CZ && tri90::use(L) && PAIR16 && fp8TriHopper()) {
      uint8_t* a8 = scratch<uint8_t>("ftri.ab90f8", 2 * plane * C); uint8_t* b8 = a8 + plane * C;
      tri90::triIn(pair, mask == tri90::ONES_MASK ? nullptr : mask, Tn, a8, nullptr, L, Lp, !outgoing, true);
      TP* prod8 = scratch<TP>("ftri.prod", plane * C);
      if (outgoing) triContractTN(Lp, plane, C, 1.f, a8, b8, prod8, true);
      else triContractTN(Lp, plane, C, 1.f, b8, a8, prod8, true);
      if (!fuseTrans.empty() && tri90::triOutTrans(prod8, pair, L, Lp, Tn, fuseTrans)) return true;
      tri90::triOutGated(prod8, pair, L, Lp, Tn);
      return false;
    }
    if (C == tri90::CZ && tri90::use(L)) {
      a = scratch<TA>("ftri.ab90", 2 * plane * C); b = a + plane * C;
      // (a bf16 pair: the gate in the output kernel, no t2 - and on padded planes the incoming direction read transposed, so both directions
      //  contract in cuBLAS's faster form: 3,000 tokens at 1,410 MHz 2,406 -> 2,367 ms of incoming contractions)
      transposed = PAIR16 && Lp != L && !outgoing;
      tri90::triIn(pair, mask == tri90::ONES_MASK ? nullptr : mask, Tn, a, PAIR16 ? nullptr : t2, L, Lp, transposed);
      done = true;
    }
  }
  if (!done) {
    a = scratch<TA>("ftri.a", plane * C); b = scratch<TA>("ftri.b", plane * C);
    triIn256<TA>(pair, mask, Tn, a, b, t2, L, Lp, plane);
  }
  TP* prod = scratch<TP>("ftri.prod", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16>) {   // af3's contraction, a cached plan at every size
    // (our incoming product is P[i][j] = sum_k b[k][i] a[k][j]: on transposed planes that is the outgoing form with a and b exchanged)
    if (done && Lp != L) {
      // the Hopper path's padded planes: the product over the tokens alone (m = n = k = L to 8: cuBLAS's Hopper kernels want 8-element
      // multiples; the rows still Lp apart, so aligned) - the padded rows and columns of the product are left as they were, and the output
      // kernel reads them for tokens it does not store. 3,000 tokens at 1,410 MHz: 4,747 -> 4,709 ms of a fold's contractions
      const TA *A = transposed ? b : a, *B = transposed ? a : b;
      const int Le = (L + 7) / 8 * 8;
      if (outgoing || transposed) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, Le, Le, Le, 1.f, B, Lp, plane, A, Lp, plane, prod, Lp, plane, C);
      else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, Le, Le, Le, 1.f, A, Lp, plane, B, Lp, plane, prod, Lp, plane, C);
    } else {
      triContractBf16(outgoing, Lp, plane, C, 1.f, a, b, prod, true);
    }
  } else {
  const float one = 1.f, zero = 0.f;
  if (outgoing)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, ta, Lp, plane, a, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  else
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, ta, Lp, plane, b, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if constexpr (std::is_same_v<TP, __nv_bfloat16>) {
    if (done) {
      if (PAIR16) tri90::triOutGated(prod, pair, L, Lp, Tn);
      else tri90::triOut(prod, t2, pair, L, Lp, Tn);
      return false;
    }
  }
  triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp);
  return false;
}
inline bool bf16Mma() {          // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static int major = ccMajor();
  return major >= 8;
}
inline bool triangle256(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing,
                        const std::string& fuseTrans = "") {
  if (bf16Mma()) return triangle256As<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing, CUDA_R_16BF, CUDA_R_16BF, fuseTrans);
  return triangle256As<half, float>(pair, mask, L, C, Tn, outgoing, CUDA_R_16F, CUDA_R_32F, fuseTrans);
}
#include "transf8.cuh"
#include "transi8.cuh"
// pair (bf16) += x (f32), four elements a thread: a T4's down projection, f32 a chunk of rows, into its 16-bit pair
__global__ void addIntoBf16K(const float4* __restrict__ x, uint2* __restrict__ pair, size_t n4) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = x[i];
  uint2 u = pair[i];
  __nv_bfloat162* h0 = reinterpret_cast<__nv_bfloat162*>(&u.x); __nv_bfloat162* h1 = reinterpret_cast<__nv_bfloat162*>(&u.y);
  const float2 a = __bfloat1622float2(*h0), b = __bfloat1622float2(*h1);
  *h0 = __floats2bfloat162_rn(a.x + v.x, a.y + v.y);
  *h1 = __floats2bfloat162_rn(b.x + v.z, b.y + v.w);
  pair[i] = u;
}
inline void transition256(float* pair, size_t P, int C, const std::string& Tn) {
  int I = (int)dimOf("f/" + Tn + "transition2", 0);
  // an H100/H200 from 256 x 256 rows: the whole transition in one kernel, its hidden rows never written (pair90.cuh)
  if (C == tri90::CZ && tri90::useTrans(P, I)) { tri90::transition(pair, P, Tn); return; }
  // whole waves of transitionUpK within ~64 MB of widened rows (see transitionUpWaveRows) - or 1 GB where the card
  // has the room: fewer, larger down-projection GEMMs, which cuBLAS runs on a faster kernel past ~100k rows. The
  // trunk at 988 tokens 2556 -> 2485 ms (-2.8%), at 494 601 -> 598, at 261 194 -> 193, byte-identical on all three
  const size_t budget = roomFor((size_t)1 << 30, {"ftr.g", "ftr.gbf"}) ? (size_t)1 << 30 : (size_t)64 << 20;
  static std::map<std::string, half*> w1tCache;
  static const bool w1tHook = (FORGET_HOOKS.push_back([] { w1tCache.clear(); }), true);
  (void)w1tHook;
  half* w1t = nullptr;
  auto it = w1tCache.find(Tn);
  if (it != w1tCache.end()) {
    w1t = it->second;
  } else if (roomFor((size_t)512 << 20)) {
    w1t = wpool<half>((size_t)2 * C * I);
    tileTransitionUp(Fh(Tn + "transition1"), C, I, w1t);
    w1tCache[Tn] = w1t;
  } else {
    w1t = scratch<half>("ftr.w1t", (size_t)2 * C * I);
    tileTransitionUp(Fh(Tn + "transition1"), C, I, w1t);
  }
  if (!fused256Big()) {            // a T4: the 16-warp form, its rows normed in rounds (byte-identical)
    constexpr int WU = 16, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU, 16, 8>();
    size_t chunk = transitionUpChunkRows<256, WU, 16, 8>(smem, budget / (2 * (size_t)I));
    half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
    if (PAIR16) {
      // (the pair bf16 on a card with no bf16 tensor instructions: the up kernel reads it as such, the down
      //  projection is f16 into an f32 chunk of rows, added into the pair - one rounding to bf16, as the bf16 GEMM's)
      using B16 = __nv_bfloat16;
      float* o = scratch<float>("ftr.o32", std::min(P, chunk) * C);
      static bool attr16 = false;
      if (!attr16) { smemAttr((transitionUpK<256, WU, 16, 8, B16>), (int)smem); attr16 = true; }
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        transitionUpK<256, WU, 16, 8, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
        ltGemm(g, Fh(Tn + "transition2"), o, false, r, I, C, nullptr, false, 0.f);
        addIntoBf16K<<<blocks(r * C / 4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(o), reinterpret_cast<uint2*>(rows), r * C / 4);
      }
      return;
    }
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 16, 8>), (int)smem); attr = true; }
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      transitionUpK<256, WU, 16, 8><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
    }
    return;
  }
  size_t chunk = transitionUpChunkRows<256, 8>(transitionUpSmem<256, 8>(), budget / (2 * (size_t)I));
  if (PAIR16) {
    // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the pair
    using B16 = __nv_bfloat16;
    constexpr int WU = 8, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU>();
    // A card whose multiprocessor holds ONE block of the 8-warp form (67.6 KB: a GB10's ~99 KB an SM, where an A100's
    // 164 KB holds two) takes the mid form - the same 8 warps with 16-column stages and the rows normed in four
    // rounds, 33 KB held to 128 registers so two blocks an SM run. Every form sums in the same order (byte-identical).
    static const bool mid = [] {
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm < 2 * (transitionUpSmem<256, 8>() + 1024);
    }();
    // ...and on a card with FP8 tensor instructions (fp8Tensor: a GB10) the gated rows written e4m3 and the second GEMM in
    // FP8 (fp8GemmTN, accumulating into the bf16 pair): half the bytes of the [rows, I] rows both ways - the GEMM and the
    // widening are memory-bound there. W2 is held e4m3 transposed (the TN layout an FP8 GEMM takes) at a per-tensor scale
    // (448 / max|W2|: its ~0.04 weights would otherwise sit in e4m3's subnormals), undone by alpha; the gated rows unscaled,
    // as the triangle's FP8 operands are.
    if (mid && fp8Tensor()) {
      using F8 = __nv_fp8_e4m3;
      struct W8 { const F8* w; float alpha; };
      static std::map<std::string, W8> w8Cache;
      static const bool w8Hook = (FORGET_HOOKS.push_back([] { w8Cache.clear(); }), true);
      (void)w8Hook;
      auto wit = w8Cache.find(Tn);
      if (wit == w8Cache.end()) {
        std::vector<float> w2((size_t)I * C);
        CK(cudaMemcpy(w2.data(), F(Tn + "transition2"), w2.size() * 4, cudaMemcpyDeviceToHost));   // [I][C]
        float amax = 0.f; for (float v : w2) amax = std::max(amax, std::fabs(v));
        const float sc = amax > 0.f ? 448.f / amax : 1.f;
        std::vector<F8> t((size_t)C * I);
        for (int i = 0; i < I; ++i) for (int c = 0; c < C; ++c) t[(size_t)c * I + i] = F8(w2[(size_t)i * C + c] * sc);
        F8* d = wpool<F8>(t.size());
        CK(cudaMemcpy(d, t.data(), t.size(), cudaMemcpyHostToDevice));
        wit = w8Cache.emplace(Tn, W8{d, 1.f / sc}).first;
      }
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
      F8* gm = scratch<F8>("ftr.g8", std::min(P, chunkM) * I);
      static bool attrF = false;
      if (!attrF) { smemAttr((transitionUpK<256, WU, 16, 4, B16, F8, 2>), (int)smemM); attrF = true; }
      // ...and the widening itself on the FP8 tensor cores (transf8.cuh: e4m3 LN'd rows and W1, m16n8k32), W1 held e4m3 at a
      // per-tensor scale in the kernel's chunk layout; transitionUpK's f16 widening where that kernel's shape does not apply
      struct W1q { const F8* w; float invS; };
      static std::map<std::string, W1q> w1qCache;
      static const bool w1qHook = (FORGET_HOOKS.push_back([] { w1qCache.clear(); }), true);
      (void)w1qHook;
      W1q w1q{nullptr, 1.f};
      if (tf8::BUILT && C == tf8::C && I % tf8::NC == 0) {
        auto qit = w1qCache.find(Tn);
        if (qit == w1qCache.end()) {
          std::vector<half> w1h((size_t)C * 2 * I);                                  // [C][2I]: the a (gate) half, then b
          CK(cudaMemcpy(w1h.data(), Fh(Tn + "transition1"), w1h.size() * 2, cudaMemcpyDeviceToHost));
          float amax = 0.f; for (half v : w1h) amax = std::max(amax, std::fabs(__half2float(v)));
          const float sc = amax > 0.f ? 448.f / amax : 1.f;
          std::vector<F8> q((size_t)C * 2 * I);
          for (int j = 0; j < I / tf8::NC; ++j)
            for (int h = 0; h < 2; ++h)
              for (int n = 0; n < tf8::NC; ++n)
                for (int k = 0; k < C; ++k)
                  q[(((size_t)j * 2 + h) * tf8::NC + n) * C + k] = F8(__half2float(w1h[(size_t)k * 2 * I + h * I + j * tf8::NC + n]) * sc);
          F8* d = wpool<F8>(q.size());
          CK(cudaMemcpy(d, q.data(), q.size(), cudaMemcpyHostToDevice));
          qit = w1qCache.emplace(Tn, W1q{d, 1.f / sc}).first;
        }
        w1q = qit->second;
      }
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        if (w1q.w)
          tf8::transitionUpF8K<B16><<<(unsigned)((r + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
            reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1q.w, w1q.invS, gm, r, I);
        else
        transitionUpK<256, WU, 16, 4, B16, F8, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, gm, r, I);
        fp8GemmTN(C, (int)r, I, wit->second.alpha, wit->second.w, I, 0, gm, I, 0, rows, C, 0, 1, CUDA_R_16BF, 1.f);
      }
      return;
    }
    if (mid) {
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
      B16* gm = scratch<B16>("ftr.gbf", std::min(P, chunkM) * I);
      static bool attrM = false;
      if (!attrM) { smemAttr((transitionUpK<256, WU, 16, 4, B16, B16, 2>), (int)smemM); attrM = true; }
      const float oneM = 1.f;
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        transitionUpK<256, WU, 16, 4, B16, B16, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, gm, r, I);
        const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &oneM, w2, CUDA_R_16BF, C, gm,
                        CUDA_R_16BF, I, &oneM, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
      return;
    }
    // an Ampere card (int8Tensor): the whole transition in one kernel on the INT8 tensor cores (transi8.cuh's ti8f) - the
    // widened rows never written, so no scratch and no chunks of rows either
    // (where an SM holds three of its blocks - an A100's 164 KB; an sm_86 card's 100 KB keeps the two-kernel form below)
    static const bool fusedI8 = [] {
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm >= 3 * (ti8f::smem() + 1024);
    }();
    if (int8Tensor() && fusedI8 && C == ti8::C && I % ti8f::NC == 0 && fitsSmem(ti8f::smem())) {
      static std::map<std::string, const unsigned char*> wqCache;
      static const bool wqHook = (FORGET_HOOKS.push_back([] { wqCache.clear(); }), true);
      (void)wqHook;
      auto qit = wqCache.find(Tn);
      if (qit == wqCache.end()) {
        unsigned char* d = wpool<unsigned char>(ti8f::packedBytes(I));
        ti8f::pack(Fh(Tn + "transition1"), Fh(Tn + "transition2"), d, I);
        qit = wqCache.emplace(Tn, d).first;
      }
      ti8f::run<B16>(pair, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), qit->second, P, I);
      return;
    }
    B16* g = scratch<B16>("ftr.gbf", std::min(P, chunk) * I);
    // an Ampere card (int8Tensor): the widening on the INT8 tensor cores (transi8.cuh), W1 held s8 at a scale a column
    if (int8Tensor() && C == ti8::C && I % ti8::NC == 0 && fitsSmem(ti8::smem())) {
      static std::map<std::string, const unsigned char*> w1qCache;
      static const bool w1qHook = (FORGET_HOOKS.push_back([] { w1qCache.clear(); }), true);
      (void)w1qHook;
      auto qit = w1qCache.find(Tn);
      if (qit == w1qCache.end()) {
        unsigned char* d = wpool<unsigned char>((size_t)(I / ti8::NC) * ti8::CHUNK);
        ti8::quantiseW1(Fh(Tn + "transition1"), d, I);              // (on the device: a download a weight stalled a cold fold 95 ms)
        qit = w1qCache.emplace(Tn, d).first;
      }
      static bool attrI = false;
      if (!attrI) { smemAttr((ti8::transitionUpI8K<B16, B16>), (int)ti8::smem()); attrI = true; }
      const float oneI = 1.f;
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        ti8::transitionUpI8K<B16, B16><<<(unsigned)((r + ti8::R - 1) / ti8::R), 32 * ti8::WARPS, ti8::smem(), STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), qit->second, g, r, I);
#ifdef LF_I8_CHECK
        {
          static bool attrC = false;
          if (!attrC) { smemAttr((transitionUpK<256, WU, 32, 1, B16, B16>), (int)smem); attrC = true; }
          B16* g2 = scratch<B16>("ftr.gbf.check", std::min(P, chunk) * I);
          transitionUpK<256, WU, 32, 1, B16, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
            reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g2, r, I);
          std::vector<B16> ha(r * I), hb(r * I);
          CK(cudaMemcpyAsync(ha.data(), g, ha.size() * 2, cudaMemcpyDeviceToHost, STREAM));
          CK(cudaMemcpyAsync(hb.data(), g2, hb.size() * 2, cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));
          double d2 = 0, n2 = 0; for (size_t i = 0; i < ha.size(); ++i) { double a = __bfloat162float(ha[i]), b = __bfloat162float(hb[i]); d2 += (a - b) * (a - b); n2 += b * b; }
          fprintf(stderr, "i8check transitionUp %s rows %zu relRMS %.3e\n", Tn.c_str(), r, std::sqrt(d2 / (n2 + 1e-30)));
        }
#endif
        const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &oneI, w2, CUDA_R_16BF, C, g,
                        CUDA_R_16BF, I, &oneI, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
      return;
    }
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 32, 1, B16, B16>), (int)smem); attr = true; }
    const float one = 1.f;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
      // a small pair, every 64-row block an SM to itself (to 83 tokens): the kernel in two warp sets (transitionUpSK,
      // af3's fused256.cuh) - the trunk at 68 / 80 tokens 25.2 -> 22.9, 26.0 -> 24.7 ms. (Four sets 22.8 / 24.7; 128-row
      // blocks of two sets at 96 / 112 tokens 34.2 / 37.7 against 34.4 / 36.8.)
      static const int smsU = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
      const size_t smemU = transitionUpSSmem<256, 4, 2>();
      if (smallSetsCard() && (I % 32) == 0 && (r + 63) / 64 <= (size_t)smsU && fitsSmem(smemU)) {
        static bool attrU = false;
        if (!attrU) { smemAttr((transitionUpSK<256, 4, 2, B16, B16>), (int)smemU); attrU = true; }
        transitionUpSK<256, 4, 2, B16, B16><<<(unsigned)((r + 63) / 64), 256, smemU, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      } else
      transitionUpK<256, WU, 32, 1, B16, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &one, w2, CUDA_R_16BF, C, g,
                      CUDA_R_16BF, I, &one, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    return;
  }
  half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    transitionUp<8>(pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
    ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
  }
}
#include "../../af3/src/triblocked.cuh"
// one operand's [projection | gate] (C, 2C) f16 from the interleaved projection and gate (column 2ch is a's
// channel ch, 2ch + 1 b's), side 0 = a
__global__ void operandInterleavedK(const float* proj, const float* gate, half* w, int C, int side) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  w[t] = __float2half(o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side]);
}
// the triangle multiplication in output blocks (af3/src/triblocked.cuh), for a card short of room
inline void triangleBlockedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  static std::map<std::pair<std::string, int>, half*> ops;     // (a derived weight: forgotten with the others)
  static bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, p] : ops) CK(cudaFree(p)); ops.clear(); }); hooked = true; }
  auto opOf = [&](int side) {
    auto key = std::make_pair(Tn, side);
    auto it = ops.find(key);
    if (it != ops.end()) return it->second;
    half* w = dallocT<half>((size_t)C * 2 * C);
    operandInterleavedK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(F(Tn + "projection"), F(Tn + "gate"), w, C, side);
    return ops[key] = w;
  };
  TriBlockedW w{ F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), opOf(0), opOf(1), nullptr, nullptr,
                 F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), nullptr,
                 Fh(Tn + "gatingLinear"), nullptr };
  triangleBlockedHalf(pair, mask, L, C, w, outgoing, (size_t)64 << 20);
}
// the blocks on the whole form's streaming kernels (af3's triangleBlockedFused): the input kernel over the whole
// plane for b alone, then over each block's rectangle for a and its gating rows, a bf16 contraction, and the output
// kernel over the rectangle - where triangleBlockedHalf ran an LN, a GEMM and a transposing gate a chunk and five passes
// on the way out. 2,470 tokens forced big: the fold's GPU time 43.3 -> 24.3 s (the whole form 20.3); 5CAJ forced big
// 0.023 A from the whole form (the old blocks 0.025)
// ...in FP8 where the card has FP8 tensor instructions, both directions in the outgoing GEMM's layout (as af3's
// triangleBlockedTN: the incoming operands read transposed, the plane and blocks padded to 16)
inline void triangleBlockedTNEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  using B16 = __nv_bfloat16;
  using TQ = __nv_fp8_e4m3;
  const int Lp = (L + 15) / 16 * 16; const size_t plane = (size_t)Lp * Lp;
  TQ* b = scratch<TQ>("trib.bq", plane * C);
  int width = (int)std::max<size_t>(16, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 16 * 16));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    size_t perRow = (size_t)Lp * C * (sizeof(TQ) + 4), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * Lp * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, Lp, 1.f, A, lda, sA, B, Lp, sB, prod, ldc, sC, C);
  };
  RectMap whole; whole.T = !outgoing;
  triIn256<TQ>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane, whole);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    const size_t rs = (size_t)w * Lp;
    RectMap rin{k0, Lp, 0, rs}; rin.T = !outgoing;
    triIn256<TQ>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rin);
    if (outgoing) gemm(Lp, w, b, Lp, (long long)plane, a, (long long)rs, Lp, (long long)rs);
    else gemm(w, Lp, a, Lp, (long long)rs, b, (long long)plane, w, (long long)rs);
    triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp,
                   outgoing ? rin : RectMap{0, w, k0, rs});
  }
  releaseScratch({ "trib." });
}
__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n);     // (below)
// TA, TP: the operands' and the product's types - bf16 into bf16 where the card has bf16 tensor instructions, and on
// one that has not (a T4, sm_75) f16 operands into an f32 product a block at a time. The PAIR's type is neither: the
// input and output kernels read and write it bf16 under PAIR16 whatever they are handed as operands, which is what
// lets a T4 hold its pair in 16 bits (ef2.cu's EF2_Z16).
template <class TA, class TP>
inline void triangleBlockedFusedAs(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  constexpr bool BF = std::is_same_v<TA, __nv_bfloat16>;
  const int Lp = (L + 7) / 8 * 8; const size_t plane = (size_t)Lp * Lp;
  TA* b = scratch<TA>("trib.bbf", plane * C);
  int width = (int)std::max<size_t>(8, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 8 * 8));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    // a, its gating rows, the product (bf16: 6 bytes a channel; an f32 product and its bf16 copy: 10)
    size_t perRow = (size_t)Lp * C * (BF ? 6 : 10), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 8 * 8));
  }
  TA* a = scratch<TA>("trib.abf", (size_t)width * Lp * C);
  TP* prod = scratch<TP>(BF ? "trib.pbf" : "trib.p32", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemms = [&](cublasOperation_t oa, cublasOperation_t ob, int m, int nn, const TA* A, int lda, long long sA, const TA* B,
                   int ldb, long long sB, int ldc, long long sC) {
    if constexpr (BF) bf16Gemms(oa, ob, m, nn, Lp, 1.f, A, lda, sA, B, ldb, sB, prod, ldc, sC, C);
    else {
      const float one = 1.f, zero = 0.f;
      CB(cublasGemmStridedBatchedEx(H, oa, ob, m, nn, Lp, &one, A, CUDA_R_16F, lda, sA, B, CUDA_R_16F, ldb, sB, &zero, prod,
                                    CUDA_R_32F, ldc, sC, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };
  triIn256<TA>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    RectMap rm = outgoing ? RectMap{k0, Lp, 0, (size_t)w * Lp} : RectMap{0, w, k0, (size_t)Lp * w};
    triIn256<TA>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rm);
    if (outgoing) gemms(CUBLAS_OP_T, CUBLAS_OP_N, Lp, w, b, Lp, (long long)plane, a, Lp, (long long)rm.size, Lp, (long long)rm.size);
    else gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, Lp, a, w, (long long)rm.size, b, Lp, (long long)plane, w, (long long)rm.size);
    if constexpr (BF) {
      triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    } else {
      // (the output kernel's rectangle form reads a 16-bit product: the block's f32 one narrowed to bf16 first - the
      //  same rounding the bf16 contraction makes where the card has one)
      const size_t ne = rm.size * (size_t)C;
      __nv_bfloat16* p16 = scratch<__nv_bfloat16>("trib.pbf", (size_t)width * Lp * C);
      ef2ToBf16K<<<blocks((ne & 3) == 0 ? (ne >> 2) : ne), 256, 0, STREAM>>>(reinterpret_cast<const float*>(prod), p16, ne);
      triangleOut<4>(p16, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    }
  }
  releaseScratch({ "trib." });
}
inline void triangleBlockedFusedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  if (fp8Tensor()) { triangleBlockedTNEf2(pair, mask, L, C, Tn, outgoing); return; }
  if (bf16Mma()) triangleBlockedFusedAs<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing);
  else triangleBlockedFusedAs<half, float>(pair, mask, L, C, Tn, outgoing);
}
inline void trunkBlock(float* pair, const float* mask, int L, int C, const std::string& prefix, int b) {
  std::string B = prefix + "/" + std::to_string(b) + "/";
  // on a card short of room, the triangles in output blocks where the whole forms would not fit with room
  // to spare (the transitions already go a chunk of rows at a time)
  if (FAST && shortPair((size_t)L * L, C)) {
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    // (Hopper's kernels on a bf16 pair hold the a/b planes and the product alone - three plane-sized bf16 buffers, on planes padded to 16)
    const bool hop = C == tri90::CZ && tri90::use(L) && PAIR16 && bf16Mma() && !fp8Tensor();
    const size_t plane16 = (size_t)((L + 15) / 16 * 16) * ((L + 15) / 16 * 16);
    if (hop ? !roomFor(3 * plane16 * C * 2, { "ftri.ab90", "ftri.prod" })
            : !roomFor(5 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" })) {
      releaseScratch({ "ftri." });
      if (C == 256 && L >= fused256MinTokens() && fused256Fits() &&
          (bf16Mma() || PAIR16)) {      // (a T4: the fused blocks where its pair is 16-bit - ef2.cu, EF2_Z16)
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      } else {
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      }
      if (C == 256 && L >= fused256MinTokens() && fused256Fits()) transition256(pair, (size_t)L * L, C, B + "pairTransition/");
      else transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
      return;
    }
  }
  // the fused kernels' 64-128-pair tiles leave a small pair track's device idle: measured, warm, trunk of
  // 4 passes - 68 tokens 43.2 ms unfused against 52.7 fused; 92: 71.5 / 58.3; 195: 201 / 190;
  // 261: 368 / 320; 476: 1131 / 953
  if (FAST && C == 256 && L >= fused256MinTokens() && fused256Fits()) {
    triangle256(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
    if (!triangle256(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false, B + "pairTransition/"))
      transition256(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  if (FAST) {
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
    transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  triangle(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
  triangle(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
  pairTransition(pair, L, C, B + "pairTransition/");
}

// the recycle loop: z (out) = the trunk's last pass
// ---------------------------------------------------------------- the released models' recycle (parcae)
// counter-based randoms: a uniform in [0, 1) from (seed, stream, index), splitmix64 twice - so a fold is the
// same fold for the same seed, whatever the launch shape
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t stream, uint64_t i) {
  return (float)(mix64(seed ^ mix64(stream * 0x100000001B3ull + i)) >> 40) * (1.f / 16777216.f);
}
// the initial pair state: a normal of std sqrt(2 / (5 C)) truncated at 3 std (biohub's _init_pair_state -
// trunc_normal_, which redraws past the bounds; here a Box-Muller draw redrawn the same way)
// (off: the element's place in the whole pair - a sharded rank's rows draw what one GPU's draw there; TZ bf16 for its share)
template <class TZ = float>
__global__ void truncNormalK(TZ* z, size_t n, float std, uint64_t seed, size_t off = 0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const size_t g = off + t;
  float v = 0.f;
  for (int k = 0; k < 64; ++k) {
    float u1 = fmaxf(uniform01(seed, 2 * k, g), 1e-7f), u2 = uniform01(seed, 2 * k + 1, g);
    v = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
    if (fabsf(v) <= 3.f) break;
  }
  z[t] = (TZ)(fminf(fmaxf(v, -3.f), 3.f) * std);
}
// out = dropout(in, p): zeroed with probability p, else scaled by 1 / (1 - p) (F.dropout, training=True)
template <class TO = float>
__global__ void dropoutK(const float* in, TO* out, size_t n, float p, uint64_t seed, uint64_t stream, size_t off = 0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  out[t] = (TO)(uniform01(seed, stream, off + t) < p ? 0.f : in[t] / (1.f - p));
}
// z = a * z + y, a per channel, z bf16 (a sharded rank's share)
__global__ void decayUpdate16K(__nv_bfloat16* z, const float* y, const float* a, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  z[t] = __float2bfloat16(a[t % C] * __bfloat162float(z[t]) + y[t]);
}
// z = a * z + y, a per channel (optionally writing a bf16 copy z16Out for the following trunkBlocks)
__global__ void decayUpdateK(float* __restrict__ z, const float* __restrict__ y, const float* __restrict__ a,
                             size_t rows, int C, __nv_bfloat16* __restrict__ z16Out = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)z | (uintptr_t)y | (uintptr_t)a) & 15) == 0 && ((uintptr_t)z16Out & 7) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    int c = ((c4 & (c4 - 1)) == 0) ? (int)(t & (size_t)(c4 - 1)) : (int)(t % c4);
    float4 zv = reinterpret_cast<const float4*>(z)[t];
    float4 yv = __ldg(reinterpret_cast<const float4*>(y) + t);
    float4 av = __ldg(reinterpret_cast<const float4*>(a) + c);
    float4 out = make_float4(av.x * zv.x + yv.x, av.y * zv.y + yv.y, av.z * zv.z + yv.z, av.w * zv.w + yv.w);
    reinterpret_cast<float4*>(z)[t] = out;
    if (z16Out) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(out.x, out.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(out.z, out.w);
      reinterpret_cast<uint2*>(z16Out)[t] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  if (t >= rows * C) return;
  float v = a[t % C] * z[t] + y[t];
  z[t] = v;
  if (z16Out) z16Out[t] = __float2bfloat16(v);
}
// Fused bf16->f32 + add(zInit) + LayerNorm(recycle/norm) for C == 256, a warp per row, the normed rows f16
__global__ void __launch_bounds__(256, 4)
recycleNormBf16K(const __nv_bfloat16* __restrict__ p16, const float* __restrict__ zInit,
                 half* __restrict__ out, size_t rows,
                 const float* __restrict__ scale, const float* __restrict__ offset) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= rows) return;
  int lane = threadIdx.x & 31;
  const __nv_bfloat16* pr = p16 + row * 256;
  const float* zr = zInit + row * 256;
  float xv[8];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __bfloat162float(__ldg(pr + c)) + __ldg(zr + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 256.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 256.f + 1e-5f);
  half* yr = out + row * 256;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    yr[c] = (half)((xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
  }
}
inline bool parcaeRecycle() { return M.has("f/recycle/decay"); }
// ---------------------------------------------------------------- the pair in bf16 through the blocks (EF2_P16)
// Where every block takes the fused 256-channel path on Ampere or later (and the card has room), a run of blocks
// works on a bf16 copy of the pair - the triangle's input and output kernels and the transition read and write
// half the bytes, the transition's second GEMM accumulating into it in bf16 - converted in before the run and out
// after it (the recycle's own arithmetic on z stays f32).
__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 15) == 0 && ((uintptr_t)out & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + i);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      reinterpret_cast<uint2*>(out)[i] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  if (i < n) out[i] = __float2bfloat16(in[i]);
}
__global__ void ef2FromBf16K(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 7) == 0 && ((uintptr_t)out & 15) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      uint2 u = __ldg(reinterpret_cast<const uint2*>(in) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(out)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return;
  }
  if (i < n) out[i] = __bfloat162float(in[i]);
}
__global__ void ef2AddBf16K(float* __restrict__ y, const __nv_bfloat16* __restrict__ x, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)y & 15) == 0 && ((uintptr_t)x & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 yv = reinterpret_cast<const float4*>(y)[i];
      uint2 u = __ldg(reinterpret_cast<const uint2*>(x) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(y)[i] = make_float4(yv.x + f0.x, yv.y + f0.y, yv.z + f1.x, yv.w + f1.y);
    }
    return;
  }
  if (i < n) y[i] += __bfloat162float(x[i]);
}
// Whether the room takes the f32 pair `times` over (shortPair's own measure of the room, at another multiple)
inline bool pairFitsTimes(size_t pairs, int C, double times) {
  const double was = SHORT_PAIR_TIMES;
  SHORT_PAIR_TIMES = times;
  const bool short_ = shortPair(pairs, C);
  SHORT_PAIR_TIMES = was;
  return !short_;
}
// The trunk's pair held bf16. On Hopper (its pair-stack kernels: triin90.cuh, pair90.cuh) by the bf16 trunk's own footprint, 6x the f32
// pair (5.5-6.2x measured beside the weights at 3,000-3,500 tokens; 8x sent a warm server's 3,000-token job, and every 3,500-token one, down the f32 paths): measured on a GH200 with the pair f32 and bf16 alike, 45.2 GB at 2,500 tokens and 61.3 at 3,000 (6.7x a 9.2 GB pair, weights
// included - the f32 pair is held either way), where the 18x of the short-of-room paths (ef2.cu) kept 2,500 tokens and up f32 and off
// those kernels: the trunk 9.54 -> 8.24 s at 2,500, 14.43 -> 12.48 s at 3,000, pLDDT 24.75 / 24.74, 25.54 / 25.52 (2026-12-06)
inline bool ef2Pair16(int L, int C) {
  if (!(FAST && C == 256 && L >= fused256MinTokens() && fused256Big() && bf16Mma())) return false;
  static const bool hopper = hopperKernels();
  return hopper ? pairFitsTimes((size_t)L * L, C, 6) : !shortPair((size_t)L * L, C);
}
inline void trunkBlocks(float* pair, const float* mask, int L, int C, const std::string& prefix, int from, int to,
                        bool p16In = false, bool p16Out = true, const char* buf = "ef2.p16") {
  if (from >= to) return;
  if (EF2_Z16) {                 // (the pair already bf16: the blocks in place)
    PAIR16 = true;
    for (int b = from; b < to; ++b) trunkBlock(pair, mask, L, C, prefix, b);
    PAIR16 = false;
    return;
  }
  if (!ef2Pair16(L, C)) { for (int b = from; b < to; ++b) trunkBlock(pair, mask, L, C, prefix, b); return; }
  size_t n = (size_t)L * L * C;
  __nv_bfloat16* p16 = scratch<__nv_bfloat16>(buf, n);
  if (!p16In) ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(pair, p16, n);
  PAIR16 = true;
  for (int b = from; b < to; ++b) trunkBlock(reinterpret_cast<float*>(p16), mask, L, C, prefix, b);
  PAIR16 = false;
  if (p16Out) ef2FromBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(p16, pair, n);
}

// The recycle's LayerNorm straight off the bf16 trunk pair (256 channels: a warp a row, 8 channels a lane), f16 out: between passes
// the pair then stays bf16 - z (f32) was only ever that pair widened, for this norm to read
__global__ void __launch_bounds__(256) ef2LnBf16K(const __nv_bfloat16* __restrict__ x, half* __restrict__ y, size_t rows,
                                                  const float* __restrict__ scale, const float* __restrict__ offset) {
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(x + row * 256) + lane);
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  float v[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[2 * i] = __uint_as_float(w[i] << 16); v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += v[i];
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / 256.f);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { const float d = v[i] - mean; q = fmaf(d, d, q); }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  const float inv = rsqrtf(q * (1.f / 256.f) + 1e-5f);
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(scale) + 2 * lane), g1 = __ldg(reinterpret_cast<const float4*>(scale) + 2 * lane + 1);
  const float4 b0 = __ldg(reinterpret_cast<const float4*>(offset) + 2 * lane), b1 = __ldg(reinterpret_cast<const float4*>(offset) + 2 * lane + 1);
  const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}, b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  uint32_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2 hh = __floats2half2_rn(fmaf((v[2 * i] - mean) * inv, g[2 * i], b[2 * i]), fmaf((v[2 * i + 1] - mean) * inv, g[2 * i + 1], b[2 * i + 1]));
    h[i] = *reinterpret_cast<const uint32_t*>(&hh);
  }
  reinterpret_cast<uint4*>(y + row * 256)[lane] = make_uint4(h[0], h[1], h[2], h[3]);
}
// p16 = bf16(z + zInit): a pass's z_init added on the way into the bf16 trunk pair (it was an f32 add in place, then the conversion)
__global__ void ef2AddToBf16K(const float* __restrict__ z, const float* __restrict__ zi, __nv_bfloat16* __restrict__ out, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 a = __ldg(reinterpret_cast<const float4*>(z) + i), b = __ldg(reinterpret_cast<const float4*>(zi) + i);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x + b.x, a.y + b.y), b1 = __floats2bfloat162_rn(a.z + b.z, a.w + b.w);
  reinterpret_cast<uint2*>(out)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
// the language model's per-pass dropout: biohub's own ESMFold2Processor.fold (esm 3.4.1 and 3.5.0) sets lm_dropout 0.3
// on every released model (processor.py _lm_dropout_context: lm_encoder.lm_dropout, a fresh mask each pass) over the
// checkpoints' 0.25 (meta/lmDropout), which only a bare model.forward reads. This port folds as fold() does (2026-12-03)
constexpr float EF2_FOLD_LM_DROPOUT = 0.3f;
// a pass's own z_init where the full ESMFold2's MSA encoder draws a fresh subsample every pass (ef2.cu sets it when
// the alignment is deeper than msaMaxDepth): (re)builds z_init into its argument and encodes that pass's rows over it
static std::function<void(float*, int)> EF2_PASS_MSA;
// deterministic: no random draw (grad/test_ef2trunk.cu's comparison against af3-any-model; a fold never sets it)
inline void foldingTrunk(int T, int C, const float* zInitP, float* z, int loops, bool check,
                         const float* lmZ = nullptr, uint64_t seed = 0, const float* lmHost = nullptr,
                         bool deterministic = false) {
  size_t P = (size_t)T * T;
  float* mask = scratch<float>("trunk.mask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);      // every token is real (the token mask is all ones)
  tri90::ONES_MASK = mask;                                 // (the Hopper input kernel then reads no mask: times 1 is exact)
  if (parcaeRecycle()) {
    // the released models (ESMFold2, ESMFold2-Fast): z starts as noise; each pass refines a dropped-out copy of
    // the language model's pair through its own pair-only blocks, injects z_init plus that, LayerNorm'd and
    // projected, into a per-channel decay of z, and runs the trunk; after the last pass the readout and the
    // coda (biohub's modeling_esmfold2.py _run_one_loop and forward)
    if (!zInitP || (!lmZ && !lmHost)) { fprintf(stderr, "the parcae recycle needs z_init and the language model's pair whole\n"); lfExit(1); }
    // deterministic: no dropout and a zero initial state - af3-any-model's reading (its recycle starts from zeros),
    // and with its LM_PAIR_DROPOUT set to 0 a fold the two can compare tensor for tensor
    const float p = deterministic ? 0.f : EF2_FOLD_LM_DROPOUT;
    const int blocksN = (int)M.meta("meta/blocks"), lmBlocks = (int)M.meta("meta/lmEncoderBlocks"),
              codaBlocks = (int)M.meta("meta/codaBlocks");
    if (deterministic) CK(cudaMemsetAsync(z, 0, P * C * 4, STREAM));
    else truncNormalK<<<blocks(P * C), 256, 0, STREAM>>>(z, P * C, sqrtf(2.f / (5.f * C)), seed ^ 0x5eedull);
    const bool p16 = ef2Pair16(T, C);
    const bool p16Lm = p16 && lmBlocks > 0 && !lmHost && C == 256;
    // z between passes as the bf16 pair alone: from the second pass on, z (f32) was always just widened from the blocks'
    // bf16 pair, so the decay reading that pair (decayUpdate16K) computes the same bits - and the widening after each
    // pass's blocks and the decay's f32 traffic go. The language-model encoder then takes a bf16 buffer of its own
    // ("ef2.p16lm"), since z now lives in "ef2.p16" across its pass. The first pass's decay reads the f32 noise as before;
    // the last pass widens for the readout. Byte-identical.
    const bool zLoop = p16Lm && blocksN > 0 && roomFor(P * C * 2, {"ef2.p16lm"});
    const char* lmBuf = zLoop ? "ef2.p16lm" : "ef2.p16";
    __nv_bfloat16* p16Buf = p16 ? scratch<__nv_bfloat16>("ef2.p16", P * C) : nullptr;
    __nv_bfloat16* lmBuf16 = zLoop ? scratch<__nv_bfloat16>(lmBuf, P * C) : p16Buf;
    float* inject = p16Lm ? nullptr : scratch<float>("trunk.inject", P * C);
    size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
    float* xn = scratch<float>("trunk.xn", chunk * C); float* y = scratch<float>("trunk.y", chunk * C);
    for (int loop = 0; loop < loops; ++loop) {
      if (loop > 0 && EF2_PASS_MSA) EF2_PASS_MSA(const_cast<float*>(zInitP), loop);   // (pass 0's: before the trunk)
      if (p16Lm) {
        size_t n = P * C;
        if (p > 0.f) dropoutK<__nv_bfloat16><<<blocks(n), 256, 0, STREAM>>>(lmZ, lmBuf16, n, p, seed, 1000 + loop);
        else ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(lmZ, lmBuf16, n);
        trunkBlocks(nullptr, mask, T, C, "lmEncoder/blocks", 0, lmBlocks, true, false, lmBuf);
      } else {
        if (lmHost) {                                 // (parked in host memory: copied in, then dropped out in place)
          CK(cudaMemcpyAsync(inject, lmHost, P * C * 4, cudaMemcpyHostToDevice, STREAM));
          if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(inject, inject, P * C, p, seed, 1000 + loop);
        } else if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(lmZ, inject, P * C, p, seed, 1000 + loop);
        else CK(cudaMemcpyAsync(inject, lmZ, P * C * 4, cudaMemcpyDeviceToDevice, STREAM));
        trunkBlocks(inject, mask, T, C, "lmEncoder/blocks", 0, lmBlocks);
        if (check) {                       // (the released model's seams: ef2/oracle_full.py, biohub's model.py)
          const std::string k = "o/loop" + std::to_string(loop);
          checkOracle(("pass " + std::to_string(loop) + " lm encoder").c_str(), inject, P * C, k + "/lmenc");
          checkOracle(("pass " + std::to_string(loop) + " msa encoder").c_str(), zInitP, P * C, k + "/msa");
        }
        addK<<<blocks(P * C), 256, 0, STREAM>>>(inject, zInitP, P * C);
        if (check) checkOracle(("pass " + std::to_string(loop) + " inject").c_str(), inject, P * C, "o/loop" + std::to_string(loop) + "/inject");
      }
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        // (--fast, the language model's pair bf16: the normed rows f16 into the projection on the f16 tensor cores, where
        // they were f32 rows on TF32 - an approximation at the trunk's own activation precision)
        if (p16Lm) {
          half* xnh = reinterpret_cast<half*>(xn);
          recycleNormBf16K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
              lmBuf16 + r0 * C, zInitP + r0 * C, xnh, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
          gemmHPre(xnh, Fh("recycle/projection"), y, r, C, C);
        } else {
          layerNorm(inject + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
          gemm(xn, F("recycle/projection"), y, r, C, C);
        }
        size_t rc = r * C;
        if (zLoop && loop > 0)
          decayUpdate16K<<<blocks(rc), 256, 0, STREAM>>>(p16Buf + r0 * C, y, F("recycle/decay"), r, C);
        else
          decayUpdateK<<<blocks((C & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(
              z + r0 * C, y, F("recycle/decay"), r, C, (p16 && blocksN > 0) ? p16Buf + r0 * C : nullptr);
      }
      if (check) checkOracle(("pass " + std::to_string(loop) + " trunk in").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/in");
      trunkBlocks(z, mask, T, C, "blocks", 0, blocksN, p16 && blocksN > 0, !zLoop || loop == loops - 1);
      if (check) checkOracle(("pass " + std::to_string(loop) + " trunk out").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/out");
    }
    const bool p16Coda = p16 && codaBlocks > 0;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {          // the readout, a chunk of rows at a time, in place
      size_t r = std::min(chunk, P - r0);
      gemm(z + r0 * C, F("readout"), y, r, C, C);
      if (p16Coda) {
        size_t rc = r * C;
        ef2ToBf16K<<<blocks((rc & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(y, p16Buf + r0 * C, rc);
      } else {
        CK(cudaMemcpyAsync(z + r0 * C, y, r * C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    trunkBlocks(z, mask, T, C, "coda/blocks", 0, codaBlocks, p16Coda, true);
    return;
  }
  CK(cudaMemsetAsync(z, 0, P * C * (EF2_Z16 ? 2 : 4), STREAM));
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));   // the recycle row by row, 64 MB at a time
  float* xn = scratch<float>("trunk.xn", chunk * C);
  float* zc = EF2_Z16 ? scratch<float>("trunk.zc", chunk * C) : nullptr;      // (a bf16 z's rows, widened)
  __nv_bfloat16* z16 = reinterpret_cast<__nv_bfloat16*>(z);
  int blocksN = (int)M.meta("meta/blocks");
  // (the bf16 trunk pair kept between passes where every pass adds z_init into it - addInto16 below: the recycle norm reads it bf16)
  const bool keep16 = zInitP && !check && !EF2_Z16 && FAST && C == 256 && ef2Pair16(T, C) && (P * C) % 4 == 0;
  for (int loop = 0; loop < loops; ++loop) {
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (keep16 && loop > 0) {
        half* xnh = reinterpret_cast<half*>(xn);
        ef2LnBf16K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(scratch<__nv_bfloat16>("ef2.p16", P * C) + r0 * C, xnh, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemmHPre(xnh, Fh("recycle/projection"), z + r0 * C, r, C, C);
        continue;
      }
      if (EF2_Z16) {
        ef2FromBf16K<<<blocks(r * C), 256, 0, STREAM>>>(z16 + r0 * C, zc, r * C);
        layerNorm(zc, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), zc, r, C, C);
        ef2ToBf16K<<<blocks(r * C), 256, 0, STREAM>>>(zc, z16 + r0 * C, r * C);
        continue;
      }
      if (FAST && !check) {
        half* xnh = reinterpret_cast<half*>(xn);
        layerNorm<half>(z + r0 * C, xnh, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemmHPre(xnh, Fh("recycle/projection"), z + r0 * C, r, C, C);
      } else {
        layerNorm(z + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), z + r0 * C, r, C, C);
      }
    }
    if (zInitP && EF2_Z16) { fprintf(stderr, "a bf16 trunk pair takes the streamed z_init\n"); lfExit(1); }
    // (the bf16 trunk pair: z_init added by the conversion itself - one pass over the pair where the add and the conversion were two)
    const bool addInto16 = zInitP && !check && !EF2_Z16 && ef2Pair16(T, C) && (P * C) % 4 == 0;
    if (addInto16) {
      __nv_bfloat16* p16 = scratch<__nv_bfloat16>("ef2.p16", P * C);
      ef2AddToBf16K<<<blocks(P * C / 4), 256, 0, STREAM>>>(z, zInitP, p16, P * C / 4);
      trunkBlocks(z, mask, T, C, "blocks", 0, blocksN, true, !keep16 || loop == loops - 1);   // (widened for the last pass's readers alone)
      continue;
    }
    if (zInitP) addK<<<blocks(P * C), 256, 0, STREAM>>>(z, zInitP, P * C);
    else zInitAddStreamed(z, T, C);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " in").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/in");
    // (a CUDA graph of the 24 blocks, replayed for passes after the first, measured no faster: 453
    // against 455 ms of trunk at 261 tokens; the GPU is busy, the launches are not the cost)
    if (check) for (int b = 0; b < blocksN; ++b) trunkBlock(z, mask, T, C, "blocks", b);   // (an oracle reads f32)
    else trunkBlocks(z, mask, T, C, "blocks", 0, blocksN);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " out").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/out");
  }
}

// the distogram's bias on (z + z^T) W: the export's, or af3-any-model's half_logits bias (f/distogram/halfBias), which
// AF3 adds to each side of half + half^T - so twice - doubled once here (a derived weight, forgotten with the others)
inline const float* distogramBias() {
  if (!M.has("f/distogram/halfBias") || M.meta("f/distogram/halfBias") == 0) return F("distogram/bias");
  static float* doubled = nullptr;
  static const bool hook = (FORGET_HOOKS.push_back([] { if (doubled) CK(cudaFree(doubled)); doubled = nullptr; }), true);
  (void)hook;
  if (!doubled) {
    const int n = (int)dimOf("f/distogram/bias", 0);
    CK(cudaMalloc(&doubled, n * sizeof(float)));
    CK(cudaMemcpyAsync(doubled, F("distogram/bias"), n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    const float two = 2.f;
    CB(cublasSscal(H, n, &two, doubled, 1));
  }
  return doubled;
}
inline void distogram(const float* z, int T, int C, float* logits) {
  size_t P = (size_t)T * T; int Bn = (int)dimOf("f/distogram/weights", 1);
  float* zs = scratch<float>("dg.sym", P * C);
  symmetriseK<<<blocks(P * C), 256, 0, STREAM>>>(z, zs, T, C);
  gemm(zs, F("distogram/weights"), logits, P, C, Bn);
  addBias(logits, distogramBias(), P, Bn);
}
