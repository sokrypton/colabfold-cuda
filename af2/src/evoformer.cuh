// The input embedder and the Evoformer block - af3-any-model's AF2 multimer graph
// (alphafold3/af2/model/modules.py: EmbeddingsAndEvoformer, EvoformerIteration), float32.
#pragma once
#include "../../af3/src/kshard.h"
#include "../../af3/src/tout90_af2.h"
// Split-host-driver macros for AF2 (evoformer_driver_tu.cu owns the heavy evoformer.cuh & templates.cuh bodies).
#if defined(LF_KSHARD) && (LF_KSHARD == 0 || (defined(LF_AF2_EVO_HOST) && LF_AF2_EVO_HOST))
#define LF_ONCE_AF2E
#else
#define LF_ONCE_AF2E inline
#endif
#ifndef LF_BODY_AF2E
#if defined(LF_KSHARD) && (LF_KSHARD == 0 || LF_KSHARD_EXPLICIT) && !(defined(LF_AF2_EVO_HOST) && LF_AF2_EVO_HOST)
#define LF_BODY_AF2E 0
#else
#define LF_BODY_AF2E 1
#endif
#endif
// Hopper pair-stack fusion switches (af2.cu sets these to 1 when linking tout90_tu.cu/gout90_tu.cu;
// standalone includers default them to 0 so expressions outside #if compile cleanly).
#ifndef LF_AF2_PAIR_FUSE
#define LF_AF2_PAIR_FUSE 0
#endif
#ifndef LF_AF2_TOUT_TIN
#define LF_AF2_TOUT_TIN 0
#endif
#ifndef LF_AF2_TOUT_TIN8
#define LF_AF2_TOUT_TIN8 0
#endif
#include "fast.cuh"
#include "flash2.cuh"
#include "globalattn.cuh"
#include "outln.cuh"
#include "smallmsa.cuh"
#include "fp8msa.cuh"
#include "fp8pair.cuh"
#include "dropout.cuh"
#include "msatr90.cuh"     // (Hopper: the MSA transition fused, from the emitted LayerNorm)
#include "msatr90_fp8.cuh" // (Hopper: FP8 MSA transition fused, from the emitted e4m3 LayerNorm)
#include "colattn90.h"     // (Hopper: zero-bias resident-KV MSA column attention, LF_AF2_COLATTN90)
#include "qkvg90.h"       // (Hopper: plain weight-resident MSA QKV+G projection, LF_AF2_QKVG90)
#include "extra_msa90.h"   // (Ampere+ --approx: BF16 Extra MSA Stack + SMEM-resident transition + extraFlashD8K, LF_AF2_EXTRA16)
#include "opm90_af2.h"     // (Hopper: fused ExtraMSA opmIn64 + 3-WG --approx OPM, LF_AF2_OPM90)
#include "msatr90_3wg.h"   // (Hopper --approx: 3-WG F16/FP8 Main MSA Transition, LF_AF2_MSATR3WG)
#include "msa_attn90.h"    // (Hopper --approx: E4M3 Main MSA Row/Col Attention + outLn90E8, LF_AF2_MSA90)
#if defined(LF_AF2_SP) && LF_AF2_SP != 0
#include "af2_sp_sel.h"
#else
#define LF_AF2_SP_ON 0
#endif
#include "msa_colpack90.h" // (Hopper --approx: Pre-packed contiguous ColAttn E8/F16 + compact uint8 G8, LF_AF2_COLPACK90)
#include "colpack16_90.h"  // (Hopper exact 16-bit: Weight-resident QKVG + FP32-accum packed ColAttn, LF_AF2_COLPACK16)
#include "coltr90_e8_host.cuh"  // (Hopper --approx=2: 0-ULP fused E4M3 ColAttn OutProj + MSA Transition, LF_AF2_COLTR90_E8HACC)
#include "rowfp8_90.h"     // (Hopper --fp8 non-approx: FP32-accum E4M3 Main MSA Row Attention + outLn90E8F32, LF_AF2_ROW_FP8)
#include "colfp8_90.h"     // (Hopper --fp8 non-approx: FP32-accum E4M3 packed contiguous Main MSA Column Attention, LF_AF2_COL_FP8)
#include "af2_msa_ada.h"   // (Ada sm_89: FP8 Main MSA16 Row/Col Attention + Fused ColOut & Transition, LF_AF2_MSA_ADA)
#include "af2_pair_ada.h"  // (Ada sm_89: C=128 Pairformer FP8 engine, LF_AF2_PAIR_ADA)
#include "af2_flash80.h"   // (Ampere sm_80: 3-CTA/SM XOR-swizzled D=32 BK=64 Flash Attention, LF_AF2_FLASH80 / LF_AF2_SM8X)
#include "af2_msa_sm8x.h"  // (Ampere/Ada sm_80/sm_89: BF16 outLnColTK zero-cost transpose + opt-in FP8 MSA, LF_AF2_MSA_SM8X)
#include "af2_attn89.h"    // (Ada sm_89 --approx opt-in: 724 TFLOP/s FP8 mma8h Attention Suite, LF_AF2_ATTN89=0 default)
#include "af2_msa8_12.h"   // (Blackwell sm_120/121 --fp8 --approx opt-in: 8-bit main MSA row and column attention, LF_AF2_MSA8_12_SM12=0 default)
#if defined(LF_AF2_SP80) && LF_AF2_SP80
#include "af2_sp80.h"      // (Ampere sm_80 --approx=2 --spatt: Block-Sparse Evoformer TriAttn + MSA RowAttn, LF_AF2_SP80=0)
#endif
#if LF_AF2_MSA16_SP_ON
#include "af2_msa16_sp.h"  // (Hopper sm_90a --no-fp8 --approx=2 --spatt: 16-bit Main MSA RowAttn SeerAttention, LF_AF2_MSA16_SP=0)
#endif
#if LF_AF2_MSA8_SP_ON
#include "af2_msa8_sp.h"   // (Hopper sm_90a --fp8 --approx=2 --spatt: Packed-KV Main MSA RowAttn SeerAttention, LF_AF2_MSA8_SP=0)
#endif

struct Trunk {
  int L, N, E;                  // residues, MSA rows, extra MSA rows
  int T = 0;                    // template rows appended to the MSA (their single features), after N
  float* msa;                   // [N, L, 256]
  float* extra;                 // [E, L, 64]
  float* extra16 = nullptr;     // BF16 extra MSA while extra blocks run (extra90::EXTRA16), else null
  bool extra16Direct = false;   // extraEmbedBf16K wrote BF16 straight into extra (reused by rest() & graph capture)
  bool extraHalfAlloc = false;  // t.extra allocated at BF16 size (only valid when every pass is extraZeros or extra16Direct)
  float* pair;                  // [L, L, 128]
  const float* msaMask;         // [N, L]
  const float* extraMask;       // [E, L]
  float* pairMask;              // [L, L]
  bool opmFirst;
  // all ones (no padding, no absent row): the flash kernel then skips the mask altogether
  bool msaOnes = false, extraOnes = false, extraZeros = false, pairOnes = false;
  float* msa16 = nullptr;       // the main stack's MSA in bf16 while its blocks run (MSA16), else null
  size_t msaLive = 0;           // the last main block's: how many of the MSA's leading [N, L] rows anything reads after it (0: all)
};
// MSA16: the main stack's MSA held in bf16 through its blocks (AlphaFold 2's own precision, global_config.bfloat16):
// its LayerNorms read half the bytes and its three residual adds - the row and column attention's output projections
// and the transition's second layer, bf16 GEMMs accumulating in place - read and write half; converted in before the
// blocks and out after them (af2.cu). Set where every block's MSA path has a 16-bit form: --fast, not --oracle,
// unmasked or outLn256/MSA16_HALF available (including template rows), 8 heads of 32
// (a single sequence's column attention as its gated values alone, above this many residues)
#ifndef AF2_COL_VG_L
#define AF2_COL_VG_L 0
#endif
inline LF_TLS bool MSA16 = false;
// ...and in f16 where there is no bf16 tensor core (a T4: sm_75). AF2's MSA stays below ~1,000 in magnitude (5CAJ with its
// alignment 700, single-sequence 493, barnase-barstar 937, a 1,000-residue deep fold 518 - f16's range is 65,504), and
// f16 holds three more mantissa bits than bf16. The bf16-only fusions (sm_12x's split transition; outln.cuh, which
// takes f16 too and was measured slower on a T4) are skipped there
inline LF_TLS bool MSA16_HALF = false;
template <class F> inline void withMsa16(F&& f) { if (MSA16_HALF) f(half{}); else f(__nv_bfloat16{}); }
// a weight as the MSA16 GEMMs take it: a bf16 copy, or the f16 weight itself
template <class M> inline const void* msaWeight(const half* w, size_t n) {
  if constexpr (std::is_same_v<M, __nv_bfloat16>) return bf16Of(w, n); else return w;
}
template <class M> __global__ void msa16ToF32K(const M* in, float* out, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = toF(in[i]);
}
#else
;
#endif
// a pair pointer `elems` elements on, in the pair's own storage: t.pair is a float* that holds bf16 under PAIR16, so a bare
// `pair + n` lands 2n bf16 elements on - past 2,048 residues (a second chunk of the row attention's bias, 4M pairs a chunk)
// that read past the pair and into whatever lay there, a crash or a silently wrong bias
inline const float* pairAdvance(const float* p, size_t elems) {
  return PAIR16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(p) + elems) : p + elems;
}

// ---------------------------------------------------------------- the embedder

__global__ void targetFeatK(const int* aatype, float* tf, int L)
#if LF_OWN(0)
{      // one-hot 21 (X the 21st)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * 21) return;
  int i = (int)(t / 21), c = (int)(t % 21);
  int a = min(max(aatype[i], 0), 20);
  tf[t] = c == a ? 1.f : 0.f;
}
#else
;
#endif
constexpr size_t AF2_CHUNK = (size_t)64 << 20;     // elements a row-chunked tensor holds, on a card short of room
// ---------------------------------------------------------------- the pair in bf16 (AF2_P16)
// Where every update the stacks run has a bf16-pair form (af2Pair16Ok), the pair is held in bf16 from the embedder
// to the end of the Evoformer: the stacks' pair kernels take it through af3's PAIR16 (set around them in
// evoformerBlock), the embedder and the templates add into it here, and after the stacks it is converted once into
// the recycled pair (f32), which the structure module, the heads and the next pass's embedder read.
inline LF_TLS bool AF2_P16 = false;
template <class PT, class TX>
__global__ void addIntoPairK(float* __restrict__ pair, const TX* __restrict__ x, size_t n, const float* __restrict__ bias128 = nullptr, float biasScale = 1.f)
#if LF_OWN(0)
{
  __shared__ float sb[128];
  if (bias128 && threadIdx.x < 128) sb[threadIdx.x] = bias128[threadIdx.x] * biasScale;
  if (bias128) __syncthreads();
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    float4 p = pairLd4<PT>(pair, i);
    float4 b = bias128 ? *reinterpret_cast<const float4*>(sb + (i & 127)) : make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (std::is_same_v<TX, float>) {
      float4 v = *reinterpret_cast<const float4*>(x + i);
      p.x += v.x + b.x; p.y += v.y + b.y; p.z += v.z + b.z; p.w += v.w + b.w;
    } else {
      uint2 u = *reinterpret_cast<const uint2*>(x + i);
      float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      p.x += a.x + b.x; p.y += a.y + b.y; p.z += c.x + b.z; p.w += c.y + b.w;
    }
    pairSt4<PT>(pair, i, p);
  } else {
    for (size_t k = i; k < n; ++k) pairSt<PT>(pair, k, pairLd<PT>(pair, k) + (toF(x[k]) + (bias128 ? sb[k & 127] : 0.f)));
  }
}
#else
;
#endif
__global__ void pairBf16ToF32K(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n)
#if LF_OWN(0)
{
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) *reinterpret_cast<float4*>(out + i) = pairLd4<__nv_bfloat16>(reinterpret_cast<const float*>(in), i);
  else for (size_t k = i; k < n; ++k) out[k] = __bfloat162float(in[k]);
}
#else
;
#endif
template <class PT, bool FAST_INV = false, class TX = float>
__global__ void opmAdd128K(float* __restrict__ pair, const TX* __restrict__ x, const float* __restrict__ bias,
                           const float* __restrict__ norm, size_t i0, int Bi, int L, float xs = 1.f, float normVal = 0.f)
#if LF_OWN(0)
{
  __shared__ float sb[128];
  if (threadIdx.x < 128) sb[threadIdx.x] = bias[threadIdx.x];
  __syncthreads();
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)Bi * L * 32) return;
  int f = (int)((t & 31) << 2);
  size_t p = i0 * L + (t >> 5);
  float denom = 1e-3f + (norm ? __ldg(norm + p) : normVal);
  float4 x4;
  if constexpr (std::is_same_v<TX, float>) {
    x4 = *reinterpret_cast<const float4*>(x + (t << 2));
  } else {
    uint2 u = *reinterpret_cast<const uint2*>(x + (t << 2));
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    x4 = make_float4(a.x, a.y, c.x, c.y);
  }
  float4 b4 = *reinterpret_cast<const float4*>(sb + f);
  float4 p4 = pairLd4<PT>(pair, (p << 7) + f);
  if constexpr (FAST_INV) {
    float inv = 1.f / denom;
    p4.x += (b4.x + xs * x4.x) * inv;
    p4.y += (b4.y + xs * x4.y) * inv;
    p4.z += (b4.z + xs * x4.z) * inv;
    p4.w += (b4.w + xs * x4.w) * inv;
  } else {
    p4.x += (b4.x + xs * x4.x) / denom;
    p4.y += (b4.y + xs * x4.y) / denom;
    p4.z += (b4.z + xs * x4.z) / denom;
    p4.w += (b4.w + xs * x4.w) / denom;
  }
  pairSt4<PT>(pair, (p << 7) + f, p4);
}
#else
;
#endif
template <class PT>
__global__ void opmZeroMask128K(float* __restrict__ pair, const float* __restrict__ bias, size_t pairs, float denom = 1e-3f)
#if LF_OWN(0)
{
  __shared__ float sb[128];
  if (threadIdx.x < 128) sb[threadIdx.x] = (bias[threadIdx.x] + 0.f) / denom;
  __syncthreads();
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * 32) return;
  int f = (int)((t & 31) << 2);
  float4 b4 = *reinterpret_cast<const float4*>(sb + f);
  float4 p4 = pairLd4<PT>(pair, t << 2);
  p4.x += b4.x; p4.y += b4.y; p4.z += b4.z; p4.w += b4.w;
  pairSt4<PT>(pair, t << 2, p4);
}
#else
;
#endif
// the pair as f32 for a reader with no bf16 form (the template embedders' query): itself, or a converted copy
inline const float* pairF32(const float* pair, size_t n) {
  if (!AF2_P16) return pair;
  float* f = scratch<float>("p16.view", n);
  pairBf16ToF32K<<<blocks((n + 3) / 4), 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), f, n);
  return f;
}
__global__ void msaEmbedAddK(float* __restrict__ msa, const float* __restrict__ bias, const int* __restrict__ aatype,
                             const float* __restrict__ wP1d, const float* __restrict__ bP1d,
                             const float* __restrict__ prevRowLn, size_t rows, int L, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  int c = (int)(t % C), i = (int)(t / C % L);
  int a = min(max(aatype[i], 0), 20);
  float v = msa[t] + bias[c];
  v += wP1d[a * C + c] + bP1d[c];
  if (t < (size_t)L * C) v += prevRowLn[t];
  msa[t] = v;
}
#else
;
#endif
template <class PT>
__global__ void embedPairK(const float* __restrict__ wLeft, const float* __restrict__ bLeft,
                           const float* __restrict__ wRight, const float* __restrict__ bRight,
                           const float* __restrict__ pos37, const int* __restrict__ aatype,
                           const float* __restrict__ wDg, const float* __restrict__ bDg,
                           const float* __restrict__ prevPair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                           const int* __restrict__ ri, const int* __restrict__ asym, const int* __restrict__ entity, const int* __restrict__ sym,
                           const float* __restrict__ wRel, const float* __restrict__ bRel,
                           float* __restrict__ pair, int L, bool chainRows, const int* __restrict__ cyc,
                           const int* __restrict__ cycChain)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (ij >= (size_t)L * L) return;
  int i = (int)(ij / L), j = (int)(ij % L);
  int ai = min(max(aatype[i], 0), 20), aj = min(max(aatype[j], 0), 20);
  auto pb = [&](int r, int k) { int a = aatype[r] == 7 ? 1 : 3; return pos37[((size_t)r * 37 + a) * 3 + k]; };
  float d2 = 0.f;
  for (int k = 0; k < 3; ++k) { float d = pb(i, k) - pb(j, k); d2 += d * d; }
  int dgBin = -1;
  for (int b = 0; b < 15; ++b) {
    float lo = 3.25f + (20.75f - 3.25f) * b / 14.f;
    float lower = lo * lo;
    float upper = b + 1 < 15 ? (3.25f + (20.75f - 3.25f) * (b + 1) / 14.f) * (3.25f + (20.75f - 3.25f) * (b + 1) / 14.f) : 1e8f;
    if (d2 > lower && d2 < upper) dgBin = b;
  }
  int off = ri[i] - ri[j];
  // a head-to-tail cyclic chain (cyc: the featuriser's cyclic_period, null without one): ColabDesign's add_cyclic_offset,
  // written as colabfold-jax af2.features.cyclic_offset writes it - d - p * round(d / p), round half to even, p of j
  // Monomer batches can give every chain asym=0 and separate them with a numbering gap.
  // Keep that gap in the linear bins. Only intra-chain offsets can close around the period.
  if (cyc && cycChain[i] == cycChain[j] && cyc[j] > 0) {
    const float p = (float)cyc[j];
    off = (int)((float)off - p * rintf(__fdiv_rn((float)off, p)));
  }
  int clipped = min(max(off + 32, 0), 64);
  // relpos, _relative_encoding's 73 features: across chains the multimer's own row (65); a monomer's projection has
  // only the 65 residue-offset rows (the rest zero, af2_weights.h), so there a cross-chain pair takes the end of the
  // window by chain order, as ColabFold's monomer complexes and the +200 break do - the zero row gave every cross-chain
  // pair no position at all: 12 copies of 6MRR pLDDT 70.5 against ColabFold's 80.7 on float32 weights
  int r0 = asym[i] == asym[j] ? clipped : chainRows ? 65 : asym[i] > asym[j] ? 64 : 0;
  bool sameEntity = entity[i] == entity[j];
  int rc = min(max(sym[i] - sym[j] + 2, 0), 4);
  int r2 = 67 + (sameEntity ? rc : 5);
  const float* pr = prevPair + ij * 128;
  float pv[4], s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { pv[k] = pr[lane + 32 * k]; s += pv[k]; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 128.f, v = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { float d = pv[k] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 128.f + 1e-5f);
  auto step = [](float x) {
    if constexpr (std::is_same_v<PT, float>) return x;
    else return toF(fromF<PT>(x));
  };
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int c = lane + 32 * k;
    float left = wLeft[ai * 128 + c] + bLeft[c];
    float right = wRight[aj * 128 + c] + bRight[c];
    float acc = step(left + right);
    float dg = (dgBin >= 0 ? wDg[dgBin * 128 + c] : 0.f) + bDg[c];
    acc = step(acc + dg);
    float ln = (pv[k] - mean) * inv * lnScale[c] + lnOffset[c];
    acc = step(acc + ln);
    float rel = wRel[r0 * 128 + c] + (sameEntity ? wRel[66 * 128 + c] : 0.f) + wRel[r2 * 128 + c] + bRel[c];
    pairSt<PT>(pair, ij * 128 + c, acc + rel);
  }
}
#else
;
#endif
__global__ void extraEmbedK(const int* __restrict__ codes, const float* __restrict__ hasDel,
                            const float* __restrict__ delVal, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ out, size_t rows)
#if LF_OWN(0)
{
  __shared__ float sw[25 * 64], sb[64];
  for (int i = threadIdx.x; i < 25 * 64; i += blockDim.x) sw[i] = w[i];
  if (threadIdx.x < 64) sb[threadIdx.x] = b[threadIdx.x];
  __syncthreads();
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 64) return;
  size_t r = t >> 6; int c = (int)(t & 63);
  int code = codes[r];
  float v = (code >= 0 && code < 23) ? sw[code * 64 + c] : 0.f;
  v += hasDel[r] * sw[23 * 64 + c] + delVal[r] * sw[24 * 64 + c];
  out[t] = v + sb[c];
}
#else
;
#endif
#ifndef LF_AF2_EXTRA_DIRECT_BF16
#define LF_AF2_EXTRA_DIRECT_BF16 1
#endif
__global__ void extraEmbedBf16K(const int* __restrict__ codes, const float* __restrict__ hasDel,
                                const float* __restrict__ delVal, const float* __restrict__ w,
                                const float* __restrict__ b, __nv_bfloat16* __restrict__ out, size_t rows)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sw[25 * 64], sb[64];
  for (int i = threadIdx.x; i < 25 * 64; i += blockDim.x) sw[i] = w[i];
  if (threadIdx.x < 64) sb[threadIdx.x] = b[threadIdx.x];
  __syncthreads();
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 64) return;
  size_t r = t >> 6; int c = (int)(t & 63);
  int code = codes[r];
  float v = (code >= 0 && code < 23) ? sw[code * 64 + c] : 0.f;
  v += hasDel[r] * sw[23 * 64 + c] + delVal[r] * sw[24 * 64 + c];
  out[t] = __float2bfloat16_rn(v + sb[c]);
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
__global__ void pairMaskK(const float* seqMask, float* out, int L)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)L * L) out[t] = seqMask[t / L] * seqMask[t % L];
}
#else
;
#endif

// a fold short of room (af2.cu): the chunked forms may engage, and no CUDA graph is captured, so a choice
// made from the free memory cannot differ between a pass and its capture
inline LF_TLS bool AF2_TIGHT = false;
#ifndef LF_TC5_AF2_TRANS
#define LF_TC5_AF2_TRANS 1
#endif
#if LF_TC5_AF2_TRANS && defined(LF_FLASH90_LINKED)
#include "tc5af2trhost.cuh"
#endif
// prev: prevMsaRow [L, 256], prevPair [L, L, 128] (null: the pair itself, re-embedded in place), prevPos [L, 37, 3]
LF_ONCE_AF2E void embed(Trunk& t, int pass, const float* prevMsaRow, const float* prevPair, const float* prevPos,
                  bool allowExtra16 = false)
#if LF_BODY_AF2E
{
  const std::string E = "evoformer/";
  int L = t.L, N = t.N;
  std::string f = "f" + std::to_string(pass) + "/";
  const int* aatype = Idev("aatype");
  // msa = preprocess_1d(target)[None] + preprocess_msa(msa_feat); row 0 += LN(prev msa first row)
  gemm(W(f + "msa_feat"), P(E + "preprocess_msa/weights", -1), t.msa, (size_t)N * L, 49, 256);
  float* prevRowLn = scratch<float>("emb.prevRow", (size_t)L * 256);
  layerNorm(prevMsaRow, prevRowLn, L, 256, E + "prev_msa_first_row_norm");
  msaEmbedAddK<<<blocks((size_t)N * L * 256), 256, 0, STREAM>>>(
    t.msa, P(E + "preprocess_msa/bias", -1), aatype, P(E + "preprocess_1d/weights", -1), P(E + "preprocess_1d/bias", -1),
    prevRowLn, (size_t)N * L, L, 256);
  // pair = left[i] + right[j] + prev_pos_linear(dgram) + LN(prev pair) + relpos
  size_t pairs = (size_t)L * L;
  if (!prevPair && AF2_P16) { fprintf(stderr, "the in-place re-embedding has no bf16-pair form\n"); lfExit(1); }
  const bool cyclic = M.has("cyclic_period");
  if (cyclic && (!M.has("cyclic_chain") || M.len("cyclic_chain") < (size_t)L || M.len("cyclic_period") < (size_t)L))
    lfFailJob("AlphaFold 2: cyclic_period and cyclic_chain need one entry per residue");
  WITH_PT(AF2_P16, embedPairK<PT><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(
    P(E + "left_single/weights", -1), P(E + "left_single/bias", -1),
    P(E + "right_single/weights", -1), P(E + "right_single/bias", -1),
    prevPos, aatype,
    P(E + "prev_pos_linear/weights", -1), P(E + "prev_pos_linear/bias", -1),
    prevPair ? prevPair : t.pair, P(E + "prev_pair_norm/scale", -1), P(E + "prev_pair_norm/offset", -1),
    Idev("residue_index"), Idev("asym_id"), Idev("entity_id"), Idev("sym_id"),
    P(E + "~_relative_encoding/position_activations/weights", -1), P(E + "~_relative_encoding/position_activations/bias", -1),
    t.pair, L, M.flag("meta/multimer"), cyclic ? Idev("cyclic_period") : nullptr,
    cyclic ? Idev("cyclic_chain") : nullptr));
  // the extra MSA's activations
  size_t erows = (size_t)t.E * L;
  auto ones = [](const float* h, size_t n) { for (size_t i = 0; i < n; ++i) if (h[i] != 1.f) return false; return true; };
  auto zeros = [](const float* h, size_t n) { for (size_t i = 0; i < n; ++i) if (h[i] != 0.f) return false; return true; };
  auto tmplOnes = [&]() {
    if (t.T == 0) return true;
    if (M.flag("meta/multimer") || !M.has("t/mask")) return false;
    const float* tm = M.f("t/mask");
    for (size_t r = 0; r < (size_t)t.T * L; ++r) {
      const float* m = tm + r * 37;
      if (m[0] * m[1] * m[2] * m[4] != 1.f) return false;
    }
    return true;
  };
  t.msaOnes = ones(M.f(f + "msa_mask"), (size_t)N * L) && tmplOnes();     // (a template row's mask is the template's)
  t.extraOnes = ones(M.f(f + "extra_msa_mask"), erows);
  t.extraZeros = zeros(M.f(f + "extra_msa_mask"), erows);
  t.extra16Direct = LF_AF2_EXTRA_DIRECT_BF16 && allowExtra16 && !t.extraZeros && t.extraOnes;
  if (!t.extraZeros) {
    if (t.extra16Direct) {
      extraEmbedBf16K<<<blocks(erows * 64), 256, 0, STREAM>>>(
        Idev(f + "extra_msa"), W(f + "extra_has_deletion"), W(f + "extra_deletion_value"),
        P(E + "extra_msa_activations/weights", -1), P(E + "extra_msa_activations/bias", -1),
        reinterpret_cast<__nv_bfloat16*>(t.extra), erows);
    } else {
      if (t.extraHalfAlloc) { fprintf(stderr, "af2: FP32 extra embed into BF16-sized t.extra\n"); lfExit(1); }
      extraEmbedK<<<blocks(erows * 64), 256, 0, STREAM>>>(
        Idev(f + "extra_msa"), W(f + "extra_has_deletion"), W(f + "extra_deletion_value"),
        P(E + "extra_msa_activations/weights", -1), P(E + "extra_msa_activations/bias", -1), t.extra, erows);
    }
  }
  // the masks into fixed buffers: the stacks after this are replayed as one CUDA graph from pass 1 on,
  // and a graph's pointers do not change between passes
  float* mm = scratch<float>("mask.msa", (size_t)(N + t.T) * L); float* em = scratch<float>("mask.extra", erows);
  CK(cudaMemcpyAsync(mm, W(f + "msa_mask"), (size_t)N * L * 4, cudaMemcpyDeviceToDevice, STREAM));
  if (!t.extraZeros) CK(cudaMemcpyAsync(em, W(f + "extra_msa_mask"), erows * 4, cudaMemcpyDeviceToDevice, STREAM));
  t.msaMask = mm; t.extraMask = em;
  if (pass == 0) {
    t.pairOnes = ones(M.f("seq_mask"), L);
    pairMaskK<<<blocks(pairs), 256, 0, STREAM>>>(W("seq_mask"), t.pairMask, L);
  }
}
#else
;
#endif


// ---------------------------------------------------------------- the block's modules
__global__ void packBatched4K(const float* __restrict__ qw, const float* __restrict__ kw,
                              const float* __restrict__ vw, const float* __restrict__ gw,
                              float* __restrict__ out, int nblk, size_t slice)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)nblk * slice) return;
  int b = (int)(t / slice); size_t s = t % slice;
  float* o = out + (size_t)b * 4 * slice;
  o[s] = qw[t]; o[slice + s] = kw[t]; o[2 * slice + s] = vw[t]; o[3 * slice + s] = gw[t];
}
#else
;
#endif
// gated self-attention with its own q/k/v/gate/output weights, over [Bt, n, C] rows
LF_ONCE_AF2E void gatedAttention(const float* xn, int Bt, int n, int C, const std::string& A, int blk, int H, int D,
                           const float* keyMask, const float* pairBias, float* out,
                           float* addInto = nullptr, int swapA = 0, int swapB = 0)
#if LF_BODY_AF2E
{
  size_t rows = (size_t)Bt * n; int Wd = H * D;
  size_t wSlice = (size_t)C * Wd, oSlice = rows * (size_t)Wd;
  static LF_TLS std::map<const float*, const float*> qkvgWCache;
  int b0 = blk < 0 ? -1 : 0;
  const float* qw0 = P(A + "/query_w", b0);
  auto it = qkvgWCache.find(qw0);
  if (it == qkvgWCache.end()) {
    int nblk = blk < 0 ? 1 : (int)dimW(A + "/query_w", 0);
    float* w4 = wpool<float>((size_t)nblk * 4 * wSlice);
    packBatched4K<<<blocks((size_t)nblk * wSlice), 256, 0, STREAM>>>(
      qw0, P(A + "/key_w", b0), P(A + "/value_w", b0), P(A + "/gating_w", b0), w4, nblk, wSlice);
    it = qkvgWCache.emplace(qw0, w4).first;
  }
  const float* w4 = it->second + (blk < 0 ? 0 : (size_t)blk * 4 * wSlice);
  float* q = scratch<float>("att.qkvg", 4 * oSlice);
  float *k = q + oSlice, *v = q + 2 * oSlice, *g = q + 3 * oSlice;
  float* o = scratch<float>("att.o", oSlice);
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemmStridedBatched(::H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)rows, C, &one,
                               w4, Wd, (long long)wSlice, xn, C, 0, &zero, q, Wd, (long long)oSlice, 4));
  attention(D, q, k, v, g, keyMask, pairBias, o, Bt, n, H, P(A + "/gating_b", blk));
  gemm(o, P(A + "/output_w", blk), out, rows, Wd, C);
  if (addInto) {
    addBiasSwapInto(addInto, out, P(A + "/output_b", blk), swapA ? swapB : 1, swapA ? swapA : (int)rows, C, swapA != 0);
  } else {
    addBiasK<<<blocks((C & 3) == 0 ? rows * (size_t)(C >> 2) : rows * C), 256, 0, STREAM>>>(out, P(A + "/output_b", blk), rows, C);
  }
}
#else
;
#endif

// [pairs, H] f32 pair-bias projection (+ 1e9 (mask - 1) when a mask is given) -> [H, L, stride] f16 in
// the flash kernel's log2 units
__global__ void biasFromProjK(const float* proj, const float* pairMask, half* out, int L, int H, int stride, bool transposed)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L * H) return;
  int h = (int)(t % H); size_t ij = t / H; int i = (int)(ij / L), j = (int)(ij % L);
  float v = proj[t] + (pairMask ? 1e9f * (pairMask[ij] - 1.f) : 0.f);
  // transposed: the ending node's bias, b[h][q][k] = proj[k][q] (it attends along the first axis)
  if (transposed) { int x = i; i = j; j = x; }
  out[((size_t)h * L + i) * stride + j] = __float2half(fmaxf(v * LOG2E, -6e4f));
  if (j == L - 1) for (int pad = L; pad < stride; ++pad) out[((size_t)h * L + i) * stride + pad] = __float2half(0.f);
}
#else
;
#endif
inline const half* zeroBias(int H, int n, int stride) {        // a bias-free attention's bias, once
  static LF_TLS half* z = nullptr; static LF_TLS size_t have = 0;
  size_t need = (size_t)H * n * stride;
  if (need > have) {
    if (z) CK(lfFree(z));
    z = dallocT<half>(need); CK(cudaMemset(z, 0, need * 2)); have = need;
  }
  return z;
}
// A Hopper card's row attention with the pair bias: af3's 4 x 4 kernel for more than four gated heads (flash90.cuh, runGated16: half
// accumulators for P V, its overflow flag read at the fold's end), which takes V at 2^-5. The scale is in the projection: V's columns of the
// q/k/v/gate weight (AF2's V has no bias), a power of two. Below its range fl90::run, flashGrid2R's own sums.
__global__ void scaleVColumnsK(const half* __restrict__ w, half* __restrict__ out, int C, int Wp, float s)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 4 * Wp) return;
  const int q = (int)(t % (4 * Wp)) / Wp;
  out[t] = q == 2 ? __float2half(__half2float(w[t]) * s) : w[t];
}
#else
;
#endif
inline const half* scaledV(const half* w, int C, int Wp, float s) {
  if (s == 1.f) return w;
  static LF_TLS std::map<std::pair<const half*, float>, half*> made;      // (the scale goes by length: one process folds several)
  const auto key = std::make_pair(w, s);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d = wpool<half>((size_t)C * 4 * Wp);
  scaleVColumnsK<<<blocks((size_t)C * 4 * Wp), 256, 0, STREAM>>>(w, d, C, Wp, s);
  return made[key] = d;
}

#if LF_AF2_QKVG90
// Preparation stays with the main TU's weight pool and lifetime hooks. FP16 W
// arrives AFTER scaledV's half rounding, in [K,N] order; FP8 arrives directly
// from f8m::weight in [N,K] order. Never re-quantize that cached byte matrix.
LF_ONCE_AF2E bool msaQkvg90(const void* x, const void* w, const float* bias, half* y,
                      size_t rows, int C, int out, bool fp8, float alpha)
#if LF_BODY_AF2E
{
  if (!hopperKernels() || !qkvg90::available(rows, C, out, fp8, STREAM)) return false;
  struct Prepared { const void* wk; const half* bias; };
  static LF_TLS std::map<std::tuple<bool, const void*, const float*, cudaStream_t>, Prepared> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  const auto key = std::make_tuple(fp8, w, bias, STREAM);
  auto it = cache.find(key);
  if (it == cache.end()) {
    cudaStreamCaptureStatus cs;
    CK(cudaStreamIsCapturing(STREAM, &cs));
    if (cs != cudaStreamCaptureStatusNone) return false;  // baseline on a capture miss
    Prepared p{w, bias ? reinterpret_cast<const half*>(biasFor(bias, out, true)) : nullptr};
    if (!fp8) {
      half* wk = wpool<half>((size_t)C * out);
      qkvg90::prepareWeight(static_cast<const half*>(w), wk, STREAM);
      CK(cudaGetLastError());
      p.wk = wk;
    }
    it = cache.emplace(key, p).first;
  }
  if (!qkvg90::run(x, it->second.wk, it->second.bias, y, rows, C, out, fp8, alpha, STREAM)) return false;
  CK(cudaGetLastError());
  return true;
}
#else
;
#endif

#endif

// Full QKV+G only: the shape gate also leaves the extra/template/pair uses of
// attentionCore/Across on their baseline. With the switch off these execute
// exactly the original GEMM, including its bias, alpha, beta and destination.
#include "af2qkvg12host.cuh"
inline void msaQkvg16(const half* x, const half* w, half* y, size_t rows, int C, int out, const float* bias) {
#if LF_AF2_QKVG90
  if (msaQkvg90(x, w, bias, y, rows, C, out, false, 1.f)) return;
#endif
#if LF_AF2_QKVG12
  if (af2qkvg12::runHost(x, w, bias, y, rows, C, out, false, 1.f)) return;
#endif
  ltGemm(x, w, y, true, rows, C, out, bias, false, 0.f);
}
#include "af2fp8gemm12host.cuh"
inline void msaQkvg8(const f8m::F8* x, const f8m::W& w, half* y, size_t rows, int C, int out, const float* bias) {
#if LF_AF2_QKVG90
  if (!LF_FP8_EMULATE && f8m::hasFp8() &&
      msaQkvg90(x, w.wt, bias, y, rows, C, out, true, w.inv / f8m::XN_SCALE)) return;
#endif
#if LF_AF2_QKVG12
  if (!LF_FP8_EMULATE && f8m::hasFp8() &&
      af2qkvg12::runHost(x, w.wt, bias, y, rows, C, out, true, w.inv / f8m::XN_SCALE)) return;
#endif
  f8m::gemm(x, w, y, CUDA_R_16F, rows, C, out, bias, false, 0.f, 1.f / f8m::XN_SCALE);
}

inline float msaRowVScale(int L, int H, int D) {
  static const bool hopper = hopperKernels();
  return hopper ? fl90::gated4x4VScale(L, H, D) : 1.f;
}
#ifndef LF_TC5_AF2_ATTN
#define LF_TC5_AF2_ATTN 1
#endif
#if LF_TC5_AF2_ATTN && defined(LF_FLASH90_LINKED)
#include "tc5af2attnhost.cuh"
#endif
#include "af2flash16_12host.cuh"
#if LF_AF2_FLASH80
// This fast path has half PV accumulators. Keep a retry (or a job that must
// not retry) on the float-PV specialization even in AF2 builds with LF_ACC16.
template <bool NB, class OT>
inline void af2Flash80Run(const half* qkvg, const half* bias, int stride, OT* out,
                          int n, int heads, size_t rows, float scale) {
  if (LF_ACC16 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && (fl90::pvOvfSlot() || !capturingNow()) &&
      flash80::tu_flash80(NB, std::is_same_v<OT, __nv_bfloat16>, qkvg, bias, stride, out,
                          n, heads, rows, scale, fl90::pvOvfDev(), STREAM)) {
    fl90::PV_HACC_USED = true;
    return;
  }
  // An overflow retry must use float PV even when LF_ACC16 is enabled.
  flashGrid2RRun<32, 2, 48, 2, 2, NB, false, OT, false, false>(qkvg, bias, stride, out, n, heads, rows, scale, nullptr);
}
#endif

// the MSA16 stack's row (NB false: the pair bias) and column (NB: none) attention, bf16 out, with the pair track's
// speculative softmax (flashGrid2R's SPEC), and the row attention its 64-key tiles where an SM holds two blocks of them
// (flash2RWideKeysFor: unless 48-key tiles pad n meaningfully less). A100, 1,000 residues, 508 rows: the row attention 914 -> 862 ms, the column 524 -> 511 (64 keys
// there 545: no bias tile for the wider tile to amortise)
template <bool NB, class B16>
#if LF_AF2_MSA16_SP_ON
inline void msaFlash(const half* qkvg, const half* bias, int stride, B16* o, int n, int heads, size_t rows, float scale,
                     size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0, size_t outPosStride = 0, float vScale = 1.f,
                     bool spMsa = false) {
#else
inline void msaFlash(const half* qkvg, const half* bias, int stride, B16* o, int n, int heads, size_t rows, float scale,
                     size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0, size_t outPosStride = 0, float vScale = 1.f) {
#endif
  if constexpr (std::is_same_v<B16, half>) {
    if (flashRegStaged()) {   // (a T4: the one-stage register-staged form, its tiles as flash2R1Strided's; MSA16_HALF is true there)
      flashGrid2RRun<32, 2, NB ? 48 : 32, 2, 2, NB, true, B16>(qkvg, bias, stride, o, n, heads, rows, scale, nullptr, rowStride, posStride, outRowStride, outPosStride);
      return;
    }
  }
  if constexpr (!NB && std::is_same_v<B16, __nv_bfloat16>) {
    if (fl90::use(n, rows) && !rowStride && !outRowStride) {
      fl90::GATE_OUT = fl90::GateOut{}; fl90::GATE_OUT.vScale = vScale;
#if LF_AF2_MSA16_SP_ON
      int curDev = -1;
      const bool devOk = spMsa && vScale != 1.f && (cudaGetDevice(&curDev) == cudaSuccess) && curDev >= 0;
      const bool rowsInRange = (rows <= static_cast<size_t>(af2msa16sp::MAX_ROWS));
      auto& mw = seer::metaDev16Wide();
      const bool armSp = devOk && rowsInRange &&
          af2msa16sp::canArmCall(curDev, n, static_cast<int>(rows), heads, mw.bMax != nullptr && mw.spBuf64 != nullptr);
      struct Msa16SpScope {
        bool armed;
        bool prevSpPass;
        bool prevRect;
        int prevMinN;
        ~Msa16SpScope() {
          if (armed) {
            fl90::SPARSE_PASS = prevSpPass;
            auto& m = seer::metaDev16Wide();
            m.rectRows = prevRect;
            m.minNOverride = prevMinN;
          }
        }
      } spScope{armSp, fl90::SPARSE_PASS, mw.rectRows, mw.minNOverride};
      if (armSp) {
        fl90::GATE_OUT.sparseOk = true;
        fl90::GATE_OUT.row0 = 0;
        fl90::SPARSE_PASS = true;
        mw.rectRows = true;
        mw.minNOverride = af2msa16sp::minN();
        mw.lastLaunchUsed = false;
      }
      fl90::run<B16, 32>(qkvg, bias, stride, o, n, heads, rows, scale, nullptr, (size_t)n * heads * 32, (size_t)heads * 32);
      if (armSp) {
        af2msa16sp::recordLaunch(mw.lastLaunchUsed, !lfOutsideCapture(STREAM));
      }
#else
      fl90::run<B16, 32>(qkvg, bias, stride, o, n, heads, rows, scale, nullptr, (size_t)n * heads * 32, (size_t)heads * 32);
#endif
      if (vScale != 1.f && !fl90::GATE_OUT.att) { fprintf(stderr, "af2 msa row attention: scaled V was not read by the kernel it was scaled for\n"); lfExit(1); }
      fl90::GATE_OUT = fl90::GateOut{};
      return;
    }
  }
  if (vScale != 1.f) { fprintf(stderr, "af2 msa row attention: scaled V and no kernel for it\n"); lfExit(1); }
#if LF_TC5_AF2_ATTN && defined(LF_FLASH90_LINKED)
  if constexpr (!NB) {
    if (tc5af2attn::tryRow<B16>(qkvg, bias, stride, o, n, heads, rows, scale,
                                rowStride, posStride, outRowStride, outPosStride, vScale))
      return;
  } else {
    if (tc5af2attn::tryCol<B16>(qkvg, o, n, heads, rows, scale,
                                rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
  // (NEON's: a Hopper card's flash90 for the columns too, in the MSA's strided layout, and for rows of an f16 output)
  static const bool msaFl90 = hopperKernels();
  if constexpr (NB) {
    if (LF_AF2_COLATTN90 && msaFl90 && n >= 64 && n <= 512 && rows >= 8 && heads <= 16) {
      const size_t W = (size_t)heads * 32;
      const size_t irs = rowStride ? rowStride : (size_t)n * 4 * W, ips = posStride ? posStride : 4 * W;
      const size_t ors = outRowStride ? outRowStride : (size_t)n * W, ops = outPosStride ? outPosStride : W;
      const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
      if (colattn90::run(qkvg, o, n, heads, rows, scale, ors, ops, irs, ips, std::is_same_v<B16, __nv_bfloat16>, STREAM, usePdl3))
        return;
    }
  }
  if (msaFl90 && n >= 64 && rows >= 8 && heads <= 16 && stride % 8 == 0) {
    const half* b = NB ? zeroBias(heads, n, stride) : bias;
    const size_t W = (size_t)heads * 32;
    const size_t irs = rowStride ? rowStride : (size_t)n * 4 * W, ips = posStride ? posStride : 4 * W;
    fl90::runStrided<B16>(qkvg, b, stride, o, n, heads, rows, scale, outRowStride ? outRowStride : (size_t)n * W, outPosStride ? outPosStride : W, irs, ips);
    return;
  }
#if LF_AF2_FLASH16_12
  if (af2flash16::runMsa<NB>(qkvg, bias, stride, o, n, heads, rows, scale, rowStride, posStride, outRowStride, outPosStride))
    return;
#endif
#if LF_AF2_FLASH80
  if (flash80::on() && !rowStride && !posStride && !outRowStride && !outPosStride &&
      n >= 64 && rows >= 8 && (NB || (stride % 8) == 0) &&
      (NB || ((!LF_FLASH80_V2 || n >= 768) && flash2RWideKeysFor(n)))) {
    af2Flash80Run<NB>(qkvg, bias, stride, o, n, heads, rows, scale);
    return;
  }
#endif
  if (!NB && flash2RWideKeysFor(n))
    flashGrid2RRun<32, 2, 64, 2, 2, NB, false, B16, true>(qkvg, bias, stride, o, n, heads, rows, scale, nullptr, rowStride, posStride, outRowStride, outPosStride);
  else
    flashGrid2RRun<32, 2, 48, 2, 2, NB, false, B16, true>(qkvg, bias, stride, o, n, heads, rows, scale, nullptr, rowStride, posStride, outRowStride, outPosStride);
}
// --fast: from the normalised input xn (f16): one q/k/v/gate GEMM straight into the flash kernel's
// layout -> flash attention -> the output projection with its bias, added into `residual` (transposed
// back first when `transposedBack`, xn being [n, Bt] of the residual's [Bt, n])
// y[q * A + b] += x[(b - b0) * B + q] for rows b in [b0, b0 + cnt): a chunk of transposedBack's swapAdd
__global__ void swapAddRowsK(float* __restrict__ y, const float* __restrict__ x, int A, int B, int C, size_t b0, size_t cnt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * B * C) return;
  int c = (int)(t % C); size_t r = t / C; size_t db = r % cnt, q = r / cnt, b = b0 + db;
  y[(q * A + b) * C + c] += __ldg(x + (db * B + q) * C + c);
}
#else
;
#endif
LF_ONCE_AF2E void attentionCore(const half* xn, int Bt, int n, int C, const std::string& A, int blk, const float* keyMask,
                          const half* bias, float* residual, bool transposedBack)
#if LF_BODY_AF2E
{
  size_t rows = (size_t)Bt * n;
  AttnW w = attnWeights(A, blk, C, flashNarrow(keyMask));
  int Wp = w.H * w.Dp, stride = (n + 7) / 8 * 8;
  if (!bias) bias = zeroBias(w.H, n, stride);
  // where the q/k/v/gate and the output of every row would not fit with room to spare, a chunk of rows at
  // a time (the flash kernel's row offset indexes only the key mask)
  size_t need = (rows + 128) * 4 * Wp * 2 + rows * Wp * 2 + (transposedBack ? rows * C * 4 : 0);
  size_t R = !AF2_TIGHT || roomFor(need, { "fatt.qkvg", "fatt.o", "fatt.tmp" }) ? Bt
           : std::max<size_t>(1, std::min<size_t>(Bt, AF2_CHUNK / ((size_t)n * 4 * Wp)));
  half* qkvg = scratch<half>("fatt.qkvg", (R * n + 128) * 4 * Wp);
  half* o = scratch<half>("fatt.o", R * n * Wp);
  float* tmp = transposedBack ? scratch<float>("fatt.tmp", R * n * C) : nullptr;
  for (size_t b0 = 0; b0 < (size_t)Bt; b0 += R) {
    size_t bc = std::min(R, (size_t)Bt - b0), rc = bc * n;
    msaQkvg16(xn + b0 * n * C, w.qkvg, qkvg, rc, C, 4 * Wp, w.qkvgBias);
    flashGrid<half>(qkvg, bias, stride, keyMask, o, n, w.H, w.Dp, b0, bc, false, 1.f / sqrtf((float)w.D));
    if (!transposedBack) {
      ltGemm(o, w.out, residual + b0 * n * C, false, rc, Wp, C, P(A + "/output_b", blk), false, 1.f);
    } else if (R == (size_t)Bt) {
      ltGemm(o, w.out, tmp, false, rows, Wp, C, P(A + "/output_b", blk), false, 0.f);
      swapAddK<<<blocks(rows * C), 256, 0, STREAM>>>(residual, tmp, Bt, n, C);
    } else {
      ltGemm(o, w.out, tmp, false, rc, Wp, C, P(A + "/output_b", blk), false, 0.f);
      swapAddRowsK<<<blocks(rc * C), 256, 0, STREAM>>>(residual, tmp, Bt, n, C, b0, bc);
    }
  }
}
#else
;
#endif

// the same, attending ACROSS the leading axis of xn [n][Bt][C] (an MSA's columns, the triangle's ending
// node) where it lies: the strided flash kernel reads rows and positions at strides, and the output
// lands in the residual's own layout, so nothing is transposed
inline void attentionCoreAcross(const half* xn, int Bt, int n, int C, const std::string& A, int blk, const half* bias,
                                float* residual, const float* keyMask = nullptr) {
  size_t rows = (size_t)Bt * n;
  AttnW w = attnWeights(A, blk, C);
  int Wp = w.H * w.Dp, stride = (n + 7) / 8 * 8;
  half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
  msaQkvg16(xn, w.qkvg, qkvg, rows, C, 4 * Wp, w.qkvgBias);
  // no bias (the column attention): the grid kernel takes none and loads no zeros; any other form wants them
  if (!bias && !(!keyMask && w.Dp == 32 && (!flashRegStaged() || flash2R1Takes()))) bias = zeroBias(w.H, n, stride);
  half* o = scratch<half>("fatt.o", rows * Wp);
  flashGridStrided(qkvg, bias, stride, keyMask, o, n, w.H, w.Dp, Bt, 1.f / sqrtf((float)w.D),
                   (size_t)4 * Wp, (size_t)Bt * 4 * Wp, (size_t)Wp, (size_t)Bt * Wp);
  ltGemm(o, w.out, residual, false, rows, Wp, C, P(A + "/output_b", blk), false, 1.f);
}
// the pair bias, --fast: LN(pair) in f16 -> [pairs, H] -> the flash layout
inline const half* pairBiasFast(const half* pn, int L, int C, int H, const float* w, const float* pairMask, bool transposed = false) {
  size_t pairs = (size_t)L * L; int stride = (L + 7) / 8 * 8;
  float* proj = scratch<float>("fbias.proj", pairs * H);
  static LF_TLS std::map<const float*, half*> wh;
  auto it = wh.find(w);
  if (it == wh.end()) {
    half* h = wpool<half>((size_t)C * H);
    toHalfK<<<blocks((size_t)C * H), 256, 0, STREAM>>>(w, h, (size_t)C * H);
    it = wh.emplace(w, h).first;
  }
  ltGemm(pn, it->second, proj, false, pairs, C, H, nullptr, false, 0.f);
  half* bias = scratch<half>("fbias.bias", (size_t)H * L * stride);
  biasFromProjK<<<blocks(pairs * H), 256, 0, STREAM>>>(proj, pairMask, bias, L, H, stride, transposed);
  return bias;
}

// pair bias [H, L, L] = LN(pair) W (+ 1e9 (pairMask - 1) for the MSA rows)
__global__ void pairBiasK(const float* proj, const float* pairMask, float* bias, int L, int H)
#if LF_OWN(2)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L * H) return;
  int h = (int)(t % H); size_t ij = t / H;
  bias[(size_t)h * L * L + ij] = proj[t] + (pairMask ? 1e9f * (pairMask[ij] - 1.f) : 0.f);
}
#else
;
#endif

// the bias from pair rows [r0, r0 + cnt) (biasFromProjK over a chunk)
__global__ void biasFromProjRowsK(const float* proj, half* out, int L, int H, int stride, bool transposed, size_t r0,
                                  size_t cnt, const float* pairMask = nullptr, bool headMajor = false)
#if LF_OWN(0)
{   // proj [cnt][H], or [H][cnt]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * H) return;
  int h = (int)(t % H); size_t ij = r0 + t / H; size_t i = ij / L, j = ij % L;
  float v = proj[headMajor ? (size_t)h * cnt + t / H : t] + (pairMask ? 1e9f * (pairMask[ij] - 1.f) : 0.f);
  if (transposed) { size_t x = i; i = j; j = x; }
  out[((size_t)h * L + i) * stride + j] = __float2half(fmaxf(v * LOG2E, -6e4f));
  if (j == (size_t)L - 1) for (int pad = L; pad < stride; ++pad) out[((size_t)h * L + i) * stride + pad] = __float2half(0.f);
}
#else
;
#endif
// [C][H] f32 -> [C][16] f16, zero columns past H (gridInK's bias projection reads 16)
__global__ void padHeadsK(const float* w, half* out, int C, int H)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= C * 16) return;
  int k = t / 16, c = t % 16;
  out[t] = __float2half(c < H ? w[k * H + c] : 0.f);
}
#else
;
#endif
inline const half* paddedFeat2dWeight(const float* wf, int C, int H) {
  static LF_TLS std::map<const float*, half*> wbCache;
  auto it = wbCache.find(wf);
  if (it == wbCache.end()) {
    half* h = wpool<half>((size_t)C * 16);
    padHeadsK<<<blocks((size_t)C * 16), 256, 0, STREAM>>>(wf, h, C, H);
    it = wbCache.emplace(wf, h).first;
  }
  return it->second;
}
// On Hopper from 513 residues (qt >= 9), pad extra-MSA D=8 heads to 16 to route into WGMMA
// streamRows16_D16_4x4K while keeping fused lnQkvg64<512> and strided projAdd64<true>.
#ifndef LF_AF2_EXTRA_D16
#define LF_AF2_EXTRA_D16 1
#endif
#ifndef LF_AF2_EXTRA_D16_MINL
#define LF_AF2_EXTRA_D16_MINL 513
#endif

#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
#include "af2_msa_ada_host.cuh"
#endif
#if LF_AF2_MSA8_12_SM12
namespace af2msa8_12 {
inline bool on() {
#if !defined(LF_FP8_EMULATE) || !LF_FP8_EMULATE
  const int cc = ccOf();
  if ((cc != 120 && cc != 121) || !lfmath::allowApprox()) return false;
  static LF_TLS int st = -1;
  if (st < 0) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    st = ready() ? 1 : 0;
  }
  return st == 1;
#else
  return false;
#endif
}
}  // namespace af2msa8_12
#endif
LF_ONCE_AF2E void msaRowAttention(Trunk& t, const std::string& S, int blk, float* msa, int rowsN, int C, int H, int D,
                            const float* msaMask, const unsigned char* keep)
#if LF_BODY_AF2E
{
  auto add = [&](auto project) {
    af2drop::residual(msa, rowsN, t.L, C, keep, af2drop::MsaRow, MSA16 && !MSA16_HALF, MSA16 && MSA16_HALF, project);
  };
  int L = t.L; size_t pairs = (size_t)L * L, rows = (size_t)rowsN * L;
  std::string R = S + "msa_row_attention_with_pair_bias";
  if (FAST) {
    // the pair bias straight from the pair: af3's lnHeadsK (LN + the projection to 16 columns, H of
    // them live) in chunks, then laid out with the pair mask - no LN'd copy of the pair, no GEMM
    const half* bias;
    {
      if (H > 16) { fprintf(stderr, "msa row attention: %d heads, the fused pair bias takes 16\n", H); lfExit(1); }
      int stride = (L + 7) / 8 * 8;
      const half* wb = paddedFeat2dWeight(P(R + "/feat_2d_weights", blk), 128, H);
      half* b = scratch<half>("fbias.bias", (size_t)H * L * stride);
      size_t per = std::max<size_t>(1, std::min(pairs, AF2_CHUNK / 16));
      const float *sc = P(R + "/feat_2d_norm/scale", blk), *of = P(R + "/feat_2d_norm/offset", blk);
      for (size_t r0 = 0; r0 < pairs; r0 += per) {
        size_t r = std::min(per, pairs - r0);
        lnHeadsRaw<16>(pairAdvance(t.pair, r0 * 128), sc, of, wb, nullptr, r,
                       b, L, H, stride, false, r0, t.pairOnes ? nullptr : t.pairMask);
      }
      bias = b;
    }
    if (MSA16 && msa == t.msa16) {
      withMsa16([&](auto tag) {
      using B16 = decltype(tag);
      constexpr bool BF = std::is_same_v<B16, __nv_bfloat16>;
      B16* m16 = reinterpret_cast<B16*>(msa);
      AttnW w = attnWeights(R + "/attention", blk, C);
      int Wp = w.H * w.Dp, stride = (L + 7) / 8 * 8;
      // A masked BF16 MSA requires this epilogue (see MSA16 in foldInput):
      // flashGrid returns half, even with a BF16 residual.
      const bool emitLn = BF && C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM);
      auto project = [&](const void* head) {
        add([&](float* dst) {
          ltGemm(head, msaWeight<B16>(w.out, (size_t)Wp * C), dst, !BF, rows, Wp, C,
                 P(R + "/attention/output_b", blk), false, 1.f, 0, 0, BF);
        });
      };
      const std::string ln = S + "msa_column_attention/query_norm";
      // the FP8 tensor cores' form (fp8msa.cuh): the LN'd rows e4m3, the q/k/v/gate GEMM e4m3 x e4m3 -> f16, the next LN emitted e4m3
      if constexpr (BF) if (f8m::on()) {
        using f8m::F8;
#if LF_AF2_ATTN89
        // Ada sm_89 (--approx opt-in, LF_AF2_ATTN89=1): end-to-end FP8 Main MSA RowAttn
        // (exact FP32 mma8f fused LN+QKVG -> 724-TF af2Flash8hK -> outLn8K emitting [L,N])
        if (attn89::on() && msa8x::on8() && !AF2_TIGHT && emitLn && !keep && t.msaOnes &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
            rowsN >= 8 && L >= 64 && (stride % 8) == 0 && (fl90::pvOvfSlot() || !capturingNow())) {
          unsigned* pvOvf = fl90::pvOvfSlot();
          if (!pvOvf) pvOvf = fl90::pvOvfDev();
          if (pvOvf) {
            const int NK = (L + 63) / 64 * 64;
            const int NKc = (rowsN + 63) / 64 * 64;
            const float *lnS = P(R + "/query_norm/scale", blk), *lnO = P(R + "/query_norm/offset", blk);
            const f8m::W& wq = f8m::weight(R + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
            const f8m::W& wo = f8m::weight(R + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
            const size_t plane = rows * (size_t)Wp;
            const size_t vBytes = std::max((size_t)rowsN * Wp * NK, (size_t)L * Wp * NKc);
            uint8_t* pack = scratch<uint8_t>("fatt.qkvg", 3u * plane + vBytes);
            uint8_t* Q8  = pack;
            uint8_t* K8  = pack + plane;
            uint8_t* G8  = pack + 2u * plane;
            uint8_t* Vt8 = pack + 3u * plane;
            uint8_t* O8  = scratch<uint8_t>("fatt.o16", plane);
            const float invX = wq.inv / f8m::XN_SCALE;
            const float aQ = invX * (1.f / sqrtf((float)w.D)) * LOG2E;
            msa8x::tu_msaQkvg8(true, m16, nullptr, lnS, lnO, f8m::XN_SCALE, wq.wt, w.qkvgBias,
                               aQ, invX, invX, invX, Q8, K8, Vt8, G8, rowsN, L, NK, STREAM);
            fl90::PV_HACC_USED = true;
            attn89::tu_flash8hMsa(false, Q8, K8, Vt8, G8, bias, stride, O8, L, NK, w.H, rowsN, pvOvf, STREAM);
            F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
            msa8x::tu_outLn8(1, O8, wo.wt, wo.inv / attn89::O8_SCALE, P(R + "/attention/output_b", blk), m16,
                             P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, f8m::XN_SCALE, rowsN, L, rows, STREAM);
            EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, true };
            return;
          }
        }
#endif
#if LF_AF2_MSA8_12_SM12
        if (af2msa8_12::on() && !AF2_TIGHT && emitLn && !keep && t.msaOnes &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
            rowsN >= 8 && L >= 64 && (stride % 8) == 0 && (fl90::pvOvfSlot() || !capturingNow())) {
          unsigned* pvOvf = fl90::pvOvfSlot();
          if (!pvOvf) pvOvf = fl90::pvOvfDev();
          if (pvOvf) {
            const int NK = (L + 63) / 64 * 64;
            const int NKc = (rowsN + 63) / 64 * 64;
            const float *lnS = P(R + "/query_norm/scale", blk), *lnO = P(R + "/query_norm/offset", blk);
            const f8m::W& wq = f8m::weight(R + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
            const f8m::W& wo = f8m::weight(R + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
            const size_t plane = rows * (size_t)Wp;
            const size_t vBytes = std::max((size_t)rowsN * Wp * NK, (size_t)L * Wp * NKc);
            uint8_t* pack = scratch<uint8_t>("fatt.qkvg", 3u * plane + vBytes);
            uint8_t* Q8  = pack;
            uint8_t* K8  = pack + plane;
            uint8_t* G8  = pack + 2u * plane;
            uint8_t* Vt8 = pack + 3u * plane;
            uint8_t* O8  = scratch<uint8_t>("fatt.o16", plane);
            const float invX = wq.inv / f8m::XN_SCALE;
            const float aQ = invX * (1.f / sqrtf((float)w.D)) * LOG2E;
            af2msa8_12::launchMsaQkvg8(true, m16, nullptr, lnS, lnO, f8m::XN_SCALE, wq.wt, w.qkvgBias,
                                       aQ, invX, invX, invX, Q8, K8, Vt8, G8, rowsN, L, NK, STREAM);
            fl90::PV_HACC_USED = true;
            af2msa8_12::launchFlash8hMsa(false, Q8, K8, Vt8, G8, bias, stride, O8, L, NK, w.H, rowsN, pvOvf, STREAM);
            F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
            af2msa8_12::launchOutLn8(1, O8, wo.wt, wo.inv / af2msa8_12::O8_SCALE, P(R + "/attention/output_b", blk), m16,
                                     P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, f8m::XN_SCALE, rowsN, L, rows, STREAM);
            EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, true };
            return;
          }
        }
#endif
        // Hopper --approx: 1979 TFLOP/s E4M3 fused LN+QKVG -> fl90::runGated8<32> -> outLn90E8 (+ [N,L]->[L,N] transpose)
        if (msa90::on() && msa90::haccOk() && t.msaOnes && fl90::use(L, rowsN) && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
            rowsN >= msa90::MIN_ROWS && emitLn && !keep && rows > 2048) {
          const float scale = 1.f / sqrtf((float)w.D);
          const float vs = fl90::gated4x4VScale(L, w.H, w.D);
          const msa90::W8Hacc& wq8 = msa90::weightHacc(R + "#" + std::to_string(blk) + "/qkvg4", w.qkvg, C, 4 * Wp);
          const msa90::W8Hacc& wo8 = msa90::weightHacc(R + "#" + std::to_string(blk) + "/out4", w.out, Wp, C);
          uint8_t* o8 = scratch<uint8_t>("fatt.o16", rows * Wp);
#if LF_AF2_ROWPACK && defined(LF_FLASH90_LINKED)
          const bool packed = [&]() {
            if (!(vs > 0.f && vs <= 0.0625f) || L < 385 || L > 2047 || !fl90::pv8ApproxOn() || !fl90::approxExpAllowed()) return false;
            const size_t rg4 = (size_t)(rowsN + 3) / 4, KT = (size_t)(L + 63) / 64;
            const size_t qgBytes = ((rows * 512u) + 127u) & ~(size_t)127u, kvBytes = rg4 * KT * 8u * 16384u;
            uint8_t* buf = scratch<uint8_t>("fatt.qkvg", qgBytes + kvBytes + 128u);
            uint8_t* qg8 = reinterpret_cast<uint8_t*>(((uintptr_t)buf + 127u) & ~(uintptr_t)127u);
            uint8_t* kvPack = qg8 + qgBytes;
            if (!msa90::runRowQkvgE8Pack(m16, P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk),
                                         wq8, w.qkvgBias + 3 * Wp, qg8, kvPack, rowsN, L, scale)) return false;
            fl90::GATE_OUT = fl90::GateOut{};
            fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true;
            fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.vScale = vs;
            fl90::GATE_OUT.kvPack = kvPack;
            fl90::GATE_OUT.msaRows = true;
#if LF_AF2_MSA8_SP_ON
            int curDev = -1;
            const bool shapeOk = af2msa8sp::isPassActive() &&
                af2msa8sp::callShapeEligible(R.c_str(), blk, L, stride, w.H, (w.D == w.Dp) ? w.D : 0,
                                             C, rowsN, !t.msaOnes, keep != nullptr);
            auto& mw = seer::metaWide();
            const bool devOk = shapeOk && (cudaGetDevice(&curDev) == cudaSuccess) && curDev >= 0;
            const bool armSp = devOk &&
                af2msa8sp::canArmCall(curDev, L, rowsN, w.H, mw.bMax != nullptr && mw.sp != nullptr && mw.n == L);
            struct Msa8SpScope {
              bool armed;
              bool prevSpPass;
              bool prevRect;
              ~Msa8SpScope() {
                if (armed) {
                  fl90::SPARSE_PASS = prevSpPass;
                  seer::metaWide().rectRows = prevRect;
                }
              }
            } spScope{armSp, fl90::SPARSE_PASS, mw.rectRows};
            if (armSp) {
              fl90::GATE_OUT.sparseOk = true;
              fl90::SPARSE_PASS = true;
              mw.rectRows = true;
              mw.lastLaunchUsed = false;
            }
#endif
            fl90::runGated8<32>(reinterpret_cast<const half*>(qg8), bias, stride, o8, L, w.H, rowsN,
                                scale, (size_t)L * Wp, (size_t)Wp, msa90::OUT_E8_SCALE);
#if LF_AF2_MSA8_SP_ON
            af2msa8sp::recordLaunch(armSp && mw.lastLaunchUsed, !lfOutsideCapture(STREAM));
#endif
            fl90::GATE_OUT = fl90::GateOut{};
            return true;
          }();
          if (!packed)
#endif
          {
            uint8_t* qkvg8 = scratch<uint8_t>("fatt.qkvg", (rows + 128) * 4 * Wp * 2);
            msa90::runRowQkvgE8(m16, P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk),
                                wq8, w.qkvgBias + 3 * Wp, qkvg8, rows, scale, vs);
            fl90::GATE_OUT = fl90::GateOut{};
            fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true;
            fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.vScale = vs;
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
            af2sp::SpReq af2MsaReq{};
            if (af2sp::foldActive() && af2sp::msaEnabled() && af2sp::msaEligible(S, blk) &&
                L >= af2sp::minN(true, true) && L <= af2sp::maxN() && rowsN <= af2sp::MAX_SP_N) {
              af2MsaReq = { true, L, rowsN, 0 };
              fl90::AF2_SP_FN = &af2sp::spSelectHook;
              fl90::AF2_SP_CTX = &af2MsaReq;
            }
#endif
            fl90::runGated8<32>(reinterpret_cast<const half*>(qkvg8), bias, stride, o8, L, w.H, rowsN,
                                scale, (size_t)L * Wp, (size_t)Wp, msa90::OUT_E8_SCALE);
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
            fl90::AF2_SP_FN = nullptr;
            fl90::AF2_SP_CTX = nullptr;
#endif
            fl90::GATE_OUT = fl90::GateOut{};
          }
          const bool transCol = (rowsN >= 64) && (!t.msaLive || t.msaLive > 2048);
          F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
          msa90::runOutLnE8(o8, wo8, P(R + "/attention/output_b", blk), m16,
                            P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows,
                            transCol ? 1 : 0, rowsN, L);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, transCol };
          return;
        }
        F8* xn8 = static_cast<F8*>(takeEmittedLn(R + "/query_norm", blk, msa, rows));
        if (!xn8) {
          xn8 = scratch<F8>("frow.xn8", rows * C);
          layerNormVK<256, B16, F8><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xn8, rows, P(R + "/query_norm/scale", blk),
                                                                                P(R + "/query_norm/offset", blk), f8m::XN_SCALE);
        }
        // Hopper --fp8 (non-approx, LF_AF2_ROW_FP8): FP32-accum E4M3 QKVG (Q8/K8/V16/G8) ->
        // fl90::runGated8<32> (same approxExpAllowed() as baseline msaFlash) -> FP32-accum E4M3 outLn90E8F32K -> F8_COL_LN.
        if (rowfp8_90::on() && t.msaOnes && fl90::use(L, rowsN) && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
            emitLn && !keep && rows > 2048 && rowfp8_90::smCount() >= 4) {
          const float scale = 1.f / sqrtf((float)w.D);
          const float vs = fl90::gated4x4VScale(L, w.H, w.D);
          const f8m::W& wq8 = f8m::weight(R + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
          const f8m::W& wo8 = f8m::weight(R + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
          uint8_t* o8 = scratch<uint8_t>("fatt.o16", rows * Wp);
          uint8_t* qkvg8 = scratch<uint8_t>("fatt.qkvg", (rows + 128) * 4 * Wp * 2);
          F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
          const float* outBias = P(R + "/attention/output_b", blk);
          const float* colLnS = P(ln + "/scale", blk);
          const float* colLnO = P(ln + "/offset", blk);
          if (rowfp8_90::canRun(xn8, wq8.wt, wo8.wt, qkvg8, o8, outBias, m16, xn2, colLnS, colLnO, rows)) {
            rowfp8_90::runQkvg(xn8, wq8, w.qkvgBias + 3 * Wp, qkvg8, rows, scale, vs);
            fl90::GATE_OUT = fl90::GateOut{};
            fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true;
            fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.vScale = vs;
            fl90::runGated8<32>(reinterpret_cast<const half*>(qkvg8), bias, stride, o8, L, w.H, rowsN,
                                scale, (size_t)L * Wp, (size_t)Wp, rowfp8_90::OUT_E8_SCALE);
            fl90::GATE_OUT = fl90::GateOut{};
            const bool transCol = colfp8_90::wantTrans(rowsN, rows, t.msaLive);
            rowfp8_90::runOutLn(o8, wo8, outBias, m16, colLnS, colLnO, xn2, rows, transCol ? 1 : 0, rowsN, L);
            EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, transCol };
            return;
          }
        }
#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
        if (emitLn && !keep) {
          F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
          bool didTrans = false;
          if (af2_msa_ada::runRowAttn(xn8, bias, stride, R, blk, w, P(R + "/attention/output_b", blk), m16,
                                      P(ln + "/scale", blk), P(ln + "/offset", blk), xn2,
                                      L, rowsN, rows, t.msaLive, t.msaOnes, keep != nullptr, didTrans)) {
            EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, didTrans };
            return;
          }
        }
#endif
        half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
        const float vs = t.msaOnes && fl90::use(L, rowsN) ? msaRowVScale(L, w.H, w.D) : 1.f;     // (as the 16-bit form's below; its own cached weight)
        msaQkvg8(xn8, f8m::weight(R + "#" + std::to_string(blk) + (vs == 1.f ? std::string("/qkvg") : "/qkvg.vs" + std::to_string(-ilogbf(vs))), scaledV(w.qkvg, C, Wp, vs), C, 4 * Wp), qkvg, rows, C, 4 * Wp, w.qkvgBias);
        if (!t.msaOnes) {
          half* oh = scratch<half>("fatt.o", rows * Wp);
          flashGrid<half>(qkvg, bias, stride, msaMask, oh, L, w.H, w.Dp, 0, rowsN, false, 1.f / sqrtf((float)w.D));
          if (emitLn) {
            F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
            outLn256<B16, F8, half>(oh, w.out, P(R + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, {keep, L});
            EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows };
            return;
          }
          project(oh);
          return;
        }
        B16* o = scratch<B16>("fatt.o16", rows * Wp);
        msaFlash<false>(qkvg, bias, stride, o, L, w.H, rowsN, 1.f / sqrtf((float)w.D), 0, 0, 0, 0, vs);
        if (emitLn) {
          F8* xn2 = scratch<F8>(F8_COL_LN, rows * C);
          bool didTrans = false;
          if (!keep && colfp8_90::wantTrans(rowsN, rows, t.msaLive) && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
              outln90::run(o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                           P(R + "/attention/output_b", blk), m16,
                           P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, rowsN, L, 1)) {
            didTrans = true;
          }
#if LF_AF2_MSA_SM8X
          if (!didTrans && !keep && msa8x::onF8() && t.msaOnes && rowsN >= 8 && C == oln::C && Wp == oln::C &&
              (!AF2_TIGHT || roomFor(rows * C, { F8_TR_LN }))) {
            msa8x::tu_outLnColT16F8(1, o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                    P(R + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk),
                                    xn2, f8m::XN_SCALE, rowsN, L, rows, STREAM);
            didTrans = true;
          }
#endif
          if (!didTrans)
            outLn256<B16, F8>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(R + "/attention/output_b", blk), m16,
                              P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, {keep, L});
          EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, didTrans };
          return;
        }
        project(o);
        return;
      }
      half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
      const bool smallRows = BF && C == 256 && sm::on(rows);
      const float vs = BF && !smallRows && t.msaOnes && fl90::use(L, rowsN) ? msaRowVScale(L, w.H, w.D) : 1.f;
      if (smallRows) {
        // a single sequence's rows: the q/k/v/gate projection over the weight's columns (smallmsa.cuh)
        half* xn = static_cast<half*>(takeEmittedLn(R + "/query_norm", blk, msa, rows));
        if (!xn) {
          xn = scratch<half>("frow.xn", rows * C);
          layerNormVK<256, B16, half><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xn, rows, P(R + "/query_norm/scale", blk),
                                                                                    P(R + "/query_norm/offset", blk));
        }
        sm::smallGemm<256, half, sm::SM_LIN>(xn, rows, nullptr, nullptr, sm::tiled(R + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp),
                                             w.qkvgBias, 4 * Wp, qkvg);
      } else {
        half* xn = static_cast<half*>(takeEmittedLn(R + "/query_norm", blk, msa, rows));
        if (!xn) {
          xn = scratch<half>("frow.xn", rows * C);
          layerNormVK<256, B16, half><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xn, rows, P(R + "/query_norm/scale", blk),
                                                                                    P(R + "/query_norm/offset", blk));
        }
        msaQkvg16(xn, scaledV(w.qkvg, C, Wp, vs), qkvg, rows, C, 4 * Wp, w.qkvgBias);
      }
      if (!t.msaOnes) {
        half* oh = scratch<half>("fatt.o", rows * Wp);
        flashGrid<half>(qkvg, bias, stride, msaMask, oh, L, w.H, w.Dp, 0, rowsN, false, 1.f / sqrtf((float)w.D));
        if (emitLn) {
          half* xn2 = scratch<half>("fcol.xn", rows * C);
          outLn256<B16, half, half>(oh, w.out, P(R + "/attention/output_b", blk), m16,
                                    P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, {keep, L});
          EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows };
          return;
        }
        project(oh);
        return;
      }
      B16* o = scratch<B16>("fatt.o16", rows * Wp);
#if defined(LF_AF2_SP80) && LF_AF2_SP80
      if (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          af2sp80::msaEligible(R.c_str(), blk, L, stride, w.H, w.Dp, C, !t.msaOnes || !t.pairOnes, vs)) {
        const int nkKeep = af2sp80::msaNkKeep(L);
        const size_t spBytes = af2sp80::metaBytes(L, (size_t)rowsN, w.H, nkKeep);
        char* spMeta = scratch<char>("fatt.sp80.meta", spBytes);
        if (!af2sp80::launch(qkvg, bias, stride, o, L, w.H, (size_t)rowsN,
                             1.f / sqrtf((float)w.D), nkKeep, spMeta, fl90::pvOvfDev(), STREAM)) {
          fprintf(stderr, "af2 msa row attention: af2sp80 launch failed (L=%d, rows=%d, stride=%d)\n", L, rowsN, stride);
          lfExit(1);
        }
        fl90::PV_HACC_USED = true;
      } else
#endif
#if LF_AF2_MSA16_SP_ON
      {
        const bool spMsaRow = BF && !smallRows && t.msaOnes && fl90::use(L, rowsN) && af2msa16sp::isPassActive() &&
            af2msa16sp::callShapeEligible(R.c_str(), blk, L, stride, w.H, (w.D == w.Dp) ? w.D : 0, C, rowsN,
                                          !t.msaOnes, keep != nullptr);
        msaFlash<false>(qkvg, bias, stride, o, L, w.H, rowsN, 1.f / sqrtf((float)w.D), 0, 0, 0, 0, vs, spMsaRow);
      }
#else
      msaFlash<false>(qkvg, bias, stride, o, L, w.H, rowsN, 1.f / sqrtf((float)w.D), 0, 0, 0, 0, vs);
#endif
      if (emitLn) {
        // the output projection writes the column attention's LayerNorm'd rows as well (outln.cuh): no LN pass there
        half* xn2 = scratch<half>("fcol.xn", rows * C);
        bool didTrans = false;
        if constexpr (BF) {
          bool wantColPack16 = !keep && colpack90::on() && msa90::haccOk() && t.msaOnes &&
                                     rowsN >= colpack90::MIN_ROWS16 && rowsN <= 512 && rows > 2048 && (!t.msaLive || t.msaLive > 2048) &&
                                     C == 256 && Wp == 256 && w.H == 8 && w.D == 32;
          if (!wantColPack16 && !keep && colpack16::acceptsRows(rowsN) && colpack16::on() && t.msaOnes)
            wantColPack16 = colpack16::wantTrans(t.msaOnes, rowsN, rows, L, C, Wp, w.H, w.D,
                                                (!AF2_TIGHT && (rowsN & 63) == 0) ||
                                                roomFor(colpack16::bufBytes(L, rowsN), { "fatt.qkvg" }));
          if (wantColPack16 && outln90::run(o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                            P(R + "/attention/output_b", blk), m16,
                                            P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, rowsN, L, 1)) {
            didTrans = true;
          }
#if LF_AF2_MSA_SM8X
          if (!didTrans && !keep && msa8x::on() && t.msaOnes && rowsN >= 8 && C == oln::C && Wp == oln::C &&
              (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
            msa8x::tu_outLnColT16(1, true, o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                  P(R + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk),
                                  xn2, rowsN, L, rows, STREAM);
            didTrans = true;
          }
#endif
        }
        if (!didTrans)
          outLn256<B16, half>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(R + "/attention/output_b", blk), m16,
                              P(ln + "/scale", blk), P(ln + "/offset", blk), xn2, rows, {keep, L});
        EMITTED_LN = EmittedLn{ ln, blk, msa, xn2, rows, didTrans };
        return;
      }
      project(o);
      });
      return;
    }
    bool ones = msa == t.msa ? t.msaOnes : t.extraOnes;
    // the extra stack's shape (64 channels, eight unpadded heads of eight): the LN and the q/k/v/gate projection in
    // one pass, and the output projection added into the MSA in one (globalattn.cuh) - where room allows all its rows.
    if (C == ga::C && H == ga::H && D == ga::D) {
      const float* keyMask = ones ? nullptr : msaMask;
      const size_t need16 = (rows + 128) * 4 * (size_t)(ga::H * 16) * 2 + rows * (size_t)(ga::H * 16) * 2;
      const bool hopD16 = LF_AF2_EXTRA_D16 && hopperKernels() && !keyMask && L >= LF_AF2_EXTRA_D16_MINL && rowsN >= 32
                          && need16 <= cardBytes() / 6
                          && (!AF2_TIGHT || roomFor(need16, { "fatt.qkvg", "fatt.o", "fatt.tmp" }));
      if (extra90::EXTRA16 && msa == t.extra16 && !keep) {
        if (hopD16) {
          AttnW w = attnWeights(R + "/attention", blk, C, false);
          const int Wp = w.H * w.Dp, stride = (L + 7) / 8 * 8;
          if (Wp == ga::H * 16) {
            half* xn = scratch<half>("frow.xn", rows * C);
            extra90::tu_lnBf16_64(reinterpret_cast<const __nv_bfloat16*>(msa), xn, rows,
                                  P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk), STREAM);
            half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
            ltGemm(xn, w.qkvg, qkvg, true, rows, C, 4 * Wp, w.qkvgBias, false, 0.f);
            half* o = scratch<half>("fatt.o", rows * Wp);
            flashGrid<half>(qkvg, bias, stride, keyMask, o, L, w.H, w.Dp, 0, rowsN, false, 1.f / sqrtf((float)w.D));
            extra90::tu_projAdd128To64Bf16(o, w.out, P(R + "/attention/output_b", blk),
                                           reinterpret_cast<__nv_bfloat16*>(msa), rows, STREAM);
            return;
          }
        }
        AttnW w = attnWeights(R + "/attention", blk, C, flashNarrow(keyMask));
        const int Wp = w.H * w.Dp, stride = (L + 7) / 8 * 8;
        const size_t need = (rows + 128) * 4 * Wp * 2 + rows * Wp * 2;
        if (Wp == ga::H * ga::D && (!AF2_TIGHT || roomFor(need, { "fatt.qkvg", "fatt.o" }))) {
          half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
          extra90::tu_lnQkvg64Bf16(reinterpret_cast<const __nv_bfloat16*>(msa),
                                   P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk),
                                   w.qkvg, w.qkvgBias, qkvg, rows, STREAM);
          half* o = scratch<half>("fatt.o", rows * Wp);
          bool d8 = false;
          if (!keyMask && extra90::extraD8On() && extra90::tu_extraFlashD8(qkvg, bias, stride, o, L, rowsN, 1.f / sqrtf((float)w.D), STREAM, fl90::pvOvfDev()))
            d8 = fl90::PV_HACC_USED = true;
          if (!d8)
            flashGrid<half>(qkvg, bias, stride, keyMask, o, L, w.H, w.Dp, 0, rowsN, false, 1.f / sqrtf((float)w.D));
          extra90::tu_projAdd64Bf16(o, w.out, P(R + "/attention/output_b", blk),
                                    reinterpret_cast<__nv_bfloat16*>(msa), rows, STREAM);
          return;
        }
        fprintf(stderr, "extra MSA row attention: no 16-bit form for %d heads of %d\n", w.H, w.Dp); lfExit(1);
      }
      AttnW w = attnWeights(R + "/attention", blk, C, hopD16 ? false : flashNarrow(keyMask));
      const int Wp = w.H * w.Dp, stride = (L + 7) / 8 * 8;
      const size_t need = (rows + 128) * 4 * Wp * 2 + rows * Wp * 2;
      if ((hopD16 && Wp == ga::H * 16) || (Wp == ga::H * ga::D && (!AF2_TIGHT || roomFor(need, { "fatt.qkvg", "fatt.o", "fatt.tmp" })))) {
        half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
        if (Wp == ga::H * 16)
          lnQkvg64<512>(msa, P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk), w.qkvg, w.qkvgBias, qkvg, 0, rows);
        else
          lnQkvg64<256>(msa, P(R + "/query_norm/scale", blk), P(R + "/query_norm/offset", blk), w.qkvg, w.qkvgBias, qkvg, 0, rows);
        half* o = scratch<half>("fatt.o", rows * Wp);
        flashGrid<half>(qkvg, bias, stride, keyMask, o, L, w.H, w.Dp, 0, rowsN, false, 1.f / sqrtf((float)w.D));
        add([&](float* dst) {
          if (Wp == ga::H * 16) projAdd64<true>(o, w.out, P(R + "/attention/output_b", blk), dst, rows);
          else projAdd64<false>(o, w.out, P(R + "/attention/output_b", blk), dst, rows);
        });
        return;
      }
    }
    half* xn = scratch<half>("frow.xn", rows * C);
    layerNormH(msa, xn, rows, C, R + "/query_norm", blk);
    add([&](float* dst) { attentionCore(xn, rowsN, L, C, R + "/attention", blk, ones ? nullptr : msaMask, bias, dst, false); });
    return;
  }
  needF32Pair("af2 msa row attention (unfused)");
  float* pn = scratch<float>("row.pn", pairs * 128);
  layerNorm(t.pair, pn, pairs, 128, R + "/feat_2d_norm", blk);
  float* proj = scratch<float>("row.proj", pairs * H);
  gemm(pn, P(R + "/feat_2d_weights", blk), proj, pairs, 128, H);
  float* bias = scratch<float>("row.bias", pairs * H);
  // all-ones masks add exactly zero to every logit: skipped, as the f16 path does
  const bool rowOnes = msa == t.msa ? t.msaOnes : t.extraOnes;
  pairBiasK<<<blocks(pairs * H), 256, 0, STREAM>>>(proj, t.pairOnes ? nullptr : t.pairMask, bias, L, H);
  float* xn = scratch<float>("row.xn", rows * C);
  layerNorm(msa, xn, rows, C, R + "/query_norm", blk);
  float* out = scratch<float>("row.out", rows * C);
  add([&](float* dst) { gatedAttention(xn, rowsN, L, C, R + "/attention", blk, H, D, rowOnes ? nullptr : msaMask, bias, out, dst); });
}
#else
;
#endif

#include "coltr90.cuh"
// True only if the output kernel also ran this block's MSA transition.
LF_ONCE_AF2E bool msaColumnAttention(Trunk& t, const std::string& S, int blk, float* msa, int rowsN, int C, int H, int D,
                               const float* msaMask)
#if LF_BODY_AF2E
{
  int L = t.L; size_t rows = (size_t)rowsN * L;
  const size_t live = t.msaLive ? std::min(rows, t.msaLive) : rows;      // (the rows whose update is read: every row attends still)
  std::string A = S + "msa_column_attention";
  if (MSA16 && msa == t.msa16) {
    bool transitionDone = false;
    // (as attentionCoreAcross, its MSA, output and output projection bf16 - or f16)
    withMsa16([&](auto tag) {
    using B16 = decltype(tag);
    constexpr bool BF = std::is_same_v<B16, __nv_bfloat16>;
    B16* m16 = reinterpret_cast<B16*>(msa);
    AttnW w = attnWeights(A + "/attention", blk, C);
    int Wp = w.H * w.Dp, stride = (rowsN + 7) / 8 * 8;
    if constexpr (BF) if (f8m::on()) {         // (fp8msa.cuh, as the row attention's)
      using f8m::F8;
      F8* xn8 = scratch<F8>(F8_COL_LN, rows * C);
      bool xnTrans = false;
      void* em = takeEmittedLn(A + "/query_norm", blk, msa, rows, &xnTrans);
      const std::string ln = S + "msa_transition/input_layer_norm";
      const bool emit = C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM) && (!AF2_TIGHT || roomFor(rows * C, { F8_TR_LN }));
      // Hopper --approx: contiguous [L,N,256] xn8 -> pre-packed 1979 TFLOP/s E4M3 ColAttn -> outLn90E8!
      if (em == xn8 && xnTrans && msa90::on() && msa90::haccOk() && t.msaOnes && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
          rowsN >= msa90::MIN_ROWS && emit && live == rows && live > 2048) {
        const msa90::W8Hacc& wq8 = msa90::weightHacc(A + "#" + std::to_string(blk) + "/qkvg4", w.qkvg, C, 4 * Wp);
        const msa90::W8Hacc& wo8 = msa90::weightHacc(A + "#" + std::to_string(blk) + "/out4", w.out, Wp, C);
        uint8_t* o8 = scratch<uint8_t>("fatt.o16", rows * Wp);
        const bool useColPack = colpack90::on() && rowsN <= 512;
        if (useColPack) {
          uint8_t* colBuf = scratch<uint8_t>("fatt.qkvg", colpack90::colPackE8Bytes(L, rowsN));
          colpack90::runColE8Packed(xn8, wq8, w.qkvgBias + 3 * Wp, colBuf, o8, L, rowsN, 1.f / sqrtf((float)w.D));
        } else {
          uint8_t* qkvg8 = scratch<uint8_t>("fatt.qkvg", (rows + 128) * 4 * Wp);
          msa90::runColQkvgE8(xn8, wq8, w.qkvgBias + 3 * Wp, qkvg8, rows);
          msa90::runColFlashE8(qkvg8, o8, L, rowsN, w.H, 1.f / sqrtf((float)w.D));
        }
        if constexpr (LF_AF2_COLTR90_E8HACC) {
          if (useColPack) {
            const auto pl = coltr90_e8::prepare(P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), S + "msa_transition", blk, live, rowsN, C, Wp);
            if (coltr90_e8::canRun(pl, o8, wo8)) { coltr90_e8::run(pl, o8, wo8, P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), live); transitionDone = true; return; }
          }
        }
        F8* xt = scratch<F8>(F8_TR_LN, rows * C);
        msa90::runOutLnE8(o8, wo8, P(A + "/attention/output_b", blk), m16,
                          P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live, useColPack ? 0 : 2, rowsN, L);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
      // Hopper --fp8 (non-approx, LF_AF2_COL_FP8): contiguous [L,N,256] xn8 -> FP32-accum E4M3 packed
      // Q8/K8/V16/G8 -> 1D-TMA single-load colFlash90E8PackK -> FP32-accum E4M3 outLn90E8F32K -> F8_TR_LN.
      if (em == xn8 && xnTrans && colfp8_90::on() && t.msaOnes && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
          rowsN >= colfp8_90::MIN_ROWS && rowsN <= colfp8_90::MAX_ROWS && emit && live == rows && live > 2048) {
        const f8m::W& wq8 = f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
        const f8m::W& wo8 = f8m::weight(A + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
        uint8_t* colBuf = scratch<uint8_t>("fatt.qkvg", colfp8_90::colPackBytes(L, rowsN));
        uint8_t* o8 = scratch<uint8_t>("fatt.o16", rows * Wp);
        const float* outBias = P(A + "/attention/output_b", blk);
        const float* trLnS = P(ln + "/scale", blk);
        const float* trLnO = P(ln + "/offset", blk);
#if LF_AF2_COLTR90 && LF_AF2_COLTR90_E8
        const coltr90::E8Plan e8Plan = coltr90::prepareE8(o8, wo8, outBias, m16, live, S + "msa_transition", blk);
        const bool tryFused = e8Plan.ok;
#else
        constexpr bool tryFused = false;
#endif
        F8* xt = tryFused ? nullptr : scratch<F8>(F8_TR_LN, rows * C);
        if (colfp8_90::canRun(xn8, wq8.wt, wo8.wt, colBuf, o8, outBias, m16, xt, trLnS, trLnO, L, rowsN, rows, tryFused)) {
          colfp8_90::runColAttn(xn8, wq8, w.qkvgBias + 3 * Wp, colBuf, o8, L, rowsN, 1.f / sqrtf((float)w.D));
#if LF_AF2_COLTR90 && LF_AF2_COLTR90_E8
          if (tryFused && coltr90::runE8(e8Plan, o8, wo8, wo8.inv / rowfp8_90::OUT_E8_SCALE, outBias, m16, live, S + "msa_transition", blk)) {
            transitionDone = true;
            return;
          }
#endif
          if (!xt) xt = scratch<F8>(F8_TR_LN, rows * C);
          rowfp8_90::runOutLn(o8, wo8, outBias, m16, trLnS, trLnO, xt, live);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
          return;
        }
      }
#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
      if (em == xn8 && xnTrans) {
        bool adaTrDone = false;
        F8* adaXt = nullptr;
        if (af2_msa_ada::runColAttn(xn8, xnTrans, A, S + "msa_transition", blk, w,
                                    P(A + "/attention/output_b", blk), m16,
                                    P(ln + "/scale", blk), P(ln + "/offset", blk),
                                    L, rowsN, rows, live, t.msaOnes, emit, adaTrDone, adaXt)) {
          if (adaTrDone) {
            transitionDone = true;
            return;
          }
          EMITTED_LN = EmittedLn{ ln, blk, msa, adaXt, live };
          return;
        }
      }
#endif
#if LF_AF2_ATTN89
      if (em == xn8 && xnTrans && attn89::on() && msa8x::on8() && !AF2_TIGHT && t.msaOnes && emit &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
          rowsN >= 8 && L >= 64 && (fl90::pvOvfSlot() || !capturingNow())) {
        unsigned* pvOvf = fl90::pvOvfSlot();
        if (!pvOvf) pvOvf = fl90::pvOvfDev();
        if (pvOvf) {
          const int NK = (rowsN + 63) / 64 * 64;
          const f8m::W& wq = f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
          const f8m::W& wo = f8m::weight(A + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
          const size_t plane = rows * (size_t)Wp;
          uint8_t* pack = scratch<uint8_t>("fatt.qkvg", 3u * plane + (size_t)L * Wp * NK);
          uint8_t* Q8  = pack;
          uint8_t* K8  = pack + plane;
          uint8_t* G8  = pack + 2u * plane;
          uint8_t* Vt8 = pack + 3u * plane;
          uint8_t* O8  = scratch<uint8_t>("fatt.o16", plane);
          const float invX = wq.inv / f8m::XN_SCALE;
          const float aQ = invX * (1.f / sqrtf((float)w.D)) * LOG2E;
          msa8x::tu_msaQkvg8(false, nullptr, xn8, nullptr, nullptr, f8m::XN_SCALE, wq.wt, w.qkvgBias,
                             aQ, invX, invX, invX, Q8, K8, Vt8, G8, L, rowsN, NK, STREAM);
          fl90::PV_HACC_USED = true;
          attn89::tu_flash8hMsa(true, Q8, K8, Vt8, G8, nullptr, 0, O8, rowsN, NK, w.H, L, pvOvf, STREAM);
          F8* xt = scratch<F8>(F8_TR_LN, rows * C);
          msa8x::tu_outLn8(2, O8, wo.wt, wo.inv / attn89::O8_SCALE, P(A + "/attention/output_b", blk), m16,
                           P(ln + "/scale", blk), P(ln + "/offset", blk), xt, f8m::XN_SCALE, rowsN, L, live, STREAM);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
          return;
        }
      }
#endif
#if LF_AF2_MSA8_12_SM12
      if (em == xn8 && xnTrans && af2msa8_12::on() && !AF2_TIGHT && t.msaOnes && emit &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
          rowsN >= 8 && L >= 64 && (fl90::pvOvfSlot() || !capturingNow())) {
        unsigned* pvOvf = fl90::pvOvfSlot();
        if (!pvOvf) pvOvf = fl90::pvOvfDev();
        if (pvOvf) {
          const int NK = (rowsN + 63) / 64 * 64;
          const f8m::W& wq = f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp);
          const f8m::W& wo = f8m::weight(A + "#" + std::to_string(blk) + "/out", w.out, Wp, C);
          const size_t plane = rows * (size_t)Wp;
          uint8_t* pack = scratch<uint8_t>("fatt.qkvg", 3u * plane + (size_t)L * Wp * NK);
          uint8_t* Q8  = pack;
          uint8_t* K8  = pack + plane;
          uint8_t* G8  = pack + 2u * plane;
          uint8_t* Vt8 = pack + 3u * plane;
          uint8_t* O8  = scratch<uint8_t>("fatt.o16", plane);
          const float invX = wq.inv / f8m::XN_SCALE;
          const float aQ = invX * (1.f / sqrtf((float)w.D)) * LOG2E;
          af2msa8_12::launchMsaQkvg8(false, nullptr, xn8, nullptr, nullptr, f8m::XN_SCALE, wq.wt, w.qkvgBias,
                                     aQ, invX, invX, invX, Q8, K8, Vt8, G8, L, rowsN, NK, STREAM);
          fl90::PV_HACC_USED = true;
          af2msa8_12::launchFlash8hMsa(true, Q8, K8, Vt8, G8, nullptr, 0, O8, rowsN, NK, w.H, L, pvOvf, STREAM);
          F8* xt = scratch<F8>(F8_TR_LN, rows * C);
          af2msa8_12::launchOutLn8(2, O8, wo.wt, wo.inv / af2msa8_12::O8_SCALE, P(A + "/attention/output_b", blk), m16,
                                   P(ln + "/scale", blk), P(ln + "/offset", blk), xt, f8m::XN_SCALE, rowsN, L, live, STREAM);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
          return;
        }
      }
#endif
#if LF_AF2_MSA_SM8X
      if (em == xn8 && xnTrans && msa8x::onF8() && t.msaOnes && emit && C == oln::C && Wp == oln::C) {
        half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
        msaQkvg8(xn8, f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp), qkvg, rows, C, 4 * Wp, w.qkvgBias);
        B16* o = scratch<B16>("fatt.o16", rows * Wp);
        msaFlash<true>(qkvg, nullptr, stride, o, rowsN, w.H, L, 1.f / sqrtf((float)w.D));
        F8* xt = scratch<F8>(F8_TR_LN, rows * C);
        msa8x::tu_outLnColT16F8(2, o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk),
                                xt, f8m::XN_SCALE, rowsN, L, live, STREAM);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
#endif
      if (em != xn8 || xnTrans)
        layerNormVK<256, B16, F8><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xn8, rows, P(A + "/query_norm/scale", blk),
                                                                              P(A + "/query_norm/offset", blk), f8m::XN_SCALE);
      if (L > AF2_COL_VG_L && rowsN == 1 && t.msaOnes && emit) {
        half* vg = scratch<half>("fatt.qkvg", (rows + 128) * 2 * Wp);
        f8m::gemm(xn8, f8m::weight(A + "#" + std::to_string(blk) + "/vg", attnVgWeight(w, C), C, 2 * Wp), vg, CUDA_R_16F, rows, C, 2 * Wp, w.qkvgBias + 2 * Wp, false, 0.f, 1.f / f8m::XN_SCALE);
        F8* xt = scratch<F8>(F8_TR_LN, rows * C);
        outLn256<B16, F8, B16, true>((const B16*)vg, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                     P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
      half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
      msaQkvg8(xn8, f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C, 4 * Wp), qkvg, rows, C, 4 * Wp, w.qkvgBias);
      if (!t.msaOnes) {
        float* m = scratch<float>(AF2_TIGHT ? "fcol.mask" : "mask.colMsa", rows);
        if (AF2_TIGHT || blk == 0) swap01(msaMask, m, rowsN, L, 1);
        const half* zbias = zeroBias(w.H, rowsN, stride);
        half* oh = scratch<half>("fatt.o", rows * Wp);
        flashGridStrided(qkvg, zbias, stride, m, oh, rowsN, w.H, w.Dp, L, 1.f / sqrtf((float)w.D),
                         (size_t)4 * Wp, (size_t)L * 4 * Wp, (size_t)Wp, (size_t)L * Wp);
        if (emit) {
          F8* xt = scratch<F8>(F8_TR_LN, rows * C);
          outLn256<B16, F8, half>(oh, w.out, P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
          return;
        }
        ltGemm(oh, msaWeight<B16>(w.out, (size_t)Wp * C), m16, !BF, rows, Wp, C, P(A + "/attention/output_b", blk), false, 1.f, 0, 0, BF);
        return;
      }
      B16* o = scratch<B16>("fatt.o16", rows * Wp);
      msaFlash<true>(qkvg, nullptr, stride, o, rowsN, w.H, L, 1.f / sqrtf((float)w.D),
                                                       (size_t)4 * Wp, (size_t)L * 4 * Wp, (size_t)Wp, (size_t)L * Wp);
      if (emit) {
#if LF_AF2_COLTR90
        if (coltr90::run<true>(o, w.out, P(A + "/attention/output_b", blk), m16, live, S + "msa_transition", blk)) {
          transitionDone = true;
          return;
        }
#endif
        // The last multimer block emits only the rows read by transition().
        // Keep the old allocation outside the Hopper packed path and on overflow retry.
        const bool compact = LF_AF2_COLTR90_E8HACC && live < rows && colpack90::on() &&
                             msa90::on() && msa90::haccOk() && msatr90_3wg::on() && t.msaOnes &&
                             rowsN >= msa90::MIN_ROWS && rowsN <= 512;
        F8* xt = scratch<F8>(F8_TR_LN, (compact ? live : rows) * C);
        outLn256<B16, F8>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(A + "/attention/output_b", blk), m16,
                          P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
      ltGemm(o, msaWeight<B16>(w.out, (size_t)Wp * C), m16, !BF, rows, Wp, C, P(A + "/attention/output_b", blk), false, 1.f, 0, 0, BF);
      return;
    }
    half* xn = scratch<half>("fcol.xn", rows * C);
    bool xnTrans = false;
    void* em = takeEmittedLn(A + "/query_norm", blk, msa, rows, &xnTrans);
    const std::string ln = S + "msa_transition/input_layer_norm";
    // Hopper --approx: contiguous [L,N,256] xn -> pre-packed 989 TFLOP/s F16 ColAttn + compact G8 -> outLn90!
    if constexpr (BF) {
      if (em == xn && xnTrans && colpack90::on() && msa90::haccOk() && t.msaOnes && C == 256 && Wp == 256 && w.H == 8 && w.D == 32 &&
          rowsN >= colpack90::MIN_ROWS16 && rowsN <= 512 && live == rows && live > 2048 && outln90::on() && C == oln::C && Wp == oln::C &&
          fitsSmem(oln::SMEM) && (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
        uint8_t* colBuf = scratch<uint8_t>("fatt.qkvg", colpack90::colPackF16Bytes(L, rowsN));
        B16* o = scratch<B16>("fatt.o16", rows * Wp);
        colpack90::runColF16Packed(xn, w.qkvg, w.qkvgBias + 3 * Wp, colBuf, o, L, rowsN, 1.f / sqrtf((float)w.D), false);
        const bool wantHalfTr = msatr90_3wg::on() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && live > 2048;
        if (wantHalfTr) {
          half* xt = scratch<half>(TR_LN, rows * C);
          outLn256<B16, half>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(A + "/attention/output_b", blk), m16,
                              P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
          EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live, false, true };
          return;
        }
        B16* xt = scratch<B16>(TR_LN, rows * C);
        outLn256<B16, B16>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(A + "/attention/output_b", blk), m16,
                           P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
#if LF_AF2_MSA_SM8X
      if (em == xn && xnTrans && msa8x::on() && t.msaOnes && C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM) &&
          (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
        half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
        msaQkvg16(xn, w.qkvg, qkvg, rows, C, 4 * Wp, w.qkvgBias);
        B16* o = scratch<B16>("fatt.o16", rows * Wp);
        msaFlash<true>(qkvg, nullptr, stride, o, rowsN, w.H, L, 1.f / sqrtf((float)w.D));
        B16* xt = scratch<B16>(TR_LN, rows * C);
        msa8x::tu_outLnColT16(2, false, o, (const __nv_bfloat16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                              P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk),
                              xt, rowsN, L, live, STREAM);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
#endif
    }
    B16* cp16O = nullptr;
    if constexpr (LF_AF2_COLPACK16 != 0 && BF) {
      if (em == xn && xnTrans && colpack16::canRun(t.msaOnes, C, Wp, w.H, w.D, rowsN, L))
        cp16O = colpack16::runScratch(xn, w.qkvg, w.qkvgBias, scratch<uint8_t>("fatt.qkvg", colpack16::bufBytes(L, rowsN)), scratch<B16>("fatt.o16", rows * Wp), L, rowsN, 1.f / sqrtf((float)w.D));
    }
    if (!cp16O) {
    if (em != xn || xnTrans)
      layerNormVK<256, B16, half><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xn, rows, P(A + "/query_norm/scale", blk),
                                                                                P(A + "/query_norm/offset", blk));
    if (L > AF2_COL_VG_L && rowsN == 1 && t.msaOnes && BF && C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM) && (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
      half* vg = scratch<half>("fatt.qkvg", (rows + 128) * 2 * Wp);
      if (C == 256 && Wp == 256 && sm::on(rows)) {
        // a few rows: the gate applied in the value-and-gate kernel (a tile holds a channel's value and gate), the
        // output projection over the weight's columns, then the transition's LayerNorm - where outLn16K streamed the
        // 128 KB weight through each 16-row block in eight stages
        const std::string key = A + "#" + std::to_string(blk);
        sm::smallGemm<256, half, sm::SM_GATE>(xn, rows, nullptr, nullptr, sm::tiledVg(key + "/vgt", attnVgWeight(w, C), C, Wp),
                                              w.qkvgBias + 2 * Wp, 2 * Wp, vg);
        sm::smallGemm<256, half, sm::SM_ADD>(vg, rows, nullptr, nullptr, sm::tiled(key + "/out", w.out, Wp, C),
                                             P(A + "/attention/output_b", blk), C, m16);
        half* xt = scratch<half>(sm::SM_TR_LN, rows * C);
        layerNormVK<256, B16, half><<<lnVGrid(rows), 256, 0, STREAM>>>(m16, xt, rows, P(ln + "/scale", blk), P(ln + "/offset", blk));
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, rows };
        return;
      }
      ltGemm(xn, attnVgWeight(w, C), vg, true, rows, C, 2 * Wp, w.qkvgBias + 2 * Wp, false, 0.f);
      B16* xt = scratch<B16>(TR_LN, rows * C);
      outLn256<B16, B16, B16, true>((const B16*)vg, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C),
                                    P(A + "/attention/output_b", blk), m16, P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
      EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
      return;
    }
    half* qkvg = scratch<half>("fatt.qkvg", (rows + 128) * 4 * Wp);
    msaQkvg16(xn, w.qkvg, qkvg, rows, C, 4 * Wp, w.qkvgBias);
    if (!t.msaOnes) {
      float* m = scratch<float>(AF2_TIGHT ? "fcol.mask" : "mask.colMsa", rows);
      if (AF2_TIGHT || blk == 0) swap01(msaMask, m, rowsN, L, 1);
      const half* zbias = zeroBias(w.H, rowsN, stride);
      half* oh = scratch<half>("fatt.o", rows * Wp);
      flashGridStrided(qkvg, zbias, stride, m, oh, rowsN, w.H, w.Dp, L, 1.f / sqrtf((float)w.D),
                       (size_t)4 * Wp, (size_t)L * 4 * Wp, (size_t)Wp, (size_t)L * Wp);
      if (BF && C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM) && (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
        B16* xt = scratch<B16>(TR_LN, rows * C);
        outLn256<B16, B16, half>(oh, w.out, P(A + "/attention/output_b", blk), m16,
                                 P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
        return;
      }
      ltGemm(oh, msaWeight<B16>(w.out, (size_t)Wp * C), m16, !BF, rows, Wp, C, P(A + "/attention/output_b", blk), false, 1.f, 0, 0, BF);
      return;
    }
    B16* o = scratch<B16>("fatt.o16", rows * Wp);
    msaFlash<true>(qkvg, nullptr, stride, o, rowsN, w.H, L, 1.f / sqrtf((float)w.D),
                                                     (size_t)4 * Wp, (size_t)L * 4 * Wp, (size_t)Wp, (size_t)L * Wp);
    cp16O = o;
    }
    B16* o = cp16O;
    // ...and its output projection writes the MSA transition's LayerNorm'd rows (outln.cuh), where room allows them whole
    if (BF && C == oln::C && Wp == oln::C && fitsSmem(oln::SMEM) && (!AF2_TIGHT || roomFor(rows * C * 2, { TR_LN }))) {
#if LF_AF2_COLTR90
      if constexpr (BF) if (coltr90::run<false>(o, w.out, P(A + "/attention/output_b", blk), m16, live, S + "msa_transition", blk)) {
        transitionDone = true;
        return;
      }
#endif
      if (msatr90_3wg::on() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && live > 2048) {
        half* xt = scratch<half>(TR_LN, rows * C);
        outLn256<B16, half>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(A + "/attention/output_b", blk), m16,
                            P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
        EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live, false, true };
        return;
      }
      B16* xt = scratch<B16>(TR_LN, rows * C);
      outLn256<B16, B16>(o, (const B16*)msaWeight<B16>(w.out, (size_t)Wp * C), P(A + "/attention/output_b", blk), m16,
                         P(ln + "/scale", blk), P(ln + "/offset", blk), xt, live);
      EMITTED_LN = EmittedLn{ ln, blk, msa, xt, live };
      return;
    }
    ltGemm(o, msaWeight<B16>(w.out, (size_t)Wp * C), m16, !BF, rows, Wp, C, P(A + "/attention/output_b", blk), false, 1.f, 0, 0, BF);
    });
    return transitionDone;
  }
  if (FAST) {
    const float* mt = nullptr;
    if (!t.msaOnes) {
      float* m = scratch<float>(AF2_TIGHT ? "fcol.mask" : "mask.colMsa", rows);
      if (AF2_TIGHT || blk == 0) swap01(msaMask, m, rowsN, L, 1);
      mt = m;
    }
    half* xn = scratch<half>("fcol.xn", rows * C);
    layerNormH(msa, xn, rows, C, A + "/query_norm", blk);
    attentionCoreAcross(xn, L, rowsN, C, A + "/attention", blk, nullptr, msa, mt);
    return false;
  }
  float* tr = scratch<float>("col.tr", rows * C);
  float* mt = nullptr;                          // an all-ones mask is skipped (it adds zero), and never transposed
  swap01(msa, tr, rowsN, L, C);                 // [L, N, C]
  if (!(msa == t.msa ? t.msaOnes : t.extraOnes)) { mt = scratch<float>("col.mask", rows); swap01(msaMask, mt, rowsN, L, 1); }
  float* xn = scratch<float>("col.xn", rows * C);
  layerNorm(tr, xn, rows, C, A + "/query_norm", blk);
  float* out = scratch<float>("col.out", rows * C);
  gatedAttention(xn, L, rowsN, C, A + "/attention", blk, H, D, mt, nullptr, out, msa, L, rowsN);
  return false;
}
#else
;
#endif

LF_ONCE_AF2E void msaColumnGlobalAttention(Trunk& t, const std::string& S, int blk, float* msa, int rowsN, int C,
                                     const float* msaMask)
#if LF_BODY_AF2E
{
  int L = t.L; size_t rows = (size_t)rowsN * L;
  std::string A = S + "msa_column_global_attention";
  int H = (int)dimW(A + "/attention/query_w", 2), D = (int)dimW(A + "/attention/query_w", 3), Wd = H * D;
  // --fast at the extra stack's shape: fused, in the MSA's own layout (globalattn.cuh / extra_msa90.h)
  if (FAST && C == ga::C && H == ga::H && D == ga::D) {
    if (extra90::EXTRA16 && msa == t.extra16) {
      extra90::globalAttentionBf16(reinterpret_cast<__nv_bfloat16*>(msa), msaMask, L, rowsN, A, blk);
      return;
    }
    globalAttentionFused(msa, msaMask, L, rowsN, A, blk);
    return;
  }
  float* tr = scratch<float>("gcol.tr", rows * C); float* xn = scratch<float>("gcol.xn", rows * C);
  float* mt = scratch<float>("gcol.mask", rows);
  swap01(msa, tr, rowsN, L, C);
  swap01(msaMask, mt, rowsN, L, 1);
  layerNorm(tr, xn, rows, C, A + "/query_norm", blk);
  float* avg = scratch<float>("gcol.avg", (size_t)L * Wd);
  size_t smem = (size_t)(C + Wd + H * rowsN + 2 * rowsN * D) * 4;
  if ((fitsSmem(smem) && smem <= 160 * 1024) || H != 8 || D != 8) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((globalAttentionK), std::min<size_t>(160 * 1024, smemLimit())); attr = true; }
    if (!fitsSmem(smem) || smem > 160 * 1024) { fprintf(stderr, "global attention: %d sequences do not fit one block\n", rowsN); lfExit(1); }
    globalAttentionK<<<L, 256, smem, STREAM>>>(xn, mt, P(A + "/attention/query_w", blk), P(A + "/attention/key_w", blk),
                                               P(A + "/attention/value_w", blk), avg, rowsN, C, H, D);
  } else {     // more rows than one block holds: the streamed form
    globalAttentionStreamK<8, 8><<<L, 256, (size_t)(C + Wd + 8 * H * (D + 2)) * 4, STREAM>>>(
      xn, mt, P(A + "/attention/query_w", blk), P(A + "/attention/key_w", blk), P(A + "/attention/value_w", blk), avg, rowsN, C);
  }
  float* gate = scratch<float>("gcol.gate", rows * Wd);
  gemm(xn, P(A + "/attention/gating_w", blk), gate, rows, C, Wd);
  float* gated = scratch<float>("gcol.gated", rows * Wd);
  globalGateK<<<blocks((Wd & 3) == 0 ? rows * (size_t)(Wd >> 2) : rows * Wd), 256, 0, STREAM>>>(avg, gate, gated, L, rowsN, Wd, P(A + "/attention/gating_b", blk));
  float* out = scratch<float>("gcol.out", rows * C);
  gemm(gated, P(A + "/attention/output_w", blk), out, rows, Wd, C);
  addBiasSwapInto(msa, out, P(A + "/attention/output_b", blk), rowsN, L, C, true);
}
#else
;
#endif


// a transition's rows at a time where its widened rows are written: ~128 MB of them
inline size_t transitionChunk(int I) { return std::max<size_t>(32768, ((size_t)128 << 20) / (2 * (size_t)(I + 8))); }
#include "af2msatr12host.cuh" // (Blackwell: single-pass TMA C=256 ReLU+bias MSA transition, LF_AF2_MSATR12)
#include "af2pairtr12host.cuh" // (Blackwell: register-direct TMA C=128 ReLU+bias pair transition, LF_AF2_PAIRTR12)
LF_ONCE_AF2E void transition(float* x, size_t rows, int C, const std::string& T, int blk)
#if LF_BODY_AF2E
{
  int I = (int)dimW(T + "/transition1/weights", blk < 0 ? 1 : 2);     // 4C in the stacks, 2C in the template's
  if (FAST && extra90::EXTRA16 && C == 64 && I == 256 && T.find("extra_msa_stack") != std::string::npos) {
    extra90::tu_extraTransBf16(reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(x), rows,
                               P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                               PH(T + "/transition1/weights", blk), P(T + "/transition1/bias", blk),
                               PH(T + "/transition2/weights", blk), P(T + "/transition2/bias", blk), STREAM);
    return;
  }
  // at 128 channels (the pair stacks) af3's fused transition, its ReLU-with-bias form: the LayerNorm'd
  // rows and the widened ones never written
  // ...and on an FP8 card its e4m3 form (fp8pair.cuh), the f16 one where that does not apply
#if LF_TC5_AF2_TRANS && defined(LF_FLASH90_LINKED)
  if (FAST && PAIR16 && !LF_PAIR_FP16 && C == 128 && I == 512 &&
      tc5af2tr::runPair(T + "#" + std::to_string(blk), reinterpret_cast<__nv_bfloat16*>(x), rows,
                        P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                        PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                        P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
#endif
#if LF_AF2_PAIRTR12
  if (FAST && C == 128 &&
      af2pairtr12::run(T + "#" + std::to_string(blk), x, rows, C, I,
                       P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                       PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                       P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
#endif
  if (FAST && C == 128 && f8p::transition8(T + "#" + std::to_string(blk), x, rows, C, I, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                                           PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                                           P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
  // (a Hopper card, the bf16 pair: af3's trans90.cuh in its ReLU form, NEON's port)
  if (FAST && tr90::runRelu(PAIR16, x, rows, C, I, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                            PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                            P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
  if (FAST && transitionSets<true>(x, rows, C, I, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                             PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                             P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
  if (FAST && fusedTransitionRaw<true>(x, rows, C, I, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                                       PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                                       P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
    return;
  needF32Pair("af2 transition (unfused)");     // (PAIR16 is set only around the pair's own updates)
  if (FAST) {
    // in row chunks of ~128 MB of the widened rows (the whole widened tensor was 1.26 GB of a pair track
    // at 783 residues; a chunk of 2^15+ rows keeps the GEMMs as fast)
    // (at 256 channels - the MSA stacks - the LayerNorm and the widening as one kernel was measured and is
    // slower: af3's transitionUpK in a ReLU-with-bias form, writing these augmented rows, 182.8 ms
    // over 5CAJ's 576 calls against 117.8 for the LN plus this GEMM it replaced, and 181.6 at two tiles a
    // warp. At 256 channels its m16-a-warp MMAs read each weight fragment for one MMA; cuBLAS does better.)
    size_t chunk = std::min(rows, transitionChunk(I));
#if LF_TC5_AF2_TRANS && defined(LF_FLASH90_LINKED)
    if (MSA16 && !MSA16_HALF && C == 256 && I == 1024 && !sm::on(rows) && tc5af2tr::ready()) {
      const bool hasEmittedBf16 = !f8m::on() && EMITTED_LN.ln == (T + "/input_layer_norm") &&
                                  EMITTED_LN.blk == blk && EMITTED_LN.msa == x && EMITTED_LN.rows == rows &&
                                  EMITTED_LN.xn != nullptr;
      if (!hasEmittedBf16 &&
          tc5af2tr::runMsa(T + "#" + std::to_string(blk), reinterpret_cast<__nv_bfloat16*>(x), nullptr, rows,
                           P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                           PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                           P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk))) {
        (void)takeEmittedLn(T + "/input_layer_norm", blk, x, rows);
        return;
      }
    }
#endif
    // (on sm_12x the MSA16 stack's MSA transition in one kernel, af3's fusedTransitionSplit256: 2.41 -> 2.00 ms a
    // call at 1,000 residues x 508 rows on an RTX PRO 6000; slower on an A100, which keeps the two GEMMs below)
    // (the FP8 tensor cores' one-kernel form first, fp8msa.cuh: take the emitted e4m3 LN once so Hopper msatr90f8 /
    // the cuBLASLt fallback below still receives it when transition256 declines)
    const bool msa16F8 = MSA16 && !MSA16_HALF && C == 256 && I == 4 * C && f8m::on();
    const f8m::F8* emittedF8 = msa16F8 ? (const f8m::F8*)takeEmittedLn(T + "/input_layer_norm", blk, x, rows) : nullptr;
#if LF_AF2_MSATR12 && defined(LF_FLASH90_LINKED)
    if (msa16F8 &&
        af2tr12::run(T + "#" + std::to_string(blk), x, emittedF8, rows, I,
                     P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                     PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                     P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
      return;
#endif
#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
    if (msa16F8 &&
        af2_msa_ada::runTransition(T + "#" + std::to_string(blk), x, emittedF8, rows, I,
                                   P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                                   PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                                   P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
      return;
#endif
    if (msa16F8 &&
        f8m::transition256(T + "#" + std::to_string(blk), x, emittedF8, rows, I,
                           P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                           PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                           P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
      return;
    if (MSA16 && !MSA16_HALF && C == 256 && I == 4 * C && ccMajor() == 12 &&
        fusedTransitionSplit256(x, rows, I, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                                PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                                P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
      return;
    if (MSA16 && C == 256 && I == 4 * C) {     // (the MSA16 stack's MSA: every GEMM bf16 - or f16 - the residual in place)
      withMsa16([&](auto tag) {
      using B16 = decltype(tag);
      constexpr bool BF = std::is_same_v<B16, __nv_bfloat16>;
      B16* x16 = reinterpret_cast<B16*>(x);
      // the FP8 tensor cores' form (fp8msa.cuh): both layers e4m3 x e4m3, the intermediate e4m3 at MID_SCALE, the residual bf16
      if constexpr (BF) if (f8m::on()) {
        using f8m::F8;
        const F8* emitted = emittedF8;
        const f8m::W& w1 = f8m::weight(T + "#" + std::to_string(blk) + "/w1", PH(T + "/transition1/weights", blk), C, I);
        const f8m::W& w2 = f8m::weight(T + "#" + std::to_string(blk) + "/w2", PH(T + "/transition2/weights", blk), I, C);
        if (msatr90_3wg::runE8(reinterpret_cast<__nv_bfloat16*>(x16), emitted, rows,
                               T + "#" + std::to_string(blk),
                               PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                               P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
          return;
        if (msatr90f8::run(reinterpret_cast<__nv_bfloat16*>(x16), emitted, rows, w1, w2,
                           P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
          return;
        F8* xh8 = scratch<F8>("ftr.xn8", chunk * C);
        F8* mid8 = scratch<F8>("ftr.mid8", chunk * (size_t)I * 2);     // (twice its size: an e4m3 output's unread 16-bit C layout)
        const float* b1 = f8m::scaledBias(P(T + "/transition1/bias", blk), I, f8m::MID_SCALE);
        for (size_t r0 = 0; r0 < rows; r0 += chunk) {
          size_t r = std::min(chunk, rows - r0);
          const F8* xin = emitted ? emitted + r0 * C : xh8;
          if (!emitted)
            layerNormVK<256, B16, F8><<<lnVGrid(r), 256, 0, STREAM>>>(x16 + r0 * C, xh8, r, P(T + "/input_layer_norm/scale", blk),
                                                                             P(T + "/input_layer_norm/offset", blk), f8m::XN_SCALE);
          // mid8 = MID_SCALE ReLU(LN(x) W1 + b1): alpha carries MID_SCALE / XN_SCALE and the bias MID_SCALE
          f8m::gemm(xin, w1, mid8, CUDA_R_8F_E4M3, r, C, I, b1, true, 0.f, f8m::MID_SCALE / f8m::XN_SCALE);
          f8m::gemm(mid8, w2, x16 + r0 * C, CUDA_R_16BF, r, I, C, P(T + "/transition2/bias", blk), false, 1.f, 1.f / f8m::MID_SCALE);
        }
        return;
      }
      if constexpr (BF) {
        if (I == 1024 && sm::on(rows)) {
          // a single sequence's rows: two kernels over the weights' columns (smallmsa.cuh), the LayerNorm in the first
          // where no kernel before emitted it, the bias and ReLU in it, the second's bias and the residual in the second
          const void* emitted = takeEmittedLn(T + "/input_layer_norm", blk, x, rows);
          const bool emittedHalf = emitted && emitted == (const void*)scratch<half>(sm::SM_TR_LN, rows * C);
          half* h = scratch<half>("ftr.smh", rows * (size_t)I);
          const std::string key = T + "#" + std::to_string(blk);
          const half* w1 = sm::tiled(key + "/w1", PH(T + "/transition1/weights", blk), C, I);
          if (emittedHalf) sm::smallGemm<256, half, sm::SM_RELU>((const half*)emitted, rows, nullptr, nullptr, w1, P(T + "/transition1/bias", blk), I, h);
          else if (emitted) sm::smallGemm<256, B16, sm::SM_RELU>((const B16*)emitted, rows, nullptr, nullptr, w1, P(T + "/transition1/bias", blk), I, h);
          else sm::smallGemm<256, B16, sm::SM_RELU>(x16, rows, P(T + "/input_layer_norm/scale", blk), P(T + "/input_layer_norm/offset", blk),
                                                   w1, P(T + "/transition1/bias", blk), I, h);
          sm::smallGemm<1024, half, sm::SM_ADD>(h, rows, nullptr, nullptr, sm::tiled(key + "/w2", PH(T + "/transition2/weights", blk), I, C),
                                                P(T + "/transition2/bias", blk), C, x16);
          return;
        }
      }
      bool emittedHalf = false;
      const void* emittedPtr = takeEmittedLn(T + "/input_layer_norm", blk, x, rows, nullptr, &emittedHalf);
      // (a Hopper card --approx: 3-WG F16 transition from emitted half rows, msatr90_3wg.h)
      if constexpr (BF) {
        if (emittedHalf && msatr90_3wg::runF16(reinterpret_cast<__nv_bfloat16*>(x16), reinterpret_cast<const half*>(emittedPtr), rows,
                                               PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                                               P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
          return;
      }
      const B16* emitted = emittedHalf ? nullptr : (const B16*)emittedPtr;
      // (a Hopper card: the whole transition in one kernel from the emitted rows, msatr90.cuh)
      if constexpr (BF) {
        if (msatr90::run(reinterpret_cast<__nv_bfloat16*>(x16), reinterpret_cast<const __nv_bfloat16*>(emitted), rows, PH(T + "/transition1/weights", blk), PH(T + "/transition2/weights", blk),
                         P(T + "/transition1/bias", blk), P(T + "/transition2/bias", blk)))
          return;
      }
      B16* xh = scratch<B16>("ftr.xn16", chunk * C);
      B16* mh;
      if constexpr (BF) mh = augmentedInputBf16("ftr.mid16" + std::to_string(I), chunk, I);
      else mh = augmentedInput("ftr.mid16h" + std::to_string(I), chunk, I);
      const void* w1 = msaWeight<B16>(PH(T + "/transition1/weights", blk), (size_t)C * I);
      const void* w2 = msaWeight<B16>(augmentedWeight(T + "/transition2/weights", blk, P(T + "/transition2/bias", blk), I, C), (size_t)(I + 8) * C);
      for (size_t r0 = 0; r0 < rows; r0 += chunk) {
        size_t r = std::min(chunk, rows - r0);
        const B16* xin = emitted ? emitted + r0 * C : xh;
        if (!emitted)
          layerNormVK<256, B16, B16><<<lnVGrid(r), 256, 0, STREAM>>>(x16 + r0 * C, xh, r, P(T + "/input_layer_norm/scale", blk),
                                                                                P(T + "/input_layer_norm/offset", blk));
        ltGemm(xin, w1, mh, !BF, r, C, I, P(T + "/transition1/bias", blk), true, 0.f, 0, I + 8, BF);
        ltGemm(mh, w2, x16 + r0 * C, !BF, r, I + 8, C, nullptr, false, 1.f, 0, 0, BF);
      }
      });
      return;
    }
    half* xh = scratch<half>("ftr.xn", chunk * C);
    half* mh = augmentedInput("ftr.mid" + std::to_string(I), chunk, I);     // [rows, I+8], a 1 at column I
    const half* w2 = augmentedWeight(T + "/transition2/weights", blk, P(T + "/transition2/bias", blk), I, C);
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
      size_t r = std::min(chunk, rows - r0);
      layerNormH(x + r0 * C, xh, r, C, T + "/input_layer_norm", blk);
      ltGemm(xh, PH(T + "/transition1/weights", blk), mh, true, r, C, I, P(T + "/transition1/bias", blk), true, 0.f, 0, I + 8);
      // the second layer's bias carried by the product (its epilogue with a residual add ran as a second
      // kernel over the whole MSA): the 1 at column I picks up the bias row of the augmented weight
      ltGemm(mh, w2, x + r0 * C, false, r, I + 8, C, nullptr, false, 1.f);
    }
    return;
  }
  float* xn = scratch<float>("tr.xn", rows * C);
  float* mid = scratch<float>("tr.mid", rows * I);
  float* out = scratch<float>("tr.out", rows * C);
  layerNorm(x, xn, rows, C, T + "/input_layer_norm", blk);
  linearB(xn, T + "/transition1", blk, mid, rows, C, I, true);
  gemm(mid, P(T + "/transition2/weights", blk), out, rows, I, C);
  addBiasSwapInto(x, out, P(T + "/transition2/bias", blk), (int)rows, 1, C, false);
}
#else
;
#endif

// lt [s][i][c] -> [i][c][s], the left operand of the shallow form's contraction
__global__ void opmLeftToICS(const half* lt, half* out, int S, int L, int O, float scale = 1.f)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * L * O) return;
  int s = (int)(t % S); size_t r = t / S; int c = (int)(r % O); int i = (int)(r / O);
  out[t] = scale == 1.f ? lt[((size_t)s * L + i) * O + c] : __float2half(__half2float(lt[((size_t)s * L + i) * O + c]) * scale);
}
#else
;
#endif
__global__ void opmLeftToICSF32K(const float* __restrict__ lt, float* __restrict__ out, int S, int L, int O)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * L * O) return;
  int s = (int)(t % S); size_t r = t / S; int c = (int)(r % O); int i = (int)(r / O);
  out[t] = lt[((size_t)s * L + i) * O + c];
}
#else
;
#endif
// (the bias-augmented shallow OPM, sm_12x) Lt [L][K] -> [L][K+8], ones at columns K and K+1 and zeros after; and the GEMM's
// weight grown by 8 rows - the tiled bias as two f16 rows at K and K+1, zeros after - so the bias rides the GEMM itself
__global__ void opmAugLeftK(const half* Lt, half* La, int L, int K)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * (K + 8)) return;
  size_t j = t / (K + 8); int k = (int)(t % (K + 8));
  La[t] = k < K ? Lt[j * K + k] : __float2half(k == K || k == K + 1 ? 1.f : 0.f);
}
#else
;
#endif
// (two rows: the bias's f16 rounding and what that rounding left, so their f32 sum is the bias to ~2^-22)
__global__ void opmAugBiasRowsK(const float* bt, half* tail, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 8 * n) return;
  if (t < n) tail[t] = __float2half(bt[t]);
  else if (t < 2 * n) { float b = bt[t - n]; tail[t] = __float2half(b - __half2float(__float2half(b))); }
  else tail[t] = __float2half(0.f);
}
#else
;
#endif
// the output bias over a pair row's L positions, scaled: [L][C] of bias[c] * scale
__global__ void tileBiasK(const float* bias, float* out, int L, int C, float scale)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)L * C) out[t] = bias[t % C] * scale;
}
#else
;
#endif
__global__ void opmLeftToICSBf16K(const half* __restrict__ lt, __nv_bfloat16* __restrict__ La, int S, int L, int O, float scale)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int K = S * O, Ka = 4 * K + 8;
  size_t total = (size_t)L * (K + 2);
  if (t >= total) return;
  int idx = (int)(t % (K + 2)), i = (int)(t / (K + 2));
  __nv_bfloat16* row = La + (size_t)i * Ka;
  if (idx < K) {
    int s = idx % S, c = idx / S;
    float v = __half2float(__float2half(__half2float(lt[((size_t)s * L + i) * O + c]) * scale));
    __nv_bfloat16 l0 = __float2bfloat16(v);
    __nv_bfloat16 l1 = __float2bfloat16(v - __bfloat162float(l0));
    __nv_bfloat162 p = __halves2bfloat162(l0, l1);
    uint32_t u = *reinterpret_cast<uint32_t*>(&p);
    *reinterpret_cast<uint2*>(row + 4 * idx) = make_uint2(u, u);
  } else if (idx == K) {
    __nv_bfloat16 one = __float2bfloat16(1.f), zero = __float2bfloat16(0.f);
    __nv_bfloat162 p0 = __halves2bfloat162(one, one), p1 = __halves2bfloat162(one, zero);
    *reinterpret_cast<uint2*>(row + 4 * K) = make_uint2(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1));
  } else {
    *reinterpret_cast<uint2*>(row + 4 * K + 4) = make_uint2(0, 0);
  }
}
#else
;
#endif
__global__ void opmPackTbfK(const half* __restrict__ T, const float* __restrict__ ob, float scale,
                            __nv_bfloat16* __restrict__ Tbf, int K, size_t M)
#if LF_OWN(0)
{
  size_t m4 = M >> 2;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)(K + 1) * m4) return;
  size_t col4 = t % m4;
  int k = (int)(t / m4);
  size_t m = col4 << 2;
  if (k < K) {
    uint2 h4 = __ldg(reinterpret_cast<const uint2*>(T + (size_t)k * M + m));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
    __nv_bfloat162 hi0 = __floats2bfloat162_rn(f0.x, f0.y), hi1 = __floats2bfloat162_rn(f1.x, f1.y);
    float2 hi0f = __bfloat1622float2(hi0), hi1f = __bfloat1622float2(hi1);
    __nv_bfloat162 lo0 = __floats2bfloat162_rn(f0.x - hi0f.x, f0.y - hi0f.y);
    __nv_bfloat162 lo1 = __floats2bfloat162_rn(f1.x - hi1f.x, f1.y - hi1f.y);
    uint2 uHi = make_uint2(*reinterpret_cast<uint32_t*>(&hi0), *reinterpret_cast<uint32_t*>(&hi1));
    uint2 uLo = make_uint2(*reinterpret_cast<uint32_t*>(&lo0), *reinterpret_cast<uint32_t*>(&lo1));
    size_t r0 = (size_t)(4 * k) * m4 + col4;
    reinterpret_cast<uint2*>(Tbf)[r0] = uHi;
    reinterpret_cast<uint2*>(Tbf)[r0 + m4] = uHi;
    reinterpret_cast<uint2*>(Tbf)[r0 + 2 * m4] = uLo;
    reinterpret_cast<uint2*>(Tbf)[r0 + 3 * m4] = uLo;
  } else {
    float4 b4 = __ldg(reinterpret_cast<const float4*>(ob + (m & 127)));
    b4.x *= scale; b4.y *= scale; b4.z *= scale; b4.w *= scale;
    __nv_bfloat162 b0_0 = __floats2bfloat162_rn(b4.x, b4.y), b0_1 = __floats2bfloat162_rn(b4.z, b4.w);
    float2 f0_0 = __bfloat1622float2(b0_0), f0_1 = __bfloat1622float2(b0_1);
    float4 r1 = make_float4(b4.x - f0_0.x, b4.y - f0_0.y, b4.z - f0_1.x, b4.w - f0_1.y);
    __nv_bfloat162 b1_0 = __floats2bfloat162_rn(r1.x, r1.y), b1_1 = __floats2bfloat162_rn(r1.z, r1.w);
    float2 f1_0 = __bfloat1622float2(b1_0), f1_1 = __bfloat1622float2(b1_1);
    __nv_bfloat162 b2_0 = __floats2bfloat162_rn(r1.x - f1_0.x, r1.y - f1_0.y);
    __nv_bfloat162 b2_1 = __floats2bfloat162_rn(r1.z - f1_1.x, r1.w - f1_1.y);
    size_t rb = (size_t)(4 * K) * m4 + col4;
    reinterpret_cast<uint2*>(Tbf)[rb] = make_uint2(*reinterpret_cast<uint32_t*>(&b0_0), *reinterpret_cast<uint32_t*>(&b0_1));
    reinterpret_cast<uint2*>(Tbf)[rb + m4] = make_uint2(*reinterpret_cast<uint32_t*>(&b1_0), *reinterpret_cast<uint32_t*>(&b1_1));
    reinterpret_cast<uint2*>(Tbf)[rb + 2 * m4] = make_uint2(*reinterpret_cast<uint32_t*>(&b2_0), *reinterpret_cast<uint32_t*>(&b2_1));
    uint2 z = make_uint2(0, 0);
    for (int r = 3; r < 8; ++r) reinterpret_cast<uint2*>(Tbf)[rb + r * m4] = z;
  }
}
#else
;
#endif
// The outer product mean's SHALLOW form, for an alignment of few rows: the output projection folded into the
// right operand first - T[c][s][j][f] = sum_e R[s][j][e] W[c O + e][f], a batched GEMM over c (W's rows for one
// c are contiguous) - then Y[i][j][f] = sum_{c,s} L[s][i][c] T[c][s][j][f], one GEMM with K = O x S. Its work
// is n^2 S O 128 against the standard form's n^2 O^2 (S + 128): a single sequence is ~30x less, and the forms
// cross in FLOPs near S = 43 - but measured on an A100 at 500 residues, whole fold, the shallow form is faster
// to 128 rows (1991 -> 1657 ms at 4, 2071 -> 1784 at 32, 2443 -> 2317 at 128) and slower from 256 (2912 against
// 3063): the standard form's permute and its O^2-wide product are memory, not arithmetic. OPM_SHALLOW is the
// deepest alignment it takes.
inline constexpr int OPM_SHALLOW = 128;
#include "../../af3/src/tricontract.cuh"   // (bf16Gemms: past 1e10 multiply-adds a channel, the one-channel pick; fp8GemmTN)
// the deep contraction's operands transposed to [L*O][Sp], the rows contiguous (the one layout an FP8 GEMM takes), e4m3,
// the rows past rowsN zero
__global__ void opmToF8K(const half* in, __nv_fp8_e4m3* out, int rowsN, int Sp, int LO)
#if LF_OWN(0)
{
  __shared__ float tile[32][33];
  int c0 = blockIdx.x * 32, s0 = blockIdx.y * 32;
  for (int y = threadIdx.y; y < 32; y += 8) {
    int s = s0 + y, c = c0 + threadIdx.x;
    tile[y][threadIdx.x] = s < rowsN && c < LO ? __half2float(in[(size_t)s * LO + c]) : 0.f;
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    int c = c0 + y, s = s0 + threadIdx.x;
    if (c < LO && s < Sp) out[(size_t)c * Sp + s] = __nv_fp8_e4m3(tile[threadIdx.x][y]);
  }
}
#else
;
#endif
// The operands of af3's fused outer product on a Hopper card (opmfused90.cuh): [S][L * 32] -> a row a (residue, channel), Sp MSA rows long,
// the residues padded to Lp with zeros. The right one's rows in order; LEFT: eight residues' rows interleaved, as the kernel's
// 8 x 8 tiles read them (inK16Tiled's lRow). A block is one residue's 32 channels by 32 MSA rows. Times s (a power of two; e4m3, or half under 3-WG)
template <class T, bool LEFT>
__global__ void opmFusedOperandK(const half* __restrict__ in, T* __restrict__ out, int rowsN, int Sp, int L, float s)
#if LF_OWN(0)
{
  __shared__ T tile[32][34];
  const int tok = blockIdx.x, s0 = blockIdx.y * 32, x = threadIdx.x;
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int r = s0 + y;
    const half v = r < rowsN && tok < L ? in[((size_t)r * L + tok) * 32 + x] : __float2half(0.f);
    if constexpr (std::is_same_v<T, half>) tile[y][x] = (s == 1.f) ? v : __float2half(__half2float(v) * s); else tile[y][x] = T(__half2float(v) * s);
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    const size_t row = LEFT ? (size_t)(tok / 8 * 4 + (y >> 3)) * 64 + (y & 7) * 8 + (tok & 7) : (size_t)tok * 32 + y;
    out[row * Sp + s0 + x] = tile[x][y];
  }
}
#else
;
#endif
__global__ void fillFloatK(float* __restrict__ out, size_t n, float v)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = v;
}
#else
;
#endif
#include "../../af3/src/opmfused90.cuh"
#include "../../af3/src/triingemm.cuh"
#include "../../af3/src/tin90.cuh"        // (Hopper: the triangle's input kernel, with this model's biases)
// The deep form's output projection read from the contraction's product where it lies, [i][a][j][b] (f16, scaled by
// 2^-k): a block is 128 flat (i, j) rows of the i-block, the k = (a, b) chunks a apart (tgMain's strides), and the epilogue adds
// (bias + 2^k y) / (1e-3 + norm) into the pair - no permuted copy, no f32 product, no opmAddK
template <class PT>
__global__ void __launch_bounds__(128) opmOutK(const half* __restrict__ Pm, const half* __restrict__ W, const float* __restrict__ bias,
    const float* __restrict__ norm, float* __restrict__ pair, int i0, int bi, int L, float up, float invNorm = 0.f)
#if LF_OWN(5)
{
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp & 1, wn = warp >> 1;
  const size_t row0 = (size_t)blockIdx.x * 128, pp = (size_t)bi * L;
  float acc[4][8][4] = {};
  tgMain<1024>(Pm, W, row0, pp, smem, acc, 32, (size_t)L * 32, (unsigned)L);
  __syncthreads();
  constexpr int LDY = 64 + 4;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
  const int cl = (lane & 15) * 4, f = wn * 64 + cl;
  const float4 b4 = *reinterpret_cast<const float4*>(bias + f);
  const bool full = row0 + 128 <= pp;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      int c = t * 8 + 2 * tig;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[mi][t][0], acc[mi][t][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[mi][t][2], acc[mi][t][3]);
    }
    __syncwarp();
    if (full && !norm) {
      const size_t ij0 = (size_t)i0 * L + row0 + wm * 64 + mi * 16 + (lane >> 4);
      float4 a4[8], v[8];
#pragma unroll
      for (int ep = 0; ep < 8; ++ep) {
        a4[ep] = *reinterpret_cast<const float4*>(Ys + (ep * 2 + (lane >> 4)) * LDY + cl);
        v[ep] = pairLd4<PT>(pair, (ij0 + ep * 2) * 128 + f);
      }
#pragma unroll
      for (int ep = 0; ep < 8; ++ep) {
        v[ep].x += (b4.x + up * a4[ep].x) * invNorm; v[ep].y += (b4.y + up * a4[ep].y) * invNorm;
        v[ep].z += (b4.z + up * a4[ep].z) * invNorm; v[ep].w += (b4.w + up * a4[ep].w) * invNorm;
        pairSt4<PT>(pair, (ij0 + ep * 2) * 128 + f, v[ep]);
      }
    } else {
#pragma unroll
      for (int ep = 0; ep < 8; ++ep) {
        int rl = ep * 2 + (lane >> 4);
        size_t q = row0 + wm * 64 + mi * 16 + rl;
        if (q >= pp) continue;
        const size_t ij = (size_t)i0 * L + q;
        const float d = norm ? 1.f / (1e-3f + norm[ij]) : invNorm;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
        float4 v = pairLd4<PT>(pair, ij * 128 + f);
        v.x += (b4.x + up * a4.x) * d; v.y += (b4.y + up * a4.y) * d;
        v.z += (b4.z + up * a4.z) * d; v.w += (b4.w + up * a4.w) * d;
        pairSt4<PT>(pair, ij * 128 + f, v);
      }
    }
    if (mi < 3) __syncwarp();
  }
}
#else
;
#endif
#ifndef LF_OPM_LNGEMM90
#define LF_OPM_LNGEMM90 1
#endif
#ifndef LF_AF2_OPM_EMIT_MONO
#define LF_AF2_OPM_EMIT_MONO 1
#endif
#ifndef LF_AF2_OPM_SMEM_SWIZZLE
#define LF_AF2_OPM_SMEM_SWIZZLE 1
#endif
#if LF_OPM_LNGEMM90
namespace opm90 {
constexpr int C = 256, N = 64, NSL = 4, RW = 2, NST = 2, NTHR = RW * 128;
constexpr int STG = NSL * 8192;            // 32 KB per [64][256] bf16 tile
constexpr int W_B = NSL * 8192;            // 32 KB resident K-major [64][256] f16
constexpr int YS_B = 64 * 64 * 2;          // 8 KB per WG [64][64] f16
constexpr int W_O = RW * NST * STG;
constexpr int Y_O = W_O + W_B;
constexpr int F_O = Y_O + RW * YS_B;
constexpr int BAR_O = F_O + (4 * C + N) * 4;
constexpr int SMEM = BAR_O + (RW * NST + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "opm90 shared memory");

struct Params {
  CUtensorMap mp;     // [rows][256] bf16: dims {256, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;     // [64][256] f16 K-major: dims {256, 64, 1}, box {64, 64, 1}, 128B swizzle
  const float *gamma, *beta, *bias, *mask;
  const float *rowGamma, *rowBeta;
  void* emit;         // optional emitted f8.row.xn (__nv_fp8_e4m3*) or ln.row.xn (half*)
  half *out0, *out1;  // [rows][32] each
  float emitScale;
  long long rows; int tiles;
};

// Permute 16-byte chunks within each 64-element staging row. The inverse is
// identical, and uint4 transfers stay contiguous/aligned. This removes the
// 8-way f16 / 4-way e4m3 producer bank conflicts without changing any values.
template <class T>
__device__ __forceinline__ int smemCol(int row, int col) {
#if LF_AF2_OPM_SMEM_SWIZZLE
  if constexpr (sizeof(T) == 1) return col ^ (((row >> 1) & 3) << 4);
  else return col ^ ((row & 7) << 3);
#else
  return col;
#endif
}

__global__ void packOpmW90K(const half* __restrict__ wl, const half* __restrict__ wr, half* __restrict__ out)
#if LF_OWN(0)
{
  const int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 64 * 256) return;
  const int col = t >> 8, k = t & 255;
  out[t] = (col < 32) ? wl[k * 32 + col] : wr[k * 32 + (col - 32)];
}
#else
;
#endif

template <class TO_EMIT>
__global__ void __launch_bounds__(NTHR, 1) opmLnGemm90K(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sG = reinterpret_cast<float*>(smem + F_O);
  float* sB = sG + C;
  float* sRG = sB + C;
  float* sRB = sRG + C;
  float* sBias = sRB + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);
  uint64_t* wBar = full + RW * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool doEmit = (p.emit != nullptr);
  if (tid < C) {
    sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid];
    if (doEmit) { sRG[tid] = p.emitScale * p.rowGamma[tid]; sRB[tid] = p.emitScale * p.rowBeta[tid]; }
  }
  if (tid < N) sBias[tid] = p.bias ? p.bias[tid] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < RW * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, W_B);
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) tma3(su(sW) + sl * 8192, &p.mw, wBar, 64 * sl, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * RW, first = (int)blockIdx.x * RW + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) tma3(st + sl * 8192, &p.mp, full + s, 64 * sl, t * 64);
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  half* Ys = reinterpret_cast<half*>(smem + Y_O + wg * YS_B);
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t rowLd = 16u * wiw + 8u * (m & 1) + r8;
  const int rl = 16 * wiw + g;
  TO_EMIT* emitPtr = reinterpret_cast<TO_EMIT*>(p.emit);
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    const long long rA = (long long)t * 64 + rl, rB = rA + 8;
    barWait(full + s, (k >> 1) & 1);
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        sa += (bflo(x0) + bfhi(x0)) + (bflo(x2) + bfhi(x2));
        sb += (bflo(x1) + bfhi(x1)) + (bflo(x3) + bfhi(x3));
      }
    }
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    constexpr float invC = 1.f / (float)C;
    const float meanA = sa * invC, meanB = sb * invC;
    float va = 0.f, vb = 0.f;
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        float d;
        d = bflo(x0) - meanA; va = fmaf(d, d, va); d = bfhi(x0) - meanA; va = fmaf(d, d, va);
        d = bflo(x2) - meanA; va = fmaf(d, d, va); d = bfhi(x2) - meanA; va = fmaf(d, d, va);
        d = bflo(x1) - meanB; vb = fmaf(d, d, vb); d = bfhi(x1) - meanB; vb = fmaf(d, d, vb);
        d = bflo(x3) - meanB; vb = fmaf(d, d, vb); d = bfhi(x3) - meanB; vb = fmaf(d, d, vb);
      }
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA_inv = rsqrtf(va * invC + 1e-5f);
    const float rB_inv = rsqrtf(vb * invC + 1e-5f);

    float acc[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
    fenceF(acc);
    uint32_t fa[2][4][4];
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const int b = sl & 1;
      if (sl >= 2) {
        wgWait1();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) fenceR4(fa[b][ks]);
      }
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        const int k0 = sl * 64 + 16 * ks + 2 * q;
        const float nA0 = (bflo(x0) - meanA) * rA_inv, nA1 = (bfhi(x0) - meanA) * rA_inv;
        const float nA2 = (bflo(x2) - meanA) * rA_inv, nA3 = (bfhi(x2) - meanA) * rA_inv;
        const float nB0 = (bflo(x1) - meanB) * rB_inv, nB1 = (bfhi(x1) - meanB) * rB_inv;
        const float nB2 = (bflo(x3) - meanB) * rB_inv, nB3 = (bfhi(x3) - meanB) * rB_inv;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[b][ks][0] = packH(fmaf(nA0, g0.x, c0.x), fmaf(nA1, g0.y, c0.y));
        fa[b][ks][1] = packH(fmaf(nB0, g0.x, c0.x), fmaf(nB1, g0.y, c0.y));
        fa[b][ks][2] = packH(fmaf(nA2, g1.x, c1.x), fmaf(nA3, g1.y, c1.y));
        fa[b][ks][3] = packH(fmaf(nB2, g1.x, c1.x), fmaf(nB3, g1.y, c1.y));
        fenceR4(fa[b][ks]);
        if (doEmit) {
          const int kc = 16 * ks + 2 * q;
          const float2 rg0 = *reinterpret_cast<const float2*>(sRG + k0), rb0 = *reinterpret_cast<const float2*>(sRB + k0);
          const float2 rg1 = *reinterpret_cast<const float2*>(sRG + k0 + 8), rb1 = *reinterpret_cast<const float2*>(sRB + k0 + 8);
          if constexpr (std::is_same_v<TO_EMIT, __nv_fp8_e4m3>) {
            __nv_fp8_e4m3* emS = reinterpret_cast<__nv_fp8_e4m3*>(Ys) + wiw * 2048;
            const __nv_fp8x2_e4m3 eA0(make_float2(fmaf(nA0, rg0.x, rb0.x), fmaf(nA1, rg0.y, rb0.y)));
            const __nv_fp8x2_e4m3 eA1(make_float2(fmaf(nA2, rg1.x, rb1.x), fmaf(nA3, rg1.y, rb1.y)));
            const __nv_fp8x2_e4m3 eB0(make_float2(fmaf(nB0, rg0.x, rb0.x), fmaf(nB1, rg0.y, rb0.y)));
            const __nv_fp8x2_e4m3 eB1(make_float2(fmaf(nB2, rg1.x, rb1.x), fmaf(nB3, rg1.y, rb1.y)));
            *reinterpret_cast<uint16_t*>(emS + g * 64 + smemCol<TO_EMIT>(g, kc))               = *reinterpret_cast<const uint16_t*>(&eA0);
            *reinterpret_cast<uint16_t*>(emS + g * 64 + smemCol<TO_EMIT>(g, kc + 8))           = *reinterpret_cast<const uint16_t*>(&eA1);
            *reinterpret_cast<uint16_t*>(emS + (g + 8) * 64 + smemCol<TO_EMIT>(g + 8, kc))     = *reinterpret_cast<const uint16_t*>(&eB0);
            *reinterpret_cast<uint16_t*>(emS + (g + 8) * 64 + smemCol<TO_EMIT>(g + 8, kc + 8)) = *reinterpret_cast<const uint16_t*>(&eB1);
          } else {
            half* emS = Ys + wiw * 1024;
            *reinterpret_cast<uint32_t*>(emS + g * 64 + smemCol<TO_EMIT>(g, kc))               = packH(fmaf(nA0, rg0.x, rb0.x), fmaf(nA1, rg0.y, rb0.y));
            *reinterpret_cast<uint32_t*>(emS + g * 64 + smemCol<TO_EMIT>(g, kc + 8))           = packH(fmaf(nA2, rg1.x, rb1.x), fmaf(nA3, rg1.y, rb1.y));
            *reinterpret_cast<uint32_t*>(emS + (g + 8) * 64 + smemCol<TO_EMIT>(g + 8, kc))     = packH(fmaf(nB0, rg0.x, rb0.x), fmaf(nB1, rg0.y, rb0.y));
            *reinterpret_cast<uint32_t*>(emS + (g + 8) * 64 + smemCol<TO_EMIT>(g + 8, kc + 8)) = packH(fmaf(nB2, rg1.x, rb1.x), fmaf(nB3, rg1.y, rb1.y));
          }
        }
      }
      wgFence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t off = (uint32_t)(sl * 8192 + ks * 32) >> 4;
        asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
                     "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                     "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
                       "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
                       "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
                       "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
                     : "r"(fa[b][ks][0]), "r"(fa[b][ks][1]), "r"(fa[b][ks][2]), "r"(fa[b][ks][3]), "r"(wlo), "r"(whi), "r"(off));
      }
      wgCommit();
      if (doEmit) {
        __syncwarp();
        if constexpr (std::is_same_v<TO_EMIT, __nv_fp8_e4m3>) {
          const __nv_fp8_e4m3* emS = reinterpret_cast<const __nv_fp8_e4m3*>(Ys) + wiw * 2048;
          const int rl_e = lane >> 2, c_e = (lane & 3) * 16;
#pragma unroll
          for (int step = 0; step < 2; ++step) {
            const int rr = rl_e + step * 8;
            const long long row = (long long)t * 64 + wiw * 16 + rr;
            if (row < p.rows)
              *reinterpret_cast<uint4*>(emitPtr + row * 256 + sl * 64 + c_e) = *reinterpret_cast<const uint4*>(emS + rr * 64 + smemCol<TO_EMIT>(rr, c_e));
          }
        } else {
          const half* emS = Ys + wiw * 1024;
          const int rl_e = lane >> 3, c_e = (lane & 7) * 8;
#pragma unroll
          for (int step = 0; step < 4; ++step) {
            const int rr = rl_e + step * 4;
            const long long row = (long long)t * 64 + wiw * 16 + rr;
            if (row < p.rows)
              *reinterpret_cast<uint4*>(emitPtr + row * 256 + sl * 64 + c_e) = *reinterpret_cast<const uint4*>(emS + rr * 64 + smemCol<TO_EMIT>(rr, c_e));
          }
        }
        __syncwarp();
      }
    }
    if (k + NST < nIter) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) issue(k + NST);
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) fenceR4(fa[b][ks]);
    barSync(1 + wg);
    const float mA = (p.mask && rA < p.rows) ? __ldg(p.mask + rA) : 1.f;
    const float mB = (p.mask && rB < p.rows) ? __ldg(p.mask + rB) : 1.f;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int c0 = 8 * nb + 2 * q;
      const float2 bb = *reinterpret_cast<const float2*>(sBias + c0);
      half2 hA = __floats2half2_rn(acc[4 * nb] + bb.x, acc[4 * nb + 1] + bb.y);
      half2 hB = __floats2half2_rn(acc[4 * nb + 2] + bb.x, acc[4 * nb + 3] + bb.y);
      if (p.mask) {
        float2 fA = __half22float2(hA), fB = __half22float2(hB);
        hA = __floats2half2_rn(fA.x * mA, fA.y * mA);
        hB = __floats2half2_rn(fB.x * mB, fB.y * mB);
      }
      *reinterpret_cast<half2*>(Ys + rl * 64 + smemCol<half>(rl, c0)) = hA;
      *reinterpret_cast<half2*>(Ys + (rl + 8) * 64 + smemCol<half>(rl + 8, c0)) = hB;
    }
    barSync(1 + wg);
    const int r_ep = wiw * 16 + (lane >> 2), c_ep = (lane & 3) * 8;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int rr = r_ep + step * 8;
      const long long row = (long long)t * 64 + rr;
      if (row < p.rows) {
        *reinterpret_cast<uint4*>(p.out0 + row * 32 + c_ep) = *reinterpret_cast<const uint4*>(Ys + rr * 64 + smemCol<half>(rr, c_ep));
        *reinterpret_cast<uint4*>(p.out1 + row * 32 + c_ep) = *reinterpret_cast<const uint4*>(Ys + rr * 64 + smemCol<half>(rr, 32 + c_ep));
      }
    }
  }
#endif
}
#else
;
#endif

inline bool canRun(const float* msa, size_t rows) {
  static const bool hopper = hopperKernels();
  return hopper && rows >= 512 && !(rows >> 31) && rows <= ((1ULL << 40) - 1) / 512ULL && (((uintptr_t)msa & 15) == 0);
}

inline const half* packW(const half* wl, const half* wr) {
  static LF_TLS std::map<std::pair<const half*, const half*>, half*> wCache;
  static LF_TLS bool wHooked = false;
  if (!wHooked) { FORGET_HOOKS.push_back([] { wCache.clear(); }); wHooked = true; }
  auto it = wCache.find({wl, wr});
  if (it == wCache.end()) {
    half* d = wpool<half>(64 * 256);
    packOpmW90K<<<(64 * 256 + 255) / 256, 256, 0, STREAM>>>(wl, wr, d);
    pdlMarkPack();
    it = wCache.emplace(std::make_pair(wl, wr), d).first;
  }
  return it->second;
}

template <class TO_EMIT>
inline bool run(const float* msa, size_t rows, const float* s0, const float* o0,
                const half* wl, const half* wr, const float* bias,
                half* lt, half* rt, const float* mask,
                const float* rowS, const float* rowO, TO_EMIT* emit, float emitScale) {
  if (!canRun(msa, rows) || (emit && (((uintptr_t)emit & 15) != 0)) || (((uintptr_t)lt & 15) != 0) || (((uintptr_t)rt & 15) != 0)) return false;
  const half* wPacked = packW(wl, wr);
  Params p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, msa, { 256, rows, 1 }, { 512, rows * 512 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wPacked, { 256, 64, 1 }, { 512, 64 * 512 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = s0; p.beta = o0; p.bias = bias; p.mask = mask;
  p.rowGamma = rowS; p.rowBeta = rowO; p.emit = emit; p.emitScale = emitScale;
  p.out0 = lt; p.out1 = rt; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(opmLnGemm90K<TO_EMIT>, (size_t)SMEM, "opm90::opmLnGemm90K"); attr = true; }
  trunkPdlLaunch<6>(opmLnGemm90K<TO_EMIT>, dim3((unsigned)std::min((p.tiles + RW - 1) / RW, sms)), dim3(NTHR), (size_t)SMEM, p);
  return true;
}
}  // namespace opm90
#endif

inline std::pair<const half*, const float*> opmWeights(const std::string& Op, int blk, int C, int O = 32) {
  struct OpmW { const half* wt; const float* bias; };
  static LF_TLS std::map<std::pair<std::string, int>, OpmW> opmCache;
  auto it = opmCache.find({Op, blk});
  if (it == opmCache.end()) {
    half* wt = wpool<half>((size_t)C * 2 * O);
    tileColumns(PH(Op + "/left_projection/weights", blk), C, O, 0, O, 16, wt);
    tileColumns(PH(Op + "/right_projection/weights", blk), C, O, 0, O, 16, wt + (size_t)C * O);
    float* bb = wpool<float>(2 * O);
    CK(cudaMemcpyAsync(bb, P(Op + "/left_projection/bias", blk), O * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(bb + O, P(Op + "/right_projection/bias", blk), O * 4, cudaMemcpyDeviceToDevice, STREAM));
    it = opmCache.emplace(std::make_pair(Op, blk), OpmW{wt, bb}).first;
  }
  return {it->second.wt, it->second.bias};
}
// ---- a single sequence's outer product mean, its second GEMM and the add in one kernel. With one unmasked MSA row the
// update is pair[i][j] += inv * (sum_d left[i][d] T[d][j] + b), T = W right (the batched GEMM above): K is 32, so the
// work is the pair's read and write. cuBLASLt's bf16 GEMM into the bf16 pair needs both f16 operands split in two
// (K 136) to keep their bits and picks a one-stage 256 x 128 tile for it; here the f16 operands feed the MMAs as they
// are, the 16 x 128 outputs accumulate in f32 and the residual is added in f32. A block is 16 * WARPS rows i of
// one column j (the 32 x 128 weight tile T[.][j]) for JB columns in turn.
template <int WARPS, int JB>
__global__ void __launch_bounds__(WARPS * 32) opmUpdate1K(const half* __restrict__ left, const half* __restrict__ T,
    __nv_bfloat16* __restrict__ pair, const float* __restrict__ ob, float inv, int L)
#if LF_OWN(0)
{
  constexpr int C = 128, WD = 32, R = 16 * WARPS, NTH = 32 * WARPS, LDX = WD + 8, LDW = C + 8, KS = WD / 16, NT = C / 8;
  constexpr int LDY = C / 2 + 4;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem; half* Xs = Ws + WD * LDW;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  float* Ys = reinterpret_cast<float*>(Xs + R * LDX) + warp * 16 * LDY;
  const int i0 = (int)blockIdx.x * R, j0 = (int)blockIdx.y * JB;
  {
    const int r0_ = (int)threadIdx.x / (WD / 8), c0 = ((int)threadIdx.x % (WD / 8)) * 8;
#pragma unroll
    for (int it = 0; it < R * (WD / 8) / NTH; ++it) {
      int r = r0_ + it * (NTH / (WD / 8)), i = i0 + r;
      cpAsync16(Xs + r * LDX + c0, left + (size_t)(i < L ? i : 0) * WD + c0, i < L);
    }
  }
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  float4 b4[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) b4[hh] = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int jj = 0; jj < JB; ++jj) {
    const int j = j0 + jj;
    if (j >= L) break;
    if (jj) __syncthreads();
    {
      const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
      for (int it = 0; it < WD * (C / 8) / NTH; ++it) {
        int k = k0 + it * (NTH / (C / 8));
        cpAsync16(Ws + k * LDW + c0, T + ((size_t)k * L + j) * C + c0, true);
      }
    }
    cpCommit();
    uint2 pv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      int ii = i0 + warp * 16 + i * LPR + rl0;
      if (ii < L) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          pv[hh][i] = *reinterpret_cast<const uint2*>(pair + ((size_t)ii * L + j) * C + hh * (C / 2) + cl0);
      }
    }
    cpWait<0>();
    __syncthreads();
    float acc[NT][4] = {};
    uint32_t xa[KS][4], f[2][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + cl);
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        mma16816(acc[et], xa[ks], f[cur][0], f[cur][1]); mma16816(acc[et + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        int rl = i * LPR + rl0, ii = i0 + warp * 16 + rl;
        if (ii >= L) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[hh][i].x)), hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[hh][i].y));
        float4 v = make_float4(lo.x + inv * (a4.x + b4[hh].x), lo.y + inv * (a4.y + b4[hh].y), hi.x + inv * (a4.z + b4[hh].z), hi.y + inv * (a4.w + b4[hh].w));
        pairSt4<__nv_bfloat16>(reinterpret_cast<float*>(pair), ((size_t)ii * L + j) * C + hh * (C / 2) + cl0, v);
      }
      __syncwarp();
    }
  }
}
#else
;
#endif
template <int WARPS, int JB> constexpr size_t opmUpdate1Smem() { return (size_t)32 * 136 * 2 + (size_t)16 * WARPS * 40 * 2 + (size_t)WARPS * 16 * 68 * 4; }
constexpr int OPM1_WARPS = 4, OPM1_JB = 1;   // (2 or 4 warps and 1, 2 or 4 columns a block: level at 68, 261 and 522 residues)
#include "af2opm12host.cuh"  // (Blackwell: single-kernel fused MXFP8 deep OPM, 128 < S <= 1024, LF_AF2_OPM12)
#include "tc5af2opm_host.cuh"  // (B200 sm_100a: fused FP8 deep OPM, LF_TC5_AF2_OPM)
#include "af2_opm_ada_host.cuh"  // (Ada sm_89: single-kernel fused FP8 deep OPM, S > 128, LF_AF2_OPM_ADA)

LF_ONCE_AF2E void outerProductMean(Trunk& t, const std::string& S, int blk, const float* msa, int rowsN, int C,
                             const float* msaMask, bool last = true)
#if LF_BODY_AF2E
{
  int L = t.L; size_t rows = (size_t)rowsN * L; const int O = 32;
  std::string Op = S + "outer_product_mean";
  const bool isMsa = (msa == t.msa || msa == t.msa16);
  if (!isMsa && t.extraZeros) {
    WITH_PAIR_T(opmZeroMask128K<PT><<<blocks((size_t)L * L * 32), 256, 0, STREAM>>>(t.pair, P(Op + "/output_b", blk), (size_t)L * L));
    return;
  }
  if (FAST) {
    bool ones = isMsa ? t.msaOnes : t.extraOnes;
    if (C != 256 && C != 64) { fprintf(stderr, "outer product mean: %d MSA channels (AlphaFold 2's are 256 and 64)\n", C); lfExit(1); }
    const float *s0 = P(Op + "/layer_norm_input/scale", blk), *o0 = P(Op + "/layer_norm_input/offset", blk);
    const float* msk = ones ? nullptr : msaMask;
    const float one = 1.f, zero = 0.f;
    float* norm = nullptr;
    if (!ones) {
      if (AF2_TIGHT) {
        norm = scratch<float>("fopm.norm", (size_t)L * L);     // (its operands' family, so never in one of their slots)
        CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, rowsN, &one, msaMask, L, msaMask, L, &zero, norm, L));
      } else {
        norm = scratch<float>(isMsa ? "mask.normMsa" : "mask.normExtra", (size_t)L * L);
        if (blk == 0) CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, rowsN, &one, msaMask, L, msaMask, L, &zero, norm, L));
      }
    }
    auto runHopperFusedOpm = [&](auto&& prepIn) -> bool {
      if (!(hopperKernels() && PAIR16 && opmFused90::canRunShape(true, L, rowsN, 64, O, 128, false, false))) return false;
      const bool e8 = fp8TriHopper(), p8 = e8 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      const bool use3Wg = opm90af2::onApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && L >= opm90af2::MIN_L;
      const int Sp = e8 ? (rowsN + 127) / 128 * 128 : (rowsN + 63) / 64 * 64;
      const int Lp = use3Wg ? ((L + 23) / 24 * 24) : ((L + 15) / 16 * 16);
      const size_t oneSz = (size_t)Lp * O * Sp;
      // (what this form itself holds counted, not the product of the form below: every block of a fold decides alike - KITE's finding)
      const size_t ask = oneSz * 2 * (e8 ? 1 : 2) + (norm ? 0 : (size_t)L * L * 4);
      if (!(e8 ? (norm ? roomFor(ask, {"fopm.fl8", "fopm.fr8"}) : roomFor(ask, {"fopm.fl8", "fopm.fr8", "fopm.count"}))
               : (norm ? roomFor(ask, {"fopm.fl16", "fopm.fr16"}) : roomFor(ask, {"fopm.fl16", "fopm.fr16", "fopm.count"}))))
        return false;
      const float* nm = norm;
      if (!nm) {
        float* c = scratch<float>("fopm.count", (size_t)L * L);
        fillFloatK<<<blocks((size_t)L * L), 256, 0, STREAM>>>(c, (size_t)L * L, (float)rowsN);
        nm = c;
      }
      int k = 0; while ((64 << k) < rowsN) ++k;
      const float down = ldexpf(1.f, -k), up = ldexpf(1.f, k);
      const half* wo = PH(Op + "/output_w", blk); const float* ob = P(Op + "/output_b", blk);
      if (e8) {
        constexpr float P8 = 0.125f;      // (the product's scale into e4m3)
        float scL8 = 8.f, scR8 = 8.f;
        if (use3Wg) {
          if (rowsN > 1024) { scL8 = 1.f; scR8 = 0.5f; }
          else if (rowsN > 128) { scL8 = 1.f; scR8 = 1.f; }
          else { scL8 = 2.f; scR8 = 2.f; }
        }
        using F8 = __nv_fp8_e4m3;
        F8* l8 = scratch<F8>("fopm.fl8", oneSz); F8* r8 = scratch<F8>("fopm.fr8", oneSz);
        prepIn(l8, r8, true, Lp, Sp, scL8, scR8);
        const uint8_t *lu = reinterpret_cast<const uint8_t*>(l8), *ru = reinterpret_cast<const uint8_t*>(r8);
        if (p8) {
          fl90::PV_HACC_USED = true;
          if (use3Wg) {
            const msa90::W8Hacc& w8h = msa90::weightHacc(Op + "#" + std::to_string(blk) + "/output_w_hacc", wo, O * O, 128);
            opm90af2::tu_runOpm8_3WgP8(lu, ru, reinterpret_cast<const uint8_t*>(w8h.wt), ob, nm, t.pair, L, Sp,
                                       down * 0.5f * P8 / (scL8 * scR8), up * 2.f / P8 * w8h.inv, STREAM, fl90::pvOvfDev());
          } else {
            const f8m::W& w8 = f8m::weight(Op + "#" + std::to_string(blk) + "/output_w", wo, O * O, 128);
            // (2^-k holds the sum at 32 rows' size here, half the 16-bit form's: the product is e4m3)
            opmFused90::tu_runFused8P8(lu, ru, reinterpret_cast<const uint8_t*>(w8.wt), ob, nm, t.pair, L, Sp, down * 0.5f * P8 / (scL8 * scR8),
                                       up * 2.f / P8 * w8.inv, false, STREAM, pdlUse(), fl90::pvOvfDev());
          }
        } else {
          opmFused90::tu_runFused8(lu, ru, ptc::kMajor(wo, O * O, 128), ob, nm, t.pair, L, Sp, down / (scL8 * scR8), up, false, STREAM, pdlUse());
        }
      } else {
        half* l16 = scratch<half>("fopm.fl16", oneSz); half* r16 = scratch<half>("fopm.fr16", oneSz);
        if (use3Wg) {
          const int shift3 = (rowsN > 32) ? (int)std::ceil(std::log2((double)rowsN / 32)) : 0;
          const int shL = shift3 / 2, shR = shift3 - shL;
          const float scL = ldexpf(1.f, -shL), scR = ldexpf(1.f, -shR);
          const float dn3 = ldexpf(1.f, -shift3), up3 = ldexpf(1.f, shift3);
          prepIn(l16, r16, false, Lp, Sp, scL, scR);
          fl90::PV_HACC_USED = true;
          opm90af2::tu_runOpm16_3WgAf2(l16, r16, ptc::kMajor(wo, O * O, 128), ob, nm, t.pair, L, Sp,
                                       dn3, up3, STREAM, fl90::pvOvfDev());
        } else {
          prepIn(l16, r16, false, Lp, Sp, 1.f, 1.f);
          opmFused90::tu_runFused(l16, r16, ptc::kMajor(wo, O * O, 128), ob, nm, t.pair, L, Sp, down, up, false, STREAM, pdlUse());
        }
      }
      return true;
    };
    // Extra MSA (C=64) on Hopper: fused LN + left/right projection + transpose directly into Lt/Rt (eliminates fopm.left/right round-trip).
    if (!isMsa && C == 64 && rowsN > OPM_SHALLOW && opm90af2::onApprox() && L >= opm90af2::MIN_L) {
      if (runHopperFusedOpm([&](void* Lt, void* Rt, bool outE8, int Lp, int Sp, float scL, float scR) {
            opm90af2::tu_runOpmIn64(msa, extra90::EXTRA16 && msa == t.extra16, s0, o0,
                                    PH(Op + "/left_projection/weights", blk), PH(Op + "/right_projection/weights", blk),
                                    P(Op + "/left_projection/bias", blk), P(Op + "/right_projection/bias", blk),
                                    msk, Lt, Rt, rowsN, Sp, L, Lp, outE8, scL, scR, STREAM);
          }))
        return;
    }
    half* lt = scratch<half>("fopm.left", rows * O); half* rt = scratch<half>("fopm.right", rows * O);
    // the LayerNorm and both projections in one pass over the MSA (lnGemm): the LN'd MSA never written, read twice -
    // 5CAJ with its 7,907-row alignment 1382 -> 1354 ms of GPU a fold, 0.014 A. (The same kernel for the row
    // attention's q/k/v/gate, 1024 columns, loses - 130 ms against the LN's 31 and cuBLAS's 80: its two-tile warps
    // reach ~100 TFLOP/s where cuBLAS reaches 167, the transition's note below found the same)
    auto ow = opmWeights(Op, blk, C, O);
    if (MSA16 && msa == t.msa16) {
      bool opm90Done = false;
#if LF_OPM_LNGEMM90
      if (!MSA16_HALF && C == 256 && O == 32 && opm90::canRun(msa, rows)) {
        const std::string rowLn = S + "msa_row_attention_with_pair_bias/query_norm";
        const int emitBlk = t.opmFirst ? blk : (blk + 1);
        const bool monoNext = LF_AF2_OPM_EMIT_MONO && !last && !AF2_TIGHT &&
                              S.find("extra_msa_stack") == std::string::npos &&
                              blk + 1 < (int)dimW(rowLn + "/scale", 0);
        const bool canEmit = (t.opmFirst && S.find("extra_msa_stack") == std::string::npos) || monoNext;
        if (f8m::on()) {
          using f8m::F8;
          const bool rowE8 = msa90::on() && msa90::haccOk() && t.msaOnes && fl90::use(L, rowsN) && rowsN >= msa90::MIN_ROWS && rows > 2048;   // (it norms them itself)
          const bool doEmit = canEmit && !rowE8 && (!AF2_TIGHT || roomFor(rows * 256, { F8_ROW_LN }));
          F8* xn8 = doEmit ? scratch<F8>(F8_ROW_LN, rows * 256) : nullptr;
          opm90Done = opm90::run<F8>(msa, rows, s0, o0,
                                     PH(Op + "/left_projection/weights", blk), PH(Op + "/right_projection/weights", blk), ow.second,
                                     lt, rt, msk, doEmit ? P(rowLn + "/scale", emitBlk) : nullptr, doEmit ? P(rowLn + "/offset", emitBlk) : nullptr,
                                     xn8, f8m::XN_SCALE);
          if (opm90Done && doEmit) EMITTED_LN = EmittedLn{ rowLn, emitBlk, msa, xn8, rows };
        } else {
          const bool doEmit = canEmit && (!AF2_TIGHT || roomFor(rows * 256 * 2, { ROW_LN }));
          half* xn = doEmit ? scratch<half>(ROW_LN, rows * 256) : nullptr;
          opm90Done = opm90::run<half>(msa, rows, s0, o0,
                                       PH(Op + "/left_projection/weights", blk), PH(Op + "/right_projection/weights", blk), ow.second,
                                       lt, rt, msk, doEmit ? P(rowLn + "/scale", emitBlk) : nullptr, doEmit ? P(rowLn + "/offset", emitBlk) : nullptr,
                                       xn, 1.f);
          if (opm90Done && doEmit) EMITTED_LN = EmittedLn{ rowLn, emitBlk, msa, xn, rows };
        }
      }
#endif
      if (!opm90Done)
        withMsa16([&](auto tag) { lnGemm<256, decltype(tag)>(msa, rows, s0, o0, ow.first, ow.second, 2 * O, O, lt, rt, msk); });
    }
    else if (extra90::EXTRA16 && msa == t.extra16)
      lnGemm<64, __nv_bfloat16>(msa, rows, s0, o0, ow.first, ow.second, 2 * O, O, lt, rt, msk);
    else if (C == 256) lnGemm<256>(msa, rows, s0, o0, ow.first, ow.second, 2 * O, O, lt, rt, msk);
    else lnGemm<64>(msa, rows, s0, o0, ow.first, ow.second, 2 * O, O, lt, rt, msk);
    if (rowsN <= OPM_SHALLOW) {
      const half* W = PH(Op + "/output_w", blk);           // [O*O][128] f16
      // (8 more rows, the bias rows' - see below - on an f32 pair (!PAIR16) on sm_12x or whenever the bias vector is past
      // 2^17 elements; a bf16 pair (PAIR16) returns below via opmUpdate1K / bf16-split / addIntoPairK without using aug or
      // a cuBLASLt bias epilogue. Shorter f32-pair biases keep the cuBLASLt bias epilogue, avoiding the augmented-K overhead;
      // note aug's extra fopm.T rows below are unused when PAIR16 is true)
      const bool aug = ones && ((ccMajor() == 12 && !PAIR16) || (size_t)L * 128 > ((size_t)1 << 17));
      half* T = scratch<half>("fopm.T", (size_t)O * rows * 128 + (aug ? (size_t)8 * L * 128 : 0));
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int)rows, O, &one, W, CUDA_R_16F, 128, (long long)O * 128,
                                    rt, CUDA_R_16F, O, 0, &zero, T, CUDA_R_16F, 128, (long long)rows * 128, O,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const float inv = ones ? 1.f / (1e-3f + (float)rowsN) : 1.f;
      int K = O * rowsN;
      if (ones && PAIR16 && rowsN == 1) {
        constexpr int R1 = 16 * OPM1_WARPS;
        opmUpdate1K<OPM1_WARPS, OPM1_JB><<<dim3((unsigned)((L + R1 - 1) / R1), (unsigned)((L + OPM1_JB - 1) / OPM1_JB)), 32 * OPM1_WARPS,
                                          opmUpdate1Smem<OPM1_WARPS, OPM1_JB>(), STREAM>>>(
          lt, T, reinterpret_cast<__nv_bfloat16*>(t.pair), P(Op + "/output_b", blk), inv, L);
        return;
      }
      if (ones && PAIR16 && rowsN <= 4) {
        int Ka = 4 * K + 8;
        size_t M = (size_t)L * 128;
        if (!AF2_TIGHT || roomFor(((size_t)L * Ka + (size_t)Ka * M) * 2, { "fopm.La", "fopm.Y" })) {
          __nv_bfloat16* La = scratch<__nv_bfloat16>("fopm.La", (size_t)L * Ka);
          __nv_bfloat16* Tbf = scratch<__nv_bfloat16>("fopm.Y", (size_t)Ka * M);
          opmLeftToICSBf16K<<<blocks((size_t)L * (K + 2)), 256, 0, STREAM>>>(lt, La, rowsN, L, O, inv);
          opmPackTbfK<<<blocks((size_t)(K + 1) * (M >> 2)), 256, 0, STREAM>>>(T, P(Op + "/output_b", blk), inv, Tbf, K, M);
          ltGemm(La, Tbf, reinterpret_cast<__nv_bfloat16*>(t.pair), false, L, Ka, L * 128, nullptr, false, 1.f, 0, 0, true);
          return;
        }
      }
      half* Lt = scratch<half>("fopm.Lt", rows * O);
      // with every MSA row live the norm is rowsN at every pair, so (Y + b) / (1e-3 + norm) folds into the
      // GEMM: L scaled by the constant, the bias tiled and scaled, accumulated straight into the pair (no
      // f32 Y written and read back, no opmAddK: 1.06 s of a 2,088-residue fold)
      // The masked L >= 128 path stores the row sum in half before the
      // per-pair division. Scale the left operand by a power of two and
      // restore the sum in float before adding the unscaled output bias.
      // The scale is exact while values stay normal in half.
      float leftScale = inv, restore = 1.f;
      if (!ones && L >= 128) {
        int k = 0;
        while ((1 << k) < rowsN) ++k;  // rowsN <= OPM_SHALLOW
        leftScale = ldexpf(1.f, -k);
        restore = ldexpf(1.f, k);
      }
      opmLeftToICS<<<blocks(rows * O), 256, 0, STREAM>>>(lt, Lt, rowsN, L, O, leftScale);
      if (ones) {
        int Bi = (int)std::max<size_t>(1, std::min<size_t>(L, ((size_t)64 << 20) / ((size_t)L * 128)));
        if (PAIR16) {   // (f16 staging for L >= 128, else f32; rowsN == 1 already returned via opmUpdate1K above,
                        // so f32 staging here runs only for L < 128 — historically guarded 6MRR's 1.898 -> 2.001 A)
          const float* ob = P(Op + "/output_b", blk);
          if ((rowsN > 1 || M.meta("meta/templates", 0) > 0) && L >= 128) {
            half* Yb = scratch<half>("fopm.Y", (size_t)Bi * L * 128);
            for (int i0 = 0; i0 < L; i0 += Bi) {
              int bi = std::min(Bi, L - i0);
              ltGemm(Lt + (size_t)i0 * K, T, Yb, true, bi, K, L * 128, nullptr, false, 0.f);
              addIntoPairK<__nv_bfloat16, half><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(
                reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(t.pair) + (size_t)i0 * L * 128), Yb, (size_t)bi * L * 32 * 4, ob, inv);
            }
            return;
          }
          float* Yb = scratch<float>("fopm.Y", (size_t)Bi * L * 128);
          for (int i0 = 0; i0 < L; i0 += Bi) {
            int bi = std::min(Bi, L - i0);
            ltGemm(Lt + (size_t)i0 * K, T, Yb, false, bi, K, L * 128, nullptr, false, 0.f);
            addIntoPairK<__nv_bfloat16, float><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(
              reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(t.pair) + (size_t)i0 * L * 128), Yb, (size_t)bi * L * 128, ob, inv);
          }
          return;
        }
        float* bt = scratch<float>("fopm.btile", (size_t)L * 128);
        tileBiasK<<<blocks((size_t)L * 128), 256, 0, STREAM>>>(P(Op + "/output_b", blk), bt, L, 128, inv);
        // aug (sm_12x): the bias as the GEMM's K-th row against a column of ones, where the epilogue's L * 128-long bias
        // vector ran there as a second kernel over every chunk's output (cuBLASLt's globalKernel - on Colab's RTX PRO 6000
        // 887 ms, 12% of a 2,500-residue pass from 8 rows); the bias two f16 rows (opmAugBiasRowsK), the product relRMS
        // 1-4e-7 from the epilogue's (sm_120 emulated on an A100)
        const half* La = Lt; int Ka = K; const float* gb = bt;
        if (aug) {
          half* la = scratch<half>("fopm.La", (size_t)L * (K + 8));
          opmAugLeftK<<<blocks((size_t)L * (K + 8)), 256, 0, STREAM>>>(Lt, la, L, K);
          opmAugBiasRowsK<<<blocks((size_t)8 * L * 128), 256, 0, STREAM>>>(bt, T + (size_t)K * L * 128, (size_t)L * 128);
          La = la; Ka = K + 8; gb = nullptr;
        }
        for (int i0 = 0; i0 < L; i0 += Bi) {
          int bi = std::min(Bi, L - i0);
          ltGemm(La + (size_t)i0 * Ka, T, t.pair + (size_t)i0 * L * 128, false, bi, Ka, L * 128, gb, false, 1.f);
        }
        return;
      }
      int Bi = (int)std::max<size_t>(1, std::min<size_t>(L, ((size_t)64 << 20) / ((size_t)L * 128)));
      if (L >= 128) {
        half* Y = scratch<half>("fopm.Y", (size_t)Bi * L * 128);
        for (int i0 = 0; i0 < L; i0 += Bi) {
          int bi = std::min(Bi, L - i0);
          ltGemm(Lt + (size_t)i0 * K, T, Y, true, bi, K, L * 128, nullptr, false, 0.f);
          WITH_PAIR_T(opmAdd128K<PT, true, half><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(t.pair, Y, P(Op + "/output_b", blk), norm, i0, bi, L, restore));
        }
        return;
      }
      float* Y = scratch<float>("fopm.Y", (size_t)Bi * L * 128);
      for (int i0 = 0; i0 < L; i0 += Bi) {
        int bi = std::min(Bi, L - i0);
        ltGemm(Lt + (size_t)i0 * K, T, Y, false, bi, K, L * 128, nullptr, false, 0.f);
        WITH_PAIR_T(opmAdd128K<PT, true><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(t.pair, Y, P(Op + "/output_b", blk), norm, i0, bi, L));
      }
      return;
    }
    size_t per = (size_t)L * O * O;
    // i-blocks of 2^26 product elements (128 MB), 2^28 where the output projection reads the product in place (no
    // permuted copy, no f32 Y beside it), the card has the room (what the product holds counted, so each pass decides
    // alike), and its L2 does not hold a 2^26 block between the contraction writing it and opmOutK reading it. A100
    // (40 MB of L2) 600 / 1,000 / 1,500 residues 4.91 / 11.95 / 23.19 -> 4.84 / 11.83 / 22.95 s at 2^28, 2^27 and 2^29
    // level or slower, 2^23-2^25 slower; RTX PRO 6000 (128 MB of L2) 3.02 / 6.93 / 46.94 s (2,500) at 2^26 against
    // 3.05 / 6.98 / 47.14 at 2^28, opmOutK 104 -> 138 ms at 600, and 2^24-2^25 level or slower
#ifndef LF_AF2_OPM_L2BI_SM12
#define LF_AF2_OPM_L2BI_SM12 1
#endif
#ifndef LF_AF2_OPM_L2BI_L2MB
#define LF_AF2_OPM_L2BI_L2MB 112      // the smallest L2 cache it is used with, in MB: timed on the RTX PRO 6000 (128 MB) alone
#endif
#if LF_AF2_OPM_L2BI_SM12 != 0 && LF_AF2_OPM_L2BI_SM12 != 1
#error "LF_AF2_OPM_L2BI_SM12 must be 0 or 1"
#endif
    const bool directOut = ccOf() >= 80;
    static const int l2Bytes = [] { int d, l2; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, d)); return l2; }();
    const bool l2HoldsBlock = l2Bytes >= (96 << 20);
    const size_t budget = directOut && !l2HoldsBlock && roomFor(((size_t)256 << 20) * 2, {"fopm.P"}) ? (size_t)256 << 20 : (size_t)64 << 20;
    int Bi = (int)std::max<size_t>(1, std::min<size_t>(L, budget / per));
    // the sum over the rows scaled by 2^-k - exact, as a power of two is - so it fits float16, and opmAddK scales it back:
    // unscaled, 7GYV's alignment at 1,945 extra rows overflowed it and NaN'd the fold (ColabFold's 512:5120 asks 5,120).
    // 2^k the row count / 64: the largest entry there was ~34 a row, so ~2,200 scaled, and the small ones stay clear of
    // float16's subnormals, which scaling to the mean (2^k >= the row count) reached - 7GYV's fold moved by it
    int k = 0; while ((64 << k) < rowsN) ++k;
    const float down = ldexpf(1.f, -k), up = ldexpf(1.f, k);
    // A Hopper card: the contraction, the output projection and the pair's update in af3's one kernel, the product never in memory
    // (opmfused90.cuh; its (bias + y) / (1e-3 + norm) is this model's). --fp8: the operands, the product and the weight e4m3 with
    // f16 sums, whose overflow flag the fold reads at its end as the attention's
    if (runHopperFusedOpm([&](void* Lt, void* Rt, bool outE8, int Lp, int Sp, float scL, float scR) {
          const dim3 g(Lp, Sp / 32), b(32, 8);
          if (outE8) {
            opmFusedOperandK<__nv_fp8_e4m3, true><<<g, b, 0, STREAM>>>(lt, reinterpret_cast<__nv_fp8_e4m3*>(Lt), rowsN, Sp, L, scL);
            opmFusedOperandK<__nv_fp8_e4m3, false><<<g, b, 0, STREAM>>>(rt, reinterpret_cast<__nv_fp8_e4m3*>(Rt), rowsN, Sp, L, scR);
          } else {
            opmFusedOperandK<half, true><<<g, b, 0, STREAM>>>(lt, reinterpret_cast<half*>(Lt), rowsN, Sp, L, scL);
            opmFusedOperandK<half, false><<<g, b, 0, STREAM>>>(rt, reinterpret_cast<half*>(Rt), rowsN, Sp, L, scR);
          }
        }))
      return;
#if LF_AF2_OPM12 && defined(LF_FLASH90_LINKED)
    if (af2opm12::runHost(Op + "#" + std::to_string(blk), lt, rt,
                          PH(Op + "/output_w", blk), P(Op + "/output_b", blk),
                          norm, t.pair, L, rowsN, O))
      return;
#endif
#if LF_TC5_AF2_OPM && defined(LF_FLASH90_LINKED)
    if (tc5af2opm::runHost(lt, rt, PH(Op + "/output_w", blk), P(Op + "/output_b", blk),
                           norm, t.pair, L, rowsN, O))
      return;
#endif
#if LF_AF2_OPM_ADA && defined(LF_FLASH90_LINKED)
    if (af2opm89::runHost(Op + "#" + std::to_string(blk), lt, rt,
                          PH(Op + "/output_w", blk), P(Op + "/output_b", blk),
                          norm, t.pair, L, rowsN, O))
      return;
#endif
#if LF_AF2_OPM_L2BI_SM12 && LF_AF2_FP8GEMM12
    // Osyden #2324. Cap the product tile and align its interior M dimension to 128.
    // runOpmF16 declines chunks below four rows. Do not introduce, move or remove a cuBLASLt tail.
    if (l2HoldsBlock && (l2Bytes >> 20) >= LF_AF2_OPM_L2BI_L2MB && O == 32 && !LF_FP8_EMULATE && (ccOf() == 120 || ccOf() == 121) &&
        (fp8Tensor() || fp8TriHopper()) && (af2fp8gemm12::readyMask() & af2fp8gemm12::READY_48K)) {
      const size_t cap = (size_t)l2Bytes * 11 / 16 / sizeof(half);
      const int limit = (int)std::min<size_t>(Bi, cap / per);
      if (limit < L && limit >= 4) {
        const int aligned = limit & ~3;
        const int oldLast = 1 + (L - 1) % Bi;
        const int newLast = 1 + (L - 1) % aligned;
        if (oldLast == newLast || (oldLast >= 4 && newLast >= 4)) Bi = aligned;
      }
    }
#endif
    half* Pm = scratch<half>("fopm.P", (size_t)Bi * per);
    // FP8 where the card has FP8 tensor instructions (fp8Tensor): both operands e4m3 over the rows padded to 16. From
    // Ampere on the output projection reads the product in place (opmOutK). RTX PRO 6000, 1,000 residues at 508 + 5,120
    // rows: 8.00 -> 7.60 s (FP8) -> 7.05 s (in place); A100 12.91 -> 12.23 s (README, "The deep outer product mean")
    const bool f8 = fp8Tensor() || fp8TriHopper(), direct = directOut;     // (a Hopper card's under --fp8)
    const int Sp = (rowsN + 15) / 16 * 16, LO = L * O;
    __nv_fp8_e4m3 *l8 = nullptr, *r8 = nullptr;
    if (f8) {
      l8 = scratch<__nv_fp8_e4m3>("fopm.l8", (size_t)LO * Sp); r8 = scratch<__nv_fp8_e4m3>("fopm.r8", (size_t)LO * Sp);
      dim3 g((LO + 31) / 32, (Sp + 31) / 32), b(32, 8);
      opmToF8K<<<g, b, 0, STREAM>>>(lt, l8, rowsN, Sp, LO);
      opmToF8K<<<g, b, 0, STREAM>>>(rt, r8, rowsN, Sp, LO);
    }
    half* X = direct ? nullptr : scratch<half>("fopm.X", (size_t)Bi * per);
    float* Y = direct ? nullptr : scratch<float>("fopm.Y", (size_t)Bi * L * 128);
    for (int i0 = 0; i0 < L; i0 += Bi) {
      int bi = std::min(Bi, L - i0);
      if (f8) {
#if LF_AF2_FP8GEMM12
        if (!LF_FP8_EMULATE && af2fp8gemm12::runOpmF16(bi * O, LO, Sp, down, l8 + (size_t)i0 * O * Sp, r8, Pm)) {
        } else
#endif
        fp8GemmTN(LO, bi * O, Sp, down, r8, Sp, 0, l8 + (size_t)i0 * O * Sp, Sp, 0, Pm, LO, 0, 1, CUDA_R_16F);
      }
      else CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, L * O, bi * O, rowsN, &down, rt, CUDA_R_16F, L * O, lt + (size_t)i0 * O,
                           CUDA_R_16F, L * O, &zero, Pm, CUDA_R_16F, L * O, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (direct) {
        WITH_PAIR_T(opmOutK<PT><<<(unsigned)(((size_t)bi * L + 127) / 128), 128, triInGemmSmem(), STREAM>>>(
          Pm, PH(Op + "/output_w", blk), P(Op + "/output_b", blk), norm, t.pair, i0, bi, L, up, 1.f / (1e-3f + (float)rowsN)));
        continue;
      }
      opmPermuteHK<<<blocks((size_t)bi * per / 8), 256, 0, STREAM>>>(Pm, X, bi, L, O);
      ltGemm(X, PH(Op + "/output_w", blk), Y, false, (size_t)bi * L, O * O, 128, nullptr, false, 0.f);
      WITH_PAIR_T(opmAdd128K<PT><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(t.pair, Y, P(Op + "/output_b", blk), norm, i0, bi, L, up, (float)rowsN));
    }
    return;
  }
  needF32Pair("af2 outer product mean (unfused)");
  float* xn = scratch<float>("opm.xn", rows * C);
  layerNorm(msa, xn, rows, C, Op + "/layer_norm_input", blk);
  float* lt = scratch<float>("opm.left", rows * O); float* rt = scratch<float>("opm.right", rows * O);
  linearB(xn, Op + "/left_projection", blk, lt, rows, C, O, false, msaMask);
  linearB(xn, Op + "/right_projection", blk, rt, rows, C, O, false, msaMask);
  float* norm = scratch<float>("opm.norm", (size_t)L * L);
  const float one = 1.f, zero = 0.f;
  // norm[i, j] = sum_s mask[s, i] mask[s, j]
  CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, rowsN, &one, msaMask, L, msaMask, L, &zero, norm, L));
  if (rowsN <= 32) {
    const float* W = P(Op + "/output_w", blk);
    float* T = scratch<float>("opm.T", (size_t)O * rows * 128);
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int)rows, O, &one, W, 128, (long long)O * 128,
                                 rt, O, 0, &zero, T, 128, (long long)rows * 128, O));
    float* Lt = scratch<float>("opm.Lt", rows * O);
    opmLeftToICSF32K<<<blocks(rows * O), 256, 0, STREAM>>>(lt, Lt, rowsN, L, O);
    int K = O * rowsN;
    int Bi = (int)std::max<size_t>(1, std::min<size_t>(L, ((size_t)64 << 20) / ((size_t)L * 128)));
    float* Y = scratch<float>("opm.Y", (size_t)Bi * L * 128);
    for (int i0 = 0; i0 < L; i0 += Bi) {
      int bi = std::min(Bi, L - i0);
      gemm(Lt + (size_t)i0 * K, T, Y, bi, K, L * 128);
      opmAdd128K<float><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(t.pair, Y, P(Op + "/output_b", blk), norm, i0, bi, L);
    }
    return;
  }
  size_t per = (size_t)L * O * O;
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(L, ((size_t)64 << 20) / per));
  float* Pm = scratch<float>("opm.P", (size_t)Bi * per);
  float* X = scratch<float>("opm.X", (size_t)Bi * per);
  float* Y = scratch<float>("opm.Y", (size_t)Bi * L * 128);
  for (int i0 = 0; i0 < L; i0 += Bi) {
    int bi = std::min(Bi, L - i0);
    // row-major P (bi*O x L*O) = left_blk^T right, as col-major P^T = right * left_blk^T
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, L * O, bi * O, rowsN, &one, rt, L * O, lt + (size_t)i0 * O, L * O,
                   &zero, Pm, L * O));
    if (O == 32) opmPermute32K<<<(unsigned)((size_t)bi * ((L + 3) >> 2)), 256, 0, STREAM>>>(Pm, X, bi, L);
    else opmPermuteK<float><<<blocks((O & 3) == 0 ? (size_t)bi * per / 4 : (size_t)bi * per), 256, 0, STREAM>>>(Pm, X, bi, L, O);
    gemm(X, P(Op + "/output_w", blk), Y, (size_t)bi * L, O * O, 128);
    opmAdd128K<float><<<blocks((size_t)bi * L * 32), 256, 0, STREAM>>>(t.pair, Y, P(Op + "/output_b", blk), norm, i0, bi, L);
  }
}
#else
;
#endif

__global__ void packBatched2K(const float* __restrict__ w0, const float* __restrict__ w1,
                              float* __restrict__ out, int nblk, size_t slice)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)nblk * slice) return;
  int b = (int)(t / slice); size_t s = t % slice;
  float* o = out + (size_t)b * 2 * slice;
  o[s] = w0[t]; o[slice + s] = w1[t];
}
#else
;
#endif
// a, b [c][i][k] (channel-major) from the projection's two halves, masked and gated
__global__ void __launch_bounds__(256, 8)
triSplitK(const float* __restrict__ proj, const float* __restrict__ gate, const float* __restrict__ mask,
          float* __restrict__ a, float* __restrict__ b, int L, int C,
          const float* __restrict__ projB = nullptr, const float* __restrict__ gateB = nullptr, int ld = 0)
#if LF_OWN(0)
{
  __shared__ float A[32][33];
  __shared__ float B[32][33];
  if (!ld) ld = 2 * C;
  size_t pairs = (size_t)L * L;
  size_t ij0 = (size_t)blockIdx.x * 32;
  int c0 = (int)blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
  int c = c0 + tx;
  if (ij0 + 32 <= pairs && c0 + 32 <= C) {
    float pba = projB ? __ldg(projB + c) : 0.f, pbb = projB ? __ldg(projB + C + c) : 0.f;
    float gba = gateB ? __ldg(gateB + c) : 0.f, gbb = gateB ? __ldg(gateB + C + c) : 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      size_t ij = ij0 + ty + k * 8;
      size_t base = ij * (size_t)ld + c;
      float m = __ldg(mask + ij);
      float pa = __ldg(proj + base) + pba, ga = __ldg(gate + base) + gba;
      float pb = __ldg(proj + base + C) + pbb, gb = __ldg(gate + base + C) + gbb;
      A[ty + k * 8][tx] = pa * m / (1.f + __expf(-ga));
      B[ty + k * 8][tx] = pb * m / (1.f + __expf(-gb));
    }
    __syncthreads();
    size_t ij = ij0 + tx;
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
      int co = c0 + ty + k;
      a[(size_t)co * pairs + ij] = A[tx][ty + k];
      b[(size_t)co * pairs + ij] = B[tx][ty + k];
    }
    return;
  }
  float pba = (c < C && projB) ? __ldg(projB + c) : 0.f, pbb = (c < C && projB) ? __ldg(projB + C + c) : 0.f;
  float gba = (c < C && gateB) ? __ldg(gateB + c) : 0.f, gbb = (c < C && gateB) ? __ldg(gateB + C + c) : 0.f;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    size_t ij = ij0 + ty + k;
    if (ij < pairs && c < C) {
      float m = __ldg(mask + ij);
      size_t base = ij * (size_t)ld + c;
      A[ty + k][tx] = (__ldg(proj + base) + pba) * m / (1.f + __expf(-(__ldg(gate + base) + gba)));
      B[ty + k][tx] = (__ldg(proj + base + C) + pbb) * m / (1.f + __expf(-(__ldg(gate + base + C) + gbb)));
    }
  }
  __syncthreads();
  size_t ij = ij0 + tx;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    int co = c0 + ty + k;
    if (co < C && ij < pairs) {
      a[(size_t)co * pairs + ij] = A[tx][ty + k];
      b[(size_t)co * pairs + ij] = B[tx][ty + k];
    }
  }
}
#else
;
#endif
#include "../../af3/src/triblocked.cuh"
#ifndef AF2_WIDE_L
#define AF2_WIDE_L 113
#endif
// one operand's [projection | gate] (C, 2C) f16 and its 2C bias, side 0 = a (the first C columns), 1 = b
__global__ void operand2K(const float* proj, const float* gate, const float* pb, const float* gb, half* w, float* bias,
                          int C, int side)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)C * 2 * C) {
    int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
    w[t] = __float2half(o < C ? proj[(size_t)k * 2 * C + side * C + o] : gate[(size_t)k * 2 * C + side * C + o - C]);
  }
  if (t < (size_t)2 * C) bias[t] = (int)t < C ? pb[side * C + t] : gb[side * C + t - C];
}
#else
;
#endif
LF_ONCE_AF2E void triangleBlocked2(float* pair, const float* mask, int L, int C, const std::string& T, int blk, bool outgoing, float* dst)
#if LF_BODY_AF2E
{
  struct Op { half* w; float* b; };
  static LF_TLS std::map<std::tuple<std::string, int, int>, Op> ops;
  auto opOf = [&](int side) {
    auto key = std::make_tuple(T, blk, side);
    auto it = ops.find(key);
    if (it != ops.end()) return it->second;
    Op o{ wpool<half>((size_t)C * 2 * C), wpool<float>(2 * C) };
    operand2K<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(P(T + "/projection/weights", blk), P(T + "/gate/weights", blk),
      P(T + "/projection/bias", blk), P(T + "/gate/bias", blk), o.w, o.b, C, side);
    return ops[key] = o;
  };
  Op a = opOf(0), b = opOf(1);
  TriBlockedW w{ P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), a.w, b.w, a.b, b.b,
                 P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                 PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk),
                 PH(T + "/gating_linear/weights", blk), P(T + "/gating_linear/bias", blk) };
  triangleBlockedHalf(pair, mask, L, C, w, outgoing, AF2_CHUNK, dst);
}
#else
;
#endif

// 🔴 ON AN SM WITH AN A100's SHARED MEMORY, af3's streaming kernels as AF3 runs them at 128 channels (below)
inline bool af2Wide128() {
  static const bool wide128 = [] {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    const size_t lim = (size_t)perSm;
    return lim >= 96 * 1024 && ccMajor() >= 8;     // (an RTX PRO 6000's ~100 KB too: af3's pairtrack.cuh)
  }();
  return wide128;
}
// the blocks on those streaming kernels (af3's triangleBlockedFused): the biased input kernel over the whole plane
// for b alone, then over each block's rectangle for a and its gating rows, a bf16 contraction, and the output kernel
// (its bias in the epilogue) over the rectangle - where triangleBlockedHalf ran an LN, a GEMM and a transposing gate a
// chunk and five passes on the way out, its f16 contraction on cuBLAS's 64-wide batched tiles
LF_ONCE_AF2E void triangleBlockedFused2(float* pair, const float* mask, int L, int C, const std::string& T, int blk, bool outgoing, float* dst)
#if LF_BODY_AF2E
{
  using B16 = __nv_bfloat16;
  const int Lp = (L + 7) / 8 * 8; const size_t plane = (size_t)Lp * Lp;
  TriFused tw = triFusedWeights(T, blk, C);
  const half* wt = tw.wt;
  B16* b = scratch<B16>("trib.bbf", plane * C);
  int width = (int)std::max<size_t>(8, std::min<size_t>(Lp, AF2_CHUNK / C / Lp / 8 * 8));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    size_t perRow = (size_t)Lp * C * 6, spare = f > t / 16 ? f - t / 16 : 0;       // a, its gating rows, the product
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 8 * 8));
  }
  B16* a = scratch<B16>("trib.abf", (size_t)width * Lp * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  const size_t smem = triIn256Smem<B16>(128, 8);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triIn256K<128, 4, B16, 1, true, PT, 2>), (int)smem); attr = true; }
    auto in = [&](RectMap rm, size_t rows, B16* ao, B16* bo, half* t2o) {
      triIn256K<128, 4, B16, 1, true, PT, 2><<<(unsigned)((rows + 127) / 128), 128, smem, STREAM>>>(
        pair, mask, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, ao, bo, t2o, L, Lp, plane,
        tw.bias, rm);
    };
    in(RectMap{}, plane, nullptr, b, nullptr);
    for (int k0 = 0; k0 < L; k0 += width) {
      int w = std::min(width, Lp - k0);
      RectMap rm = outgoing ? RectMap{k0, Lp, 0, (size_t)w * Lp} : RectMap{0, w, k0, (size_t)Lp * w};
      in(rm, rm.size, a, nullptr, t2);
      if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, Lp, w, Lp, 1.f, b, Lp, plane, a, Lp, rm.size, prod, Lp, rm.size, C);
      else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, Lp, Lp, 1.f, a, w, rm.size, b, Lp, plane, prod, w, rm.size, C);
      triangleOutRun<128, 4, B16>(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                  PH(T + "/output_projection/weights", blk), t2, dst, L, Lp, P(T + "/output_projection/bias", blk), rm, tw.wout);
    }
  );
  releaseScratch({ "trib." });
}
#else
;
#endif

// the triangle's whole-form buffers (both precisions'): what a pass already holds counts toward its room
#define TRI_FAST_HELD { "ftri.a8", "ftri.b8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf", "ftriab.abf", "ftriab.bbf" }
#include "af2triout12host.cuh" // (Blackwell: 4-CTA/SM NC=32 VST C=128 triangleOut with AF2 bias, LF_AF2_TRIOUT12)
#include "af2_pairfuse80host.cuh" // (Non-Hopper sm_80/86/87/89/120/121: C=128 4-boundary pairformer fusion, LF_AF2_PAIRFUSE80)
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
#include "af2_pair_ada_host.cuh"
#endif
#include "tc5af2tri.h"
#ifndef LF_AF2_TOUT_TIN8_E8
#define LF_AF2_TOUT_TIN8_E8 1
#endif
#if LF_AF2_TOUT_TIN8_E8 < 0 || LF_AF2_TOUT_TIN8_E8 > 2
#error "LF_AF2_TOUT_TIN8_E8 must be 0, 1 or 2"
#endif
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
namespace af2_prod8 {
inline bool prod8Tokens(int n) { return n > 528; }
inline bool fuseTokens(int n) {
  return LF_AF2_TOUT_TIN8_E8 == 2 ? n >= 193 : prod8Tokens(n) && !(n % 64 >= 1 && n % 64 <= 16);
}
struct State {
  static constexpr int MAX_SITES = 256;
  float* dScales = nullptr;
  std::unordered_map<std::string, int> siteMap;
  int pass = 0;
  bool enabled = false;
  void beginPass(int p, bool allow, int n);
  float* lookupOrAdd(const std::string& key, bool& useE8) {
    useE8 = false;
    if (!enabled || !dScales) return nullptr;
    if (pass == 0) {
      auto it = siteMap.find(key);
      if (it != siteMap.end()) return dScales + it->second;
      if ((int)siteMap.size() >= MAX_SITES) return nullptr;
      const int idx = (int)siteMap.size();
      siteMap.emplace(key, idx);
      return dScales + idx;
    }
    auto it = siteMap.find(key);
    if (it == siteMap.end()) return nullptr;
    useE8 = true;
    return dScales + it->second;
  }
  void end() { enabled = false; }
};
inline LF_TLS State STATE;
inline void State::beginPass(int p, bool allow, int n) {
  const bool wantOut = (LF_AF2_TOUT_TIN8_E8 != 0) && fuseTokens(n);
  const bool wantIn  = (LF_AF2_TIN_PROD8 != 0) && prod8Tokens(n);
  enabled = allow && (wantOut || wantIn);
  pass = p;
  // Pass zero owns the calibration, including after disabled or warm jobs.
  if (pass == 0) siteMap.clear();
  if (!enabled || !prod8Tokens(n)) return;
  if (pass == 0) {
    if (!dScales) {
      CK(keptMalloc(&dScales, MAX_SITES * sizeof(float)));
      static LF_TLS bool hooked = false;
      if (!hooked) {
        FORGET_HOOKS.push_back([] {
          if (STATE.dScales) { CK(cudaFree(STATE.dScales)); STATE.dScales = nullptr; }
          STATE.siteMap.clear();
        });
        hooked = true;
      }
    }
    CK(cudaMemsetAsync(dScales, 0x7f, MAX_SITES * sizeof(float), STREAM));
  }
}
}  // namespace af2_prod8
#endif
// Use the same budget before taking the whole triangle and before keeping
// a whole attention grid alongside it. Count the two FP8 inputs, BF16 product
// and one or two bytes of gate per element on the wide FP8 path.
inline size_t af2TriangleRoom(int L, int C) {
  if (FAST && C == 128 && L >= AF2_WIDE_L && fp8Tensor() && af2Wide128() &&
      fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8))) {
    const size_t np = (L + 15) / 16 * 16;
    bool single = f8p::triIn8Applies(C);
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
    // An adjacent block may arm the second gate after this grid has been sized.
    if (ccOf() == 89 && PAIR16) single = false;
#endif
    return np * np * C * (single ? 5u : 6u);
  }
  const size_t np = C == 128 && triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8;
  return 5 * np * np * C * 2;
}

LF_ONCE_AF2E void triangleMultiplication(float* pair, const float* pairMask, int L, int C, const std::string& S, int blk,
                                   bool outgoing, bool pairOnes, float* dst)
#if LF_BODY_AF2E
{
  size_t pairs = (size_t)L * L;
  std::string T = S + (outgoing ? "triangle_multiplication_outgoing" : "triangle_multiplication_incoming");
  // on a card short of room, in blocks of the output, where the whole form would not fit with room to spare
  if (FAST && shortPair(pairs, C)) {
    if (!roomFor(af2TriangleRoom(L, C), TRI_FAST_HELD)) {
      releaseScratch({ "ftri.", "ftriab." });
      needF32Pair("af2 blocked triangle");
      if (C == 128 && af2Wide128() && L >= AF2_WIDE_L &&
          fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8)))
        triangleBlockedFused2(pair, pairOnes ? nullptr : pairMask, L, C, T, blk, outgoing, dst);
      else triangleBlocked2(pair, pairMask, L, C, T, blk, outgoing, dst);
      return;
    }
  }
  // a, b and the contraction's product in bf16 (f32's range at half the bytes - f16's range is what overflows),
  // as af3 has them and as AlphaFold 2's own trunk runs (global_config.bfloat16): the output kernel then
  // stages half the product and takes its persistent form.
  const float* maskIn = pairOnes ? nullptr : pairMask;
  // 🔴 ON AN SM WITH AN A100's SHARED MEMORY, af3's streaming kernels as AF3 runs them at 128 channels: the input
  // kernel at two row tiles a warp (biased), a bf16 contraction, and the output kernel streaming its weight 16 columns
  // a stage with the bias in its epilogue - where the narrow output kernel holds the whole weight at one block an SM.
  if (FAST && C == 128 && af2Wide128() && L >= AF2_WIDE_L && fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8))) {
    // (16 from 640 tokens: the bf16 contraction 12-23% faster on the A100 than at an odd multiple of 8 - af3's pairtrack.cuh)
    int Lp = triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    TriFused w = triFusedWeights(T, blk, C);
    const half* wt = w.wt;
    // a Hopper card (NEON's port): af3's tin90.cuh and tout90.cuh with this model's biases, both directions in the outgoing layout, the
    // gate made by the output kernel. --fp8: the planes e4m3 and the FP8 contraction. The planes' rows are 128 bytes' multiples from
    // 640 tokens in 16-bit, as pairtrack.cuh's trianglePlaneSize has them.
    if (hopperKernels() && PAIR16 && dst == pair) {
      const bool e8 = fp8TriHopper();
      const int m = (L + 15) / 16 * 16, np8 = !e8 && L >= 640 ? (m + 63) / 64 * 64 : m; const size_t cs8 = (size_t)np8 * np8;
      const float *ls = P(T + "/left_norm_input/scale", blk), *lo = P(T + "/left_norm_input/offset", blk);
      void* pa = e8 ? (void*)scratch<uint8_t>("ftri.a8", cs8 * C) : (void*)scratch<__nv_bfloat16>("ftri.abf", cs8 * C);
      void* pb = e8 ? (void*)scratch<uint8_t>("ftri.b8", cs8 * C) : (void*)scratch<__nv_bfloat16>("ftri.bbf", cs8 * C);
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
#if LF_AF2_TOUT_TIN8_E8
      const bool skipTin8 = !outgoing && e8 && tout90::FUSE_TIN8.done &&
                            tout90::FUSE_TIN8.a8 == (uint8_t*)pa && tout90::FUSE_TIN8.b8 == (uint8_t*)pb;
      const bool skipTin = skipTin8 || (!outgoing && tout90::FUSE_TIN16.done &&
                           (e8 ? (LF_AF2_TOUT_TIN8 && tout90::FUSE_TIN16.out8 && tout90::FUSE_TIN16.a8 == (uint8_t*)pa && tout90::FUSE_TIN16.b8 == (uint8_t*)pb)
                               : (LF_AF2_TOUT_TIN && !tout90::FUSE_TIN16.out8 && tout90::FUSE_TIN16.a16 == (__nv_bfloat16*)pa && tout90::FUSE_TIN16.b16 == (__nv_bfloat16*)pb)));
      if (skipTin) { tout90::FUSE_TIN16 = {}; tout90::FUSE_TIN8 = {}; }
#else
      const bool skipTin = !outgoing && tout90::FUSE_TIN16.done &&
                           (e8 ? (LF_AF2_TOUT_TIN8 && tout90::FUSE_TIN16.out8 && tout90::FUSE_TIN16.a8 == (uint8_t*)pa && tout90::FUSE_TIN16.b8 == (uint8_t*)pb)
                               : (LF_AF2_TOUT_TIN && !tout90::FUSE_TIN16.out8 && tout90::FUSE_TIN16.a16 == (__nv_bfloat16*)pa && tout90::FUSE_TIN16.b16 == (__nv_bfloat16*)pb));
      if (skipTin) tout90::FUSE_TIN16 = {};
#endif
#else
      const bool skipTin = false;
#endif
      const half* wk = (skipTin || (e8 && LF_AF2_TOUT_TIN8)) ? nullptr : ptc::kMajor(w.wpg, C, 4 * C);
      // Explicit AF2 16-bit opt-in: tin90 caches a bit-preserving reorder of wk;
      // the FP32 biases stay in global memory. --fp8 uses zero-sum biased 3-WG SWZ+FOLD when LF_AF2_TOUT_TIN8=1.
      const bool ran = skipTin || (e8 ? (LF_AF2_TOUT_TIN8 ? tin90::run(true, pair, maskIn, ls, lo, nullptr, nullptr, nullptr, (uint8_t*)pa, (uint8_t*)pb, nullptr, L, np8, !outgoing, nullptr, w.bias, false, w.wpg)
                                                          : tin90::run(true, pair, maskIn, ls, lo, nullptr, nullptr, nullptr, (uint8_t*)pa, (uint8_t*)pb, nullptr, L, np8, !outgoing, wk, w.bias))
                                      : tin90::run16(true, pair, maskIn, ls, lo, nullptr, nullptr, (__nv_bfloat16*)pa, (__nv_bfloat16*)pb, L, np8, !outgoing, wk, w.bias, LF_AF2_TIN3WG != 0));
      if (ran) {
        __nv_bfloat16* prod = scratch<__nv_bfloat16>("ftri.pbf", cs8 * C);
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
#if LF_AF2_TOUT_TIN8_E8
        const bool fuseTin8 = outgoing && e8 && tout90::FUSE_TIN8.wpg != nullptr && tout90::canFuseTin8(L, np8);
        const bool fuseTin = fuseTin8 || (outgoing && tout90::canFuseTin16(L, np8) &&
                             (e8 ? (LF_AF2_TOUT_TIN8 && tout90::FUSE_TIN16.out8)
                                 : (LF_AF2_TOUT_TIN && !tout90::FUSE_TIN16.out8)));
#else
        const bool fuseTin = outgoing && tout90::canFuseTin16(L, np8) &&
                             (e8 ? (LF_AF2_TOUT_TIN8 && tout90::FUSE_TIN16.out8)
                                 : (LF_AF2_TOUT_TIN && !tout90::FUSE_TIN16.out8));
#endif
#else
#if LF_AF2_TOUT_TIN8_E8
        const bool fuseTin8 = false;
#endif
        const bool fuseTin = false;
#endif
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
        const void* lhs = (outgoing && !fuseTin) ? pa : pb;
        const void* rhs = (outgoing && !fuseTin) ? pb : pa;
        bool useProdE8 = false;
        float* prodScPtr = nullptr;
#if LF_AF2_TOUT_TIN8_E8
        if (fuseTin8 && af2_prod8::STATE.enabled && af2_prod8::prod8Tokens(L) &&
            tout90::canConsumeProdE8(L, np8, true)) {
          prodScPtr = af2_prod8::STATE.lookupOrAdd(T + "#" + std::to_string(blk), useProdE8);
        }
#endif
#if LF_AF2_TIN_PROD8
        if (!outgoing && e8 && tout90::FUSE_GIN.want && af2_prod8::STATE.enabled &&
            af2_prod8::prod8Tokens(L) && tout90::canConsumeProdE8(L, np8, false)) {
          prodScPtr = af2_prod8::STATE.lookupOrAdd(T + "#" + std::to_string(blk), useProdE8);
        }
#endif
        if (useProdE8) triContractTN8(m, np8, cs8, C, 1.f, lhs, rhs, reinterpret_cast<uint8_t*>(prod), CUDA_R_8F_E4M3, prodScPtr);
        else triContractTN(m, np8, cs8, np8, cs8, C, 1.f, lhs, rhs, prod, e8, L);
#else
        triContractTN(m, np8, cs8, np8, cs8, C, 1.f, (outgoing && !fuseTin) ? pa : pb, (outgoing && !fuseTin) ? pb : pa, prod, e8, L);
#endif
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
#if LF_AF2_TOUT_TIN8_E8
        if (fuseTin8) {
          tout90::FUSE_TIN8.a8 = (uint8_t*)pa;
          tout90::FUSE_TIN8.b8 = (uint8_t*)pb;
        } else if (fuseTin) {
          if (e8) { tout90::FUSE_TIN16.a8 = (uint8_t*)pa; tout90::FUSE_TIN16.b8 = (uint8_t*)pb; }
          else { tout90::FUSE_TIN16.a16 = (__nv_bfloat16*)pa; tout90::FUSE_TIN16.b16 = (__nv_bfloat16*)pb; }
        }
#else
        if (fuseTin) {
          if (e8) { tout90::FUSE_TIN16.a8 = (uint8_t*)pa; tout90::FUSE_TIN16.b8 = (uint8_t*)pb; }
          else { tout90::FUSE_TIN16.a16 = (__nv_bfloat16*)pa; tout90::FUSE_TIN16.b16 = (__nv_bfloat16*)pb; }
        }
#endif
#endif
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
        if (!tout90::runGated(true, prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk), ls, lo,
                              PH(T + "/output_projection/weights", blk), PH(T + "/gating_linear/weights", blk), pair, L, np8,
                              P(T + "/output_projection/bias", blk), P(T + "/gating_linear/bias", blk), useProdE8, prodScPtr)) {
#else
        if (!tout90::runGated(true, prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk), ls, lo,
                              PH(T + "/output_projection/weights", blk), PH(T + "/gating_linear/weights", blk), pair, L, np8,
                              P(T + "/output_projection/bias", blk), P(T + "/gating_linear/bias", blk))) {
#endif
          fprintf(stderr, "af2: tin90 ran and tout90::runGated did not\n"); lfExit(1);
        }
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
#if LF_AF2_TOUT_TIN8_E8
        if (fuseTin8 && !tout90::FUSE_TIN8.done) {
          fprintf(stderr, "af2: tout90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
        }
        if (fuseTin && !fuseTin8 && !tout90::FUSE_TIN16.done) {
          fprintf(stderr, "af2: tout90::FUSE_TIN16 armed with transposed contraction but did not run\n"); lfExit(1);
        }
#else
        if (fuseTin && !tout90::FUSE_TIN16.done) {
          fprintf(stderr, "af2: tout90::FUSE_TIN16 armed with transposed contraction but did not run\n"); lfExit(1);
        }
#endif
#endif
        return;
      }
    }
    // FP8 operands where the card has FP8 tensor instructions (fp8Tensor), as af3's triangle: both directions in the
    // outgoing layout (the incoming input kernel reading the pair transposed, RectMap's T), through an e4m3 GEMM into
    // the bf16 product, on a plane padded to 16 (an FP8 GEMM's leading dimensions)
    if (fp8Tensor()) {
      using F8 = __nv_fp8_e4m3;
      const int np8 = (L + 15) / 16 * 16; const size_t cs8 = (size_t)np8 * np8;
      F8* a8 = scratch<F8>("ftri.a8", cs8 * C); F8* b8 = scratch<F8>("ftri.b8", cs8 * C);
      // the e4m3 input kernel writes the gate e4m3 (half the bytes the output kernel - at this card's memory bandwidth
      // on its 1 KB a row - reads back); the f16 kernel's gate stays half
      const bool t28 = f8p::triIn8Applies(C);
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
      // The fused outgoing call also writes the incoming gate in the second half.
      const bool twoGates = outgoing ? dst == pair && af2_pair_ada::FUSE_TIN.want && af2_pair_ada::FUSE_TIN.L == L
                                     : af2_pair_ada::FUSE_TIN.done;
#else
      constexpr bool twoGates = false;
#endif
      half* t2 = t28 && !twoGates ? reinterpret_cast<half*>(scratch<F8>("ftri.t2", cs8 * C))
                                 : scratch<half>("ftri.t2", cs8 * C);
      __nv_bfloat16* pb = scratch<__nv_bfloat16>("ftri.pbf", cs8 * C);
      RectMap rm; rm.T = !outgoing;
      const size_t smem = triIn256Smem<F8>(128, 8);
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
      const bool skipTinAda = !outgoing && af2_pair_ada::FUSE_TIN.done &&
                              af2_pair_ada::FUSE_TIN.aIn == a8 && af2_pair_ada::FUSE_TIN.bIn == b8 &&
                              af2_pair_ada::FUSE_TIN.np8 == np8 && af2_pair_ada::FUSE_TIN.cs8 == cs8;
      const F8* t2InAda = skipTinAda ? af2_pair_ada::FUSE_TIN.t2In : nullptr;
      if (skipTinAda) af2_pair_ada::FUSE_TIN = {};
#else
      constexpr bool skipTinAda = false;
      const F8* t2InAda = nullptr;
#endif
      if (!skipTinAda)
      if (!f8p::triIn8(T + "#" + std::to_string(blk), pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, a8, b8, t2, t28, L, np8, cs8, w.bias, rm, 128)) {
        WITH_PAIR_T(
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((triIn256K<128, 4, F8, 1, true, PT, 2>), (int)smem); attr = true; }
          triIn256K<128, 4, F8, 1, true, PT, 2><<<(unsigned)((cs8 + 127) / 128), 128, smem, STREAM>>>(
            pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, a8, b8, t2, L, np8, cs8, w.bias, rm));
      }
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
      F8* t2SecondHalf = reinterpret_cast<F8*>(t2) + cs8 * (size_t)C;
      const bool adaFuseTin = outgoing && dst == pair && t28 &&
                              af2_pair_ada::canRunTriOutTin(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                                            PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk),
                                                            reinterpret_cast<const F8*>(t2), dst, a8, b8, t2SecondHalf, L, np8, t28);
#else
      constexpr bool adaFuseTin = false;
#endif
      const bool ab = outgoing && !adaFuseTin;
#if LF_AF2_FP8GEMM12
      if (!LF_FP8_EMULATE && af2fp8gemm12::runTriBf16(np8, cs8, C, 1.f, ab ? a8 : b8, ab ? b8 : a8, pb)) {
      } else
#endif
      if (ab) triContractTN(np8, cs8, C, 1.f, a8, b8, pb, true);
      else triContractTN(np8, cs8, C, 1.f, b8, a8, pb, true);
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
      if (adaFuseTin) {
        if (!af2_pair_ada::runTriOutTin(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                        PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk),
                                        reinterpret_cast<const F8*>(t2), dst, a8, b8, t2SecondHalf, L, np8, cs8, t28)) {
          fprintf(stderr, "af2_pair_ada: FUSE_TIN armed with swapped contraction but did not run\n");
          lfExit(1);
        }
        return;
      }
#endif
      if (t28) {
        const F8* t2Use = skipTinAda ? t2InAda : reinterpret_cast<const F8*>(t2);
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
        if (!af2_pair_ada::runTriOut(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                     PH(T + "/output_projection/weights", blk), t2Use, dst, L, np8, P(T + "/output_projection/bias", blk), t28))
#endif
#if LF_AF2_TRIOUT12
        if (!af2triout12::run(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                              PH(T + "/output_projection/weights", blk), t2Use, dst, L, np8, P(T + "/output_projection/bias", blk)))
#endif
        triangleOutRun<128, 4, __nv_bfloat16, F8>(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                                  PH(T + "/output_projection/weights", blk), t2Use, dst, L, np8, P(T + "/output_projection/bias", blk), {}, w.wout);
      } else {
#if LF_AF2_TRIOUT12
        if (!af2triout12::run(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                              PH(T + "/output_projection/weights", blk), t2, dst, L, np8, P(T + "/output_projection/bias", blk)))
#endif
        triangleOutRun<128, 4, __nv_bfloat16>(pb, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                              PH(T + "/output_projection/weights", blk), t2, dst, L, np8, P(T + "/output_projection/bias", blk), {}, w.wout);
      }
      return;
    }
#if LF_AF2_PAIRFUSE80
    const bool splitAb = !fp8Tensor() && af2pf80::onToutGin();
    __nv_bfloat16* a = scratch<__nv_bfloat16>(splitAb ? "ftriab.abf" : "ftri.abf", plane * C);
    __nv_bfloat16* b = scratch<__nv_bfloat16>(splitAb ? "ftriab.bbf" : "ftri.bbf", plane * C);
#else
    __nv_bfloat16* a = scratch<__nv_bfloat16>("ftri.abf", plane * C); __nv_bfloat16* b = scratch<__nv_bfloat16>("ftri.bbf", plane * C);
#endif
    half* t2 = scratch<half>("ftri.t2", plane * C);
#if LF_AF2_PAIRFUSE80
    const bool skipTin80 = !outgoing && af2pf80::FUSE_TIN.done &&
                           af2pf80::FUSE_TIN.a == a && af2pf80::FUSE_TIN.b == b &&
                           af2pf80::FUSE_TIN.t2 == t2 && af2pf80::FUSE_TIN.np == Lp &&
                           af2pf80::FUSE_TIN.cs == plane;
    if (skipTin80) af2pf80::FUSE_TIN = {};
#else
    constexpr bool skipTin80 = false;
#endif
#if LF_TC5_AF2_TRI && defined(LF_FLASH90_LINKED)
    // Whole-plane BF16 only. Both directions leave the padded rows in natural order.
    if (!skipTin80 && PAIR16 && !LF_PAIR_FP16 && dst == pair && !maskIn &&
        !shortPair(pairs, C) && tc5af2tri::run(T, blk, w, pair, a, b, t2, L, Lp, plane, outgoing))
      return;
#endif
    const size_t smem = triIn256Smem<__nv_bfloat16>(128, 8);
    if (!skipTin80) {
      if (!triInSets(pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, a, b, t2, L, Lp, plane, w.bias))
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        if (!attr) { smemAttr((triIn256K<128, 4, __nv_bfloat16, 1, true, PT, 2>), (int)smem); attr = true; }
        triIn256K<128, 4, __nv_bfloat16, 1, true, PT, 2><<<(unsigned)((plane + 127) / 128), 128, smem, STREAM>>>(
          pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, a, b, t2, L, Lp, plane, w.bias));
    }
    __nv_bfloat16* prod = scratch<__nv_bfloat16>("ftri.pbf", plane * C);
    triContractBf16(outgoing, Lp, plane, C, 1.f, a, b, prod);
#if LF_AF2_PAIRFUSE80
    bool outFused80 = false;
    if (dst == pair && outgoing && af2pf80::FUSE_TIN.want)
      outFused80 = af2pf80::runToutTin(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                       PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk),
                                       t2, dst, a, b, L, Lp, plane);
    else if (dst == pair && !outgoing && af2pf80::FUSE_GIN.want)
      outFused80 = af2pf80::runToutGin(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                       PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk),
                                       t2, dst, L, Lp, plane);
    if (!outFused80)
#endif
    {
#if LF_AF2_TRIOUT12
    if (!af2triout12::run(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                          PH(T + "/output_projection/weights", blk), t2, dst, L, Lp, P(T + "/output_projection/bias", blk)))
#endif
    triangleOutRun<128, 4, __nv_bfloat16>(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                          PH(T + "/output_projection/weights", blk), t2, dst, L, Lp, P(T + "/output_projection/bias", blk), {}, w.wout);
    }
    return;
  }
  if (FAST && C == 64 && fitsSmem(std::max(triIn256Smem<half>(64, 8), triangleOutSmem<64, 4, float, 32, float>()))) {
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    TriFused w = triFusedWeights(T, blk, C);
    half* a = scratch<half>("ftri.a", plane * C); half* b = scratch<half>("ftri.b", plane * C);
    half* t2 = scratch<half>("ftri.t2", plane * C);
    const size_t smem = triIn256Smem<half>(64, 8);
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((triIn256K<64, 4, half, 1, true, PT, 2>), (int)smem); attr = true; }
      triIn256K<64, 4, half, 1, true, PT, 2><<<(unsigned)((plane + 127) / 128), 128, smem, STREAM>>>(
        pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), w.wt, a, b, t2, L, Lp, plane, w.bias, {}, w.wtInM8));
    float* prod = scratch<float>("ftri.prod", plane * C);
    const float one = 1.f, zero = 0.f;
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, CUDA_R_16F, Lp, plane, a, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, CUDA_R_16F, Lp, plane, b, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    triangleOutRun<64, 4, float>(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                 PH(T + "/output_projection/weights", blk), t2, dst, L, Lp,
                                 P(T + "/output_projection/bias", blk), {}, w.wout, true, /*K=*/C, w.woutM8);
    return;
  }
  if (FAST && C == 128 && triFusedFits<__nv_bfloat16>()) {
    // af3's fused kernels (fast.cuh, triFusedWeights): LN, the gated projections and the gating
    // linear in one kernel, AF2's contraction, then the centre norm, the output projection and the gate
    int Lp = triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    TriFused w = triFusedWeights(T, blk, C);
#if LF_AF2_PAIRFUSE80
    const bool splitAb = !fp8Tensor() && af2pf80::onToutGin();
    __nv_bfloat16* a = scratch<__nv_bfloat16>(splitAb ? "ftriab.abf" : "ftri.abf", plane * C);
    __nv_bfloat16* b = scratch<__nv_bfloat16>(splitAb ? "ftriab.bbf" : "ftri.bbf", plane * C);
#else
    __nv_bfloat16* a = scratch<__nv_bfloat16>("ftri.abf", plane * C); __nv_bfloat16* b = scratch<__nv_bfloat16>("ftri.bbf", plane * C);
#endif
    half* t2 = scratch<half>("ftri.t2", plane * C);
    if (!triInSets(pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), w.wt, a, b, t2, L, Lp, plane, w.bias))
      triInRaw<__nv_bfloat16, true>(pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk),
                                    w.wpg, PH(T + "/gating_linear/weights", blk), w.bias, a, b, t2, L, Lp, plane);
    __nv_bfloat16* prod = scratch<__nv_bfloat16>("ftri.pbf", plane * C);
    triContractBf16(outgoing, Lp, plane, C, 1.f, a, b, prod);
    if (!triOutSets(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                    PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk), t2, dst, L, Lp, plane))
      triOutRaw<__nv_bfloat16, true>(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                     PH(T + "/output_projection/weights", blk), P(T + "/output_projection/bias", blk), t2, dst, L, Lp,
                                     plane);
    return;
  }
  // a T4, where neither fused form above fits (the output kernel holds the whole 128 x 128 weight, 71 KB):
  // af3's streaming triangle kernels at 128 channels, biased, the weight 16 columns a stage, MT=2 (two 16-row
  // tiles a warp, 128 rows a block; XROUNDS=2 -> 25.0 KB, 2 blocks/SM in 64 KB), and the contraction f16
  // into f32 (no bf16 MMA there) cleanly into triangleOutRun (32.0 KB, 2 blocks/SM in 64 KB)
  if (FAST && C == 128 && L >= AF2_WIDE_L &&
      fitsSmem(std::max(triIn256Smem<half>(128, 4, 2, 2), triangleOutSmem<128, 4, float, 32, float>()))) {
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    TriFused w = triFusedWeights(T, blk, C);
    const half* wt = w.wt;
    half* a = scratch<half>("ftri.a", plane * C); half* b = scratch<half>("ftri.b", plane * C);
    half* t2 = scratch<half>("ftri.t2", plane * C);
    const size_t smem = triIn256Smem<half>(128, 4, 2, 2);
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((triIn256K<128, 4, half, 2, true, PT, 2>), (int)smem); attr = true; }
      triIn256K<128, 4, half, 2, true, PT, 2><<<(unsigned)((plane + 127) / 128), 128, smem, STREAM>>>(
        pair, maskIn, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk), wt, a, b, t2, L, Lp, plane, w.bias));
    float* prod = scratch<float>("ftri.prod", plane * C);
    const float one = 1.f, zero = 0.f;
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, CUDA_R_16F, Lp, plane, a, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, CUDA_R_16F, Lp, plane, b, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    triangleOutRun<128, 4, float>(prod, P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
                                  PH(T + "/output_projection/weights", blk), t2, dst, L, Lp, P(T + "/output_projection/bias", blk), {}, w.wout);
    return;
  }
  needF32Pair("af2 triangle multiplication (unfused)");
  if (FAST) {
    TriW w = triWeights(T, blk, C);
    half* xn = scratch<half>("ftri.xn", pairs * C);
    layerNormH(pair, xn, pairs, C, T + "/left_norm_input", blk);
    // planes [Lp][Lp], the pad rows and columns zero (zeroPlanePad: at every use, the buffers' bytes being shared)
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    half* a = scratch<half>("ftri.a", plane * C); half* b = scratch<half>("ftri.b", plane * C);
    zeroPlanePad(a, L, Lp, C); zeroPlanePad(b, L, Lp, C);
    // the five projections in row chunks of ~128 MB (whole, [pairs, 5C] was 0.78 GB at 783 residues):
    // a and b gated into their planes, the output gate kept [pairs, C] for the end
    size_t chunk = std::min(pairs, std::max<size_t>(32768, ((size_t)128 << 20) / (10 * (size_t)C)));
    half* pg = scratch<half>("ftri.pg", chunk * 5 * C);
    half* og = scratch<half>("ftri.og", pairs * C);
    for (size_t p0 = 0; p0 < pairs; p0 += chunk) {
      size_t r = std::min(chunk, pairs - p0);
      ltGemm(xn + p0 * C, w.w5, pg, true, r, C, 5 * C, w.b5, false, 0.f);
      triGateTK<<<dim3((unsigned)((r + 31) / 32), C / 32), dim3(32, 8), 0, STREAM>>>(pg, pairMask, a, b, r, C, L, Lp, p0);
      CK(cudaMemcpy2DAsync(og + p0 * C, C * 2, pg + 4 * C, 5 * C * 2, C * 2, r, cudaMemcpyDeviceToDevice, STREAM));
    }
    float* prod = scratch<float>("ftri.prod", plane * C);
    const float one = 1.f, zero = 0.f;
    // every extent Lp: the pad's zeros add nothing to a sum, and the pad's outputs are never read
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, CUDA_R_16F, Lp, plane, a, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, CUDA_R_16F, Lp, plane, b, CUDA_R_16F, Lp,
                                    plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    half* cn = xn;                // (the normalised input is spent)
    centerNormHK<<<(unsigned)((pairs + 31) / 32), 256, (size_t)C * 33 * 4, STREAM>>>(prod, cn, pairs, C,
      P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk), L, Lp);
    float* out = scratch<float>("ftri.out", pairs * C);
    ltGemm(cn, w.out, out, false, pairs, C, C, P(T + "/output_projection/bias", blk), false, 0.f);
    gateMulAddHK<<<blocks(pairs * C), 256, 0, STREAM>>>(dst, out, og, pairs, C, C);
    return;
  }
  float* xn = scratch<float>("tri.xn", pairs * C);
  layerNorm(pair, xn, pairs, C, T + "/left_norm_input", blk);
  size_t wSlice = (size_t)C * 2 * C, oSlice = pairs * (size_t)2 * C;
  static LF_TLS std::map<const float*, const float*> pgWCache;
  int b0 = blk < 0 ? -1 : 0;
  const float* pw0 = P(T + "/projection/weights", b0);
  auto it = pgWCache.find(pw0);
  if (it == pgWCache.end()) {
    int nblk = blk < 0 ? 1 : (int)dimW(T + "/projection/weights", 0);
    float* w2 = wpool<float>((size_t)nblk * 2 * wSlice);
    packBatched2K<<<blocks((size_t)nblk * wSlice), 256, 0, STREAM>>>(
      pw0, P(T + "/gate/weights", b0), w2, nblk, wSlice);
    it = pgWCache.emplace(pw0, w2).first;
  }
  const float* w2 = it->second + (blk < 0 ? 0 : (size_t)blk * 2 * wSlice);
  float* proj = scratch<float>("tri.pg", 2 * oSlice);
  float* gate = proj + oSlice;
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 2 * C, (int)pairs, C, &one,
                               w2, 2 * C, (long long)wSlice, xn, C, 0, &zero, proj, 2 * C, (long long)oSlice, 2));
  float* a = scratch<float>("tri.a", pairs * C); float* b = scratch<float>("tri.b", pairs * C);
  triSplitK<<<dim3((unsigned)((pairs + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
    proj, gate, pairMask, a, b, L, C, P(T + "/projection/bias", blk), P(T + "/gate/bias", blk));
  float* prod = scratch<float>("tri.prod", pairs * C);
  // per channel (row-major [i][k] planes): outgoing act[i,j] = sum_k a[i,k] b[j,k] = a b^T;
  // incoming act[i,j] = sum_k a[k,j] b[k,i] = (b^T a)[i,j]
  if (outgoing)
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, L, L, L, &one, b, L, pairs, a, L, pairs, &zero, prod, L,
                                 pairs, C));
  else
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, L, &one, a, L, pairs, b, L, pairs, &zero, prod, L,
                                 pairs, C));
  float* cn = scratch<float>("tri.cn", pairs * C);
  centerNormF32(prod, cn, pairs, C, T + "/center_norm", blk);
  float* out = scratch<float>("tri.out", pairs * C);
  gemm(cn, P(T + "/output_projection/weights", blk), out, pairs, C, C);
  float* g = scratch<float>("tri.g", pairs * C);
  gemm(xn, P(T + "/gating_linear/weights", blk), g, pairs, C, C);
  gateMulAddK<<<blocks((C & 3) == 0 ? pairs * (size_t)(C >> 2) : pairs * C), 256, 0, STREAM>>>(
    dst, out, g, pairs * C, P(T + "/output_projection/bias", blk), P(T + "/gating_linear/bias", blk), C);
}
#else
;
#endif

// pair columns [b0, b0 + cnt) as rows: out[(b - b0) * L + q] = pair[q * L + b]
__global__ void gatherColumnsK(const float* pair, float* out, int L, int C, size_t b0, size_t cnt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * L * C) return;
  int c = (int)(t % C); size_t r = t / C; size_t q = r % L, b = b0 + r / L;
  out[t] = pair[(q * L + b) * C + c];
}
#else
;
#endif
// pair[q * L + b] += x[(b - b0) * L + q], the columns [b0, b0 + cnt)
__global__ void addColumnsK(float* pair, const float* x, int L, int C, size_t b0, size_t cnt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * L * C) return;
  int c = (int)(t % C); size_t r = t / C; size_t q = r % L, b = b0 + r / L;
  pair[(q * L + b) * C + c] += x[t];
}
#else
;
#endif
// The triangle attention on a card short of room (--fast), in chunks of attention rows: the bias from the
// pair in chunks first, then per chunk its rows' LayerNorm, q/k/v/gate, the flash kernel and the output
// projection added back - never the LayerNorm'd pair, the q/k/v/gate or the output whole, nor the
// ending node's transposed copy of the pair (its rows are gathered from the columns, its mask read
// transposed). In place it is safe: a row (column) chunk reads and writes only its own rows (columns).
LF_ONCE_AF2E void triangleAttentionChunked(float* pair, const float* pairMask, int L, int C, const std::string& A, int blk,
                                     bool starting, bool pairOnes, float* dst)
#if LF_BODY_AF2E
{
  size_t pairs = (size_t)L * L;
  AttnW w = attnWeights(A + "/attention", blk, C);
  int H = w.H, Wp = w.H * w.Dp, stride = (L + 7) / 8 * 8;
  static LF_TLS std::map<const float*, half*> whCache;
  const float* wf = P(A + "/feat_2d_weights", blk);
  auto it = whCache.find(wf);
  if (it == whCache.end()) {
    half* h = wpool<half>((size_t)C * H);
    toHalfK<<<blocks((size_t)C * H), 256, 0, STREAM>>>(wf, h, (size_t)C * H);
    it = whCache.emplace(wf, h).first;
  }
  half* bias = scratch<half>("fbias.bias", (size_t)H * L * stride);
  size_t per = std::max<size_t>(1, std::min(pairs, AF2_CHUNK / C));
  half* lnc = scratch<half>("ftatt.lnc", per * C);
  float* projc = scratch<float>("fbias.projc", per * H);
  for (size_t r0 = 0; r0 < pairs; r0 += per) {
    size_t r = std::min(per, pairs - r0);
    layerNormH(pair + r0 * C, lnc, r, C, A + "/query_norm", blk);
    ltGemm(lnc, it->second, projc, false, r, C, H, nullptr, false, 0.f);
    biasFromProjRowsK<<<blocks(r * H), 256, 0, STREAM>>>(projc, bias, L, H, stride, !starting, r0, r);
  }
  // attention rows a chunk: a row is L positions, and its q/k/v/gate 4 Wp halves each
  size_t R = std::max<size_t>(1, std::min<size_t>(L, AF2_CHUNK / ((size_t)L * 4 * Wp)));
  half* xn = scratch<half>("ftatt.xn", R * L * C);
  float* gath = starting ? nullptr : scratch<float>("ftatt.cols", R * L * C);
  half* qkvg = scratch<half>("fatt.qkvg", (R * L + 128) * 4 * Wp);
  half* o = scratch<half>("fatt.o", R * L * Wp);
  float* tmp = starting ? nullptr : scratch<float>("fatt.tmp", R * L * C);
  for (size_t b0 = 0; b0 < (size_t)L; b0 += R) {
    size_t bc = std::min(R, (size_t)L - b0), rows = bc * L;
    const float* src = pair + b0 * L * C;
    if (!starting) { gatherColumnsK<<<blocks(rows * C), 256, 0, STREAM>>>(pair, gath, L, C, b0, bc); src = gath; }
    layerNormH(src, xn, rows, C, A + "/query_norm", blk);
    ltGemm(xn, w.qkvg, qkvg, true, rows, C, 4 * Wp, w.qkvgBias, false, 0.f);
    flashGrid<half>(qkvg, bias, stride, pairOnes ? nullptr : pairMask, o, L, H, w.Dp, b0, bc, !starting,
                    1.f / sqrtf((float)w.D));
    if (starting) {
      ltGemm(o, w.out, dst + b0 * L * C, false, rows, Wp, C, P(A + "/attention/output_b", blk), false, 1.f);
    } else {
      ltGemm(o, w.out, tmp, false, rows, Wp, C, P(A + "/attention/output_b", blk), false, 0.f);
      addColumnsK<<<blocks(rows * C), 256, 0, STREAM>>>(dst, tmp, L, C, b0, bc);
    }
  }
}
#else
;
#endif

// The triangle attention on af3's fused grid kernels: LN + q/k/v/gate (+ the gate bias) + the pair
// bias projection in one kernel reading the ending node's rows transposed where they lie, the flash
// kernel, and the output projection (+ its bias) added into the pair - transposed in place for the ending
// node, so no gather, no scatter and no LN'd copy of the pair. One pass whenever roomFor fits q/k/v/gate,
// output, f8 buffers and the triangle's five planes (the bias written by the same kernel); else the bias
// first (LN + projection, chunked), then the rows a chunk at a time.
inline int af2GridBiasStride(int n) {
  static const bool hop = hopperKernels();
  const int a = (!hop || n > 1400) ? 8 : (n % 64 >= 1 && n % 64 <= 16) ? 16 : 64;
  return (n + a - 1) / a * a;
}
inline void zeroTgBiasPadding(half* bias, int H, int L, int stride) {
  size_t biasN = (size_t)H * L * stride;
  static LF_TLS half* zPtr = nullptr; static LF_TLS size_t zN = 0;
  static LF_TLS int zL = 0, zS = 0; static LF_TLS uint64_t zRel = 0;
  if (stride != L && (bias != zPtr || biasN > zN || L != zL || stride != zS || SCRATCH_RELEASES != zRel)) {
    CK(cudaMemset2DAsync(bias + L, (size_t)stride * sizeof(half), 0, (size_t)(stride - L) * sizeof(half), (size_t)H * L, STREAM));
    zPtr = bias; zN = biasN; zL = L; zS = stride; zRel = SCRATCH_RELEASES;
  }
}
inline void zeroTriangleBiasPadding(half* bias, int H, int L, int stride) {
  size_t biasN = (size_t)H * L * stride;
  static LF_TLS half* zeroedBias = nullptr; static LF_TLS size_t zeroedBiasN = 0;
  static LF_TLS int zeroedBiasL = 0; static LF_TLS uint64_t zeroedBiasRel = 0;
  const bool sharedBias = SHARED_SLOT.count("fbias.bias") != 0;
  if (stride != L && (sharedBias || bias != zeroedBias || biasN > zeroedBiasN || L != zeroedBiasL || SCRATCH_RELEASES != zeroedBiasRel)) {
    // padding columns [L, stride): once per private buffer/length, and at every use once aliased to a shared slot
    CK(cudaMemset2DAsync(bias + L, (size_t)stride * sizeof(half), 0, (size_t)(stride - L) * sizeof(half), (size_t)H * L, STREAM));
    zeroedBias = sharedBias ? nullptr : bias; zeroedBiasN = biasN; zeroedBiasL = L; zeroedBiasRel = SCRATCH_RELEASES;
  }
}
#ifndef LF_TC5_AF2_GRID
#define LF_TC5_AF2_GRID 1
#endif
#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
#include "tc5af2gridhost.cuh"
#endif
#include "af2grid12host.cuh"
#include "af2gouttr12host.cuh"
#include "af2flash8_12host.cuh" // (Blackwell: 2-CTA/SM RR=4 FP32-accum FP8 pair attention, LF_AF2_FLASH8_12)
#if LF_AF2_ATTN89
// Mathematically bounded E4M3 weight cache for 724 TFLOP/s mma8h (FP16-accum) projections on sm_89 (--approx opt-in).
// Load-time prepared via prepareModel() (outside capture, zero capturingNow() / roomFor() branching during replay).
// Adapted from af3/src/gin8h12host.cuh (THE BEER-WARE LICENSE, Revision 42).
namespace af2W8h {
struct W {
  __nv_fp8_e4m3* wt = nullptr;
  float inv[4] = {1.f, 1.f, 1.f, 1.f};
  const half* src = nullptr;
  const float* g = nullptr;
  const float* b = nullptr;
  bool ok = false;
};
struct State {
  std::map<std::string, W> cache;
  bool hooked = false;
  bool prepared = false;
};
inline State& state() {
  static LF_TLS State s;
  return s;
}
inline void clearCache() {
  State& s = state();
  if (!s.cache.empty() && !capturingNow()) CK(cudaStreamSynchronize(STREAM));
  for (auto& kv : s.cache) {
    if (kv.second.wt) CK(lfFree(kv.second.wt));
  }
  s.cache.clear();
  s.prepared = false;
}
inline const W* lookup(const std::string& key, const half* Wsrc, const float* g = nullptr, const float* b = nullptr) {
  const auto& m = state().cache;
  auto it = m.find(key);
  if (it != m.end() && it->second.src == Wsrc && it->second.g == g && it->second.b == b)
    return it->second.ok ? &it->second : nullptr;
  return nullptr;
}
inline bool packQkvg(const std::string& key, const half* Wsrc, const float* g, const float* b,
                     int K, int N, float xnScale) {
  State& st = state();
  auto it = st.cache.find(key);
  if (it != st.cache.end() && it->second.src == Wsrc && it->second.g == g && it->second.b == b)
    return true;
  if (!Wsrc || !g || !b) return false;
  if (it != st.cache.end()) {
    if (it->second.wt) { if (!capturingNow()) CK(cudaStreamSynchronize(STREAM)); CK(lfFree(it->second.wt)); }
    st.cache.erase(it);
  }

  std::vector<half> hw((size_t)K * N);
  std::vector<float> hg(K), hb(K);
  CK(cudaMemcpyAsync(hw.data(), Wsrc, hw.size() * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hg.data(), g, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hb.data(), b, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));

  W entry; entry.src = Wsrc; entry.g = g; entry.b = b;
  double gm = 0., b2 = 0., cm = 0.;
  bool ok = true;
  for (int c = 0; c < K; ++c) {
    if (!std::isfinite(hg[c]) || !std::isfinite(hb[c])) { ok = false; break; }
    gm = std::max(gm, (double)fabsf(hg[c]));
    b2 += (double)hb[c] * hb[c];
    cm = std::max(cm, sqrt((double)(K - 1)) * fabsf(hg[c]) + fabsf(hb[c]));
  }
  ok = ok && std::isfinite(gm) && std::isfinite(b2) && std::isfinite(cm) &&
       (cm * (1. + ldexp(1., -11)) * (double)xnScale < 448.);
  const double xA = (sqrt((double)K) * gm + sqrt(b2)) * (double)xnScale * (1. + ldexp(1., -11)) * (1. + ldexp(1., -4))
                    + sqrt((double)K) * ldexp(1., -10);
  if (!std::isfinite(xA)) ok = false;
  const int qSize = N / 4;
  float scales[4] = {1.f, 1.f, 1.f, 1.f};
  for (int q = 0; ok && q < 4; ++q) {
    double wm = 0., nm = 0.;
    for (int col = q * qSize; ok && col < (q + 1) * qSize; ++col) {
      double s2 = 0.;
      for (int k = 0; k < K; ++k) {
        const double v = __half2float(hw[(size_t)k * N + col]);
        if (!std::isfinite(v)) { ok = false; break; }
        wm = std::max(wm, fabs(v));
        s2 += v * v;
      }
      if (!ok || !std::isfinite(s2)) { ok = false; break; }
      nm = std::max(nm, sqrt(s2));
    }
    if (!ok || !std::isfinite(wm) || !std::isfinite(nm)) { ok = false; break; }
    int e = 0;
    if (wm > 0.) {
      while (wm * ldexp(1., e + 1) <= 448.) ++e;
      while (wm * ldexp(1., e) > 448.) --e;
    }
    if (e > 14) e = 14;
    if (q < 3) {
      auto bound = [&](int ex) { return xA * (nm * ldexp(1., ex) * (1. + ldexp(1., -4)) + sqrt((double)K) * ldexp(1., -10)); };
      while (e >= -14 && bound(e) > 16384.) --e;
      if (e < -14 || !std::isfinite(bound(e)) || !(bound(e) <= 16384.)) { ok = false; break; }
    }
    scales[q] = ldexpf(1.f, e);
    entry.inv[q] = ldexpf(1.f, -e);
  }
  entry.ok = ok;
  if (ok) {
    if (keptMalloc(&entry.wt, (size_t)N * K) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    attn89::tu_quantW8h(Wsrc, entry.wt, K, N, 4, scales, STREAM);
  }
  st.cache[key] = entry;
  return true;
}
inline bool packOut(const std::string& key, const half* Wsrc, int K, int N, float maxColNorm = 128.f) {
  State& st = state();
  auto it = st.cache.find(key);
  if (it != st.cache.end() && it->second.src == Wsrc) return true;
  if (!Wsrc) return false;
  if (it != st.cache.end()) {
    if (it->second.wt) { if (!capturingNow()) CK(cudaStreamSynchronize(STREAM)); CK(lfFree(it->second.wt)); }
    st.cache.erase(it);
  }

  std::vector<half> hw((size_t)K * N);
  CK(cudaMemcpyAsync(hw.data(), Wsrc, hw.size() * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));

  W entry; entry.src = Wsrc;
  bool ok = true;
  double wm = 0., nm = 0.;
  for (int col = 0; ok && col < N; ++col) {
    double s2 = 0.;
    for (int k = 0; k < K; ++k) {
      const double v = __half2float(hw[(size_t)k * N + col]);
      if (!std::isfinite(v)) { ok = false; break; }
      wm = std::max(wm, fabs(v));
      s2 += v * v;
    }
    if (!ok || !std::isfinite(s2)) { ok = false; break; }
    nm = std::max(nm, sqrt(s2));
  }
  if (!std::isfinite(wm) || !std::isfinite(nm)) ok = false;
  int e = 0;
  if (ok && wm > 0.) {
    while (wm * ldexp(1., e + 1) <= 448.) ++e;
    while (wm * ldexp(1., e) > 448.) --e;
  }
  if (e > 14) e = 14;
  auto bound = [&](int ex) { return (double)maxColNorm * (nm * ldexp(1., ex) * (1. + ldexp(1., -4)) + sqrt((double)K) * ldexp(1., -10)); };
  if (ok) {
    while (e >= -14 && bound(e) > 16384.) --e;
    ok = (e >= -14 && std::isfinite(bound(e)) && bound(e) <= 16384.);
  }
  entry.ok = ok;
  float scale = ldexpf(1.f, e);
  entry.inv[0] = ldexpf(1.f, -e);
  if (entry.ok) {
    if (keptMalloc(&entry.wt, (size_t)N * K) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    attn89::tu_quantW8h(Wsrc, entry.wt, K, N, 1, &scale, STREAM);
  }
  st.cache[key] = entry;
  return true;
}
inline void prepareModel() {
  State& st = state();
  if (!st.hooked) { FORGET_HOOKS.push_back([] { clearCache(); }); st.hooked = true; }
  if (st.prepared || capturingNow()) return;
  if (!FAST || !fp8Tensor() || LF_FP8_EMULATE || !f8m::on() || !attn89::on()) return;
  (void)msa8x::on8();
  (void)fl90::pvOvfDev();
  if (LF_PAIR_FP16) {
    st.prepared = true;
    return;
  }
  auto prepStack = [&](const char* S, const char* countKey) -> bool {
    const int nblk = (int)dimW(countKey, 0);
    for (int b = 0; b < nblk; ++b) {
      for (const char* side : { "triangle_attention_starting_node", "triangle_attention_ending_node" }) {
        const std::string A = std::string(S) + side;
        AttnW w = attnWeights(A + "/attention", b, 128);
        if (w.H * w.Dp != 128 || w.H > 8) continue;
        const std::string key = A + "#" + std::to_string(b);
        const half* Wb = paddedFeat2dWeight(P(A + "/feat_2d_weights", b), 128, w.H);
        (void)f8m::weight(key + "/wb", Wb, 128, 16);
        if (!packQkvg(key + "/qkvg8h", w.qkvg, P(A + "/query_norm/scale", b), P(A + "/query_norm/offset", b),
                      128, 512, attn89::XN_SCALE_H) ||
            !packOut(key + "/out8h", w.out, 128, 128, 128.f)) {
          return false;
        }
      }
    }
    return true;
  };
  if (!prepStack("evoformer/extra_msa_stack/", "evoformer/extra_msa_stack/msa_transition/transition1/weights") ||
      !prepStack("evoformer/evoformer_iteration/", "evoformer/evoformer_iteration/msa_transition/transition1/weights")) {
    clearCache();
    return;
  }
  st.prepared = true;
}
}  // namespace af2W8h
#endif
#if LF_AF2_SEER_SM12
static LF_TLS bool AF2_SEER_SM12_OK = false;
#endif
template <int C = 128>
inline void triangleAttentionGrid(float* pair, const float* pairMask, int L, const std::string& A, int blk,
                                  bool starting, bool pairOnes, float* dst)
#if LF_BODY_AF2E
{
  size_t pairs = (size_t)L * L;
  AttnW w = attnWeights(A + "/attention", blk, C);
  const bool tr = !starting;
#if LF_AF2_PAIR_FUSE
  const bool fusedRowGin = (C == 128) && !tr && tout90::FUSE_GIN.done;
  const bool fusedColGin = (C == 128) &&  tr && gout90::FUSE_GIN.done;
#else
  constexpr bool fusedRowGin = false, fusedColGin = false;
#endif
#if LF_AF2_PAIRFUSE80
  const bool fusedRowGin80 = (C == 128) && !tr && af2pf80::FUSE_GIN.done && af2pf80::FUSE_GIN.n == L;
  const bool fusedColGin80 = (C == 128) &&  tr && af2pf80::FUSE_GOUT_GIN.done && af2pf80::FUSE_GOUT_GIN.n == L;
#else
  constexpr bool fusedRowGin80 = false, fusedColGin80 = false;
#endif
  int H = w.H, Wp = H * w.Dp;
  int stride = fusedRowGin ? tout90::FUSE_GIN.stride
             : fusedColGin ? gout90::FUSE_GIN.stride
             : fusedRowGin80 ? af2pf80::FUSE_GIN.stride
             : fusedColGin80 ? af2pf80::FUSE_GOUT_GIN.stride
             : (LF_AF2_PAIR_FUSE && C == 128 && PAIR16 && hopperKernels() ? af2GridBiasStride(L) : (L + 7) / 8 * 8);
  const float *lnS = P(A + "/query_norm/scale", blk), *lnO = P(A + "/query_norm/offset", blk);
  const float* ob = P(A + "/attention/output_b", blk);
  const half* Wb = paddedFeat2dWeight(P(A + "/feat_2d_weights", blk), C, H);
  size_t biasN = (size_t)H * L * stride;
  half* bias = fusedRowGin ? tout90::FUSE_GIN.bias
             : fusedColGin ? gout90::FUSE_GIN.bias
             : fusedRowGin80 ? af2pf80::FUSE_GIN.bias
             : fusedColGin80 ? af2pf80::FUSE_GOUT_GIN.bias
             : scratch<half>("fbias.bias", biasN);
  if (!fusedRowGin && !fusedColGin && !fusedRowGin80 && !fusedColGin80) zeroTriangleBiasPadding(bias, H, L, stride);
  const float* mask = pairOnes ? nullptr : pairMask;
  float scale = 1.f / sqrtf((float)w.D);
  // FP8 attention where the card has it (af3's flash8Run): k and v written e4m3 by the projection
  // (from 256 residues: on a Colab RTX PRO 6000 the e4m3 form took a 68-residue fold 53 -> 60 ms - gridInK writing k8/v8 at
  // 2.5x its time, flash8 no faster than the f16 kernel's five key tiles - and is level at 261, 729 -> 662 at 522)
#if LF_AF2_ATTN89
  const bool f8 = w.Dp == 32 && !mask && fp8Attn() && L >= ((attn89::on() && !(PAIR16 && LF_PAIR_FP16)) ? 192 : 256);
#else
  const bool f8 = w.Dp == 32 && !mask && fp8Attn() && L >= 256;
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
  const bool pf80Block12 = fusedRowGin80 || fusedColGin80 ||
                           (C == 128 && !tr && dst == pair && af2pf80::FUSE_GOUT_GIN.want) ||
                           (C == 128 &&  tr && dst == pair && af2pf80::FUSE_TRANS.want);
  const bool useAf2Grid12 = !fusedRowGin && !fusedColGin && !pf80Block12 && !FLASH_QHI &&
                            af2grid12::canUse(f8, PAIR16, C, Wp, w.Dp, mask != nullptr, dst == pair, H);
  const bool useGo12F16 = !fusedRowGin && !fusedColGin && !pf80Block12 && !FLASH_QHI && !useAf2Grid12 && !f8 && !f8m::on() &&
                          go12::on() && PAIR16 && !LF_PAIR_FP16 && C == 128 && Wp == 128 && w.Dp == 32 &&
                          !mask && dst == pair && fitsSmem(go12::gridOutGSmem());
#else
  constexpr bool useAf2Grid12 = false, useGo12F16 = false;
#endif
  // every row in one pass whenever the card has the room for its q/k/v/gate and output (what they already
  // hold counted, so each pass decides alike) - not below a fixed 32nd of the card: at 1,566 residues
  // 17.43 -> 16.43 s, at 2,088 35.80 -> 34.19 s (peak 7.9 -> 10.7 and 12.0 -> 17.1 GB on 40 GB); the
  // chunked form only where the memory is not there (roomFor).
  // 🔴 The room asked for includes the triangle multiplication's whole form. These buffers
  // stay held while it runs, and starved of them it blocks - at 2,610 residues the one-pass grid took the
  // memory and the fold went 63.7 -> 104.4 s
  const size_t triRoomBytes = af2TriangleRoom(L, C);
#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
  const bool tc5Vt8 = C == 128 && PAIR16 && !LF_PAIR_FP16 && f8 && Wp == 128 && H <= 16 && L >= 384 &&
                      !fusedRowGin && !fusedColGin && tc5af2grid::ready();
#else
  constexpr bool tc5Vt8 = false;
#endif
  // A failed TC5 launch can clear vt8. The generic projection can also need
  // packed K and V, followed by a separate transpose in flash8Run.
  const bool directVt = f8 && ((ccMajor() == 12 && L >= 512) || useAf2Grid12 || tc5Vt8);
  const bool kOnly = directVt && !tc5Vt8 && f8p::gridIn8Warps(C, 4 * Wp, pairs, bias != nullptr, H);
  const size_t kvBytes = f8 ? pairs * Wp * (kOnly ? 1u : 2u) : 0;
  const size_t vtBytes = f8 ? (size_t)L * Wp * ((L + 63) / 64 * 64) : 0;
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
  const bool af2SpPairWant =
      af2sp::foldActive() &&
      !(af2sp::SEER16_ACTIVE && !fp8TriHopper()) &&
      !f8 && PAIR16 && C == 128 && Wp == 128 && H == 4 && w.Dp == 32 &&
      !mask && dst == pair && !FLASH_QHI &&
      L >= af2sp::minN(false, fp8TriHopper()) && L <= af2sp::maxN() &&
      af2sp::pairEligible(A, blk, starting);
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
  if (fusedRowGin || fusedColGin || fusedRowGin80 || fusedColGin80 ||
      (!(af2sp80::forceChunk() && af2sp80::isPassActive()) &&
       roomFor(((pairs + 128) * 4 * Wp + pairs * Wp) * 2 + kvBytes + vtBytes + triRoomBytes,
               {"tg.qkvg", "tg.bias", "fatt.qkvg", "fatt.o", "fatt.kv8", "attn.vt8", "ftri.a8", "ftri.b8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf", "ftriab.abf", "ftriab.bbf"}))) {
#else
  if (fusedRowGin || fusedColGin || fusedRowGin80 || fusedColGin80 ||
      roomFor(((pairs + 128) * 4 * Wp + pairs * Wp) * 2 + kvBytes + vtBytes + triRoomBytes,
              {"tg.qkvg", "tg.bias", "fatt.qkvg", "fatt.o", "fatt.kv8", "attn.vt8", "ftri.a8", "ftri.b8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf", "ftriab.abf", "ftriab.bbf"})) {
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
    if (!fusedRowGin && !fusedColGin && !fusedRowGin80 && !fusedColGin80 && !FLASH_QHI &&
        af2_pair_ada::canUseGrid(f8, PAIR16, C, Wp, w.Dp, mask != nullptr, dst == pair, H, L)) {
      if (af2_pair_ada::runGridAttn(A + "#" + std::to_string(blk), pair, lnS, lnO, w, ob, Wb, bias,
                                    L, H, stride, tr, scale))
        return;
    }
#endif
#if LF_AF2_ATTN89
    // Ada sm_89 (--approx opt-in, LF_AF2_ATTN89=1): end-to-end 724 TFLOP/s TriAttn
    // (af2GridIn8hK -> af2Flash8hK -> gridOut8hK, load-time prepared weights, zero extra VRAM)
    if (f8 && attn89::on() && !(PAIR16 && LF_PAIR_FP16) && !fusedRowGin && !fusedColGin && !fusedRowGin80 && !fusedColGin80 && !FLASH_QHI &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && C == 128 && Wp == 128 && H <= 8 &&
        !mask && (stride % 8) == 0 && (fl90::pvOvfSlot() || !capturingNow())) {
      unsigned* pvOvf = fl90::pvOvfSlot();
      if (!pvOvf) pvOvf = fl90::pvOvfDev();
      const af2W8h::W* w8in  = pvOvf ? af2W8h::lookup(A + "#" + std::to_string(blk) + "/qkvg8h", w.qkvg, lnS, lnO) : nullptr;
      const af2W8h::W* w8out = pvOvf ? af2W8h::lookup(A + "#" + std::to_string(blk) + "/out8h", w.out) : nullptr;
      if (pvOvf && w8in && w8out) {
        const bool pairBf16 = PAIR16 && !LF_PAIR_FP16;
        const int NK = (L + 63) / 64 * 64;
        const f8m::W& wb8 = f8m::weight(A + "#" + std::to_string(blk) + "/wb", Wb, 128, 16);
        const size_t plane = pairs * (size_t)Wp;
        uint8_t* pack = scratch<uint8_t>("fatt.qkvg", 3u * plane);
        uint8_t* Q8  = pack;
        uint8_t* K8  = pack + plane;
        uint8_t* G8  = pack + 2u * plane;
        uint8_t* Vt8 = scratch<uint8_t>("attn.vt8", (size_t)L * Wp * NK);
        uint8_t* O8  = scratch<uint8_t>("fatt.o", plane);
        const float xs = attn89::XN_SCALE_H;
        fl90::PV_HACC_USED = true;
        attn89::tu_gridIn8hTri(pairBf16, pair, lnS, lnO, w8in->wt, w.qkvgBias,
                               w8in->inv[0] / xs * scale * LOG2E, w8in->inv[1] / xs, w8in->inv[2] / xs, w8in->inv[3] / xs,
                               wb8.wt, wb8.inv / xs, Q8, K8, Vt8, G8, bias, L, NK, H, stride, tr, tr, pvOvf, STREAM);
        attn89::tu_flash8hMsa(false, Q8, K8, Vt8, G8, bias, stride, O8, L, NK, H, L, pvOvf, STREAM);
        attn89::tu_gridOut8h(pairBf16, O8, w8out->wt, w8out->inv[0] / attn89::O8_SCALE, ob, dst, L, 0, pairs, tr, pvOvf, STREAM);
        fl90::GATE_OUT = fl90::GateOut{};
        return;
      }
    }
#endif
    half* qkvg = fusedRowGin ? tout90::FUSE_GIN.out
               : fusedColGin ? gout90::FUSE_GIN.out
               : fusedRowGin80 ? af2pf80::FUSE_GIN.out
               : fusedColGin80 ? af2pf80::FUSE_GOUT_GIN.out
               : scratch<half>("fatt.qkvg", (pairs + 128) * 4 * Wp);
    uint8_t* kv8 = f8 ? scratch<uint8_t>("fatt.kv8", kvBytes) : nullptr;
    uint8_t* vt8 = directVt ? scratch<uint8_t>("attn.vt8", vtBytes) : nullptr;
    // (a Hopper card: the gate made by the output kernel from the pair, q, k and v alone projected and the attention af3's own four-query
    // kernels - flash90.cuh's GATE_OUT, as pairtrack.cuh asks for it)
    static const bool gateOutOn = hopperKernels();
    fl90::GATE_OUT = fl90::GateOut{};
    fl90::GATE_OUT.want = gateOutOn && !f8 && PAIR16 && C == 128 && Wp == 128 && H == 4 && !mask && dst == pair && L >= h90Min() &&
                          L >= 64;
    if (fl90::GATE_OUT.want) fl90::GATE_OUT.qs = scale * LOG2E;
#if LF_AF2_SEER_ON
    if (fl90::GATE_OUT.want && fl90::SPARSE_PASS) {
      if (fusedRowGin) { fl90::GATE_OUT.sparseOk = tout90::FUSE_GIN.sparseOk; }
      else if (fusedColGin) { fl90::GATE_OUT.sparseOk = gout90::FUSE_GIN.sparseOk; }
    }
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    go12::GATE_OUT12 = go12::GateOut12{};
    af2grid12::STATE = af2grid12::GateState{};
    if (useAf2Grid12 || useGo12F16) {
      go12::GATE_OUT12.want  = true;
      go12::GATE_OUT12.Wq    = w.qkvg;
      go12::GATE_OUT12.gamma = lnS;
      go12::GATE_OUT12.beta  = lnO;
      go12::GATE_OUT12.qb    = w.qkvgBias ? w.qkvgBias + 3 * Wp : nullptr;
    }
#endif
    bool usedQ8 = false;
    if (fusedRowGin) {
      if (!fl90::GATE_OUT.want) { fprintf(stderr, "af2 triangle attention: toutGin90 handoff mismatch\n"); lfExit(1); }
      fl90::GATE_OUT.in = true;
      fl90::GATE_OUT.k8 = tout90::FUSE_GIN.k8;
      fl90::GATE_OUT.q8 = tout90::FUSE_GIN.q8;
      fl90::GATE_OUT.q16Pre = tout90::FUSE_GIN.q16Pre;
      fl90::GATE_OUT.qs = tout90::FUSE_GIN.qs;
      fl90::GATE_OUT.vScale = tout90::FUSE_GIN.vScale;
      fl90::GATE_OUT.Wq = tout90::FUSE_GIN.Wq;
      fl90::GATE_OUT.gamma = tout90::FUSE_GIN.g_gin;
      fl90::GATE_OUT.beta = tout90::FUSE_GIN.b_gin;
      fl90::GATE_OUT.qb = w.qkvgBias;
      tout90::FUSE_GIN = {};
    } else if (fusedColGin) {
      if (!fl90::GATE_OUT.want) { fprintf(stderr, "af2 triangle attention: goutgGin90 handoff mismatch\n"); lfExit(1); }
      fl90::GATE_OUT.in = true;
      fl90::GATE_OUT.k8 = gout90::FUSE_GIN.k8;
      fl90::GATE_OUT.q8 = gout90::FUSE_GIN.q8;
      fl90::GATE_OUT.q16Pre = gout90::FUSE_GIN.q16Pre;
      fl90::GATE_OUT.qs = gout90::FUSE_GIN.qs;
      fl90::GATE_OUT.vScale = gout90::FUSE_GIN.vScale;
      fl90::GATE_OUT.Wq = gout90::FUSE_GIN.WqCol;
      fl90::GATE_OUT.gamma = gout90::FUSE_GIN.gmQ;
      fl90::GATE_OUT.beta = gout90::FUSE_GIN.btQ;
      fl90::GATE_OUT.qb = w.qkvgBias;
      gout90::FUSE_GIN = {};
#if LF_AF2_PAIRFUSE80
    } else if (fusedRowGin80) {
      af2pf80::FUSE_GIN = {};
    } else if (fusedColGin80) {
      af2pf80::FUSE_GOUT_GIN = {};
#endif
#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
    } else if (tc5af2grid::tryOnePass<C>(A + "#" + std::to_string(blk), f8, PAIR16, pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg,
                                         L, pairs, tr, Wb, bias, H, Wp, stride, kv8, vt8)) {
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    } else if (useAf2Grid12 &&
               af2grid12::runIn(A + "#" + std::to_string(blk), f8, usedQ8, pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg,
                                L, 0, L, tr, Wb, bias, H, stride, tr, kv8, vt8, f8 ? scale * LOG2E : 0.f)) {
#endif
    } else if (!f8p::gridIn8(A + "#" + std::to_string(blk), pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, 0, pairs, tr, Wb, bias, H, stride, tr, kv8, vt8, C, 4 * Wp)) {
      // gridInRaw can choose a tile without a transposed store.
      vt8 = nullptr;
      if (!gridInSets(pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, pairs, tr, Wb, bias, H, stride, kv8, C, 4 * Wp, tr))
        gridInRaw<C>(pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, 0, pairs, tr, Wb, bias, H, stride, tr, kv8, ccMajor() == 12 && !useGo12F16, vt8);
    }
    half* o = scratch<half>("fatt.o", pairs * Wp);
    if (f8) {
#if LF_AF2_SEER_SM12
      const int spBase1 = (C == 128 && AF2_SEER_SM12_OK && dst == pair && BW_SELECTOR.n == L) ? 0 : -1;
      if (spBase1 >= 0) BW_SELECTOR.biasReady = false;
#endif
#if LF_AF2_FLASH8_12 && LF_GATE_OUT_SM12
      if (!af2flash8::run(qkvg, kv8, vt8, bias, stride, o, L, H, (size_t)L, usedQ8))
#endif
      flash8Run(qkvg, kv8, vt8 ? vt8 : kv8 + pairs * Wp, bias, stride, o, L, H, L, scale, nullptr, -1, vt8 != nullptr, true, usedQ8
#if LF_AF2_SEER_SM12
#if LF_GRID_QG_PACK
                , false
#endif
#if LF_VSMOOTH_SM89
                , nullptr
#endif
#if LF_VSMOOTH_SM100
                , nullptr
#endif
                , true, spBase1
#endif
      );
    }
#if LF_TC5_AF2_ATTN && defined(LF_FLASH90_LINKED)
    else if (!mask && !FLASH_QHI && w.Dp == 32 && !fl90::GATE_OUT.in &&
             tc5af2attn::tryRow<half>(qkvg, bias, stride, o, L, H, (size_t)L, scale, 0, 0, 0, 0, 1.f)) {}
#endif
#if LF_AF2_FLASH16_12
    else if (af2flash16::runPair(qkvg, bias, stride, mask, o, L, H, w.Dp, (size_t)L, scale)) {}
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    else if (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::GATE_OUT.in && !FLASH_QHI &&
             af2sp80::triEligible(A.c_str(), blk, L, stride, H, w.Dp, C, mask != nullptr)) {
      const int nkKeep = af2sp80::triNkKeep(L);
      const size_t spBytes = af2sp80::metaBytes(L, (size_t)L, H, nkKeep);
      char* spMeta = scratch<char>("fatt.sp80.meta", spBytes);
      if (!af2sp80::launchF16(qkvg, bias, stride, o, L, H, (size_t)L, scale,
                              nkKeep, spMeta, fl90::pvOvfDev(), STREAM)) {
        fprintf(stderr, "af2 triangle attention: af2sp80 launch failed (L=%d, rows=%d, stride=%d)\n", L, L, stride);
        lfExit(1);
      }
      fl90::PV_HACC_USED = true;
    }
#endif
#if LF_AF2_FLASH80
    else if (!mask && !FLASH_QHI && w.Dp == 32 && flash80::on() && (!LF_FLASH80_V2 || L >= 768) &&
             flash2RWideKeysFor(L) && L >= 64 && (stride % 8) == 0) {
      af2Flash80Run<false>(qkvg, bias, stride, o, L, H, L, scale);
    }
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    else {
      af2sp::SpReq af2PairReq{};
      if (af2SpPairWant) {
        af2PairReq = { false, L, L, 0 };
        fl90::AF2_SP_FN = &af2sp::spSelectHook;
        fl90::AF2_SP_CTX = &af2PairReq;
      }
      flashGrid<half>(qkvg, bias, stride, mask, o, L, H, w.Dp, 0, L, tr, scale);
      fl90::AF2_SP_FN = nullptr;
      fl90::AF2_SP_CTX = nullptr;
    }
#else
    else flashGrid<half>(qkvg, bias, stride, mask, o, L, H, w.Dp, 0, L, tr, scale);
#endif
    if (gout90::FUSE_GIN.want) {
      if (!tr && fl90::GATE_OUT.want && fl90::GATE_OUT.att && !f8 && PAIR16 && gridbias90::enabled()) {
        gout90::FUSE_GIN.out = qkvg;
        gout90::FUSE_GIN.bias = bias;
        gout90::FUSE_GIN.stride = stride;
      } else {
        gout90::FUSE_GIN.want = false;
      }
    }
    // (the row direction's GEMM accumulates into an f32 pair; a bf16 pair takes gridOutK in both directions -
    // an f16 product and an add pass were 6-10 ms slower a 494-residue fold)
    // (an f32 pair on sm_12x too: there cuBLASLt runs that GEMM's bias-and-accumulate epilogue as a second kernel over the
    // pair - on Colab's RTX PRO 6000 54 calls of cublasLt's globalKernel a 2,500-residue pass, and timing its other
    // candidates found none without it)
#if LF_AF2_PAIRFUSE80
    bool outFused80 = false;
    if (C == 128 && !tr && !f8 && dst == pair && af2pf80::FUSE_GOUT_GIN.want)
      outFused80 = af2pf80::runGoutGin(o, w.out, ob, dst, qkvg, bias, L, H, stride);
    else if (C == 128 && tr && dst == pair && af2pf80::FUSE_TRANS.want)
      outFused80 = af2pf80::runGoutTrans(o, w.out, ob, dst,
                                         [&] { return transitionW1Tiles<true>(af2pf80::FUSE_TRANS.W1, 128, af2pf80::FUSE_TRANS.I, 16); },
                                         L, 0, (size_t)L);
    if (!outFused80)
#endif
    {
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
    if (C == 128 && tr && dst == pair && af2gouttr12::runOutTrans(o, w.out, ob, dst, L, 0, pairs, tr)) {}
    else
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    if (af2grid12::runOut(o, w.out, ob, dst, L, 0, pairs, tr)) {}
    else
#endif
    if (!tr && !PAIR16 && ccMajor() != 12) ltGemm(o, w.out, dst, false, pairs, Wp, C, ob, false, 1.f);
    else gridOutRaw<C>(o, w.out, ob, dst, L, 0, pairs, tr, true, true);
    }
    if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) { fprintf(stderr, "af2 triangle attention: gin90 wrote no gate and no kernel after it made one\n"); lfExit(1); }
    fl90::GATE_OUT = fl90::GateOut{};
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    if (go12::GATE_OUT12.in && (!go12::GATE_OUT12.att || !go12::GATE_OUT12.out)) {
      fprintf(stderr, "af2 triangle attention: go12 wrote no gate and %s\n", go12::GATE_OUT12.att ? "gridOut did not make it" : "the attention read one");
      lfExit(1);
    }
    go12::GATE_OUT12 = go12::GateOut12{};
    af2grid12::STATE = af2grid12::GateState{};
#endif
    return;
  }
  {   // the bias, all of it before any row is attended (and before any is written): LN + the 16-column
      // projection in one kernel (lnHeadsK), laid out into `bias`
    size_t per = std::max<size_t>(1, std::min(pairs, AF2_CHUNK / 16));
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      lnHeadsRaw<16, C>(pairAdvance(pair, r0 * C), lnS, lnO, Wb, nullptr, r, bias, L, H, stride, tr, r0, nullptr);
    }
  }
  size_t R = std::max<size_t>(1, std::min<size_t>(L, AF2_CHUNK / ((size_t)L * 4 * Wp)));
#if LF_AF2_SEER_SM12
  const bool sp12Chunk = (C == 128 && f8 && AF2_SEER_SM12_OK && dst == pair && BW_SELECTOR.n == L);
  if (sp12Chunk) {
    if (R >= 4) R &= ~size_t(3);
    BW_SELECTOR.biasReady = false;
  }
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
  const bool sp80TriChunk = !f8 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !FLASH_QHI &&
      af2sp80::triEligible(A.c_str(), blk, L, stride, H, w.Dp, C, mask != nullptr);
  if (sp80TriChunk) R = af2sp80::alignChunkRows(R);
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
  // R is a memory limit. Some shapes cannot be partitioned into aligned chunks within it.
  const size_t spRows = af2SpPairWant ? af2sp::alignChunkSize((size_t)L, R) : 0;
  const bool af2SpPairChunk = spRows != 0 && spRows <= R;
  if (af2SpPairChunk) {
    gout90::FUSE_GIN.want = false;
    gout90::FUSE_TRANS.want = false;
    R = spRows;
  }
#endif
  half* qkvg = scratch<half>("fatt.qkvg", (R * L + 128) * 4 * Wp);
  half* o = scratch<half>("fatt.o", R * L * Wp);
#if defined(LF_AF2_SP80) && LF_AF2_SP80
  const int sp80NkKeep = sp80TriChunk ? af2sp80::triNkKeep(L) : 0;
  char* sp80Meta = sp80TriChunk ? scratch<char>("fatt.sp80.meta", af2sp80::metaBytes(L, R, H, sp80NkKeep)) : nullptr;
#endif
  uint8_t* kv8 = f8 ? scratch<uint8_t>("fatt.kv8", R * L * 2 * Wp) : nullptr;
  uint8_t* vt8Base = nullptr;
#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
  if (C == 128 && PAIR16 && !LF_PAIR_FP16 && f8 && Wp == 128 && L >= 384 && tc5af2grid::ready())
    vt8Base = scratch<uint8_t>("attn.vt8", R * (size_t)Wp * ((L + 63) / 64 * 64));
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
  if (!vt8Base && f8 && useAf2Grid12)
    vt8Base = scratch<uint8_t>("attn.vt8", R * (size_t)Wp * ((L + 63) / 64 * 64));
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
  int preparedBiasT = -1;
  for (size_t b0 = 0, bc = 0; b0 < (size_t)L; b0 += bc) {
    bc = af2SpPairChunk ? af2sp::nextChunkRows((size_t)L - b0, R) : std::min(R, (size_t)L - b0);
    size_t rows = bc * L;
#else
  for (size_t b0 = 0; b0 < (size_t)L; b0 += R) {
    size_t bc = std::min(R, (size_t)L - b0), rows = bc * L;
#endif
    uint8_t* vt8 = nullptr;
    bool usedQ8 = false;
    bool handledIn = false;
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    if (af2SpPairChunk) {
      fl90::GATE_OUT = fl90::GateOut{};
      fl90::GATE_OUT.want = true;
      fl90::GATE_OUT.qs = scale * LOG2E;
    }
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    go12::GATE_OUT12 = go12::GateOut12{};
    af2grid12::STATE = af2grid12::GateState{};
    if (useAf2Grid12 || useGo12F16) {
      go12::GATE_OUT12.want  = true;
      go12::GATE_OUT12.Wq    = w.qkvg;
      go12::GATE_OUT12.gamma = lnS;
      go12::GATE_OUT12.beta  = lnO;
      go12::GATE_OUT12.qb    = w.qkvgBias ? w.qkvgBias + 3 * Wp : nullptr;
    }
#endif
#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
    if (C == 128 && PAIR16 && !LF_PAIR_FP16 && Wp == 128 && L >= 384 && tc5af2grid::ready()) {
      const std::string key = A + "#" + std::to_string(blk);
      if (f8 && vt8Base) {
        handledIn = tc5af2grid::gridInTc2Vt8Run(key, PAIR16, pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, b0 * L, rows, tr, nullptr, nullptr, 0, 0, false, kv8, vt8Base, 0, rows);
        if (handledIn) vt8 = vt8Base;
      } else if (!f8) {
        handledIn = tc5af2grid::gridInTc2F16Run(key, PAIR16, pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, b0 * L, rows, tr, nullptr, nullptr, 0, 0, false, kv8, nullptr, 0, rows);
      }
    }
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    if (!handledIn && useAf2Grid12 &&
        af2grid12::runIn(A + "#" + std::to_string(blk), f8, usedQ8, pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg,
                         L, (int)b0, (int)bc, tr, nullptr, nullptr, 0, 0, false, kv8, vt8Base, f8 ? scale * LOG2E : 0.f)) {
      handledIn = true;
      vt8 = f8 ? vt8Base : nullptr;
    }
#endif
    if (!handledIn && !f8p::gridIn8(A + "#" + std::to_string(blk), pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, b0 * L, rows, tr, nullptr, nullptr, 0, 0, false, kv8, nullptr, C, 4 * Wp))
      gridInRaw<C>(pair, lnS, lnO, w.qkvg, w.qkvgBias, qkvg, L, b0 * L, rows, tr, nullptr, nullptr, 0, 0, false, kv8, ccMajor() == 12 && !useGo12F16);
    if (f8) {
#if LF_AF2_FLASH8_12 && LF_GATE_OUT_SM12
      if (!af2flash8::run(qkvg, kv8, vt8, bias, stride, o, L, H, bc, usedQ8))
#endif
      flash8Run(qkvg, kv8, vt8 ? vt8 : kv8 + rows * Wp, bias, stride, o, L, H, bc, scale, nullptr, -1, vt8 != nullptr, true, usedQ8
#if LF_AF2_SEER_SM12
#if LF_GRID_QG_PACK
                , false
#endif
#if LF_VSMOOTH_SM89
                , nullptr
#endif
#if LF_VSMOOTH_SM100
                , nullptr
#endif
                , true, (sp12Chunk && (b0 & 3) == 0 && R >= 4) ? (int)b0 : -1
#endif
      );
    }
#if LF_AF2_FLASH16_12
    else if (af2flash16::runPair(qkvg, bias, stride, mask, o, L, H, w.Dp, bc, scale)) {}
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    else if (sp80TriChunk) {
      if (!af2sp80::launchF16(qkvg, bias, stride, o, L, H, bc, scale,
                              sp80NkKeep, sp80Meta, fl90::pvOvfDev(), STREAM, b0 > 0)) {
        fprintf(stderr, "af2 triangle attention: af2sp80 chunk launch failed (L=%d, b0=%zu, bc=%zu, stride=%d)\n",
                L, b0, bc, stride);
        lfExit(1);
      }
      fl90::PV_HACC_USED = true;
    }
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    else {
      af2sp::SpReq af2PairReq{};
      if (af2SpPairChunk) {
        af2PairReq = { false, L, (int)bc, (int)b0, &preparedBiasT };
        fl90::AF2_SP_FN = &af2sp::spSelectHook;
        fl90::AF2_SP_CTX = &af2PairReq;
      }
      flashGrid<half>(qkvg, bias, stride, mask, o, L, H, w.Dp, b0, bc, tr, scale);
      fl90::AF2_SP_FN = nullptr;
      fl90::AF2_SP_CTX = nullptr;
    }
#else
    else flashGrid<half>(qkvg, bias, stride, mask, o, L, H, w.Dp, b0, bc, tr, scale);
#endif
#if LF_AF2_PAIRFUSE80
    if (C == 128 && tr && dst == pair && af2pf80::FUSE_TRANS.want &&
        af2pf80::runGoutTrans(o, w.out, ob, dst,
                              [&] { return transitionW1Tiles<true>(af2pf80::FUSE_TRANS.W1, 128, af2pf80::FUSE_TRANS.I, 16); },
                              L, b0, bc)) {}
    else
#endif
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
    if (C == 128 && tr && dst == pair && af2gouttr12::runOutTrans(o, w.out, ob, dst, L, b0 * L, rows, tr)) {}
    else
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    if (af2grid12::runOut(o, w.out, ob, dst, L, b0 * L, rows, tr)) {}
    else
#endif
    if (!tr && !PAIR16 && ccMajor() != 12) ltGemm(o, w.out, dst + b0 * L * C, false, rows, Wp, C, ob, false, 1.f);
    else gridOutRaw<C>(o, w.out, ob, dst, L, b0 * L, rows, tr, true, true);
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    if (af2SpPairChunk) {
      if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) {
        fprintf(stderr, "af2 triangle attention: chunk gin90 wrote no gate and no kernel after it made one\n");
        lfExit(1);
      }
      fl90::GATE_OUT = fl90::GateOut{};
    }
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
    if (go12::GATE_OUT12.in && (!go12::GATE_OUT12.att || !go12::GATE_OUT12.out)) {
      fprintf(stderr, "af2 triangle attention: chunk go12 wrote no gate and %s\n", go12::GATE_OUT12.att ? "gridOut did not make it" : "the attention read one");
      lfExit(1);
    }
    go12::GATE_OUT12 = go12::GateOut12{};
    af2grid12::STATE = af2grid12::GateState{};
#endif
  }
}
#else
;
#endif

LF_ONCE_AF2E void triangleAttention(float* pair, const float* pairMask, int L, int C, const std::string& S, int blk,
                              bool starting, bool pairOnes, float* dst)
#if LF_BODY_AF2E
{
  size_t pairs = (size_t)L * L;
  std::string A = S + (starting ? "triangle_attention_starting_node" : "triangle_attention_ending_node");
  int H = (int)dimW(A + "/attention/query_w", 2), D = (int)dimW(A + "/attention/query_w", 3);
  if (FAST && C == 128 && H * (D < 16 ? 16 : D) == 128 && H <= 16 && gridFusedFits(128)) {
    triangleAttentionGrid<128>(pair, pairMask, L, A, blk, starting, pairOnes, dst);
    return;
  }
  if (FAST && C == 64 && H * (D < 16 ? 16 : D) == 64 && H <= 16 && gridFusedFits(64)) {
    triangleAttentionGrid<64>(pair, pairMask, L, A, blk, starting, pairOnes, dst);
    return;
  }
  needF32Pair("af2 triangle attention (unfused)");
  if (FAST && shortPair(pairs, C)) { triangleAttentionChunked(pair, pairMask, L, C, A, blk, starting, pairOnes, dst); return; }
  if (FAST && pairOnes && !starting) {
    half* xn = scratch<half>("ftatt.xn", pairs * C);
    layerNormH(pair, xn, pairs, C, A + "/query_norm", blk);
    const half* bias = pairBiasFast(xn, L, C, H, P(A + "/feat_2d_weights", blk), nullptr, true);
    attentionCoreAcross(xn, L, L, C, A + "/attention", blk, bias, dst);
    return;
  }
  const float* x = pair; const float* mask = pairMask;
  float* tr = starting ? nullptr : scratch<float>("tatt.tr", pairs * C);
  float* mt = starting ? nullptr : scratch<float>("tatt.mask", pairs);
  // an all-ones mask adds 1e9 (1 - 1) = 0 to every logit, so it is skipped in both paths and never transposed
  if (!starting) { swap01(pair, tr, L, L, C); if (!pairOnes) swap01(pairMask, mt, L, L, 1); x = tr; mask = mt; }
  if (pairOnes) mask = nullptr;
  if (FAST) {
    half* xn = scratch<half>("ftatt.xn", pairs * C);
    layerNormH(x, xn, pairs, C, A + "/query_norm", blk);
    const half* bias = pairBiasFast(xn, L, C, H, P(A + "/feat_2d_weights", blk), nullptr);
    attentionCore(xn, L, L, C, A + "/attention", blk, mask, bias, dst, !starting);
    return;
  }
  float* xn = scratch<float>("tatt.xn", pairs * C);
  layerNorm(x, xn, pairs, C, A + "/query_norm", blk);
  float* proj = scratch<float>("tatt.proj", pairs * H);
  gemm(xn, P(A + "/feat_2d_weights", blk), proj, pairs, C, H);
  float* bias = scratch<float>("tatt.bias", pairs * H);
  pairBiasK<<<blocks(pairs * H), 256, 0, STREAM>>>(proj, nullptr, bias, L, H);
  float* out = scratch<float>("tatt.out", pairs * C);
  gatedAttention(xn, L, L, C, A + "/attention", blk, H, D, mask, bias, out, dst, starting ? 0 : L, starting ? 0 : L);
}
#else
;
#endif


LF_ONCE_AF2E void warmStackWeights(bool extraZeros = false, bool multimer = false, bool monomerTemplates = false,
                            int colPackRows = 0)
#if LF_BODY_AF2E
{
  if (!FAST) return;
  if (multimer || monomerTemplates) {
    const std::string TS = multimer ? "evoformer/template_embedding/single_template_embedding/template_embedding_iteration/"
                                    : "evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state/";
    int nb = (int)dimW(TS + "pair_transition/transition1/weights", 0);
    int Ht = (int)dimW(TS + "triangle_attention_starting_node/attention/query_w", 2);
    int Ip = (int)dimW(TS + "pair_transition/transition1/weights", 2);
    for (int b = 0; b < nb; ++b) {
      triFusedWeights(TS + "triangle_multiplication_outgoing", b, 64);
      triFusedWeights(TS + "triangle_multiplication_incoming", b, 64);
      paddedFeat2dWeight(P(TS + "triangle_attention_starting_node/feat_2d_weights", b), 64, Ht);
      paddedFeat2dWeight(P(TS + "triangle_attention_ending_node/feat_2d_weights", b), 64, Ht);
      attnWeights(TS + "triangle_attention_starting_node/attention", b, 64);
      attnWeights(TS + "triangle_attention_ending_node/attention", b, 64);
      transitionW1Tiles<true>(PH(TS + "pair_transition/transition1/weights", b), 64, Ip, 16);
    }
    if (multimer) {
      PH("evoformer/template_embedding/single_template_embedding/template_pair_embedding_8/weights");
      PH("evoformer/template_embedding/output_linear/weights");
    } else {
      PH("evoformer/template_embedding/attention/value_w");
      PH("evoformer/template_embedding/attention/output_w");
    }
  }
  int extraBlocks = (int)dimW("evoformer/extra_msa_stack/msa_transition/transition1/weights", 0);
  int mainBlocks = (int)dimW("evoformer/evoformer_iteration/msa_transition/transition1/weights", 0);
  for (int s = 0; s < 2; ++s) {
    bool extra = s == 0;
    const std::string S = extra ? "evoformer/extra_msa_stack/" : "evoformer/evoformer_iteration/";
    int nblk = extra ? extraBlocks : mainBlocks, C = extra ? 64 : 256;
    int H = (int)dimW(S + "msa_row_attention_with_pair_bias/attention/query_w", 2);
    int Ht = (int)dimW(S + "triangle_attention_starting_node/attention/query_w", 2);
    int I = (int)dimW(S + "msa_transition/transition1/weights", 2);
    int Ip = (int)dimW(S + "pair_transition/transition1/weights", 2);
    for (int b = 0; b < nblk; ++b) {
      if (!extra || !extraZeros) {
        opmWeights(S + "outer_product_mean", b, C);
        if (opm90af2::onApprox() && fp8TriHopper())
          msa90::weightHacc(S + "outer_product_mean#" + std::to_string(b) + "/output_w_hacc",
                            PH(S + "outer_product_mean/output_w", b), 32 * 32, 128);
        paddedFeat2dWeight(P(S + "msa_row_attention_with_pair_bias/feat_2d_weights", b), 128, H);
        AttnW rw = attnWeights(S + "msa_row_attention_with_pair_bias/attention", b, C, extra);
        if (extra) {
          attnWeights(S + "msa_row_attention_with_pair_bias/attention", b, C, false);
          transitionW1Tiles<true>(PH(S + "msa_transition/transition1/weights", b), 64, I, 16);
        } else {
          const half* w2 = augmentedWeight(S + "msa_transition/transition2/weights", b, P(S + "msa_transition/transition2/bias", b), I, C);
          biasFor(P(S + "msa_transition/transition1/bias", b), I, true);
          AttnW cw = attnWeights(S + "msa_column_attention/attention", b, C);
          attnVgWeight(cw, C);
          if (!MSA16_HALF) {
            const __nv_bfloat16* rwo = bf16Of(rw.out, (size_t)rw.H * rw.Dp * C);
            const __nv_bfloat16* cwo = bf16Of(cw.out, (size_t)cw.H * cw.Dp * C);
            if (C == 256 && rw.H * rw.Dp == 256) outln90::warm(rwo);
            if (C == 256 && cw.H * cw.Dp == 256) outln90::warm(cwo);
            bf16Of(PH(S + "msa_transition/transition1/weights", b), (size_t)C * I);
            bf16Of(w2, (size_t)(I + 8) * C);
            biasForBf16(P(S + "msa_transition/transition1/bias", b), I);
            if (!f8m::on()) {
              msatr90::warm(PH(S + "msa_transition/transition1/weights", b), PH(S + "msa_transition/transition2/weights", b), C, I);
              if (C == 256 && I == 1024)
                msatr90_3wg::warmF16(PH(S + "msa_transition/transition1/weights", b), PH(S + "msa_transition/transition2/weights", b));
              if (C == 256 && cw.H * cw.Dp == 256 && colpack90::on())
                ptc::kMajor(cw.qkvg, 256, 1024);
              if (C == 256 && cw.H * cw.Dp == 256 && colpack16::acceptsRows(colPackRows))
                colpack16::warm(cw.qkvg, cw.qkvgBias);
            } else {
              if (msatr90f8::on() && C == 256 && I == 1024) {
                f8m::weight(S + "msa_transition#" + std::to_string(b) + "/w1", PH(S + "msa_transition/transition1/weights", b), C, I);
                msatr90f8::warm(f8m::weight(S + "msa_transition#" + std::to_string(b) + "/w2", PH(S + "msa_transition/transition2/weights", b), I, C));
                if (msatr90_3wg::on())
                  msatr90_3wg::warmE8(S + "msa_transition#" + std::to_string(b),
                                      PH(S + "msa_transition/transition1/weights", b), PH(S + "msa_transition/transition2/weights", b));
                if (msa90::on() && C == 256 && rw.H * rw.Dp == 256) {
                  msa90::weightHacc(S + "msa_row_attention_with_pair_bias#" + std::to_string(b) + "/qkvg4", rw.qkvg, C, 4 * 256);
                  msa90::weightHacc(S + "msa_row_attention_with_pair_bias#" + std::to_string(b) + "/out4", rw.out, 256, C);
                }
                if (msa90::on() && C == 256 && cw.H * cw.Dp == 256) {
                  msa90::weightHacc(S + "msa_column_attention#" + std::to_string(b) + "/qkvg4", cw.qkvg, C, 4 * 256);
                  msa90::weightHacc(S + "msa_column_attention#" + std::to_string(b) + "/out4", cw.out, 256, C);
                }
              }
              if (rowfp8_90::on() && C == 256 && rw.H * rw.Dp == 256 && rowfp8_90::tu_ready(STREAM)) {
                f8m::weight(S + "msa_row_attention_with_pair_bias#" + std::to_string(b) + "/qkvg", rw.qkvg, C, 4 * 256);
                f8m::weight(S + "msa_row_attention_with_pair_bias#" + std::to_string(b) + "/out", rw.out, 256, C);
              }
              if (colfp8_90::on() && C == 256 && cw.H * cw.Dp == 256 && colfp8_90::tu_ready(STREAM) && rowfp8_90::tu_outLnReady(STREAM)) {
                f8m::weight(S + "msa_column_attention#" + std::to_string(b) + "/qkvg", cw.qkvg, C, 4 * 256);
                f8m::weight(S + "msa_column_attention#" + std::to_string(b) + "/out", cw.out, 256, C);
              }
            }
          }
        }
      }
      triFusedWeights(S + "triangle_multiplication_outgoing", b, 128);
      triFusedWeights(S + "triangle_multiplication_incoming", b, 128);
#if LF_AF2_PAIRFUSE80
      if (!fp8Tensor() && af2pf80::onToutTin()) {
        triangleOutTiles(PH(S + "triangle_multiplication_outgoing/output_projection/weights", b), 128, 32);
        if (af2pf80::onToutGin())
          triangleOutTiles(PH(S + "triangle_multiplication_incoming/output_projection/weights", b), 128, 32);
      }
#endif
      paddedFeat2dWeight(P(S + "triangle_attention_starting_node/feat_2d_weights", b), 128, Ht);
      paddedFeat2dWeight(P(S + "triangle_attention_ending_node/feat_2d_weights", b), 128, Ht);
      attnWeights(S + "triangle_attention_starting_node/attention", b, 128);
      attnWeights(S + "triangle_attention_ending_node/attention", b, 128);
      transitionW1Tiles<true>(PH(S + "pair_transition/transition1/weights", b), 128, Ip, 16);
    }
  }
#if LF_AF2_FLASH80
  if (flash80::on()) (void)fl90::pvOvfDev();
#endif
#if LF_AF2_MSA_SM8X
  (void)msa8x::on();
  (void)msa8x::onF8();
#endif
#if LF_AF2_ATTN89
  af2W8h::prepareModel();
#endif
}
#else
;
#endif

// Template blocks in the monomer attend before multiplying. The main and
// extra stacks (and multimer templates) do the reverse. Transitions have rate 0.
inline void triangleUpdates(float* pair, const float* mask, int L, int C, const std::string& S, int blk,
                            bool ones, bool attentionFirst, const unsigned char* keep
#if LF_AF2_SEER_ON
                            , bool sparseOk = false
#endif
                            )
#if LF_BODY_AF2E
{
  auto update = [&](af2drop::Site site) {
    af2drop::residual(pair, L, L, C, keep ? keep + (size_t)site * L * C : nullptr, site, PAIR16, false, [&](float* dst) {
      if (site == af2drop::Outgoing || site == af2drop::Incoming)
        triangleMultiplication(pair, mask, L, C, S, blk, site == af2drop::Outgoing, ones, dst);
      else {
        gout90::FUSE_TRANS.want = site == af2drop::Ending && gout90::FUSE_TRANS.W1;     // (the last update carries the transition - evoformerBlock)
#if LF_AF2_PAIRFUSE80
        af2pf80::FUSE_TRANS.want = site == af2drop::Ending && af2pf80::FUSE_TRANS.W1;
#endif
        triangleAttention(pair, mask, L, C, S, blk, site == af2drop::Starting, ones, dst);
      }
    });
  };
  if (attentionFirst) { update(af2drop::Starting); update(af2drop::Ending); }
#if (LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8) && (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST)
  if (FAST && PAIR16 && C == 128 && !keep && hopperKernels() &&
      ((!fp8TriHopper() && LF_AF2_TOUT_TIN) || (fp8TriHopper() && LF_AF2_TOUT_TIN8)) &&
      !shortPair((size_t)L * L, 128) && af2Wide128() && L >= AF2_WIDE_L && L >= h90TriMin() &&
      fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8))) {
    const bool e8 = fp8TriHopper();
    const int m = (L + 15) / 16 * 16, np8 = !e8 && L >= 640 ? (m + 63) / 64 * 64 : m;
    if ((np8 % 16) == 0) {
      const std::string Tin = S + "triangle_multiplication_incoming";
      TriFused winW = triFusedWeights(Tin, blk, 128);
      const float *ins = P(Tin + "/left_norm_input/scale", blk), *ino = P(Tin + "/left_norm_input/offset", blk);
#if LF_AF2_TOUT_TIN8_E8
      bool armed8 = false;
      // Mode 2 expands the length domain only. Both modes obey the same
      // warmup, oracle, dropout, memory and accuracy exclusions.
      const bool want8 = e8 && af2_prod8::STATE.enabled && af2_prod8::fuseTokens(L) &&
                         approxAllowed(2) && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      if (want8) {
        tout90::FUSE_TIN8 = {};
        tout90::FUSE_TIN8.want = true;
        tout90::FUSE_TIN8.g_in = ins;
        tout90::FUSE_TIN8.b_in = ino;
        tout90::FUSE_TIN8.mask = ones ? nullptr : mask;
        tout90::FUSE_TIN8.L = L;
        tout90::FUSE_TIN8.Lp = np8;
        tout90::FUSE_TIN8.wpg = winW.wpg;
        tout90::FUSE_TIN8.inBias = winW.bias;
        tout90::FUSE_TIN16 = {};
        armed8 = true;
      }
      if (!armed8) {
        const half* win = tin90::packed4iFoldedBiased(winW.wpg, ins, ino, winW.bias);
        tout90::FUSE_TIN16 = { true, false, ins, ino, ones ? nullptr : mask, win, nullptr, nullptr, L, np8, e8, nullptr, nullptr };
      }
#else
      const half* win = tin90::packed4iFoldedBiased(winW.wpg, ins, ino, winW.bias);
      tout90::FUSE_TIN16 = { true, false, ins, ino, ones ? nullptr : mask, win, nullptr, nullptr, L, np8, e8, nullptr, nullptr };
#endif
    }
  }
#endif
#if LF_AF2_PAIRFUSE80
  const bool pf80Base = FAST && PAIR16 && C == 128 && !attentionFirst && !keep && !fp8Tensor() && af2pf80::on() &&
                        !shortPair((size_t)L * L, 128);
  if (pf80Base && af2pf80::onToutTin() && af2Wide128() && L >= AF2_WIDE_L && fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8))) {
    const std::string Tin = S + "triangle_multiplication_incoming";
    TriFused winW = triFusedWeights(Tin, blk, 128);
    af2pf80::FUSE_TIN = { true, false, ones ? nullptr : mask,
                          P(Tin + "/left_norm_input/scale", blk), P(Tin + "/left_norm_input/offset", blk),
                          winW.wt, winW.bias, nullptr, nullptr, nullptr, L, 0, 0 };
  }
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
  af2_pair_ada::FUSE_TIN = {};
  if (FAST && PAIR16 && C == 128 && fp8Tensor() && !shortPair((size_t)L * L, 128) &&
      af2_pair_ada::canArmFuseTin(L, PAIR16, keep != nullptr, attentionFirst)) {
    const std::string Tin = S + "triangle_multiplication_incoming";
    TriFused winW = triFusedWeights(Tin, blk, 128);
    af2_pair_ada::FUSE_TIN = { true, false, ones ? nullptr : mask,
                               P(Tin + "/left_norm_input/scale", blk), P(Tin + "/left_norm_input/offset", blk),
                               Tin + "#" + std::to_string(blk), winW.wt, winW.bias,
                               nullptr, nullptr, nullptr, L, 0, 0 };
  }
#endif
  update(af2drop::Outgoing);
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
  if (!tout90::FUSE_TIN16.done) tout90::FUSE_TIN16 = {};
#if LF_AF2_TOUT_TIN8_E8
  if (!tout90::FUSE_TIN8.done) tout90::FUSE_TIN8 = {};
#endif
#endif
#if LF_AF2_PAIRFUSE80
  if (!af2pf80::FUSE_TIN.done) af2pf80::FUSE_TIN = {};
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
  if (!af2_pair_ada::FUSE_TIN.done) af2_pair_ada::FUSE_TIN = {};
#endif
#if LF_AF2_PAIR_FUSE
  const bool pairFuseOk = FAST && PAIR16 && C == 128 && ones && !attentionFirst && !keep && hopperKernels() &&
                          !shortPair((size_t)L * L, 128) && gridFusedFits(128) && !fp8Attn();
  if (pairFuseOk && L >= 256) {
    const std::string A0 = S + "triangle_attention_starting_node";
    AttnW w0 = attnWeights(A0 + "/attention", blk, 128);
    const bool k8 = fp8TriHopper(), q8 = k8;
    if (w0.H == 4 && w0.Dp == 32 && (!k8 || L >= 80)) {
      const size_t pairs = (size_t)L * L;
      const int stride = af2GridBiasStride(L);
      const int triLp = triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8;
      const size_t triPlane = (size_t)triLp * triLp;
      if (roomFor(((pairs + 128) * 4 * 128 + pairs * 128 + (size_t)w0.H * L * stride) * 2 + 5 * triPlane * 128 * 2,
                  {"tg.qkvg", "tg.bias", "fatt.qkvg", "fatt.o", "fatt.kv8", "attn.vt8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf"})) {
        half* tgBias = scratch<half>("tg.bias", (size_t)w0.H * L * stride);
        zeroTgBiasPadding(tgBias, w0.H, L, stride);
        half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * 128);
        const half* Wb0 = paddedFeat2dWeight(P(A0 + "/feat_2d_weights", blk), 128, w0.H);
        const float scale0 = 1.f / sqrtf((float)w0.D);
        const float qs0 = (q8 || (!k8 && fl90::q16PreWant(L, w0.H, 32, false))) ? (scale0 * LOG2E) : 0.f;
        tout90::FUSE_GIN = { true, false, k8, q8, false, P(A0 + "/query_norm/scale", blk), P(A0 + "/query_norm/offset", blk),
                             w0.qkvg, Wb0, tgQkvg, tgBias, w0.H, stride, qs0 };
#if LF_AF2_SEER_ON
        tout90::FUSE_GIN.sparseOk = sparseOk;
#endif
      }
    }
  }
#endif
#if LF_AF2_PAIRFUSE80
  if (pf80Base && af2pf80::onToutGin() && !fp8Attn() && gridFusedFits(128) && af2Wide128() && L >= AF2_WIDE_L &&
      fitsSmem(triIn256Smem<__nv_bfloat16>(128, 8))) {
    const std::string A0 = S + "triangle_attention_starting_node";
    AttnW w0 = attnWeights(A0 + "/attention", blk, 128);
    if (w0.H * w0.Dp == 128 && w0.H <= 16) {
      const size_t pairs = (size_t)L * L;
      const int stride = (L + 7) / 8 * 8;
      const int triLp = triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8;
      const size_t triPlane = (size_t)triLp * triLp;
#if defined(LF_AF2_SP80) && LF_AF2_SP80
      if (!(af2sp80::forceChunk() && af2sp80::isPassActive()) &&
          roomFor(((pairs + 128) * 4 * 128 + pairs * 128 + (size_t)w0.H * L * stride) * 2 + 5 * triPlane * 128 * 2,
                  {"fbias.bias", "fatt.qkvg", "fatt.o", "fatt.kv8", "attn.vt8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf", "ftriab.abf", "ftriab.bbf"})) {
#else
      if (roomFor(((pairs + 128) * 4 * 128 + pairs * 128 + (size_t)w0.H * L * stride) * 2 + 5 * triPlane * 128 * 2,
                  {"fbias.bias", "fatt.qkvg", "fatt.o", "fatt.kv8", "attn.vt8", "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.og", "ftri.out", "ftri.abf", "ftri.bbf", "ftri.pbf", "ftriab.abf", "ftriab.bbf"})) {
#endif
        const half* Wb0 = paddedFeat2dWeight(P(A0 + "/feat_2d_weights", blk), 128, w0.H);
        af2pf80::FUSE_GIN = { true, false, P(A0 + "/query_norm/scale", blk), P(A0 + "/query_norm/offset", blk),
                              w0.qkvg, Wb0, w0.qkvgBias ? w0.qkvgBias + 384 : nullptr, nullptr, nullptr, L, w0.H, stride };
      }
    }
  }
#endif
  update(af2drop::Incoming);
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
  tout90::FUSE_TIN16 = {};
#if LF_AF2_TOUT_TIN8_E8
  tout90::FUSE_TIN8 = {};
#endif
#endif
#if LF_AF2_PAIRFUSE80
  af2pf80::FUSE_TIN = {};
  if (!af2pf80::FUSE_GIN.done) af2pf80::FUSE_GIN = {};
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
  af2_pair_ada::FUSE_TIN = {};
#endif
  if (!tout90::FUSE_GIN.done) tout90::FUSE_GIN = {};
  if (!attentionFirst) {
#if LF_AF2_PAIR_FUSE
    if (pairFuseOk && gridbias90::enabled() && L >= LF_STREAM_PACK_MIN) {
      const std::string A1 = S + "triangle_attention_ending_node";
      AttnW w1 = attnWeights(A1 + "/attention", blk, 128);
      if (w1.H == 4 && w1.Dp == 32) {
        gout90::FUSE_GIN = {};
        gout90::FUSE_GIN.want = true;
        gout90::FUSE_GIN.biasChain = true;
        gout90::FUSE_GIN.swapBias = true;
        gout90::FUSE_GIN.gmQ = P(A1 + "/query_norm/scale", blk);
        gout90::FUSE_GIN.btQ = P(A1 + "/query_norm/offset", blk);
        gout90::FUSE_GIN.WqCol = w1.qkvg;
        gout90::FUSE_GIN.WbCol = paddedFeat2dWeight(P(A1 + "/feat_2d_weights", blk), 128, w1.H);
        gout90::FUSE_GIN.qs = (1.f / sqrtf((float)w1.D)) * LOG2E;
#if LF_AF2_SEER_ON
        gout90::FUSE_GIN.sparseOk = sparseOk;
        gout90::FUSE_GIN.heads = w1.H;
#endif
      }
    }
#endif
#if LF_AF2_PAIRFUSE80
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    if (pf80Base && af2pf80::onGoutGin() && !fp8Attn() && gridFusedFits(128) && !(af2sp80::forceChunk() && af2sp80::isPassActive())) {
#else
    if (pf80Base && af2pf80::onGoutGin() && !fp8Attn() && gridFusedFits(128)) {
#endif
      const std::string A1 = S + "triangle_attention_ending_node";
      AttnW w1 = attnWeights(A1 + "/attention", blk, 128);
      // (the row pass's output kernel fills the column pass's bias with its own head count)
      if (w1.H * w1.Dp == 128 && w1.H <= 16 && w1.H == attnWeights(S + "triangle_attention_starting_node/attention", blk, 128).H) {
        af2pf80::FUSE_GOUT_GIN = { true, false, true, P(A1 + "/query_norm/scale", blk), P(A1 + "/query_norm/offset", blk),
                                   w1.qkvg, paddedFeat2dWeight(P(A1 + "/feat_2d_weights", blk), 128, w1.H),
                                   w1.qkvgBias ? w1.qkvgBias + 384 : nullptr, nullptr, nullptr, L, 0, 0 };
      }
    }
#endif
    update(af2drop::Starting);
    tout90::FUSE_GIN = {};
    gout90::FUSE_GIN.want = false;
#if LF_AF2_PAIRFUSE80
    af2pf80::FUSE_GIN = {};
    af2pf80::FUSE_GOUT_GIN.want = false;
    if (!af2pf80::FUSE_GOUT_GIN.done) af2pf80::FUSE_GOUT_GIN = {};
#endif
    update(af2drop::Ending);
    gout90::FUSE_GIN = {};
#if LF_AF2_PAIRFUSE80
    af2pf80::FUSE_GOUT_GIN = {};
#endif
  }
}
#else
;
#endif


// one Evoformer iteration of a stack: S is "evoformer/evoformer_iteration/" or ".../extra_msa_stack/"
LF_ONCE_AF2E void evoformerBlock(Trunk& t, bool extraStack, int blk, const unsigned char* keep, bool last = false)
#if LF_BODY_AF2E
{
  const std::string S = extraStack ? "evoformer/extra_msa_stack/" : "evoformer/evoformer_iteration/";
  float* msa = extraStack ? (extra90::EXTRA16 ? t.extra16 : t.extra) : MSA16 ? t.msa16 : t.msa;
  int rowsN = extraStack ? t.E : t.N + t.T, C = extraStack ? 64 : 256;
  const float* mask = extraStack ? t.extraMask : t.msaMask;
  std::string R = S + "msa_row_attention_with_pair_bias/attention/query_w";
  int H = (int)dimW(R, 2), D = (int)dimW(R, 3);
  // (multimer takes the outer product first, so nothing reads the extra rows after the last extra block's: the main stack has an MSA of
  // its own and the next pass embeds the extra rows afresh. Monomer's outer product comes last and reads them)
  const bool skipMsa = extraStack && (t.extraZeros || (last && t.opmFirst));
  // (...and of the last main block's MSA only the first sequence is read, by the single representation and the next pass: its column
  // attention's output and its transition write a transition's chunk of rows, every kernel's form as it is for them all)
  t.msaLive = !extraStack && last && t.opmFirst ? std::max<size_t>(t.L, transitionChunk((int)dimW(S + "msa_transition/transition1/weights", 2))) : 0;
  if (t.opmFirst) { PAIR16 = AF2_P16; outerProductMean(t, S, blk, msa, rowsN, C, mask); PAIR16 = false; }
  if (!skipMsa) {
#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
    if (!extraStack && blk == 0) af2_msa_ada::warm();
#endif
    PAIR16 = AF2_P16;
    msaRowAttention(t, S, blk, msa, rowsN, C, H, D, mask, keep ? keep + (size_t)4 * t.L * 128 : nullptr);
    PAIR16 = false;
    bool transitionDone = false;
    if (extraStack) msaColumnGlobalAttention(t, S, blk, msa, rowsN, C, mask);
    else transitionDone = msaColumnAttention(t, S, blk, msa, rowsN, C, H, D, mask);
    if (!transitionDone)
      transition(msa, t.msaLive ? std::min((size_t)rowsN * t.L, t.msaLive) : (size_t)rowsN * t.L, C, S + "msa_transition", blk);
  }
  t.msaLive = 0;
  PAIR16 = AF2_P16;
  if (!t.opmFirst) outerProductMean(t, S, blk, msa, rowsN, C, mask, last);
  // (a Hopper card: the column attention's output kernel runs the pair transition too where the tile counts allow it, gout90.cuh's
  // goutTrans90K in its ReLU form - as af3's pairUpdates arms it. Not in a dropout pass, whose attention writes a buffer of its own)
  const std::string trT = S + "pair_transition";
  gout90::FUSE_TRANS = {};
  if (FAST && PAIR16 && !keep && hopperKernels() && (int)dimW(trT + "/transition1/weights", 2) == 512)
    gout90::FUSE_TRANS = { false, false, true, 0, P(trT + "/input_layer_norm/scale", blk), P(trT + "/input_layer_norm/offset", blk),
                           P(trT + "/transition1/bias", blk), P(trT + "/transition2/bias", blk),
                           PH(trT + "/transition1/weights", blk), PH(trT + "/transition2/weights", blk) };
#if LF_AF2_PAIRFUSE80
  af2pf80::FUSE_TRANS = {};
  const int trI = (int)dimW(trT + "/transition1/weights", 2);
  if (FAST && PAIR16 && !keep && !fp8Tensor() && af2pf80::onGoutTrans() && !shortPair((size_t)t.L * t.L, 128) &&
      gridFusedFits(128) && trI > 0 && (trI % 16) == 0)
    af2pf80::FUSE_TRANS = { false, 0, P(trT + "/input_layer_norm/scale", blk), P(trT + "/input_layer_norm/offset", blk),
                            PH(trT + "/transition1/weights", blk), P(trT + "/transition1/bias", blk),
                            PH(trT + "/transition2/weights", blk), P(trT + "/transition2/bias", blk), trI };
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
  if (blk == 0) af2_pair_ada::warm();
  af2_pair_ada::FUSE_TRANS = {};
  const int trIAda = (int)dimW(trT + "/transition1/weights", 2);
  if (FAST && PAIR16 && fp8Tensor() && !shortPair((size_t)t.L * t.L, 128) &&
      af2_pair_ada::canArmFuseTrans(t.L, PAIR16, keep != nullptr, trIAda))
    af2_pair_ada::FUSE_TRANS = { true, 0, trT + "#" + std::to_string(blk),
                                 P(trT + "/input_layer_norm/scale", blk), P(trT + "/input_layer_norm/offset", blk),
                                 PH(trT + "/transition1/weights", blk), P(trT + "/transition1/bias", blk),
                                 PH(trT + "/transition2/weights", blk), P(trT + "/transition2/bias", blk), trIAda };
#endif
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
  af2gouttr12::FUSE_TRANS = {};
  const int trI12 = (int)dimW(trT + "/transition1/weights", 2);
  if (FAST && PAIR16 && !shortPair((size_t)t.L * t.L, 128) &&
      af2gouttr12::canArm(t.L, PAIR16, keep != nullptr, trI12))
    af2gouttr12::FUSE_TRANS = { true, 0, trT + "#" + std::to_string(blk),
                                P(trT + "/input_layer_norm/scale", blk), P(trT + "/input_layer_norm/offset", blk),
                                PH(trT + "/transition1/weights", blk), P(trT + "/transition1/bias", blk),
                                PH(trT + "/transition2/weights", blk), P(trT + "/transition2/bias", blk), trI12 };
#endif
#if LF_AF2_SEER_SM12
  AF2_SEER_SM12_OK = !extraStack && !keep && fl90::SPARSE_PASS;
#endif
#if LF_AF2_SEER_ON
  triangleUpdates(t.pair, t.pairMask, t.L, 128, S, blk, t.pairOnes, false, keep, !extraStack && !keep && fl90::SPARSE_PASS);
#else
  triangleUpdates(t.pair, t.pairMask, t.L, 128, S, blk, t.pairOnes, false, keep);
#endif
#if LF_AF2_SEER_SM12
  AF2_SEER_SM12_OK = false;
#endif
  const size_t pairs = (size_t)t.L * t.L;
  const bool transDone = gout90::FUSE_TRANS.doneRows == pairs;
  if (gout90::FUSE_TRANS.doneRows && !transDone) { fprintf(stderr, "evoformerBlock: partial goutTrans90 fusion\n"); lfExit(1); }
  gout90::FUSE_TRANS = {};
#if LF_AF2_PAIRFUSE80
  const bool transDone80 = af2pf80::FUSE_TRANS.doneRows == pairs;
  if (af2pf80::FUSE_TRANS.doneRows && !transDone80) { fprintf(stderr, "evoformerBlock: partial af2GoutTrans80 fusion\n"); lfExit(1); }
  af2pf80::FUSE_TRANS = {};
#else
  constexpr bool transDone80 = false;
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
  const bool transDoneAda = af2_pair_ada::FUSE_TRANS.doneRows == pairs;
  if (af2_pair_ada::FUSE_TRANS.doneRows && !transDoneAda) { fprintf(stderr, "evoformerBlock: partial af2_pair_ada fusion\n"); lfExit(1); }
  af2_pair_ada::FUSE_TRANS = {};
#else
  constexpr bool transDoneAda = false;
#endif
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
  const bool transDone12 = af2gouttr12::FUSE_TRANS.doneRows == pairs;
  if (af2gouttr12::FUSE_TRANS.doneRows && !transDone12) { fprintf(stderr, "evoformerBlock: partial af2gouttr12 fusion\n"); lfExit(1); }
  af2gouttr12::FUSE_TRANS = {};
#else
  constexpr bool transDone12 = false;
#endif
  if (!transDone && !transDone80 && !transDoneAda && !transDone12) transition(t.pair, pairs, 128, trT, blk);
  PAIR16 = false;
}
#else
;
#endif

// whether every update both stacks run takes a bf16 pair (each route below has a bf16 form; the f32-only ones
// refuse through needF32Pair): the fused triangle (either fused form, or a T4's streaming one), the fused grid
// attention, the fused transition, and not a card short of room (its blocked and in-place forms are f32)
LF_ONCE_AF2E bool af2Pair16Ok(int L)
#if LF_BODY_AF2E
{
  // (Ampere on: a T4 has no f32 -> bf16 conversion instruction, and there the bf16 pair was 1-3% SLOWER - its
  // biased float-tile triangle output 1237 -> 1520 ms a 494-residue fold, gridOutK in both directions 563 -> 780)
  static const int major = ccMajor();
  if (major < 8 || !FAST || shortPair((size_t)L * L, 128)) return false;
  bool tri = triFusedFits<__nv_bfloat16>() ||
             (L >= AF2_WIDE_L && fitsSmem(std::max(triIn256Smem<half>(128, 8), triangleOutSmem<128, 4, float, 32, float>())));
  if (!tri || !gridFusedFits()) return false;
  for (const char* S : { "evoformer/extra_msa_stack/", "evoformer/evoformer_iteration/" }) {
    for (const char* A : { "triangle_attention_starting_node", "triangle_attention_ending_node" }) {
      std::string q = std::string(S) + A + "/attention/query_w";
      int H = (int)dimW(q, 2), D = (int)dimW(q, 3);
      if (H * (D < 16 ? 16 : D) != 128 || H > 16) return false;
    }
    int I = (int)dimW(std::string(S) + "pair_transition/transition1/weights", 2);
    if (!fusedTransitionFits((size_t)L * L, 128, I)) return false;
  }
#if LF_AF2_PAIRFUSE80
  (void)af2pf80::ensureReady();
#endif
  return true;
}
#else
;
#endif
