// pair90.cuh - ESMFold2's pair transition and the triangle's output kernel on Hopper (sm_90a), beside triin90.cuh's input kernel.
//
// transIn90K: pair += W2 (silu(x W1a) * (x W1b)), x = LN(pair), hidden 1,024 - in one kernel: a 128-row tile LayerNormed into a shared
//   f16 tile, then per 64-wide slice of the hidden layer the two up-projections (wgmma, both operands in shared memory), silu * gate in
//   registers - which ARE the next product's A fragments - and the down projection accumulated over the slices in registers (wgmma
//   m64n256, A from registers): the [rows, 1,024] hidden activation never leaves the multiprocessor. A producer warpgroup streams the
//   weight slices (W1a_j, W1b_j, W2_j: 32 KB each) through a 5-slot ring.
// triOut90K: pair += (LN_centre(prod) W_out) * sigmoid(t2) - the product tile (channel-major planes) by TMA, ldmatrix.trans into the A
//   fragments, the centre LayerNorm in registers, wgmma against W_out resident in shared memory, the gate and the residual in the epilogue.
// Both: persistent CTAs of three warpgroups (one producer, two consumers of 64 rows each), the pair bf16 (PAIR16) or f32.
// The design follows biohub's esm 3.5.1 "fast" Hopper kernels (opt_core's transition and trimul_native output kernel).
#pragma once
#ifndef LF_ONCE_EF2T
#define LF_ONCE_EF2T inline
#define LF_BODY_EF2T 1
#endif
#include "../../af3/src/kshard.h"
// Default-off fused Col gridAttention output projection (goutw90K<e4m3,256,256>) +
// pairTransition (transIn90SRK<512/1024>) for C=256 sequential Hopper 8-bit blocks.
// Eliminates the intermediate bf16 pair write+read (2 GB/block at L=1400) and Col goutw90K launches;
// matches goutw90K + transIn90SRK bit-for-bit.
#ifndef LF_PAIR_GOUT_TRANS_256
#define LF_PAIR_GOUT_TRANS_256 1
#endif
#include "triin90.cuh"
#include "live256_gran.h"
#include "trioutin16.h"

namespace tri90 {
#ifndef LF_EF2_HOPPER_WAVE_GEN
#define LF_EF2_HOPPER_WAVE_GEN 0
#endif
constexpr int TI = 1024, BH = 64, NHC = TI / BH;                    // hidden width, its slices
constexpr int T_BM = 128, T_SLOT = 32768, T_NSLOT = 5, T_NSLOT_SR = 4;
constexpr int T_SMEM = T_BM * CZ * 2 + T_NSLOT * T_SLOT + 2 * CZ * 4 + 128;
static_assert(T_SMEM <= 232448, "transition shared memory");
static_assert(T_BM * CZ + T_BM * CZ * 2 + T_NSLOT_SR * T_SLOT + 2 * CZ * 4 + 128 == T_SMEM, "transition sR shared memory");
constexpr int STG_LD = 36, STG_WARP = 16 * STG_LD * 4;            // a warp's epilogue staging: [16 rows][32 cols] f32, rows padded to 36
constexpr int O_SMEM = 2 * 64 * CZ * 2 + CZ * CZ * 2 + 2 * CZ * 4 + 128;   // the product tile, W_out resident, the centre norm's affine
static_assert(O_SMEM <= 232448, "output kernel shared memory");

#if LF_LIVE_UNITS_256_GRAN
struct TParams { CUtensorMap tm_w1, tm_w2, tm_o; const void* x; const float* gamma; const float* beta; long long P; int num_tiles; float eps; float inv; float inv2; float swScale; void* dst; int ti; };
#else
struct TParams { CUtensorMap tm_w1, tm_w2, tm_o; const void* x; const float* gamma; const float* beta; long long P; int num_tiles; float eps; float inv; float inv2; float swScale; void* dst; };
#endif   // inv2: W8's down projection, 1 / (swScale x W2's scale)
struct OParams { CUtensorMap tm_x, tm_wo; const half* t2; void* pair; const float* gamma; const float* beta; int L, Lp, tiles_j, num_tiles; float eps; };

#if LF_TRI90
T90_DEVI void sts128(uint32_t a, uint4 v) { asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
T90_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
T90_DEVI float silu(float a) { return a * sigm(a); }
#if LF_TRI90
T90_DEVI uint32_t h2_x16_to_e4m3x2(uint32_t hh) {         // (pack_h2 -> *16 -> e4m3x2 in 2 insns, bit-exact with __half2float -> *16 -> e4m3)
  uint32_t h16;
  const uint32_t c16 = 0x4c004c00u;                       // __half2(16.0, 16.0)
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h16) : "r"(hh), "r"(c16));
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h16));
  return (uint32_t)e;
}
T90_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
T90_DEVI uint32_t cvt_e4m3x2_f32(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(a), "f"(b));
  return (uint32_t)r;
}
#endif
// one pair row's two channels at (row, col): bf16x2 or f32x2, and back
template <bool ZB> T90_DEVI float2 ldPair2(const void* p, size_t i) {
  if constexpr (ZB) { uint32_t u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(p) + i); return make_float2(bflo(u), bfhi(u)); }
  else return *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p) + i);
}
template <bool ZB> T90_DEVI void stPair2(void* p, size_t i, float2 v) {
  if constexpr (ZB) *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(p) + i) = pack_bf16(v.x, v.y);
  else *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + i) = v;
}
#endif

#if LF_TRI90
// a 256-deep chain of m64n64 products, both operands in shared memory: A this warpgroup's rows of the tile (k-chunks 16 KB apart), B a
// [64 n][256 k] weight slice (k-chunks 8 KB apart)
template <bool Reset, int... Is>
T90_DEVI void chainSS_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Reset && Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
template <bool Reset = false>
T90_DEVI void chainSS(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS_<Reset>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif
// D[64 x 64 f32] (+)= A[64 x 32] B[32 x 64], e4m3, both shared-memory descriptors (lo, hi) and an immediate byte offset each
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s8(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
// a 256-deep e4m3 chain: A this warpgroup's rows (two slabs of 128 k, 16 KB apart), B a [64 n][256 k] slice (two chunks BSTRIDE apart)
template <int BSTRIDE = 8192, int... Is>
T90_DEVI void chainSS8_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s8<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * BSTRIDE + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
template <int BSTRIDE = 8192>
T90_DEVI void chainSS8(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS8_<BSTRIDE>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS / 2>{});
}
// D[64 x 128 f32] (+)= A[64 x 32] B[32 x 128], e4m3, both shared-memory descriptors: single-shot W1 (64a | 64b)
template <int OFFA, int OFFB, int SD>
T90_DEVI void mma128s8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
// A: [64 rows][256 k] e4m3 in 2 slabs 16 KB apart; B: [128 n (64a|64b)][256 k] in 2 chunks of [128 n][128 k] (16 KB apart)
T90_DEVI void chainSS128_8(float (&d)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0,     0,     0>(d, alo, ahi, blo, bhi);
  mma128s8<32,    32,    1>(d, alo, ahi, blo, bhi);
  mma128s8<64,    64,    1>(d, alo, ahi, blo, bhi);
  mma128s8<96,    96,    1>(d, alo, ahi, blo, bhi);
  mma128s8<16384, 16384, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16416, 16416, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16448, 16448, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16480, 16480, 1>(d, alo, ahi, blo, bhi);
}

// W8: the up-projections on e4m3 operands - the LayerNorm'd tile at x16 (a byte a channel: two slabs), W1 at a power-of-two scale, a
// slice's a rows and b rows in ONE ring slot - at twice the tensor cores' rate; the down projection e4m3 as well (below)
// TIK: the hidden width (1,024; chai-1's 512) - a template parameter: as a kernel argument it cost ESMFold2's trunk 1%
template <bool ZB, bool W8 = false, int TIK = TI, bool TMA = false>
__global__ void __launch_bounds__(NTHR, 1) transIn90K(const __grid_constant__ TParams p)
#if LF_OWN2(2, 7)
{
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] f16 as 4 slabs of [128 rows][64 ch], 128-byte swizzled rows
  uint8_t* sW = smem + T_BM * CZ * 2;
  float* sG = reinterpret_cast<float*>(sW + T_NSLOT * T_SLOT);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + T_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  uint64_t* residual = wEmpty + T_NSLOT;  // two more barriers fit in the reserved 128 bytes
  if (tid == 0) {
    if constexpr (TMA) { mbar_init(residual, 1); mbar_init(residual + 1, 1); }
    for (int s = 0; s < T_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: W1a_j, W1b_j, W2_j for every slice of every tile
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      constexpr int PER = W8 ? 2 : 3;
#if LF_LIVE_UNITS_256_GRAN
      const int TIr = TIK ? TIK : p.ti, NHCr = TIr / BH;
#else
      constexpr int NHCr = TIK / BH, TIr = TIK;
#endif
      const uint32_t total = (uint32_t)nIter * NHCr * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % T_NSLOT; const uint32_t u = w / T_NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHCr, h = w % PER;
        mbar_expect(wFull + s, (W8 && h == 1) ? T_SLOT / 2 : T_SLOT);      // (W8: W2's slice is [256 n][64 k] bytes)
        uint8_t* dst = sW + s * T_SLOT;
        if constexpr (W8) {
          if (h == 0) {                                   // interleaved [128 n (64a|64b)][256 k] bytes in 2 chunks of 16 KB
            tma_load_3d(dst,         &p.tm_w1, wFull + s, 0,   128 * j, 0);
            tma_load_3d(dst + 16384, &p.tm_w1, wFull + s, 128, 128 * j, 0);
          } else tma_load_3d(dst, &p.tm_w2, wFull + s, 64 * j, 0, 0);
        } else if (h < 2) {                                      // [64 hidden (n)][256 ch (k)] as 4 chunks of 64 k
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w1, wFull + s, 64 * kc, h * TIr + 64 * j, 0);
        } else {
          tma_load_3d(dst, &p.tm_w2, wFull + s, 64 * j, 0, 0);   // [256 ch (n)][64 hidden (k)]
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW), xa = sX_u + (uint32_t)(cw * 8192);
  const uint64_t dxa = smem_desc(xa);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM;
    if (t > 0) {
      if constexpr (TMA) { if (elect) tma_wait_read0(); }
      named_bar_sync(bar, 128);
    }

    // the next tile's rows into L2 now, so this warpgroup's LayerNorm of them (a tile from now) reads L2 rather than DRAM
    if (cw == 0 && wiw == 0 && lane == 0) {
      const long long nrow0 = row0 + (long long)gridDim.x * T_BM;
      if (nrow0 < p.P) {
        const long long rows = (p.P - nrow0) < T_BM ? (p.P - nrow0) : T_BM;
        const size_t es = ZB ? 2 : 4;
        const char* src = reinterpret_cast<const char*>(p.x) + (size_t)nrow0 * CZ * es;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(src), "r"((uint32_t)((size_t)rows * CZ * es)) : "memory");
      }
    }
    // ---- LayerNorm of this warp's 16 rows (a row a warp pass: 8 channels a lane), into the f16 tile: every row's load in flight at once
    constexpr int RB = ZB ? 16 : 8;
#pragma unroll 1
    for (int r4 = 0; r4 < 16; r4 += RB) {
      uint4 raw[RB][ZB ? 1 : 2];
#pragma unroll
      for (int u = 0; u < RB; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + r4 + u;
        if (row < p.P) {
          if constexpr (ZB) raw[u][0] = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + row * CZ + 8 * lane);
          else {
            raw[u][0] = *reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(p.x) + row * CZ + 8 * lane);
            raw[u][1] = *reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(p.x) + row * CZ + 8 * lane + 4);
          }
        } else {
#pragma unroll
          for (int h = 0; h < (ZB ? 1 : 2); ++h) raw[u][h] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int u = 0; u < RB; ++u) {
        float v[8];
        if constexpr (ZB) {
          const uint4 x = raw[u][0];
          v[0] = bflo(x.x); v[1] = bfhi(x.x); v[2] = bflo(x.y); v[3] = bfhi(x.y); v[4] = bflo(x.z); v[5] = bfhi(x.z); v[6] = bflo(x.w); v[7] = bfhi(x.w);
        } else {
          const float4 a = *reinterpret_cast<const float4*>(&raw[u][0]), b = *reinterpret_cast<const float4*>(&raw[u][1]);
          v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / CZ);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf_(ss * (1.f / CZ) + p.eps);
        uint4 h;
        h.x = pack_h2(fmaf((v[0] - mean) * r, gm[0], bt[0]), fmaf((v[1] - mean) * r, gm[1], bt[1]));
        h.y = pack_h2(fmaf((v[2] - mean) * r, gm[2], bt[2]), fmaf((v[3] - mean) * r, gm[3], bt[3]));
        h.z = pack_h2(fmaf((v[4] - mean) * r, gm[4], bt[4]), fmaf((v[5] - mean) * r, gm[5], bt[5]));
        h.w = pack_h2(fmaf((v[6] - mean) * r, gm[6], bt[6]), fmaf((v[7] - mean) * r, gm[7], bt[7]));
        const int trow = 64 * cw + 16 * wiw + r4 + u;     // channels 8 lane .. +7: slab lane / 8, 16-byte granule lane % 8
        if constexpr (W8) {                               // (e4m3 at x16: this lane's 8 channels are 8 bytes of a 128-byte slab row)
          auto e2 = [](uint32_t hh) { const __nv_fp8x2_e4m3 e(make_float2(16.f * __half2float(*reinterpret_cast<const half*>(&hh)), 16.f * __half2float(reinterpret_cast<const half*>(&hh)[1]))); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
          const uint32_t lo8 = e2(h.x) | (e2(h.y) << 16), hi8 = e2(h.z) | (e2(h.w) << 16);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (uint32_t)(lane >> 4) * 16384u + swz128((uint32_t)trow, (uint32_t)(((lane & 15) >> 1) * 16)) + (uint32_t)((lane & 1) * 8)), "r"(lo8), "r"(hi8) : "memory");
        } else
        sts128(sX_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), h);
      }
    }
    fence_proxy_async();                                  // the tile's generic-proxy writes before the async proxy's (wgmma) reads
    named_bar_sync(bar, 128);
    float out[128], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 128; ++e) out[e] = 0.f;            // (every accumulator defined before the pipeline, never inside it: ptxas
    fence_regs(out);                                       //  serialises every wgmma of a kernel that does)
    if constexpr (W8) {
#pragma unroll 1
#if LF_LIVE_UNITS_256_GRAN
      const int nhc8 = (TIK ? TIK : p.ti) / BH;
      for (int j = 0; j < nhc8; ++j, w += 2) {
#else
      for (int j = 0; j < TIK / BH; ++j, w += 2) {
#endif
        const int s1 = w % T_NSLOT, s2 = (w + 1) % T_NSLOT;
        const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT;
        float ab[64];
        mbar_wait(wFull + s1, (w / T_NSLOT) & 1);
        wgmma_fence();
        chainSS128_8(ab, dxa, smem_desc(w1));
        wgmma_commit();
        wgmma_wait0();
        fence_regs(ab);
        __syncwarp();
        if (lane == 0) {
          if (j > 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT);
          mbar_arrive(wEmpty + s1);
        }
        const float hinv = 0.5f * p.inv, hsi = 0.5f * p.swScale * p.inv * p.inv;   // (p.inv, swScale are exact powers of 2: folded scales are bit-exact)
        // the gated slice e4m3 at x4 (saturating at +-112) in the k32 fragment's registers
        uint32_t hf[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
            const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];
            const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];
            hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi, tanhf_(a00 * hinv), hsi) * ab[32 + 4 * c0 + 0],
                                          a01 * fmaf(hsi, tanhf_(a01 * hinv), hsi) * ab[32 + 4 * c0 + 1]) |
                           (cvt_e4m3x2_f32(a10 * fmaf(hsi, tanhf_(a10 * hinv), hsi) * ab[32 + 4 * c1 + 0],
                                           a11 * fmaf(hsi, tanhf_(a11 * hinv), hsi) * ab[32 + 4 * c1 + 1]) << 16);
            hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi, tanhf_(a02 * hinv), hsi) * ab[32 + 4 * c0 + 2],
                                              a03 * fmaf(hsi, tanhf_(a03 * hinv), hsi) * ab[32 + 4 * c0 + 3]) |
                               (cvt_e4m3x2_f32(a12 * fmaf(hsi, tanhf_(a12 * hinv), hsi) * ab[32 + 4 * c1 + 2],
                                               a13 * fmaf(hsi, tanhf_(a13 * hinv), hsi) * ab[32 + 4 * c1 + 3]) << 16);
          }
        }
        mbar_wait(wFull + s2, ((w + 1) / T_NSLOT) & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc64(w2);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mma256r8<0>(out, hf[0], lo, hi); mma256r8<32>(out, hf[1], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 2; ++s) fence_regs(hf[s]);
      }
    } else {
#if LF_LIVE_UNITS_256_GRAN
    const int nhc16 = (TIK ? TIK : p.ti) / BH;
#pragma unroll 1
    for (int j = 0; j < nhc16; ++j, w += 3) {
#else
#pragma unroll 1
    for (int j = 0; j < TIK / BH; ++j, w += 3) {
#endif
      const int s1 = w % T_NSLOT, s2 = (w + 1) % T_NSLOT, s3 = (w + 2) % T_NSLOT;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT, w3 = sW_u + s3 * T_SLOT;
      // H100A e80f5de: alternate the two warpgroups' up projections on the 114-SM BF16 residual path.
      if constexpr (TMA) {
        if (cw || j) named_bar_sync(3 + cw, 256);
      }
      mbar_wait(wFull + s1, (w / T_NSLOT) & 1);
      wgmma_fence();
      chainSS<true>(a, dxa, smem_desc(w1));
      wgmma_commit();                                     // (a's chain its own group: silu(a) runs under b's)
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT) & 1);
      wgmma_fence();
      chainSS<true>(b, dxa, smem_desc(w2));
      wgmma_commit();
      if constexpr (TMA) {
#if LF_LIVE_UNITS_256_GRAN
        if (!cw || j + 1 < nhc16) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#else
        if (!cw || j + 1 < TIK / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#endif
      }
      wgmma_wait1();                                      // a retired (and the previous slice's down projection before it)
      fence_regs(a);
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + s1); if (j > 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT); }
      // silu(a) under b's chain, held in the fragment registers (fp32 pairs would redefine wgmma accumulators: ptxas then serialises
      // every wgmma of the kernel), times b once b has retired: the m64k64 A fragment (k-step s: columns 16 s .. 16 s + 15)
      float sl[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
      wgmma_wait0();
      fence_regs(b);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s2);
      // After both up projections retire, this warpgroup's normalized rows are dead.
      // Reload the residual over those rows while computing the last down projection.
      if constexpr (TMA) {
#if LF_LIVE_UNITS_256_GRAN
        if (j == nhc16 - 1) {
#else
        if (j == TIK / BH - 1) {
#endif
          named_bar_sync(bar, 128);
          if (elect) {
            mbar_expect(residual + cw, 32768);
#pragma unroll
            for (int sl = 0; sl < 4; ++sl)
              tma_load_3d(sX + sl * 16384 + cw * 8192, &p.tm_o, residual + cw, 64 * sl, (int)row0 + 64 * cw, 0);
          }
        }
      }
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = pack_h2(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
        hf[s][1] = pack_h2(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
        hf[s][2] = pack_h2(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
        hf[s][3] = pack_h2(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
      }
      mbar_wait(wFull + s3, ((w + 2) / T_NSLOT) & 1);
      wgmma_fence();
      {
        const uint64_t d3 = smem_desc(w3);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mma256r<0>(out, hf[0], lo, hi); mma256r<32>(out, hf[1], lo, hi); mma256r<64>(out, hf[2], lo, hi); mma256r<96>(out, hf[3], lo, hi);
      }
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
    }
    }
    wgmma_wait0();
    fence_regs(out);
    if constexpr (W8) {
#pragma unroll
      for (int e = 0; e < 128; ++e) out[e] *= p.inv2;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT);
    if constexpr (TMA) {
      mbar_wait(residual + cw, t & 1);
      const uint32_t rl = (uint32_t)(64 * cw + 16 * wiw + g);
  #pragma unroll
      for (int nb = 0; nb < 32; ++nb) {
        const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sX + off);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = pack_bf16(bflo(x0) + out[4 * nb + 0], bfhi(x0) + out[4 * nb + 1]);
        *r1 = pack_bf16(bflo(x1) + out[4 * nb + 2], bfhi(x1) + out[4 * nb + 3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        const int wgRow = (int)(row0 + 64 * cw);
  #pragma unroll
        for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, wgRow, 0);
        tma_commit();
      }
      continue;
    }
    // ---- the residual, staged through this warp's 8 KB of its warpgroup's finished tile (slab wiw), 32 columns a pass: a lane then
    //      owns 16 consecutive channels of one row (er), so the pair moves as whole 32-byte sectors
    float* stg = reinterpret_cast<float*>(sX + wiw * 16384 + cw * 8192);
    const int er = lane >> 1, ec = (lane & 1) * 16;
    const long long rowE = row0 + 64 * cw + 16 * wiw + er;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int cc = 4 * h + c;
        *reinterpret_cast<float2*>(stg + g * STG_LD + 8 * c + 2 * q) = make_float2(out[4 * cc + 0], out[4 * cc + 1]);
        *reinterpret_cast<float2*>(stg + (g + 8) * STG_LD + 8 * c + 2 * q) = make_float2(out[4 * cc + 2], out[4 * cc + 3]);
      }
      __syncwarp();
      if (rowE < p.P) {
        float o[16];
#pragma unroll
        for (int v = 0; v < 4; ++v) *reinterpret_cast<float4*>(o + 4 * v) = *reinterpret_cast<const float4*>(stg + er * STG_LD + ec + 4 * v);
        const size_t at = (size_t)rowE * CZ + 32 * h + ec;
        if constexpr (ZB) {
          __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(p.dst ? p.dst : const_cast<void*>(p.x)) + at;
          uint4 xv[2] = {*reinterpret_cast<const uint4*>(xp), *reinterpret_cast<const uint4*>(xp + 8)};
          uint32_t* xw = reinterpret_cast<uint32_t*>(xv);
#pragma unroll
          for (int e = 0; e < 8; ++e) xw[e] = pack_bf16(bflo(xw[e]) + o[2 * e], bfhi(xw[e]) + o[2 * e + 1]);
          *reinterpret_cast<uint4*>(xp) = xv[0]; *reinterpret_cast<uint4*>(xp + 8) = xv[1];
        } else {
          float* xp = reinterpret_cast<float*>(p.dst ? p.dst : const_cast<void*>(p.x)) + at;
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            float4 x = *reinterpret_cast<const float4*>(xp + 4 * v);
            x.x += o[4 * v]; x.y += o[4 * v + 1]; x.z += o[4 * v + 2]; x.w += o[4 * v + 3];
            *reinterpret_cast<float4*>(xp + 4 * v) = x;
          }
        }
      }
      __syncwarp();
    }
  }
  if constexpr (TMA) { if (elect) tma_wait_all(); }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

// In-place bf16 + W8 transition keeping raw bf16 rows in sR (64 KB) alongside e4m3 sX (32 KB) and a 4-slot weight ring (128 KB):
// eliminates the second HBM read of the pair in the epilogue (134 MB/call at 512, 537 MB/call at 1,024) and writes back by TMA store.
// Bit-identical to transIn90K<true, true> (matches its f16 intermediate in LN -> e4m3).
template <int TIK = TI, bool HAS_DST = false>
__global__ void __launch_bounds__(NTHR, 1) transIn90SRK(const __grid_constant__ TParams p)
#if LF_OWN(4)
{
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] e4m3: 2 slabs of 16 KB = 32 KB
  uint8_t* sR = sX + T_BM * CZ;                           // [128 rows][256] bf16: 4 slabs of 16 KB = 64 KB
  uint8_t* sW = sR + T_BM * CZ * 2;                       // 4 slots of 32 KB = 128 KB
  float* sG = reinterpret_cast<float*>(sW + T_NSLOT_SR * T_SLOT);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + T_NSLOT_SR;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < T_NSLOT_SR; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
#if LF_LIVE_UNITS_256_GRAN
      constexpr int PER = 2; const int NHCr = (TIK ? TIK : p.ti) / BH;
#else
      constexpr int PER = 2, NHCr = TIK / BH, TIr = TIK;
#endif
      const uint32_t total = (uint32_t)nIter * NHCr * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % T_NSLOT_SR; const uint32_t u = w / T_NSLOT_SR;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHCr, h = w % PER;
        mbar_expect(wFull + s, h == 1 ? T_SLOT / 2 : T_SLOT);
        uint8_t* dst = sW + s * T_SLOT;
        if (h == 0) {
          tma_load_3d(dst,         &p.tm_w1, wFull + s, 0,   128 * j, 0);
          tma_load_3d(dst + 16384, &p.tm_w1, wFull + s, 128, 128 * j, 0);
        } else tma_load_3d(dst, &p.tm_w2, wFull + s, 64 * j, 0, 0);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sR_u = smem_u32(sR), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  const float hinv = 0.5f * p.inv, hsi = 0.5f * p.swScale * p.inv * p.inv;   // (p.inv, swScale are exact powers of 2: folded scales are bit-exact)
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM;
    if (cw == 0 && wiw == 0 && lane == 0) {
      const long long nrow0 = row0 + (long long)gridDim.x * T_BM;
      if (nrow0 < p.P) {
        const long long rows = (p.P - nrow0) < T_BM ? (p.P - nrow0) : T_BM;
        const char* src = reinterpret_cast<const char*>(p.x) + (size_t)nrow0 * CZ * 2;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(src), "r"((uint32_t)((size_t)rows * CZ * 2)) : "memory");
      }
    }
    {
      uint4 raw[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + u;
        raw[u] = row < p.P ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + row * CZ + 8 * lane) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (t > 0) {
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
      }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {                // 4 rows together: hides shfl_xor + rsqrtf latency; f16x2 -> e4m3x2 in 2 insns
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint4 x = raw[u4 + k];
          const int trow = 64 * cw + 16 * wiw + u4 + k;
          if constexpr (HAS_DST) {
            const long long row = row0 + trow;
            const uint4 d = row < p.P ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.dst) + row * CZ + 8 * lane) : make_uint4(0u, 0u, 0u, 0u);
            sts128(sR_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), d);
          } else {
            sts128(sR_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), x);
          }
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = 64 * cw + 16 * wiw + u4 + k;
          const uint32_t h0 = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
          const uint32_t h1 = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
          const uint32_t h2 = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
          const uint32_t h3 = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
          const uint32_t lo8 = h2_x16_to_e4m3x2(h0) | (h2_x16_to_e4m3x2(h1) << 16);
          const uint32_t hi8 = h2_x16_to_e4m3x2(h2) | (h2_x16_to_e4m3x2(h3) << 16);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (uint32_t)(lane >> 4) * 16384u + swz128((uint32_t)trow, (uint32_t)(((lane & 15) >> 1) * 16)) + (uint32_t)((lane & 1) * 8)), "r"(lo8), "r"(hi8) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    float out[128];
    auto step = [&](int j, bool first) {
      const int s1 = w % T_NSLOT_SR, s2 = (w + 1) % T_NSLOT_SR;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT;
      float ab[64];
      if (cw || !first) named_bar_sync(3 + cw, 256);
      mbar_wait(wFull + s1, (w / T_NSLOT_SR) & 1);
      wgmma_fence();
      chainSS128_8(ab, dxa, smem_desc(w1));
      wgmma_commit();
#if LF_LIVE_UNITS_256_GRAN
      if (!cw || j + 1 < (TIK ? TIK : p.ti) / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#else
      if (!cw || j + 1 < TIK / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#endif
      wgmma_wait0();
      fence_regs(ab);
      __syncwarp();
      if (lane == 0) {
        if (!first) mbar_arrive(wEmpty + (w - 1) % T_NSLOT_SR);
        mbar_arrive(wEmpty + s1);
      }
      uint32_t hf[2][4];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
          const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];
          const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];
          hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi, tanhf_(a00 * hinv), hsi) * ab[32 + 4 * c0 + 0],
                                        a01 * fmaf(hsi, tanhf_(a01 * hinv), hsi) * ab[32 + 4 * c0 + 1]) |
                         (cvt_e4m3x2_f32(a10 * fmaf(hsi, tanhf_(a10 * hinv), hsi) * ab[32 + 4 * c1 + 0],
                                         a11 * fmaf(hsi, tanhf_(a11 * hinv), hsi) * ab[32 + 4 * c1 + 1]) << 16);
          hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi, tanhf_(a02 * hinv), hsi) * ab[32 + 4 * c0 + 2],
                                            a03 * fmaf(hsi, tanhf_(a03 * hinv), hsi) * ab[32 + 4 * c0 + 3]) |
                             (cvt_e4m3x2_f32(a12 * fmaf(hsi, tanhf_(a12 * hinv), hsi) * ab[32 + 4 * c1 + 2],
                                             a13 * fmaf(hsi, tanhf_(a13 * hinv), hsi) * ab[32 + 4 * c1 + 3]) << 16);
        }
      }
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT_SR) & 1);
      wgmma_fence();
      {
        const uint64_t d3 = smem_desc64(w2);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        if (first) { mma256r8<0, 0>(out, hf[0], lo, hi); } else { mma256r8<0, 1>(out, hf[0], lo, hi); }
        mma256r8<32, 1>(out, hf[1], lo, hi);
      }
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 2; ++s) fence_regs(hf[s]);
      w += 2;
    };
    step(0, true);
#pragma unroll 1
#if LF_LIVE_UNITS_256_GRAN
    for (int j = 1; j < (TIK ? TIK : p.ti) / BH; ++j) step(j, false);
#else
    for (int j = 1; j < TIK / BH; ++j) step(j, false);
#endif
    wgmma_wait0();
    fence_regs(out);
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT_SR);
    const uint32_t rl = (uint32_t)(64 * cw + 16 * wiw + g);
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = pack_bf16(bflo(x0) + out[4 * nb + 0] * p.inv2, bfhi(x0) + out[4 * nb + 1] * p.inv2);
      *r1 = pack_bf16(bflo(x1) + out[4 * nb + 2] * p.inv2, bfhi(x1) + out[4 * nb + 3] * p.inv2);
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect) {
      const int wgRow = (int)(row0 + 64 * cw);
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sR + sl * 16384 + cw * 8192, 64 * sl, wgRow, 0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

#if LF_PAIR_GOUT_TRANS_256
struct GoutTParams : TParams {
  CUtensorMap tm_x8, tm_wo;
  float goutAlpha;
};

// Fused Col goutw90K<e4m3,256,256> + transIn90SRK<TIK,false>:
//   Phase 1: Producer TMA-loads x8 ([128][256] e4m3 -> sX) and Wout ([256][256] e4m3 -> 2 sW slots);
//            each consumer WG TMA-loads its 64 rows of bf16 pair into sR overlapped behind gout WGMMA,
//            then updates sR in-place with exact __fadd_rn(pair, __fmul_rn(gout, alpha)) -> bf16.
//   Phase 2: Consumer WGs lds128 updated pair from sR -> LN -> e4m3 sX, run exact transIn90SRK W1/SwiGLU/W2,
//            arrive xEmpty after final W1 so producer prefetches next tile's x8 behind SwiGLU+W2+epilogue,
//            add transition residual into sR and TMA-store once. Fits inside T_SMEM (231,552 B <= 232,448 B).
template <int TIK = TI>
__global__ void __launch_bounds__(NTHR, 1) goutTrans256SRK(const __grid_constant__ GoutTParams p)
#if LF_OWN(3)
{
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] e4m3: 2 slabs of 16 KB = 32 KB
  uint8_t* sR = sX + T_BM * CZ;                           // [128 rows][256] bf16: 4 slabs of 16 KB = 64 KB
  uint8_t* sW = sR + T_BM * CZ * 2;                       // 4 slots of 32 KB = 128 KB
  float* sG = reinterpret_cast<float*>(sW + T_NSLOT_SR * T_SLOT);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);  // 128 B available; use 12 barriers (96 B)
  uint64_t* wFull = bars;                                 // 4
  uint64_t* wEmpty = bars + T_NSLOT_SR;                   // 4
  uint64_t* xFull = bars + 2 * T_NSLOT_SR;                // 1
  uint64_t* xEmpty = xFull + 1;                           // 1
  uint64_t* rFull = xEmpty + 1;                           // 2 (one per consumer WG)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < T_NSLOT_SR; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    mbar_init(xFull, 1);
    mbar_init(xEmpty, 4 * NCWG);
    for (int c = 0; c < NCWG; ++c) mbar_init(rFull + c, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_x8); prefetch_map(&p.tm_wo);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
#if LF_LIVE_UNITS_256_GRAN
      const int NHCr = (TIK ? TIK : p.ti) / BH;
#else
      constexpr int NHCr = TIK / BH;
#endif
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        if (t > 0) mbar_wait(xEmpty, (t - 1) & 1);
        const int row0 = (int)(((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM);
        mbar_expect(xFull, T_BM * CZ);
        tma_load_3d(sX,         &p.tm_x8, xFull, 0,   row0,      0);
        tma_load_3d(sX + 8192,  &p.tm_x8, xFull, 0,   row0 + 64, 0);
        tma_load_3d(sX + 16384, &p.tm_x8, xFull, 128, row0,      0);
        tma_load_3d(sX + 24576, &p.tm_x8, xFull, 128, row0 + 64, 0);
        for (int nb = 0; nb < 2; ++nb) {
          const int s = w % T_NSLOT_SR; const uint32_t u = w / T_NSLOT_SR;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          mbar_expect(wFull + s, T_SLOT);
          uint8_t* dst = sW + s * T_SLOT;
          tma_load_3d(dst,         &p.tm_wo, wFull + s, 0,   128 * nb, 0);
          tma_load_3d(dst + 16384, &p.tm_wo, wFull + s, 128, 128 * nb, 0);
          ++w;
        }
        for (int j = 0; j < NHCr; ++j) {
          {
            const int s = w % T_NSLOT_SR; const uint32_t u = w / T_NSLOT_SR;
            if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
            mbar_expect(wFull + s, T_SLOT);
            uint8_t* dst = sW + s * T_SLOT;
            tma_load_3d(dst,         &p.tm_w1, wFull + s, 0,   128 * j, 0);
            tma_load_3d(dst + 16384, &p.tm_w1, wFull + s, 128, 128 * j, 0);
            ++w;
          }
          {
            const int s = w % T_NSLOT_SR; const uint32_t u = w / T_NSLOT_SR;
            if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
            mbar_expect(wFull + s, T_SLOT / 2);
            tma_load_3d(sW + s * T_SLOT, &p.tm_w2, wFull + s, 64 * j, 0, 0);
            ++w;
          }
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sR_u = smem_u32(sR), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  const float hinv = 0.5f * p.inv, hsi = 0.5f * p.swScale * p.inv * p.inv;
  const float al = p.goutAlpha;
  const uint32_t rl = (uint32_t)(64 * cw + 16 * wiw + g);
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM;
    const int wgRow = (int)(row0 + 64 * cw);
    if (t > 0) {
      if (elect) tma_wait_read0();
      named_bar_sync(bar, 128);
    }
    if (elect) {
      mbar_expect(rFull + cw, 64 * CZ * 2);
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) tma_load_3d(sR + sl * 16384 + cw * 8192, &p.tm_o, rFull + cw, 64 * sl, wgRow, 0);
    }
    mbar_wait(xFull, t & 1);
    // Phase 1: goutw90K<e4m3,256,256> (2 blocks of 128 cols) -> in-place bf16 update of sR
    {
      float gacc[64];
      const int s0 = w % T_NSLOT_SR;
      mbar_wait(wFull + s0, (w / T_NSLOT_SR) & 1);
      wgmma_fence();
      chainSS128_8(gacc, dxa, smem_desc(sW_u + s0 * T_SLOT));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(gacc);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s0);
      ++w;
      mbar_wait(rFull + cw, t & 1);
      named_bar_sync(bar, 128);
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const uint32_t off = (uint32_t)(nbb >> 3) * 16384u + swz128(rl, (uint32_t)((nbb & 7) * 16)) + 4u * q;
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + off);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = pack_bf16(__fadd_rn(bflo(x0), __fmul_rn(gacc[4 * nbb + 0], al)),
                        __fadd_rn(bfhi(x0), __fmul_rn(gacc[4 * nbb + 1], al)));
        *r1 = pack_bf16(__fadd_rn(bflo(x1), __fmul_rn(gacc[4 * nbb + 2], al)),
                        __fadd_rn(bfhi(x1), __fmul_rn(gacc[4 * nbb + 3], al)));
      }
      const int s1 = w % T_NSLOT_SR;
      mbar_wait(wFull + s1, (w / T_NSLOT_SR) & 1);
      wgmma_fence();
      chainSS128_8(gacc, dxa, smem_desc(sW_u + s1 * T_SLOT));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(gacc);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s1);
      ++w;
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const int cb = 16 + nbb;
        const uint32_t off = (uint32_t)(cb >> 3) * 16384u + swz128(rl, (uint32_t)((cb & 7) * 16)) + 4u * q;
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + off);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = pack_bf16(__fadd_rn(bflo(x0), __fmul_rn(gacc[4 * nbb + 0], al)),
                        __fadd_rn(bfhi(x0), __fmul_rn(gacc[4 * nbb + 1], al)));
        *r1 = pack_bf16(__fadd_rn(bflo(x1), __fmul_rn(gacc[4 * nbb + 2], al)),
                        __fadd_rn(bfhi(x1), __fmul_rn(gacc[4 * nbb + 3], al)));
      }
    }
    named_bar_sync(bar, 128);
    // Phase 2: Exact transIn90SRK LN from sR -> e4m3 sX
    {
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = 64 * cw + 16 * wiw + u4 + k;
          const uint4 x = lds128(sR_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = 64 * cw + 16 * wiw + u4 + k;
          const uint32_t h0 = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
          const uint32_t h1 = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
          const uint32_t h2 = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
          const uint32_t h3 = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
          const uint32_t lo8 = h2_x16_to_e4m3x2(h0) | (h2_x16_to_e4m3x2(h1) << 16);
          const uint32_t hi8 = h2_x16_to_e4m3x2(h2) | (h2_x16_to_e4m3x2(h3) << 16);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (uint32_t)(lane >> 4) * 16384u + swz128((uint32_t)trow, (uint32_t)(((lane & 15) >> 1) * 16)) + (uint32_t)((lane & 1) * 8)), "r"(lo8), "r"(hi8) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    float out[128];
    auto step = [&](int j, bool first) {
      const int s1 = w % T_NSLOT_SR, s2 = (w + 1) % T_NSLOT_SR;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT;
      float ab[64];
      if (cw || !first) named_bar_sync(3 + cw, 256);
      mbar_wait(wFull + s1, (w / T_NSLOT_SR) & 1);
      wgmma_fence();
      chainSS128_8(ab, dxa, smem_desc(w1));
      wgmma_commit();
#if LF_LIVE_UNITS_256_GRAN
      if (!cw || j + 1 < (TIK ? TIK : p.ti) / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#else
      if (!cw || j + 1 < TIK / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
#endif
      wgmma_wait0();
      fence_regs(ab);
      __syncwarp();
      if (lane == 0) {
        if (!first) mbar_arrive(wEmpty + (w - 1) % T_NSLOT_SR);
        mbar_arrive(wEmpty + s1);
#if LF_LIVE_UNITS_256_GRAN
        if (j + 1 == (TIK ? TIK : p.ti) / BH) mbar_arrive(xEmpty);
#else
        if (j + 1 == TIK / BH) mbar_arrive(xEmpty);
#endif
      }
      uint32_t hf[2][4];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
          const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];
          const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];
          hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi, tanhf_(a00 * hinv), hsi) * ab[32 + 4 * c0 + 0],
                                        a01 * fmaf(hsi, tanhf_(a01 * hinv), hsi) * ab[32 + 4 * c0 + 1]) |
                         (cvt_e4m3x2_f32(a10 * fmaf(hsi, tanhf_(a10 * hinv), hsi) * ab[32 + 4 * c1 + 0],
                                         a11 * fmaf(hsi, tanhf_(a11 * hinv), hsi) * ab[32 + 4 * c1 + 1]) << 16);
          hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi, tanhf_(a02 * hinv), hsi) * ab[32 + 4 * c0 + 2],
                                            a03 * fmaf(hsi, tanhf_(a03 * hinv), hsi) * ab[32 + 4 * c0 + 3]) |
                             (cvt_e4m3x2_f32(a12 * fmaf(hsi, tanhf_(a12 * hinv), hsi) * ab[32 + 4 * c1 + 2],
                                             a13 * fmaf(hsi, tanhf_(a13 * hinv), hsi) * ab[32 + 4 * c1 + 3]) << 16);
        }
      }
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT_SR) & 1);
      wgmma_fence();
      {
        const uint64_t d3 = smem_desc64(w2);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        if (first) { mma256r8<0, 0>(out, hf[0], lo, hi); } else { mma256r8<0, 1>(out, hf[0], lo, hi); }
        mma256r8<32, 1>(out, hf[1], lo, hi);
      }
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 2; ++s) fence_regs(hf[s]);
      w += 2;
    };
    step(0, true);
#pragma unroll 1
#if LF_LIVE_UNITS_256_GRAN
    for (int j = 1; j < (TIK ? TIK : p.ti) / BH; ++j) step(j, false);
#else
    for (int j = 1; j < TIK / BH; ++j) step(j, false);
#endif
    wgmma_wait0();
    fence_regs(out);
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT_SR);
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = pack_bf16(bflo(x0) + out[4 * nb + 0] * p.inv2, bfhi(x0) + out[4 * nb + 1] * p.inv2);
      *r1 = pack_bf16(bflo(x1) + out[4 * nb + 2] * p.inv2, bfhi(x1) + out[4 * nb + 3] * p.inv2);
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect) {
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sR + sl * 16384 + cw * 8192, 64 * sl, wgRow, 0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

template <bool ZB>
__global__ void __launch_bounds__(NTHR, 1) triOut90K(const __grid_constant__ OParams p)
#if LF_OWN(5)
{
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // per consumer warpgroup: [256 ch][64 tok] bf16 as 4 boxes of [64 ch][64 tok] (8 KB)
  uint8_t* sWo = smem + 2 * 64 * CZ * 2;                  // W_out [256 (n)][256 (k)] f16: block nb's 4 chunks of [64 n][64 k] at nb * 32 KB
  float* sG = reinterpret_cast<float*>(sWo + CZ * CZ * 2);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *wBar = bars + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG); mbar_init(wBar, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_wo);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (warp == 0 && lane == 0 && nIter > 0) {
      mbar_expect(wBar, CZ * CZ * 2);
      for (int nb = 0; nb < 4; ++nb)
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sWo + nb * 32768 + kc * 8192, &p.tm_wo, wBar, 64 * kc, 64 * nb, 0);
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_expect(xFull, 2 * 64 * CZ * 2);
        for (int c = 0; c < NCWG; ++c)
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, xFull, j0, i0 + c, 64 * cb);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), wo = smem_u32(sWo);
  if (nIter > 0) mbar_wait(wBar, 0);
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int i = i0 + cw, jA = j0 + 16 * wiw + g, jB = jA + 8;
    const bool vA = i < p.L && jA < p.L, vB = i < p.L && jB < p.L;
    mbar_wait(xFull, t & 1);
    uint32_t fa[KS][4];                                   // tokens (rows) x channels (k): the tile transposed by ldmatrix.trans
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int ch = 16 * ks + 8 * (m >> 1) + r8;
      ldsm_x4_t(fa[ks], xb + (uint32_t)(ch >> 6) * 8192u + swz128((uint32_t)(ch & 63), (uint32_t)((2 * wiw + (m & 1)) * 16)));
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(xEmpty);
    ln_regs(fa, sG, sB, lane, p.eps);
    const size_t padA = (size_t)i * p.Lp + jA, padB = (size_t)i * p.Lp + jB, prA = (size_t)i * p.L + jA, prB = (size_t)i * p.L + jB;
#pragma unroll 1
    for (int nb = 0; nb < 4; ++nb) {
      float acc[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) acc[e] = 0.f;
      fence_regs(acc);
      wgmma_fence();
      chain64<0, 16>(acc, fa, smem_desc(wo + nb * 32768));
      wgmma_commit();
      uint32_t gA[8], gB[8];                              // the gate and the residual, loaded under the MMAs
      float2 xA[8], xB[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = 64 * nb + 8 * c + 2 * q;
        if (vA) { gA[c] = *reinterpret_cast<const uint32_t*>(p.t2 + padA * CZ + col); xA[c] = ldPair2<ZB>(p.pair, prA * CZ + col); }
        if (vB) { gB[c] = *reinterpret_cast<const uint32_t*>(p.t2 + padB * CZ + col); xB[c] = ldPair2<ZB>(p.pair, prB * CZ + col); }
      }
      wgmma_wait0();
      fence_regs(acc);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = 64 * nb + 8 * c + 2 * q;
        if (vA) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gA[c]));
          xA[c].x += acc[4 * c + 0] * sigm(gf.x); xA[c].y += acc[4 * c + 1] * sigm(gf.y);
          stPair2<ZB>(p.pair, prA * CZ + col, xA[c]);
        }
        if (vB) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gB[c]));
          xB[c].x += acc[4 * c + 2] * sigm(gf.x); xB[c].y += acc[4 * c + 3] * sigm(gf.y);
          stPair2<ZB>(p.pair, prB * CZ + col, xB[c]);
        }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif


// ---------------------------------------------------------------- the output kernel with the gate (a bf16 pair): out = z + (LN_c(X) W_o) * sigmoid(LN_in(z) W_og)
constexpr int G_SLOT = 16384, G_NSLOT = 4;
constexpr int G_OUT = 2048;                                     // a consumer warp's output staging: [16 tok][64 ch] bf16, 128-byte swizzled rows
constexpr int G_SMEM = 2 * 64 * CZ * 2 + BMT * CZ * 2 + G_NSLOT * G_SLOT + 8 * G_OUT + 4 * CZ * 4 + 256;   // (18 barriers: 144 bytes)
static_assert(G_SMEM <= 232448, "gated output kernel shared memory");
struct GParams { CUtensorMap tm_x, tm_z, tm_w, tm_o, tm_w8; const float *gi, *bi, *go, *bo; void* pair; int nr, nc, tiles_j, num_tiles; float eps, epsX;
                 const __nv_bfloat16* dst; float invG, invP, cnScale; float* amax = nullptr; };   // (triin90.cuh's grid(); dst: the residual's own pair where it is not the one read - chai-1's parallel updates)
#if LF_TRI90
template <int OFF, int SD = 1>
T90_DEVI void mma32r(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
// ...with e4m3 operands, 32 k a step: A's registers as ln_regs8 lays them
template <int OFF, int SD = 1>
T90_DEVI void mma32r8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}

// a 256-deep chain of m64n32 products against a [32 n][256 k] block (k-chunks of [32][64], 4 KB apart)
template <int N, int... Is>
T90_DEVI void chain32_(float (&acc)[16], const uint32_t (&f)[N][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t d) {
  chain32_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS>{});
}
// ...against a [32 n][256 k] e4m3 block: k-chunks of [32][128], 4 KB apart
template <int... Is>
T90_DEVI void chain32e_(float (&acc)[16], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r8<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32e(float (&acc)[16], const uint32_t (&f)[KS / 2][4], uint64_t d) {
  chain32e_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS / 2>{});
}
template <int OFFA, int OFFB>
T90_DEVI void mma32s(float (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
    "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}

// the projection's chain with A from this warpgroup's LayerNormed tile in shared memory (k-chunks of [64 tok][64 ch], 8 KB apart)
template <int... Is>
T90_DEVI void chain32s_(float (&acc)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma32s<(Is >> 2) * 8192 + (Is & 3) * 32, (Is >> 2) * 4096 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chain32s(float (&acc)[16], uint64_t da, uint64_t db) {
  chain32s_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
T90_DEVI uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
T90_DEVI void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
// Store a 16x32 block from the accumulator layout, reversing the residual's two ldmatrix loads (H100A 3a0dd81).
T90_DEVI void storeGated32(uint32_t base, int b, int lane, const uint32_t (&rA)[4], const uint32_t (&rB)[4],
                           const float (&ap)[16], const float (&ag)[16]) {
  const int m = lane >> 3, row = (lane & 7) + 8 * (m & 1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c = 2 * h + u;
      r[2 * u]     = pack_bf16(bflo(rA[c]) + ap[4 * c + 0] * ag[4 * c + 0], bfhi(rA[c]) + ap[4 * c + 1] * ag[4 * c + 1]);
      r[2 * u + 1] = pack_bf16(bflo(rB[c]) + ap[4 * c + 2] * ag[4 * c + 2], bfhi(rB[c]) + ap[4 * c + 3] * ag[4 * c + 3]);
    }
    const int col = 32 * (b & 1) + 16 * h + 8 * (m >> 1);
    stsm_x4(base + swz128((uint32_t)row, (uint32_t)(2 * col)), r[0], r[1], r[2], r[3]);
  }
}
#endif
// E8: both products on e4m3 operands - LN_in(z) and LN_c(X) e4m3 at x16 in the k32 fragments' registers (ln_regs8), the weights e4m3
// at a power-of-two scale each with their k in the fragments' order (pack8K), half the weight bytes a block
// Gated output with an 8x16 right edge on the last 1..16 columns (no pack/unpack).
struct GEdgeParams : GParams {
  CUtensorMap xEdge, zEdge;
  int body;
};
// Separate residual pair staged via TMA into sZ after raw LN(pair) loads (H100A 4aeb352).
struct GResidualParams : GParams {
  CUtensorMap tm_r;
};

#if LF_TRI90
T90_DEVI void accumBf16AbsMax(const uint32_t (&fa)[KS][4], uint32_t& mx) {
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t a = fa[ks][m] & 0x7fff7fffu;
      mx = max(mx, max(a & 0xffffu, a >> 16));
    }
  }
}
T90_DEVI void reduceAmaxWarp(uint32_t mx, float* dst) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((threadIdx.x & 31) == 0 && mx) {
    const uint32_t bits = mx > 0x7f80u ? 0x7fc00000u : (mx << 16);
    atomicMax(reinterpret_cast<unsigned*>(dst), bits);
  }
}
#endif
// ABHCI15, #2193. Bit 0 starts the FP8 gate before the product norm, like BF16.
// Bit 1 reuses the gate registers through the store before issuing the next gate.
#ifndef LF_TRI90_OUT_SCHED
#define LF_TRI90_OUT_SCHED 0
#endif
#if LF_TRI90_OUT_SCHED < 0 || LF_TRI90_OUT_SCHED > 3
#error "LF_TRI90_OUT_SCHED must be in [0,3]"
#endif
template <int E8M = 0, class GP = GParams, int SLOTS = 2, bool P8 = false>   // (bit 0: gate e4m3, bit 1: proj e4m3; P8: prod e4m3)
__global__ void __launch_bounds__(NTHR, 1) triOutG90K(const __grid_constant__ GP p)
#if LF_OWN2(1, 6)
{
  constexpr bool E8G = E8M & 1, E8P = E8M & 2, EDGE = std::is_same_v<GP, GEdgeParams>;
  constexpr bool SEPARATE = std::is_same_v<GP, GResidualParams>;
  constexpr bool EARLY = E8M == 0 || (LF_TRI90_OUT_SCHED & 1);
  static_assert(SLOTS == 2 || (SLOTS == 3 && E8M == 1) || (SLOTS == 4 && E8M == 3));
  static_assert(!P8 || E8P);
  constexpr bool DBL_O = E8G && (SLOTS == 2 || P8);
  constexpr int WG_BYTES = E8G ? 8192 : 16384, WP_BYTES = E8P ? 8192 : 16384, PAIR_BYTES = WG_BYTES + WP_BYTES;
  constexpr int O_SLOTS = DBL_O ? 2 : 1;
  constexpr int SX_WG = P8 ? (64 * CZ) : (64 * CZ * 2);
  constexpr int SX_BOX = P8 ? 4096 : 8192;
#if LF_TRI90
  auto locate = [&](int tile, int& i0, int& j0) -> bool {
    if constexpr (EDGE) {
      if (tile >= p.body) { i0 = (tile - p.body) * 8; j0 = p.tiles_j * BJ; return true; }
    }
    i0 = (tile / p.tiles_j) * BI; j0 = (tile % p.tiles_j) * BJ; return false;
  };
  const CUtensorMap *xe = &p.tm_x, *ze = &p.tm_z;
  if constexpr (EDGE) { xe = &p.xEdge; ze = &p.zEdge; }
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // per warpgroup [256 ch][64 tok] (P8: e4m3 16 KB/wg; bf16: 32 KB/wg)
  uint8_t* sZ = sX + 2 * SX_WG;                           // the pair tile [128 tok][256 ch] bf16 as 4 chunks of [128 tok][64 ch]
  uint8_t* sW = sZ + BMT * CZ * 2;                        // paired ring: each slot holds (W_og, W_o) for one 32-ch output block
  uint8_t* sO = sW + SLOTS * PAIR_BYTES;                  // output staging: O_SLOTS x 2 KB per consumer warp (1 KB-aligned)
  float* sGi = reinterpret_cast<float*>(sO + 8 * O_SLOTS * G_OUT);
  float *sBi = sGi + CZ, *sGo = sBi + CZ, *sBo = sGo + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBo + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 6, *wFull = bars + 10, *wEmpty = wFull + SLOTS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i]; }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    for (int c = 0; c < 4; ++c) { mbar_init(zFull + c, 1); mbar_init(zEmpty + c, 4 * NCWG); }
    for (int s = 0; s < SLOTS; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (EDGE) { prefetch_map(xe); prefetch_map(ze); }
    if constexpr (SEPARATE) { prefetch_map(&p.tm_r); }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {                         // the product tile, as the last tile freed it
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        int i0, j0;
        const bool edge = locate(tile, i0, j0);
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 2 * SX_WG);
        for (int c = 0; c < NCWG; ++c)
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * SX_WG + cb * SX_BOX, edge ? xe : &p.tm_x, xFull, j0, i0 + (edge ? 4 * c : c), 64 * cb);
      }
    } else if (warp == 0 && lane == 0) {                  // the pair tile chunk by chunk, each as the last tile freed it
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        int i0, j0;
        const bool edge = locate(tile, i0, j0);
        for (int kc = 0; kc < 4; ++kc) {
          if (it > 0) mbar_wait(zEmpty + kc, SEPARATE ? 1 : ((it - 1) & 1));
          mbar_expect(zFull + kc, CHUNK_BYTES);
          tma_load_3d(sZ + kc * CHUNK_BYTES, edge ? ze : &p.tm_z, zFull + kc, 64 * kc, j0, i0);
        }
        if constexpr (SEPARATE) {
          for (int kc = 0; kc < 4; ++kc) {
            mbar_wait(zEmpty + kc, 0);
            mbar_expect(zFull + kc, CHUNK_BYTES);
            tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_r, zFull + kc, 64 * kc, j0, i0);
          }
        }
      }
    } else if (warp == 1 && lane == 0) {                  // per output block b: W_og and W_o packed in one pair slot
      const uint32_t total = (uint32_t)nIter * 8;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % SLOTS; const uint32_t u = w / SLOTS;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int b = w & 7;
        uint8_t* dst = sW + s * PAIR_BYTES;
        mbar_expect(wFull + s, PAIR_BYTES);
        if constexpr (E8G) {
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + kc * 4096, &p.tm_w8, wFull + s, 128 * kc, 32 * b, 0);
        } else {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 4096, &p.tm_w, wFull + s, 64 * kc, 32 * b, 0);
        }
        if constexpr (E8P) {
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + WG_BYTES + kc * 4096, &p.tm_w8, wFull + s, 128 * kc, CZ + 32 * b, 0);
        } else {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + WG_BYTES + kc * 4096, &p.tm_w, wFull + s, 64 * kc, CZ + 32 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * SX_WG), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + g, rowB = rowA + 8;
  uint8_t* ob0 = sO + (warp - 4) * (O_SLOTS * G_OUT);
  uint32_t w = 0;
  uint32_t amax = 0u;
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    int i0, j0;
    const bool edge = locate(tile, i0, j0);
    const int i = i0 + (edge ? 4 * cw + wiw : cw), j = j0 + (edge ? 0 : 16 * wiw);
    const int jA = j + g, jB = jA + 8;
    const bool vA = i < p.nr && jA < p.nc, vB = i < p.nr && jB < p.nc;
    uint32_t fz[E8G ? 1 : KS][4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) mbar_wait(zFull + kc, SEPARATE ? 0 : (t & 1));
    uint32_t ez[KS / 2][4], ex[KS / 2][4];
    if constexpr (E8G) {                                  // (the raw bf16 fragments, as triIn90K's W8 reads them, then their LayerNorm e4m3)
      uint32_t fzTmp[KS][4];
      const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
      if constexpr (SEPARATE) {
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) { for (int kc = 0; kc < 4; ++kc) mbar_arrive(zEmpty + kc); }
      }
      ln_regs8(ez, fzTmp, sGi, sBi, lane, p.eps);
    } else if constexpr (SEPARATE) {
      const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fz[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) { for (int kc = 0; kc < 4; ++kc) mbar_arrive(zEmpty + kc); }
      ln_regs(fz, sGi, sBi, lane, p.eps);
    } else {
      ln_frag(fz, sZ_u, rho0, sGi, sBi, lane, p.eps);     // LN_in(z): the gate's operand
    }
    // Starting early separates the two norms' FP32 temporaries (H100A 811bcb2).
    float ag[16];
    auto gate = [&](uint32_t slot) {
      const int sw = slot % SLOTS;
      mbar_wait(wFull + sw, (slot / SLOTS) & 1);
      wgmma_fence();
      if constexpr (E8G) chain32e(ag, ez, smem_desc(sW_u + sw * PAIR_BYTES)); else chain32(ag, fz, smem_desc(sW_u + sw * PAIR_BYTES));
      wgmma_commit();
    };
    if constexpr (EARLY) gate(w);
    mbar_wait(xFull, t & 1);
    uint32_t fx[E8P ? 1 : KS][4];                         // LN_centre(X): the projection's operand, in registers beside the gate's
    if constexpr (P8) {
#pragma unroll
      for (int k = 0; k < KS / 2; ++k) {
        const int ch = 32 * k + 8 * m + r8;
        const uint32_t col = (uint32_t)(wiw * 16);
        const uint32_t offset = edge ? ((uint32_t)(ch & 63) * 64u + col) : swz64((uint32_t)(ch & 63), col);
        ldsm_x4_t(ex[k], xb + (uint32_t)(ch >> 6) * 4096u + offset);
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(xEmpty);
      ln_regs8_p8(ex, sGo, sBo, lane, p.epsX, p.cnScale);
    } else if constexpr (E8P) {
      uint32_t fxTmp[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        const uint32_t col = (2 * wiw + (m & 1)) * 16u;
        const uint32_t offset = edge ? (ch & 63) * 128u + col : swz128(ch & 63, col);
        ldsm_x4_t(fxTmp[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(xEmpty);
      if (p.amax) accumBf16AbsMax(fxTmp, amax);
      ln_regs8(ex, fxTmp, sGo, sBo, lane, p.eps, p.cnScale);
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        const uint32_t col = (2 * wiw + (m & 1)) * 16u;
        const uint32_t offset = edge ? (ch & 63) * 128u + col : swz128(ch & 63, col);
        ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(xEmpty);
      ln_regs(fx, sGo, sBo, lane, p.eps);
    }
    (void)vA; (void)vB;
    auto runOutBlk = [&](int b) {
      const int sw = w % SLOTS;
      float ap[16];
      if constexpr (!EARLY) gate(w);
      wgmma_fence();
      if constexpr (E8P) chain32e(ap, ex, smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES)); else chain32(ap, fx, smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES));
      wgmma_commit();
      // the residual from the pair tile, read under the MMAs in the accumulator's layout (rows g and g + 8 of this warp's 16, columns
      // 32 b + 8 c + 2 q): two ldmatrix of four 8x8 matrices - (rows 0-7, c), (rows 8-15, c), (rows 0-7, c + 1), (rows 8-15, c + 1)
      if constexpr (SEPARATE) { if (!(b & 1)) mbar_wait(zFull + (b >> 1), 1); }
      uint32_t rA[4], rB[4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
        uint32_t r4[4];
        ldsm_x4(r4, sZ_u + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
        rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
      }
      if constexpr (!SEPARATE && !EDGE) {
        if (p.dst) {                                        // (the residual is another pair's: its values straight from memory, zeros past the grid)
          const bool okA = i < p.nr && jA < p.nc, okB = i < p.nr && jB < p.nc;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int col = 32 * b + 8 * c + 2 * q;
            rA[c] = okA ? *reinterpret_cast<const uint32_t*>(p.dst + ((size_t)i * p.nc + jA) * CZ + col) : 0u;
            rB[c] = okB ? *reinterpret_cast<const uint32_t*>(p.dst + ((size_t)i * p.nc + jB) * CZ + col) : 0u;
          }
        }
      }
      wgmma_wait1();
      fence_regs(ag);
#if LF_TRI90_OUT_SCHED & 2
      float (&activated)[16] = ag;
#else
      float activated[16];
#endif
      const float hinvG = E8G ? 0.5f * p.invG : 0.5f;
      const float halfScale = E8P ? 0.5f * p.invP : 0.5f;
#pragma unroll
      for (int e = 0; e < 16; ++e) activated[e] = fmaf(halfScale, tanhf_(ag[e] * hinvG), halfScale);
      wgmma_wait0();
      fence_regs(ap);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + sw);
      if constexpr (EARLY && !(LF_TRI90_OUT_SCHED & 2)) { if (b < 7) gate(w + 1); }
      if (b & 1) {                                        // chunk b / 2's last residual read: the producer may refill it
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(zEmpty + (b >> 1));
      }
      uint8_t* ob = DBL_O ? (ob0 + ((b >> 1) & 1) * G_OUT) : ob0;
      const uint32_t ob_u = smem_u32(ob);
      if (!(b & 1)) {                                     // a new pair of blocks: ensure this staging buffer is free
        if (lane == 0) { if constexpr (DBL_O) tma_wait_read1(); else tma_wait_read0(); }
        __syncwarp();
      }
      storeGated32(ob_u, b, lane, rA, rB, ap, activated);
      if constexpr (EARLY && (LF_TRI90_OUT_SCHED & 2)) {
        if (b < 7) { __syncwarp(); gate(w + 1); }
      }
      if (b & 1) {                                        // the pair's 64 channels of this warp's 16 tokens, one bulk store
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) { tma_store_3d(&p.tm_o, ob, 64 * (b >> 1), j, i); tma_commit(); }
      }
      ++w;
    };
    if constexpr (LF_TRI90_UNROLL_WGMMA && EARLY) {
#pragma unroll
      for (int b = 0; b < 8; ++b) runOutBlk(b);
    } else {
#pragma unroll 1
      for (int b = 0; b < 8; ++b) runOutBlk(b);
    }
    if constexpr (!E8G) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fz[ks]);
    } else {
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]);
    }
    if constexpr (!E8P) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
    } else {
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ex[ks]);
    }
  }
  if constexpr (E8P && !P8) { if (p.amax) reduceAmaxWarp(amax, p.amax); }
  if (lane == 0) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
__global__ void transposeHK(const half* __restrict__ in, int R, int C, half* __restrict__ out)
#if LF_OWN(0)
{   // out[c][r] = in[r][c]
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)R * C) return;
  const size_t c = e / R, r = e % R;
  out[e] = in[r * C + c];
}
#else
;
#endif
inline half* transposed(const half* in, int R, int C) {
  half* out = wpool<half>((size_t)R * C);
  transposeHK<<<(unsigned)(((size_t)R * C + 255) / 256), 256, 0, STREAM>>>(in, R, C, out);
  return out;
}
inline int smCount() { static const int s = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }(); return s; }

// ---------------------------------------------------------------- host: the pair transition, from 64 x 64 rows on Hopper (tri90::use's floor)
inline bool useTrans(size_t P, int I) { static const bool hopper = hopperKernels(); return hopper && I == TI && P >= (size_t)64 * 64; }
// W1 [2 TI][CZ] half -> interleaved [TI/64][128 n (64a|64b)][CZ] e4m3 at `scale` for single-shot m64n128k32
__global__ void transW1InterleavedE4K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, int TI)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * TI * CZ;
  if (e >= tot) return;
  const int r = (int)(e / CZ), k = (int)(e % CZ);
  const int sl = r >> 7, q = r & 127;
  const int srcR = q < 64 ? (sl * 64 + q) : (TI + sl * 64 + (q - 64));
  const __nv_fp8_e4m3 v(__half2float(w[(size_t)srcR * CZ + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif
// W1 [2 TI][CZ] e4m3 at `scale` (the largest power of two that keeps it in range), for diffusion.cuh
__global__ void transW1e4K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t n)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const __nv_fp8_e4m3 v(__half2float(w[e]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif
// W2 [CZ (n)][TI (k)] e4m3 at `scale`, a row's k in the order the kernel lays its gated slice (pack8K's)
__global__ void transW2e4K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t n, int TI)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int pos = (int)(e % TI), step = pos >> 5, ww = pos & 31, hh = ww >> 4, t = (ww >> 2) & 3, j = ww & 3;
  const int k = 32 * step + 16 * hh + 8 * (j >> 1) + 2 * t + (j & 1);
  const __nv_fp8_e4m3 v(__half2float(w[e - pos + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif
struct TransW { half *w1 = nullptr, *w2 = nullptr; uint8_t *w1e = nullptr, *w2e = nullptr; float s1 = 1.f, s2 = 1.f; uint8_t* w1r = nullptr; };
#ifdef LF_EF2_BUILD
// w1e's rows with each 16 channels in the order stmatrix leaves ln_regs8_fast's registers in: 0 1 8 9 2 3 10 11 ... (triOutTrans90K, LN_KEPT)
__global__ void transW1RegOrderK(const uint8_t* __restrict__ w, uint8_t* __restrict__ out, size_t n)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int p = (int)(e & 15);
  out[e] = w[(e & ~(size_t)15) + 8 * ((p >> 1) & 1) + 2 * (p >> 2) + (p & 1)];
}
#else
;
#endif
#endif
LF_ONCE_H TransW& getTransW(const std::string& Tn, int TI, bool need8)
#if LF_BODY_H
{
  static std::map<std::string, TransW> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  TransW& w = cache[Tn];
  if (!w.w1) {
    w.w1 = transposed(TRI90_FH(Tn + "transition1"), CZ, 2 * TI);   // [2I][C]
    w.w2 = transposed(TRI90_FH(Tn + "transition2"), TI, CZ);       // [C][I]
  }
  if (need8 && !w.w2e) {
    const size_t e2 = (size_t)TI * CZ;
    const float mx2 = absMaxH(w.w2, e2);
    w.s2 = mx2 > 0 ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
    w.w2e = wpool<uint8_t>(e2);
    transW2e4K<<<(unsigned)((e2 + 255) / 256), 256, 0, STREAM>>>(w.w2, w.w2e, w.s2, e2, TI);
  }
  if (need8 && !w.w1e) {
    const size_t e1 = (size_t)2 * TI * CZ;
    const float mx1 = absMaxH(w.w1, e1);
    w.s1 = mx1 > 0 ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
    w.w1e = wpool<uint8_t>(e1);
    transW1InterleavedE4K<<<(unsigned)((e1 + 255) / 256), 256, 0, STREAM>>>(w.w1, w.w1e, w.s1, TI);
  }
  return w;
}
#else
;
#endif
#ifndef LF_EF2_FULL_KEEP16
#define LF_EF2_FULL_KEEP16 1
#endif
#ifndef LF_EF2_PROD_CAL
#define LF_EF2_PROD_CAL 1
#endif
// Full ESMFold2 (meta/msaBlocks > 0) under --fp8: with LF_EF2_PROD_CAL=1, runs full FP8 (E4M3 prod8 + W8 transition)
// using wider centerNorm (x4) and SwiGLU (x0.5 trunk/lm/coda, x0.125 msaEncoder/confidence) E4M3 ranges plus pass-0 BF16
// prod calibration (2^floor(log2(224/amax))) for passes 1..N. With --define=LF_EF2_PROD_CAL=0, falls back to 1ce20972's
// 16-bit prod + W16 pair transition (fullKeeps16). ESMFold2-Fast and AF3 models are unchanged.
inline bool isFullEf2() {
#ifdef LF_EF2_BUILD
  return M.has("meta/msaBlocks") && M.meta("meta/msaBlocks") > 0;
#else
  return false;
#endif
}
inline bool fullProdCal() { return LF_EF2_PROD_CAL && isFullEf2(); }
inline bool fullKeeps16() { return LF_EF2_FULL_KEEP16 && !LF_EF2_PROD_CAL && isFullEf2(); }
#ifdef LF_EF2_BUILD
inline const uint8_t* transW1Kept(TransW& w, int TI) {
  if (!w.w1r) {
    const size_t n = (size_t)2 * TI * CZ;
    w.w1r = wpool<uint8_t>(n);
    transW1RegOrderK<<<(unsigned)((n + 255) / 256), 256, 0, STREAM>>>(w.w1e, w.w1r, n);
  }
  return w.w1r;
}
#endif
LF_ONCE_EF2T void transition(float* pair, size_t P, const std::string& Tn, bool allowF8 = true, float* dst = nullptr, int TI = tri90::TI, float swScale = 4.f)
#if LF_BODY_EF2T
{
  const bool w8 = allowF8 && PAIR16 && fp8TriHopper() && !fullKeeps16();
  const TransW& tw = getTransW(Tn, TI, w8);
  using tc5a::map3;
  TParams p;
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w1, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI * CZ * 2},
                 {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w2, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI * 2, (uint64_t)CZ * TI * 2},
                 {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = pair; p.dst = dst == pair ? nullptr : dst; p.gamma = TRI90_F(Tn + "inputLayerNormScale"); p.beta = TRI90_F(Tn + "inputLayerNormOffset");
  p.P = (long long)P; p.num_tiles = (int)((P + T_BM - 1) / T_BM); p.eps = 1e-5f; p.inv = 1.f; p.swScale = swScale;
#if LF_LIVE_UNITS_256_GRAN
  p.ti = TI;
#endif
  // (the e4m3 up-projections where the card's FP8 forms are on - a bf16 pair on Hopper; --no-fp8 off)
  if (w8) {
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.inv2 = 1.f / (swScale * tw.s2);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f / (16.f * tw.s1);
  }
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)T_SMEM, "tri90::transIn90K");
    kernel<<<grid, NTHR, T_SMEM, STREAM>>>(p);
  };
#if LF_LIVE_UNITS_256_GRAN
  const bool tiGran = (TI >= 128 && TI <= 1024 && (TI % 128) == 0);
  const bool residualTma = !w8 && PAIR16 && (TI == 1024 || TI == 512 || tiGran) && smCount() >= 114;
#else
  const bool residualTma = !w8 && PAIR16 && (TI == 1024 || TI == 512) && smCount() >= 114;
#endif
  if ((w8 || residualTma) && P < ((size_t)1 << 31)) {
    p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.dst ? p.dst : pair, {(uint64_t)CZ, (uint64_t)P, 1}, {(uint64_t)CZ * 2, (uint64_t)P * CZ * 2},
                  {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    if (residualTma) {
#if LF_TRANS256_HACC && defined(LF_AF3_MAIN_TU)
      // cf-af3 passes !last16 in allowF8. A Chai-1 FP8 job also runs
      // confidence in 16 bits, so check the precision of the whole job.
      if (TRANS256_MODEL && allowF8 && !fp8Asked90() && lfmath::allowApprox() && fl90::trunkHacc16() && fl90::pvOvfSlot()) {
        // tw.w1 holds two [TI, CZ] planes. TMA lays the two 64-row slices
        // consecutively in shared memory, exactly where WGMMA expects them.
        const CUtensorMap halves = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w1, {(uint64_t)CZ, (uint64_t)TI, 2},
                                        {(uint64_t)CZ * 2, (uint64_t)TI * CZ * 2}, {64, 64, 2}, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::PV_HACC_USED = true;
        tu_launchTrans256Hacc(TI, halves, p.tm_w2, p.tm_o, p.x, p.gamma, p.beta, p.P, smCount(), fl90::pvOvfSlot(), STREAM);
        return;
      }
#endif
      if (TI == 512) launch(transIn90K<true, false, 512, true>);
#if LF_LIVE_UNITS_256_GRAN
      else if (TI != 1024 && tiGran) launch(transIn90K<true, false, 0, true>);
#endif
      else launch(transIn90K<true, false, 1024, true>);
    } else if (p.dst) {
      if (TI == 512) launch(transIn90SRK<512, true>);
#if LF_LIVE_UNITS_256_GRAN
      else if (TI != 1024 && tiGran) launch(transIn90SRK<0, true>);
#endif
      else launch(transIn90SRK<1024, true>);
    } else {
      if (TI == 512) launch(transIn90SRK<512, false>);
#if LF_LIVE_UNITS_256_GRAN
      else if (TI != 1024 && tiGran) launch(transIn90SRK<0, false>);
#endif
      else launch(transIn90SRK<1024, false>);
    }
    return;
  }
  if (w8) { fprintf(stderr, "tri90::transition: %zu pairs are too many for one 8-bit call\n", P); lfExit(1); }
  if (TI == 512) {                                         // (chai-1; a bf16 pair)
    if (!PAIR16) { fprintf(stderr, "tri90::transition: a 512-wide hidden needs a bf16 pair\n"); lfExit(1); }
    launch(transIn90K<true, false, 512>);
  }
#if LF_LIVE_UNITS_256_GRAN
  else if (TI != 1024 && tiGran) {
    if (!PAIR16) { fprintf(stderr, "tri90::transition: a %d-wide hidden needs a bf16 pair\n", TI); lfExit(1); }
    launch(transIn90K<true, false, 0>);
  }
#endif
  else if (PAIR16) launch(transIn90K<true>); else launch(transIn90K<false>);
}
#else
;
#endif
#if LF_PAIR_GOUT_TRANS_256
LF_ONCE_EF2T bool goutTransition256(const uint8_t* x8, const uint8_t* wo8, float goutAlpha,
                              float* pair, size_t P, const std::string& Tn, int TI = tri90::TI, float swScale = 4.f)
#if LF_BODY_EF2T
{
#if LF_LIVE_UNITS_256_GRAN
  const bool tiGran = (TI >= 128 && TI <= 1024 && (TI % 128) == 0);
  if (!PAIR16 || !fp8TriHopper() || fullKeeps16() || (TI != 512 && TI != 1024 && !tiGran) || P == 0 || P >= ((size_t)1 << 31))
    return false;
#else
  if (!PAIR16 || !fp8TriHopper() || fullKeeps16() || (TI != 512 && TI != 1024) || P == 0 || P >= ((size_t)1 << 31))
    return false;
#endif
  const TransW& tw = getTransW(Tn, TI, true);
  using tc5a::map3;
  GoutTParams p{};
  p.tm_x8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)CZ, (uint64_t)P, 1}, {(uint64_t)CZ, (uint64_t)P * CZ},
                 {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_wo = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8, {(uint64_t)CZ, (uint64_t)CZ, 1}, {(uint64_t)CZ, (uint64_t)CZ * CZ},
                 {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ},
                 {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI},
                 {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)P, 1}, {(uint64_t)CZ * 2, (uint64_t)P * CZ * 2},
                {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = pair; p.dst = nullptr;
  p.gamma = TRI90_F(Tn + "inputLayerNormScale"); p.beta = TRI90_F(Tn + "inputLayerNormOffset");
  p.P = (long long)P; p.num_tiles = (int)((P + T_BM - 1) / T_BM); p.eps = 1e-5f;
  p.inv = 1.f / (16.f * tw.s1); p.inv2 = 1.f / (swScale * tw.s2); p.swScale = swScale;
  p.goutAlpha = goutAlpha;
#if LF_LIVE_UNITS_256_GRAN
  p.ti = TI;
#endif
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)T_SMEM, "tri90::goutTrans256SRK");
    kernel<<<grid, NTHR, T_SMEM, STREAM>>>(p);
  };
  if (TI == 512) launch(goutTrans256SRK<512>);
#if LF_LIVE_UNITS_256_GRAN
  else if (TI != 1024 && tiGran) launch(goutTrans256SRK<0>);
#endif
  else launch(goutTrans256SRK<1024>);
  return true;
}
#else
;
#endif
#endif
// ---------------------------------------------------------------- host: the triangle's output kernel (prod: [CZ][Lp][Lp] bf16; t2 [Lp Lp][CZ])
inline void triOut(const __nv_bfloat16* prod, const half* t2, float* pair, int L, int Lp, const std::string& Tn) {
  static std::map<std::string, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& wo = packed[Tn];
  if (!wo) wo = transposed(TRI90_FH(Tn + "outputProjection"), CZ, CZ);   // [n][k]
  using tc5a::map3;
  const uint64_t NP = (uint64_t)Lp;
  OParams p;
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {NP, NP, (uint64_t)CZ}, {NP * 2, NP * NP * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_wo = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wo, {(uint64_t)CZ, (uint64_t)CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)CZ * CZ * 2}, {64, 64, 1},
                 CU_TENSOR_MAP_SWIZZLE_128B);
  p.t2 = t2; p.pair = pair; p.gamma = TRI90_F(Tn + "centerNormScale"); p.beta = TRI90_F(Tn + "centerNormOffset");
  p.L = L; p.Lp = Lp; p.tiles_j = (Lp + BJ - 1) / BJ; p.num_tiles = (Lp + BI - 1) / BI * p.tiles_j; p.eps = 1e-5f;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)O_SMEM, "tri90::triOut90K");
    kernel<<<grid, NTHR, O_SMEM, STREAM>>>(p);
  };
  if (PAIR16) launch(triOut90K<true>); else launch(triOut90K<false>);
}
struct TriOutW { half* wp = nullptr; uint8_t* w8 = nullptr; float sg = 1.f, sp = 1.f; };
LF_ONCE_H TriOutW& getTriOutW(const std::string& Tn, bool need8)
#if LF_BODY_H
{
  static std::map<std::string, TriOutW> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  TriOutW& w = cache[Tn];
  if (!w.wp) {                                              // [2 CZ (n)][CZ (k)]: W_og's output rows, then W_o's
    w.wp = wpool<half>((size_t)2 * CZ * CZ);
    transposeHK<<<(unsigned)((CZ * CZ + 255) / 256), 256, 0, STREAM>>>(TRI90_FH(Tn + "gatingLinear"), CZ, CZ, w.wp);
    transposeHK<<<(unsigned)((CZ * CZ + 255) / 256), 256, 0, STREAM>>>(TRI90_FH(Tn + "outputProjection"), CZ, CZ, w.wp + (size_t)CZ * CZ);
  }
  if (need8 && !w.w8) {
    const size_t e = (size_t)CZ * CZ;
    w.w8 = wpool<uint8_t>(2 * e);
    const float mg = absMaxH(w.wp, e), mp = absMaxH(w.wp + e, e);
    w.sg = mg > 0 ? exp2f(floorf(log2f(448.f / mg))) : 1.f; w.sp = mp > 0 ? exp2f(floorf(log2f(448.f / mp))) : 1.f;
    pack8K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(w.wp, w.w8, w.sg, e);
    pack8K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(w.wp + e, w.w8 + e, w.sp, e);
  }
  return w;
}
#else
;
#endif
// ---------------------------------------------------------------- host: the gated output kernel (a bf16 pair; the input kernel then wrote no t2)
inline int outputMode(int L) {
  if (!fp8TriHopper()) return 0;
#ifdef LF_EF2_BUILD
  // ESMFold2 on Hopper (>= 114 SMs) packs both gate and output projection in E4M3 from 256 tokens
  // (keep short inputs on mode 1 per H100A's 24-seed 83-token 6MRR GOL audit). The full model with --approx=2: from 193, where the
  // edge waves of the output kernels begin (@yoakiyama's question, Fable's timing).
  const int from = approxAllowed(2) && isFullEf2() ? 193 : 256;
  if (L >= from && smCount() >= 114 && !fullKeeps16()) return 3;
#endif
  return 1;
}
LF_ONCE_H void triOutGated(const __nv_bfloat16* prod, float* pair, int L, int Lp, const std::string& Tn, float* dst = nullptr, float* output = nullptr, float cnScale = 16.f, float* amax = nullptr, int live = 0)
#if LF_BODY_H
{
  // (live: the product planes written; TMA fills the rest with zeros, the values a memset gave them)
  const uint64_t planesX = (live > 0 && live < CZ) ? (uint64_t)live : (uint64_t)CZ;
  if (dst == pair) dst = nullptr;
  const int e8 = outputMode(L);
  const TriOutW& tw = getTriOutW(Tn, e8 != 0);
  using tc5a::map3;
  const Grid gd = grid(L, Lp);
  GParams p;
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, planesX}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1},
                CU_TENSOR_MAP_SWIZZLE_128B);
  p.dst = reinterpret_cast<const __nv_bfloat16*>(dst);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output ? output : (dst ? dst : pair), {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gi = TRI90_F(Tn + "leftNormInputScale"); p.bi = TRI90_F(Tn + "leftNormInputOffset"); p.go = TRI90_F(Tn + "centerNormScale"); p.bo = TRI90_F(Tn + "centerNormOffset");
  p.pair = pair; p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.tiles_j = (int)((gd.nc + BJ - 1) / BJ); p.num_tiles = (int)((gd.nr + BI - 1) / BI) * p.tiles_j; p.eps = 1e-5f; p.epsX = 1e-5f;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  static const bool edgeOutOn = true;
  const int rem = L & 63, sms = smCount();
  const int body = ((L + 1) / 2) * (L / BJ), edgeTiles = body + (L + 7) / 8;
  const int fullWaves = (p.num_tiles + sms - 1) / sms, edgeWaves = (edgeTiles + sms - 1) / sms;
  auto edgeParams = [&] {
    GEdgeParams e{};
    static_cast<GParams&>(e) = p;
    e.tiles_j = L / BJ;
    e.body = body;
    e.num_tiles = edgeTiles;
    e.xEdge = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, planesX}, {gd.pc * 2, gd.pc * gd.pr * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    e.zEdge = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 8}, CU_TENSOR_MAP_SWIZZLE_128B);
    return e;
  };
  auto residualParams = [&] {
    GResidualParams r{};
    static_cast<GParams&>(r) = p;
    r.dst = nullptr;
    r.tm_r = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2},
                  {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
    return r;
  };
  if (e8) {
    p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.invG = 1.f / (16.f * tw.sg); p.invP = 1.f / (cnScale * tw.sp); p.cnScale = cnScale;
    if (e8 == 3) p.amax = amax;
    // 193-207 rows on H100 PCIe: pack the last 16 columns into 8x16 tiles (392 -> 319 tiles = 3 waves).
    // Above 207 the unswizzled 32B prod reads cost more than the saved wave in memory-bound triOutG90K.
    if (edgeOutOn && (e8 == 1 || e8 == 3) && !dst && !output && sms == 114 && L > 192 && L < 208 && rem > 0 && rem <= 16 && edgeWaves < fullWaves) {
      GEdgeParams e = edgeParams();
#ifdef LF_EF2_BUILD          // (outputMode() 3 is ESMFold2's; cf-af3's 8-bit mode is 1)
      if (e8 == 3) {
        static bool attrE3 = false;
        if (!attrE3) { smemAttrNamed((triOutG90K<3, GEdgeParams>), (size_t)G_SMEM, "triOutG90K<3,edge>"); attrE3 = true; }
        triOutG90K<3, GEdgeParams><<<(unsigned)std::min(e.num_tiles, sms), NTHR, G_SMEM, STREAM>>>(e);
      } else
#endif
      {
        static bool attrE = false;
        if (!attrE) { smemAttrNamed((triOutG90K<1, GEdgeParams>), (size_t)G_SMEM, "triOutG90K<edge>"); attrE = true; }
        triOutG90K<1, GEdgeParams><<<(unsigned)std::min(e.num_tiles, sms), NTHR, G_SMEM, STREAM>>>(e);
      }
      return;
    }
#ifndef LF_TRIOUT90_S3_132
#define LF_TRIOUT90_S3_132 1
#endif
    if (e8 == 1 && (LF_TRIOUT90_S3_132 ? sms >= 114 : sms == 114) && (L >= 256 || (dst && L >= 192))) {
      constexpr size_t bytes = G_SMEM - G_NSLOT * G_SLOT + 3 * 24576;
      static_assert(bytes <= 232448, "triOutG90K<1, three> shared memory");
      if (dst) {
        GResidualParams r = residualParams();
        static bool attrR = false;
        if (!attrR) { smemAttrNamed((triOutG90K<1, GResidualParams, 3>), bytes, "triOutG90K<residual>"); attrR = true; }
        triOutG90K<1, GResidualParams, 3><<<grid, NTHR, bytes, STREAM>>>(r);
        return;
      }
      static bool attr3 = false;
      if (!attr3) { smemAttrNamed((triOutG90K<1, GParams, 3>), bytes, "triOutG90K<three>"); attr3 = true; }
      triOutG90K<1, GParams, 3><<<grid, NTHR, bytes, STREAM>>>(p);
      return;
    }
#ifdef LF_EF2_BUILD
    if (e8 == 3 && !dst && (LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 114) && L >= 256) {
      constexpr size_t bytes = G_SMEM;   // 4*16KB sW + 16KB sO (H100A bfdf039)
      static bool attr4e = false;
      if (!attr4e) { smemAttrNamed((triOutG90K<3, GParams, 4>), bytes, "triOutG90K<3,four>"); attr4e = true; }
      triOutG90K<3, GParams, 4><<<grid, NTHR, bytes, STREAM>>>(p);
      return;
    }
#endif
    auto launch = [&](auto kernel) {
      static std::set<const void*> attrs;
      if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)G_SMEM, "tri90::triOutG90K");
      kernel<<<grid, NTHR, G_SMEM, STREAM>>>(p);
    };
#ifdef LF_EF2_BUILD
    if (e8 == 3) { launch(triOutG90K<3>); return; }
#endif
    if (e8 != 1) { fprintf(stderr, "triOutGated: no 8-bit output mode %d here\n", e8); lfExit(1); }
    launch(triOutG90K<1>);
    return;
  }
  // Stage Chai-1 BF16 separate residuals through sZ via TMA (H100A 16aed77).
  if (dst && (LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 114) && L >= 192) {
    GResidualParams r = residualParams();
    static bool attrR = false;
    if (!attrR) { smemAttrNamed((triOutG90K<0, GResidualParams>), (size_t)G_SMEM, "triOutG90K<bf16,residual>"); attrR = true; }
    triOutG90K<0, GResidualParams><<<grid, NTHR, G_SMEM, STREAM>>>(r);
    return;
  }
  // Pack the 16-column edge if it saves a wave on 114 SMs. On 132 SMs
  // require a quarter fewer waves to pay for the narrower product loads.
  bool pack16 = sms == 114;
#if defined(LF_EF2_BF16_EDGE132) && LF_EF2_BF16_EDGE132
  pack16 |= sms == 132 && 4 * edgeWaves <= 3 * fullWaves;
#endif
  if (edgeOutOn && !dst && !output && pack16 && L > 192 && rem > 0 && rem <= 16 &&
      Lp >= (L / BJ) * BJ + 16 && edgeWaves < fullWaves) {
    GEdgeParams e = edgeParams();
    static bool attr16 = false;
    if (!attr16) { smemAttrNamed((triOutG90K<0, GEdgeParams>), (size_t)G_SMEM, "triOutG90K<bf16,edge>"); attr16 = true; }
    triOutG90K<0, GEdgeParams><<<(unsigned)std::min(e.num_tiles, sms), NTHR, G_SMEM, STREAM>>>(e);
    return;
  }
  static bool attr = false;
  if (!attr) { smemAttrNamed(triOutG90K<0>, (size_t)G_SMEM, "tri90::triOutG90K"); attr = true; }
  triOutG90K<0><<<grid, NTHR, G_SMEM, STREAM>>>(p);
}
#else
;
#endif

// ---- Fused parallel dual triangle output (Chai-1: dst = src + triOut(out) + triOut(in) in one pass over src/dst,
// eliminating 1x src read + 1x dst read + 1x dst write = 420 MB/block, 100% bit-exact in both 8-bit and 16-bit!
// Supports 4x16 (1<=L%64<=16) and 2x32 (17<=L%64<=32) right-edge tile packing.)
struct DualParams {
  CUtensorMap tm_x1, tm_x2, tm_z, tm_x1_p, tm_x2_p, tm_z_p, tm_w1, tm_w2, tm_w8_1, tm_w8_2, tm_o;
  const float *gi1, *bi1, *go1, *bo1, *gi2, *bi2, *go2, *bo2;
  int nr, nc, full_j, full_tiles, num_tiles, pack;
  float invG1, invP1, invG2, invP2, eps;
};

template <int E8M, int SLOTS>
struct DualLay {
  static constexpr bool E8G = (E8M & 1) != 0;
  static constexpr bool E8P = (E8M & 2) != 0;
  static constexpr bool FZ_SMEM = !E8G && !E8P && (SLOTS == 2);
  static constexpr int WG_BYTES = E8G ? 8192 : 16384;
  static constexpr int WP_BYTES = E8P ? 8192 : 16384;
  static constexpr int PAIR_BYTES = WG_BYTES + WP_BYTES;
  static constexpr int O_SLOTS = (E8M == 3) ? 2 : 1;
  static constexpr int SX_WG = 64 * CZ * 2;
  static constexpr int SX_BOX = 8192;
  static constexpr size_t SZ_OFF = (size_t)2 * SX_WG;
  static constexpr size_t SW_OFF = SZ_OFF + (size_t)BMT * CZ * 2;
  static constexpr size_t SO_OFF = SW_OFF + (size_t)SLOTS * PAIR_BYTES;
  static constexpr size_t LN_OFF = SO_OFF + (size_t)8 * O_SLOTS * G_OUT;
  static constexpr size_t BARS_OFF = LN_OFF + (size_t)8 * CZ * 4;
  static constexpr size_t BARS_BYTES = (size_t)(4 + 2 * SLOTS) * 8;
  static constexpr size_t BARS_END = BARS_OFF + BARS_BYTES;
  static constexpr size_t SFZ_OFF = (BARS_END + 1023u) & ~size_t(1023u);
  static constexpr size_t SFZ_BYTES = 8192u;  // FZ_SMEM only: 2x [64][32] f16 SWIZZLE_64B
  static constexpr size_t SMEM = FZ_SMEM ? (SFZ_OFF + SFZ_BYTES) : (BARS_OFF + 256u);
  static_assert(BARS_BYTES <= 256u, "triOutDual90K bars");
  static_assert(!FZ_SMEM || (SFZ_OFF >= BARS_END && SFZ_OFF + SFZ_BYTES <= SMEM), "triOutDual90K sFz");
  static_assert(SMEM <= 232448u, "triOutDual90K smem");
};

template <int E8M, int SLOTS>
__global__ void __launch_bounds__(NTHR, 1) triOutDual90K(const __grid_constant__ DualParams p)
#if LF_OWN(5)
{
#if LF_TRI90
  using Lay = DualLay<E8M, SLOTS>;
  constexpr bool E8G = Lay::E8G, E8P = Lay::E8P, FZ_SMEM = Lay::FZ_SMEM;
  constexpr int WG_BYTES = Lay::WG_BYTES, PAIR_BYTES = Lay::PAIR_BYTES;
  constexpr int O_SLOTS = Lay::O_SLOTS, SX_WG = Lay::SX_WG, SX_BOX = Lay::SX_BOX;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: prod1, then src + delta1 (in sZ layout)
  uint8_t* sZ = smem + Lay::SZ_OFF;                         // 64 KB: src, then prod2 (in sX layout)
  uint8_t* sW = smem + Lay::SW_OFF;                         // SLOTS * PAIR_BYTES (<= 72 KB)
  uint8_t* sO = smem + Lay::SO_OFF;                         // 8 * O_SLOTS * 2 KB (16 or 32 KB)
  float* sGi1 = reinterpret_cast<float*>(smem + Lay::LN_OFF);
  float *sBi1 = sGi1 + CZ, *sGo1 = sBi1 + CZ, *sBo1 = sGo1 + CZ;
  float *sGi2 = sBo1 + CZ, *sBi2 = sGi2 + CZ, *sGo2 = sBi2 + CZ, *sBo2 = sGo2 + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + Lay::BARS_OFF);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3, *wFull = bars + 4, *wEmpty = wFull + SLOTS;
  uint8_t* sFz = smem + Lay::SFZ_OFF;                       // FZ_SMEM only: 2x [64][32] f16 SWIZZLE_64B = 8,192 B (1024B-aligned; 230,400 <= 232,448)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) {
    sGi1[i] = p.gi1[i]; sBi1[i] = p.bi1[i]; sGo1[i] = p.go1[i]; sBo1[i] = p.bo1[i];
    sGi2[i] = p.gi2[i]; sBi2[i] = p.bi2[i]; sGo2[i] = p.go2[i]; sBo2[i] = p.bo2[i];
  }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG);
    for (int s = 0; s < SLOTS; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x1); prefetch_map(&p.tm_x2); prefetch_map(&p.tm_z); prefetch_map(&p.tm_o);
    if constexpr (!E8G || !E8P) { prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); }
    if constexpr (E8G || E8P) { prefetch_map(&p.tm_w8_1); prefetch_map(&p.tm_w8_2); }
  }
  __syncthreads();
  auto decodeTile = [&](int tile, int& i0, int& j0, bool& packed) {
    if (tile < p.full_tiles) {
      packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
    } else {
      packed = true; i0 = (tile - p.full_tiles) * (2 * p.pack); j0 = p.full_j * BJ;
    }
  };
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1, xFull, j0, i0 + c, 64 * cb);
        } else {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1_p, xFull, j0, i0 + c * p.pack, 64 * cb);
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(zEmpty, 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if (!packed) {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
        } else {
          for (int kc = 0; kc < 4; ++kc)
            for (int c = 0; c < NCWG; ++c) tma_load_3d(sZ + kc * CHUNK_BYTES + c * 8192, &p.tm_z_p, zFull, 64 * kc, j0, i0 + c * p.pack);
        }
        mbar_wait(zEmpty, 0);
        mbar_expect(zFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb) tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2, zFull, j0, i0 + c, 64 * cb);
        } else {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb) tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2_p, zFull, j0, i0 + c * p.pack, 64 * cb);
        }
      }
    } else if (warp == 1 && lane == 0) {
      for (uint32_t w = 0; w < (uint32_t)nIter * 16; ++w) {
        const int s = w % SLOTS; const uint32_t u = w / SLOTS;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int b16 = w & 15, b = b16 & 7;
        const CUtensorMap* mw = (b16 < 8) ? &p.tm_w1 : &p.tm_w2;
        const CUtensorMap* mw8 = (b16 < 8) ? &p.tm_w8_1 : &p.tm_w8_2;
        uint8_t* dst = sW + s * PAIR_BYTES;
        mbar_expect(wFull + s, PAIR_BYTES);
        if constexpr (E8G) { for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + kc * 4096, mw8, wFull + s, 128 * kc, 32 * b, 0); }
        else { for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 4096, mw, wFull + s, 64 * kc, 32 * b, 0); }
        if constexpr (E8P) { for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + WG_BYTES + kc * 4096, mw8, wFull + s, 128 * kc, CZ + 32 * b, 0); }
        else { for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + WG_BYTES + kc * 4096, mw, wFull + s, 64 * kc, CZ + 32 * b, 0); }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7, rho0 = 64 * cw + 16 * wiw;
  const uint32_t sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint32_t xb1 = sX_u + (uint32_t)(cw * SX_WG), xb2 = sZ_u + (uint32_t)(cw * SX_WG);
  uint8_t* ob0 = sO + (warp - 4) * (O_SLOTS * G_OUT);
  const int warpsPerRow = (p.pack == 4) ? 1 : ((p.pack == 2) ? 2 : 4);
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    int i0, j0; bool packed; decodeTile((int)blockIdx.x + t * (int)gridDim.x, i0, j0, packed);
    const int i = packed ? (i0 + cw * p.pack + wiw / warpsPerRow) : (i0 + cw);
    const int j = packed ? (j0 + (wiw % warpsPerRow) * 16) : (j0 + 16 * wiw);
#pragma unroll 1
    for (int ph = 0; ph < 2; ++ph) {
      const float* gi = ph ? sGi2 : sGi1;
      const float* bi = ph ? sBi2 : sBi1;
      const float* go = ph ? sGo2 : sGo1;
      const float* bo = ph ? sBo2 : sBo1;
      const float hinvG = E8G ? 0.5f * (ph ? p.invG2 : p.invG1) : 0.5f;
      const float halfScale = E8P ? 0.5f * (ph ? p.invP2 : p.invP1) : 0.5f;
      const uint32_t resBase = ph ? sX_u : sZ_u;
      const uint32_t prodBase = ph ? xb2 : xb1;
      if (ph == 0) mbar_wait(zFull, 0);
      constexpr int FZ_REG = FZ_SMEM ? (KS - 2) : (E8G ? 1 : KS);
      uint32_t fz[FZ_REG][4], ez[KS / 2][4], ex[KS / 2][4], fx[E8P ? 1 : KS][4];
      const uint32_t sFz_wg = smem_u32(sFz) + (uint32_t)(cw * 4096);
      {
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
        if constexpr (E8G) {
          uint32_t fzTmp[KS][4];
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
          if (ph == 1) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
          ln_regs8(ez, fzTmp, gi, bi, lane, p.eps);
        } else if constexpr (FZ_SMEM) {
          uint32_t fzTmp[KS][4];
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
          if (ph == 1) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
          ln_regs(fzTmp, gi, bi, lane, p.eps);
          const uint32_t frow = (uint32_t)(16 * wiw + r8 + ((m & 1) ? 8 : 0));
          const uint32_t sw64 = (frow >> 1) & 3u, atom = (uint32_t)(m >> 1);
          named_bar_sync(2 + cw, 128);
          stsm_x4(sFz_wg + frow * 64u + ((atom ^ sw64) << 4), fzTmp[KS - 2][0], fzTmp[KS - 2][1], fzTmp[KS - 2][2], fzTmp[KS - 2][3]);
          stsm_x4(sFz_wg + frow * 64u + (((2u + atom) ^ sw64) << 4), fzTmp[KS - 1][0], fzTmp[KS - 1][1], fzTmp[KS - 1][2], fzTmp[KS - 1][3]);
          fence_proxy_async();
          named_bar_sync(2 + cw, 128);
#pragma unroll
          for (int ks = 0; ks < KS - 2; ++ks) {
            fz[ks][0] = fzTmp[ks][0]; fz[ks][1] = fzTmp[ks][1]; fz[ks][2] = fzTmp[ks][2]; fz[ks][3] = fzTmp[ks][3];
            fence_regs(fz[ks]);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) ldsm_x4(fz[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
          if (ph == 1) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
          ln_regs(fz, gi, bi, lane, p.eps);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fence_regs(fz[ks]);
        }
      }
      if (ph == 0) mbar_wait(xFull, t & 1);
      else mbar_wait(zFull, 1);
      if constexpr (E8P) {
        uint32_t fxTmp[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t off = packed ? ((uint32_t)(ch & 63) * 128u + col) : swz128(ch & 63, col);
          ldsm_x4_t(fxTmp[ks], prodBase + (uint32_t)(ch >> 6) * 8192u + off);
        }
        if (ph == 0) named_bar_sync(1, 256);
        else { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
        ln_regs8(ex, fxTmp, go, bo, lane, p.eps);
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t off = packed ? ((uint32_t)(ch & 63) * 128u + col) : swz128(ch & 63, col);
          ldsm_x4_t(fx[ks], prodBase + (uint32_t)(ch >> 6) * 8192u + off);
        }
        if (ph == 0) named_bar_sync(1, 256);
        else { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
        ln_regs(fx, go, bo, lane, p.eps);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
      }
#pragma unroll 1
      for (int b = 0; b < 8; ++b, ++w) {
        const int sw = w % SLOTS;
        float ag[16], ap[16];
        mbar_wait(wFull + sw, (w / SLOTS) & 1);
        wgmma_fence();
        if constexpr (E8G) chain32e(ag, ez, smem_desc(sW_u + sw * PAIR_BYTES));
        else if constexpr (FZ_SMEM) {
          const uint64_t db = smem_desc(sW_u + sw * PAIR_BYTES);
          const uint64_t da = smem_desc64(sFz_wg);
          chain32_(ag, fz, (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS - 2>{});
          mma32s<0,  ((KS - 2) >> 2) * 4096 + ((KS - 2) & 3) * 32>(ag, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
          mma32s<32, ((KS - 1) >> 2) * 4096 + ((KS - 1) & 3) * 32>(ag, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
        } else chain32(ag, fz, smem_desc(sW_u + sw * PAIR_BYTES));
        wgmma_commit();
        wgmma_fence();
        if constexpr (E8P) chain32e(ap, ex, smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES));
        else chain32(ap, fx, smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES));
        wgmma_commit();
        uint32_t rA[4], rB[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
          uint32_t r4[4];
          ldsm_x4(r4, resBase + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
          rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
        }
        wgmma_wait1();
        fence_regs(ag);
        float activated[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) activated[e] = fmaf(halfScale, tanhf_(ag[e] * hinvG), halfScale);
        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + sw);
        if (ph == 0) {
          storeGated32(sX_u + (uint32_t)(b >> 1) * CHUNK_BYTES + (uint32_t)rho0 * 128u, b, lane, rA, rB, ap, activated);
        } else {
          uint8_t* ob = (O_SLOTS == 2) ? (ob0 + ((b >> 1) & 1) * G_OUT) : ob0;
          if (!(b & 1)) {
            if (lane == 0) { if constexpr (O_SLOTS == 2) tma_wait_read1(); else tma_wait_read0(); }
            __syncwarp();
          }
          storeGated32(smem_u32(ob), b, lane, rA, rB, ap, activated);
          if (b & 1) {
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) { tma_store_3d(&p.tm_o, ob, 64 * (b >> 1), j, i); tma_commit(); }
          }
        }
      }
      if (ph == 1) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(xEmpty); }
      if constexpr (!E8G) { for (int ks = 0; ks < FZ_REG; ++ks) fence_regs(fz[ks]); }
      else { for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]); }
      if constexpr (!E8P) { for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]); }
      else { for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ex[ks]); }
    }
  }
  if (lane == 0) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

LF_ONCE_H void triOutDual(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                       int L, int Lp, const std::string& Tn1, const std::string& Tn2)
#if LF_BODY_H
{
  const int e8 = outputMode(L);
  const TriOutW& tw1 = getTriOutW(Tn1, e8 != 0);
  const TriOutW& tw2 = getTriOutW(Tn2, e8 != 0);
  using tc5a::map3;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int rem = (int)gd.nc & 63, full_j_cand = (int)gd.nc / BJ;
  int pack = 1;
  if (rem >= 1 && rem <= 16 && (int)gd.pc >= full_j_cand * BJ + 16 && (int)gd.pr >= ((int)gd.nr + 7) / 8 * 8) pack = 4;
  else if (rem >= 17 && rem <= 32 && (int)gd.pc >= full_j_cand * BJ + 32 && (int)gd.pr >= ((int)gd.nr + 3) / 4 * 4) pack = 2;
  const int full_j = (pack > 1) ? full_j_cand : tiles_j;
  const int full_tiles = (int)((gd.nr + BI - 1) / BI) * full_j;
  const int edge_tiles = (pack > 1) ? (int)((gd.nr + 2 * pack - 1) / (2 * pack)) : 0;
  DualParams p{};
  p.tm_x1 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_x2 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (pack > 1) {
    const uint32_t col = (uint32_t)(64 / pack);
    p.tm_x1_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_x2_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_z_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw1.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw2.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gi1 = TRI90_F(Tn1 + "leftNormInputScale"); p.bi1 = TRI90_F(Tn1 + "leftNormInputOffset");
  p.go1 = TRI90_F(Tn1 + "centerNormScale"); p.bo1 = TRI90_F(Tn1 + "centerNormOffset");
  p.gi2 = TRI90_F(Tn2 + "leftNormInputScale"); p.bi2 = TRI90_F(Tn2 + "leftNormInputOffset");
  p.go2 = TRI90_F(Tn2 + "centerNormScale"); p.bo2 = TRI90_F(Tn2 + "centerNormOffset");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.full_j = full_j; p.full_tiles = full_tiles; p.num_tiles = full_tiles + edge_tiles; p.pack = pack; p.eps = 1e-5f;
  if (e8) {
    p.tm_w8_1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw1.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w8_2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw2.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.invG1 = 1.f / (16.f * tw1.sg); p.invP1 = 1.f / (16.f * tw1.sp);
    p.invG2 = 1.f / (16.f * tw2.sg); p.invP2 = 1.f / (16.f * tw2.sp);
  }
  const unsigned g = (unsigned)std::min(p.num_tiles, smCount());
  auto run = [&](auto kernel, size_t smem) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, smem, "tri90::triOutDual90K");
    kernel<<<g, NTHR, smem, STREAM>>>(p);
  };
  if (e8 == 1)      run(triOutDual90K<1, 3>, DualLay<1, 3>::SMEM);
  else if (e8 == 3) run(triOutDual90K<3, 3>, DualLay<3, 3>::SMEM);
  else if (e8 == 2) run(triOutDual90K<2, 3>, DualLay<2, 3>::SMEM);
  else              run(triOutDual90K<0, 2>, DualLay<0, 2>::SMEM);
}
#else
;
#endif

// ---- 3-in-1 fused parallel dual triangle output + 512-wide e4m3 pair transition (Chai-1 8-bit):
// Computes dst = src + triOut(out) + triOut(in) + trans512(src) in ONE pass over src/dst, eliminating
// 100% of transIn90SRK<512,true>'s pair DRAM traffic (241 GB/fold at 522) and 576 kernel launches.
// Uses sZ (64 KB) + sW (48 KB) as a 3-slot 32 KB weight ring for trans512 with ph==1 prefetch overlap,
// warpgroup ping-pong, and 4x16/2x32 right-edge packing. Bit-identical to triOutDual90K<1,3> + transIn90SRK<512,true>.
#ifndef LF_TRIOUT_DT_FAST
#define LF_TRIOUT_DT_FAST 1  // (triOutDualTrans90K: bit-exact ldsm_x4/stsm_x4 epilogue -> 0 spills, L2 evict_first/last cache hints)
#endif
#if LF_TRI90 && LF_TRIOUT_DT_FAST
T90_DEVI uint64_t dt_evict_first() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
T90_DEVI uint64_t dt_evict_last() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
T90_DEVI void dt_tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(b)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif

struct DualTransParams {
  CUtensorMap tm_x1, tm_x2, tm_z, tm_x1_p, tm_x2_p, tm_z_p, tm_w1, tm_w2, tm_w8_1, tm_w8_2, tm_tw1, tm_tw2, tm_o, tm_o_p;
  const float *gi1, *bi1, *go1, *bo1, *gi2, *bi2, *go2, *bo2, *gtr, *btr;
  int nr, nc, full_j, full_tiles, num_tiles, pack;
  float invG1, invG2, invTr1, invTr2, eps;
};
constexpr size_t DT_SMEM = 65536 + 65536 + 32768 + 49152 + 10 * CZ * 4 + 256;
static_assert(DT_SMEM <= 232448, "triOutDualTrans90K shared memory");

__global__ void __launch_bounds__(NTHR, 1) triOutDualTrans90K(const __grid_constant__ DualTransParams p)
#if LF_OWN(0)
{
#if LF_TRI90
  constexpr int TIK = 512, WG_BYTES = 8192, PAIR_BYTES = 24576, SX_WG = 64 * CZ * 2, SX_BOX = 8192;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: prod1 -> src+d1 -> src+d1+d2 -> dst
  uint8_t* sZ = sX + 65536;                                 // 64 KB: src -> prod2 -> trans W slots 0,1
  uint8_t* sTrX = sZ + 65536;                               // 32 KB: LN_tr(src) e4m3
  uint8_t* sW = sTrX + 32768;                               // 48 KB: 2x24KB (triOut) / trans W slot 2
  float* sGi1 = reinterpret_cast<float*>(sW + 49152);
  float *sBi1 = sGi1 + CZ, *sGo1 = sBi1 + CZ, *sBo1 = sGo1 + CZ;
  float *sGi2 = sBo1 + CZ, *sBi2 = sGi2 + CZ, *sGo2 = sBi2 + CZ, *sBo2 = sGo2 + CZ;
  float *sGtr = sBo2 + CZ, *sBtr = sGtr + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBtr + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *wFull = bars + 4, *wEmpty = bars + 6, *twFull = bars + 8, *twEmpty = bars + 11;
  uint64_t *szFree = bars + 14, *zProdEmpty = bars + 15;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) {
    sGi1[i] = p.gi1[i]; sBi1[i] = p.bi1[i]; sGo1[i] = p.go1[i]; sBo1[i] = p.bo1[i];
    sGi2[i] = p.gi2[i]; sBi2[i] = p.bi2[i]; sGo2[i] = p.go2[i]; sBo2[i] = p.bo2[i];
    sGtr[i] = p.gtr[i]; sBtr[i] = p.btr[i];
  }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG);
    mbar_init(szFree, 1); mbar_init(zProdEmpty, 4 * NCWG);
    for (int s = 0; s < 2; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    for (int s = 0; s < 3; ++s) { mbar_init(twFull + s, 1); mbar_init(twEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x1); prefetch_map(&p.tm_x2); prefetch_map(&p.tm_z); prefetch_map(&p.tm_o);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_w8_1); prefetch_map(&p.tm_w8_2);
    prefetch_map(&p.tm_tw1); prefetch_map(&p.tm_tw2);
  }
  __syncthreads();
  auto decodeTile = [&](int tile, int& i0, int& j0, bool& packed) {
    if (tile < p.full_tiles) {
      packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
    } else {
      packed = true; i0 = (tile - p.full_tiles) * (2 * p.pack); j0 = p.full_j * BJ;
    }
  };
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
#if LF_TRIOUT_DT_FAST
      const uint64_t polFirst = dt_evict_first();
#endif
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb)
#if LF_TRIOUT_DT_FAST
              dt_tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1, xFull, j0, i0 + c, 64 * cb, polFirst);
#else
              tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1, xFull, j0, i0 + c, 64 * cb);
#endif
        } else {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb)
#if LF_TRIOUT_DT_FAST
              dt_tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1_p, xFull, j0, i0 + c * p.pack, 64 * cb, polFirst);
#else
              tma_load_3d(sX + c * SX_WG + cb * SX_BOX, &p.tm_x1_p, xFull, j0, i0 + c * p.pack, 64 * cb);
#endif
        }
      }
    } else if (warp == 0 && lane == 0) {
#if LF_TRIOUT_DT_FAST
      const uint64_t polFirst = dt_evict_first();
#endif
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(szFree, (it - 1) & 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if (!packed) {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
        } else {
          for (int kc = 0; kc < 4; ++kc)
            for (int c = 0; c < NCWG; ++c) tma_load_3d(sZ + kc * CHUNK_BYTES + c * 8192, &p.tm_z_p, zFull, 64 * kc, j0, i0 + c * p.pack);
        }
        mbar_wait(zEmpty, it & 1);
        mbar_expect(zFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb)
#if LF_TRIOUT_DT_FAST
              dt_tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2, zFull, j0, i0 + c, 64 * cb, polFirst);
#else
              tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2, zFull, j0, i0 + c, 64 * cb);
#endif
        } else {
          for (int c = 0; c < NCWG; ++c)
            for (int cb = 0; cb < 4; ++cb)
#if LF_TRIOUT_DT_FAST
              dt_tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2_p, zFull, j0, i0 + c * p.pack, 64 * cb, polFirst);
#else
              tma_load_3d(sZ + c * SX_WG + cb * SX_BOX, &p.tm_x2_p, zFull, j0, i0 + c * p.pack, 64 * cb);
#endif
        }
      }
    } else if (warp == 1 && lane == 0) {
#if LF_TRIOUT_DT_FAST
      const uint64_t polLast = dt_evict_last();
#endif
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(twEmpty + 2, (it - 1) & 1);
        for (int b16 = 0; b16 < 16; ++b16) {
          const int s = b16 & 1, u = b16 >> 1;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          const int b = b16 & 7;
          const CUtensorMap* mw = (b16 < 8) ? &p.tm_w1 : &p.tm_w2;
          const CUtensorMap* mw8 = (b16 < 8) ? &p.tm_w8_1 : &p.tm_w8_2;
          uint8_t* dst = sW + s * PAIR_BYTES;
          mbar_expect(wFull + s, PAIR_BYTES);
#if LF_TRIOUT_DT_FAST
          for (int kc = 0; kc < 2; ++kc) dt_tma_load_3d(dst + kc * 4096, mw8, wFull + s, 128 * kc, 32 * b, 0, polLast);
          for (int kc = 0; kc < 4; ++kc) dt_tma_load_3d(dst + WG_BYTES + kc * 4096, mw, wFull + s, 64 * kc, CZ + 32 * b, 0, polLast);
#else
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + kc * 4096, mw8, wFull + s, 128 * kc, 32 * b, 0);
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + WG_BYTES + kc * 4096, mw, wFull + s, 64 * kc, CZ + 32 * b, 0);
#endif
        }
        mbar_wait(zProdEmpty, it & 1);
        for (int w = 0; w < 16; ++w) {
          const int s = w % 3, q3 = w / 3;
          if (w == 2) {
            mbar_wait(wEmpty + 0, 1); mbar_wait(wEmpty + 1, 1);
          } else if (w >= 3) {
            mbar_wait(twEmpty + s, ((s ? it : 0) + q3 - 1) & 1);
          }
          const int j = w >> 1, h = w & 1;
          uint8_t* dst = (s == 0) ? sZ : ((s == 1) ? sZ + 32768 : sW);
          if (h == 0) {
            mbar_expect(twFull + s, 32768);
#if LF_TRIOUT_DT_FAST
            dt_tma_load_3d(dst, &p.tm_tw1, twFull + s, 0, 128 * j, 0, polLast);
            dt_tma_load_3d(dst + 16384, &p.tm_tw1, twFull + s, 128, 128 * j, 0, polLast);
#else
            tma_load_3d(dst, &p.tm_tw1, twFull + s, 0, 128 * j, 0);
            tma_load_3d(dst + 16384, &p.tm_tw1, twFull + s, 128, 128 * j, 0);
#endif
          } else {
            mbar_expect(twFull + s, 16384);
#if LF_TRIOUT_DT_FAST
            dt_tma_load_3d(dst, &p.tm_tw2, twFull + s, BH * j, 0, 0, polLast);
#else
            tma_load_3d(dst, &p.tm_tw2, twFull + s, BH * j, 0, 0);
#endif
          }
        }
        mbar_wait(twEmpty + 1, it & 1);
        mbar_wait(twEmpty + 0, 1);
        mbar_arrive(szFree);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3, rho0 = 64 * cw + 16 * wiw;
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sTrX_u = smem_u32(sTrX), sW_u = smem_u32(sW);
  const uint32_t xb1 = sX_u + (uint32_t)(cw * SX_WG), xb2 = sZ_u + (uint32_t)(cw * SX_WG);
  const uint64_t dxa = smem_desc(sTrX_u + (uint32_t)(cw * 8192));
  const float hinv = 0.5f * p.invTr1, hsi = 2.f * p.invTr1 * p.invTr1;

  for (int t = 0; t < nIter; ++t) {
    int i0, j0; bool packed; decodeTile((int)blockIdx.x + t * (int)gridDim.x, i0, j0, packed);
    mbar_wait(zFull, 0);
    // Compute LN_tr(src) from sZ -> sTrX (32 KB e4m3) in 4-row batches (exact match to transIn90SRK<512,true>)
    {
      float gm[8], bt[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { gm[e] = sGtr[8 * lane + e]; bt[e] = sBtr[8 * lane + e]; }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(rho0 + u4 + k);
          const uint4 x = lds128(sZ_u + (uint32_t)(lane >> 3) * 16384u + swz128(trow, (uint32_t)((lane & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) { s[k] += __shfl_xor_sync(0xffffffffu, s[k], o); }
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) { ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o); }
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { r[k] = rsqrtf_(ss[k] * (1.f / CZ) + p.eps); }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(rho0 + u4 + k);
          const uint32_t h0 = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
          const uint32_t h1 = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
          const uint32_t h2 = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
          const uint32_t h3 = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
          const uint32_t lo8 = h2_x16_to_e4m3x2(h0) | (h2_x16_to_e4m3x2(h1) << 16);
          const uint32_t hi8 = h2_x16_to_e4m3x2(h2) | (h2_x16_to_e4m3x2(h3) << 16);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sTrX_u + (uint32_t)(lane >> 4) * 16384u + swz128(trow, (uint32_t)(((lane & 15) >> 1) * 16)) + (uint32_t)((lane & 1) * 8)),
                          "r"(lo8), "r"(hi8) : "memory");
        }
      }
    }
    // Phase 0 & 1: triOut(out) + triOut(in) -> sX holds src + delta1 + delta2
#pragma unroll 1
    for (int ph = 0; ph < 2; ++ph) {
      const float* gi = ph ? sGi2 : sGi1; const float* bi = ph ? sBi2 : sBi1;
      const float* go = ph ? sGo2 : sGo1; const float* bo = ph ? sBo2 : sBo1;
      const float hinvG = 0.5f * (ph ? p.invG2 : p.invG1);
      const uint32_t resBase = ph ? sX_u : sZ_u, prodBase = ph ? xb2 : xb1;
      uint32_t ez[KS / 2][4], fx[KS][4];
      {
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
        uint32_t fzTmp[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
        if (ph == 1) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty); }
        ln_regs8(ez, fzTmp, gi, bi, lane, p.eps);
      }
      if (ph == 0) mbar_wait(xFull, t & 1);
      else mbar_wait(zFull, 1);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
        const uint32_t off = packed ? ((uint32_t)(ch & 63) * 128u + col) : swz128(ch & 63, col);
        ldsm_x4_t(fx[ks], prodBase + (uint32_t)(ch >> 6) * 8192u + off);
      }
      if (ph == 0) named_bar_sync(1, 256);
      else { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zProdEmpty); }
      ln_regs(fx, go, bo, lane, p.eps);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
#pragma unroll 1
      for (int b = 0; b < 8; ++b) {
        const int b16 = ph * 8 + b, sw = b16 & 1, u = b16 >> 1;
        float ag[16], ap[16];
        const uint64_t dwg = smem_desc(sW_u + sw * PAIR_BYTES);
        const uint64_t dwp = smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES);
        mbar_wait(wFull + sw, u & 1);
        wgmma_fence(); chain32e(ag, ez, dwg); wgmma_commit();
        wgmma_fence(); chain32(ap, fx, dwp); wgmma_commit();
        uint32_t rA[4], rB[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
          uint32_t r4[4];
          ldsm_x4(r4, resBase + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
          rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
        }
        wgmma_wait1(); fence_regs(ag);
        float activated[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) activated[e] = fmaf(0.5f, tanhf_(ag[e] * hinvG), 0.5f);
        wgmma_wait0(); fence_regs(ap);
        __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + sw);
        storeGated32(sX_u + (uint32_t)(b >> 1) * CHUNK_BYTES + (uint32_t)rho0 * 128u, b, lane, rA, rB, ap, activated);
      }
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]);
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
    }
    // Phase 2: Transition(512) from sTrX with 3-slot ring (sZ+0, sZ+32K, sW+0) + WG ping-pong
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    float out[128];
    auto twAddr = [&](int s) -> uint32_t { return s == 0 ? sZ_u : (s == 1 ? sZ_u + 32768u : sW_u); };
    auto step = [&](int j, bool first) {
      const int w1 = 2 * j, w2 = w1 + 1;
      const int s1 = w1 % 3, s2 = w2 % 3, sPrev = (w1 + 2) % 3;
      const uint64_t dw1 = smem_desc(twAddr(s1));
      float ab[64];
      if (cw || !first) named_bar_sync(3 + cw, 256);
      mbar_wait(twFull + s1, ((s1 ? t : 0) + w1 / 3) & 1);
      wgmma_fence(); chainSS128_8(ab, dxa, dw1); wgmma_commit();
      if (!cw || j + 1 < TIK / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");
      wgmma_wait0(); fence_regs(ab);
      __syncwarp();
      if (lane == 0) {
        if (!first) mbar_arrive(twEmpty + sPrev);
        mbar_arrive(twEmpty + s1);
      }
      uint32_t hf[2][4];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
          const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];
          const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];
          hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi, tanhf_(a00 * hinv), hsi) * ab[32 + 4 * c0 + 0],
                                        a01 * fmaf(hsi, tanhf_(a01 * hinv), hsi) * ab[32 + 4 * c0 + 1]) |
                         (cvt_e4m3x2_f32(a10 * fmaf(hsi, tanhf_(a10 * hinv), hsi) * ab[32 + 4 * c1 + 0],
                                         a11 * fmaf(hsi, tanhf_(a11 * hinv), hsi) * ab[32 + 4 * c1 + 1]) << 16);
          hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi, tanhf_(a02 * hinv), hsi) * ab[32 + 4 * c0 + 2],
                                            a03 * fmaf(hsi, tanhf_(a03 * hinv), hsi) * ab[32 + 4 * c0 + 3]) |
                             (cvt_e4m3x2_f32(a12 * fmaf(hsi, tanhf_(a12 * hinv), hsi) * ab[32 + 4 * c1 + 2],
                                             a13 * fmaf(hsi, tanhf_(a13 * hinv), hsi) * ab[32 + 4 * c1 + 3]) << 16);
        }
      }
      const uint64_t d3 = smem_desc64(twAddr(s2));
      const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
      mbar_wait(twFull + s2, ((s2 ? t : 0) + w2 / 3) & 1);
      wgmma_fence();
      if (first) { mma256r8<0, 0>(out, hf[0], lo, hi); } else { mma256r8<0, 1>(out, hf[0], lo, hi); }
      mma256r8<32, 1>(out, hf[1], lo, hi);
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 2; ++s) { fence_regs(hf[s]); }
    };
    step(0, true);
#pragma unroll 1
    for (int j = 1; j < TIK / BH; ++j) step(j, false);
    wgmma_wait0(); fence_regs(out);
    __syncwarp(); if (lane == 0) mbar_arrive(twEmpty + 0);
#if LF_TRIOUT_DT_FAST
    const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
      const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
      uint32_t r[4];
      ldsm_x4(r, sX_u + off);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j] * p.invTr2, bfhi(r[j]) + out[8 * h + 2 * j + 1] * p.invTr2);
      stsm_x4(sX_u + off, r[0], r[1], r[2], r[3]);
    }
#else
    const uint32_t rl = (uint32_t)(64 * cw + 16 * wiw + g);
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sX + off); uint32_t* r1 = r0 + 256;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = pack_bf16(bflo(x0) + out[4 * nb + 0] * p.invTr2, bfhi(x0) + out[4 * nb + 1] * p.invTr2);
      *r1 = pack_bf16(bflo(x1) + out[4 * nb + 2] * p.invTr2, bfhi(x1) + out[4 * nb + 3] * p.invTr2);
    }
#endif
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (elect) {
      if (!packed) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw); }
      } else {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o_p, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw * p.pack); }
      }
      tma_commit();
      tma_wait_read0();
    }
    named_bar_sync(1 + cw, 128);
    if (lane == 0) mbar_arrive(xEmpty);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

LF_ONCE_H bool triOutDualTrans(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                            int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN)
#if LF_BODY_H
{
  if (!(PAIR16 && fp8TriHopper() && outputMode(L) == 1 && smCount() >= 114)) return false;
  constexpr int TIK = 512;
  const TriOutW& tw1 = getTriOutW(Tn1, true);
  const TriOutW& tw2 = getTriOutW(Tn2, true);
  const TransW& trw = getTransW(TrN, TIK, true);
  using tc5a::map3;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int rem = (int)gd.nc & 63, full_j_cand = (int)gd.nc / BJ;
  int pack = 1;
  if (rem >= 1 && rem <= 16 && (int)gd.pc >= full_j_cand * BJ + 16 && (int)gd.pr >= ((int)gd.nr + 7) / 8 * 8) pack = 4;
  else if (rem >= 17 && rem <= 32 && (int)gd.pc >= full_j_cand * BJ + 32 && (int)gd.pr >= ((int)gd.nr + 3) / 4 * 4) pack = 2;
  const int full_j = (pack > 1) ? full_j_cand : tiles_j;
  const int full_tiles = (int)((gd.nr + BI - 1) / BI) * full_j;
  const int edge_tiles = (pack > 1) ? (int)((gd.nr + 2 * pack - 1) / (2 * pack)) : 0;
  DualTransParams p{};
  p.tm_x1 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_x2 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (pack > 1) {
    const uint32_t col = (uint32_t)(64 / pack);
    p.tm_x1_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_x2_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_z_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_o_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw1.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw2.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w8_1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw1.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w8_2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw2.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_tw1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, trw.w1e, {(uint64_t)CZ, (uint64_t)2 * TIK, 1}, {(uint64_t)CZ, (uint64_t)2 * TIK * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_tw2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, trw.w2e, {(uint64_t)TIK, (uint64_t)CZ, 1}, {(uint64_t)TIK, (uint64_t)CZ * TIK}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.gi1 = TRI90_F(Tn1 + "leftNormInputScale"); p.bi1 = TRI90_F(Tn1 + "leftNormInputOffset");
  p.go1 = TRI90_F(Tn1 + "centerNormScale"); p.bo1 = TRI90_F(Tn1 + "centerNormOffset");
  p.gi2 = TRI90_F(Tn2 + "leftNormInputScale"); p.bi2 = TRI90_F(Tn2 + "leftNormInputOffset");
  p.go2 = TRI90_F(Tn2 + "centerNormScale"); p.bo2 = TRI90_F(Tn2 + "centerNormOffset");
  p.gtr = TRI90_F(TrN + "inputLayerNormScale"); p.btr = TRI90_F(TrN + "inputLayerNormOffset");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.full_j = full_j; p.full_tiles = full_tiles; p.num_tiles = full_tiles + edge_tiles; p.pack = pack;
  p.invG1 = 1.f / (16.f * tw1.sg); p.invG2 = 1.f / (16.f * tw2.sg);
  p.invTr1 = 1.f / (16.f * trw.s1); p.invTr2 = 1.f / (4.f * trw.s2); p.eps = 1e-5f;
  static bool attr = false;
  if (!attr) { smemAttrNamed(triOutDualTrans90K, DT_SMEM, "tri90::triOutDualTrans90K"); attr = true; }
  triOutDualTrans90K<<<(unsigned)std::min(p.num_tiles, smCount()), NTHR, DT_SMEM, STREAM>>>(p);
  return true;
}
#else
;
#endif

#if LF_TRI90
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s_sd(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS0_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS0(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS0_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#if LF_TRI16_BF16
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s_bf_sd(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS0_bf_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s_bf_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS0_bf(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS0_bf_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif
#if LF_EF2_HACC
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64sH_sd(uint32_t (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS0H_(uint32_t (&acc)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64sH_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS0H(uint32_t (&acc)[16], uint64_t da, uint64_t db) {
  chainSS0H_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif

template <int OFF, int SD = 1>
T90_DEVI void mma256r_sd(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]), "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]), "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]), "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]), "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]), "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]), "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]), "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]), "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]), "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]), "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    mma256r<OFF>(d, a, lo, hi);
  }
}
template <int OFF, int SD = 1>
T90_DEVI void mma32r_sd(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    mma32r<OFF, 1>(d, a, lo, hi);
  }
}
template <int... Is>
T90_DEVI void chain32_0_(float (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r_sd<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32_0(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t d) {
  chain32_0_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS>{});
}
T90_DEVI void ln_regs_ldg(uint32_t (&fa)[KS][4], const float* g, const float* b, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(g + k0)),     c0 = __ldg(reinterpret_cast<const float2*>(b + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(g + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(b + k0 + 8));
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
T90_DEVI void ln_frag_ldg(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  ln_regs_ldg(fa, g, b, lane, eps);
}
#endif

#ifndef LF_EF2_BUILD
// ---- 100% 16-bit 3-in-1 fused parallel dual triangle output + 512-wide pair transition (Chai-1 16-bit):
// Computes dst = src + triOut(out) + triOut(in) + trans512(src) in ONE pass over src/dst, eliminating
// transIn90K<512>'s pair DRAM reads/writes and 144+ kernel launches per fold.
// Phase 1 (ph=0,1): WIDE64 (m64n64k16) triOut(out) + triOut(in) on 3-slot 96 KB sW ring (prod1/prod2 staged
// through sW[0..64K] while sZ keeps src untouched; sX accumulates src+d1 -> src+d1+d2).
// Phase 2: in-place LN_tr(sZ) -> f16 sZ, then 16-bit SwiGLU(512) on 3-slot 96 KB sW ring ->
// in-place sX += out -> TMA store from sX overlapped with next tile's sZ + prod1 TMA loads.
struct DualTrans16Params {
  CUtensorMap tm_x1, tm_x2, tm_z, tm_x1_p, tm_x2_p, tm_z_p, tm_w1, tm_w2, tm_tw1, tm_tw2, tm_o, tm_o_p;
  const float *gi1, *bi1, *go1, *bo1, *gi2, *bi2, *go2, *bo2, *gtr, *btr;
  int nr, nc, full_j, full_tiles, num_tiles, pack;
  float eps;
};
constexpr size_t DT16_SMEM = 65536 + 65536 + 98304 + 256;
static_assert(DT16_SMEM <= 232448, "triOutDualTrans90F16K shared memory");

template <bool HAS_PACK>
__global__ void __launch_bounds__(NTHR, 1) triOutDualTrans90F16K(const __grid_constant__ DualTrans16Params p)
#if LF_OWN(2)
{
#if LF_TRI90
  constexpr int TIK = 512, NHC = TIK / BH, SX_WG = 64 * CZ * 2, SX_BOX = 8192;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: src+d1 -> src+d1+d2 -> dst (TMA store)
  uint8_t* sZ = sX + 65536;                                 // 64 KB: bf16 src -> in-place f16 LN_tr(src)
  uint8_t* sW = sZ + 65536;                                 // 96 KB: prod1/prod2[0..64K] <-> 3x32 KB W ring (triOut & trans512)
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW + 98304);
  uint64_t *zFull = bars, *zEmpty = bars + 1;
  uint64_t *xFull = bars + 2, *xFree = bars + 3, *p1Start = bars + 4;
  uint64_t *p1Full = bars + 5, *p1Empty = bars + 8;
  uint64_t *wFull = bars + 11, *wEmpty = bars + 14;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xFree, 1); mbar_init(p1Start, 4 * NCWG);
    for (int s = 0; s < 3; ++s) {
      mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG);
      mbar_init(wFull + s, 1);  mbar_init(wEmpty + s, 4 * NCWG);
    }
    fence_barrier_init();
    prefetch_map(&p.tm_x1); prefetch_map(&p.tm_x2); prefetch_map(&p.tm_z); prefetch_map(&p.tm_o);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_tw1); prefetch_map(&p.tm_tw2);
    if constexpr (HAS_PACK) {
      prefetch_map(&p.tm_x1_p); prefetch_map(&p.tm_x2_p); prefetch_map(&p.tm_z_p); prefetch_map(&p.tm_o_p);
    }
  }
  __syncthreads();
  auto decodeTile = [&](int tile, int& i0, int& j0, bool& packed) {
    if constexpr (HAS_PACK) {
      if (tile < p.full_tiles) {
        packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
      } else {
        packed = true; i0 = (tile - p.full_tiles) * (2 * p.pack); j0 = p.full_j * BJ;
      }
    } else {
      packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
    }
  };
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if (!packed) {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
        } else if constexpr (HAS_PACK) {
          for (int kc = 0; kc < 4; ++kc)
            for (int c = 0; c < NCWG; ++c) tma_load_3d(sZ + kc * CHUNK_BYTES + c * 8192, &p.tm_z_p, zFull, 64 * kc, j0, i0 + c * p.pack);
        }
      }
    } else if (warp == 2 && lane == 0) {
      // Loads prod1 (ph=0) then prod2 (ph=1) into sW[0..64K] once Warp 1 signals xFree
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        for (int ph = 0; ph < 2; ++ph) {
          if (it > 0 || ph > 0) mbar_wait(xFree, (it * 2 + ph - 1) & 1);
          mbar_expect(xFull, 2 * SX_WG);
          if (!packed) {
            const CUtensorMap* mx = ph ? &p.tm_x2 : &p.tm_x1;
            for (int c = 0; c < NCWG; ++c)
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sW + c * SX_WG + cb * SX_BOX, mx, xFull, j0, i0 + c, 64 * cb);
          } else if constexpr (HAS_PACK) {
            const CUtensorMap* mx = ph ? &p.tm_x2_p : &p.tm_x1_p;
            for (int c = 0; c < NCWG; ++c)
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sW + c * SX_WG + cb * SX_BOX, mx, xFull, j0, i0 + c * p.pack, 64 * cb);
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        for (int ph = 0; ph < 2; ++ph) {
          mbar_wait(p1Start, ph);   // consumers finished reading prod_{ph+1} from sW[0..64K]
          const CUtensorMap* mw = ph ? &p.tm_w2 : &p.tm_w1;
          const uint32_t base = p1c;
          for (uint32_t k = 0; k < 8u; ++k, ++p1c) {
            const uint32_t s = p1c % 3u, u = p1c / 3u;
            if (k >= 3u) mbar_wait(p1Empty + s, (u - 1u) & 1u);
            const int b4 = (int)(k >> 1), isP = (int)(k & 1u);
            uint8_t* dst = sW + s * 32768u;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, mw, p1Full + s, 64 * kc, isP * CZ + 64 * b4, 0);
          }
          if (ph == 0) {
            const uint32_t c5 = base + 5u, c6 = base + 6u, c7 = base + 7u;
            const uint32_t s5 = c5 % 3u, s6 = c6 % 3u;
            const uint32_t u5 = (c5 / 3u) & 1u, u6 = (c6 / 3u) & 1u, u7 = (c7 / 3u) & 1u;
            // Drain slots 0 & 1 first so if k=7 landed in slot 2, Warp 2 prefetches prod2 under W_p[3]
            const uint32_t p0 = (s5 == 0u) ? u5 : ((s6 == 0u) ? u6 : u7);
            const uint32_t p1 = (s5 == 1u) ? u5 : ((s6 == 1u) ? u6 : u7);
            const uint32_t p2 = (s5 == 2u) ? u5 : ((s6 == 2u) ? u6 : u7);
            mbar_wait(p1Empty + 0, p0);
            mbar_wait(p1Empty + 1, p1);
            mbar_arrive(xFree);
            mbar_wait(p1Empty + 2, p2);
          }
        }
        // Phase 2 weights: drain ph=1 slots just-in-time before W1a[0], W1b[0], W2[0]
        const uint32_t e5 = p1c - 3u, e6 = p1c - 2u, e7 = p1c - 1u;
        const uint32_t es5 = e5 % 3u, es6 = e6 % 3u;
        const uint32_t eu5 = (e5 / 3u) & 1u, eu6 = (e6 / 3u) & 1u, eu7 = (e7 / 3u) & 1u;
        const uint32_t ep0 = (es5 == 0u) ? eu5 : ((es6 == 0u) ? eu6 : eu7);
        const uint32_t ep1 = (es5 == 1u) ? eu5 : ((es6 == 1u) ? eu6 : eu7);
        const uint32_t ep2 = (es5 == 2u) ? eu5 : ((es6 == 2u) ? eu6 : eu7);
        for (int j = 0; j < NHC; ++j) {
          if (j == 0) mbar_wait(p1Empty + 0, ep0); else mbar_wait(wEmpty + 0, (j - 1) & 1);
          mbar_expect(wFull + 0, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + kc * 8192, &p.tm_tw1, wFull + 0, 64 * kc, 64 * j, 0);
          if (j == 0) mbar_wait(p1Empty + 1, ep1); else mbar_wait(wEmpty + 1, (j - 1) & 1);
          mbar_expect(wFull + 1, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + 32768 + kc * 8192, &p.tm_tw1, wFull + 1, 64 * kc, TIK + 64 * j, 0);
          if (j == 0) mbar_wait(p1Empty + 2, ep2); else mbar_wait(wEmpty + 2, (j - 1) & 1);
          mbar_expect(wFull + 2, 32768);
          tma_load_3d(sW + 65536, &p.tm_tw2, wFull + 2, 64 * j, 0, 0);
        }
        mbar_wait(wEmpty + 0, 1);
        mbar_wait(wEmpty + 1, 1);
        mbar_wait(wEmpty + 2, 1);
        if (it + 1 < nIter) mbar_arrive(xFree);  // sW free immediately -> Warp 2 loads next tile's prod1 under epilogue
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7, rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sX_u = smem_u32(sX), sZ_u = sX_u + 65536u, sW_u = sX_u + 131072u;
  const uint64_t dxa = smem_desc(sZ_u + (uint32_t)(cw * 8192));
  uint32_t p1c = 0;

  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const bool packed = HAS_PACK && (tile >= p.full_tiles);
    // ---- Phase 1 (ph=0,1): 16-bit WIDE64 triOut(out) + triOut(in) -> sX holds src+d1+d2; sZ keeps src untouched
#pragma unroll 1
    for (int ph = 0; ph < 2; ++ph) {
      uint32_t fx[KS][4], fz[KS][4];
      mbar_wait(xFull, ph);
      if (!packed) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          ldsm_x4_t(fx[ks], sW_u + (uint32_t)(cw * SX_WG) + (uint32_t)(ch >> 6) * 8192u + swz128(ch & 63, col));
        }
      } else if constexpr (HAS_PACK) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          ldsm_x4_t(fx[ks], sW_u + (uint32_t)(cw * SX_WG) + (uint32_t)(ch >> 6) * 8192u + (uint32_t)(ch & 63) * 128u + col);
        }
      }
      fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(p1Start);
      ln_regs_ldg(fx, ph ? p.go2 : p.go1, ph ? p.bo2 : p.bo1, lane, p.eps);
      if (ph == 0) {
        if (t > 0 && elect) tma_wait_read0();   // ensure previous tile's sX TMA store finished before we write sX
        mbar_wait(zFull, t & 1);
      }
      named_bar_sync(bar, 128);                 // orders all WG threads after tma_wait_read0 & keeps fx/fz LN separated
      ln_frag_ldg(fz, sZ_u, rho0, ph ? p.gi2 : p.gi1, ph ? p.bi2 : p.bi1, lane, p.eps);
      const uint32_t resBase = ph ? sX_u : sZ_u;
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        float ag[32], ap[32];
        const int sg = (int)(p1c % 3u); const uint32_t ug = p1c / 3u; ++p1c;
        mbar_wait(p1Full + sg, ug & 1u);
        wgmma_fence(); chain64<0, KS>(ag, fz, smem_desc(sW_u + (uint32_t)sg * 32768u)); wgmma_commit();
        const int sp = (int)(p1c % 3u); const uint32_t up = p1c / 3u; ++p1c;
        mbar_wait(p1Full + sp, up & 1u);
        wgmma_fence(); chain64<0, KS>(ap, fx, smem_desc(sW_u + (uint32_t)sp * 32768u)); wgmma_commit();
        uint32_t r[4][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t rbase = resBase + (uint32_t)b * CHUNK_BYTES;
        const uint32_t wbase = sX_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldsm_x4(r[h], rbase + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
        wgmma_wait1(); fence_regs(ag);
        __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + sg);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        wgmma_wait0(); fence_regs(ap);
        __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + sp);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * ag[u], bfhi(r[h][j]) + ap[u + 1] * ag[u + 1]);
          }
          stsm_x4(wbase + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
    }
    named_bar_sync(bar, 128);

    // ---- Phase 2a: 16-lane half-warp LayerNorm(sZ) in-place -> f16 sZ
    {
      constexpr int LANES = 16, ROWS = 2, CHANNELS = 16;
      float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
      for (int e = 0; e < CHANNELS; ++e) {
        const int c = 8 * (lane % LANES) + (e % 8) + (e / 8) * (8 * LANES);
        gm[e] = __ldg(p.gtr + c); bt[e] = __ldg(p.btr + c);
      }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
        s[0] += s[2]; s[1] += s[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
          s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k & 1] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
        ss[0] += ss[2]; ss[1] += ss[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
          ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k & 1] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const int off = (k / ROWS) * 8;
          uint4 h;
          h.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
          h.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
          h.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
          h.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
          sts128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)), h);
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    // ---- Phase 2b: 16-bit SwiGLU W1a/W1b/W2 on 3-slot 96 KB sW ring -> in-place sX += out -> TMA store
    {
      float out[128];
      auto step = [&](int j, bool first) {
        float a[32], b[32];
        mbar_wait(wFull + 0, j & 1);
        wgmma_fence(); chainSS0(a, dxa, smem_desc(sW_u)); wgmma_commit();
        if (!first) {
          wgmma_wait1();
          __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 2);
        }
        mbar_wait(wFull + 1, j & 1);
        wgmma_fence(); chainSS0(b, dxa, smem_desc(sW_u + 32768u)); wgmma_commit();
        wgmma_wait1(); fence_regs(a);
        __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 0);
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = silu(a[e]);
        wgmma_wait0(); fence_regs(b);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(wEmpty + 1);
          if (j == NHC - 1) mbar_arrive(zEmpty);   // sZ dead -> Warp 0 prefetches next tile's src under W2[7] + epilogue
        }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
        }
        mbar_wait(wFull + 2, j & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc(sW_u + 65536u);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if (first) { mma256r_sd<0, 0>(out, hf[0], lo, hi); } else { mma256r_sd<0, 1>(out, hf[0], lo, hi); }
          mma256r<32>(out, hf[1], lo, hi);
          mma256r<64>(out, hf[2], lo, hi);
          mma256r<96>(out, hf[3], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
      };
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step(j, false);
      wgmma_wait0(); fence_regs(out);
      __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 2);
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
        const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
        uint32_t r[4];
        ldsm_x4(r, sX_u + off);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j], bfhi(r[j]) + out[8 * h + 2 * j + 1]);
        stsm_x4(sX_u + off, r[0], r[1], r[2], r[3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        int i0, j0; bool pk; decodeTile(tile, i0, j0, pk);
        if (!pk) {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw); }
        } else if constexpr (HAS_PACK) {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o_p, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw * p.pack); }
        }
        tma_commit();
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

// (FoldBench, Chai-1 in 16-bit, two seeds, 276 interfaces: mean DockQ +0.0004 [-0.0079, +0.0082], share acceptable -0.36 points
// [-1.20, 0]. --define=LF_TRIOUT_DUAL_TRANS16=0: two kernels)
#ifndef LF_TRIOUT_DUAL_TRANS16
#define LF_TRIOUT_DUAL_TRANS16 1
#endif
LF_ONCE_H bool triOutDualTrans16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                              int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN)
#if LF_BODY_H
{
  if (!(LF_TRIOUT_DUAL_TRANS16 && PAIR16 && hopperKernels() && use(L) && smCount() >= 114)) return false;
  constexpr int TIK = 512;
  const TriOutW& tw1 = getTriOutW(Tn1, false);
  const TriOutW& tw2 = getTriOutW(Tn2, false);
  const TransW& trw = getTransW(TrN, TIK, false);
  using tc5a::map3;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int rem = (int)gd.nc & 63, full_j_cand = (int)gd.nc / BJ;
  int pack = 1;
  if (rem >= 1 && rem <= 16 && (int)gd.pc >= full_j_cand * BJ + 16 && (int)gd.pr >= ((int)gd.nr + 7) / 8 * 8) pack = 4;
  else if (rem >= 17 && rem <= 32 && (int)gd.pc >= full_j_cand * BJ + 32 && (int)gd.pr >= ((int)gd.nr + 3) / 4 * 4) pack = 2;
  const int full_j = (pack > 1) ? full_j_cand : tiles_j;
  const int full_tiles = (int)((gd.nr + BI - 1) / BI) * full_j;
  const int edge_tiles = (pack > 1) ? (int)((gd.nr + 2 * pack - 1) / (2 * pack)) : 0;
  DualTrans16Params p{};
  p.tm_x1 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_x2 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_z = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (pack > 1) {
    const uint32_t col = (uint32_t)(64 / pack);
    p.tm_x1_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_x2_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_z_p = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, col, (uint32_t)pack},
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_o_p = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.tm_w1 = map3p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw1.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.tm_w2 = map3p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw2.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.tm_tw1 = map3p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, trw.w1, {(uint64_t)CZ, (uint64_t)2 * TIK, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TIK * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.tm_tw2 = map3p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, trw.w2, {(uint64_t)TIK, (uint64_t)CZ, 1}, {(uint64_t)TIK * 2, (uint64_t)CZ * TIK * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.gi1 = TRI90_F(Tn1 + "leftNormInputScale"); p.bi1 = TRI90_F(Tn1 + "leftNormInputOffset");
  p.go1 = TRI90_F(Tn1 + "centerNormScale"); p.bo1 = TRI90_F(Tn1 + "centerNormOffset");
  p.gi2 = TRI90_F(Tn2 + "leftNormInputScale"); p.bi2 = TRI90_F(Tn2 + "leftNormInputOffset");
  p.go2 = TRI90_F(Tn2 + "centerNormScale"); p.bo2 = TRI90_F(Tn2 + "centerNormOffset");
  p.gtr = TRI90_F(TrN + "inputLayerNormScale"); p.btr = TRI90_F(TrN + "inputLayerNormOffset");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.full_j = full_j; p.full_tiles = full_tiles; p.num_tiles = full_tiles + edge_tiles; p.pack = pack;
  p.eps = 1e-5f;
  const unsigned gridSz = (unsigned)std::min(p.num_tiles, smCount());
  if (pack > 1) {
    static bool attrP = false;
    if (!attrP) { smemAttrNamed((triOutDualTrans90F16K<true>), DT16_SMEM, "tri90::triOutDualTrans90F16K<pack>"); attrP = true; }
    triOutDualTrans90F16K<true><<<gridSz, NTHR, DT16_SMEM, STREAM>>>(p);
  } else {
    static bool attr = false;
    if (!attr) { smemAttrNamed((triOutDualTrans90F16K<false>), DT16_SMEM, "tri90::triOutDualTrans90F16K"); attr = true; }
    triOutDualTrans90F16K<false><<<gridSz, NTHR, DT16_SMEM, STREAM>>>(p);
  }
  return true;
}
#else
;
#endif
#else
inline bool triOutDualTrans16(const __nv_bfloat16*, const __nv_bfloat16*, float*, float*,
                              int, int, const std::string&, const std::string&, const std::string&) { return false; }
#endif

#if !defined(LF_AF3_MAIN_TU)
inline void triOutGated8(const uint8_t* prod8, float* pair, int L, int Lp, const std::string& Tn, float pScale, int ld = 0, float cnScale = 16.f) {
  const bool customLd = ld > Lp;
  const Grid gd = customLd ? Grid{(uint64_t)L, (uint64_t)L, (uint64_t)Lp, (uint64_t)Lp} : grid(L, Lp);
  const uint64_t pld = customLd ? (uint64_t)ld : gd.pc;
  const TriOutW& tw = getTriOutW(Tn, true);
  using tc5a::map3;
  GParams p{};
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {pld, gd.pr, (uint64_t)CZ}, {pld, pld * gd.pr}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gi = TRI90_F(Tn + "leftNormInputScale"); p.bi = TRI90_F(Tn + "leftNormInputOffset");
  p.go = TRI90_F(Tn + "centerNormScale"); p.bo = TRI90_F(Tn + "centerNormOffset");
  p.pair = pair; p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  p.num_tiles = (int)((gd.nr + BI - 1) / BI) * p.tiles_j; p.eps = 1e-5f; p.epsX = 1e-5f * pScale * pScale;
  p.invG = 1.f / (16.f * tw.sg); p.invP = 1.f / (cnScale * tw.sp); p.cnScale = cnScale;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  constexpr size_t bytes = G_SMEM;
  static bool attrP8 = false;
  if (!attrP8) { smemAttrNamed((triOutG90K<3, GParams, 4, true>), bytes, "triOutG90K<3,4,p8>"); attrP8 = true; }
  triOutG90K<3, GParams, 4, true><<<grid, NTHR, bytes, STREAM>>>(p);
}

// ---------------------------------------------------------------- fused incoming triOutG90K<1> + pairTransition (transIn90SRK<1024>)
// Eliminates the intermediate bf16 pair write + read between ESMFold2's incoming triangle output and pair transition:
//   Phase 1: updates sZ in SMEM with pair += sigm(LN(pair) Wg) * (LN(prod) Wo)
//   Phase 2: LayerNorms sZ -> e4m3 sX (lower 32 KB), runs W1a/W1b/W2 (using sW[0..80KB] + upper sX[32..48KB] for 2xW1 + 2xW2 slots),
//            adds residual into sZ and TMA-stores once. Bit-identical to triOutG90K<1> + transIn90SRK<1024>.
constexpr int F_W_BYTES = 81920;
constexpr int F_SMEM = 2 * 64 * CZ * 2 + BMT * CZ * 2 + F_W_BYTES + 6 * CZ * 4 + 256;
static_assert(F_SMEM <= 232448, "triOutTrans90K shared memory");

struct FParams {
  CUtensorMap tm_x, tm_z, tm_w, tm_w8, tm_w1, tm_w2, tm_o;
  const float *gi, *bi, *go, *bo, *gt, *bt;
#if LF_TRI16_BF16
  const uint2* gtb;
#endif
  int nr, nc, tiles_j, num_tiles;
  float eps, epsX, invG, invP, inv1, inv2, cnScale, swScale;
  int half0;                              // tileAt's (triin90.cuh)
  float* amax = nullptr;
};
struct FTailParams : FParams {
  CUtensorMap tm_tx, tm_tz, tm_to;
  int body_tiles;
};
struct FEdgeParams : FParams {
  CUtensorMap tm_xe, tm_ze, tm_oe;
  int body_tiles, eh;
};

template <class TP = __nv_bfloat16>
__global__ void __launch_bounds__(128) packTailK(const TP* __restrict__ prod, TP* __restrict__ tProd,
                                                 const __nv_bfloat16* __restrict__ pair, __nv_bfloat16* __restrict__ tPair,
                                                 int L, int Lp, int body_i, int body_j, int rem, size_t halfN, size_t nTail, int tail_nc, int ld = 0)
#if LF_OWN(0)
{
  if (blockIdx.z >= CZ / 4) {
    const int ti = (int)blockIdx.y, lane = (int)threadIdx.x & 31;
    const int tj = (int)blockIdx.x * 128 + ((int)blockIdx.z - CZ / 4) * 4 + ((int)threadIdx.x >> 5);
    if (tj >= tail_nc) return;
    const int pid = ti * tail_nc + tj;
    const size_t k = (size_t)ti * halfN + (size_t)tj;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if ((size_t)tj < halfN && k < nTail) {
      const size_t rightN = (size_t)body_i * (size_t)rem;
      int i, j;
      if (k < rightN) { i = (int)(k / (size_t)rem); j = body_j + (int)(k - (size_t)i * (size_t)rem); }
      else { i = L - 1; j = (int)(k - rightN); }
      v = reinterpret_cast<const uint4*>(pair + ((size_t)i * L + j) * CZ)[lane];
    }
    reinterpret_cast<uint4*>(tPair + (size_t)pid * CZ)[lane] = v;
    return;
  }
  const int tj = (int)blockIdx.x * 128 + (int)threadIdx.x, ti = (int)blockIdx.y, c0 = (int)blockIdx.z * 4;
  if (tj >= tail_nc) return;
  const size_t k = (size_t)ti * halfN + (size_t)tj;
  const bool valid = (size_t)tj < halfN && k < nTail;
  int i = 0, j = 0;
  if (valid) {
    const size_t rightN = (size_t)body_i * (size_t)rem;
    if (k < rightN) { i = (int)(k / (size_t)rem); j = body_j + (int)(k - (size_t)i * (size_t)rem); }
    else { i = L - 1; j = (int)(k - rightN); }
  }
  const int pld = ld > 0 ? ld : Lp;
  const size_t plane = (size_t)Lp * (size_t)pld;
  const size_t srcOff = ((size_t)c0 * Lp + i) * pld + j;
  const size_t dstOff = ((size_t)c0 * 2 + ti) * tail_nc + tj;
#pragma unroll
  for (int dc = 0; dc < 4; ++dc) {
    if constexpr (sizeof(TP) == 1) {
      tProd[dstOff + (size_t)dc * 2 * tail_nc] = valid ? prod[srcOff + (size_t)dc * plane] : (TP)0;
    } else {
      const uint16_t val = valid ? *reinterpret_cast<const uint16_t*>(prod + srcOff + (size_t)dc * plane) : 0u;
      *reinterpret_cast<uint16_t*>(tProd + dstOff + (size_t)dc * 2 * tail_nc) = val;
    }
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256) unpackPairTailK(__nv_bfloat16* __restrict__ pair, const __nv_bfloat16* __restrict__ tPair,
                                                       int L, int body_i, int body_j, int rem, size_t halfN, size_t nTail, int tail_nc)
#if LF_OWN(0)
{
  const size_t k = (size_t)blockIdx.x * 8 + ((size_t)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  if (k >= nTail) return;
  const int ti = (k >= halfN) ? 1 : 0;
  const int tj = (int)(ti ? (k - halfN) : k);
  const size_t rightN = (size_t)body_i * (size_t)rem;
  int i, j;
  if (k < rightN) { i = (int)(k / (size_t)rem); j = body_j + (int)(k - (size_t)i * (size_t)rem); }
  else { i = L - 1; j = (int)(k - rightN); }
  reinterpret_cast<uint4*>(pair + ((size_t)i * L + j) * CZ)[lane] =
      reinterpret_cast<const uint4*>(tPair + ((size_t)ti * tail_nc + tj) * CZ)[lane];
}
#else
;
#endif

// MODE: 0 = plain 2x64 tiles, 1 = packed tail (FTailParams), 2 = direct 8x16 right-edge tiles (FEdgeParams, no pack/unpack)
// E8P: false = FP16 W_p (64-col on EDGE borrowing sX+48K via xRead, 32-col otherwise); true = FP8 W_p (64-col 2x32KB in sW for all MODE)
// The full tiles' 8-bit form fetches its next product early (DANIAL): 1, where the last wave is split in halves; 2, at every length
// (H100, 8-bit trunk, 400 to 1,216 tokens: -0.3% on average, -0.6 to +0.2%, the same bytes).
#ifndef LF_EF2_EARLYX
#define LF_EF2_EARLYX 2
#endif
#ifndef LF_EF2_RES_PRE
#define LF_EF2_RES_PRE 0  // with LF_EF2_LN_KEPT: triOutTrans90K adds the residual first. OFF, it costs accuracy where there is no alignment: 8gad's
                         // interface .77 -> .57, 8kck .861 -> .824 (16 and 8 seeds); single chains with alignments do not show it
#endif
#ifndef LF_EF2_LN_KEPT
#define LF_EF2_LN_KEPT 1  // with LF_EF2_LN_PACKED: triOutTrans90K's third LayerNorm on the registers the gated update leaves
#endif
#ifndef LF_EF2_OT_MCAST
#ifdef LF_EF2_BUILD
#define LF_EF2_OT_MCAST 1  // triOutTrans90K's weights by 2-CTA cluster multicast (#2527, Ben Viggiano). The same bytes; 0: off
#else
#define LF_EF2_OT_MCAST 0
#endif
#endif
#if LF_EF2_OT_MCAST != 0 && LF_EF2_OT_MCAST != 1
#error "LF_EF2_OT_MCAST must be 0 or 1"
#endif
#if LF_TRI90 && LF_EF2_OT_MCAST
T90_DEVI uint32_t ot_cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
T90_DEVI void ot_cluster_sync() { asm volatile("barrier.cluster.arrive.aligned;\n barrier.cluster.wait.aligned;\n" ::: "memory"); }
T90_DEVI uint32_t ot_mapa_u32(uint32_t addr, uint32_t rank) { uint32_t dst; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(dst) : "r"(addr), "r"(rank)); return dst; }
T90_DEVI void ot_mbar_arrive_cluster(uint64_t* b, uint32_t rank) {
  uint32_t ra = ot_mapa_u32(smem_u32(b), rank);
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(ra) : "memory");
}
T90_DEVI void ot_mbar_expect_cluster(uint64_t* b, uint32_t rank, uint32_t bytes) {
  uint32_t ra = ot_mapa_u32(smem_u32(b), rank);
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" :: "r"(ra), "r"(bytes) : "memory");
}
T90_DEVI void ot_tma_load_3d_mcast(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "h"(mask) : "memory");
}
#endif
template <int MODE, typename P, bool E8P = false, bool P8 = false, bool EARLY_X = false, int FAST_LN = 0, bool MCAST = false>
__global__ void __launch_bounds__(NTHR, 1) triOutTrans90K(const __grid_constant__ P p)
#if LF_OWN(2)
{
#if LF_TRI90
  constexpr bool TAIL = MODE == 1, EDGE = MODE == 2, WIDE64 = E8P || EDGE, BORROW_X = !E8P && EDGE;
  static_assert(!P8 || E8P);
  // the transition's LayerNorm on the updated rows still in registers: no second read, no regrouping of rows (W1's K in the registers' order)
  constexpr bool LN_KEPT = LF_EF2_LN_KEPT && FAST_LN == 2 && P8 && !TAIL;
  constexpr bool RES_PRE = LN_KEPT && LF_EF2_RES_PRE;      // the residual opens the down projection's sums: sZ is free from the gate on
#if LF_EF2_OT_MCAST
  constexpr bool OT_MCAST = MCAST;      // (launched as clusters of two and never otherwise)
  constexpr int OT_C = OT_MCAST ? 2 : 1;
  static_assert(!MCAST || (!TAIL && E8P && P8 && (EARLY_X || EDGE) && FAST_LN != 0), "the cluster forms are the FP8 kernel's, full tiles or edge");
#else
  static_assert(!MCAST);
#endif
  static_assert(!EARLY_X || (!TAIL && P8), "EARLY_X requires a non-tail FP8 layout");
  constexpr int FX_WG = P8 ? 16384 : 32768, FX_BOX = P8 ? 4096 : 8192;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 64 KB: prod in Phase 1; e4m3 LN(z) [0..32KB] + W2 slot 1 [32..48KB] in Phase 2
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                     // 64 KB: raw bf16 pair tile, updated in-place across Phase 1 & Phase 2
  uint8_t* sW = sZ + BMT * CZ * 2;                        // 80 KB: Phase 1 weights; 2 x 32 KB W1 + 16 KB W2 slot 0 in Phase 2
  float* sGi = reinterpret_cast<float*>(sW + F_W_BYTES);
  float *sBi = sGi + CZ, *sGo = sBi + CZ, *sBo = sGo + CZ, *sGt = sBo + CZ, *sBt = sGt + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBt + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *p1Full = bars + 4, *p1Empty = bars + 7;
  uint64_t *w1Full = bars + 10, *w1Empty = bars + 12, *w2Full = bars + 14, *w2Empty = bars + 16;
  uint64_t *m1Done = bars + 18, *m2Done = bars + 19, *xRead = bars + 20;
#if LF_EF2_OT_MCAST
  uint64_t *w1Done = bars + 21, *m1Clust = bars + 22;
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_EF2_OT_MCAST
  const uint32_t clRank = OT_MCAST ? ot_cluster_rank() : 0u;
  const int clId = (int)blockIdx.x / OT_C, nClust = (int)gridDim.x / OT_C;
  const int totalClSteps = (p.num_tiles + OT_C - 1) / OT_C;
  const int nClIter = OT_MCAST ? ((totalClSteps - clId + nClust - 1) / nClust) : nIter;
  const bool hasTrail = OT_MCAST && (nIter < nClIter);
#endif
#if LF_EF2_LN_EXACT
  if constexpr (FAST_LN != 0) {
    if (tid < CZ / 2) {
      reinterpret_cast<float4*>(sGi)[tid] = ln_gb<FAST_LN>(p.gi[2 * tid], p.gi[2 * tid + 1], 16.f * p.bi[2 * tid], 16.f * p.bi[2 * tid + 1]);
      if constexpr (P8) {
        if constexpr (LN_KEPT) reinterpret_cast<float4*>(sGt)[tid] = ln_gb<FAST_LN>(p.gt[2 * tid], p.gt[2 * tid + 1], 16.f * p.bt[2 * tid], 16.f * p.bt[2 * tid + 1]);
        reinterpret_cast<float4*>(sGo)[tid] = ln_gb<FAST_LN>(p.go[2 * tid], p.go[2 * tid + 1], p.cnScale * p.bo[2 * tid], p.cnScale * p.bo[2 * tid + 1], true);
      }
    }
    for (int i = tid; i < CZ; i += NTHR) {
      if constexpr (!P8) { sGo[i] = p.go[i]; sBo[i] = p.bo[i]; }
      if constexpr (!LN_KEPT) { sGt[i] = p.gt[i]; sBt[i] = 16.f * p.bt[i]; }
    }
  } else {
    for (int i = tid; i < CZ; i += NTHR) {
      sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i]; sGt[i] = p.gt[i]; sBt[i] = p.bt[i];
    }
  }
#else
  for (int i = tid; i < CZ; i += NTHR) {
    sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i]; sGt[i] = p.gt[i]; sBt[i] = p.bt[i];
  }
#endif
  if (tid == 0) {
    if constexpr (EARLY_X) mbar_init(xRead, 1);
    else if constexpr (BORROW_X) mbar_init(xRead, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    mbar_init(zFull, 1); mbar_init(zEmpty, NCWG);
#if LF_EF2_OT_MCAST
    for (int s = 0; s < (WIDE64 ? 2 : 3); ++s) { mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG * OT_C); }
    for (int s = 0; s < 2; ++s) { mbar_init(w1Full + s, 1); mbar_init(w1Empty + s, 4 * NCWG * OT_C); }
    for (int s = 0; s < 2; ++s) { mbar_init(w2Full + s, 1); mbar_init(w2Empty + s, 4 * NCWG * OT_C); }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, NCWG * OT_C);
    if constexpr (OT_MCAST) { mbar_init(w1Done, 4 * NCWG); mbar_init(m1Clust, 4 * NCWG * OT_C); }
#else
    for (int s = 0; s < (WIDE64 ? 2 : 3); ++s) { mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG); }
    for (int s = 0; s < 2; ++s) { mbar_init(w1Full + s, 1); mbar_init(w1Empty + s, 4 * NCWG); }
    for (int s = 0; s < 2; ++s) { mbar_init(w2Full + s, 1); mbar_init(w2Empty + s, 4 * NCWG); }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, NCWG);
#endif
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_w8);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
    if constexpr (TAIL) { prefetch_map(&p.tm_tx); prefetch_map(&p.tm_tz); prefetch_map(&p.tm_to); }
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_oe); }
  }
  __syncthreads();
#if LF_EF2_OT_MCAST
  if constexpr (OT_MCAST) ot_cluster_sync();
  auto arriveW = [&](uint64_t* b) {
    if constexpr (OT_MCAST) ot_mbar_arrive_cluster(b, 0u);
    else mbar_arrive(b);
  };
  auto expectW = [&](uint64_t* b, uint32_t bytes) {
    mbar_expect(b, bytes);
    if constexpr (OT_MCAST) ot_mbar_expect_cluster(b, 1u, bytes);
  };
  auto ldW = [&](void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    if constexpr (OT_MCAST) ot_tma_load_3d_mcast(dst, m, bar, c0, c1, c2, 0x3u);
    else tma_load_3d(dst, m, bar, c0, c1, c2);
  };
#endif
  if (wg == 0) {
    setmaxnreg_dec<24>();
    auto splitTile = [&](int tile) {
      return P8 && !TAIL && p.half0 && tile >= p.half0;
    };
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const bool split = splitTile(tile);
        if constexpr (EARLY_X) {
          // H100A fe9927c: Phase 2 uses only sX[0..48 KiB), so once Phase 1 finishes (m1Done),
          // stage WG1's next 16 KiB of prod8 in sX[48..64 KiB) during the transition!
          if (it > 0) mbar_wait(m1Done, (it - 1) & 1);
          TileAt at;
          if constexpr (EDGE) at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          else at = tileAt(tile, p.half0, p.tiles_j);
          const bool isEdge = at.edge;
          const int i0 = at.i0, j0 = at.j0;
#pragma unroll
          for (int pass = 0; pass < 2; ++pass) {
            if (pass && it > 0) mbar_wait(xEmpty, (it - 1) & 1);
            const int c = 1 - pass;
            // A split task is last on this CTA. WG1 only keeps barriers and never waits on xRead.
            if (c && split) continue;
            uint64_t* ready = c ? xRead : xFull;
            mbar_expect(ready, 16384);
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
              uint8_t* dst = sX + c * 49152 + cb * 4096;
              if constexpr (EDGE) {
                if (isEdge) { tma_load_3d(dst, &p.tm_xe, ready, j0, i0 + p.eh / 2 * c, 64 * cb); continue; }
              }
              tma_load_3d(dst, &p.tm_x, ready, j0, i0 + c, 64 * cb);
            }
          }
          continue;
        }
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, split ? FX_WG : 2 * FX_WG);
        if constexpr (TAIL) {
          if (tile >= p.body_tiles) {
            const int j0 = (tile - p.body_tiles) * BJ;
            for (int c = 0; c < NCWG; ++c)
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * FX_WG + cb * FX_BOX, &p.tm_tx, xFull, j0, c, 64 * cb);
            continue;
          }
        }
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
            for (int c = 0; c < NCWG; ++c) {
              if (c && split) continue;
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * FX_WG + cb * FX_BOX, &p.tm_xe, xFull, j0, i0 + p.eh / 2 * c, 64 * cb);
            }
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
        for (int c = 0; c < NCWG; ++c) {
          if (c && split) continue;
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * FX_WG + cb * FX_BOX, &p.tm_x, xFull, j0, i0 + c, 64 * cb);
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        // Z is both input and output. In a split wave a full load also
        // reads rows owned by another CTA. Each store map spans one WG.
        const bool split = splitTile(tile);
        mbar_expect(zFull, split ? 2 * CHUNK_BYTES : 4 * CHUNK_BYTES);
        if constexpr (TAIL) {
          if (tile >= p.body_tiles) {
            const int j0 = (tile - p.body_tiles) * BJ;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_tz, zFull, 64 * kc, j0, 0);
            continue;
          }
        }
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
            const CUtensorMap* zm = split ? &p.tm_oe : &p.tm_ze;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, zm, zFull, 64 * kc, j0, i0);
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
        const CUtensorMap* zm = split ? &p.tm_o : &p.tm_z;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, zm, zFull, 64 * kc, j0, i0);
      }
    } else if (warp == 1 && lane == 0
#if LF_EF2_OT_MCAST
               && (!OT_MCAST || clRank == 0u)
#endif
              ) {
      uint32_t w1c = 0, w2c = 0, p1c = 0;
#if LF_EF2_OT_MCAST
      const int wIter = OT_MCAST ? nClIter : nIter;
#else
      const int wIter = nIter;
#endif
      for (int it = 0; it < wIter; ++it) {
        if (it > 0) mbar_wait(m2Done, (it - 1) & 1);
        if constexpr (E8P) {
#pragma unroll 1
          for (int b = 0; b < 4; ++b) {
            const int s = b & 1; const uint32_t u = (uint32_t)(b >> 1);
            if (it || u) mbar_wait(p1Empty + s, (u - 1u) & 1u);
            uint8_t* dst = sW + s * 32768;
#if LF_EF2_OT_MCAST
            expectW(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) ldW(dst + kc * 8192, &p.tm_w8, p1Full + s, 128 * kc, 64 * b, 0);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) ldW(dst + 16384 + kc * 8192, &p.tm_w8, p1Full + s, 128 * kc, CZ + 64 * b, 0);
#else
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w8, p1Full + s, 128 * kc, 64 * b, 0);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + 16384 + kc * 8192, &p.tm_w8, p1Full + s, 128 * kc, CZ + 64 * b, 0);
#endif
          }
        } else if constexpr (BORROW_X) {
#pragma unroll 1
          for (int b = 0; b < 4; ++b) {
            const int s = b & 1; const uint32_t u = (uint32_t)(b >> 1);
            if (it || u) mbar_wait(p1Empty + s, (u - 1u) & 1u);
            if (b == 1) mbar_wait(xRead, it & 1);
            uint8_t* dst = sW + s * 32768;
            uint8_t* gate = s ? sX + 49152 : sW + 65536;
            mbar_expect(p1Full + s, 49152);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) tma_load_3d(gate + kc * 8192, &p.tm_w8, p1Full + s, 128 * kc, 64 * b, 0);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0);
          }
        } else {
          for (int b = 0; b < 8; ++b, ++p1c) {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 24576;
            mbar_expect(p1Full + s, 24576);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) tma_load_3d(dst + kc * 4096, &p.tm_w8, p1Full + s, 128 * kc, 32 * b, 0);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + 8192 + kc * 4096, &p.tm_w, p1Full + s, 64 * kc, CZ + 32 * b, 0);
          }
        }
#if LF_EF2_OT_MCAST
        mbar_wait(OT_MCAST ? m1Clust : m1Done, it & 1);
#else
        mbar_wait(m1Done, it & 1);
#endif
        for (int j = 0; j < TI / BH; ++j) {
          {
            const int s = w1c & 1; const uint32_t u = w1c >> 1;
            if (u > 0) mbar_wait(w1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
#if LF_EF2_OT_MCAST
            expectW(w1Full + s, 32768);
            ldW(dst,         &p.tm_w1, w1Full + s, 0,   128 * j, 0);
            ldW(dst + 16384, &p.tm_w1, w1Full + s, 128, 128 * j, 0);
#else
            mbar_expect(w1Full + s, 32768);
            tma_load_3d(dst,         &p.tm_w1, w1Full + s, 0,   128 * j, 0);
            tma_load_3d(dst + 16384, &p.tm_w1, w1Full + s, 128, 128 * j, 0);
#endif
            ++w1c;
          }
#if LF_EF2_OT_MCAST
          if constexpr (!OT_MCAST)
#endif
          {
            const int s = w2c & 1; const uint32_t u = w2c >> 1;
            if (u > 0) mbar_wait(w2Empty + s, (u - 1) & 1);
            // Slot 0 in sX+32K (even j=0..14), slot 1 in sW+64K (odd j=1..15) -> sX is 100% free mid-j=15!
            uint8_t* dst = s ? (sW + 65536) : (sX + 32768);
            mbar_expect(w2Full + s, 16384);
            tma_load_3d(dst, &p.tm_w2, w2Full + s, 64 * j, 0, 0);
            ++w2c;
          }
        }
      }
    }
#if LF_EF2_OT_MCAST
    else if (OT_MCAST && warp == 3 && lane == 0 && clRank == 0u) {
      uint32_t w2c = 0;
      for (int it = 0; it < nClIter; ++it) {
        for (int j = 0; j < TI / BH; ++j) {
          const int s = w2c & 1; const uint32_t u = w2c >> 1;
          if (u > 0) mbar_wait(w2Empty + s, (u - 1) & 1);
          uint8_t* dst = s ? (sW + 65536) : (sX + 32768);
          expectW(w2Full + s, 16384);
          ldW(dst, &p.tm_w2, w2Full + s, 64 * j, 0, 0);
          ++w2c;
        }
      }
    }
#endif
    __syncwarp();
#if LF_EF2_OT_MCAST
    if constexpr (OT_MCAST) ot_cluster_sync();
#endif
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * (EARLY_X ? 49152 : FX_WG)), sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const float hinvG = 0.5f * p.invG, hinvP = 0.5f * p.invP, hinv1 = 0.5f * p.inv1, hsi1 = 0.5f * p.swScale * p.inv1 * p.inv1;
  uint32_t p1c = 0, w1c = 0, w2c = 0;
  const bool idle = cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  uint32_t amax = 0u;
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    bool isTail = false, isEdge = false;
    int i0, j0;
    if constexpr (TAIL) {
      isTail = tile >= p.body_tiles;
      i0 = isTail ? 0 : (tile / p.tiles_j) * BI;
      j0 = isTail ? (tile - p.body_tiles) * BJ : (tile % p.tiles_j) * BJ;
    } else if constexpr (EDGE) {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
      isEdge = at.edge; i0 = at.i0; j0 = at.j0;
    } else {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j);
      i0 = at.i0; j0 = at.j0;
    }
    uint32_t zk[LN_KEPT ? KS : 1][4];
    {
      // Consume sX (each half as soon as it arrives when EARLY_X) FIRST while prev TMA store & next sZ load run in parallel
      mbar_wait((EARLY_X && cw) ? xRead : xFull, t & 1);
      uint32_t fx[E8P ? 1 : KS][4];
      uint32_t ex[E8P ? KS / 2 : 1][4];
      if constexpr (P8) {
#pragma unroll
        for (int k = 0; k < KS / 2; ++k) {
          const int ch = 32 * k + 8 * m + r8;
          const uint32_t col = (uint32_t)(wiw * 16);
          const uint32_t offset = isEdge ? ((uint32_t)(ch & 63) * 64u + col) : swz64((uint32_t)(ch & 63), col);
          ldsm_x4_t(ex[k], xb + (uint32_t)(ch >> 6) * 4096u + offset);
        }
        if constexpr (FAST_LN != 0) { ln_regs8_p8_fast<FAST_LN>(ex, sGo, sBo, lane, p.epsX, p.cnScale); }
        else { ln_regs8_p8(ex, sGo, sBo, lane, p.epsX, p.cnScale); }
      } else if constexpr (E8P) {
        uint32_t fxTmp[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t col = (uint32_t)((2 * wiw + (m & 1)) * 16);
          const uint32_t offset = isEdge ? (uint32_t)(ch & 63) * 128u + col : swz128((uint32_t)(ch & 63), col);
          ldsm_x4_t(fxTmp[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
        }
        if (p.amax) accumBf16AbsMax(fxTmp, amax);
        ln_regs8(ex, fxTmp, sGo, sBo, lane, p.eps, p.cnScale);
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t col = (uint32_t)((2 * wiw + (m & 1)) * 16);
          const uint32_t offset = isEdge ? (uint32_t)(ch & 63) * 128u + col : swz128((uint32_t)(ch & 63), col);
          ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
        }
        if constexpr (BORROW_X) {
          fence_proxy_async();
          __syncwarp();
          if (lane == 0) mbar_arrive(xRead);
        }
        ln_regs(fx, sGo, sBo, lane, p.eps);
      }
      if (t > 0 && elect) {
        tma_wait_read0();
#if LF_EF2_OT_MCAST
        arriveW(m2Done);
#else
        mbar_arrive(m2Done);
#endif
      }
      mbar_wait(zFull, t & 1);
      uint32_t ez[KS / 2][4];
      {
        uint32_t fz[KS][4];
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldsm_x4(fz[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
        if constexpr (FAST_LN != 0) { ln_regs8_fast<FAST_LN>(ez, fz, sGi, sBi, lane, p.eps); }
        else { ln_regs8(ez, fz, sGi, sBi, lane, p.eps); }
      }
      if constexpr (WIDE64) {
        auto gateStep = [&](const int b) {
          const int sw = b & 1;
          float ag[32], ap[32];
          if constexpr (!E8P) {
#pragma unroll
            for (int e = 0; e < 32; ++e) ap[e] = 0.f;
            fence_regs(ap);
          }
          mbar_wait(p1Full + sw, (b >> 1) & 1);
          wgmma_fence();
          if constexpr (E8P) {
            chain8(ag, ez, smem_desc(sW_u + sw * 32768));
          } else {
            chain8(ag, ez, smem_desc(sw ? sX_u + 49152 : sW_u + 65536));
          }
          wgmma_commit();
          wgmma_fence();
          if constexpr (E8P) {
            chain8(ap, ex, smem_desc(sW_u + sw * 32768 + 16384));
          } else {
            chain64<0, 16>(ap, fx, smem_desc(sW_u + sw * 32768));
          }
          wgmma_commit();
          uint32_t r[4][4];
          const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
          const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
          for (int h = 0; h < 4; ++h)
            ldsm_x4(r[h], base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
          wgmma_wait1();
          fence_regs(ag);
          const float halfScale = E8P ? hinvP : 0.5f;
#pragma unroll
          for (int e = 0; e < 32; ++e) ag[e] = fmaf(halfScale, tanhf_(ag[e] * hinvG), halfScale);
          wgmma_wait0();
          fence_regs(ap);
          __syncwarp();
#if LF_EF2_OT_MCAST
          if (lane == 0) arriveW(p1Empty + sw);
#else
          if (lane == 0) mbar_arrive(p1Empty + sw);
#endif
#pragma unroll
          for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int u = 8 * h + 2 * j;
              r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * ag[u], bfhi(r[h][j]) + ap[u + 1] * ag[u + 1]);
            }
            stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
            if constexpr (LN_KEPT) for (int j = 0; j < 4; ++j) zk[4 * b + h][j] = r[h][j];
          }
        };
        if constexpr (LN_KEPT) { gateStep(0); gateStep(1); gateStep(2); gateStep(3); }
        else {
#pragma unroll 1
          for (int b = 0; b < 4; ++b) gateStep(b);
        }
      } else {
#pragma unroll 1
        for (int b = 0; b < 8; ++b, ++p1c) {
          const int sw = p1c % 3;
          float ag[16], ap[16];
          mbar_wait(p1Full + sw, (p1c / 3) & 1);
          wgmma_fence();
          chain32e(ag, ez, smem_desc(sW_u + sw * 24576));
          wgmma_commit();
          wgmma_fence();
          chain32(ap, fx, smem_desc(sW_u + sw * 24576 + 8192));
          wgmma_commit();
          uint32_t rA[4], rB[4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
            uint32_t r4[4];
            ldsm_x4(r4, sZ_u + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
            rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
          }
          wgmma_wait1();
          fence_regs(ag);
#pragma unroll
          for (int e = 0; e < 16; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * hinvG), 0.5f);
          wgmma_wait0();
          fence_regs(ap);
          __syncwarp();
          if (lane == 0) mbar_arrive(p1Empty + sw);
          const uint32_t chunkOff = (uint32_t)(b >> 1) * CHUNK_BYTES;
          storeGated32(sZ_u + chunkOff + 128u * (uint32_t)rho0, b, lane, rA, rB, ap, ag);
        }
      }
      if constexpr (E8P) {
#pragma unroll
        for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ex[ks]);
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
      }
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]);
    }
    // (X's slot is loaded again by TMA once m1Done is met: this group's plain reads of it first. The borrowed slot has its own above)
    if constexpr (EARLY_X || (!P8 && !BORROW_X)) if (cw == 1) fence_proxy_async();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(m1Done);
#if LF_EF2_OT_MCAST
      if constexpr (OT_MCAST) arriveW(m1Clust);
#endif
    }
    // (the cluster form needs no barrier here: P1's two slots carry four steps, so a group past the last one has seen the other copy X to registers)
    if constexpr (LN_KEPT) {
      uint32_t et[KS / 2][4];
      ln_regs8_fast<2>(et, zk, sGt, sBt, lane, p.eps);
      if constexpr (!MCAST) named_bar_sync(3, 256);
#pragma unroll
      for (int c = 0; c < KS / 2; ++c)
        stsm_x4(sX_u + (uint32_t)(c >> 2) * 16384u + swz128((uint32_t)(rho0 + r8 + 8 * (m & 1)), (uint32_t)(32 * (c & 3) + 16 * (m >> 1))), et[c][0], et[c][1], et[c][2], et[c][3]);
    } else {
      if constexpr (!MCAST) named_bar_sync(3, 256);
      // On WIDE64 (E8P || EDGE) each half-warp owns two rows (c and c+128 in the same lane),
      // turning the XOR-16 step local and removing 96 shuffles per warp (H100A 8d1d721).
      constexpr int LANES = WIDE64 ? 16 : 32, ROWS = LANES / 8, CHANNELS = CZ / LANES;
      float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
      for (int e = 0; e < CHANNELS; ++e) {
        const int c = 8 * (lane % LANES) + (e % 8) + (e / 8) * (8 * LANES);
        gm[e] = sGt[c]; bt[e] = sBt[c];
      }
#if LF_EF2_OT_MCAST
      uint32_t zBase[4], xBase[4];
      if constexpr (OT_MCAST) {
        const uint32_t lmod = (uint32_t)(lane & 15), lhi = (uint32_t)(lane >> 4);
        const uint32_t zColOff = (lmod >> 3) * 16384u, zByteCol = (lmod & 7u) * 16u;
        const uint32_t xByteCol = (lmod >> 1) * 16u, xHalf = (lmod & 1u) * 8u;
#pragma unroll
        for (int p4 = 0; p4 < 2; ++p4) {
#pragma unroll
          for (int kr = 0; kr < 2; ++kr) {
            const uint32_t tr = (uint32_t)(rho0 + p4 * 4 + kr * 2) + lhi;
            zBase[p4 * 2 + kr] = sZ_u + zColOff + swz128(tr, zByteCol);
            xBase[p4 * 2 + kr] = sX_u + swz128(tr, xByteCol) + xHalf;
          }
        }
      }
#endif
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
        float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#if LF_EF2_OT_MCAST
          uint32_t za;
          if constexpr (OT_MCAST) {
            za = zBase[((u4 >> 2) & 1) * 2 + (k & 1)] + (uint32_t)((u4 >> 3) * 1024) + (uint32_t)((k >> 1) * 32768);
          } else {
            const int trow = rho0 + u4 + (k % ROWS) * (32 / LANES) + lane / LANES;
            const int col = (lane % LANES) + (k / ROWS) * LANES;
            za = sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16));
          }
          const uint4 x = lds128(za);
#else
          const int trow = rho0 + u4 + (k % ROWS) * (32 / LANES) + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
#endif
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
          if constexpr (FAST_LN != 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) ss[k] = fmaf(v[k][e], v[k][e], ss[k]);
          }
        }
        if constexpr (WIDE64) { s[0] += s[2]; s[1] += s[3]; }
#pragma unroll
        for (int o = LANES / 2; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < ROWS; ++k) s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
        }
        float mean[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k % ROWS] * (1.f / CZ);
          if constexpr (FAST_LN == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
          }
        }
        if constexpr (WIDE64) { ss[0] += ss[2]; ss[1] += ss[3]; }
#pragma unroll
        for (int o = LANES / 2; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < ROWS; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if constexpr (FAST_LN != 0) { r[k] = 16.f * rsqrtf_(fmaxf(0.f, ss[k % ROWS] * (1.f / CZ) - mean[k] * mean[k]) + p.eps); }
          else { r[k] = rsqrtf_(ss[k % ROWS] * (1.f / CZ) + p.eps); }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * (32 / LANES) + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const int off = (k / ROWS) * 8;
          uint32_t lo8, hi8;
          if constexpr (FAST_LN != 0) {
#if LF_EF2_LN_EXACT
#define LN_T(x) (FAST_LN == 2 ? fmaf(x, r[k], -mean[k] * r[k]) : ((x) - mean[k]) * r[k])
            lo8 = cvt_e4m3x2_f32(fmaf(LN_T(v[k][0]), gm[off + 0], bt[off + 0]), fmaf(LN_T(v[k][1]), gm[off + 1], bt[off + 1])) |
                 (cvt_e4m3x2_f32(fmaf(LN_T(v[k][2]), gm[off + 2], bt[off + 2]), fmaf(LN_T(v[k][3]), gm[off + 3], bt[off + 3])) << 16);
            hi8 = cvt_e4m3x2_f32(fmaf(LN_T(v[k][4]), gm[off + 4], bt[off + 4]), fmaf(LN_T(v[k][5]), gm[off + 5], bt[off + 5])) |
                 (cvt_e4m3x2_f32(fmaf(LN_T(v[k][6]), gm[off + 6], bt[off + 6]), fmaf(LN_T(v[k][7]), gm[off + 7], bt[off + 7])) << 16);
#else
            lo8 = cvt_e4m3x2_f32(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], 16.f * bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], 16.f * bt[off + 1])) |
                 (cvt_e4m3x2_f32(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], 16.f * bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], 16.f * bt[off + 3])) << 16);
            hi8 = cvt_e4m3x2_f32(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], 16.f * bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], 16.f * bt[off + 5])) |
                 (cvt_e4m3x2_f32(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], 16.f * bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], 16.f * bt[off + 7])) << 16);
#endif
          } else {
            const uint32_t h0 = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
            const uint32_t h1 = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
            const uint32_t h2 = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
            const uint32_t h3 = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
            lo8 = h2_x16_to_e4m3x2(h0) | (h2_x16_to_e4m3x2(h1) << 16);
            hi8 = h2_x16_to_e4m3x2(h2) | (h2_x16_to_e4m3x2(h3) << 16);
          }
#if LF_EF2_OT_MCAST
          uint32_t xa;
          if constexpr (OT_MCAST) {
            xa = xBase[((u4 >> 2) & 1) * 2 + (k & 1)] + (uint32_t)((u4 >> 3) * 1024) + (uint32_t)((k >> 1) * 16384);
          } else {
            xa = sX_u + (uint32_t)(col >> 4) * 16384u + swz128((uint32_t)trow, (uint32_t)(((col & 15) >> 1) * 16)) + (uint32_t)((col & 1) * 8);
          }
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(xa), "r"(lo8), "r"(hi8) : "memory");
#else
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (uint32_t)(col >> 4) * 16384u + swz128((uint32_t)trow, (uint32_t)(((col & 15) >> 1) * 16)) + (uint32_t)((col & 1) * 8)), "r"(lo8), "r"(hi8) : "memory");
#endif
        }
      }
    }
    {
      float out[128];
      if constexpr (RES_PRE) {
        const float up = 1.f / p.inv2;             // (a power of two)
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          uint32_t r[4]; ldsm_x4(r, sZ_u + (uint32_t)(h >> 2) * CHUNK_BYTES + swz128((uint32_t)(rho0 + r8 + 8 * (m & 1)), 2u * (uint32_t)(16 * (h & 3) + 8 * (m >> 1))));
#pragma unroll
          for (int j = 0; j < 4; ++j) { out[8 * h + 2 * j] = bflo(r[j]) * up; out[8 * h + 2 * j + 1] = bfhi(r[j]) * up; }
        }
        fence_regs(out);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if constexpr (RES_PRE) if (elect) mbar_arrive(zEmpty);     // (the group is past its last read of sZ: fence and barrier above)
      auto step = [&](int j, bool first) {
        const int s1 = w1c & 1, s2 = w2c & 1;
        const uint32_t w1 = sW_u + s1 * 32768;
        const uint32_t w2 = s2 ? (sW_u + 65536) : (sX_u + 32768);
        float ab[64];
        if (cw || !first) named_bar_sync(4 + cw, 256);
        mbar_wait(w1Full + s1, (w1c >> 1) & 1);
        wgmma_fence();
        chainSS128_8(ab, dxa, smem_desc(w1));
        wgmma_commit();
        if (!cw || j + 1 < TI / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(5 - cw) : "memory");
#if LF_EF2_OT_MCAST
        if constexpr (OT_MCAST) {
          if (!first) { wgmma_wait1(); __syncwarp(); if (lane == 0) arriveW(w2Empty + (s2 ^ 1)); }
        }
#endif
        wgmma_wait0();
        fence_regs(ab);
        __syncwarp();
        if (lane == 0) {
#if LF_EF2_OT_MCAST
          if constexpr (!OT_MCAST) { if (!first) mbar_arrive(w2Empty + (s2 ^ 1)); }
          arriveW(w1Empty + s1);
          if (j == TI / BH - 1) {
            mbar_arrive(xEmpty);      // sX is 100% free mid-j=15 -> prefetch next tile's prod!
            if constexpr (OT_MCAST) mbar_arrive(w1Done);
          }
#else
          if (!first) mbar_arrive(w2Empty + (s2 ^ 1));
          mbar_arrive(w1Empty + s1);
          if (j == TI / BH - 1) mbar_arrive(xEmpty);      // sX is 100% free mid-j=15 -> prefetch next tile's prod!
#endif
        }
        uint32_t hf[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
            const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];
            const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];
            hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi1, tanhf_(a00 * hinv1), hsi1) * ab[32 + 4 * c0 + 0],
                                          a01 * fmaf(hsi1, tanhf_(a01 * hinv1), hsi1) * ab[32 + 4 * c0 + 1]) |
                           (cvt_e4m3x2_f32(a10 * fmaf(hsi1, tanhf_(a10 * hinv1), hsi1) * ab[32 + 4 * c1 + 0],
                                           a11 * fmaf(hsi1, tanhf_(a11 * hinv1), hsi1) * ab[32 + 4 * c1 + 1]) << 16);
            hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi1, tanhf_(a02 * hinv1), hsi1) * ab[32 + 4 * c0 + 2],
                                              a03 * fmaf(hsi1, tanhf_(a03 * hinv1), hsi1) * ab[32 + 4 * c0 + 3]) |
                               (cvt_e4m3x2_f32(a12 * fmaf(hsi1, tanhf_(a12 * hinv1), hsi1) * ab[32 + 4 * c1 + 2],
                                               a13 * fmaf(hsi1, tanhf_(a13 * hinv1), hsi1) * ab[32 + 4 * c1 + 3]) << 16);
          }
        }
        mbar_wait(w2Full + s2, (w2c >> 1) & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc64(w2);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if (first && !RES_PRE) { mma256r8<0, 0>(out, hf[0], lo, hi); } else { mma256r8<0, 1>(out, hf[0], lo, hi); }
          mma256r8<32, 1>(out, hf[1], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 2; ++s) fence_regs(hf[s]);
        ++w1c; ++w2c;
      };
      if constexpr (RES_PRE) {                     // (every product adds: one body for all steps)
#pragma unroll 1
        for (int j = 0; j < TI / BH; ++j) step(j, j == 0);
      } else {
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < TI / BH; ++j) step(j, false);
      }
      wgmma_wait0();
      fence_regs(out);
      __syncwarp();
#if LF_EF2_OT_MCAST
      if (lane == 0) arriveW(w2Empty + ((w2c - 1) & 1));
      if constexpr (OT_MCAST) { mbar_wait(w1Done, t & 1); }
      else { named_bar_sync(3, 256); }
#else
      if (lane == 0) mbar_arrive(w2Empty + ((w2c - 1) & 1));
      named_bar_sync(3, 256);                             // ensure both WGs finished W1 before reusing sW[0..64K] for TMA store
#endif
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
        const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
        uint32_t r[4];
        if constexpr (RES_PRE) {
#pragma unroll
          for (int j = 0; j < 4; ++j) r[j] = pack_bf16(out[8 * h + 2 * j] * p.inv2, out[8 * h + 2 * j + 1] * p.inv2);
        } else {
        ldsm_x4(r, sZ_u + off);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j] * p.inv2, bfhi(r[j]) + out[8 * h + 2 * j + 1] * p.inv2);
        }
        stsm_x4(sW_u + off, r[0], r[1], r[2], r[3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        if constexpr (!RES_PRE) mbar_arrive(zEmpty);                              // sZ free immediately -> next tile's sZ loads in parallel with TMA store from sW!
        if constexpr (TAIL) {
          if (isTail) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_to, sW + sl * 16384 + cw * 8192, 64 * sl, j0, cw);
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
          }
        } else if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + p.eh / 2 * cw);
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
        }
        tma_commit();
      }
    }
  }
  if constexpr (E8P && !P8) { if (p.amax) reduceAmaxWarp(amax, p.amax); }
  if constexpr (WIDE64) if (idle) {
#if LF_EF2_OT_MCAST
    if (mine > 0 && elect) { tma_wait_read0(); arriveW(m2Done); }
#pragma unroll 1
    for (int b = 0; b < 4; ++b) { mbar_wait(p1Full + (b & 1), (b >> 1) & 1); __syncwarp(); if (lane == 0) arriveW(p1Empty + (b & 1)); }
    if (lane == 0) { mbar_arrive(m1Done); if constexpr (OT_MCAST) arriveW(m1Clust); }
    if constexpr (!OT_MCAST) named_bar_sync(3, 256);
#pragma unroll 1
    for (int j = 0; j < TI / BH; ++j, ++w1c, ++w2c) {
      named_bar_sync(5, 256);
      mbar_wait(w1Full + (w1c & 1), (w1c >> 1) & 1);
      if (j + 1 < TI / BH) asm volatile("barrier.cta.arrive 4, 256;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        if (j) arriveW(w2Empty + ((w2c & 1) ^ 1));
        arriveW(w1Empty + (w1c & 1));
        if constexpr (OT_MCAST) { if (j == TI / BH - 1) mbar_arrive(w1Done); }
      }
      mbar_wait(w2Full + (w2c & 1), (w2c >> 1) & 1);
    }
    __syncwarp();
    if (lane == 0) arriveW(w2Empty + ((w2c - 1) & 1));
    if constexpr (!OT_MCAST) named_bar_sync(3, 256);
#else
    if (mine > 0 && elect) { tma_wait_read0(); mbar_arrive(m2Done); }
#pragma unroll 1
    for (int b = 0; b < 4; ++b) { mbar_wait(p1Full + (b & 1), (b >> 1) & 1); __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + (b & 1)); }
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);
#pragma unroll 1
    for (int j = 0; j < TI / BH; ++j, ++w1c, ++w2c) {
      named_bar_sync(5, 256);
      mbar_wait(w1Full + (w1c & 1), (w1c >> 1) & 1);
      if (j + 1 < TI / BH) asm volatile("barrier.cta.arrive 4, 256;" ::: "memory");
      __syncwarp();
      if (lane == 0) { if (j) mbar_arrive(w2Empty + ((w2c & 1) ^ 1)); mbar_arrive(w1Empty + (w1c & 1)); }
      mbar_wait(w2Full + (w2c & 1), (w2c >> 1) & 1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(w2Empty + ((w2c - 1) & 1));
    named_bar_sync(3, 256);
#endif
    if (elect) mbar_arrive(zEmpty);
  }
#if LF_EF2_OT_MCAST
  if constexpr (OT_MCAST) if (hasTrail) {
    if (nIter > 0 && elect) { tma_wait_read0(); arriveW(m2Done); }
#pragma unroll 1
    for (int b = 0; b < 4; ++b) { mbar_wait(p1Full + (b & 1), (b >> 1) & 1); __syncwarp(); if (lane == 0) arriveW(p1Empty + (b & 1)); }
    __syncwarp();
    if (lane == 0) arriveW(m1Clust);
#pragma unroll 1
    for (int j = 0; j < TI / BH; ++j, ++w1c, ++w2c) {
      mbar_wait(w1Full + (w1c & 1), (w1c >> 1) & 1); __syncwarp(); if (lane == 0) arriveW(w1Empty + (w1c & 1));
      mbar_wait(w2Full + (w2c & 1), (w2c >> 1) & 1); __syncwarp(); if (lane == 0) arriveW(w2Empty + (w2c & 1));
    }
  }
#endif
  if (elect) tma_wait_all();
#if LF_EF2_OT_MCAST
  if constexpr (OT_MCAST) ot_cluster_sync();
#endif
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif


LF_ONCE_EF2T bool triOutTrans(const __nv_bfloat16* prod, float* pair, int L, int Lp, const std::string& TriN, const std::string& TransN, float cnScale = 16.f, float swScale = 4.f, float* amax = nullptr)
#if LF_BODY_EF2T
{
  const int e8 = outputMode(L);
  const bool enabled = !fullKeeps16();      // (its transition is in FP8)
  if (!(enabled && (e8 == 1 || e8 == 3) && PAIR16 && fp8TriHopper() && use(L))) return false;
  const bool e8p = (e8 == 3);
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int f_tiles = (int)((gd.nr + BI - 1) / BI) * tiles_j;
  const int t_tiles = (int)(((size_t)L * L + T_BM - 1) / T_BM);
  const int sms = smCount();
  const int f_waves = (f_tiles + sms - 1) / sms, t_waves = (t_tiles + sms - 1) / sms;
  static const bool edgeOtOn = true;
  const int rem = L & 63;
  const int edge_body = ((L + 1) / 2) * (L / BJ);
  const int edge_tiles = edge_body + (L + 7) / 8;
  const int edge_waves = (edge_tiles + sms - 1) / sms;
  const bool useEdge = (edgeOtOn && L > 192 && rem > 0 && rem <= 16 && Lp >= (L / BJ) * BJ + 16 && edge_waves < f_waves);
  const bool useTail = (!useEdge && L >= 256 && rem > 0 && rem <= 24 && f_waves > t_waves);
  if (!useEdge && !useTail && (long long)f_tiles * 100 > (long long)t_tiles * 109 && f_waves > t_waves) return false;
  const TriOutW& ow = getTriOutW(TriN, true);
  const TransW& tw = getTransW(TransN, TI, true);
  using tc5a::map3;
  auto fillBase = [&](FParams& p) {
    const uint32_t cols = (e8p || useEdge) ? 64 : 32;
    p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ow.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, cols, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ow.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, cols, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = TRI90_F(TriN + "leftNormInputScale"); p.bi = TRI90_F(TriN + "leftNormInputOffset");
    p.go = TRI90_F(TriN + "centerNormScale"); p.bo = TRI90_F(TriN + "centerNormOffset");
    p.gt = TRI90_F(TransN + "inputLayerNormScale"); p.bt = TRI90_F(TransN + "inputLayerNormOffset");
    p.nr = (int)gd.nr; p.nc = (int)gd.nc;
    p.eps = 1e-5f; p.epsX = 1e-5f; p.invG = 1.f / (16.f * ow.sg); p.invP = 1.f / (cnScale * ow.sp); p.inv1 = 1.f / (16.f * tw.s1); p.inv2 = 1.f / (swScale * tw.s2); p.cnScale = cnScale; p.swScale = swScale;
    if (e8p) p.amax = amax;
  };
  if (useEdge) {
    FEdgeParams p{};
    fillBase(p);
    p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 8}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_oe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tiles_j = L / BJ; p.body_tiles = edge_body; p.eh = 8; p.num_tiles = edge_tiles;
    if (e8p) {
      static bool attrE8 = false;
      if (!attrE8) { smemAttrNamed((triOutTrans90K<2, FEdgeParams, true>), (size_t)F_SMEM, "tri90::triOutTrans90K<edge,e8>"); attrE8 = true; }
      triOutTrans90K<2, FEdgeParams, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    } else {
      static bool attrE = false;
      if (!attrE) { smemAttrNamed((triOutTrans90K<2, FEdgeParams, false>), (size_t)F_SMEM, "tri90::triOutTrans90K<edge>"); attrE = true; }
      triOutTrans90K<2, FEdgeParams, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    }
    return true;
  }
  if (!useTail) {
    FParams p{};
    fillBase(p);
    p.tiles_j = tiles_j; p.num_tiles = f_tiles;
    if (e8p) {
      static bool attr8 = false;
      if (!attr8) { smemAttrNamed((triOutTrans90K<0, FParams, true>), (size_t)F_SMEM, "tri90::triOutTrans90K<e8>"); attr8 = true; }
      triOutTrans90K<0, FParams, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    } else {
      static bool attr = false;
      if (!attr) { smemAttrNamed((triOutTrans90K<0, FParams, false>), (size_t)F_SMEM, "tri90::triOutTrans90K"); attr = true; }
      triOutTrans90K<0, FParams, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    }
    return true;
  }
  // 1-launch tail-packed path (16 < rem <= 24, saves >= 1 whole SM wave): body [body_i][body_j] + packed tail [2][tail_nc]
  const int body_i = L & ~1, body_j = L & ~63;
  const int body_tiles_j = body_j / BJ;
  const int body_tiles = (body_i / BI) * body_tiles_j;
  const size_t nTail = (size_t)L * (size_t)L - (size_t)body_i * (size_t)body_j;
  const size_t halfN = (nTail + 1) / 2;
  const int tail_tiles = (int)((halfN + BJ - 1) / BJ);
  const int tail_nc = tail_tiles * BJ;
  __nv_bfloat16* tProd = scratch<__nv_bfloat16>("tri90.tProd", (size_t)CZ * 2 * (size_t)tail_nc);
  __nv_bfloat16* tPair = scratch<__nv_bfloat16>("tri90.tPair", (size_t)2 * (size_t)tail_nc * CZ);
  __nv_bfloat16* pairBf = reinterpret_cast<__nv_bfloat16*>(pair);
  packTailK<<<dim3((unsigned)((tail_nc + 127) / 128), 2u, (unsigned)(CZ / 4 + 32)), 128, 0, STREAM>>>(
      prod, tProd, pairBf, tPair, L, Lp, body_i, body_j, rem, halfN, nTail, tail_nc);
  FTailParams p{};
  fillBase(p);
  p.tm_tx = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tProd, {(uint64_t)tail_nc, 2, (uint64_t)CZ}, {(uint64_t)tail_nc * 2, (uint64_t)tail_nc * 4}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_tz = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_to = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tiles_j = body_tiles_j; p.body_tiles = body_tiles; p.num_tiles = body_tiles + tail_tiles;
  if (e8p) {
    static bool attrT8 = false;
    if (!attrT8) { smemAttrNamed((triOutTrans90K<1, FTailParams, true>), (size_t)F_SMEM, "tri90::triOutTrans90K<tail,e8>"); attrT8 = true; }
    triOutTrans90K<1, FTailParams, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
  } else {
    static bool attrT = false;
    if (!attrT) { smemAttrNamed((triOutTrans90K<1, FTailParams, false>), (size_t)F_SMEM, "tri90::triOutTrans90K<tail>"); attrT = true; }
    triOutTrans90K<1, FTailParams, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
  }
  unpackPairTailK<<<(unsigned)((nTail + 7) / 8), 256, 0, STREAM>>>(
      pairBf, tPair, L, body_i, body_j, rem, halfN, nTail, tail_nc);
  return true;
}
#else
;
#endif

LF_ONCE_EF2T bool triOutTrans8(const uint8_t* prod8, float* pair, int L, int Lp, const std::string& TriN, const std::string& TransN, float pScale, int ld = 0, float cnScale = 16.f, float swScale = 4.f)
#if LF_BODY_EF2T
{
  const bool enabled = !fullKeeps16();      // (its transition is in FP8)
  if (!(enabled && PAIR16 && fp8TriHopper() && use(L))) return false;
  const bool customLd = ld > Lp;
  const Grid gd = customLd ? Grid{(uint64_t)L, (uint64_t)L, (uint64_t)Lp, (uint64_t)Lp} : grid(L, Lp);
  const uint64_t pld = customLd ? (uint64_t)ld : gd.pc;
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int f_tiles = (int)((gd.nr + BI - 1) / BI) * tiles_j;
  const int t_tiles = (int)(((size_t)L * L + T_BM - 1) / T_BM);
  const int sms = smCount();
  const int f_waves = (f_tiles + sms - 1) / sms, t_waves = (t_tiles + sms - 1) / sms;
  static const bool edgeOtOn = true;
  static const bool earlyXOn = true;
#ifdef LF_EF2_BUILD
  constexpr bool fastLn = true;
#else
  constexpr bool fastLn = false;
#endif
  const int rem = L & 63, eh = edgeRows(L, Lp);
  const int edge_body = ((L + 1) / 2) * (L / BJ);
  const int edge_tiles = eh ? edge_body + (L + eh - 1) / eh : f_tiles;
  const bool earlyX = earlyXOn && (LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 114) && L <= 9 * BJ;
  const bool useEdge = edgeOtOn && eh && wavesOf(edge_tiles, sms) < wavesOf(f_tiles, sms);
  const bool useTail = (!useEdge && L >= 256 && rem > 0 && rem <= 24 && f_waves > t_waves);
  if (!useEdge && !useTail && (long long)f_tiles * 100 > (long long)t_tiles * 109 && f_waves > t_waves) return false;
  const TriOutW& ow = getTriOutW(TriN, true);
  TransW& tw = getTransW(TransN, TI, true);
  using tc5a::map3;
#ifdef LF_EF2_BUILD
  auto keepOrder = [&](FParams& p) {
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, transW1Kept(tw, TI), {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  };
#endif
  auto fillBase = [&](FParams& p) {
    p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {pld, gd.pr, (uint64_t)CZ}, {pld, pld * gd.pr}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ow.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ow.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = TRI90_F(TriN + "leftNormInputScale"); p.bi = TRI90_F(TriN + "leftNormInputOffset");
    p.go = TRI90_F(TriN + "centerNormScale"); p.bo = TRI90_F(TriN + "centerNormOffset");
    p.gt = TRI90_F(TransN + "inputLayerNormScale"); p.bt = TRI90_F(TransN + "inputLayerNormOffset");
    p.nr = (int)gd.nr; p.nc = (int)gd.nc;
    p.eps = 1e-5f; p.epsX = 1e-5f * pScale * pScale; p.invG = 1.f / (16.f * ow.sg); p.invP = 1.f / (cnScale * ow.sp); p.inv1 = 1.f / (16.f * tw.s1); p.inv2 = 1.f / (swScale * tw.s2); p.cnScale = cnScale; p.swScale = swScale;
  };
#if LF_EF2_OT_MCAST
  // Clusters of two CTAs, where the card holds a full wave of them (asked once a device and kernel); false: not launched
  auto launchPairs = [&](auto k, const auto& p, std::atomic<int8_t> (&ok)[64], const char* name) {
    if (p.num_tiles < sms || (sms & 1)) return false;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((unsigned)sms, 1, 1); cfg.blockDim = dim3(NTHR, 1, 1); cfg.dynamicSmemBytes = (size_t)F_SMEM; cfg.stream = STREAM;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension; attr.val.clusterDim = {2u, 1u, 1u};
    cfg.attrs = &attr; cfg.numAttrs = 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = ok[dev].load(std::memory_order_relaxed);
    if (v == 0) {
      smemAttrNamed(k, (size_t)F_SMEM, name);
      int maxClust = 0;
      v = (cudaOccupancyMaxActiveClusters(&maxClust, (const void*)k, &cfg) == cudaSuccess && maxClust * 2 == sms) ? 1 : -1;
      ok[dev].store(v, std::memory_order_relaxed);
    }
    if (v < 0) return false;
    CK(cudaLaunchKernelEx(&cfg, k, p));
    return true;
  };
#endif
  if (useEdge) {
    FEdgeParams p{};
    fillBase(p);
    p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {pld, gd.pr, (uint64_t)CZ}, {pld, pld * gd.pr}, {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, (uint32_t)(128 / eh), (uint32_t)eh}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_oe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, (uint32_t)(128 / eh), (uint32_t)eh / 2}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_EF2_HOPPER_WAVE_GEN
    p.tiles_j = L / BJ; p.body_tiles = edge_body; p.eh = eh; p.num_tiles = halveLast(edge_tiles, sms, p.half0);
#else
    p.tiles_j = L / BJ; p.body_tiles = edge_body; p.eh = eh; p.num_tiles = earlyX && eh == 8 ? edge_tiles : halveLast(edge_tiles, sms, p.half0);
#endif
    auto launchE = [&](auto k) {
      static std::set<const void*> attrs;
      if (attrs.insert((const void*)k).second) smemAttrNamed(k, (size_t)F_SMEM, "tri90::triOutTrans90K<edge,e8,p8>");
      k<<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    };
    auto launchEF = [&](auto ex, auto ln) {            // (the edge's cluster form: @bviggiano's too)
      constexpr bool EX = decltype(ex)::value; constexpr int LN = decltype(ln)::value;
#if LF_EF2_OT_MCAST
      static std::atomic<int8_t> ok[64]{};
      if constexpr (LN == 1)                           // (the packed form is level or slower as clusters here: GH200, 600 and 604 tokens)
      if (launchPairs(triOutTrans90K<2, FEdgeParams, true, true, EX, LN, true>, p, ok, "tri90::triOutTrans90K<edge,e8,p8,mcast>")) return;
#endif
      launchE(triOutTrans90K<2, FEdgeParams, true, true, EX, LN>);
    };
    using Exact = std::integral_constant<int, 1>; using Packed = std::integral_constant<int, 2>;
#ifdef LF_EF2_BUILD
    if (lnPacked()) {
      if (LF_EF2_LN_KEPT) keepOrder(p);
      if (earlyX && eh == 8) launchEF(std::true_type{}, Packed{}); else launchEF(std::false_type{}, Packed{});
      return true;
    }
#endif
    if (earlyX && eh == 8) {
      if constexpr (fastLn) { launchEF(std::true_type{}, Exact{}); }
      else                  { launchE(triOutTrans90K<2, FEdgeParams, true, true, true, false>); }
    } else {
      if constexpr (fastLn) { launchEF(std::false_type{}, Exact{}); }
      else                  { launchE(triOutTrans90K<2, FEdgeParams, true, true, false, false>); }
    }
    return true;
  }
  if (!useTail) {
    FParams p{};
    fillBase(p);
    p.tiles_j = tiles_j; p.num_tiles = halveLast(f_tiles, sms, p.half0);
    auto launchP = [&](auto k) {
      static std::set<const void*> attrs;
      if (attrs.insert((const void*)k).second) smemAttrNamed(k, (size_t)F_SMEM, "tri90::triOutTrans90K<e8,p8>");
      k<<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    };
    // The full-wave FP8 form: on whole pairs of CTAs one of the two reads the weights for both, else the single-CTA kernel
    auto launchF = [&](auto ln) {
      constexpr int LN = decltype(ln)::value;
#if LF_EF2_OT_MCAST
      static std::atomic<int8_t> ok[64]{};         // (a generic lambda's own, so one a kernel form)
      if (launchPairs(triOutTrans90K<0, FParams, true, true, true, LN, true>, p, ok, "tri90::triOutTrans90K<e8,p8,mcast>")) return;
#endif
      launchP(triOutTrans90K<0, FParams, true, true, true, LN>);
    };
#ifdef LF_EF2_BUILD
    if (lnPacked()) {
      if (LF_EF2_LN_KEPT) keepOrder(p);
      if (LF_EF2_EARLYX && (LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 132) && (p.half0 || LF_EF2_EARLYX == 2)) launchF(std::integral_constant<int, 2>{});
      else launchP(triOutTrans90K<0, FParams, true, true, false, 2>);
      return true;
    }
#endif
    if constexpr (fastLn) {
      if (LF_EF2_EARLYX && (LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 132) && (p.half0 || LF_EF2_EARLYX == 2)) {
        launchF(std::integral_constant<int, 1>{});
      } else launchP(triOutTrans90K<0, FParams, true, true, false, true>);
    } else {
      launchP(triOutTrans90K<0, FParams, true, true, false, false>);
    }
    return true;
  }
  const int body_i = L & ~1, body_j = L & ~63;
  const int body_tiles_j = body_j / BJ;
  const int body_tiles = (body_i / BI) * body_tiles_j;
  const size_t nTail = (size_t)L * (size_t)L - (size_t)body_i * (size_t)body_j;
  const size_t halfN = (nTail + 1) / 2;
  const int tail_tiles = (int)((halfN + BJ - 1) / BJ);
  const int tail_nc = tail_tiles * BJ;
  uint8_t* tProd = scratch<uint8_t>("tri90.tProd8", (size_t)CZ * 2 * (size_t)tail_nc);
  __nv_bfloat16* tPair = scratch<__nv_bfloat16>("tri90.tPair", (size_t)2 * (size_t)tail_nc * CZ);
  __nv_bfloat16* pairBf = reinterpret_cast<__nv_bfloat16*>(pair);
  packTailK<uint8_t><<<dim3((unsigned)((tail_nc + 127) / 128), 2u, (unsigned)(CZ / 4 + 32)), 128, 0, STREAM>>>(
      prod8, tProd, pairBf, tPair, L, Lp, body_i, body_j, rem, halfN, nTail, tail_nc, (int)pld);
  FTailParams p{};
  fillBase(p);
  p.tm_tx = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tProd, {(uint64_t)tail_nc, 2, (uint64_t)CZ}, {(uint64_t)tail_nc, (uint64_t)tail_nc * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_tz = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_to = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tiles_j = body_tiles_j; p.body_tiles = body_tiles; p.num_tiles = body_tiles + tail_tiles;
  static bool attrT8p = false;
  if (!attrT8p) { smemAttrNamed((triOutTrans90K<1, FTailParams, true, true>), (size_t)F_SMEM, "tri90::triOutTrans90K<tail,e8,p8>"); attrT8p = true; }
  triOutTrans90K<1, FTailParams, true, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
  unpackPairTailK<<<(unsigned)((nTail + 7) / 8), 256, 0, STREAM>>>(
      pairBf, tPair, L, body_i, body_j, rem, halfN, nTail, tail_nc);
  return true;
}
#else
;
#endif

// ---------------------------------------------------------------- Fused outgoing triOutG (P8) + incoming triIn (W8)
// Consumes transposed outgoing P8 contraction Q[c][j][i] = P_out[c][i][j] (produced by swapping a8,b8 in triContractTN8)
// and transposed pair[j][i][c], updates pair in sZ + TMA-stores back to DRAM, then immediately runs incoming triIn on sZ
// already in SMEM -> writes a8_in[c][j][i], b8_in[c][j][i] (eliminating 100% of incoming pair reads + 1,176 launches/fold).
struct OIParams {
  CUtensorMap tm_x, tm_z, tm_zo, tm_w_out, tm_w_in, tm_ab;
  const float *gi, *bi, *go, *bo, *gin, *bin;
  int n, tiles_i, num_tiles;
  float eps, epsX, invG, invP, invIn, cnScale, lnScale;
  int half0;
};
struct OIEParams : OIParams {
  CUtensorMap tm_xe, tm_ze, tm_zoe, tm_abe;
  int body_tiles, eh;
};
constexpr int OI_SMEM = 65536 + 3 * 32768 + 32768 + 2 * 3 * 4096 + 6 * 1024 + 256;
static_assert(OI_SMEM <= 232448, "triOutIn90K shared memory over sm_90's 227 KB");

#ifndef LF_EF2_L2H
#define LF_EF2_L2H 0  // opt-in L2::evict_last(1.0) on triOutIn90K reused weight TMA loads (0-byte exact)
#endif
#if LF_EF2_L2H != 0 && LF_EF2_L2H != 1
#error "LF_EF2_L2H must be 0 or 1"
#endif
#ifndef LF_EF2_OI_FWD132
// Only cf-ef2 and its kernel shards. Keep either earlier experiment available in isolation.
#if defined(LF_EF2_MAIN_TU) && !LF_EF2_HOPPER_WAVE_GEN && !LF_EF2_L2H
#define LF_EF2_OI_FWD132 1
#else
#define LF_EF2_OI_FWD132 0
#endif
#endif
#if LF_EF2_OI_FWD132 != 0 && LF_EF2_OI_FWD132 != 1
#error "LF_EF2_OI_FWD132 must be 0 or 1"
#endif
#if LF_TRI90 && (LF_EF2_L2H || LF_EF2_OI_FWD132)
T90_DEVI uint64_t oi_evict_last() { uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol)); return pol; }
T90_DEVI void oi_tma_load_3d_h(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif

template <class P = OIParams, bool FORWARD = std::is_same_v<P, OIEParams>, int FAST_LN = 0>
__global__ void __launch_bounds__(NTHR, 1) triOutIn90K(const __grid_constant__ P p)
#if LF_OWN2(2, 7)
{
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, OIEParams>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sZ = smem;                                       // 64 KB [4 chunks][128 tok][64 ch] bf16 SWIZZLE_128B
  uint8_t* sW = sZ + 65536;                                 // 96 KB (3 x 32 KB ring shared across Phase 1 & Phase 2)
  uint8_t* sX = sW + 3 * 32768;                             // 32 KB (2 WGs x 16 KB P8 SWIZZLE_64B or edge SWIZZLE_NONE)
  uint8_t* sStage = sX + 32768;                             // 24 KB (2 WGs x 3 x 4 KB SWIZZLE_64B or edge SWIZZLE_NONE)
  float* sGi = reinterpret_cast<float*>(sStage + 24576);
  float* sBi = sGi + CZ;
  float* sGo = sBi + CZ;
  float* sBo = sGo + CZ;
  float* sGin = sBo + CZ;
  float* sBin = sGin + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBin + CZ);
  uint64_t *zFull = bars, *zEmpty = bars + 1, *xFull = bars + 2, *xEmpty = bars + 3;
  uint64_t *wFull = bars + 4, *wEmpty = bars + 7;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_EF2_LN_EXACT
  if constexpr (FAST_LN != 0) {
    if (tid < CZ / 2) {
      reinterpret_cast<float4*>(sGi)[tid]  = ln_gb<FAST_LN>(p.gi[2 * tid],  p.gi[2 * tid + 1],  16.f * p.bi[2 * tid],       16.f * p.bi[2 * tid + 1]);
      reinterpret_cast<float4*>(sGo)[tid]  = ln_gb<FAST_LN>(p.go[2 * tid],  p.go[2 * tid + 1],  p.cnScale * p.bo[2 * tid],  p.cnScale * p.bo[2 * tid + 1], true);
      reinterpret_cast<float4*>(sGin)[tid] = ln_gb<FAST_LN>(p.gin[2 * tid], p.gin[2 * tid + 1], p.lnScale * p.bin[2 * tid], p.lnScale * p.bin[2 * tid + 1]);
    }
  } else {
    for (int i = tid; i < CZ; i += NTHR) {
      sGi[i] = p.gi[i]; sBi[i] = p.bi[i];
      sGo[i] = p.go[i]; sBo[i] = p.bo[i];
      sGin[i] = p.gin[i]; sBin[i] = p.bin[i];
    }
  }
#else
  for (int i = tid; i < CZ; i += NTHR) {
    sGi[i] = p.gi[i]; sBi[i] = p.bi[i];
    sGo[i] = p.go[i]; sBo[i] = p.bo[i];
    sGin[i] = p.gin[i]; sBin[i] = p.bin[i];
  }
#endif
  if (tid == 0) {
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_zo);
    prefetch_map(&p.tm_w_out); prefetch_map(&p.tm_w_in); prefetch_map(&p.tm_ab);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        bool isEdge = false;
        int j0, i0;
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_i, p.body_tiles, p.eh);
          isEdge = at.edge; j0 = at.i0; i0 = at.j0;
        } else {
          const TileAt at = tileAt(tile, p.half0, p.tiles_i);
          j0 = at.i0; i0 = at.j0;
        }
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 32768);
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int cw = 0; cw < 2; ++cw) {
#pragma unroll
              for (int kc = 0; kc < 4; ++kc) {
                tma_load_3d(sX + cw * 16384 + kc * 4096, &p.tm_xe, xFull, i0, j0 + p.eh / 2 * cw, 64 * kc);
              }
            }
          } else {
#pragma unroll
            for (int cw = 0; cw < 2; ++cw) {
#pragma unroll
              for (int kc = 0; kc < 4; ++kc) {
                tma_load_3d(sX + cw * 16384 + kc * 4096, &p.tm_x, xFull, i0, j0 + cw, 64 * kc);
              }
            }
          }
        } else {
#pragma unroll
          for (int cw = 0; cw < 2; ++cw) {
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
              tma_load_3d(sX + cw * 16384 + kc * 4096, &p.tm_x, xFull, i0, j0 + cw, 64 * kc);
            }
          }
        }
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 65536);
        const CUtensorMap* zm = &p.tm_z;
        if constexpr (EDGE) { if (isEdge) zm = &p.tm_ze; }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          tma_load_3d(sZ + kc * 16384, zm, zFull, 64 * kc, i0, j0);
        }
      }
    } else if (warp == 1 && lane == 0) {
#if LF_EF2_L2H || LF_EF2_OI_FWD132
      constexpr bool useL2H = (LF_EF2_L2H != 0) || (LF_EF2_OI_FWD132 != 0 && FORWARD && !EDGE);
      uint64_t polL = 0;
      if constexpr (useL2H) { polL = oi_evict_last(); }
      auto ldW = [&](void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
        if constexpr (useL2H) {
#if LF_EF2_HOPPER_WAVE_GEN && LF_EF2_OI_FWD132 && !LF_EF2_L2H
          // Both explicitly on: the old wave selector also runs FORWARD at 320..511.
          if (p.n < 512) { tma_load_3d(dst, m, bar, c0, c1, c2); return; }
#endif
          oi_tma_load_3d_h(dst, m, bar, c0, c1, c2, polL);
        } else { tma_load_3d(dst, m, bar, c0, c1, c2); }
      };
#else
      auto ldW = [&](void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
        tma_load_3d(dst, m, bar, c0, c1, c2);
      };
#endif
      int sw = 0, sph = 0; bool wrapped = false;
      for (int it = 0; it < nIter; ++it) {
        for (int b = 0; b < 4; ++b) {
          if (wrapped) mbar_wait(wEmpty + sw, sph ^ 1);
          mbar_expect(wFull + sw, 32768);
          uint8_t* dst = sW + sw * 32768;
          ldW(dst,         &p.tm_w_out, wFull + sw, 0,   64 * b, 0);
          ldW(dst + 8192,  &p.tm_w_out, wFull + sw, 128, 64 * b, 0);
          ldW(dst + 16384, &p.tm_w_out, wFull + sw, 0,   CZ + 64 * b, 0);
          ldW(dst + 24576, &p.tm_w_out, wFull + sw, 128, CZ + 64 * b, 0);
          if (++sw == 3) { sw = 0; sph ^= 1; wrapped = true; }
        }
        for (int h = 0; h < 8; ++h) {
          if (wrapped) mbar_wait(wEmpty + sw, sph ^ 1);
          mbar_expect(wFull + sw, 32768);
          uint8_t* dst = sW + sw * 32768;
          ldW(dst,         &p.tm_w_in, wFull + sw, 0,   128 * h, 0);
          ldW(dst + 16384, &p.tm_w_in, wFull + sw, 128, 128 * h, 0);
          if (++sw == 3) { sw = 0; sph ^= 1; wrapped = true; }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, m = lane >> 3, r8 = lane & 7;
  const uint32_t sZ_u = smem_u32(sZ), sW_u = smem_u32(sW), xb = smem_u32(sX) + (uint32_t)(cw * 16384);
  const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * 12288);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + g;
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const uint32_t stOff = (uint32_t)lane * 64u + (((uint32_t)wiw ^ (((uint32_t)lane >> 1) & 3u)) << 4);
  const float hinvG = 0.5f * p.invG, hinvP = 0.5f * p.invP;
  int sw = 0, sph = 0;

  const bool idle = cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    bool isEdge = false;
    int j0, i0;
    if constexpr (EDGE) {
      const TileAt at = tileAt(tile, p.half0, p.tiles_i, p.body_tiles, p.eh);
      isEdge = at.edge; j0 = at.i0; i0 = at.j0;
    } else {
      const TileAt at = tileAt(tile, p.half0, p.tiles_i);
      j0 = at.i0; i0 = at.j0;
    }
    int below = 1, ew = BJ;                  // warpgroup 1's rows below warpgroup 0's; a row's columns in the tile
    if constexpr (EDGE) if (isEdge) { below = p.eh / 2; ew = 128 / p.eh; }
    const int jw = j0 + below * cw;

    // Forward rounded BF16 pair words in registers into Phase 2 LN (H100A f42fc9d): avoids 64 KB sZ reload.
    uint32_t fa[FORWARD ? KS : 1][4];
    // ---- Phase 1: outgoing triOutG (P8) -> updates sZ in-place & TMA-stores updated pair
    {
      mbar_wait(xFull, t & 1);
      uint32_t ex[KS / 2][4];
#pragma unroll
      for (int k = 0; k < KS / 2; ++k) {
        const int ch = 32 * k + 8 * m + r8;
        const uint32_t col = (uint32_t)(wiw * 16);
        const uint32_t offset = isEdge ? ((uint32_t)(ch & 63) * 64u + col) : swz64((uint32_t)(ch & 63), col);
        ldsm_x4_t(ex[k], xb + (uint32_t)(ch >> 6) * 4096u + offset);
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(xEmpty);
      if constexpr (FAST_LN != 0) { ln_regs8_p8_fast<FAST_LN>(ex, sGo, sBo, lane, p.epsX, p.cnScale); }
      else { ln_regs8_p8(ex, sGo, sBo, lane, p.epsX, p.cnScale); }

      mbar_wait(zFull, t & 1);
      uint32_t ez[KS / 2][4];
      {
        uint32_t fzTmp[KS][4];
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
          ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
        if constexpr (FAST_LN != 0) { ln_regs8_fast<FAST_LN>(ez, fzTmp, sGi, sBi, lane, p.eps); }
        else { ln_regs8(ez, fzTmp, sGi, sBi, lane, p.eps); }
      }

      constexpr int UNROLL = FORWARD ? 4 : 1;
#pragma unroll UNROLL
      for (int b = 0; b < 4; ++b) {
        float ag[32], ap[32];
        mbar_wait(wFull + sw, sph);
        wgmma_fence();
        chain8(ag, ez, smem_desc(sW_u + sw * 32768));
        wgmma_commit();
        wgmma_fence();
        chain8(ap, ex, smem_desc(sW_u + sw * 32768 + 16384));
        wgmma_commit();
        uint32_t r[4][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldsm_x4(r[h], base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
        wgmma_wait1();
        fence_regs(ag);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(hinvP, tanhf_(ag[e] * hinvG), hinvP);
        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + sw);
        if (++sw == 3) { sw = 0; sph ^= 1; }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * ag[u], bfhi(r[h][j]) + ap[u + 1] * ag[u + 1]);
          }
          if constexpr (FORWARD) {
#pragma unroll
            for (int j = 0; j < 4; ++j) fa[4 * b + h][j] = r[h][j];
          }
          stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        const CUtensorMap* zom = &p.tm_zo;
        if constexpr (EDGE) { if (isEdge) zom = &p.tm_zoe; }
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) tma_store_3d(zom, sZ + sl * 16384 + cw * 8192, 64 * sl, i0, jw);
        tma_commit();
      }
    }

    // ---- Phase 2: pipelined incoming triIn (W8) directly from updated sZ (zero pair DRAM read!)
    {
      uint32_t fe[KS / 2][4];
      {
        if constexpr (FORWARD) {
          if constexpr (FAST_LN != 0) { ln_regs8_fast<FAST_LN>(fe, fa, sGin, sBin, lane, p.eps, p.lnScale); }
          else { ln_regs8(fe, fa, sGin, sBin, lane, p.eps, p.lnScale); }
        } else {
          uint32_t faTmp[KS][4];
          const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks)
            ldsm_x4(faTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
          if constexpr (FAST_LN != 0) { ln_regs8_fast<FAST_LN>(fe, faTmp, sGin, sBin, lane, p.eps, p.lnScale); }
          else { ln_regs8(fe, faTmp, sGin, sBin, lane, p.eps, p.lnScale); }
        }
      }

      const int jA = jw + (rowA & 63) / ew;
      const int iA = i0 + (rowA & 63) % ew, iB = iA + 8;
      const float hi = 0.5f * p.invIn;
      const float ha = (jA < p.n && iA < p.n) ? hi : 0.f;
      const float hb = (jA < p.n && iB < p.n) ? hi : 0.f;
      const uint32_t stL = isEdge ? ((uint32_t)lane * 64u + 16u * (uint32_t)wiw) : stOff;
      const CUtensorMap* abm = &p.tm_ab;
      if constexpr (EDGE) { if (isEdge) abm = &p.tm_abe; }

      // Issue h=0 wgmma BEFORE waiting sZ TMA store, overlapping sZ TMA drain with tensor cores!
      // Two static accumulator banks (acc0/acc1) avoid dynamic indexing so NVCC keeps all 128 regs in RF (STACK:0).
      float acc0[64], acc1[64];
      int swCur = sw;
      mbar_wait(wFull + swCur, sph);
      wgmma_fence();
      chain128_8_16k(acc0, fe, smem_desc(sW_u + swCur * 32768));
      wgmma_commit();
      if (++sw == 3) { sw = 0; sph ^= 1; }

      if (elect) tma_wait_read0();
      fence_proxy_async();                    // (sZ was read by ldmatrix: ordered before the TMA load over it)
      named_bar_sync(bar, 128);
      if (lane == 0) mbar_arrive(zEmpty);

#ifndef LF_HOPPER_NO_SERIAL_WAITS
#define LF_HOPPER_NO_SERIAL_WAITS 1
#endif
      int stS = 0;
#if LF_HOPPER_NO_SERIAL_WAITS
      // Compile-time HAS_NEXT removes the runtime wait_group 1 vs 0 merge diamond (avoids ptxas C7517 injected wait 0).
      auto emitH = [&](float (&cur)[64], float (&nxt)[64], int h, auto hasNextTag) {
        constexpr bool HAS_NEXT = decltype(hasNextTag)::value;
        int swNxt = sw;
        if constexpr (HAS_NEXT) {
          mbar_wait(wFull + swNxt, sph);
          wgmma_fence();
          chain128_8_16k(nxt, fe, smem_desc(sW_u + swNxt * 32768));
          wgmma_commit();
          if (++sw == 3) { sw = 0; sph ^= 1; }
          wgmma_wait1();
        } else {
          wgmma_wait0();
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + swCur);
        swCur = swNxt;
        fence_regs(cur);

        const uint32_t offS = (uint32_t)(stS * 4096);
        if (++stS == 3) stS = 0;
        if (h >= 3) {
          if (elect) tma_wait_read2();
          named_bar_sync(bar, 128);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int base = 32 * k;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float gA0 = fmaf(tanhf_(cur[base + 4 * q + 0] * hi), ha, ha);
            const float gA1 = fmaf(tanhf_(cur[base + 4 * q + 1] * hi), ha, ha);
            const float gB0 = fmaf(tanhf_(cur[base + 4 * q + 2] * hi), hb, hb);
            const float gB1 = fmaf(tanhf_(cur[base + 4 * q + 3] * hi), hb, hb);
            const float a0 = __fmul_rn(gA0, cur[base + 4 * (q + 4) + 0]);
            const float a1 = __fmul_rn(gA1, cur[base + 4 * (q + 4) + 1]);
            const float b0 = __fmul_rn(gB0, cur[base + 4 * (q + 4) + 2]);
            const float b1 = __fmul_rn(gB1, cur[base + 4 * (q + 4) + 3]);
            pk[q] = pack_e4m3x4(a0, b0, a1, b1);
          }
          stsm_x4_t(stage_u + offS + (uint32_t)(k * 2048) + stL, pk[0], pk[1], pk[2], pk[3]);
        }
        fence_regs(cur);
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(abm, sStage + cw * 12288 + offS, i0, jw, 64 * h); tma_commit(); }
      };
      // Unroll the 8 fixed h-slices with compile-time HAS_NEXT so every h=0..6 epilogue overlaps h+1's
      // wgmma chain via wgmma_wait1 without a wait1/wait0 merge (C7517) or loop-carried wgmma backedge (C7514).
      emitH(acc0, acc1, 0, std::true_type{});
      emitH(acc1, acc0, 1, std::true_type{});
      emitH(acc0, acc1, 2, std::true_type{});
      emitH(acc1, acc0, 3, std::true_type{});
      emitH(acc0, acc1, 4, std::true_type{});
      emitH(acc1, acc0, 5, std::true_type{});
      emitH(acc0, acc1, 6, std::true_type{});
      emitH(acc1, acc0, 7, std::false_type{});
#else
      auto emitH = [&](float (&cur)[64], float (&nxt)[64], int h, bool hasNext) {
        int swNxt = sw;
        if (hasNext) {
          mbar_wait(wFull + swNxt, sph);
          wgmma_fence();
          chain128_8_16k(nxt, fe, smem_desc(sW_u + swNxt * 32768));
          wgmma_commit();
          if (++sw == 3) { sw = 0; sph ^= 1; }
          wgmma_wait1();
        } else {
          wgmma_wait0();
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + swCur);
        swCur = swNxt;
        fence_regs(cur);

        const uint32_t offS = (uint32_t)(stS * 4096);
        if (++stS == 3) stS = 0;
        if (h >= 3) {
          if (elect) tma_wait_read2();
          named_bar_sync(bar, 128);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int base = 32 * k;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float gA0 = fmaf(tanhf_(cur[base + 4 * q + 0] * hi), ha, ha);
            const float gA1 = fmaf(tanhf_(cur[base + 4 * q + 1] * hi), ha, ha);
            const float gB0 = fmaf(tanhf_(cur[base + 4 * q + 2] * hi), hb, hb);
            const float gB1 = fmaf(tanhf_(cur[base + 4 * q + 3] * hi), hb, hb);
            const float a0 = __fmul_rn(gA0, cur[base + 4 * (q + 4) + 0]);
            const float a1 = __fmul_rn(gA1, cur[base + 4 * (q + 4) + 1]);
            const float b0 = __fmul_rn(gB0, cur[base + 4 * (q + 4) + 2]);
            const float b1 = __fmul_rn(gB1, cur[base + 4 * (q + 4) + 3]);
            pk[q] = pack_e4m3x4(a0, b0, a1, b1);
          }
          stsm_x4_t(stage_u + offS + (uint32_t)(k * 2048) + stL, pk[0], pk[1], pk[2], pk[3]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(abm, sStage + cw * 12288 + offS, i0, jw, 64 * h); tma_commit(); }
      };
#pragma unroll 1
      for (int h = 0; h < 8; h += 2) {
        emitH(acc0, acc1, h, true);
        emitH(acc1, acc0, h + 1, h < 6);
      }
#endif
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(fe[ks]);
    }
  }
  if (idle) {
#pragma unroll 1
    for (int b = 0; b < 12; ++b) {
      mbar_wait(wFull + sw, sph);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + sw);
      if (++sw == 3) { sw = 0; sph ^= 1; }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif


LF_ONCE_EF2T bool triOutIn8(const uint8_t* prod8, float* pair, uint8_t* ab, int L, int Lp,
                      const std::string& OutN, const std::string& InN, float pScale, int ld = 0, float cnScale = 16.f, float lnScale = 16.f)
#if LF_BODY_EF2T
{
  static const bool enabled = true;
  static const bool i8 = false;
  if (!(enabled && !i8 && PAIR16 && fp8TriHopper() && use(L) && outputMode(L) == 3)) return false;
  const TriOutW& ow = getTriOutW(OutN, true);
  const auto& w8In = getTriInW8(InN);
  using tc5a::map3;
  const uint64_t n = (uint64_t)L, np = (uint64_t)Lp, pld = (ld > Lp) ? (uint64_t)ld : np;
  if (L < Lp || pld > np) zeroPlaneOnce(ab, L, Lp, (int)pld);
  const uint64_t sFast = n * CZ * 2, sSlow = (uint64_t)CZ * 2;
  auto fillBase = [&](OIParams& p) {
    p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {pld, np, (uint64_t)CZ}, {pld, pld * np}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.tm_z  = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, BJ, BI},
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zo = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_out = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ow.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ},
                      {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_in  = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8In.first, {(uint64_t)CZ, (uint64_t)NAB * 64, 1}, {(uint64_t)CZ, (uint64_t)NAB * 64 * CZ},
                      {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_ab    = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {pld, np, (uint64_t)2 * CZ}, {pld, pld * np}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.gi = TRI90_F(OutN + "leftNormInputScale");  p.bi = TRI90_F(OutN + "leftNormInputOffset");
    p.go = TRI90_F(OutN + "centerNormScale");     p.bo = TRI90_F(OutN + "centerNormOffset");
    p.gin = TRI90_F(InN + "leftNormInputScale");  p.bin = TRI90_F(InN + "leftNormInputOffset");
    p.n = L;
    p.eps = 1e-5f; p.epsX = 1e-5f * pScale * pScale;
    p.invG = 1.f / (16.f * ow.sg); p.invP = 1.f / (cnScale * ow.sp);
    p.invIn = 1.f / (lnScale * w8In.second);
    p.cnScale = cnScale; p.lnScale = lnScale;
  };
  const int sms = smCount();
  const int eh = edgeRows(L, Lp);
  const int full_tiles = (int)((n + BI - 1) / BI) * (int)((np + BJ - 1) / BJ);
  const int edge_body = (int)((n + BI - 1) / BI) * (L / BJ);
  const int edge_tiles = eh ? edge_body + (L + eh - 1) / eh : full_tiles;
  static const bool edgeOiOn = true;
#ifdef LF_EF2_BUILD
  constexpr bool fastLn = true;
#else
  constexpr bool fastLn = false;
#endif
  if (edgeOiOn && eh && wavesOf(edge_tiles, sms) < wavesOf(full_tiles, sms)) {
    OIEParams p{};
    fillBase(p);
    p.tiles_i = L / BJ;
    p.body_tiles = edge_body;
    p.eh = eh;
    p.num_tiles = halveLast(edge_tiles, sms, p.half0);
    p.tm_xe  = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {pld, np, (uint64_t)CZ}, {pld, pld * np}, {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze  = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, (uint32_t)(128 / eh), (uint32_t)eh},
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zoe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, (uint32_t)(128 / eh), (uint32_t)eh / 2}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_abe = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {pld, np, (uint64_t)2 * CZ}, {pld, pld * np}, {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto launch = [&](auto k) {
      static std::set<const void*> attrs;
      if (attrs.insert((const void*)k).second) smemAttrNamed(k, (size_t)OI_SMEM, "tri90::triOutIn90K<edge>");
      k<<<(unsigned)std::min(p.num_tiles, sms), NTHR, OI_SMEM, STREAM>>>(p);
    };
    const bool fwd = ((LF_EF2_HOPPER_WAVE_GEN ? sms >= 114 : sms == 114) && L >= 320);
#ifdef LF_EF2_BUILD
    if (lnPacked()) { if (fwd) launch(triOutIn90K<OIEParams, true, 2>); else launch(triOutIn90K<OIEParams, false, 2>); return true; }
#endif
    if constexpr (fastLn) {
      if (fwd) launch(triOutIn90K<OIEParams, true, true>);
      else     launch(triOutIn90K<OIEParams, false, true>);
    } else {
      if (fwd) launch(triOutIn90K<OIEParams, true, false>);
      else     launch(triOutIn90K<OIEParams, false, false>);
    }
    return true;
  }
  OIParams p{};
  fillBase(p);
  p.tiles_i = (int)((np + BJ - 1) / BJ);
  p.num_tiles = halveLast(full_tiles, sms, p.half0);
  auto launch = [&](auto k) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)k).second) smemAttrNamed(k, (size_t)OI_SMEM, "tri90::triOutIn90K");
    k<<<(unsigned)std::min(p.num_tiles, sms), NTHR, OI_SMEM, STREAM>>>(p);
  };
#if LF_EF2_HOPPER_WAVE_GEN || LF_EF2_OI_FWD132
  const bool fwd = (LF_EF2_HOPPER_WAVE_GEN && sms >= 114 && L >= 320) ||
                   (LF_EF2_OI_FWD132 && sms >= 114 && L >= 512);
#ifdef LF_EF2_BUILD
  if (lnPacked()) { if (fwd) launch(triOutIn90K<OIParams, true, 2>); else launch(triOutIn90K<OIParams, false, 2>); return true; }
#endif
  if constexpr (fastLn) {
    if (fwd) { launch(triOutIn90K<OIParams, true, true>); }
    else     { launch(triOutIn90K<OIParams, false, true>); }
  } else {
    if (fwd) { launch(triOutIn90K<OIParams, true, false>); }
    else     { launch(triOutIn90K<OIParams, false, false>); }
  }
#else
  if constexpr (fastLn) { launch(triOutIn90K<OIParams, false, true>); }
  else                  { launch(triOutIn90K<OIParams, false, false>); }
#endif
  return true;
}
#else
;
#endif

// ---------------------------------------------------------------- 100% 16-bit (--no-fp8) fused incoming triOutG<0> + pairTransition
// Eliminates THREE full bf16 pair DRAM passes per block (triOutG write + transIn LN read + transIn residual reload)
// using a 3-slot 96 KB weight ring (sX 64 KB + sZ 64 KB + sW 96 KB + bars 256 B = 229,632 B <= 232,448 B).
// Bit-exact 16-bit (0 FP8), supports plain 2x64 (EDGE=false) and 8x16 right-edge (EDGE=true), TIK=1024 (EF2) or 512 (Chai-1).
constexpr int F16_SMEM_BASE = 2 * 64 * CZ * 2 + BMT * CZ * 2 + 3 * 32768 + 256;
#if LF_TRI16_BF16
constexpr int F16_SMEM = F16_SMEM_BASE + 2 * CZ * 4;
#else
constexpr int F16_SMEM = F16_SMEM_BASE;
#endif
static_assert(F16_SMEM <= 232448, "triOutTrans90F16K shared memory over sm_90's 227 KB");
#ifndef LF_TRI90_F16_L2H
#define LF_TRI90_F16_L2H 1  // L2 evict_first on streaming X/Z/O + evict_last(0.5) on reused weights W/W1/W2 (0-BYTE exact)
#endif
#if LF_TRI90 && LF_TRI90_F16_L2H
T90_DEVI uint64_t f16_evict_first() { uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol; }
T90_DEVI uint64_t f16_evict_last05() { uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 0.5;\n" : "=l"(pol)); return pol; }
T90_DEVI void f16_tma3_h(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
T90_DEVI void f16_tma3s_h(const CUtensorMap* m, const void* src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif

template <class P, int TIK = TI, bool BF16 = false>
__global__ void __launch_bounds__(NTHR, 1) triOutTrans90F16K(const __grid_constant__ P p)
#if LF_OWN(2)
{
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, FEdgeParams>;
  constexpr int NHC = TIK / BH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: bf16 prod in Phase 1; f16 LN(z) in Phase 2
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                       // 64 KB: bf16 pair updated in-place in Phase 1, residual in Phase 2
  uint8_t* sW = sZ + BMT * CZ * 2;                          // 96 KB: 3 x 32 KB weight ring; epilogue TMA store uses [0..64KB]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW + 3 * 32768);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *p1Full = bars + 4, *p1Empty = bars + 7;
  uint64_t *wFull = bars + 10, *wEmpty = bars + 13;
  uint64_t *m1Done = bars + 16, *m2Done = bars + 17, *xRead = bars + 18;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
#if LF_TRI90_F16_L2H
  const uint64_t polF = f16_evict_first(), polL = f16_evict_last05();
#endif
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_TRI16_BF16
  uint2* sGiB = reinterpret_cast<uint2*>(bars + 32);
  uint2* sGoB = sGiB + CZ / 2;
  if constexpr (BF16) {
    if (tid < CZ / 2) {
      sGiB[tid] = make_uint2(pack_bf16(p.gi[2 * tid], p.gi[2 * tid + 1]), pack_bf16(p.bi[2 * tid], p.bi[2 * tid + 1]));
      sGoB[tid] = make_uint2(pack_bf16(p.go[2 * tid], p.go[2 * tid + 1]), pack_bf16(p.bo[2 * tid], p.bo[2 * tid + 1]));
    }
  }
#endif
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG); mbar_init(xRead, 1);
    mbar_init(zFull, 1); mbar_init(zEmpty, NCWG);
    for (int s = 0; s < 3; ++s) {
      mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG);
      mbar_init(wFull + s, 1);  mbar_init(wEmpty + s, 4 * NCWG);
    }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_oe); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
            for (int c = 0; c < NCWG; ++c) {
              uint64_t* ready = c ? xRead : xFull;
              mbar_expect(ready, 32768);
              for (int cb = 0; cb < 4; ++cb)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sX + c * 32768 + cb * 8192, &p.tm_xe, ready, j0, i0 + p.eh / 2 * c, 64 * cb, polF);
#else
              tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_xe, ready, j0, i0 + p.eh / 2 * c, 64 * cb);
#endif
            }
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
        for (int c = 0; c < NCWG; ++c) {
          uint64_t* ready = c ? xRead : xFull;
          mbar_expect(ready, 32768);
          for (int cb = 0; cb < 4; ++cb)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sX + c * 32768 + cb * 8192, &p.tm_x, ready, j0, i0 + c, 64 * cb, polF);
#else
              tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, ready, j0, i0 + c, 64 * cb);
#endif
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 65536);
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sZ + kc * CHUNK_BYTES, &p.tm_ze, zFull, 64 * kc, j0, i0, polF);
#else
              tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_ze, zFull, 64 * kc, j0, i0);
#endif
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0, polF);
#else
              tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
#endif
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(m2Done, (it - 1) & 1);
        // WIDE64 Phase 1: 4 x (32 KB W_og + 32 KB W_o) on 3-slot 32 KB ring -> halves WGMMA count (m64n64k16).
        for (int b = 0; b < 4; ++b) {
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, 64 * b, 0, polL);
#else
              tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, 64 * b, 0);
#endif
            ++p1c;
          }
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0, polL);
#else
              tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0);
#endif
            ++p1c;
          }
        }
        mbar_wait(m1Done, it & 1);
        for (int j = 0; j < NHC; ++j) {
          const uint32_t u = (uint32_t)it * NHC + (uint32_t)j;
          if (u > 0) mbar_wait(wEmpty + 0, (u - 1) & 1);
          mbar_expect(wFull + 0, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + kc * 8192, &p.tm_w1, wFull + 0, 64 * kc, 64 * j, 0, polL);
#else
              tma_load_3d(sW + kc * 8192, &p.tm_w1, wFull + 0, 64 * kc, 64 * j, 0);
#endif
          if (u > 0) mbar_wait(wEmpty + 1, (u - 1) & 1);
          mbar_expect(wFull + 1, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + 32768 + kc * 8192, &p.tm_w1, wFull + 1, 64 * kc, TIK + 64 * j, 0, polL);
#else
              tma_load_3d(sW + 32768 + kc * 8192, &p.tm_w1, wFull + 1, 64 * kc, TIK + 64 * j, 0);
#endif
          if (u > 0) mbar_wait(wEmpty + 2, (u - 1) & 1);
          mbar_expect(wFull + 2, 32768);
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + 65536, &p.tm_w2, wFull + 2, 64 * j, 0, 0, polL);
#else
              tma_load_3d(sW + 65536, &p.tm_w2, wFull + 2, 64 * j, 0, 0);
#endif
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  uint32_t p1c = 0;

  const bool idle = cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    bool isEdge = false;
    int i0, j0;
    if constexpr (EDGE) {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
      isEdge = at.edge; i0 = at.i0; j0 = at.j0;
    } else {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j);
      i0 = at.i0; j0 = at.j0;
    }
    // ---- Phase 1: 16-bit WIDE64 triOutG<0> (4 x m64n64k16, 0 C7517) + EARLY_X -> updates sZ in-place
#if LF_TRI16_BF16
    float sa_t = 0.f, sb_t = 0.f, sa2_t = 0.f, sb2_t = 0.f;
#endif
    {
      mbar_wait(cw ? xRead : xFull, t & 1);
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        const uint32_t col = (uint32_t)((2 * wiw + (m & 1)) * 16);
        const uint32_t offset = isEdge ? (uint32_t)(ch & 63) * 128u + col : swz128((uint32_t)(ch & 63), col);
        ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
      }
#if LF_TRI16_BF16
      if constexpr (BF16) { ln_regs_bf_smem(fx, smem_u32(sGoB), lane, p.eps); }
      else                { ln_regs_ldg(fx, p.go, p.bo, lane, p.eps); }
#else
      ln_regs_ldg(fx, p.go, p.bo, lane, p.eps);
#endif
      if (t > 0 && elect) {
        tma_wait_read0();
        mbar_arrive(m2Done);
      }
      mbar_wait(zFull, t & 1);
      uint32_t fz[KS][4];
#if LF_TRI16_BF16
      if constexpr (BF16) { ln_frag_bf_smem(fz, sZ_u, rho0, smem_u32(sGiB), lane, p.eps); }
      else                { ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps); }
#else
      ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);
#endif

#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        float ag[32], ap[32];
        const int sg = p1c % 3; const uint32_t ug = p1c / 3; ++p1c;
        mbar_wait(p1Full + sg, ug & 1);
        wgmma_fence();
#if LF_TRI16_BF16
        if constexpr (BF16) { chain64_bf<0, KS>(ag, fz, smem_desc(sW_u + sg * 32768)); }
        else                { chain64<0, KS>(ag, fz, smem_desc(sW_u + sg * 32768)); }
#else
        chain64<0, KS>(ag, fz, smem_desc(sW_u + sg * 32768));
#endif
        wgmma_commit();
        const int sp = p1c % 3; const uint32_t up = p1c / 3; ++p1c;
        mbar_wait(p1Full + sp, up & 1);
        wgmma_fence();
#if LF_TRI16_BF16
        if constexpr (BF16) { chain64_bf<0, KS>(ap, fx, smem_desc(sW_u + sp * 32768)); }
        else                { chain64<0, KS>(ap, fx, smem_desc(sW_u + sp * 32768)); }
#else
        chain64<0, KS>(ap, fx, smem_desc(sW_u + sp * 32768));
#endif
        wgmma_commit();
        uint32_t r[4][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldsm_x4(r[h], base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
        wgmma_wait1();
        fence_regs(ag);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sg);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sp);
#if LF_TRI16_BF16
        uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u;
#endif
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * ag[u], bfhi(r[h][j]) + ap[u + 1] * ag[u + 1]);
          }
#if LF_TRI16_BF16
          if constexpr (BF16) {
            a1 = t90_addbf2(a1, r[h][0]); a2 = t90_fmabf2(r[h][0], r[h][0], a2);
            a1 = t90_addbf2(a1, r[h][2]); a2 = t90_fmabf2(r[h][2], r[h][2], a2);
            b1 = t90_addbf2(b1, r[h][1]); b2 = t90_fmabf2(r[h][1], r[h][1], b2);
            b1 = t90_addbf2(b1, r[h][3]); b2 = t90_fmabf2(r[h][3], r[h][3], b2);
          }
#endif
          stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
#if LF_TRI16_BF16
        if constexpr (BF16) {
          sa_t  += bflo(a1) + bfhi(a1); sb_t  += bflo(b1) + bfhi(b1);
          sa2_t += bflo(a2) + bfhi(a2); sb2_t += bflo(b2) + bfhi(b2);
        }
#endif
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);

    // ---- Phase 2a: 16-lane half-warp LayerNorm(sZ) -> sX (BF16 uses Phase-1 stats + ldsm/stsm + Fable residual preload into out[128])
    float out[128];
    {
      constexpr int LANES = 16, ROWS = 2;
      if constexpr (BF16) {
#if LF_TRI16_BF16
        const int q = lane & 3;
        const float mA = quad_sum(sa_t) * (1.f / CZ), mB = quad_sum(sb_t) * (1.f / CZ);
        const float rA = rsqrtf_(fmaxf(0.f, quad_sum(sa2_t) * (1.f / CZ) - mA * mA) + p.eps);
        const float rB = rsqrtf_(fmaxf(0.f, quad_sum(sb2_t) * (1.f / CZ) - mB * mB) + p.eps);
        const uint32_t rA2 = pack_bf16(rA, rA), nA2 = pack_bf16(-mA * rA, -mA * rA);
        const uint32_t rB2 = pack_bf16(rB, rB), nB2 = pack_bf16(-mB * rB, -mB * rB);
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t off = (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128(row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2));
          uint32_t rv[4];
          ldsm_x4(rv, sZ_u + off);
          out[8 * ks + 0] = bflo(rv[0]); out[8 * ks + 1] = bfhi(rv[0]);
          out[8 * ks + 2] = bflo(rv[1]); out[8 * ks + 3] = bfhi(rv[1]);
          out[8 * ks + 4] = bflo(rv[2]); out[8 * ks + 5] = bfhi(rv[2]);
          out[8 * ks + 6] = bflo(rv[3]); out[8 * ks + 7] = bfhi(rv[3]);
          const int k0 = 8 * ks + q;
          const uint2 p0 = __ldg(p.gtb + k0);
          const uint2 p1 = __ldg(p.gtb + k0 + 4);
          rv[0] = t90_fmabf2(t90_fmabf2(rv[0], rA2, nA2), p0.x, p0.y);
          rv[1] = t90_fmabf2(t90_fmabf2(rv[1], rB2, nB2), p0.x, p0.y);
          rv[2] = t90_fmabf2(t90_fmabf2(rv[2], rA2, nA2), p1.x, p1.y);
          rv[3] = t90_fmabf2(t90_fmabf2(rv[3], rB2, nB2), p1.x, p1.y);
          stsm_x4(sX_u + off, rv[0], rv[1], rv[2], rv[3]);
        }
        fence_regs(out);
#endif
      } else {
        constexpr int CHANNELS = 16;
        float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
        for (int e = 0; e < CHANNELS; ++e) {
          const int c = 8 * (lane % LANES) + (e % 8) + (e / 8) * (8 * LANES);
          gm[e] = __ldg(p.gt + c); bt[e] = __ldg(p.bt + c);
        }
#pragma unroll
        for (int u4 = 0; u4 < 16; u4 += 4) {
          float v[4][8], s[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
            const int col = (lane % LANES) + (k / ROWS) * LANES;
            const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
            v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
            v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
            s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
          }
          s[0] += s[2]; s[1] += s[3];
#pragma unroll
          for (int o = 8; o; o >>= 1) {
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
            s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
          }
          float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            mean[k] = s[k & 1] * (1.f / CZ);
#pragma unroll
            for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
          }
          ss[0] += ss[2]; ss[1] += ss[3];
#pragma unroll
          for (int o = 8; o; o >>= 1) {
            ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
            ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
          }
          float r[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k & 1] * (1.f / CZ) + p.eps);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
            const int col = (lane % LANES) + (k / ROWS) * LANES;
            const int off = (k / ROWS) * 8;
            uint4 h;
            h.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
            h.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
            h.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
            h.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
            sts128(sX_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)), h);
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
#if LF_TRI16_BF16
    if constexpr (BF16) { if (elect) mbar_arrive(zEmpty); }
#endif

    // ---- Phase 2b: 16-bit SwiGLU W1a/W1b/W2 + residual add from sZ -> sW -> TMA store
    // Uses SD=0 ("=f") on W1a/W1b and peeled j=0 on W2 -> zero non-wgmma accumulator defs (0 C7515/C7511).
    {
      auto step = [&](int j, bool first) {
        const uint32_t u = (uint32_t)t * NHC + (uint32_t)j;
        float a[32], b[32];
        // Alternate the two warpgroups' up projections (H100A e80f5de) so SiLU+pack overlaps the peer's MMAs.
        if (cw || !first) named_bar_sync(4 + cw, 256);
        mbar_wait(wFull + 0, u & 1);
        wgmma_fence();
#if LF_TRI16_BF16
        if constexpr (BF16) { chainSS0_bf(a, dxa, smem_desc(sW_u)); }
        else                { chainSS0(a, dxa, smem_desc(sW_u)); }
#else
        chainSS0(a, dxa, smem_desc(sW_u));
#endif
        wgmma_commit();
        if (!first) {
          wgmma_wait1();                                   // W2[j-1] retired while W1a[j] runs -> overlap W2[j] TMA with W1a+W1b!
          __syncwarp();
          if (lane == 0) mbar_arrive(wEmpty + 2);
        }
        mbar_wait(wFull + 1, u & 1);
        wgmma_fence();
#if LF_TRI16_BF16
        if constexpr (BF16) { chainSS0_bf(b, dxa, smem_desc(sW_u + 32768)); }
        else                { chainSS0(b, dxa, smem_desc(sW_u + 32768)); }
#else
        chainSS0(b, dxa, smem_desc(sW_u + 32768));
#endif
        wgmma_commit();
        if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(5 - cw) : "memory");
        wgmma_wait1();
        fence_regs(a);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + 0);
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = silu(a[e]);    // overlap 32 MUFU tanhf_ ops under W1b[j] with 0 extra regs!
        wgmma_wait0();
        fence_regs(b);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(wEmpty + 1);
          if (j == NHC - 1) mbar_arrive(xEmpty);           // sX dead -> prefetch next tile's prod under last W2 & epilogue!
        }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
#if LF_TRI16_BF16
          if constexpr (BF16) {
            hf[s][0] = pack_bf16(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = pack_bf16(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = pack_bf16(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = pack_bf16(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
          } else {
            hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
          }
#else
          hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
#endif
        }
        mbar_wait(wFull + 2, u & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc(sW_u + 65536);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
#if LF_TRI16_BF16
          if constexpr (BF16) {
            mma256r_bf_sd<0, 1>(out, hf[0], lo, hi);
            mma256r_bf_sd<32, 1>(out, hf[1], lo, hi);
            mma256r_bf_sd<64, 1>(out, hf[2], lo, hi);
            mma256r_bf_sd<96, 1>(out, hf[3], lo, hi);
          } else {
            if (first) { mma256r_sd<0, 0>(out, hf[0], lo, hi); } else { mma256r_sd<0, 1>(out, hf[0], lo, hi); }
            mma256r<32>(out, hf[1], lo, hi);
            mma256r<64>(out, hf[2], lo, hi);
            mma256r<96>(out, hf[3], lo, hi);
          }
#else
          if (first) { mma256r_sd<0, 0>(out, hf[0], lo, hi); } else { mma256r_sd<0, 1>(out, hf[0], lo, hi); }
          mma256r<32>(out, hf[1], lo, hi);
          mma256r<64>(out, hf[2], lo, hi);
          mma256r<96>(out, hf[3], lo, hi);
#endif
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
      };
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step(j, false);
      wgmma_wait0();
      fence_regs(out);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + 2);
      named_bar_sync(3, 256);
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#if LF_TRI16_BF16
      if constexpr (BF16) {
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
          const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
          stsm_x4(sW_u + off,
                  pack_bf16(out[8 * h + 0], out[8 * h + 1]),
                  pack_bf16(out[8 * h + 2], out[8 * h + 3]),
                  pack_bf16(out[8 * h + 4], out[8 * h + 5]),
                  pack_bf16(out[8 * h + 6], out[8 * h + 7]));
        }
      } else
#endif
      {
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
          const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
          uint32_t r[4];
          ldsm_x4(r, sZ_u + off);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j], bfhi(r[j]) + out[8 * h + 2 * j + 1]);
          stsm_x4(sW_u + off, r[0], r[1], r[2], r[3]);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        if constexpr (!BF16) mbar_arrive(zEmpty);
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + p.eh / 2 * cw, polF);
#else
            tma_store_3d(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + p.eh / 2 * cw);
#endif
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw, polF);
#else
            tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
#endif
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw, polF);
#else
            tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
#endif
        }
        tma_commit();
      }
    }
  }
  if (idle) {
    if (mine > 0 && elect) { tma_wait_read0(); mbar_arrive(m2Done); }
#pragma unroll 1
    for (int b = 0; b < 8; ++b, ++p1c) { mbar_wait(p1Full + p1c % 3, (p1c / 3) & 1); __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + p1c % 3); }
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);
#pragma unroll 1
    for (int j = 0; j < NHC; ++j) {
      const uint32_t u = (uint32_t)mine * NHC + (uint32_t)j;
      named_bar_sync(5, 256);
      mbar_wait(wFull + 0, u & 1);
      __syncwarp();
      if (lane == 0 && j) mbar_arrive(wEmpty + 2);
      mbar_wait(wFull + 1, u & 1);
      if (j + 1 < NHC) asm volatile("barrier.cta.arrive 4, 256;" ::: "memory");
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + 0); mbar_arrive(wEmpty + 1); }
      mbar_wait(wFull + 2, u & 1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + 2);
    named_bar_sync(3, 256);
    if (elect) mbar_arrive(zEmpty);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#if LF_EF2_HACC
struct FParamsH : FParams { alignas(64) unsigned* ovf; };
struct FEdgeParamsH : FEdgeParams { alignas(64) unsigned* ovf; };
template <class P, int TIK = TI>
__global__ void __launch_bounds__(NTHR, 1) triOutTrans90F16HK(const __grid_constant__ P p)
#if LF_OWN(2)
{
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, FEdgeParamsH>;
  constexpr int NHC = TIK / BH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 64 KB: bf16 prod in Phase 1; f16 LN(z) in Phase 2
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                       // 64 KB: bf16 pair updated in-place in Phase 1, residual in Phase 2
  uint8_t* sW = sZ + BMT * CZ * 2;                          // 96 KB: 3 x 32 KB weight ring; epilogue TMA store uses [0..64KB]
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW + 3 * 32768);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *p1Full = bars + 4, *p1Empty = bars + 7;
  uint64_t *wFull = bars + 10, *wEmpty = bars + 13;
  uint64_t *m1Done = bars + 16, *m2Done = bars + 17, *xRead = bars + 18;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
#if LF_TRI90_F16_L2H
  const uint64_t polF = f16_evict_first(), polL = f16_evict_last05();
#endif
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG); mbar_init(xRead, 1);
    mbar_init(zFull, 1); mbar_init(zEmpty, NCWG);
    for (int s = 0; s < 3; ++s) {
      mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG);
      mbar_init(wFull + s, 1);  mbar_init(wEmpty + s, 4 * NCWG);
    }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_oe); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
            for (int c = 0; c < NCWG; ++c) {
              uint64_t* ready = c ? xRead : xFull;
              mbar_expect(ready, 32768);
              for (int cb = 0; cb < 4; ++cb)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sX + c * 32768 + cb * 8192, &p.tm_xe, ready, j0, i0 + p.eh / 2 * c, 64 * cb, polF);
#else
              tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_xe, ready, j0, i0 + p.eh / 2 * c, 64 * cb);
#endif
            }
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
        for (int c = 0; c < NCWG; ++c) {
          uint64_t* ready = c ? xRead : xFull;
          mbar_expect(ready, 32768);
          for (int cb = 0; cb < 4; ++cb)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sX + c * 32768 + cb * 8192, &p.tm_x, ready, j0, i0 + c, 64 * cb, polF);
#else
              tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, ready, j0, i0 + c, 64 * cb);
#endif
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 65536);
        if constexpr (EDGE) {
          const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
          if (at.edge) {
            const int i0 = at.i0, j0 = at.j0;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sZ + kc * CHUNK_BYTES, &p.tm_ze, zFull, 64 * kc, j0, i0, polF);
#else
              tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_ze, zFull, 64 * kc, j0, i0);
#endif
            continue;
          }
        }
        const TileAt whole = tileAt(tile, p.half0, p.tiles_j);
        const int i0 = whole.i0, j0 = whole.j0;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0, polF);
#else
              tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
#endif
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(m2Done, (it - 1) & 1);
        // WIDE64 Phase 1: 4 x (32 KB W_og + 32 KB W_o) on 3-slot 32 KB ring -> halves WGMMA count (m64n64k16).
        for (int b = 0; b < 4; ++b) {
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, 64 * b, 0, polL);
#else
              tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, 64 * b, 0);
#endif
            ++p1c;
          }
          {
            const int s = p1c % 3; const uint32_t u = p1c / 3;
            if (u > 0) mbar_wait(p1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(p1Full + s, 32768);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0, polL);
#else
              tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, CZ + 64 * b, 0);
#endif
            ++p1c;
          }
        }
        mbar_wait(m1Done, it & 1);
        for (int j = 0; j < NHC; ++j) {
          const uint32_t u = (uint32_t)it * NHC + (uint32_t)j;
          if (u > 0) mbar_wait(wEmpty + 0, (u - 1) & 1);
          mbar_expect(wFull + 0, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + kc * 8192, &p.tm_w1, wFull + 0, 64 * kc, 64 * j, 0, polL);
#else
              tma_load_3d(sW + kc * 8192, &p.tm_w1, wFull + 0, 64 * kc, 64 * j, 0);
#endif
          if (u > 0) mbar_wait(wEmpty + 1, (u - 1) & 1);
          mbar_expect(wFull + 1, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + 32768 + kc * 8192, &p.tm_w1, wFull + 1, 64 * kc, TIK + 64 * j, 0, polL);
#else
              tma_load_3d(sW + 32768 + kc * 8192, &p.tm_w1, wFull + 1, 64 * kc, TIK + 64 * j, 0);
#endif
          if (u > 0) mbar_wait(wEmpty + 2, (u - 1) & 1);
          mbar_expect(wFull + 2, 32768);
#if LF_TRI90_F16_L2H
              f16_tma3_h(sW + 65536, &p.tm_w2, wFull + 2, 64 * j, 0, 0, polL);
#else
              tma_load_3d(sW + 65536, &p.tm_w2, wFull + 2, 64 * j, 0, 0);
#endif
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  uint32_t p1c = 0;

  const bool idle = cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    uint32_t bad = 0;
    bool isEdge = false;
    int i0, j0;
    if constexpr (EDGE) {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
      isEdge = at.edge; i0 = at.i0; j0 = at.j0;
    } else {
      const TileAt at = tileAt(tile, p.half0, p.tiles_j);
      i0 = at.i0; j0 = at.j0;
    }
    // ---- Phase 1: 16-bit WIDE64 triOutG<0> (4 x m64n64k16, 0 C7517) + EARLY_X -> updates sZ in-place
    {
      mbar_wait(cw ? xRead : xFull, t & 1);
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        const uint32_t col = (uint32_t)((2 * wiw + (m & 1)) * 16);
        const uint32_t offset = isEdge ? (uint32_t)(ch & 63) * 128u + col : swz128((uint32_t)(ch & 63), col);
        ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
      }
      ln_regs_ldg(fx, p.go, p.bo, lane, p.eps);
      if (t > 0 && elect) {
        tma_wait_read0();
        mbar_arrive(m2Done);
      }
      mbar_wait(zFull, t & 1);
      uint32_t fz[KS][4];
      ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);

#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t ag[16], ap[16];
        const int sg = p1c % 3; const uint32_t ug = p1c / 3; ++p1c;
        mbar_wait(p1Full + sg, ug & 1);
        wgmma_fence();
        chain64H<0, KS>(ag, fz, smem_desc(sW_u + sg * 32768));
        wgmma_commit();
        const int sp = p1c % 3; const uint32_t up = p1c / 3; ++p1c;
        mbar_wait(p1Full + sp, up & 1);
        wgmma_fence();
        chain64H<0, KS>(ap, fx, smem_desc(sW_u + sp * 32768));
        wgmma_commit();
        uint32_t r[4][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldsm_x4(r[h], base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))));
        wgmma_wait1();
        fence_regs(ag);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sg);
        float act[32];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          // A finite sigmoid can hide an overflowing half sum.
          bad |= (ag[e] & 0x7c007c00u) + 0x04000400u;
          const float2 gv = h2f2(ag[e]);
          act[2 * e + 0] = fmaf(0.5f, tanhf_(gv.x * 0.5f), 0.5f);
          act[2 * e + 1] = fmaf(0.5f, tanhf_(gv.y * 0.5f), 0.5f);
        }
        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sp);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            bad |= (ap[4 * h + j] & 0x7c007c00u) + 0x04000400u;
            const float2 pv = h2f2(ap[4 * h + j]);
            r[h][j] = pack_bf16(bflo(r[h][j]) + pv.x * act[u], bfhi(r[h][j]) + pv.y * act[u + 1]);
          }
          stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);

    // ---- Phase 2a: 16-lane half-warp LayerNorm(sZ) -> f16 sX (exact reduction order, half the shuffles!)
    {
      constexpr int LANES = 16, ROWS = 2, CHANNELS = 16;
      float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
      for (int e = 0; e < CHANNELS; ++e) {
        const int c = 8 * (lane % LANES) + (e % 8) + (e / 8) * (8 * LANES);
        gm[e] = __ldg(p.gt + c); bt[e] = __ldg(p.bt + c);
      }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
        s[0] += s[2]; s[1] += s[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
          s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k & 1] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
        ss[0] += ss[2]; ss[1] += ss[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
          ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k & 1] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const int off = (k / ROWS) * 8;
          uint4 h;
          h.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
          h.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
          h.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
          h.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
          sts128(sX_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)), h);
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    // ---- Phase 2b: 16-bit SwiGLU W1a/W1b/W2 + residual add from sZ -> sW -> TMA store
    // Uses SD=0 ("=f") on W1a/W1b and peeled j=0 on W2 -> zero non-wgmma accumulator defs (0 C7515/C7511).
    {
      uint32_t out[64];
      auto step = [&](int j, bool first) {
        const uint32_t u = (uint32_t)t * NHC + (uint32_t)j;
        uint32_t a[16], b[16];
        if (cw || !first) named_bar_sync(4 + cw, 256);
        mbar_wait(wFull + 0, u & 1);
        wgmma_fence();
        chainSS0H(a, dxa, smem_desc(sW_u));
        wgmma_commit();
        if (!first) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) mbar_arrive(wEmpty + 2);
        }
        mbar_wait(wFull + 1, u & 1);
        wgmma_fence();
        chainSS0H(b, dxa, smem_desc(sW_u + 32768));
        wgmma_commit();
        if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(5 - cw) : "memory");
        wgmma_wait1();
        fence_regs(a);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + 0);
        float aS[32];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const float2 av = h2f2(a[e]);
          aS[2 * e + 0] = silu(av.x);
          aS[2 * e + 1] = silu(av.y);
        }
        wgmma_wait0();
        fence_regs(b);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(wEmpty + 1);
          if (j == NHC - 1) mbar_arrive(xEmpty);
        }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 b0l = h2f2(b[2 * c0 + 0]), b0h = h2f2(b[2 * c0 + 1]);
          const float2 b1l = h2f2(b[2 * c1 + 0]), b1h = h2f2(b[2 * c1 + 1]);
          hf[s][0] = pack_h2(aS[4 * c0 + 0] * b0l.x, aS[4 * c0 + 1] * b0l.y);
          hf[s][1] = pack_h2(aS[4 * c0 + 2] * b0h.x, aS[4 * c0 + 3] * b0h.y);
          hf[s][2] = pack_h2(aS[4 * c1 + 0] * b1l.x, aS[4 * c1 + 1] * b1l.y);
          hf[s][3] = pack_h2(aS[4 * c1 + 2] * b1h.x, aS[4 * c1 + 3] * b1h.y);
        }
        mbar_wait(wFull + 2, u & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc(sW_u + 65536);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if (first) { mma256rH_sd<0, 0>(out, hf[0], lo, hi); } else { mma256rH_sd<0, 1>(out, hf[0], lo, hi); }
          mma256rH_sd<32, 1>(out, hf[1], lo, hi);
          mma256rH_sd<64, 1>(out, hf[2], lo, hi);
          mma256rH_sd<96, 1>(out, hf[3], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
      };
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step(j, false);
      wgmma_wait0();
      fence_regs(out);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + 2);
      named_bar_sync(3, 256);
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
        const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
        uint32_t r[4];
        ldsm_x4(r, sZ_u + off);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          bad |= (out[4 * h + j] & 0x7c007c00u) + 0x04000400u;
          const float2 ov = h2f2(out[4 * h + j]);
          r[j] = pack_bf16(bflo(r[j]) + ov.x, bfhi(r[j]) + ov.y);
        }
        stsm_x4(sW_u + off, r[0], r[1], r[2], r[3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        mbar_arrive(zEmpty);
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + p.eh / 2 * cw, polF);
#else
            tma_store_3d(&p.tm_oe, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + p.eh / 2 * cw);
#endif
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw, polF);
#else
            tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
#endif
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl)
#if LF_TRI90_F16_L2H
            f16_tma3s_h(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw, polF);
#else
            tma_store_3d(&p.tm_o, sW + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
#endif
        }
        tma_commit();
      }
      if (__any_sync(0xffffffffu, (bad & 0x80008000u) != 0) && lane == 0 && p.ovf) atomicOr(p.ovf, 1u);
    }
  }
  if (idle) {
    if (mine > 0 && elect) { tma_wait_read0(); mbar_arrive(m2Done); }
#pragma unroll 1
    for (int b = 0; b < 8; ++b, ++p1c) { mbar_wait(p1Full + p1c % 3, (p1c / 3) & 1); __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + p1c % 3); }
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);
#pragma unroll 1
    for (int j = 0; j < NHC; ++j) {
      const uint32_t u = (uint32_t)mine * NHC + (uint32_t)j;
      named_bar_sync(5, 256);
      mbar_wait(wFull + 0, u & 1);
      __syncwarp();
      if (lane == 0 && j) mbar_arrive(wEmpty + 2);
      mbar_wait(wFull + 1, u & 1);
      if (j + 1 < NHC) asm volatile("barrier.cta.arrive 4, 256;" ::: "memory");
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + 0); mbar_arrive(wEmpty + 1); }
      mbar_wait(wFull + 2, u & 1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + 2);
    named_bar_sync(3, 256);
    if (elect) mbar_arrive(zEmpty);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif


#if LF_EF2_HACC && defined(LF_EF2_MAIN_TU)
inline unsigned* ef2HaccOvf() {
  if (!approxAllowed(2)) return nullptr;
#if LF_EF2_TRANS12
  if (ef2tr12::OVF_OFF) return nullptr;
  unsigned* d = ef2tr12::ovfDev();
  if (d) ef2tr12::OVF_USED = true;
  return d;
#else
  return nullptr;
#endif
}
#endif
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
__global__ void f16PackGBK(const float* __restrict__ g, const float* __restrict__ b, uint2* __restrict__ out)
#if LF_OWN(0)
{
  const int tid = (int)threadIdx.x;
  if (tid < CZ / 2) {
    const __nv_bfloat162 g2 = __floats2bfloat162_rn(g[2 * tid], g[2 * tid + 1]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(b[2 * tid], b[2 * tid + 1]);
    out[tid] = make_uint2(*reinterpret_cast<const uint32_t*>(&g2), *reinterpret_cast<const uint32_t*>(&b2));
  }
}
#else
;
#endif
inline const uint2* getCachedGB(const float* g, const float* b) {
  static LF_TLS std::map<std::pair<const float*, const float*>, uint2*> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second) cudaFree(kv.second);
    cache.clear();
  }), true);
  (void)hook;
  auto& d = cache[{g, b}];
  if (!d) {
    CK(cudaMalloc(&d, (size_t)(CZ / 2) * sizeof(uint2)));
    f16PackGBK<<<1, CZ / 2, 0, STREAM>>>(g, b, d);
  }
  return d;
}
#endif
LF_ONCE_EF2T bool triOutTrans16(const __nv_bfloat16* prod, float* pair, int L, int Lp,
                          const std::string& TriN, const std::string& TransN, int TI_in = tri90::TI)
#if LF_BODY_EF2T
{
  static const bool enabled = true;
  if (!(enabled && PAIR16 && hopperKernels() && use(L) && (TI_in == tri90::TI || TI_in == 512))) return false;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int f_tiles = (int)((gd.nr + BI - 1) / BI) * tiles_j;
  const int sms = smCount();
  const int eh = edgeRows(L, Lp);
  const int edge_body = ((L + 1) / 2) * (L / BJ);
  const int edge_tiles = eh ? edge_body + (L + eh - 1) / eh : f_tiles;
  const bool useEdge = gd.nc != 64 && eh && wavesOf(edge_tiles, sms) < wavesOf(f_tiles, sms);
  const TriOutW& ow = getTriOutW(TriN, false);
  const TransW& tw = getTransW(TransN, TI_in, false);
  using tc5a::map3;
#if LF_EF2_HACC && defined(LF_EF2_MAIN_TU)
  unsigned* const haccOvf = (TI_in == tri90::TI) ? ef2HaccOvf() : nullptr;
#else
  unsigned* const haccOvf = nullptr;
#endif
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
  const bool useBf16 = (TI_in == tri90::TI) && approxAllowed(2) && !haccOvf;
#else
  const bool useBf16 = false;
#endif
  auto fillBase = [&](FParams& p) {
    p.tm_x  = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z  = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI},
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    if (useBf16) {
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
      p.tm_w  = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, getCachedBF16(ow.wp, (size_t)2 * CZ * CZ), {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, getCachedBF16(tw.w1, (size_t)2 * TI_in * CZ), {(uint64_t)CZ, (uint64_t)2 * TI_in, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI_in * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, getCachedBF16(tw.w2, (size_t)CZ * TI_in), {(uint64_t)TI_in, (uint64_t)CZ, 1}, {(uint64_t)TI_in * 2, (uint64_t)CZ * TI_in * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#endif
    } else {
      p.tm_w  = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ow.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w1, {(uint64_t)CZ, (uint64_t)2 * TI_in, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI_in * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w2, {(uint64_t)TI_in, (uint64_t)CZ, 1}, {(uint64_t)TI_in * 2, (uint64_t)CZ * TI_in * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.tm_o  = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = TRI90_F(TriN + "leftNormInputScale");     p.bi = TRI90_F(TriN + "leftNormInputOffset");
    p.go = TRI90_F(TriN + "centerNormScale");        p.bo = TRI90_F(TriN + "centerNormOffset");
    p.gt = TRI90_F(TransN + "inputLayerNormScale");  p.bt = TRI90_F(TransN + "inputLayerNormOffset");
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
    p.gtb = useBf16 ? getCachedGB(p.gt, p.bt) : nullptr;
#endif
    p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.eps = 1e-5f;
  };
  if (useEdge) {
    FEdgeParams p{};
    fillBase(p);
    p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, (uint32_t)(128 / eh), (uint32_t)eh},
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_oe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, (uint32_t)(128 / eh), (uint32_t)eh / 2}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tiles_j = L / BJ; p.body_tiles = edge_body; p.eh = eh; p.num_tiles = halveLast(edge_tiles, sms, p.half0);
    if (TI_in == 512) {
#ifndef LF_EF2_BUILD
      static bool a5 = false; if (!a5) { smemAttrNamed((triOutTrans90F16K<FEdgeParams, 512, false>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16K<e,512>"); a5 = true; }
      triOutTrans90F16K<FEdgeParams, 512, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(p);
      return true;
#else
      return false;
#endif
    }
#if LF_EF2_HACC && defined(LF_EF2_MAIN_TU)
    if (haccOvf) {
      FEdgeParamsH ph{}; static_cast<FEdgeParams&>(ph) = p; ph.ovf = haccOvf;
      static LF_TLS bool a1H = false; if (!a1H) { smemAttrNamed((triOutTrans90F16HK<FEdgeParamsH, tri90::TI>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16HK<e>"); a1H = true; }
      triOutTrans90F16HK<FEdgeParamsH, tri90::TI><<<(unsigned)std::min(ph.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(ph);
      return true;
    }
#endif
    if (useBf16) {
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
      static bool a1b = false; if (!a1b) { smemAttrNamed((triOutTrans90F16K<FEdgeParams, tri90::TI, true>), (size_t)F16_SMEM, "tri90::triOutTrans90F16K<e,bf16>"); a1b = true; }
      triOutTrans90F16K<FEdgeParams, tri90::TI, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM, STREAM>>>(p);
#endif
    } else {
      static bool a1 = false; if (!a1) { smemAttrNamed((triOutTrans90F16K<FEdgeParams, tri90::TI, false>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16K<e>"); a1 = true; }
      triOutTrans90F16K<FEdgeParams, tri90::TI, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(p);
    }
    return true;
  }
  FParams p{};
  fillBase(p);
  p.tiles_j = tiles_j; p.num_tiles = halveLast(f_tiles, sms, p.half0);
  if (TI_in == 512) {
#ifndef LF_EF2_BUILD
    static bool a5 = false; if (!a5) { smemAttrNamed((triOutTrans90F16K<FParams, 512, false>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16K<512>"); a5 = true; }
    triOutTrans90F16K<FParams, 512, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(p);
    return true;
#else
    return false;
#endif
  }
#if LF_EF2_HACC && defined(LF_EF2_MAIN_TU)
  if (haccOvf) {
    FParamsH ph{}; static_cast<FParams&>(ph) = p; ph.ovf = haccOvf;
    static LF_TLS bool a1H = false; if (!a1H) { smemAttrNamed((triOutTrans90F16HK<FParamsH, tri90::TI>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16HK"); a1H = true; }
    triOutTrans90F16HK<FParamsH, tri90::TI><<<(unsigned)std::min(ph.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(ph);
    return true;
  }
#endif
  if (useBf16) {
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
    static bool a1b = false; if (!a1b) { smemAttrNamed((triOutTrans90F16K<FParams, tri90::TI, true>), (size_t)F16_SMEM, "tri90::triOutTrans90F16K<bf16>"); a1b = true; }
    triOutTrans90F16K<FParams, tri90::TI, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM, STREAM>>>(p);
#endif
  } else {
    static bool a1 = false; if (!a1) { smemAttrNamed((triOutTrans90F16K<FParams, tri90::TI, false>), (size_t)F16_SMEM_BASE, "tri90::triOutTrans90F16K"); a1 = true; }
    triOutTrans90F16K<FParams, tri90::TI, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F16_SMEM_BASE, STREAM>>>(p);
  }
  return true;
}
#else
;
#endif
#if LF_EF2_OUTIN16 && defined(LF_EF2_MAIN_TU)
// Zero trailing rows [L, Lp) of all 2*CZ BF16 planes once per trunkBlocks call so padded contractions read clean zeros.
inline void zeroPlane16(__nv_bfloat16* ab, int L, int Lp) {
  if (Lp <= L) return;
  const size_t rowBytes = (size_t)Lp * sizeof(__nv_bfloat16);
  const size_t planeBytes = (size_t)Lp * rowBytes;
  const size_t tailBytes = (size_t)(Lp - L) * rowBytes;
  CK(cudaMemset2DAsync(reinterpret_cast<uint8_t*>(ab) + (size_t)L * rowBytes, planeBytes, 0, tailBytes, (size_t)2 * CZ, STREAM));
}
inline bool triOutIn16(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab, int L, int Lp,
                       const std::string& OutN, const std::string& InN) {
  if (!(PAIR16 && tri90::use(L) && smCount() >= 114)) return false;
  static LF_TLS const bool oi16Hook = (FORGET_HOOKS.push_back([] { tu_triOutIn16Forget(); }), true);
  (void)oi16Hook;
  const TriOutW& ow = getTriOutW(OutN, false);
  half* wIn = getTriInW16(InN);
#if LF_EF2_HACC && defined(LF_EF2_MAIN_TU)
  if (unsigned* ovf = ef2HaccOvf()) {
    tu_triOutIn16LaunchHacc(prod, pair, ab, ow.wp, wIn,
                            TRI90_F(OutN + "leftNormInputScale"), TRI90_F(OutN + "leftNormInputOffset"),
                            TRI90_F(OutN + "centerNormScale"), TRI90_F(OutN + "centerNormOffset"),
                            TRI90_F(InN + "leftNormInputScale"), TRI90_F(InN + "leftNormInputOffset"),
                            L, Lp, smCount(), STREAM, ovf);
    return true;
  }
#endif
  tu_triOutIn16Launch(prod, pair, ab, ow.wp, wIn,
                      TRI90_F(OutN + "leftNormInputScale"), TRI90_F(OutN + "leftNormInputOffset"),
                      TRI90_F(OutN + "centerNormScale"), TRI90_F(OutN + "centerNormOffset"),
                      TRI90_F(InN + "leftNormInputScale"), TRI90_F(InN + "leftNormInputOffset"),
                      L, Lp, smCount(), STREAM, 0, approxAllowed(2));
  return true;
}
#endif
#endif

}  // namespace tri90
