// 16-bit bit-exact fused outgoing triangle output (triOutG90K<0>) + incoming triangle input (triIn90K) on Hopper (sm_90a).
// Consumes transposed outgoing BF16 contraction Q[c][j][i] = P_out[c][i][j] and transposed BF16 pair[j][i][c], updates
// pair in sZ + TMA-stores back to DRAM, then immediately computes incoming triIn from sZ already in SMEM (zero incoming
// pair DRAM reads, zero FP8, f32 sums, SHA-256 bit-exact with triOutG90K<0> + triIn90K).
//
// SMEM layout (229,632 B <= 232,448 B on sm_90):
//   [  0.. 64 KB) : sZ      (Phase 1)  <->  sW128[0] (Phase 2: h=2, 5 -> zFree prefetches tile t+1's sZ)
//   [ 64..128 KB) : sX      (Phase 1, freed via xReadDone before b=0) <-> sW128[1] (Phase 2: h=0, 3, 6 -> xFree prefetches sX)
//   [128..192 KB) : sW[0,1] (Phase 1: 3x32 KB paired W_og+W_o) <-> sW128[2] (Phase 2: h=1, 4, 7 -> w2Empty[2] prefetches W_out)
//   [192..224 KB) : sW[2]   (Phase 1)  <->  sStage   (Phase 2: 2 WGs x 2 x 8 KB for 64-ch x 64-tok bf16 TMA stores)
//   [224..224.25) : bars (20 mbarriers = 160 B <= 256 B)
#define LF_EF2_BUILD 1
#define LF_TRI90_KERNELS_ONLY 1
#include "../../af3/src/tu_common.cuh"
#include <array>
#include <map>
#include <cuda_fp8.h>
#include "trioutin16.h"
#include "triin90.cuh"
#include "live256_gran.h"

namespace tri90 {
#if LF_EF2_OUTIN16
#ifndef LF_EF2_HOPPER_WAVE_GEN
#define LF_EF2_HOPPER_WAVE_GEN 0
#endif
#ifndef LF_EF2_TRIOUTIN16_OPT
#define LF_EF2_TRIOUTIN16_OPT 1
#endif
#ifndef LF_OI16_OPT
#define LF_OI16_OPT 1
#endif
#ifndef LF_OI16_BF16
#define LF_OI16_BF16 1   // native bf16x2 LN (fma.rn.bf16x2) + wgmma.f32.bf16.bf16 + SMEM bf16x2 sGiB/sGoB
#endif
#ifndef LF_OI16_L2H
#define LF_OI16_L2H 1    // L2 evict_first on streaming X/Z/ZO/AB + evict_last(0.5) on reused weights wOut/wIn
#endif
#ifndef LF_OI16_BFSTATS
#define LF_OI16_BFSTATS 1 // packed bf16x2 sum/sum2 stats in LN
#endif
#if LF_OI16_OPT != 0 && LF_OI16_OPT != 1
#error "LF_OI16_OPT must be 0 or 1"
#endif
// The wide P1 uses float accumulators only. Keep the narrow producer,
// consumer and both host tensor maps together for mixed HACC builds.
#define LF_OI16_ACTIVE (LF_OI16_OPT && !LF_EF2_HACC)
#if LF_EF2_TRIOUTIN16_OPT != 0 && LF_EF2_TRIOUTIN16_OPT != 1
#error "LF_EF2_TRIOUTIN16_OPT must be 0 or 1"
#endif

#if LF_TRI90
#if LF_EF2_TRIOUTIN16_OPT
// Forces ptxas to schedule all 16 MUFU.TANH ops in Phase 1 before wgmma.wait_group.sync.aligned 0.
// zero_u MUST be guaranteed 0 at runtime (p.num_tiles < 0 inside tile loop); wait_group is unconditional.
T90_DEVI void oi16_wgmma_wait0_after16(const float (&a)[16], uint32_t zero_u) {
  uint32_t x = __float_as_uint(a[0]);
#pragma unroll
  for (int e = 1; e < 16; ++e) x ^= __float_as_uint(a[e]);
  asm volatile(
    "{\n"
    "  .reg .b32 t;\n"
    "  .reg .pred p;\n"
    "  and.b32 t, %0, %1;\n"
    "  setp.ne.u32 p, t, 0;\n"
    "  @!p bra $L_oi16_wait_%=;\n"
    "  nanosleep.u32 0;\n"
    "$L_oi16_wait_%=:\n"
    "  wgmma.wait_group.sync.aligned 0;\n"
    "}\n"
    :: "r"(x), "r"(zero_u) : "memory");
}
T90_DEVI void oi16_wgmma_wait0_after32(const float (&a)[32], uint32_t zero_u) {
  uint32_t x = __float_as_uint(a[0]);
#pragma unroll
  for (int e = 1; e < 32; ++e) x ^= __float_as_uint(a[e]);
  asm volatile(
    "{\n"
    "  .reg .b32 t;\n"
    "  .reg .pred p;\n"
    "  and.b32 t, %0, %1;\n"
    "  setp.ne.u32 p, t, 0;\n"
    "  @!p bra $L_oi16_wait32_%=;\n"
    "  nanosleep.u32 0;\n"
    "$L_oi16_wait32_%=:\n"
    "  wgmma.wait_group.sync.aligned 0;\n"
    "}\n"
    :: "r"(x), "r"(zero_u) : "memory");
}
#endif
T90_DEVI void oi16_ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
template <int OFF, int SD = 1>
T90_DEVI void oi16_mma32(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
#if LF_OI16_BF16
template <int OFF, int SD = 1>
T90_DEVI void oi16_mma128bf(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... I>
T90_DEVI void oi16_chain128bf(float (&acc)[64], const uint32_t (&f)[KS][4], uint64_t d, std::integer_sequence<int, I...>) {
  (oi16_mma128bf<(I >> 2) * 16384 + (I & 3) * 32, I ? 1 : 0>(acc, f[I], (uint32_t)d, (uint32_t)(d >> 32)), ...);
}
T90_DEVI uint32_t oi16_bf2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI uint32_t oi16_fmabf2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
T90_DEVI uint32_t oi16_addbf2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
T90_DEVI uint2 oi16_lds_u2(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
#endif
#if LF_OI16_L2H
T90_DEVI uint64_t oi16_evict_first() { uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol; }
T90_DEVI uint64_t oi16_evict_last05() { uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 0.5;\n" : "=l"(pol)); return pol; }
T90_DEVI void oi16_tma3_h(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
T90_DEVI void oi16_tma3s_h(const CUtensorMap* m, const void* src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif
template <int... Is>
T90_DEVI void oi16_chain32_(float (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (oi16_mma32<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void oi16_chain32(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t desc) {
  oi16_chain32_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS>{});
}


#if LF_EF2_HACC
template <int OFF, int SD = 1>
T90_DEVI void oi16_mma32H(uint32_t (&d)[8], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... Is>
T90_DEVI void oi16_chain32H_(uint32_t (&acc)[8], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (oi16_mma32H<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void oi16_chain32H(uint32_t (&acc)[8], const uint32_t (&f)[KS][4], uint64_t desc) {
  oi16_chain32H_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS>{});
}
#endif

#if LF_OI16_BF16
T90_DEVI void oi16_ln_frag_with_stats_bf(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const uint2* gb, int lane, float eps, float sa, float sb, float sa2, float sb2) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0), q = lane & 3;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  const float rA = rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + eps);
  const float rB = rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + eps);
  const uint32_t rA2 = oi16_bf2(rA, rA), nA2 = oi16_bf2(-mA * rA, -mA * rA);
  const uint32_t rB2 = oi16_bf2(rB, rB), nB2 = oi16_bf2(-mB * rB, -mB * rB);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 8 * ks + q;
    const uint2 p0 = __ldg(gb + k0);
    const uint2 p1 = __ldg(gb + k0 + 4);
    fa[ks][0] = oi16_fmabf2(oi16_fmabf2(fa[ks][0], rA2, nA2), p0.x, p0.y);
    fa[ks][1] = oi16_fmabf2(oi16_fmabf2(fa[ks][1], rB2, nB2), p0.x, p0.y);
    fa[ks][2] = oi16_fmabf2(oi16_fmabf2(fa[ks][2], rA2, nA2), p1.x, p1.y);
    fa[ks][3] = oi16_fmabf2(oi16_fmabf2(fa[ks][3], rB2, nB2), p1.x, p1.y);
  }
}
T90_DEVI void oi16_ln_regs_bf_smem(uint32_t (&fa)[KS][4], uint32_t sGB_u, int lane, float eps) {
  const int q = lane & 3;
#if LF_OI16_BFSTATS
  float sa = 0.f, sb = 0.f, sa2 = 0.f, sb2 = 0.f;
#pragma unroll
  for (int c = 0; c < KS / 4; ++c) {
    uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t* u = fa[4 * c + e];
      a1 = oi16_addbf2(a1, u[0]); a2 = oi16_fmabf2(u[0], u[0], a2);
      a1 = oi16_addbf2(a1, u[2]); a2 = oi16_fmabf2(u[2], u[2], a2);
      b1 = oi16_addbf2(b1, u[1]); b2 = oi16_fmabf2(u[1], u[1], b2);
      b1 = oi16_addbf2(b1, u[3]); b2 = oi16_fmabf2(u[3], u[3], b2);
    }
    sa  += bflo(a1) + bfhi(a1); sb  += bflo(b1) + bfhi(b1);
    sa2 += bflo(a2) + bfhi(a2); sb2 += bflo(b2) + bfhi(b2);
  }
#else
  float sa = 0.f, sb = 0.f, sa2 = 0.f, sb2 = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
    const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
    sa += (a0 + a1) + (a2 + a3);
    sb += (b0 + b1) + (b2 + b3);
    sa2 = fmaf(a0, a0, sa2); sa2 = fmaf(a1, a1, sa2); sa2 = fmaf(a2, a2, sa2); sa2 = fmaf(a3, a3, sa2);
    sb2 = fmaf(b0, b0, sb2); sb2 = fmaf(b1, b1, sb2); sb2 = fmaf(b2, b2, sb2); sb2 = fmaf(b3, b3, sb2);
  }
#endif
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  const float rA = rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + eps);
  const float rB = rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + eps);
  const uint32_t rA2 = oi16_bf2(rA, rA), nA2 = oi16_bf2(-mA * rA, -mA * rA);
  const uint32_t rB2 = oi16_bf2(rB, rB), nB2 = oi16_bf2(-mB * rB, -mB * rB);
#if LF_EF2_TRIOUTIN16_OPT
  __syncwarp();
#endif
  const uint32_t offq = (uint32_t)(q * 8);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t off = (uint32_t)(ks * 64) + offq;
    const uint2 p0 = oi16_lds_u2(sGB_u + off);
    const uint2 p1 = oi16_lds_u2(sGB_u + off + 32u);
    fa[ks][0] = oi16_fmabf2(oi16_fmabf2(fa[ks][0], rA2, nA2), p0.x, p0.y);
    fa[ks][1] = oi16_fmabf2(oi16_fmabf2(fa[ks][1], rB2, nB2), p0.x, p0.y);
    fa[ks][2] = oi16_fmabf2(oi16_fmabf2(fa[ks][2], rA2, nA2), p1.x, p1.y);
    fa[ks][3] = oi16_fmabf2(oi16_fmabf2(fa[ks][3], rB2, nB2), p1.x, p1.y);
  }
}
T90_DEVI void oi16_ln_frag_bf_smem(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, uint32_t sGB_u, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  oi16_ln_regs_bf_smem(fa, sGB_u, lane, eps);
}
T90_DEVI void oi16_ln_frag_with_sum_bf(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const uint2* gb, int lane, float eps, float sa, float sb) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0), q = lane & 3;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
#if LF_OI16_BFSTATS
  float sa2 = 0.f, sb2 = 0.f;
#pragma unroll
  for (int c = 0; c < KS / 4; ++c) {
    uint32_t a2 = 0u, b2 = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t* u = fa[4 * c + e];
      a2 = oi16_fmabf2(u[0], u[0], a2); a2 = oi16_fmabf2(u[2], u[2], a2);
      b2 = oi16_fmabf2(u[1], u[1], b2); b2 = oi16_fmabf2(u[3], u[3], b2);
    }
    sa2 += bflo(a2) + bfhi(a2); sb2 += bflo(b2) + bfhi(b2);
  }
#else
  float sa2 = 0.f, sb2 = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
    const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
    sa2 = fmaf(a0, a0, sa2); sa2 = fmaf(a1, a1, sa2); sa2 = fmaf(a2, a2, sa2); sa2 = fmaf(a3, a3, sa2);
    sb2 = fmaf(b0, b0, sb2); sb2 = fmaf(b1, b1, sb2); sb2 = fmaf(b2, b2, sb2); sb2 = fmaf(b3, b3, sb2);
  }
#endif
  const float rA = rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + eps);
  const float rB = rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + eps);
  const uint32_t rA2 = oi16_bf2(rA, rA), nA2 = oi16_bf2(-mA * rA, -mA * rA);
  const uint32_t rB2 = oi16_bf2(rB, rB), nB2 = oi16_bf2(-mB * rB, -mB * rB);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 8 * ks + q;
    const uint2 p0 = __ldg(gb + k0);
    const uint2 p1 = __ldg(gb + k0 + 4);
    fa[ks][0] = oi16_fmabf2(oi16_fmabf2(fa[ks][0], rA2, nA2), p0.x, p0.y);
    fa[ks][1] = oi16_fmabf2(oi16_fmabf2(fa[ks][1], rB2, nB2), p0.x, p0.y);
    fa[ks][2] = oi16_fmabf2(oi16_fmabf2(fa[ks][2], rA2, nA2), p1.x, p1.y);
    fa[ks][3] = oi16_fmabf2(oi16_fmabf2(fa[ks][3], rB2, nB2), p1.x, p1.y);
  }
}
#endif

T90_DEVI void oi16_ln_regs_ldg(uint32_t (&fa)[KS][4], const float* g, const float* b, int lane, float eps) {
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
#if LF_EF2_TRIOUTIN16_OPT
  __syncwarp();
#endif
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

#if LF_OI16_ACTIVE
T90_DEVI float2 oi16_lds2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}
T90_DEVI void oi16_ln_regs_smem(uint32_t (&fa)[KS][4], uint32_t sG_u, uint32_t sB_u, int lane, float eps) {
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
  const uint32_t offq = (uint32_t)(q * 8);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t k0 = (uint32_t)(ks * 64) + offq;
    const float2 g0 = oi16_lds2(sG_u + k0),      c0 = oi16_lds2(sB_u + k0);
    const float2 g1 = oi16_lds2(sG_u + k0 + 32), c1 = oi16_lds2(sB_u + k0 + 32);
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
#endif

T90_DEVI void oi16_ln_frag_ldg(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  oi16_ln_regs_ldg(fa, g, b, lane, eps);
}

// Phase-2 LayerNorm reusing pre-accumulated bit-exact sums (sa, sb) from Phase 1.
T90_DEVI void oi16_ln_frag_with_sum(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps, float sa, float sb) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0), q = lane & 3;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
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
#endif

struct OI16Params {
  CUtensorMap tm_x, tm_z, tm_zo, tm_w_out, tm_w_in, tm_ab;
  const float *gi, *bi, *go, *bo, *gin, *bin;
#if LF_OI16_BF16
  const uint2* ginb;
#endif
  int n, tiles_i, num_tiles;
  float eps;
#if LF_EF2_HOPPER_WAVE_GEN
  int half0;
#endif
};
struct OI16EParams : OI16Params {
  CUtensorMap tm_xe, tm_ze, tm_zoe, tm_abe;
  int body_tiles, eh;
};
#if LF_EF2_HACC
struct OI16ParamsH : OI16Params { alignas(64) unsigned* ovf; };
struct OI16EParamsH : OI16EParams { alignas(64) unsigned* ovf; };
#endif

#if LF_OI16_ACTIVE || LF_OI16_BF16
constexpr int OI16_SMEM = 65536 + 65536 + 3 * 32768 + 256 + 2 * CZ * 4;
#else
constexpr int OI16_SMEM = 65536 + 65536 + 3 * 32768 + 256;
#endif
static_assert(OI16_SMEM <= 232448, "triOutIn90F16K shared memory over sm_90's 227 KB");

#if LF_EF2_HACC
template <class P, bool HACC = false, bool BF16 = false>
#else
template <class P, bool BF16 = false>
#endif
__global__ void __launch_bounds__(NTHR, 1) triOutIn90F16K(const __grid_constant__ P p) {
#if LF_TRI90
#if LF_EF2_HACC
  constexpr bool EDGE = std::is_same_v<P, OI16EParams> || std::is_same_v<P, OI16EParamsH>;
#else
  constexpr bool EDGE = std::is_same_v<P, OI16EParams>;
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sZ     = smem;                                   // [  0.. 64 KB) <-> sW128[0]
  uint8_t* sX     = smem + 65536;                           // [ 64..128 KB) <-> sW128[1] (WG-private: 2 x 32 KB)
  uint8_t* sW     = smem + 131072;                          // [128..224 KB): Phase 1 3 x 32 KB
  uint8_t* sW128  = smem;                                   // [  0..192 KB): Phase 2 3 x 64 KB
  uint8_t* sStage = smem + 196608;                          // [192..224 KB): Phase 2 2 WGs x 2 x 8 KB
  uint64_t* bars  = reinterpret_cast<uint64_t*>(sW + 3 * 32768);
  uint64_t *zFull = bars + 0,  *zEmpty = bars + 1,  *zFree = bars + 2;
  uint64_t *xFull = bars + 3,  *xReadDone = bars + 4, *xFree  = bars + 5;
  uint64_t *p1Full = bars + 6, *p1Empty = bars + 9, *p1Done = bars + 12;
  uint64_t *w2Full = bars + 13, *w2Empty = bars + 16, *stageDone = bars + 19;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_OI16_BF16
  uint2* sGiB = reinterpret_cast<uint2*>(bars + 32);
  uint2* sGoB = sGiB + CZ / 2;
#endif
#if LF_OI16_ACTIVE
  float* sGo = reinterpret_cast<float*>(bars + 32);
  float* sBo = sGo + CZ;
#endif
  if constexpr (BF16) {
#if LF_OI16_BF16
    if (tid < CZ / 2) {
      sGiB[tid] = make_uint2(oi16_bf2(p.gi[2 * tid], p.gi[2 * tid + 1]), oi16_bf2(p.bi[2 * tid], p.bi[2 * tid + 1]));
      sGoB[tid] = make_uint2(oi16_bf2(p.go[2 * tid], p.go[2 * tid + 1]), oi16_bf2(p.bo[2 * tid], p.bo[2 * tid + 1]));
    }
#endif
  } else {
#if LF_OI16_ACTIVE
    if (tid < CZ) { sGo[tid] = p.go[tid]; sBo[tid] = p.bo[tid]; }
#endif
  }
  if (tid == 0) {
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG); mbar_init(zFree, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xReadDone, 4 * NCWG); mbar_init(xFree, 4 * NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG); }
    mbar_init(p1Done, 4 * NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(w2Full + s, 1); mbar_init(w2Empty + s, 4 * NCWG); }
    mbar_init(stageDone, 4 * NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_zo);
    prefetch_map(&p.tm_w_out); prefetch_map(&p.tm_w_in); prefetch_map(&p.tm_ab);
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_zoe); prefetch_map(&p.tm_abe); }
  }
  __syncthreads();

  auto splitTile = [&](int tile) {
#if LF_EF2_HOPPER_WAVE_GEN
    return p.half0 && tile >= p.half0;
#else
    return false;
#endif
  };

  auto decodeTile = [&](int tile, int& j0, int& i0) -> bool {
#if LF_EF2_HOPPER_WAVE_GEN
    int side = 0;
    if (splitTile(tile)) {
      const int h = tile - p.half0;
      tile = p.half0 + (h >> 1);
      side = h & 1;
    }
    if constexpr (EDGE) {
      if (tile >= p.body_tiles) {
        j0 = (tile - p.body_tiles) * p.eh + side * (p.eh >> 1);
        i0 = p.tiles_i * BJ;
        return true;
      }
    }
    j0 = (tile / p.tiles_i) * BI + side;
    i0 = (tile % p.tiles_i) * BJ;
    return false;
#else
    if constexpr (EDGE) {
      if (tile >= p.body_tiles) {
        j0 = (tile - p.body_tiles) * p.eh;
        i0 = p.tiles_i * BJ;
        return true;
      }
    }
    j0 = (tile / p.tiles_i) * BI;
    i0 = (tile % p.tiles_i) * BJ;
    return false;
#endif
  };

  if (wg == 0) {
    setmaxnreg_dec<24>();
#if LF_OI16_L2H
    const uint64_t polF = oi16_evict_first(), polL = oi16_evict_last05();
#endif
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int j0, i0;
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const bool isEdge = decodeTile(tile, j0, i0);
        const bool split = splitTile(tile);
        if (it > 0) mbar_wait(zFree, (it - 1) & 1);
        // Z is updated in place. A full load on a split tile would also read
        // the next CTA's rows. The store maps cover exactly one consumer.
        mbar_expect(zFull, split ? 32768 : 65536);
        const CUtensorMap* zm = split ? &p.tm_zo : &p.tm_z;
        if constexpr (EDGE) { if (isEdge) zm = split ? &p.tm_zoe : &p.tm_ze; }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
          oi16_tma3_h(sZ + kc * 16384, zm, zFull, 64 * kc, i0, j0, polF);
#else
          tma_load_3d(sZ + kc * 16384, zm, zFull, 64 * kc, i0, j0);
#endif
      }
    } else if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int j0, i0;
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const bool isEdge = decodeTile(tile, j0, i0);
        const bool split = splitTile(tile);
        if (it > 0) mbar_wait(xFree, (it - 1) & 1);
        const CUtensorMap* xm = &p.tm_x;
        int jStep = 1;
        if constexpr (EDGE) { if (isEdge) { xm = &p.tm_xe; jStep = p.eh >> 1; } }
        mbar_expect(xFull, split ? 32768 : 65536);
#pragma unroll
        for (int cw = 0; cw < 2; ++cw) {
          if (cw && split) continue;
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
            oi16_tma3_h(sX + cw * 32768 + kc * 8192, xm, xFull, i0, j0 + jStep * cw, 64 * kc, polF);
#else
            tma_load_3d(sX + cw * 32768 + kc * 8192, xm, xFull, i0, j0 + jStep * cw, 64 * kc);
#endif
        }
      }
    } else if (warp == 1 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
#if LF_OI16_ACTIVE
        for (int p1 = 0; p1 < 8; ++p1) {
          const int s = p1 % 3, k = p1 / 3;
          const int par = ((s == 2 ? 0 : it) + k) & 1;
          if (p1 >= 3) {
            mbar_wait(p1Empty + s, par ^ 1);
          } else if (it > 0 && s == 2) {
            mbar_wait(stageDone, (it - 1) & 1);
          }
          uint8_t* dst = sW + s * 32768;
          const int b = p1 >> 1, row0 = (p1 & 1) ? (CZ + 64 * b) : (64 * b);
          mbar_expect(p1Full + s, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
            oi16_tma3_h(dst + kc * 8192, &p.tm_w_out, p1Full + s, 64 * kc, row0, 0, polL);
#else
            tma_load_3d(dst + kc * 8192, &p.tm_w_out, p1Full + s, 64 * kc, row0, 0);
#endif
        }
#else
        for (int b = 0; b < 8; ++b) {
          const int s = b % 3, k = b / 3;
          const int par = ((s == 2 ? 0 : it) + k) & 1;
          if (b >= 3) {
            mbar_wait(p1Empty + s, par ^ 1);
          } else if (it > 0 && s == 2) {
            mbar_wait(stageDone, (it - 1) & 1);
          }
          uint8_t* dst = sW + s * 32768;
          mbar_expect(p1Full + s, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
            oi16_tma3_h(dst + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, 32 * b, 0, polL);
#else
            tma_load_3d(dst + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, 32 * b, 0);
#endif
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
            oi16_tma3_h(dst + 16384 + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, CZ + 32 * b, 0, polL);
#else
            tma_load_3d(dst + 16384 + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, CZ + 32 * b, 0);
#endif
        }
#endif
        for (int h = 0; h < 8; ++h) {
          const int s = (h + 1) % 3, k = h / 3;
          const int par = ((s ? it : 0) + k) & 1;
          if (h == 0) {
            mbar_wait(xReadDone, it & 1);
          } else if (h == 1) {
            mbar_wait(p1Done, it & 1);
          } else if (h == 2) {
            mbar_wait(zEmpty, it & 1);
          } else {
            mbar_wait(w2Empty + s, par ^ 1);
          }
          uint8_t* dst = sW128 + s * 65536;
          mbar_expect(w2Full + s, 65536);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
#if LF_OI16_L2H
            oi16_tma3_h(dst + kc * 16384, &p.tm_w_in, w2Full + s, 64 * kc, 128 * h, 0, polL);
#else
            tma_load_3d(dst + kc * 16384, &p.tm_w_in, w2Full + s, 64 * kc, 128 * h, 0);
#endif
        }
        if (it + 1 < nIter) mbar_wait(w2Empty + 2, it & 1);
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
#if LF_OI16_L2H
  const uint64_t polF_c = oi16_evict_first();
#endif
#if LF_EF2_TRIOUTIN16_OPT
  const uint32_t zero_u = (uint32_t)(p.num_tiles < 0);
#endif

#if LF_EF2_HOPPER_WAVE_GEN
  const bool idle = cw && p.half0 && nIter > 0 && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const bool isEdge = [&] {
      if constexpr (EDGE) {
        int tile = (int)blockIdx.x + t * (int)gridDim.x;
        if (splitTile(tile)) tile = p.half0 + ((tile - p.half0) >> 1);
        return tile >= p.body_tiles;
      }
      return false;
    }();
#else
  for (int t = 0; t < nIter; ++t) {
    int j0, i0;
    const bool isEdge = decodeTile((int)blockIdx.x + t * (int)gridDim.x, j0, i0);
    int jw = j0 + cw;
    if constexpr (EDGE) { if (isEdge) jw = j0 + (p.eh >> 1) * cw; }
#endif

    // ---- Phase 1: 16-bit RS-WGMMA outgoing triOutG<0> (8 x m64n32k16 or 4 x m64n64k16)
    float sa_in = 0.f, sb_in = 0.f;
#if LF_OI16_BF16
    float sa2_in = 0.f, sb2_in = 0.f;
#endif
#if LF_EF2_HACC
    uint32_t bad = 0;
#endif
    {
      uint32_t fz[KS][4];
      mbar_wait(zFull, t & 1);
#if LF_OI16_BF16
      if constexpr (BF16) { oi16_ln_frag_bf_smem(fz, sZ_u, rho0, smem_u32(sGiB), lane, p.eps); }
      else                { oi16_ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps); }
#else
      oi16_ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);
#endif

#if LF_OI16_ACTIVE
      if (t > 0) {
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (lane == 0) mbar_arrive(stageDone);
      }
      uint32_t fx[KS][4];
      {
        const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768);
        mbar_wait(xFull, t & 1);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t offset = (EDGE && isEdge) ? ((uint32_t)(ch & 63) * 128u + col) : swz128((uint32_t)(ch & 63), col);
          oi16_ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(xReadDone);
#if LF_OI16_BF16
        if constexpr (BF16) { oi16_ln_regs_bf_smem(fx, smem_u32(sGoB), lane, p.eps); }
        else                { oi16_ln_regs_smem(fx, smem_u32(sGo), smem_u32(sBo), lane, p.eps); }
#else
        oi16_ln_regs_smem(fx, smem_u32(sGo), smem_u32(sBo), lane, p.eps);
#endif
      }
      auto runP1 = [&](int b) {
        float ag[32], ap[32];
        const int pg = 2 * b, sg = pg % 3, ug = pg / 3;
        const int pp = pg + 1, sp = pp % 3, up = pp / 3;
        mbar_wait(p1Full + sg, ((sg == 2 ? 0 : t) + ug) & 1);
        wgmma_fence();
#if LF_OI16_BF16
        if constexpr (BF16) { chain64_bf<0, KS>(ag, fz, smem_desc(sW_u + (uint32_t)(sg * 32768))); }
        else                { chain64<0, KS>(ag, fz, smem_desc(sW_u + (uint32_t)(sg * 32768))); }
#else
        chain64<0, KS>(ag, fz, smem_desc(sW_u + (uint32_t)(sg * 32768)));
#endif
        wgmma_commit();
        mbar_wait(p1Full + sp, ((sp == 2 ? 0 : t) + up) & 1);
        wgmma_fence();
#if LF_OI16_BF16
        if constexpr (BF16) { chain64_bf<0, KS>(ap, fx, smem_desc(sW_u + (uint32_t)(sp * 32768))); }
        else                { chain64<0, KS>(ap, fx, smem_desc(sW_u + (uint32_t)(sp * 32768))); }
#else
        chain64<0, KS>(ap, fx, smem_desc(sW_u + (uint32_t)(sp * 32768)));
#endif
        wgmma_commit();

        uint32_t r0[4], r1[4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)b * CHUNK_BYTES;
        ldsm_x4(r0, base + swz128(row, (uint32_t)(0 + 16 * (m >> 1))));
        ldsm_x4(r1, base + swz128(row, (uint32_t)(32 + 16 * (m >> 1))));

        wgmma_wait1();
        fence_regs(ag);
        __syncwarp();
        if (lane == 0) mbar_arrive(p1Empty + sg);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
#if LF_EF2_TRIOUTIN16_OPT
        oi16_wgmma_wait0_after32(ag, zero_u);
#else
        wgmma_wait0();
#endif
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(p1Empty + sp);
          if (b == 3) mbar_arrive(p1Done);
        }
#if LF_OI16_BF16
        uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u;
#endif
        auto upd = [&](uint32_t (&rv)[4], int h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            rv[j] = pack_bf16(bflo(rv[j]) + ap[u] * ag[u], bfhi(rv[j]) + ap[u + 1] * ag[u + 1]);
          }
#if LF_OI16_BF16
          if constexpr (BF16) {
            a1 = oi16_addbf2(a1, rv[0]); a2 = oi16_fmabf2(rv[0], rv[0], a2);
            a1 = oi16_addbf2(a1, rv[2]); a2 = oi16_fmabf2(rv[2], rv[2], a2);
            b1 = oi16_addbf2(b1, rv[1]); b2 = oi16_fmabf2(rv[1], rv[1], b2);
            b1 = oi16_addbf2(b1, rv[3]); b2 = oi16_fmabf2(rv[3], rv[3], b2);
          } else {
            sa_in += (bflo(rv[0]) + bfhi(rv[0])) + (bflo(rv[2]) + bfhi(rv[2]));
            sb_in += (bflo(rv[1]) + bfhi(rv[1])) + (bflo(rv[3]) + bfhi(rv[3]));
          }
#else
          sa_in += (bflo(rv[0]) + bfhi(rv[0])) + (bflo(rv[2]) + bfhi(rv[2]));
          sb_in += (bflo(rv[1]) + bfhi(rv[1])) + (bflo(rv[3]) + bfhi(rv[3]));
#endif
          stsm_x4(base + swz128(row, (uint32_t)(32 * h + 16 * (m >> 1))), rv[0], rv[1], rv[2], rv[3]);
        };
        upd(r0, 0);
        ldsm_x4(r0, base + swz128(row, (uint32_t)(64 + 16 * (m >> 1))));
        upd(r1, 1);
        ldsm_x4(r1, base + swz128(row, (uint32_t)(96 + 16 * (m >> 1))));
        upd(r0, 2);
        upd(r1, 3);
#if LF_OI16_BF16
        if constexpr (BF16) {
          sa_in  += bflo(a1) + bfhi(a1); sb_in  += bflo(b1) + bfhi(b1);
          sa2_in += bflo(a2) + bfhi(a2); sb2_in += bflo(b2) + bfhi(b2);
        }
#endif
      };
#pragma unroll 1
      for (int b = 0; b < 4; ++b) runP1(b);
#else
#if LF_EF2_HACC
      float ag[HACC ? 1 : 16];
      uint32_t agH[HACC ? 8 : 1];
#else
      float ag[16];
#endif
      auto issue_ag = [&](int b) {
        const int s = b % 3;
        mbar_wait(p1Full + s, ((s == 2 ? 0 : t) + b / 3) & 1);
        wgmma_fence();
#if LF_EF2_HACC
        if constexpr (HACC) { oi16_chain32H(agH, fz, smem_desc(sW_u + (uint32_t)(s * 32768))); }
        else { oi16_chain32(ag, fz, smem_desc(sW_u + (uint32_t)(s * 32768))); }
#else
        oi16_chain32(ag, fz, smem_desc(sW_u + (uint32_t)(s * 32768)));
#endif
        wgmma_commit();
      };
      if (t > 0) {
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (lane == 0) mbar_arrive(stageDone);
      }

      uint32_t fx[KS][4];
      {
        const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768);
        mbar_wait(xFull, t & 1);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t offset = (EDGE && isEdge) ? ((uint32_t)(ch & 63) * 128u + col) : swz128((uint32_t)(ch & 63), col);
          oi16_ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(xReadDone);
#if LF_OI16_BF16
        if constexpr (BF16) { oi16_ln_regs_bf_smem(fx, smem_u32(sGoB), lane, p.eps); }
        else                { oi16_ln_regs_ldg(fx, p.go, p.bo, lane, p.eps); }
#else
        oi16_ln_regs_ldg(fx, p.go, p.bo, lane, p.eps);
#endif
      }

      auto runP1 = [&](int b) {
#if LF_EF2_HACC
        float ap[HACC ? 1 : 16];
        uint32_t apH[HACC ? 8 : 1];
#else
        float ap[16];
#endif
        const int s = b % 3;
        issue_ag(b);
        wgmma_fence();
#if LF_EF2_HACC
        if constexpr (HACC) { oi16_chain32H(apH, fx, smem_desc(sW_u + (uint32_t)(s * 32768 + 16384))); }
        else { oi16_chain32(ap, fx, smem_desc(sW_u + (uint32_t)(s * 32768 + 16384))); }
#else
        oi16_chain32(ap, fx, smem_desc(sW_u + (uint32_t)(s * 32768 + 16384)));
#endif
        wgmma_commit();

        uint32_t r[2][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)(b >> 1) * CHUNK_BYTES;
        const uint32_t col0 = (uint32_t)((b & 1) * 64);
#pragma unroll
        for (int h = 0; h < 2; ++h)
          ldsm_x4(r[h], base + swz128(row, col0 + (uint32_t)(32 * h + 16 * (m >> 1))));

        wgmma_wait1();
        float act[16];
#if LF_EF2_HACC
        if constexpr (HACC) {
          fence_regs(agH);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            bad |= (agH[e] & 0x7c007c00u) + 0x04000400u;
            const float2 gv = h2f2(agH[e]);
            act[2 * e + 0] = fmaf(0.5f, tanhf_(gv.x * 0.5f), 0.5f);
            act[2 * e + 1] = fmaf(0.5f, tanhf_(gv.y * 0.5f), 0.5f);
          }
        } else {
          fence_regs(ag);
#pragma unroll
          for (int e = 0; e < 16; ++e) act[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        }
#else
        fence_regs(ag);
#pragma unroll
        for (int e = 0; e < 16; ++e) act[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
#endif
#if LF_EF2_TRIOUTIN16_OPT
        oi16_wgmma_wait0_after16(act, zero_u);
#else
        fence_regs(act); asm volatile("" ::: "memory");

        wgmma_wait0();
#endif
#if LF_EF2_HACC
        if constexpr (HACC) { fence_regs(apH); }
        else { fence_regs(ap); }
#else
        fence_regs(ap);
#endif
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(p1Empty + s);
          if (b == 7) mbar_arrive(p1Done);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
#if LF_EF2_HACC
            if constexpr (HACC) {
              bad |= (apH[4 * h + j] & 0x7c007c00u) + 0x04000400u;
              const float2 pv = h2f2(apH[4 * h + j]);
              r[h][j] = pack_bf16(bflo(r[h][j]) + pv.x * act[u], bfhi(r[h][j]) + pv.y * act[u + 1]);
            } else {
              r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * act[u], bfhi(r[h][j]) + ap[u + 1] * act[u + 1]);
            }
#else
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * act[u], bfhi(r[h][j]) + ap[u + 1] * act[u + 1]);
#endif
          }
          sa_in += (bflo(r[h][0]) + bfhi(r[h][0])) + (bflo(r[h][2]) + bfhi(r[h][2]));
          sb_in += (bflo(r[h][1]) + bfhi(r[h][1])) + (bflo(r[h][3]) + bfhi(r[h][3]));
          stsm_x4(base + swz128(row, col0 + (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      };
#pragma unroll 1
      for (int b = 0; b < 8; ++b) runP1(b);
#endif
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
#if LF_EF2_HOPPER_WAVE_GEN
      int j0_p1, i0_p1;
      decodeTile((int)blockIdx.x + t * (int)gridDim.x, j0_p1, i0_p1);
      int jw_p1 = j0_p1 + cw;
      if constexpr (EDGE) { if (isEdge) jw_p1 = j0_p1 + (p.eh >> 1) * cw; }
#else
      const int i0_p1 = i0, jw_p1 = jw;
#endif
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        const CUtensorMap* zom = &p.tm_zo;
        if constexpr (EDGE) { if (isEdge) zom = &p.tm_zoe; }
#pragma unroll
        for (int sl = 0; sl < 4; ++sl)
#if LF_OI16_L2H
          oi16_tma3s_h(zom, sZ + sl * 16384 + cw * 8192, 64 * sl, i0_p1, jw_p1, polF_c);
#else
          tma_store_3d(zom, sZ + sl * 16384 + cw * 8192, 64 * sl, i0_p1, jw_p1);
#endif
        tma_commit();
      }
    }

    // ---- Phase 2: 16-bit WIDE128 incoming triIn (8 x m64n128k16 chain128f, unrolled 4x -> 0 C7517)
    {
#if LF_EF2_HOPPER_WAVE_GEN
      int j0, i0;
      decodeTile((int)blockIdx.x + t * (int)gridDim.x, j0, i0);
      int jw = j0 + cw;
      if constexpr (EDGE) { if (isEdge) jw = j0 + (p.eh >> 1) * cw; }
#endif
      uint32_t fa[KS][4];
#if LF_OI16_BF16
      if constexpr (BF16) {
#if LF_OI16_ACTIVE
        oi16_ln_frag_with_stats_bf(fa, sZ_u, rho0, p.ginb, lane, p.eps, sa_in, sb_in, sa2_in, sb2_in);
#else
        oi16_ln_frag_with_sum_bf(fa, sZ_u, rho0, p.ginb, lane, p.eps, sa_in, sb_in);
#endif
      }
      else                { oi16_ln_frag_with_sum(fa, sZ_u, rho0, p.gin, p.bin, lane, p.eps, sa_in, sb_in); }
#else
      oi16_ln_frag_with_sum(fa, sZ_u, rho0, p.gin, p.bin, lane, p.eps, sa_in, sb_in);
#endif

      const uint32_t sW128_u = smem_u32(sW128);
      const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * 16384);
      const int g = lane >> 2, rowA = rho0 + g;
      const int chRow = 8 * (m >> 1) + r8, tokGran = 2 * wiw + (m & 1);
      const uint32_t store0 = (EDGE && isEdge) ? (uint32_t)(chRow * 128 + tokGran * 16)
                                               : swz128((uint32_t)chRow, (uint32_t)tokGran * 16);
      const uint32_t store1 = (EDGE && isEdge) ? (store0 + 2048u)
                                               : swz128((uint32_t)(chRow + 16), (uint32_t)tokGran * 16);
      int jA = jw, iA = i0 + (rowA & 63);
      if constexpr (EDGE) {
        if (isEdge) {
          const int sh = (p.eh == 8) ? 4 : 5, r64 = rowA & 63;
          jA = jw + (r64 >> sh);
          iA = i0 + (r64 & ((1 << sh) - 1));
        }
      }
      const int iB = iA + 8;
      const bool vA = (jA < p.n && iA < p.n), vB = (jA < p.n && iB < p.n);
      const float mA = vA ? 1.f : 0.f;
      const float mB = vB ? 1.f : 0.f;
      const CUtensorMap* abm = &p.tm_ab;
      if constexpr (EDGE) { if (isEdge) abm = &p.tm_abe; }

#if LF_EF2_HACC
      using AccT = std::conditional_t<HACC, uint32_t, float>;
      constexpr int ACC_N = HACC ? 32 : 64;
#else
      using AccT = float;
      constexpr int ACC_N = 64;
#endif
      auto project = [&](AccT (&acc)[ACC_N], int h) {
        const int s = (h + 1) % 3;
        mbar_wait(w2Full + s, ((s ? t : 0) + h / 3) & 1);
        wgmma_fence();
#if LF_EF2_HACC
        if constexpr (HACC) { chain128fH(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{}); }
#if LF_OI16_BF16
        else if constexpr (BF16) { oi16_chain128bf(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{}); }
#endif
        else { chain128f(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{}); }
#elif LF_OI16_BF16
        if constexpr (BF16) { oi16_chain128bf(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{}); }
        else                { chain128f(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{}); }
#else
        chain128f(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{});
#endif
        wgmma_commit();
      };

      AccT ac[ACC_N], bc[ACC_N];
      project(ac, 0);

      if (elect) tma_wait_read0();
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (lane == 0) mbar_arrive(zEmpty);

      auto retire = [&](AccT (&acc)[ACC_N], int h) {
        fence_regs(acc);
        __syncwarp();
        if (lane == 0) {
          const int s = (h + 1) % 3;
          mbar_arrive(w2Empty + s);
          if (h == 5) mbar_arrive(zFree);
          if (h == 6) mbar_arrive(xFree);
        }
        const int buf = h & 1;
        const uint32_t offS = (uint32_t)(buf * 8192);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t pk[4][2];
#if LF_EF2_HACC
          if constexpr (HACC) {
            const int base = 16 * half;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              bad |= ((acc[base + 2 * q + 0] & 0x7c007c00u) + 0x04000400u) | ((acc[base + 2 * q + 1] & 0x7c007c00u) + 0x04000400u) |
                     ((acc[base + 2 * (q + 4) + 0] & 0x7c007c00u) + 0x04000400u) | ((acc[base + 2 * (q + 4) + 1] & 0x7c007c00u) + 0x04000400u);
              const float2 gA = h2f2(acc[base + 2 * q + 0]);
              const float2 gB = h2f2(acc[base + 2 * q + 1]);
              const float2 pA = h2f2(acc[base + 2 * (q + 4) + 0]);
              const float2 pB = h2f2(acc[base + 2 * (q + 4) + 1]);
              pk[q][0] = pack_bf16(__fmul_rn(__fmul_rn(sigm(gA.x), pA.x), mA), __fmul_rn(__fmul_rn(sigm(gA.y), pA.y), mA));
              pk[q][1] = pack_bf16(__fmul_rn(__fmul_rn(sigm(gB.x), pB.x), mB), __fmul_rn(__fmul_rn(sigm(gB.y), pB.y), mB));
            }
          } else {
            const int base = 32 * half;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float a0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 0]), acc[base + 4 * (q + 4) + 0]), mA);
              const float a1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 1]), acc[base + 4 * (q + 4) + 1]), mA);
              const float b0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 2]), acc[base + 4 * (q + 4) + 2]), mB);
              const float b1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 3]), acc[base + 4 * (q + 4) + 3]), mB);
              pk[q][0] = pack_bf16(a0, a1);
              pk[q][1] = pack_bf16(b0, b1);
            }
          }
#else
          const int base = 32 * half;
          if (vA && vB) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              pk[q][0] = pack_bf16(__fmul_rn(sigm(acc[base + 4 * q + 0]), acc[base + 4 * (q + 4) + 0]),
                                   __fmul_rn(sigm(acc[base + 4 * q + 1]), acc[base + 4 * (q + 4) + 1]));
              pk[q][1] = pack_bf16(__fmul_rn(sigm(acc[base + 4 * q + 2]), acc[base + 4 * (q + 4) + 2]),
                                   __fmul_rn(sigm(acc[base + 4 * q + 3]), acc[base + 4 * (q + 4) + 3]));
            }
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float a0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 0]), acc[base + 4 * (q + 4) + 0]), mA);
              const float a1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 1]), acc[base + 4 * (q + 4) + 1]), mA);
              const float b0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 2]), acc[base + 4 * (q + 4) + 2]), mB);
              const float b1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 3]), acc[base + 4 * (q + 4) + 3]), mB);
              pk[q][0] = pack_bf16(a0, a1);
              pk[q][1] = pack_bf16(b0, b1);
            }
          }
#endif
          const uint32_t sbuf = stage_u + offS + (uint32_t)(half * 4096);
          stsm_x4_t(sbuf + store0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
          stsm_x4_t(sbuf + store1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        }
        fence_proxy_async();
        if (h >= 1 && elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (elect) {
#if LF_OI16_L2H
          oi16_tma3s_h(abm, sStage + cw * 16384 + offS, i0, jw, 64 * h, polF_c);
#else
          tma_store_3d(abm, sStage + cw * 16384 + offS, i0, jw, 64 * h);
#endif
          tma_commit();
        }
      };

#pragma unroll
      for (int h = 0; h < 8; h += 2) {
        project(bc, h + 1);
        wgmma_wait1();
        retire(ac, h);
        if (h + 2 < 8) {
          project(ac, h + 2);
          wgmma_wait1();
        } else {
          wgmma_wait0();
        }
        retire(bc, h + 1);
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
    }
#if LF_EF2_HACC
    if constexpr (HACC) { if (__any_sync(0xffffffffu, (bad & 0x80008000u) != 0) && lane == 0 && p.ovf) atomicOr(p.ovf, 1u); }
#endif
  }
#if LF_EF2_HOPPER_WAVE_GEN
  if (idle) {
    const int t = mine;
    if (t > 0) {
      if (elect) tma_wait_read0();
      named_bar_sync(bar, 128);
      if (lane == 0) mbar_arrive(stageDone);
    }
    mbar_wait(xFull, t & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(xReadDone);
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const int s = b % 3;
      mbar_wait(p1Full + s, ((s == 2 ? 0 : t) + b / 3) & 1);
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(p1Empty + s);
        if (b == 7) mbar_arrive(p1Done);
      }
    }
    mbar_wait(zFull, t & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(zEmpty);
#pragma unroll 1
    for (int h = 0; h < 8; ++h) {
      const int s = (h + 1) % 3;
      mbar_wait(w2Full + s, ((s ? t : 0) + h / 3) & 1);
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(w2Empty + s);
        if (h == 5) mbar_arrive(zFree);
        if (h == 6) mbar_arrive(xFree);
      }
    }
  }
#endif
  if (elect) tma_wait_all();
#endif
}

template <class K, class P>
static void launchOI16(K k, const P& p, unsigned grid, cudaStream_t s, bool& ready) {
  lf_tu::setSmemOnce(k, ready, (size_t)OI16_SMEM, "tri90::triOutIn90F16K");
  k<<<grid, NTHR, OI16_SMEM, s>>>(p);
}

using OI16EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static CUtensorMap oi16Map3(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                            std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                            CUtensorMapSwizzle sw, CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  static thread_local OI16EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* fp = nullptr;
#if CUDART_VERSION >= 12050
    cudaError_t ce = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q);
#else
    cudaError_t ce = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
#endif
    if (ce != cudaSuccess || !fp || q != cudaDriverEntryPointSuccess) {
      fprintf(stderr, "triOutIn90F16K: cuTensorMapEncodeTiled not found\n"); exit(1);
    }
    fn = (OI16EncodeFn)fp;
  }
  CUtensorMap m;
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = fn(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "triOutIn90F16K: cuTensorMapEncodeTiled failed (%d)\n", (int)r); exit(1); }
  return m;
}

#if LF_OI16_BF16
__global__ void oi16_h2bf_k(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}
static std::map<const half*, __nv_bfloat16*>& oi16BfCache() {
  static thread_local std::map<const half*, __nv_bfloat16*> cache;
  return cache;
}
static std::map<std::pair<const float*, const float*>, uint2*>& oi16GbCache() {
  static thread_local std::map<std::pair<const float*, const float*>, uint2*> cache;
  return cache;
}
static const __nv_bfloat16* oi16CachedBF16(const half* src, size_t n, cudaStream_t s) {
  auto& cache = oi16BfCache();
  auto it = cache.find(src);
  if (it != cache.end()) return it->second;
  __nv_bfloat16* dst = nullptr;
  if (cudaMalloc(&dst, n * sizeof(__nv_bfloat16)) != cudaSuccess) {
    fprintf(stderr, "triOutIn90F16K: cudaMalloc BF16 weight cache failed\n"); exit(1);
  }
  oi16_h2bf_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, dst, n);
  cache.emplace(src, dst);
  return dst;
}
__global__ void oi16_pack_gb_k(const float* __restrict__ g, const float* __restrict__ b, uint2* __restrict__ dst) {
  int i = threadIdx.x;
  if (i < CZ / 2) {
    __nv_bfloat162 gv = __floats2bfloat162_rn(g[2 * i], g[2 * i + 1]);
    __nv_bfloat162 bv = __floats2bfloat162_rn(b[2 * i], b[2 * i + 1]);
    dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&gv), *reinterpret_cast<const uint32_t*>(&bv));
  }
}
static const uint2* oi16CachedGB(const float* g, const float* b, cudaStream_t s) {
  auto& cache = oi16GbCache();
  const auto key = std::make_pair(g, b);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  uint2* dst = nullptr;
  if (cudaMalloc(&dst, (CZ / 2) * sizeof(uint2)) != cudaSuccess) {
    fprintf(stderr, "triOutIn90F16K: cudaMalloc GB cache failed\n"); exit(1);
  }
  oi16_pack_gb_k<<<1, CZ / 2, 0, s>>>(g, b, dst);
  cache.emplace(key, dst);
  return dst;
}
#endif

void tu_triOutIn16Forget() {
#if LF_OI16_BF16
  for (auto& kv : oi16BfCache()) cudaFree(kv.second);
  oi16BfCache().clear();
  for (auto& kv : oi16GbCache()) cudaFree(kv.second);
  oi16GbCache().clear();
#endif
}

static void tu_triOutIn16LaunchImpl(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                                    const half* wOut, const half* wIn,
                                    const float* gi, const float* bi, const float* go, const float* bo,
                                    const float* gin, const float* bin,
                                    int L, int Lp, int sms, cudaStream_t s, bool hacc, unsigned* ovf, int live, bool approx) {
  const uint64_t n = (uint64_t)L, np = (uint64_t)Lp;
  const uint64_t planesX = (live > 0 && live < CZ) ? (uint64_t)live : (uint64_t)CZ;   // (TMA zero-fills planes [live, CZ))
#if LF_OI16_BF16
  const bool useBf16 = !hacc && approx && LF_OI16_ACTIVE;
  const void* wOutPtr = useBf16 ? (const void*)oi16CachedBF16(wOut, (size_t)2 * CZ * CZ, s) : (const void*)wOut;
  const void* wInPtr  = useBf16 ? (const void*)oi16CachedBF16(wIn, (size_t)NAB * 64 * CZ, s) : (const void*)wIn;
  const uint2* ginbPtr = useBf16 ? oi16CachedGB(gin, bin, s) : nullptr;
  const CUtensorMapDataType wDtype = useBf16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
#else
  const bool useBf16 = false;
  const void* wOutPtr = wOut;
  const void* wInPtr  = wIn;
  const CUtensorMapDataType wDtype = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
#endif
  // Flat 1D contiguous path when Lp == L and 8 | L (so L*L is a multiple of 64): matches triIn90K/triOutG90K's
  // 1D grid (zero wasted right-edge tiles at e.g. 400/600/800/1200) and uses 100% contiguous pair TMA loads/stores.
  if (Lp == L && (L & 7) == 0) {
    const uint64_t n2 = n * n, nr = n2 / BJ;
    OI16Params p{};
    p.tm_x     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {(uint64_t)BJ, nr, planesX}, {(uint64_t)BJ * 2, n2 * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)BJ, nr},
                          {(uint64_t)CZ * 2, (uint64_t)BJ * CZ * 2}, {64, BJ, BI},
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zo    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)BJ, nr},
                          {(uint64_t)CZ * 2, (uint64_t)BJ * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_OI16_ACTIVE
    p.tm_w_out = oi16Map3(wDtype, wOutPtr, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#else
    p.tm_w_out = oi16Map3(wDtype, wOutPtr, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#endif
    p.tm_w_in  = oi16Map3(wDtype, wInPtr, {(uint64_t)CZ, (uint64_t)NAB * 64, 1},
                          {(uint64_t)CZ * 2, (uint64_t)NAB * 64 * CZ * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_ab    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {(uint64_t)BJ, nr, (uint64_t)2 * CZ}, {(uint64_t)BJ * 2, n2 * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gin = gin; p.bin = bin;
#if LF_OI16_BF16
    p.ginb = ginbPtr;
#endif
    p.n = (int)nr;
    p.tiles_i = 1;
#if LF_EF2_HOPPER_WAVE_GEN
    p.num_tiles = halveLast((int)((nr + BI - 1) / BI), sms, p.half0);
#else
    p.num_tiles = (int)((nr + BI - 1) / BI);
#endif
    p.eps = 1e-5f;
#if LF_EF2_HACC
    if (hacc) { OI16ParamsH ph{}; static_cast<OI16Params&>(ph) = p; ph.ovf = ovf; static thread_local bool rFH = false; launchOI16(triOutIn90F16K<OI16ParamsH, true, false>, ph, (unsigned)std::min(ph.num_tiles, sms), s, rFH); return; }
    if (useBf16) { static thread_local bool rFB = false; launchOI16(triOutIn90F16K<OI16Params, false, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rFB); return; }
    static thread_local bool rF = false;
    launchOI16(triOutIn90F16K<OI16Params, false, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rF);
#else
    (void)hacc; (void)ovf;
    if (useBf16) { static thread_local bool rFB = false; launchOI16(triOutIn90F16K<OI16Params, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rFB); return; }
    static thread_local bool rF = false;
    launchOI16(triOutIn90F16K<OI16Params, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rF);
#endif
    return;
  }
  const uint64_t sFast = n * CZ * 2, sSlow = (uint64_t)CZ * 2;
  auto fillBase = [&](OI16Params& p) {
    p.tm_x     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {np, np, planesX}, {np * 2, np * np * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                          {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zo    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                          {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_OI16_ACTIVE
    p.tm_w_out = oi16Map3(wDtype, wOutPtr, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#else
    p.tm_w_out = oi16Map3(wDtype, wOutPtr, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#endif
    p.tm_w_in  = oi16Map3(wDtype, wInPtr, {(uint64_t)CZ, (uint64_t)NAB * 64, 1},
                          {(uint64_t)CZ * 2, (uint64_t)NAB * 64 * CZ * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_ab    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {np, np, (uint64_t)2 * CZ}, {np * 2, np * np * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gin = gin; p.bin = bin;
#if LF_OI16_BF16
    p.ginb = ginbPtr;
#endif
    p.n = L;
    p.eps = 1e-5f;
  };
  const int rem = L & 63;
  const int eh = (rem > 0 && rem <= 16) ? 8 : (rem > 16 && rem <= 32) ? 4 : 0;
  const uint32_t ew = eh ? (uint32_t)(128 / eh) : 0u;
  const int full_tiles = (int)((n + BI - 1) / BI) * (int)((n + BJ - 1) / BJ);
  const int edge_body  = (int)((n + BI - 1) / BI) * (L / BJ);
  const int edge_tiles = eh ? (edge_body + (L + eh - 1) / eh) : full_tiles;
  if (L > 192 && eh && Lp >= (L / BJ) * BJ + (int)ew &&
      (edge_tiles + sms - 1) / sms < (full_tiles + sms - 1) / sms) {
    OI16EParams p{};
    fillBase(p);
    p.tiles_i = L / BJ;
    p.body_tiles = edge_body;
    p.eh = eh;
#if LF_EF2_HOPPER_WAVE_GEN
    p.num_tiles = halveLast(edge_tiles, sms, p.half0);
#else
    p.num_tiles = edge_tiles;
#endif
    p.tm_xe  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {np, np, planesX}, {np * 2, np * np * 2},
                        {ew, (uint32_t)(eh >> 1), 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                        {64, ew, (uint32_t)eh}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zoe = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                        {64, ew, (uint32_t)(eh >> 1)}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_abe = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {np, np, (uint64_t)2 * CZ}, {np * 2, np * np * 2},
                        {ew, (uint32_t)(eh >> 1), 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
#if LF_EF2_HACC
    if (hacc) { OI16EParamsH ph{}; static_cast<OI16EParams&>(ph) = p; ph.ovf = ovf; static thread_local bool rEH = false; launchOI16(triOutIn90F16K<OI16EParamsH, true, false>, ph, (unsigned)std::min(ph.num_tiles, sms), s, rEH); return; }
    if (useBf16) { static thread_local bool rEB = false; launchOI16(triOutIn90F16K<OI16EParams, false, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rEB); return; }
    static thread_local bool rE = false;
    launchOI16(triOutIn90F16K<OI16EParams, false, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rE);
#else
    if (useBf16) { static thread_local bool rEB = false; launchOI16(triOutIn90F16K<OI16EParams, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rEB); return; }
    static thread_local bool rE = false;
    launchOI16(triOutIn90F16K<OI16EParams, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rE);
#endif
    return;
  }
  OI16Params p{};
  fillBase(p);
  p.tiles_i = (int)((n + BJ - 1) / BJ);
#if LF_EF2_HOPPER_WAVE_GEN
  p.num_tiles = halveLast(full_tiles, sms, p.half0);
#else
  p.num_tiles = full_tiles;
#endif
#if LF_EF2_HACC
  if (hacc) { OI16ParamsH ph{}; static_cast<OI16Params&>(ph) = p; ph.ovf = ovf; static thread_local bool rBH = false; launchOI16(triOutIn90F16K<OI16ParamsH, true, false>, ph, (unsigned)std::min(ph.num_tiles, sms), s, rBH); return; }
  if (useBf16) { static thread_local bool rBB = false; launchOI16(triOutIn90F16K<OI16Params, false, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rBB); return; }
  static thread_local bool rB = false;
  launchOI16(triOutIn90F16K<OI16Params, false, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rB);
#else
  if (useBf16) { static thread_local bool rBB = false; launchOI16(triOutIn90F16K<OI16Params, true>, p, (unsigned)std::min(p.num_tiles, sms), s, rBB); return; }
  static thread_local bool rB = false;
  launchOI16(triOutIn90F16K<OI16Params, false>, p, (unsigned)std::min(p.num_tiles, sms), s, rB);
#endif
}

void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s, int live) {
  tu_triOutIn16LaunchImpl(prod, pair, ab, wOut, wIn, gi, bi, go, bo, gin, bin, L, Lp, sms, s, false, nullptr, live, false);
}
void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s, int live, bool approx) {
  tu_triOutIn16LaunchImpl(prod, pair, ab, wOut, wIn, gi, bi, go, bo, gin, bin, L, Lp, sms, s, false, nullptr, live, approx);
}
#if LF_EF2_HACC
void tu_triOutIn16LaunchHacc(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                             const half* wOut, const half* wIn,
                             const float* gi, const float* bi, const float* go, const float* bo,
                             const float* gin, const float* bin,
                             int L, int Lp, int sms, cudaStream_t s, unsigned* ovf) {
  tu_triOutIn16LaunchImpl(prod, pair, ab, wOut, wIn, gi, bi, go, bo, gin, bin, L, Lp, sms, s, true, ovf, 0, false);
}
#endif
#endif

#if LF_TRANS256_HACC
// Persistent 16-bit HACC (FP16-accum) C=256 SwiGLU pairTransition for Hopper (sm_90a):
//   - TMA gathers W1 (64a|64b) into a 3x32 KiB K=128 ring -> m64n128k16.f16.f16.f16 (32 regs)
//   - Fast SFU silu(a)*b*0.25 directly into RS-WGMMA A-fragments hf[4][4] (ZERO sH SMEM round-trip!)
//   - W2 in a 2x32 KiB ring -> m64n256k16.f16.f16.f16 RS-WGMMA (64 regs vs 128 regs FP32!)
//   - W2(j-1) overlapped with W1(j)[0], CL2 TMA weight multicast, L2 next-tile prefetch, TMA residual epilogue.
struct Trans256HaccP {
  CUtensorMap tm_w1, tm_w2, tm_o;
  const void* x;
  const float* gamma;
  const float* beta;
  long long P;
  int num_tiles;
  float eps, inv2;
  unsigned* ovf;
#if LF_LIVE_UNITS_256_GRAN
  int ti;
#endif
};

constexpr int TH_BM = 128, TH_W1_STG = 32768, TH_W1_NST = 3, TH_W2_STG = 32768, TH_W2_NST = 2;
constexpr int TH_SMEM = TH_BM * CZ * 2 + TH_W1_NST * TH_W1_STG + TH_W2_NST * TH_W2_STG + 2 * CZ * 4 + 128;
static_assert(TH_SMEM <= 232448, "transIn90HaccK shared memory");

#if LF_TRI90

T90_DEVI void thSts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
T90_DEVI void thTma3Mcast(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, 0}], [%2], %5;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
T90_DEVI void thMbarArriveRemote(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(smem_u32(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}
template <int N> T90_DEVI void thFenceU(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
T90_DEVI uint32_t thSiluMulH2Sc025(uint32_t a, uint32_t b) {
  constexpr uint32_t C_HALF = 0x38003800u;   // __half2(0.5, 0.5)
  constexpr uint32_t C_125  = 0x30003000u;   // __half2(0.125, 0.125)
  uint32_t t, out;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(t) : "r"(a), "r"(C_HALF));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(t));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(C_125));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(t) : "r"(a), "r"(t));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(t), "r"(b));
  return out;
}
T90_DEVI uint32_t thAddH2ToBf16(uint32_t px, uint32_t ax, float sc) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ax));
  return pack_bf16(fmaf(a.x, sc, bflo(px)), fmaf(a.y, sc, bfhi(px)));
}

template <int OA, int OB, int SD>
T90_DEVI void thMma128s16h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}

template <int OFF>
T90_DEVI void thMma256r16h(uint32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 {"
    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
    "{%64,%65,%66,%67}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif

template <int TIK, bool CL2>
__global__ void __launch_bounds__(NTHR, 1) transIn90HaccK(const __grid_constant__ Trans256HaccP p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem;
  uint8_t* sW1 = sX  + TH_BM * CZ * 2;
  uint8_t* sW2 = sW1 + TH_W1_NST * TH_W1_STG;
  float* sG = reinterpret_cast<float*>(sW2 + TH_W2_NST * TH_W2_STG);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *w1F = bars, *w1E = bars + TH_W1_NST;
  uint64_t *w2F = w1E + TH_W1_NST, *w2E = w2F + TH_W2_NST;
  uint64_t *residual = w2E + TH_W2_NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? ((uint32_t)blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.num_tiles + 1) / 2) : p.num_tiles;
  const int nIter = clTiles > clId ? (clTiles - clId + clStride - 1) / clStride : 0;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < TH_W1_NST; ++s) { mbar_init(w1F + s, 1); mbar_init(w1E + s, CL2 ? 4 : 2); }
    for (int s = 0; s < TH_W2_NST; ++s) { mbar_init(w2F + s, 1); mbar_init(w2E + s, CL2 ? 4 : 2); }
    mbar_init(residual, 1); mbar_init(residual + 1, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#if LF_LIVE_UNITS_256_GRAN
  const int NHCr = (TIK ? TIK : p.ti) / 64;
#else
  constexpr int NHCr = TIK / 64;
#endif
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      int w1s = 0, w2s = 0; uint32_t w1p = 0, w2p = 0;
      auto loadW1 = [&](int j) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          if (w1p) mbar_wait(w1E + w1s, (w1p - 1u) & 1u);
          mbar_expect(w1F + w1s, TH_W1_STG);
          uint8_t* dst = sW1 + w1s * TH_W1_STG;
          if constexpr (CL2) {
            if (rank == 0u) {
              thTma3Mcast(dst,         &p.tm_w1, w1F + w1s, 128 * kh,      64 * j, 3u);
              thTma3Mcast(dst + 16384, &p.tm_w1, w1F + w1s, 128 * kh + 64, 64 * j, 3u);
            }
          } else {
            tma_load_3d(dst,         &p.tm_w1, w1F + w1s, 128 * kh,      64 * j, 0);
            tma_load_3d(dst + 16384, &p.tm_w1, w1F + w1s, 128 * kh + 64, 64 * j, 0);
          }
          if (++w1s == TH_W1_NST) { w1s = 0; ++w1p; }
        }
      };
      auto loadW2 = [&](int j) {
        if (w2p) mbar_wait(w2E + w2s, (w2p - 1u) & 1u);
        mbar_expect(w2F + w2s, TH_W2_STG);
        if constexpr (CL2) {
          if (rank == 0u) thTma3Mcast(sW2 + w2s * TH_W2_STG, &p.tm_w2, w2F + w2s, 64 * j, 0, 3u);
        } else {
          tma_load_3d(sW2 + w2s * TH_W2_STG, &p.tm_w2, w2F + w2s, 64 * j, 0, 0);
        }
        if (++w2s == TH_W2_NST) { w2s = 0; ++w2p; }
      };
      for (int t = 0; t < nIter; ++t) {
        loadW1(0);
        for (int j = 1; j < NHCr; ++j) {
          loadW1(j);
          loadW2(j - 1);
        }
        loadW2(NHCr - 1);
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW1_u = smem_u32(sW1), sW2_u = smem_u32(sW2);
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  auto arriveE = [&](uint64_t* b) {
    if (elect) {
      mbar_arrive(b);
      if constexpr (CL2) thMbarArriveRemote(b, peer);
    }
  };
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  int w1s = 0, w2s = 0; uint32_t w1p = 0, w2p = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long rt = CL2 ? ((long long)(clId + t * clStride) * 2 + (long long)rank)
                             : ((long long)blockIdx.x + (long long)t * gridDim.x);
    const long long row0 = rt * TH_BM;
    if (t > 0) {
      if (elect) tma_wait_read0();
      named_bar_sync(bar, 128);
    }
    if (cw == 0 && wiw == 0 && lane == 0) {
      const long long nrt = CL2 ? ((long long)(clId + (t + 1) * clStride) * 2 + (long long)rank)
                                : ((long long)blockIdx.x + (long long)(t + 1) * gridDim.x);
      const long long nrow0 = nrt * TH_BM;
      if (nrow0 < p.P) {
        const long long rows = (p.P - nrow0) < TH_BM ? (p.P - nrow0) : TH_BM;
        const char* src = reinterpret_cast<const char*>(p.x) + (size_t)nrow0 * CZ * 2;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(src), "r"((uint32_t)((size_t)rows * CZ * 2)) : "memory");
      }
    }
    // LayerNorm 16 rows per warp into swizzled f16 sX (all 16 loads in flight at once).
    {
      uint4 raw[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + u;
        raw[u] = row < p.P ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + row * CZ + 8 * lane)
                           : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const uint4 x = raw[u];
        float v[8];
        v[0] = bflo(x.x); v[1] = bfhi(x.x); v[2] = bflo(x.y); v[3] = bfhi(x.y);
        v[4] = bflo(x.z); v[5] = bfhi(x.z); v[6] = bflo(x.w); v[7] = bfhi(x.w);
        float s = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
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
        const int trow = 64 * cw + 16 * wiw + u;
        thSts128(sX_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), h);
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    uint32_t out[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) out[e] = 0u;
    thFenceU(out);
    uint32_t hf0[4][4], hf1[4][4];
    int prevW2s = -1;
    auto runW1 = [&](uint32_t (&ab)[32], int& prevW1s) {
      {
        mbar_wait(w1F + w1s, w1p & 1u);
        const uint64_t da = smem_desc(sX_u + (uint32_t)(cw * 8192));
        const uint64_t db = smem_desc(sW1_u + (uint32_t)(w1s * TH_W1_STG));
        const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        wgmma_fence();
        thMma128s16h<0,     0,     0>(ab, alo, ahi, blo, bhi);
        thMma128s16h<32,    32,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<64,    64,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<96,    96,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16384, 16384, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16416, 16416, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16448, 16448, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16480, 16480, 1>(ab, alo, ahi, blo, bhi);
        wgmma_commit();
        if (prevW2s >= 0) {
          wgmma_wait1();
          arriveE(w2E + prevW2s);
          prevW2s = -1;
        }
        prevW1s = w1s;
        if (++w1s == TH_W1_NST) { w1s = 0; ++w1p; }
      }
      {
        mbar_wait(w1F + w1s, w1p & 1u);
        const uint64_t da = smem_desc(sX_u + (uint32_t)(2 * 16384 + cw * 8192));
        const uint64_t db = smem_desc(sW1_u + (uint32_t)(w1s * TH_W1_STG));
        const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        wgmma_fence();
        thMma128s16h<0,     0,     1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<32,    32,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<64,    64,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<96,    96,    1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16384, 16384, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16416, 16416, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16448, 16448, 1>(ab, alo, ahi, blo, bhi);
        thMma128s16h<16480, 16480, 1>(ab, alo, ahi, blo, bhi);
        wgmma_commit();
        wgmma_wait1();
        arriveE(w1E + prevW1s);
        prevW1s = w1s;
        if (++w1s == TH_W1_NST) { w1s = 0; ++w1p; }
      }
    };
    auto fireW2 = [&](uint32_t (&hf)[4][4]) {
      mbar_wait(w2F + w2s, w2p & 1u);
      wgmma_fence();
      const uint64_t d3 = smem_desc(sW2_u + (uint32_t)(w2s * TH_W2_STG));
      const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
      thMma256r16h<0>(out, hf[0], lo, hi);
      thMma256r16h<32>(out, hf[1], lo, hi);
      thMma256r16h<64>(out, hf[2], lo, hi);
      thMma256r16h<96>(out, hf[3], lo, hi);
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 4; ++s) thFenceU(hf[s]);
      prevW2s = w2s;
      if (++w2s == TH_W2_NST) { w2s = 0; ++w2p; }
    };
    auto siluPack = [&](uint32_t (&ab)[32], uint32_t (&hf)[4][4]) {
      thFenceU(ab);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = thSiluMulH2Sc025(ab[2 * c0 + 0], ab[16 + 2 * c0 + 0]);
        hf[s][1] = thSiluMulH2Sc025(ab[2 * c0 + 1], ab[16 + 2 * c0 + 1]);
        hf[s][2] = thSiluMulH2Sc025(ab[2 * c1 + 0], ab[16 + 2 * c1 + 0]);
        hf[s][3] = thSiluMulH2Sc025(ab[2 * c1 + 1], ab[16 + 2 * c1 + 1]);
      }
    };
    // Prologue: W1(0) -> hf0
    {
      uint32_t ab[32]; int prevW1s = -1;
      runW1(ab, prevW1s);
      wgmma_wait0();
      arriveE(w1E + prevW1s);
      siluPack(ab, hf0);
    }
    // Zero-bubble stride-2 loop: SiLU(j) runs 100% hidden behind W2(j-1)!
#pragma unroll 1
    for (int j = 1; j + 1 < NHCr; j += 2) {
      {
        uint32_t ab[32]; int prevW1s = -1;
        runW1(ab, prevW1s);
        fireW2(hf0);
        wgmma_wait1();
        arriveE(w1E + prevW1s);
        siluPack(ab, hf1);
      }
      {
        uint32_t ab[32]; int prevW1s = -1;
        runW1(ab, prevW1s);
        fireW2(hf1);
        wgmma_wait1();
        arriveE(w1E + prevW1s);
        siluPack(ab, hf0);
      }
    }
    // Final slice j = NHCr - 1: W1(last) -> fire W2(last-1) -> reload residual + SiLU(last) hidden -> fire W2(last)!
    {
      uint32_t ab[32]; int prevW1s = -1;
      runW1(ab, prevW1s);
      fireW2(hf0);
      wgmma_wait1();
      arriveE(w1E + prevW1s);
      named_bar_sync(bar, 128);
      if (elect) {
        mbar_expect(residual + cw, 32768);
#pragma unroll
        for (int sl = 0; sl < 4; ++sl)
          tma_load_3d(sX + sl * 16384 + cw * 8192, &p.tm_o, residual + cw, 64 * sl, (int)row0 + 64 * cw, 0);
      }
      siluPack(ab, hf1);
      wgmma_wait0();
      arriveE(w2E + prevW2s);
      prevW2s = -1;
      fireW2(hf1);
    }
    wgmma_wait0();
    arriveE(w2E + prevW2s);
    thFenceU(out);
    mbar_wait(residual + cw, t & 1);
    const uint32_t rl = (uint32_t)(64 * cw + 16 * wiw + g);
    const float inv2 = p.inv2;
    // Neither MMA saturates. Non-finite inputs propagate through the
    // half products to the final accumulator. Check only real output rows.
    uint32_t bad0 = 0, bad1 = 0;
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      bad0 |= (out[2 * nb + 0] & 0x7c007c00u) + 0x04000400u;
      bad1 |= (out[2 * nb + 1] & 0x7c007c00u) + 0x04000400u;
      const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sX + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      *r0 = thAddH2ToBf16(*r0, out[2 * nb + 0], inv2);
      *r1 = thAddH2ToBf16(*r1, out[2 * nb + 1], inv2);
    }
    const bool bad = ((bad0 & 0x80008000u) && row0 + rl < p.P) ||
                     ((bad1 & 0x80008000u) && row0 + rl + 8 < p.P);
    if (__any_sync(0xffffffffu, bad) && lane == 0) atomicOr(p.ovf, 1u);
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect && row0 + 64 * cw < p.P) {
      const int wgRow = (int)(row0 + 64 * cw);
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, wgRow, 0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}

template <int TIK>
static void launchTrans256One(const Trans256HaccP& p, int sms, cudaStream_t s) {
  static const bool clOk = [] {
    int dev = 0, cl = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
    return cl != 0;
  }();
  if (clOk && p.num_tiles >= 2 && (sms & 1) == 0) {
    static thread_local bool readyCl = false;
    lf_tu::setSmemOnce((transIn90HaccK<TIK, true>), readyCl, (size_t)TH_SMEM, "tri90::transIn90HaccK<CL2>");
    const int clTiles = (p.num_tiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = TH_SMEM; cfg.stream = s;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, (transIn90HaccK<TIK, true>), p);
    if (e != cudaSuccess) { fprintf(stderr, "transIn90HaccK<%d,CL2> launch failed: %s\n", TIK, cudaGetErrorString(e)); exit(1); }
    return;
  }
  static thread_local bool ready = false;
  lf_tu::setSmemOnce((transIn90HaccK<TIK, false>), ready, (size_t)TH_SMEM, "tri90::transIn90HaccK");
  const unsigned grid = (unsigned)std::min(p.num_tiles, sms);
  transIn90HaccK<TIK, false><<<grid, NTHR, TH_SMEM, s>>>(p);
}

void tu_launchTrans256Hacc(int TI, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const CUtensorMap& tm_o, const void* x, const float* gamma,
                           const float* beta, long long P, int sms, unsigned* ovf, cudaStream_t s) {
#if LF_LIVE_UNITS_256_GRAN
  Trans256HaccP p{ tm_w1, tm_w2, tm_o, x, gamma, beta, P, (int)((P + 127) / 128), 1e-5f, 4.f, ovf, TI };
  if (TI == 512) launchTrans256One<512>(p, sms, s);
  else if (TI != 1024 && TI >= 128 && TI <= 1024 && (TI % 128) == 0) launchTrans256One<0>(p, sms, s);
  else           launchTrans256One<1024>(p, sms, s);
#else
  Trans256HaccP p{ tm_w1, tm_w2, tm_o, x, gamma, beta, P, (int)((P + 127) / 128), 1e-5f, 4.f, ovf };
  if (TI == 512) launchTrans256One<512>(p, sms, s);
  else           launchTrans256One<1024>(p, sms, s);
#endif
}
#endif
}  // namespace tri90
