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
#include "triin90.cuh"

namespace tri90 {
constexpr int TI = 1024, BH = 64, NHC = TI / BH;                    // hidden width, its slices
constexpr int T_BM = 128, T_SLOT = 32768, T_NSLOT = 5, T_NSLOT_SR = 4;
constexpr int T_SMEM = T_BM * CZ * 2 + T_NSLOT * T_SLOT + 2 * CZ * 4 + 128;
static_assert(T_SMEM <= 232448, "transition shared memory");
static_assert(T_BM * CZ + T_BM * CZ * 2 + T_NSLOT_SR * T_SLOT + 2 * CZ * 4 + 128 == T_SMEM, "transition sR shared memory");
constexpr int STG_LD = 36, STG_WARP = 16 * STG_LD * 4;            // a warp's epilogue staging: [16 rows][32 cols] f32, rows padded to 36
constexpr int O_SMEM = 2 * 64 * CZ * 2 + CZ * CZ * 2 + 2 * CZ * 4 + 128;   // the product tile, W_out resident, the centre norm's affine
static_assert(O_SMEM <= 232448, "output kernel shared memory");

struct TParams { CUtensorMap tm_w1, tm_w2, tm_o; const void* x; const float* gamma; const float* beta; long long P; int num_tiles; float eps; float inv; float inv2; void* dst; };   // inv2: W8's down projection, 1 / (4 x W2's scale)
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
template <int... Is>
T90_DEVI void chainSS_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif
// D[64 x 64 f32] += A[64 x 32] B[32 x 64], e4m3, both shared-memory descriptors (lo, hi) and an immediate byte offset each
template <int OFFA, int OFFB>
T90_DEVI void mma64s8(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
// a 256-deep e4m3 chain: A this warpgroup's rows (two slabs of 128 k, 16 KB apart), B a [64 n][256 k] slice (two chunks 8 KB apart)
template <int... Is>
T90_DEVI void chainSS8_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s8<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS8(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS8_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS / 2>{});
}
// W8: the up-projections on e4m3 operands - the LayerNorm'd tile at x16 (a byte a channel: two slabs), W1 at a power-of-two scale, a
// slice's a rows and b rows in ONE ring slot - at twice the tensor cores' rate; the down projection e4m3 as well (below)
// TIK: the hidden width (1,024; chai-1's 512) - a template parameter: as a kernel argument it cost ESMFold2's trunk 1%
template <bool ZB, bool W8 = false, int TIK = TI>
__global__ void __launch_bounds__(NTHR, 1) transIn90K(const __grid_constant__ TParams p) {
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
  if (tid == 0) {
    for (int s = 0; s < T_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: W1a_j, W1b_j, W2_j for every slice of every tile
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      constexpr int PER = W8 ? 2 : 3;
      constexpr int NHCr = TIK / BH, TIr = TIK;
      const uint32_t total = (uint32_t)nIter * NHCr * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % T_NSLOT; const uint32_t u = w / T_NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHCr, h = w % PER;
        mbar_expect(wFull + s, (W8 && h == 1) ? T_SLOT / 2 : T_SLOT);      // (W8: W2's slice is [256 n][64 k] bytes)
        uint8_t* dst = sW + s * T_SLOT;
        if constexpr (W8) {
          if (h == 0) {                                   // a's [64 n][256 k] bytes (two chunks), then b's
#pragma unroll
            for (int ab = 0; ab < 2; ++ab) {
              tma_load_3d(dst + ab * 16384, &p.tm_w1, wFull + s, 0, ab * TIr + 64 * j, 0);
              tma_load_3d(dst + ab * 16384 + 8192, &p.tm_w1, wFull + s, 128, ab * TIr + 64 * j, 0);
            }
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
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM;
    if (t > 0) named_bar_sync(bar, 128);                  // (every warp's staging done before the tile's rows are written over it)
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
      for (int j = 0; j < TIK / BH; ++j, w += 2) {
        const int s1 = w % T_NSLOT, s2 = (w + 1) % T_NSLOT;
        const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT;
#pragma unroll
        for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
        fence_regs(a); fence_regs(b);
        mbar_wait(wFull + s1, (w / T_NSLOT) & 1);
        wgmma_fence();
        chainSS8(a, dxa, smem_desc(w1));
        wgmma_commit();                                   // (a's chain its own group: silu(a) runs under b's)
        wgmma_fence();
        chainSS8(b, dxa, smem_desc(w1 + 16384));
        wgmma_commit();
        wgmma_wait1();                                    // a retired (and the previous slice's down projection before it)
        fence_regs(a);
        __syncwarp();
        if (lane == 0 && j > 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT);
        const float hinv = 0.5f * p.inv, hsi = 2.f * p.inv * p.inv;   // (p.inv is an exact power of 2: folded scales are bit-exact)
        float sl[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) sl[e] = a[e] * fmaf(hsi, tanhf_(a[e] * hinv), hsi);
        wgmma_wait0();
        fence_regs(b);
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + s1);
        // the gated slice e4m3 at x4 (saturating at +-112) in the k32 fragment's registers: a register four k of one row, this thread's
        // eight values of a 32-k step in ln_regs8's order - position 16 h + 4 q + i holds hidden channel 16 h + 8 (i >> 1) + 2 q + (i & 1),
        // and W2's k axis is packed the same (transW2e4K)
        uint32_t hf[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
            auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
            hf[s][2 * h] = e2(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]) | (e2(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]) << 16);
            hf[s][2 * h + 1] = e2(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]) | (e2(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]) << 16);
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
#pragma unroll 1
    for (int j = 0; j < TIK / BH; ++j, w += 3) {
      const int s1 = w % T_NSLOT, s2 = (w + 1) % T_NSLOT, s3 = (w + 2) % T_NSLOT;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT, w3 = sW_u + s3 * T_SLOT;
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
      fence_regs(a); fence_regs(b);
      mbar_wait(wFull + s1, (w / T_NSLOT) & 1);
      wgmma_fence();
      chainSS(a, dxa, smem_desc(w1));
      wgmma_commit();                                     // (a's chain its own group: silu(a) runs under b's)
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT) & 1);
      wgmma_fence();
      chainSS(b, dxa, smem_desc(w2));
      wgmma_commit();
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
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// In-place bf16 + W8 transition keeping raw bf16 rows in sR (64 KB) alongside e4m3 sX (32 KB) and a 4-slot weight ring (128 KB):
// eliminates the second HBM read of the pair in the epilogue (134 MB/call at 512, 537 MB/call at 1,024) and writes back by TMA store.
// Bit-identical to transIn90K<true, true> (matches its f16 intermediate in LN -> e4m3).
template <int TIK = TI>
__global__ void __launch_bounds__(NTHR, 1) transIn90SRK(const __grid_constant__ TParams p) {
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
      constexpr int PER = 2, NHCr = TIK / BH, TIr = TIK;
      const uint32_t total = (uint32_t)nIter * NHCr * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % T_NSLOT_SR; const uint32_t u = w / T_NSLOT_SR;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHCr, h = w % PER;
        mbar_expect(wFull + s, h == 1 ? T_SLOT / 2 : T_SLOT);
        uint8_t* dst = sW + s * T_SLOT;
        if (h == 0) {
#pragma unroll
          for (int ab = 0; ab < 2; ++ab) {
            tma_load_3d(dst + ab * 16384, &p.tm_w1, wFull + s, 0, ab * TIr + 64 * j, 0);
            tma_load_3d(dst + ab * 16384 + 8192, &p.tm_w1, wFull + s, 128, ab * TIr + 64 * j, 0);
          }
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
  const float hinv = 0.5f * p.inv, hsi = 2.f * p.inv * p.inv;   // (p.inv is an exact power of 2: folded scales are bit-exact)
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
          sts128(sR_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), x);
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
    float out[128], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 128; ++e) out[e] = 0.f;
    fence_regs(out);
#pragma unroll 1
    for (int j = 0; j < TIK / BH; ++j, w += 2) {
      const int s1 = w % T_NSLOT_SR, s2 = (w + 1) % T_NSLOT_SR;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT;
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
      fence_regs(a); fence_regs(b);
      mbar_wait(wFull + s1, (w / T_NSLOT_SR) & 1);
      wgmma_fence();
      chainSS8(a, dxa, smem_desc(w1));
      wgmma_commit();
      wgmma_fence();
      chainSS8(b, dxa, smem_desc(w1 + 16384));
      wgmma_commit();
      wgmma_wait1();
      fence_regs(a);
      __syncwarp();
      if (lane == 0 && j > 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT_SR);
      float sl[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sl[e] = a[e] * fmaf(hsi, tanhf_(a[e] * hinv), hsi);
      wgmma_wait0();
      fence_regs(b);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s1);
      uint32_t hf[2][4];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
          auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
          hf[s][2 * h] = e2(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]) | (e2(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]) << 16);
          hf[s][2 * h + 1] = e2(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]) | (e2(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]) << 16);
        }
      }
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT_SR) & 1);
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

template <bool ZB>
__global__ void __launch_bounds__(NTHR, 1) triOut90K(const __grid_constant__ OParams p) {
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


// ---------------------------------------------------------------- the output kernel with the gate (a bf16 pair): out = z + (LN_c(X) W_o) * sigmoid(LN_in(z) W_og)
constexpr int G_SLOT = 16384, G_NSLOT = 4;
constexpr int G_OUT = 2048;                                     // a consumer warp's output staging: [16 tok][64 ch] bf16, 128-byte swizzled rows
constexpr int G_SMEM = 2 * 64 * CZ * 2 + BMT * CZ * 2 + G_NSLOT * G_SLOT + 8 * G_OUT + 4 * CZ * 4 + 256;   // (18 barriers: 144 bytes)
static_assert(G_SMEM <= 232448, "gated output kernel shared memory");
struct GParams { CUtensorMap tm_x, tm_z, tm_w, tm_o, tm_w8; const float *gi, *bi, *go, *bo; void* pair; int nr, nc, tiles_j, num_tiles; float eps;
                 const __nv_bfloat16* dst; float invG, invP; };   // (triin90.cuh's grid(); dst: the residual's own pair where it is not the one read - chai-1's parallel updates)
#if LF_TRI90
template <int OFF>
T90_DEVI void mma32r(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// ...with e4m3 operands, 32 k a step: A's registers as ln_regs8 lays them
template <int OFF>
T90_DEVI void mma32r8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}

// a 256-deep chain of m64n32 products against a [32 n][256 k] block (k-chunks of [32][64], 4 KB apart)
template <int... Is>
T90_DEVI void chain32_(float (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r<(Is >> 2) * 4096 + (Is & 3) * 32>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t d) {
  chain32_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS>{});
}
// ...against a [32 n][256 k] e4m3 block: k-chunks of [32][128], 4 KB apart
template <int... Is>
T90_DEVI void chain32e_(float (&acc)[16], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r8<(Is >> 2) * 4096 + (Is & 3) * 32>(acc, f[Is], lo, hi), ...);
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
#endif
// E8: both products on e4m3 operands - LN_in(z) and LN_c(X) e4m3 at x16 in the k32 fragments' registers (ln_regs8), the weights e4m3
// at a power-of-two scale each with their k in the fragments' order (pack8K), half the weight bytes a block
template <int E8M = 0>            // (bit 0: the gate's product e4m3, bit 1: the projection's)
__global__ void __launch_bounds__(NTHR, 1) triOutG90K(const __grid_constant__ GParams p) {
  constexpr bool E8G = E8M & 1, E8P = E8M & 2;
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // per warpgroup [256 ch][64 tok] bf16 (4 boxes of [64 ch][64 tok])
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                     // the pair tile [128 tok][256 ch] bf16 as 4 chunks of [128 tok][64 ch]
  uint8_t* sW = sZ + BMT * CZ * 2;                        // ring: W_og or W_o rows of one 32-channel output block, [32 n][256 k] f16
  uint8_t* sO = sW + G_NSLOT * G_SLOT;                    // output staging, a 2 KB buffer a consumer warp (1 KB-aligned: the swizzle's period)
  float* sGi = reinterpret_cast<float*>(sO + 8 * G_OUT);
  float *sBi = sGi + CZ, *sGo = sBi + CZ, *sBo = sGo + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBo + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 6, *wFull = bars + 10, *wEmpty = bars + 10 + G_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i]; }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    for (int c = 0; c < 4; ++c) { mbar_init(zFull + c, 1); mbar_init(zEmpty + c, 4 * NCWG); }
    for (int s = 0; s < G_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {                         // the product tile, as the last tile freed it
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 2 * 64 * CZ * 2);
        for (int c = 0; c < NCWG; ++c)
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, xFull, j0, i0 + c, 64 * cb);
      }
    } else if (warp == 0 && lane == 0) {                  // the pair tile chunk by chunk, each as the last tile freed it
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        for (int kc = 0; kc < 4; ++kc) {
          if (it > 0) mbar_wait(zEmpty + kc, (it - 1) & 1);
          mbar_expect(zFull + kc, CHUNK_BYTES);
          tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull + kc, 64 * kc, j0, i0);
        }
      }
    } else if (warp == 1 && lane == 0) {                  // per output block b: W_og's rows 32 b .. +31, then W_o's
      const uint32_t total = (uint32_t)nIter * 16;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % G_NSLOT; const uint32_t u = w / G_NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        const int b = (w % 16) >> 1, kind = w & 1;
        const bool k8 = kind ? E8P : E8G;
        mbar_expect(wFull + s, k8 ? G_SLOT / 2 : G_SLOT);
        if (k8) {
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(sW + s * G_SLOT + kc * 4096, &p.tm_w8, wFull + s, 128 * kc, kind * CZ + 32 * b, 0);
        } else {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + s * G_SLOT + kc * 4096, &p.tm_w, wFull + s, 64 * kc, kind * CZ + 32 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + g, rowB = rowA + 8;
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int i = i0 + cw, jA = j0 + 16 * wiw + g, jB = jA + 8;
    const bool vA = i < p.nr && jA < p.nc, vB = i < p.nr && jB < p.nc;
    uint32_t fz[KS][4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) mbar_wait(zFull + kc, t & 1);
    uint32_t ez[KS / 2][4], ex[KS / 2][4];
    if constexpr (E8G) {                                  // (the raw bf16 fragments, as triIn90K's W8 reads them, then their LayerNorm e4m3)
      const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fz[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
      ln_regs8(ez, fz, sGi, sBi, lane, p.eps);
    } else
    ln_frag(fz, sZ_u, rho0, sGi, sBi, lane, p.eps);       // LN_in(z): the gate's operand
    mbar_wait(xFull, t & 1);
    uint32_t fx[KS][4];                                   // LN_centre(X): the projection's operand, in registers beside the gate's
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int ch = 16 * ks + 8 * (m >> 1) + r8;
      ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + swz128((uint32_t)(ch & 63), (uint32_t)((2 * wiw + (m & 1)) * 16)));
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(xEmpty);                   // the product tile is in registers: the producer may load the next
    if constexpr (E8P) ln_regs8(ex, fx, sGo, sBo, lane, p.eps); else ln_regs(fx, sGo, sBo, lane, p.eps);
    uint8_t* ob = sO + (warp - 4) * G_OUT;                // this warp's [16 tok][64 ch] staging: rows g and g + 8
    const uint32_t ob_u = smem_u32(ob);
    (void)vA; (void)vB;
#pragma unroll 1
    for (int b = 0; b < 8; ++b, w += 2) {
      const int sg = w % G_NSLOT, sp = (w + 1) % G_NSLOT;
      float ag[16], ap[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) { ag[e] = 0.f; ap[e] = 0.f; }
      fence_regs(ag); fence_regs(ap);
      mbar_wait(wFull + sg, (w / G_NSLOT) & 1);
      wgmma_fence();
      if constexpr (E8G) chain32e(ag, ez, smem_desc(sW_u + sg * G_SLOT)); else chain32(ag, fz, smem_desc(sW_u + sg * G_SLOT));
      wgmma_commit();
      mbar_wait(wFull + sp, ((w + 1) / G_NSLOT) & 1);
      wgmma_fence();
      if constexpr (E8P) chain32e(ap, ex, smem_desc(sW_u + sp * G_SLOT)); else chain32(ap, fx, smem_desc(sW_u + sp * G_SLOT));
      wgmma_commit();
      // the residual from the pair tile, read under the MMAs in the accumulator's layout (rows g and g + 8 of this warp's 16, columns
      // 32 b + 8 c + 2 q): two ldmatrix of four 8x8 matrices - (rows 0-7, c), (rows 8-15, c), (rows 0-7, c + 1), (rows 8-15, c + 1)
      uint32_t rA[4], rB[4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
        uint32_t r4[4];
        ldsm_x4(r4, sZ_u + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
        rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
      }
      if (p.dst) {                                        // (the residual is another pair's: its values straight from memory, zeros past the grid)
        const bool okA = i < p.nr && jA < p.nc, okB = i < p.nr && jB < p.nc;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int col = 32 * b + 8 * c + 2 * q;
          rA[c] = okA ? *reinterpret_cast<const uint32_t*>(p.dst + ((size_t)i * p.nc + jA) * CZ + col) : 0u;
          rB[c] = okB ? *reinterpret_cast<const uint32_t*>(p.dst + ((size_t)i * p.nc + jB) * CZ + col) : 0u;
        }
      }
      wgmma_wait1();
      fence_regs(ag);
      const float hinvG = E8G ? 0.5f * p.invG : 0.5f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * hinvG), 0.5f);
      wgmma_wait0();
      fence_regs(ap);
      if constexpr (E8P) {
#pragma unroll
        for (int e = 0; e < 16; ++e) ap[e] *= p.invP;
      }
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + sg); mbar_arrive(wEmpty + sp); }
      if (b & 1) {                                        // chunk b / 2's last residual read: the producer may refill it
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(zEmpty + (b >> 1));
      }
      if (!(b & 1)) {                                     // a new pair of blocks: the last store from this buffer has read it
        if (lane == 0) tma_wait_read0();
        __syncwarp();
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {                       // (TMA clips a token or row past the chain: no validity test here)
        const uint32_t cb = (uint32_t)((32 * (b & 1) + 8 * c + 2 * q) * 2);
        sts32(ob_u + swz128((uint32_t)g, cb), pack_bf16(bflo(rA[c]) + ap[4 * c + 0] * ag[4 * c + 0], bfhi(rA[c]) + ap[4 * c + 1] * ag[4 * c + 1]));
        sts32(ob_u + swz128((uint32_t)g + 8, cb), pack_bf16(bflo(rB[c]) + ap[4 * c + 2] * ag[4 * c + 2], bfhi(rB[c]) + ap[4 * c + 3] * ag[4 * c + 3]));
      }
      if (b & 1) {                                        // the pair's 64 channels of this warp's 16 tokens, one bulk store
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) { tma_store_3d(&p.tm_o, ob, 64 * (b >> 1), j0 + 16 * wiw, i); tma_commit(); }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
#pragma unroll
    for (int ks = 0; ks < KS / 2; ++ks) { fence_regs(ez[ks]); fence_regs(ex[ks]); }
  }
  if (lane == 0) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
__global__ void transposeHK(const half* __restrict__ in, int R, int C, half* __restrict__ out) {   // out[c][r] = in[r][c]
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)R * C) return;
  const size_t c = e / R, r = e % R;
  out[e] = in[r * C + c];
}
inline half* transposed(const half* in, int R, int C) {
  half* out = wpool<half>((size_t)R * C);
  transposeHK<<<(unsigned)(((size_t)R * C + 255) / 256), 256, 0, STREAM>>>(in, R, C, out);
  return out;
}
inline int smCount() { static const int s = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }(); return s; }

// ---------------------------------------------------------------- host: the pair transition, from 64 x 64 rows on Hopper (tri90::use's floor)
inline bool useTrans(size_t P, int I) { static const bool hopper = hopperKernels(); return hopper && I == TI && P >= (size_t)64 * 64; }
// W1 [2 TI][CZ] e4m3 at `scale` (the largest power of two that keeps it in range), for transIn90K's W8
__global__ void transW1e4K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t n) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const __nv_fp8_e4m3 v(__half2float(w[e]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// W2 [CZ (n)][TI (k)] e4m3 at `scale`, a row's k in the order the kernel lays its gated slice (pack8K's)
__global__ void transW2e4K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t n, int TI) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int pos = (int)(e % TI), step = pos >> 5, ww = pos & 31, hh = ww >> 4, t = (ww >> 2) & 3, j = ww & 3;
  const int k = 32 * step + 16 * hh + 8 * (j >> 1) + 2 * t + (j & 1);
  const __nv_fp8_e4m3 v(__half2float(w[e - pos + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
struct TransW { half *w1 = nullptr, *w2 = nullptr; uint8_t *w1e = nullptr, *w2e = nullptr; float s1 = 1.f, s2 = 1.f; };
inline TransW& getTransW(const std::string& Tn, int TI, bool need8) {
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
    transW1e4K<<<(unsigned)((e1 + 255) / 256), 256, 0, STREAM>>>(w.w1, w.w1e, w.s1, e1);
  }
  return w;
}
inline void transition(float* pair, size_t P, const std::string& Tn, bool allowF8 = true, float* dst = nullptr, int TI = tri90::TI) {
  const bool w8 = allowF8 && PAIR16 && fp8TriHopper();
  const TransW& tw = getTransW(Tn, TI, w8);
  using tc5a::map3;
  TParams p;
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w1, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI * CZ * 2},
                 {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.w2, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI * 2, (uint64_t)CZ * TI * 2},
                 {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = pair; p.dst = dst == pair ? nullptr : dst; p.gamma = TRI90_F(Tn + "inputLayerNormScale"); p.beta = TRI90_F(Tn + "inputLayerNormOffset");
  p.P = (long long)P; p.num_tiles = (int)((P + T_BM - 1) / T_BM); p.eps = 1e-5f; p.inv = 1.f;
  // (the e4m3 up-projections where the card's FP8 forms are on - a bf16 pair on Hopper; --no-fp8 off)
  if (w8) {
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.inv2 = 1.f / (4.f * tw.s2);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f / (16.f * tw.s1);
  }
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)T_SMEM, "tri90::transIn90K");
    kernel<<<grid, NTHR, T_SMEM, STREAM>>>(p);
  };
  if (w8 && !p.dst && P < ((size_t)1 << 31)) {
    p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)P, 1}, {(uint64_t)CZ * 2, (uint64_t)P * CZ * 2},
                  {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    if (TI == 512) launch(transIn90SRK<512>); else launch(transIn90SRK<1024>);
    return;
  }
  if (TI == 512) {                                         // (chai-1; a bf16 pair)
    if (!PAIR16) { fprintf(stderr, "tri90::transition: a 512-wide hidden needs a bf16 pair\n"); lfExit(1); }
    if (w8) launch(transIn90K<true, true, 512>); else launch(transIn90K<true, false, 512>);
  } else if (w8) launch(transIn90K<true, true>); else if (PAIR16) launch(transIn90K<true>); else launch(transIn90K<false>);
}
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
inline TriOutW& getTriOutW(const std::string& Tn, bool need8) {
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
// ---------------------------------------------------------------- host: the gated output kernel (a bf16 pair; the input kernel then wrote no t2)
inline void triOutGated(const __nv_bfloat16* prod, float* pair, int L, int Lp, const std::string& Tn, float* dst = nullptr) {
  if (dst == pair) dst = nullptr;
  // (the gate's product e4m3 where the card's FP8 forms are on; EF2_OUT8=0 none, 3 the projection's too - measured, dev/ef2.md:
  // the gate alone is 4% of the trunk for 0.07 A, the projection adds 2% and moves 5CAJ's pLDDT most of a point)
  static const int e8 = getenv("EF2_OUT8") ? atoi(getenv("EF2_OUT8")) : (fp8TriHopper() ? 1 : 0);
  const TriOutW& tw = getTriOutW(Tn, e8 != 0);
  using tc5a::map3;
  const Grid gd = grid(L, Lp);
  GParams p;
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1},
                CU_TENSOR_MAP_SWIZZLE_128B);
  p.dst = reinterpret_cast<const __nv_bfloat16*>(dst);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst ? dst : pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gi = TRI90_F(Tn + "leftNormInputScale"); p.bi = TRI90_F(Tn + "leftNormInputOffset"); p.go = TRI90_F(Tn + "centerNormScale"); p.bo = TRI90_F(Tn + "centerNormOffset");
  p.pair = pair; p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.tiles_j = (int)((gd.pc + BJ - 1) / BJ); p.num_tiles = (int)((gd.pr + BI - 1) / BI) * p.tiles_j; p.eps = 1e-5f;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  if (e8) {
    p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.invG = 1.f / (16.f * tw.sg); p.invP = 1.f / (16.f * tw.sp);
    auto launch = [&](auto kernel) {
      static std::set<const void*> attrs;
      if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)G_SMEM, "tri90::triOutG90K");
      kernel<<<grid, NTHR, G_SMEM, STREAM>>>(p);
    };
    if (e8 == 1) launch(triOutG90K<1>); else if (e8 == 2) launch(triOutG90K<2>); else launch(triOutG90K<3>);
    return;
  }
  static bool attr = false;
  if (!attr) { smemAttrNamed(triOutG90K<0>, (size_t)G_SMEM, "tri90::triOutG90K"); attr = true; }
  triOutG90K<0><<<grid, NTHR, G_SMEM, STREAM>>>(p);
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
  int nr, nc, tiles_j, num_tiles;
  float eps, invG, inv1, inv2;
};
struct FTailParams : FParams {
  CUtensorMap tm_tx, tm_tz, tm_to;
  int body_tiles;
};

__global__ void __launch_bounds__(128) packProdTailK(const __nv_bfloat16* __restrict__ prod, __nv_bfloat16* __restrict__ tProd,
                                                     int L, int Lp, int body_i, int body_j, int rem, size_t halfN, size_t nTail, int tail_nc) {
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
  const size_t plane = (size_t)Lp * (size_t)Lp;
  const size_t srcOff = ((size_t)c0 * Lp + i) * Lp + j;
  const size_t dstOff = ((size_t)c0 * 2 + ti) * tail_nc + tj;
#pragma unroll
  for (int dc = 0; dc < 4; ++dc) {
    const uint16_t val = valid ? *reinterpret_cast<const uint16_t*>(prod + srcOff + (size_t)dc * plane) : 0u;
    *reinterpret_cast<uint16_t*>(tProd + dstOff + (size_t)dc * 2 * tail_nc) = val;
  }
}

__global__ void __launch_bounds__(256) packPairTailK(const __nv_bfloat16* __restrict__ pair, __nv_bfloat16* __restrict__ tPair,
                                                     int L, int body_i, int body_j, int rem, size_t halfN, size_t nTail, int tail_nc) {
  const int pid = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5), lane = (int)threadIdx.x & 31;
  if (pid >= 2 * tail_nc) return;
  const int ti = (pid >= tail_nc) ? 1 : 0;
  const int tj = ti ? (pid - tail_nc) : pid;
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
}

__global__ void __launch_bounds__(256) unpackPairTailK(__nv_bfloat16* __restrict__ pair, const __nv_bfloat16* __restrict__ tPair,
                                                       int L, int body_i, int body_j, int rem, size_t halfN, size_t nTail, int tail_nc) {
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

template <bool TAIL, typename P>
__global__ void __launch_bounds__(NTHR, 1) triOutTrans90K(const __grid_constant__ P p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 64 KB: prod in Phase 1; e4m3 LN(z) [0..32KB] + W2 slot 1 [32..48KB] in Phase 2
  uint8_t* sZ = sX + 2 * 64 * CZ * 2;                     // 64 KB: raw bf16 pair tile, updated in-place across Phase 1 & Phase 2
  uint8_t* sW = sZ + BMT * CZ * 2;                        // 80 KB: 3 x 24 KB in Phase 1; 2 x 32 KB W1 + 16 KB W2 slot 0 in Phase 2
  float* sGi = reinterpret_cast<float*>(sW + F_W_BYTES);
  float *sBi = sGi + CZ, *sGo = sBi + CZ, *sBo = sGo + CZ, *sGt = sBo + CZ, *sBt = sGt + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sBt + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *zFull = bars + 2, *zEmpty = bars + 3;
  uint64_t *p1Full = bars + 4, *p1Empty = bars + 7;
  uint64_t *w1Full = bars + 10, *w1Empty = bars + 12, *w2Full = bars + 14, *w2Empty = bars + 16;
  uint64_t *m1Done = bars + 18, *m2Done = bars + 19;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) {
    sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i]; sGt[i] = p.gt[i]; sBt[i] = p.bt[i];
  }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG);
    mbar_init(zFull, 1); mbar_init(zEmpty, NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG); }
    for (int s = 0; s < 2; ++s) { mbar_init(w1Full + s, 1); mbar_init(w1Empty + s, 4 * NCWG); }
    for (int s = 0; s < 2; ++s) { mbar_init(w2Full + s, 1); mbar_init(w2Empty + s, 4 * NCWG); }
    mbar_init(m1Done, 4 * NCWG); mbar_init(m2Done, 4 * NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_w8);
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2); prefetch_map(&p.tm_o);
    if constexpr (TAIL) { prefetch_map(&p.tm_tx); prefetch_map(&p.tm_tz); prefetch_map(&p.tm_to); }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        mbar_expect(xFull, 2 * 64 * CZ * 2);
        if constexpr (TAIL) {
          if (tile >= p.body_tiles) {
            const int j0 = (tile - p.body_tiles) * BJ;
            for (int c = 0; c < NCWG; ++c)
              for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_tx, xFull, j0, c, 64 * cb);
            continue;
          }
        }
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        for (int c = 0; c < NCWG; ++c)
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, xFull, j0, i0 + c, 64 * cb);
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if constexpr (TAIL) {
          if (tile >= p.body_tiles) {
            const int j0 = (tile - p.body_tiles) * BJ;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_tz, zFull, 64 * kc, j0, 0);
            continue;
          }
        }
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t w1c = 0, w2c = 0, p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(m2Done, (it - 1) & 1);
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
        mbar_wait(m1Done, it & 1);
        for (int j = 0; j < TI / BH; ++j) {
          {
            const int s = w1c & 1; const uint32_t u = w1c >> 1;
            if (u > 0) mbar_wait(w1Empty + s, (u - 1) & 1);
            uint8_t* dst = sW + s * 32768;
            mbar_expect(w1Full + s, 32768);
#pragma unroll
            for (int ab = 0; ab < 2; ++ab) {
              tma_load_3d(dst + ab * 16384, &p.tm_w1, w1Full + s, 0, ab * TI + 64 * j, 0);
              tma_load_3d(dst + ab * 16384 + 8192, &p.tm_w1, w1Full + s, 128, ab * TI + 64 * j, 0);
            }
            ++w1c;
          }
          {
            const int s = w2c & 1; const uint32_t u = w2c >> 1;
            if (u > 0) mbar_wait(w2Empty + s, (u - 1) & 1);
            uint8_t* dst = s ? (sX + 32768) : (sW + 65536);
            mbar_expect(w2Full + s, 16384);
            tma_load_3d(dst, &p.tm_w2, w2Full + s, 64 * j, 0, 0);
            ++w2c;
          }
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const float hinvG = 0.5f * p.invG, hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
  uint32_t p1c = 0, w1c = 0, w2c = 0;
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    bool isTail = false;
    int i0, j0;
    if constexpr (TAIL) {
      isTail = tile >= p.body_tiles;
      i0 = isTail ? 0 : (tile / p.tiles_j) * BI;
      j0 = isTail ? (tile - p.body_tiles) * BJ : (tile % p.tiles_j) * BJ;
    } else {
      i0 = (tile / p.tiles_j) * BI;
      j0 = (tile % p.tiles_j) * BJ;
    }
    {
      mbar_wait(zFull, t & 1);
      uint32_t ez[KS / 2][4];
      {
        uint32_t fz[KS][4];
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldsm_x4(fz[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
        ln_regs8(ez, fz, sGi, sBi, lane, p.eps);
      }
      mbar_wait(xFull, t & 1);
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int ch = 16 * ks + 8 * (m >> 1) + r8;
        ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + swz128((uint32_t)(ch & 63), (uint32_t)((2 * wiw + (m & 1)) * 16)));
      }
      ln_regs(fx, sGo, sBo, lane, p.eps);
#pragma unroll 1
      for (int b = 0; b < 8; ++b, ++p1c) {
        const int sw = p1c % 3;
        float ag[16], ap[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) { ag[e] = 0.f; ap[e] = 0.f; }
        fence_regs(ag); fence_regs(ap);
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
        const uint32_t colBase = (uint32_t)(32 * (b & 1));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint32_t cb = (colBase + (uint32_t)(8 * c + 2 * q)) * 2u;
          sts32(sZ_u + chunkOff + swz128((uint32_t)(rho0 + g), cb),
                pack_bf16(bflo(rA[c]) + ap[4 * c + 0] * ag[4 * c + 0], bfhi(rA[c]) + ap[4 * c + 1] * ag[4 * c + 1]));
          sts32(sZ_u + chunkOff + swz128((uint32_t)(rho0 + g + 8), cb),
                pack_bf16(bflo(rB[c]) + ap[4 * c + 2] * ag[4 * c + 2], bfhi(rB[c]) + ap[4 * c + 3] * ag[4 * c + 3]));
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(m1Done);
    named_bar_sync(3, 256);
    {
      float gm[8], bt[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { gm[e] = sGt[8 * lane + e]; bt[e] = sBt[8 * lane + e]; }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + k;
          const uint4 x = lds128(sZ_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)));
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
          const int trow = rho0 + u4 + k;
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
    {
      float out[128], a[32], b[32];
#pragma unroll
      for (int e = 0; e < 128; ++e) out[e] = 0.f;
      fence_regs(out);
#pragma unroll 1
      for (int j = 0; j < TI / BH; ++j, ++w1c, ++w2c) {
        const int s1 = w1c & 1, s2 = w2c & 1;
        const uint32_t w1 = sW_u + s1 * 32768;
        const uint32_t w2 = s2 ? (sX_u + 32768) : (sW_u + 65536);
#pragma unroll
        for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
        fence_regs(a); fence_regs(b);
        mbar_wait(w1Full + s1, (w1c >> 1) & 1);
        wgmma_fence();
        chainSS8(a, dxa, smem_desc(w1));
        wgmma_commit();
        wgmma_fence();
        chainSS8(b, dxa, smem_desc(w1 + 16384));
        wgmma_commit();
        wgmma_wait1();
        fence_regs(a);
        __syncwarp();
        if (lane == 0 && j > 0) mbar_arrive(w2Empty + (s2 ^ 1));
        float sl[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) sl[e] = a[e] * fmaf(hsi1, tanhf_(a[e] * hinv1), hsi1);
        wgmma_wait0();
        fence_regs(b);
        __syncwarp();
        if (lane == 0) mbar_arrive(w1Empty + s1);
        uint32_t hf[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c0 = 4 * s + 2 * h, c1 = c0 + 1;
            auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
            hf[s][2 * h] = e2(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]) | (e2(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]) << 16);
            hf[s][2 * h + 1] = e2(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]) | (e2(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]) << 16);
          }
        }
        mbar_wait(w2Full + s2, (w2c >> 1) & 1);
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
      wgmma_wait0();
      fence_regs(out);
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(w2Empty + ((w2c - 1) & 1));
        mbar_arrive(m2Done);
        mbar_arrive(xEmpty);
      }
      const uint32_t rl = (uint32_t)(rho0 + g);
#pragma unroll
      for (int nb = 0; nb < 32; ++nb) {
        const uint32_t off = (uint32_t)(nb >> 3) * 16384u + swz128(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sZ + off);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = pack_bf16(bflo(x0) + out[4 * nb + 0] * p.inv2, bfhi(x0) + out[4 * nb + 1] * p.inv2);
        *r1 = pack_bf16(bflo(x1) + out[4 * nb + 2] * p.inv2, bfhi(x1) + out[4 * nb + 3] * p.inv2);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        if constexpr (TAIL) {
          if (isTail) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_to, sZ + sl * 16384 + cw * 8192, 64 * sl, j0, cw);
          } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sZ + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) tma_store_3d(&p.tm_o, sZ + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw);
        }
        tma_commit();
        tma_wait_read0();
        mbar_arrive(zEmpty);
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool triOutTrans(const __nv_bfloat16* prod, float* pair, int L, int Lp, const std::string& TriN, const std::string& TransN) {
  static const int e8 = getenv("EF2_OUT8") ? atoi(getenv("EF2_OUT8")) : (fp8TriHopper() ? 1 : 0);
  static const bool enabled = !getenv("EF2_FUSE_OUT_TRANS") || atoi(getenv("EF2_FUSE_OUT_TRANS")) != 0;
  if (!(enabled && e8 == 1 && PAIR16 && fp8TriHopper() && use(L))) return false;
  const Grid gd = grid(L, Lp);
  const int tiles_j = (int)((gd.nc + BJ - 1) / BJ);
  const int f_tiles = (int)((gd.nr + BI - 1) / BI) * tiles_j;
  const int t_tiles = (int)(((size_t)L * L + T_BM - 1) / T_BM);
  // Skip odd lengths where 2D tile padding adds >9% more tiles than linear transIn90SRK (e.g. 195: 1.32x, 261: 1.23x)
  // (...unless the padded tiles are no more WAVES over the card's SMs than the linear kernel's: it is whole waves that cost.
  // GH200, the trunk separate / fused: 195 residues (392 tiles for 297: three waves both) 29.1 / 28.2 ms, 230 32.4 / 32.0, 261
  // 45.6 / 44.3, 350 66.8 / 65.4 - and where the padding adds a wave, 200 (400 for 313: four for three) 29.2 / 31.6, 330 62.6 /
  // 64.2, 390 90.1 / 93.1, 450 116.2 / 118.4)
  // (...and the H100 agent's tail-packed form where the padding would add a wave at 384+: the leftover strip packed, one launch)
  const int sms = smCount();
  const int f_waves = (f_tiles + sms - 1) / sms, t_waves = (t_tiles + sms - 1) / sms;
  const int rem = L & 63;
  const bool useTail = (L >= 384 && rem > 0 && rem <= 24 && f_waves > t_waves);
  if (!useTail && (long long)f_tiles * 100 > (long long)t_tiles * 109 && f_waves > t_waves) return false;
  const TriOutW& ow = getTriOutW(TriN, true);
  const TransW& tw = getTransW(TransN, TI, true);
  using tc5a::map3;
  auto fillBase = [&](FParams& p) {
    p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ow.wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ow.w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, tw.w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = TRI90_F(TriN + "leftNormInputScale"); p.bi = TRI90_F(TriN + "leftNormInputOffset");
    p.go = TRI90_F(TriN + "centerNormScale"); p.bo = TRI90_F(TriN + "centerNormOffset");
    p.gt = TRI90_F(TransN + "inputLayerNormScale"); p.bt = TRI90_F(TransN + "inputLayerNormOffset");
    p.nr = (int)gd.nr; p.nc = (int)gd.nc;
    p.eps = 1e-5f; p.invG = 1.f / (16.f * ow.sg); p.inv1 = 1.f / (16.f * tw.s1); p.inv2 = 1.f / (4.f * tw.s2);
  };
  if (!useTail) {
    FParams p{};
    fillBase(p);
    p.tiles_j = tiles_j; p.num_tiles = f_tiles;
    static bool attr = false;
    if (!attr) { smemAttrNamed((triOutTrans90K<false, FParams>), (size_t)F_SMEM, "tri90::triOutTrans90K"); attr = true; }
    triOutTrans90K<false, FParams><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
    return true;
  }
  // 1-launch tail-packed path (L >= 384, small rem <= 24, saves >= 1 whole SM wave): body [body_i][body_j] + packed tail [2][tail_nc]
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
  packProdTailK<<<dim3((unsigned)((tail_nc + 127) / 128), 2u, (unsigned)(CZ / 4)), 128, 0, STREAM>>>(
      prod, tProd, L, Lp, body_i, body_j, rem, halfN, nTail, tail_nc);
  packPairTailK<<<(unsigned)((2 * tail_nc + 7) / 8), 256, 0, STREAM>>>(
      pairBf, tPair, L, body_i, body_j, rem, halfN, nTail, tail_nc);
  FTailParams p{};
  fillBase(p);
  p.tm_tx = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tProd, {(uint64_t)tail_nc, 2, (uint64_t)CZ}, {(uint64_t)tail_nc * 2, (uint64_t)tail_nc * 4}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_tz = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_to = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tPair, {(uint64_t)CZ, (uint64_t)tail_nc, 2}, {(uint64_t)CZ * 2, (uint64_t)tail_nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tiles_j = body_tiles_j; p.body_tiles = body_tiles; p.num_tiles = body_tiles + tail_tiles;
  static bool attrT = false;
  if (!attrT) { smemAttrNamed((triOutTrans90K<true, FTailParams>), (size_t)F_SMEM, "tri90::triOutTrans90K<tail>"); attrT = true; }
  triOutTrans90K<true, FTailParams><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
  unpackPairTailK<<<(unsigned)((nTail + 7) / 8), 256, 0, STREAM>>>(
      pairBf, tPair, L, body_i, body_j, rem, halfN, nTail, tail_nc);
  return true;
}
}  // namespace tri90
