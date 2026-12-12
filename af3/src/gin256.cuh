// gin256.cuh - the grid attention's input projection at 256 channels on Hopper (sm_90a), an FP8 form: Protenix-2's and Chai-1's.
// gin90's contract (out[row][NQ] = LN(pair row) Wq for the window's rows, f16, the gate's bias on its quarter; with `bias` the pair
// bias LN(pair) Wb times log2 e into the flash kernel's [h][i][stride] layout; the column direction's rows read transposed where
// they lie) - in place of a LayerNorm pass that writes the normed pair, a bias-layout pass, a transposed gather, cuBLAS's GEMM and
// a gate-bias pass. The idea is the A100 branch's (gridi8.cuh).
//
// The kernel is ESMFold2's transition's front half (ef2/src/pair90.cuh, whose helpers these are), its W8 form: a 128-row tile
// LayerNormed into a shared e4m3 tile (x16) by two warpgroups, the weight e4m3 streamed a 64-column block a ring slot by a third,
// m64n64k32 chains with both operands in shared memory - two blocks in flight, one's staging and TMA store under the next one's
// products. 🔴 f16 it LOST to the path it replaces (dev/af3.md): a 128-row tile takes the whole weight through the ring, and at
// 32 KB a block that stream - not the products - was two thirds of the kernel. e4m3 is half the bytes and half the products.
// The pair bias is a seventeenth block of the same products (its heads the block's first columns): exact f32 dot
// products in the LayerNorm's registers were tried and cost as much as the rest of the kernel.
#pragma once

namespace tri90 {
constexpr int Q_SLOT = 16384, Q_NSLOT = 6, Q_STAGE = NCWG * 3 * 8192, Q_HEADS = 16;
constexpr int Q_SMEM = T_BM * CZ + Q_NSLOT * Q_SLOT + Q_STAGE + 2 * CZ * 4 + 128;
static_assert(Q_SMEM <= 232448, "gin256 shared memory");
struct QParams {
  CUtensorMap tm_w;          // Wq K-major e4m3 [NQ + 64 (n)][CZ (k)], the bias heads' 16 rows after NQ: box {128, 64, 1}, 128B swizzle
  float inv;                 // 1 / (16 x Wq's scale)
  float invQ, invK;          // K8Q8: inv * (scale * LOG2E / 4) for Q, inv * 4 for K
  CUtensorMap tm_o;          // out f16 [window rows][NQ]: box {64, 64, 1}, 128B swizzle (the staged blocks)
  CUtensorMap tm_o8;         // K8Q8: out bytes [window rows][2 * NQ]: box {64, 64, 1}, 64B swizzle (Q and K e4m3 blocks)
  const __nv_bfloat16* pair; const float* gamma; const float* beta; const float* qb; half* bias;
  size_t q0, rows, wRows;
  int n, heads, stride, tiles, nblk, gate0; bool tr, swap;
};

#if LF_TRI90
T90_DEVI void sts32q(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
T90_DEVI uint32_t cvt_e4x2_q(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
template <int OFFA, int OFFB, int SD>
T90_DEVI void mma64s8z(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, %38, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4), "n"(SD));
}
template <int... Is>
T90_DEVI void chainSS8Z_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s8z<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, (Is == 0 ? 0 : 1)>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS8Z(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS8Z_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, 8>{});
}
#endif

template <int NB, bool K8Q8 = false>
__global__ void __launch_bounds__(NTHR, 1) gin256K(const __grid_constant__ QParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] e4m3 as 2 slabs of [128 rows][128 ch], 128-byte swizzled rows
  uint8_t* sW = sX + T_BM * CZ;                           // the ring: a slot a block's [64 n][256 k] bytes, 2 k-chunks of 8 KB
  uint8_t* sStage = sW + Q_NSLOT * Q_SLOT;                           // a consumer warpgroup's three [64 rows][64 columns] f16 blocks
  float* sG = reinterpret_cast<float*>(sStage + Q_STAGE);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + Q_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = 16.f * p.gamma[i]; sB[i] = 16.f * p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < Q_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) prefetch_map(&p.tm_o8);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: the bias weight once, then a block a slot for every tile in the window
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;      // (the window's blocks, then the bias heads' for every tile)
        for (int b = b0; b < b1; ++b, ++w) {
          const int s = w % Q_NSLOT; const uint32_t u = w / Q_NSLOT;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          mbar_expect(wFull + s, Q_SLOT);
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(sW + s * Q_SLOT + kc * 8192, &p.tm_w, wFull + s, 128 * kc, 64 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const int l16 = lane & 15, half_ = lane >> 4;
  uint32_t w = 0, eb = 0;
  // a tile's raw rows are loaded a whole tile ahead and held in registers under the products (gin90's finding again: read at the
  // LayerNorm, their latency out of HBM was 41 of this kernel's 142 ms in a 512-token chai-1 trunk)
  uint4 raw[8][2];
  auto loadRaw = [&](int t) {
    const size_t base = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM + 64 * cw + 16 * wiw;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const size_t qq = base + 2 * u + half_;
      size_t src = p.q0 + qq;
      if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
      const uint4* rp = reinterpret_cast<const uint4*>(p.pair + src * CZ + 16 * l16);
      const bool ok = qq < p.rows;
      raw[u][0] = ok ? rp[0] : make_uint4(0u, 0u, 0u, 0u); raw[u][1] = ok ? rp[1] : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  loadRaw(0);
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);                  // (every warp's products done before the tile's rows are written over)
    // ---- LayerNorm of this warp's 16 rows, two a pass (a half-warp a row, 16 channels a lane), with 16*gamma/16*beta preloaded once
    {
      float gm[16], bt[16];
#pragma unroll
      for (int e = 0; e < 16; e += 2) {
        const float2 gv = lds64f(smem_u32(sG) + 4u * (uint32_t)(16 * l16 + e));
        const float2 bv = lds64f(smem_u32(sB) + 4u * (uint32_t)(16 * l16 + e));
        gm[e] = gv.x; gm[e + 1] = gv.y; bt[e] = bv.x; bt[e + 1] = bv.y;
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        float v[16];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const uint4 x = raw[u][hh];
          v[8 * hh + 0] = bflo(x.x); v[8 * hh + 1] = bfhi(x.x); v[8 * hh + 2] = bflo(x.y); v[8 * hh + 3] = bfhi(x.y);
          v[8 * hh + 4] = bflo(x.z); v[8 * hh + 5] = bfhi(x.z); v[8 * hh + 6] = bflo(x.w); v[8 * hh + 7] = bfhi(x.w);
        }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) s += v[e];
#pragma unroll
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / CZ);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf_(ss * (1.f / CZ) + 1e-5f);
        uint32_t e8[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          e8[e] = cvt_e4x2_q(fmaf((v[2 * e] - mean) * r, gm[2 * e], bt[2 * e]),
                             fmaf((v[2 * e + 1] - mean) * r, gm[2 * e + 1], bt[2 * e + 1]));
        }
        uint4 h8;
        h8.x = e8[0] | (e8[1] << 16); h8.y = e8[2] | (e8[3] << 16);
        h8.z = e8[4] | (e8[5] << 16); h8.w = e8[6] | (e8[7] << 16);
        const int trow = 64 * cw + 16 * wiw + 2 * u + half_;   // (e4m3 at x16: this lane's 16 channels are a 16-byte granule of a 128-byte slab row)
        sts128(sX_u + (uint32_t)(l16 >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((l16 & 7) * 16)), h8);
      }
    }
    fence_proxy_async();                                  // the tile's generic-proxy writes before the async proxy's (wgmma) reads
    named_bar_sync(bar, 128);
    if (t + 1 < nIter) loadRaw(t + 1);
    // ---- q, k, v and the gate, 64 columns a block
    {
      auto issue = [&](float (&acc)[32], uint32_t wi) {
        const int s = wi % Q_NSLOT; mbar_wait(wFull + s, (wi / Q_NSLOT) & 1);
        wgmma_fence();
        chainSS8Z(acc, dxa, smem_desc(sW_u + s * Q_SLOT));
        wgmma_commit();
      };
      auto release = [&](uint32_t wi) { __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + wi % Q_NSLOT); };
      auto epilogue8 = [&](float (&acc)[32], int b, auto isGTag) {
        constexpr bool IS_G = decltype(isGTag)::value;
        fence_regs(acc);
        uint8_t* sbuf = sStage + cw * 24576 + (eb % 3) * 8192;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        const bool isK = !IS_G && (b >= NB / 4);
        const float sc = IS_G ? (p.inv * 16.f) : (isK ? p.invK : p.invQ);
        uint32_t pA[4], pB[4];
#pragma unroll
        for (int c = 0; c < 8; c += 2) {
          float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
          if constexpr (IS_G) {
            if (p.qb) {
              const float2 bv0 = *reinterpret_cast<const float2*>(p.qb + (64 * b - p.gate0) + 8 * c + 2 * q);
              const float2 bv1 = *reinterpret_cast<const float2*>(p.qb + (64 * b - p.gate0) + 8 * (c + 1) + 2 * q);
              b0 = bv0.x * 16.f; b1 = bv0.y * 16.f; b2 = bv1.x * 16.f; b3 = bv1.y * 16.f;
            }
          }
          const uint32_t eA0 = cvt_e4x2_q(fmaf(acc[4 * c], sc, b0), fmaf(acc[4 * c + 1], sc, b1));
          const uint32_t eB0 = cvt_e4x2_q(fmaf(acc[4 * c + 2], sc, b0), fmaf(acc[4 * c + 3], sc, b1));
          const uint32_t eA1 = cvt_e4x2_q(fmaf(acc[4 * (c + 1)], sc, b2), fmaf(acc[4 * (c + 1) + 1], sc, b3));
          const uint32_t eB1 = cvt_e4x2_q(fmaf(acc[4 * (c + 1) + 2], sc, b2), fmaf(acc[4 * (c + 1) + 3], sc, b3));
          pA[c >> 1] = eA0 | (eA1 << 16);
          pB[c >> 1] = eB0 | (eB1 << 16);
        }
        const int src0 = (lane & ~3) | ((q & 1) << 1);
        const uint32_t sel = (q & 2) ? 0x7632u : 0x5410u;
        auto pack4 = [&](uint32_t v) {
          const uint32_t u0 = __shfl_sync(0xffffffffu, v, src0);
          const uint32_t u1 = __shfl_sync(0xffffffffu, v, src0 | 1);
          return __byte_perm(u0, u1, sel);
        };
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const uint32_t sw = ((uint32_t)srow >> 1) & 3u;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw) << 4),
                  pack4(pA[2 * c2]), pack4(pB[2 * c2]), pack4(pA[2 * c2 + 1]), pack4(pB[2 * c2 + 1]));
        }
        fence_proxy_async();
        if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        named_bar_sync(bar, 128);
        const int col8 = IS_G ? (3 * NB * 32 + 64 * (b - 3 * NB / 4)) : (isK ? (NB * 32 + 64 * (b - NB / 4)) : (64 * b));
        if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
      };
      auto epilogue16 = [&](float (&acc)[32], int b, auto checkGateTag) {
        constexpr bool CHECK_GATE = decltype(checkGateTag)::value;
        fence_regs(acc);
        // (three buffers in turn: this one's last store, three blocks back, was waited for a block ago - below. With two, each block
        // waited for the store just before it to read its buffer, and that wait was most of the kernel outside its products)
        uint8_t* sbuf = sStage + cw * 24576 + (eb % 3) * 8192;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        const bool gate = CHECK_GATE && p.qb && 64 * b >= p.gate0;
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int col = 8 * c + 2 * q;
          float b0 = 0.f, b1 = 0.f;
          if constexpr (CHECK_GATE) {
            if (gate) { const float2 bv = *reinterpret_cast<const float2*>(p.qb + (64 * b - p.gate0) + col); b0 = bv.x; b1 = bv.y; }
          }
          hA[c] = pack_h2(fmaf(acc[4 * c], p.inv, b0), fmaf(acc[4 * c + 1], p.inv, b1));
          hB[c] = pack_h2(fmaf(acc[4 * c + 2], p.inv, b0), fmaf(acc[4 * c + 3], p.inv, b1));
        }
        // (four stmatrix where there were sixteen 4-byte stores - those were a quarter of the kernel: matrices (rows 0-7, granule
        // 2 c2), (rows 8-15, 2 c2), (rows 0-7, 2 c2 + 1), (rows 8-15, 2 c2 + 1), a granule 8 columns)
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");   // (all but the store just before this one)
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, 64 * b, (int)wg0, 0); tma_commit(); }
      };
      auto storeBias = [&](float (&acc)[32]) {
        fence_regs(acc);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const size_t row = wg0 + 16 * wiw + g + 8 * rr;
          if (row >= p.rows) continue;
          const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
          const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
          const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(1.4426950408889634f * p.inv * acc[4 * c + 2 * rr + e]);
            }
          }
        }
      };
      float acc0[32], acc1[32];
      if (row0 < p.wRows) {
        issue(acc0, w);
        if constexpr (K8Q8) {
#pragma unroll 1
          for (int b = 0; b < NB / 2; b += 2, w += 2) {
            issue(acc1, w + 1);
            wgmma_wait1(); release(w); epilogue8(acc0, b, std::false_type{});
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue8(acc1, b + 1, std::false_type{});
          }
#pragma unroll 1
          for (int b = NB / 2; b < 3 * NB / 4; b += 2, w += 2) {
            issue(acc1, w + 1);
            wgmma_wait1(); release(w); epilogue16(acc0, b, std::false_type{});
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue16(acc1, b + 1, std::false_type{});
          }
#pragma unroll 1
          for (int b = 3 * NB / 4; b < NB - 2; b += 2, w += 2) {
            issue(acc1, w + 1);
            wgmma_wait1(); release(w); epilogue8(acc0, b, std::true_type{});
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue8(acc1, b + 1, std::true_type{});
          }
          issue(acc1, w + 1);
          wgmma_wait1(); release(w); epilogue8(acc0, NB - 2, std::true_type{});
          if (p.bias) {
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue8(acc1, NB - 1, std::true_type{});
            wgmma_wait0(); release(w + 2); w += 3;
            storeBias(acc0);
          } else {
            wgmma_wait0(); release(w + 1); epilogue8(acc1, NB - 1, std::true_type{});
            w += 2;
          }
        } else {
#pragma unroll 1
          for (int b = 0; b < NB - 2; b += 2, w += 2) {
            issue(acc1, w + 1);
            wgmma_wait1(); release(w); epilogue16(acc0, b, std::true_type{});
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue16(acc1, b + 1, std::true_type{});
          }
          issue(acc1, w + 1);
          wgmma_wait1(); release(w); epilogue16(acc0, NB - 2, std::true_type{});
          if (p.bias) {
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue16(acc1, NB - 1, std::true_type{});
            wgmma_wait0(); release(w + 2); w += 3;
            storeBias(acc0);
          } else {
            wgmma_wait0(); release(w + 1); epilogue16(acc1, NB - 1, std::true_type{});
            w += 2;
          }
        }
      } else if (p.bias) {
        issue(acc0, w); wgmma_wait0(); release(w); ++w;
        storeBias(acc0);
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// where it runs: a Hopper card whose FP8 forms are on, a bf16 pair of 256 channels, 512 or 1,024 projected columns, the window from its first row, enough rows to fill the persistent blocks. Wq [CZ][NQ] and Wb [CZ][16] as the GEMMs take them
inline bool gridIn256Use(int NQ, size_t rows, int heads) {
  static const bool on = fp8TriHopper();
  return on && PAIR16 && (NQ == 512 || NQ == 1024) && rows >= (size_t)h90Min() * h90Min() && heads <= Q_HEADS && !(rows >> 32);
}
inline bool gridIn256(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int NQ, const float* gateBias, half* out,
                      int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap, size_t whi,
                      float qScaleLog2e = 0.f) {
  if ((NQ != 512 && NQ != 1024) || (q0 + rows) >> 32) return false;   // (gridIn256Use says whether the card and the build have it)
  static std::map<const half*, std::pair<uint8_t*, float>> packed8;       // (by the weight, as ptc::kMajor's: forgotten with it)
  static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
  (void)hook;
  auto& w8 = packed8[Wq];
  if (!w8.first) {                 // [NQ + 64][CZ]: Wq's rows, the bias heads' 16, zeros - one scale
    const half* km = ptc::kMajor(Wq, CZ, NQ);
    const half* kb = ptc::kMajor(Wb, CZ, 16);
    const size_t e = (size_t)NQ * CZ, eb = (size_t)16 * CZ;
    const float mx = std::max(absMaxH(km, e), absMaxH(kb, eb));
    w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    w8.first = wpool<uint8_t>(e + (size_t)64 * CZ);
    CK(cudaMemsetAsync(w8.first + e, 0, (size_t)64 * CZ, STREAM));
    transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
    transW1e4K<<<(unsigned)((eb + 255) / 256), 256, 0, STREAM>>>(kb, w8.first + e, w8.second, eb);
  }
  using tc5a::map3;
  QParams p;
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, {(uint64_t)CZ, (uint64_t)NQ + 64, 1}, {(uint64_t)CZ, (uint64_t)(NQ + 64) * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv = 1.f / (16.f * w8.second);
  const bool k8q8 = qScaleLog2e > 0.f;
  p.invQ = p.inv * (qScaleLog2e * 0.25f);
  p.invK = p.inv * 4.f;
  const size_t wRows = whi < rows ? whi : rows;
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1}, {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (k8q8) p.tm_o8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)NQ * 2, wRows, 1}, {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair); p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
  p.q0 = q0; p.rows = rows; p.wRows = wRows;
  p.n = n; p.heads = heads; p.stride = stride; p.tr = tr; p.swap = swap; p.nblk = NQ / 64; p.gate0 = 3 * (NQ / 4);
  p.tiles = (int)((rows + T_BM - 1) / T_BM);
  static bool attr8 = false, attr16 = false, attr8q = false, attr16q = false;
  if (p.nblk == 8) {
    if (k8q8) {
      if (!attr8q) { smemAttrNamed((gin256K<8, true>), (size_t)Q_SMEM, "tri90::gin256K<8,1>"); attr8q = true; }
      gin256K<8, true><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    } else {
      if (!attr8) { smemAttrNamed((gin256K<8, false>), (size_t)Q_SMEM, "tri90::gin256K<8>"); attr8 = true; }
      gin256K<8, false><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    }
  } else {
    if (k8q8) {
      if (!attr16q) { smemAttrNamed((gin256K<16, true>), (size_t)Q_SMEM, "tri90::gin256K<16,1>"); attr16q = true; }
      gin256K<16, true><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    } else {
      if (!attr16) { smemAttrNamed((gin256K<16, false>), (size_t)Q_SMEM, "tri90::gin256K<16>"); attr16 = true; }
      gin256K<16, false><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    }
  }
  return true;
}
}  // namespace tri90
