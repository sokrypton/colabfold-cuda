// atomffn90.cuh - fused Hopper (sm_90a) atom-transformer kernels:
//   1. atomQkv90K: rmsModulate(x, mod[0,1]) + qkvg(128->512) + per-head QK-RMSNorm + RoPE + bf16 qkv16 + f16 gate
//      (512 threads, 4 parallel WGs for Q/K/V/G, 96 regs, 0 spills, 0 C751x; replaces rmsModulateK + qkvg ltGemm + qkvPrepare128K)
//   2. atomFfn90K: attnOut(ctxh @ W_ao) + x += mod[2]*att + rmsModulate(x, mod[3,4]) + ffnUp + SwiGLU + ffnDown + x += mod[5]*o
//      (384 threads, 168 regs, 0 spills; replaces attnOut ltGemm + rmsModulateK + ffnUp + swiglu + ffnDown + gatedAddK)
// Together they collapse each 7-kernel atom transformer block into 3 kernels (atomQkv90K -> swaWindowMMAK -> atomFfn90K).
#pragma once
#define LF_EF2_ATOMFFN90 1

namespace affn90 {
static constexpr int NST = 4;
static constexpr int SX_B = 64 * 128 * 2;          // 16384: [64 atoms][128 ch] f16 (SWIZZLE_128B)
static constexpr int WUP_B = 128 * 128 * 2;        // 32768: [128 n][128 k] f16
static constexpr int WDN_B = 128 * 64 * 2;         // 16384: [128 n][64 k] f16
static constexpr int STG_B = WUP_B + WDN_B;        // 49152 per stage
static constexpr int O_BARS = SX_B + NST * STG_B;
static constexpr int SMEM_B = O_BARS + 256;        // 213248 <= 232448
static constexpr int Q4_SMEM = SX_B + 4 * WUP_B + 4 * SX_B + 256; // 213248 <= 232448
static_assert(SMEM_B <= 232448, "atomffn90 shared memory");
static_assert(Q4_SMEM <= 232448, "atomqkv90 shared memory");
static_assert(64 * 132 * 4 * 2 <= SMEM_B, "atomffn90 epilogue scratch");

struct Params {
  CUtensorMap tm_up;   // [128 k][128 n][nChunks + 1] f16: slice 0 = W_attnOut, slices 1..nChunks = W_up
  CUtensorMap tm_dn;   // [64 k][128 n][nChunks] f16
  float* x;            // [A, 128] f32 (updated in place)
  const half* ctxh;    // [A, 128] f16 (swaWindowMMAK output)
  const half* mod;     // [A, 6 * 128] f16
  int A, nChunks;
};

struct QkvParams {
  CUtensorMap tm_w;    // [128 k][128 n][4] f16 (0=Q, 1=K, 2=V, 3=G)
  const float* x;      // [A, 128] f32
  const half* mod;     // [A, 6 * 128] f16
  const float* cosT;   // [A, 16] f32
  const float* sinT;   // [A, 16] f32
  uint16_t* qkv16;     // [A, 3, 128] bf16
  half* gate;          // [A, 128] f16
  int A;
};

#if LF_TRI90
#define AF90_DEVI __device__ __forceinline__
AF90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
AF90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
AF90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
AF90_DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
AF90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
AF90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
AF90_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
AF90_DEVI float sigm(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }
AF90_DEVI uint32_t pack2h(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t*>(&h); }
AF90_DEVI uint32_t pack2bf(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&h); }
AF90_DEVI float4 u2f4(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
template <int N> AF90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
template <int N> AF90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int SD>
AF90_DEVI void mmaSS128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
AF90_DEVI void mmaRS128(float (&d)[64], const uint32_t* a, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, %69, 1, 1, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(SD));
}
#endif

// Pack W_qkvg [128 k][512 n] -> [4][128 n][128 k] (0=Q, 1=K, 2=V, 3=G)
__global__ void packAtomQkvWK(const half* __restrict__ wqkvg, half* __restrict__ out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)4 * 128 * 128) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  out[t] = wqkvg[(size_t)k * 512 + ch * 128 + n];
}

// Pack W_up [128][2H] -> [nChunks][128 n][128 k] (used by af3/src/atomffn90ln.cuh)
__global__ void packAtomFfnWUpK(const half* __restrict__ w, half* __restrict__ out, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int srcCol = n < 64 ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  out[t] = w[(size_t)k * (2 * H) + srcCol];
}

// Pack W_attnOut [128][128] (slice 0) + W_up [128][2H] (slices 1..nChunks: rows 0..63 gate, 64..127 val) -> [nChunks+1][128 n][128 k]
__global__ void packAtomFfnWAttUpK(const half* __restrict__ wao, const half* __restrict__ wup, half* __restrict__ out, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)(2 * H + 128) * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), sl = (int)(q >> 7);
  if (sl == 0) {
    out[t] = wao[(size_t)k * 128 + n];
  } else {
    const int ch = sl - 1;
    const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
    out[t] = wup[(size_t)k * (2 * H) + col];
  }
}

__global__ void packAtomFfnWDnK(const half* __restrict__ wdn, half* __restrict__ out, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 63);
  const size_t q = t >> 6;
  const int j = (int)(q & 127), ch = (int)(q >> 7);
  out[t] = wdn[(size_t)(ch * 64 + k) * 128 + j];
}

__global__ void __launch_bounds__(512, 1) atomQkv90K(const __grid_constant__ QkvParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sW = smem + SX_B;
  uint8_t* sOut = sW + 4 * WUP_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(sOut + 4 * SX_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = tid >> 7;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) barInit(full + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    float4 xr4[4]; uint2 m04[4], m14[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = a0 + warp * 4 + r;
      if (row < p.A) {
        xr4[r] = __ldg(reinterpret_cast<const float4*>(p.x + (size_t)row * 128) + lane);
        const half* mr = p.mod + (size_t)row * 6 * 128;
        m04[r] = __ldg(reinterpret_cast<const uint2*>(mr) + lane);
        m14[r] = __ldg(reinterpret_cast<const uint2*>(mr + 128) + lane);
      } else {
        xr4[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        m04[r] = m14[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int srow = warp * 4 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        const float4 v = xr4[r];
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        const float inv = rsqrtf(ss * (1.f / 128.f) + 1.1920928955078125e-7f);
        const float4 sh = u2f4(m04[r]), sc = u2f4(m14[r]);
        const __half2 p0 = __floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y);
        const __half2 p1 = __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
        h2 = make_uint2(*reinterpret_cast<const unsigned*>(&p0), *reinterpret_cast<const unsigned*>(&p1));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 512;\n" ::: "memory");

  float acc[64];
  barWait(full + wg, 0);
  const uint32_t st = su(sW + wg * WUP_B);
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaSS128<0>(acc, desc128(sX_u + 0u), desc128(st + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 32u), desc128(st + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 64u), desc128(st + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 96u), desc128(st + 96u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u), desc128(st + 16384u + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u), desc128(st + 16384u + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u), desc128(st + 16384u + 96u));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  const int rowA = a0 + rA, rowB = a0 + rB;
  float2 cA0, cA1, sA0, sA1, cB0, cB1, sB0, sB1;
  if (wg < 2) {
    cA0 = (rowA < p.A) ? __ldg(reinterpret_cast<const float2*>(p.cosT + (size_t)rowA * 16 + 2 * q)) : make_float2(1.f, 1.f);
    cA1 = (rowA < p.A) ? __ldg(reinterpret_cast<const float2*>(p.cosT + (size_t)rowA * 16 + 8 + 2 * q)) : make_float2(1.f, 1.f);
    sA0 = (rowA < p.A) ? __ldg(reinterpret_cast<const float2*>(p.sinT + (size_t)rowA * 16 + 2 * q)) : make_float2(0.f, 0.f);
    sA1 = (rowA < p.A) ? __ldg(reinterpret_cast<const float2*>(p.sinT + (size_t)rowA * 16 + 8 + 2 * q)) : make_float2(0.f, 0.f);
    cB0 = (rowB < p.A) ? __ldg(reinterpret_cast<const float2*>(p.cosT + (size_t)rowB * 16 + 2 * q)) : make_float2(1.f, 1.f);
    cB1 = (rowB < p.A) ? __ldg(reinterpret_cast<const float2*>(p.cosT + (size_t)rowB * 16 + 8 + 2 * q)) : make_float2(1.f, 1.f);
    sB0 = (rowB < p.A) ? __ldg(reinterpret_cast<const float2*>(p.sinT + (size_t)rowB * 16 + 2 * q)) : make_float2(0.f, 0.f);
    sB1 = (rowB < p.A) ? __ldg(reinterpret_cast<const float2*>(p.sinT + (size_t)rowB * 16 + 8 + 2 * q)) : make_float2(0.f, 0.f);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc);

  uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sOut + wg * SX_B);
  uint2* myOutU2 = reinterpret_cast<uint2*>(sOut + wg * SX_B);
  auto storeOut = [&](int r, int c, uint32_t v) {
    const int u2_idx = (c << 1) | (q >> 1);
    myOut32[r * 64 + ((u2_idx ^ (r & 7)) << 1) + (q & 1)] = v;
  };
  if (wg < 2) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int b0 = 16 * h;
      const float xA00 = acc[b0 + 0], xA01 = acc[b0 + 1], xA10 = acc[b0 + 4], xA11 = acc[b0 + 5];
      const float yA00 = acc[b0 + 8], yA01 = acc[b0 + 9], yA10 = acc[b0 + 12], yA11 = acc[b0 + 13];
      float ssA = (xA00 * xA00 + xA01 * xA01) + (xA10 * xA10 + xA11 * xA11) +
                  (yA00 * yA00 + yA01 * yA01) + (yA10 * yA10 + yA11 * yA11);
      ssA += __shfl_xor_sync(~0u, ssA, 1);
      ssA += __shfl_xor_sync(~0u, ssA, 2);
      const float invA = rsqrtf(ssA * (1.f / 32.f) + 1.1920928955078125e-7f);
      storeOut(rA, 4 * h + 0, pack2bf((xA00 * invA) * cA0.x - (yA00 * invA) * sA0.x, (xA01 * invA) * cA0.y - (yA01 * invA) * sA0.y));
      storeOut(rA, 4 * h + 1, pack2bf((xA10 * invA) * cA1.x - (yA10 * invA) * sA1.x, (xA11 * invA) * cA1.y - (yA11 * invA) * sA1.y));
      storeOut(rA, 4 * h + 2, pack2bf((yA00 * invA) * cA0.x + (xA00 * invA) * sA0.x, (yA01 * invA) * cA0.y + (xA01 * invA) * sA0.y));
      storeOut(rA, 4 * h + 3, pack2bf((yA10 * invA) * cA1.x + (xA10 * invA) * sA1.x, (yA11 * invA) * cA1.y + (xA11 * invA) * sA1.y));
      const float xB00 = acc[b0 + 2], xB01 = acc[b0 + 3], xB10 = acc[b0 + 6], xB11 = acc[b0 + 7];
      const float yB00 = acc[b0 + 10], yB01 = acc[b0 + 11], yB10 = acc[b0 + 14], yB11 = acc[b0 + 15];
      float ssB = (xB00 * xB00 + xB01 * xB01) + (xB10 * xB10 + xB11 * xB11) +
                  (yB00 * yB00 + yB01 * yB01) + (yB10 * yB10 + yB11 * yB11);
      ssB += __shfl_xor_sync(~0u, ssB, 1);
      ssB += __shfl_xor_sync(~0u, ssB, 2);
      const float invB = rsqrtf(ssB * (1.f / 32.f) + 1.1920928955078125e-7f);
      storeOut(rB, 4 * h + 0, pack2bf((xB00 * invB) * cB0.x - (yB00 * invB) * sB0.x, (xB01 * invB) * cB0.y - (yB01 * invB) * sB0.y));
      storeOut(rB, 4 * h + 1, pack2bf((xB10 * invB) * cB1.x - (yB10 * invB) * sB1.x, (xB11 * invB) * cB1.y - (yB11 * invB) * sB1.y));
      storeOut(rB, 4 * h + 2, pack2bf((yB00 * invB) * cB0.x + (xB00 * invB) * sB0.x, (yB01 * invB) * cB0.y + (xB01 * invB) * sB0.y));
      storeOut(rB, 4 * h + 3, pack2bf((yB10 * invB) * cB1.x + (xB10 * invB) * sB1.x, (yB11 * invB) * cB1.y + (xB11 * invB) * sB1.y));
    }
  } else if (wg == 2) {
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      storeOut(rA, c, pack2bf(acc[4 * c + 0], acc[4 * c + 1]));
      storeOut(rB, c, pack2bf(acc[4 * c + 2], acc[4 * c + 3]));
    }
  } else {
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      storeOut(rA, c, pack2h(acc[4 * c + 0], acc[4 * c + 1]));
      storeOut(rB, c, pack2h(acc[4 * c + 2], acc[4 * c + 3]));
    }
  }
  if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
  else if (wg == 1) asm volatile("bar.sync 3, 128;\n" ::: "memory");
  else if (wg == 2) asm volatile("bar.sync 4, 128;\n" ::: "memory");
  else asm volatile("bar.sync 5, 128;\n" ::: "memory");
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int srow = wiw * 16 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const uint2 v = myOutU2[srow * 32 + (lane ^ (srow & 7))];
      if (wg < 3) reinterpret_cast<uint2*>(p.qkv16 + ((size_t)row * 3 + wg) * 128)[lane] = v;
      else reinterpret_cast<uint2*>(p.gate + (size_t)row * 128)[lane] = v;
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

__global__ void __launch_bounds__(384, 1) atomFfn90K(const __grid_constant__ Params p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + 1, s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = wg_all - 1, cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
  // Step 0: load ctxh -> sX (SWIZZLE_128B)
  {
    uint2 ch8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      ch8[r] = (row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.ctxh + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = ch8[r];
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u), desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u), desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u), desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u), desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  // Step 1: WG 0 computes att = ctxh @ W_attnOut while both WGs prefetch x + mod from HBM
  float att_acc[64];
  if (wg == 0) {
    barWait(full, 0);
    issueUp(att_acc, su(sStg));
  }
  float4 xr8[8]; uint2 m28[8], m38[8], m48[8], m5_save[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = a0 + cwarp * 8 + r;
    if (row < p.A) {
      xr8[r] = __ldg(reinterpret_cast<const float4*>(p.x + (size_t)row * 128) + lane);
      const half* mr = p.mod + (size_t)row * 6 * 128;
      m28[r] = __ldg(reinterpret_cast<const uint2*>(mr + 2 * 128) + lane);
      m38[r] = __ldg(reinterpret_cast<const uint2*>(mr + 3 * 128) + lane);
      m48[r] = __ldg(reinterpret_cast<const uint2*>(mr + 4 * 128) + lane);
      m5_save[r] = __ldg(reinterpret_cast<const uint2*>(mr + 5 * 128) + lane);
    } else {
      xr8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
      m28[r] = m38[r] = m48[r] = m5_save[r] = make_uint2(0u, 0u);
    }
  }
  if (wg == 0) {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    if (lane == 0) barArrive(empty);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sX32 = reinterpret_cast<uint32_t*>(sX);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int u2_idx = (c << 1) | (q >> 1);
      sX32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sX32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  float4 xv_save[8];
  uint2 xmh8[8];
  {
    const uint2* sXU2 = reinterpret_cast<const uint2*>(sX);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(sXU2[srow * 32 + (lane ^ (srow & 7))]), gv = u2f4(m28[r]);
        v.x += gv.x * dv.x; v.y += gv.y * dv.y; v.z += gv.z * dv.z; v.w += gv.w * dv.w;
        xv_save[r] = v;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        const float inv = rsqrtf(ss * (1.f / 128.f) + 1.1920928955078125e-7f);
        const float4 sc = u2f4(m48[r]), sh = u2f4(m38[r]);
        const __half2 p0 = __floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y);
        const __half2 p1 = __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
        h2 = make_uint2(*reinterpret_cast<const unsigned*>(&p0), *reinterpret_cast<const unsigned*>(&p1));
      }
      xmh8[r] = h2;
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
    *reinterpret_cast<uint2*>(sX + off) = xmh8[r];
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + 1, s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [](float g, float v) { return g * sigm(g) * v; };
        ha[4 * ks + 0] = pack2h(sw(gv[4 * c0 + 0], gv[32 + 4 * c0 + 0]), sw(gv[4 * c0 + 1], gv[32 + 4 * c0 + 1]));
        ha[4 * ks + 1] = pack2h(sw(gv[4 * c0 + 2], gv[32 + 4 * c0 + 2]), sw(gv[4 * c0 + 3], gv[32 + 4 * c0 + 3]));
        ha[4 * ks + 2] = pack2h(sw(gv[4 * c1 + 0], gv[32 + 4 * c1 + 0]), sw(gv[4 * c1 + 1], gv[32 + 4 * c1 + 1]));
        ha[4 * ks + 3] = pack2h(sw(gv[4 * c1 + 2], gv[32 + 4 * c1 + 2]), sw(gv[4 * c1 + 3], gv[32 + 4 * c1 + 3]));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + 1, sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 xv = xv_save[r];
      const float4 mv = u2f4(m5_save[r]);
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      reinterpret_cast<float4*>(p.x + (size_t)row * 128)[lane] = make_float4(
          xv.x + mv.x * (o0.x + o1.x), xv.y + mv.y * (o0.y + o1.y),
          xv.z + mv.z * (o0.z + o1.z), xv.w + mv.w * (o0.w + o1.w));
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool use(int C, int H, size_t A) {
  static const bool on = hopperKernels() && !(getenv("EF2_AFFN90") && !atoi(getenv("EF2_AFFN90")));
  return on && C == 128 && H >= 64 && (H & 63) == 0 && A >= 64;
}

inline bool useQkv(int C, size_t A) {
  static const bool on = hopperKernels() && !(getenv("EF2_AQKV90") && !atoi(getenv("EF2_AQKV90")));
  return on && C == 128 && A >= 64;
}

inline void runQkv(const float* x, const half* mod, const float* cosT, const float* sinT,
                   const half* wqkvg, uint16_t* qkv16, half* gate, int A) {
  static std::map<const half*, half*> packedQkv;
  static const bool hook = (FORGET_HOOKS.push_back([] { packedQkv.clear(); }), true);
  (void)hook;
  half*& pw = packedQkv[wqkvg];
  if (!pw) {
    pw = wpool<half>((size_t)4 * 128 * 128);
    packAtomQkvWK<<<(unsigned)(((size_t)4 * 128 * 128 + 255) / 256), 256, 0, STREAM>>>(wqkvg, pw);
  }
  static bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(atomQkv90K, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4_SMEM)); attr = true; }
  QkvParams p;
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw, {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = x; p.mod = mod; p.cosT = cosT; p.sinT = sinT; p.qkv16 = qkv16; p.gate = gate; p.A = A;
  atomQkv90K<<<(unsigned)((A + 63) / 64), 512, Q4_SMEM, STREAM>>>(p);
}

inline void run(float* x, const half* ctxh, const half* mod, const half* wao, const half* wup, const half* wdn, int A, int H) {
  static std::map<const half*, std::pair<half*, half*>> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  auto& pk = packed[wup];
  if (!pk.first) {
    pk.first = wpool<half>((size_t)(2 * H + 128) * 128);
    pk.second = wpool<half>((size_t)H * 128);
    packAtomFfnWAttUpK<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wao, wup, pk.first, H);
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.second, H);
  }
  static bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(atomFfn90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B)); attr = true; }
  Params p;
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.first, {128, 128, (uint64_t)(nChunks + 1)}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.second, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = x; p.ctxh = ctxh; p.mod = mod; p.A = A; p.nChunks = nChunks;
  atomFfn90K<<<(unsigned)((A + 63) / 64), 384, SMEM_B, STREAM>>>(p);
}
}  // namespace affn90
