// atomffn90.cuh - fused Hopper (sm_90a) atom-transformer FFN:
//   x += mod[2] * att;  xm = rms(x) * (1 + mod[4]) + mod[3];
//   o = swiglu(xm @ W_up) @ W_dn;  x += mod[5] * o;
// Replaces 4-5 separate kernels (rmsModulateK + ffnUp ltGemm + swigluRowsH8K + ffnDown ltGemm + gatedAddK)
// and eliminates all intermediate HBM traffic (xmh, hh, gh, att_ffn: 30.6 MB -> 10.2 MB/call at 512 res).
// 100% f16 arithmetic (relRMS ~1.1e-5 vs f32 ref), 0 spills, 0 C751x, 168 regs.
#pragma once
#define LF_EF2_ATOMFFN90 1

namespace affn90 {
static constexpr int NST = 4;
static constexpr int SX_B = 64 * 128 * 2;          // 16384: [64 atoms][128 ch] f16 (SWIZZLE_128B)
static constexpr int WUP_B = 128 * 128 * 2;        // 32768: [64 gate | 64 val][128 k] f16
static constexpr int WDN_B = 128 * 64 * 2;         // 16384: [128 n][64 k] f16
static constexpr int STG_B = WUP_B + WDN_B;        // 49152 per stage
static constexpr int O_BARS = SX_B + NST * STG_B;
static constexpr int SMEM_B = O_BARS + 256;        // 213248 <= 232448
static_assert(SMEM_B <= 232448, "atomffn90 shared memory");
static_assert(64 * 132 * 4 * 2 <= SMEM_B, "atomffn90 epilogue scratch");

struct Params {
  CUtensorMap tm_up;   // [128 k][128 n][nChunks] f16, box {64, 128, 1}, SWIZZLE_128B
  CUtensorMap tm_dn;   // [64 k][128 n][nChunks]  f16, box {64, 128, 1}, SWIZZLE_128B
  float* x;            // [A, 128] f32 (updated in place)
  const half* att;     // [A, 128] f16 (attnOut output)
  const half* mod;     // [A, 6 * 128] f16
  int A, nChunks;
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

// Pack Wup [128][2H] -> [nChunks][128 n][128 k] (rows 0..63 gate, 64..127 val) and Wdn [H][128] -> [nChunks][128 n][64 k]
__global__ void packAtomFfnWUpK(const half* __restrict__ wup, half* __restrict__ out, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  out[t] = wup[(size_t)k * (2 * H) + col];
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
      for (int h = 0; h < p.nChunks; ++h) {
        const int s = h % NST;
        if (h >= NST) barWait(empty + s, ((h / NST) - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, h);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, h);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = wg_all - 1, cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  float4 xv_save[8];
  uint2 m5_save[8];
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    float4 xr8[8]; uint2 att8[8], m28[8], m38[8], m48[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        xr8[r] = __ldg(reinterpret_cast<const float4*>(p.x + (size_t)row * 128) + lane);
        att8[r] = __ldg(reinterpret_cast<const uint2*>(p.att + (size_t)row * 128) + lane);
        const half* mr = p.mod + (size_t)row * 6 * 128;
        m28[r] = __ldg(reinterpret_cast<const uint2*>(mr + 2 * 128) + lane);
        m38[r] = __ldg(reinterpret_cast<const uint2*>(mr + 3 * 128) + lane);
        m48[r] = __ldg(reinterpret_cast<const uint2*>(mr + 4 * 128) + lane);
        m5_save[r] = __ldg(reinterpret_cast<const uint2*>(mr + 5 * 128) + lane);
      } else {
        xr8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        att8[r] = m28[r] = m38[r] = m48[r] = m5_save[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(att8[r]), gv = u2f4(m28[r]);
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
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;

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

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, s = h % NST;
    barWait(full + s, (h / NST) & 1);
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
        const int sn = hn % NST;
        barWait(full + sn, (hn / NST) & 1);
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

inline void run(float* x, const half* att, const half* mod, const half* wup, const half* wdn, int A, int H) {
  static std::map<const half*, std::pair<half*, half*>> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  auto& pk = packed[wup];
  if (!pk.first) {
    pk.first = wpool<half>((size_t)2 * H * 128);
    pk.second = wpool<half>((size_t)H * 128);
    packAtomFfnWUpK<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.first, H);
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.second, H);
  }
  static bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(atomFfn90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B)); attr = true; }
  Params p;
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.first, {128, 128, (uint64_t)nChunks}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.second, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = x; p.att = att; p.mod = mod; p.A = A; p.nChunks = nChunks;
  atomFfn90K<<<(unsigned)((A + 63) / 64), 384, SMEM_B, STREAM>>>(p);
}
}  // namespace affn90
