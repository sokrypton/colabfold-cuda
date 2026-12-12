// atomffn90ln.cuh - the AF3 family's atom-block transition in one Hopper kernel: a port of the H100 agent's atomFfn90K
// (ef2/src/atomffn90.cuh, neon-opt-h100 eae193b; its products, ring and epilogue scratch unchanged) to this family's form:
//   act += y * gate;  tn = scale * LN(act) + shift  (mean-centred, f32 gates and scale / shift a row);
//   out = swiglu(tn @ W_up) @ W_dn  (f16 rows: the block's deferred update, added by the NEXT block's normalisation).
// It replaces gatedAddAdaLnRowsK + the widening GEMM + swigluK + the narrowing GEMM: four launches a block of every step.
#pragma once
#include "../../ef2/src/atomffn90.cuh"

namespace affn90 {
struct LnParams {
  CUtensorMap tm_up, tm_dn;      // as Params'
  CUtensorMap tm_u;              // UP: the conditioned up-gate's columns [128 k][64 n][nChunks] f16, box {64, 64, 1}
  float* act;                    // [A][128] f32, updated in place
  const half* y;                 // [A][128] f16: the attention's update
  const float *gate, *scale, *shift;   // [A][128] f32
  half* out;                     // [A][128] f16
  int A, nChunks; float eps;
};

// D[64 x 64 f32] (+)= A[64 x 16 f16] B[16 x 64 f16], both K-major shared-memory descriptors
template <int SD>
__device__ __forceinline__ void mmaSS64(float (&d)[32], uint64_t da, uint64_t db) {
#if LF_TRI90
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
#endif
}
// (UP: Boltz-2's conditioned transition - W1 is [a | b | u] and the gate swish(a) b u: a third weight tile a stage, [64 u][128 k],
// and three stages for four - the A100 agent's atomFfnK<true>, here)
template <bool UP>
__global__ void __launch_bounds__(384, 1) atomFfn90LnK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0), O_BARS = SX_B + NST * STG_B;      // (the namespace's, with the u tile)
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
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
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = wg_all - 1, cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)row * 128) + lane);
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)row * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)row * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(y8[r]), gv = g8[r];
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;                    // act += y * gate
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        const __half2 p0 = __floats2half2_rn(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y);
        const __half2 p1 = __floats2half2_rn(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w);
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

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) fenceF(uv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u), desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u), desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u), desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u), desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u), desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u), desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u), desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u), desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u), desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u), desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u), desc128(su0 + 8192u + 96u));
    }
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
      if constexpr (UP) fenceF(uv);
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) return r * uv[4 * c + k]; else return r; };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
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
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
      reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
          make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}


inline bool useLn(int C, int H, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AFFN90") && !atoi(getenv("AF3_AFFN90")));
  return on && C == 128 && H >= 64 && (H & 63) == 0 && A >= 64;
}
// W1 [128][2 H] -> [nChunks][128 n][128 k] (rows 0..63 a chunk's gate columns, 64..127 its value columns): this file's own
// copy - the ESMFold2 header's packer changed shape when its kernel took the attention's output weight (neon-opt-h100 8e792e3)
__global__ void packAtomFfnWUpLnK(const half* __restrict__ wup, half* __restrict__ out, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  out[t] = wup[(size_t)k * (2 * H) + col];
}
// W1 [128][3 H] = [a | b | u] (the row stride 3 H) -> the gate / value tiles as packAtomFfnWUpK lays them, and u [nChunks][64 n][128 k]
__global__ void packAtomFfnWUp3K(const half* __restrict__ w, half* __restrict__ outUp, half* __restrict__ outU, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  outUp[t] = w[(size_t)k * (3 * H) + col];
  if (n < 64) outU[((size_t)ch * 64 + n) * 128 + k] = w[(size_t)k * (3 * H) + 2 * H + ch * 64 + n];
}
inline void runLn(float* act, const half* y, const float* gate, const float* scale, const float* shift, half* out,
                  const half* wup, const half* wdn, int A, int H, float eps, bool up = false) {
  struct Packed { half *up = nullptr, *dn = nullptr, *u = nullptr; };
  static std::map<const half*, Packed> packed;      // (by the weight: forgotten with it)
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  auto& pk = packed[wup];
  if (!pk.up) {
    pk.up = wpool<half>((size_t)2 * H * 128);
    pk.dn = wpool<half>((size_t)H * 128);
    if (up) {
      pk.u = wpool<half>((size_t)H * 128);
      packAtomFfnWUp3K<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, pk.u, H);
    } else {
      packAtomFfnWUpLnK<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, H);
    }
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.dn, H);
  }
  constexpr int SM0 = SX_B + 4 * STG_B + 256, SM1 = SX_B + 3 * (STG_B + 16384) + 256;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomFfn90LnK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM0));
    CK(cudaFuncSetAttribute(atomFfn90LnK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM1));
    attr = true;
  }
  LnParams p;
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.up, {128, 128, (uint64_t)nChunks}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.dn, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_u = up ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.u, {128, 64, (uint64_t)nChunks}, {256, 16384}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B) : p.tm_dn;
  p.act = act; p.y = y; p.gate = gate; p.scale = scale; p.shift = shift; p.out = out; p.A = A; p.nChunks = nChunks; p.eps = eps;
  if (up) atomFfn90LnK<true><<<(unsigned)((A + 63) / 64), 384, SM1, STREAM>>>(p);
  else atomFfn90LnK<false><<<(unsigned)((A + 63) / 64), 384, SM0, STREAM>>>(p);
}
}  // namespace affn90
