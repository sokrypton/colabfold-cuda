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
  float* act;                    // [A][128] f32, updated in place
  const half* y;                 // [A][128] f16: the attention's update
  const float *gate, *scale, *shift;   // [A][128] f32
  half* out;                     // [A][128] f16
  int A, nChunks; float eps;
};

__global__ void __launch_bounds__(384, 1) atomFfn90LnK(const __grid_constant__ LnParams p) {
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
inline void runLn(float* act, const half* y, const float* gate, const float* scale, const float* shift, half* out,
                  const half* wup, const half* wdn, int A, int H, float eps) {
  static std::map<const half*, std::pair<half*, half*>> packed;      // (by the weight: forgotten with it)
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
  if (!attr) { CK(cudaFuncSetAttribute(atomFfn90LnK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B)); attr = true; }
  LnParams p;
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.first, {128, 128, (uint64_t)nChunks}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.second, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.act = act; p.y = y; p.gate = gate; p.scale = scale; p.shift = shift; p.out = out; p.A = A; p.nChunks = nChunks; p.eps = eps;
  atomFfn90LnK<<<(unsigned)((A + 63) / 64), 384, SMEM_B, STREAM>>>(p);
}
}  // namespace affn90
