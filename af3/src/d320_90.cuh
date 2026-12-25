// d320_90.cuh: the 320 x 128 5-warpgroup out/down tile (--d320). Included inside namespace dgemm90, after launchF16Tile192x256_3WgFuseRes.
// 5-WG FP16 X @ W^T (BM=320, BN=128, BK=64, 640 thr) with PERM32 + ZeroY STG.128 + PRE_W + PDL.
// At M=7000, N=768: 22 x 6 = 132 CTAs (one full wave, 5 units of 64x128 per SM) in place of
// f16Tile192x256_3WgZeroYK's 37 x 3 = 111 CTAs (6 units per SM, 21 SMs idle). The stage is
// (320 + 128) x 64 x 2 = 57344 B, the same as 192x256's, so ST=4 keeps the same 224 KiB footprint.
inline int D320 = 1;   // (default on) --d320=0 restores the 192x256 tile for runF16OutZy / runF16DownZy / runF16ZyFuseRes's last case

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)   // (device-only helpers, as denoisegemm90.cuh lines 62..)
template <int SD>
__device__ __forceinline__ void wgmma_f16h_n128(uint32_t (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "l"(da), "l"(db));
  }
}

// dgStoreAndCheck for 4 groups of 32 columns (N=128): same stores, same max-abs overflow check.
__device__ __forceinline__ void dgStoreAndCheck4(half* dst, const uint32_t* acc, int o, int row, int liveM) {
  __half2 m0{}, m1{};
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const int b = gg * 8;
    const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
    *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
    if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
    else if (gg == 1) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
    else if (gg == 2) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
    else              { m1 = dgStepMaxAbs(m1, w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
  }
  if (row < liveM) {
    const __half2 fin = __hmax2_nan(m0, m1);
    dgMarkOvf(dgExpCarry2(*reinterpret_cast<const uint32_t*>(&fin)));
  }
}

#endif
template <int ST, int KFIX = 0, bool HACC = false, bool FUSE_RES = false>
__global__ void __launch_bounds__(640, 1)
f16Tile320x128_5WgZeroYK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 320, BN = 128, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB, &p.tmW, bars + 0, 0, n0);
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,                &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 160 * BK * 2, &p.tmX, bars + 0, 0, m0 + 160);
    }
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,                &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB,                &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 160 * BK * 2, &p.tmX, bars + s, s * BK, m0 + 160);
      }
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[32], float[64]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n128<SD>(acc, dA,        dB);
      wgmma_f16h_n128<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n128<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n128<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n128<SD>(acc, dA,        dB);
      wgmma_f16_n128<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n128<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n128<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,                &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB,                &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 160 * BK * 2, &p.tmX, bars + rs, nxtCh * BK, m0 + 160);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  if constexpr (FUSE_RES && HACC) {   // (C239 gated residual: act += y * sigm(gate), no y store)
    dgFuseResF16Hacc<128, 2>(acc, p, m0, n0, wg, wiw, lane);
    return;
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck4(dst, acc, side ? 1 : 0, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

template <int ST, int KFIX = 0>
inline void launchF16Tile320x128_5Wg(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 320, BN = 128, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile320x128_5WgZeroYK smem");
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 160);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM;
  const dim3 gr((unsigned)p.mTiles, (unsigned)(N / BN));
  if (dgHaccOn(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16Tile320x128_5WgZeroYK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
    pdlLaunch(f16Tile320x128_5WgZeroYK<ST, KFIX, true>, gr, dim3(640), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(f16Tile320x128_5WgZeroYK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(f16Tile320x128_5WgZeroYK<ST, KFIX>, gr, dim3(640), smem, p);
}
// 16a2 HACC only (--approx=0/1 and the f32 overflow retry keep the existing forms); one full wave: M 6337..7040 on 132 SMs (Bench7 1400).
// Timed on 132-SM cards only: on 114 SMs (H100 PCIe) the one-wave window moves to M 5377..6080, untimed, so those keep 192x256.
inline bool useD320(int M) { return D320 && smCount() == 132 && dgHaccEligible(M, 768) && ((M + 319) / 320) * 6 <= smCount(); }

template <int ST, int KFIX = 0>
inline void launchF16Tile320x128_5WgFuseRes(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, const FuseResP& fr) {
  constexpr int BM = 320, BN = 128, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile320x128_5WgZeroYK smem");
  using KFn = decltype(&f16Tile320x128_5WgZeroYK<ST, KFIX, true, true>);
  KFn fn = f16Tile320x128_5WgZeroYK<ST, KFIX, true, true>;
  static LF_TLS bool attrH = false;
  if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 160);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = fr.liveM;
  p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff; p.ldg = fr.ldg; p.period = fr.period; p.aProp = fr.aProp;
  pdlLaunch(fn, dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(640), smem, p);
}
