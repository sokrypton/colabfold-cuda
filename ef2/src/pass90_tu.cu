// ESMFold2's work around its trunk blocks, once a pass.
// The full ESMFold2's pair-weighted averaging (8 heads of 16 channels over 128-channel alignment rows) on Hopper, for the LayerNorm, the
// value and gate GEMM, pwaHeadK and the output GEMM. AF3's averaging kernels (af3/src/msapwa90.cuh, NEON's) sum 8 heads of 32 channels:
// two alignment rows side by side are one of theirs, S / 2 of them, so they run here unchanged between a kernel that normalises a row and writes
// its values and gates in that order and one that projects the gated averages and adds them to m. 16-bit storage, f32 sums.
// A unit of its own, as af3's Hopper kernels are.
#include "../../af3/src/tu_common.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define LF_MSAPWA90_TU 1
#include "../../af3/src/msapwa90.cuh"
#include "pass90.h"
namespace pass90 {
using namespace mpwa90;
using B16 = __nv_bfloat16;
constexpr int CM = 128, D = 16, WB = 32768, XB = 16384, VSTR = 72, VB = CM * VSTR * 2;     // (72 halves a staged row: no bank conflicts)
constexpr int VG_SMEM = 2 * WB + 4 * (XB + VB) + 1024, OUT_SMEM = WB + 2 * XB;
// a column's place in its group of 32, so that a thread's accumulators hold eight channels in a row
__host__ __device__ constexpr int perm32(int c) { return (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2); }

// a projection [128 in][128 out] f32 -> [2 blocks of 64 in][128 out][64], f16, in the tensor cores' 128-byte swizzle
__global__ void packK(const float* __restrict__ W, half* __restrict__ out, bool permute) {
  const int c = threadIdx.x, r = permute ? perm32(c) : c;
  for (int k = 0; k < CM; ++k) {
    const int kl = k & 63;
    out[((k >> 6) * CM + r) * 64 + (((kl >> 3) ^ (r & 7)) << 3) + (kl & 7)] = __float2half_rn(W[k * CM + c]);
  }
}

// 64 tokens of one alignment row a warpgroup: LayerNorm, value and gate. v [head][S / 2][row's half * 16 + channel, in perm32's order][nPad];
// sig (the gate's sigmoid) [head][S / 2][n][half * 16 + channel]
__global__ void __launch_bounds__(512, 1)
valueGateK(const B16* __restrict__ m, const float* __restrict__ gamma, const float* __restrict__ beta, const half* __restrict__ Wv,
           const half* __restrict__ Wg, half* __restrict__ v, half* __restrict__ sig, int S, int n, int nPad) {
#if LF_MPWA90
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, wiw = lt >> 5, lane = lt & 31, g = lane >> 2, tig = lane & 3;
  uint8_t *sWv = sm, *sWg = sm + WB, *X = sm + 2 * WB + wg * XB;
  half* st = reinterpret_cast<half*>(sm + 2 * WB + 4 * XB + wg * VB);
  float *sG = reinterpret_cast<float*>(sm + 2 * WB + 4 * (XB + VB)), *sB = sG + CM;
  for (int i = tid; i < WB / 16; i += 512) {
    reinterpret_cast<uint4*>(sWv)[i] = reinterpret_cast<const uint4*>(Wv)[i];
    reinterpret_cast<uint4*>(sWg)[i] = reinterpret_cast<const uint4*>(Wg)[i];
  }
  if (tid < CM) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  fence_proxy_async();
  __syncthreads();
  const uint32_t x = smem_u32(X), wv = smem_u32(sWv), wgw = smem_u32(sWg);
  const int jt = (n + 63) >> 6, tiles = S * jt, S2 = S >> 1;
  const int lr = lt >> 1, cb = (lt & 1) * 64, r0 = wiw * 16 + g, r1 = r0 + 8;
  auto gemm = [&](float (&a)[64], uint32_t w) __attribute__((always_inline)) {
    wgmma_fence();
    wgmma_ss_n128k16_f16<0>(a, desc_sw128(x), desc_sw128(w));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 32), desc_sw128(w + 32));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 64), desc_sw128(w + 64));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 96), desc_sw128(w + 96));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8192), desc_sw128(w + 16384));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8224), desc_sw128(w + 16416));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8256), desc_sw128(w + 16448));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8288), desc_sw128(w + 16480));
    wgmma_commit();
  };
  for (int tile = blockIdx.x * 4 + wg; tile < tiles; tile += gridDim.x * 4) {
    const int s = tile / jt, j0 = (tile % jt) * 64, odd = s & 1, s2 = s >> 1;
    {                                                       // a warp's 16 tokens, two threads a token: LayerNorm, f16
      const bool ok = j0 + lr < n;
      const uint4* src = reinterpret_cast<const uint4*>(m + ((size_t)s * n + j0 + lr) * CM + cb);
      float f[64], sum = 0.f, sq = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint4 u = ok ? __ldg(src + q) : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          f[q * 8 + 2 * k] = __uint_as_float(w[k] << 16); f[q * 8 + 2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
          sum += f[q * 8 + 2 * k] + f[q * 8 + 2 * k + 1];
        }
      }
      sum += __shfl_xor_sync(~0u, sum, 1);
      const float mean = sum * (1.f / CM);
#pragma unroll
      for (int k = 0; k < 64; ++k) { f[k] -= mean; sq = fmaf(f[k], f[k], sq); }
      sq += __shfl_xor_sync(~0u, sq, 1);
      const float inv = rsqrtf(sq * (1.f / CM) + 1e-5f);
      const float *G = sG + cb, *B = sB + cb;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        uint4 u = make_uint4(0, 0, 0, 0);
        const int c = q * 8;
        if (ok) u = make_uint4(pack_h2(fmaf(f[c] * inv, G[c], B[c]), fmaf(f[c + 1] * inv, G[c + 1], B[c + 1])),
                               pack_h2(fmaf(f[c + 2] * inv, G[c + 2], B[c + 2]), fmaf(f[c + 3] * inv, G[c + 3], B[c + 3])),
                               pack_h2(fmaf(f[c + 4] * inv, G[c + 4], B[c + 4]), fmaf(f[c + 5] * inv, G[c + 5], B[c + 5])),
                               pack_h2(fmaf(f[c + 6] * inv, G[c + 6], B[c + 6]), fmaf(f[c + 7] * inv, G[c + 7], B[c + 7])));
        *reinterpret_cast<uint4*>(X + (cb ? 8192 : 0) + sw128(lr, q)) = u;
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    float a[64];
    gemm(a, wv);
    wgmma_wait0();
    wgmma_fence64(a);
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      const int c = q * 8 + tig * 2;
      st[c * VSTR + r0] = __float2half_rn(a[4 * q]);     st[(c + 1) * VSTR + r0] = __float2half_rn(a[4 * q + 1]);
      st[c * VSTR + r1] = __float2half_rn(a[4 * q + 2]); st[(c + 1) * VSTR + r1] = __float2half_rn(a[4 * q + 3]);
    }
    named_bar_sync(1 + wg, 128);
    const int e = lt >> 3, jq = (lt & 7) * 8;
#pragma unroll
    for (int h = 0; h < 8; ++h)
      *reinterpret_cast<uint4*>(v + (((size_t)h * S2 + s2) * 32 + perm32(odd * 16 + e)) * nPad + j0 + jq) =
          *reinterpret_cast<const uint4*>(st + (h * D + e) * VSTR + jq);
    gemm(a, wgw);
    wgmma_wait0();
    wgmma_fence64(a);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int b = l * 16, h = 2 * l + (tig >> 1);
      half* dst = sig + (((size_t)h * S2 + s2) * n + j0) * 32 + odd * 16 + (tig & 1) * 8;
      if (j0 + r0 < n) *reinterpret_cast<uint4*>(dst + r0 * 32) = make_uint4(
          pack_h2(sigm1(a[b]), sigm1(a[b + 1])), pack_h2(sigm1(a[b + 4]), sigm1(a[b + 5])),
          pack_h2(sigm1(a[b + 8]), sigm1(a[b + 9])), pack_h2(sigm1(a[b + 12]), sigm1(a[b + 13])));
      if (j0 + r1 < n) *reinterpret_cast<uint4*>(dst + r1 * 32) = make_uint4(
          pack_h2(sigm1(a[b + 2]), sigm1(a[b + 3])), pack_h2(sigm1(a[b + 6]), sigm1(a[b + 7])),
          pack_h2(sigm1(a[b + 10]), sigm1(a[b + 11])), pack_h2(sigm1(a[b + 14]), sigm1(a[b + 15])));
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

// 32 tokens of two alignment rows a warpgroup: the 128 gated channels projected and added to m
__global__ void __launch_bounds__(256, 2)
outputK(const half* __restrict__ o, const half* __restrict__ W, B16* __restrict__ m, int S, int n) {
#if LF_MPWA90
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, wiw = lt >> 5, lane = lt & 31, g = lane >> 2, tig = lane & 3;
  uint8_t* X = sm + WB + wg * XB;
  for (int i = tid; i < WB / 16; i += 256) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(W)[i];
  fence_proxy_async();
  __syncthreads();
  const uint32_t x = smem_u32(X), w = smem_u32(sm);
  const int jt = (n + 31) >> 5, S2 = S >> 1, tiles = S2 * jt;
  for (int tile = blockIdx.x * 2 + wg; tile < tiles; tile += gridDim.x * 2) {
    const int s2 = tile / jt, j0 = (tile % jt) * 32;        // (row r of the tile: token r / 2, alignment row 2 s2 + (r & 1))
    const int lr = lt >> 1, part = lt & 1, jl = j0 + (lr >> 1);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const uint4 u = jl < n ? __ldg(reinterpret_cast<const uint4*>(o + (((size_t)h * S2 + s2) * n + jl) * 32 + (lr & 1) * 16 + part * 8))
                             : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(X + (h >> 2) * 8192 + sw128(lr, (h & 3) * 2 + part)) = u;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    float a[64];
    wgmma_fence();
    wgmma_ss_n128k16_f16<0>(a, desc_sw128(x), desc_sw128(w));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 32), desc_sw128(w + 32));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 64), desc_sw128(w + 64));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 96), desc_sw128(w + 96));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8192), desc_sw128(w + 16384));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8224), desc_sw128(w + 16416));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8256), desc_sw128(w + 16448));
    wgmma_ss_n128k16_f16<1>(a, desc_sw128(x + 8288), desc_sw128(w + 16480));
    wgmma_commit();
    // (the rows added to, read while the product runs)
    uint4 cur[2][4]; bool ok[2]; uint4* at[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int r = wiw * 16 + g + 8 * z, j = j0 + (r >> 1);
      ok[z] = j < n;
      at[z] = reinterpret_cast<uint4*>(m + ((size_t)(2 * s2 + (r & 1)) * n + j) * CM + tig * 8);
#pragma unroll
      for (int l = 0; l < 4; ++l) cur[z][l] = ok[z] ? at[z][l * 4] : make_uint4(0, 0, 0, 0);
    }
    wgmma_wait0();
    wgmma_fence64(a);
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      if (!ok[z]) continue;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t c[4] = { cur[z][l].x, cur[z][l].y, cur[z][l].z, cur[z][l].w }; uint32_t r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int b = l * 16 + k * 4 + 2 * z;
          const __nv_bfloat162 p = __floats2bfloat162_rn(__uint_as_float(c[k] << 16) + a[b], __uint_as_float(c[k] & 0xffff0000u) + a[b + 1]);
          r[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        at[z][l * 4] = make_uint4(r[0], r[1], r[2], r[3]);
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

void pack(const float* value, const float* gate, const float* output, half* v, half* g, half* out, cudaStream_t s) {
  packK<<<1, 128, 0, s>>>(value, v, false);
  packK<<<1, 128, 0, s>>>(gate, g, true);
  packK<<<1, 128, 0, s>>>(output, out, true);
}
void run(B16* m, const Weights& w, const CUtensorMap& tmW, const CUtensorMap& tmV, half* v, half* sig, half* out, int S, int n, int nPad,
         cudaStream_t s) {
#if LF_EF2_PWA90_BM384
#if !LF_MPWA_WS || !LF_MPWA_RESV_128 || !LF_MPWA_STREAM_BM384
#error "LF_EF2_PWA90_BM384 requires LF_MPWA_WS=1, LF_MPWA_RESV_128=1, LF_MPWA_STREAM_BM384=1"
#endif
  constexpr int BM384_SMEM = 3 * 4 * 16384 + 128;
  static const int sms = [] {
    int dev = 0, k = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev));
    const auto smem = [](auto* f, int bytes) { CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); };
    smem(valueGateK, VG_SMEM); smem(outputK, OUT_SMEM);
    smem(pwa90ResV16_K<2, 2>, 7 * 16384 + 64);
    smem(pwa90ResV16WsK<128, 4>, 4 * 16384 + 10 * 16384 + 128);
    smem(pwa90Stream16WsBm384K, BM384_SMEM);
    return k;
  }();
  const auto grid = [](int tiles, int perBlock, int most) { return (unsigned)std::min((tiles + perBlock - 1) / perBlock, most); };
  valueGateK<<<grid(S * ((n + 63) / 64), 4, sms), 512, VG_SMEM, s>>>(m, w.scale, w.offset, w.v, w.g, v, sig, S, n, nPad);
  PwaParams16 p{};
  p.tmW = tmW; p.tmV = tmV; p.sig16 = sig; p.out16 = out; p.S = S / 2; p.n = n; p.heads = 8;
  const int chunks = (n + 63) / 64, groups = (S / 2 + 3) / 4;
  if (chunks <= 5) pwa90ResV16_K<2, 2><<<8 * groups, 256, 2 * 16384 + chunks * 16384 + 64, s>>>(p, chunks);
  else if (chunks <= 9) pwa90ResV16WsK<128, 4><<<8 * groups, 384, 4 * 16384 + chunks * 16384 + 128, s>>>(p, chunks);
  else {
    const int tiles = 8 * ((n + 383) / 384) * groups;
    pwa90Stream16WsBm384K<<<(unsigned)std::min(tiles, sms), 512, BM384_SMEM, s>>>(p, chunks, tiles);
  }
  outputK<<<grid(S / 2 * ((n + 31) / 32), 2, 2 * sms), 256, OUT_SMEM, s>>>(out, w.out, m, S, n);
#else
  constexpr int STREAM_SMEM = 2 * 32768 + 64, WS_SMEM = 4 * 3 * 16384 + 128;
  static const int sms = [] {
    int dev = 0, k = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev));
    const auto smem = [](auto* f, int bytes) { CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); };
    smem(valueGateK, VG_SMEM); smem(outputK, OUT_SMEM);
    smem(pwa90ResV16_K<2, 2>, 7 * 16384 + 64); smem(pwa90ResV16_K<4, 1>, 2 * 32768 + 10 * 16384 + 64);
    smem(pwa90Stream16WsK, WS_SMEM); smem(pwa90Stream16K, STREAM_SMEM);
    return k;
  }();
  const auto grid = [](int tiles, int perBlock, int most) { return (unsigned)std::min((tiles + perBlock - 1) / perBlock, most); };
  valueGateK<<<grid(S * ((n + 63) / 64), 4, sms), 512, VG_SMEM, s>>>(m, w.scale, w.offset, w.v, w.g, v, sig, S, n, nPad);
  PwaParams16 p{};
  p.tmW = tmW; p.tmV = tmV; p.sig16 = sig; p.out16 = out; p.S = S / 2; p.n = n; p.heads = 8;
  const int chunks = (n + 63) / 64, groups = (S / 2 + 3) / 4;          // (af3's choice of kernel by length: msapwa90_tu.cu)
  if (chunks <= 5) pwa90ResV16_K<2, 2><<<8 * groups, 256, 2 * 16384 + chunks * 16384 + 64, s>>>(p, chunks);
  else if (wide(n)) pwa90ResV16_K<4, 1><<<8 * groups, 512, 2 * 32768 + chunks * 16384 + 64, s>>>(p, chunks);
  else if (chunks <= 20) {
    const int tiles = 8 * ((n + 255) / 256) * groups;
    pwa90Stream16WsK<<<(unsigned)std::min(tiles, sms), 384, WS_SMEM, s>>>(p, chunks, tiles);
  } else pwa90Stream16K<<<8 * ((n + 127) / 128) * groups, 256, STREAM_SMEM, s>>>(p, chunks);
  outputK<<<grid(S / 2 * ((n + 31) / 32), 2, 2 * sms), 256, OUT_SMEM, s>>>(out, w.out, m, S, n);
#endif
}
// ---- the recycle: LayerNorm(lm + zInit), its projection and the decay of z, for recycleNormBf16K, a GEMM into f32 rows and decayUpdate16K
// (trunk.cuh). The same bytes: the sums are taken in the order those take them.
#if LF_MPWA90
template <int SD>
MP90_DEVI void mma256(float (&d)[128], uint64_t a, uint64_t b) {
  if constexpr (SD == 0) asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),"=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),"=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),"=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),"=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127]) : "l"(a), "l"(b));
  else asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(a), "l"(b));
}
#endif
constexpr int RW = 131072, RX = 32768, R_SMEM = RW + 2 * RX + 3 * 1024;
__global__ void packProjectionK(const half* __restrict__ w, half* __restrict__ out) {
  const int c = threadIdx.x, r = perm32(c);
  for (int k = 0; k < 256; ++k) {
    const int kl = k & 63;
    out[((k >> 6) * 256 + r) * 64 + (((kl >> 3) ^ (r & 7)) << 3) + (kl & 7)] = w[k * 256 + c];
  }
}
MP90_DEVI void read128(const B16* p, float (&x)[128], bool add) {
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p) + q); const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float a = __uint_as_float(w[k] << 16), b = __uint_as_float(w[k] & 0xffff0000u);
      if (add) { x[8 * q + 2 * k] += a; x[8 * q + 2 * k + 1] += b; } else { x[8 * q + 2 * k] = a; x[8 * q + 2 * k + 1] = b; }
    }
  }
}
MP90_DEVI void read128(const float* p, float (&x)[128], bool) {
#pragma unroll
  for (int q = 0; q < 32; ++q) {
    const float4 u = __ldg(reinterpret_cast<const float4*>(p) + q);
    x[4 * q] += u.x; x[4 * q + 1] += u.y; x[4 * q + 2] += u.z; x[4 * q + 3] += u.w;
  }
}
// A warpgroup takes 64 pairs, two threads a pair: channels 0-127 and 128-255. A row's sum is, for each of 32 columns c mod 32, its eight terms in
// turn, then the columns' sums halved 16, 8, 4, 2, 1 apart: the first thread's four terms go on into the second's
template <class TI>
__global__ void __launch_bounds__(256, 1)
recycleK(const B16* __restrict__ lm, const TI* __restrict__ zi, const float* __restrict__ scale, const float* __restrict__ offset,
         const half* __restrict__ W, const float* __restrict__ decay, B16* __restrict__ z, size_t rows) {
#if LF_MPWA90
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, wiw = lt >> 5, lane = lt & 31, g = lane >> 2, tig = lane & 3;
  uint8_t* X = sm + RW + wg * RX;
  float *sS = reinterpret_cast<float*>(sm + RW + 2 * RX), *sO = sS + 256, *sD = sO + 256;
  for (int i = tid; i < RW / 16; i += 256) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(W)[i];
  sS[tid] = scale[tid]; sO[tid] = offset[tid]; sD[tid] = decay[tid];
  fence_proxy_async();
  __syncthreads();
  const uint32_t x = smem_u32(X), w = smem_u32(sm);
  const size_t tiles = (rows + 63) / 64;
  const int lr = lt >> 1, up = lt & 1;
  auto rowSum = [&](const float (&v)[128], auto f) __attribute__((always_inline)) {
    float s[32];
#pragma unroll
    for (int c = 0; c < 32; ++c) s[c] = up ? 0.f : ((f(v[c]) + f(v[32 + c])) + f(v[64 + c])) + f(v[96 + c]);
#pragma unroll
    for (int c = 0; c < 32; ++c) { const float o = __shfl_xor_sync(~0u, s[c], 1); if (up) s[c] = (((o + f(v[c])) + f(v[32 + c])) + f(v[64 + c])) + f(v[96 + c]); }
#pragma unroll
    for (int c = 0; c < 16; ++c) s[c] += s[c + 16];
#pragma unroll
    for (int c = 0; c < 8; ++c) s[c] += s[c + 8];
#pragma unroll
    for (int c = 0; c < 4; ++c) s[c] += s[c + 4];
#pragma unroll
    for (int c = 0; c < 2; ++c) s[c] += s[c + 2];
    s[0] += s[1];
    const float o = __shfl_xor_sync(~0u, s[0], 1);
    return up ? s[0] : o;
  };
  for (size_t tile = (size_t)blockIdx.x * 2 + wg; tile < tiles; tile += (size_t)gridDim.x * 2) {
    const size_t p0 = tile * 64;
    {
      const bool ok = p0 + lr < rows;
      const size_t at = (p0 + (ok ? lr : 0)) * 256 + up * 128;
      float v[128];
      read128(lm + at, v, false); read128(zi + at, v, true);
      const float mean = rowSum(v, [](float a) { return a; }) / 256.f;
#pragma unroll
      for (int c = 0; c < 128; ++c) v[c] = v[c] - mean;
      const float inv = rsqrtf(rowSum(v, [](float a) { return a * a; }) / 256.f + 1e-5f);
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        uint32_t u[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c = 8 * q + 2 * k, cc = up * 128 + c;
          u[k] = ok ? pack_h2(v[c] * inv * sS[cc] + sO[cc], v[c + 1] * inv * sS[cc + 1] + sO[cc + 1]) : 0u;
        }
        *reinterpret_cast<uint4*>(X + (up * 2 + (q >> 3)) * 8192 + sw128(lr, q & 7)) = make_uint4(u[0], u[1], u[2], u[3]);
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    float d[128];
    wgmma_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t xk = x + kb * 8192, wk = w + kb * 32768;
      if (kb == 0) mma256<0>(d, desc_sw128(xk), desc_sw128(wk)); else mma256<1>(d, desc_sw128(xk), desc_sw128(wk));
      mma256<1>(d, desc_sw128(xk + 32), desc_sw128(wk + 32));
      mma256<1>(d, desc_sw128(xk + 64), desc_sw128(wk + 64));
      mma256<1>(d, desc_sw128(xk + 96), desc_sw128(wk + 96));
    }
    wgmma_commit();
    wgmma_wait0();
    asm volatile("" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]));
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const size_t r = p0 + wiw * 16 + g + 8 * y;
      if (r >= rows) continue;
      uint4* at = reinterpret_cast<uint4*>(z + r * 256 + tig * 8);
      uint4 cur[8];
#pragma unroll
      for (int l = 0; l < 8; ++l) cur[l] = at[l * 4];
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const uint32_t c[4] = { cur[l].x, cur[l].y, cur[l].z, cur[l].w }; uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int b = l * 16 + k * 4 + 2 * y, cc = l * 32 + tig * 8 + 2 * k;
          const __nv_bfloat162 n = __floats2bfloat162_rn(sD[cc] * __uint_as_float(c[k] << 16) + d[b], sD[cc + 1] * __uint_as_float(c[k] & 0xffff0000u) + d[b + 1]);
          o[k] = *reinterpret_cast<const uint32_t*>(&n);
        }
        at[l * 4] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
static int smCount() {
  static const int k = [] {
    int dev = 0, n = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaFuncSetAttribute(recycleK<B16>, cudaFuncAttributeMaxDynamicSharedMemorySize, R_SMEM));
    CK(cudaFuncSetAttribute(recycleK<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, R_SMEM));
    return n;
  }();
  return k;
}
void packProjection(const half* w, half* packed, cudaStream_t s) { packProjectionK<<<1, 256, 0, s>>>(w, packed); }
template <class TI>
static void recycleT(const B16* lm, const TI* zi, const float* sc, const float* of, const half* W, const float* a, B16* z, size_t rows, cudaStream_t s) {
  const size_t blocks = (rows + 127) / 128;
  recycleK<TI><<<(unsigned)std::min<size_t>(blocks, smCount()), 256, R_SMEM, s>>>(lm, zi, sc, of, W, a, z, rows);
}
void recycle(const B16* lm, const B16* zi, const float* sc, const float* of, const half* W, const float* a, B16* z, size_t rows, cudaStream_t s) { recycleT(lm, zi, sc, of, W, a, z, rows, s); }
void recycle(const B16* lm, const float* zi, const float* sc, const float* of, const half* W, const float* a, B16* z, size_t rows, cudaStream_t s) { recycleT(lm, zi, sc, of, W, a, z, rows, s); }
// ---- the language model's pair dropped out for a pass (trunk.cuh's dropoutK, the same draws and bytes), read bf16 with its 1 / (1 - p) in it:
// that scale is every pass's, and rounding after it is what dropoutK does
__device__ __forceinline__ uint64_t mix64p(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__global__ void dropoutScaledK(const float* __restrict__ in, B16* __restrict__ out, size_t n, float p) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = (B16)(in[t] / (1.f - p));
}
__global__ void dropout16K(const B16* __restrict__ in, B16* __restrict__ out, size_t n4, float p, uint64_t seed, uint64_t stream) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(in) + t);
  uint32_t w[2] = { v.x, v.y };
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float u = (float)(mix64p(seed ^ mix64p(stream * 0x100000001B3ull + (4 * t + k))) >> 40) * (1.f / 16777216.f);
    if (u < p) w[k >> 1] &= k & 1 ? 0x0000ffffu : 0xffff0000u;
  }
  reinterpret_cast<uint2*>(out)[t] = make_uint2(w[0], w[1]);
}
void dropoutScaled(const float* in, B16* out, size_t n, float p, cudaStream_t s) { dropoutScaledK<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(in, out, n, p); }
void dropout(const B16* scaled, B16* out, size_t n, float p, uint64_t seed, uint64_t stream, cudaStream_t s) {
  dropout16K<<<(unsigned)((n / 4 + 255) / 256), 256, 0, s>>>(scaled, out, n / 4, p, seed, stream);      // (n: a multiple of 256)
}
}  // namespace pass90
