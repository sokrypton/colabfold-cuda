// test_pwa90.cu - a PROTOTYPE, not shipped (dev/af3.md, "The MSA averaging in one wgmma kernel: built as a test, not taken").
//   nvcc -O2 -std=c++17 -arch=sm_90a af3/test_pwa90.cu -o /tmp/test_pwa90 -lcuda && /tmp/test_pwa90
// It checks the kernel against a CPU reference and times it at Boltz-2's shape (7,721 rows, 261 tokens, 8 heads of 32).
// -DABL with -DNOMMA, -DNOEPI, -DNOGATE times it with a part removed; -DPREF=<pairs> prefetches the gate.
// The MSA pair-weighted averaging in one wgmma kernel: out[s][i][h d + e] = sigmoid(gate) * sum_j w[h][i][j] v[s][j][h d + e]
// W_h resident (K-major tiles), v streamed through a TMA view with rows and tokens swapped ([j][2 s x 32 e] tiles: transposed B).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
namespace pwa90 {
#define DEVI __device__ __forceinline__
struct P { CUtensorMap tw, tv; const half* gate; half* out; int S, n, Wd, d, NC, K16, IG, SR, pairsPer; };
DEVI uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void barInit(uint64_t* m, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(c) : "memory"); }
DEVI void barArrive(uint64_t* m) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory"); }
DEVI void barExpect(uint64_t* m, uint32_t b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(b) : "memory"); }
DEVI void barWait(uint64_t* m, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nWT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WT;\n}" :: "r"(sa(m)), "r"(par) : "memory");
}
DEVI void tma2(const CUtensorMap* m, void* dst, uint64_t* bar, int x, int y) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(sa(dst)), "l"(m), "r"(sa(bar)), "r"(x), "r"(y) : "memory");
}
DEVI void tma3(const CUtensorMap* m, void* dst, uint64_t* bar, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(sa(dst)), "l"(m), "r"(sa(bar)), "r"(x), "r"(y), "r"(z) : "memory");
}
DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// the transposed B as the instruction reads it (found by one-hot probes): a K row is 64 bytes of 32 N, 8-row groups 512 B
// apart, and the next 32 N are `lbo` bytes on - so a tile is [2 rows s][64 j][32 e], each row's plane loaded on its own
DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void fenceF(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// D[64 x 32 f32] += A[64 x 16 f16, K-major rows of 128 bytes (128B swizzle)] B[16 x 32 f16, N-major rows of 64 bytes (64B swizzle)]
DEVI void mma(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a), "l"(b));
}
DEVI float sig(float x) { return 0.5f + 0.5f * tanhf(0.5f * x); }
constexpr int TILE = 8192;
// R i-tiles a block (a warpgroup each) and a producer warp; NSTG stages of v
template <int R, int NSTG>
__global__ void __launch_bounds__(R * 128 + 32, 1) pwa90K(const __grid_constant__ P p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int bid = blockIdx.x, sr = bid % p.SR, ig = (bid / p.SR) % p.IG, h = bid / (p.SR * p.IG);
  const int NC = p.NC;
  uint8_t* const W = smem;
  uint8_t* const ST = smem + (size_t)R * NC * TILE;
  uint64_t* const bars = reinterpret_cast<uint64_t*>(ST + (size_t)NSTG * TILE);
  uint64_t* const full = bars; uint64_t* const empty = bars + NSTG; uint64_t* const wbar = bars + 2 * NSTG;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NSTG; ++s) { barInit(full + s, 1); barInit(empty + s, R); }
    barInit(wbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int pair0 = sr * p.pairsPer, pairs = min(p.pairsPer, (p.S + 1) / 2 - pair0);
  if (pairs <= 0) return;
  if (tid == 0) {
    barExpect(wbar, (uint32_t)(R * NC * TILE));
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < NC; ++c) tma2(&p.tw, W + ((size_t)r * NC + c) * TILE, wbar, c * 64, h * p.n + (ig * R + r) * 64);
  }
  if (wg == R) {                                   // the producer warp
    if (lane == 0) {
      for (int t = 0; t < pairs * NC; ++t) {
        const int s = t % NSTG, round = t / NSTG, sp = t / NC, c = t - sp * NC;
        if (round) barWait(empty + s, (round - 1) & 1);
        barExpect(full + s, TILE);
        tma3(&p.tv, ST + (size_t)s * TILE, full + s, h * p.d, (pair0 + sp) * 2, c * 64);
        tma3(&p.tv, ST + (size_t)s * TILE + 4096, full + s, h * p.d, (pair0 + sp) * 2 + 1, c * 64);
      }
    }
    return;
  }
  barWait(wbar, 0);
  const uint32_t wBase = sa(W) + (uint32_t)wg * NC * TILE, stBase = sa(ST);
  const int i0 = (ig * R + wg) * 64 + warp * 16 + g;         // this thread's rows: i0 and i0 + 8
  const half* const gate = p.gate; half* const out = p.out;
  float acc[32];
  for (int sp = 0; sp < pairs; ++sp) {
#pragma unroll
    for (int k = 0; k < 32; ++k) acc[k] = 0.f;
#ifdef PREF
    if (tig == 0 && sp + PREF < pairs) {                       // the gate rows this thread's four lanes read PREF pairs on: asked of L2 now
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const int sg = (pair0 + sp + PREF) * 2 + q, i = i0 + half8 * 8;
          if (sg < p.S && i < p.n) asm volatile("prefetch.global.L2 [%0];" :: "l"(gate + ((size_t)sg * p.n + i) * p.Wd + h * p.d) : "memory");
        }
    }
#endif
    for (int c = 0; c < NC; ++c) {
      const int t = sp * NC + c, s = t % NSTG, round = t / NSTG;
      barWait(full + s, round & 1);
      const int kmax = min(4, p.K16 - c * 4);
      fenceF(acc); wgFence();
      for (int kk = 0; kk < kmax; ++kk) {
        const uint64_t da = desc128(wBase + c * TILE + kk * 32);
#ifndef NOMMA
        mma(acc, da, desc64(stBase + s * TILE + kk * 1024));
        mma(acc + 16, da, desc64(stBase + s * TILE + 4096 + kk * 1024));
#endif
      }
      wgCommit(); wgWait0();
      fenceF(acc);
      if (lane == 0 && warp == 0) barArrive(empty + s);
    }
    const int sA = (pair0 + sp) * 2;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int s = sA + q;
      if (s >= p.S) continue;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int e = et * 8 + tig * 2;
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const int i = i0 + half8 * 8;
          if (i >= p.n) continue;
          const size_t at = ((size_t)s * p.n + i) * p.Wd + h * p.d + e;
#ifdef NOEPI
          if (at == 0x7fffffffffffull)
#endif
          {
#ifdef NOGATE
          const float2 gf = make_float2(1.f, 1.f);
#else
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(gate + at));
#endif
          *reinterpret_cast<__half2*>(out + at) = __floats2half2_rn(acc[16 * q + 4 * et + 2 * half8] * sig(gf.x), acc[16 * q + 4 * et + 2 * half8 + 1] * sig(gf.y));
          }
        }
      }
    }
  }
}
template <int R, int NSTG>
void run(const half* v, const half* w, int ldw, const half* gate, half* out, int S, int n, int heads, int d, int sms) {
  P p{}; p.gate = gate; p.out = out; p.S = S; p.n = n; p.Wd = heads * d; p.d = d; p.NC = (n + 63) / 64; p.K16 = (n + 15) / 16;
  const int tiles = (n + 63) / 64; p.IG = (tiles + R - 1) / R;
  p.SR = std::max(1, sms / (heads * p.IG)); p.pairsPer = ((S + 1) / 2 + p.SR - 1) / p.SR;
  { cuuint64_t dims[2] = {(cuuint64_t)ldw, (cuuint64_t)heads * n}, strides[1] = {(cuuint64_t)ldw * 2}; cuuint32_t box[2] = {64, 64}, es[2] = {1, 1};
    if (cuTensorMapEncodeTiled(&p.tw, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)w, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) { printf("tw encode failed\n"); exit(1); } }
  { cuuint64_t dims[3] = {(cuuint64_t)p.Wd, (cuuint64_t)S, (cuuint64_t)n}, strides[2] = {(cuuint64_t)n * p.Wd * 2, (cuuint64_t)p.Wd * 2};
    cuuint32_t box[3] = {32, 1, 64}, es[3] = {1, 1, 1};
    if (cuTensorMapEncodeTiled(&p.tv, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, (void*)v, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) { printf("tv encode failed\n"); exit(1); } }
  const size_t sm = (size_t)R * p.NC * TILE + (size_t)NSTG * TILE + 256;
  static bool attr = false; if (!attr) { cudaFuncSetAttribute(pwa90K<R, NSTG>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); attr = true; }
  if (sm > 232448 - 1024) { printf("smem %zu too large\n", sm); exit(1); }
  pwa90K<R, NSTG><<<heads * p.IG * p.SR, R * 128 + 32, sm>>>(p);
}
}  // namespace pwa90

static void fill(std::vector<half>& h, float lo, float hi, unsigned seed) {
  unsigned x = seed; for (auto& e : h) { x = x * 1664525u + 1013904223u; e = __float2half(lo + (hi - lo) * (float)(x >> 8) / 16777216.f); }
}
template <int R, int NSTG> double check(int S, int n, int heads, int d, bool verify, int reps) {
  const int Wd = heads * d, ldw = (n + 7) / 8 * 8; const size_t el = (size_t)S * n * Wd;
  std::vector<half> hv(el), hg(el), hw((size_t)heads * n * ldw);
  fill(hv, -2.f, 2.f, 1); fill(hg, -3.f, 3.f, 2); fill(hw, 0.f, 2.f / n, 3);
  for (int h = 0; h < heads; ++h) for (int i = 0; i < n; ++i) for (int j = n; j < ldw; ++j) hw[((size_t)h * n + i) * ldw + j] = __float2half(0.f);
  half *v, *gt, *w, *o; cudaMalloc(&v, el * 2); cudaMalloc(&gt, el * 2); cudaMalloc(&o, el * 2); cudaMalloc(&w, hw.size() * 2);
  cudaMemcpy(v, hv.data(), el * 2, cudaMemcpyHostToDevice); cudaMemcpy(gt, hg.data(), el * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice); cudaMemset(o, 0, el * 2);
  pwa90::run<R, NSTG>(v, w, ldw, gt, o, S, n, heads, d, 132);
  if (cudaDeviceSynchronize()) { printf("kernel failed: %s\n", cudaGetErrorString(cudaGetLastError())); exit(1); }
  if (verify) {
    std::vector<half> ho(el); cudaMemcpy(ho.data(), o, el * 2, cudaMemcpyDeviceToHost);
    double d2 = 0, r2 = 0; size_t worst = 0; double wd = 0;
    for (int s = 0; s < S; ++s) for (int i = 0; i < n; ++i) for (int h = 0; h < heads; ++h) for (int e = 0; e < d; ++e) {
      double a = 0; for (int j = 0; j < n; ++j) a += (double)__half2float(hw[((size_t)h * n + i) * ldw + j]) * __half2float(hv[((size_t)s * n + j) * Wd + h * d + e]);
      const size_t at = ((size_t)s * n + i) * Wd + h * d + e;
      a *= 1.0 / (1.0 + exp(-(double)__half2float(hg[at])));
      const double b = __half2float(ho[at]); d2 += (a - b) * (a - b); r2 += a * a; if (fabs(a - b) > wd) { wd = fabs(a - b); worst = at; }
    }
    printf("S %d n %d: relRMS %.2e, worst |diff| %.3g at %zu\n", S, n, sqrt(d2 / r2), wd, worst);
  }
  double ms = 0;
  if (reps) {
    auto a = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) pwa90::run<R, NSTG>(v, w, ldw, gt, o, S, n, heads, d, 132);
    cudaDeviceSynchronize();
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / reps;
  }
  cudaFree(v); cudaFree(gt); cudaFree(w); cudaFree(o);
  return ms;
}
int main() {
  cuInit(0);
#ifndef ABL
  check<2, 3>(11, 100, 8, 32, true, 0);
  check<5, 3>(9, 261, 8, 32, true, 0);
#endif
  printf("Boltz-2's shape: R5 / 3 stages %.3f ms\n", check<5, 3>(7721, 261, 8, 32, false, 10));
}
