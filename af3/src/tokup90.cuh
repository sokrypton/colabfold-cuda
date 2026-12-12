// tokup90.cuh - the denoiser's token transition on Hopper (sm_90a): the 768 -> 2 x 1,536 widening and its SwiGLU in ONE kernel,
// where they were cuBLASLt's FP8 GEMM and swigluK - a launch less a block of every step. The same operands as that path: the
// adaptive LayerNorm's rows e4m3 at x16 (gatedAddAdaLnVecK's, read by TMA), the weight e4m3 at its power of two, the gated
// activation written e4m3 at x4 for the FP8 down projection. A block is one (64-row tile, 64-pair column chunk): its 128 weight
// rows - a chunk's 64 swish columns and their 64 gate columns - whole in shared memory (96 KB) beside the tile's rows (48 KB),
// 24 m64n128k32 products, and a thread holds both members of a pair, so the SwiGLU is done in registers.
// It runs where every block gets an SM of its own (tiles x 24 <= the card's SMs: to 320 rows on a GH200): standalone at 261 rows
// the GEMM and swigluK are 5.35 + 2.17 us and this is 5.9; at 512 rows (192 blocks, two waves) it loses, 9.7 us.
// Not folded in: the LayerNorm. Recomputed by each of a tile's 24 blocks it reads 590 KB a block and takes 17 us.
#pragma once
#include "gin90.cuh"

namespace tokup90 {
constexpr int C = 768, I = 1536, NCH = I / 64, NTHR = 128;
constexpr int A_B = 6 * 8192, W_B = 6 * 16384, SMEM = A_B + W_B + 64 + 1024;
static_assert(SMEM <= 232448, "tokup90 shared memory");

struct Params {
  CUtensorMap ma;            // the rows e4m3 [rows][C]: dims {C, rows, 1}, box {128, 64, 1}, 128B swizzle
  CUtensorMap mw;            // the packed weight e4m3 [NCH x 128 (n)][C (k)]: dims {C, NCH x 128, 1}, box {128, 128, 1}, 128B swizzle
  uint8_t* out;              // [rows][I] e4m3
  int rows; float inv, e8o;
};

// W8 [2 I (n)][C (k)] -> [NCH][64 swish rows | 64 gate rows][C]
__global__ void packK(const uint8_t* __restrict__ w, uint8_t* __restrict__ out) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)2 * I * C) return;
  const int k = (int)(e % C); const int r = (int)(e / C), ch = r >> 7, n = r & 127;
  out[e] = w[(size_t)(n < 64 ? ch * 64 + n : I + ch * 64 + (n - 64)) * C + k];
}

#if LF_GIN90
template <int... Ks> __device__ __forceinline__ void slab(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  (tr90::mmaSS8<Ks * 32>(acc, alo, ahi, blo, bhi), ...);
}
__device__ __forceinline__ uint32_t e8x2(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
#endif

__global__ void __launch_bounds__(NTHR, 1) tokUp90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sA = smem; uint8_t* sW = smem + A_B;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sW + W_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / NCH, ch = blockIdx.x % NCH;
  if (tid == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (tid == 0) {
    barExpect(bar, A_B + W_B);
#pragma unroll
    for (int s = 0; s < 6; ++s) { tma3(su(sA) + s * 8192, &p.ma, bar, 128 * s, tile * 64); }
#pragma unroll
    for (int s = 0; s < 6; ++s) { tma3(su(sW) + s * 16384, &p.mw, bar, 128 * s, ch * 128); }
  }
  barWait(bar, 0);
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { acc[i] = 0.f; }
  wgFence();
  {
    const uint32_t aU = su(sA), wU = su(sW);
#define TOKUP90_SLAB(S) { const uint64_t da = desc(aU + S * 8192), db = desc(wU + S * 16384); \
      slab<0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
    TOKUP90_SLAB(0) TOKUP90_SLAB(1) TOKUP90_SLAB(2) TOKUP90_SLAB(3) TOKUP90_SLAB(4) TOKUP90_SLAB(5)
#undef TOKUP90_SLAB
  }
  wgCommit();
  wgWait0();
  fenceF(acc);
  // (a thread's registers: rows r0 and r0 + 8, columns 8 j + 2 (lane & 3) + {0, 1} - j < 8 the swish half, j + 8 its gate)
  const int r0 = tile * 64 + 16 * warp + (lane >> 2), cb = ch * 64 + 2 * (lane & 3);
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = r0 + 8 * hrow;
    if (row < p.rows) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a0 = acc[4 * j + 2 * hrow] * p.inv, a1 = acc[4 * j + 2 * hrow + 1] * p.inv;
        const float b0 = acc[4 * (j + 8) + 2 * hrow] * p.inv, b1 = acc[4 * (j + 8) + 2 * hrow + 1] * p.inv;
        *reinterpret_cast<uint16_t*>(p.out + (size_t)row * I + cb + 8 * j) =
          (uint16_t)e8x2(a0 * sigmH(a0) * b0 * p.e8o, a1 * sigmH(a1) * b1 * p.e8o);
      }
    }
  }
#endif
}

inline int sms() {
  static const int n = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return n;
}
// where it runs: a Hopper card in a build that holds the kernel, every block on an SM of its own (AF3_TOKUP90=0 for the GEMM)
inline bool use(size_t rows) {
  static const bool on = hopperKernels() && !(getenv("AF3_TOKUP90") && !atoi(getenv("AF3_TOKUP90")));
  return on && rows >= 64 && (long long)((rows + 63) / 64) * NCH <= (long long)sms();
}
// rows8: [rowsAlloc][C] e4m3 at x e8a (rowsAlloc >= rows, the bytes past `rows` zero); w8: [2 I][C] e4m3 at x wScale;
// gated: [rows][I] e4m3 at x e8o
inline void run(const uint8_t* rows8, size_t rowsAlloc, const uint8_t* w8, float wScale, uint8_t* gated, size_t rows, float e8a, float e8o) {
  static std::map<const uint8_t*, uint8_t*> packed;          // (by the e4m3 weight: forgotten with it)
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  uint8_t*& wp = packed[w8];
  if (!wp) {
    wp = tri90_wpool8((size_t)2 * I * C);
    packK<<<(unsigned)(((size_t)2 * I * C + 255) / 256), 256, 0, STREAM>>>(w8, wp);
  }
  Params p;
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, rows8, { (uint64_t)C, (uint64_t)rowsAlloc, 1 }, { (uint64_t)C, (uint64_t)rowsAlloc * C },
                    { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wp, { (uint64_t)C, (uint64_t)NCH * 128, 1 }, { (uint64_t)C, (uint64_t)NCH * 128 * C },
                    { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = gated; p.rows = (int)rows; p.inv = 1.f / (e8a * wScale); p.e8o = e8o;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(tokUp90K, (size_t)SMEM, "tokup90::tokUp90K"); attr = true; }
  tokUp90K<<<(unsigned)((rows + 63) / 64 * NCH), NTHR, SMEM, STREAM>>>(p);
}
}  // namespace tokup90
