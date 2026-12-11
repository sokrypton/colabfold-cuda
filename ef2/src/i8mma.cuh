// The INT8 tensor instruction (mma.sync m16n8k32 s8, sm_80 on) and the rounding its operands take: transi8.cuh's and
// trii8.cuh's.
#pragma once

namespace ti8 {
__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}
// four consecutive halves, scaled and rounded to four s8 in one register (element 0 in the low byte)
__device__ __forceinline__ uint32_t s8x4(const half* p, float s) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  float2 lo = __half22float2(*reinterpret_cast<half2*>(&v.x)), hi = __half22float2(*reinterpret_cast<half2*>(&v.y));
  // (no conversion instruction - they share a unit with the epilogue's tanh: |v| <= 127, so the sum's low byte is round(v).
  // The GH200 branch's trick; this kernel 1.36 -> 1.33 ms on 262,144 rows, the same bits)
  auto rb = [](float v) { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(lo.x * s) | (rb(lo.y * s) << 8) | (rb(hi.x * s) << 16) | (rb(hi.y * s) << 24);
}
__device__ __forceinline__ float absMax4(const half* p) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  float2 lo = __half22float2(*reinterpret_cast<half2*>(&v.x)), hi = __half22float2(*reinterpret_cast<half2*>(&v.y));
  return fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
}

// float(n) for |n| < 2^22 with no conversion instruction (the GH200 branch's)
__device__ __forceinline__ float fi(int n) { return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f; }
}  // namespace ti8
