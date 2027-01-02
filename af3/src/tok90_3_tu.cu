// tok90_3_tu.cu - compiles tok90_6wg2q_pv8tK, tok90_6wgK, tok90R2SingleK, tok90_6wg2qK, tok90R400_128E8K, tok90R3FullK, tok90_spMaskOptK, tok90_spMaskK, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1          // (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#endif
#define LF_TOK90_UNIT 3
// THIS unit's overflow words. The kernels raise them by name; the driver reads and clears every unit's (tok90.cuh: tokOvfWords)
#include <cuda_runtime.h>
namespace fl90 { static __device__ unsigned LF_FL_PVOVF = 0u; }
namespace tk90 { static __device__ unsigned TOK_S192_OVF_MASK = 0u; static __device__ int TOK_S192_OVF_MAX = 0; }
#include "tok90_kernels.cuh"
namespace tk90 {
TokWords tokWords3() {
  void *o = nullptr, *a = nullptr, *b = nullptr;
  cudaError_t e = cudaGetSymbolAddress(&o, fl90::LF_FL_PVOVF);
  if (!e) e = cudaGetSymbolAddress(&a, TOK_S192_OVF_MASK);
  if (!e) e = cudaGetSymbolAddress(&b, TOK_S192_OVF_MAX);
  return { (unsigned*)o, (unsigned*)a, (int*)b, e };
}
// (the list holds on every architecture, as the launchers' own instantiations did in one unit: below sm_90a the bodies are empty)
template __global__ void tok90_6wg2q_pv8tK<116, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<116, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<116, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<116, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<132, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<132, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<132, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<132, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<148, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<148, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<148, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<148, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<16, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<164, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<164, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<164, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<164, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<216, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<216, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<216, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<216, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<232, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<232, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<232, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<232, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<248, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<248, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<248, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<248, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<264, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<264, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<264, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<264, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<32, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<48, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg2q_pv8tK<64, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wgK<false, 16, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 16, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 16, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 16, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 32, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 32, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 32, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 32, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 48, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 48, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 48, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 48, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 64, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 64, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 64, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<false, 64, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 16, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 16, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 16, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 16, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 32, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 32, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 32, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 32, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 48, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 48, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 48, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 48, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 64, false, false, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 64, true, true, 0, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 64, true, true, 1, true>(const __grid_constant__ Params p);
template __global__ void tok90_6wgK<true, 64, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, false, false, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, false, false, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, false, false, tk90::Params, 2>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, false, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, false, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::Params, 2>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::R2TailParams, 0>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::R2TailParams, 1>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, false, true, false, tk90::R2TailParams, 2>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, false, true, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, false, true, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, false, false, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, false, false, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, false, false, tk90::Params, 2>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, false, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, false, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::Params, 2>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::R2TailParams, 0>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::R2TailParams, 1>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, true, true, false, tk90::R2TailParams, 2>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R2SingleK<2, true, true, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<2, true, true, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, false, false, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, false, false, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, false, true, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, false, true, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, true, false, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, true, false, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, true, true, true, tk90::Params, 0>(const __grid_constant__ Params p);
template __global__ void tok90R2SingleK<3, true, true, true, tk90::Params, 1>(const __grid_constant__ Params p);
template __global__ void tok90_6wg2qK<16, false, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<16, true, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<16, true, true>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<32, false, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<32, true, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<32, true, true>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<48, false, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<48, true, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<48, true, true>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<64, false, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<64, true, false>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90_6wg2qK<64, true, true>(const __grid_constant__ Params6Wg2q p);
template __global__ void tok90R400_128E8K<false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R400_128E8K<false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R400_128E8K<true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R400_128E8K<true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R400_128E8Pv8tK<false, false, false>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<false, false, true>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<false, true, false>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<false, true, true>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<true, false, false>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<true, false, true>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<true, true, false>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R400_128E8Pv8tK<true, true, true>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R3FullK<false, false>(const __grid_constant__ Params p);
template __global__ void tok90R3FullK<false, true>(const __grid_constant__ Params p);
template __global__ void tok90R3FullK<true, false>(const __grid_constant__ Params p);
template __global__ void tok90R3FullK<true, true>(const __grid_constant__ Params p);
template __global__ void tok90_spMaskOptK<1>(const __grid_constant__ tk90::VtParams, int p);
template __global__ void tok90_spMaskOptK<3>(const __grid_constant__ tk90::VtParams, int p);
template __global__ void tok90_spMaskOptK<4>(const __grid_constant__ tk90::VtParams, int p);
// (not a template: tok90_spMaskK)
}
#endif  // AF3_ONE_UNIT
