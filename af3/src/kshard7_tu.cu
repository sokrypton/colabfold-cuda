// AF3's diffusion and sampler kernels (LF_OWN_DIFF), including LF_DT_OFF, its writers, and rigidAlignK.
#define LF_KSHARD 7
#define LF_DIFF_OWNER 1
#define LF_DIFF_TC_OWNER 0
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "diffusion_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/7.inc"
#if LF_DIFF_I4_RHAD256
// Opt-in variants absent from the generated stock kernel list.
template __global__ void gatedAddAdaLnSamples80I8K<true, false, false, false, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
template __global__ void gatedAddAdaLnSamples80I8K<false, false, false, false, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
#if LF_ACTBF_SM8X
template __global__ void gatedAddAdaLnSamples80I8K<true, false, false, true, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
template __global__ void gatedAddAdaLnSamples80I8K<false, false, false, true, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
#endif
#endif
#endif
