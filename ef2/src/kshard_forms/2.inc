// The kernels of kshard2_tu.cu. Written by dev/gen_kshard_forms.py.
template __global__ void flash8<2, 64, 2, 3, false, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<2, 64, 2, 3, false, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<2, 64, 2, 3, true, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<2, 64, 2, 3, true, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, false, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, false, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, false, true, true>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, true, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, true, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void flash8<4, 64, 1, 3, true, true, true>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, bool, bool);
template __global__ void fusedTransitionK<128, 16, false, 1, 16, __nv_bfloat16, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 16, false, 1, 16, __nv_bfloat16, 2, 1, 16>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 16, false, 1, 16, float, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, __nv_bfloat16, 1, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, __nv_bfloat16, 2, 3, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, __nv_bfloat16, 2, 3, 16>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, float, 1, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, float, 2, 3, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 32, __nv_bfloat16, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 1, 32, float, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 2, 16, __nv_bfloat16, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 4, false, 2, 16, float, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 8, false, 1, 32, __nv_bfloat16, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<128, 8, false, 1, 32, float, 2, 1, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<64, 4, false, 1, 16, __nv_bfloat16, 2, 3, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void fusedTransitionK<64, 4, false, 1, 16, float, 2, 3, 0>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*, float const*, float const*, __half const*, float*);
template __global__ void gridOutGK<__nv_bfloat16>(__half const*, __half const*, __half const*, float const*, float const*, float const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void layerNormDualWideK<10, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<10, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<3, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<3, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<4, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<4, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<5, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<5, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<6, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<6, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<8, __half>(float const*, float*, __half*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormDualWideK<8, float>(float const*, float*, float*, float const*, float const*, float const*, float const*, float);
template __global__ void layerNormRegK<12, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<12, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<12, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, false, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, false, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, false, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<16, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<24, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<24, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<24, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<30, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<30, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<30, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<36, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<36, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<36, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<4, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<4, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<4, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<8, true, __half>(float const*, __half*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<8, true, __nv_bfloat16>(float const*, __nv_bfloat16*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void layerNormRegK<8, true, float>(float const*, float*, unsigned long, int, float const*, float const*, float, int, int);
template __global__ void qkNormRopeK<30, false, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<30, true, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<30, true, true>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<36, false, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<36, true, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<36, true, true>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<48, false, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<48, true, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<80, true, false>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void qkNormRopeK<80, true, true>(float const*, float*, float*, unsigned long, float const*, float const*, float2 const*, float, __half*, float const*, float const*);
template __global__ void swaWindowMMAK<false, false, 1>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void swaWindowMMAK<false, false, 4>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void swaWindowMMAK<true, false, 1>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void swaWindowMMAK<true, false, 4>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void swaWindowMMAK<true, true, 1>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void swaWindowMMAK<true, true, 4>(unsigned short const*, float const*, int const*, int, float*, __half*, int, int, float, int, int);
template __global__ void tk90::tok90R3OneWaveK<false, tk90::R2TailParams, true, 9, false>(const __grid_constant__ tk90::R2TailParams);
template __global__ void tk90::tok90R3OneWaveK<false, tk90::R2TailParams, true, 9, true>(const __grid_constant__ tk90::R2TailParams);
template __global__ void tk90::tok90R3OneWaveK<true, tk90::R2TailParams, true, 9, false>(const __grid_constant__ tk90::R2TailParams);
template __global__ void tk90::tok90R3OneWaveK<true, tk90::R2TailParams, true, 9, true>(const __grid_constant__ tk90::R2TailParams);
#if LF_EF2_HACC
template __global__ void tri90::triOutTrans90F16HK<tri90::FEdgeParamsH, 1024>(const __grid_constant__ tri90::FEdgeParamsH);
template __global__ void tri90::triOutTrans90F16HK<tri90::FParamsH, 1024>(const __grid_constant__ tri90::FParamsH);
#endif
template __global__ void tri90::triOutTrans90F16K<tri90::FEdgeParams, 1024, false>(const __grid_constant__ tri90::FEdgeParams);
#if LF_TRI16_BF16
template __global__ void tri90::triOutTrans90F16K<tri90::FEdgeParams, 1024, true>(const __grid_constant__ tri90::FEdgeParams);
#endif
template __global__ void tri90::triOutTrans90F16K<tri90::FParams, 1024, false>(const __grid_constant__ tri90::FParams);
#if LF_TRI16_BF16
template __global__ void tri90::triOutTrans90F16K<tri90::FParams, 1024, true>(const __grid_constant__ tri90::FParams);
#endif
template __global__ void tri90::triOutTrans90K<0, tri90::FParams, false, false, false, false>(const __grid_constant__ tri90::FParams);
template __global__ void tri90::triOutTrans90K<0, tri90::FParams, true, false, false, false>(const __grid_constant__ tri90::FParams);
template __global__ void tri90::triOutTrans90K<0, tri90::FParams, true, true, false, true>(const __grid_constant__ tri90::FParams);
template __global__ void tri90::triOutTrans90K<0, tri90::FParams, true, true, true, true>(const __grid_constant__ tri90::FParams);
template __global__ void tri90::triOutTrans90K<1, tri90::FTailParams, false, false, false, false>(const __grid_constant__ tri90::FTailParams);
template __global__ void tri90::triOutTrans90K<1, tri90::FTailParams, true, false, false, false>(const __grid_constant__ tri90::FTailParams);
template __global__ void tri90::triOutTrans90K<1, tri90::FTailParams, true, true, false, false>(const __grid_constant__ tri90::FTailParams);
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, false, false, false, false>(const __grid_constant__ tri90::FEdgeParams);
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, true, false, false, false>(const __grid_constant__ tri90::FEdgeParams);
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, true, true, false, true>(const __grid_constant__ tri90::FEdgeParams);
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, true, true, true, true>(const __grid_constant__ tri90::FEdgeParams);
#if LF_EF2_OT_MCAST
template __global__ void tri90::triOutTrans90K<3, tri90::FParams, true, true, true, true>(const __grid_constant__ tri90::FParams);
#endif
#if LF_EF2_OT_EDGE_MCAST
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, true, true, false, true, true>(const __grid_constant__ tri90::FEdgeParams);
template __global__ void tri90::triOutTrans90K<2, tri90::FEdgeParams, true, true, true, true, true>(const __grid_constant__ tri90::FEdgeParams);
#endif
