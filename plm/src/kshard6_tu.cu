// Zero-part kernels of the protein language models driver (LF_ZERO_PART = 6 in plm.cu).
#define LF_KSHARD 6
#include "plm.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/6.inc"
#endif
