// OFold group 0 (LF_OFOLD_ZERO_PART), pair fusion and diffusion AdaLN.
#define LF_OFOLD_SHARD 8
#define LF_ZERO_PART 6
#define LF_KSHARD -1
#include "ofold_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/8.inc"
#endif
