// OFold driver. Every OFold kernel stands in kshard8_tu.cu (LF_OFOLD_ZERO_PART = 8 + pairfuse80),
// kshard9_tu.cu (lin80/moe), ofold_flash80_tu.cu, or ofold_moe90_tu.cu; the driver's device pass is empty.
#ifndef LF_OFOLD_SHARD
#define LF_OFOLD_SHARD 0
#endif
#define LF_OFOLD_ZERO_PART 8
#ifndef LF_KSHARD
#define LF_KSHARD 0
#endif
#ifndef LF_ZERO_PART
#define LF_ZERO_PART 6
#endif
#if defined(__CUDA_ARCH__) && LF_OFOLD_SHARD == 0
// Nothing for the device compiler: every kernel launched here stands in kshard8_tu.cu, kshard9_tu.cu, or ofold_*_tu.cu.
#else
#if LF_OFOLD_SHARD == 0
#define LF_HOST_UNIT 2
#endif
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LF_COMMON_KERNEL_DECLS 1
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../cpp/featurise/run_flags.h"
#include "ofold_driver.h"
#include "common.cuh"
#include "confidence_output.cuh"
#include "sampler_options.h"
#include "sampler_shared.cuh"
#include "profile.cuh"
#if defined(LF_BUILD_NO_OFOLD)      // (build.sh --models= without ofold: this file keeps only the shared host functions it owns)
void ofo::configurePrecision(ProcessSettings&) {}
int ofo::ofoldMain(int, char**) { fprintf(stderr, "this cf-af3 was built without OFold (build.sh --models=)\n"); return 1; }
#else
#include "ofold.cuh"

#if LF_OFOLD_SHARD == 0
void ofo::configurePrecision(ProcessSettings& s) {
  // Save the explicit --no-fp8 request before deriving OFold's effective precision.
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  ofo::mx8lt::userNoFp8() = s.noFp8;
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  ofo::dmx8::userNoFp8() = s.noFp8;
#endif
  // Remember both explicit flags before OFold narrows the shared settings.
  // This permission is separate from the Ampere/Ada INT8 route.
  [[maybe_unused]] const bool explicitFp8 = s.fp8Asked && !s.noFp8 && !s.f32;
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  const bool wantMoe120 = explicitFp8 && s.approx == 2;
  ofo::moe120::enabled() = wantMoe120;
#else
  constexpr bool wantMoe120 = false;
#endif
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  const bool keepSpatt = s.spatt && s.approx >= 2 && !s.f32;
  s.spatt = keepSpatt;
#else
  constexpr bool keepSpatt = false;
#endif
  const bool ignoredApprox = s.approx && !keepSpatt && !wantMoe120;
#if LF_OFOLD_RUNTIME_FP8
  if (ignoredApprox) fprintf(stderr, "OFold ignores --approx and uses its own precision settings\n");
  s.fp8Asked = explicitFp8;
  s.noFp8 = !explicitFp8;
#else
  if ((s.fp8Asked && !wantMoe120) || ignoredApprox) fprintf(stderr, "OFold ignores --fp8 and --approx and uses its own precision settings\n");
  s.noFp8 = true;
  s.fp8Asked = false;
#endif
  s.hopper8 = false;
  s.approx = keepSpatt ? 2 : 0;
}
#endif
#endif      // LF_BUILD_NO_OFOLD
#endif      // !(defined(__CUDA_ARCH__) && LF_OFOLD_SHARD == 0)
