// Separate host driver unit for AF3's diffusion and sampler code (no device kernels here;
// kshard7_tu.cu owns LF_OWN_DIFF, LF_DT_OFF, its writers, and rigidAlignK).
// Also included by kshard1..7_tu.cu (kshard1..6 with LF_DIFF_OWNER=0; kshard7 with LF_DIFF_OWNER=1).
#if !defined(LF_KSHARD) && defined(__CUDA_ARCH__)
// Empty device pass: every kernel launched here belongs to kshard1..7.
#elif LF_KSHARD_EXPLICIT && defined(LF_KSHARD) && LF_KSHARD >= 1 && LF_KSHARD <= 6
// Only part 1 has an explicit form from diffusion.cuh outside part 7.
// tokw8.cuh's part-1 guard is inside LF_TOKW8_TU (a separate file).
#if LF_KSHARD == 1
#include "pairmega90.cuh"
#endif
#else
#ifndef LF_KSHARD
#define LF_HOST_UNIT 4
#define LF_KSHARD -1
#define LF_DIFF_OWNER 0
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LF_DIFFUSION_TU 1
#define LF_DIFF_HOST 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#endif
#ifndef LF_DIFF_OWNER
#define LF_DIFF_OWNER 0
#endif
#ifndef LF_DIFF_HOST
#define LF_DIFF_HOST 0
#endif

#if LF_DIFF_OWNER
// cpp/af3/src/rigid.cuh guards rigidAlignK with (!defined(LF_KSHARD) || LF_KSHARD == 0);
// own rigidAlignK alongside the diffusion/sampler kernels in kshard7_tu.cu.
#pragma push_macro("LF_KSHARD")
#undef LF_KSHARD
#include "../../cpp/af3/src/rigid.cuh"
#pragma pop_macro("LF_KSHARD")
#endif

#include "diffusion.cuh"
#include "sampler.cuh"
#include "ofold_driver.h"

#if LF_DIFF_HOST
namespace ofo {
bool guidanceActive() {
#if (defined(LF_BOLTZ2_FORCE) && LF_BOLTZ2_FORCE) || (defined(LF_PHYS_GUIDE) && LF_PHYS_GUIDE)
  return lf::force::active() || lf::force::connActive();
#else
  return false;
#endif
}
std::vector<float> runSampler(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                              const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                              double gamma0, double gammaMin, double noiseScale, double stepScale,
                              const std::function<void(const std::vector<float>&)>& onLevels, const DiffusionOptions& opt) {
  return ::sample(steps, seeds, mask, denoiseFn, gamma0, gammaMin, noiseScale, stepScale, onLevels, opt);
}
}  // namespace ofo
#endif

namespace diffdrv {

#if LF_DIFF_HOST
DiffusionFold* createFold() { return new DiffusionFold(); }
void destroyFold(DiffusionFold* df) { delete df; }

bool foldTransformerCondHalf() { return ::foldTransformerCondHalf(); }

bool hasModelSlabs() {
#if LF_DIFF16_BOLTZ_UP_SM80 || LF_DIFF16_OPENDDE_SM80 || LF_DIFF_I8_RHT64
  return true;
#else
  return false;
#endif
}

void setupModel(const std::string& m, bool haveWeights, bool fast) {
  DIFF_I8_ADA_MODEL = m == "openbind0" || m == "boltz2" || m == "opendde" || (LF_DIFF_I8_MOL1_ADA && m == "mol1");
  DIFF_E8_ADA_MODEL = m == "protenix2" || m == "rosettafold3";
#if LF_DIFF_I8_ADA_APPROX_FIX == 2
  DIFF_I8_ADA_APPROX = m == "boltz2" || m == "opendde" || (LF_DIFF_I8_MOL1_ADA && m == "mol1") ||
                       (LF_DIFF_I8_ADA_APPROX_OB0 && !LF_DIFF_E8_OB0_SM89 && m == "openbind0");
#else
  DIFF_I8_ADA_APPROX = m == "boltz2" || (LF_DIFF_I8_ADA_APPROX_OB0 && !LF_DIFF_E8_OB0_SM89 && m == "openbind0");
#endif
  DIFF_E8LT_ADA_OFF = !LF_DIFF_E8_OB0_SM89 && m == "openbind0";
#if LF_DIFF_E8PLAN_OB0_SM89
  // (the model of the plan. diffE8Lt() stays off for it, as the line above has it: the plan permits the query/key/value/gate projection
  //  alone, a block of a sampler step at a time - e8pE8, diffusion.cuh)
  E8P_MODEL = m == "openbind0";
#endif
#if LF_QKV_HAD256_SM89
  QKV_HAD256_SM89_MODEL = LF_QKV_HAD256_SM89 == 1 || m == "openbind0";
  DIFF_E8LT_ADA_OFF = false;
  if (m == "openbind0") DIFF_I8_ADA_APPROX = false;
#endif
#if LF_DIFFGLU80_SLAB_SM80
  diffglu80::setSlabModel(m);
#endif
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (haveWeights && fast) diff_ada_fp8::prepareModel();
#endif
#if LF_DIFFGLU80_SLAB_SM80
  if (haveWeights && fast) diffglu80::prepareModel();
#endif
}

void rewarmAfterForget(bool fast) {
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (fast) diff_ada_fp8::prepareModel();
#endif
#if LF_DIFFGLU80_SLAB_SM80
  if (fast) diffglu80::prepareModel();
#endif
  (void)fast;
}

void preparePerInput(bool fast) {
#if LF_DIFFGLU80_SLAB_SM80
  if (fast) diffglu80::prepareModel();
#endif
  (void)fast;
}

void resetInputFold() { diffi8::resetFold(); }

void resetInputBg80() {
#if LF_DIFF_BG80
  TCACHE.diffBg80Used = false; TCACHE.diffBg80MinRows = 0;
#endif
#if LF_DIFF_BG80_V4
  TCACHE.diffBg80V4Used = false; TCACHE.diffBg80V4MinRows = 0;
#endif
}

// Per job, clear only the usage flags. Input setup owns the row thresholds.
void resetJobBg80Used() {
#if LF_DIFF_BG80
  TCACHE.diffBg80Used = false;
#endif
#if LF_DIFF_BG80_V4
  TCACHE.diffBg80V4Used = false;
#endif
}

void setBg80MinRows(size_t rows) {
#if LF_DIFF_BG80
  TCACHE.diffBg80MinRows = rows;
#endif
#if LF_DIFF_BG80_V4
  TCACHE.diffBg80V4MinRows = rows;
#endif
  (void)rows;
}

void configureForModel(const std::string& m, bool framesEmpty, bool embeddingsOnly, int requestedSamples) {
#if LF_DIFF_NORES_ADA_APPROX && LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  // R26 covered five samples. Resolve this before any splitting across seeds, batches or ranks.
  diff_ada_fp8::NORES_JOB = requestedSamples >= 5 && m == "rosettafold3" &&
                            diff_ada_fp8::approxFfwOnly(lfmath::allowApprox()) && fp8Tensor();
#else
  (void)requestedSamples;
#endif
  DIFF_LOW16_MODEL = diffLow16AutoLevel(m, ccOf(), bf16Kernels());
#if LF_DIFF_I8_RHT64 && defined(LF_AF3_MAIN_TU)
  diff_rht64::MODEL_ON = diff_rht64::modelAllowed(m);
#endif
  tokw8::MODEL_ON = m == "protenix2" || ((LF_MOL1_DIFF & 2) && m == "mol1") ||
                    (LF_TOKW8_ALL && (m == "openbind0" || m == "mol1" || m == "opendde"));
#if LF_CHAI_HN8_RHT
  CHAI_HN8_RHT_ON = (m == "chai1") && !INPUT_BRINGS_WEIGHTS && fp8TriHopper() && approxAllowed(2);
#endif
#if LF_QKV_HAD256 == 2
  QKV_HAD256_MOL1 = (LF_MOL1_DIFF & 1) && m == "mol1" && lfmath::allowApprox();
#if LF_CHAI_HN8_RHT
  QKV_HAD256_MODEL = m == "openbind0" || QKV_HAD256_MOL1 || CHAI_HN8_RHT_ON;
#else
  QKV_HAD256_MODEL = m == "openbind0" || QKV_HAD256_MOL1;
#endif
#endif
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
  diffqk::ob0Tokw8 = LF_TOKW8 && LF_QKV_ALLE8 && !LF_QKV_X16 && CUDART_VERSION >= 12040 &&
                     ((LF_TOKW8_OB0_B78 && m == "openbind0" && ccOf() == 90 && jobUses8Bit() && approxAllowed(2) && !sparseAllowed()) || ((LF_MOL1_DIFF & 6) == 6 && m == "mol1"));
  diffqk::ob0 = (LF_DIFF_QK16_WIN & 2) && m == "openbind0";
  tokw8::MODEL_ON = tokw8::MODEL_ON || diffqk::ob0Tokw8;
  diffqk::model = diffqk::ob0Tokw8 ||
                  ((LF_DIFF_QK16_WIN & 1) && m == "protenix2") ||
                  ((LF_DIFF_QK16_WIN & 2) && m == "openbind0" && lfmath::allowApprox()) ||
                  ((LF_MOL1_DIFF & 6) == 4 && m == "mol1" && lfmath::allowApprox());
  diffqk::blkLo = (m == "openbind0" || diffqk::ob0Tokw8) ? 7 : 6;
  diffqk::blkHi = (m == "openbind0" || diffqk::ob0Tokw8) ? 9 : 12;
#endif
#if LF_CHAI_HN8_RHT
  if ((tokw8::MODEL_ON && LF_TOKW8 && hopperKernels()) ||
      (fp8Denoiser() && lfmath::allowApprox()) || CHAI_HN8_RHT_ON)
#else
  if ((tokw8::MODEL_ON && LF_TOKW8 && hopperKernels()) || (fp8Denoiser() && lfmath::allowApprox()))
#endif
    (void)fl90::pvOvfDev();
  const bool i8Base = m == "protenix2" || m == "opendde" || (LF_DIFF_I8_BOLTZ2 && m == "boltz2");
  const bool i8Ob0Hyb = LF_DIFF_I8_OB0_HYB && m == "openbind0";
  const bool i8Rf3 = (LF_DIFF_I8_RF3 || LF_DIFF_I8_RF3_HYB) && m == "rosettafold3";
  const bool i8Mol1Ada = LF_DIFF_I8_MOL1_ADA && m == "mol1" && ccOf() == 89;
  const bool i8Mol1 = ((LF_DIFF_I8_MOL1 || LF_DIFF_I8_MOL1_HYB) && m == "mol1") || i8Mol1Ada;
  const bool i8DdeV2Hyb = diffi8::openddeV2HybSelected(m, ccOf(), int8Asked(), lfmath::allowApprox());
  const bool i8DdeV2 = (LF_DIFF_I8_OPENDDE_V2 && m == "opendde_v2") || i8DdeV2Hyb;
  const bool i8Extra = LF_DIFF_I8_ALL && !m.empty() && m != "chai1";
  DIFF_I8_MODEL = i8Base || i8Ob0Hyb || i8Rf3 || i8Mol1 || i8DdeV2 || i8Extra;
#if LF_DIFF16_ANY_SM80
  diff16::SOL_MODEL_ON = (LF_DIFF16_SOL_SM80_ALL != 0) || (LF_DIFF16_SOL_SM80 >= 2) ||
                         (ccOf() == 80 && (m == "openbind0" || m == "boltz2") && int8Asked());
#endif
#if LF_DIFF_I8_SM80
  if (DIFF_I8_MODEL && (int8Asked() || (LF_DIFF_I8_SM89 && DIFF_I8_ADA_MODEL && ccOf() == 89)))
    (void)fl90::pvOvfDev();
#endif
#if LF_DIFF16_W8A16_SM80 || LF_DIFF16_GA_W8_SM80 || LF_DIFF16_HYBQK_W8_SM80
  if (diff16::sm80AmpereOk() && lfmath::allowApprox())
    (void)fl90::pvOvfDev();
#endif
  DIFF_I8_HYB_QK = (LF_DIFF_I8_BOLTZ2 && m == "boltz2") || i8Ob0Hyb ||
                   (LF_DIFF_I8_RF3_HYB && m == "rosettafold3") ||
                   (LF_DIFF_I8_MOL1_HYB && m == "mol1") || i8Mol1Ada ||
                   i8DdeV2Hyb ||
                   (LF_DIFF_I8_ALL >= 2 && !i8Base && i8Extra);
#if LF_MXFP8_DIFF2_SM12
#if LF_BZ2_MX8DF2_SM12
  mx8df2::BZ2_ON = (m == "boltz2") && (!LF_BZ2_MX8_APPROX_SM12 || (ccOf() == 120 && gemm16Sms() >= 114));
#endif
  mx8df2::MODEL_ON = m == "openbind0" || m == "rosettafold3" || m == "opendde" ||
                     m == "mol1" || m == "protenix2" || m == "intellifold2" || mx8df2::BZ2_ON;
  mx8df2::FORKS = m == "rosettafold3";
#if LF_MX8DF2_APPROX_SM12 && ((LF_MXFP8_DIFF2_SM12 & 7) == 7) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  mx8df2::APPROX_READY = ((LF_MX8DF2_APPROX_ALL_SM12 && (m != "boltz2" || (LF_BZ2_MX8_APPROX_SM12 && mx8df2::BZ2_ON))) || m == "openbind0") && mx8df2::warmApprox();
#endif
#endif
#if LF_DIFF_NVFP4_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  nv4df12::MODEL_ON = (m == "openbind0" || m == "rosettafold3" || m == "boltz2" ||
                       m == "opendde" || m == "mol1" || m == "protenix2" || m == "intellifold2") &&
                      m != "chai1" && m != "helixfold3";
  nv4df12::FORKS = m == "rosettafold3";
  nv4df12::READY_CACHED = nv4df12::warm();
  if (LF_DIFF_LOW16_LEVEL < 0 && nv4df12::READY_CACHED && mg::WORLD == 1 && framesEmpty && !embeddingsOnly)
    DIFF_LOW16_MODEL = (m == "mol1") ? 0.1f : diffLow16ModelLevel(m);
#endif
  (void)framesEmpty; (void)embeddingsOnly;
}

void ensurePreparedAdaFp8(bool fast) {
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (fast) diff_ada_fp8::ensurePrepared();
#endif
  (void)fast;
}

void clearCache() { DCACHE.ready = false; }
void dropCondPair() { DCACHE.pair = nullptr; }

void resetServedJob() {
#if LF_DIFF_NORES_ADA_APPROX && LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  diff_ada_fp8::NORES_JOB = false;
#endif
  PAIR_CHUNK_SINK = nullptr;
  PAIR_MEGA_SKIP = false;
  PN16_GIVEN = nullptr;
  DIFF_EXTRA_BIAS = nullptr;
  DIFF_BIAS_E8_ROWS5 = false;
#if LF_DIFF_E8PLAN_OB0_SM89
  E8P_F16 = 0xffffffu; E8P_RAN = 0;
#endif
  DT_PHASE = 0; DT_FORK = false; DT_FORK_PLAN = false;
  DN_SCALED_GIVEN = nullptr; DEC_RAW_UPD = false; DEC_FUSE_LN = {};
  DT_PRE_ON = false; DT_PRE_GN = nullptr; DT_PRE_GR = nullptr;
  DT_DEFER_LAST = false; DT_LAST_RES = {};
  ADALN_E8 = 0.f; ADALN_E8B = 0.f;
  ADALN_DUAL8 = nullptr; ADALN_DUALSC = nullptr; ADALN_DUAL_DONE = false;
  ADALN_MX = {}; ADALN_ACT_F16 = false; ADALN_ACT_BF = nullptr; ADALN_ACT_BF_INIT = nullptr;
#if LF_ADA_MX2_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  adamx2_12::ADALN_MX2 = {};
#endif
  ADALN_I8_OUT = ADALN_I8_OUT2 = nullptr; ADALN_I8_SC = ADALN_I8_SC2 = nullptr;
  ADALN_I8_DONE = false; ADALN_I8_DUAL_OUT = false;
#if LF_DIFF_I4_RHAD256
  ADALN_I4_MODE = ADALN_I4_DONE = false;
#endif
#if LF_DIFF_CLUSTER80 && defined(LF_AF3_MAIN_TU)
  DC_STEP_CALL = -1; DC_FORCE_REFRESH = false; DC_ROOM_OK = false;
#endif
#if LF_DIFF_OPTA12
  TCACHE.optA12On = false;
  TCACHE.optA12Persist = nullptr;
#endif
#if LF_DIFF_BG80
  TCACHE.diffBg80On = false; TCACHE.diffBg80Used = false;
  TCACHE.diffBg80Persist = nullptr; TCACHE.diffBg80Step = nullptr;
  TCACHE.diffBg80Ovf = nullptr; TCACHE.diffBg80MaxRows = 0; TCACHE.diffBg80MinRows = 0;
#endif
#if LF_DIFF_BG80_V4
  TCACHE.diffBg80V4On = false; TCACHE.diffBg80V4Used = false;
  TCACHE.diffBg80V4Persist = nullptr; TCACHE.diffBg80V4Step = nullptr;
  TCACHE.diffBg80V4Ovf = nullptr; TCACHE.diffBg80V4MaxRows = 0; TCACHE.diffBg80V4MinRows = 0;
#endif
#if LF_DIFFLSE16
  TCACHE.diffLse16On = false;
  TCACHE.diffLse16BEff = nullptr; TCACHE.diffLse16Step = nullptr;
  TCACHE.diffLse16MaxRows = 0;
#endif
}

DiffLow16 planDiffLow16(int steps, const DiffusionOptions& opt) { return ::planDiffLow16(steps, opt); }
size_t prepBytes(size_t pairs, int n, bool streamBias, bool keepBias16) { return diffusionPrepBytes(pairs, n, streamBias, keepBias16); }
size_t biasBytes(int n, bool keepBias16) { return diffusionBiasBytes(n, keepBias16); }
void sharedBuffers(int n) { diffusionSharedBuffers(n); }

void prepare(DiffusionFold& df, const float* single, const float* pair, const float* targetFeat,
             const float* seqMask, int n, bool pair16, DiffLow16 low16) {
  df = prepareDiffusion(single, pair, targetFeat, seqMask, n, pair16, low16);
}

void destroyGraph(DiffusionFold& df, bool sync) {
  if (!df.graph) return;
  if (sync) { cudaDeviceSynchronize(); cudaGraphExecDestroy(df.graph); }
  else      { CK(cudaGraphExecDestroy(df.graph)); }
  df.graph = nullptr;
}

void clearTrunkPair(DiffusionFold& df) { df.trunkPair = nullptr; }
bool hasPre(const DiffusionFold& df) { return df.preSingle != nullptr; }
void clearPre(DiffusionFold& df) { df.preSingle = df.preSnProj = nullptr; }

float* denoiseOnce(const float* single, const float* pair, const float* sIn, const float* seqMask,
                   const float* posNoisy, float noise) {
  return denoise(single, pair, sIn, seqMask, posNoisy, noise);
}

std::vector<float> runAf3Sampler(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                 DiffusionFold& df, const DiffusionOptions& opt) {
  // Equal-sized slices can reuse the input pointer even when their scratch has changed.
  // Retire the previous capture before preparing the next slice and warm its first step.
  if (opt.maxParallelSamples > 0) {
    destroyGraph(df, false);
    df.graphInput = df.eagerInput = df.refusedInput = nullptr;
    // Keep calls, which determines when to precompute conditioning. The empty shape forces a warm step.
    df.graphNs = df.eagerNs = df.refusedNs = 0;
    df.graphRefused = false;
#if LF_DIFF_CLUSTER80 && defined(LF_AF3_MAIN_TU)
    df.dcCalls = 0;
    df.dcRoomChecked = df.dcRoomOk = false;
#endif
  }
  return ::sample(steps, seeds, mask, [&](const float* noisy, float tHat, const float* dLevel) {
    return (const float*)denoiseStep(df, noisy, tHat, dLevel);
  }, 0.8, 1.0, 1.003, 1.5, [&](const std::vector<float>& levels) { precomputeConditioning(df, levels); }, opt, &df);
}

#else
// Included by kshard1..7_tu.cu so full-way shard compiles instantiate any diffusion/sampler templates.
[[maybe_unused]] static void lfDiffShardInst(DiffusionFold& df, const float* p, int n, DiffLow16 low16,
                                             const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                             const DiffusionOptions& opt) {
  df = prepareDiffusion(p, p, p, p, n, true, low16);
  (void)denoise(p, p, p, p, p, 1.f);
  (void)::sample(1, seeds, mask, [&](const float* noisy, float tHat, const float* dLevel) {
    return (const float*)denoiseStep(df, noisy, tHat, dLevel);
  }, 0.8, 1.0, 1.003, 1.5, [&](const std::vector<float>& levels) { precomputeConditioning(df, levels); }, opt, &df);
  (void)foldTransformerCondHalf();
#if LF_DIFFGLU80_SLAB_SM80
  diffglu80::prepareModel();
#endif
}
#endif

#if LF_DIFF_OWNER
static __global__ void diffDriverTouchK() {}
void preload() {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, diffDriverTouchK) != cudaSuccess) (void)cudaGetLastError();
}
#endif

}  // namespace diffdrv
#endif  // !(!defined(LF_KSHARD) && defined(__CUDA_ARCH__))
