#ifndef LF_KSHARD
#define LF_KSHARD 0           // (af3/src/kshard.h: the heavy kernels compile in kshardN_tu.cu)
#endif
#if defined(__CUDA_ARCH__) && LF_KSHARD <= 0
// Nothing for the device compiler: every kernel launched here stands in a part or in a *_tu.cu (LF_ZERO_PART, below).
#else
// ESMFold2 (esmfold2-fast-600m) in CUDA: ESM-C, the shim, the inputs embedder, the 24-block pair
// trunk (AF3's pair track, minus its grid attention and single track), the distogram and the
// diffusion sampler - each stage held to biohub's own forward on the same input (oracle.py).
//
//   ef2 <input dir> --weights=<dir> --esmc-weights=<dir> [--out=fold.pdb]   (af3-any-model's esmfold2/<name> and
//                                                                              lm/esmc*.bin.zst, read as published)
//   ef2 <input dir> --weights=<dir> [--oracle=<dir>] ...   (a float32 export in model.idx/model.bin, for the oracles)
#define LF_ZERO_PART 6         // (kshard.h: the kernels of part 0 compile in kshard6_tu.cu)
#define LF_MORE_PARTS          // (kshard.h: the largest families in kshard7_tu.cu and kshard8_tu.cu)
#include "../../af3/src/kshard.h"
#define LF_EF2_MAIN_TU 1     // (this unit links ef2's own *_tu.cu; the other ports that include ef2/src do not)
// In the driver and every kshard that includes it. --define=LF_EF2_ONLY=0 keeps all AF3 forms.
#ifndef LF_EF2_ONLY
#define LF_EF2_ONLY 1
#endif
#if LF_EF2_ONLY != 0 && LF_EF2_ONLY != 1
#error "LF_EF2_ONLY must be 0 or 1"
#endif
// ESMFold2 has pair C=256 (no wide Hopper pair C>=320); diffusion uses D=48 so TOK48 stays on.
#ifndef LF_NO_WIDE90
#define LF_NO_WIDE90 1
#endif
#include <future>
#include <memory>
#include <thread>
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_flags.h"
#ifndef LF_MATHMODE_PEDANTIC
#define LF_MATHMODE_PEDANTIC 0      // control for the whole cuBLAS handle, with FAST unchanged
#endif
#ifndef LF_EF2_STATS8
#define LF_EF2_STATS8 1      // (fused256.cuh: the A100's 256-channel triangle output, its statistics read bank by bank)
#endif
#ifndef LF_EF2_OUT32
#define LF_EF2_OUT32 1       // (fused256.cuh: the A100's and A10G's 256-channel triangle output exchanged in registers and stored 16 bytes a lane)
#endif
#ifndef LF_EF2_BF16_EDGE132
#define LF_EF2_BF16_EDGE132 1
#endif
#include "inference.cuh"
#include "run_policy.h"
#include "../../plm/export.cuh"
#include "shim.cuh"         // (ESM-C's tower is plm/esmc.cuh)
#if LF_KSHARD == 0
#include "walks.inc"        // (af3-any-model's ESMFold2 blobs, as published: ef2/make_walk.py)
#include "small_walk.cuh"
#else                       // (a kernel part has no main and never reads weights: names to compile against, as in rescore.cuh)
#include <map>
#include <string>
#include <vector>
static bool is_known_esmfold2_base(const std::string&) { return false; }
static std::vector<std::string> walk_esmfold2_for_base(const std::string&, const std::map<std::string, std::vector<long long>>&) { return {}; }
#endif
#include "trunk.cuh"
#if !defined(LF_EF2_TRUNK_HOST) || !LF_EF2_TRUNK_HOST
#ifndef LF_EF2_ATOM_FUSED
#define LF_EF2_ATOM_FUSED 1  // (Hopper: an atom block in three kernels where it was nine; --define=LF_EF2_ATOM_FUSED=0 for the nine)
#endif
#if LF_EF2_ATOM_FUSED
#include "atomffn90.cuh"
#endif
#include "ef2dn8host.cuh"
#include "atoms.cuh"
#include "msa.cuh"
#include "sampler.cuh"
#include "confidence.cuh"
#if !defined(LF_EF2_HEADS_HOST) || !LF_EF2_HEADS_HOST
#include "rescore.cuh"
#include "../../af3/src/profile.cuh"
#include "mgtrunk.cuh"      // (--gpus=N: the trunk across several GPUs)

__global__ void gatherStateK(const float* x, const int* tokenToRow, float* out, int T, int states, int k, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int token = (int)(t / C), c = (int)(t % C), r = tokenToRow[token];
  out[((size_t)token * states + k) * C + c] = r < 0 ? 0.f : x[(size_t)r * C + c];
}
#else
;
#endif

// One draw per ESM-C row, identical on every rank. Keep BOS, PAD and EOS (0, 1, 2) and the input ids intact.
__global__ void maskLmK(const int* ids, int* masked, int rows, float p, uint64_t seed)
#if LF_OWN(0)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) masked[i] = ids[i] > 2 && uniform01(seed, 0x4c4d, i) < p ? 32 : ids[i];
}
#else
;
#endif

// a synthetic input of T tokens and A atoms (what export_input.mjs writes, its values arbitrary but
// valid: one chain of alanines, A / T atoms a token), in /dev/shm, for --warm
static std::string writeWarmInput(int T, int A) {
  std::string dir = "/dev/shm/ef2-warm-" + std::to_string(getpid());
  mkdir(dir.c_str(), 0755);
  FILE* bin = openOut(dir + "/model.bin", "wb");
  std::string idx; size_t offset = 0;
  auto put = [&](char kind, const std::string& name, const std::vector<float>& f, const std::vector<int>& i) {
    size_t n = kind == 'i' ? i.size() : f.size();
    if (kind == 'i') fwrite(i.data(), 4, n, bin); else fwrite(f.data(), 4, n, bin);
    idx += std::string(1, kind) + " " + name + " " + std::to_string(offset) + " " + std::to_string(n) + "\n";
    offset += n;
  };
  auto ints = [&](const std::string& name, std::vector<int> v) { put('i', name, {}, v); };
  auto flts = [&](const std::string& name, std::vector<float> v) { put('t', name, v, {}); };
  std::vector<int> seq(T), zeros(T, 0), restype(T, 2), ids(T, 5);
  for (int t = 0; t < T; ++t) seq[t] = t;
  int K = 33;
  ints("residue_index", seq); ints("token_index", seq); ints("asym_id", zeros); ints("entity_id", zeros); ints("sym_id", zeros);
  ints("mol_type", zeros); ints("res_type", restype); ints("input_ids", ids);
  std::vector<int> a2t(A), dg(T), uid(A), el(A, 6), names(A * 4, 0);
  for (int a = 0; a < A; ++a) { a2t[a] = std::min(T - 1, (int)((long)a * T / A)); uid[a] = a2t[a]; names[a * 4] = 35; }
  for (int a = A - 1; a >= 0; --a) dg[a2t[a]] = a;
  ints("distogram_atom_idx", dg);
  std::vector<float> aat((size_t)T * K, 0.f), pos((size_t)A * 3), ones(A, 1.f), zA(A, 0.f), zT(T, 0.f);
  for (int t = 0; t < T; ++t) aat[(size_t)t * K + 2] = 1.f;
  for (int a = 0; a < A; ++a) { pos[a * 3] = 1.5f * (a % 7); pos[a * 3 + 1] = 1.1f * (a % 5); pos[a * 3 + 2] = 0.9f * (a % 3); }
  flts("aatype", aat); flts("profile", aat); flts("deletion_mean", zT);
  ints("msa/rows", restype); flts("msa/deletion", zT);     // a one-row alignment: the query
  flts("token_bonds", std::vector<float>((size_t)T * T, 0.f));
  flts("ref_pos", pos); flts("ref_charge", zA); flts("atom_mask", ones);
  ints("ref_element", el); ints("ref_atom_name_chars", names); ints("ref_space_uid", uid); ints("atom_to_token", a2t);
  std::vector<int> lm(T + 2, 5), lmSeq(T + 2, 0), t2r(T);
  lm[0] = 0; lm[T + 1] = 2;
  for (int t = 0; t < T; ++t) t2r[t] = t + 1;
  ints("lm/ids", lm); ints("lm/sequence_id", lmSeq); ints("lm/token_to_row", t2r);
  idx += "m meta/tokens " + std::to_string(T) + "\nm meta/atoms " + std::to_string(A) + "\nm meta/lm_rows " +
         std::to_string(T + 2) + "\nm meta/classes " + std::to_string(K) + "\nm meta/msa_depth 1\n";
  fclose(bin);
  FILE* f = openOut(dir + "/model.idx", "w"); fputs(idx.c_str(), f); fclose(f);
  return dir;
}

// one input, loaded: the whole fold. warm: the same launches on a synthetic input, nothing printed or
// written - every weight conversion, cuBLAS plan and kernel module loaded while the real input is exported
struct Opts { std::string dir, oracle, out; uint64_t seed; SamplerSettings sampler; bool profile; bool stepsGiven = false;
              int passes = 0; InferenceOptions options; bool savePlm = false; bool seedGiven = false;     // (--passes=N: the trunk's passes; 0 defaults to RUN_DEFAULT_PASSES=21 on released Parcae models, or meta/loops + 1 on experimental models and --oracle)
              int samples = 1; bool saveEmbeddings = false; bool embeddingsOnly = false; std::string loadPairPath, scoreList; };   // (--samples=N: diffusion samples from the one trunk, foldInput)
// --frames=DIR: the trunk's contact map (contacts-00-of-01.u8, a byte a pair) and every sampler step's
// prediction (frame-SSSS-NNNN.pdb), written through common.cuh's AsyncTap so the fold does not wait for them
static std::string FRAMES_DIR;
// the softmax mass of each pair's first contact_bins bins (the bias is already in the logits: distogram())
// pair positions [p0, p0 + cnt) of z + z^T (symmetriseK's arithmetic, a block at a time)
__global__ void symmetriseRowsK(const float* z, float* out, size_t p0, size_t cnt, int T, int C, bool z16 = false)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = p0 + t / C, i = ij / T, j = ij % T;
  if (z16) { const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(z);   // (a bf16 trunk pair: EF2_Z16)
             out[t] = __bfloat162float(h[ij * C + c]) + __bfloat162float(h[(j * T + i) * C + c]); return; }
  out[t] = z[ij * C + c] + z[(j * T + i) * C + c];
}
#else
;
#endif
__global__ void contactsK(const float* logits, const int* contactBins, float* out, size_t pairs, int bins)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  const float* l = logits + ij * bins;
  float mx = -INFINITY; for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
  float total = 0, near = 0;
  for (int b = 0; b < bins; ++b) { float w = expf(l[b] - mx); total += w; if (b < contactBins[ij]) near += w; }
  out[ij] = near / fmaxf(total, 1e-30f);
}
#else
;
#endif
// Biohub's ESMFold2Processor.fold (esm 3.5.1) runs num_loops=20 (21 trunk passes), 200 sampler steps (sampler.cuh),
// MSA depth 1024 with 10% column mask (msa.cuh, each pass its own row draw), and lm_dropout 0.3 (trunk.cuh,
// EF2_FOLD_LM_DROPOUT) on released Parcae models. Synthyra's experimental small models (!parcae, 600M/300M) default
// to their checkpoint meta/loops + 1 (4 passes) and meta/lmDropout (0). --defaults remains accepted as an alias,
// and --oracle checks keep the bundle's meta/loops + 1 seam count unless --passes=N overrides it.
using ef2_policy::RUN_DEFAULT_PASSES;
using ef2_policy::resolveTrunkPasses;
static int foldInput(const Opts& o, bool warm, size_t residentLimit = 0) {
  const std::string& oracle = o.oracle; const std::string& out = o.out;   // --seed, else the job's modelSeeds[0] (the featuriser's job.seed, af3's rule), else 0
  uint64_t seed = o.seedGiven || !M.has("job.seed") ? o.seed : M.unsignedMeta("job.seed");
  // a bundle that states its sampler (the released models: tools/export_esmfold2_trunk.py) is sampled with its
  // levels and churn - but not its meta/samplerSteps, the checkpoint's inference_num_steps (14), which is only
  // model.forward's default: biohub's fold() runs 200 (sampler.cuh), and so does this port unless --steps says
  SamplerSettings sampler = o.sampler;
  if (M.has("meta/samplerSteps")) {
    sampler.gamma0 = M.meta("meta/samplerGamma0"); sampler.gammaMin = M.meta("meta/samplerGammaMin");
    sampler.noiseScale = M.meta("meta/samplerNoiseScale"); sampler.stepScale = M.meta("meta/samplerStepScale");
    sampler.p = M.meta("meta/samplerRho"); sampler.sMin = M.meta("meta/samplerSigmaMin");
    sampler.sMax = M.meta("meta/samplerSigmaMax"); sampler.maxSigma = M.meta("meta/samplerMaxSigma");
  }
  InferenceOptions opts = o.options;
  if (!warm && opts.overrides()) {
    if (!oracle.empty()) {
      fprintf(stderr, "--oracle fixes the language model and MSA draws: no inference overrides\n");
      return 1;
    }
    if ((opts.msaDepth || opts.msaMask >= 0) && !hasMsaEncoder()) {
      fprintf(stderr, "--msa-max-depth and --msa-column-mask-rate require a model with an MSA encoder\n");
      return 1;
    }
  }
  // an alignment handed to a model that reads none - the experimental tier (ef2-fast-600m/300m): no MSA encoder and its
  // profile and deletion features off (meta/msaFeatures 0) - is refused, not dropped. The featuriser refuses it when
  // --weights names the checkpoint; this is the export made without (Synthyra's own fold() rejects ProteinInput.msa)
  if (!warm && !hasMsaEncoder() && M.has("meta/msaFeatures") && M.meta("meta/msaFeatures") == 0 &&
      M.has("meta/msa_depth") && (int)M.meta("meta/msa_depth") > 1) {
    fprintf(stderr, "this model folds from the sequence alone (it reads no alignment), and the input carries %d alignment rows\n",
            (int)M.meta("meta/msa_depth"));
    return 1;
  }
  opts.lmDropout = opts.resolvedLmDropout(
      parcaeRecycle(), M.has("meta/lmDropout") ? M.meta("meta/lmDropout") : 0.0, EF2_FOLD_LM_DROPOUT);
  // --samples=N: N diffusion samples from the one trunk. Sample k is the sampler from seed + (k << 32), so sample 0 is
  // the one-sample fold (to rounding: the samples are one batch, sampleBatch); each is scored by the whole confidence head (below), the best written as --out
  const bool external = !o.scoreList.empty();
  std::vector<rescore::Pose> poses;
  std::unique_ptr<rescore::Output> scores;
  if (external) {
    if (lf::unscored(opts.confidenceMode) || !M.has("f/confidence/pae"))
      throw std::runtime_error("--score-structures requires confidence");
    const int tokens = (int)M.meta("meta/tokens"), atoms = (int)M.meta("meta/atoms");
    scores = std::make_unique<rescore::Output>(out);
    poses = rescore::read(o.scoreList, o.dir, OutputFeatures(tokens, atoms), atoms);
  }
  const int NSAMP = external ? (int)poses.size() : warm ? 1 : o.samples;
  auto sampleOut = [&](int k) {
    const auto stem = confidenceStem(out);
    return stem + "_sample" + std::to_string(k) + out.substr(stem.size());
  };
  bool writeFailed = false;
  const bool noConfidence = lf::unscored(opts.confidenceMode);
  auto native = [&](const std::string& path) { return nativePath(opts.confidenceMode, o.dir, path); };
  if (!external && opts.confidenceMode != lf::ConfidenceMode::Full && !warm) {
    if (o.embeddingsOnly || !oracle.empty() || (noConfidence && (opts.scores || mg::WORLD > 1))) {
      fprintf(stderr, "--confidence excludes --embeddings-only and --oracle. --confidence=none requires one GPU and excludes --confidence-arrays\n");
      return 1;
    }
    auto fresh = [&](const std::string& stem) {
      if (!freshConfidence(stem, !noConfidence, false)) return false;
      if (opts.scores) return true;
      for (auto suffix : {"_ptm.npy", "_iptm.npy", "_plddt.npy", "_pae.npy", "_pair_chains_iptm.npy"})
        if (!scoreFileAbsent(stem + suffix)) return false;
      return true;
    };
    if (out != "/dev/null") {
      if (!fresh(confidenceStem(out))) return 1;
      if (NSAMP > 1) for (int k = 0; k < NSAMP; ++k) if (!fresh(confidenceStem(sampleOut(k)))) return 1;
    }
  }
  if (NSAMP > 1 && (!oracle.empty() || !FRAMES_DIR.empty() || o.embeddingsOnly)) {
    fprintf(stderr, "--samples=N: one sample with %s\n", !oracle.empty() ? "--oracle" : !FRAMES_DIR.empty() ? "--frames" : "--embeddings-only");
    return 1;
  }
  if (hasMsaEncoder() && !opts.msaDepth) opts.msaDepth = (int)M.meta("meta/msaMaxDepth");
  bool profile = o.profile && !warm;
  auto say = [&](const char* fmt, auto... v) { if (!warm && mg::RANK == 0) printf(fmt, v...); };
  // --mem: device memory in use at each phase boundary (common.cuh's report, with the largest holders)
  auto mem = [&](const char* at) { if (!warm) memReport(at); };
  CB(cublasSetMathMode(H, FAST && !LF_MATHMODE_PEDANTIC ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
  int T = (int)M.meta("meta/tokens");
  if (T < 1) { fprintf(stderr, "invalid token count %d\n", T); return 1; }
  prodCalState().reset();
  buildBonds(T);
  const bool loadPair = !o.loadPairPath.empty() && !warm;
  int A = (int)M.meta("meta/atoms"), Si = (int)M.meta("meta/singleInputs"), C = (int)M.meta("meta/pairChannels");
  bool check = !oracle.empty() && !warm;
#if LF_EF2_TRANS12
  ef2tr12::resetJobOvf();
  // on for ESMFold2-Fast alone: 81 complexes, four seeds, passed there and missed the limit on the full model (FASTER.md)
  ef2tr12::OVF_HOLD = check || hasMsaEncoder() || !parcaeRecycle();
#endif
#if LF_EF2_TRANS89_PC
  ef2tr89pc::resetJobOvf();
  ef2tr89pc::OVF_HOLD = check;
#endif
#if LF_EF2_TRIOUT89
  ef2triout89::resetJobOvf();
  ef2triout89::OVF_HOLD = check;
#endif
#if LF_EF2_TRANS12 || LF_EF2_TRANS89_PC || LF_EF2_TRIOUT89
  // Drain every path before deciding. A retry can reach a lower-priority
  // projection for the first time, with no further overflow check to catch it.
  auto retryProjections = [](bool acrossRanks) {
    bool any = false;
#if LF_EF2_TRANS12
    any |= ef2tr12::overflowed();
#endif
#if LF_EF2_TRANS89_PC
    any |= ef2tr89pc::overflowed();
#endif
#if LF_EF2_TRIOUT89
    any |= ef2triout89::overflowed();
#endif
    if (acrossRanks && mg::WORLD > 1) any = mg::minOverRanks(any ? 0 : 1) == 0;
    if (!any) return false;
#if LF_EF2_TRANS12
    ef2tr12::OVF_OFF = true;
#endif
#if LF_EF2_TRANS89_PC
    ef2tr89pc::OVF_OFF = true;
#endif
#if LF_EF2_TRIOUT89
    ef2triout89::OVF_OFF = true;
#endif
    return true;
  };
#endif
  bool split = false;
  float *hidden = nullptr, *lmZ = nullptr, *sInputs = nullptr, *zi = nullptr, *z = nullptr;
  bool zOwned = false;
  float *ziRows = nullptr, *ziCols = nullptr, *sTok = nullptr, *xd = nullptr;
  struct FreeAll {
    float **a, **b, **c, **d, **e, **f, **g, **h, **i;
    bool* eOwned;
    ~FreeAll() {
      FRAME_HOOK = nullptr;
      bool any = false;
      for (float** p : {a, b, c, d, f, g, h, i}) any |= (*p != nullptr);
      any |= (*eOwned && *e != nullptr);
      if (any) cudaStreamSynchronize(STREAM);
      for (float** p : {a, b, c, d, f, g, h, i}) {
        if (*p) { cudaFree(*p); *p = nullptr; }
      }
      if (*eOwned && *e) { cudaFree(*e); *e = nullptr; *eOwned = false; }
    }
  } freeAll{&hidden, &lmZ, &sInputs, &zi, &z, &ziRows, &ziCols, &sTok, &xd, &zOwned};
  EF2_ZS = nullptr; EF2_QLO = EF2_QROWS = 0; EF2_SPLIT = false;
  EF2_MG_SINPUTS = nullptr; EF2_MG_SI = 0; EF2_PASS_MSA = nullptr; EF2_ZI16 = nullptr;
  bool splitCleaned = false;
  auto cleanupSplit = [&] {
    if (splitCleaned) return;
    splitCleaned = true;
    cudaStreamSynchronize(STREAM);
    if (split) {
      mg::release({ "" }, mg::FREE);
      if (!zOwned) z = nullptr;
      SHORT_PAIR_SHARE = 1; EF2_QLO = EF2_QROWS = 0; EF2_ZS = nullptr; EF2_SPLIT = false;
      EF2_MG_SINPUTS = nullptr; EF2_MG_SI = 0;
    }
  };
  struct SplitGuard {
    decltype(cleanupSplit)& fn;
    ~SplitGuard() { fn(); }
  } splitGuard{cleanupSplit};
  bool tight = (size_t)T * T * C * 4 > ((size_t)128 << 20);
  std::chrono::steady_clock::time_point t0;
  INT8_HELD = M.has("meta/msaBlocks") && M.meta("meta/msaBlocks") > 0;      // (int8Fast's rule, for the shared kernels that ask int8Asked themselves)
  if (loadPair) {
    EF2_Z16 = false; EF2_SPLIT = false; EF2_ZS = nullptr; EF2_PASS_MSA = nullptr; EF2_ZI16 = nullptr;
    EF2_QLO = EF2_QROWS = 0;
    if (mg::WORLD == 1 && !check && !SHORT_PAIR_ROOM && FAST && C == 256 && residentLimit) {
      SHORT_PAIR_OWN = std::max<size_t>(1, std::min(residentLimit, shortPairRoomHere()));
    }
    {
      size_t f, tt; deviceMemInfo(&f, &tt);
      const double need = (double)T * T * C * 4.0 + (double)T * Si * 4.0 + (double)spareKept(tt, 20);
      if (need > (double)f && !SCRATCH.empty()) { releaseScratch(); deviceMemInfo(&f, &tt); }
      if (need > (double)f) {
        fprintf(stderr, "%d tokens do not fit this card for --load-pair-embedding: needs ~%.1f GB and %.1f GB is free\n",
                T, need / 1e9, f / 1e9);
        return 1;
      }
    }
    say("ESMFold2: %d tokens, %d atoms (trunk bypassed)\n", T, A);
    sInputs = dalloc((size_t)T * Si);
    t0 = std::chrono::steady_clock::now();
    inputsEmbedder(T, A, sInputs, Si, false);
    CK(cudaStreamSynchronize(STREAM));
    say("inputs embedder %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (tight) releaseScratch();
    z = dalloc((size_t)T * T * C); zOwned = true;
    if (!readNpyToDevice(o.loadPairPath, z, {(size_t)T, (size_t)T, (size_t)C})) return 1;   // (freeAll gives both back)
    say("trunk bypassed (loaded %s)\n", o.loadPairPath.c_str());
  } else {
  // (af3-any-model's ESM-C blob carries no header: its shapes say the tower - 80 blocks of 2560, heads of 64)
  // (through towerKey: a float32 export names the same tower c/blocks/<k>/...)
  int blobLayers = 0;
  while (M.has(towerKey("blocks/" + std::to_string(blobLayers) + "/qkv/weights"))) ++blobLayers;
  // the residual scale is the architecture's, sqrt(layers / 36) (esm's EsmcTransformerStack; biohub's 300M runs
  // 0.912871): derived, not read - tools/export_esmc_model.py wrote 1.0 for every tower and the published 300M bundle
  // carries it (its language-model pair 8.1e-3 from biohub's with 1.0, 2.2e-3 derived, on Metal: metal/README.md)
  const int layers = blobLayers;
  const int width = (int)dimOf(towerKey("embed/weights"), 1);
  Esmc e{(int)M.meta("meta/lm_rows"), width, width / 64, (int)dimOf(towerKey("blocks/0/fc2/weights"), 0),
         layers, (int)M.meta("meta/pairChannels"), (float)sqrt(layers / 36.0)};
  say("ESMFold2: %d tokens, %d atoms, %d tower rows\n", T, (int)M.meta("meta/atoms"), e.rows);
  int states = e.layers + 1;
  hidden = check ? dalloc((size_t)T * states * e.model) : nullptr;
  // on a card short of room z_init is streamed (ZINIT_STREAM): the language model's pair is never made whole
  const bool parcae = parcaeRecycle();           // (the released models keep the language model's pair: their loop reads it)
  if (mg::WORLD > 1 && warm) return 0;          // (no warm-up fold: the ranks meet at every collective of the real one)
  // The idle tower's bytes are room the fold may have. Held as codes (6.35 GB of ESM-C 6B) it is read by nothing once the
  // language model has run, so where the fast bf16 trunk's footprint (6x the f32 pair: ef2Pair16) misses the room by less
  // than that, the fold counts them and the tower leaves the card after the language model (read back at the next fold's
  // start, as a tower parked for want of room is). The 6x footprint was measured on Hopper.
  size_t copyAllowance = size_t(-1);
  bool towerLent = false;
  size_t towerBytes = 0;
  for (auto& sg : M.segs) towerBytes += sg.residentBytes;
  if (mg::WORLD == 1 && !warm && !check && !SHORT_PAIR_ROOM && FAST && e.pair == 256) {
    const bool hopper = hopperKernels();
    const size_t live = shortPairRoomHere();
    const size_t missing = M.residentParked() ? towerBytes : 0;
    const size_t own = live > missing ? live - missing : 0;
    // A parked tower is already included in live. Only lend memory that can
    // actually be released before the trunk, even if another process grew.
    const size_t reclaimable = live + (towerBytes - missing) + TOWER_W8_BYTES;
    const size_t cold = residentLimit ? residentLimit : own;
    const double want = (hopper ? 6.0 : SHORT_PAIR_TIMES) * T * T * e.pair * 4;
    const bool lend = hopper && want > cold && want <= cold + towerBytes;
    if (residentLimit || lend) {
      const size_t limit = cold + (lend ? towerBytes : 0);
      SHORT_PAIR_OWN = std::max<size_t>(1, std::min(limit, reclaimable));
      if (want <= SHORT_PAIR_OWN) {
        towerLent = want > own;
        // The LM may recreate projections released by the preceding fold.
        if (!towerLent) copyAllowance = own - (size_t)want + TOWER_W8_BYTES;
      }
      if (proc().mem) fprintf(stderr, "  memory room for the ordinary paths %.2f GB (resident limit)\n", SHORT_PAIR_OWN / 1e9);
    }
  }
  // ONE card short of room for a released model's pairs whole (z, z_init and the injection f32: 93 GB at 5,500 tokens)
  // folds as a single rank of the several-GPU form - the pair bf16, z_init streamed, the injection a share beside z or
  // z parked on the host - where it ran the trunk's blocked forms on three f32 pairs and stopped at ~5,000 on 96 GB
#ifdef LF_EF2_SPLIT_ALWAYS      // (a test build: every fold of a released model through the one-rank form, to hold it to the ordinary fold)
  const bool splitOne = mg::WORLD == 1 && parcae && !check && !warm;
#else
  // (where the fast bf16 trunk does not fit - ef2Pair16, Hopper's 6x rule - and the fold is short of room. On a GH200's
  //  96 GB H100, ESMFold2.1-Fast: 5,000 tokens 139 -> 64 s, and 9,000 fold where 5,500 ran out; the 1TIM dimer through it
  //  in a test build 1.361 / 1.445 A against 1.361 / 1.446)
  const bool splitOne = mg::WORLD == 1 && FAST && parcae && !check && !warm && shortPair((size_t)T * T, e.pair) && !ef2Pair16(T, e.pair);
#endif
  split = mg::WORLD > 1 || splitOne;
  EF2_SPLIT = split;
  if (splitOne) say("one card short of room for the whole pairs: the row-split form on its one rank\n");
  if (mg::WORLD > 1) {
    // several GPUs: the trunk sharded by rows (mgtrunk.cuh) - with the streamed z_init, and one room for every rank's
    // short-of-room choices (af3's, common.cuh); the sampler's steps uncaptured (a fence cannot be in a graph: sampler.cuh)
    if (check || (hasMsaEncoder() && !parcae)) {
      fprintf(stderr, "several GPUs fold ESMFold2's released and single-sequence models (not an oracle check) yet\n");
      cleanupSplit();
      if (hidden) { CK(cudaFree(hidden)); hidden = nullptr; }
      return 1;
    }
    if (mg::WORLD > (T + 15) / 16) {      // (a rank with no rows would take the one-GPU denoiser: EF2_QROWS 0)
      fprintf(stderr, "%d tokens fold on at most %d GPUs (a GPU takes rows 16 at a time)\n", T, (T + 15) / 16);
      cleanupSplit();
      if (hidden) { CK(cudaFree(hidden)); hidden = nullptr; }
      return 1;
    }
    SHORT_PAIR_ROOM = std::max<size_t>(1, mg::minOverRanks(shortPairRoomHere()));
    SHORT_PAIR_SHARE = mg::WORLD;
  }
  // 🔴 on one GPU, whether the fold fits, asked before the trunk allocates anything: its floor is the bf16 pair beside
  // its triangle's whole bf16 b, 4 bytes a channel a residue pair (2026-11-14: 6,000 residues folded on a 40 GB A100
  // at 39.2 GB, 7,000 did not). Without the question a fold past it ran out partway - 6,144 residues "slot.1
  // (atom.mod trib.bbf) wants 19.33 GB" with 19.48 free (2026-12-01) - where cf-af3 refuses at once with the longest
  // the card takes
  if (!split && !check && !warm) {
    size_t f, tt; deviceMemInfo(&f, &tt);
    for (auto& [name, slot] : SCRATCH) f += slot.second;
    if (!M.residentParked()) f += towerBytes;    // (the tower leaves the card where the fold is short of room)
    const double perPair = 4.0 * e.pair;
    const size_t keep = spareKept(tt, 20);
    const double need = perPair * T * T + keep;
    if (need > (double)f) {
      const int most = f > keep ? (int)std::sqrt((double)(f - keep) / perPair) : 0;
      fprintf(stderr, "%d tokens do not fit this card: the fold needs ~%.1f GB of it and %.1f GB is free - it folds up to "
              "~%d tokens\n", T, need / 1e9, f / 1e9, most);
      return 1;
    }
  }
  // (several GPUs: streamed for every model - the released models' recycle makes the language model's pair a block of
  // rows at a time there too)
  // (the fold's room measured here, before its own pair buffers: a served job of a released model first asked after allocating z and
  //  z_init - 37.6 GB at 3,500 tokens - and so judged its paths by 50 GB of room where the same fold run alone had 88)
  const bool shortHere = shortPair((size_t)T * T, e.pair);
  const bool streamZ = !check && (split || (!parcae && shortHere));
  // the experimental models' one language-model dropout of the fold (trunk.cuh, zInitLmDropout); set every fold, a
  // served process's folds of either tier included
  ZINIT_LM_DROPOUT = parcae || check ? 0.f : (float)opts.lmDropout; ZINIT_LM_SEED = seed;
  lmZ = streamZ ? nullptr : dalloc((size_t)T * T * e.pair);
  t0 = std::chrono::steady_clock::now();
  const bool towerCodes = towerResident("blocks/0/fc2/weights");   // (the tower held as int8 codes, as the blob stores it)
  if (towerCodes && M.residentParked()) {      // (the last fold parked the tower: back from its shards)
    M.unparkResident();
    say("tower back on the device in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    t0 = std::chrono::steady_clock::now();
  }
  if (o.savePlm && !warm && !e.rows) {
    fprintf(stderr, "no protein chain to export\n");
    cleanupSplit();
    for (float** p : {&lmZ, &hidden}) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
    return 1;
  }
  const int* ids = Idev("lm/ids");
  if (!warm && opts.lmMask > 0 && !e.rows) {
    fprintf(stderr, "--lm-mask-rate masks the language model's rows, and this input has none (no protein chain)\n");
    cleanupSplit();
    for (float** p : {&lmZ, &hidden}) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
    return 1;
  }
  if (!warm && opts.lmMask > 0 && e.rows) {
    int* masked = scratch<int>("shim.masked", e.rows);
    maskLmK<<<blocks(e.rows), 256, 0, STREAM>>>(ids, masked, e.rows, opts.lmMask, seed);
    ids = masked;
  }
  languageModel(e, ids, Idev("lm/sequence_id"), Idev("lm/token_to_row"), T, lmZ,
                [&](int k, const float* x) {
                  if (o.savePlm && !warm && k == e.layers) {
                    std::vector<int> lengths;
                    const int* chain = M.i("lm/sequence_id");
                    for (int start = 0, end; start < e.rows; start = end) {
                      end = start + 1;
                      while (end < e.rows && chain[end] == chain[start]) ++end;
                      if (end - start < 3) lfFailJob("invalid protein chain");
                      lengths.push_back(end - start - 2);
                    }
                    savePlmRows(out, x, e.model, lengths, true);
                  }
                  if (check) gatherStateK<<<blocks((size_t)T * e.model), 256, 0, STREAM>>>(x, Idev("lm/token_to_row"),
                                                                                         hidden, T, states, k, e.model);
                });
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
  std::shared_ptr<msa16::Passes> preSt;
  if (!warm && !check && !split && !streamZ && LF_EF2_ZI16 && parcae && hasMsaEncoder() &&
      M.has("meta/msa_depth") && M.has("msa/rows") && M.has("msa/deletion") &&
      (int)M.meta("meta/lmEncoderBlocks") > 0 && (int)M.meta("meta/blocks") > 0 &&
      (int)M.meta("meta/msa_depth") > (opts.msaDepth ? opts.msaDepth : (int)M.meta("meta/msaMaxDepth")) &&
      msa16::on(T, C, (int)M.meta("meta/msaChannels"), false)) {
    const int resPasses = resolveTrunkPasses(
        o.passes, !oracle.empty(), warm, M.has("meta/loops"),
        M.has("meta/loops") ? (int)M.meta("meta/loops") : 0, parcaeRecycle());
    preSt = std::make_shared<msa16::Passes>();
    msa16::preDrawResident(*preSt, T, resPasses, seed, opts.msaDepth, opts.msaMask);
  }
#endif
  CK(cudaStreamSynchronize(STREAM));
  say("language model %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  // the resident tower is idle until the next fold: on a card without room beside it for the trunk's three pairs
  // (z_init, z and the injection) it leaves the device, and the next fold reads it back (1,500 tokens on a T4 ran out
  // with it held: 6.4 GB of codes beside four 2.3 GB pairs)
  // (never in the warm-up: it runs while the tower is still being copied up, and freeing the copy under the upload
  // killed the process - "cannot put a model.bin on the device" - whenever room was short and the upload slow)
  // (several GPUs fold once and always give it back: 23,000 tokens on 8 x 80 GB ran out 0.13 GB short with it held)
  if (!warm && (towerCodes || !TOWER_W8_MEM.empty()) &&
      (split || towerLent || TOWER_W8_BYTES > copyAllowance || !roomFor(3 * (size_t)T * T * e.pair * 4, { "tower.w16" }))) {
    releaseScratch({ "tower.", "esmc." });
    if (!streamZ) releaseScratch({ "shim." });     // (a streamed z_init reads shim.tokens later)
    // Rebuild the FP8 projections on demand, keeping the precision decision across served jobs.
    if (!TOWER_W8_MEM.empty()) dropTowerCopies(towerW8Cache());
    if (towerCodes) say("tower parked off the device: %.2f GB\n", M.parkResident() / 1e9);
  }
  // the language model's pair is read once a pass, to seed the injection: on a card without room beside it for the
  // trunk's three pairs it waits in pinned host memory and is copied in each pass (four 3.1 GB pairs at 1,750 tokens
  // did not fit a T4 beside the folding weights)
  const float* lmHost = nullptr;
  if (parcae && lmZ && !roomFor(3 * (size_t)T * T * e.pair * 4)) {
    parkToHost(lmZ, (size_t)T * T * e.pair * 4); lmHost = PARK_HOST;
    say("language model's pair parked in host memory\n");
  }
  if (check) {
    checkOracle("lm hidden states (37)", hidden, (size_t)T * states * e.model, "o/lm_hidden");
    checkOracle("lm pair", lmZ, (size_t)T * T * e.pair, "o/lm_z");
  }
  sInputs = dalloc((size_t)T * Si);
  t0 = std::chrono::steady_clock::now();
  inputsEmbedder(T, A, sInputs, Si, check);
  CK(cudaStreamSynchronize(STREAM));
  say("inputs embedder %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  if (check) checkOracle("s_inputs", sInputs, (size_t)T * Si, "o/s_inputs");
  mem("language model");
  if (streamZ) {
    // what the streamed z_init reads, kept past the scratch release below: the per-token states and the
    // row and column projections - [T, C] each
    sTok = dalloc((size_t)T * e.pair);
    CK(cudaMemcpyAsync(sTok, scratch<float>("shim.tokens", (size_t)T * e.pair), (size_t)T * e.pair * 4, cudaMemcpyDeviceToDevice, STREAM));
    ziRows = dalloc((size_t)T * C); ziCols = dalloc((size_t)T * C);
    gemm(sInputs, F("featuriser/zInit1"), ziRows, T, Si, C);
    gemm(sInputs, F("featuriser/zInit2"), ziCols, T, Si, C);
    ZINIT_STREAM = { ziRows, ziCols, sTok, e.pair };
    CK(cudaStreamSynchronize(STREAM));
  } else {
    zi = dalloc((size_t)T * T * C);
    // the full ESMFold2 with its trunk's pair bf16: z_init and the encoder's pair are the two halves of zi, bf16 (msa.cuh, encodePass)
    const bool zi16 = LF_EF2_ZI16 && parcae && hasMsaEncoder() && !check && !lmHost && (int)M.meta("meta/lmEncoderBlocks") > 0 &&
                      (int)M.meta("meta/blocks") > 0 && msa16::on(T, C, (int)M.meta("meta/msaChannels"), false);
    if (zi16) {
      auto m0 = std::chrono::steady_clock::now();
      const int depth = opts.msaDepth;
      __nv_bfloat16 *base = reinterpret_cast<__nv_bfloat16*>(zi), *enc = base + (size_t)T * T * C;
      zInit(T, C, sInputs, Si, (const float*)nullptr, base, false);
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
      auto st = preSt ? preSt : std::make_shared<msa16::Passes>();
#else
      auto st = std::make_shared<msa16::Passes>();
#endif
      auto pass16 = [=](float*, int pass) { msa16::encodePass(*st, base, enc, sInputs, T, C, Si, seed, pass, depth, opts.msaMask); };
      pass16(nullptr, 0);
#if LF_EF2_TRANS12 || LF_EF2_TRANS89_PC || LF_EF2_TRIOUT89
      if (retryProjections(false)) {
        fprintf(stderr, "warning: EF2 projection overflowed in msa encoder, retrying with float sums\n");
        pass16(nullptr, 0);
      }
#endif
      EF2_ZI16 = enc;
      if ((int)M.meta("meta/msa_depth") > depth) EF2_PASS_MSA = pass16;     // (else every pass's draw is the whole alignment)
      CK(cudaStreamSynchronize(STREAM));
      say("msa encoder %.1f ms (%d rows)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count(),
          std::min((int)M.meta("meta/msa_depth"), depth));
    } else {
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
    preSt.reset();
#endif
    if (!parcae) zInitLmDropout(lmZ, (size_t)T * T * C, 0);
    zInit(T, C, sInputs, Si, parcae ? nullptr : lmZ, zi, check);
    }
    if (hasMsaEncoder() && !zi16) {            // the full ESMFold2: the alignment's encoder over z_init, which it replaces
      auto m0 = std::chrono::steady_clock::now();
      const int depth = opts.msaDepth;
      msaEncode(zi, sInputs, T, C, Si, seed, check, 0, depth, opts.msaMask);     // (an oracle check: every row, no column mask - oracle_full.py's)
#if LF_EF2_TRANS12 || LF_EF2_TRANS89_PC || LF_EF2_TRIOUT89
      if (retryProjections(false)) {
        fprintf(stderr, "warning: EF2 projection overflowed in msa encoder, retrying with float sums\n");
        zInit(T, C, sInputs, Si, parcae ? nullptr : lmZ, zi, check);
        msaEncode(zi, sInputs, T, C, Si, seed, check, 0, depth, opts.msaMask);
      }
#endif
      // biohub's encoder runs every pass on a fresh row draw: past msaMaxDepth rows each pass rebuilds z_init and
      // encodes its own (msa.cuh, msaEncode's pass); within it every draw is the whole alignment and pass 0's serves all
      if (!check && (int)M.meta("meta/msa_depth") > depth)
        EF2_PASS_MSA = [=](float* z0, int pass) {
          zInit(T, C, sInputs, Si, nullptr, z0, false);
          msaEncode(z0, sInputs, T, C, Si, seed, false, pass, depth, opts.msaMask);
        };
      CK(cudaStreamSynchronize(STREAM));
      say("msa encoder %.1f ms (%d rows)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count(),
          std::min((int)M.meta("meta/msa_depth"), depth));
    }
    if (!parcae) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(lmZ)); lmZ = nullptr; }
  }
  // a large input gives each phase the whole card: its predecessor's scratch released (a pair over
  // 128 MB, ~350 tokens). Below that the scratch is kept - re-allocating it cost every phase cudaMallocs
  // (the trunk's pair bf16 where z_init streams and every block takes the fused bf16 forms: trunk.cuh's EF2_Z16)
  EF2_Z16 = streamZ && FAST && C == 256 &&
            T >= fused256MinTokens() && fused256Fits();
  // 🔴 AND ON A CARD WITH NO bf16 TENSOR INSTRUCTIONS TOO (a T4, sm_75; 2026-11-14). The pair's STORAGE type and the
  // triangle's OPERAND type are two things: the fused kernels read and write a bf16 pair whatever they multiply, so a
  // T4 holds z in 16 bits with f16 operands into an f32 product a block at a time (trunk.cuh, triangleBlockedFusedAs;
  // its transition's down projection through an f32 chunk of rows). It was f32 there because this line asked for the
  // instruction, and the f32 pair was the largest thing a T4 held: 2,400 residues folded and 2,800 ran out, where
  // 3,000 fold now (Colab T4, measured) - and the big-input trunk is 1.5x faster for taking the fused blocks
  // (1,000 residues 51.4 -> 33.0 s). 5CAJ 0.015 A from the f32 pair's fold, 2.055 against 2.053 A from its crystal.
  if (split) EF2_Z16 = true;            // each rank holds its own bf16 pair rows
  z = split ? nullptr : EF2_Z16 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)T * T * C)) : dalloc((size_t)T * T * C);
  zOwned = !split;
  if (tight) releaseScratch();
  t0 = std::chrono::steady_clock::now();
  // --profile times the trunk's kernels, and the sampler's
  prof::Window trace;
  if (profile) { prof::init(); trace.start(); }
  const int passes = resolveTrunkPasses(
      o.passes, !oracle.empty(), warm, M.has("meta/loops"),
      M.has("meta/loops") ? (int)M.meta("meta/loops") : 0, parcaeRecycle());
  if (split) {
    const int world = mg::WORLD;
    // (the language model's freed scratch handed back to the device first: its attention scores, 20 GB at 16,549 tokens,
    // sat idle in the scratch pool where the trunk's shared buffers could not have them)
    releaseScratch(); trimPool();
    mem("before the sharded trunk"); mg::segmentReport("before the sharded trunk");
    EF2_MG_SINPUTS = sInputs; EF2_MG_SI = Si;      // (the full model's alignment encoder: mgtrunk.cuh)
    z = shardedTrunkEf2(T, C, passes, seed, opts);         // (this rank's rows, bf16, indexed by the global pair: EF2_ZS)
    zOwned = false;
    if (world > 1) say("trunk across %d GPUs\n", world);
  } else foldingTrunk(T, C, zi, z, passes, check, lmZ, seed, lmHost, check,
                      opts.lmDropout);   // (an oracle check: zero start, no dropout)
#if LF_EF2_TRANS12 || LF_EF2_TRANS89_PC || LF_EF2_TRIOUT89
  {
    if (retryProjections(split)) {
      if (mg::RANK == 0) fprintf(stderr, "warning: EF2 projection overflowed, folding trunk again with float sums\n");
#if LF_EF2_TRIPROD8H_PROD8_SM89
      prodCalState().reset();
#endif
      if (split) z = shardedTrunkEf2(T, C, passes, seed, opts);
      else {
        if (EF2_PASS_MSA) EF2_PASS_MSA(zi, 0);
        foldingTrunk(T, C, zi, z, passes, check, lmZ, seed, lmHost, check, opts.lmDropout);
      }
    }
  }
#endif
  EF2_PASS_MSA = nullptr; EF2_ZI16 = nullptr;
  if (lmZ) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(lmZ)); lmZ = nullptr; }
  if (profile) { CK(cudaStreamSynchronize(STREAM)); trace.stop(25); }
  CK(cudaStreamSynchronize(STREAM));
  say("trunk %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  mem("trunk");
  if (zi) { CK(cudaFree(zi)); zi = nullptr; }
  for (float** p : { &ziRows, &ziCols, &sTok }) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
#if LF_EF2_MSA_KEEP_ZPLANE && defined(LF_EF2_MAIN_TU)
  releaseScratch({ "ftrik." });
  tri90::invalidateZeroPlane();
#if LF_EF2_OUTIN16
  tri90::invalidateZeroPlane16();
#endif
#endif
  if (tight) releaseScratch();
  }
  if (o.saveEmbeddings && !warm) {
    // The EF2 trunk updates only z. Export s_inputs under its own name.
    const std::string stem = outStem(out);
    writeNpyFromDevice<float>(stem + "_single_inputs.npy", sInputs, {(size_t)T, (size_t)Si});
    if (EF2_Z16) writeNpyFromDevice<__nv_bfloat16>(stem + "_pair_embeddings.npy", z, {(size_t)T, (size_t)T, (size_t)C});
    else writeNpyFromDevice<float>(stem + "_pair_embeddings.npy", z, {(size_t)T, (size_t)T, (size_t)C});
    if (o.embeddingsOnly) {
      cleanupSplit();   // (a served job that stops at the trunk on the one-rank split form: its share and EF2_ZS are not left for the next fold)
      if (tight) releaseScratch();
      return 0;
    }
  }
  // the page's contact map off the trunk's distogram (webgpu/esmfold2/distogram.js: the softmax mass
  // under each pair's threshold, the bins the exporter counted) - for the confidences file, and with
  // --frames tapped to the page before the sampler runs, as the page shows its own
  std::vector<float> contacts;
  struct ContactTapGuard {                       // (from the contact map's offer to the drain after the sampler, a failure included)
    bool active = false;
    ~ContactTapGuard() noexcept { if (active) try { TAP().shrink(); } catch (...) {} }
  } contactTapGuard{!FRAMES_DIR.empty() && !warm};
  // (a map is made where it is read: the full confidences file, or a tapped frame. --confidence=summary has none - CODEX)
  const bool givenBins = M.has("contact_bins") && (!noConfidence || !FRAMES_DIR.empty());
  const bool saveOutput = out != "/dev/null";
  const bool saveDisto = saveOutput && (opts.distogram || opts.distogramProbs);
  const bool haveBins = givenBins && ((saveOutput && opts.confidenceMode == lf::ConfidenceMode::Full) || !FRAMES_DIR.empty());
  if (!warm && (givenBins || saveDisto)) {
    const int bins = (int)dimOf("f/distogram/weights", 1);
    if (givenBins && (int)M.meta("meta/contactBinsFor") != bins) {
      fprintf(stderr, "the input's contact bins were counted for a %d-bin distogram and this one has %d\n",
              (int)M.meta("meta/contactBinsFor"), bins);
      cleanupSplit();
      if (!split && z) { CK(cudaFree(z)); z = nullptr; }
      for (float** p : {&sInputs, &hidden}) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
      if (tight) releaseScratch();
      return 1;
    }
    if (haveBins || saveDisto) {
    size_t P = (size_t)T * T;
    // The projection already visits the pairs in order. On several GPUs rank 0 reads each share in turn.
    // --distogram-logits: the logits as <stem>_distogram_logits.npy; --save-distogram: their softmax over the bins as
    // <stem>_distogram.npy (cf-af3's and cf-af2's file) - either or both, streamed a block of whole pairs at a time
    std::string path, probsPath;
    FILE* logits = nullptr; FILE* probFile = nullptr;
    std::vector<float> block;
    std::function<void(const float*, size_t)> save;
    if (saveDisto) {
      if (opts.distogram) path = confidenceStem(out) + "_distogram_logits.npy";
      if (opts.distogramProbs) probsPath = confidenceStem(out) + "_distogram.npy";
      if (mg::RANK == 0 && opts.distogram) logits = openNpy(path, {(size_t)T, (size_t)T, (size_t)bins});
      if (mg::RANK == 0 && opts.distogramProbs) probFile = openNpy(probsPath, {(size_t)T, (size_t)T, (size_t)bins});
      save = [&](const float* dg, size_t n) {
        CK(cudaStreamSynchronize(STREAM));
        const size_t chunk = (((size_t)2 << 20) / bins) * bins;   // at most 8 MiB on the host, and whole pairs
        for (size_t i = 0; i < n * bins; i += chunk) {
          block.resize(std::min(chunk, n * bins - i));
          CK(cudaMemcpy(block.data(), dg + i, block.size() * sizeof(float), cudaMemcpyDefault));
          if (logits && fwrite(block.data(), sizeof(float), block.size(), logits) != block.size()) {
            fclose(logits); logits = nullptr;
            if (probFile) { fclose(probFile); probFile = nullptr; }
            lfFailJob("cannot write " + path);
          }
          if (probFile) {
            for (size_t q = 0; q < block.size(); q += bins) {   // (as af3.cu's --save-distogram: max-shifted, double sum)
              float* r = block.data() + q; float mx = r[0];
              for (int b = 1; b < bins; ++b) mx = std::max(mx, r[b]);
              double sum = 0; for (int b = 0; b < bins; ++b) { r[b] = std::exp(r[b] - mx); sum += r[b]; }
              for (int b = 0; b < bins; ++b) r[b] = (float)(r[b] / sum);
            }
            if (fwrite(block.data(), sizeof(float), block.size(), probFile) != block.size()) {
              fclose(probFile); probFile = nullptr;
              if (logits) { fclose(logits); logits = nullptr; }
              lfFailJob("cannot write " + probsPath);
            }
          }
        }
      };
    }
    // The single-card low-memory path also produces the frame, one chunk of rows at a time.
    // Snapshot it on STREAM before shardedContactsEf2 releases its dg.* workspace.
    unsigned char* contactBytes = nullptr;
    auto tapContacts = [&](const float* p, size_t p0, size_t n) {
      if (FRAMES_DIR.empty() || mg::WORLD != 1) return;
      if (!contactBytes) {
        TAP().reserve(1, P);
        contactBytes = scratch<unsigned char>("dg.contacts8", P);
      }
      quantiseK<<<blocks(n), 256, 0, STREAM>>>(p, contactBytes + p0, n, 1.f / 255);
      if (p0 + n != P) return;
      std::string path = FRAMES_DIR + "/contacts-00-of-01.u8";
      TAP().offer({{contactBytes, P}}, [path, P](const char* host, const std::vector<size_t>&) { writeWhole(path, host, P); });
    };
    if (EF2_ZS) {
      // A distogram-only run never writes a contact map, even if its input has contact bins.
      contacts = shardedContactsEf2(T, C, bins, haveBins, [&](const float* dg, size_t p0, size_t n, float* out) {
        contactsK<<<blocks(n), 256, 0, STREAM>>>(dg, Idev("contact_bins") + p0, out, n, bins);
        tapContacts(out, p0, n);
      }, save);
    } else {
    float* probs = haveBins ? scratch<float>("dg.contacts", P) : nullptr;
    auto takeLogits = [&](const float* dg, size_t p0, size_t n) {
      if (probs) contactsK<<<blocks(n), 256, 0, STREAM>>>(dg, Idev("contact_bins") + p0, probs + p0, n, bins);
      if (save) save(dg, n);
    };
    if (tight || EF2_Z16) {
      // on a card short of room a block of pair positions at a time: z + z^T, the projection, the contact mass -
      // never the symmetrised pair (5.9 GB at 2400 tokens) or the logits (2.95 GB) whole; the same arithmetic
      size_t per = std::max<size_t>(1, std::min(P, ((size_t)64 << 20) / std::max(C, bins)));
      float* zs = scratch<float>("dg.symRows", per * C); float* dg = scratch<float>("dg.logitRows", per * bins);
      for (size_t p0 = 0; p0 < P; p0 += per) {
        size_t n = std::min(per, P - p0);
        symmetriseRowsK<<<blocks(n * C), 256, 0, STREAM>>>(z, zs, p0, n, T, C, EF2_Z16);
        gemm(zs, F("distogram/weights"), dg, n, C, bins);
        addBias(dg, distogramBias(), n, bins);
        takeLogits(dg, p0, n);
      }
    } else {
      float* dg = scratch<float>("dg.logits", P * bins);
      distogram(z, T, C, dg);
      takeLogits(dg, 0, P);
    }
      if (probs) {
        tapContacts(probs, 0, P);
        contacts = download(probs, P);
      }
    }
    if (logits) closeNpy(logits, path);
    if (probFile) closeNpy(probFile, probsPath);
    }
    if (tight) releaseScratch();
  }
  if (check) {                                   // (nothing else reads the distogram)
    float* dg = dalloc((size_t)T * T * (int)M.meta("meta/distogramBins"));
    distogram(z, T, C, dg);
    checkOracle("distogram", dg, (size_t)T * T * (int)M.meta("meta/distogramBins"), "o/distogram");
    CK(cudaFree(dg)); if (tight) releaseScratch();
  }
  if (EF2_ZS) { int lo, hi; sh::rowsOf(T, mg::RANK, lo, hi); EF2_QLO = lo; EF2_QROWS = sh::storedRows(T, mg::RANK); }
  Denoiser dn = external ? Denoiser{} : makeDenoiser(T, A, z, sInputs, check);
  struct DenoiserGuard {
    Denoiser& dn;
    bool owned = false;
    ~DenoiserGuard() noexcept {
      if (owned) { freeDenoiser(dn); owned = false; }
    }
  } dnGuard{dn, !external};
  // (a bf16 trunk pair waits in host memory through the sampler, which never reads it: the confidence head takes it
  // back, widened)
  bool shareKept = false; __nv_bfloat16* z16Kept = nullptr;
  if (EF2_ZS) { shareKept = parkShareEf2(T, C); z = nullptr; zOwned = false; }      // (each rank its share, in its own host memory, or kept)
  else if (EF2_Z16) {
    // (kept on the device where there is the room for it and five pairs more beside it - the head's residual and its
    // triangle's operands, gate and product - else parked: pinning 4.5 GB was 3.1 s of a 2,964-token fold on 40 GB)
    if (roomFor(5 * (size_t)T * T * C * 2)) z16Kept = reinterpret_cast<__nv_bfloat16*>(z);
    else if (noConfidence) { CK(cudaDeviceSynchronize()); CK(cudaFree(z)); z = nullptr; zOwned = false; }     // (nobody takes it back - CODEX)
    else { parkToHost(z, (size_t)T * T * C * 2); zOwned = false; }
  }
  std::vector<std::vector<float>> moreCoords;
  if (external) {
    for (auto& pose : poses) moreCoords.push_back(std::move(pose.xyz));
  } else {
  mem("denoiser built");
  if (check && M.has("o/step0/x_noisy")) {
    float* xn0 = upload(M.f("o/step0/x_noisy"), (size_t)A * 3); float* xd0 = dalloc((size_t)A * 3);
    float t = (float)M.meta("o/step0/t_hat");
    denoise(dn, xn0, t, xd0, true);
    checkOracle("denoiser, step 0", xd0, (size_t)A * 3, "o/step0/x_denoised");
    int last = (int)M.meta("o/steps") - 1;
    std::string k = "o/step" + std::to_string(last);
    CK(cudaMemcpy(xn0, M.f(k + "/x_noisy"), (size_t)A * 12, cudaMemcpyHostToDevice));
    denoise(dn, xn0, (float)M.meta(k + "/t_hat"), xd0);
    checkOracle(("denoiser, step " + std::to_string(last)).c_str(), xd0, (size_t)A * 3, k + "/x_denoised");
  }
  t0 = std::chrono::steady_clock::now();
  int stepsRun = 0;
  // --frames: each sampler step's prediction, superposed onto the first (as the page draws its frames),
  // written off the fold's path by the tap's thread
  std::vector<double> frameRef; double frameCentre[3] = {};
  std::vector<float> frameMask;
  struct FrameHookGuard {
    bool active = false;
    ~FrameHookGuard() noexcept {
      if (!active) return;
      FRAME_HOOK = nullptr;
      try { TAP().drain(); } catch (...) {}
    }
  } frameGuard{!FRAMES_DIR.empty() && !warm};
  if (!FRAMES_DIR.empty() && !warm) {
    frameMask = download(dn.atoms.ctx.mask, A);
    TAP().reserve(64, (size_t)A * 12);
    FRAME_HOOK = [&, A](const float* dd, int step, int steps) {
      char name[64]; snprintf(name, sizeof name, "/frame-%04d-%04d.pdb", step, steps);
      std::string path = FRAMES_DIR + name;
      TAP().offer({{dd, (size_t)A * 12}}, [&, A, path](const char* host, const std::vector<size_t>&) {
        const float* x = (const float*)host;
        std::vector<double> pts; std::vector<int> live;
        for (int a = 0; a < A; ++a) if (frameMask[a] > 0) { live.push_back(a); for (int k = 0; k < 3; ++k) pts.push_back(x[a * 3 + k]); }
        double c[3] = {};
        for (size_t q = 0; q < live.size(); ++q) for (int k = 0; k < 3; ++k) c[k] += pts[q * 3 + k] / live.size();
        for (size_t q = 0; q < live.size(); ++q) for (int k = 0; k < 3; ++k) pts[q * 3 + k] -= c[k];
        if (frameRef.empty()) { frameRef = pts; for (int k = 0; k < 3; ++k) frameCentre[k] = c[k]; }
        double R[9]; bestRotation(pts, frameRef, R);
        std::vector<float> moved(x, x + (size_t)A * 3);
        for (size_t q = 0; q < live.size(); ++q) {
          const double* p = &pts[q * 3];
          for (int k = 0; k < 3; ++k) moved[live[q] * 3 + k] = (float)(R[k * 3] * p[0] + R[k * 3 + 1] * p[1] + R[k * 3 + 2] * p[2] + frameCentre[k]);
        }
        // The tap has one writer. The fold reads its status after drain().
        const auto tmp = path + ".tmp";
        const bool prev = lfdone::failThrows;
        lfdone::failThrows = true;
        try {
          writePdb(o.dir + "/pdb.template", tmp, moved);
          if (rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot publish " + path);
        } catch (const std::exception& e) {
          fprintf(stderr, "Error: %s\n", e.what());
          writeFailed = true;
        }
        lfdone::failThrows = prev;
      });
    };
  }
  std::vector<uint64_t> sampleSeeds;            // (samples 1 ..: the same denoiser, the sampler's seed + (k << 32))
  for (int k = 0; k < NSAMP; ++k) sampleSeeds.push_back(seed + ((uint64_t)k << 32));
  prof::Window samplerTrace;      // (--profile: the sampler's kernels too, a table of their own)
  if (profile) samplerTrace.start();
  moreCoords = sampleBatch(dn, sampler, sampleSeeds, &stepsRun);
  if (profile) samplerTrace.stop(40);
  FRAME_HOOK = nullptr;
  frameGuard.active = contactTapGuard.active = false;
  if (!FRAMES_DIR.empty() && !warm) TAP().shrink();
  mem("sampler");
  freeDenoiser(dn); dnGuard.owned = false; if (tight) releaseScratch();
  // (the sampler's gathered attention rows given back: a small buffer that alone held a 1 GB shared segment through
  // the sharded confidence head, which was 0.6 GB short at 16,549 tokens on 8 x 40 GB)
  if (split) mg::release({ "ef2.tok.oh" }, mg::FREE);
  say("sampler %.1f ms (%d steps", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), stepsRun);
  if (NSAMP > 1) say(" x %d samples", NSAMP);
  say(")\n");
  }
  std::vector<float> coords = std::move(moreCoords[0]);
  moreCoords.erase(moreCoords.begin());
  auto finishSplit = [&]() {
    mg::release({ "" }, mg::FINAL);
    if (mg::RANK != 0) mg::leave();
    mg::finish();
    splitCleaned = true;
    mg::WORLD = 1; SHORT_PAIR_SHARE = 1; EF2_QLO = EF2_QROWS = 0; EF2_ZS = nullptr; EF2_SPLIT = false;
    EF2_MG_SINPUTS = nullptr; EF2_MG_SI = 0;
  };
  // (the printed residue numbers are read only for a fold that writes a _confidences.json)
  const bool writesDetail = !warm && !noConfidence && !writeFailed && mg::RANK == 0 && (external || out != "/dev/null") &&
                            opts.confidenceMode != lf::ConfidenceMode::Summary;
  const OutputFeatures outFt(T, A, writesDetail ? o.dir : std::string());
  if (noConfidence || writeFailed) {
    if (split) finishSplit();
    if (!warm && !writeFailed && out != "/dev/null") {
      const std::vector<float> zero(A, 0.f);
      try {
        const Ef2PdbTemplate pdbCache = !cifPath(native(out)) ? loadEf2PdbTemplate(o.dir + "/pdb.template") : Ef2PdbTemplate{};
        if (NSAMP > 1) for (int k = 0; k < NSAMP; ++k)
          writeStructure(o.dir, native(sampleOut(k)), k ? moreCoords[k - 1] : coords, zero, outFt, &pdbCache);
        writeStructure(o.dir, native(out), coords, zero, outFt, &pdbCache);
      } catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); writeFailed = true; }
    }
  } else {
  if (!M.has("f/confidence/pae")) {
    fprintf(stderr, "the weights carry no confidence head: export them from model-esmfold2-conf-f32 (see dev/ef2.md)\n");
    cleanupSplit();
    if (!split && z) { CK(cudaFree(z)); z = nullptr; }
    for (float** p : {&sInputs, &hidden}) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
    if (tight) releaseScratch();
    return 1;
  }
  if (check && M.has("o/conf/plddt_per_atom")) {        // the head on the reference's own coordinates
    float* xo = upload(M.f("o/coords"), (size_t)A * 3);
    confidenceHead(T, A, z, sInputs, Si, xo, true);
  }
  t0 = std::chrono::steady_clock::now();
  xd = upload(coords.data(), (size_t)A * 3);
  Confidence conf;
  // Several samples: every sample gets the same call, on the same trunk pair. The bf16 heads (z16Kept, the parked pair in
  // PARK_HOST, a rank's share) take keepPair: they leave the trunk pair as it came and rebuild their residual from it,
  // no copy. The f32 head works in place over z, so z is copied to (pinned) host memory before sample 0's call and put
  // back before each later one - on the host so that sample 0's call sees the device exactly as a one-sample fold does:
  // the head's precision paths are chosen by the room left (shortPair, roomFor). Each sample is written as it is
  // scored; only the best one's confidences are kept.
  std::vector<int> asymH(T); CK(cudaMemcpy(asymH.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
  bool chains = false; for (int t = 1; t < T; ++t) chains |= asymH[t] != asymH[0];
  auto rankScore = [&](const Confidence& c) { return chains ? 0.8 * c.iptm + 0.2 * c.ptm : c.ptm; };
  const bool keepPair = NSAMP > 1;
  void* pairAt = nullptr; size_t pairBytes = 0;   // (the f32 head's z, to copy and put back)
  static LF_TLS void* snap = nullptr; static LF_TLS size_t snapHave = 0; static LF_TLS bool snapPinned = false;   // (a rank's, grown, kept for the process)
  auto snapshot = [&]() {
    if (NSAMP == 1 || !pairBytes) return;
    if (snapHave < pairBytes) {
      if (snap) { if (snapPinned) CK(lfFreeHost(snap)); else free(snap); }
      snap = nullptr; snapHave = 0;     // (a growth that fails leaves none, and the next job asks again - CODEX)
      snapPinned = lfMallocHost((char**)&snap, pairBytes) == cudaSuccess;   // (pinned for the copies' speed)
      if (!snapPinned) { cudaGetLastError(); snap = malloc(pairBytes); }
      if (!snap) {
        char buf[128]; snprintf(buf, sizeof buf, "--samples: cannot hold a %.2f GB copy of the trunk pair in host memory", pairBytes / 1e9);
        lfFailJob(buf);
      }
      snapHave = pairBytes;
    }
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(snap, pairAt, pairBytes, cudaMemcpyDeviceToHost));
  };
  auto restore = [&](int k) {
    CK(cudaStreamSynchronize(STREAM));
    if (pairBytes) CK(cudaMemcpy(pairAt, snap, pairBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xd, moreCoords[k - 1].data(), (size_t)A * 12, cudaMemcpyHostToDevice));
  };
  std::vector<std::string> contactText;
  const bool detail = opts.confidenceMode != lf::ConfidenceMode::Summary;
  if (opts.confidenceMode == lf::ConfidenceMode::Full && !warm && !contacts.empty() && mg::RANK == 0) contactText = matrixText2(contacts.data(), T);
  Ef2PdbTemplate pdbCache;
  if (!warm && !external && mg::RANK == 0 && out != "/dev/null" && !cifPath(native(out))) {
    std::string preloadErr;
    tryLoadEf2PdbTemplate(o.dir + "/pdb.template", pdbCache, preloadErr);
  }
  int best = 0;
  // (a sample's files are formatted and written on a thread while the next one is scored: 42 ms each at 1,000 tokens)
  std::shared_ptr<Confidence> bestConf; std::future<void> writing;
  auto written = [&] {
    if (!writing.valid()) return;
    try { writing.get(); }
    catch (const JobFailure& e) { lfFailJob(e.what(), e.code); }
    catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
  };
  auto scored = [&](int k, Confidence&& scoredNow) {   // (sample k's confidences: written beside --out, the best kept as conf)
    if (external) {
      scores->add(k, poses[k].path, rankScore(scoredNow), scoredNow, chains);
      writeConfidences(scores->pose(k), T, scoredNow, contactText, outFt, "", detail);
      return;
    }
    if (NSAMP == 1) { conf = std::move(scoredNow); return; }
    auto held = std::make_shared<Confidence>(std::move(scoredNow)); const Confidence& c = *held;
    say("  sample %d: mean pLDDT %.2f  pTM %.4f", k, 100 * c.meanPlddt, c.ptm);
    if (chains) say("  ipTM %.4f", c.iptm);
    say("  ranking %.4f\n", rankScore(c));
    if (mg::RANK == 0 && out != "/dev/null") {
      written();
      const bool failThrows = lfdone::failThrows || !lfdone::path.empty();
      writing = std::async(std::launch::async, [&, k, held, failThrows, names = chainNames()] {
        struct FailMode { bool prev; FailMode(bool v) : prev(lfdone::failThrows) { lfdone::failThrows = v; } ~FailMode() { lfdone::failThrows = prev; } } fm(failThrows);
        chainNames() = names;                  // (a thread's own)
        std::vector<float> bk(A); for (int a = 0; a < A; ++a) bk[a] = 100.f * held->plddtAtom[a];
        writeStructure(o.dir, native(sampleOut(k)), k ? moreCoords[k - 1] : coords, bk, outFt, &pdbCache);
        writeConfidences(native(sampleOut(k)), T, *held, contactText, outFt, "", detail);
      });
    }
    if (!bestConf || ef2_policy::betterRankScore(rankScore(c), rankScore(*bestConf))) { bestConf = held; best = k; }
  };
  if (split) {                          // (several GPUs: the head sharded as the trunk is - mgtrunk.cuh - then the others leave)
    unparkShareEf2(T, C, shareKept);
    for (int k = 0; k < NSAMP; ++k) {
      if (k) restore(k);
      Confidence sample = confidenceHeadSharded(T, A, sInputs, Si, xd, shareKept, opts.scores, keepPair);
      if (!LF_EF2_PAE_SLAB || mg::RANK == 0) scored(k, std::move(sample));
    }
    finishSplit();
  } else {
    SharedConfPair shared;
    if (!EF2_Z16) shared.prepare(T, C, NSAMP);
    if (!EF2_Z16 && !shared.pair) { pairAt = z; pairBytes = (size_t)T * T * C * 4; }
    snapshot();
    for (int k = 0; k < NSAMP; ++k) {
      if (k) restore(k);
      if (EF2_Z16) releaseScratch();              // (the head reads the parked bf16 pair itself: zTrunk null)
      scored(k, confidenceHead(T, A, EF2_Z16 ? nullptr : z, sInputs, Si, xd, false, true, z16Kept, !warm && opts.scores,
                               keepPair && EF2_Z16, shared.pair ? &shared : nullptr));   // (z is read by nothing after)
    }
  }
  if (external) {
    mem("confidence");
    scores->publish();
    say("scored %d structures -> %sranking_scores.csv\n", NSAMP, scores->stem.c_str());
  } else {
  if (NSAMP > 1) {
    written();
    if (bestConf) {
      conf = std::move(*bestConf);
      say("best: sample %d\n", best);
      if (best) coords = moreCoords[best - 1];
    }
  }
  mem("confidence");
  say("confidence %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  std::vector<float> bf(A);
  for (int a = 0; a < A; ++a) bf[a] = 100.f * conf.plddtAtom[a];
  say("mean pLDDT %.2f  pTM %.4f", 100 * conf.meanPlddt, conf.ptm);
  if (chains) say("  ipTM %.4f", conf.iptm);
  say("\n");
  try {
    if (!warm && out != "/dev/null") {
      writeStructure(o.dir, native(out), coords, bf, outFt, &pdbCache);
      writeConfidences(native(out), T, conf, contactText, outFt, NSAMP > 1 ? native(sampleOut(best)) : "", detail);
    }
  } catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
  }
  }
  if (!external && !writeFailed && !stagedOutput(opts.confidenceMode)) say("-> %s\n", out.c_str());
  // everything given back, so a warm-up leaves the real fold the card it had
  CK(cudaStreamSynchronize(STREAM));
  if (zOwned && z) { CK(cudaFree(z)); z = nullptr; zOwned = false; }
  for (float** p : {&sInputs, &xd, &hidden}) if (*p) { CK(cudaFree(*p)); *p = nullptr; }
#if LF_EF2_MSA_KEEP_ZPLANE && defined(LF_EF2_MAIN_TU)
  releaseScratch({ "ftrik." });
  tri90::invalidateZeroPlane();
#if LF_EF2_OUTIN16
  tri90::invalidateZeroPlane16();
#endif
#endif
  if (tight) releaseScratch();
  return writeFailed ? 1 : 0;
}

// --detach-output: on success the last line is "ef2: done" and stdout closes, so a caller reading it to
// its end returns while the driver releases this process's device (0.14 s of exit; ef2/fold does)
static bool DETACH = false;
// --inputs-window=<atoms>: the atom inputs' attention window, 128 (biohub's, the default) or 0 for dense
static int inputsWindowFlag(const char* f) {
  if (strncmp(f, "--inputs-window=", 16)) return 0;
  int w = 0;
  if (!lf::intFlag("--inputs-window", f + 16, w, 0, 100000)) return -1;
  if (w == 1) { fprintf(stderr, "--inputs-window takes 0 (dense) or an integer >= 2, not 1\n"); return -1; }
  INPUTS_HALF_WINDOW = w > 0 ? w / 2 : 1 << 30;
  return 1;
}
// --samples=N, 1 <= N <= 64, and --seed=N: read strictly (cpp/featurise/run_flags.h)
static bool samplesFlag(const char* v, int& n) { return lf::samplesFlag(v, n, 64); }
static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: ef2 <input dir> --weights=<dir> [--oracle=<dir>] [--out=fold.pdb]\n"); return 1; }
  InferenceOptions options;
  // the big-input paths when SHORT_PAIR_TIMES x the f32 pair does not fit the room (af3's common.cuh, shortPair)
  SHORT_PAIR_TIMES = 18;
  bool savePlm = false, saveEmbeddings = false, embeddingsOnly = false;
  std::string scoreList;
  std::string weights, foldBundle, esmcBundle, oracle, out = "fold.pdb", loadPairPath;
#if LF_ESMC_DAC
  esmc_dac::config() = {};
#endif
#if LF_ESMC_ASVD
  std::string asvdPath;
#endif
  uint64_t seed = 0; SamplerSettings sampler; bool waitInput = false, waitForever = false, profile = false, stepsGiven = false; std::string warmShape, serveDir; int passes = 0; bool defaults = false; bool seedGiven = false; int samples = 1;
  // one precision path; --f32 is the float32 reference path the oracles hold to 1e-6, for the gates
  { bool ex = false;   // (--f32: the float32 reference path; processSettings turns --exact into it and drops --fast)
    for (int i = 2; i < argc; ++i) ex |= !strcmp(argv[i], "--f32");
    FAST = !ex; }
  for (int i = 2; i < argc; ++i) {
    if (!strncmp(argv[i], "--weights=", 10)) weights = argv[i] + 10;   // af3-any-model's esmfold2/, or a float32 export
    else if (!strncmp(argv[i], "--score-structures=", 19)) scoreList = argv[i] + 19;
    else if (!strcmp(argv[i], "--save-plm-embeddings")) savePlm = true;
    else if (!strncmp(argv[i], "--esmc-weights=", 15)) esmcBundle = argv[i] + 15;   // ...and its ESM-C tower
    else if (!strncmp(argv[i], "--oracle=", 9)) oracle = argv[i] + 9;
    else if (!strcmp(argv[i], "--save-embeddings")) saveEmbeddings = true;
    else if (!strcmp(argv[i], "--embeddings-only")) saveEmbeddings = embeddingsOnly = true;
    else if (!strncmp(argv[i], "--load-pair-embedding=", 22)) {
      if (!argv[i][22]) { fprintf(stderr, "--load-pair-embedding requires a path\n"); return 1; }
      loadPairPath = argv[i] + 22;
    }
    else if (!strncmp(argv[i], "--out=", 6)) {
      if (!argv[i][6]) { fprintf(stderr, "--out requires a path\n"); return 1; }
      out = argv[i] + 6;
    }
    else if (!strcmp(argv[i], "--f32")) {}   // (above)
#if LF_ESMC_DAC
    else if (!strncmp(argv[i], "--dac-", 6)) {
      if (!esmc_dac::option(argv[i])) { fprintf(stderr, "invalid DAC option %s\n", argv[i]); return 1; }
    }
#endif
#if LF_ESMC_ASVD
    else if (!strncmp(argv[i], "--asvd=", 7)) {
      if (!argv[i][7]) { fprintf(stderr, "--asvd requires a path\n"); return 1; }
      asvdPath = argv[i] + 7;
    }
#endif
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;     // start up while the input is still being exported
    else if (!strcmp(argv[i], "--wait-input=0")) waitInput = waitForever = true;   // ...with no timeout (the standalone mode: its own featuriser)
    else if (!strncmp(argv[i], "--warm=", 7)) warmShape = argv[i] + 7;    // T,A: fold a synthetic input of that size meanwhile
    else if (!strcmp(argv[i], "--profile")) profile = true;
    else if (!strcmp(argv[i], "--detach-output")) DETACH = true;
    else if (!strncmp(argv[i], "--frames=", 9)) {   // stream the trunk's contacts and the sampler's frames
      if (!argv[i][9]) { fprintf(stderr, "--frames requires a directory\n"); return 1; }
      FRAMES_DIR = argv[i] + 9;
    }
    else if (!strncmp(argv[i], "--seed=", 7)) { if (!lf::seedFlag(argv[i] + 7, seed)) return 1; seedGiven = true; }
    else if (!strncmp(argv[i], "--steps=", 8)) { if (!lf::intFlag("--steps", argv[i] + 8, sampler.steps, 1, 100000)) return 1; stepsGiven = true; }
    else if (!strncmp(argv[i], "--samples=", 10)) { if (!samplesFlag(argv[i] + 10, samples)) return 1; }
    else if (!strcmp(argv[i], "--defaults")) defaults = true;         // biohub's fold(): 21 passes (RUN_DEFAULT_PASSES)
    else if (!strncmp(argv[i], "--passes=", 9)) {                     // the trunk's passes (default: resolveTrunkPasses in run_policy.h)
      if (!lf::intFlag("--passes", argv[i] + 9, passes, 1, 1000)) return 1;
    }
    else if (int r = options.flag(argv[i])) { if (r < 0) return 1; }
    else if (int r = samplerFlag(argv[i], sampler)) { if (r < 0) return 1; }                         // --schedule=, --update=, --no-churn (sampler.cuh)
    else if (!strncmp(argv[i], "--serve=", 8)) serveDir = argv[i] + 8;   // stay up, folding each job dropped there
    else if (int r = inputsWindowFlag(argv[i])) { if (r < 0) return 1; }  // --inputs-window=128: biohub's (the default); 0: dense
    else if (int r = msaDrawFlag(argv[i])) { if (r < 0) return 1; }                                  // --msa-draw=slot|native (msa.cuh)
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }
  }
  if (!loadPairPath.empty() && !serveDir.empty()) {
    fprintf(stderr, "--load-pair-embedding is a job's flag, not the server's\n"); return 1;
  }
  if (!loadPairPath.empty() && (mg::WORLD > 1 || saveEmbeddings || embeddingsOnly || !oracle.empty() || savePlm)) {
    fprintf(stderr, "--load-pair-embedding cannot be combined with multi-GPU, --save-embeddings, --embeddings-only, --save-plm-embeddings, or --oracle\n");
    return 1;
  }
  if (saveEmbeddings && (mg::WORLD > 1 || (!serveDir.empty() && !embeddingsOnly) || !FRAMES_DIR.empty() || !oracle.empty() ||
                         (serveDir.empty() && outStem(out) == "/dev/null"))) {
    fprintf(stderr, "embedding export requires one local job with fixed passes and an output prefix\n");
    return 1;
  }
  if (embeddingsOnly && options.confidenceMode != lf::ConfidenceMode::Full) {
    fprintf(stderr, "--confidence excludes --embeddings-only and --oracle. --confidence=none requires one GPU and excludes --confidence-arrays\n");
    return 1;
  }
  if (embeddingsOnly && (options.distogram || options.distogramProbs || options.scores || savePlm || samples != 1)) {   // (it stops at the trunk)
    fprintf(stderr, "--embeddings-only stops before the distogram and the confidence head and takes one sample: "
                    "no --distogram-logits, --save-distogram, --confidence-arrays, --save-plm-embeddings or --samples!=1\n");
    return 1;
  }
  if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
  // Match oracle.py --float32-attention by keeping atom attention in float32 during an exact oracle
  // check. See "Exactness" in dev/ef2.md for the 6MRR comparison.
  if (!FAST && !oracle.empty()) ATOM_BF16 = false;
  // (a float32 export carries the tower; af3-any-model's checkpoint names it beside: --esmc-weights=)
  if (!weights.empty() && !lf::isFloat32ExportOrExit(weights)) { foldBundle = weights; weights.clear(); }
  const bool needEsmc = loadPairPath.empty();
#if LF_ESMC_DAC
  if (esmc_dac::config().enabled() || esmc_dac::config().upto >= 0) {
#if LF_ESMC_ASVD
    const bool dacAsvd = !asvdPath.empty();
#else
    const bool dacAsvd = false;
#endif
    if (const char* error = esmc_dac::check(needEsmc && FAST && !towerFp8Possible(), dacAsvd, false)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
  }
#endif
  if (weights.empty() ? foldBundle.empty() || (needEsmc && esmcBundle.empty()) : !esmcBundle.empty()) {
    fprintf(stderr, "--weights=<dir> and --esmc-weights=<dir> (af3-any-model's files), or --weights=<a float32 export>\n");
    return 1;
  }
  auto tStart = std::chrono::steady_clock::now();
  // the weights: one exported file, or the two bundles read as they are (decoded on the device)
  M.hostOnly.insert("token_bonds");                   // (BONDS: its rows' bonded columns, built per fold)
  if (!weights.empty()) M.load(weights);
  else {
    // a folding model: af3-any-model's esmfold2/<name>.bin.zst (its shim beside it, <name>.lm.npz) read as published
    // through its generated walk (walks.inc, ef2/make_walk.py); the tower the blob lm/esmc*.bin.zst, its int8 blocks
    // resident
    {
      const std::string blob = findBlob(foldBundle);
      std::string base = blob.substr(blob.rfind('/') + 1);
      base.resize(base.size() - 8);
      // (af3-any-model's int8 form of a blob - <name>.int8.bin.zst, as the AF3 lineage's - holds the same records
      // quantised with a scale each, which the loader decodes on the device: the same walk)
      if (base.size() > 5 && !base.compare(base.size() - 5, 5, ".int8")) base.resize(base.size() - 5);
      // (ESMFold2.1's blobs keep 2.0's records with a retrained confidence head and 2.1's num_loops=20 / samplerSteps=68)
      if (!is_known_esmfold2_base(base)) {
        fprintf(stderr, "%s: no weight walk for %s (esmfold2, esmfold2_fast, esmfold2_1, esmfold2_1_fast, esmfold2_lm600m, esmfold2_lm300m)\n", foldBundle.c_str(), base.c_str());
        return 1;
      }
      M.loadBundle(foldBundle, "", [base](const std::map<std::string, std::vector<long long>>& shapes) {
        return walk_esmfold2_for_base(base, shapes);
      });
    }
    if (needEsmc) M.loadBundle(esmcBundle, "c", nullptr, "esmc/blocks/");
  }
  const int weightSegs = (int)M.segs.size();
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  { void* ws; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(H, ws, 64 << 20)); }   // graph capture needs it
  // cuBLAS and cuBLASLt load each kernel family lazily on its first GEMM in the process - 53 ms of an H100's first trunk for the
  // recycle's f16-in f32-out cuBLASLt projection alone (ESMFold2.1 at 261 residues: 135 ms cold against 78 warm), a few ms on an
  // A100 - so three threads run a few small GEMMs of the kinds a fold runs while this one puts the weights on the device (af3.cu's
  // cublasWarm). Its own handles, stream and buffer: nothing a fold reads. --define=LF_EF2_CUBLAS_WARM=0: none
#ifndef LF_EF2_CUBLAS_WARM
#define LF_EF2_CUBLAS_WARM 1
#endif
  auto warm = [](int part) {
    if (!LF_EF2_CUBLAS_WARM) return;
    if (mg::WORLD > 1) CK(cudaSetDevice(mg::RANK));     // (a new thread starts on GPU 0)
    // (whatever could not be made - a card with no room left - skips the warm-up and gives back what was)
    struct Res {
      cublasHandle_t h = nullptr; cublasLtHandle_t lt = nullptr; cudaStream_t s = nullptr; void* buf = nullptr;
      ~Res() { if (buf) cudaFree(buf); if (h) cublasDestroy(h); if (lt) cublasLtDestroy(lt); if (s) cudaStreamDestroy(s); }
    } w;
    if (cublasCreate(&w.h) != CUBLAS_STATUS_SUCCESS || cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS ||
        cudaStreamCreateWithFlags(&w.s, cudaStreamNonBlocking) != cudaSuccess || cudaMalloc(&w.buf, (size_t)3 << 20) != cudaSuccess) return;
    cublasHandle_t h = w.h; cublasLtHandle_t lt = w.lt; cudaStream_t s = w.s; void* buf = w.buf;
    cublasSetStream(h, s);
    char* b = (char*)buf; const float one = 1.f, zero = 0.f;
    // cuBLASLt, f16 operands, f32 and f16 outputs (ops.cuh's ltGemm: the trunk's recycle and the projections' gemmHPre)
    if (part == 1) for (cudaDataType yt : {CUDA_R_32F, CUDA_R_16F}) {
      cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
      cublasLtMatmulPreference_t pref = nullptr;
      const bool made = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, 256, 128, 256) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, 128, 512, 128) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&lc, yt, 256, 512, 256) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS;
      cublasLtMatmulHeuristicResult_t res; int got = 0;
      if (made && cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS &&
          got > 0 && res.state == CUBLAS_STATUS_SUCCESS && res.workspaceSize == 0)
        cublasLtMatmul(lt, op, &one, b, la, b + (1 << 20), lb, &zero, b + (2 << 20), lc, b + (2 << 20), lc, &res.algo, nullptr, 0, s);
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      for (auto l : {la, lb, lc}) if (l) cublasLtMatrixLayoutDestroy(l);
      if (op) cublasLtMatmulDescDestroy(op);
    }
    // cuBLAS: f16 into f16 and f32, f32 on TF32, and the bf16 batched contraction
    if (part == 0) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 128, &one, b, CUDA_R_16F, 512, b + (1 << 20), CUDA_R_16F, 128, &zero,
                 b + (2 << 20), CUDA_R_16F, 512, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (part == 1) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 576, 128, &one, b, CUDA_R_16F, 256, b + (1 << 20), CUDA_R_16F, 128, &zero,
                 b + (2 << 20), CUDA_R_32F, 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (part == 1) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 256, 128, &one, b, CUDA_R_32F, 512, b + (1 << 20), CUDA_R_32F, 128, &zero,
                 b + (2 << 20), CUDA_R_32F, 512, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (part == 2)
      cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 96, 96, 96, &one, b, CUDA_R_16BF, 96, 9216, b + (1 << 20),
                                 CUDA_R_16BF, 96, 9216, &zero, b + (2 << 20), CUDA_R_16BF, 96, 9216, 8, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaStreamSynchronize(s);
  };
  struct Warm { std::thread t[3]; void join() { for (auto& x : t) if (x.joinable()) x.join(); } ~Warm() { join(); } } cublasWarm;
  for (int part = 0; part < (ccMajor() >= 8 ? 3 : 2); ++part) cublasWarm.t[part] = std::thread(warm, part);      // (the third is bf16's: Ampere on)
  auto tCtx = std::chrono::steady_clock::now();
  const bool serverPasses = (passes > 0);
  passes = resolvedDefaultPasses(passes, defaults, parcaeRecycle(), RUN_DEFAULT_PASSES);
  if (savePlm && (mg::WORLD > 1 || !serveDir.empty() || out == "/dev/null")) {
    fprintf(stderr, "--save-plm-embeddings requires one local ESMFold2 job\n");
    return 1;
  }
  Opts o{argv[1], oracle, out, seed, sampler, profile, stepsGiven, passes, options, savePlm, seedGiven, samples, saveEmbeddings, embeddingsOnly, loadPairPath, scoreList};
  // The warm-up runs WHILE the weights go up (0.24 s for 2.9 GB, the GPU otherwise idle): its kernels
  // read a copy still arriving, so its answers are garbage, and everything derived from the weights
  // is forgotten after it. The warm fold needs only the shapes - it loads every kernel module and
  // cuBLAS plan. 6MRR's cold trunk is 128 ms against 39 warm.
  bool warming = !warmShape.empty() && needEsmc && scoreList.empty();   // (--sequence can inject a warm-up)
  // ...and only while there is something to hide behind: an input already written (a sequence featurises in
  // milliseconds, beside ~200 ms of CUDA context) folds now, its own first fold doing what the warm-up would - the
  // warm-up's ~175 ms cost more than the cold kernels it saves (6MRR 0.78 -> 0.74 s command to structure, 5CAJ
  // 1.08 -> 1.01, 1TIM 1.56 -> 1.52, byte-identical). A search or a dictionary fetch still in flight keeps it
  if (warming && waitInput && serveDir.empty() && access((std::string(argv[1]) + "/model.idx").c_str(), R_OK) == 0) warming = false;
  int wt = 0, wa = 0;
  if (warming) {     // (read before the uploads start: leaving with one of their threads running ends the program with an abort - CODEX)
    char past = 0;
    if (sscanf(warmShape.c_str(), "%d,%d%c", &wt, &wa, &past) != 2 || wt < 1 || wa < 1) { cublasWarm.join(); fprintf(stderr, "--warm=T,A\n"); return 1; }
  }
  for (int sgi = 0; sgi < weightSegs; ++sgi) { if (warming) M.uploadAsync(sgi); else M.upload(sgi); }
  cublasWarm.join();     // (beside the upload: both before any fold)
  if (warming) {
    // at most 96 tokens (past fused256MinTokens(), so a large input's kernels are the ones warmed): a warm
    // fold the input's size outlasted the upload it hides behind - 5CAJ's 261 made the fold 0.2 s slower
    if (wt > 96) { wa = std::max(1, (int)((long)wa * 96 / wt)); wt = 96; }
    std::string dir = writeWarmInput(wt, wa);
    int seg = (int)M.segs.size();
    M.load(dir);
    Opts w = o; w.dir = dir; w.oracle = ""; w.sampler.steps = 2;
    foldInput(w, true);
    CK(cudaStreamSynchronize(STREAM));
    forgetEntries(M.unload(seg));
    std::string rm = "rm -rf '" + dir + "'"; if (system(rm.c_str())) {}
    M.waitUploads();
    forgetDerivedWeights();
  }
#if LF_ESMC_ASVD
  if (!asvdPath.empty()) {
    if (!needEsmc || !FAST) {
      fprintf(stderr, "--asvd requires fast fp16 ESM-C path (incompatible with --f32 / --load-pair-embedding)\n");
      return 1;
    }
    if (towerFp8Possible()) {
      fprintf(stderr, "--asvd requires --no-fp8 on FP8-capable GPUs (TOWER_FP8 path bypasses half projections)\n");
      return 1;
    }
    if (!esmc_asvd::load(asvdPath)) {
      fprintf(stderr, "--asvd failed to load bundle: %s\n", asvdPath.c_str());
      return 1;
    }
  }
#endif
  // --fast (every fold the standalone and the worker run): the modules' large scratch shared between them (af3/src/
  // common.cuh, SHARED SCRATCH), proved by scribbled folds bit-identical to the unshared build; a family live around
  // another's turns never shares with it, each pair a fold that moved: the diffusion conditioning around its
  // transition's. Not shared: the f16 pair (ef2.), the language model's buffers, the trunk's own (trunk.: live across
  // its blocks - shared, a crash) and the shim's (shim.tokens, read by the streamed z_init in the trunk - shared, an
  // illegal address across 2 GPUs). The reference path (no --fast) shares nothing: unproved
  if (FAST) {
    SHARED_FAMILIES = { "ftr.", "ftri.", "cf.", "tri.", "trib.", "tr.", "dtr.", "msa.", "dc.", "dn.", "dg.", "zi.",
                        "embed.", "atom.", "tb." };
    // (and the denoiser's dn.q and dn.a around its atom and token blocks, the inputs embedder's embed.x around its atom
    // blocks: only a very large input makes them big enough to be shared)
    // (and the step's conditioning - dc.*, dtr.* - runs on a SECOND STREAM beside the atom encoder - dn.*, atom.*
    // (diffusion.cuh, denoiseAtLevel): two families live at once never share a slot. dtr.ab passes 32 MB from ~2,700 residues)
    SHARED_NESTED = { { "dc.", "dtr." }, { "dn.", "atom." }, { "dn.", "tb." }, { "embed.", "atom." },
                      { "dc.", "dn." }, { "dc.", "atom." }, { "dtr.", "dn." }, { "dtr.", "atom." },
                      { "ftri.", "tri." } };
  }
  // --fast: the folding network's f16 mirrors made now (the tower is int8 codes, expanded a GEMM at a time)
  if (FAST) Wh("f/blocks/0/pairTransition/transition1");
  if (profile) {          // (--profile: the start-up's times too)
    auto now = std::chrono::steady_clock::now();
    printf("context %.0f ms, weights up%s %.0f ms\n", std::chrono::duration<double, std::milli>(tCtx - tStart).count(),
           warming ? " and warm-up" : "", std::chrono::duration<double, std::milli>(now - tCtx).count());
  }
  if (!serveDir.empty()) {
    // (the input argument is unused: each job names its own) - the job's flags, a fold's own settings as a cold fold
    // takes them: --out, --seed, --steps, --samples, --passes, the sampler's, --frames, --inputs-window, --profile, and the
    // precision where it is the server's, each job from the server's own. 🔴 ANY OTHER FLAG IS REFUSED BY NAME: this
    // loop had no else, and a flag it did not know folded as though it were not there
    // Measure before any job can park the tower. Temporary savings must not
    // move the following fold across the shortPair precision threshold.
    const size_t residentRoom = shortPairRoomHere();
    o.options.confidenceSeen = false;  // Each request can override the server default once.
    const int window0 = INPUTS_HALF_WINDOW; const std::string draw0 = EF2_MSA_DRAW;
    serveJobs(serveDir, "ef2", [&](const std::string& input, const std::vector<std::string>& flags) {
      Opts j = o; j.dir = input; j.out = "fold.pdb"; FRAMES_DIR.clear(); INPUTS_HALF_WINDOW = window0; EF2_MSA_DRAW = draw0;
      bool jobDefaults = false, jobPasses = false;
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) {
          if (f.size() == 6) { fprintf(stderr, "--out requires a path\n"); return 1; }
          j.out = f.substr(6);
        }
        else if (!f.compare(0, 7, "--seed=")) { if (!lf::seedFlag(f.c_str() + 7, j.seed)) return 1; j.seedGiven = true; }
        else if (!f.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", f.c_str() + 8, j.sampler.steps, 1, 100000)) return 1; j.stepsGiven = true; }
        else if (!f.compare(0, 10, "--samples=")) { if (!samplesFlag(f.c_str() + 10, j.samples)) return 1; }
        else if (f == "--defaults") jobDefaults = true;
        else if (!f.compare(0, 9, "--passes=")) {
          if (!lf::intFlag("--passes", f.c_str() + 9, j.passes, 1, 1000)) return 1;
          jobPasses = true;
        }
        else if (int r = j.options.flag(f)) { if (r < 0) return 1; }
        else if (int r = samplerFlag(f.c_str(), j.sampler)) { if (r < 0) return 1; }
        else if (!f.compare(0, 9, "--frames=")) {
          if (f.size() == 9) { fprintf(stderr, "--frames requires a directory\n"); return 1; }
          FRAMES_DIR = f.substr(9);
        }
        else if (int r = inputsWindowFlag(f.c_str())) { if (r < 0) return 1; }
        else if (int r = msaDrawFlag(f.c_str())) { if (r < 0) return 1; }
        else if (f == "--save-embeddings") j.saveEmbeddings = true;
        else if (f == "--embeddings-only") { j.saveEmbeddings = true; j.embeddingsOnly = true; }
        else if (!f.compare(0, 22, "--load-pair-embedding=")) {
          if (f.size() == 22) { fprintf(stderr, "--load-pair-embedding requires a path\n"); return 1; }
          j.loadPairPath = f.substr(22);
        }
        else if (f == "--profile") j.profile = true;
        else if (int p = jobPrecisionFlag(f, !FAST)) { if (p < 0) return 1; }   // (--f32 as the server's; common.cuh)
        else {
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --seed, --steps, --samples, "
                          "--passes, --defaults, --msa-draw, inference and sampler options, --frames, --inputs-window, --save-embeddings, --embeddings-only, "
                          "--load-pair-embedding, --profile); the rest are the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      if (jobDefaults && !jobPasses && !serverPasses) j.passes = resolvedDefaultPasses(0, true, parcaeRecycle(), RUN_DEFAULT_PASSES);
      if (!j.loadPairPath.empty() && (j.saveEmbeddings || j.embeddingsOnly)) { fprintf(stderr, "--load-pair-embedding cannot be combined with --save-embeddings or --embeddings-only\n"); return 1; }
      if (j.saveEmbeddings && (!FRAMES_DIR.empty() || outStem(j.out) == "/dev/null")) { fprintf(stderr, "embedding export requires an output prefix and no --frames\n"); return 1; }
      if (j.embeddingsOnly && j.options.confidenceMode != lf::ConfidenceMode::Full) {
        fprintf(stderr, "--confidence excludes --embeddings-only and --oracle. --confidence=none requires one GPU and excludes --confidence-arrays\n");
        return 1;
      }
      if (j.embeddingsOnly && (j.options.distogram || j.options.distogramProbs || j.options.scores || j.samples != 1)) {
        fprintf(stderr, "--embeddings-only stops before the distogram and the confidence head and takes one sample\n"); return 1;
      }
      if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
      int seg = (int)M.segs.size();
      int code = 1;
      try {
        { std::string err; if (!M.tryLoad(input, err)) lfFailJob(err); }   // (a job's input it cannot read: the job ends and the server stays up - #196 wired writeCif, not this load)
        loadChainNames(input);   // (the job's chain ids, which the output files name chains by: structure.h)
        size_t inputBytes = 0;
        for (size_t i = seg; i < M.segs.size(); ++i) inputBytes += M.segs[i].deviceBytes;
        const size_t limit = residentRoom > inputBytes ? residentRoom - inputBytes : 1;
        code = foldInput(j, false, limit);
      } catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaStreamSynchronize(STREAM));
      if (code) {
        PAIR16 = false; SLOT_CAPTURED.clear();
        DN_PART = 0; SCRATCH_NS = nullptr; SCRATCH_TALLY = nullptr;
        releaseScratch();
#if LF_EF2_MSA_KEEP_ZPLANE && defined(LF_EF2_MAIN_TU)
        tri90::invalidateZeroPlane();
#if LF_EF2_OUTIN16
        tri90::invalidateZeroPlane16();
#endif
#endif
      }
      forgetEntries(M.unload(seg));
      return code;
    }, lf::standalone::OWN_QUEUE == serveDir);
    finish(0);
  }
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = std::string(argv[1]) + "/model.idx", failed = std::string(argv[1]) + "/model.failed";
    for (int k = 0;; ++k) {
      const bool ended = waitForever && lf::standalone::inputMade();     // (asked first: standalone_api.h)
      if (access(idx.c_str(), R_OK) == 0) break;
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "ef2: the input's export failed\n"); return 1; }
      if (ended) { fprintf(stderr, "ef2: the input %s was removed before it was read\n", idx.c_str()); return 1; }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
      usleep(1000);
    }
  }
  M.load(argv[1]); loadChainNames(argv[1]);   // (the job's chain ids, which the output files name chains by: structure.h)
  if (!oracle.empty()) M.load(oracle);
  printf("loaded in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count());
  // Let the standalone frontend clean up its staging directory on a failed write.
  if (!scoreList.empty() || stagedOutput(o.options.confidenceMode)) lfdone::failThrows = true;
  int rc = foldInput(o, false);
  if (DETACH && rc == 0) { printf("ef2: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return rc;
}

// `esmfold2 --job=<job.json> --out=<pdb>` (any first argument that is a flag): the whole protocol in this one process -
// the weights fetched, the input featurised in-process while the device starts, the fold (cpp/featurise/standalone.h);
// `esmfold2 <featurised dir> ...` and `esmfold2 - --serve=<dir>` as before
#if LF_KSHARD == 0
int main(int argc, char** argv) {
  if (!rescore::validRequest(argc, argv)) return 1;
  processSettings(argc, argv, true, true);      // (the process's own flags, out of argv - before the ranks fork: common.cuh)
  {
    const int world = mg::gpusArg(argc, argv);   // --gpus=N|all: the trunk across several GPUs (before any CUDA call)
    if (world > 1 && proc().f32) { fprintf(stderr, "--f32 runs on one GPU: leave out --gpus\n"); return 1; }
    if (world > 1)
      for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--embeddings-only") || !strncmp(argv[i], "--serve", 7) || !strncmp(argv[i], "--warm", 6) ||
            !strncmp(argv[i], "--frames", 8) || !strcmp(argv[i], "--save-embeddings") ||
            !strcmp(argv[i], "--save-plm-embeddings") || !strncmp(argv[i], "--load-", 7)) {
          fprintf(stderr, "several GPUs fold one job at a time: no %s\n", argv[i]); return 1;
        }
    mg::launch(world);
  }
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) {
    lf::standalone::CONFIDENCE_OUTPUT = true;
    int rc = lf::standalone::main("ef2", argc, argv, foldMain);
    for (int i = 1; i < argc; ++i)
      if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { inferenceHelp(); break; }
    return rc;
  }
  return foldMain(argc, argv);
}
#endif
#endif  // (!LF_EF2_HEADS_HOST)
#endif  // (!LF_EF2_TRUNK_HOST)
#endif  // (the device pass of the driver)
