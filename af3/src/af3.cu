#ifndef LF_KSHARD
#define LF_KSHARD 0           // (kshard.h: the heavy kernels compile in kshardN_tu.cu)
#endif
#if defined(__CUDA_ARCH__) && LF_KSHARD == 0
// Nothing for the device compiler: every kernel launched here stands in a part or in a *_tu.cu (LF_ZERO_PART, below).
#else
#ifndef LF_DIFF_OWNER
#define LF_DIFF_OWNER 0       // (kshard7_tu.cu owns the LF_OWN_DIFF kernels and LF_DT_OFF)
#endif
#define LF_ZERO_PART 6         // (kshard.h: the kernels of part 0 compile in kshard6_tu.cu)
#define LF_AF3_EXTRA_PARTS 1   // (kshard.h: kshard11_tu.cu and kshard12_tu.cu take AF3's heaviest kernel families)
#if LF_KSHARD == 0 && !defined(LF_HOST_UNIT)     // (host_once.h: which driver file this is)
#if defined(LF_AF3_HEADS_SPLIT) && LF_AF3_HEADS_SPLIT
#define LF_HOST_UNIT 1
#else
#define LF_HOST_UNIT 3
#endif
#endif
#define LF_AF3_MAIN_TU 1       // (the Hopper kernels of the *_tu.cu units declared here, not compiled again)
#define LF_FLASH90_LINKED 1    // (flash90's units linked in: flash90.cuh launches theirs)
#define LF_DIFFUSION_TU_SPLIT 1
#ifndef LF_PV_PHASE_TRACE
#define LF_PV_PHASE_TRACE 0
#endif
#ifndef LF_PV_STAGE_RETRY
#define LF_PV_STAGE_RETRY 1
#endif
// Keep the original stage-retry mode available. Set to 0 to check only
// after a sampler batch, preserving overlap between confidence samples.
#ifndef LF_PV_CONF_RETRY
#define LF_PV_CONF_RETRY 0
#endif
// AlphaFold 3 in CUDA - the driver.
//
//   af3 <data-dir> --weights=<dir> --family=<model> [--out=fold.pdb] ...
//
// Reads <data-dir>/model.{idx,bin} (cpp/featurise/af3-featurise) and folds it on its one precision path (--f32, the
// float32 reference, for the gates and oracles); a seam the input carries an oracle for is checked on the way.
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../cpp/featurise/run_flags.h"
#include <dirent.h>
#include <future>
#include <optional>
// lnRowsToShared's vector loads down to 2-wide rows (AF3's 128-channel pair: K = 4) only where an SM's shared memory seats
// the fused pair kernels four blocks deep (LF_SM_SMEM >= 164 KB: an A100, a Hopper part), which hides their latency -
// AF3's trunk at 988 tokens 4,752 -> 4,694 ms on an A100; on a 100 KB SM, where two blocks seat, they stalled on
// global loads (long-scoreboard 1.2 -> 3.4 a warp-issue) and cost the same trunk 5% (RTX PRO 6000: 2,750 -> 2,896 ms)
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "trunk.cuh"
#if LF_KSHARD == 0
#include "trunk_driver.h"      // (the trunk's host code compiles in trunk_driver_tu.cu)
#endif
#include "trim16_mode.h"
#include "atom.cuh"
// A part with an explicit list needs no launches from foldMain. Parts 1-5
// already have their kernels after atom.cuh. Part 6 owns the remaining heads.
#if !LF_KSHARD_EXPLICIT || LF_KSHARD == 0 || LF_KSHARD == 6
#include "diffusion_driver.h"
#include "difflse16.h"
#include "frames.cuh"
#include "matrixjson.cuh"
#include "sampler_shared.cuh"
#include "sample_batches.h"
#include "sampler_io.cuh"
#include "../../cpp/af3/src/scores.cuh"
#include "scoresfast.cuh"
#include "confidence.cuh"
#include "affinity.cuh"
#include "structural.cuh"
#endif
#if !defined(LF_AF3_HEADS_TU) && (!LF_KSHARD_EXPLICIT || LF_KSHARD == 0)
#include "heads_driver.h"
#include "bundle_driver.h"   // the weight walk compiles in bundle_driver_tu.cu
#include "profile.cuh"
#include "ofold_driver.h"
#if LF_PARK_ESM2 == 2
#include "park_esm2_policy.h"
#endif

#if LF_KSHARD == 0
namespace ofo {
bool graphsEnabled() { return GRAPHS; }
}  // namespace ofo
#endif

// --samples, --seed and --seeds: read strictly, as every port reads them (cpp/featurise/run_flags.h)
using lf::samplesFlag;
using lf::seedFlag;
using lf::seedsFlag;

// Duplicate seeds map to the same <stem>_seed<sd>_sample<sk> output path (and write it concurrently).
static bool findDuplicateSeed(const std::vector<uint64_t>& seeds, uint64_t& dup) {
  std::set<uint64_t> seen;
  for (uint64_t s : seeds) if (!seen.insert(s).second) { dup = s; return true; }
  return false;
}
static bool uniqueSeedsFlag(const char* arg, std::vector<uint64_t>& seeds) {
  std::vector<uint64_t> parsed;
  if (!seedsFlag(arg, parsed)) return false;
  uint64_t dup = 0;
  if (findDuplicateSeed(parsed, dup)) {
    fprintf(stderr, "--seeds requires distinct values (duplicate seed %llu)\n", (unsigned long long)dup);
    return false;
  }
  seeds = std::move(parsed);
  return true;
}

// Whether the fold's pair stays bf16 PAST the trunk too (af3.cu's TRUNK_PAIR16): on a card short of room, where
// every reader after the trunk takes bf16 rows - the distogram's contacts, the streamed diffusion preparation and the
// confidence head - so the f32 pair is never made. Not for OpenDDE (its expander reads f32). foldFits sizes a
// fold by it.
// keep16: kept bf16 for speed wherever the model allows it, short of room or not (--fast where the tcgen05 pair kernels
// run; widening it there was an arm, removed in 6809482): the trunk's last pair is bf16 values already, so widening it bought only the confidence
// head's f32 kernels (2048 tokens 13.00 -> 12.84 s a fold, pTM / pLDDT the same to 1e-3)
inline bool pairStays16(int n, int C, bool fast, bool keep16) {
  size_t pairs = (size_t)n * n;
  Trunk probe{}; probe.n = n; probe.C = C;
#if LF_STRUCTURAL_FAST && !LF_PAIR_FP16
  const bool structural = M.flag("trunk.dialect.structuralTokens");
  if (structural && !(LF_DDE_CONF_P16 && bf16Tensor())) return false;
  const char* confChKey = structural ? "ddeConfidence.pairChannels" : "confidence.pairChannels";
  return fast && DIFF_HALF && CONF_HALF && pair16Eligible(probe) &&
         !M.flag("confidence.hf3") &&     // (helixfold3's confidence encoder reads the raw trunk pair, in f32)
         hasW("diffusion.encoder.embedTrunkPairCond") && M.has(confChKey) && (int)M.meta(confChKey) == C &&
         ((ccMajor() == 8 && shortPair(pairs, C) && shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))) ||
          keep16 || (shortPair(pairs, C) &&
                     shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))));
#else
  return fast && DIFF_HALF && CONF_HALF && pair16Eligible(probe) && !M.flag("trunk.dialect.structuralTokens") &&
         !M.flag("confidence.hf3") &&     // (helixfold3's confidence encoder reads the raw trunk pair, in f32)
         hasW("diffusion.encoder.embedTrunkPairCond") && (int)M.meta("confidence.pairChannels") == C &&
         // (Ampere and Ada ask the room first, though keep16 answers: a fold's room is measured at its first ask, and asked
         // after the inputs are up, Mol-1 at 1,000 tokens on 40 GB read 29.8 GB for 36.8 and took the short-of-room paths)
         ((ccMajor() == 8 && shortPair(pairs, C) && shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))) ||
          keep16 || (shortPair(pairs, C) &&
                     shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))));
#endif
}

// several GPUs on a sharded pair, at the trunk's or the sampler's end: every rank's rows onto rank 0 into a whole bf16
// pair, every shared buffer given back (collectively), the other ranks gone; rank 0 folds on alone
static void pairOntoRank0(Trunk& t) {
  const size_t row = (size_t)t.n * t.C * 2;
  releaseScratch();                  // (what the trunk or the sampler held: the whole pair is rank 0's largest tensor)
  float* whole = mg::RANK == 0 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)t.n * t.n * t.C)) : nullptr;
  mg::fence();
  if (mg::RANK == 0)
    for (int r = 0; r < mg::WORLD; ++r) {
      int lo, hi; sh::rowsOf(t.n, r, lo, hi); const int rn = sh::storedRows(t.n, r);
      if (rn) CK(cudaMemcpyAsync((char*)whole + (size_t)lo * row, t.zS->peer[r], (size_t)rn * row, cudaMemcpyDefault, STREAM));
    }
  mg::fence();
  mg::release({ "" }, mg::FINAL);   // (every shared buffer: rank 0's pair is whole and its own now, the others leave)
  if (mg::RANK != 0) mg::leave();
  mg::finish();
  mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
  t.pair = whole; t.shardLo = -1; t.shardRows = 0; t.zS = t.zTS = nullptr; t.msa = nullptr; t.inPlaceRecycle = true;
  sh::DLO = -1; sh::DROWS = 0;
}

// OpenDDE folds past its trunk on its structural tokens, ~2 a residue, and that is the fold's peak, so it is asked
// too, before the trunk runs (twice: before the atom encoder, where a probe far past the card must be refused rather
// than run out, and before the trunk, with what the encoder left free). The trunk's own pair is not counted: short of
// room it waits in host memory from the expander to the confidence head (structural.cuh), read by nothing between.
// What the structural stage needs beyond what is in use here - its pair, the refiner triangle's b, the diffusion's
// conditioning at the least the levers allow - measured as the smallest --memory a fold completes in, with this check
// off, OpenDDE-v2 (512 channels) on CASP17, 2026-12-08. With the structural pair in f32 (the --f32 path): 9yw4 (836
// residues, 1,620 structural tokens) 17-18 GB, 11ag (1,036, 2,072) 23-24 - ~7.0 bytes a channel a structural pair over
// an 8.1 GB base, 7.5 here. With it in bf16 (the fast path, structural.cuh): 9yw4 15-16, 11ag 18-19, 9oef (1,446,
// 2,776) 28-29, which runs out in the refiner's triangle - ~5.2 bytes, 5.5 here. It was 10.7 with the trunk's pairs on
// top while the confidence head ran on the structural tokens (an f32 copy of their pair, 1,728 residues out of a 40 GB
// A100 in dc.pair, 2026-12-01): that refused OpenDDE-v2's CASP17 9yrq and 9yrb (2,234 and 2,224 residues) on a 96 GB
// card, which fit
static bool openddeFits(int tokens, bool fast) {
  if (M.flag("trunk.dialect.structuralTokens") && M.has("sbatch.tokens")) {
    const int ns = (int)M.meta("sbatch.tokens");
    const double C = M.meta("trunk.embedder.pairChannels");
    size_t f, t; deviceMemInfo(&f, &t);
    for (auto& [name, slot] : SCRATCH) f += slot.second;
    const double pairs = (fast ? 5.5 : 7.5) * C * (double)ns * ns, spare = (double)spareKept(t, 20);
    if (pairs + spare > (double)f) {
      const int most = (double)f > spare ? (int)(tokens * std::sqrt(((double)f - spare) / pairs)) : 0;
      fprintf(stderr, "%d tokens do not fit this card: OpenDDE folds them on %d structural tokens, which needs ~%.1f GB "
              "and %.1f GB is free - it folds up to ~%d tokens\n", tokens, ns, (pairs + spare) / 1e9, f / 1e9, most);
      return false;
    }
  }
  return true;
}

// --msa-draw=slot|pass: which alignment rows a trunk pass reads (trunk.cuh MSA_DRAW) - the slot draw, every fold's
// default, or AlphaFold 3's own draw, which leaves a chain with few homologs beside deep ones out of most passes
static bool msaDrawFlag(const std::string& v) {
  if (v != "slot" && v != "pass") { fprintf(stderr, "--msa-draw=%s: slot (the default) or pass (AlphaFold 3's own)\n", v.c_str()); return false; }
  MSA_DRAW = v;
  return true;
}

// --defaults: cpp/featurise/run_defaults.h - each model's own package's recycles, samples and steps where unset, and
// chai-1's second-order sampler
static bool applyRunDefaults(const std::string& family, bool setR, bool setS, bool setSteps, int& recycles, int& samples, int& steps) {
  lf::RunDefaults d;
  const std::string name = family.empty() ? "" : af3bundle::dialectName(family);
  if (!lf::nativeRunSettings(name, d)) {
    fprintf(stderr, "--defaults: no run settings recorded for %s (%s) - set --recycles, --samples and --steps\n",
            name.empty() ? "a fold with no --family" : name.c_str(), lf::nativeRunFamilies());
    return false;
  }
  if (!setR) recycles = d.recycles;
  if (!setS) samples = d.samples;
  if (!setSteps) steps = d.steps;
  if (d.secondOrder) CHAI_SECOND_ORDER = true;     // chai-1: chai-lab's sampler is second order (two calls a step)
  return true;
}

// --native-sampler: each model's own upstream diffusion sampler and per-pass MSA draw where the command did not set
// them explicitly - Euler on Karras (--update=euler --schedule=karras), AlphaFold 3's own MSA draw (--msa-draw=pass),
// and Chai-1's two-call second-order step (--chai-second-order).
static void applyNativeSampler(const std::string& family, bool setUpdate, bool setSchedule, bool setMsaDraw,
                               DiffusionOptions& diffusion) {
  if (!setUpdate) { diffusion.exponential = false; diffusion.multistep = false; }
  if (!setSchedule) { diffusion.geometric = false; diffusion.scheduleGiven = true; }
  if (!setMsaDraw) MSA_DRAW = "pass";
  const std::string name = family.empty() ? "" : af3bundle::dialectName(family);
  if (name == "chai1") CHAI_SECOND_ORDER = true;
}

static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: af3 <data-dir> --weights=<dir> --family=<model> [--out=fold.pdb]\n"); return 1; }
  for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--family=ofold")) return ofo::ofoldMain(argc, argv);
  // the big-input paths when 18x the f32 pair does not fit the room (common.cuh, shortPair)
  SHORT_PAIR_TIMES = 18;
  const int launchWorld = mg::WORLD;   // (a sharded fold drops to one GPU at its end)
  // a fixed amount kept spare beside a whole form, not a fraction of the card (common.cuh, MEM_RESERVE)
  MEM_RESERVE = (size_t)1 << 30;
  // The trunk's large scratch (common.cuh, SHARED SCRATCH). Earlier scribbled folds matched the unshared build
  // on one GPU and sharded, including big inputs, Boltz-2, MSA and templates. Coverage varies by family.
  // For a new family, check nesting and run the paths that use it. Confirm it takes a slot with LF_SCRIBBLE_LOG=1.
  // Compare LF_SCRATCH_PROOF=1 and 2 and the shipping build against mode 0, cold and served (see dev/af2.md).
  SHARED_FAMILIES = { "tri.", "grid.", "tr.", "msaatt.", "opm.", "st.", "emb.", "p16.", "tmpl.", "gopm.", "pw." };
  // (chai-1's MSA transition runs inside its weighted averaging, which holds msaatt.ln across it: trunk.cuh msaAttention;
  // and msaBlock takes msaatt.ln and opm.ln in ONE LayerNorm before the outer product mean, so msaatt.ln is held across
  // the whole OPM - sharing a slot with opm.*, as it did past 32 MB (AF3, 5CAJ with 1,024 rows), the OPM wrote over the
  // attention's input and the fold's pLDDT fell 95.25 -> 84.69 with its coordinates nearly unmoved)
  SHARED_NESTED = { { "tmpl.", "tri." }, { "tmpl.", "grid." }, { "tmpl.", "tr." }, { "tmpl.", "p16." }, { "emb.", "p16." },
                    { "msaatt.", "tr." }, { "msaatt.", "opm." }, { "st.", "tr." } };
  // The dialect sets the per-pass limit (Boltz-2 permits 16,384 rows). The input can ask for fewer.
  int msaCap = 1024;            // (a family's own where its dialect says: msaDepth, set once the input is read)
  bool fast = false, profile = false; int steps = 200, recycles = 3, samples = 1; double recycleTolerance = 0;   // 3 recycles: the page's default
  DiffusionOptions diffusion;     // --schedule=geometric, --update=exponential, --no-churn (sampler.cuh)
  // --af3-defaults: AlphaFold 3's own run_alphafold.py settings - 10 recycles (11 trunk passes) and
  // 5 diffusion samples - where the command does not set them; the plain defaults are the page's
  bool embeddingsOnly = false, pairFp32 = false;
  bool confidenceSeen = false;
  lf::ConfidenceMode confidenceMode = lf::ConfidenceMode::Full;
  bool af3Defaults = false, modelDefaults = false, nativeSampler = false, saveEmbeddings = false, saveDistogram = false;
  bool saveInterchainEmbeddings = false, saveInterchainDistogram = false;
  std::string loadPairPath, loadSinglePath;
  uint64_t seed = 42; std::string out = "fold.pdb", bundleDir, family, framesDir, esmBundle;
  std::vector<uint64_t> seedsArg;
  bool savePlm = false;
  bool waitInput = false;   // start up (CUDA, the weights on the device) while the input is still being exported
  bool waitForever = false; // ...for as long as it takes: --wait-input=0, which the standalone mode passes - its featuriser
                            // is a thread of this process that always ends in model.idx or model.failed, and an MMseqs2
                            // queue can outlast any timeout
  double memoryGB = 0;
  std::string serveDir;     // --serve=DIR: stay up, the weights resident, folding each job dropped in DIR
  bool fastAffinity = false;
  std::string affinityChain; // --affinity=<chain>: boltz2's affinity head for that ligand, after a second pass (Boltz's)
  // one precision path; --f32 is the float32 reference the oracles hold to 1e-6, for the gates (processSettings:
  // --fast is retired; --exact is --f32's old name)
  { bool f32 = false;
    for (int i = 2; i < argc; ++i) f32 |= !strcmp(argv[i], "--f32");
    if (!f32) fast = DIFF_HALF = ATOM_HALF = CONF_HALF = F32_TF32 = true; }
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--f32")) {}   // (above)
    else if (!strcmp(argv[i], "--stages")) STAGES = true;
    else if (!strcmp(argv[i], "--fold")) {}    // (accepted: every fold folds - the worker, the gates and the standalone pass it)
    else if (!strcmp(argv[i], "--profile")) profile = true;
    else if (!strcmp(argv[i], "--chai-second-order")) CHAI_SECOND_ORDER = true;     // chai-lab's two calls a step
    else if (!strncmp(argv[i], "--steps=", 8)) { if (!lf::intFlag("--steps", argv[i] + 8, steps, 1, 100000)) return 1; }
    else if (!strncmp(argv[i], "--recycles=", 11)) { if (!lf::intFlag("--recycles", argv[i] + 11, recycles, 0, 1000)) return 1; }
    else if (!strncmp(argv[i], "--memory=", 9)) { if (!lf::doubleFlag("--memory", argv[i] + 9, memoryGB, 0)) return 1; }   // GB this process may hold (common.cuh, memBudget)
    else if (!strncmp(argv[i], "--recycle-tolerance=", 20)) { if (!lf::doubleFlag("--recycle-tolerance", argv[i] + 20, recycleTolerance, 0)) return 1; }   // angstroms; 0 off
    else if (!strncmp(argv[i], "--samples=", 10)) { if (!samplesFlag(argv[i] + 10, samples)) return 1; }
    else if (!strcmp(argv[i], "--af3-defaults")) af3Defaults = true;
    else if (!strcmp(argv[i], "--defaults")) modelDefaults = true;   // the model's own package's (nativeRunSettings)
    else if (!strcmp(argv[i], "--native-sampler")) nativeSampler = true;   // upstream Euler/Karras + pass MSA draw
    else if (!strncmp(argv[i], "--msa-draw=", 11)) { if (!msaDrawFlag(argv[i] + 11)) return 1; }   // slot (default) | pass
    else if (int r = diffusionFlag(argv[i], diffusion)) { if (r < 0) return 1; }                 // --schedule=, --update=, --no-churn (sampler.cuh)
    else if (!strncmp(argv[i], "--sigma-max=", 12)) { if (!lf::doubleFlag("--sigma-max", argv[i] + 12, SAMPLER_SIGMA_MAX, 0)) return 1; }   // where diffusion starts
    else if (!strncmp(argv[i], "--frames=", 9)) {   // each step's prediction, streamed (FrameStreamer)
      if (!argv[i][9]) { fprintf(stderr, "--frames requires a directory\n"); return 1; }
      framesDir = argv[i] + 9;
    }
    else if (!strncmp(argv[i], "--profile-trace=", 16)) {                                                      // one row a launch, with its stream
      if (!argv[i][16]) { fprintf(stderr, "--profile-trace requires a path\n"); return 1; }
      profile = true; prof::tracePath = argv[i] + 16;
    }
    else if (!strcmp(argv[i], "--pair-precision=fp32")) pairFp32 = true;
    else if (!strncmp(argv[i], "--confidence=", 13)) {
      if (!lf::parseFoldConfidence(argv[i] + 13, confidenceMode, confidenceSeen)) return 1;
    }
    else if (!strcmp(argv[i], "--embeddings-only")) embeddingsOnly = true;
    else if (!strcmp(argv[i], "--save-embeddings")) saveEmbeddings = true;
    else if (!strncmp(argv[i], "--load-pair-embedding=", 22)) {
      if (!argv[i][22]) { fprintf(stderr, "--load-pair-embedding requires a path\n"); return 1; }
      loadPairPath = argv[i] + 22;
    }
    else if (!strncmp(argv[i], "--load-single-embedding=", 24)) {
      if (!argv[i][24]) { fprintf(stderr, "--load-single-embedding requires a path\n"); return 1; }
      loadSinglePath = argv[i] + 24;
    }
    else if (!strcmp(argv[i], "--save-distogram")) saveDistogram = true;
    else if (!strcmp(argv[i], "--save-interchain-embeddings")) saveInterchainEmbeddings = true;
    else if (!strcmp(argv[i], "--save-interchain-distogram")) saveInterchainDistogram = true;
    else if (!strcmp(argv[i], "--save-plm-embeddings")) savePlm = true;
    else if (!strncmp(argv[i], "--seed=", 7)) { if (!seedFlag(argv[i] + 7, seed)) return 1; }
    else if (!strncmp(argv[i], "--seeds=", 8)) { if (!uniqueSeedsFlag(argv[i] + 8, seedsArg)) return 1; }
    else if (!strncmp(argv[i], "--out=", 6)) {
      if (!argv[i][6]) { fprintf(stderr, "--out requires a path\n"); return 1; }
      out = argv[i] + 6;
    }
    else if (!strncmp(argv[i], "--weights=", 10)) {                            // af3-any-model's checkpoint, read as it is,
      if (!argv[i][10]) { fprintf(stderr, "--weights requires a directory\n"); return 1; }   // (blank is not the flag left out)
      bundleDir = argv[i] + 10;
    }
    else if (!strncmp(argv[i], "--family=", 9)) {                             // whose bundle it is: its weight walk and dialect
      if (!argv[i][9]) { fprintf(stderr, "--family requires a family\n"); return 1; }   // (blank is not the flag left out)
      family = argv[i] + 9;
    }
    else if (!strncmp(argv[i], "--esm-weights=", 14)) {                        // chai-1's ESM2 3B (af3-any-model's lm/esm2.bin.zst)
      if (!argv[i][14]) { fprintf(stderr, "--esm-weights requires a directory\n"); return 1; }   // (blank is not the flag left out)
      esmBundle = argv[i] + 14;
    }
    else if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;
    else if (!strcmp(argv[i], "--wait-input=0")) { waitInput = true; waitForever = true; }   // (standalone: its own featuriser)
    else if (!strncmp(argv[i], "--serve=", 8)) {
      if (!argv[i][8]) { fprintf(stderr, "--serve requires a directory\n"); return 1; }   // (blank is not the flag left out)
      serveDir = argv[i] + 8;
    }
    else if (!strcmp(argv[i], "--fast-affinity")) fastAffinity = true;
    else if (!strncmp(argv[i], "--affinity=", 11)) {
      if (!argv[i][11]) { fprintf(stderr, "--affinity requires a chain\n"); return 1; }   // (blank is not the flag left out)
      affinityChain = argv[i] + 11;
    }
    else if (!strcmp(argv[i], "--detach-output")) {}                              // (read below)
#if LF_PHYS_GUIDE
    // boltz2's and protenix2's physical guidance, Boltz's physical_guidance_update. The featuriser
    // reads it and exports the guidance tables only when it is given (standalone.h featuriserFlags,
    // af3_export.h), so the fold only has to accept it and pass it along.
    else if (!strcmp(argv[i], "--physical-guidance")) {}
#endif
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }     // (as af2 and ef2 refuse one)
  }
  // --embeddings-only writes the whole arrays, unless the command asked for the pair's inter-chain blocks instead
  if (embeddingsOnly && !saveInterchainEmbeddings) saveEmbeddings = true;
  if ((confidenceMode != lf::ConfidenceMode::Full && embeddingsOnly) ||
      (lf::unscored(confidenceMode) && mg::WORLD > 1)) {
    fprintf(stderr, "--confidence requires diffusion sampling and --confidence=none requires one GPU\n"); return 1;
  }
  if (pairFp32 && !embeddingsOnly) {
    fprintf(stderr, "--pair-precision=fp32 requires --embeddings-only\n"); return 1;
  }
  if (pairFp32 && !serveDir.empty()) {
    fprintf(stderr, "--pair-precision is a job's flag, not the server's\n"); return 1;
  }
  if (savePlm && !serveDir.empty()) {     // (refused here, not by every job the server is handed)
    fprintf(stderr, "--save-plm-embeddings requires one local Chai-1 protein job with its ESM2 tower: not --serve\n"); return 1;
  }
  if (loadPairPath.empty() != loadSinglePath.empty()) {
    fprintf(stderr, "--load-pair-embedding and --load-single-embedding must be given together\n"); return 1;
  }
  if (!loadPairPath.empty() && !serveDir.empty()) {
    fprintf(stderr, "--load-pair-embedding is a job's flag, not the server's\n"); return 1;
  }
  if (!loadPairPath.empty() && (saveEmbeddings || embeddingsOnly || mg::WORLD > 1 || !affinityChain.empty())) {
    fprintf(stderr, "--load-pair-embedding cannot be combined with --save-embeddings, --embeddings-only, --affinity, or multi-GPU\n"); return 1;
  }
  if (embeddingsOnly && !framesDir.empty()) {
    fprintf(stderr, "--embeddings-only requires no frames\n"); return 1;
  }
  if (!framesDir.empty() && !framesDirReady(framesDir)) return 1;
  if (fastAffinity && !serveDir.empty()) {
    fprintf(stderr, "--fast-affinity: a job's flag, not the server's: give it to each job (cf-af3 --server=<dir> --affinity=<chain> --fast-affinity)\n");
    return 1;
  }
  if (fastAffinity && affinityChain.empty()) { fprintf(stderr, "--fast-affinity: needs --affinity=<chain>\n"); return 1; }
  if (!affinityChain.empty()) {
    // Boltz-2's affinity: genuine Boltz-2 runs a second inference over its first prediction's best structure, cropped
    // around the ligand (cpp/featurise/boltz_affinity.h) - featurised again from the flags the input's featurisation
    // recorded beside it (affinity.args)
    const char* why = lf::unscored(confidenceMode) ? "requires confidence ranking"
                    : family != "boltz2" ? "only boltz2 predicts affinity"
                    : !serveDir.empty() ? "a job's flag, not the server's: give it to each job (cf-af3 --server=<dir> --affinity=<chain>)"
                    : embeddingsOnly ? "it folds" : mg::WORLD > 1 ? "on one GPU" : nullptr;
    if (why) { fprintf(stderr, "--affinity: %s\n", why); return 1; }
  }
  if (memoryGB > 0) memBudget((size_t)(memoryGB * 1e9));     // (before the weights: they count)
  auto t0 = std::chrono::steady_clock::now();
  // a batch: `af3 dir1,dir2,... --out=a.pdb,b.pdb` folds each input in this one process, the weights
  // loaded once and every kernel, weight copy and cuBLAS plan warm after the first
  auto splitList = [](const std::string& text) {
    std::vector<std::string> parts; std::string part; std::istringstream in(text);
    while (std::getline(in, part, ',')) if (!part.empty()) parts.push_back(part);
    return parts;
  };
  std::vector<std::string> inputs = splitList(argv[1]), outs = splitList(out);
  if (embeddingsOnly && serveDir.empty()) {
    if (inputs.empty() || outs.size() != inputs.size()) {
      fprintf(stderr, "--embeddings-only needs one output per input\n"); return 1;
    }
    std::set<std::string> bases;
    for (const auto& path : outs) {
      const std::string base = outStem(path);
      if (base == "/dev/null" || !bases.insert(base).second) {
        fprintf(stderr, "--embeddings-only needs unique output paths on disk\n"); return 1;
      }
    }
  }
  if (saveEmbeddings && !embeddingsOnly && serveDir.empty()) {
    for (const auto& path : outs) {
      if (outStem(path) == "/dev/null") {
        fprintf(stderr, "--save-embeddings requires an output path\n"); return 1;
      }
    }
  }
  if (inputs.size() > 1 && outs.size() != inputs.size()) {
    fprintf(stderr, "%zu inputs and %zu --out paths: a batch names one output per input\n", inputs.size(), outs.size()); return 1;
  }
  if (!loadPairPath.empty() && inputs.size() != 1) {
    fprintf(stderr, "--load-pair-embedding takes one input\n"); return 1;
  }
  if (!bundleDir.empty() != !family.empty()) { fprintf(stderr, "--weights and --family go together\n"); return 1; }
  for (const std::string& d : {bundleDir, esmBundle})
    if (!d.empty() && lf::isFloat32ExportOrExit(d)) { fprintf(stderr, "%s is a float32 export: cf-af3 reads af3-any-model's checkpoint\n", d.c_str()); return 1; }
  // (af3-any-model's blobs carry no header naming their model: --family names the dialect, and the binaries and the
  // worker pass the family the blob belongs to)
  if (!bundleDir.empty())                           // the weights read as published, through the family's weight walk
    M.loadBundle(bundleDir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
      return af3bundle::weightLines(family, shapes);
    });
  // (its matrices stay resident as int8 codes and expand a layer at a time: plm/esm2.cuh)
  const int esmSeg = (int)M.segs.size();
  if (!esmBundle.empty()) M.loadBundle(esmBundle, "e", nullptr, "esm2/blocks/");   // (af3-any-model's lm/esm2.bin.zst)
  const bool haveWeights = !bundleDir.empty();
  INPUT_BRINGS_WEIGHTS = !haveWeights;
  bool seedGiven = false;
  for (int i = 2; i < argc; ++i) if (!strncmp(argv[i], "--seed=", 7)) seedGiven = true;
  // (...and on Hopper, whose pair kernels - flash90, gin90, gout90, tin90, tout90, trans90, lnh90 - take a bf16 pair alone)
#ifndef LF_KEEP16_SM12
#define LF_KEEP16_SM12 1
#endif
#ifndef LF_KEEP16_SM8X
#define LF_KEEP16_SM8X 1
#endif
#if LF_KEEP16_SM12 || LF_KEEP16_SM8X
  // (...and on GeForce Blackwell sm_120/sm_121 and Ampere/Ada sm_80..sm_89: each reader past the trunk takes the bf16
  // form - contacts widened from bf16, streamed diffusion conditioning, and the confidence head's blocks under PAIR16,
  // unlocking BF16/INT8/FP8 pairformer kernels + direct pair init + single-track fork.
  // --define=LF_KEEP16_SM8X=0 disables sm_80..sm_89; --define=LF_KEEP16_SM12=0 disables sm_120/121, and the #line
  // below keeps every later __LINE__ (CK's) where it was.)
  const bool keep16 = fast && (ptc::ready() || hopperKernels() ||
      (LF_KEEP16_SM12 && (ccOf() == 120 || ccOf() == 121)) ||
      (LF_KEEP16_SM8X && ccOf() >= 80 && ccOf() <= 89));   // (pairStays16)
#else
  const bool keep16 = fast && (ptc::ready() || hopperKernels());   // (pairStays16)
#endif
#line 284
#if LF_PAIR_FP16
  // (an FP16 pair: the other cards' kernels read bf16, and several stages turn the 16-bit pair on for themselves)
  if (fast && ccMajor() != 8) { fprintf(stderr, "this build stores the pair in FP16 (LF_PAIR_FP16), which only an Ampere or Ada card's kernels read\n"); return 1; }
#endif
  bool cmdSetR = false, cmdSetS = false, cmdSetSteps = false;
  bool cmdSetUpdate = false, cmdSetSchedule = false, cmdSetMsaDraw = false;
  for (int i = 2; i < argc; ++i) {
    cmdSetR |= !strncmp(argv[i], "--recycles=", 11);
    cmdSetS |= !strncmp(argv[i], "--samples=", 10);
    cmdSetSteps |= !strncmp(argv[i], "--steps=", 8);
    cmdSetUpdate |= !strncmp(argv[i], "--update=", 9);
    cmdSetSchedule |= !strncmp(argv[i], "--schedule=", 11) || !strncmp(argv[i], "--schedule-split=", 17);
    cmdSetMsaDraw |= !strncmp(argv[i], "--msa-draw=", 11);
  }
  if (af3Defaults && modelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
  if (af3Defaults || modelDefaults) {
    if (modelDefaults) { if (!applyRunDefaults(family, cmdSetR, cmdSetS, cmdSetSteps, recycles, samples, steps)) return 1; }
    else { if (!cmdSetR) recycles = 10; if (!cmdSetS) samples = 5; }
  }
  if (nativeSampler) applyNativeSampler(family, cmdSetUpdate, cmdSetSchedule, cmdSetMsaDraw, diffusion);
  if (embeddingsOnly && samples != 1) {
    fprintf(stderr, "--embeddings-only requires one sample (use --samples=1 with multi-sample defaults)\n"); return 1;
  }
  const uint64_t seedArg = seed;
  // 🔴 THE SEED A FOLD RUNS WITH, which a served job sets: runInput read `seedArg` - the server's own start-up
  // seed - so every job's --seed was parsed and then ignored, and two folds of one input at two seeds were one
  // fold (2026-10-30: a benchmark's internal check and its "independent" evaluation came out byte-identical)
  uint64_t seedNow = seedArg;
  const auto seedsArg0 = seedsArg;
  std::vector<uint64_t> seedList;
  if (profile) prof::init();
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  { void* ws; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(H, ws, 64 << 20)); }   // graph capture needs it
  // cuBLAS's first GEMM costs ~70 ms (its library loads lazily) and each new kernel family a few
  // more: three threads pay that with a few small GEMMs of the kinds a fold runs, while this one puts
  // the weights on the device. (One thread for all five took 210 ms on an RTX PRO 4000 and this one waited
  // 100 for it: cuBLAS unpacks each family on the CPU, which three threads do at once)
  auto warm = [](int part) {
    if (mg::WORLD > 1) CK(cudaSetDevice(mg::RANK));     // (a new thread starts on GPU 0: every rank left a context there)
    // (whatever could not be made - a card with no room left - skips the warm-up and gives back what was)
    struct Res {
      cublasHandle_t h = nullptr; cudaStream_t s = nullptr; void* buf = nullptr;
      ~Res() { if (buf) cudaFree(buf); if (h) cublasDestroy(h); if (s) cudaStreamDestroy(s); }
    } w;
    if (cublasCreate(&w.h) != CUBLAS_STATUS_SUCCESS || cudaStreamCreateWithFlags(&w.s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&w.buf, (size_t)3 << 20) != cudaSuccess) return;
    cublasHandle_t h = w.h; cudaStream_t s = w.s;
    cublasSetStream(h, s);
    char* b = (char*)w.buf; const float one = 1.f, zero = 0.f;
    if (part == 0)
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 128, &one, b, CUDA_R_16F, 512, b + (1 << 20), CUDA_R_16F, 128, &zero,
                   b + (2 << 20), CUDA_R_16F, 512, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (part == 1) {
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 576, 128, &one, b, CUDA_R_16F, 256, b + (1 << 20), CUDA_R_16F, 128, &zero,
                   b + (2 << 20), CUDA_R_32F, 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, 1, 128, &one, b, CUDA_R_16F, 128, b + (1 << 20), CUDA_R_16F, 128, &zero,
                   b + (2 << 20), CUDA_R_32F, 128, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 256, 128, &one, b, CUDA_R_32F, 512, b + (1 << 20), CUDA_R_32F, 128, &zero,
                   b + (2 << 20), CUDA_R_32F, 512, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (part == 2)      // (bf16: the fused triangle's contraction, Ampere on - a T4 runs the unfused path)
      cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 96, 96, 96, &one, b, CUDA_R_16BF, 96, 9216, b + (1 << 20),
                                 CUDA_R_16BF, 96, 9216, &zero, b + (2 << 20), CUDA_R_16BF, 96, 9216, 8, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaStreamSynchronize(s);
  };
  struct Warm { std::thread t[4]; void join() { for (auto& x : t) if (x.joinable()) x.join(); } ~Warm() { join(); } } cublasWarm;
  for (int part = 0; part < (ccMajor() >= 8 ? 3 : 2); ++part) cublasWarm.t[part] = std::thread(warm, part);      // (the third is bf16's: Ampere on)
#if LF_KSHARD_PRELOAD
  cublasWarm.t[3] = std::thread([] {
    if (mg::WORLD > 1) CK(cudaSetDevice(mg::RANK));
    lfShardLoadAll();
    diffdrv::preload();
  });
#endif
  auto af3CondMatF32 = [](const std::string& name) {
    if (name.compare(0, 34, "diffusion.transformer.superBlocks.") != 0) return false;
    const size_t dot = name.rfind('.');
    if (dot == std::string::npos) return false;
    const std::string leaf = name.substr(dot + 1);
    return leaf == "SingleCondScaleWeights" || leaf == "SingleCondBias" || leaf == "AdaptiveZeroCondWeights" ||
           leaf == "ffwSingleCondScaleWeights" || leaf == "ffwSingleCondBias" || leaf == "ffwAdaptiveZeroCondWeights";
  };
  auto af3DropF32 = [&](const std::string& name, bool singleTransF32, bool condFolded) {
    if (name.compare(0, 34, "diffusion.transformer.superBlocks.") == 0) {
      if (name.find(".blocks.") == std::string::npos) return false;
      const size_t dot = name.rfind('.');
      if (dot == std::string::npos) return false;
      const std::string leaf = name.substr(dot + 1);
      if (leaf == "qProjection" || leaf == "kProjection" || leaf == "vProjection" || leaf == "gatingQuery" ||
          leaf == "Transition2" || leaf == "ffwTransition1" || leaf == "ffwAToB" || leaf == "ffwTransition2")
        return true;
      return condFolded && af3CondMatF32(name);
    }
    const bool msaBlk = name.compare(0, 16, "trunk.msaBlocks.") == 0;
    const bool stackBlk = msaBlk ||
        name.compare(0, 23, "trunk.pairformerBlocks.") == 0 ||
        name.compare(0, 22, "trunk.pairMixerBlocks.") == 0 ||
        name.compare(0, 18, "confidence.blocks.") == 0 ||
        name.compare(0, 21, "ddeConfidence.blocks.") == 0;
    if (!stackBlk) return false;
    const size_t dot = name.rfind('.');
    if (dot == std::string::npos || dot == 0) return false;
    const size_t prev = name.rfind('.', dot - 1);
    if (prev == std::string::npos) return false;
    const std::string mod = name.substr(prev + 1, dot - prev - 1), leaf = name.substr(dot + 1);
    if (mod == "singleAttention")
      return leaf == "qProjection" || leaf == "kProjection" || leaf == "vProjection" ||
             leaf == "gatingQuery" || leaf == "outputProjection";
    if (mod == "singleTransition" || (msaBlk && mod == "msaTransition")) {
      if (mod == "singleTransition" && singleTransF32) return false;
      // glu90::upDown16Float reads W1 via Wh but converts W2 from W to bf16.
      // Rows vary by job (S*n for the MSA, n for the single), including under --serve.
      if (leaf == "transition2" && hopperKernels() && !fp8Asked90()) return false;
      if (msaBlk && mod == "msaTransition" && leaf == "transition2" &&
          LF_MSA_BF16 && !LF_PAIR_FP16 && !hopperKernels() && bf16Kernels() && (ccOf() == 80 || ccOf() == 86)) return false;
      return leaf == "transition1" || leaf == "transition2";
    }
    if (mod == "pairTransition")
      return leaf == "transition1";
    if (mod == "pairAttention1" || mod == "pairAttention2")
      return leaf == "qProjection" || leaf == "kProjection" || leaf == "vProjection" || leaf == "gatingQuery";
    if (mod == "triangleMultiplicationOutgoing" || mod == "triangleMultiplicationIncoming")
      return leaf == "projection" || leaf == "gate" || leaf == "gatingLinear" || leaf == "outputProjection";
    return false;
  };
  Trunk t{};
  // Pre-folded condition weights survive the tight-job reset even if replacing
  // the float segment was skipped. Rebuild the same half mirror in that case.
  std::function<bool(const std::string&)> skipWarmHalf;
  if (haveWeights) {
    M.upload(0);
    // This choice changes the resident weights. Use the process settings, before any job or capture.
    const bool fine256 = LF_LIVE_UNITS_256_GRAN && launchWorld == 1 && fast && !proc().f32 &&
                         proc().approx == 2 && !sparseAllowed() && !jobUses8Bit() && !family.empty() &&   // (8 bits: not scored)
                         af3bundle::dialectName(family) == std::string("protenix2") && hopperKernels();
    live::compactTransitions(0, !fast, fine256);
    live::orderPlanes(0, !fast);
#if LF_DEAD_QK_HEADS
    deadqk::orderHeads(0, !fast);
    if (!deadqk::HEAD_INFO.empty()) (void)fl90::pvOvfDev();
#endif
#if LF_BILINEAR_QK_D32_ANY
    // Hopper rewrites resident projections before the zero scan and half mirrors.
    // SM12 keeps separate factors so a mixed batch can choose per job.
    live::BILINEAR_QK_D32.clear();
    const bool qk32Want16 = (LF_BILINEAR_QK_D32 != 0) && !fp8Asked90() && !(tri90::smCount() & 1);
    const bool qk32Want8  = (LF_BILINEAR_QK_D32_8 != 0) && fp8Asked90();
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
    live::CHAI_QK32.clear();
    const bool qk32Sm12 = (LF_BILINEAR_QK_D32_8 != 0) && (ccOf() == 120 || ccOf() == 121) && fp8Tensor() &&
                          (!LF_CHAI_QK32_SM12_AUTO || tri90::smCount() == 188);
#else
    constexpr bool qk32Sm12 = false;
#endif
    if (launchWorld == 1 && fast && !proc().f32 && approxAllowed(2) &&
        ((hopperKernels() && (qk32Want16 || qk32Want8) && tri90::smCount() >= 114) || qk32Sm12) &&
        M.flag("trunk.dialect.chaiAtomStack") &&
        (family.empty() || af3bundle::dialectName(family) == std::string("chai1")))
      live::factorBilinearQkD32(0, !fast, qk32Sm12);
#endif
    scanZeroWeights(0);
    // Drop the f32 device copies of weights read only through their f16 mirror under --fast.
    // Keep f32 when --f32 is active, when Boltz-2's affinity second pass runs in f32, or when a
    // server holds Boltz-2 affinity weights (a future job may ask for --affinity without --fast-affinity).
    const bool canCompact = fast && (affinityChain.empty() || fastAffinity) &&
                            (serveDir.empty() || M.flag("affinity.absent"));
    if (fast) {
      if (canCompact) {
        setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));
        const bool condFolded = diffdrv::foldTransformerCondHalf();
        if (condFolded) skipWarmHalf = af3CondMatF32;
        warmSegmentHalf(0, skipWarmHalf);
        const bool singleTransF32 = M.flag("trunk.dialect.singleTransitionF32");
        // This startup path has no users of derived packs yet. Invalidate any
        // address-keyed entries here, before moving the f32 segment.
        CK(lfDeviceSynchronize());
        for (auto& f : FORGET_HOOKS) f();
        const size_t freed = compactWeights(0, [&](const std::string& k) {
          return af3DropF32(k, singleTransF32, condFolded);
        }, /*optional=*/true);
        if (proc().mem)
          fprintf(stderr, "  compact weights: %.2f GB f32 dropped (%.2f GB f32 kept)\n",
                  freed / 1e9, M.segs[0].deviceBytes / 1e9);
      } else {
        warmSegmentHalf(0);
      }
    }
  }      // now, beside the cuBLAS warm-up (both are needed before any fold)
  auto ownModelName = [&family]() -> std::string {
    return family.empty() ? "" : af3bundle::dialectName(family);
  };
#if LF_TRANS_WIDE_ADA
  // Set this before glu256_80 too. Score each variant under its own name.
  trans_wide_ada::setModel(ownModelName());
#endif
#if LF_GLU256_80
  if (haveWeights && fast) glu256_80::prepare(ownModelName());
#endif
#if LF_BILINEAR_QK_D16 && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) { bilin_qk16::prepareModel(); }
#endif
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) triwa::prepareModel();
#endif
#if LF_TRI8_WIDE_SM89 && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) tri8_sm89::prepareModel();
#endif
#if LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) ti8f_sm89::prepareModel();
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) trans_wide_ada::prepareModel();
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) gridwa::prepareModel();
#endif
  if (!esmBundle.empty()) M.upload(esmSeg);
  cublasWarm.join();
  diffdrv::setupModel(ownModelName(), haveWeights, fast);
#if LF_GRIDIN16_80_ANY
  if (haveWeights && fast) grid16_80::prepareModel();
#endif
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
  if (haveWeights && fast) triin16_reg80::prepareModel();
#endif
  // Boltz-2's affinity pass (--affinity): the first fold's best sample, the pass's best-ipTM sample, and the head's answer
  bool affinityPass = false, affinityDone = false; std::vector<float> affinityFirstX, affinityX; double affinityIptm = 0;
  AffinityResult affinityResult;
  auto heldBytes = [] {
#if LF_TRI_WIDE_ADA || LF_TRI8_WIDE_SM89 || LF_TI8F_SM89 || LF_GRIDIN16_80_ANY || (LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16) || LF_PAIRFUSE80_I8_V2_ANY || LF_TRIIN128_I8 || LF_TRIIN16_REG80
    constexpr bool countSlabs = true;
#elif LF_TRANS_WIDE_ADA
    const bool countSlabs = trans_wide_ada::enabled() || diffdrv::hasModelSlabs();
#else
    const bool countSlabs = diffdrv::hasModelSlabs();
#endif
    if (countSlabs) CK(cudaStreamSynchronize(STREAM));
    uint64_t used = 0;
    CK(cudaMemPoolGetAttribute(heldPool(), cudaMemPoolAttrUsedMemCurrent, &used));
    if (countSlabs) used = used > MODEL_SLAB_HELD_BYTES ? used - MODEL_SLAB_HELD_BYTES : 0;
    return used;
  };
  const uint64_t initialHeld = heldBytes();
  // SHORT OF MEMORY, A JOB FOLDS AS IT WOULD ALONE. The packed weights earlier jobs left are free speed on a card with room, but where
  // the paths are chosen by what is free they chose: OpenBind-0 at 1,000 tokens under 14 GB had 9.52 GB alone, 8.74 GB after another
  // job, and the line is at 9.22 - other files (DAYLIT saw OpenDDE's change between two equal calls). So an input whose ordinary paths
  // may not fit beside them starts with what a new process has: the packs go, and are made again as it runs.
  // The ordinary paths peak at 18 x the f32 pair (SHORT_PAIR_TIMES), and chunk sizes follow what is free some way above that: Protenix-2
  // at 600 tokens under 16 GB had 12 GB free and still folded otherwise after another job. 26 x and 6 GB leave that behind.
  // --define=LF_COLD_IF_TIGHT=0: the packs always stay
#ifndef LF_COLD_IF_TIGHT
#define LF_COLD_IF_TIGHT 1
#endif
  auto roomNow = [] { size_t f, t; ++MEM_GEN; deviceMemInfo(&f, &t); for (auto& [name, slot] : SCRATCH) f += slot.second; return f; };
#if LF_PARK_ESM2
  auto roomWithEsmLive = [&] {
    const size_t r = roomNow();
    const size_t p = !esmBundle.empty() ? M.residentParkedBytes(esmSeg) : 0;
    return r > p ? r - p : 0;
  };
#endif
  const size_t roomAtStart = roomNow();
  bool anotherJobRan = false, startedAfresh = false;
  auto foldsAlone = [&] {
    startedAfresh = false; LASTING_BYTES = 0;
    if (affinityPass) return;     // (the same job's second fold, in another precision: it follows the first in a new process too - CODEX)
    if (!LF_COLD_IF_TIGHT || !haveWeights || mg::WORLD > 1 || !anotherJobRan) { anotherJobRan = true; return; }
    const double n = M.meta("batch.tokens"); double pair = n * n * M.meta("trunk.embedder.pairChannels") * 4;
    if (M.has("sbatch.tokens") && M.has("ddeConfidence.pairChannels")) {
      const double s = M.meta("sbatch.tokens"); pair = std::max(pair, s * s * std::max(M.meta("trunk.embedder.pairChannels"), M.meta("ddeConfidence.pairChannels")) * 4);
    }
#if LF_PARK_ESM2
    if (26 * pair + 6e9 < (double)roomWithEsmLive()) return;
#else
    if (26 * pair + 6e9 < (double)roomNow()) return;
#endif
    forgetDerivedWeights(/*keepCompactedMirrors=*/true);
    CK(cudaStreamSynchronize(STREAM));      // (the hooks free in stream order)
    forgetScratch();
    sideStreamGiveBack();                   // (64 MB of workspace: a job sizes its chunks by what is free)
    pdlClearPack();                         // (a pack marked on the stream just given back: all of it has finished)
    if (fast) warmSegmentHalf(0, skipWarmHalf);
#if LF_TRANS_WIDE_ADA
    trans_wide_ada::setModel(ownModelName());
#endif
#if LF_GLU256_80
    if (fast) glu256_80::prepare(ownModelName());
#endif
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
    if (fast) triwa::prepareModel();
#endif
#if LF_TRI8_WIDE_SM89 && defined(LF_AF3_MAIN_TU)
    if (fast) tri8_sm89::prepareModel();
#endif
#if LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
    if (fast) ti8f_sm89::prepareModel();
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
    if (fast) trans_wide_ada::prepareModel();
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    if (fast) gridwa::prepareModel();
#endif
#if LF_GRIDIN16_80_ANY
    if (fast) grid16_80::prepareModel();
#endif
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
    if (fast) triin16_reg80::prepareModel();
#endif
    diffdrv::rewarmAfterForget(fast);
    startedAfresh = true;
  };
  auto runInput = [&](size_t which) -> int {
    LEVER_FLOOR = 0;      // (the confidence head of the input before this one leaves its own: KITE)
    // Prior job's precision, scratch/room caches, lever memoization, phase, and PV_HACC flags must not leak across jobs.
    // Do NOT apply PV_HACC_REFUSED here: cold IntelliFold-2 on Hopper keeps PV_HACC_OFF = false until :1249.
    TRUNK_PAIR16 = false;
    SCRATCH_DIRECT = false;
    SHORT_PAIR_ROOM = 0;
    SHORT_PAIR_OWN = 0;
    SHORT_PAIR_TIMES = 18;
    SHORT_PAIR_KEEP = 0;
    LEVERS.clear();
    ROOM_ANSWERED.clear();
    diffdrv::resetInputFold();
#if LF_TRI_PURE32_I8
    trimul_pure32_i8::foldOn = false;
#endif
    MEM_PHASE = "setup";
    ST_EAGER_LOOP = false;
    DEEP_MSA_FLOOR = 0;
    DIFF_PAIR16 = false;
    fl90::clearPvOvfDev();
    fl90::PV_HACC_OFF = false;
    fl90::PV_HACC_USED = false;
    fl90::PV_HACC_HOLD = false;
    fl90::SPARSE_PASS = false;
#if LF_FL_SP_CONF != 0
    static LF_TLS bool spConfHooked = false;
    if (!spConfHooked) {
      FORGET_HOOKS.push_back([] {
        sp_conf::drainPending([](void* p) {
          CK(lfDeviceSynchronize());
          CK(lfFree(p));
          ++MEM_GEN;
        });
      });
      spConfHooked = true;
    }
    sp_conf::drainPending([](void* p) {
      (void)cudaStreamSynchronize(STREAM);
      const cudaError_t fe = lfFree(p);
      ++MEM_GEN;
      if (fe != cudaSuccess) lfFailJob(std::string("sp_conf: failed to free deferred Seer16 metadata: ") + cudaGetErrorString(fe));
    });
#endif
#if LF_FL16_SEER_ADAPT != 0
    fl90::SP_PASS = 0;
    fl90::SP_NBLKS = 48;
#endif
#if LF_FL_SP_QK
    fl90::SPARSE_QK_PASS = false;
#endif
#if LF_FL_SP_SEER != 0
    fl90::SEER_READY = false;
#if LF_FL_SEER_MEAN64
    seer::FL16_CHAIN_FLOOR_MASK = 0;
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    seer_wide_safe::resetState();
#endif
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    flash_d16_sp::resetJobState();
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
    sg80_wide_safe::resetState();
#endif
#if LF_FL_SP_128TILE != 0
    fl90::SP128_ALLOWED = false;
    fl90::sp128::meta().resetJobFlags();
#endif
    diffdrv::resetInputBg80();
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = inputs[which] + "/model.idx";
    std::string failed = inputs[which] + "/model.failed";     // the wrapper's word that the export died
    for (int k = 0;; ++k) {
      const bool ended = waitForever && lf::standalone::inputMade();     // (asked first: standalone_api.h)
      if (access(idx.c_str(), R_OK) == 0) break;
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af3: the input's export failed\n"); return 1; }
      if (ended) { fprintf(stderr, "af3: the input %s was removed before it was read\n", idx.c_str()); return 1; }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
      usleep(1000);
    }
  }
  if (!affinityChain.empty() && !affinityPass) {     // (before the fold: an input that cannot take the pass is refused now)
    try { lf::standalone::affinityFeaturise(inputs[which], "", affinityChain); }
    catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); return 1; }
  }
  holdFiles(inputs[which], {"template.pdb", "components.txt", "chain_ids.txt"});     // (read again when the structure is written: structure.h)
  const bool hadTemplate = heldFiles().count(inputs[which] + "/template.pdb") > 0;
  { std::string err; if (!M.tryLoad(inputs[which], err)) lfFailJob(err); }   // (a served job's input it cannot read: the job ends, not the server)
  if (!M.has("batch.seqMask")) lfFailJob(inputs[which] + "/model.idx is incomplete: it has no batch.seqMask");
  if (!M.has("batch.tokens")) lfFailJob(inputs[which] + "/model.idx is incomplete: it has no batch.tokens");      // (asked just below: a job's failure, not the server's)
  if (M.has("batch.rnaTemplates")) checkRnaTemplates();
  if (!hadTemplate && access((inputs[which] + "/model.idx").c_str(), R_OK) != 0) {
    fprintf(stderr, "af3: the input %s was removed while it was being read\n", inputs[which].c_str()); return 1;
  }
  if (!hadTemplate)      // (an older exporter's input, or an incomplete copy of one)
    fprintf(stderr, "af3: warning: %s has no template.pdb, which names the atoms: every element is written C, and no bonds\n", inputs[which].c_str());
  DATA_DIR = inputs[which]; loadChainNames(DATA_DIR);   // (the job's chain ids, which the output files name chains by: structure.h)
  resetTokenCyclicPeriod();
#if LF_TRANS_WIDE_ADA
  // Recheck ownership for each input, including served jobs, before any repacking.
  trans_wide_ada::setModel(ownModelName());
#endif
  foldsAlone();
#if LF_DEAD_QK_HEADS
  deadqk::orderHeads((int)M.segs.size() - 1, !fast);
#endif
  scanZeroWeights((int)M.segs.size() - 1);     // (an input directory carrying weights of its own: common.cuh, DEAD MODULES)
  if (fast) {
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
    triwa::prepareModel();
#endif
#if LF_TRI8_WIDE_SM89 && defined(LF_AF3_MAIN_TU)
    tri8_sm89::prepareModel();
#endif
#if LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
    ti8f_sm89::prepareModel();
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
    trans_wide_ada::prepareModel();
#endif
#if LF_BILINEAR_QK_D16 && defined(LF_AF3_MAIN_TU)
    bilin_qk16::prepareModel();
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    gridwa::prepareModel();
#endif
#if LF_GRIDIN16_80_ANY
    grid16_80::prepareModel();
#endif
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
    triin16_reg80::prepareModel();
#endif
    diffdrv::preparePerInput(fast);
  }
  // Between inputs the held pool contains the weight caches, before this input's recycled pair and MSA.
  const uint64_t held = heldBytes();
  RESIDENT_CACHE_BYTES = (held > initialHeld ? held - initialHeld : 0) + DIRECT_DEN_W8_BYTES;
  if (startedAfresh) {     // (at most 256 MB: another process's memory is not ours to count; none where the GPU shares the host's)
#if LF_PARK_ESM2
    const size_t now = roomWithEsmLive();
#else
    const size_t now = roomNow();
#endif
    LASTING_BYTES = roomAtStart > now && !unifiedAvailable() ? std::min<size_t>(roomAtStart - now, (size_t)256 << 20) : 0;
    if (proc().mem) fprintf(stderr, "  short of memory: the packed weights of earlier jobs given back (%.2f GB free, %.2f at the start)\n", now / 1e9, roomAtStart / 1e9);
  }
  SHORT_PAIR_OWN = 0;     // (the room the ordinary paths are judged by: this input's own, measured at its first ask)
  SHORT_PAIR_TIMES = 18; SHORT_PAIR_KEEP = 0;   // (an input that qualifies is moved below, before anything asks)
  FOLD_CACHE_BYTES = familyCacheBytes();      // (before any pre-trunk oracle can ask shortPair and memoize SHORT_PAIR_OWN)
  // OpenDDE reads 1,280 rows a pass (its msa_depth, config/data.py), not AF3's 1,024 - its dialect's msaDepth
  msaCap = M.has("trunk.dialect.msaDepth") ? (int)M.meta("trunk.dialect.msaDepth") : 1024;
  // (the featuriser's --max-msa is the rows a pass reads, batch.numMsa: past msaCap it was capped there in silence)
  if (M.has("batch.numMsa") && M.meta("batch.numMsa") > msaCap) {
    fprintf(stderr, "--max-msa=%.0f: a trunk pass reads at most %d MSA rows (AlphaFold 3's num_msa, which every model of its "
                    "lineage keeps) - a deeper alignment is drawn from, %d rows a pass\n", M.meta("batch.numMsa"), msaCap, msaCap);
    return 1;
  }
  if (inputs.size() > 1) out = outs[which];
  { const float* sm = M.f("batch.seqMask"); size_t k = M.len("batch.seqMask"); MASK_ALL_ONES = true;
    for (size_t i = 0; i < k; ++i) if (!(sm[i] > 0)) MASK_ALL_ONES = false; }
  // --seeds=a,b,c, else the job's modelSeeds, else the one seed: AlphaFold 3 runs every seed, each
  // with its samples, and ranks them all (each seed its own trunk where its MSA rows are drawn - an alignment deeper
  // than a pass reads: seedGroups below - else one trunk serves every seed and a seed costs a diffusion and a confidence)
  seedList.clear();
  if (!seedsArg.empty()) {
    seedList = seedsArg;
  } else if (!seedGiven && M.has("job.seeds.count")) {
    const uint64_t count = M.unsignedMeta("job.seeds.count");
    if (!count || count > INT32_MAX) lfFailJob("model.idx needs a positive 32-bit job.seeds.count");
    for (int k = 0; k < (int)count; ++k) seedList.push_back(M.unsignedMeta("job.seeds." + std::to_string(k)));
  } else {
    seedList.push_back(!seedGiven && M.has("job.seed") ? M.unsignedMeta("job.seed") : seedNow);
  }
  if (uint64_t dup = 0; findDuplicateSeed(seedList, dup)) {
    fprintf(stderr, "modelSeeds requires distinct values (duplicate seed %llu)\n", (unsigned long long)dup); return 1;
  }
  const bool noConfidence = lf::unscored(confidenceMode);
  const bool staged = stagedOutput(confidenceMode);
  std::string ext = cifPath(out) ? ".cif" : ".pdb";     // --out=*.cif: mmCIF, as AlphaFold 3 writes
  std::string stem = out.size() > 4 && out.substr(out.size() - 4) == ext ? out.substr(0, out.size() - 4) : out;
  bool many = seedList.size() > 1 || samples > 1;
  auto sampleStem = [&](uint64_t sd, int sk) {
    std::string tag = (seedList.size() > 1 ? "_seed" + std::to_string(sd) : std::string()) + "_sample" + std::to_string(sk);
    return stem + tag;
  };
  const bool detail = confidenceMode != lf::ConfidenceMode::Summary;
  // (the frontend's own copy, made for --confidence=summary and thrown away, is read for its PAE alone: no contact map in it - CODEX)
  const bool detailContacts = confidenceMode == lf::ConfidenceMode::Full;
  auto native = [&](const std::string& path) { return nativePath(confidenceMode, inputs[which], path); };
  if (confidenceMode != lf::ConfidenceMode::Full && out != "/dev/null") {
    auto fresh = [&](const std::string& name, bool primary) {
      return freshConfidence(name, !noConfidence, primary && many && !noConfidence) &&
             ((primary && !affinityChain.empty()) || scoreFileAbsent(name + "_affinity.json"));
    };
    if (!fresh(stem, true)) return 1;
    if (many) for (auto sd : seedList) for (int sk = 0; sk < samples; ++sk)
      if (!fresh(sampleStem(sd, sk), false)) return 1;
  }
  if (embeddingsOnly && seedList.size() != 1) {
    fprintf(stderr, "--embeddings-only requires exactly one seed (no confidence ranking)\n"); return 1;
  }
  if (!embeddingsOnly && !validateDiffusionOptions(diffusion, steps)) return 1;
  DENOISER16 = M.flag("trunk.dialect.chaiAtomStack");    // (chai-1 alone: common.cuh, fp8Denoiser)
#if LF_FL_SP_SEER != 0 && LF_FL_SP_PASSES != 0
  // The models whose pair attention may skip key tiles, by precision: 1 OpenBind-0, 2 Boltz-2, 4 RoseTTAFold3. A model joins
  // after its own FoldBench.
#ifndef LF_FL_SEER8_MODELS
#define LF_FL_SEER8_MODELS 7
#endif
#ifndef LF_FL_SEER16_MODELS
#define LF_FL_SEER16_MODELS 7
#endif
  int seerWideHeads = 0, seerWideMsaHeads = 0;
#if LF_SEER_SM12_AUTO
  bool seerSm12Model = false;
#endif
#if LF_FL8_SEER_SHORT && LF_FL8_SP_SEER_4K
  bool seer8ShortModel = false;
#endif
  bool seer8Model = false, seer8Box = false, seer16Model = false;   // (the FP8 box selector was scored on OpenBind-0)
#if LF_FL16_SEER_WIDE != 0
  bool seer16WideModel = false;
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
  seer_wide_safe::Model seerWideSafeModel = seer_wide_safe::Model::None;
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
  bool seerD64Model = false;
#if LF_FL64_SEER_H8
  bool seerD64H8Model = false;
#endif
#endif
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
  sg80_wide_safe::Model sg80WideSafeModel = sg80_wide_safe::Model::None;
#endif
  {
    // (the model's own name, not its family's: each list below is of coarser sums or bytes whose accuracy was scored on those weights. A variant
    // - openfold3, helico, protenix1, nucleo1, opendde_v2 - keeps the finer path until its own weights are scored; GENIE listed them)
    const std::string m = family.empty() ? "" : af3bundle::dialectName(family);
#ifdef LF_BUILD_MODELS      // (build.sh --models=: the kernels of these models alone, names joined by a colon as nvcc splits a definition at commas)
#define LF_STR2(...) #__VA_ARGS__
#define LF_STR(...) LF_STR2(__VA_ARGS__)
    if (std::string(":" LF_STR(LF_BUILD_MODELS) ":").find(":" + (m == "alphafold3" ? std::string("af3") : m) + ":") == std::string::npos)
      lfFailJob("this cf-af3 was built with --models=" LF_STR(LF_BUILD_MODELS) " and cannot fold " + (m.empty() ? std::string("an unnamed model") : m));
#endif
#if (LF_FG2R64_40K_DENSE16 || LF_FG2R64_40K_DENSE8) && LF_FLASH64_SM80 && LF_FG2R64_40K_SM80 == 2 && !LF_FLASH80_64K
    // Reset on every job, including changes of model or mode in a server.
    const int fg64Bit = m == "openbind0" ? 1 : m == "boltz2" ? 2 : m == "rosettafold3" ? 4 : 0;
    const bool fg64Eight = proc().fp8Asked;
    const bool fg64Selected = fg64Eight ? (!proc().noFp8 && (LF_FG2R64_40K_DENSE8 & fg64Bit))
                                        : (LF_FG2R64_40K_DENSE16 & fg64Bit) != 0;
    fg2r64DenseJob = fg64Selected && launchWorld == 1 && fast && !proc().f32 &&
                     proc().approx == 2 && !sparseAllowed() && ccOf() == 80 &&
                     ((!fg64Eight && !fg2r64Dense16Auto) || gemm16Sms() == 108);
#endif
#if LF_FG2R64_L2_SM12 == 1 || LF_FG2R64_L2_SM12 == 2
    // Reset on every job, including unnamed bundles and the next request in a server.
    const bool fg64Model = LF_FG2R64_L2_SM12 == 1 ? m == "chai1" : m == "intellifold2";
    fg2r64l2::JOB_HEADS = fg64Model && launchWorld == 1 && fast && proc().approx == 2 && !sparseAllowed() &&
                          ccOf() == 120 && gemm16Sms() == 188 && jobUses8Bit()
                              ? (LF_FG2R64_L2_SM12 == 1 ? 4 : 8) : 0;
#endif
#if LF_TRI_NATIVE32 == 2 || LF_DIFF_NATIVE48 == 2
    // R6 paired both widths on a native V100 build with explicit --no-fp8.
    // This selects only flashGrid attention. The separate triangle product
    // keeps its own choice below, including the R14 scale for OpenBind-0.
    VOLTA_R6_MODEL = (m == "openbind0" || m == "boltz2") && proc().noFp8 && !proc().f32 &&
                     proc().approx == 2 && !sparseAllowed() && ccOf() == 70 && loadedArch() == 70;
#endif
#if LF_TRICONTRACT_H16_SM86 == 3
    // R8 used explicit --no-fp8. Automatic precision can also run 16-bit on Ampere.
    // 82 SMs: the RTX 3090 R8 ran on, faster from 512 tokens. An A10G (80 SMs, slower memory) lost 3% of the trunk at 400 and 800.
    th16_sm86::r8 = m == "openbind0" && proc().noFp8 && proc().approx == 2 && ccOf() == 86 && gemm16Sms() == 82;
#endif
#if LF_ORBIT_AGG90 && !defined(LF_BUILD_NO_H90_ATTN)
    orbit90::model = (m == "openbind0" || m == "boltz2" || m == "protenix2" ||
                      m == "chai1" || m == "mol1") &&
                     !proc().f32 && approxAllowed(2);
#endif
#if LF_TMPL64_LONG
    TMPL64_LONG_JOB = m == "openbind0" && !proc().f32 && proc().approx == 2 &&
                      !sparseAllowed() && mg::WORLD == 1;
#endif
#if LF_ORBIT_DEC90 == 2
    // Per job, including model or mode changes in a resident process. The
    // Hopper image, sample count, block and retry checks stay at dispatch.
    affn90::orbitDecModel = m == "openbind0" && !proc().f32 && proc().approx == 2 &&
                            !sparseAllowed() && mg::WORLD == 1;
#endif
#if LF_OB0_CONF16
    OB0_CONF16_MODEL = m == "openbind0";
#endif
#if LF_GINW90_BIAS_RES
    ginw90::BIAS_RES_MODEL = m == "mol1" && fp8Asked90() &&
                             approxAllowed(2) && !sparseAllowed();
#endif
#if LF_GRID90_STREAM_WHOLE_MODELS == 4
    // Assign on every job, including a model or precision change on a server.
    GRID90_STREAM_WHOLE_MODEL = m == "mol1" && launchWorld == 1 && fast &&
        proc().approx == 2 && !sparseAllowed() && ccOf() == 90 && jobUses8Bit();
#elif LF_GRID90_STREAM_WHOLE_MODELS
    const int streamBit = m == "mol1" ? 1 : m == "opendde" ? 2 : 0;
    GRID90_STREAM_WHOLE_MODEL = (LF_GRID90_STREAM_WHOLE_MODELS & streamBit) != 0;
#endif
#if LF_TRI8_STRIDE_LONG
    // Also reset on a change of model or mode in a resident process.
    TRI8_STRIDE_LONG_JOB = m == "openbind0" && launchWorld == 1 && fast &&
                           !proc().f32 && !proc().noFp8 && proc().approx == 2 && !sparseAllowed();
#endif
#if LF_TRI_F16_AB
#if LF_TRI_OB0_SM75 && LF_TRI_F16_AB == 1
    TRI_F16_AB_T4 = m == "openbind0" && proc().noFp8 && !proc().f32 && proc().approx == 2 &&
                    ccOf() == 75 && loadedArch() == 75;
#endif
    TRI_F16_AB_R14 = LF_TRI_F16_AB == 1 && LF_TRI_OB0_SM70 && m == "openbind0" &&
                     proc().noFp8 && !proc().f32 && proc().approx == 2 && ccOf() == 70;
    TRI_F16_AB_MODEL = LF_TRI_F16_AB == 2 || m == "boltz2" || m == "rosettafold3" || TRI_F16_AB_R14;
#endif
#if LF_TRI_PURE32_I8
    trimul_pure32_i8::modelOn = (LF_TRI_PURE32_I8 == 2 || m == "openbind0" || m == "boltz2") &&
        lfmath::allowApprox() && !proc().f32 && (ccOf() == 80 || ccOf() == 86);
#endif
#if LF_TRI_CHROUTE_Q4
    trimul_chroute_q4::modelOn = (LF_TRI_CHROUTE_Q4 == 2 || m == "openbind0") && lfmath::allowApprox() &&
        !proc().f32 && (ccOf() == 80 || ccOf() == 86 || ccOf() == 89) && trimul_chroute_q4::ready();
#endif
#if LF_TRI_QUAD
    triquad::modelOn = (LF_TRI_QUAD == 2 || m == "openbind0") && lfmath::allowApprox() && !proc().f32;
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SP_PASSES != 0
    const int seerBit = m == "openbind0" ? 1 : m == "boltz2" ? 2 : m == "rosettafold3" ? 4 : 0;
    seer8Model = (LF_FL_SEER8_MODELS & seerBit) != 0;
    seer8Box = seer8Model && seerBit == 1;
#if LF_FL8_SEER_SHORT && LF_FL8_SP_SEER_4K
    seer8ShortModel = (LF_FL8_SEER_SHORT & seerBit) != 0;
#endif
#if LF_SEER_SM12_AUTO
    seerSm12Model = seer8Model && (LF_FL8_SP_SEER_SM12_MODELS & seerBit);
#endif
#if LF_FL8_SEER_WIDE
    seerWideHeads = ((LF_FL8_SEER_WIDE & 1) && m == "mol1") ? 10 :
                    ((LF_FL8_SEER_WIDE & 2) && m == "opendde") ? 12 :
                    ((LF_FL8_SEER_WIDE & 8) && m == "protenix2") ? 8 : 0;
    seerWideMsaHeads = ((LF_FL8_SEER_WIDE & 4) && m == "mol1") ? 14 : 0;
#endif
    seer16Model = (LF_FL_SEER16_MODELS & seerBit) != 0;
#if LF_FL16_SEER_WIDE != 0
    const int wideBit = m == "protenix2" ? 1 : m == "mol1" ? 2 : m == "opendde" ? 4 : 0;
    seer16WideModel = (LF_FL16_SEER_WIDE_MODELS & wideBit) != 0;
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    seerWideSafeModel = seer_wide_safe::enabled() ? seer_wide_safe::classifyModel(m.c_str())
                                                  : seer_wide_safe::Model::None;
    if (seerWideSafeModel != seer_wide_safe::Model::None) {
      seerWideHeads = seer_wide_safe::expectedHeads(seerWideSafeModel);
      seerWideMsaHeads = 0;
      seer16WideModel = true;
    }
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
#if LF_FL64_SEER_H8
    seerD64H8Model = (m == "intellifold2") && seer_d64::h8Enabled();
    seerD64Model = (m == "chai1") || seerD64H8Model;
#else
    seerD64Model = (m == "chai1");
#endif
#endif
#endif
    MXFP8_MODEL = m == "openbind0" || m == "boltz2" || m == "rosettafold3";
    MXFP8_TRANS_MODEL = m == "openbind0" || m == "boltz2";
#if LF_TRIATTN128_SM12
    triattn128sm12::MODEL = ((LF_TRIATTN128_SM12 & 1) && m == "openbind0") || ((LF_TRIATTN128_SM12 & 2) && m == "boltz2") || ((LF_TRIATTN128_SM12 & 4) && m == "rosettafold3");
#endif
#if !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
    ddeproj89::MODEL_ON = false;
    if (m == "opendde" && ccOf() == 89 && gemm16Sms() == LF_DDE_PROJ_SM89_SMS && mg::WORLD == 1 && fitsSmem(ddeproj89::SHARED))
      CK(ddeproj89::probe(ddeproj89::MODEL_ON));
#endif
#if LF_WIDE_F8_MODELS_SM12 && (!LF_MXFP8_GRID_SM12 || !LF_MXFP8_GRID_1PBIG_SM12 || \
    !LF_MXFP8_GRID_BIAS_SM12 || LF_FG2R_L2_SM12 != 1 || LF_PAIR_FP16)
#error "LF_WIDE_F8_MODELS_SM12 requires the ordinary BF16 pair, MXFP8 grid, 1PBIG, bias and L2 mode 1"
#endif
#ifndef LF_DDE_UNLOCK_SM12
#define LF_DDE_UNLOCK_SM12 0
#endif
#if LF_DDE_UNLOCK_SM12 < 0 || LF_DDE_UNLOCK_SM12 > 3
#error "LF_DDE_UNLOCK_SM12 must be in [0, 3] (1 OpenDDE, 2 OpenDDE-v2)"
#endif
#ifndef LF_SPEC_PICARD_DIFF
#error "af3.cu needs spec_picard_switch.h"
#endif
#if LF_SPEC_PICARD_DIFF == 2
    // The sampler sees a slice. A singleton tail of a larger job must stay on the original path.
    spec_picard::SCORED_JOB = m == "boltz2" && !many && launchWorld == 1 && fast && proc().approx == 2 &&
                              !sparseAllowed() && ccOf() == 120 && gemm16Sms() == 188 && jobUses8Bit();
#endif
#if LF_DDE_UNLOCK_SM12 || LF_WIDE_F8L128_SM12
    // Keep standalone experiments and OpenDDE-v2 on the RTX PRO 6000.
    // R checked the combined switch for Protenix-2 and OpenDDE on the RTX 5090.
    const bool wideF8Job = launchWorld == 1 && fast && proc().approx == 2 && !sparseAllowed() && ccOf() == 120 &&
                           (gemm16Sms() == 188 ||
                            (gemm16Sms() == 170 && (((LF_WIDE_F8_5090_BITS & 1) && m == "protenix2") ||
                                                  ((LF_WIDE_F8_5090_BITS & 2) && m == "opendde")))) &&
                           jobUses8Bit();
#endif
#if LF_DDE_UNLOCK_SM12
    const bool ddeWide = wideF8Job && (((LF_DDE_UNLOCK_SM12 & 1) && m == "opendde") ||
                                      ((LF_DDE_UNLOCK_SM12 & 2) && m == "opendde_v2"));
#endif
#if LF_WIDE_F8L128_SM12
    mx8g12::jobF8Width = 0;
    if (wideF8Job) {
      if ((LF_WIDE_F8L128_SM12 & 1) && m == "protenix2") mx8g12::jobF8Width = 256;
      if ((LF_WIDE_F8L128_SM12 & 2) && (LF_DDE_UNLOCK_SM12 & 1) && m == "opendde") mx8g12::jobF8Width = 384;
      if ((LF_WIDE_F8L128_SM12 & 4) && (LF_DDE_UNLOCK_SM12 & 2) && m == "opendde_v2") mx8g12::jobF8Width = 512;
    }
#endif
    MXFP8_WIDE_MODEL = m == "intellifold2" || m == "chai1" || m == "protenix2" || m == "mol1"
#if LF_DDE_UNLOCK_SM12
                       || ddeWide
#endif
                       ;
    // (IntelliFold-2: 30 folds of 30 of FoldBench's overflowed them on an H100, in 8 and in 16 bits, and ran again with f32 sums; none of 10 did
    // on an A100, a B200, an L40S or an RTX PRO 6000.
    // --define=LF_IF2_HACC=1: tried first, as in the other models)
#ifndef LF_IF2_HACC
#define LF_IF2_HACC 0
#endif
    tk90::TOK90_LONG_MAX = m == "rosettafold3" ? LF_TOK_RF3_HACC_MAX : 4096;
#if (defined(LF_DDE_R2_EDGE) && LF_DDE_R2_EDGE) || (defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE)
    // Refresh the 132-SM scheduling experiments on every model change.
    tk90::TOK90_DDE_EDGE = m == "opendde_v2" && ccOf() == 90 && tri90::smCount() == 132 &&
                         mg::WORLD == 1 && fp8Asked90() && proc().approx == 2 && !sparseAllowed();
#endif
#if LF_P2_TRI16_PRODUCTS
    P2_TRI16_MODEL = m == "protenix2" && launchWorld == 1 && fast && proc().noFp8 && !proc().f32 &&
                     proc().approx == 2 && !sparseAllowed() && ccOf() == 90;
#endif
#if LF_P2_TRI8_PRODUCTS
    P2_TRI8_MODEL = m == "protenix2" && launchWorld == 1 && fast && hopperKernels() && fp8Asked90();
#endif
#if LF_TRANS256_HACC
    // The first 256-channel transition may be recorded in a graph.
    tri90::TRANS256_MODEL = m == "protenix2";
    if (tri90::TRANS256_MODEL && hopperKernels() && !fp8Asked90() && lfmath::allowApprox()) (void)fl90::pvOvfDev();
#endif
#if LF_GOUTW90 && LF_GOUTW_SHORT && !LF_SKIP_GRID90 && defined(LF_AF3_MAIN_TU)
    goutw90::shortWidth = 0;
    if (launchWorld == 1 && fast && fp8Asked90() &&      // (--fp8, or no flag: 8 bits is Hopper's default)
        proc().approx == 2 && !sparseAllowed() && ccOf() == 90) {
      if ((LF_GOUTW_SHORT & 1) && m == "protenix2") goutw90::shortWidth = 256;
      if ((LF_GOUTW_SHORT & 2) && m == "mol1") goutw90::shortWidth = 320;
    }
#endif
#if LF_P2_GIN256_HACC
    ginw90::P2_HACC256_MODEL = m == "protenix2" && launchWorld == 1 && fast && proc().noFp8 && !proc().f32 &&
                               proc().approx == 2 && !sparseAllowed() && ccOf() == 90;
    if (ginw90::P2_HACC256_MODEL && hopperKernels() && !fp8Asked90() && lfmath::allowApprox()) (void)fl90::pvOvfDev();
#endif
#if LF_CHAI_GIN256_HACC
    ginw90::CHAI_HACC256_MODEL = m == "chai1" && launchWorld == 1 && fast && proc().noFp8 && !proc().f32 &&
                                 proc().approx == 2 && !sparseAllowed() && ccOf() == 90;
    if (ginw90::CHAI_HACC256_MODEL && hopperKernels() && !fp8Asked90() && lfmath::allowApprox()) (void)fl90::pvOvfDev();
#endif
    fl90::PV_HACC_REFUSED = !LF_IF2_HACC && m == "intellifold2" && ccMajor() == 9;
    NV4_C512_MODEL = m == "intellifold2" && ccOf() == 120 && gemm16Sms() == 170;
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    // R21 compared the dense 8-bit mode. Use MPFA's own card
    // check before enabling the other four paths on the 188-SM cards.
    mpfa12::PRO188_ON = LF_IF2_PRO188_SM12 && m == "intellifold2" && ccOf() == 120 && !NV4_C512_MODEL &&
                        (!LF_IF2_R21_DEFAULT || (proc().approx == 2 && !sparseAllowed() &&
                         lfmath::allowApprox() && jobUses8Bit())) &&
                        mpfa12::geforce12(STREAM, /*proOnly=*/true);
    NV4_C512_MODEL = NV4_C512_MODEL || mpfa12::PRO188_ON;
#endif
    MXFP8_GOUT_MODEL = m == "chai1" || m == "protenix2" || m == "mol1"
#if LF_DDE_UNLOCK_SM12
                       || ddeWide
#endif
#if LF_GOUT_IF2_SM12
                       // The ordinary MXFP8 output also runs on sm_121, where the IF2 stack is absent.
                       || (NV4_C512_MODEL && approxAllowed(2) && lfmath::allowApprox())
#endif
                       ;
    atom80::sm12Ready();      // (asked here, outside any capture: a first answer inside one would be "no", and a later job's "yes")
#if LF_ATOM80 && LF_ATOM80_S5 && LF_ATOM80_BOLTZ_W10
    atom80::BOLTZ_W10_MODEL_ON = (LF_ATOM80_BOLTZ_W10_ALL != 0) || (LF_ATOM80_BOLTZ_W10 >= 2) ||
                                 (ccOf() == 80 && m == "boltz2" && int8Asked());
#endif
    atom80::boltzW10Ready();
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    mpfa12::MODEL_ON = NV4_C512_MODEL;
    if (!proc().f32 && mpfa12::MODEL_ON && mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM)) (void)fl90::pvOvfDev();
#endif
#if LF_FG2R_SM86
    if (LF_FA2_A16) { fg2r86::warm(); if (fg2r86::ready(false)) (void)fl90::pvOvfDev(); }
#endif
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
#if LF_FG2R_L2_SM86_AUTO
    // Refresh even on the next unselected request in a server.
    const int sm86GridBit = m == "openbind0" ? 1 : m == "mol1" ? 2 : 0;
    fg2rl2Sm86Job = (LF_FG2R_L2_SM86_MODELS & sm86GridBit) && launchWorld == 1 &&
                    fast && proc().approx == 2 && !sparseAllowed() && !proc().f32 &&
                    proc().fp8Asked && !proc().noFp8 && ccOf() == 86 && gemm16Sms() == 84 && jobUses8Bit();
#endif
    if (!LF_ACC16 && !proc().f32) fg2rl2Warm();
#endif
#if LF_F8L128_SM12 && LF_F8L128_RR4_SM12 && defined(LF_AF3_MAIN_TU)
    if (!proc().f32) flash8L128RR4Sm12Warm();
#endif
#if LF_F8L128_SM12 && LF_F8L128_RR6_SM12 && defined(LF_AF3_MAIN_TU)
    if (!proc().f32) flash8L128RR6Sm12Warm();
#endif
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
    if (!proc().f32 && PAIR16 && MXFP8_GOUT_MODEL && fp8Tensor()) mx8go12::warmJoined256();
#endif
    if (grid80::eligibleI8Card()) (void)fl90::pvOvfDev();      // (its first ask allocates: not inside a graph's capture)
#if LF_TRI_OB0_SM75 && LF_TRI_F16_AB == 1
    if (TRI_F16_AB_T4) (void)fl90::pvOvfDev();
#endif
    if (triF16Ab()) (void)fl90::pvOvfDev();      // (the f16 triangle arm's product guard: first allocation before graph capture)
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER == 0 && !LF_FL_SP_QK
    if (hopperKernels()) (void)fl90::spBufDev();               // deterministic pre-capture allocation for block-sparse pair attention
#endif
#if LF_FG2R64_ADA || LF_FG2R64_SM12
    const bool hasD64Model = m.empty() || m == "rosettafold3" || m == "chai1" || m == "intellifold2" || m == "ofold";
#endif
#if LF_FG2R64_ADA
    if (hasD64Model) { fg2r64_ada::warm(); if (fg2r64_ada::readyMask(false)) fg2r64_ada::OVF_DEV = fl90::pvOvfDev(); }
#endif
#if LF_FG2R64_SM12
    if (hasD64Model) fg2r64_sm12::warm();
#endif
#if LF_TRIPROD16_SM12 && defined(LF_AF3_MAIN_TU)
    if (!proc().f32) triprod16sm12::warmIfNeeded();
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    flash_d16_sp::warm();
#endif
#if LF_GRIDIN16_80_ANY
    grid16_80::warm();
#endif
#if LF_FLASH80_64K
    flash80_64k::warm();
#endif
#if LF_CERTFLASH80_GRID
    // Keep the OpenBind-0 and Boltz-2 dense fallback (including early
    // blocks) intact while scoring this path on RoseTTAFold-3.
    certflash80_grid::MODEL_ON = sparseAllowed() && (m == "rosettafold3" ||
        (LF_CERTFLASH80_GRID_OB_B2 && (m == "openbind0" || m == "boltz2")));
    if (certflash80_grid::MODEL_ON) certflash80_grid::warm();
#endif
    // (OpenBind-0 takes them on Hopper since FoldBench on six fresh seeds: mean DockQ +0.0012 [-0.0077, +0.0112]. Boltz-2 missed in the
    // same test, -0.0074 [-0.0203, +0.0040], and keeps the milder settings: FASTER.md)
#if LF_TRIM16_RF3
#if LF_TRIM16_SM89
    trim16::rf3 = !proc().f32 && lfmath::allowApprox() &&
                  (((m == "rosettafold3" || (LF_TRIM16_OB0 && m == "openbind0")) && hopperKernels() && !fp8Asked90()) ||
                   (m == "rosettafold3" && ccOf() == 89 && proc().noFp8 && !fp8Tensor()));
    if (trim16::rf3 && ccOf() == 89) (void)fl90::pvOvfDev();
#else
    trim16::rf3 = (m == "rosettafold3" || (LF_TRIM16_OB0 && m == "openbind0")) && !fp8Asked90() && !proc().f32 && lfmath::allowApprox() && hopperKernels();
#endif
#endif
    bytes16::FULL = LF_Q8O8_16_FULL && m == "openbind0" && ccOf() == 90 && !jobUses8Bit() && !proc().f32 && approxAllowed(2) &&
                    !sparseAllowed();
    bytes16::OWN = bytes16::MODEL = bytes16::FULL || m == "boltz2" || m == "mol1" || m == "opendde" || m == "rosettafold3";
    pairfuse80::BIAS_CHAIN_MODEL = m == "rosettafold3";
#if LF_RF3_GT3_HACC
    gout90::RF3_GT3_HACC_MODEL = (m == "rosettafold3") && !fp8Asked90() && !proc().f32 &&
                                 approxAllowed(2) && !sparseAllowed() && hopperKernels();
#endif
    pairfuse80::warm();         // (prime V2 ptxVersion & smCount outside any capture: cold process and graph capture see identical state)
#if LF_TRIATTN_CROSSQK_S2
    crossqk_s2::warm();
#endif
    pairfuse80_i8::MODEL_ON = m == "openbind0" || m == "boltz2" || m == "rosettafold3";      // (the models #599 was scored on)
    pairfuse80_i8::V2_MODEL_ON = (LF_PAIRFUSE80_I8_V2_ALL != 0) || (LF_PAIRFUSE80_I8_ALL != 0) ||
                                 (ccOf() == 80 && m == "boltz2" && int8Asked());   // (6-seed FoldBench: sm_80 Boltz-2 alone; =2, per-bridge, RHAD128, or _V2_ALL=1 opt in locally)
#ifndef LF_PAIRFUSE80_I8_SM89_RF3
#define LF_PAIRFUSE80_I8_SM89_RF3 1
#endif
#ifndef LF_PAIRFUSE80_I8_SM89_BOLTZ2
#define LF_PAIRFUSE80_I8_SM89_BOLTZ2 1      // (FoldBench, eight seeds: mean DockQ x100 +0.05 [-0.32, +0.43])
#endif
    pairfuse80_i8::SM89_MODEL_ON = m == "openbind0" || (LF_PAIRFUSE80_I8_SM89_BOLTZ2 && m == "boltz2") || (LF_PAIRFUSE80_I8_SM89_RF3 && m == "rosettafold3");   // (each passed FoldBench: FASTER.md, #726)
    pairfuse80_i8::warm();      // (prime ptxReady & smemAttr outside any capture: cold process and graph capture see identical state)
#ifndef LF_PV8T_OB0
#define LF_PV8T_OB0 1      // 0: OpenBind-0's pair attention keeps its values in FP16 from 385 tokens too, as AlphaFold 2's monomer models do
#endif
    fl90::PV8T_REFUSED = !LF_PV8T_OB0 && m == "openbind0";
#ifndef LF_MOL1_PV8_E5
#define LF_MOL1_PV8_E5 0      // Mol-1's 8-bit pair attention with --approx: weights with five exponent bits, off until scored
#endif
#ifndef LF_MOL1_PV8_E5_MIN_N
#define LF_MOL1_PV8_E5_MIN_N 769      // (H100: no gain at 400 and 600 tokens over two timings)
#endif
    fl90::PV8_E5_FROM = m == "mol1" ? LF_MOL1_PV8_E5_MIN_N : 0;
    fl90::PV8_E5_MODEL = m == "openbind0" || ((m == "boltz2" || m == "rosettafold3" || (LF_MOL1_PV8_E5 && m == "mol1")) && lfmath::allowApprox());   // (FoldBench, six seeds each: FASTER.md)
#if LF_P2_PV8_E5
    // Keep the gated path independent of the other model and pass selectors.
    fl90::PV8_E5_P2_DENSE = m == "protenix2" && fp8Asked90() &&
                             approxAllowed(2) && !sparseAllowed();
#endif
#if LF_P2_BHINT16
    fl90::P2_BHINT16_MODEL = m == "protenix2" && launchWorld == 1 && fast && proc().noFp8 && !proc().f32 &&
                            proc().approx == 2 && !sparseAllowed() && ccOf() == 90;
#endif
    fl90::SEER_JOINT_MODEL = LF_FL_SEER_JOINT && (((LF_FL_SEER_JOINT_MODELS & 1) && m == "openbind0") || ((LF_FL_SEER_JOINT_MODELS & 2) && m == "boltz2") ||
                                                  ((LF_FL_SEER_JOINT_MODELS & 4) && m == "rosettafold3"));
    fl90::VSMOOTH_MODEL_ON = (m == "openbind0" ||        // (Boltz-2 too, and RoseTTAFold3 once scored: vsmooth_b2_rf3.h)
        ((((LF_VSMOOTH_B2_RF3 & 1) && m == "boltz2") || ((LF_VSMOOTH_B2_RF3 & 2) && m == "rosettafold3")) && !lfmath::allowApprox())) && !fl90::PV8T_REFUSED;
#ifndef LF_B2_ROWCOL8
#define LF_B2_ROWCOL8 0
#endif
#if LF_B2_ROWCOL8 != 0 && LF_B2_ROWCOL8 != 1
#error "LF_B2_ROWCOL8 must be 0 or 1"
#endif
#if LF_ROWCOL8
#if LF_B2_ROWCOL8
    gout90::ROWCOL8_MODEL = (m == "openbind0" || m == "boltz2");
#else
    gout90::ROWCOL8_MODEL = (m == "openbind0");
#endif
#if LF_RF3_ROWCOL8
    // (RoseTTAFold-3 dense only: its row and column attention carry gate and output biases, staged by goutTrans3BothK)
    gout90::ROWCOL8_BIASED = m == "rosettafold3" && !sparseAllowed();
    gout90::ROWCOL8_MODEL = gout90::ROWCOL8_MODEL || gout90::ROWCOL8_BIASED;
#endif
#endif
#if LF_ROWCOL16
    gout90::ROWCOL16_MODEL = (m == "openbind0");
#endif
#if LF_VSMOOTH_WIDE_PLUS
    fl90::VSMOOTH_WIDE_MODEL_ON = (m == "mol1" || m == "opendde");
#else
    fl90::VSMOOTH_WIDE_MODEL_ON = m == "mol1";        // (Protenix-2 missed its score with it)
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
    pair_mla::MODEL_ON = LF_PAIR_MLA_ALL || m == "openbind0";
#endif
    triin128_i8::warm();        // (prime ptxVersion, smemAttr & packed slab outside any capture)
#if LF_OPM_RHAD64_I4
    if (ccOf() >= 80 && ccOf() < 89 && int8Asked() && lfmath::allowApprox() && opm_rhad64_i4::ready()) {
      (void)fl90::pvOvfDev();   // (prime opt-in SMEM attr & overflow slot outside any capture)
    }
#endif
#if LF_MX8TRI12 && defined(LF_AF3_MAIN_TU)
    mx8tri12::warm();           // (prime sm_120a probe & opt-in SMEM attrs outside any capture)
#endif
#if LF_TRIPROD8_WIDE && defined(LF_AF3_MAIN_TU)
    if (ccOf() == 120 || ccOf() == 121) triprod8w::warm12();
#endif
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#if LF_GRIDIN16_TMA_SM12_AUTO && !defined(LF_BUILD_NO_SM120)
    // Reset on every request. OpenDDE and Mol-1 changed coordinates in 16-bit level 2.
    gridin16sm12::autoJob = (m == "chai1" || m == "protenix2") && launchWorld == 1 &&
                            fast && proc().noFp8 && !proc().f32 && proc().approx == 2 && !sparseAllowed();
    if (gridin16sm12::autoJob) gridin16sm12::warmIfNeeded();
#else
    gridin16sm12::warmIfNeeded();
#endif
#endif
    grid80::I8_SM89_MODEL_ON = LF_GRID80_I8_SM89_ALL || m == "mol1";   // (Protenix-2 missed its score with it, OpenDDE-v2 has none: LF_GRID80_I8_SM89_ALL)
#if LF_ADA384_ON
    ada384::MODEL_ON = m == "opendde";
#endif
#if LF_TRIATTN_ADA && !LF_PAIR_FP16
    ada::WIDE8_MODEL = m == "protenix2" && approxAllowed(2);
#endif
#if (LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16) && !LF_PAIR_FP16
    ada::FP16IN_MODEL = m == "opendde";
#if LF_TRIATTN_ADA_F32
    // This route pairs FP32 accumulators in the input QKV projection with FP32 PV.
    ada::F32_READY = LF_TRIATTN_ADA_FP16IN && m == "protenix2" && ccOf() == 89 && gemm16Sms() == 142 && ada_f32::ready();
#endif
    if (ccOf() == 89) {
      (void)fl90::pvOvfDev();      // (for OpenDDE too: its first ask allocates, and may otherwise fall inside a capture)
#if LF_F16_C16_SM89
      fl90::gemm16C16Ok = [] { return haccAllowed() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD; };
      fl90::gemm16OvfDev = [] { return capturingNow() ? fl90::pvOvfSlot() : fl90::pvOvfDev(); };
      fl90::gemm16MarkUsed = [] { fl90::PV_HACC_USED = true; };
#endif
    }
#endif
    // (said once a process: up to batch 48 --approx=2 took the sparse forms by itself)
    static const bool denseSaid = [] {
      if (approxAllowed(2) && !sparseAllowed()) fprintf(stderr, "--approx=2: dense attention (add --spatt to allow the sparse form)\n");
      return true;
    }();
    (void)denseSaid;
#if LF_DIFFLSE16
    difflse16::ON = sparseAllowed() && !proc().f32 &&
                    (m == "openbind0" || m == "boltz2" || m == "rosettafold3") &&
                    difflse16::ready();
    difflse16::clearChainFloor();
#endif
#if LF_SPARSE_GRID80
    sparsegrid80::ON = sparseAllowed() && (LF_SPARSE_GRID80_OTHER || m == "openbind0" || m == "boltz2") && sparsegrid80::ready();
    if (LF_SPARSE_GRID80_QB16 && sparsegrid80::ON) (void)fl90::pvOvfDev();  // before graph capture
#if LF_SPARSE_GRID80_WIDE_SM80
#ifndef LF_SPARSE_GRID80_WIDE_RF3
#define LF_SPARSE_GRID80_WIDE_RF3 1      // (FoldBench, eight seeds: mean DockQ x100 -0.53 [-1.60, +0.46])
#endif
#ifndef LF_SPARSE_GRID80_WIDE_PROTENIX2
#define LF_SPARSE_GRID80_WIDE_PROTENIX2 1      // (FoldBench, six fresh seeds: mean DockQ x100 -0.40 [-1.08, +0.30], ligand success +0.5 [-1.6, +3.2])
#endif
#ifndef LF_SPARSE_GRID80_WIDE_OPENDDE
#define LF_SPARSE_GRID80_WIDE_OPENDDE 0        // (six fresh seeds: -0.51 [-4.49, +1.98], a miss)
#endif
    // Keep the fixed-K model choices above, including the eight-seed RF3 result.
    const bool wideFixedModel =
        m == "openbind0" || m == "boltz2" || (LF_SPARSE_GRID80_WIDE_RF3 && m == "rosettafold3") ||
        (LF_SPARSE_GRID80_WIDE_PROTENIX2 && m == "protenix2") || (LF_SPARSE_GRID80_WIDE_OPENDDE && m == "opendde");
#if LF_SPARSE_GRID80_WIDE_SM89
    // Leave Ada FP8, the FP32 reference and OpenBind-0's separate fitted attention untouched.
    const bool wideFixed = wideFixedModel && (ccOf() != 89 ||
        (proc().noFp8 && !proc().f32 && (m == "boltz2" || m == "rosettafold3")));
#else
    const bool wideFixed = wideFixedModel;
#endif
#if LF_SPARSE_GRID80_ADAPTIVE
    // Keep already-ON fixed K=128 models (OpenBind-0, Boltz-2, RoseTTAFold-3) on their fast fixed-K path;
    // apply Adaptive-K (K in {128, 192, 256, dense}) to the remaining D=32 dense AF3 models under --approx.
    const bool wideAdaptModel = !wideFixedModel &&
        (m == "protenix2" || m == "mol1" || m == "opendde" || m == "opendde_v2");
    sparsegrid80::WIDE_ADAPT_ON = sparseAllowed() && wideAdaptModel && sparsegrid80::wideAdaptReady();
    sparsegrid80::WIDE_ON = (sparseAllowed() && wideFixed && sparsegrid80::wideReady()) ||
                            sparsegrid80::WIDE_ADAPT_ON;
#else
    sparsegrid80::WIDE_ON = sparseAllowed() && wideFixed && sparsegrid80::wideReady();
#endif
    if (sparsegrid80::WIDE_ON) (void)fl90::pvOvfDev();
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
    sg80WideSafeModel = sg80_wide_safe::enabled()
        ? sg80_wide_safe::classifyModel(m.c_str())
        : sg80_wide_safe::Model::None;
#endif
#if LF_SPARSE_GRID80_LONG
    const bool wideLongAllowed = sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
                                 !proc().f32 && ccOf() == 80 && sparsegrid80::wideLongEnvEnabled();
#if LF_SPARSE_GRID80_ADAPTIVE
    sparsegrid80::WIDE_LONG_ADAPT_ON = wideLongAllowed && wideAdaptModel && sparsegrid80::wideAdaptLongReady();
    sparsegrid80::WIDE_LONG_ON = (wideLongAllowed && wideFixed && sparsegrid80::wideLongReady()) ||
                                 sparsegrid80::WIDE_LONG_ADAPT_ON;
#else
    sparsegrid80::WIDE_LONG_ADAPT_ON = false;
    sparsegrid80::WIDE_LONG_ON = wideLongAllowed && wideFixed && sparsegrid80::wideLongReady();
#endif
    if (sparsegrid80::WIDE_LONG_ON) (void)fl90::pvOvfDev();
#endif
#endif
#endif
#if LF_TRIBG16
    tribg16::ON = sparseAllowed() &&
                  (LF_TRIBG16_ALL_MODELS || m == "openbind0" || m == "boltz2" || m == "rosettafold3") &&
                  tribg16::ready();
#endif
#if LF_SPARSE_GRID80_D64
    const bool d64SparseModel = (m == "chai1") || (LF_SPARSE_GRID80_D64 >= 2);
    sparsegrid80_d64::ON = sparseAllowed() && d64SparseModel &&
                           sparsegrid80_d64::ready() && sparsegrid80_d64::prepareCfg(STREAM);
    if (sparsegrid80_d64::ON) {
      (void)fl90::pvOvfDev();  // allocate before graph capture
      static LF_TLS bool d64Hooked = false;
      if (!d64Hooked) {
        FORGET_HOOKS.push_back([] { sparsegrid80_d64::releaseCfg(); ++MEM_GEN; });
        d64Hooked = true;
      }
    }
#endif
#if LF_TRILSE16
    trilse16::ON = sparseAllowed() && !proc().f32 &&
#if LF_TRICENT16
                   approxAllowed(3) &&  // Each dropped tile contributes a centroid. Grouping is reserved for level 3.
#endif
                   (LF_TRILSE16_ALL_MODELS || m == "openbind0" || m == "boltz2" || m == "rosettafold3") &&
                   trilse16::ready();
    trilse16::clearChainFloor();
#endif
    diffdrv::configureForModel(m, framesDir.empty(), embeddingsOnly, samples);
  }
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));     // (chai-1's adaptive LayerNorm form, for every atom and token stack)
  diffdrv::ensurePreparedAdaFp8(fast);
  // (the arithmetic it runs in and the --approx level: a kept log says which mode it timed, MAIZE)
  const bool eight = fp8Tensor() || fp8Asked90() || int8Asked();
  const std::string level = lfmath::allowApprox() ? " --approx=" + std::to_string(processSettingsHeld().approx) : "";
  printf("loaded %zu entries in %.1f s; %d tokens (%s%s%s)\n", M.index.size(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
         (int)M.meta("batch.tokens"), proc().f32 ? "32-bit" : eight ? "8-bit kernels" : "16-bit", level.c_str(), sparseAllowed() ? " --spatt" : "");

  // One denoiser call on AF3's own inputs, against AF3's own output.
  for (const char* which : {"denoise", "realdenoise"}) {
    std::string O = std::string("oracle.") + which + ".";
    if (!M.has(O + "output")) continue;
    int n = (int)M.meta("batch.tokens");
    for (const char* g : {"token_atoms_to_queries", "queries_to_keys", "queries_to_token_atoms", "tokens_to_queries", "tokens_to_keys"}) {
      std::string o = O + "inputs." + g + ":gather_idxs";
      std::string mine = std::string(g) == "token_atoms_to_queries" ? "batch.tokenAtomsToQueries.indices"
        : std::string(g) == "queries_to_keys" ? "batch.queriesToKeys.indices"
        : std::string(g) == "queries_to_token_atoms" ? "batch.queriesToTokenAtoms.indices"
        : std::string(g) == "tokens_to_queries" ? "batch.tokensToQueries.indices" : "batch.tokensToKeys.indices";
      size_t len = M.len(mine), diff = 0;
      if (M.len(o) != len) { printf("  gather %s: length %zu vs %zu\n", g, M.len(o), len); continue; }
      for (size_t i = 0; i < len; ++i) diff += (int)M.f(o)[i] != M.i(mine)[i];
      printf("  gather %-24s %zu of %zu differ from the batch\n", g, diff, len);
    }
    float* single = upload(M.f(O + "inputs.single"), M.len(O + "inputs.single"));
    float* pair = upload(M.f(O + "inputs.pair"), M.len(O + "inputs.pair"));
    float* sIn = upload(M.f(O + "inputs.sInputs"), M.len(O + "inputs.sInputs"));
    float* pos = upload(M.f(O + "inputs.posNoisy"), M.len(O + "inputs.posNoisy"));
    float* seqm = upload(M.f(O + "inputs.seq_mask"), n);
    float noise = (float)M.meta(O + "noise");
    auto s0 = std::chrono::steady_clock::now();
    float* out = diffdrv::denoiseOnce(single, pair, sIn, seqm, pos, noise);
    CK(cudaDeviceSynchronize());
    printf("denoise (sigma %.3f) %.1f ms\n", noise, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    check(which, out, M.len(O + "output"), O + "output");
    diffdrv::clearCache();
  }

  // The confidence head on AF3's own inputs, against AF3's own outputs.
  if (M.has("oracle.confidence.stages.out.full_pae") && M.flag("trunk.dialect.structuralTokens")) {
    // OpenDDE's own head, on the dump's own (synthesised) inputs - token-agnostic, no extra bias
    const std::string I = "oracle.confidence.stages.in.";
    int n = (int)M.meta("oracle.confidence.tokens"), dense = (int)M.meta("oracle.confidence.slots");
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    std::vector<float> hc(M.f(I + "coordinates"), M.f(I + "coordinates") + M.len(I + "coordinates"));
    float* coords = upload(hc.data(), hc.size());
    std::vector<float> seq(M.f(I + "seqMask"), M.f(I + "seqMask") + n), pm((size_t)n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pm[(size_t)i * n + j] = seq[i] * seq[j];
    float* seqm = upload(seq.data(), n); float* pairm = upload(pm.data(), pm.size());
    DdeConfidence c = lfheads::ddeConfidence(pair, single, tf, coords, seqm, pairm, nullptr, n, dense, n);
    auto cmp = [&](const char* label, const std::vector<float>& mine, const std::string& o) {
      if (!M.has(o) || M.len(o) != mine.size()) { printf("  %-24s (no oracle)\n", label); return; }
      printf("  %-24s relRMS %.3e\n", label, relRms(mine.data(), M.f(o), mine.size()));
    };
    cmp("confidence pLDDT", c.plddt, "oracle.confidence.stages.out.predicted_lddt");
    cmp("confidence PAE", c.pae, "oracle.confidence.stages.out.full_pae");
    cmp("confidence PDE", c.pde, "oracle.confidence.stages.out.full_pde");
  } else if (M.has("oracle.confidence.stages.out.full_pae")) {
    int n = (int)M.meta("batch.tokens");
    const std::string I = "oracle.confidence.stages.in.";
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    float* beta = upload(M.f(I + "pseudoBeta"), M.len(I + "pseudoBeta"));
    std::vector<float> seq(M.f(I + "seqMask"), M.f(I + "seqMask") + n), pm((size_t)n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pm[(size_t)i * n + j] = seq[i] * seq[j];
    float* seqm = upload(seq.data(), n); float* pairm = upload(pm.data(), pm.size());
    std::vector<float> aug;
    if (M.has(I + "positions")) {           // (helixfold3's head: the structure itself, under the oracle's augmentation)
      HF3_CONF_POSITIONS = M.f(I + "positions");
      aug.assign(M.f(I + "augmentRotation"), M.f(I + "augmentRotation") + 9);
      aug.insert(aug.end(), M.f(I + "augmentTranslation"), M.f(I + "augmentTranslation") + 3);
      HF3_CONF_AUGMENT = aug.data();
    }
    ConfidenceOut c = lfheads::confidenceHead(pair, single, tf, beta, seqm, pairm, n);
    HF3_CONF_POSITIONS = nullptr; HF3_CONF_AUGMENT = nullptr;
    auto cmp = [&](const char* label, const std::vector<float>& mine, const std::string& o) {
      if (!M.has(o) || M.len(o) != mine.size()) { printf("  %-24s (no oracle)\n", label); return; }
      printf("  %-24s relRMS %.3e\n", label, relRms(mine.data(), M.f(o), mine.size()));
    };
    // 🔴 pLDDT ON THIS DUMP'S RANDOM INPUTS IS ILL-CONDITIONED: a 1e-6 relative change to the
    // input single moves it by 7.2e-3 relRMS, so ~1e-2 is all this comparison can resolve.
    // PAE and PDE are well-conditioned and are the check; a fold's mean pLDDT is the other.
    cmp("confidence pLDDT", c.plddt, "oracle.confidence.stages.out.predicted_lddt");
    {
      std::vector<float> masked = c.plddt, theirs(M.f("oracle.confidence.stages.out.predicted_lddt"),
        M.f("oracle.confidence.stages.out.predicted_lddt") + c.plddt.size());
      const float* am = M.f("batch.predDenseAtomMask");
      for (size_t i = 0; i < masked.size(); ++i) if (!am[i]) masked[i] = theirs[i] = 0;
      printf("  %-24s relRMS %.3e\n", "  over real atoms", relRms(masked.data(), theirs.data(), masked.size()));
    }
    cmp("confidence PAE", c.pae, "oracle.confidence.stages.out.full_pae");
    cmp("confidence PDE", c.pde, "oracle.confidence.stages.out.full_pde");
    if (M.has("oracle.confidence.stages.out.ptm"))     // (helixfold3's frame-weighted pTM and ipTM, as model.py scores them)
      printf("  %-24s %.6f (oracle %.6f)   ipTM %.6f (oracle %.6f)\n", "confidence pTM", c.ptm,
             M.f("oracle.confidence.stages.out.ptm")[0], familyIptm(c.iptm), M.f("oracle.confidence.stages.out.iptm")[0]);
    else
      // (the scores reduced from that head, beside the reference's own: pTM, ipTM and Nucleo's ptm_rna)
      printf("  %-24s pTM %.6f  ipTM %.6f  pTM(RNA) %.6f\n", "confidence scores", c.ptm, c.iptm, c.ptmRna);
  }

  // OpenDDE's expander and refiner on the structural oracle's own residue-level inputs
  if (M.has("oracle.structural.stages.in.single") && M.flag("trunk.dialect.structuralTokens")) {
    const std::string I = "oracle.structural.stages.in.";
    int nRes = (int)M.meta(I + "single.shape0");
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    printf("structural stage on the oracle's inputs:\n");
    Structural s = lfheads::expandStructural(single, pair, tf, nRes, false);
    for (float* p : {s.single, s.pair, s.targetFeat, s.bias, s.seqMask, s.pairMask, single, pair, tf}) CK(cudaFree(p));
  }

  // Reject unsupported jobs on every rank before target features, memory probes or shared trunk allocation.
  if (mg::WORLD > 1 &&
      (M.flag("trunk.dialect.parallelPairformer") || M.flag("trunk.dialect.structuralTokens") || !serveDir.empty())) {
    if (mg::RANK == 0) fprintf(stderr, "several GPUs fold one job at a time, and not chai-1 or OpenDDE yet\n");
    return 1;
  }
  // target_feat from the batch: per-atom conditioning and the atom cross-attention encoder.
  int tokens = (int)M.meta("batch.tokens");
  {   // (the short-of-room rule's multiple for this input: common.cuh, LF_SHORT_PAIR_FAST)
    const std::string m = family.empty() ? "" : af3bundle::dialectName(family);
    const int pc = (int)M.meta("trunk.embedder.pairChannels");
    // (not with --save-embeddings, whose pair is widened after the trunk, nor a pair loaded from a file)
    // (nor an affinity job: its head holds nine f32 pairs of its own - CODEX)
    const bool qualifies = launchWorld == 1 && fast && keep16 && !saveEmbeddings && !saveInterchainEmbeddings && !embeddingsOnly && loadPairPath.empty() && affinityChain.empty() &&
                           ((pc == 128 && (m == "openbind0" || m == "boltz2" || m == "rosettafold3" || m == "alphafold3")) || (pc == 256 && LF_SHORT_PAIR_FAST_256 && m == "protenix2")) && pairStays16(tokens, pc, fast, keep16);
    size_t atoms = 0;
    if (qualifies && M.has("batch.predDenseAtomMask")) {
      const float* am = M.f("batch.predDenseAtomMask");
      for (size_t i = 0, e = M.len("batch.predDenseAtomMask"); i < e; ++i) atoms += am[i] != 0.f;
    }
    int templates = 0;
    if (M.has("template.passes"))
      for (int t = 0; t < (int)M.meta("template.passes"); ++t) templates += M.meta("template." + std::to_string(t) + ".repeat") != 0.;
    size_t msaRows = (size_t)std::min<double>(msaCap, M.meta("batch.numMsa", 0));
#if LF_SHORT_PAIR_BOLTZ_POOL
    // makeTrunk caps each pass at the available rows. Keep foldFits' 1,024-row allowance for shallow pools.
    if (qualifies && m == "boltz2" && msaRows > 1024 && M.has("batch.sequences") && !M.flag("trunk.dialect.msaNativeSample"))
      msaRows = (size_t)std::min<double>(msaRows, std::max<double>(1024, M.meta("batch.sequences")));
#endif
    SHORT_PAIR_TIMES = shortPairTimesFor(qualifies, tokens, atoms, msaRows, templates > 0, pc);
    if (qualifies && SHORT_PAIR_TIMES != 18) SHORT_PAIR_KEEP = (size_t)1 << 30;
    SHORT_PAIR_OWN = 0;        // (pairStays16 may have asked by the old multiple, before the keep was set)
  }
  // (on one GPU the fit check comes first, before the atom encoder and a language model's tower: asked after them, an
  // input far past the card ran out in them instead of being refused - OpenDDE and chai-1 at 20,000 tokens on an A100)
  // (OpenDDE's own first: its structural tokens, ~2 a residue, are its peak, and asked second a probe past the card
  // was told the residues' limit, 3,562 on a 40 GB A100, where 3,392 is then refused by this one at ~1,829)
  const bool loadEmbeddings = !loadPairPath.empty();
  FIT_ONE_RUN = seedList.size() * samples == 1;     // (foldFits: a Hopper card's 8-bit line is higher for one run)
  if (mg::WORLD == 1 && !embeddingsOnly && !openddeFits(tokens, fast)) return 1;
  const int pairCh = (int)M.meta("trunk.embedder.pairChannels");
  Trunk pairProbe{}; pairProbe.n = tokens; pairProbe.C = pairCh;
#if LF_PARK_ESM2
  // Re-evaluate with the room for the live tower and for the parked tower.
  auto keepsPairForFit = [&]() {
    return !loadEmbeddings &&
           ((embeddingsOnly && !pairFp32 && fast && pair16Eligible(pairProbe)) ||
            (!saveEmbeddings && !saveInterchainEmbeddings && pairStays16(tokens, pairCh, fast, keep16)));
  };
  const int deepLastPass = M.flag("trunk.dialect.recycleFromInit") ? std::max(1, recycles) - 1 : recycles;
  const bool deepPair16 = fast && !pairFp32 && pair16Eligible(pairProbe);
  // Chai-1's ESM2 3B int8 tower (~2.83 GB) is read only once in buildTargetFeat(), then sits idle through the
  // trunk, diffusion, and confidence stages. Under LF_PARK_ESM2=1, park esmSeg ONLY when live-ESM2 fit checks fail
  // (zero unnecessary reloads on jobs that already fit). Uses pre-saturation signed memory adjustments so cold,
  // --batch, and --serve see identical room, and enforces a live-stage preflight before input upload / target_feat
  // so --serve refuses cleanly instead of hitting lfExit(1).
  const bool hasEsmRes = mg::WORLD == 1 && !esmBundle.empty() && esmSeg < (int)M.segs.size() && M.segs[esmSeg].residentBytes > 0;
  size_t esmTotalRes = 0, esmMaxChain = 0;
  if (M.has("esm.chainLengths")) {
    const int* lens = M.i("esm.chainLengths");
    const size_t chains = M.len("esm.chainLengths");
    for (size_t c = 0; c < chains; ++c) {
      const size_t L = lens[c] > 0 ? (size_t)lens[c] : 0;
      esmTotalRes += L;
      if (L > esmMaxChain) esmMaxChain = L;
    }
  }
  const bool needsEsmTower = hasEsmRes && M.flag("trunk.dialect.chaiTokenEmbedding") &&
                             !M.has("batch.esmEmbeddings") && esmTotalRes > 0;
  auto ensureEsmLive = [&]() {
    if (!hasEsmRes || !M.residentParked(esmSeg)) return;
    releaseScratch();
    trimPool();
    pages::trim();
    std::string err;
    if (!M.unparkResidentSeg(esmSeg, err)) lfFailJob("cannot restore ESM2 weights to the device: " + err);
  };
  // Canonicalize unused-tower residency across cold, --batch, and --serve: jobs that never read ESM2
  // (precomputed batch.esmEmbeddings or zero-protein-chain inputs) always park esmSeg before fit checks
  // so cold and served invocations see identical physical room.
  if (hasEsmRes && !needsEsmTower && M.residentLiveBytes(esmSeg)) {
    const size_t freed = M.parkResidentSeg(esmSeg);
    if (freed && proc().mem) fprintf(stderr, "  unused ESM2 parked before target_feat: %.2f GB\n", freed / 1e9);
  }
  bool willParkEsm = false;
#if LF_PARK_ESM2 == 2
  bool proactivePark = false;
#endif
  if (needsEsmTower) {
    const int64_t liveDelta = -(int64_t)M.residentParkedBytes(esmSeg);
    const size_t savedOwn = SHORT_PAIR_OWN;
    if (!SHORT_PAIR_ROOM && !SHORT_PAIR_OWN && liveDelta != 0)
      SHORT_PAIR_OWN = std::max<size_t>(1, shortPairRoomHere(liveDelta));
    const bool livePairKeeps16 = keepsPairForFit();
    SHORT_PAIR_OWN = savedOwn;
    const bool fitsLive = foldFits(tokens, pairCh, livePairKeeps16, /*quiet=*/true, liveDelta) &&
                          (loadEmbeddings || deepMsaFits(tokens, pairCh, fast, seedList, deepLastPass, deepPair16, liveDelta, /*quiet=*/true));
    willParkEsm = !fitsLive;
#if LF_PARK_ESM2 == 2
    // Proactive lever-flip trigger: compute BOTH live and parked counterfactuals from ONE pre-restore
    // snapshot without mutating LEVERS or ROOM_ANSWERED, deriving every phase-specific deduction from
    // exact trunk.cuh / atom.cuh / pairtrack.cuh metadata and DeepMsaPlan so cold, prior-parked,
    // --batch, and --serve make identical physical memory decisions on non-Hopper fast Chai-1 folds.
    parkesm2::ProactiveJob job;
    job.fitsLive = fitsLive; job.embeddingsOnly = embeddingsOnly; job.loadEmbeddings = loadEmbeddings;
    job.fast = fast; job.pair16 = deepPair16; job.pairFp32 = pairFp32;
    job.hopper = hopperKernels(); job.groupedOuterProduct = M.flag("trunk.dialect.groupedOuterProduct");
    job.cc = ccOf(); job.pairChannels = pairCh; job.tokens = tokens; job.recycles = recycles;
    if (parkesm2::proactiveEligible(LF_PARK_ESM2, job)) {
      size_t fSnap = 0, tCard = 0; deviceMemInfo(&fSnap, &tCard);
      for (auto& [name, slot] : SCRATCH) fSnap += slot.second;
      const int64_t liveD = -(int64_t)M.residentParkedBytes(esmSeg);
      const int64_t parkD = +(int64_t)M.residentLiveBytes(esmSeg);
      const size_t fLiveSnap = addSignedSaturating(fSnap, liveD);
      const size_t fParkSnap = addSignedSaturating(fSnap, parkD);

      // Query exact DeepMsaPlan floor & short-pair clamp for BOTH counterfactuals without mutating globals:
      bool clampLive = false, clampPark = false;
      size_t deepFloorLive = 0, deepFloorPark = 0, clampRemLive = 0, clampRemPark = 0;
      (void)deepMsaFits(tokens, pairCh, fast, seedList, deepLastPass, deepPair16, liveD, /*quiet=*/true,
                        &clampLive, &deepFloorLive, &clampRemLive);
      (void)deepMsaFits(tokens, pairCh, fast, seedList, deepLastPass, deepPair16, parkD, /*quiet=*/true,
                        &clampPark, &deepFloorPark, &clampRemPark);

      const int Cs = (int)M.meta("trunk.embedder.singleChannels");
      const int Cm = (int)M.meta("trunk.embedder.msaChannels");
      const int F  = (int)M.meta("trunk.embedder.targetFeatWidth");
      const int P  = (int)M.meta("batch.sequences");
      int Smax = std::min(P, msaCap);
      if (M.has("batch.numMsa")) Smax = std::min(Smax, (int)M.meta("batch.numMsa"));
      if (M.flag("trunk.dialect.chaiMsaFeatures") && M.has("batch.numMsa")) {
        const int asked = (int)M.meta("batch.numMsa");
        Smax = std::min(P, asked < 1024 ? asked : CHAI_MSA_DEPTH);
      }

      const size_t pairs = (size_t)tokens * (size_t)tokens;
      const size_t pairElem = deepPair16 ? 2u : 4u;
      const size_t zBytes = pairs * (size_t)pairCh * pairElem;
      const size_t perChunk = std::max<size_t>(1, std::min(pairs, (size_t)CHUNK / (size_t)pairCh));
      // Retained TARGET_FEAT_STRUCTURE growth across folds (atom.cuh:3738-3746):
      const size_t tfStructNeed = (size_t)tokens * (size_t)F;
      const size_t tfStructGrowth = tfStructNeed > TARGET_FEAT_STRUCTURE_HAVE
          ? (tfStructNeed - TARGET_FEAT_STRUCTURE_HAVE) * sizeof(float) : 0;
      // Live scratch kept through buildTargetFeat -> runTrunk (tf.token + tf.cat + targetFeat = ~4*tfBytes):
      const size_t tfBytes = (size_t)tokens * (size_t)F * sizeof(float);
      const size_t tfScratchLive = 4u * tfBytes;
      // Exact makeTrunk + trunkMsa persistent allocations live at msa.prePairOnCard (trunk.cuh:877,988-1023):
      const size_t msaActBytes   = (size_t)Smax * (size_t)tokens * (size_t)Cm *
                                   (msa16Eligible(fast, Cm, false) ? sizeof(__nv_bfloat16) : sizeof(float));
      const size_t singleBytes   = 2u * (size_t)tokens * (size_t)Cs * sizeof(float);
      const size_t pairMaskBytes = pairs * sizeof(float);
      const size_t msaStageBytes = (size_t)Smax * (size_t)tokens *
                                   (M.meta("batch.msaPairedBits", 0) > 0 ? 16u : 12u);
      const size_t fixedPreMsa = zBytes + msaActBytes + singleBytes + tfBytes + tfScratchLive +
                                 tfStructGrowth + pairMaskBytes + msaStageBytes +
                                 M.pendingInputBytes() + pendingCacheBytes();

      // Exact non-tight embed() scratch retained through msa.prePairOnCard & tri.whole (trunk.cuh:1408-1414,6120):
      const size_t embRetained = pairs * (size_t)pairCh * sizeof(half) +
                                 perChunk * (size_t)pairCh * sizeof(float) +
                                 (deepPair16 ? perChunk * (size_t)pairCh * sizeof(float) : 0);

      // Exact prevPairOneRow sizing when !shortPair (trunk.cuh:520-533,988-996):
      const bool oneRowRecycle = M.meta("trunk.dialect.recycleMcDropout", 0) <= 0 &&
                                 LF_RECYCLE_FROM_PAIR && !M.has("oracle.trunk.stages.z_before_prev");

      // Exact gopm.whole reservation & operand size (trunk.cuh:3219-3249):
      size_t gopmRes = 0;
      if (M.has("trunk.msaBlocks.0.outerProductMean.outerChannels")) {
        const int O = (int)M.meta("trunk.msaBlocks.0.outerProductMean.outerChannels");
        const int G = (int)M.meta("trunk.msaBlocks.0.outerProductMean.groups", 1);
        const int K = G > 0 ? O / G : 0;
        const bool in8  = fast && fp8Asked90() && Smax > 32 && gopm8::hasGrouped8(Cm, O, K);
        const bool in16 = fast && !in8 && gopm::has(Cm, O, K);
        if (in8)       gopmRes = 2u * (size_t)(Smax + 64) * (size_t)tokens * (size_t)O;
        else if (in16) gopmRes = 2u * (size_t)Smax * (size_t)tokens * (size_t)O * sizeof(half);
        else           gopmRes = 2u * (size_t)Smax * (size_t)tokens * (size_t)O * sizeof(float);
      }

      const size_t spare = spareKept(tCard, 8);
      size_t liveRoom = shortPairRoomHere(liveD);
      size_t parkRoom = shortPairRoomHere(parkD);
      if (clampLive && clampRemLive) liveRoom = std::min(liveRoom, clampRemLive);
      if (clampPark && clampRemPark) parkRoom = std::min(parkRoom, clampRemPark);
      const bool shortLive = SHORT_PAIR_TIMES > 0 &&
                             (double)pairs / SHORT_PAIR_SHARE * (double)pairCh * 4.0 * SHORT_PAIR_TIMES > (double)liveRoom;
      const bool shortPark = SHORT_PAIR_TIMES > 0 &&
                             (double)pairs / SHORT_PAIR_SHARE * (double)pairCh * 4.0 * SHORT_PAIR_TIMES > (double)parkRoom;
      const size_t floorLive = shortLive ? blockedTriBFloor(tokens, pairCh, fast) : 0;
      const size_t floorPark = shortPark ? blockedTriBFloor(tokens, pairCh, fast) : 0;
      const size_t prevPairLive = shortLive ? 0 : (oneRowRecycle ? (size_t)pairCh * pairElem : zBytes);
      const size_t prevPairPark = shortPark ? 0 : (oneRowRecycle ? (size_t)pairCh * pairElem : zBytes);

      const size_t msaReq = 2u * zBytes + (size_t)((double)pairs * (double)pairCh * 6.5);
      const size_t np = ((size_t)tokens + 15u) / 16u * 16u;
#if LF_TRI_WHOLE_FIT_FIX
      const size_t ld = trianglePlaneSize(tokens, pairCh);
      const size_t triBase = fp8Tensor()
          ? (6u * ld * ld * (size_t)pairCh + TRI_FP8_WS_LIMIT)
          : 8u * np * np * (size_t)pairCh;
#else
      const size_t triBase = 8u * np * np * (size_t)pairCh;
#endif
      // Exact non-tight msaatt. live scratch retained across msaAttention -> tri.whole when !isShort (trunk.cuh:3777-3815,3883-3894,4023):
      const int msaHeads = M.has("trunk.msaBlocks.0.msaAttention1.heads")
          ? (int)M.meta("trunk.msaBlocks.0.msaAttention1.heads") : 8;
      const int msaDim = M.has("trunk.msaBlocks.0.msaAttention1.dimension")
          ? (int)M.meta("trunk.msaBlocks.0.msaAttention1.dimension") : 32;
      const int msaWd = msaHeads * msaDim;
      const size_t ldw = ((size_t)tokens + 7u) / 8u * 8u;
      const bool chaiPwa = LF_CHAI_PWA && Cm == 64 && msaHeads == 8 && msaDim == 32 &&
                           tokens > 512 && Smax >= 1024 && ccMajor() >= 8 &&
                           !hasW("trunk.msaBlocks.0.msaAttention1.outputProjectionBias") &&
                           lenW("trunk.msaBlocks.0.msaAttention1.outputProjection") == (size_t)msaWd * (size_t)Cm;
      const bool msaFused = chaiPwa && msa8::fits(msaDim);
      const size_t lnWholeBytes = (size_t)Smax * (size_t)tokens * (size_t)Cm * sizeof(half);
      const size_t msaWholeBytes = (size_t)Smax * ((size_t)(msaFused ? 2u : 4u) * (size_t)tokens + ldw) * (size_t)msaWd * sizeof(half);
      const size_t chunkSc = std::max<size_t>(1, std::min<size_t>((size_t)Smax, (size_t)CHUNK / ((size_t)tokens * (size_t)std::max(msaWd, Cm))));

      auto predLevers = [&](size_t f0, bool isShort, size_t prevPairB, size_t flr, size_t dFloor, bool& msaW, bool& triW) {
        const size_t preMsa = fixedPreMsa + prevPairB + (isShort ? 0 : embRetained);
        const size_t fMsa = f0 > preMsa ? f0 - preMsa : 0;
        msaW = fMsa > msaReq + spare + flr;
        // trunk.cuh:3231-3249,3777-3815,3883-3894,4008-4024:
        // - If isShort: gopm. & msaatt. are released before tri.whole, so gopmRes counts ONLY via othersReserved if gopmFits.
        // - If !isShort: gopm.lg16/rg16 ALWAYS stay live (even if gopm.whole declined!) AND msaatt.ln (full Smax rows for Chai
        //   parallelTransition!) + flat + wh + vg/vh/oh(/gated) stay live!
        const size_t fAfterMsa = fMsa > (msaW ? zBytes : 0) ? fMsa - (msaW ? zBytes : 0) : 0;
        const size_t gopmFloor = isShort ? flr : dFloor;
        const bool gopmFits = gopmRes > 0 && fAfterMsa > gopmRes + spare + gopmFloor;
        size_t msaAttRetained = 0;
        if (!isShort) {
          const size_t fForMsaAtt = fAfterMsa > gopmRes ? fAfterMsa - gopmRes : 0;
          const bool msaBlocked = msaFused || !(fForMsaAtt > msaWholeBytes + lnWholeBytes + pendingCacheBytes() + spare + gopmFloor);
          const size_t Sc = msaBlocked ? chunkSc : (size_t)Smax;
          msaAttRetained = lnWholeBytes +
                           pairs * (size_t)msaHeads * sizeof(float) +
                           (size_t)msaHeads * (size_t)tokens * ldw * sizeof(half) +
                           Sc * ((size_t)(msaFused ? 2u : 4u) * (size_t)tokens + ldw) * (size_t)msaWd * sizeof(half);
        }
        const size_t gopmCostAtTri = isShort ? (gopmFits ? gopmRes : 0) : gopmRes;
        const size_t liveBeforeTri = zBytes + (isShort ? 0 : (gopmRes + msaAttRetained));
        const size_t othersAtTri   = isShort ? gopmCostAtTri : 0;
        const size_t fTri = fAfterMsa > liveBeforeTri ? fAfterMsa - liveBeforeTri : 0;
        triW = fTri > triBase + othersAtTri + spare + flr;
      };
      bool msaLive = false, triLive = false, msaPark = false, triPark = false;
      predLevers(fLiveSnap, shortLive, prevPairLive, floorLive, deepFloorLive, msaLive, triLive);
      predLevers(fParkSnap, shortPark, prevPairPark, floorPark, deepFloorPark, msaPark, triPark);
      // target_feat's preflight BEFORE the fit below is committed (park_esm2_policy.h). Nothing from here to
      // buildTargetFeat allocates but the tower's own restore, so its answer stands until then.
      const esm2::Tower tw = esm2::tower();
      parkesm2::TargetFeatStage stage;
      stage.pendingInput = M.pendingInputBytes(); stage.spare = spareKept(tCard, 20);
      stage.esmTotalRes = esmTotalRes; stage.esmMaxChain = esmMaxChain;
      stage.tokens = tokens; stage.towerChannels = tw.C; stage.towerFfn = tw.ffn;
      proactivePark = parkesm2::parksProactively((!msaLive && msaPark) || (!triLive && triPark), stage, fSnap,
                                                 M.residentParkedBytes(esmSeg));
      if (proactivePark) willParkEsm = true;
    }
#endif
    // Restore before fit checks when the job needs the tower and will keep it live.
    if (!willParkEsm && M.residentParked(esmSeg)) ensureEsmLive();
  }
  const int64_t parkExtra = willParkEsm ? (int64_t)M.residentLiveBytes(esmSeg) : 0;
  if (willParkEsm && parkExtra && !SHORT_PAIR_ROOM && !SHORT_PAIR_OWN)
    SHORT_PAIR_OWN = std::max<size_t>(1, shortPairRoomHere(parkExtra));
  const bool pairKeeps16 = keepsPairForFit();
  if (mg::WORLD == 1 && !foldFits(tokens, pairCh, pairKeeps16, false, parkExtra)) return 1;
  // Keep foldFits() ahead of deepMsaFits() so token-count refusals take precedence; under keep16==false
  // pre-clamp pairKeeps16 is conservatively stricter and TRUNK_PAIR16 re-evaluates after clamping.
  bool deepClamped = false;
  if (mg::WORLD == 1 && !loadEmbeddings && !deepMsaFits(tokens, pairCh, fast, seedList, deepLastPass, deepPair16, parkExtra, false, &deepClamped)) return 1;
  const size_t deepClampVal = deepClamped ? SHORT_PAIR_OWN : 0;
#else
  const bool pairKeeps16 = !loadEmbeddings &&
                           ((embeddingsOnly && !pairFp32 && fast && pair16Eligible(pairProbe)) ||
                            (!saveEmbeddings && !saveInterchainEmbeddings && pairStays16(tokens, pairCh, fast, keep16)));
  if (mg::WORLD == 1 && !foldFits(tokens, pairCh, pairKeeps16)) return 1;
  // Keep foldFits() ahead of deepMsaFits() so token-count refusals take precedence; under keep16==false
  // pre-clamp pairKeeps16 is conservatively stricter and TRUNK_PAIR16 re-evaluates after clamping.
  const int deepLastPass = M.flag("trunk.dialect.recycleFromInit") ? std::max(1, recycles) - 1 : recycles;
  const bool deepPair16 = fast && !pairFp32 && pair16Eligible(pairProbe);
  if (mg::WORLD == 1 && !loadEmbeddings && !deepMsaFits(tokens, pairCh, fast, seedList, deepLastPass, deepPair16)) return 1;
#endif
  bool tf32 = F32_TF32; F32_TF32 = false;          // target_feat once, in full f32: it feeds everything
  if (savePlm && (mg::WORLD > 1 || !serveDir.empty() || out == "/dev/null" || inputs.size() != 1 ||
                  !M.flag("trunk.dialect.chaiTokenEmbedding") || M.has("batch.esmEmbeddings") || !M.len("esm.chainLengths"))) {
    fprintf(stderr, "--save-plm-embeddings requires one local Chai-1 protein job with its ESM2 tower\n");
    return 1;
  }
#if LF_PARK_ESM2
#if LF_PARK_ESM2 == 2
  // (a proactive park has passed this preflight already, and being optional may never refuse the job)
  if (proactivePark) {
    ensureEsmLive();
  } else
#endif
  if (willParkEsm && needsEsmTower) {
    // Preflight mandatory input upload + actual ESM2/target_feat workspace (sized from esm.chainLengths so
    // cropped proteinContext chains are accounted for accurately) against physically reclaimable live memory
    // (excluding LASTING_BYTES and the 2.83 GB parking credit) so --serve refuses cleanly at job level.
    size_t fNow, tCard; deviceMemInfo(&fNow, &tCard);
    for (auto& [name, slot] : SCRATCH) fNow += slot.second;
    const size_t fLive = addSignedSaturating(fNow, -(int64_t)M.residentParkedBytes(esmSeg));
    const esm2::Tower tw = esm2::tower();
    const double N = (double)(esmMaxChain + 2);
    const double C = (double)tw.C, F = (double)tw.ffn;
    const double esmRowsEmb = ((double)std::max<size_t>(1, esmTotalRes) + (double)tokens) * C * 4.0;
    const double esmChainAct = N * (6.0 * C * 4.0 + F * 4.0 + std::max(C, F) * 2.0) + N * N * 4.0;
    const double atomAndW16 = (double)tokens * 65536.0 + (double)(size_t(128) << 20);
    const double liveStageNeed = (double)M.pendingInputBytes() + esmRowsEmb + esmChainAct + atomAndW16 + (double)spareKept(tCard, 20);
    if (liveStageNeed > (double)fLive) {
      fprintf(stderr, "%d tokens (max ESM2 chain %zu) do not fit beside live ESM2 weights for target_feat: needs ~%.1f GB and %.1f GB is free\n",
              tokens, esmMaxChain, liveStageNeed / 1e9, (double)fLive / 1e9);
      F32_TF32 = tf32;
      return 1;
    }
    if (M.residentParked(esmSeg)) ensureEsmLive();
  }
#endif
  float* tfDev = buildTargetFeat(savePlm ? out : "");
#if LF_PARK_ESM2
  if (willParkEsm) {
    const size_t freed = M.parkResidentSeg(esmSeg);
    if (freed && proc().mem)
      fprintf(stderr, "  ESM2 parked off the device: %.2f GB\n", freed / 1e9);
    SHORT_PAIR_OWN = deepClampVal;
    ROOM_ANSWERED.clear();
  }
#endif
  int tfWidth = (int)M.meta("trunk.embedder.targetFeatWidth");
  F32_TF32 = tf32;
  check("target_feat", tfDev, (size_t)tokens * tfWidth, "oracle.trunk.stages.target_feat");
  if (mg::WORLD > 1) {    // (one room for every rank's short-of-room choices: common.cuh)
    SHORT_PAIR_ROOM = std::max<size_t>(1, mg::minOverRanks(shortPairRoomHere()));
    if (proc().mem && mg::RANK == 0)
      fprintf(stderr, "  memory room for the ordinary paths %.2f GB, every rank's least\n", SHORT_PAIR_ROOM / 1e9);
  }
  // several GPUs, REPLICATED: every rank runs the whole trunk alone - nothing exchanged - then the samples and their
  // confidence heads are dealt as on a sharded pair. Chosen for a fold that fits one GPU with several samples, short,
  // on a slow link, where the split trunk's exchanges cost more than they save: on 4 x A6000 (PCIe, pushes ~17 GB/s)
  // 988 tokens x 5 samples took 13.7 s so against 17.1 sharded (18.8 on one GPU), 2,964 took 186.8 against 139.7 - the
  // crossover not measured, ~1,700 (their geometric middle); over NVLink (~60 GB/s) the split trunk wins at 988 already.
  const size_t nRuns = seedList.size() * samples;
  const size_t batchRuns = std::max<size_t>(samples, 10);
  bool replicaMsaRoom = true;
#if LF_FOLD_FITS_V2
  // makeTrunk reserves the whole native pool on every rank even on passes drawing very few rows.
  // Only the pair is split. Count a lower bound on simultaneous arrays, before timing the link.
  if (mg::WORLD > 1 && MSA_DRAW != "prefix" && M.flag("trunk.dialect.msaNativeSample") &&
      M.meta("batch.numMsa", 0) >= 1024 && M.meta("batch.sequences") > 1024) {
    size_t f, t; deviceMemInfo(&f, &t);
    for (auto& [name, slot] : SCRATCH) f += slot.second;
    const size_t least = mg::minOverRanks(f);
    const int rows = (int)M.meta("batch.sequences");
    const double channels = M.meta("trunk.embedder.msaChannels") + 3.0 + (M.meta("batch.msaPairedBits", 0) > 0);
    const double common = (double)rows * tokens * channels * 4 + (double)tokens * tokens * 4;  // incl. pairMask
    const double pairRow = (double)tokens * pairCh * 2;     // at least bf16
    const double shard = common + sh::maxStored(tokens) * pairRow;
    if (shard > least) {
      if (mg::RANK == 0)
        fprintf(stderr, "%d tokens with %d MSA rows need at least %.2f GB per GPU even sharded, %.2f GB available "
                "on the smallest rank - try --max-msa below 1024\n", tokens, rows, shard / 1e9, least / 1e9);
      return 1;
    }
    replicaMsaRoom = common + tokens * pairRow <= least;
  }
#endif
  bool repl = false;
  if (mg::WORLD > 1 && replicaMsaRoom && nRuns > 1 && nRuns <= batchRuns) {
    const int Cp = (int)M.meta("trunk.embedder.pairChannels");
    if (tokens < 1700 && mg::minOverRanks(foldFits(tokens, Cp, pairStays16(tokens, Cp, fast, keep16), true))) {
      const double rate = mg::pushRate();
      repl = rate < 30e9;
      if (mg::RANK == 0) printf("several GPUs: pushes at %.1f GB/s a GPU - %s\n", rate / 1e9,
                                repl ? "the trunk whole on each, the samples dealt" : "the pair sharded");
    }
  }
  if (repl) sh::ON = false;
  if (mg::WORLD > 1 && !repl) {
    // (no split form of a triangle with biases, helixfold3's, nor of a template stack whose triangles are wider inside than
    // their pair, helixfold3's and protenix1's 128 hidden on 64 channels: the output projection there is not square)
    const std::string tmplOut = "trunk.template.blocks.0.triangleMultiplicationOutgoing.outputProjection";
    const size_t tmplLen = hasW(tmplOut) ? lenW(tmplOut) : 0, tmplSide = (size_t)std::llround(std::sqrt((double)tmplLen));
    // Match the block count in trunk.cuh. Replicated trunks can still run the mixer.
    if ((sh::ON && M.has("trunk.pairMixerBlocks.0.singleChannels")) ||
        M.flag("confidence.hf3") || tmplSide * tmplSide != tmplLen) {
      if (mg::RANK == 0) fprintf(stderr, "this model has no split trunk yet: fold it on one GPU (no --gpus)\n");
      return 1;
    }
  }
  // Replication needs a whole trunk on every rank. Agree before any rank moves on.
  if (!(mg::WORLD > 1 && sh::ON) && !mg::minOverRanks(foldFits(tokens, pairCh, pairKeeps16))) return 1;
  // (an input featurised for another model has none of the structural tokens OpenDDE folds on past its trunk)
  if (M.flag("trunk.dialect.structuralTokens") && !embeddingsOnly) {
    if (!M.has("sbatch.tokens")) {
      fprintf(stderr, "this input was prepared for another model: it has no structural tokens (sbatch.*), which OpenDDE "
                      "folds on. Prepare it again for this model\n");
      return 1;
    }
    // Frames and final coordinates both gather from the structural slots. Check the map once, before sampling.
    const int ns = (int)M.meta("sbatch.tokens"), dense = (int)M.meta("batch.dense", 0);
    if (tokens <= 0 || ns <= 0 || dense <= 0 || M.meta("sbatch.dense", dense) != dense)
      lfFailJob("the residue and structural batches need positive token counts and the same number of slots per token");
    const size_t count = (size_t)tokens * dense, slots = (size_t)ns * dense;
    const char* mask = M.has("sbatch.predDenseAtomMask") ? "sbatch.predDenseAtomMask" : "batch.predDenseAtomMask";
    if (!M.has(mask) || M.len(mask) < slots) lfFailJob("the structural atom mask is shorter than the structural slots");
    const char* key = "structural.residueAtomGather";
    if (!M.has(key) || M.len(key) < count) lfFailJob("the structural atom map is shorter than the residue slots");
    const int* gather = M.i(key);
    for (size_t a = 0; a < count; ++a)
      if (gather[a] >= 0 && (size_t)gather[a] >= slots)
        lfFailJob("residue slot " + std::to_string(a) + " points past the structural slots");
  }
  if (!embeddingsOnly && !openddeFits(tokens, fast)) return 1;
  // several GPUs on a sharded pair: the diffusion runs whole on every rank (oneCardPast) where the fold would fit one
  // of them (the one with least room, so that every rank answers alike) AND it is short or batches several
  // samples; else sharded - its tokens split over the ranks with one sample (diffusionTransformer), which on fences
  // that stay on the device costs a block one exchange of k and v: a simulated rank of 8 runs 2,964 tokens' 25 steps
  // in 207 ms against 525 whole, and 988 tokens' 200 steps in 555 against 1,116 (on a box the fences add a few us
  // each, 24 a step - hence not below 512).
  const bool oneSample = seedList.size() * samples == 1;
  // ...and the diffusion's own floor with the pair whole beside it - the bf16 pair, its f16 LayerNorm'd copy, the
  // encoder's projection and a super block's biases: 1.5x the f32 pair, measured. foldFits's trunk floor (1.15x) said a
  // 10,344-token fold fit an 80 GB A100 and its whole diffusion wanted ~85 GB; sharded, several samples batch as well
  const auto wholeDiffusionFits = [](int n, int C) {
    size_t f, t; deviceMemInfo(&f, &t);
    const double shared = (double)n * n * C * 2 / mg::WORLD + 2.0 * mg::SEGMENT;     // (the rank's own rows and shared segments stay)
    return (double)n * n * C * 4 * 1.5 + shared + (double)spareKept(t, 20) <= (double)f;
  };
  const bool oneCardPast = mg::WORLD > 1 && sh::ON && (tokens < 512 || !oneSample) &&
    mg::minOverRanks(foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"), pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16), true) &&
                     wholeDiffusionFits(tokens, (int)M.meta("trunk.embedder.pairChannels")));
  // Only rank 0 allocates the gathered pair in pairOntoRank0. All peers leave before the head.
  const bool confOnRank0 = mg::WORLD > 1 && sh::ON && !confidenceShardable();
  if (confOnRank0) {
    const bool fits = mg::RANK != 0 || foldFits(tokens, pairCh, pairStays16(tokens, pairCh, fast, keep16), true);
    if (!fits)
      fprintf(stderr, "this model's confidence head has no sharded form yet, and a %d-token pair does not fit GPU 0\n", tokens);
    if (!mg::minOverRanks(fits)) return 1;
  }
  if (mg::WORLD > 1 && sh::ON) {
    // The other ranks leave after one batch, even when each takes a whole pair for the sampler.
    // Refuse before the trunk and before any samples from that first batch are written.
    const size_t limit = oneCardPast ? batchRuns : 10;
    if (nRuns > limit) {
      fprintf(stderr, "a sharded pair: at most %zu seed x sample runs in one batch, got %zu\n", limit, nRuns);
      return 1;
    }
    SHORT_PAIR_SHARE = mg::WORLD;      // (a rank holds its rows of the pair from here)
  }
  const bool allowPair16 = fast && !pairFp32 && !loadEmbeddings;
  t = makeTrunk(nullptr, msaCap, allowPair16, tfDev, loadEmbeddings, fast && !loadEmbeddings);
  // (each pass's MSA rows are drawn from a seed's stream: the fold below runs a trunk a seed where they are - seedGroups)
  t.drawSeed = seedList[0];
  // (its atom encoder's scratch given back at once where the pair is large - nothing reads it once target_feat is
  // built, and held into the template stack it was 3.4 GB of a simulated rank of 4's out-of-memory at 10,868 tokens)
  releaseScratch({ "targetFeat.encoder.", "enc.", "apl." });
  if (mg::WORLD > 1) {
    // several GPUs (--gpus=N, multigpu.cuh): the trunk pair in a buffer every rank can read, the pair updates'
    // work split between them; the rest of the fold on rank 0
    if (repl) printf("trunk: whole on each of %d GPUs, the samples dealt\n", mg::WORLD);
    else GRAPHS = false;                                        // (a capture cannot hold a host barrier)
    if (repl) { if (!framesDir.empty()) { fprintf(stderr, "a replicated trunk: no --frames yet\n"); return 1; } }
    else if (sh::ON) {
      // phase 2: the pair sharded by rows (makeTrunk gave each rank its slab); the trunk on slabs, its pair gathered
      // onto rank 0 after the last pass
      if (!framesDir.empty() || recycleTolerance > 0) { fprintf(stderr, "a sharded pair: no --frames or --recycle-tolerance yet\n"); return 1; }
      printf("trunk: the pair sharded over %d GPUs, %d rows here\n", mg::WORLD, t.shardRows);
    } else {
    const size_t pc = (size_t)t.n * t.n * t.C;
    mg::Shared& sp = mg::shared("trunk.pair", pc * 4);          // (f32's room: the pair may be held either way)
    freeEither(t.pair); t.pair = (float*)sp.local;
    CK(cudaMemsetAsync(t.pair, 0, pc * 4, STREAM));
    mg::SPLIT = &sp;
    printf("trunk: the pair updates over %d GPUs\n", mg::WORLD);
    }
  }
  memReport("trunk built");
  MEM_PHASE = "trunk";
  printf("trunk: %d tokens, %d MSA rows, pair %d, single %d, msa %d; %s path\n", t.n, t.S, t.C, t.Cs, t.Cm,
         fast ? "f16" : "f32");
  if (t.native && t.drawn) printf("trunk: protenix's MSA draw - a count of 1 to %d rows afresh each pass\n", t.Smax);
  else if (t.drawn) printf("trunk: the %d MSA rows drawn from %d afresh each pass (%s)\n", t.S, t.P, t.slot ? "slot" : t.drawMode.c_str());
  if (!embeddingsOnly) {
    const bool chai = M.flag("trunk.dialect.chaiSampler");
    const char* upd = diffusion.multistep ? "multistep" : diffusion.exponential ? "exponential" : "euler";
    const char* sch = chai && !diffusion.scheduleGiven ? "karras" : (diffusion.geometric ? "geometric" : "karras");
    printf("sampler: %s/%s%s%s\n", upd, sch, chai && CHAI_SECOND_ORDER ? " (second-order)" : "",
           diffusion.churn ? "" : " (no-churn)");
  }
  // (protenix's MC dropout on the recycled pair: decided once a seed - mcDropoutApplies - so its trunk is the seed's own)
  const double mcOdds = M.meta("trunk.dialect.recycleMcDropoutOdds", 0);
  const bool mcPossible = t.mcThreshold > 0 && mcOdds > 0;
  // the fold's pair in bf16 where every stack takes it (pair16Eligible)
  const bool want16 = allowPair16 && pair16Eligible(t);
  if (pairFp32) printf("trunk: the pair in fp32\n");
  if (want16) printf("trunk: the pair in bf16\n");
  if (t.m16) printf("trunk: the msa in bf16\n");
  // 🔴 A TRUNK A SEED, WHERE THE TRUNK DEPENDS ON THE SEED. AlphaFold 3 runs its whole model once a seed, so every
  // seed's trunk draws its own MSA rows each pass (shared/af3/msa-draw.js); one trunk for every seed was the first
  // seed's draws under all of them. Where nothing is drawn - an alignment no deeper than the rows a pass reads, chai-1,
  // an AF3 dump - every seed's trunk is the same trunk, and it is run once for all of them as before.
  std::vector<std::vector<uint64_t>> seedGroups;
  // (several GPUs keep one trunk: their ranks are dealt out of the trunk's pair once it is done - not yet a trunk a seed)
  if (!loadEmbeddings && (t.drawn || mcPossible) && mg::WORLD == 1) for (uint64_t s : seedList) seedGroups.push_back({ s });
  else seedGroups.push_back(seedList);
  const int G = (int)seedGroups.size();
  if (G > 1) printf("trunk: one a seed (%d seeds), each drawing its own MSA rows\n", G);
  else if (!loadEmbeddings && (t.drawn || mcPossible) && seedList.size() > 1)
    printf("trunk: one for every seed on several GPUs, its MSA rows drawn from seed %llu's stream\n", (unsigned long long)seedList[0]);
  auto foldStart = std::chrono::steady_clock::now();
  // what a fold's seed groups add up to: the ranking, the best sample (and its trunk's contact map), the times
  double expandMs = 0, refineMs = 0;
  double diffMs = 0, confMs = 0, bestScore = -1e30, trunkMs = 0; int best = 0; uint64_t bestSeed = seedList[0];
  StructureScores bestSS{ false, 0.0 };
  ConfidenceOut conf;
  std::vector<float> x, bestContact; std::string bestPath;      // (bestPath: the best sample's own file, with several)
  std::vector<std::string> ranking;
  FrameStreamer frames;
  // 🔴 A SEED GROUP WHOSE HALF-PRECISION ACCUMULATORS OVERFLOWED IS RUN AGAIN. flash90's P V in half accumulators (fl90::PV_HACC) can
  // overflow on a row no bound of ours excludes, and what it then writes may be finite and wrong, so nothing downstream can
  // tell: the kernels raise a device flag instead, read here after the trunk and after a batch's host work (fl90::pvOverflowed). Raised, nothing of
  // the group is kept, f32 accumulators are set for the rest of this fold, and the group runs again from its inputs as a later
  // seed's starts - zero recycled state, its own captures. The times printed include the run thrown away, and say so. Several
  // GPUs (the ranks leave after the trunk), --frames (streamed as the steps run) and --embeddings-only (no samples) keep f32 accumulators from the start.
  // On Volta the half triangle reports nonfinite row sums during the centre norm. It uses the
  // same overflow slot, so PV_HACC_OFF routes the repeat through the bf16 arm.
  fl90::resetJobPvHacc();
  diffdrv::resetJobBg80Used();
  fl90::clearPvOvfDev();      // (closes standalone dead-drain across resetJobPvHacc even if PV_HACC_OFF/!PV_HACC_USED skipped pvOverflowed)
  fl90::PV_HACC_HOLD = mg::WORLD > 1 || !framesDir.empty() || embeddingsOnly;
  prof::Window trace;
  bool pvRedo = false; int pvRedone = 0;
  // Decide once for all seed groups, sample batches and possible overflow retries.
  const auto low16 = embeddingsOnly ? DiffLow16::Off : diffdrv::planDiffLow16(steps, diffusion);
  const bool keepBias16 = low16 != DiffLow16::Off;
#if LF_PV_STAGE_RETRY
  int pvStageRedone = 0;
  // Restrict wide accumulation to the failed work. The next sample,
  // subsequent seed groups and the next served job retain their policy.
  struct WideRetry {
    bool saved = fl90::PV_HACC_OFF;
    WideRetry() { fl90::PV_HACC_OFF = true; }
    ~WideRetry() { fl90::PV_HACC_OFF = saved; }
  };
#endif
  for (int gi = 0; gi < G; ++gi) {
    const bool lastGroup = gi + 1 == G;
    bool pvOverflow = false;
    t.drawSeed = (uint32_t)seedGroups[gi][0];     // (the high word is the sample's index, sampleSeed: not the trunk's)
    t.mcOn = mcPossible && lf::mcDropoutApplies(t.drawSeed, mcOdds);
    if (t.mcOn) printf("trunk: protenix's MC dropout on the recycled pair (seed %llu)\n", (unsigned long long)t.drawSeed);
    if (gi == 0 && !pvRedo) {
      foldStart = std::chrono::steady_clock::now();
      expandMs = refineMs = diffMs = confMs = trunkMs = 0; bestScore = -1e30; best = 0; bestSeed = seedList[0]; bestSS = StructureScores{ false, 0.0 };
      conf = ConfidenceOut{}; x.clear(); bestContact.clear(); bestPath.clear(); ranking.clear();
    }
    if (gi > 0 || pvRedo || t.p16 != want16) {   // a fresh fold (or seed, or a group run again): the trunk restarts from zero recycled state
      size_t pp = (size_t)t.n * t.n * t.C;
      if (!t.pair && !want16) t.pair = dalloc(pp);     // (left parked by the last fold)
      if (!loadEmbeddings) {
        usePair16(t, want16);   // (in place, the pair is the recycled one; zeroed)
        if (t.prevSingle) CK(cudaMemsetAsync(t.prevSingle, 0, (size_t)t.n * t.Cs * 4, STREAM));
      }
      t.pass = 0;
    }
    // (what the groups before this one left, which a group thrown away goes back to: copied only where a batch is ranked with another of the
    // group's still to run. A group's first batch is looked at for an overflow before anything of it is ranked - CODEX)
    struct Kept { double score; int best; uint64_t seed; StructureScores ss; size_t ranked; ConfidenceOut conf; std::vector<float> x, contact, affX; decltype(affinityIptm) affIptm; std::string path; };
    std::optional<Kept> kept;
    bool bestHere = false;        // (the best sample so far is this group's)
    std::function<void(const char*, const float*, size_t)> none = [](const char*, const float*, size_t) {};
    // an input carrying the trunk's oracle (LocalFold's export-model.mjs --oracle) has its first pass's seams checked
    // against it - what the trunk-only mode (no --fold, removed) did; a fold's input carries none
    std::function<void(const char*, const float*, size_t)> seam = [&](const char* name, const float* d, size_t n) {
      std::string tap = std::string("oracle.trunk.stages.tap.") + name;
      check(name, d, n, M.has(tap) ? tap : std::string("oracle.trunk.stages.") + name);
    };
    const bool trunkOracle = M.has("oracle.trunk.stages.target_feat");
    auto clock = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    size_t pairs = (size_t)t.n * t.n;
    const bool profiling = profile;
    if (profiling && gi == 0) trace.start();
    ++SCORE_ATOMS_GEN;                                // (this fold's input: its atoms are read once, scores.cuh)
    // Each seed group needs fresh counters and a new time origin, including in --serve.
    if (STAGES) { STAGE_MS.clear(); stage(nullptr); }
    auto f0 = clock();
    // A recycle pass is ~1000 launches with identical shapes and pointers, so from the second pass on
    // it replays as one CUDA graph, captured from that pass (the first has sized every scratch buffer)
#if LF_MOL1_NARROW_GRAPH
    Mol1NarrowGraph molGraph;   // owned by this seed and this overflow attempt
    Mol1NarrowGraph* narrowGraph = nullptr;
#endif
    auto recyclePass = [&]() {
      if (!t.inPlaceRecycle && !recycleFromPair(t)) {   // (in place, the pair already is the recycled pair: see embed;
        prevRowWhole(t, "the recycle copy");                // recycleFromPair, embed's LN reads the pair before the sum)
        CK(cudaMemcpyAsync(t.prevPair, t.pair, pairs * t.C * (t.p16 ? 2 : 4), cudaMemcpyDeviceToDevice, STREAM));
      }
      CK(cudaMemcpyAsync(t.prevSingle, t.single, (size_t)t.n * t.Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
#if LF_MOL1_NARROW_GRAPH
      if (narrowGraph) runTrunk<half>(t, none, narrowGraph);
      else
#endif
      if (fast) runTrunk<half>(t, none); else runTrunk<float>(t, none);
    };
    // (the sampler's while loop, sampler.cuh: its eager step alone on the second stream costs nothing after it)
    ST_EAGER_LOOP = CUDART_VERSION >= 12040 && hopperKernels() && GRAPHS && !STAGES && framesDir.empty() && diffusion.motifFile.empty() &&
                    !diffusion.multistep && !M.flag("trunk.dialect.realignSampler") && steps >= 2 && mg::WORLD == 1;
    cudaGraphExec_t trunkGraph = nullptr;
    struct GraphExecGuard {
      cudaGraphExec_t& g;
      ~GraphExecGuard() noexcept {
        if (g) { cudaGraphExecDestroy(g); g = nullptr; }
      }
    } trunkGraphGuard{trunkGraph};
    // --frames: each pass's contact map too (the page shows the trunk's after every recycle, before the
    // sampler has a structure), computed on the device, quantised to a byte a pair and tapped (AsyncTap):
    // contacts-PP-of-NN.u8, n*n bytes, probability * 255
    // The structure frames follow the first seed. Later trunks would replace its maps under the same names.
    const bool tapFrames = gi == 0 && !framesDir.empty();
    const bool tapContacts = tapFrames && !loadEmbeddings && M.has("batch.contactClasses");
    if (tapFrames) TAP().dropped = 0;
    struct FrameTapGuard {
      bool active = false;
      ~FrameTapGuard() noexcept {
        if (!active) return;
        try { TAP().shrink(); } catch (...) {}
      }
    } frameTapGuard{tapFrames};
    // chai-1 counts its recycles as TOTAL passes (chai-lab's num_trunk_recycles, af3-any-model's num_trunk_passes),
    // where AlphaFold 3's are passes after the first: the page's 3 is chai-lab's own default of 3 passes
    const int lastPass = M.flag("trunk.dialect.recycleFromInit") ? std::max(1, recycles) - 1 : recycles;
    if (tapContacts) TAP().reserve(lastPass + 1, (size_t)t.n * t.n);
    auto afterPass = [&](int pass) {
      if (!tapContacts) return;
      int bins = (int)M.meta("trunk.distogram.bins");
      size_t pairs = (size_t)t.n * t.n;
      float* logits = scratch<float>("disto.logits", pairs * bins);
      distogram(t, logits);
      float* probs = scratch<float>("disto.contact", pairs);
      contactProbsK<<<blocks(pairs), 256, 0, STREAM>>>(logits, contactBinsDevice(t.n, bins), t.pairMask, probs, pairs, bins);
      unsigned char* bytes = scratch<unsigned char>("disto.contact8", pairs);
      quantiseK<<<blocks(pairs), 256, 0, STREAM>>>(probs, bytes, pairs, 1.f / 255);
      std::string path = framesDir + "/contacts-" + (pass < 10 ? "0" : "") + std::to_string(pass) + "-of-"
                         + (lastPass + 1 < 10 ? "0" : "") + std::to_string(lastPass + 1) + ".u8";
      TAP().offer({{bytes, pairs}}, [path, pairs](const char* host, const std::vector<size_t>&) { writeWhole(path, host, pairs); });
    };
    // --recycle-tolerance: stop once two consecutive passes moved the distogram's predicted distances less than it
    // (the page's rule, shared/af3/feature-convergence.js shouldStopRecycling - one crossing is not enough, GB1's trunk
    // dips under 0.5 A and then moves 1.09 A); off (0) by default, as on the page
    std::vector<double> changes;
    int passesRun = lastPass + 1;
    auto converged = [&](int pass) {
      if (recycleTolerance <= 0 || pass == lastPass) return false;
      double c = distogramChange(t, pass);
      changes.push_back(c);
      size_t k = changes.size();
      if (!std::isfinite(c) || k < 3 || !std::isfinite(changes[k - 1]) || !std::isfinite(changes[k - 2]) ||
          changes[k - 1] >= recycleTolerance || changes[k - 2] >= recycleTolerance) return false;
      printf("trunk: converged at %.2f A after %d passes\n", changes[k - 1], pass + 1);
      passesRun = pass + 1;
      return true;
    };
    auto trunkRoom = [&] {     // (after trunkMsa where there is a trunk: the room is what its MSA leaves)
      LEVERS.clear(); MEM_PHASE = "trunk";
      TRANS_HEADS = {};      // (a served job that threw inside a block leaves it armed with its own buffers)
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12 && defined(LF_AF3_MAIN_TU)
      mx8w12::FUSE_GOUT = {};
#endif
#if LF_MXFP8_GOUT_SM12 && LF_GOUT_IF2_SM12 && defined(LF_AF3_MAIN_TU)
      mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && LF_TRIOUT_ROWIN_SM12 && defined(LF_AF3_MAIN_TU)
      mx8to12::TRI_ROW_IN = {};
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      goutgin12::FUSE = {};
#endif
      SCRATCH_DIRECT = shortPair((size_t)t.n * t.n, t.C);
      LEVER_FLOOR = (!loadEmbeddings && SCRATCH_DIRECT) ? blockedTriBFloor(t.n, t.C, fast) : 0;
      ROOM_ANSWERED.clear();     // (a fold's own eager answers only: a resident server's last job asked on another card state)
      diffdrv::resetInputFold();
#if LF_TRI_PURE32_I8
      {
        // One decision per fold, from length and total card memory alone (never live free memory):
        // every triangle contraction in the fold takes the same path and served jobs match cold ones.
        const int npFold = (t.n + 15) / 16 * 16;
        const size_t need = trimul_pure32_i8::scratchBytes(npFold, t.C);
        trimul_pure32_i8::foldOn = trimul_pure32_i8::modelOn && int8Asked() &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            trimul_pure32_i8::eligible(ccOf(), npFold, (size_t)npFold * npFold, t.C) &&
            need <= cardBytes() / LF_TRI_PURE32_MEM_DIV &&
            trimul_pure32_i8::ready();
        // The buffer and the overflow flag exist before anything is recorded as a graph.
        if (trimul_pure32_i8::foldOn) { (void)scratch<unsigned char>(trimul_pure32_i8::workKey, need); (void)fl90::pvOvfDev(); }
      }
#endif
#if LF_TRI_QUAD
      {
        static LF_TLS bool triQuadHooked = false;
        if (!triQuadHooked) {
          FORGET_HOOKS.push_back([] { triquad::forget(); });
          triQuadHooked = true;
        }
        const int npFold = (t.n + 15) / 16 * 16;
        const size_t need = triquad::scratchBytes(npFold, t.n, t.C);
        bool wantQuad = triquad::modelOn && sparseAllowed() && fast && !sharded(t) && lastPass > 0 &&
            !shortPair((size_t)t.n * t.n, t.C) &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            triquad::eligible(ccOf(), t.n, npFold, (size_t)npFold * npFold, t.C) &&
            need <= cardBytes() / LF_TRI_QUAD_MEM_DIV &&
            triquad::ready();
        if (wantQuad) {
          unsigned char* tqBuf = scratch<unsigned char>(triquad::workKey, need, false);
          if (tqBuf) (void)fl90::pvOvfDev();
          else wantQuad = false;
        }
        triquad::beginFold(t.n, npFold, t.C, wantQuad);
      }
#endif
    };
    if (loadEmbeddings) {
      trunkRoom();
      if (!readNpyToDevice(loadSinglePath, t.single, {(size_t)t.n, (size_t)t.Cs}) ||
          !readNpyToDevice(loadPairPath, t.pair, {(size_t)t.n, (size_t)t.n, (size_t)t.C}))
        return 1;
      TRUNK_PAIR16 = false;
      passesRun = 0;
      printf("trunk: bypassed (loaded %s, %s)\n", loadSinglePath.c_str(), loadPairPath.c_str());
    } else {
    if (!sharded(t)) trunkMsa(t);     // (given back after the last trunk's passes)
    trunkRoom();
#if LF_FG2R_QK16 && LF_FG2R_SM86 && !defined(LF_BUILD_NO_SM86) && !defined(LF_SCRATCH_PROOF)
    // #2220. Size once for the full input, even if a later grid call uses fewer rows.
    // The scratch stays private to this stream and outlives every graph using it.
    struct Qk16Scope { ~Qk16Scope() { fg2r86_qk16::work = {}; } } qk16Scope;
    fg2r86_qk16::work = {};
    if (fast && !proc().f32 && proc().approx == 2 && !sparseAllowed() && ccOf() == 86 &&
        LF_FA2_A16 && !SCRATCH_DIRECT && !SCRATCH_NS && !SCRATCH_TALLY && !sharded(t) && mg::WORLD == 1 &&
        !pvRedo && !trunkOracle && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
        t.n >= 64 && t.n <= 4096 && t.C == 128 && ownModelName() == "openbind0" &&
        M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension", 0) == 32 &&
        fg2r86::ready(false) && fg2r86_qk16::nativeImage()) {
      const int heads = (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads", 0);
      if (heads >= 1 && heads <= 16) {
        const char* key = fg2r86_qk16::workKey;
        const size_t count = fg2r86_qk16::Work::elements(t.n, heads), bytes = count * sizeof(half);
        if (bytes <= cardBytes() / 16 && roomFor(bytes + pendingCacheBytes() + othersReserved(key), {{key, bytes}})) {
          half* buf = scratchNamed<half>(key, count, false);
          SCRATCH_ASKED.erase(key);
          if (buf) fg2r86_qk16::work = {buf, t.n, heads, STREAM};
        }
      }
    }
#endif
#if (LF_B2_VG16_REUSE || LF_B2_VG8_REUSE) && !defined(LF_SCRATCH_PROOF)
    // (Not in a process's first fold, where the new buffer can cost more than the reuse saves: H100, 400 tokens, trunk 870 -> 911 ms in
    //  8 bits and 1,120 -> 1,175 in 16; 1,000 tokens with 2 recycles, 1,207 -> up to 1,423.)
    static int foldsHere = 0;
    const int foldsBefore = foldsHere++;
    const bool fixedB2 = fast && t.p16 && t.C == 128 && t.Cm == 64 && t.n >= 200 && t.n <= 1024 && lastPass > 0 &&
        t.S > 1024 && t.S <= 8192 && t.S == t.P && t.S == t.Smax && !t.drawn && !t.native && !t.slot && !t.mcOn &&
        !trunkOracle && !STAGES && !SCRATCH_DIRECT && !sharded(t) && mg::WORLD == 1 && !pvRedo &&
        !proc().f32 && proc().approx == 2 && !sparseAllowed() && ccOf() == 90 &&
        !family.empty() && af3bundle::dialectName(family) == std::string("boltz2") && cardBytes() >= (size_t(64) << 30) &&
        foldsBefore > 0;
#if LF_B2_VG16_REUSE
    t.vg0 = {};
    t.vg0.enabled = fixedB2 && t.n <= 600 && proc().noFp8;
#endif
#if LF_B2_VG8_REUSE
    t.vg8 = {};
    t.vg8.enabled = fixedB2 && fp8Asked90();
#endif
#endif
#if LF_MOL1_NARROW_INPLACE && !defined(LF_SCRATCH_PROOF)
    t.allowInPlaceNarrow = SCRATCH_DIRECT && fast && !proc().f32 && !t.mcOn && !trunkOracle &&
        !STAGES && !sparseAllowed() && mg::WORLD == 1 && !family.empty() &&
        af3bundle::dialectName(family) == std::string("mol1");
#endif
#if LF_MOL1_MSA_NARROW && !defined(LF_SCRATCH_PROOF)
    // Tight native draws run eagerly. Leave all captured storage unchanged.
    t.allowMsaNarrow = SCRATCH_DIRECT && fast && t.native && t.drawn && t.p16 && t.C == 448 &&
        !t.mcOn && !trunkOracle && !STAGES && !sparseAllowed() && mg::WORLD == 1 &&
        hopperKernels() && fp8Asked90() && approxAllowed(2) && !family.empty() &&
        af3bundle::dialectName(family) == std::string("mol1");
#endif
#if LF_MOL1_NARROW_GRAPH && !defined(LF_SCRATCH_PROOF)
    // A native draw rules out capture of the full pass. Leave that decision
    // and its fixed-draw graph alone. Sparse plans can vary by pass.
    const bool narrowGraphArch = hopperKernels() || (LF_MOL1_NARROW_GRAPH_SM80 && ccOf() == 80 && (lastPass >= 7 || t.n >= 200));
    if (fast && t.native && t.p16 && t.C == 448 && lastPass >= 3 && !t.mcOn && !trunkOracle &&
        GRAPHS && !STAGES && !SCRATCH_DIRECT && !sparseAllowed() && mg::WORLD == 1 &&
        narrowGraphArch && !family.empty() && af3bundle::dialectName(family) == std::string("mol1"))
      narrowGraph = &molGraph;
    // Protenix-2 the same way: its MSA draw and MC dropout stay eager, its pairformer blocks replay as one graph
    // (H100, --fp8 --approx=2, same bytes: 400 tokens 1391.1 -> 1379.8 ms, 1000 tokens 7065.3 -> 7054.3 ms)
    else if (fast && t.p16 && (t.native || t.mcOn) && lastPass >= 3 && !trunkOracle && GRAPHS && !STAGES &&
             !SCRATCH_DIRECT && !sparseAllowed() && mg::WORLD == 1 && narrowGraphArch && !family.empty() &&
             af3bundle::dialectName(family) == std::string("protenix2"))
      narrowGraph = &molGraph;
#endif
    bool recycledEagerly = false, graphRefused = false;     // (a capture is sized by an eager recycle pass before it)
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    const auto& flashD16SpPol = flash_d16_sp::policy();
    const int flashD16SpLimit = flash_d16_sp::passLimit(lastPass, flashD16SpPol.passes);
    const auto flashD16BlockHasD16 = [&](const char* pfx) {
      return M.has(std::string(pfx) + ".pairAttention1.dimension") &&
             (int)M.meta(std::string(pfx) + ".pairAttention1.dimension") == 16;
    };
    int flashD16TmplLive = 0;
    if (M.has("template.passes")) {
      for (int k = 0; k < (int)M.meta("template.passes"); ++k) {
        if (M.meta("template." + std::to_string(k) + ".repeat") != 0.) ++flashD16TmplLive;
      }
    } else {
      flashD16TmplLive = 1;
    }
    const bool flashD16SpHasTmpl = (flashD16TmplLive > 0) &&
        (flashD16BlockHasD16("trunk.template.blocks.2") || flashD16BlockHasD16("trunk.template.blocks.0"));
    const bool flashD16SpModelD16 =
        flashD16SpHasTmpl ||
        flashD16BlockHasD16("trunk.msaBlocks.2") || flashD16BlockHasD16("trunk.msaBlocks.0") ||
        flashD16BlockHasD16("trunk.pairformerBlocks.2") || flashD16BlockHasD16("trunk.pairformerBlocks.0");
    const bool flashD16SpArchReady =
        sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
        flash_d16_sp::archSupported(ccOf()) && flash_d16_sp::ready(false);
    const bool flashD16SpJob = flashD16SpModelD16 && sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
        flash_d16_sp::jobPolicyEligible(
            fast, proc().f32, sparseAllowed(), lfmath::allowApprox(), proc().approx,
            ccOf(), flashD16SpArchReady, sharded(t), recycleTolerance, t.n, lastPass, flashD16SpPol);
    flash_d16_sp::STATE.resetJob();
    // Unwinding-safe RAII guard: resets TLS flags noexcept without cudaDeviceSynchronize()
    // (trunkGraph is destroyed noexcept by trunkGraphGuard; bMax/spBuf are freed by FORGET_HOOKS when idle).
    flash_d16_sp::FlashD16SpGuard flashD16SpGuard{flashD16SpJob};
    if (flashD16SpJob) {
      // Deterministic transactional pre-allocation (2.25 MiB fixed bounded buffers) before graph capture:
      // fails only the current job via lfFailJob on OOM (leaving --serve alive) instead of silently flipping sparse <-> dense.
      flash_d16_sp::prepareBuffers();
      if (M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
        flash_d16_sp::STATE.chainFloor = flash_d16_sp::computeChainFloorMask(
            M.i("batch.asymId"), t.n, flashD16SpPol.shortChain);
      }
    }
#endif
#if LF_FL_SP_PASSES != 0
    const int flSpLimit = !sparseAllowed() ? 0 : (LF_FL_SP_PASSES < 0) ? lastPass : std::min(LF_FL_SP_PASSES, lastPass);
    fl90::SPARSE_PASS = false;
#if LF_FL_SP_QK
    // The full packed 8-bit path chooses its selector before graph capture. Keep the final pass dense.
    fl90::SPARSE_QK_PASS = false;
    const bool qkJob = approxAllowed(2) && fast && hopperKernels() && fp8Asked90() && flSpLimit > 0 &&
        t.C == 128 && t.n >= 769 && t.n <= 2048 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED;
    if (qkJob) (void)fl90::spBufDev();
#endif
#if LF_FL_SP_SEER != 0
#if LF_FL_SEER_MEAN64
    seer::FL16_CHAIN_FLOOR_MASK = 0;
#if LF_FL8_SEER_OB_CAP6 && LF_FL_SEER_JOINT && LF_FL8_SP_SEER_4K
    // Reset per input, including mixed batches and served jobs.
    seer::OB_CAP6_ON = seer8Box && hopperKernels();
#endif
#endif
    // Gate the whole sparse pass, including the bias-only fallback and the graph transition.
    const bool seer8Base = seer8Model && fast && fp8Asked90() && lfmath::allowApprox() && flSpLimit > 0 &&
#if LF_FL_SP_QK
        !qkJob &&
#endif
        !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED;
#if LF_FL8_SP_SEER_4K != 0
    // The joint/mean path otherwise claims the entire v3 interval.
    // Decide before allocation so producer and consumer see one format.
    const bool wantMean8 = seer8Base && approxAllowed(2) && t.C == 128 &&
        !(LF_FL_SP_SEER_V3 && seer8Box && hopperKernels() && t.n >= LF_FL_SP_MIN_N && t.n <= seer::MAX_N) &&
        (t.n >= LF_FL8_SEER_4K_MIN_N
#if LF_FL8_SEER_SHORT
         || (seer8ShortModel && fl90::SEER_JOINT_MODEL && seer::short8Band(t.n))
#endif
        ) && t.n <= seer::MAX_N16 &&
        fl90::pv8tWillConsume(t.n, 4, 32) && M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
    const bool seer8MeanJob = wantMean8 && fl90::prepareSeer16(t.n);
#else
    constexpr bool wantMean8 = false, seer8MeanJob = false;
#endif
#if LF_FL8_SEER_WIDE
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    const bool wideSafeMetaOk = (seerWideSafeModel != seer_wide_safe::Model::None) &&
        ccOf() == 90 && seer_wide_safe::trunkChannelsMatch(seerWideSafeModel, t.C) &&
        fl90::gated4x4VScale(t.n, seerWideHeads, seer_wide_safe::HEAD_DIM) != 1.f &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.heads") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads") == seerWideHeads &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.dimension") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") == seer_wide_safe::HEAD_DIM;
    const bool seer8WideJob = (seerWideHeads > 0 || seerWideMsaHeads > 0) && fast && hopperKernels() && fp8Asked90() && lfmath::allowApprox() && approxAllowed(2) &&
        flSpLimit > 0 && !sharded(t) && recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        (seerWideSafeModel != seer_wide_safe::Model::None
             ? (wideSafeMetaOk && t.n >= LF_FL_SEER_WIDE_SAFE_MIN_N && t.n <= LF_FL_SEER_WIDE_SAFE_MAX_N)
             : (t.n >= LF_FL8_SEER_WIDE_MIN_N && t.n <= seer::MAX_N16)) &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
#else
    const bool seer8WideJob = (seerWideHeads > 0 || seerWideMsaHeads > 0) && fast && hopperKernels() && fp8Asked90() && lfmath::allowApprox() && approxAllowed(2) &&
        flSpLimit > 0 && !sharded(t) && recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        t.n >= LF_FL8_SEER_WIDE_MIN_N && t.n <= seer::MAX_N16 && M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
#endif
#else
    constexpr bool seer8WideJob = false;
#endif
    // Keep the previous selector outside the new policy. On allocation
    // refusal stay dense instead of trying the old fatal allocation.
    const bool seer8BoxJob = seer8Base && seer8Box && !wantMean8 && t.n >= LF_FL_SP_MIN_N && t.n <= seer::MAX_N;
    const bool seer8Job = seer8MeanJob || seer8BoxJob;
    if (seer8BoxJob) {
      (void)fl90::spBufDev();
      (void)seer::metaDev();
    }
#if LF_FL16_SP_SEER != 0
    const bool seer16Job = seer16Model && fast && approxAllowed(2) && lfmath::allowApprox() &&
        !fp8Asked90() && hopperKernels() && flSpLimit > 0 && t.C == 128 &&
        t.n >= LF_FL16_SEER_MIN_N && t.n <= seer::MAX_N16 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        fl90::kv16PackWillConsume(t.n, 4, 32) && M.has("batch.asymId") &&
        M.len("batch.asymId") == (size_t)t.n && fl90::prepareSeer16(t.n);
#else
    const bool seer16Job = false;
#endif
#if LF_FL16_SEER_WIDE != 0
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    const bool seer16WideJob = seer16WideModel && fast && approxAllowed(2) && lfmath::allowApprox() &&
        !fp8Asked90() && hopperKernels() && flSpLimit > 0 && t.C > 128 &&
        (seerWideSafeModel != seer_wide_safe::Model::None
             ? (wideSafeMetaOk && t.n >= LF_FL_SEER_WIDE_SAFE_MIN_N16 && t.n <= LF_FL_SEER_WIDE_SAFE_MAX_N)
             : (t.n >= LF_FL16_SEER_WIDE_MIN_N && t.n <= seer::MAX_N16 &&
                fl90::gated4x4VScale(t.n, t.C / 32, 32) != 1.f)) &&
        !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
#else
    const bool seer16WideJob = seer16WideModel && fast && approxAllowed(2) && lfmath::allowApprox() &&
        !fp8Asked90() && hopperKernels() && flSpLimit > 0 && t.C > 128 &&
        t.n >= LF_FL16_SEER_WIDE_MIN_N && t.n <= seer::MAX_N16 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        fl90::gated4x4VScale(t.n, t.C / 32, 32) != 1.f &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
#endif
#else
    constexpr bool seer16WideJob = false;
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
#if LF_FL64_SEER_H8
    const bool seerD64H8Job = seerD64H8Model && fast && approxAllowed(2) && lfmath::allowApprox() &&
        hopperKernels() && flSpLimit > 0 && t.C == 512 &&
        t.n >= LF_FL64_SEER_MIN_N && t.n <= seer::MAX_N16 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        (!fl90::PV_HACC_OFF || (fl90::PV_HACC_REFUSED && !pvRedo)) &&
        gemm16Sms() >= 114 && LF_FL64_2X2 &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.heads") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads") == 8 &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.dimension") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") == 64;
    // A packed 8-bit experiment also enables SPARSE_PASS. Keep Chai-1's 16-bit
    // fallback dense unless the user explicitly requested LF_FL64_SEER.
    const bool d64PackedOnly = seerD64H8Job ? false : (LF_FL64_SEER_AUTO && fp8Asked90());
    const bool seerD64H4Job = seerD64Model && !seerD64H8Model && fast && approxAllowed(2) && lfmath::allowApprox() &&
        hopperKernels() && flSpLimit > 0 && t.C == 256 &&
        t.n <= seer::MAX_N16 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        gemm16Sms() >= 114 &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n &&
        ((LF_FL64_SEER != 0 && !d64PackedOnly && t.n >= LF_FL64_SEER_MIN_N && LF_FL64_2X2 && LF_FLASH64_PVHACC) ||
         (LF_FL64_SEER8 != 0 && t.n >= LF_FL64_SEER8_MIN_N && fp8Asked90()));
    const bool seerD64Job = seerD64H4Job || seerD64H8Job;
#else
    // A packed 8-bit experiment also enables SPARSE_PASS. Keep its 16-bit
    // fallback dense unless the user explicitly requested LF_FL64_SEER.
    const bool d64PackedOnly = LF_FL64_SEER_AUTO && fp8Asked90();
    const bool seerD64Job = seerD64Model && fast && approxAllowed(2) && lfmath::allowApprox() &&
        hopperKernels() && flSpLimit > 0 && t.C == 256 &&
        t.n <= seer::MAX_N16 && !sharded(t) && recycleTolerance <= 0 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        gemm16Sms() >= 114 &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n &&
        ((LF_FL64_SEER != 0 && !d64PackedOnly && t.n >= LF_FL64_SEER_MIN_N && LF_FL64_2X2 && LF_FLASH64_PVHACC) ||
         (LF_FL64_SEER8 != 0 && t.n >= LF_FL64_SEER8_MIN_N && fp8Asked90()));
#endif
#else
    constexpr bool seerD64Job = false;
#endif
    bytes16::MODEL = bytes16::OWN && !seer16Job;    // (the selector's averages are written beside f16 queries alone)
#if LF_FL_SEER_MEAN64
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
    // Pick the consumer before allocating selector scratch or splitting graphs.
    int bwAlign = 0;
    if (fast && flSpLimit > 0 && t.C == 128 && t.n >= LF_FL8_SEER_4K_MIN_N && t.n <= seer::MAX_N16 &&
        (t.n + 63) / 64 >= 4 && (ccOf() == 100 || ccOf() == 120 || ccOf() == 121) &&
        fp8Attn() && approxAllowed(2) && lfmath::allowApprox() &&
#if LF_FL_SP_QK
        !qkJob &&
#endif
        !sharded(t) && recycleTolerance <= 0 && (MASK_ALL_ONES || !t.pairMask) &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        !M.flag("trunk.dialect.bf16TriAttBias") && gridFusedFits() &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.heads") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads") == seer::SELECTOR_HEADS &&
        M.has("trunk.pairformerBlocks.0.pairAttention1.dimension") &&
        (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") == 32 &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
#if LF_FL8_SP_SEER_SM100
      if (ccOf() == 100 && seer8Model && tc5a::ready()) bwAlign = 12;
#endif
#if LF_FL8_SP_SEER_SM12 && LF_FLASH8H_SM12 && LF_FP8_ATTN
      // Only the R4 default brings its own grid policy. Explicit experiments
      // keep their old length, card and LF_GRID_F32_APPROX_SM12 requirements.
#if LF_SEER_SM12_AUTO
      const bool wantSm12 = seer::sm12AutoEligible(ccOf(), t.n, seerSm12Model);
#else
      const bool wantSm12 = seer::sm12ExplicitEligible(ccOf(), LF_FL8_SP_SEER_SM12, seer8Model) && gridFp8Approx(128, t.n);
#endif
      if (wantSm12
#if LF_TRIATTN128_SM12 && LF_TA128_FUSED
          && !triattn128sm12::canTryFused("trunk.pairformerBlocks.2.pairAttention1", t.n, t.p16)
#endif
      ) bwAlign = 4;
#endif
    }
    const bool seerBwJob = bwAlign && blackwellSelectorReady(ccOf());
#else
    constexpr bool seerBwJob = false;
#endif
    const bool seerMeanJob = seer16Job || seer8MeanJob || seer8WideJob || seer16WideJob || seerD64Job || seerBwJob;
    // A served job can unwind out of recyclePass. Capture has ended by
    // then, but the executable and the per-group metadata still belong here.
    struct SeerGuard {
      bool active;
      cudaGraphExec_t& graph;
      ~SeerGuard() {
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
        BW_SELECTOR = {};
#if LF_SEER_SM12_AUTO
        SEER_SM12_GRID_N = -1;
#endif
#endif
        if (!active) return;
        if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; }
        CK(cudaDeviceSynchronize());
        fl90::releaseSeer16();
        fl90::SEER_READY = fl90::SPARSE_PASS = false;
#if LF_FL16_SEER_ADAPT != 0
        fl90::SP_PASS = 0;
        fl90::SP_NBLKS = 48;
#endif
        seer::FL16_CHAIN_FLOOR_MASK = 0;
      }
    } seerGuard{seerMeanJob, trunkGraph};
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    seer_wide_safe::JobScope wideSafeScope(seer_wide_safe::traceEnabled());
    const bool wantWideSafe = (seerWideSafeModel != seer_wide_safe::Model::None) && (seer8WideJob || seer16WideJob);
    bool wideSafePreAllocOk = false;
#endif
#if LF_FL8_SEER_WIDE
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if (seer8WideJob && !wantWideSafe)
#else
    if (seer8WideJob)
#endif
      seer::metaWide() = {nullptr, nullptr, t.n, seerWideHeads, seerWideMsaHeads, fl90::prepareSeerWide};
#endif
#if LF_FL16_SEER_WIDE
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if (seer16WideJob && !wantWideSafe) {
#else
    if (seer16WideJob) {
#endif
      auto& mw = seer::metaDev16Wide();
      mw.pendingN = t.n;
      mw.prepare = fl90::prepareSeer16Wide;
    }
#endif
#if LF_FL64_SEER || LF_FL64_SEER8
    if (seerD64Job) {
#if LF_FL64_SEER_H8
      fl90::prepareSeerD64Exact(t.n, seerD64H8Job ? 8 : 4, d64PackedOnly);
#else
      auto& md = seer::metaDevD64();
      md.pendingN = t.n;
      md.prepare = fl90::prepareSeerD64;
      md.packedOnly = d64PackedOnly;
#endif
    }
#endif
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
    if (seerBwJob) {
      BW_SELECTOR = {t.n, bwAlign};
#if LF_SEER_SM12_AUTO
      if (bwAlign == 4) SEER_SM12_GRID_N = t.n;
#endif
    }
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if (seerMeanJob && !wantWideSafe) {
#else
    if (seerMeanJob) {
#endif
      // Modified residues can expand to several tokens with the polymer's asym ID.
      // Keep every tile touched by a chain without a whole, unmixed 64-token tile.
      const int* asym = M.i("batch.asymId");
      struct ChainTiles { uint64_t mask = 0, full = 0; };
      std::map<int, ChainTiles> chains;
      for (int j0 = 0; j0 < t.n; j0 += 64) {
        const int j1 = std::min(t.n, j0 + 64);
        bool same = j1 == j0 + 64;
        for (int j = j0; j < j1; ++j) {
          chains[asym[j]].mask |= 1ull << (j0 / 64);
          if (asym[j] != asym[j0]) same = false;
        }
        if (same) chains[asym[j0]].full |= 1ull << (j0 / 64);
      }
      for (const auto& c : chains) if (!c.second.full) seer::FL16_CHAIN_FLOOR_MASK |= c.second.mask;
#if LF_FL8_SEER_WIDE_CHAINS
      if (seer8WideJob) {
        auto& floor = seer::metaWide().floor;
        floor.pinned = seer::FL16_CHAIN_FLOOR_MASK;
        // Count only chains with their own whole tiles. Avoid dependence on
        // asym ID ordering when there are too many to cover.
        for (const auto& c : chains) {
          if (!c.second.full) continue;
          if (floor.count == seer::WideFloor::CAP) { floor.count = 0; break; }
          floor.mask[floor.count++] = c.second.full;
        }
        if (floor.count < 2) floor.count = 0;
      }
#endif
    }
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if (wantWideSafe) {
      // PLUMB PR #2085 exception safety: execute ALL potentially throwing host ops
      // (FORGET_HOOKS.push_back, M.i("batch.asymId"), std::map in buildChainFloor,
      // lfMalloc) into locals BEFORE publishing any device pointer, CHAIN_FLOOR_MASK,
      // or STATE into TLS.
      static LF_TLS bool wideSafeForgetHooked = false;
      if (!wideSafeForgetHooked) {
        FORGET_HOOKS.push_back([] {
          fl90::releaseSeer16();
          seer_wide_safe::resetState();
        });
        wideSafeForgetHooked = true;
      }
      const auto floor = seer_wide_safe::buildChainFloor(M.i("batch.asymId"), t.n);
      float* rawBMax = nullptr;
      uint32_t* rawSp = nullptr;
      fl90::allocWideSafeBuf(t.n, seerWideHeads, rawBMax, rawSp);
      // Strictly noexcept commit into TLS (owned by seerGuard + wideSafeScope):
      seer::FL16_CHAIN_FLOOR_MASK = floor.pinned;
      if (seer8WideJob) {
        auto& mw = seer::metaWide();
        mw = {};
        mw.bMax = rawBMax;
        mw.sp = rawSp;
        mw.n = t.n;
        mw.heads = seerWideHeads;
        mw.msaHeads = 0;
        mw.prepare = nullptr;
      } else {
        auto& mw = seer::metaDev16Wide();
        mw = {};
        mw.bMax = rawBMax;
        mw.spBuf64 = rawSp;
        mw.maxRg4 = (t.n + 3) / 4;
        mw.maxH = seerWideHeads;
        mw.pendingN = t.n;
        mw.prepare = nullptr;
      }
      seer_wide_safe::beginJob(seerWideSafeModel, seer8WideJob, t.n, seerWideHeads, floor);
      wideSafePreAllocOk = true;
    }
#endif
#endif
#endif
#if LF_FL_SP_128TILE != 0
    int sp128H = M.has("trunk.pairformerBlocks.0.pairAttention1.heads")
        ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads") : (t.C / 32);
    if (M.has("trunk.pairformerBlocks.0.pairAttention2.heads")) {
      const int h2 = (int)M.meta("trunk.pairformerBlocks.0.pairAttention2.heads");
      if (h2 > sp128H) sp128H = h2;
    }
    const int sp128D = M.has("trunk.pairformerBlocks.0.pairAttention1.dimension")
        ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") : 32;
    const bool sp128Gate = sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
                           fl90::sp128::configuredN(t.n);
    const bool sp128PvOk = sp128Gate && ((sp128H == 4)
        ? [&] {
            const auto pl = fl90::pvHaccPlan(t.n, 4, sp128D, fp8Asked90(), fp8Asked90());
            return pl.use4x4 && pl.mode == 2 && pl.vScaleK > 0;
          }()
        : (fl90::gated4x4VScale(t.n, sp128H, sp128D) != 1.f));
    const bool sp128Job = sp128Gate && fl90::sp128::eligibleJob(
        t.n, sp128H, sp128D, fast && t.p16, hopperKernels(),
        sparseAllowed(), approxAllowed(2), lfmath::allowApprox(),
        flSpLimit > 0, !sharded(t), recycleTolerance <= 0,
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED) && sp128PvOk &&
        fl90::sp128::readyTU();
    // Strictly noexcept RAII guard: resets TLS flags without cudaDeviceSynchronize() or CK() during unwinding
    // (trunkGraph is destroyed noexcept by trunkGraphGuard; device buffers are released after sync).
    fl90::sp128::Sp128JobGuard sp128Guard{
        sp128Job, fl90::sp128::meta(), fl90::SP128_ALLOWED, fl90::SPARSE_PASS};
    if (sp128Job) {
      fl90::releaseSp128();
      auto& m128 = fl90::sp128::meta();
      m128.pendingN = t.n;
      m128.pendingH = sp128H;
      if (M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
        m128.chainFloor = fl90::sp128::buildChainFloor128(M.i("batch.asymId"), t.n, fl90::sp128::sp128ShortLen());
      }
      fl90::prepareSp128(t.n, sp128H);
    }
#endif
#endif
#if LF_SEER_SM89
    void* seerSm89Buf = nullptr;
    bool seerSm89Job = false;
    seer_sm89::SPARSE_PASS = false;
    seer_sm89::CHAIN_FLOOR_MASK = 0ull;
    const int seerPairD = M.has("trunk.pairformerBlocks.0.pairAttention1.dimension")
        ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") : 0;
    if (ccOf() == 89 && fast && approxAllowed(2) && sparseAllowed() && lastPass > 0 &&
        t.n >= LF_SEER_SM89_MIN_N && t.n <= LF_SEER_SM89_MAX_N &&
        ((t.C == 128 && fp8Attn()) || (LF_SEER_SM89_WIDE && (t.C == 256 || t.C == 320) && seerPairD == 32)) &&
        !sharded(t) && recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
#if LF_SEER_SM89_SKIP_SAT
      uint64_t chainFloor89 = 0ull;
      bool skipSat89 = false;
      {
        const int* asym = M.i("batch.asymId");
        struct ChainTiles89 { uint64_t mask = 0; bool full = false; };
        std::map<int, ChainTiles89> chains;
        for (int j0 = 0; j0 < t.n; j0 += 64) {
          const int j1 = std::min(t.n, j0 + 64);
          bool same = (j1 == j0 + 64);
          for (int j = j0; j < j1; ++j) {
            chains[asym[j]].mask |= 1ull << (j0 / 64);
            if (asym[j] != asym[j0]) same = false;
          }
          if (same) chains[asym[j0]].full = true;
        }
        for (const auto& c : chains) if (!c.second.full) chainFloor89 |= c.second.mask;
        const int T89 = (t.n + 63) / 64;
        const uint64_t fullM89 = (T89 >= 64) ? ~0ull : ((1ull << T89) - 1ull);
        const int kWant89 = LF_SEER_SM89_K > 3 ? LF_SEER_SM89_K : 3;
        skipSat89 = ((chainFloor89 & fullM89) == fullM89) || (kWant89 >= T89);
      }
      const size_t sb = seer_sm89::metaBytesFor(t.n, t.C);
      bool ready = !skipSat89 && roomFor(sb) && seer_sm89::ready();
#else
      const size_t sb = seer_sm89::metaBytesFor(t.n, t.C);
      bool ready = roomFor(sb) && seer_sm89::ready();
#endif
#if LF_SEER_SM89_WIDE && LF_FG2R_L2_SM89
      if (ready && t.C != 128) ready = fg2rl2::readySparse(89);
#else
      if (t.C != 128) ready = false;
#endif
      if (ready) {
        ++MEM_GEN;
        const auto err = lfMalloc(&seerSm89Buf, sb);
        if (err == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
          seerSm89Buf = nullptr;
        } else {
          CK(err);
          seer_sm89::bindMeta(seerSm89Buf, t.n, t.C);
          seer_sm89::meta().wideReady = t.C != 128;
          (void)fl90::pvOvfDev();
#if LF_SEER_SM89_FUSE_GIN
          seer_sm89::meta().ginReady = t.C == 128 ? seer_sm89::readyGridInP16()
                                                   : (t.C == 256 && seer_sm89::readyGridIn16());
#endif
#if LF_SEER_SM89_SKIP_SAT
          seer_sm89::CHAIN_FLOOR_MASK = chainFloor89;
#else
          const int* asym = M.i("batch.asymId");
          struct ChainTiles89 { uint64_t mask = 0; bool full = false; };
          std::map<int, ChainTiles89> chains;
          for (int j0 = 0; j0 < t.n; j0 += 64) {
            const int j1 = std::min(t.n, j0 + 64);
            bool same = (j1 == j0 + 64);
            for (int j = j0; j < j1; ++j) {
              chains[asym[j]].mask |= 1ull << (j0 / 64);
              if (asym[j] != asym[j0]) same = false;
            }
            if (same) chains[asym[j0]].full = true;
          }
          for (const auto& c : chains) if (!c.second.full) seer_sm89::CHAIN_FLOOR_MASK |= c.second.mask;
#endif
          seerSm89Job = true;
        }
      }
    }
    struct SeerSm89Guard {
      void*& buf;
      cudaGraphExec_t& graph;
      ~SeerSm89Guard() {
        seer_sm89::SPARSE_PASS = false;
        seer_sm89::ARMED = false;
        seer_sm89::CHAIN_FLOOR_MASK = 0ull;
#if LF_SEER_SM89_FUSE_GIN
        seer_sm89::FUSE_WANT = false;
        seer_sm89::FUSE_SCALE = 0.f;
        seer_sm89::clearFused();
#endif
        if (!buf) return;
        if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; }
        CK(cudaDeviceSynchronize());
        seer_sm89::meta() = seer_sm89::MetaBuf{};
        CK(lfFree(buf));
        ++MEM_GEN;
        buf = nullptr;
      }
    } seerSm89Guard{seerSm89Buf, trunkGraph};
#endif
#if LF_CHERNOFF32_SEER
    void* chernoff32Buf = nullptr;
    bool chernoff32Job = false;
    chernoff32_seer::SPARSE_PASS = false;
    chernoff32_seer::CHAIN_FLOOR_MASK = 0ull;
    const int ch32PairD = M.has("trunk.pairformerBlocks.0.pairAttention1.dimension")
        ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") : 0;
    if (chernoff32_seer::runtimeEnabled() && chernoff32_seer::supportedCc(ccOf()) &&
        fast && !proc().f32 && approxAllowed(2) && sparseAllowed() && lfmath::allowApprox() && lastPass > 0 &&
        t.n >= LF_CHERNOFF32_SEER_MIN_N && t.n <= LF_CHERNOFF32_SEER_MAX_N &&
        ch32PairD == 32 && (t.C & 31) == 0 && !(t.C == 128 && fp8Attn()) &&
        !sharded(t) && recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
      uint64_t ch32ChainFloor = 0ull;
      {
        const int* asym = M.i("batch.asymId");
        const int tileK = chernoff32_seer::tileKFor(t.n);
        struct ChainTilesCh32 { uint64_t mask = 0; bool full64 = false; };
        std::map<int, ChainTilesCh32> chains;
        for (int j0 = 0; j0 < t.n; j0 += 64) {
          const int j1 = std::min(t.n, j0 + 64);
          bool same = (j1 == j0 + 64);
          for (int j = j0; j < j1; ++j) {
            chains[asym[j]].mask |= 1ull << (j / tileK);
            if (asym[j] != asym[j0]) same = false;
          }
          if (same) chains[asym[j0]].full64 = true;
        }
        for (const auto& c : chains) if (!c.second.full64) ch32ChainFloor |= c.second.mask;
      }
      const size_t sb = chernoff32_seer::metaBytesFor(t.n, t.C);
      if (!chernoff32_seer::maskSaturated(t.n, ch32ChainFloor) &&
          fitsSmem(chernoff32_seer::SMEM) && roomFor(sb) &&
          chernoff32_seer::ready(ccOf(), false)) {
        ++MEM_GEN;
        const auto err = lfMalloc(&chernoff32Buf, sb);
        if (err == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
          chernoff32Buf = nullptr;
        } else {
          CK(err);
          chernoff32_seer::bindMeta(chernoff32Buf, t.n, t.C);
          (void)fl90::pvOvfDev();
          chernoff32_seer::CHAIN_FLOOR_MASK = ch32ChainFloor;
          chernoff32Job = true;
        }
      }
    }
    struct Chernoff32Guard {
      void*& buf;
      cudaGraphExec_t& graph;
      void releaseAfterSync() {
        chernoff32_seer::SPARSE_PASS = false;
        chernoff32_seer::ARMED = false;
        chernoff32_seer::ROW_BASE = 0;
        chernoff32_seer::CHAIN_FLOOR_MASK = 0ull;
        chernoff32_seer::meta() = chernoff32_seer::MetaBuf{};
        if (!buf) return;
        CK(lfFree(buf));
        ++MEM_GEN;
        buf = nullptr;
      }
      ~Chernoff32Guard() {
        if (!buf) return;
        if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; }
        CK(cudaDeviceSynchronize());
        releaseAfterSync();
      }
    } chernoff32Guard{chernoff32Buf, trunkGraph};
#endif
#if LF_SPARSE_GRID80_D64
    struct D64PassGuard {
      bool on;
      ~D64PassGuard() { if (on) sparsegrid80_d64::setPassConfig(false, STREAM); }
    } d64PassGuard{sparsegrid80_d64::ON};
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
    bool sg80WideSafeJob = false;
    sg80_wide_safe::JobScope sg80WideSafeScope(sg80_wide_safe::traceEnabled());
    if (sg80WideSafeModel != sg80_wide_safe::Model::None) {
      sg80_wide_safe::JobGate g{};
      g.model = sg80WideSafeModel;
      g.runtimeOn = sg80_wide_safe::enabled();
      g.fast = fast;
      g.f32 = proc().f32;
      g.cc = ccOf();
      g.allowApprox = lfmath::allowApprox();
      g.approx2 = approxAllowed(2);
      g.spatt = sparseAllowed();
      g.stockWideOn = sparsegrid80::WIDE_ON;
      g.n = t.n;
      g.C = t.C;
      g.pairHeads = M.has("trunk.pairformerBlocks.0.pairAttention1.heads")
          ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.heads") : 0;
      g.pairDim = M.has("trunk.pairformerBlocks.0.pairAttention1.dimension")
          ? (int)M.meta("trunk.pairformerBlocks.0.pairAttention1.dimension") : 0;
      g.sharded = sharded(t);
      g.recycleTolerance = recycleTolerance;
      g.pvHaccOff = fl90::PV_HACC_OFF;
      g.pvHaccHold = fl90::PV_HACC_HOLD;
      g.lastPass = lastPass;
      g.hasAsymId = M.has("batch.asymId");
      g.asymLen = g.hasAsymId ? M.len("batch.asymId") : 0u;
      g.ready = g.fast && !g.f32 && g.spatt && g.approx2 && g.allowApprox && !g.stockWideOn &&
                sg80_wide_safe::archEligible(g.cc) && sparsegrid80::wideSafeReady();
      if (sg80_wide_safe::jobEligible(g)) {
        // Complete all potentially throwing host ops & pre-allocations BEFORE noexcept TLS commit.
        const auto localFloor = sg80_wide_safe::buildChainFloor(M.i("batch.asymId"), t.n);
        const int localNkKeep = sg80_wide_safe::chooseNkKeep(t.n, localFloor);
        if (localNkKeep > 0) {
          (void)fl90::pvOvfDev();  // allocate overflow slot before graph capture
          static LF_TLS bool sg80SafeHooked = false;
          if (!sg80SafeHooked) {
            FORGET_HOOKS.push_back([] { sg80_wide_safe::resetState(); });
            sg80SafeHooked = true;
          }
          sg80_wide_safe::beginJob(sg80WideSafeModel, t.n, g.pairHeads, localNkKeep, localFloor);
          sg80WideSafeJob = sg80_wide_safe::STATE.active;
        }
      }
    }
#endif
#if LF_TRILSE16
    trilse16::clearChainFloor();
    struct TriLse16Guard {
      ~TriLse16Guard() { trilse16::clearChainFloor(); }
    } triLse16Guard;
    if (trilse16::ON && t.n >= LF_TRILSE16_MIN_N && t.n <= trilse16::MAX_N && !sharded(t) &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
      // Pin every BK=16 tile touched by a small chain (ligands, metal ions, modified residues)
      // that does not occupy any full unmixed 64-token tile.
      const int* asym = M.i("batch.asymId");
      struct ChainTiles16 { uint64_t mask[trilse16::MASK_WORDS] = {0ull, 0ull, 0ull, 0ull}; bool full64 = false; };
      std::map<int, ChainTiles16> chains16;
      for (int j0 = 0; j0 < t.n; j0 += 64) {
        const int j1 = std::min(t.n, j0 + 64);
        bool same = (j1 == j0 + 64);
        for (int j = j0; j < j1; ++j) {
          const int kb = j >> 4;
          chains16[asym[j]].mask[kb >> 6] |= 1ull << (kb & 63);
          if (asym[j] != asym[j0]) same = false;
        }
        if (same) chains16[asym[j0]].full64 = true;
      }
      for (const auto& c : chains16) {
        if (!c.second.full64) {
          for (int w = 0; w < trilse16::MASK_WORDS; ++w) trilse16::CHAIN_FLOOR[w] |= c.second.mask[w];
        }
      }
    }
#endif
#if LF_TRI_QUAD
    struct TriQuadGuard { ~TriQuadGuard() { triquad::endFold(); } } triQuadGuard;
#endif
#if LF_FL16_SEER_ADAPT != 0 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
    { int nPb = 0; while (M.has("trunk.pairformerBlocks." + std::to_string(nPb) + ".singleChannels")) ++nPb; fl90::SP_NBLKS = nPb > 0 ? nPb : 48; }
#endif
#if LF_DIFFLSE16
    difflse16::clearChainFloor();
    struct DiffLse16Guard {
      ~DiffLse16Guard() { difflse16::clearChainFloor(); }
    } diffLse16Guard;
    if (difflse16::ON && t.n >= LF_DIFFLSE16_MIN_N && t.n <= difflse16::MAX_N && !sharded(t) &&
        M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n) {
      const int* asym = M.i("batch.asymId");
      struct ChainTiles16D { uint64_t mask[difflse16::MASK_WORDS] = {0ull, 0ull, 0ull, 0ull}; bool full64 = false; };
      std::map<int, ChainTiles16D> chains16;
      for (int j0 = 0; j0 < t.n; j0 += 64) {
        const int j1 = std::min(t.n, j0 + 64);
        bool same = (j1 == j0 + 64);
        for (int j = j0; j < j1; ++j) {
          const int kb = j >> 4;
          chains16[asym[j]].mask[kb >> 6] |= 1ull << (kb & 63);
          if (asym[j] != asym[j0]) same = false;
        }
        if (same) chains16[asym[j0]].full64 = true;
      }
      for (const auto& c : chains16) {
        if (!c.second.full64) {
          for (int w = 0; w < difflse16::MASK_WORDS; ++w) difflse16::CHAIN_FLOOR[w] |= c.second.mask[w];
        }
      }
    }
#endif
    for (int pass = 0; pass <= lastPass; ++pass) {
      // 🔴 THE PASS COUNTER FROM THE LOOP, NOT FROM embed(): embed() advances t.pass on the host, and a replayed graph runs
      // no host code - so from the second replay on every pass drew the CAPTURED pass's rows again (passes 4-9 of a
      // 10-pass fold all read pass 3's 1,280 rows). Every fold that recycles through the graph (>= 7 recycles or >= 200
      // tokens) lost its later passes' fresh MSA draws; against genuine OpenDDE on CASP17 30zr seed 106 (same draws,
      // fp32) the trunk was 1e-6 through pass 4 and 7.5e-2 at pass 5 (2026-12-05)
      t.pass = pass;
#if LF_SPARSE_GRID80_D64
      if (sparsegrid80_d64::ON) {
        if (pass == 0) (void)sparsegrid80_d64::prepareCfg(STREAM);
        sparsegrid80_d64::setPassConfig(pass == lastPass, STREAM);
      }
#endif
#if LF_PAIR_MLA && LF_PAIR_MLA_LATE && defined(LF_AF3_MAIN_TU)
      if (pass == pair_mla::LATE_PASS_MIN && trunkGraph &&
          pair_mla::lateEligible(fast, t.p16, t.n, t.C, !(MASK_ALL_ONES || !t.pairMask),
                                 M.flag("trunk.dialect.bf16TriAttBias"), sharded(t))) {
        CK(cudaGraphExecDestroy(trunkGraph));
        trunkGraph = nullptr;
      }
#endif
#if LF_FL_SP_PASSES != 0
#if LF_FL_SP_128TILE != 0
      if (sp128Job) {
        fl90::sp128::meta().resetBias();
      }
      const bool sp128PassOn = sp128Job && (pass == 0 || fl90::sp128::meta().used);
      const bool sp128Want = sp128PassOn && pass < fl90::sp128::sp128PassLimit(flSpLimit);
      // An independent sparse path can keep SPARSE_PASS true across this transition.
      // Never replay a graph that captured the other mask policy.
      if (sp128Want != fl90::sp128::meta().passActive) {
        if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
        fl90::sp128::meta().passActive = sp128Want;
      }
#endif
#if LF_FL_SP_SEER != 0
      // Pass zero runs eagerly. A whole Chai grid can use packed 4x2
      // while a smaller chunk at the same n uses 2x2. Ask the actual
      // consumer before splitting the graph for the final dense pass.
      bool seerJob = seer8Job || seer16Job;
#if LF_FL8_SEER_WIDE
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
      if (seer8WideJob && (wantWideSafe ? wideSafePreAllocOk : (pass == 0 || seer::metaWide().sp))) seerJob = true;
#else
      if (seer8WideJob && (pass == 0 || seer::metaWide().sp)) seerJob = true;
#endif
#endif
#if LF_FL16_SEER_WIDE
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
      if (seer16WideJob && (wantWideSafe ? (wideSafePreAllocOk && (pass == 0 || seer::metaDev16Wide().used)) : (pass == 0 || seer::metaDev16Wide().used))) seerJob = true;
#else
      if (seer16WideJob && (pass == 0 || seer::metaDev16Wide().used)) seerJob = true;
#endif
#endif
#if LF_FL64_SEER || LF_FL64_SEER8
      if (seerD64Job && (pass == 0 || seer::metaDevD64().used)) seerJob = true;
#endif
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
      if (seerBwJob && (pass == 0 || BW_SELECTOR.used)) seerJob = true;
#endif
#if LF_FL_SP_128TILE != 0
      const bool wantFlSp = (seerJob && pass < flSpLimit) || sp128Want;
#else
      const bool wantFlSp = seerJob && pass < flSpLimit;
#endif
#elif LF_FL_SP_QK
#if LF_FL_SP_128TILE != 0
      const bool wantFlSp = sp128Want;
#else
      const bool wantFlSp = false;
#endif
#else
#if LF_FL_SP_128TILE != 0
      const bool wantFlSp = (fast && hopperKernels() && t.n >= LF_FL_SP_MIN_N && !sharded(t) &&
                            recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                            lfmath::allowApprox() && (pass < flSpLimit)) || sp128Want;
#else
      const bool wantFlSp = fast && hopperKernels() && t.n >= LF_FL_SP_MIN_N && !sharded(t) &&
                            recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                            lfmath::allowApprox() && (pass < flSpLimit);
#endif
#endif
#if LF_FL_SP_QK
      // SPARSE_PASS stays false during QK selection, so neither fused writer emits SEER metadata.
      if (qkJob) {
        if (pass == flSpLimit && trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
        fl90::SPARSE_QK_PASS = pass < flSpLimit;
      } else
#endif
      if (pass == 0) {
        fl90::SPARSE_PASS = wantFlSp;
      } else if (wantFlSp != fl90::SPARSE_PASS) {
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
        if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; seer_wide_safe::onGraphDestroy(); }
#else
        if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
#endif
        fl90::SPARSE_PASS = wantFlSp;
      }
#if LF_FL16_SEER_ADAPT != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
      fl90::SP_PASS = pass;
#if LF_FL16_SEER_ADAPT == 2 && LF_FL16_SEER_ADAPT_R_LATE > 0
      if (seer16Job && pass == LF_FL16_SEER_ADAPT_R_LATE && trunkGraph) {
        CK(cudaGraphExecDestroy(trunkGraph));
        trunkGraph = nullptr;
      }
#endif
#endif
#endif
#if LF_SEER_SM89
      {
        const bool wantSm89Sp = seerSm89Job && pass < lastPass;
        if (pass == 0) {
          seer_sm89::SPARSE_PASS = wantSm89Sp;
        } else if (wantSm89Sp != seer_sm89::SPARSE_PASS) {
          if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
          seer_sm89::SPARSE_PASS = wantSm89Sp;
        }
      }
#endif
#if LF_CHERNOFF32_SEER
      {
        const bool wantCh32Sp = chernoff32Job && pass < lastPass;
        if (pass == 0) {
          chernoff32_seer::SPARSE_PASS = wantCh32Sp;
        } else if (wantCh32Sp != chernoff32_seer::SPARSE_PASS) {
          if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
          chernoff32_seer::SPARSE_PASS = wantCh32Sp;
        }
      }
#endif
#if LF_TRI_QUAD
      if (triquad::ST.foldOn) {
        // Keep lastPass 100% dense: split graph before lastPass.
        if (pass == lastPass && trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
        triquad::beginPass(pass, lastPass);
      }
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
      const bool wantFlashD16Sp = flashD16SpJob && (pass < flashD16SpLimit);
      if (pass == 0) {
        flash_d16_sp::STATE.passActive = wantFlashD16Sp;
      } else if (wantFlashD16Sp != flash_d16_sp::STATE.passActive) {
        if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
        flash_d16_sp::STATE.passActive = wantFlashD16Sp;
      }
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
      const bool wantSg80Safe = sg80WideSafeJob && sg80_wide_safe::passEligible(pass, lastPass);
      if (pass == 0) {
        sg80_wide_safe::setPassActive(wantSg80Safe);
      } else if (wantSg80Safe != sg80_wide_safe::STATE.passActive) {
        if (trunkGraph) {
          CK(cudaGraphExecDestroy(trunkGraph));
          trunkGraph = nullptr;
          sg80_wide_safe::onGraphDestroy();
        }
        sg80_wide_safe::setPassActive(wantSg80Safe);
      }
#endif
      opm0::pass(t, pass, lastPass);
      drawMsa(t);                   // (this pass's MSA rows, before - never inside - the captured graph)
      if (pass == 0) {
        // (the first pass sizes the capture too - merge review R04: the graph from the second pass, not the third, on every
        // AF3-family model byte-identical, gate 49 ok; worth <1% of a fold on an A100)
        SCRATCH_ASKED.clear();
        TRI_PROD8.beginPass(0, fast && t.C == 128 && (prod8Tokens(t.n) || (t.n > 384 && t.n <= 400)) && lastPass > 0);
#if LF_MOL1_NARROW_GRAPH
        if (narrowGraph) runTrunk<half>(t, none, narrowGraph);
        else
#endif
        if (fast) runTrunk<half>(t, trunkOracle ? seam : none); else runTrunk<float>(t, trunkOracle ? seam : none);
        recycledEagerly = true;
        afterPass(pass); if (converged(pass)) break; continue;
      }
      TRI_PROD8.beginPass(pass, fast && t.C == 128 && (prod8Tokens(t.n) || (t.n > 384 && t.n <= 400)) && lastPass > 0);
      // (capturing and instantiating costs ~15 ms and a replayed pass saves ~2 ms at 68 tokens, more
      // as the launches grow: a first fold breaks even at 7 recycles there - AF3's 10 gain 6 ms - and
      // at 3 from ~200 tokens, so the graph is taken where it measured a gain)
      // ...and not where a pass gives its stages' scratch back (runTrunk, shortPair), which a capture
      // cannot do
      // (several GPUs on a sharded pair: the pass captured too - its fences count their generations on the device - where
      // the ranks have a GPU each; a rank's kernels are an eighth as long, so the launches are a larger share)
      const bool shardGraph = sharded(t);
      // (nor protenix's: its MSA's row count and its dropout's key change pass to pass, which a replayed graph would fix)
      bool skipGraph = !(GRAPHS || shardGraph) || STAGES || !(lastPass >= 7 || t.n >= 200) || shortPair((size_t)t.n * t.n, t.C) || t.native || t.mcOn ||
#if LF_FL_SP_QK && LF_FL_SP_PASSES != 0
          (qkJob && !trunkGraph && pass == lastPass) ||
#endif
#if LF_SEER_SM89
          (seerSm89Job && !trunkGraph && pass == lastPass) ||
#endif
#if LF_TRI_QUAD
          (triquad::ST.foldOn && !trunkGraph && (pass == lastPass || (pass == 1 && lastPass >= 2))) ||
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SP_PASSES != 0
#if LF_FL_SP_128TILE != 0
          ((seerJob || sp128PassOn) && !trunkGraph && pass == lastPass) ||
#else
          (seerJob && !trunkGraph && pass == lastPass) ||
#endif
#elif LF_FL_SP_128TILE != 0 && LF_FL_SP_PASSES != 0
          (sp128PassOn && !trunkGraph && pass == lastPass) ||
#else
          (LF_FL_SP_PASSES != 0 && !trunkGraph && pass == lastPass && fast && hopperKernels() && t.n >= LF_FL_SP_MIN_N && recycleTolerance <= 0) ||
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
          (flashD16SpJob && !trunkGraph && pass == lastPass) ||
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
          (sg80WideSafeJob && !trunkGraph && pass == lastPass) ||
#endif
          // (and from 192 tokens to 255 the first three passes, with 7 recycles or more: a pass's kernels there outlast
          // the launches that queue them, so three eager passes leave the GPU enough queued work to hide the capture and
          // instantiation below - ~8 ms of host time that left the GPU idle after one. OpenBind-0 on an H100 at 200
          // tokens: trunk 119.4 -> 116.7 ms, same bytes; from ~300 tokens one pass already hides it)
          (!trunkGraph && pass < 3 && lastPass >= 7 && t.n >= 192 && t.n < 256) ||
          (!trunkGraph && !recycledEagerly);
      if (!trunkGraph && !graphRefused) {
        // Agree on this pass before sizing. Some skip conditions query the local
        // device. A failed allocation then keeps every shard eager for the job.
        bool (*allReady)(bool) = nullptr;
        if (shardGraph) {
          allReady = [](bool ok) { return mg::minOverRanks(ok ? 1u : 0u) != 0; };
          skipGraph = !allReady(!skipGraph);
        }
        if (!skipGraph) graphRefused = !sizeScratchForCapture(allReady);
      }
      if (skipGraph || graphRefused) {
        SCRATCH_ASKED.clear();
        recyclePass(); recycledEagerly = true; afterPass(pass); if (converged(pass)) break; continue;
      }
      if (!trunkGraph) {
#if LF_GLU256_80
        if (fast && t.C == 256) glu256_80::prepare();
#endif
#if LF_TRIIN256_LDGB
        if (fast && t.C == 256) triin256_ldgb::ensureReady();
#endif
        const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        const char* const prevScribble = SCRIBBLE_LAST;
#endif
        pdlClearPack();
        cudaGraph_t g = nullptr;
        bool triLdgBMiss = false;
        {
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
          seer_wide_safe::CaptureScope wideSafeCap;
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
          sg80_wide_safe::CaptureScope sg80SafeCap;
#endif
#if LF_TRIIN256_LDGB
          triin256_ldgb::CaptureMissScope triLdgBCap;
#endif
          g = lfCaptureJobGraph(STREAM, [&] { recyclePass(); });
#if LF_TRIIN256_LDGB
          triLdgBMiss = triin256_ldgb::hadCaptureMiss();
#endif
        }
        if (!lfInstantiateGraphOrRefuse(&trunkGraph, g, STREAM, !shardGraph, triLdgBMiss)) {
          graphRefused = true;
          SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
          SCRIBBLE_LAST = prevScribble;
#endif
          ++SCRATCH_RELEASES;
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
          seer_wide_safe::onGraphDestroy();
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
          sg80_wide_safe::onGraphDestroy();
#endif
          t.pass = pass;     // (the capture advanced it, and ran nothing)
          recyclePass(); afterPass(pass); if (converged(pass)) break; continue;
        }
      }
      CK(cudaGraphLaunch(trunkGraph, STREAM));
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
      seer_wide_safe::onGraphLaunch();
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
      sg80_wide_safe::onGraphLaunch();
#endif
      afterPass(pass); if (converged(pass)) break;
    }
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    flash_d16_sp::STATE.passActive = false;
#endif
#if LF_FL_SP_PASSES != 0
    fl90::SPARSE_PASS = false;
#if LF_FL16_SEER_ADAPT != 0
    fl90::SP_PASS = 0;
    fl90::SP_NBLKS = 48;
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
    seer::FL16_CHAIN_FLOOR_MASK = 0;
#endif
#if LF_FL_SP_QK
    fl90::SPARSE_QK_PASS = false;
#endif
#endif
    TRI_PROD8.end();
#if LF_MOL1_NARROW_GRAPH
    molGraph.drop();
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; seer_wide_safe::onGraphDestroy(); }
#else
    if (trunkGraph) { CK(cudaGraphExecDestroy(trunkGraph)); trunkGraph = nullptr; }
#endif
    CK(cudaDeviceSynchronize());
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
    sg80_wide_safe::onGraphDestroy();
    sg80WideSafeScope.finish();
#endif
#if LF_CHERNOFF32_SEER
    // The metadata belongs to the trunk. Return it before allocating the next stage.
    chernoff32Guard.releaseAfterSync();
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    wideSafeScope.finish();
#endif
    if (seerMeanJob) { fl90::releaseSeer16(); seerGuard.active = false; }
#endif
#if LF_SEER_SM89
    seer_sm89::SPARSE_PASS = false;
    seer_sm89::CHAIN_FLOOR_MASK = 0ull;
#if LF_SEER_SM89_FUSE_GIN
    seer_sm89::FUSE_WANT = false;
    seer_sm89::FUSE_SCALE = 0.f;
    seer_sm89::clearFused();
#endif
    if (seerSm89Buf) {
      seer_sm89::meta() = seer_sm89::MetaBuf{};
      CK(lfFree(seerSm89Buf));
      ++MEM_GEN;
      seerSm89Buf = nullptr;
    }
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0
    if (sp128Job) { fl90::releaseSp128(); sp128Guard.active = false; }
#endif
    SLOT_CAPTURED.clear();      // (no graph holds them now: OpenDDE's structural stage could not give back 1.9 GB after a smaller job - CODEX)
#if LF_FG2R_QK16 && LF_FG2R_SM86 && !defined(LF_BUILD_NO_SM86) && !defined(LF_SCRATCH_PROOF)
    if (fg2r86_qk16::work.base) {
      fg2r86_qk16::work = {};
      releaseScratchStream({ fg2r86_qk16::workKey });
    }
#endif
    if (M.has("batch.rnaTemplates")) releaseScratchStream({ "nucleo." });     // (a replayed graph kept them: 1 to 2 GB at 1,440 tokens - CODEX)
    if (t.opm0Have || t.opm0U) { releaseScratch({ "keep894." }); SCRATCH_ASKED.erase("keep894.u"); SCRATCH_ASKED.erase("keep894.ln"); t.opm0U = nullptr; t.opm0Ln = nullptr; opm0::reset(t); }
#if LF_B2_VG16_REUSE
    t.vg0 = {};  // S > n for every eligible job. The release below frees the private buffer after graph teardown.
#endif
#if LF_B2_VG8_REUSE
    t.vg8 = {};  // S > 1024 >= n also ensures release after graph teardown.
#endif
    // the trunk's scratch, given back where its MSA outweighs the pair: chai-1 reads its whole alignment (up to 16,384
    // rows), and on CASP17 12er (947 tokens, 10,000 rows) the trunk's 32.75 GB of MSA-sized scratch, taken while the
    // card had the room, left the distogram's contacts 0.27 GB short on a 40 GB A100 (pairToF32 releases it only for
    // a pair near the card's limit); the next trunk sizes its own again
    if ((size_t)t.S * t.n > pairs) releaseScratch();
#if LF_TRI_PURE32_I8
    if (trimul_pure32_i8::foldOn) {
      SCRATCH_ASKED.erase(trimul_pure32_i8::workKey);
      if ((size_t)t.S * t.n <= pairs) releaseScratchStream({ trimul_pure32_i8::workKey });
    }
#endif
#if LF_TRI_QUAD
    if (triquad::ST.foldOn) {
      SCRATCH_ASKED.erase(triquad::workKey);
      if ((size_t)t.S * t.n <= pairs) releaseScratchStream({ triquad::workKey });
    }
    triquad::endFold();
#endif
#if LF_TRI_CHROUTE_Q4
    if (LEVERS.erase(trimul_chroute_q4::workKey)) {
      SCRATCH_ASKED.erase(trimul_chroute_q4::workKey);
      if ((size_t)t.S * t.n <= pairs) releaseScratchStream({ trimul_chroute_q4::workKey });
    }
#endif
#if LF_OPM_RHAD64_I4
    if (LEVERS.erase(opm_rhad64_i4::workKey)) {
      SCRATCH_ASKED.erase(opm_rhad64_i4::workKey);
      if ((size_t)t.S * t.n <= pairs) releaseScratchStream({ opm_rhad64_i4::workKey });
    }
#endif
#if LF_OPM_HAD64_I8
    // The graph is gone and no later stage needs the INT8 contraction.
    // If the MSA was shallow the private buffer can still be resident.
    if (LEVERS.erase(opmhad64_i8::workKey)) {
      SCRATCH_ASKED.erase(opmhad64_i8::workKey);
      if ((size_t)t.S * t.n <= pairs) releaseScratchStream({ opmhad64_i8::workKey });
    }
#endif
    if (mg::WORLD > 1 && !sharded(t) && !repl) {   // the trunk done on every rank: the others leave, rank 0 folds on alone
      mg::SPLIT = nullptr;
      mg::barrier();
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
    }
    if (!sharded(t)) releaseTrunkMsa(t);
    memReport("trunk: passes done");
    }
    auto retryGroup = [&](const char* phase) {
      const bool retry = fl90::pvOverflowed();
#if LF_PV_PHASE_TRACE
      fprintf(stderr, "pv-phase seed=%llu n=%d after=%s used=%d off=%d overflow=%d\n",
              (unsigned long long)seedGroups[gi][0], t.n, phase, (int)fl90::PV_HACC_USED, (int)fl90::PV_HACC_OFF, (int)retry);
#else
      (void)phase;
#endif
      if (!retry) return false;
      if (mg::WORLD > 1) { fprintf(stderr, "half-precision accumulators overflowed in multi-GPU mode\n"); lfExit(1); }
      if (pvRedo) lfFailJob("half-precision accumulators overflowed in a group's second run");
      fprintf(stderr, "warning: seed %llu: half-precision accumulators overflowed; running this seed%s again with "
              "wide-range accumulators (f32 / bf16)\n", (unsigned long long)seedGroups[gi][0], seedGroups[gi].size() > 1 ? "'s group" : "");
      fl90::PV_HACC_OFF = true; ++pvRedone; pvOverflow = true;
      return true;
    };
    if (retryGroup("trunk")) {
      trunkMs += ms(f0, clock());
      if (frameTapGuard.active) { frameTapGuard.active = false; TAP().shrink(); }
      pvRedo = true;
      --gi;
      releaseConcatCopies();
      releaseScratch();
      CHIRALITY = Chirality{};
      continue;
    }
    // 🔴 THE PAIR STAYS bf16 PAST THE TRUNK on a card short of room, where every reader after it takes bf16 rows
    // (the distogram's contacts, the streamed diffusion preparation, the confidence head): the f32 pair it was widened
    // into was the fold's largest tensor past the trunk - 18.4 GB at 6,000 tokens, 51 at 10,000 - and the widening
    // held both at once. Not for OpenDDE (its expander reads f32), nor --save-embeddings
    if (sharded(t)) {     // what only the trunk read, given back before the diffusion: z^T, the template stack's slabs, the
                          // exchange buffers, the MSA (the slab itself the diffusion reads, and rank 0 gathers after it)
      mg::release({ "sh.zT", "sh.tz", "sh.bmine", "sh.bg", "sh.bias", "sh.st.o", "trunk.msa",
                    "sh.ta", "sh.tb", "sh.tp" });     // (the channel-split triangle's: 9.9 GB a rank at 10,127 tokens on 8)
      t.zTS = nullptr; t.msa = nullptr;
    }
    // ...and where the whole fold fits one GPU, every rank gathers the whole pair and runs the diffusion alone - the same
    // fold on each, nothing exchanged, its steps' graphs on - then frees it and takes its rows of the confidence head
    // (the sharded diffusion meets at every block of every step: at 988 tokens on 8 x A100 158 ms became 2.0 s)
    int keptLo = -1, keptRows = 0;
    // (the whole pair on every rank, PUSHED: each rank its rows into every other's - pulled, a peer's memory read
    // through a PCIe host bridge, 2.25 GB a rank at 2,964 tokens ran at under a GB/s)
    auto gatherWhole = [&]() -> float* {
      const size_t row = (size_t)t.n * t.C * 2;
      mg::Shared& wS = mg::shared("sh.whole", (size_t)t.n * row);
      const int lo = t.shardLo >= 0 ? t.shardLo : keptLo, rows = t.shardLo >= 0 ? t.shardRows : keptRows;
      if (rows) CK(cudaMemcpyAsync((char*)wS.local + (size_t)lo * row, t.zS->local, (size_t)rows * row, cudaMemcpyDeviceToDevice, STREAM));
      mg::allGather(wS, (size_t)lo * row, (size_t)rows * row);
      return (float*)wS.local;
    };
    if (sharded(t) && oneCardPast) {
      // (copied out of the shared buffer, which goes at once: the pair is widened and freed as a one-GPU pair is)
      float* whole = reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)t.n * t.n * t.C));
      CK(cudaMemcpyAsync(whole, gatherWhole(), (size_t)t.n * t.n * t.C * 2, cudaMemcpyDeviceToDevice, STREAM));
      mg::release({ "sh.whole" });
      keptLo = t.shardLo; keptRows = t.shardRows;
      t.pair = whole; t.shardLo = -1; t.shardRows = 0;        // (the whole pair's view; the slab stays in t.zS)
      GRAPHS = true;
    }
    const bool savePair = saveEmbeddings || saveInterchainEmbeddings, saveDisto = saveDistogram || saveInterchainDistogram;
    TRUNK_PAIR16 = t.p16 && ((!savePair && (pairStays16(t.n, t.C, fast, keep16) || sharded(t))) || embeddingsOnly);
    if (sharded(t) && (savePair || saveDisto)) { fprintf(stderr, "a sharded pair: no --save-embeddings, --save-distogram or their --save-interchain forms yet\n"); return 1; }
    if (!TRUNK_PAIR16) pairToF32(t);  // (a bf16 trunk's pair, for the heads, the sampler and the confidence head)
    else if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); t.prevPair = nullptr; ++MEM_GEN; }   // (pairToF32's other half)
    releaseConcatCopies(); memReport("trunk");
    auto f1 = clock();
    if (STAGES) {     // the trunk's stages, then the diffusion's below
      double total = 0; for (auto& [k, v] : STAGE_MS) total += v;
      printf("trunk stages:\n");
      for (auto& [k, v] : STAGE_MS) printf("  %-16s %9.1f ms  %4.1f%%\n", k.c_str(), v, 100 * v / total);
      STAGE_MS.clear();
    }
    // the distogram's contact probabilities, for the confidences file (off the residue batch)
    // (a sharded pair: after the diffusion, once rank 0 holds the whole pair)
    // (out == "/dev/null": no confidences file is written unless many samples write their own)
    const bool needContact = !embeddingsOnly && !noConfidence && out != "/dev/null";
    static LF_TLS ContactAsyncBuf contactAsyncBuf;
    static LF_TLS bool contactAsyncHooked = false;
    if (!contactAsyncHooked) {
      FORGET_HOOKS.push_back([] {
        if (contactAsyncBuf.recorded && contactAsyncBuf.ev) CK(cudaEventSynchronize(contactAsyncBuf.ev));
        if (contactAsyncBuf.pin) { CK(cudaFreeHost(contactAsyncBuf.pin)); contactAsyncBuf.pin = nullptr; contactAsyncBuf.cap = 0; }
        if (contactAsyncBuf.ev) { CK(cudaEventDestroy(contactAsyncBuf.ev)); contactAsyncBuf.ev = nullptr; }
        contactAsyncBuf.recorded = false;
      });
      contactAsyncHooked = true;
    }
    struct ContactReady { std::vector<float> contact; std::vector<std::string> text; };
    std::vector<float> contact;
    matrixjson::Task<ContactReady> contactFuture;
    struct WaitContact {
      matrixjson::Task<ContactReady>& f;
      ~WaitContact() { if (f.valid()) f.wait(); }
    } waitContact{contactFuture};
#if LF_CONTACT_OVERLAP
    // Only a resident pair with an ordinary distogram and enough room for both
    // its full logits and the diffusion preparation. shortPair also gates parking.
    const bool deferContacts = needContact && mg::WORLD == 1 && !sharded(t) && keptLo < 0 &&
        !loadEmbeddings && !savePair && !saveDisto && framesDir.empty() && !STAGES &&
        !LF_DISTO_CONTACT_FUSED && !M.flag("trunk.dialect.structuralTokens") &&
        M.has("batch.contactClasses") && t.pair && t.pairMask && t.C == 128 && t.n <= 1024 &&
        !hasW("trunk.distogram.hidden") && M.meta("trunk.distogram.bins") == 64 &&
        !SCRATCH_NS && !SCRATCH_TALLY && !shortPair(pairs, t.C) && !capturingNow() &&
        roomFor((size_t)8 << 30);
#else
    constexpr bool deferContacts = false;
#endif
    auto requestContacts = [&] {
      if (sharded(t) || !needContact) return;
      size_t cPairs = 0;
      if (!M.flag("trunk.dialect.structuralTokens") && contactProbabilitiesAsync(t, contactAsyncBuf, cPairs, deferContacts)) {
        cudaEvent_t ev = contactAsyncBuf.ev;
        const float* pin = contactAsyncBuf.pin;
        int dev = 0; CK(cudaGetDevice(&dev));
        contactFuture = matrixjson::spawn([ev, pin, cPairs, detailContacts, n = t.n, dev]() -> ContactReady {
          CK(cudaSetDevice(dev));
          CK(cudaEventSynchronize(ev));
          ContactReady cr;
          cr.contact.assign(pin, pin + cPairs);
          if (detailContacts && !cr.contact.empty()) cr.text = matrixText2(cr.contact.data(), n);
          return cr;
        });
      } else {
        contact = contactProbabilities(t);
      }
    };
    if (!deferContacts) requestContacts();
    // ...and their text, the same in every sample's file: rendered once, on a thread beside the diffusion (each sample's
    // writer rendered its own, half of what the fold waited for after its last confidence head)
    std::shared_future<std::vector<std::string>> contactText;
    struct JoinText { std::shared_future<std::vector<std::string>>& f; ~JoinText() { if (f.valid()) f.wait(); } } joinText{contactText};
    auto renderContacts = [&] {
      if (contactFuture.valid()) {
        ContactReady cr = contactFuture.get();
        contact = std::move(cr.contact);
        if (!cr.text.empty()) {
          std::promise<std::vector<std::string>> cp;
          cp.set_value(std::move(cr.text));
          contactText = cp.get_future().share();
        }
      }
      if (detailContacts && !contact.empty() && !contactText.valid())
        contactText = matrixjson::spawn([&contact, n = t.n] { return matrixText2(contact.data(), n); }).share();
    };
    if (!deferContacts && !contactFuture.valid()) renderContacts();
    // --save-embeddings / --save-distogram: what AF3's --save_embeddings and --save_distogram write -
    // the trunk's final single (tokens x 384) and pair (tokens x tokens x 128) representations, and
    // the distogram head's probabilities (tokens x tokens x bins) - as .npy files beside the structure
    struct PendingNpy { std::string part, finalPath; };
    std::vector<PendingNpy> pending;      // (written to <name>.part and committed only once this group finishes without overflow and wins)
    struct PendingNpyGuard {
      std::vector<PendingNpy>& files;
      size_t next = 0;
      void discard() noexcept {
        for (; next < files.size(); ++next) unlink(files[next].part.c_str());
      }
      ~PendingNpyGuard() noexcept { discard(); }
    } pendingGuard{pending};
    auto npyPath = [&](const std::string& name) {
      std::string part = name + ".part";
      pending.push_back({ part, name });
      return part;
    };
    auto commitPendingNpy = [&](bool keep) {
      if (!keep) { pendingGuard.discard(); return; }
      for (size_t& i = pendingGuard.next; i < pending.size(); ++i) {
        const auto& p = pending[i];
        if (rename(p.part.c_str(), p.finalPath.c_str()) != 0) {
          const int err = errno;
          pendingGuard.discard();     // lfFailJob can exit without unwinding on the command line.
          lfFailJob("Error: cannot write " + p.finalPath + ": " + strerror(err));
        }
      }
    };
    if ((!noConfidence || !gi) && (savePair || saveDisto) && outStem(out) != "/dev/null") {
      const std::string base = outStem(out);
      size_t n = t.n;
      // --save-interchain-embeddings / --save-interchain-distogram: the blocks between two chains only, a file each,
      // <stem>_pair_embeddings_<A>-<B>.npy (A's tokens x B's tokens x pair width) under the chains' labels in the
      // structure. The pair is not symmetric, so both orders are written; the distogram is, so one.
      std::vector<std::pair<std::string, std::vector<size_t>>> chains;      // (a label and its tokens, in the input's order)
      if (saveInterchainEmbeddings || saveInterchainDistogram) {
        const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
        std::map<int, size_t> at;
        for (size_t i = 0; i < n; ++i) {
          auto [it, fresh] = at.emplace(asym[i], chains.size());
          if (fresh) chains.push_back({ chainLabel(asym[i]), {} });
          chains[it->second].second.push_back(i);
        }
        for (auto& [label, tokens] : chains)
          for (char c : label)
            if (!std::isalnum((unsigned char)c)) {      // (it names a file)
              fprintf(stderr, "--save-interchain-*: chain id \"%s\" is not letters and digits\n", label.c_str()); return 1;
            }
        if (chains.size() < 2) printf("--save-interchain-*: one chain, so no inter-chain blocks\n");
      }
      // (a row of tokens at a time from the device, as writeNpyFromDevice keeps the host's memory small: one chain's
      // rows go to its files, one for each other chain)
      auto writeBlocks = [&](const std::string& name, const auto* dev, size_t width, bool bothOrders,
                             void (*transform)(float*, size_t, size_t) = nullptr) {
        std::vector<std::decay_t<decltype(*dev)>> staged(n * width);
        std::vector<float> row(n * width), block;
        for (size_t a = 0; a < chains.size(); ++a) {
          std::vector<size_t> others; std::vector<std::string> paths;
          std::vector<std::unique_ptr<FILE, int (*)(FILE*)>> files;      // (closed if a served job fails part-way: a later file's open, a copy)
          for (size_t b = bothOrders ? 0 : a + 1; b < chains.size(); ++b) {
            if (b == a) continue;
            others.push_back(b);
            paths.push_back(npyPath(base + "_" + name + "_" + chains[a].first + "-" + chains[b].first + ".npy"));
            files.emplace_back(openNpy(paths.back(), { chains[a].second.size(), chains[b].second.size(), width }), &fclose);
          }
          if (files.empty()) continue;
          for (size_t i : chains[a].second) {
            CK(cudaMemcpyAsync(staged.data(), dev + i * n * width, staged.size() * sizeof(staged[0]), cudaMemcpyDeviceToHost, STREAM));
            CK(cudaStreamSynchronize(STREAM));
            for (size_t k = 0; k < row.size(); ++k) row[k] = npyToFloat(staged[k]);
            if (transform) transform(row.data(), n, width);
            for (size_t f = 0; f < files.size(); ++f) {
              block.clear();
              for (size_t j : chains[others[f]].second) block.insert(block.end(), row.begin() + j * width, row.begin() + (j + 1) * width);
              fwrite(block.data(), sizeof(float), block.size(), files[f].get());
            }
          }
          for (size_t f = 0; f < files.size(); ++f) closeNpy(files[f].release(), paths[f]);
        }
      };
      if (savePair) writeNpyFromDevice<float>(npyPath(base + "_single_embeddings.npy"), t.single, { n, (size_t)t.Cs });
      if (saveEmbeddings) {
        if (t.p16) writeNpyFromDevice<P16>(npyPath(base + "_pair_embeddings.npy"), t.pair, { n, n, (size_t)t.C });
        else writeNpyFromDevice<float>(npyPath(base + "_pair_embeddings.npy"), t.pair, { n, n, (size_t)t.C });
      }
      if (saveInterchainEmbeddings) {
        if (t.p16) writeBlocks("pair_embeddings", reinterpret_cast<const P16*>(t.pair), t.C, true);
        else writeBlocks("pair_embeddings", t.pair, t.C, true);
      }
      if (saveDisto) {
        int bins = (int)M.meta("trunk.distogram.bins");
        float* logits = scratch<float>("disto.logits", n * n * bins);
        distogram(t, logits);
        // Keep the original host softmax, overlapping the next slab's copy with this one.
        void (*softmax)(float*, size_t, size_t) = [](float* p, size_t rows, size_t width) {
          const int nb = (int)width;
          for (size_t q = 0; q < rows; ++q) {
            float* r = p + q * nb; float mx = r[0];
            for (int b = 1; b < nb; ++b) mx = std::max(mx, r[b]);
            double sum = 0; for (int b = 0; b < nb; ++b) { r[b] = std::exp(r[b] - mx); sum += r[b]; }
            for (int b = 0; b < nb; ++b) r[b] = (float)(r[b] / sum);
          }
        };
        if (saveDistogram) writeNpyFromDevice<float>(npyPath(base + "_distogram.npy"), logits, { n, n, (size_t)bins }, STREAM, softmax);
        if (saveInterchainDistogram) writeBlocks("distogram", logits, bins, false, softmax);
      }
    }
    // Downloads above have synchronized the trunk. The batch loop owns the trunk and input segments.
    if (embeddingsOnly) {
      commitPendingNpy(true);
      if (profiling) trace.stop(40);
      releaseScratch();
      return 0;
    }
    // OpenDDE: the expander and refiner, then everything after runs on the structural tokens
    bool structural = M.flag("trunk.dialect.structuralTokens");
    Structural st;
    // (a served job that fails throws or returns past the frees below: these are given back then, or its next jobs run short of the card - CODEX)
    auto freeStructural = [&st] {
      if (!st.pair && !st.single) return;
      DIFF_EXTRA_BIAS = nullptr;
      for (float* p : {st.single, st.pair, st.targetFeat, st.bias, st.seqMask, st.pairMask}) if (p) CK(cudaFree(p));
      st = Structural{};
    };
    struct AtExit { std::function<void()> f; ~AtExit() { f(); } } stGuard{ freeStructural };     // (nothing left to free on the ordinary way out)
    // (chai-1's diffusion reads its own projection of the token features, not the trunk's: SEPARATE_STRUCTURE_TARGET_FEAT)
    const float *dS = t.single, *dP = t.pair, *dSeq = t.seqMask;
    const float* dTf = M.flag("trunk.dialect.chaiTokenEmbedding") ? TARGET_FEAT_STRUCTURE : t.targetFeat;
    int nD = t.n;
    std::vector<int> resAsym(M.i("batch.asymId"), M.i("batch.asymId") + t.n);
    cudaEvent_t structuralTime[3] = {};
    AtExit timeGuard{ [&] { for (auto ev : structuralTime) if (ev) cudaEventDestroy(ev); } };
    if (structural) {
      // (a large input's trunk scratch given back BEFORE the expansion, not after: its structural pair - ~2 tokens a
      // residue - takes two f32 [pairs, C] buffers of its own, 6.8 GB each at 1080 residues, which beside the trunk's
      // ordinary-path scratch ran out of a 40 GB card)
      releaseScratch();
      // The refiner has its own nested stage marks. Time both intervals on the stream without draining it here.
      for (auto& ev : structuralTime) CK(cudaEventCreate(&ev));
      if (STAGES) stage(nullptr);
      CK(cudaEventRecord(structuralTime[0], STREAM));
      st = lfheads::expandStructural(t.single, t.pair, t.targetFeat, t.n, fast, &t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4), structuralTime[1]);
      CK(cudaEventRecord(structuralTime[2], STREAM));
      if (STAGES) STAGE_MS.clear();     // keep the refiner's marks out of the diffusion breakdown
      swapBatch();
      dS = st.single; dP = st.pair; dTf = st.targetFeat; dSeq = st.seqMask; nD = st.n;
      DIFF_EXTRA_BIAS = st.bias;     // (every diffusion transformer block reads it: diffusion.cuh)
    }
    int dense = (int)M.meta("batch.dense");
    std::vector<float> mask(M.f("batch.predDenseAtomMask"), M.f("batch.predDenseAtomMask") + (size_t)nD * dense);
    // each phase gets the whole card: the trunk's scratch given back before the diffusion (held to the end, 1044 tokens
    // peaked at 21.3 GB with the trunk's 8 GB of it)
    MEM_PHASE = "diffusion";
    LEVER_FLOOR = 0;
    releaseScratch();
    // Diagnostic for five-sample Chai-1. Keep the existing trunk grouping,
    // but give the denoiser the shape of a standalone seed. The initial
    // preparation and every later batch must agree on this shape.
#ifndef LF_CHAI_SEED_BATCH
#define LF_CHAI_SEED_BATCH 0
#endif
    const bool oneSeedBatch = LF_CHAI_SEED_BATCH && samples == 5 && seedGroups[gi].size() > 1 &&
        mg::WORLD == 1 && !sharded(t) && !structural && !loadEmbeddings && !tapFrames &&
        !noConfidence && !t.drawn && !mcPossible && M.flag("trunk.dialect.chaiMsaFeatures");
    const size_t groupRows = oneSeedBatch ? (size_t)samples : seedGroups[gi].size() * (size_t)samples;
    // A five-row format must fit every slice, including the tail (7 capped at 5 runs as 5 + 2).
    const size_t groupWidth = sampleBatchWidth(groupRows, diffusion.maxParallelSamples);
    DIFF_BIAS_E8_ROWS5 = (groupRows == 5 && groupWidth == 5);
    diffdrv::setBg80MinRows(std::min(batchRuns, groupWidth));
    // on a card short of room the trunk's pair waits in host memory from here to the confidence head: the
    // streamed preparation reads it a chunk of rows at a time and the sampler not at all
    // (only where the preparation streams: the f16 path, and an encoder that takes the pair's projection)
    // ...and where parking it would make room for every block's biases held whole and keeping it would not, it is
    // parked for them: the biases are worth more (8,192 tokens on the GH200: diffusion 82.4 -> 42.9 s with the pair
    // parked and the biases held, where the pair kept had left the biases a super block at a time)
    const size_t pairB = pairs * t.C * (TRUNK_PAIR16 ? 2 : 4);
    const size_t prepB = diffdrv::prepBytes(pairs, t.n, true, keepBias16), biasB = diffdrv::biasBytes(nD, keepBias16);
    // ...the same preparation with every super block held instead of one made a step at a time: the held set is
    // biasB below, so the lazy one is not there to be asked for as well
    const size_t prepHeldB = diffdrv::prepBytes(pairs, t.n, false, keepBias16);
    // (the probe keeps prepB: until it answers, the biases are the lazy set, and lowering it here would make the
    // ask below jump from the pair alone to the whole held set on a card that was keeping the pair - two flip
    // windows in opposite directions, KITE)
    const bool biasesIfParked = roomFor(othersReserved("diff.pairOnCard") + prepB + (biasB > pairB ? biasB - pairB : 0));
    if (!structural && !sharded(t) && keptLo < 0 && DIFF_HALF && hasW("diffusion.encoder.embedTrunkPairCond") && shortPair(pairs, t.C) &&
        parkWorthIt("diff.pairOnCard", pairB + (biasesIfParked ? prepHeldB + biasB : prepB))) {
      // (the room asked for is the pair's AND what the preparation will hold beside it - asked for the pair alone, a
      // 6,916-token fold kept its 12.2 GB bf16 pair on the device and ran out in the preparation)
      parkToHost(t.pair, pairB); dP = nullptr;
    }
    if (sharded(t)) {                    // the diffusion's conditioning and token attention on this rank's rows
      if (structural) { fprintf(stderr, "a sharded pair: not OpenDDE\n"); return 1; }
      sh::DLO = t.shardLo; sh::DROWS = t.shardRows; dP = pairBase(t);
      GRAPHS = true;   // (the steps' graphs: their fences count generations on the device)
      if (DIFF_HALF && oneSample && !M.flag("diffusion.transformer.noResidual")) diffdrv::sharedBuffers(nD);
      // ...and short of room, this rank's share of the trunk pair waits in host memory from here: the streamed
      // preparation reads it a chunk of rows at a time from there and the sampler not at all (the one-GPU park's twin;
      // 9 GB a rank at 11,856 tokens on 4) - back for the contacts and the confidence head
      if (keptLo < 0 && shortPair(pairs, t.C)) {
        parkShare(t); dP = nullptr;
      }
    }
    // the diffusion's preparation and what it gives back after - made again for every batch after the first, since the
    // releaseScratch() before a batch's confidence head takes all of it (12+ seed x sample runs off one trunk came as
    // batches of ten and two, and the second batch's steps read the first's freed encoder and conditioning: NaN)
    diffdrv::FoldPtr dfPtr = diffdrv::makeFold();
    DiffusionFold& df = *dfPtr;
    AtExit dfGuard{ [&df] { diffdrv::destroyGraph(df, true); } };
    const bool pairParked = !structural && dP == nullptr;
#if LF_CONTACT_OVERLAP
    // After the trunk scratch barrier, before the first prepare(). The pair and
    // mask stay read-only through the join. Prefixes bypass shared scratch slots.
    if (deferContacts) {
      if (pairParked || dP != t.pair) lfFailJob("output contacts lost their resident pair");
      (void)Idev("batch.contactClasses");
      SideStream& streams = sideStream();
      CK(cudaEventRecord(streams.ev[0], STREAM));
      Side side(streams.ev[0], streams.ev[1]);
      {
        const char* prev = SCRATCH_NS;
        AtExit restore{ [prev] { SCRATCH_NS = prev; } };
        SCRATCH_NS = "@contact.";
        requestContacts();
      }
      side.join(LF_CONTACT_OVERLAP == 2);
      if (proc().mem) fprintf(stderr, "  output contacts on side stream (%s)\n",
                               LF_CONTACT_OVERLAP == 1 ? "overlap" : "joined control");
    }
#endif
    auto prepare = [&] {
    diffdrv::prepare(df, dS, dP, dTf, dSeq, nD, structural ? st.pair16 : TRUNK_PAIR16, low16);
    // (several GPUs, the diffusion run whole on each: the gathered pair is read by nothing past its preparation - the
    // confidence head reads this rank's slab - so it goes now, not parked to the host where the card is short: on 8
    // ranks that was 8 x 9 GB pinned at once at 5928 tokens)
    if (keptLo >= 0) { CK(cudaStreamSynchronize(STREAM)); freeEither(t.pair); t.pair = nullptr; diffdrv::clearTrunkPair(df); }
    // ...and the pair-sized tensors only the preparation reads, given back before the steps: the
    // transformer's and the encoder's pair LayerNorms and the per-super-block logits (1.4 GB at 1048
    // tokens, held through every step). Not the conditioning's chunk buffers (dc.f2*, pt.*): they are
    // CHUNK-sized whatever the length, and giving them back cost 16 ms of a 100 ms diffusion at 525
    // ...and the encoder's per-token-pair projection and its pair MLP's temporaries, which only its preparation
    // reads (folded into the atom pairs' conditioning): held through every step they were 8.8 GB of the
    // sampler's peak at 10761 tokens (branch tier2-host-pair)
#if LF_CONTACT_OVERLAP
    // The normal preparation cleanup drains the device before freeing matched
    // buffers. It also joins the contact copy before any later pair parking.
    releaseScratch({ "dt.pn", "dt.flat", "enc.tpln", "enc.tp", "enc.h1", "enc.h2", "@contact." });
#else
    releaseScratch({ "dt.pn", "dt.flat", "enc.tpln", "enc.tp", "enc.h1", "enc.h2" });
#endif
    // ...and on a card short of room the conditioning pair itself: the steps read the precomputed
    // single conditioning, the prepared encoder and the cached logits, never the pair (DCACHE stays
    // ready - its single base is what a later batch's precompute reads)
    if (shortPair((size_t)nD * nD, (int)M.meta("diffusion.conditioning.pairChannels"))) {
      releaseScratch({ "dc.pair" }); diffdrv::dropCondPair();
      // ...the preparation's chunk buffers (a fixed cost that matters only here), and the trunk's pair: the
      // sampler never reads it, so on a card short of room it waits in host memory for the confidence head
      releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj", "pt." });
      // (OpenDDE's too: its diffusion reads the structural pair, and its confidence head unparks the residue one)
      if (!sharded(t) && keptLo < 0 && t.pair && parkWorthIt("diff.pairOnCardAfter", pairs * t.C * (TRUNK_PAIR16 ? 2 : 4))) {
        parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4)); diffdrv::clearTrunkPair(df);
      }
    }
    };
    prepare();
    releaseConcatCopies(); memReport("diffusion prepared");
    // (the input's atoms and chains, which the scores and the files read: template.pdb parsed while the GPU samples)
    matrixjson::Task<void> atomsRead;
    if (!structural && !noConfidence) atomsRead = matrixjson::spawn([ids = chainNames()] { chainNames() = ids; foldAtoms(); });
    // --samples=N: N diffusion samples off one trunk (AF3 runs five) for every seed, each through the
    // confidence head and ranked by AF3's ranking score (src/scores.cuh). A seed's samples run as one
    // batch through the denoiser, sample k of seed s seeded sampleSeed(s, k); the best of them all is
    // written to --out, every one to <out>_sample<k>.pdb (<out>_seed<s>_sample<k>.pdb with several
    // seeds), and the scores to <out>_ranking_scores.csv.

    // every (seed, sample) through the denoiser together, up to ten a batch: a batch's GEMMs cost far
    // less than its rows (five samples' diffusion is 1.6x one's at 68 tokens) - and all of them in one batch where the
    // card has room for their rows (~4.7 KB an atom slot a run, measured; 8 asked): OpenDDE's own 5 seeds x 5 samples
    // at 518 residues on an A100, diffusion 20.7 -> 19.3 s, the preparation made once rather than three times
    std::vector<std::pair<uint64_t, int>> runs;
    for (uint64_t s : seedGroups[gi]) for (int k = 0; k < samples; ++k) runs.push_back({ s, k });
    // runs is seed-major. Do not let diff.batchAll join these batches.
    size_t perBatch = oneSeedBatch ? groupRows : batchRuns;
    if (!oneSeedBatch && runs.size() > perBatch && !sharded(t) && mg::WORLD == 1 &&
        lever("diff.batchAll", (runs.size() - perBatch) * (size_t)8192 * nD * dense))
      perBatch = runs.size();
    for (size_t c0 = 0; c0 < runs.size(); c0 += perBatch) {
    const size_t cn = std::min(perBatch, runs.size() - c0);
    if (structural && c0 > 0) swapBatch();     // the structural tokens again, for this batch's diffusion
    if (c0 > 0) {
      MEM_PHASE = "diffusion";
      LEVER_FLOOR = 0;
      diffdrv::destroyGraph(df, false);
      if (!structural) {             // (the trunk's pair as the first batch's preparation read it: parked again where it was)
        if (pairParked && t.pair) parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4));
        dP = t.pair;
      }
      diffdrv::setBg80MinRows(sampleBatchWidth(cn, diffusion.maxParallelSamples));
      prepare();
    }
    auto s0 = clock();
    NS = (int)cn;
    std::vector<uint64_t> seeds;
    for (size_t k = 0; k < cn; ++k) seeds.push_back(sampleSeed(runs[c0 + k].first, runs[c0 + k].second));
    // several GPUs with the diffusion whole on every rank and several samples a batch: the samples DEALT, sample k on
    // rank k % N (each its own seed, so the same walk as in the batch), the coordinates gathered after - every rank
    // ran every sample before, the whole batch's diffusion on each
    const bool dealt = (keptLo >= 0 || repl) && mg::WORLD > 1 && cn > 1;
    std::vector<uint64_t> mySeeds;
    for (size_t k = 0; k < cn; ++k) if (!dealt || (int)(k % mg::WORLD) == mg::RANK) mySeeds.push_back(seeds[k]);
    NS = (int)mySeeds.size();
    // --motif=<file>: "<token> <atom> <x> <y> <z>" lines, each named atom of that token found among its dense slots
    DiffusionOptions dopt = diffusion;
    if (!dopt.motifFile.empty()) {
      if (structural) { fprintf(stderr, "--motif: not on a model with structural tokens\n"); return 1; }
      std::ifstream mf(dopt.motifFile);
      if (!mf) { fprintf(stderr, "--motif=%s: cannot read it\n", dopt.motifFile.c_str()); return 1; }
      const int tokens = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
      // (names and chains as they are written: rf3's features name an atom token by its element alone)
      const int* names = M.i(M.has("batch.displayAtomNameChars") ? "batch.displayAtomNameChars" : "batch.refAtomNameChars");
      const float* live = M.f("batch.predDenseAtomMask");
      const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
      int token; std::string atom; float x, y, z;
      while (mf >> token >> atom >> x >> y >> z) {
        // (a negative token is a whole chain, asymId -token: a ligand's atoms are a token each, so they are found by
        // name across the chain - and refused when the name is not exactly one atom of it)
        if (token >= tokens) { fprintf(stderr, "--motif: token %d of %d\n", token, tokens); return 1; }
        int found = -1, matches = 0;
        for (int tk = token >= 0 ? token : 0; tk < (token >= 0 ? token + 1 : tokens); ++tk) {
          if (token < 0 && asym[tk] != -token) continue;
          for (int a = 0; a < dense; ++a) {
            const size_t i = (size_t)tk * dense + a;
            if (!live[i]) continue;
            std::string name;
            for (int c = 0; c < 4; ++c) if (names[i * 4 + c] > 0) name += (char)(names[i * 4 + c] + 32);
            if (name == atom) { found = (int)i; ++matches; }
          }
        }
        if (matches != 1) { fprintf(stderr, "--motif: %s %d has %d atoms named %s\n", token >= 0 ? "token" : "chain", token >= 0 ? token : -token, matches, atom.c_str()); return 1; }
        dopt.motifSlots.push_back(found); dopt.motifXyz.insert(dopt.motifXyz.end(), {x, y, z});
      }
      if (dopt.motifSlots.size() < 3) { fprintf(stderr, "--motif=%s: %zu atoms, a fit needs 3\n", dopt.motifFile.c_str(), dopt.motifSlots.size()); return 1; }
    }
    if (tapFrames && c0 == 0) {          // (the first seed's first batch's first sample)
      TAP().reserve(FrameStreamer::planned(steps), mask.size() * 3 * 4);
      frames.start(framesDir, mask.size() * 3, steps, structural ? M.i("structural.residueAtomGather") : nullptr,
                   (size_t)t.n * dense);
    }
    const auto firstFrameHook = FRAME_HOOK;
    auto runSampler = [&] {
      auto xs = sampleBatches(mySeeds, diffusion.maxParallelSamples, mask.size() * 3,
          [&](const std::vector<uint64_t>& seeds, size_t offset) {
        NS = (int)seeds.size();
        FRAME_HOOK = offset ? nullptr : firstFrameHook;
        return diffdrv::runAf3Sampler(steps, seeds, mask, df, dopt);
      });
      NS = (int)mySeeds.size();
      return xs;
    };
    std::vector<float> xs = runSampler();
    if (NS && xs.empty()) return 1;
    // A coordinate that is not a number must stop here: the heads drop a NaN distance and score such a sample like any
    // other, so it was written, and ranked, as a structure. Returns the first such sample of `xs`, or -1.
    auto badSample = [&]() -> int {
      const size_t per = mask.size();
      if (!per) return -1;
      for (size_t s = 0; s + per * 3 <= xs.size(); s += per * 3)
        for (size_t a = 0; a < per; ++a)
          if (mask[a] > 0.5f)
            for (int d = 0; d < 3; ++d) {
              uint32_t bits; std::memcpy(&bits, &xs[s + a * 3 + d], 4);     // (-use_fast_math must not fold the test away)
              if ((bits & 0x7f800000u) == 0x7f800000u) return (int)(s / (per * 3));
            }
      return -1;
    };
    auto badCoordinates = [&](size_t run) {
      lfFailJob("Error: seed " + std::to_string((unsigned long long)runs[run].first) + ", sample " + std::to_string(runs[run].second) +
                ": the diffusion gave coordinates that are not finite");
    };
#if LF_PV_PHASE_TRACE
    // Sample the sticky flag before any confidence work, including the
    // single-GPU path. Reading it here leaves the retry decision unchanged.
    auto tracePhase = [&](const char* phase, size_t first, size_t count) {
      const bool read = fl90::PV_HACC_USED && !fl90::PV_HACC_OFF;
      unsigned flag = 0;
      if (read) {
        CK(cudaMemcpyAsync(&flag, fl90::pvOvfDev(), sizeof flag, cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      }
      fprintf(stderr, "pv-phase seed=%llu n=%d after=%s first=%zu count=%zu rank=%d read=%d overflow=%d\n",
              (unsigned long long)seedGroups[gi][0], t.n, phase, first, count, mg::RANK, (int)read, read ? (int)flag : -1);
    };
    if (NS && !noConfidence) tracePhase("sampler", c0, cn);
#endif
#if LF_PV_STAGE_RETRY
    // The trunk check has already passed. Structural expansion, frame
    // streaming and multi-GPU jobs keep their existing group-level handling.
    const bool retryStages = NS && !pvRedo && !structural && !tapFrames && !repl && !dealt &&
        mg::WORLD == 1 && keptLo < 0 && !sharded(t) && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF;
    const bool stageOver = retryStages && fl90::pvOverflowed(), stageBad = retryStages && badSample() >= 0;
    if (stageOver || stageBad) {
      fprintf(stderr, "warning: seed %llu: %s, retrying batch beginning at sample %d with wide accumulators\n",
              (unsigned long long)runs[c0].first, stageOver ? "sampler overflow" : "coordinates that are not finite",
              runs[c0].second);
      ++pvStageRedone;
      WideRetry wide;
      // Overflow may come from preparation itself. Drop the narrow graph
      // before its scratch, then rebuild the same batch from the trunk.
      diffdrv::destroyGraph(df, false);
      releaseConcatCopies();
      releaseScratch();
      CHIRALITY = Chirality{};
      NS = 1;
      MEM_PHASE = "diffusion";
      LEVER_FLOOR = 0;
      if (!pairParked && !t.pair) unparkFromHost(t.pair, pairB);
      if (pairParked && t.pair) parkToHost(t.pair, pairB);
      dP = t.pair;
      prepare();
      releaseConcatCopies();
      NS = (int)mySeeds.size();
      xs = runSampler();
      if (xs.empty()) return 1;
      if (const int b = badSample(); b >= 0) badCoordinates(c0 + b);     // (no other arithmetic left to try)
    }
#endif
    if (dealt) {
      const size_t per = mask.size() * 3;
      mg::Shared& xS = mg::shared("sh.xs", perBatch * per * 4);
      for (size_t k = 0, j = 0; k < cn; ++k)
        if ((int)(k % mg::WORLD) == mg::RANK)
          CK(cudaMemcpyAsync((float*)xS.local + k * per, xs.data() + (j++) * per, per * 4, cudaMemcpyHostToDevice, STREAM));
      mg::fence(); mg::hostFence();
      xs.assign(cn * per, 0.f);
      for (size_t k = 0; k < cn; ++k)
        CK(cudaMemcpy(xs.data() + k * per, (const float*)xS.peer[k % mg::WORLD] + k * per, per * 4, cudaMemcpyDefault));
      mg::hostFence();           // (no rank writes its slots again before every rank has read them)
      NS = (int)cn;
    }
    const int badX = badSample();                 // (every rank's samples are in `xs` by now)
    // the steps' precomputed conditioning (steps x tokens rows, 5 GB at 100 steps and 10761 tokens) is read by
    // nothing after the sampler - the next batch makes its own - and held to the end it left the confidence
    // head short of room (freed here, before the sharded head too, not after it)
    if (diffdrv::hasPre(df)) {
      releaseScratch({ "pre." });
      diffdrv::clearPre(df);
    }
    if (SHARE_PARKED) { releaseScratch(); unparkShare(t); }     // (the share home, for the heads)
    FRAME_HOOK = nullptr;      // (the writer finishes the last frames while the confidence head runs)
    // several GPUs on a sharded pair, past the sampler: the confidence head of every sample and the contacts on held
    // rows (collective, rank 0's results); then the others leave and rank 0 writes the fold with the whole pair never
    // held anywhere
    // DEALT confidence (several GPUs, the diffusion whole on every rank, several samples): sample k's head on rank
    // k % N - the one-GPU head on the whole pair (head, bf16 where TRUNK_PAIR16) - its results to rank 0 through host
    // memory, into shardedConf
    std::vector<ConfidenceOut> shardedConf;
    auto dealConfidence = [&](const float* head) {
      const size_t nn = (size_t)t.n * t.n, nd = (size_t)t.n * dense;
      const int W = mg::WORLD;
      std::vector<int> pbI(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
      std::vector<float> pbM(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
      // As on one card, the output writer consumes pLDDT, PAE and the chain term. It never reads PDE.
      const size_t slot = 64 + 4 * (nd + 2 * nn);
      mg::HostSlots hs = mg::hostSlots("conf", cn * slot);
      for (size_t k = 0; k < cn; ++k) {
        if ((int)(k % W) != mg::RANK) continue;
        const float* xk = xs.data() + k * mask.size() * 3;
        std::vector<float> beta((size_t)nD * 3);
        for (int r = 0; r < nD; ++r) for (int c3 = 0; c3 < 3; ++c3)
          beta[r * 3 + c3] = pbM[r] ? xk[(size_t)pbI[r] * 3 + c3] : 0.f;
        float* dBeta = scratch<float>("conf.beta", beta.size());
        CK(cudaMemcpyAsync(dBeta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        HF3_CONF_POSITIONS = xk; HF3_CONF_SEED = runs[c0 + k].first * 1000003ull + (uint64_t)runs[c0 + k].second;
        ConfidenceOut ck = lfheads::confidenceHead(const_cast<float*>(head), t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n,
                                          false, {}, /*needPde=*/false);
        HF3_CONF_POSITIONS = nullptr;
#if LF_PV_PHASE_TRACE
        tracePhase("scored", c0 + k, 1);
#endif
        if (ck.plddt.size() != nd || ck.pae.size() != nn || ck.tmTerm.size() != nn) {
          fprintf(stderr, "dealt confidence: sample %zu's outputs are not %zu / %zu long\n", k, nd, nn); lfExit(1);
        }
        char* b = hs.base + k * slot;
        double hdr[4] = { ck.meanPlddt, ck.ptm, ck.iptm, ck.ptmRna }; memcpy(b, hdr, sizeof hdr);
        float* f = (float*)(b + 64);
        memcpy(f, ck.plddt.data(), nd * 4); memcpy(f + nd, ck.pae.data(), nn * 4);
        memcpy(f + nd + nn, ck.tmTerm.data(), nn * 4);
      }
      mg::barrier();                        // (every rank's samples in the slots)
      if (mg::RANK == 0)
        for (size_t k = 0; k < cn; ++k) {
          const char* b = hs.base + k * slot; const float* f = (const float*)(b + 64);
          ConfidenceOut ck; double hdr[4]; memcpy(hdr, b, sizeof hdr);
          ck.meanPlddt = hdr[0]; ck.ptm = hdr[1]; ck.iptm = hdr[2]; ck.ptmRna = hdr[3];
          ck.plddt.assign(f, f + nd); ck.pae.assign(f + nd, f + nd + nn);
          ck.tmTerm.assign(f + nd + nn, f + nd + 2 * nn);
          shardedConf.push_back(std::move(ck));
        }
      mg::barrier();                        // (rank 0 has read them)
      mg::freeHostSlots(hs);
    };
    if (keptLo >= 0) {                 // (the diffusion ran whole on every rank: its pair given back, the slab's view again)
      t.pair = (float*)t.zS->local; t.shardLo = keptLo; t.shardRows = keptRows; t.p16 = true;
      GRAPHS = false;
    }
    // (a confidence head with no sharded form: the pair onto rank 0, which runs the one-GPU head - where it fits)
    if (sharded(t) && confOnRank0) {
      GRAPHS = false;
      diffdrv::clearTrunkPair(df);
      pairOntoRank0(t);
      // (then the one-GPU rule for the pair's width: boltz2's and rf3's heads read it f32)
      TRUNK_PAIR16 = t.p16 && pairStays16(t.n, t.C, fast, keep16);
      if (!TRUNK_PAIR16) pairToF32(t);
      if (contact.empty()) contact = contactProbabilities(t);
    }
    auto enterConfidencePhase = [&]() {
      MEM_PHASE = "confidence";
      const int confC = structural ? (int)M.meta("ddeConfidence.pairChannels", t.C)
                                   : (int)M.meta("confidence.pairChannels", t.C);
      LEVER_FLOOR = SCRATCH_DIRECT ? blockedTriBFloor(t.n, confC, CONF_HALF) : 0;
    };
    if (repl && mg::WORLD > 1) {
      auto sc0 = clock();
      if (cn > 1) {
        enterConfidencePhase();
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        dealConfidence(t.pair);
        releaseConcatCopies();
      }
      confMs += ms(sc0, clock()); s0 += clock() - sc0;
      mg::release({ "" }, mg::FINAL);
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1;
    }
    if (sharded(t)) {
      enterConfidencePhase();
      GRAPHS = false;
      releaseScratch();                // (the sampler's: the heads allocate theirs beside the slab)
      diffdrv::clearTrunkPair(df);
      std::vector<int> pbI(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
      std::vector<float> pbM(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
      auto sc0 = clock();
      // (the contacts first, off the trunk's slab: the last sample's head then works in that slab, as the one-GPU
      // head does in the trunk's pair - a slab a rank, 4.7 GB at 12,103 tokens on 8)
      if (contact.empty()) contact = contactProbabilitiesSharded(t);
      releaseScratch({ "contact.", "disto." });    // (its whole-pair bin table and logits: 1.2 GB and more at 17,290 on 8)
      // DEALT (the diffusion whole on every rank and several samples): sample k's confidence head on rank k % N - the
      // one-GPU head on the whole pair, gathered again - its results to rank 0 through host memory; the sharded head
      // met at every block of every sample (on 4 x A6000 a 2,964-token sample's head was 2.2 s split, 1.7 on one GPU)
      const bool dealtConf = keptLo >= 0 && mg::WORLD > 1 && cn > 1;
      if (dealtConf) {
        float* whole = gatherWhole();
        const size_t pc = (size_t)t.n * t.n * t.C, nn = (size_t)t.n * t.n;
        const int W = mg::WORLD;
        SHORT_PAIR_SHARE = 1;                 // (the one-GPU head, the whole pair: bf16 only where it is short of room)
        const bool p16 = shortPair(nn, t.C);
        float* head = whole;
        if (!p16) { head = dalloc(pc); fromBf16K<<<blocks(pc), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(whole), head, pc); }
        const bool was16 = TRUNK_PAIR16; TRUNK_PAIR16 = p16;
        dealConfidence(head);
        TRUNK_PAIR16 = was16; SHORT_PAIR_SHARE = W;
        if (!p16) CK(cudaFree(head));
        mg::release({ "sh.whole" });
      }
      for (size_t k = 0; k < cn && !dealtConf; ++k) {
        const float* xk = xs.data() + k * mask.size() * 3;
        std::vector<float> beta((size_t)nD * 3);
        for (int r = 0; r < nD; ++r) for (int c3 = 0; c3 < 3; ++c3)
          beta[r * 3 + c3] = pbM[r] ? xk[(size_t)pbI[r] * 3 + c3] : 0.f;
        float* dBeta = scratch<float>("conf.beta", beta.size());
        CK(cudaMemcpyAsync(dBeta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        shardedConf.push_back(lfheads::confidenceSharded(*t.zS, t.shardLo, t.shardRows, t.single, t.targetFeat, dBeta, t.seqMask,
                                                t.pairMask, t.n, k + 1 == cn, /*needPde=*/false));
      }
      confMs += ms(sc0, clock()); s0 += clock() - sc0;   // (the confidence head's time its own, not the sampler's)
      mg::release({ "" }, mg::FINAL);   // (the others leave: nothing closed, rank 0's own freed)
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
      t.pair = nullptr; t.shardLo = -1; t.shardRows = 0; t.zS = t.zTS = nullptr; t.msa = nullptr;
      sh::DLO = -1; sh::DROWS = 0;
    }
    NS = 1;
    releaseConcatCopies(); memReport("diffusion");
    diffMs += ms(s0, clock());
    enterConfidencePhase();
    releaseScratch();
    CHIRALITY = Chirality{};     // (rf3's index was scratch: the next batch of samples builds it again)
    size_t atoms3 = mask.size() * 3;
    // the confidence head reads the pseudo-beta of the token space it runs in
    std::vector<int> pbIdx(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
    std::vector<float> pbMask(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
    if (structural) swapBatch();     // back to the residues, for the confidence's layout and the structure
    auto residueAtoms = [&](std::vector<float>& xk) {
      const int* gather = M.i("structural.residueAtomGather");
      std::vector<float> xr((size_t)t.n * dense * 3, 0.f);
      for (size_t a = 0; a < (size_t)t.n * dense; ++a) {
        if (gather[a] < 0) continue;
        for (int d = 0; d < 3; ++d) xr[a * 3 + d] = xk[(size_t)gather[a] * 3 + d];
      }
      xk = std::move(xr);
    };
    if (badX >= 0) {                 // (before any file is written)
      if (atomsRead.valid()) atomsRead.wait();
      renderContacts();
      if (retryGroup("sampler")) break;       // (an overflow is behind it: the whole group again, in wide arithmetic)
      badCoordinates(c0 + badX);
    }
    if (noConfidence) {
      if (retryGroup("sampler")) break;
      // Without a ranking the first requested sample owns --out and the trunk exports.
      if (c0 + cn < runs.size() && !t.pair && !structural && !pairParked)     // (parked before its preparation: the next batch reads it there too - CODEX)
        unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));
      if (out == "/dev/null") continue;
      std::vector<float> zero(structural ? (size_t)t.n * dense : mask.size(), 0.f);
      for (size_t k = 0; k < cn; ++k) {
        std::vector<float> xyz(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3);
        if (structural) residueAtoms(xyz);
        auto run = runs[c0 + k];
        try {
          if (many) writeStructure(native(sampleStem(run.first, run.second) + ext), xyz, zero.data());
          if (!gi && !c0 && !k) writeStructure(native(out), xyz, zero.data());
        } catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
      }
      continue;
    }
    // each sample's host work - its clash and disorder scores and, with several samples, its files - runs on a
    // thread beside the next sample's confidence head, joined at the batch's end (before the next batch's
    // swapBatch can change what the model's batch entries mean): 5 x ~23 ms of a 5-sample fold
    struct SampleDone { ConfidenceOut ck; std::vector<float> xk; uint64_t sd; int sk, k; std::string path;
                        StructureScores ss; double score; };
    std::vector<std::unique_ptr<SampleDone>> done;
    std::vector<matrixjson::Task<void>> hostWork;
    struct JoinHost {
      std::vector<matrixjson::Task<void>>& v;
      ~JoinHost() { for (auto& w : v) if (w.valid()) w.wait(); }
    } joinHost{hostWork};
    static LF_TLS std::vector<ConfDeferred> confSlots;
    static LF_TLS float* pinBeta = nullptr; static LF_TLS size_t pinBetaCap = 0;
    static LF_TLS bool confSlotsHooked = false;
    if (!confSlotsHooked) {
      FORGET_HOOKS.push_back([] {
        for (auto& s : confSlots) {
          if (s.ev) CK(cudaEventSynchronize(s.ev));
          if (s.pin) CK(cudaFreeHost(s.pin));
          if (s.ev) CK(cudaEventDestroy(s.ev));
        }
        confSlots.clear();
        if (pinBeta) { CK(cudaFreeHost(pinBeta)); pinBeta = nullptr; pinBetaCap = 0; }
      });
      confSlotsHooked = true;
    }
    // (a slot is three n x n planes of pinned memory: at most 2 GB of them, a sample past that taking the slot of one whose
    // host work is done - a hundred samples of 1,400 tokens, or five of 10,000, would pin more than a machine may have)
    const size_t confSlotB = ((size_t)t.n * t.n * 3 + (size_t)t.n * 24) * sizeof(float);
    const size_t nSlots = std::min(cn, std::max<size_t>(1, ((size_t)2 << 30) / confSlotB));
    if (confSlots.size() < nSlots) confSlots.resize(nSlots);
    const size_t betaNeed = cn * (size_t)nD * 3;
    if (pinBetaCap < betaNeed) {
      if (pinBeta) { float* old = pinBeta; pinBeta = nullptr; pinBetaCap = 0; CK(cudaFreeHost(old)); }
      CK(cudaMallocHost(&pinBeta, betaNeed * sizeof(float)));
      pinBetaCap = betaNeed;
    }
    const FoldAtoms& inputAtoms = [&]() -> const FoldAtoms& {       // (built here, before any thread reads it)
      try {
        if (atomsRead.valid()) atomsRead.get();
        return foldAtoms();
      } catch (const std::exception& e) { lfFailJob(e.what()); }
    }();
    renderContacts();                // (a sharded pair's, read above; or the async contact result)
    // the clash and disorder terms need the coordinates alone: every sample's on a thread from here, beside the heads
    std::vector<matrixjson::Task<StructureScores>> scoring;
    if (!structural)                 // (OpenDDE's read the residues' atoms, gathered below)
      for (size_t k = 0; k < cn; ++k)
        scoring.push_back(matrixjson::spawn([&xs, &inputAtoms, k, cn, atoms3, samples] {
          return scoresfast::structureScoresFast(std::vector<float>(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3), inputAtoms, samples, (int)cn);
        }));
    // (the files' atom order, every sample's the same: the first structure written gives it, and a later sample's two files then
    // need not wait for each other)
    auto orderOut = std::make_shared<std::promise<std::vector<size_t>>>();
    const std::shared_future<std::vector<size_t>> atomOrder = orderOut->get_future().share();
    // (what every sample's files share, or can be told of them before a head has run: sampler.cuh's ConfidencesAhead)
    const bool filesAhead = LF_HOST_TAIL && many && detail;
    const size_t headGuess = filesAhead ? confidencesHeadGuess(inputAtoms.atoms, t.n, dense, detailContacts && !contact.empty()) : 0;
    std::shared_future<std::vector<double>> maxContact;
    if (many && !contact.empty()) maxContact = matrixjson::spawn([&contact, n = t.n] { return confidencesMaxContact(contact, n); }).share();
    struct JoinMax { std::shared_future<std::vector<double>>& f; ~JoinMax() { if (f.valid()) f.wait(); } } joinMax{maxContact};
    CONF_REUSE = true; CONF_HELD = false;      // (the samples' heads share their target_feat projections: confidence.cuh)
    struct ConfStateReset { ~ConfStateReset() { CONF_DEFER = nullptr; CONF_REUSE = false; CONF_HELD = false; } } confStateReset;
#if LF_FL_SP_CONF != 0
    // Opt-in fresh-mask block-sparse TriAttn for confidence.blocks.* (Hopper Seer 8b/16b & Ampere sparsegrid80).
    // Strictly gated on --approx=2 --spatt, dynamic C=128/H=4/D=32 dims, and deterministic pre-allocation.
    sp_conf::Guard spConfGuard;
    if (sp_conf::enabled() && sparseAllowed()) {
      const int confC = M.has("confidence.pairChannels") ? (int)M.meta("confidence.pairChannels") : 0;
      int confBlks = 0;
      while (M.has("confidence.blocks." + std::to_string(confBlks) + ".singleChannels")) ++confBlks;
      bool confBlockDimsOk = (confC == 128 && confBlks > 0);
      int confHeads = 0, confDim = 0;
      for (int b = 0; b < confBlks && confBlockDimsOk; ++b) {
        const std::string bp = "confidence.blocks." + std::to_string(b);
        const std::string a1 = bp + ".pairAttention1", a2 = bp + ".pairAttention2";
        if (!M.has(a1 + ".heads") || !M.has(a1 + ".dimension") ||
            !M.has(a2 + ".heads") || !M.has(a2 + ".dimension")) {
          confBlockDimsOk = false;
          break;
        }
        const int h1 = (int)M.meta(a1 + ".heads"), d1 = (int)M.meta(a1 + ".dimension");
        const int h2 = (int)M.meta(a2 + ".heads"), d2 = (int)M.meta(a2 + ".dimension");
        if (h1 != 4 || d1 != 32 || h2 != 4 || d2 != 32) {
          confBlockDimsOk = false;
          break;
        }
        confHeads = h1; confDim = d1;
      }
      sp_conf::CommonGate cg{};
      cg.enabled = true;
      cg.sparseAllowed = sparseAllowed();
      cg.approx2 = approxAllowed(2);
      cg.allowApprox = lfmath::allowApprox();
      cg.fast = fast;
      cg.confHalf = CONF_HALF;
      cg.trunkPair16 = TRUNK_PAIR16;
      cg.structural = structural;
      cg.sharded = sharded(t);
      cg.world = mg::WORLD;
      cg.hasShardedConf = !shardedConf.empty();
      cg.hf3 = M.flag("confidence.hf3");
      cg.parallelPairformer = M.flag("trunk.dialect.parallelPairformer");
      cg.bf16TriAttBias = M.flag("trunk.dialect.bf16TriAttBias");
      cg.maskAllOnes = MASK_ALL_ONES;
      cg.pairMaskNull = (t.pairMask == nullptr);
      cg.pvHaccOff = fl90::PV_HACC_OFF;
      cg.pvHaccHold = fl90::PV_HACC_HOLD;
      cg.confC = confC;
      cg.confHeads = confHeads;
      cg.confDim = confDim;
      cg.confBlocks = confBlks;
      cg.allBlockDimsMatch = confBlockDimsOk;
      cg.n = t.n;
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
      {
        sp_conf::HopperGate hg{};
        hg.common = cg;
        hg.hopperKernels = hopperKernels();
        hg.seerCompiled = true;
        hg.fp8Asked = fp8Asked90();
        hg.fp8PhaseMatches = (fp8TriHopper() == fp8Asked90());
        hg.shortPair128 = shortPair((size_t)t.n * t.n, 128);
        hg.hasAsymId = M.has("batch.asymId") && M.len("batch.asymId") == (size_t)t.n;
#if LF_FL8_SP_SEER_4K != 0
        hg.seer8Compiled = true;
        hg.minN8 = LF_FL8_SEER_4K_MIN_N;
#if LF_FL8_SEER_SHORT
        hg.short8Allowed = seer8ShortModel && fl90::SEER_JOINT_MODEL && seer::short8Band(t.n);
#endif
#endif
#if LF_FL16_SP_SEER != 0
        hg.seer16Compiled = true;
        hg.minN16 = LF_FL16_SEER_MIN_N;
#endif
        hg.pv8tRefused = fl90::PV8T_REFUSED;
        hg.pv8tWillConsume = fl90::pv8tWillConsume(t.n, 4, 32);
        hg.kv16PackWillConsume = fl90::kv16PackWillConsume(t.n, 4, 32);
        hg.maxN = seer::MAX_N16;
        if (sp_conf::hopperEligible(hg)) {
          if (capturingNow()) {
            lfFailJob("sp_conf: cannot pre-allocate Seer16 metadata during CUDA graph capture");
          }
          sp_conf::drainPending([](void* p) {
            (void)cudaStreamSynchronize(STREAM);
            const cudaError_t fe = lfFree(p);
            ++MEM_GEN;
            if (fe != cudaSuccess) lfFailJob(std::string("sp_conf: failed to free deferred Seer16 metadata: ") + cudaGetErrorString(fe));
          });
          auto& sm = seer::metaDev16();
          if (sm.qMean != nullptr) {
            lfFailJob("sp_conf: unexpected live Seer16 metadata before confidence");
          }
          const uint64_t confChainFloor = sp_conf::computeChainFloorMask(M.i("batch.asymId"), t.n);
          const size_t elems = sp_conf::seer16Elems(t.n);
          constexpr size_t scores = (size_t)seer::SELECTOR_HEADS * seer::MAX_TILES16 * seer::MAX_TILES16;
          const size_t bytes = sp_conf::seer16Bytes(t.n, seer::SELECTOR_HEADS, seer::MAX_TILES16, seer::SP_BUF64_BYTES);
          half* q = nullptr;
          ++MEM_GEN;
          const cudaError_t err = lfMalloc(&q, bytes);
          if (err != cudaSuccess) {
            (void)cudaGetLastError();
            lfFailJob("sp_conf: deterministic Seer16 pre-allocation failed (" + std::to_string(bytes) +
                      " bytes): " + std::string(cudaGetErrorString(err)));
          }
          auto* b = reinterpret_cast<float*>(q + 2 * elems);
          sm = { q, q + elems, b, reinterpret_cast<uint32_t*>(b + scores) };
          sp_conf::HostBindings hb{};
          hb.sparsePass = &fl90::SPARSE_PASS;
          hb.seerReady = &fl90::SEER_READY;
          hb.chainFloorMask = &seer::FL16_CHAIN_FLOOR_MASK;
          hb.bytes16Model = &bytes16::MODEL;
          hb.clearSeerMeta = []() noexcept { seer::metaDev16() = {}; };
          spConfGuard.armHopper(q, confChainFloor, !fp8Asked90(), hb);
        }
      }
#endif
#if LF_SPARSE_GRID80
      if (!spConfGuard.hopper) {
        sp_conf::AmpereGate ag{};
        ag.common = cg;
        ag.sparseGrid80Compiled = true;
        ag.hopperKernels = hopperKernels();
        const int cc = ccOf();
#if LF_SPARSE_GRID80_WIDE_SM80
        ag.wideOn = sparsegrid80::WIDE_ON;
        ag.wideDeviceOk = sparsegrid80::wideFixedDevice(cc);
#if LF_SPARSE_GRID80_ADAPT_SKIP_CONF
        ag.wideAdaptSkipConf = sparsegrid80::wideAdaptActive();
#endif
        ag.wideMinN = (cc == 89) ? LF_SPARSE_GRID80_WIDE_MIN_SM89 : LF_SPARSE_GRID80_WIDE_MIN_N;
        ag.wideKKeep = sparsegrid80::wideAdaptActive() ? sparsegrid80::WIDE_ADAPT_K_MIN : sparsegrid80::wideKKeep(t.n);
#endif
        ag.beanOn = sparsegrid80::ON;
        ag.beanArchOk = LF_SPARSE_GRID80_ALL_SM80 ? (cc >= 80)
            : (cc == 86 || (LF_SPARSE_GRID80_SM80 && cc == 80) || (LF_SPARSE_GRID80_OTHER && cc >= 80 && cc < 90));
        ag.beanMinN = sparsegrid80::minTokens(cc);
        ag.beanKKeep = sparsegrid80::K_KEEP;
        ag.bk = sparsegrid80::BK;
        ag.maxNkBlk = sparsegrid80::MAX_NK_BLK;
        if (sp_conf::ampereEligible(ag)) {
          spConfGuard.armAmpere();
        }
      }
#endif
    }
#endif
    ConfDeferred* lastDeferSlot = nullptr;
    auto confStart = clock();
    for (int k = 0; k < (int)cn; ++k) {
      const uint64_t sd = runs[c0 + k].first; const int sk = runs[c0 + k].second;
      std::vector<float> xk(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3);
      auto s1 = clock();
      // pseudo-beta off the structure, then the confidence head
      float* beta = pinBeta + (size_t)k * nD * 3;
      // (rf3's head too: its distance embedding reads atomworks' representative atom - CB, CA for glycine, C4/C2 for a
      // nucleotide - which is this pseudo-beta; it read CA here, pae 0.11 / pde 0.16 off stock RF3 on a plain protein,
      // sokrypton/alphafold3 cc727dd. confidenceCaDgram keeps rf3's own binning)
      for (int r = 0; r < nD; ++r) for (int a = 0; a < 3; ++a)
        beta[r * 3 + a] = pbMask[r] ? xk[(size_t)pbIdx[r] * 3 + a] : 0.f;
      float* dBeta = scratch<float>("conf.beta", (size_t)nD * 3);
      CK(cudaMemcpyAsync(dBeta, beta, (size_t)nD * 3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      ConfidenceOut ck;
      // (helixfold3's head reads the sample's atoms, rotated by a draw of the sample's own)
      HF3_CONF_POSITIONS = xk.data(); HF3_CONF_SEED = sd * 1000003ull + (uint64_t)sk;
      bool deferHere = false;
      if (structural) {
        // OpenDDE's head on the RESIDUES (native OpenDDE v1's pair_output_space "residue": select_pair_output_branch hands
        // the confidence head the trunk's residue single and pair from before the structural expansion, the residue
        // s_inputs, each residue's distogram representative atom - its pseudo-beta - and no structural attention bias;
        // its PAE comes out residue by residue). It ran on the structural sub-tokens here, as af3-any-model's
        // opendde_confidence does: on a 60-residue chain pLDDT 88.2 against native's 75.8-78.0, and a confidence that
        // barely moved between samples (9yw4: pTM 0.65 for samples at TM 0.47 and 0.86, native 0.65-0.82), so the
        // ranking picked by the disorder term alone. The sample's atoms first, onto the residues' dense slots
        residueAtoms(xk);
        const int* rpb = M.i("batch.tokenAtomsToPseudoBeta.indices"); const float* rpm = M.f("batch.tokenAtomsToPseudoBeta.mask");
        std::vector<float> rbeta((size_t)t.n * 3, 0.f);
        for (int r = 0; r < t.n; ++r) if (rpm[r]) for (int d = 0; d < 3; ++d) rbeta[r * 3 + d] = xk[(size_t)rpb[r] * 3 + d];
        float* dRBeta = scratch<float>("conf.rbeta", rbeta.size());
        CK(cudaMemcpyAsync(dRBeta, rbeta.data(), rbeta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        const bool ddeP16 = LF_DDE_CONF_P16 && CONF_HALF && bf16Tensor();
        const float* resPair = t.pair; float* widened = nullptr;
        struct WidenedGuard {
          float*& p;
          ~WidenedGuard() noexcept { if (p) { (void)cudaStreamSynchronize(STREAM); (void)cudaFree(p); p = nullptr; } }
        } widenedGuard{widened};
        if (TRUNK_PAIR16 && !ddeP16) {          // (the f32 head reads an f32 pair)
          const size_t pc = (size_t)t.n * t.n * t.C;
          widened = dalloc(pc);
          fromBf16K<<<blocks(pc), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(t.pair), widened, pc);
          resPair = widened;
        }
        DdeConfidence dc = lfheads::ddeConfidence(resPair, t.single, t.targetFeat, dRBeta, t.seqMask, t.pairMask, nullptr,
                                         t.n, dense, t.n, false, true, /*needPde=*/false, ddeP16, ddeP16 && TRUNK_PAIR16);
        if (widened) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(widened)); widened = nullptr; }
        ck.plddt = std::move(dc.plddt);
        ck.pae = std::move(dc.pae); ck.pde = std::move(dc.pde);
        std::vector<float> term = std::move(dc.tmTerm), chainTerm = std::move(dc.tmChain);
        const std::vector<char> frame = tokenFrameMask(t.n);   // (pTM's anchors: AF3's pae_single_mask)
        auto reduce = [&](bool interOnly) {
          double bestTm = -1e30; bool any = false;
          for (int i = 0; i < t.n; ++i) {
            if (!frame[i]) continue;
            double tot = 0; int cnt = 0;
            for (int j = 0; j < t.n; ++j) {
              if (interOnly && resAsym[i] == resAsym[j]) continue;
              tot += term[(size_t)i * t.n + j]; ++cnt;
            }
            if (cnt && std::isnan(tot / cnt)) return (double)NAN;
            if (cnt) { any = true; bestTm = std::max(bestTm, tot / cnt); }
          }
          return any ? bestTm : NAN;
        };
        ck.ptm = reduce(false); ck.iptm = familyIptm(reduce(true));
        ck.tmTerm = std::move(chainTerm);   // (the chain-level scores' term: ConfidenceOut's)
        const float* am = M.f("batch.predDenseAtomMask");
        double sum = 0, count = 0;
        for (size_t a = 0; a < ck.plddt.size(); ++a) if (am[a]) { sum += ck.plddt[a]; count += 1; }
        ck.meanPlddt = sum / std::max(count, 1.0);
      } else {
        if (!shardedConf.empty()) { ck = std::move(shardedConf[k]); }      // (made on every GPU above)
        else {
        const bool wasParked = !t.pair;
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        // the last confidence call of a fold short of room works in the trunk's pair (nothing reads it after); 🔴 and
        // every one before it, short of room, parks the trunk's pair in host memory once the head has copied it (the
        // next sample's call unparks it, above): the head's own pair beside the trunk's, and its triangle's b, did not
        // fit - 12,416 tokens on a 97.8 GB GH200 passed the fit check, folded its trunk in 50 minutes, and ran out in
        // the first sample's confidence head (two 39.5 GB pairs and a 19.7 GB b, 2026-12-01)
        bool last = c0 + k + 1 == runs.size();
        const bool shortHere = shortPair((size_t)t.n * t.n, t.C);
        const size_t trunkPairB = (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4);
        deferHere = !shortHere && dense <= 24 &&
                    (!M.flag("trunk.dialect.chaiConfidence") || confidenceDeferChai(t.n)) &&
                    !M.flag("trunk.dialect.rnaPtm") &&
                    !M.flag("confidence.hf3");          // (the heads without a deferred form)
        if (deferHere && !lastDeferSlot) confStart = s1;
        if (deferHere && (size_t)k >= nSlots) hostWork[k - nSlots].wait();
        // ...and a call before the last, where the pair came back from the host for it (parked for the sampler: the
        // host's copy is still whole), works in that device copy too and gives it back after - the next call unparks
        // again. The head's own pair beside the unparked one was two bf16 pairs at once, the floor of a fold of several
        // samples: 13,416 tokens x 5 on an H100 in 8 bits ran out there, "conf.pair wants 46.08 GB" with 33.8 free
        // (2026-12-24). One host-to-device copy a sample where it was that, a device copy and a park
        const bool viaHost = LF_CONF_VIA_HOST && wasParked && !last && shortHere && !affinityPass && TRUNK_PAIR16 && mg::WORLD == 1;
        const bool consumePair = (last || viaHost) && shortHere && !affinityPass;
        auto scoreSample = [&] {
#if LF_FL_SP_CONF != 0 && LF_FL_SP_SEER != 0
          if (spConfGuard.hopper) fl90::SEER_READY = false;
#endif
          CONF_DEFER = deferHere ? &confSlots[k % nSlots] : nullptr;
          ck = lfheads::confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, consumePair,
                              (last || !shortHere) ? std::function<void()>{} : std::function<void()>([&] {
                                // (only where what the head still makes - its triangle's b, a whole bf16 pair - would not fit
                                // beside it: parked where it was not needed, 4,096 tokens on an A100 spent 4.8 s more in the head)
                                size_t f, tt; deviceMemInfo(&f, &tt);
                                if (f < (size_t)t.n * t.n * t.C * 2 + spareKept(tt, 20)) parkToHost(t.pair, trunkPairB);
                              }), /*needPde=*/false);     // (its PDE is read by no output file and no ranking: not made)
          CONF_DEFER = nullptr;
        };
        scoreSample();
#if LF_PV_PHASE_TRACE
        tracePhase("scored", c0 + k, 1);
#endif
#if LF_PV_STAGE_RETRY && LF_PV_CONF_RETRY
        // Never consume the flag if the head could have overwritten the
        // trunk pair. The existing group retry handles that case below.
        if (retryStages && (!consumePair || viaHost) && fl90::pvOverflowed()) {      // (viaHost: the host's copy is whole)
          fprintf(stderr, "warning: seed %llu sample %d: confidence overflow, retrying this sample with wide accumulators\n",
                  (unsigned long long)sd, sk);
          ++pvStageRedone;
          WideRetry wide;
          // The flag read waited for all deferred copies. No worker owns
          // this slot yet. Refill it before publishing any score or file.
          CONF_HELD = false;
          releaseConcatCopies();
          releaseScratch();
          if (viaHost) { freeEither(t.pair); t.pair = nullptr; }     // (the head worked in it: the host's is the pair)
          if (!t.pair) unparkFromHost(t.pair, trunkPairB);
          dBeta = scratch<float>("conf.beta", (size_t)nD * 3);
          CK(cudaMemcpyAsync(dBeta, beta, (size_t)nD * 3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));
          scoreSample();
        }
#endif
        // ...and short of room, the head's own pair goes once its sample is scored, or the next sample's call holds it
        // beside the unparked trunk pair and its triangle's b: 7,936 tokens on a 40 GB A100 ran out there, "trib.bbf
        // wants 16.12 GB" with conf.pair's 16.12 still held from the sample before (2026-12-01)
        if (viaHost) { freeEither(t.pair); t.pair = nullptr; }     // (the head's working copy: the host's is the pair)
        if (shortHere) releaseScratch({ "conf.pair" });
        // (and its heads' row chunks, over 1 GB: the next sample's blocks take the whole forms that fitted without them)
        if (shortHere) releaseScratch({ "conf.ln", "conf.ln2", "conf.sym", "conf.symT", "conf.logits", "conf.interLogits" });
        releaseConcatCopies(); memReport("confidence");
        }
      }
      HF3_CONF_POSITIONS = nullptr;
      ConfDeferred* slot = deferHere ? &confSlots[k % nSlots] : nullptr;
      if (slot) lastDeferSlot = slot;
      else confMs += ms(s1, clock());
      auto d = std::make_unique<SampleDone>();
      d->ck = std::move(ck); d->xk = std::move(xk); d->sd = sd; d->sk = sk; d->k = k;
      if (many) d->path = out == "/dev/null" ? out : native(sampleStem(sd, sk) + ext);
      SampleDone* dp = d.get(); done.push_back(std::move(d));
      auto kOrder = k == 0 ? std::move(orderOut) : nullptr;
      const bool failThrows = lfdone::failThrows || !lfdone::path.empty();
      int hwDev = 0; if (slot) CK(cudaGetDevice(&hwDev));
      hostWork.push_back(matrixjson::spawn([dp, slot, hwDev, many, detail, detailContacts, n = t.n, dense, &contact, contactText, &inputAtoms, cn, samples, filesAhead, headGuess, maxContact,
                                                         kOrder = std::move(kOrder), atomOrder, failThrows,
                                                         scoresLater = structural ? matrixjson::Task<StructureScores>() : std::move(scoring[k]),
                                                         ids = chainNames()]() mutable {
        struct FailMode { bool prev; FailMode(bool v) : prev(lfdone::failThrows) { lfdone::failThrows = v; } ~FailMode() { lfdone::failThrows = prev; } } fm(failThrows);
        try {
          auto scores = std::move(scoresLater);     // (waited for in here, however this ends)
          chainNames() = ids;  // The writer thread has its own chain labels.
          // (the structure's file and the confidences' beside each other and the scores, each from the moment what it reads of
          // the head is on the host)
          const bool files = many && dp->path != "/dev/null";
          ConfidencesAhead ahead;
          matrixjson::Task<void> structure, confidences;
          auto writeFiles = [&] {
            structure = matrixjson::spawn([dp, &ids, failThrows, myOrder = std::move(kOrder)]() mutable {
              FailMode sfm(failThrows);
              try {
                chainNames() = ids;
                auto order = writeStructure(dp->path, dp->xk, dp->ck.plddt.data());
                if (myOrder) myOrder->set_value(std::move(order));
              } catch (...) { if (myOrder) myOrder->set_exception(std::current_exception()); throw; }
            });
            if (!files || !detail) return;
            confidences = matrixjson::spawn([&, dp, slot, n, dense, failThrows] {
              FailMode sfm(failThrows);
              chainNames() = ids;
              writeConfidencesFile(dp->path, atomOrder.get(), n, dense, dp->ck.plddt, contact, contactText.valid() ? &contactText.get() : nullptr,
                                   [&] { return matrixText2(slot ? confidencePae(*slot) : dp->ck.pae.data(), n); }, detailContacts, &ahead);
            });
          };
          if (slot) {
            CK(cudaSetDevice(hwDev));
            if (files && filesAhead) confidencesAhead(ahead, dp->path, headGuess, n, contactText.valid() ? &contactText.get() : nullptr);
            confidenceFinishPlddt(*slot, dp->ck);
            if (many) writeFiles();
            confidenceFinishPairs(*slot, dp->ck);
          } else if (many) writeFiles();
          // AF3's clash and disorder terms, this sample's
          dp->ss = scores.valid() ? scores.get() : scoresfast::structureScoresFast(dp->xk, inputAtoms, samples, (int)cn);
          dp->score = rankingScore(dp->ck.ptm, dp->ck.iptm, dp->ss);
          if (!many) return;
          if (files)
            writeConfidencesSummary(dp->path, atomOrder.get(), n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm, contact, dp->ck.ptm,
                                    dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered, dp->ck.ptmRna,
                                    maxContact.valid() ? &maxContact.get() : nullptr);
          if (confidences.valid()) confidences.get();
          structure.get();
        } catch (...) { if (kOrder) kOrder->set_exception(std::current_exception()); throw; }
      }));
    }
    if (lastDeferSlot) {
      CK(cudaEventSynchronize(lastDeferSlot->ev));
      confMs += ms(confStart, clock());
    }
#if LF_FL_SP_CONF != 0
    spConfGuard.finish([](void* ptr) {
      const cudaError_t se = cudaStreamSynchronize(STREAM);
      const cudaError_t fe = lfFree(ptr);
      ++MEM_GEN;
      if (se != cudaSuccess) lfFailJob(std::string("sp_conf: stream sync failed: ") + cudaGetErrorString(se));
      if (fe != cudaSuccess) lfFailJob(std::string("sp_conf: failed to free Seer16 metadata: ") + cudaGetErrorString(fe));
    });
#endif
    CONF_REUSE = false; CONF_HELD = false;
    // (a writer that cannot write its file says which, and ends the job: colabfold-cuda#6)
    std::string hostErr;
    int hostCode = 1;
    for (auto& w : hostWork) {
      try { w.get(); }
      catch (const JobFailure& e) { if (hostErr.empty()) { hostErr = e.what(); hostCode = e.code; } }
      catch (const std::exception& e) { if (hostErr.empty()) hostErr = std::string("Error: ") + e.what(); }
    }
    if (!hostErr.empty()) lfFailJob(hostErr, hostCode);
    if (retryGroup("confidence")) break;
    if (!kept && c0 + cn < runs.size()) kept = Kept{ bestScore, best, bestSeed, bestSS, ranking.size(), conf, x, bestContact, affinityX, affinityIptm, bestPath };
    for (auto& dp : done) {          // (in sample order: the lines, the ranking and the best, as before)
      if (many) {
        // (ipTM only for a complex: one chain has none, and "nan" read as a fault)
        char ip[64] = ""; if (dp->ck.iptm == dp->ck.iptm) snprintf(ip, sizeof ip, "  ipTM %.4f", dp->ck.iptm);
        if (dp->ck.ptmRna == dp->ck.ptmRna) snprintf(ip + strlen(ip), sizeof ip - strlen(ip), "  pTM(RNA) %.4f", dp->ck.ptmRna);
        printf("  seed %llu sample %d: mean pLDDT %.2f  pTM %.4f%s  ranking %.4f%s%s\n", (unsigned long long)dp->sd,
               dp->sk, dp->ck.meanPlddt, dp->ck.ptm, ip, dp->score, staged ? "" : " -> ", staged ? "" : dp->path.c_str());
        char row[96]; snprintf(row, sizeof row, "%llu,%d,%.17g", (unsigned long long)dp->sd, dp->sk, dp->score);
        ranking.push_back(row);
      }
      if (!std::isfinite(dp->score)) {
        char buf[96]; snprintf(buf, sizeof buf, "sample %d: ranking score %f is not finite", dp->k, dp->score);
        lfFailJob(buf);
      }
      // (Boltz's affinity head reads the pass's sample of highest ipTM: boltz2.py argsort(iptm, descending)[0])
      if (affinityPass && dp->ck.iptm == dp->ck.iptm && (affinityX.empty() || dp->ck.iptm > affinityIptm)) {
        affinityIptm = dp->ck.iptm; affinityX = dp->xk;
      }
      if (dp->score > bestScore || x.empty()) {
        bestScore = dp->score; best = dp->sk; bestSeed = dp->sd; conf = std::move(dp->ck); x = std::move(dp->xk); bestSS = dp->ss;
        bestPath = dp->path; bestHere = true;
      }
    }
    }
    // (the best's contact map is its own trunk's, one a seed: taken once the group is ranked - nothing below reads this group's)
    if (bestHere && !pvOverflow) {
      if (contactFuture.valid()) contact = contactFuture.get().contact;
      if (contactText.valid()) contactText.wait();
      bestContact = std::move(contact);
    }
    commitPendingNpy(!pvOverflow && (noConfidence ? gi == 0 : bestHere));
    trunkMs += ms(f0, f1);
    if (frameTapGuard.active) { frameTapGuard.active = false; TAP().shrink(); }   // (a failed write belongs to this job)
    if (lastGroup && !pvOverflow && !framesDir.empty()) {
      frames.finish();
      printf("frames: %d written, %d dropped\n", frames.written, TAP().dropped);
    }
    if (lastGroup && !pvOverflow && !noConfidence && many && out != "/dev/null") {        // AlphaFold 3's ranking_scores.csv
      FILE* rf = openOut(native(stem + "_ranking_scores.csv"), "w");
      fprintf(rf, "seed,sample,ranking_score\n");
      for (auto& r : ranking) fprintf(rf, "%s\n", r.c_str());
      closeOut(rf, native(stem + "_ranking_scores.csv"));
    }
    if (pvOverflow && kept) {
      bestScore = kept->score; best = kept->best; bestSeed = kept->seed; bestSS = kept->ss; ranking.resize(kept->ranked);
      conf = std::move(kept->conf); x = std::move(kept->x); bestContact = std::move(kept->contact); bestPath = kept->path;
      affinityX = std::move(kept->affX); affinityIptm = kept->affIptm;
    }
    if (structural) {
      freeStructural();
      float elapsed;
      CK(cudaEventElapsedTime(&elapsed, structuralTime[0], structuralTime[1])); expandMs += elapsed;
      CK(cudaEventElapsedTime(&elapsed, structuralTime[1], structuralTime[2])); refineMs += elapsed;
    }
    auto f2 = clock();
    auto f3 = f2;
    if (lastGroup && !pvOverflow && !affinityChain.empty() && !affinityPass) affinityFirstX = x;
    if (lastGroup && !pvOverflow && affinityPass) {     // the affinity head, on this pass's trunk and its best-ipTM sample (affinity.cuh)
      const int n = t.n;
      if (affinityX.empty()) lfFailJob("Boltz-2's affinity pass: no sample has an ipTM to choose by");
      if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));
      const int* pbI = M.i("batch.tokenAtomsToPseudoBeta.indices");
      const float* pbM = M.f("batch.tokenAtomsToPseudoBeta.mask");
      const int* binderOf = M.i("batch.affinityBinder");
      auto flagAt = [&](const char* k, int i) { return M.has(k) && M.i(k)[i] != 0; };
      std::vector<float> host((size_t)n * 5);      // rep (n x 3: Boltz's token_to_rep_atom, AF3's pseudo-beta), binder, receptor
      for (int i = 0; i < n; ++i) {
        if (!(pbM[i] > 0)) lfFailJob("token " + std::to_string(i) + " has no representative atom for the affinity head");
        for (int k = 0; k < 3; ++k) host[(size_t)i * 3 + k] = affinityX[(size_t)pbI[i] * 3 + k];
        host[(size_t)n * 3 + i] = binderOf[i] ? 1.f : 0.f;
        host[(size_t)n * 4 + i] = flagAt("batch.isDna", i) || flagAt("batch.isRna", i) || flagAt("batch.isLigand", i) ? 0.f : 1.f;
      }
      float* dev = dalloc(host.size());
      struct AffBufs {
        float *a = nullptr, *b = nullptr;
        ~AffBufs() {
          if (a || b) (void)cudaStreamSynchronize(STREAM);
          if (a) (void)cudaFree(a);
          if (b) (void)cudaFree(b);
        }
      } affBufs{dev, nullptr};
      float* sAff = dalloc((size_t)n * t.F);
      affBufs.b = sAff;
      CK(cudaMemcpyAsync(dev, host.data(), host.size() * 4, cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(sAff, t.targetFeat, (size_t)n * t.F * 4, cudaMemcpyDeviceToDevice, STREAM));
      const std::string TS = "targetFeat.encoder.targetFeatSum.";
      affinityInputsK<<<blocks((size_t)n * t.F), 256, 0, STREAM>>>(sAff, Fdev("batch.profile"), Fdev("batch.deletionMean"),
        Fdev("batch.affinityProfile"), flagDev("batch.isDna"), W(TS + "msaProfile"),
        hasW(TS + "dnMsaProfile") ? W(TS + "dnMsaProfile") : nullptr, n, t.F);
      affinityResult = lfheads::affinityHead(t.pair, sAff, dev, dev + (size_t)n * 3, dev + (size_t)n * 4, n);
      CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(dev)); CK(cudaFree(sAff));
      affBufs.a = affBufs.b = nullptr;
      affinityDone = true;
    }
    if (lastGroup && !pvOverflow) {      // (the fold's outputs, once its every seed has run)
    if (!noConfidence) {
    std::vector<size_t> order;
    try { order = writeStructure(native(out), x, conf.plddt.data()); }   // per-atom pLDDT in the B-factor column
    catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
    // (with several samples the best one's files are these already, but for the structure's name: copied, not rendered again)
    const std::string bestStem = many && bestPath != "/dev/null" ? bestPath.substr(0, bestPath.size() - ext.size()) : std::string();
    if (out != "/dev/null" && (bestStem.empty() || !copyWhole(bestStem + "_summary_confidences.json", native(stem + "_summary_confidences.json")) ||
                               (detail && !copyWhole(bestStem + "_confidences.json", native(stem + "_confidences.json")))))
      writeConfidences(native(out), order, t.n, dense, conf.plddt, conf.pae, conf.tmTerm, bestContact, conf.ptm,
                       conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered, nullptr, {}, conf.ptmRna, detail, detailContacts);
    if (many) printf("  best: seed %llu sample %d\n", (unsigned long long)bestSeed, best);
    }
    if (STAGES) {
      double total = 0; for (auto& [k, v] : STAGE_MS) total += v;
      for (auto& [k, v] : STAGE_MS) printf("  %-16s %9.1f ms  %4.1f%%\n", k.c_str(), v, 100 * v / total);
    }
    if (!noConfidence) {
      char ip[64] = ""; if (conf.iptm == conf.iptm) snprintf(ip, sizeof ip, "  ipTM %.4f", conf.iptm);
      if (conf.ptmRna == conf.ptmRna) snprintf(ip + strlen(ip), sizeof ip - strlen(ip), "  pTM(RNA) %.4f", conf.ptmRna);
      printf("mean pLDDT %.2f  pTM %.4f%s%s%s\n", conf.meanPlddt, conf.ptm, ip, staged ? "" : "  -> ", staged ? "" : out.c_str());
    }
    if (structural) printf("structural: expand %.1f ms, refine %.1f ms\n", expandMs, refineMs);
    printf("fold 1: trunk %.1f ms (%d passes%s), diffusion %.1f ms (%d steps x %d%s), confidence %.1f ms, total %.1f ms%s\n",
           trunkMs, passesRun, G > 1 ? (" x " + std::to_string(G) + " trunks").c_str() : "", diffMs, steps, samples,
           seedList.size() > 1 ? (" x " + std::to_string(seedList.size()) + " seeds").c_str() : "", confMs, ms(foldStart, f3),
#if LF_PV_STAGE_RETRY
           !pvRedone && pvStageRedone ? " (pv-redo: repeated only the affected stages)" :
#endif
           pvRedone ? " (pv-redo: includes a run thrown away)" : "");
    fflush(stdout);  // Keep the next input's --mem diagnostics from splitting this line in a combined log.
    e8SatReport();      // (a --define=LF_E8_SAT=1 build alone)
    if (profiling) trace.stop(40);
    }
    diffdrv::destroyGraph(df, false);
    diffdrv::clearPre(df);
    DIFF_BIAS_E8_ROWS5 = false;
    pvRedo = pvOverflow;
    if (pvOverflow) --gi;      // (the same group again)
    releaseScratch();      // the next fold's trunk starts from the card it had
    // (and rf3's chirality index, whose arrays were scratch: kept, the next fold read freed memory in chiralGradK - an
    // illegal address on every fold after the first - a batch's next input, a served job - since before the tcgen05 work)
    CHIRALITY = Chirality{};
  }
  return 0;
  };
  // Boltz-2's affinity (--affinity), on inputs[0] and outs[0]: the fold, then genuine Boltz-2's second inference (main.py's
  // affinity block) - the best sample cropped around the ligand and featurised again (method "other", no templates), folded
  // at 5 recycles, 200 steps and 3 samples - then the head on that pass's best-ipTM sample, <out>_affinity.json. A cold
  // fold and a served job both come here, and every setting the pass changes is put back for the server's next job
  auto foldWithAffinity = [&]() -> int {
    const int seg = (int)M.segs.size();
    if (int code = runInput(0)) return code;
    if (affinityFirstX.empty()) { fprintf(stderr, "--affinity: the fold kept no structure\n"); return 1; }
    const std::string first = inputs[0], firstOut = outs.empty() ? out : outs[0], coords = first + "/affinity.coords";
    { FILE* f = fopen(coords.c_str(), "wb");
      const bool ok = f && fwrite(affinityFirstX.data(), 4, affinityFirstX.size(), f) == affinityFirstX.size();
      if (f) fclose(f);
      if (!ok) { fprintf(stderr, "cannot write %s\n", coords.c_str()); return 1; } }
    affinityFirstX.clear();
    std::string again;
    try { again = lf::standalone::affinityFeaturise(first, coords, affinityChain); }
    catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    CK(cudaDeviceSynchronize());
    freeTrunk(t);
    CHIRALITY = Chirality{};
    forgetEntries(M.unload(seg));
    const int recycles0 = recycles, steps0 = steps, samples0 = samples;
    const auto seeds0 = seedsArg;
    const std::string frames0 = framesDir;
    const bool embeddings0 = saveEmbeddings, distogram0 = saveDistogram;
    const bool interEmbeddings0 = saveInterchainEmbeddings, interDistogram0 = saveInterchainDistogram;
    const bool fast0 = fast, diff0 = DIFF_HALF, atom0 = ATOM_HALF, conf0 = CONF_HALF, tf320 = F32_TF32;
    inputs = {first, again}; outs = {firstOut, "/dev/null"};
    recycles = 5; steps = 200; samples = 3; seedsArg.clear(); affinityPass = true;
    framesDir.clear(); saveEmbeddings = saveDistogram = saveInterchainEmbeddings = saveInterchainDistogram = false;     // (the pass streams and saves nothing)
    // ...in float32 by default: the head reads the trunk's pair, and the fast trunk's (bf16 pair,
    // f16 products) moved it ~5% from genuine Boltz-2's where the float32 trunk's is ~1% - streptavidin-biotin over six
    // conformer draws, log10 IC50 -0.50..-0.63 float32 against -0.27..+0.70 fast; genuine -0.51..-0.59 over six draws,
    // and its own bf16 and float32 agree (the pass is 256 tokens at most: a few seconds)
    if (!fastAffinity) fast = DIFF_HALF = ATOM_HALF = CONF_HALF = F32_TF32 = false;
    printf("affinity: Boltz-2's second pass, %d recycles, %d steps, %d samples (%s)\n", recycles, steps, samples, fast ? "fast" : "float32");
    const int seg2 = (int)M.segs.size();
    bool done = false;
    auto restore = [&] {
      recycles = recycles0; steps = steps0; samples = samples0; seedsArg = seeds0; framesDir = frames0;
      saveEmbeddings = embeddings0; saveDistogram = distogram0;
      saveInterchainEmbeddings = interEmbeddings0; saveInterchainDistogram = interDistogram0;
      fast = fast0; DIFF_HALF = diff0; ATOM_HALF = atom0; CONF_HALF = conf0; F32_TF32 = tf320;
      inputs = {first}; outs = {firstOut}; out = firstOut;
      done = affinityDone;
      affinityPass = affinityDone = false; affinityX.clear(); affinityIptm = 0;
    };
    int code = 0;
    // (a pass that fails throws in a server: its next job took itself for the second pass of this one, in this one's precision - CODEX)
    try { code = runInput(1); } catch (...) { restore(); throw; }
    CK(cudaDeviceSynchronize());
    freeTrunk(t);
    CHIRALITY = Chirality{};
    forgetEntries(M.unload(seg2));
    restore();
    if (code) return code;
    if (!done) { fprintf(stderr, "--affinity: the pass gave no affinity\n"); return 1; }
    const std::string ext = cifPath(firstOut) ? ".cif" : ".pdb";
    const std::string path = nativePath(confidenceMode, first, (firstOut.size() > 4 && firstOut.substr(firstOut.size() - 4) == ext ? firstOut.substr(0, firstOut.size() - 4) : firstOut)
                             + "_affinity.json");
    const AffinityResult& r = affinityResult;
    const bool nowhere = firstOut == "/dev/null";
    const bool showPath = !nowhere && !stagedOutput(confidenceMode);
    printf("affinity: log10(IC50 / uM) %.4f  binder probability %.4f  (ensemble 1: %.4f %.4f, 2: %.4f %.4f)%s%s\n",
           r.value, r.prob, r.m1.value, r.m1.prob, r.m2.value, r.m2.prob, showPath ? " -> " : "", showPath ? path.c_str() : "");
    if (!nowhere) {
      FILE* f = openOut(path, "w");
      fprintf(f, "{\n  \"affinity_pred_value\": %.9g,\n  \"affinity_probability_binary\": %.9g,\n"
                 "  \"affinity_pred_value1\": %.9g,\n  \"affinity_probability_binary1\": %.9g,\n"
                 "  \"affinity_pred_value2\": %.9g,\n  \"affinity_probability_binary2\": %.9g\n}\n",
              r.value, r.prob, r.m1.value, r.m1.prob, r.m2.value, r.m2.prob);
      closeOut(f, path);
    }
    return 0;
  };
  // --detach-output: the last line is "af3: done" and stdout closes, so a caller reading it to its
  // end can return while the driver releases this process's device memory (0.25 s, the rest of the
  // exit); a batch reading it does
  if (!serveDir.empty()) {
    // A job's flags are a fold's own settings, as a cold fold takes them - --out, --samples, --steps, --recycles,
    // --seed, --seeds, --sigma-max, the sampler's (diffusionFlag), --frames, --af3-defaults, --recycle-tolerance,
    // --save-embeddings, --save-distogram, --chai-second-order - each job starting from the server's own; the precision
    // only where it is the server's. 🔴 ANY OTHER FLAG IS REFUSED BY NAME: this loop had no else, so --af3-defaults,
    // --recycle-tolerance, --save-* and --chai-second-order handed to a server (cf-af3 --server=<dir>) folded as
    // though they were not there
    const int steps0 = steps, recycles0 = recycles, samples0 = samples;
    const double sigmaMax0 = SAMPLER_SIGMA_MAX, tolerance0 = recycleTolerance; const DiffusionOptions diffusion0 = diffusion;
    const auto confidence0 = confidenceMode;
    const bool embeddings0 = saveEmbeddings, embeddingsOnly0 = embeddingsOnly, pairFp320 = pairFp32, distogram0 = saveDistogram, secondOrder0 = CHAI_SECOND_ORDER;
    const bool interEmbeddings0 = saveInterchainEmbeddings, interDistogram0 = saveInterchainDistogram;
    const std::string loadPair0 = loadPairPath, loadSingle0 = loadSinglePath;
    const std::string msaDraw0 = MSA_DRAW;
    // 🔴 THE SERVER'S OWN --seed IS AN EXPLICIT SEED, AND AN EXPLICIT SEED WINS OVER A JOB'S modelSeeds - as a cold
    // fold's does (seedGiven above). Each job set seedGiven from its OWN flags alone, so `cf-af3 --batch=<file>
    // --seed=1` (whose command's flags start the server) and `--serve --seed=1` folded a job with modelSeeds at the job's
    // seed, with only the conformers at 1 (reported by Anthropic, testing OpenBind-0)
    const bool seedGiven0 = seedGiven;
    serveJobs(serveDir, "af3", [&](const std::string& input, const std::vector<std::string>& flags) {
      steps = steps0; recycles = recycles0; samples = samples0; out = "fold.pdb"; SAMPLER_SIGMA_MAX = sigmaMax0;
      MSA_DRAW = msaDraw0;
      diffusion = diffusion0; recycleTolerance = tolerance0;
      confidenceSeen = false; confidenceMode = confidence0;
      saveEmbeddings = embeddings0; embeddingsOnly = embeddingsOnly0; pairFp32 = pairFp320; saveDistogram = distogram0; CHAI_SECOND_ORDER = secondOrder0;
      saveInterchainEmbeddings = interEmbeddings0; saveInterchainDistogram = interDistogram0;
      loadPairPath = loadPair0; loadSinglePath = loadSingle0;
      framesDir.clear(); affinityChain.clear(); fastAffinity = false;
      bool jobSeed = false, jobSeeds = false, jobDefaults = false, jobModelDefaults = false, jobNativeSampler = false, setR = false, setS = false, setSteps = false, setUpdate = false, setSchedule = false, setMsaDraw = false; seed = seedArg; seedsArg = seedsArg0;
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) {
          if (f.size() == 6) { fprintf(stderr, "--out requires a path\n"); return 1; }
          out = f.substr(6);
        }
        else if (!f.compare(0, 10, "--samples=")) { if (!samplesFlag(f.c_str() + 10, samples)) return 1; setS = true; }
        else if (!f.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", f.c_str() + 8, steps, 1, 100000)) return 1; setSteps = true; }
        else if (int r = diffusionFlag(f.c_str(), diffusion)) {
          if (r < 0) return 1;
          if (!f.compare(0, 9, "--update=")) setUpdate = true;
          if (!f.compare(0, 11, "--schedule=") || !f.compare(0, 17, "--schedule-split=")) setSchedule = true;
        }
        else if (!f.compare(0, 12, "--sigma-max=")) { if (!lf::doubleFlag("--sigma-max", f.c_str() + 12, SAMPLER_SIGMA_MAX, 0)) return 1; }
        else if (!f.compare(0, 9, "--frames=")) {
          if (f.size() == 9) { fprintf(stderr, "--frames requires a directory\n"); return 1; }
          framesDir = f.substr(9);
        }
        else if (!f.compare(0, 11, "--recycles=")) { if (!lf::intFlag("--recycles", f.c_str() + 11, recycles, 0, 1000)) return 1; setR = true; }
        else if (!f.compare(0, 7, "--seed=")) { if (!seedFlag(f.c_str() + 7, seed)) return 1; jobSeed = true; }
        else if (!f.compare(0, 8, "--seeds=")) { if (!uniqueSeedsFlag(f.c_str() + 8, seedsArg)) return 1; jobSeeds = true; }
        else if (f == "--af3-defaults") jobDefaults = true;
        else if (f == "--defaults") jobModelDefaults = true;
        else if (f == "--native-sampler") jobNativeSampler = true;
        else if (!f.compare(0, 11, "--msa-draw=")) { if (!msaDrawFlag(f.substr(11))) return 1; setMsaDraw = true; }
        else if (!f.compare(0, 20, "--recycle-tolerance=")) { if (!lf::doubleFlag("--recycle-tolerance", f.c_str() + 20, recycleTolerance, 0)) return 1; }
        else if (!f.compare(0, 13, "--confidence=")) {
          if (!lf::parseFoldConfidence(f.substr(13), confidenceMode, confidenceSeen)) return 1;
        }
        else if (f == "--save-embeddings") saveEmbeddings = true;
        else if (f == "--embeddings-only") embeddingsOnly = true;
        else if (f == "--pair-precision=fp32") pairFp32 = true;
        else if (!f.compare(0, 22, "--load-pair-embedding=")) {
          if (f.size() == 22) { fprintf(stderr, "--load-pair-embedding requires a path\n"); return 1; }
          loadPairPath = f.substr(22);
        }
        else if (!f.compare(0, 24, "--load-single-embedding=")) {
          if (f.size() == 24) { fprintf(stderr, "--load-single-embedding requires a path\n"); return 1; }
          loadSinglePath = f.substr(24);
        }
        else if (f == "--save-distogram") saveDistogram = true;
        else if (f == "--save-interchain-embeddings") saveInterchainEmbeddings = true;
        else if (f == "--save-interchain-distogram") saveInterchainDistogram = true;
        else if (f == "--chai-second-order") CHAI_SECOND_ORDER = true;
        else if (f == "--fast-affinity") fastAffinity = true;
        else if (!f.compare(0, 11, "--affinity=")) {
          if (f.size() == 11) { fprintf(stderr, "--affinity requires a chain\n"); return 1; }   // (blank is not the flag left out)
          affinityChain = f.substr(11);
        }
        else if (f == "--fold") {}
        else if (int p = jobPrecisionFlag(f, !fast)) { if (p < 0) return 1; }   // (--f32 as the server's; common.cuh)
        else {
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --samples, --steps, "
                          "--recycles, --seed(s), the sampler's, --frames, --defaults, --af3-defaults, --native-sampler, --msa-draw, --recycle-tolerance, --save-*, "
                          "--embeddings-only, --pair-precision=fp32, --load-pair-embedding, --load-single-embedding, --chai-second-order, --confidence, --affinity, "
                          "--fast-affinity); the rest are the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      if (embeddingsOnly && !saveInterchainEmbeddings) saveEmbeddings = true;     // (as the command's above)
      if (jobDefaults && jobModelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
      if (jobDefaults) { if (!(setR || cmdSetR)) recycles = 10; if (!(setS || cmdSetS)) samples = 5; }     // (as --af3-defaults does a cold fold)
      if (jobModelDefaults && !applyRunDefaults(family, setR || cmdSetR, setS || cmdSetS, setSteps || cmdSetSteps, recycles, samples, steps)) return 1;
      if (jobNativeSampler)
        applyNativeSampler(family, setUpdate || cmdSetUpdate, setSchedule || cmdSetSchedule, setMsaDraw || cmdSetMsaDraw, diffusion);
      if (!framesDir.empty() && !framesDirReady(framesDir)) return 1;
      if (lf::unscored(confidenceMode) && !affinityChain.empty()) { fprintf(stderr, "--affinity requires confidence ranking\n"); return 1; }
      if (confidenceMode != lf::ConfidenceMode::Full && embeddingsOnly) { fprintf(stderr, "--confidence requires diffusion sampling\n"); return 1; }
      if (jobSeed && !jobSeeds) seedsArg.clear();      // (a job's --seed over the server's --seeds; both on the job: --seeds, as a cold fold has it)
      seedGiven = jobSeed || seedGiven0; seedNow = jobSeed ? seed : seedArg;
      if (fastAffinity && affinityChain.empty()) { fprintf(stderr, "--fast-affinity: needs --affinity=<chain>\n"); return 1; }
      if (loadPairPath.empty() != loadSinglePath.empty()) { fprintf(stderr, "--load-pair-embedding and --load-single-embedding must be given together\n"); return 1; }
      if (!loadPairPath.empty() && (saveEmbeddings || embeddingsOnly || !affinityChain.empty())) { fprintf(stderr, "--load-pair-embedding cannot be combined with --save-embeddings, --embeddings-only, or --affinity\n"); return 1; }
      if (pairFp32 && !embeddingsOnly) { fprintf(stderr, "--pair-precision=fp32 requires --embeddings-only\n"); return 1; }
      if (embeddingsOnly && (!framesDir.empty() || !affinityChain.empty() || outStem(out) == "/dev/null" || samples != 1 || seedsArg.size() > 1)) {
        fprintf(stderr, "--embeddings-only requires one seed, one sample, an output path, and no frames/affinity\n"); return 1;
      }
      if (saveEmbeddings && outStem(out) == "/dev/null") {
        fprintf(stderr, "--save-embeddings requires an output path\n"); return 1;
      }
      if (!affinityChain.empty() && family != "boltz2") { fprintf(stderr, "--affinity: only boltz2 predicts affinity\n"); return 1; }
      if (!affinityChain.empty() && M.flag("affinity.absent")) {
        fprintf(stderr, "this boltz2 blob carries no affinity head: convert one with colabfold-jax's\n"
                        "  converters.convert --model boltz2 --affinity-checkpoint boltz2_aff.ckpt\n");
        return 1;
      }
      inputs = {input}; outs = {out};
      int seg = (int)M.segs.size();
      const bool savedTf32 = F32_TF32;
      int code = 1;
      try { code = affinityChain.empty() ? runInput(0) : foldWithAffinity(); }
      catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaDeviceSynchronize());
      if (code) {
        (void)fl90::pvOverflowed();     // (an overflow the failed job left raised would send the next one round again)
        fl90::resetJobPvHacc();
#if LF_FL_SP_128TILE != 0
        fl90::releaseSp128();
#endif
#if LF_FL_SP_CONF != 0
#if LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
        seer::FL16_CHAIN_FLOOR_MASK = 0ull;
#endif
        sp_conf::drainPending([](void* p) {
          CK(lfFree(p));
          ++MEM_GEN;
        });
#endif
        fl90::PV_HACC_HOLD = false;
        FRAME_HOOK = nullptr;
        // A throw inside a pair update skips the normal resets. A later template
        // stack reads its float pair before the trunk sets PAIR16 again.
        PAIR16 = TIGHT_STACK = RESIDUAL_UNTRANSPOSED = false;
        RESIDUAL_INTO = nullptr;
        F32_TF32 = savedTf32; LEVER_FLOOR = 0; DEEP_MSA_FLOOR = 0;
        ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
        ATOM_S0 = ATOM_S1 = 0;
#if LF_ATOM_ATT_E8 && defined(LF_AF3_MAIN_TU)
        ATOM_BYTE_OVF = nullptr; ATOM_BYTE_QUERIES = 0;
#endif
#if LF_ATOM12_FQ && defined(LF_AF3_MAIN_TU)
        ATOM12_FQ_ACTIVE = false;
#endif
        HF3_CONF_POSITIONS = nullptr; HF3_CONF_AUGMENT = nullptr;
        resetTokenCyclicPeriod();
        SWIGLU_E8 = 0.f;
        MSA_OT_PRE.clear(); MSA_OT_DONE = false;
        CONF_DEFER = nullptr; CONF_PLDDT_DEV = nullptr; CONF_REUSE = false; CONF_HELD = false;
        GRID_JOIN = {};
        GRID_Q8 = {};
        fl90::GATE_OUT = {};
        // Packed attention inputs normally live from their writer to the next reader.
        // A failed job can skip that reader, then unload its weights and buffers.
        fl90::V8T_BUF = nullptr; fl90::V8T_PACK = false; fl90::KV16_BUF = nullptr;
        fl90::V8T_L = fl90::V8T_T = fl90::KV16_L = fl90::KV16_T = 0;
        fl90::BIAS_T = false; fl90::V_SHIFT = 0.f; fl90::V_CORR = nullptr;
        fl90::Q_PACKED = false; fl90::Q_BYTES = false;
#if LF_Q16_BYTES
        tri90::Q8_WRITTEN = false;
#endif
        FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
#if LF_DIFF_ATTN80 && LF_DIFF_BSTORE80
        diffattn80::CUR_BIAS8 = nullptr;
        diffattn80::CUR_BIAS8_SC = nullptr;
        diffattn80::CUR_BIAS8_STRIDE = 0;
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
        FG2R48_BIAS_E8 = false;
        FG2R48_BIAS_E8_RAN = false;
#endif
        tk90::TOK90_BIASPRE = false; tk90::TOK90_E8 = 0.f; tk90::TOK90_RAN = false;
        tk90::TOK90_V512 = false; tk90::TOK90_VT8 = nullptr; tk90::TOK90_VT8_SCALE = 0.f;
        tk90::TOK90_VT8_RAN = false; tk90::TOK90_QK8 = nullptr; tk90::TOK90_BIAS_E8 = false;
        diffdrv::resetServedJob();
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
        flash_d16_sp::resetJobState();
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        pair_mla::endBlock();  // Templates and MSA can run before the next beginBlock.
#endif
#if LF_GATE_OUT_SM12
        go12::GATE_OUT12 = {};
#endif
#if LF_ADA384 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
        ada384::loopStart();
#endif
        TRANS_HEADS = {};
        TRI_PROD8.end();
        // The streams have finished. Drop callbacks before freeing their buffers.
        f8a::FUSE_TIN_G8 = {};
        f8a::FUSE_GIN_G8 = {};
        pairfuse80::FUSE_TIN = {};
        pairfuse80::FUSE_GIN = {};
        pairfuse80::FUSE_GOUT_GIN = {};
        pairfuse80::FUSE_TRANS = {};
#if (LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12) && defined(LF_AF3_MAIN_TU)
        gout_trans8h_ada::FUSE = {};
#endif
#if LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        mx8tr12::GOUT_FUSE = {};
#endif
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12 && defined(LF_AF3_MAIN_TU)
        mx8w12::FUSE_GOUT = {};
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        goutgin12::FUSE = {};
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
        gout90::FUSE_TIN8 = {};
#endif
#if LF_ROWCOL8
        gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
        gout90::ROWCOL16 = {};
#endif
        gout90::FUSE_GIN = {};
        gout90::FUSE_TRANS = {};
        tout90::FUSE_TIN8 = {};
        tout90::FUSE_TIN16 = {};
        tout90::FUSE_GIN = {};
#if LF_TOUTW90_TIN8
        toutw90::FUSE_TIN8 = {};
#endif
#if LF_TOUTW90_GIN8
        toutw90::DEFER_GIN8 = {};
#endif
#if LF_TOUTW16_TIN16
        tinw90::FUSE_TOUT16 = {};
#endif
#if LF_TOUTW16_GIN16
        ginw90::DEFER_GIN16 = {};
#endif
        toutw90::WIDE_T2_E8_PTR = nullptr;
        tin90::LNH = {};
        SLOT_CAPTURED.clear();
        ST_PENDING = ST_FORK = ST_EAGER_LOOP = false;
        pdlClearPack();
        SCRATCH_NS = nullptr;
        NS = 1; affinityFirstX.clear();
      }
      freeTrunk(t); CHIRALITY = Chirality{};
      if (code) releaseScratch();   // (a job that failed: a finished one's buffers are kept warm for the next)
      forgetEntries(M.unload(seg));
      return code;
    }, lf::standalone::OWN_QUEUE == serveDir);
    return 0;
  }
  // Let the standalone frontend clean up its staging directory on a failed write.
  if (stagedOutput(confidenceMode)) lfdone::failThrows = true;
  bool detach = false;
  for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--detach-output")) detach = true;
  if (!affinityChain.empty()) {
    if (inputs.size() != 1) { fprintf(stderr, "--affinity: one input\n"); return 1; }
    if (int code = foldWithAffinity()) return code;
  } else
  for (size_t which = 0; which < inputs.size(); ++which) {
    int seg = (int)M.segs.size();
    int code = runInput(which);
    if (code) return code;
    if (which + 1 < inputs.size()) {       // the next input reads its own fields afresh
      CK(cudaDeviceSynchronize());
      freeTrunk(t);
      CHIRALITY = Chirality{};
      forgetEntries(M.unload(seg));
    }
  }
  if (detach) { printf("af3: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return 0;
}

// `af3 --job=<job.json> --out=<pdb>` (any first argument that is a flag): the whole protocol in this one process -
// the weights fetched, the input featurised in-process while the device starts, the fold (cpp/featurise/standalone.h);
// `af3 <featurised dir> ...` and `af3 - --serve=<dir>` as before
#if LF_KSHARD == 0
int main(int argc, char** argv) {
  lfmath::MANAGED = true;
  processSettings(argc, argv, true, true);      // (the process's own flags, out of argv - before the ranks fork: common.cuh)
  // OFold has its own 16-bit and f32 paths (plus opt-in Ampere --fp8 when LF_OFOLD_RUNTIME_FP8=1).
  // Keep the shared precision checks (including jobPrecisionFlag on a resident server) consistent
  // before any device caches a choice.
  bool ofold = false;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--model=ofold") || !strcmp(argv[i], "--family=ofold")) ofold = true;
#ifdef LF_BUILD_MODELS
  if (ofold && std::string(":" LF_STR(LF_BUILD_MODELS) ":").find(":ofold:") == std::string::npos) {
    fprintf(stderr, "this cf-af3 was built with --models=" LF_STR(LF_BUILD_MODELS) " and cannot fold ofold\n"); return 1;
  }
#endif
  if (ofold) ofo::configurePrecision(processSettingsHeld());
  haccFlag() = lfmath::allowApprox();
  // --score-pdb=FILE scores a structure and folds nothing: straight to it, past the job front end (which would ask for a job)
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
  {
    const int world = mg::gpusArg(argc, argv);   // --gpus=N|all: one fold across several GPUs (before any CUDA call: multigpu.cuh)
    // No rank splitting or rank-zero output in ofo::foldOne. Do not start duplicate writers.
    if (world > 1 && ofold) { fprintf(stderr, "OFold supports one GPU per job. Use --gpus=1\n"); return 1; }
    if (world > 1)
      for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--embeddings-only") || !strncmp(argv[i], "--serve", 7) ||
            !strncmp(argv[i], "--save-", 7) || !strncmp(argv[i], "--load-", 7) ||
            !strncmp(argv[i], "--frames", 8) || !strncmp(argv[i], "--recycle-tolerance", 19)) {
          fprintf(stderr, "several GPUs fold one job at a time: no %s\n", argv[i]); return 1;
        }
    mg::launch(world);
  }
  lf::standalone::WIDE_TOKENS = true;
  lf::standalone::AF3_SAMPLE_CAP = true;
  lf::standalone::BOLTZ2_METHOD = true;
#ifdef LF_BUILD_MODELS
  lf::standalone::BUILT_MODELS = LF_STR(LF_BUILD_MODELS);
#endif
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) {
    lf::standalone::CONFIDENCE_OUTPUT = true;
    return lf::standalone::main("af3", argc, argv, foldMain);
  }
  return foldMain(argc, argv);
}
#endif
#endif  // driver and parts compiled without explicit lists
#endif  // (the device pass of the driver)
