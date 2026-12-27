#define LF_AF3_MAIN_TU 1       // (the Hopper kernels of the *_tu.cu units declared here, not compiled again)
#define LF_FLASH90_LINKED 1    // (flash90's units linked in: flash90.cuh launches theirs)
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
// lnRowsToShared's vector loads down to 2-wide rows (AF3's 128-channel pair: K = 4) only where an SM's shared memory seats
// the fused pair kernels four blocks deep (LF_SM_SMEM >= 164 KB: an A100, a Hopper part), which hides their latency -
// AF3's trunk at 988 tokens 4,752 -> 4,694 ms on an A100; on a 100 KB SM, where two blocks seat, they stalled on
// global loads (long-scoreboard 1.2 -> 3.4 a warp-issue) and cost the same trunk 5% (RTX PRO 6000: 2,750 -> 2,896 ms)
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "trunk.cuh"
#include "atom.cuh"
#include "diffusion.cuh"
#include "sampler.cuh"
#include "../../cpp/af3/src/scores.cuh"
#include "scoresfast.cuh"
#include "confidence.cuh"
#include "affinity.cuh"
#include "structural.cuh"
#include "../../cpp/featurise/af3_weights.h"   // the weight walk: the bundle read as published, no map
#include "profile.cuh"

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
  return fast && DIFF_HALF && CONF_HALF && pair16Eligible(probe) && !M.flag("trunk.dialect.structuralTokens") &&
         !M.flag("confidence.hf3") &&     // (helixfold3's confidence encoder reads the raw trunk pair, in f32)
         hasW("diffusion.encoder.embedTrunkPairCond") && (int)M.meta("confidence.pairChannels") == C &&
         // (Ampere and Ada ask the room first, though keep16 answers: a fold's room is measured at its first ask, and asked
         // after the inputs are up, Mol-1 at 1,000 tokens on 40 GB read 29.8 GB for 36.8 and took the short-of-room paths)
         ((ccMajor() == 8 && shortPair(pairs, C) && shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))) ||
          keep16 || (shortPair(pairs, C) &&
                     shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))));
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
  const std::string name = family.empty() ? "" : lf::weights::dialectNamed(family).t->name;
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
  const std::string name = family.empty() ? "" : lf::weights::dialectNamed(family).t->name;
  if (name == "chai1") CHAI_SECOND_ORDER = true;
}

static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: af3 <data-dir> --weights=<dir> --family=<model> [--out=fold.pdb]\n"); return 1; }
  // the big-input paths when 18x the f32 pair does not fit the room (common.cuh, shortPair)
  SHORT_PAIR_TIMES = 18;
  // a fixed amount kept spare beside a whole form, not a fraction of the card (common.cuh, MEM_RESERVE)
  MEM_RESERVE = (size_t)1 << 30;
  // the trunk's modules' large scratch shared between them (common.cuh, SHARED SCRATCH): every family below proved by a
  // scribbled fold bit-identical to the unshared one - one GPU and sharded, the big-input paths, boltz2, MSA, template
  SHARED_FAMILIES = { "tri.", "grid.", "tr.", "msaatt.", "opm.", "st.", "emb.", "p16.", "tmpl." };
  // (chai-1's MSA transition runs inside its weighted averaging, which holds msaatt.ln across it: trunk.cuh msaAttention;
  // and msaBlock takes msaatt.ln and opm.ln in ONE LayerNorm before the outer product mean, so msaatt.ln is held across
  // the whole OPM - sharing a slot with opm.*, as it did past 32 MB (AF3, 5CAJ with 1,024 rows), the OPM wrote over the
  // attention's input and the fold's pLDDT fell 95.25 -> 84.69 with its coordinates nearly unmoved)
  SHARED_NESTED = { { "tmpl.", "tri." }, { "tmpl.", "grid." }, { "tmpl.", "tr." }, { "tmpl.", "p16." }, { "emb.", "p16." },
                    { "msaatt.", "tr." }, { "msaatt.", "opm." }, { "st.", "tr." } };
  // the MSA rows a trunk pass reads at most: AlphaFold 3's num_msa, which every model of its lineage keeps (Boltz-2
  // subsamples to 1024 too); the featuriser's --max-msa sets fewer, and more is refused (runInput)
  int msaCap = 1024;            // (a family's own where its dialect says: msaDepth, set once the input is read)
  bool fast = false, profile = false; int steps = 200, recycles = 3, samples = 1; double recycleTolerance = 0;   // 3 recycles: the page's default
  DiffusionOptions diffusion;     // --schedule=geometric, --update=exponential, --no-churn (sampler.cuh)
  // --af3-defaults: AlphaFold 3's own run_alphafold.py settings - 10 recycles (11 trunk passes) and
  // 5 diffusion samples - where the command does not set them; the plain defaults are the page's
  bool embeddingsOnly = false, pairFp32 = false;
  bool confidenceSeen = false;
  lf::ConfidenceMode confidenceMode = lf::ConfidenceMode::Full;
  bool af3Defaults = false, modelDefaults = false, nativeSampler = false, saveEmbeddings = false, saveDistogram = false;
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
    else if (!strncmp(argv[i], "--frames=", 9)) framesDir = argv[i] + 9;   // each step's prediction, streamed (FrameStreamer)
    else if (!strncmp(argv[i], "--profile-trace=", 16)) { profile = true; prof::tracePath = argv[i] + 16; }   // one row a launch, with its stream
    else if (!strcmp(argv[i], "--pair-precision=fp32")) pairFp32 = true;
    else if (!strncmp(argv[i], "--confidence=", 13)) {
      if (!lf::parseFoldConfidence(argv[i] + 13, confidenceMode, confidenceSeen)) return 1;
    }
    else if (!strcmp(argv[i], "--embeddings-only")) embeddingsOnly = saveEmbeddings = true;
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
    else if (!strcmp(argv[i], "--save-plm-embeddings")) savePlm = true;
    else if (!strncmp(argv[i], "--seed=", 7)) { if (!seedFlag(argv[i] + 7, seed)) return 1; }
    else if (!strncmp(argv[i], "--seeds=", 8)) { if (!uniqueSeedsFlag(argv[i] + 8, seedsArg)) return 1; }
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--weights=", 10)) bundleDir = argv[i] + 10;    // af3-any-model's checkpoint, read as it is,
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;          // whose bundle it is: its weight walk and dialect
    else if (!strncmp(argv[i], "--esm-weights=", 14)) esmBundle = argv[i] + 14; // chai-1's ESM2 3B (af3-any-model's lm/esm2.bin.zst)
    else if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;
    else if (!strcmp(argv[i], "--wait-input=0")) { waitInput = true; waitForever = true; }   // (standalone: its own featuriser)
    else if (!strncmp(argv[i], "--serve=", 8)) serveDir = argv[i] + 8;
    else if (!strcmp(argv[i], "--fast-affinity")) fastAffinity = true;
    else if (!strncmp(argv[i], "--affinity=", 11)) affinityChain = argv[i] + 11;
    else if (!strcmp(argv[i], "--detach-output")) {}                              // (read below)
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }     // (as af2 and ef2 refuse one)
  }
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
  if (embeddingsOnly && (!framesDir.empty() || saveDistogram)) {
    fprintf(stderr, "--embeddings-only requires no frames and no distogram\n"); return 1;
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
      lf::weights::Shapes S; S.shape = shapes;
      return lf::weights::af3WeightLines(family, S);
    });
  // (its matrices stay resident as int8 codes and expand a layer at a time: plm/esm2.cuh)
  const int esmSeg = (int)M.segs.size();
  if (!esmBundle.empty()) M.loadBundle(esmBundle, "e", nullptr, "esm2/blocks/");   // (af3-any-model's lm/esm2.bin.zst)
  const bool haveWeights = !bundleDir.empty();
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
  if (af3Defaults && modelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
  if (af3Defaults || modelDefaults) {
    bool setR = false, setS = false, setSteps = false;
    for (int i = 2; i < argc; ++i) {
      setR |= !strncmp(argv[i], "--recycles=", 11);
      setS |= !strncmp(argv[i], "--samples=", 10);
      setSteps |= !strncmp(argv[i], "--steps=", 8);
    }
    if (modelDefaults) { if (!applyRunDefaults(family, setR, setS, setSteps, recycles, samples, steps)) return 1; }
    else { if (!setR) recycles = 10; if (!setS) samples = 5; }
  }
  if (nativeSampler) {
    bool setUpdate = false, setSchedule = false, setMsaDraw = false;
    for (int i = 2; i < argc; ++i) {
      setUpdate |= !strncmp(argv[i], "--update=", 9);
      setSchedule |= !strncmp(argv[i], "--schedule=", 11) || !strncmp(argv[i], "--schedule-split=", 17);
      setMsaDraw |= !strncmp(argv[i], "--msa-draw=", 11);
    }
    applyNativeSampler(family, setUpdate, setSchedule, setMsaDraw, diffusion);
  }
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
  struct Warm { std::thread t[3]; void join() { for (auto& x : t) if (x.joinable()) x.join(); } ~Warm() { join(); } } cublasWarm;
  for (int part = 0; part < (ccMajor() >= 8 ? 3 : 2); ++part) cublasWarm.t[part] = std::thread(warm, part);      // (the third is bf16's: Ampere on)
  Trunk t{};
  if (haveWeights) { M.upload(0); live::compactTransitions(0, !fast); live::orderPlanes(0, !fast); scanZeroWeights(0); if (fast) warmSegmentHalf(0); }      // now, beside the cuBLAS warm-up (both are needed before any fold)
  if (!esmBundle.empty()) M.upload(esmSeg);
  cublasWarm.join();
  // Boltz-2's affinity pass (--affinity): the first fold's best sample, the pass's best-ipTM sample, and the head's answer
  bool affinityPass = false, affinityDone = false; std::vector<float> affinityFirstX, affinityX; double affinityIptm = 0;
  AffinityResult affinityResult;
  auto heldBytes = [] {
    uint64_t used = 0;
    CK(cudaMemPoolGetAttribute(heldPool(), cudaMemPoolAttrUsedMemCurrent, &used));
    return used;
  };
  const uint64_t initialHeld = heldBytes();
  auto runInput = [&](size_t which) -> int {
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
  M.load(inputs[which]);
  if (!hadTemplate && access((inputs[which] + "/model.idx").c_str(), R_OK) != 0) {
    fprintf(stderr, "af3: the input %s was removed while it was being read\n", inputs[which].c_str()); return 1;
  }
  if (!hadTemplate)      // (an older exporter's input, or an incomplete copy of one)
    fprintf(stderr, "af3: warning: %s has no template.pdb, which names the atoms: every element is written C, and no bonds\n", inputs[which].c_str());
  DATA_DIR = inputs[which]; loadChainNames(DATA_DIR);   // (the job's chain ids, which the output files name chains by: structure.h)
  scanZeroWeights((int)M.segs.size() - 1);     // (an input directory carrying weights of its own: common.cuh, DEAD MODULES)
  // Between inputs the held pool contains the weight caches, before this input's recycled pair and MSA.
  const uint64_t held = heldBytes();
  RESIDENT_CACHE_BYTES = held > initialHeld ? held - initialHeld : 0;
  SHORT_PAIR_OWN = 0;     // (the room the ordinary paths are judged by: this input's own, measured at its first ask)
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
  seed = !seedGiven && M.has("job.seed") ? (uint64_t)M.meta("job.seed") : seedNow;   // the job's own modelSeeds[0]
  // --seeds=a,b,c, else the job's modelSeeds, else the one seed: AlphaFold 3 runs every seed, each
  // with its samples, and ranks them all (each seed its own trunk where its MSA rows are drawn - an alignment deeper
  // than a pass reads: seedGroups below - else one trunk serves every seed and a seed costs a diffusion and a confidence)
  seedList.clear();
  if (!seedsArg.empty()) {
    seedList = seedsArg;
  } else if (!seedGiven && M.has("job.seeds.count")) {
    for (int k = 0; k < (int)M.meta("job.seeds.count"); ++k) seedList.push_back((uint64_t)M.meta("job.seeds." + std::to_string(k)));
  } else {
    seedList.push_back(seed);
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
  auto native = [&](const std::string& path) { return nativePath(confidenceMode, inputs[which], path); };
  if (confidenceMode != lf::ConfidenceMode::Full && seedList.empty()) {
    fprintf(stderr, "--confidence requires at least one seed\n"); return 1;
  }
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
  {
    const std::string m = family.empty() ? "" : lf::weights::dialectNamed(family).t->name;
    MXFP8_MODEL = m == "openbind0" || m == "boltz2" || m == "rosettafold3";
    MXFP8_TRANS_MODEL = m == "openbind0" || m == "boltz2";
    MXFP8_WIDE_MODEL = m == "intellifold2" || m == "chai1" || m == "protenix2" || m == "mol1";
    // (IntelliFold-2: 30 folds of 30 of FoldBench's overflowed them on an H100, in 8 and in 16 bits, and ran again with f32 sums; none of 10 did
    // on an A100, a B200, an L40S or an RTX PRO 6000.
    // --define=LF_IF2_HACC=1: tried first, as in the other models)
#ifndef LF_IF2_HACC
#define LF_IF2_HACC 0
#endif
    fl90::PV_HACC_REFUSED = !LF_IF2_HACC && m == "intellifold2" && ccMajor() == 9;
    MXFP8_GOUT_MODEL = m == "chai1" || m == "protenix2" || m == "mol1";
    atom80::sm12Ready();      // (asked here, outside any capture: a first answer inside one would be "no", and a later job's "yes")
    // (OpenBind-0's whole --no-fp8 --approx mode misses its accuracy limit with them, by 0.2 of a DockQ point in 100, and holds it without)
    bytes16::MODEL = m == "boltz2" || m == "mol1" || m == "opendde" || m == "rosettafold3";
    DIFF_I8_MODEL = m == "protenix2" || m == "opendde" || (LF_DIFF_I8_BOLTZ2 && m == "boltz2");
#if LF_MXFP8_DIFF2_SM12
    const auto* dr = family.empty() ? nullptr : lf::weights::dialectNamed(family).t;
    const std::string mb = dr ? (dr->base.empty() ? dr->name : dr->base) : "";
    mx8df2::MODEL_ON = (m == "openbind0" || m == "rosettafold3" ||
                        mb == "opendde" || m == "mol1" || m == "protenix2" || m == "intellifold2") &&
                       m != "chai1" && m != "helixfold3" && m != "boltz2";
    mx8df2::FORKS = m == "rosettafold3";
#endif
  }
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));     // (chai-1's adaptive LayerNorm form, for every atom and token stack)
  // (the arithmetic it runs in and the --approx level: a kept log says which mode it timed, MAIZE)
  const bool eight = fp8Tensor() || fp8Asked90() || int8Asked();
  const std::string level = lfmath::allowApprox() ? " --approx=" + std::to_string(processSettingsHeld().approx) : "";
  printf("loaded %zu entries in %.1f s; %d tokens (%s%s)\n", M.index.size(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
         (int)M.meta("batch.tokens"), proc().f32 ? "32-bit" : eight ? "8-bit kernels" : "16-bit", level.c_str());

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
    float* out = denoise(single, pair, sIn, seqm, pos, noise);
    CK(cudaDeviceSynchronize());
    printf("denoise (sigma %.3f) %.1f ms\n", noise, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    check(which, out, M.len(O + "output"), O + "output");
    DCACHE.ready = false;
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
    DdeConfidence c = ddeConfidence(pair, single, tf, coords, seqm, pairm, nullptr, n, dense, n);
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
    ConfidenceOut c = confidenceHead(pair, single, tf, beta, seqm, pairm, n);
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
    Structural s = expandStructural(single, pair, tf, nRes, false);
    for (float* p : {s.single, s.pair, s.targetFeat, s.bias, s.seqMask, s.pairMask, single, pair, tf}) CK(cudaFree(p));
  }

  // target_feat from the batch: per-atom conditioning and the atom cross-attention encoder.
  int tokens = (int)M.meta("batch.tokens");
  FOLD_CACHE_BYTES = familyCacheBytes();      // (before anything asks the room: trunk.cuh)
  // (on one GPU the fit check comes first, before the atom encoder and a language model's tower: asked after them, an
  // input far past the card ran out in them instead of being refused - OpenDDE and chai-1 at 20,000 tokens on an A100)
  // (OpenDDE's own first: its structural tokens, ~2 a residue, are its peak, and asked second a probe past the card
  // was told the residues' limit, 3,562 on a 40 GB A100, where 3,392 is then refused by this one at ~1,829)
  const bool loadEmbeddings = !loadPairPath.empty();
  if (mg::WORLD == 1 && !openddeFits(tokens, fast)) return 1;
  const int pairCh = (int)M.meta("trunk.embedder.pairChannels");
  Trunk pairProbe{}; pairProbe.n = tokens; pairProbe.C = pairCh;
  const bool pairKeeps16 = !loadEmbeddings &&
                           ((embeddingsOnly && !pairFp32 && fast && pair16Eligible(pairProbe)) ||
                            (!saveEmbeddings && pairStays16(tokens, pairCh, fast, keep16)));
  if (mg::WORLD == 1 && !foldFits(tokens, pairCh, pairKeeps16)) return 1;
  if (mg::WORLD == 1 && !loadEmbeddings && !deepMsaFits(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast)) return 1;
  bool tf32 = F32_TF32; F32_TF32 = false;          // target_feat once, in full f32: it feeds everything
  if (savePlm && (mg::WORLD > 1 || !serveDir.empty() || out == "/dev/null" || inputs.size() != 1 ||
                  !M.flag("trunk.dialect.chaiTokenEmbedding") || M.has("batch.esmEmbeddings") || !M.len("esm.chainLengths"))) {
    fprintf(stderr, "--save-plm-embeddings requires one local Chai-1 protein job with its ESM2 tower\n");
    return 1;
  }
  float* tfDev = buildTargetFeat(savePlm ? out : "");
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
  bool repl = false;
  if (mg::WORLD > 1 && nRuns > 1 && nRuns <= std::max<size_t>(samples, 10)) {
    const int Cp = (int)M.meta("trunk.embedder.pairChannels");
    if (tokens < 1700 && mg::minOverRanks(foldFits(tokens, Cp, pairStays16(tokens, Cp, fast, keep16), true))) {
      const double rate = mg::pushRate();
      repl = rate < 30e9;
      if (mg::RANK == 0) printf("several GPUs: pushes at %.1f GB/s a GPU - %s\n", rate / 1e9,
                                repl ? "the trunk whole on each, the samples dealt" : "the pair sharded");
    }
  }
  if (repl) sh::ON = false;
  if (!(mg::WORLD > 1 && sh::ON) && !foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"), pairKeeps16)) return 1;
  // (an input featurised for another model has none of the structural tokens OpenDDE folds on past its trunk)
  if (M.flag("trunk.dialect.structuralTokens") && !embeddingsOnly && !M.has("sbatch.tokens")) {
    fprintf(stderr, "this input was prepared for another model: it has no structural tokens (sbatch.*), which OpenDDE "
                    "folds on. Prepare it again for this model\n");
    return 1;
  }
  if (!openddeFits(tokens, fast)) return 1;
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
  // (a confidence head with no sharded form - boltz2's, rf3's - runs on rank 0 with the pair gathered: refused up front
  // where that pair would not fit one GPU)
  const bool confOnRank0 = mg::WORLD > 1 && sh::ON && !confidenceShardable();
  if (confOnRank0 && !foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"),
                               pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16), true)) {
    fprintf(stderr, "this model's confidence head has no sharded form yet, and a %d-token pair does not fit one GPU\n", tokens);
    return 1;
  }
  if (mg::WORLD > 1 && sh::ON) SHORT_PAIR_SHARE = mg::WORLD;      // (a rank holds its rows of the pair from here)
  const bool allowPair16 = fast && !pairFp32 && !loadEmbeddings;
  t = makeTrunk(nullptr, msaCap, allowPair16, tfDev, loadEmbeddings);
  // (each pass's MSA rows are drawn from a seed's stream: the fold below runs a trunk a seed where they are - seedGroups)
  t.drawSeed = seedList[0];
  // (its atom encoder's scratch given back at once where the pair is large - nothing reads it once target_feat is
  // built, and held into the template stack it was 3.4 GB of a simulated rank of 4's out-of-memory at 10,868 tokens)
  releaseScratch({ "targetFeat.encoder.", "enc.", "apl." });
  if (mg::WORLD > 1) {
    // several GPUs (--gpus=N, multigpu.cuh): the trunk pair in a buffer every rank can read, the pair updates'
    // work split between them; the rest of the fold on rank 0
    if (M.flag("trunk.dialect.parallelPairformer") || M.flag("trunk.dialect.structuralTokens") || !serveDir.empty()) {
      fprintf(stderr, "several GPUs fold one job at a time, and not chai-1 or OpenDDE yet\n"); return 1;
    }
    // (no split form of a triangle with biases, helixfold3's, nor of a template stack whose triangles are wider inside than
    // their pair, helixfold3's and protenix1's 128 hidden on 64 channels: the output projection there is not square)
    const std::string tmplOut = "trunk.template.blocks.0.triangleMultiplicationOutgoing.outputProjection";
    const size_t tmplLen = hasW(tmplOut) ? lenW(tmplOut) : 0, tmplSide = (size_t)std::llround(std::sqrt((double)tmplLen));
    if (!repl && (M.flag("confidence.hf3") || tmplSide * tmplSide != tmplLen)) {
      if (mg::RANK == 0) fprintf(stderr, "this model has no split trunk yet: fold it on one GPU (no --gpus)\n");
      return 1;
    }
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
  double diffMs = 0, confMs = 0, bestScore = -1e30, trunkMs = 0; int best = 0; uint64_t bestSeed = seedList[0];
  StructureScores bestSS{ false, 0.0 };
  ConfidenceOut conf;
  std::vector<float> x, bestContact; std::string bestPath;      // (bestPath: the best sample's own file, with several)
  std::vector<std::string> ranking;
  FrameStreamer frames;
  // 🔴 A SEED GROUP WHOSE ATTENTION OVERFLOWED IS RUN AGAIN (Hopper). flash90's P V in half accumulators (fl90::PV_HACC) can
  // overflow on a row no bound of ours excludes, and what it then writes may be finite and wrong, so nothing downstream can
  // tell: the kernels raise a device flag instead, read here after a batch's host work (fl90::pvOverflowed). Raised, nothing of
  // the group is kept, f32 accumulators are set for the rest of this fold, and the group runs again from its inputs as a later
  // seed's starts - zero recycled state, its own captures. The times printed include the run thrown away, and say so. Several
  // GPUs (the ranks leave after the trunk), --frames (streamed as the steps run) and --embeddings-only (no samples) keep f32 accumulators from the start.
  fl90::resetJobPvHacc();
  fl90::PV_HACC_HOLD = mg::WORLD > 1 || !framesDir.empty() || embeddingsOnly;
  prof::Window trace;
  bool pvRedo = false; int pvRedone = 0;
  for (int gi = 0; gi < G; ++gi) {
    const bool lastGroup = gi + 1 == G;
    bool pvOverflow = false;
    t.drawSeed = (uint32_t)seedGroups[gi][0];     // (the high word is the sample's index, sampleSeed: not the trunk's)
    t.mcOn = mcPossible && lf::mcDropoutApplies(t.drawSeed, mcOdds);
    if (t.mcOn) printf("trunk: protenix's MC dropout on the recycled pair (seed %llu)\n", (unsigned long long)t.drawSeed);
    if (gi == 0 && !pvRedo) {
      foldStart = std::chrono::steady_clock::now();
      diffMs = confMs = trunkMs = 0; bestScore = -1e30; best = 0; bestSeed = seedList[0]; bestSS = StructureScores{ false, 0.0 };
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
    // (what the groups before this one left, which a group thrown away goes back to: empty for a fold's first)
    const auto keptScore = std::make_tuple(bestScore, best, bestSeed, bestSS); const size_t keptRanked = ranking.size();
    const ConfidenceOut keptConf = conf; const std::vector<float> keptX = x, keptContact = bestContact, keptAffX = affinityX;
    const auto keptAffIptm = affinityIptm; const std::string keptPath = bestPath;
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
    auto recyclePass = [&]() {
      if (!t.inPlaceRecycle && !recycleFromPair(t)) {   // (in place, the pair already is the recycled pair: see embed;
        prevRowWhole(t, "the recycle copy");                // recycleFromPair, embed's LN reads the pair before the sum)
        CK(cudaMemcpyAsync(t.prevPair, t.pair, pairs * t.C * (t.p16 ? 2 : 4), cudaMemcpyDeviceToDevice, STREAM));
      }
      CK(cudaMemcpyAsync(t.prevSingle, t.single, (size_t)t.n * t.Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
      if (fast) runTrunk<half>(t, none); else runTrunk<float>(t, none);
    };
    // (the sampler's while loop, sampler.cuh: its eager step alone on the second stream costs nothing after it)
    ST_EAGER_LOOP = CUDART_VERSION >= 12040 && hopperKernels() && GRAPHS && !STAGES && framesDir.empty() && diffusion.motifFile.empty() &&
                    !diffusion.multistep && !M.flag("trunk.dialect.realignSampler") && steps >= 2 && mg::WORLD == 1;
    cudaGraphExec_t trunkGraph = nullptr;
    // --frames: each pass's contact map too (the page shows the trunk's after every recycle, before the
    // sampler has a structure), computed on the device, quantised to a byte a pair and tapped (AsyncTap):
    // contacts-PP-of-NN.u8, n*n bytes, probability * 255
    const bool tapContacts = !framesDir.empty() && M.has("batch.contactClasses");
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
      if (k < 3 || changes[k - 1] >= recycleTolerance || changes[k - 2] >= recycleTolerance) return false;
      printf("trunk: converged at %.2f A after %d passes\n", changes[k - 1], pass + 1);
      passesRun = pass + 1;
      return true;
    };
    auto trunkRoom = [&] {     // (after trunkMsa where there is a trunk: the room is what its MSA leaves)
      LEVERS.clear(); MEM_PHASE = "trunk";
      SCRATCH_DIRECT = shortPair((size_t)t.n * t.n, t.C);
      LEVER_FLOOR = (!loadEmbeddings && SCRATCH_DIRECT) ? blockedTriBFloor(t.n, t.C, fast) : 0;
      ROOM_ANSWERED.clear();     // (a fold's own eager answers only: a resident server's last job asked on another card state)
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
    bool recycledEagerly = false, graphRefused = false;     // (a capture is sized by an eager recycle pass before it)
    for (int pass = 0; pass <= lastPass; ++pass) {
      // 🔴 THE PASS COUNTER FROM THE LOOP, NOT FROM embed(): embed() advances t.pass on the host, and a replayed graph runs
      // no host code - so from the second replay on every pass drew the CAPTURED pass's rows again (passes 4-9 of a
      // 10-pass fold all read pass 3's 1,280 rows). Every fold that recycles through the graph (>= 7 recycles or >= 200
      // tokens) lost its later passes' fresh MSA draws; against genuine OpenDDE on CASP17 30zr seed 106 (same draws,
      // fp32) the trunk was 1e-6 through pass 4 and 7.5e-2 at pass 5 (2026-12-05)
#if LF_OB_REUSE
      if (pass == 0) t.rr = {};
      if (pass == 1 && recycleTolerance == 0 && framesDir.empty() && fast && approxAllowed(2) && t.p16 && t.C == 128 && mg::WORLD == 1 &&
          t.n >= 64 && t.n <= 2048 && !t.native && !t.mcOn && MASK_ALL_ONES && !STAGES && !trunkOracle &&
          !sharded(t) && !shortPair(pairs, t.C) && ccOf() == 80 && !fp8Tensor() && !int8Asked() && !family.empty() &&
          lf::weights::dialectNamed(family).t->name == "openbind0")
        t.rr.init(t.n, lastPass);
      t.rr.set(pass);
#endif
      t.pass = pass;
      opm0::pass(t, pass, lastPass);
      drawMsa(t);                   // (this pass's MSA rows, before - never inside - the captured graph)
      if (pass == 0) {
        // (the first pass sizes the capture too - merge review R04: the graph from the second pass, not the third, on every
        // AF3-family model byte-identical, gate 49 ok; worth <1% of a fold on an A100)
        SCRATCH_ASKED.clear();
        TRI_PROD8.beginPass(0, fast && t.C == 128 && (t.n > 528 || (t.n > 384 && t.n <= 400)) && lastPass > 0);
        if (fast) runTrunk<half>(t, trunkOracle ? seam : none); else runTrunk<float>(t, trunkOracle ? seam : none);
        recycledEagerly = true;
        afterPass(pass); if (converged(pass)) break; continue;
      }
      TRI_PROD8.beginPass(pass, fast && t.C == 128 && (t.n > 528 || (t.n > 384 && t.n <= 400)) && lastPass > 0);
      // (capturing and instantiating costs ~15 ms and a replayed pass saves ~2 ms at 68 tokens, more
      // as the launches grow: a first fold breaks even at 7 recycles there - AF3's 10 gain 6 ms - and
      // at 3 from ~200 tokens, so the graph is taken where it measured a gain)
      // ...and not where a pass gives its stages' scratch back (runTrunk, shortPair), which a capture
      // cannot do
      // (several GPUs on a sharded pair: the pass captured too - its fences count their generations on the device - where
      // the ranks have a GPU each; a rank's kernels are an eighth as long, so the launches are a larger share)
#if LF_OB_REUSE
      // Only the reuse passes share a graph. Calibration and the dense
      // final passes execute eagerly so none consumes stale captured state.
      if ((t.rr.samples || t.rr.data) && t.rr.mode != obreuse::State::Reuse) {
        SCRATCH_ASKED.clear();
        recyclePass();
        afterPass(pass); if (converged(pass)) break;
        continue;
      }
#endif
      const bool shardGraph = sharded(t);
      // (nor protenix's: its MSA's row count and its dropout's key change pass to pass, which a replayed graph would fix)
      if (!(GRAPHS || shardGraph) || STAGES || !(lastPass >= 7 || t.n >= 200) || shortPair((size_t)t.n * t.n, t.C) || t.native || t.mcOn ||
          (!trunkGraph && (!recycledEagerly || graphRefused || (graphRefused = !sizeScratchForCapture())))) {
        SCRATCH_ASKED.clear();
        recyclePass(); recycledEagerly = true; afterPass(pass); if (converged(pass)) break; continue;
      }
      if (!trunkGraph) {
        cudaGraph_t g;
        pdlClearPack();
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        recyclePass();
        CK(cudaStreamEndCapture(STREAM, &g));
        const cudaError_t made = cudaGraphInstantiate(&trunkGraph, g, 0);
        CK(cudaGraphDestroy(g));
        if (made == cudaErrorMemoryAllocation && !shardGraph) {     // (room for the pass's buffers, but not for its graph too)
          cudaGetLastError(); trunkGraph = nullptr; graphRefused = true;
          t.pass = pass;     // (the capture advanced it, and ran nothing)
          recyclePass(); afterPass(pass); if (converged(pass)) break; continue;
        }
        CK(made);
      }
      CK(cudaGraphLaunch(trunkGraph, STREAM));
      afterPass(pass); if (converged(pass)) break;
    }
    TRI_PROD8.end();
    if (trunkGraph) CK(cudaGraphExecDestroy(trunkGraph));
#if LF_OB_REUSE
    t.rr.finish();
#endif
    CK(cudaDeviceSynchronize());
    if (t.opm0Have || t.opm0U) { releaseScratch({ "keep894." }); SCRATCH_ASKED.erase("keep894.u"); SCRATCH_ASKED.erase("keep894.ln"); t.opm0U = nullptr; t.opm0Ln = nullptr; opm0::reset(t); }
    // the trunk's scratch, given back where its MSA outweighs the pair: chai-1 reads its whole alignment (up to 16,384
    // rows), and on CASP17 12er (947 tokens, 10,000 rows) the trunk's 32.75 GB of MSA-sized scratch, taken while the
    // card had the room, left the distogram's contacts 0.27 GB short on a 40 GB A100 (pairToF32 releases it only for
    // a pair near the card's limit); the next trunk sizes its own again
    if ((size_t)t.S * t.n > pairs) releaseScratch();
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
    TRUNK_PAIR16 = t.p16 && ((!saveEmbeddings && (pairStays16(t.n, t.C, fast, keep16) || sharded(t))) || embeddingsOnly);
    if (sharded(t) && (saveEmbeddings || saveDistogram)) { fprintf(stderr, "a sharded pair: no --save-embeddings or --save-distogram yet\n"); return 1; }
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
    std::future<ContactReady> contactFuture;
    struct WaitContact {
      std::future<ContactReady>& f;
      ~WaitContact() { if (f.valid()) f.wait(); }
    } waitContact{contactFuture};
    if (!sharded(t) && needContact) {
      size_t cPairs = 0;
      if (!M.flag("trunk.dialect.structuralTokens") && contactProbabilitiesAsync(t, contactAsyncBuf, cPairs)) {
        cudaEvent_t ev = contactAsyncBuf.ev;
        const float* pin = contactAsyncBuf.pin;
        contactFuture = std::async(std::launch::async, [ev, pin, cPairs, detail, n = t.n]() -> ContactReady {
          CK(cudaEventSynchronize(ev));
          ContactReady cr;
          cr.contact.assign(pin, pin + cPairs);
          if (detail && !cr.contact.empty()) cr.text = matrixText2(cr.contact.data(), n);
          return cr;
        });
      } else {
        contact = contactProbabilities(t);
      }
    }
    // ...and their text, the same in every sample's file: rendered once, on a thread beside the diffusion (each sample's
    // writer rendered its own, half of what the fold waited for after its last confidence head)
    std::shared_future<std::vector<std::string>> contactText;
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
      if (detail && !contact.empty() && !contactText.valid())
        contactText = std::async(std::launch::async, [&contact, n = t.n] { return matrixText2(contact.data(), n); }).share();
    };
    if (!contactFuture.valid()) renderContacts();
    // --save-embeddings / --save-distogram: what AF3's --save_embeddings and --save_distogram write -
    // the trunk's final single (tokens x 384) and pair (tokens x tokens x 128) representations, and
    // the distogram head's probabilities (tokens x tokens x bins) - as .npy files beside the structure
    std::vector<std::string> pending;      // (a later seed's go to <name>.part, and replace the files only if it ranks best)
    auto npyPath = [&](const std::string& name) { if (gi == 0) return name; pending.push_back(name); return name + ".part"; };
    if ((!noConfidence || !gi) && (saveEmbeddings || saveDistogram) && outStem(out) != "/dev/null") {
      const std::string base = outStem(out);
      size_t n = t.n;
      if (saveEmbeddings) {
        writeNpyFromDevice<float>(npyPath(base + "_single_embeddings.npy"), t.single, { n, (size_t)t.Cs });
        if (t.p16) writeNpyFromDevice<P16>(npyPath(base + "_pair_embeddings.npy"), t.pair, { n, n, (size_t)t.C });
        else writeNpyFromDevice<float>(npyPath(base + "_pair_embeddings.npy"), t.pair, { n, n, (size_t)t.C });
      }
      if (saveDistogram) {
        int bins = (int)M.meta("trunk.distogram.bins");
        float* logits = scratch<float>("disto.logits", n * n * bins);
        distogram(t, logits);
        std::vector<float> p = download(logits, n * n * bins);
        for (size_t q = 0; q < n * n; ++q) {          // softmax over the bins
          float* r = p.data() + q * bins; float mx = r[0];
          for (int b = 1; b < bins; ++b) mx = std::max(mx, r[b]);
          double sum = 0; for (int b = 0; b < bins; ++b) { r[b] = std::exp(r[b] - mx); sum += r[b]; }
          for (int b = 0; b < bins; ++b) r[b] = (float)(r[b] / sum);
        }
        writeNpy(npyPath(base + "_distogram.npy"), p, { n, n, (size_t)bins });
      }
    }
    // Downloads above have synchronized the trunk. The batch loop owns the trunk and input segments.
    if (embeddingsOnly) {
      if (profiling) trace.stop(40);
      releaseScratch();
      return 0;
    }
    // OpenDDE: the expander and refiner, then everything after runs on the structural tokens
    bool structural = M.flag("trunk.dialect.structuralTokens");
    Structural st;
    // (chai-1's diffusion reads its own projection of the token features, not the trunk's: SEPARATE_STRUCTURE_TARGET_FEAT)
    const float *dS = t.single, *dP = t.pair, *dSeq = t.seqMask;
    const float* dTf = M.flag("trunk.dialect.chaiTokenEmbedding") ? TARGET_FEAT_STRUCTURE : t.targetFeat;
    int nD = t.n;
    std::vector<int> resAsym(M.i("batch.asymId"), M.i("batch.asymId") + t.n);
    if (structural) {
      // (a large input's trunk scratch given back BEFORE the expansion, not after: its structural pair - ~2 tokens a
      // residue - takes two f32 [pairs, C] buffers of its own, 6.8 GB each at 1080 residues, which beside the trunk's
      // ordinary-path scratch ran out of a 40 GB card)
      releaseScratch();
      st = expandStructural(t.single, t.pair, t.targetFeat, t.n, fast, &t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4));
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
    DIFF_BIAS_E8_ROWS5 = (seedGroups[gi].size() * (size_t)samples == 5);
    // on a card short of room the trunk's pair waits in host memory from here to the confidence head: the
    // streamed preparation reads it a chunk of rows at a time and the sampler not at all
    // (only where the preparation streams: the f16 path, and an encoder that takes the pair's projection)
    // ...and where parking it would make room for every block's biases held whole and keeping it would not, it is
    // parked for them: the biases are worth more (8,192 tokens on the GH200: diffusion 82.4 -> 42.9 s with the pair
    // parked and the biases held, where the pair kept had left the biases a super block at a time)
    const size_t pairB = pairs * t.C * (TRUNK_PAIR16 ? 2 : 4), prepB = diffusionPrepBytes(pairs, t.n), biasB = diffusionBiasBytes(nD);
    // ...the same preparation with every super block held instead of one made a step at a time: the held set is
    // biasB below, so the lazy one is not there to be asked for as well
    const size_t prepHeldB = diffusionPrepBytes(pairs, t.n, false);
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
      if (DIFF_HALF && oneSample && !M.flag("diffusion.transformer.noResidual")) diffusionSharedBuffers(nD);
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
    DiffusionFold df;
    const bool pairParked = !structural && dP == nullptr;
    auto prepare = [&] {
    df = prepareDiffusion(dS, dP, dTf, dSeq, nD, structural ? st.pair16 : TRUNK_PAIR16);
    // (several GPUs, the diffusion run whole on each: the gathered pair is read by nothing past its preparation - the
    // confidence head reads this rank's slab - so it goes now, not parked to the host where the card is short: on 8
    // ranks that was 8 x 9 GB pinned at once at 5928 tokens)
    if (keptLo >= 0) { CK(cudaStreamSynchronize(STREAM)); freeEither(t.pair); t.pair = nullptr; df.trunkPair = nullptr; }
    // ...and the pair-sized tensors only the preparation reads, given back before the steps: the
    // transformer's and the encoder's pair LayerNorms and the per-super-block logits (1.4 GB at 1048
    // tokens, held through every step). Not the conditioning's chunk buffers (dc.f2*, pt.*): they are
    // CHUNK-sized whatever the length, and giving them back cost 16 ms of a 100 ms diffusion at 525
    // ...and the encoder's per-token-pair projection and its pair MLP's temporaries, which only its preparation
    // reads (folded into the atom pairs' conditioning): held through every step they were 8.8 GB of the
    // sampler's peak at 10761 tokens (branch tier2-host-pair)
    releaseScratch({ "dt.pn", "dt.flat", "enc.tpln", "enc.tp", "enc.h1", "enc.h2" });
    // ...and on a card short of room the conditioning pair itself: the steps read the precomputed
    // single conditioning, the prepared encoder and the cached logits, never the pair (DCACHE stays
    // ready - its single base is what a later batch's precompute reads)
    if (shortPair((size_t)nD * nD, (int)M.meta("diffusion.conditioning.pairChannels"))) {
      releaseScratch({ "dc.pair" }); DCACHE.pair = nullptr;
      // ...the preparation's chunk buffers (a fixed cost that matters only here), and the trunk's pair: the
      // sampler never reads it, so on a card short of room it waits in host memory for the confidence head
      releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj", "pt." });
      // (OpenDDE's too: its diffusion reads the structural pair, and its confidence head unparks the residue one)
      if (!sharded(t) && keptLo < 0 && t.pair && parkWorthIt("diff.pairOnCardAfter", pairs * t.C * (TRUNK_PAIR16 ? 2 : 4))) {
        parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4)); df.trunkPair = nullptr;
      }
    }
    };
    prepare();
    releaseConcatCopies(); memReport("diffusion prepared");
    // (the input's atoms and chains, which the scores and the files read: template.pdb parsed while the GPU samples)
    std::future<void> atomsRead;
    if (!structural && !noConfidence) atomsRead = std::async(std::launch::async, [ids = chainNames()] { chainNames() = ids; foldAtoms(); });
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
    size_t perBatch = std::max<size_t>(samples, 10);
    if (runs.size() > perBatch && !sharded(t) && mg::WORLD == 1 &&
        lever("diff.batchAll", (runs.size() - perBatch) * (size_t)8192 * nD * dense))
      perBatch = runs.size();
    if (sharded(t) && runs.size() > 10) { fprintf(stderr, "a sharded pair: ten seed x sample runs at most yet\n"); return 1; }
    for (size_t c0 = 0; c0 < runs.size(); c0 += perBatch) {
    const size_t cn = std::min(perBatch, runs.size() - c0);
    if (structural && c0 > 0) swapBatch();     // the structural tokens again, for this batch's diffusion
    if (c0 > 0) {
      MEM_PHASE = "diffusion";
      LEVER_FLOOR = 0;
      if (keptLo >= 0) { fprintf(stderr, "several GPUs: ten seed x sample runs at most yet\n"); return 1; }
      if (df.graph) CK(cudaGraphExecDestroy(df.graph));
      if (!structural) {             // (the trunk's pair as the first batch's preparation read it: parked again where it was)
        if (pairParked && t.pair) parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4));
        dP = t.pair;
      }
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
    if (!framesDir.empty() && c0 == 0 && gi == 0) {          // (the first seed's first batch's first sample)
      TAP().reserve(FrameStreamer::planned(steps), mask.size() * 3 * 4);
      frames.start(framesDir, mask.size() * 3, steps, structural ? M.i("structural.residueAtomGather") : nullptr);
    }
    std::vector<float> xs = NS ? sample(steps, mySeeds, mask, [&](const float* noisy, float tHat, const float* dLevel) {
      return (const float*)denoiseStep(df, noisy, tHat, dLevel);
    }, 0.8, 1.0, 1.003, 1.5, [&](const std::vector<float>& levels) { precomputeConditioning(df, levels); }, dopt, &df) : std::vector<float>();
    if (NS && xs.empty()) return 1;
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
    // the steps' precomputed conditioning (steps x tokens rows, 5 GB at 100 steps and 10761 tokens) is read by
    // nothing after the sampler - the next batch makes its own - and held to the end it left the confidence
    // head short of room (freed here, before the sharded head too, not after it)
    if (df.preSingle) {
      releaseScratch({ "pre." });
      df.preSingle = df.preSnProj = nullptr;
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
      const size_t slot = 64 + 4 * (nd + 3 * nn);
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
        ConfidenceOut ck = confidenceHead(const_cast<float*>(head), t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, false);
        HF3_CONF_POSITIONS = nullptr;
        if (ck.plddt.size() != nd || ck.pae.size() != nn || ck.pde.size() != nn || ck.tmTerm.size() != nn) {
          fprintf(stderr, "dealt confidence: sample %zu's outputs are not %zu / %zu long\n", k, nd, nn); lfExit(1);
        }
        char* b = hs.base + k * slot;
        double hdr[4] = { ck.meanPlddt, ck.ptm, ck.iptm, ck.ptmRna }; memcpy(b, hdr, sizeof hdr);
        float* f = (float*)(b + 64);
        memcpy(f, ck.plddt.data(), nd * 4); memcpy(f + nd, ck.pae.data(), nn * 4);
        memcpy(f + nd + nn, ck.pde.data(), nn * 4); memcpy(f + nd + 2 * nn, ck.tmTerm.data(), nn * 4);
      }
      mg::barrier();                        // (every rank's samples in the slots)
      if (mg::RANK == 0)
        for (size_t k = 0; k < cn; ++k) {
          const char* b = hs.base + k * slot; const float* f = (const float*)(b + 64);
          ConfidenceOut ck; double hdr[4]; memcpy(hdr, b, sizeof hdr);
          ck.meanPlddt = hdr[0]; ck.ptm = hdr[1]; ck.iptm = hdr[2]; ck.ptmRna = hdr[3];
          ck.plddt.assign(f, f + nd); ck.pae.assign(f + nd, f + nd + nn);
          ck.pde.assign(f + nd + nn, f + nd + 2 * nn); ck.tmTerm.assign(f + nd + 2 * nn, f + nd + 3 * nn);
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
      df.trunkPair = nullptr;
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
      df.trunkPair = nullptr;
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
        shardedConf.push_back(confidenceSharded(*t.zS, t.shardLo, t.shardRows, t.single, t.targetFeat, dBeta, t.seqMask,
                                                t.pairMask, t.n, k + 1 == cn));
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
    auto retryGroup = [&]() {
      if (!fl90::pvOverflowed()) return false;
      if (pvRedo) { fprintf(stderr, "attention accumulators overflowed in a group's second run\n"); lfExit(1); }
      fprintf(stderr, "warning: seed %llu: the attention's half-precision accumulators overflowed; running this seed%s again with "
              "f32 accumulators\n", (unsigned long long)seedGroups[gi][0], seedGroups[gi].size() > 1 ? "'s group" : "");
      fl90::PV_HACC_OFF = true; ++pvRedone; pvOverflow = true;
      return true;
    };
    if (noConfidence) {
      if (retryGroup()) break;
      // Without a ranking the first requested sample owns --out and the trunk exports.
      if (c0 + cn < runs.size() && !t.pair && !structural)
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
    std::vector<std::future<void>> hostWork;
    struct JoinHost {
      std::vector<std::future<void>>& v;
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
      if (pinBeta) CK(cudaFreeHost(pinBeta));
      CK(cudaMallocHost(&pinBeta, betaNeed * sizeof(float)));
      pinBetaCap = betaNeed;
    }
    if (atomsRead.valid()) atomsRead.get();
    const FoldAtoms& inputAtoms = foldAtoms();                     // (built here, before any thread reads it)
    renderContacts();                // (a sharded pair's, read above; or the async contact result)
    // the clash and disorder terms need the coordinates alone: every sample's on a thread from here, beside the heads
    std::vector<std::future<StructureScores>> scoring;
    if (!structural)                 // (OpenDDE's read the residues' atoms, gathered below)
      for (size_t k = 0; k < cn; ++k)
        scoring.push_back(std::async(std::launch::async, [&xs, &inputAtoms, k, cn, atoms3] {
          return scoresfast::structureScoresFast(std::vector<float>(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3), inputAtoms, (int)cn);
        }));
    // (the files' atom order, every sample's the same: the first structure written gives it, and a later sample's two files then
    // need not wait for each other)
    auto orderOut = std::make_shared<std::promise<std::vector<size_t>>>();
    const std::shared_future<std::vector<size_t>> atomOrder = orderOut->get_future().share();
    CONF_REUSE = true; CONF_HELD = false;      // (the samples' heads share their target_feat projections: confidence.cuh)
    struct ConfStateReset { ~ConfStateReset() { CONF_DEFER = nullptr; CONF_REUSE = false; CONF_HELD = false; } } confStateReset;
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
        if (TRUNK_PAIR16 && !ddeP16) {          // (the f32 head reads an f32 pair)
          const size_t pc = (size_t)t.n * t.n * t.C;
          widened = dalloc(pc);
          fromBf16K<<<blocks(pc), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(t.pair), widened, pc);
          resPair = widened;
        }
        DdeConfidence dc = ddeConfidence(resPair, t.single, t.targetFeat, dRBeta, t.seqMask, t.pairMask, nullptr,
                                         t.n, dense, t.n, false, true, /*needPde=*/false, ddeP16, ddeP16 && TRUNK_PAIR16);
        if (widened) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(widened)); }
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
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        // the last confidence call of a fold short of room works in the trunk's pair (nothing reads it after); 🔴 and
        // every one before it, short of room, parks the trunk's pair in host memory once the head has copied it (the
        // next sample's call unparks it, above): the head's own pair beside the trunk's, and its triangle's b, did not
        // fit - 12,416 tokens on a 97.8 GB GH200 passed the fit check, folded its trunk in 50 minutes, and ran out in
        // the first sample's confidence head (two 39.5 GB pairs and a 19.7 GB b, 2026-12-01)
        bool last = c0 + k + 1 == runs.size();
        const bool shortHere = shortPair((size_t)t.n * t.n, t.C);
        const size_t trunkPairB = (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4);
        deferHere = !shortHere && dense <= 24 && !M.flag("trunk.dialect.chaiConfidence") &&
                    !M.flag("trunk.dialect.rnaPtm") &&
                    !M.flag("confidence.hf3");          // (the heads without a deferred form)
        if (deferHere && !lastDeferSlot) confStart = s1;
        if (deferHere && (size_t)k >= nSlots) hostWork[k - nSlots].wait();
        CONF_DEFER = deferHere ? &confSlots[k % nSlots] : nullptr;
        ck = confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, last && shortHere && !affinityPass,
                            [&] {     // (only where what the head still makes - its triangle's b, a whole bf16 pair - would not fit
                                      // beside it: parked where it was not needed, 4,096 tokens on an A100 spent 4.8 s more in the head)
                              if (last || !shortHere) return;
                              size_t f, tt; deviceMemInfo(&f, &tt);
                              if (f < (size_t)t.n * t.n * t.C * 2 + spareKept(tt, 20)) parkToHost(t.pair, trunkPairB);
                            }, /*needPde=*/false);     // (its PDE is read by no output file and no ranking: not made)
        CONF_DEFER = nullptr;
        // ...and short of room, the head's own pair goes once its sample is scored, or the next sample's call holds it
        // beside the unparked trunk pair and its triangle's b: 7,936 tokens on a 40 GB A100 ran out there, "trib.bbf
        // wants 16.12 GB" with conf.pair's 16.12 still held from the sample before (2026-12-01)
        if (shortHere) releaseScratch({ "conf.pair" });
        // (and its heads' row chunks, over 1 GB: the next sample's blocks take the whole forms that fitted without them)
        if (shortHere) releaseScratch({ "conf.ln", "conf.ln2", "conf.own", "conf.sym", "conf.symT", "conf.logits", "conf.interLogits" });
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
      hostWork.push_back(std::async(std::launch::async, [dp, slot, many, detail, n = t.n, dense, &contact, contactText, &inputAtoms, cn,
                                                         kOrder = std::move(kOrder), atomOrder, failThrows,
                                                         scores = structural ? std::future<StructureScores>() : std::move(scoring[k]),
                                                         ids = chainNames()]() mutable {
        struct FailMode { bool prev; FailMode(bool v) : prev(lfdone::failThrows) { lfdone::failThrows = v; } ~FailMode() { lfdone::failThrows = prev; } } fm(failThrows);
        try {
          chainNames() = ids;  // The writer thread has its own chain labels.
          // (the PAE's text beside the structure's file)
          std::future<std::vector<std::string>> paeText;
          std::future<void> structure;
          if (slot) {
            confidenceFinishPlddt(*slot, dp->ck);
            if (many) {
              if (detail && dp->path != "/dev/null")
                paeText = std::async(std::launch::async, [slot, n] { return matrixText2(confidencePae(*slot), n); });
              structure = std::async(std::launch::async, [dp, &ids, failThrows, myOrder = std::move(kOrder)]() mutable {
                FailMode sfm(failThrows);
                try {
                  chainNames() = ids;
                  auto order = writeStructure(dp->path, dp->xk, dp->ck.plddt.data());
                  if (myOrder) myOrder->set_value(std::move(order));
                } catch (...) { if (myOrder) myOrder->set_exception(std::current_exception()); throw; }
              });
            }
            confidenceFinishPairs(*slot, dp->ck);
          } else if (many && detail && dp->path != "/dev/null") {
            paeText = std::async(std::launch::async, [dp, n] { return matrixText2(dp->ck.pae.data(), n); });
          }
          // AF3's clash and disorder terms, this sample's
          dp->ss = scores.valid() ? scores.get() : scoresfast::structureScoresFast(dp->xk, inputAtoms, (int)cn);
          dp->score = rankingScore(dp->ck.ptm, dp->ck.iptm, dp->ss);
          if (!many) return;
          if (!structure.valid()) {
            structure = std::async(std::launch::async, [dp, &ids, failThrows, myOrder = std::move(kOrder)]() mutable {
              FailMode sfm(failThrows);
              try {
                chainNames() = ids;
                auto order = writeStructure(dp->path, dp->xk, dp->ck.plddt.data());
                if (myOrder) myOrder->set_value(std::move(order));
              } catch (...) { if (myOrder) myOrder->set_exception(std::current_exception()); throw; }
            });
          }
          if (dp->path != "/dev/null")
            writeConfidences(dp->path, atomOrder.get(), n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm, contact, dp->ck.ptm,
                             dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered,
                             contactText.valid() ? &contactText.get() : nullptr, paeText.valid() ? paeText.get() : std::vector<std::string>{},
                             dp->ck.ptmRna, detail);
          structure.get();
        } catch (...) { if (kOrder) kOrder->set_exception(std::current_exception()); throw; }
      }));
    }
    if (lastDeferSlot) {
      CK(cudaEventSynchronize(lastDeferSlot->ev));
      confMs += ms(confStart, clock());
    }
    CONF_REUSE = false; CONF_HELD = false;
    // (a writer that cannot write its file says which, and ends the job: colabfold-cuda#6)
    std::string hostErr;
    for (auto& w : hostWork) {
      try { w.get(); }
      catch (const std::exception& e) { if (hostErr.empty()) hostErr = e.what(); }
    }
    if (!hostErr.empty()) lfFailJob("Error: " + hostErr);
    if (retryGroup()) break;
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
    for (auto& name : pending) {
      if (pvOverflow || bestSeed != seedGroups[gi][0]) unlink((name + ".part").c_str());
      else if (rename((name + ".part").c_str(), name.c_str()) != 0) {       // (else one seed's structure beside another's embeddings)
        lfFailJob("Error: cannot write " + name + ": " + strerror(errno));
      }
    }
    trunkMs += ms(f0, f1);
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
    if (pvOverflow) {
      std::tie(bestScore, best, bestSeed, bestSS) = keptScore; ranking.resize(keptRanked);
      conf = keptConf; x = keptX; bestContact = keptContact; bestPath = keptPath; affinityX = keptAffX; affinityIptm = keptAffIptm;
    }
    if (structural) {
      DIFF_EXTRA_BIAS = nullptr;
      for (float* p : {st.single, st.pair, st.targetFeat, st.bias, st.seqMask, st.pairMask}) CK(cudaFree(p));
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
      float* sAff = dalloc((size_t)n * t.F);
      CK(cudaMemcpyAsync(dev, host.data(), host.size() * 4, cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(sAff, t.targetFeat, (size_t)n * t.F * 4, cudaMemcpyDeviceToDevice, STREAM));
      const std::string TS = "targetFeat.encoder.targetFeatSum.";
      affinityInputsK<<<blocks((size_t)n * t.F), 256, 0, STREAM>>>(sAff, Fdev("batch.profile"), Fdev("batch.deletionMean"),
        Fdev("batch.affinityProfile"), flagDev("batch.isDna"), W(TS + "msaProfile"),
        hasW(TS + "dnMsaProfile") ? W(TS + "dnMsaProfile") : nullptr, n, t.F);
      affinityResult = affinityHead(t.pair, sAff, dev, dev + (size_t)n * 3, dev + (size_t)n * 4, n);
      CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(dev)); CK(cudaFree(sAff));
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
                       conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered, nullptr, {}, conf.ptmRna, detail);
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
    printf("fold 1: trunk %.1f ms (%d passes%s), diffusion %.1f ms (%d steps x %d%s), confidence %.1f ms, total %.1f ms%s\n",
           trunkMs, passesRun, G > 1 ? (" x " + std::to_string(G) + " trunks").c_str() : "", diffMs, steps, samples,
           seedList.size() > 1 ? (" x " + std::to_string(seedList.size()) + " seeds").c_str() : "", confMs, ms(foldStart, f3),
           pvRedone ? " (pv-redo: includes a run thrown away)" : "");
    e8SatReport();      // (a --define=LF_E8_SAT=1 build alone)
    if (profiling) trace.stop(40);
    }
    if (df.graph) CK(cudaGraphExecDestroy(df.graph));
    df.preSingle = df.preSnProj = nullptr;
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
    const bool fast0 = fast, diff0 = DIFF_HALF, atom0 = ATOM_HALF, conf0 = CONF_HALF, tf320 = F32_TF32;
    inputs = {first, again}; outs = {firstOut, "/dev/null"};
    recycles = 5; steps = 200; samples = 3; seedsArg.clear(); affinityPass = true;
    framesDir.clear(); saveEmbeddings = saveDistogram = false;     // (the pass streams and saves nothing)
    // ...in float32 by default: the head reads the trunk's pair, and the fast trunk's (bf16 pair,
    // f16 products) moved it ~5% from genuine Boltz-2's where the float32 trunk's is ~1% - streptavidin-biotin over six
    // conformer draws, log10 IC50 -0.50..-0.63 float32 against -0.27..+0.70 fast; genuine -0.51..-0.59 over six draws,
    // and its own bf16 and float32 agree (the pass is 256 tokens at most: a few seconds)
    if (!fastAffinity) fast = DIFF_HALF = ATOM_HALF = CONF_HALF = F32_TF32 = false;
    printf("affinity: Boltz-2's second pass, %d recycles, %d steps, %d samples (%s)\n", recycles, steps, samples, fast ? "fast" : "float32");
    const int seg2 = (int)M.segs.size();
    const int code = runInput(1);
    CK(cudaDeviceSynchronize());
    freeTrunk(t);
    CHIRALITY = Chirality{};
    forgetEntries(M.unload(seg2));
    recycles = recycles0; steps = steps0; samples = samples0; seedsArg = seeds0; framesDir = frames0;
    saveEmbeddings = embeddings0; saveDistogram = distogram0;
    fast = fast0; DIFF_HALF = diff0; ATOM_HALF = atom0; CONF_HALF = conf0; F32_TF32 = tf320;
    inputs = {first}; outs = {firstOut}; out = firstOut;
    const bool done = affinityDone;
    affinityPass = affinityDone = false; affinityX.clear(); affinityIptm = 0;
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
      loadPairPath = loadPair0; loadSinglePath = loadSingle0;
      framesDir.clear(); affinityChain.clear(); fastAffinity = false;
      bool jobSeed = false, jobSeeds = false, jobDefaults = false, jobModelDefaults = false, jobNativeSampler = false, setR = false, setS = false, setSteps = false, setUpdate = false, setSchedule = false, setMsaDraw = false; seed = seedArg; seedsArg = seedsArg0;
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) out = f.substr(6);
        else if (!f.compare(0, 10, "--samples=")) { if (!samplesFlag(f.c_str() + 10, samples)) return 1; setS = true; }
        else if (!f.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", f.c_str() + 8, steps, 1, 100000)) return 1; setSteps = true; }
        else if (int r = diffusionFlag(f.c_str(), diffusion)) {
          if (r < 0) return 1;
          if (!f.compare(0, 9, "--update=")) setUpdate = true;
          if (!f.compare(0, 11, "--schedule=") || !f.compare(0, 17, "--schedule-split=")) setSchedule = true;
        }
        else if (!f.compare(0, 12, "--sigma-max=")) { if (!lf::doubleFlag("--sigma-max", f.c_str() + 12, SAMPLER_SIGMA_MAX, 0)) return 1; }
        else if (!f.compare(0, 9, "--frames=")) framesDir = f.substr(9);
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
        else if (f == "--embeddings-only") { embeddingsOnly = true; saveEmbeddings = true; }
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
        else if (f == "--chai-second-order") CHAI_SECOND_ORDER = true;
        else if (f == "--fast-affinity") fastAffinity = true;
        else if (!f.compare(0, 11, "--affinity=")) affinityChain = f.substr(11);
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
      if (jobDefaults && jobModelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
      if (jobDefaults) { if (!setR) recycles = 10; if (!setS) samples = 5; }     // (as --af3-defaults does a cold fold)
      if (jobModelDefaults && !applyRunDefaults(family, setR, setS, setSteps, recycles, samples, steps)) return 1;
      if (jobNativeSampler) applyNativeSampler(family, setUpdate, setSchedule, setMsaDraw, diffusion);
      if (!framesDir.empty() && !framesDirReady(framesDir)) return 1;
      if (lf::unscored(confidenceMode) && !affinityChain.empty()) { fprintf(stderr, "--affinity requires confidence ranking\n"); return 1; }
      if (confidenceMode != lf::ConfidenceMode::Full && embeddingsOnly) { fprintf(stderr, "--confidence requires diffusion sampling\n"); return 1; }
      if (jobSeed && !jobSeeds) seedsArg.clear();      // (a job's --seed over the server's --seeds; both on the job: --seeds, as a cold fold has it)
      seedGiven = jobSeed || seedGiven0; seedNow = jobSeed ? seed : seedArg;
      if (fastAffinity && affinityChain.empty()) { fprintf(stderr, "--fast-affinity: needs --affinity=<chain>\n"); return 1; }
      if (loadPairPath.empty() != loadSinglePath.empty()) { fprintf(stderr, "--load-pair-embedding and --load-single-embedding must be given together\n"); return 1; }
      if (!loadPairPath.empty() && (saveEmbeddings || embeddingsOnly || !affinityChain.empty())) { fprintf(stderr, "--load-pair-embedding cannot be combined with --save-embeddings, --embeddings-only, or --affinity\n"); return 1; }
      if (pairFp32 && !embeddingsOnly) { fprintf(stderr, "--pair-precision=fp32 requires --embeddings-only\n"); return 1; }
      if (embeddingsOnly && (!framesDir.empty() || saveDistogram || !affinityChain.empty() || outStem(out) == "/dev/null" || samples != 1 || seedsArg.size() > 1)) {
        fprintf(stderr, "--embeddings-only requires one seed, one sample, an output path, and no frames/distogram/affinity\n"); return 1;
      }
      if (saveEmbeddings && outStem(out) == "/dev/null") {
        fprintf(stderr, "--save-embeddings requires an output path\n"); return 1;
      }
      if (!affinityChain.empty() && family != "boltz2") { fprintf(stderr, "--affinity: only boltz2 predicts affinity\n"); return 1; }
      inputs = {input}; outs = {out};
      int seg = (int)M.segs.size();
      int code = 1;
      try { code = affinityChain.empty() ? runInput(0) : foldWithAffinity(); }
      catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaDeviceSynchronize());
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
int main(int argc, char** argv) {
  lfmath::MANAGED = true;
  processSettings(argc, argv);      // (the process's own flags, out of argv - before the ranks fork: common.cuh)
  haccFlag() = lfmath::allowApprox();
  // --score-pdb=FILE scores a structure and folds nothing: straight to it, past the job front end (which would ask for a job)
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
  {
    const int world = mg::gpusArg(argc, argv);   // --gpus=N|all: one fold across several GPUs (before any CUDA call: multigpu.cuh)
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
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) {
    lf::standalone::CONFIDENCE_OUTPUT = true;
    return lf::standalone::main("af3", argc, argv, foldMain);
  }
  return foldMain(argc, argv);
}
