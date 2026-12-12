// ESMFold2 (esmfold2-fast-600m) in CUDA: ESM-C, the shim, the inputs embedder, the 24-block pair
// trunk (AF3's pair track, minus its grid attention and single track), the distogram and the
// diffusion sampler - each stage held to biohub's own forward on the same input (oracle.py).
//
//   ef2 <input dir> --weights=<dir> [--oracle=<dir>] [--out=fold.pdb] [--fast]
//   ef2 <input dir> --fold-bundle=<dir> --esmc-bundle=<dir> ...   (the page's bundles, read as they are)
#include "../../cpp/featurise/standalone_api.h"
#include "shim.cuh"         // (ESM-C's tower is plm/esmc.cuh)
#include "walks.inc"        // (af3-any-model's ESMFold2 blobs, as published: ef2/make_walk.py)
#include "small_walk.cuh"
#include "trunk.cuh"
#include "atomffn90.cuh"
#include "atoms.cuh"
#include "msa.cuh"
#include "sampler.cuh"
#include "confidence.cuh"
#include "../../af3/src/profile.cuh"
#include "mgtrunk.cuh"      // (--gpus=N: the trunk across several GPUs)

__global__ void gatherStateK(const float* x, const int* tokenToRow, float* out, int T, int states, int k, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int token = (int)(t / C), c = (int)(t % C), r = tokenToRow[token];
  out[((size_t)token * states + k) * C + c] = r < 0 ? 0.f : x[(size_t)r * C + c];
}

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
              int passes = 0; };     // (--passes=N: the trunk's passes; 0 the bundle's, meta/loops + 1, else 4)
// --frames=DIR: the trunk's contact map (contacts-00-of-01.u8, a byte a pair) and every sampler step's
// prediction (frame-SSSS-NNNN.pdb), written through common.cuh's AsyncTap so the fold does not wait for them
static std::string FRAMES_DIR;
// the softmax mass of each pair's first contact_bins bins (the bias is already in the logits: distogram())
// pair positions [p0, p0 + cnt) of z + z^T (symmetriseK's arithmetic, a block at a time)
__global__ void symmetriseRowsK(const float* z, float* out, size_t p0, size_t cnt, int T, int C, bool z16 = false) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = p0 + t / C, i = ij / T, j = ij % T;
  if (z16) { const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(z);   // (a bf16 trunk pair: EF2_Z16)
             out[t] = __bfloat162float(h[ij * C + c]) + __bfloat162float(h[(j * T + i) * C + c]); return; }
  out[t] = z[ij * C + c] + z[(j * T + i) * C + c];
}
__global__ void contactsK(const float* logits, const int* contactBins, float* out, size_t pairs, int bins) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  const float* l = logits + ij * bins;
  float mx = -INFINITY; for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
  float total = 0, near = 0;
  for (int b = 0; b < bins; ++b) { float w = expf(l[b] - mx); total += w; if (b < contactBins[ij]) near += w; }
  out[ij] = near / fmaxf(total, 1e-30f);
}
// --defaults: the run settings biohub's own ESMFold2Processor.fold (esm 3.5.0) folds with, whichever checkpoint it loads:
// num_loops 20 - 21 trunk passes, where the bundle's meta/loops gives 4 - and 200 sampler steps, which is already the
// default here (sampler.cuh). Its MSA depth 1024 and 10% column mask (msa.cuh, each pass its own row draw) and its
// lm_dropout 0.3 (trunk.cuh, EF2_FOLD_LM_DROPOUT) are this port's defaults
constexpr int RUN_DEFAULT_PASSES = 21;
static int foldInput(const Opts& o, bool warm) {
  const std::string& oracle = o.oracle; const std::string& out = o.out; uint64_t seed = o.seed;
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
  bool profile = o.profile && !warm;
  auto say = [&](const char* fmt, auto... v) { if (!warm && mg::RANK == 0) printf(fmt, v...); };
  // --mem: device memory in use at each phase boundary (common.cuh's report, with the largest holders)
  auto mem = [&](const char* at) { if (!warm) memReport(at); };
  CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
  int T = (int)M.meta("meta/tokens");
  buildBonds(T);
  const bool residentTower = M.has("c/blocks/0/fc2/weightsT");      // (ESM-C 6B exported: [out, in], resident int8)
  // (af3-any-model's ESM-C blob carries no header: its shapes say the tower - 80 blocks of 2560, heads of 64)
  const bool blobTower = M.has("c/esmc/embed/weights");
  int blobLayers = 0;
  while (blobTower && M.has("c/esmc/blocks/qkv/" + std::to_string(blobLayers) + "/weights")) ++blobLayers;
  // the residual scale is the architecture's, sqrt(layers / 36) (esm's EsmcTransformerStack; biohub's 300M runs
  // 0.912871): derived, not read - tools/export_esmc_model.py wrote 1.0 for every tower and the published 300M bundle
  // carries it (its language-model pair 8.1e-3 from biohub's with 1.0, 2.2e-3 derived, on Metal: metal/README.md)
  const int layers = blobTower ? blobLayers : (int)M.meta("meta/layers");
  const int width = blobTower ? (int)dimOf("c/esmc/embed/weights", 1) : (int)M.meta("meta/width");
  Esmc e{(int)M.meta("meta/lm_rows"), width, blobTower ? width / 64 : (int)M.meta("meta/heads"),
         residentTower ? (int)dimOf("c/blocks/0/fc2/weightsT", 1) : (int)dimOf(towerKey("blocks/0/fc2/weights"), 0),
         layers, (int)M.meta("meta/pairChannels"), (float)sqrt(layers / 36.0)};
  say("ESMFold2: %d tokens, %d atoms, %d tower rows\n", T, (int)M.meta("meta/atoms"), e.rows);
  bool check = !oracle.empty() && !warm;
  int states = e.layers + 1;
  float* hidden = check ? dalloc((size_t)T * states * e.model) : nullptr;
  // on a card short of room z_init is streamed (ZINIT_STREAM): the language model's pair is never made whole
  const bool parcae = parcaeRecycle();           // (the released models keep the language model's pair: their loop reads it)
  if (mg::WORLD > 1 && warm) return 0;          // (no warm-up fold: the ranks meet at every collective of the real one)
  // The idle tower's bytes are room the fold may have. Held as codes (6.35 GB of ESM-C 6B) it is read by nothing once the
  // language model has run, so where the fast bf16 trunk's footprint (6x the f32 pair: ef2Pair16) misses the room by less
  // than that, the fold counts them and the tower leaves the card after the language model (read back at the next fold's
  // start, as a tower parked for want of room is). Hopper alone: the footprint was measured there
  bool towerLent = false;
  size_t towerBytes = 0;
  for (auto& sg : M.segs) towerBytes += sg.residentBytes;
  if (mg::WORLD == 1 && !warm && !check && !SHORT_PAIR_ROOM && towerBytes && FAST && e.pair == 256 && hopperKernels()) {
    // (a tower the last fold parked comes back before the language model: the room as it will be with it on the card,
    //  so a served job judges its paths as the same fold run alone does)
    size_t own = shortPairRoomHere();
    if (M.residentParked()) { own = own > towerBytes ? own - towerBytes : 0; SHORT_PAIR_OWN = std::max<size_t>(own, 1); }
    const double want = 6.0 * T * T * e.pair * 4;
    if (want > (double)own && want <= (double)(own + towerBytes)) {
      SHORT_PAIR_OWN = own + towerBytes; towerLent = true;
      say("the tower's %.2f GB counted as room: it leaves the card after the language model\n", towerBytes / 1e9);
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
  const bool split = mg::WORLD > 1 || splitOne;
  EF2_SPLIT = split;
  if (splitOne) say("one card short of room for the whole pairs: the row-split form on its one rank\n");
  if (mg::WORLD > 1) {
    // several GPUs: the trunk sharded by rows (mgtrunk.cuh) - with the streamed z_init, and one room for every rank's
    // short-of-room choices (af3's, common.cuh); the sampler's steps uncaptured (a fence cannot be in a graph: sampler.cuh)
    if (check || (hasMsaEncoder() && !parcae)) {
      fprintf(stderr, "several GPUs fold ESMFold2's released and single-sequence models (not an oracle check) yet\n");
      return 1;
    }
    if (mg::WORLD > (T + 15) / 16) {      // (a rank with no rows would take the one-GPU denoiser: EF2_QROWS 0)
      fprintf(stderr, "%d tokens fold on at most %d GPUs (a GPU takes rows 16 at a time)\n", T, (T + 15) / 16);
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
  float* lmZ = streamZ ? nullptr : dalloc((size_t)T * T * e.pair);
  auto t0 = std::chrono::steady_clock::now();
  const bool towerCodes = residentTower || towerResident("blocks/0/fc2/weights");   // (the tower held as int8 codes: the export's or the blob's)
  if (towerCodes && M.residentParked()) {      // (the last fold parked the tower: back from its shards)
    M.unparkResident();
    say("tower back on the device in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    t0 = std::chrono::steady_clock::now();
  }
  languageModel(e, Idev("lm/ids"), Idev("lm/sequence_id"), Idev("lm/token_to_row"), T, lmZ,
                [&](int k, const float* x) {
                  if (check) gatherStateK<<<blocks((size_t)T * e.model), 256, 0, STREAM>>>(x, Idev("lm/token_to_row"),
                                                                                         hidden, T, states, k, e.model);
                });
  CK(cudaStreamSynchronize(STREAM));
  say("language model %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  // the resident tower is idle until the next fold: on a card without room beside it for the trunk's three pairs
  // (z_init, z and the injection) it leaves the device, and the next fold reads it back (1,500 tokens on a T4 ran out
  // with it held: 6.4 GB of codes beside four 2.3 GB pairs)
  // (never in the warm-up: it runs while the tower is still being copied up, and freeing the copy under the upload
  // killed the process - "cannot put a model.bin on the device" - whenever room was short and the upload slow)
  // several GPUs fold once, and the sharded trunk's triangle wants the room: the tower's matrices leave the device -
  // its f16 mirror, and its f32 copies where --fast did not drop them (1.15 GB a GPU at 16,549 tokens)
  if (mg::WORLD > 1 && !residentTower && !check && M.has("c/blocks/0/qkv/weights")) {
    size_t f0, f1, t; deviceMemInfo(&f0, &t);
    const int seg = M.at("c/blocks/0/qkv/weights").seg;
    CK(cudaDeviceSynchronize());
    auto& mirrors = M.segs[seg].halfMirrors;
    for (auto& [g, h] : mirrors) CK(cudaFree(h));
    mirrors.clear();
    for (auto w = WH_AT.begin(); w != WH_AT.end();)
      if (!w->first.rfind("c/", 0)) { WH.erase(w->first); WH_MIRROR.erase(w->first); w = WH_AT.erase(w); } else ++w;
    if (M.segs[seg].device) compactWeights(seg, [](const std::string& k) { return !k.rfind("c/blocks/", 0) && towerHalf(k); });
    deviceMemInfo(&f1, &t);
    say("tower's matrices off the device: %.2f GB\n", (f1 - f0) / 1e9);
  }
  // (af3-any-model's tower blob is resident codes too - 6.4 GB under other names than the exported tower's, so this
  //  rule never saw it: it sat idle through the trunk, on one card and on every rank of several, where 23,000 tokens
  //  on 8 x 80 GB ran out 0.13 GB short. Several GPUs fold once and always give it back)
  if (towerCodes && !warm && (split || towerLent || !roomFor(3 * (size_t)T * T * e.pair * 4, { "tower.w16" }))) {
    releaseScratch({ "tower.", "esmc." });
    if (!streamZ) releaseScratch({ "shim." });     // (a streamed z_init reads shim.tokens later)
    say("tower parked off the device: %.2f GB\n", M.parkResident() / 1e9);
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
  int A = (int)M.meta("meta/atoms"), Si = (int)M.meta("meta/singleInputs");
  float* sInputs = dalloc((size_t)T * Si);
  t0 = std::chrono::steady_clock::now();
  inputsEmbedder(T, A, sInputs, Si, check);
  CK(cudaStreamSynchronize(STREAM));
  say("inputs embedder %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  if (check) checkOracle("s_inputs", sInputs, (size_t)T * Si, "o/s_inputs");
  int C = e.pair;
  mem("language model");
  float* zi = nullptr; float* z = nullptr;          // (z after the MSA encoder: one pair fewer while it runs)
  float *ziRows = nullptr, *ziCols = nullptr, *sTok = nullptr;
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
    zInit(T, C, sInputs, Si, parcae ? nullptr : lmZ, zi, check);
    if (hasMsaEncoder()) {            // the full ESMFold2: the alignment's encoder over z_init, which it replaces
      auto m0 = std::chrono::steady_clock::now();
      msaEncode(zi, sInputs, T, C, Si, seed, check);     // (an oracle check: every row, no column mask - oracle_full.py's)
      // biohub's encoder runs every pass on a fresh row draw: past msaMaxDepth rows each pass rebuilds z_init and
      // encodes its own (msa.cuh, msaEncode's pass); within it every draw is the whole alignment and pass 0's serves all
      if (!check && (int)M.meta("meta/msa_depth") > (int)M.meta("meta/msaMaxDepth"))
        EF2_PASS_MSA = [=](float* z0, int pass) {
          zInit(T, C, sInputs, Si, nullptr, z0, false);
          msaEncode(z0, sInputs, T, C, Si, seed, false, pass);
        };
      CK(cudaStreamSynchronize(STREAM));
      say("msa encoder %.1f ms (%d rows)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count(),
          std::min((int)M.meta("meta/msa_depth"), (int)M.meta("meta/msaMaxDepth")));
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
  if (split) EF2_Z16 = true;            // (the sharded trunk's pair is bf16, and rank 0's whole one after it)
  z = split ? nullptr : EF2_Z16 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)T * T * C)) : dalloc((size_t)T * T * C);
  bool tight = (size_t)T * T * C * 4 > ((size_t)128 << 20);
  if (tight) releaseScratch();
  t0 = std::chrono::steady_clock::now();
  // --profile times the trunk's kernels
  if (profile) { prof::init(); prof::start(); }
  const int passes = o.passes > 0 ? o.passes : M.has("meta/loops") ? (int)M.meta("meta/loops") + 1 : 4;
  if (split) {
    const int world = mg::WORLD;
    // (the language model's freed scratch handed back to the device first: its attention scores, 20 GB at 16,549 tokens,
    // sat idle in the scratch pool where the trunk's shared buffers could not have them)
    releaseScratch(); trimPool();
    mem("before the sharded trunk"); mg::segmentReport("before the sharded trunk");
    EF2_MG_SINPUTS = sInputs; EF2_MG_SI = Si;      // (the full model's alignment encoder: mgtrunk.cuh)
    z = shardedTrunkEf2(T, C, passes, seed);         // (this rank's rows, bf16, indexed by the global pair: EF2_ZS)
    if (world > 1) say("trunk across %d GPUs\n", world);
  } else foldingTrunk(T, C, zi, z, passes, check, lmZ, seed, lmHost, check);   // (an oracle check: zero start, no dropout)
  EF2_PASS_MSA = nullptr;
  if (lmZ) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(lmZ)); lmZ = nullptr; }
  if (profile) { CK(cudaStreamSynchronize(STREAM)); prof::stop(25); }
  CK(cudaStreamSynchronize(STREAM));
  say("trunk %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  mem("trunk");
  if (zi) { CK(cudaFree(zi)); zi = nullptr; }
  for (float* p : { ziRows, ziCols, sTok }) if (p) CK(cudaFree(p));
  if (tight) releaseScratch();
  // the page's contact map off the trunk's distogram (webgpu/esmfold2/distogram.js: the softmax mass
  // under each pair's threshold, the bins the exporter counted) - for the confidences file, and with
  // --frames tapped to the page before the sampler runs, as the page shows its own
  std::vector<float> contacts;
  if (!warm && M.has("contact_bins")) {
    int bins = (int)M.meta("meta/distogramBins");
    if ((int)M.meta("meta/contactBinsFor") != bins) {
      fprintf(stderr, "the input's contact bins were counted for a %d-bin distogram and this one has %d\n",
              (int)M.meta("meta/contactBinsFor"), bins);
      return 1;
    }
    size_t P = (size_t)T * T;
    if (EF2_ZS) {                                 // (several GPUs: each rank's rows, all-gathered - mgtrunk.cuh)
      contacts = shardedContactsEf2(T, C, bins, [&](const float* dg, size_t p0, size_t n, float* out) {
        contactsK<<<blocks(n), 256, 0, STREAM>>>(dg, Idev("contact_bins") + p0, out, n, bins);
      });
    } else {
    float* probs = scratch<float>("dg.contacts", P);
    if (tight || EF2_Z16) {
      // on a card short of room a block of pair positions at a time: z + z^T, the projection, the contact mass -
      // never the symmetrised pair (5.9 GB at 2400 tokens) or the logits (2.95 GB) whole; the same arithmetic
      int Bn = (int)dimOf("f/distogram/weights", 1);
      size_t per = std::max<size_t>(1, std::min(P, ((size_t)64 << 20) / std::max(C, Bn)));
      float* zs = scratch<float>("dg.symRows", per * C); float* dg = scratch<float>("dg.logitRows", per * bins);
      for (size_t p0 = 0; p0 < P; p0 += per) {
        size_t n = std::min(per, P - p0);
        symmetriseRowsK<<<blocks(n * C), 256, 0, STREAM>>>(z, zs, p0, n, T, C, EF2_Z16);
        gemm(zs, F("distogram/weights"), dg, n, C, Bn);
        addBias(dg, distogramBias(), n, Bn);
        contactsK<<<blocks(n), 256, 0, STREAM>>>(dg, Idev("contact_bins") + p0, probs + p0, n, bins);
      }
    } else {
      float* dg = scratch<float>("dg.logits", P * bins);
      distogram(z, T, C, dg);
      contactsK<<<blocks(P), 256, 0, STREAM>>>(dg, Idev("contact_bins"), probs, P, bins);
    }
    if (!FRAMES_DIR.empty()) {
      TAP().reserve(1, P);
      unsigned char* bytes = scratch<unsigned char>("dg.contacts8", P);
      quantiseK<<<blocks(P), 256, 0, STREAM>>>(probs, bytes, P, 1.f / 255);
      std::string path = FRAMES_DIR + "/contacts-00-of-01.u8";
      TAP().offer({{bytes, P}}, [path, P](const char* host, const std::vector<size_t>&) { writeWhole(path, host, P); });
    }
    contacts = download(probs, P);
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
  Denoiser dn = makeDenoiser(T, A, z, sInputs, check);
  // (a bf16 trunk pair waits in host memory through the sampler, which never reads it: the confidence head takes it
  // back, widened)
  bool shareKept = false; __nv_bfloat16* z16Kept = nullptr;
  if (EF2_ZS) { shareKept = parkShareEf2(T, C); z = nullptr; }      // (each rank its share, in its own host memory, or kept)
  else if (EF2_Z16) {
    // (kept on the device where there is the room for it and five pairs more beside it - the head's residual and its
    // triangle's operands, gate and product - else parked: pinning 4.5 GB was 3.1 s of a 2,964-token fold on 40 GB)
    if (roomFor(5 * (size_t)T * T * C * 2)) z16Kept = reinterpret_cast<__nv_bfloat16*>(z);
    else parkToHost(z, (size_t)T * T * C * 2);
  }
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
        writePdb(o.dir + "/pdb.template", path + ".tmp", moved);
        rename((path + ".tmp").c_str(), path.c_str());
      });
    };
  }
  if (profile) { prof::start(); }               // (--profile: the sampler's kernels, a second table - the A100 branch's 4714700)
  std::vector<float> coords = sample(dn, sampler, seed, &stepsRun);
  if (profile) { CK(cudaStreamSynchronize(STREAM)); prof::stop(25); }
  FRAME_HOOK = nullptr;
  if (!FRAMES_DIR.empty()) TAP().drain();
  mem("sampler");
  freeDenoiser(dn); if (tight) releaseScratch();
  // (the sampler's gathered attention rows given back: a small buffer that alone held a 1 GB shared segment through
  // the sharded confidence head, which was 0.6 GB short at 16,549 tokens on 8 x 40 GB)
  if (split) mg::release({ "ef2.tok.oh" }, mg::FREE);
  say("sampler %.1f ms (%d steps)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), stepsRun);
  if (!M.has("f/confidence/pae")) {
    fprintf(stderr, "the weights carry no confidence head: export them from model-esmfold2-conf-f32 (see dev/ef2.md)\n");
    return 1;
  }
  if (check && M.has("o/conf/plddt_per_atom")) {        // the head on the reference's own coordinates
    float* xo = upload(M.f("o/coords"), (size_t)A * 3);
    confidenceHead(T, A, z, sInputs, Si, xo, true);
  }
  t0 = std::chrono::steady_clock::now();
  if (profile) { prof::start(); }
  float* xd = upload(coords.data(), (size_t)A * 3);
  Confidence conf;
  if (split) {                          // (several GPUs: the head sharded as the trunk is - mgtrunk.cuh - then the others leave)
    unparkShareEf2(T, C, shareKept);
    conf = confidenceHeadSharded(T, A, sInputs, Si, xd, shareKept);
    mg::release({ "" }, mg::FINAL);
    if (mg::RANK != 0) mg::leave();
    mg::finish();
    mg::WORLD = 1; SHORT_PAIR_SHARE = 1; EF2_QLO = EF2_QROWS = 0; EF2_ZS = nullptr; EF2_SPLIT = false;
  } else {
    if (EF2_Z16) releaseScratch();              // (the head reads the parked bf16 pair itself: zTrunk null)
    conf = confidenceHead(T, A, EF2_Z16 ? nullptr : z, sInputs, Si, xd, false, true, z16Kept);   // (z is read by nothing after)
  }
  mem("confidence");
  if (profile) { CK(cudaStreamSynchronize(STREAM)); prof::stop(20); }
  say("confidence %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  std::vector<float> bf(A);
  for (int a = 0; a < A; ++a) bf[a] = 100.f * conf.plddtAtom[a];
  say("mean pLDDT %.2f  pTM %.4f", 100 * conf.meanPlddt, conf.ptm);
  { bool chains = false; std::vector<int> asym(T); CK(cudaMemcpy(asym.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
    for (int t = 1; t < T; ++t) chains |= asym[t] != asym[0];
    if (chains) say("  ipTM %.4f", conf.iptm); }
  say("\n");
  try { if (!warm) { writeStructure(o.dir, out, coords, bf, T); writeConfidences(out, T, conf, contacts); } }   // (a structure it cannot write: named, and the job ends - #6)
  catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
  say("-> %s\n", out.c_str());
  // everything given back, so a warm-up leaves the real fold the card it had
  CK(cudaStreamSynchronize(STREAM));
  for (float* p : {z, sInputs, xd, hidden}) if (p) CK(cudaFree(p));
  if (tight) releaseScratch();
  return 0;
}

// --detach-output: on success the last line is "ef2: done" and stdout closes, so a caller reading it to
// its end returns while the driver releases this process's device (0.14 s of exit; ef2/fold does)
static bool DETACH = false;
// --inputs-window=<atoms>: the atom inputs' attention window, 128 (biohub's, the default) or 0 for dense
static bool inputsWindowFlag(const char* f) {
  if (strncmp(f, "--inputs-window=", 16)) return false;
  const int w = atoi(f + 16);
  INPUTS_HALF_WINDOW = w > 0 ? w / 2 : 1 << 30;
  return true;
}
// cuBLAS loads each of its kernel families the first time one is asked for - 15-35 ms each with the queue stalled, ~80 ms of a
// cold fold's language model, trunk and sampler between them. A thread of its own asks for them (on handles and a stream of its
// own, 64 x 64 products of nothing) while this one uploads the weights; the fold waits for it before its first product.
inline std::thread warmCublas() {
  int dev = 0; CK(cudaGetDevice(&dev));
  return std::thread([dev] {
    if (cudaSetDevice(dev) != cudaSuccess) return;
    cudaStream_t st; if (cudaStreamCreate(&st) != cudaSuccess) return;
    half* xh = nullptr; float* xf = nullptr;
    if (cudaMalloc(&xh, 3 * 4096 * 2) != cudaSuccess || cudaMalloc(&xf, 3 * 4096 * 4) != cudaSuccess) return;
    cudaMemsetAsync(xh, 0, 3 * 4096 * 2, st); cudaMemsetAsync(xf, 0, 3 * 4096 * 4, st);
    cublasHandle_t h; cublasLtHandle_t lt;
    if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
      cublasSetStream(h, st);
      const float one = 1.f, zero = 0.f;
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one, xf, CUDA_R_32F, 64, xf + 4096, CUDA_R_32F, 64, &zero, xf + 8192, CUDA_R_32F, 64,
                   CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one, xf, 64, xf + 4096, 64, &zero, xf + 8192, 64);
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one, xh, CUDA_R_16F, 64, xh + 4096, CUDA_R_16F, 64, &zero, xf + 8192, CUDA_R_32F, 64,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      // (bfloat16: the language model's pair MLP, the triangle contraction - 38 ms of the cold language model by itself)
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one, xh, CUDA_R_16BF, 64, xh + 4096, CUDA_R_16BF, 64, &zero, xh + 8192, CUDA_R_16BF, 64,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one, xh, CUDA_R_16BF, 64, xh + 4096, CUDA_R_16BF, 64, &zero, xf + 8192, CUDA_R_32F, 64,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS) {
      for (int yHalf = 0; yHalf < 2; ++yHalf) {
        cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulPreference_t pref;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, 64, 64, 64); cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, 64, 64, 64);
        cublasLtMatrixLayoutCreate(&c, yHalf ? CUDA_R_16F : CUDA_R_32F, 64, 64, 64);
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t res[1]; int got = 0;
        const float one = 1.f, zero = 0.f;
        void* y = yHalf ? (void*)(xh + 8192) : (void*)(xf + 8192);
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, res, &got) == CUBLAS_STATUS_SUCCESS && got)
          cublasLtMatmul(lt, op, &one, xh, a, xh + 4096, b, &zero, y, c, y, c, &res[0].algo, nullptr, 0, st);
        cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
        cublasLtMatmulDescDestroy(op);
      }
    }
    cudaStreamSynchronize(st);
    if (lt) cublasLtDestroy(lt);
    cudaFree(xh); cudaFree(xf); cudaStreamDestroy(st);
  });
}

static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: ef2 <input dir> --weights=<dir> [--oracle=<dir>] [--out=fold.pdb] [--fast]\n"); return 1; }
  // the big-input paths when SHORT_PAIR_TIMES x the f32 pair does not fit the room (af3's common.cuh, shortPair)
  SHORT_PAIR_TIMES = 18;
  std::string weights, foldBundle, esmcBundle, oracle, out = "fold.pdb"; uint64_t seed = 0; SamplerSettings sampler; bool waitInput = false, waitForever = false, profile = false, stepsGiven = false; std::string warmShape, serveDir; int passes = 0; bool defaults = false;
  // the fast path is the default; --exact is the float32 path the oracles hold to 1e-6 (--fast is still accepted)
  { bool ex = false, fa = false;
    for (int i = 2; i < argc; ++i) { ex |= !strcmp(argv[i], "--exact"); fa |= !strcmp(argv[i], "--fast"); }
    if (ex && fa) { fprintf(stderr, "--fast and --exact are the two precisions: give one\n"); return 1; }
    FAST = !ex; }
  for (int i = 2; i < argc; ++i) {
    if (!strncmp(argv[i], "--weights=", 10)) weights = argv[i] + 10;
    else if (!strncmp(argv[i], "--fold-bundle=", 14)) foldBundle = argv[i] + 14;
    else if (!strncmp(argv[i], "--esmc-bundle=", 14)) esmcBundle = argv[i] + 14;
    else if (!strncmp(argv[i], "--oracle=", 9)) oracle = argv[i] + 9;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strcmp(argv[i], "--fast") || !strcmp(argv[i], "--exact")) {}   // (above)
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;     // start up while the input is still being exported
    else if (!strcmp(argv[i], "--wait-input=0")) waitInput = waitForever = true;   // ...with no timeout (the standalone mode: its own featuriser)
    else if (!strncmp(argv[i], "--warm=", 7)) warmShape = argv[i] + 7;    // T,A: fold a synthetic input of that size meanwhile
    else if (!strcmp(argv[i], "--profile")) profile = true;
    else if (!strcmp(argv[i], "--detach-output")) DETACH = true;
    else if (!strncmp(argv[i], "--frames=", 9)) FRAMES_DIR = argv[i] + 9;   // stream the trunk's contacts and the sampler's frames
    else if (!strncmp(argv[i], "--seed=", 7)) seed = strtoull(argv[i] + 7, nullptr, 10);
    else if (!strncmp(argv[i], "--steps=", 8)) { sampler.steps = atoi(argv[i] + 8); stepsGiven = true; }
    else if (!strcmp(argv[i], "--defaults")) defaults = true;         // biohub's fold(): 21 passes (RUN_DEFAULT_PASSES)
    else if (!strncmp(argv[i], "--passes=", 9)) {                     // the trunk's passes (the bundle's when absent)
      passes = atoi(argv[i] + 9);
      if (passes < 1) { fprintf(stderr, "--passes=N takes N >= 1\n"); return 1; }
    }
    else if (int r = samplerFlag(argv[i], sampler)) { if (r < 0) return 1; }                         // --schedule=, --update=, --no-churn (sampler.cuh)
    else if (!strncmp(argv[i], "--serve=", 8)) serveDir = argv[i] + 8;   // stay up, folding each job dropped there
    else if (inputsWindowFlag(argv[i])) {}                             // --inputs-window=128: biohub's (the default); 0: dense
    else if (msaDrawFlag(argv[i])) {}                                  // --msa-draw=slot|native (msa.cuh)
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }
  }
  if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
  // the float32 path held to an oracle holds the atom attention in float32 too (atoms.cuh's ATOM_BF16): the oracles are
  // oracle.py --float32-attention's, the module's one bf16 cast neutralised - with it left in, 6MRR's trunk is 6.5e-5
  // and its first denoiser call 1.1e-4 from the oracle, where in float32 both are 1e-6 (README, "Exactness")
  if (!FAST && !oracle.empty()) ATOM_BF16 = false;
  if (weights.empty() == (foldBundle.empty() || esmcBundle.empty())) {
    fprintf(stderr, "--weights=<dir> (LocalFold's tools/native-ref/ef2/export_weights.mjs), or --fold-bundle=<dir> and --esmc-bundle=<dir>\n");
    return 1;
  }
  auto tStart = std::chrono::steady_clock::now();
  // the weights: one exported file, or the two bundles read as they are (decoded on the device)
  M.hostOnly.insert("token_bonds");                   // (BONDS: its rows' bonded columns, built per fold)
  if (!weights.empty()) M.load(weights);
  else {
    // a folding model: an exported bundle, or af3-any-model's esmfold2/<name>.bin.zst (its shim beside it, <name>.lm.npz)
    // read as published through its generated walk (walks.inc, ef2/make_walk.py); the tower an exported bundle or the
    // blob lm/esmc.bin.zst, its int8 blocks resident either way
    if (std::string blob = findBlob(foldBundle); blob.empty()) M.loadBundle(foldBundle, "f");
    else {
      std::string base = blob.substr(blob.rfind('/') + 1);
      base.resize(base.size() - 8);
      // (af3-any-model's int8 form of a blob - <name>.int8.bin.zst, as the AF3 lineage's - holds the same records
      // quantised with a scale each, which the loader decodes on the device: the same walk)
      if (base.size() > 5 && !base.compare(base.size() - 5, 5, ".int8")) base.resize(base.size() - 5);
      // (ESMFold2.1's blobs are 2.0's records with a retrained confidence head, so they read through 2.0's walks)
      const std::vector<std::string>* walk = base == "esmfold2" || base == "esmfold2_1" ? &walk_esmfold2()
                                           : base == "esmfold2_fast" || base == "esmfold2_1_fast" ? &walk_esmfold2_fast() : nullptr;
      const bool small = base == "esmfold2_lm600m" || base == "esmfold2_lm300m";
      if (!walk && !small) {
        fprintf(stderr, "%s: no weight walk for %s (esmfold2, esmfold2_fast, esmfold2_1, esmfold2_1_fast, esmfold2_lm600m, esmfold2_lm300m)\n", foldBundle.c_str(), base.c_str());
        return 1;
      }
      M.loadBundle(foldBundle, "", [walk, small, base](const std::map<std::string, std::vector<long long>>& shapes) {
        return small ? walk_esmfold2_small(shapes, base == "esmfold2_lm600m") : *walk;
      });
    }
    M.loadBundle(esmcBundle, "c", nullptr, "", findBlob(esmcBundle).empty() ? "blocks/" : "esmc/blocks/");
  }
  const int weightSegs = (int)M.segs.size();
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  { void* ws; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(H, ws, 64 << 20)); }   // graph capture needs it
  struct Joined { std::thread t; ~Joined() { if (t.joinable()) t.join(); } } warmLibs;      // (joined on every way out)
  warmLibs.t = warmCublas();
  auto tCtx = std::chrono::steady_clock::now();
  if (defaults && passes == 0) passes = RUN_DEFAULT_PASSES;
  Opts o{argv[1], oracle, out, seed, sampler, profile, stepsGiven, passes};
  // The warm-up runs WHILE the weights go up (0.24 s for 2.9 GB, the GPU otherwise idle): its kernels
  // read a copy still arriving, so its answers are garbage, and everything derived from the weights
  // is forgotten after it. The warm fold needs only the shapes - it loads every kernel module and
  // cuBLAS plan. 6MRR's cold trunk is 128 ms against 39 warm.
  bool warming = !warmShape.empty();
  // ...and only while there is something to hide behind: an input already written (a sequence featurises in
  // milliseconds, beside ~200 ms of CUDA context) folds now, its own first fold doing what the warm-up would - the
  // warm-up's ~175 ms cost more than the cold kernels it saves (6MRR 0.78 -> 0.74 s command to structure, 5CAJ
  // 1.08 -> 1.01, 1TIM 1.56 -> 1.52, byte-identical). A search or a dictionary fetch still in flight keeps it
  if (warming && waitInput && serveDir.empty() && access((std::string(argv[1]) + "/model.idx").c_str(), R_OK) == 0) warming = false;
  for (int sgi = 0; sgi < weightSegs; ++sgi) { if (warming) M.uploadAsync(sgi); else M.upload(sgi); }
  if (warming) {
    int wt = 0, wa = 0;
    if (sscanf(warmShape.c_str(), "%d,%d", &wt, &wa) != 2 || wt < 1 || wa < 1) { fprintf(stderr, "--warm=T,A\n"); return 1; }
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
                      { "dc.", "dn." }, { "dc.", "atom." }, { "dtr.", "dn." }, { "dtr.", "atom." } };
  }
  // --fast: the f16 mirrors made now (the ESM-C tower's, the folding bundle's), and the tower's matrices'
  // f32 copy dropped from the device - 2.2 GB, read only through the mirror on this path
  size_t dropped = 0;
  if (FAST) {
    Wh("f/blocks/0/pairTransition/transition1");
    if (M.has("c/blocks/0/qkv/weights")) {           // (a resident tower has no float32 copy to drop)
      Wh("c/blocks/0/qkv/weights");
      dropped = compactWeights(M.at("c/blocks/0/qkv/weights").seg, towerHalf);
    }
  }
  if (profile) {          // (--profile: the start-up's times too)
    auto now = std::chrono::steady_clock::now();
    printf("tower f32 copies dropped: %.2f GB\n", dropped / 1e9);
    printf("context %.0f ms, weights up%s %.0f ms\n", std::chrono::duration<double, std::milli>(tCtx - tStart).count(),
           warming ? " and warm-up" : "", std::chrono::duration<double, std::milli>(now - tCtx).count());
  }
  if (!serveDir.empty()) {
    // (the input argument is unused: each job names its own) - the job's flags, a fold's own settings as a cold fold
    // takes them: --out, --seed, --steps, --passes, the sampler's, --frames, --inputs-window, --profile, and the
    // precision where it is the server's, each job from the server's own. 🔴 ANY OTHER FLAG IS REFUSED BY NAME: this
    // loop had no else, and a flag it did not know folded as though it were not there
    const int window0 = INPUTS_HALF_WINDOW; const std::string draw0 = EF2_MSA_DRAW;
    serveJobs(serveDir, "ef2", [&](const std::string& input, const std::vector<std::string>& flags) {
      Opts j = o; j.dir = input; j.out = "fold.pdb"; FRAMES_DIR.clear(); INPUTS_HALF_WINDOW = window0; EF2_MSA_DRAW = draw0;
      bool jobDefaults = false, jobPasses = false;
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) j.out = f.substr(6);
        else if (!f.compare(0, 7, "--seed=")) j.seed = strtoull(f.c_str() + 7, nullptr, 10);
        else if (!f.compare(0, 8, "--steps=")) { j.sampler.steps = atoi(f.c_str() + 8); j.stepsGiven = true; }
        else if (f == "--defaults") jobDefaults = true;
        else if (!f.compare(0, 9, "--passes=")) {
          jobPasses = true;
          j.passes = atoi(f.c_str() + 9);
          if (j.passes < 1) { fprintf(stderr, "--passes=N takes N >= 1\n"); return 1; }
        }
        else if (int r = samplerFlag(f.c_str(), j.sampler)) { if (r < 0) return 1; }
        else if (!f.compare(0, 9, "--frames=")) FRAMES_DIR = f.substr(9);
        else if (inputsWindowFlag(f.c_str())) {}
        else if (msaDrawFlag(f.c_str())) {}
        else if (f == "--profile") j.profile = true;
        else if (f == "--fast" || f == "--exact") {
          if ((f == "--exact") == FAST) {
            fprintf(stderr, "%s: this server folds on the %s path - start one with%s --exact for this fold\n", f.c_str(),
                    FAST ? "fast" : "float32 (--exact)", FAST ? "" : "out");
            return 1;
          }
        }
        else {
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --seed, --steps, "
                          "--passes, --defaults, --msa-draw, the sampler's, --frames, --inputs-window, --profile); the rest are the server's, given "
                          "when it starts\n", f.c_str());
          return 1;
        }
      }
      if (jobDefaults && !jobPasses) j.passes = RUN_DEFAULT_PASSES;
      if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
      int seg = (int)M.segs.size();
      M.load(input);
      int code = foldInput(j, false);
      CK(cudaStreamSynchronize(STREAM));
      forgetEntries(M.unload(seg));
      return code;
    });
    finish(0);
  }
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = std::string(argv[1]) + "/model.idx", failed = std::string(argv[1]) + "/model.failed";
    for (int k = 0; access(idx.c_str(), R_OK) != 0; ++k) {
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "ef2: the input's export failed\n"); return 1; }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
      usleep(1000);
    }
  }
  M.load(argv[1]);
  if (!oracle.empty()) M.load(oracle);
  printf("loaded in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count());
  if (warmLibs.t.joinable()) warmLibs.t.join();
  int rc = foldInput(o, false);
  if (DETACH && rc == 0) { printf("ef2: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  finish(rc);
}

// `esmfold2 --job=<job.json> --out=<pdb>` (any first argument that is a flag): the whole protocol in this one process -
// the weights fetched, the input featurised in-process while the device starts, the fold (cpp/featurise/standalone.h);
// `esmfold2 <featurised dir> ...` and `esmfold2 - --serve=<dir>` as before
int main(int argc, char** argv) {
  processSettings(argc, argv);      // (the process's own flags, out of argv - before the ranks fork: common.cuh)
  {
    const int world = mg::gpusArg(argc, argv);   // --gpus=N|all: the trunk across several GPUs (before any CUDA call)
    if (world > 1)
      for (int i = 1; i < argc; ++i)
        if (!strncmp(argv[i], "--serve", 7) || !strncmp(argv[i], "--warm", 6) || !strncmp(argv[i], "--frames", 8)) {
          fprintf(stderr, "several GPUs fold one job at a time: no %s\n", argv[i]); return 1;
        }
    mg::launch(world);
  }
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("ef2", argc, argv, foldMain);
  return foldMain(argc, argv);
}
