#ifndef LF_KSHARD
#define LF_KSHARD 0           // (af3/src/kshard.h: the heavy kernels compile in kshardN_tu.cu)
#endif
#if defined(__CUDA_ARCH__) && LF_KSHARD == 0
// Nothing for the device compiler: every kernel launched here stands in kshard1..6_tu.cu or sae_tu.cu.
#else
#define LF_ZERO_PART 6        // (af3/src/kshard.h: the kernels of part 0 compile in kshard6_tu.cu)
#ifndef LF_PLM_MAIN_TU
#define LF_PLM_MAIN_TU 1
#endif
// Standalone protein language models (ESM-C, ESM2, ESM3 Small Open), masked predictions and ESM-C SAEs.
#include "../../af3/src/kshard.h"
// PLM (ESM-C, ESM2, ESM3) uses D=64 only (no D=48 token attention) and flashGrid2RRun/flashGridHalfRun on Hopper (no flash90 grid).
#ifndef LF_NO_TOK48
#define LF_NO_TOK48 1
#endif
#ifndef LF_NO_FLASH90
#define LF_NO_FLASH90 1
#endif
#include "../esmc.cuh"
#if LF_PLM_ESMC_SLAB_DIRECT
#include <chrono>
#endif
#include "../esm2.cuh"
// Part 6 owns the LF_OWN(0) kernels in these headers (sae_tu.cu owns the SAE/CUB kernels).
// Keep the callers when inferring the forms from a full part.
#if !LF_KSHARD_EXPLICIT || LF_KSHARD == 0 || LF_KSHARD == 6
#include "../esm3_input.cuh"
#include "../masked.cuh"
#endif
#if !LF_KSHARD_EXPLICIT || LF_KSHARD == 0
#include "../sae.cuh"
#include "../../cpp/featurise/fetch.h"
#include <fstream>

static const std::string ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO";

struct Record { std::string name, sequence; };

// FASTA: '>' headers (a record's name is the header's first word), sequences over any number of lines
static std::vector<Record> readFasta(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<Record> records;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '>') {
      std::string name = line.substr(1);
      name = name.substr(0, name.find_first_of(" \t"));
      if (name.empty()) throw std::runtime_error(path + ": a record with no name");
      records.push_back({name, ""});
    } else {
      if (records.empty()) throw std::runtime_error(path + ": sequence before the first '>' header");
      for (char c : line) if (c != ' ' && c != '\t') records.back().sequence += c;
    }
  }
  if (records.empty()) throw std::runtime_error(path + ": no records");
  return records;
}

static void checkSequence(const std::string& name, const std::string& sequence) {
  if (sequence.empty()) throw std::runtime_error(name + ": empty sequence");
  if (sequence.find_first_not_of(ALPHABET) != std::string::npos)
    throw std::runtime_error(name + ": expected a single protein chain, standard uppercase letters or X/B/U/Z/O");
  if (sequence.size() > 65534) throw std::runtime_error(name + ": longer than 65534 residues");
}

// Resolve negative indices before checking for duplicates. Both towers visit states in increasing order.
static std::vector<int> parseLayers(const std::string& arg, const std::string& model, int layers) {
  if (arg.empty()) return {layers};
  std::vector<int> wanted;
  for (size_t at = 0; ; ) {
    size_t end = arg.find(',', at), used = 0;
    std::string token = arg.substr(at, end - at);
    int k = 0;
    try { k = std::stoi(token, &used); } catch (const std::exception&) { used = 0; }
    if (!used || used != token.size()) throw std::runtime_error("--layer expects comma-separated integers");
    if (k < 0) k += layers + 1;
    if (k < 0 || k > layers)
      throw std::runtime_error(model + " has states 0.." + std::to_string(layers) + " (or -1..-" + std::to_string(layers + 1) +
                               "), not --layer=" + token);
    if (std::find(wanted.begin(), wanted.end(), k) != wanted.end())
      throw std::runtime_error("duplicate layer " + std::to_string(k));
    wanted.push_back(k);
    if (end == std::string::npos) break;
    at = end + 1;
  }
  std::sort(wanted.begin(), wanted.end());
  return wanted;
}

// Integer counterpart of openNpy for FASTA offsets and SAE feature IDs.
static FILE* openIntegerNpy(const std::string& path, const std::string& dtype, size_t rows, int cols = 0) {
  std::string shape = std::to_string(rows) + "," + (cols ? " " + std::to_string(cols) : "");
  std::string header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (" + shape + "), }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  FILE* f = openOut(path, "wb");
  fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  uint16_t len = (uint16_t)header.size(); fwrite(&len, 2, 1, f);
  fwrite(header.data(), 1, header.size(), f);
  return f;
}

static void writeOffsets(const std::string& path, const std::vector<int64_t>& offsets) {
  FILE* f = openIntegerNpy(path, "<i8", offsets.size());  // float32 is exact only to 2^24 residues
  fwrite(offsets.data(), sizeof(int64_t), offsets.size(), f);
  closeNpy(f, path);
}

// Only the tower is captured. The caller updates IDs and downloads a fresh
// result for each record. Scratch addresses stay valid until the length changes.
struct EsmcReplay {
  cudaGraphExec_t exec = nullptr;
  const float* output = nullptr;
  float* earlier = nullptr;
  size_t length = 0, consecutive = 0;
#if LF_PLM_MASKED_OPT
  int copies = 0;
  bool maskedMode = false;
#endif

  EsmcReplay() = default;
  EsmcReplay(const EsmcReplay&) = delete;
  EsmcReplay& operator=(const EsmcReplay&) = delete;
  ~EsmcReplay() { reset(); }

  void releaseCopies() {
    if (earlier) releaseScratch({"plm.layers"});
    earlier = nullptr;
  }

  void reset(size_t next = 0
#if LF_PLM_MASKED_OPT
             , int nextCopies = 0, bool nextMasked = false
#endif
             ) {
    if (exec) CK(cudaGraphExecDestroy(exec));
    exec = nullptr;
    output = nullptr;
    releaseCopies();
    length = next;
    consecutive = 0;
#if LF_PLM_MASKED_OPT
    copies = nextCopies;
    maskedMode = nextMasked;
#endif
  }

  template<class Forward> void capture(Forward forward, size_t extra) {
    if (extra) {
      earlier = scratch<float>("plm.layers", extra, false);
      if (!earlier) {
        fprintf(stderr, "cf-plm: insufficient memory for layer copies, running eagerly for this length\n");
        return;
      }
    }
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    forward();
    CK(cudaStreamEndCapture(STREAM, &graph));
    cudaError_t made = cudaGraphInstantiate(&exec, graph, 0);
    CK(cudaGraphDestroy(graph));
    if (made == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      exec = nullptr;
      releaseCopies();
      fprintf(stderr, "cf-plm: insufficient memory for the CUDA graph, running eagerly for this length\n");
      return;
    }
    CK(made);
    fprintf(stderr, "cf-plm: replaying ESM-C CUDA graph for %zu residues\n", length);
  }
};

static const char* USAGE =
  "cf-plm --model=esm2-3b|esmc-300m|esmc-600m|esmc-6b (--sequence=SEQ | --fasta=FILE) [--out=PREFIX]\n"
  "       [--layer=K[,K...]] [--weights=DIR | --weights-dir=DIR] [--no-fp8]\n"
  "       [--sae=DIR [--sae-normalize] | --masked-log-probs=FILE] [--graph]\n"
  "cf-plm --model=esm3-small (--sequence=SEQ | --input=FILE.json) [--out=PREFIX]\n"
  "       [--weights=DIR | --weights-dir=DIR]\n"
  "  --layer     state after K blocks (0 for the embedding, -1 for the final normalized state by default)\n"
  "              Give --layer once. Indices must be distinct after resolving negative values.\n"
  "              One layer writes PREFIX_embeddings.npy. A list runs through the deepest requested layer\n"
  "              once and writes PREFIX_layer_K_embeddings.npy per layer using the nonnegative index K.\n"
  "  --sequence  one protein chain, one float32 row per residue\n"
  "  --sae=DIR   Biohub ESM-C snapshot, one layer, no --graph. Give --layer if several are available.\n"
  "              Also writes PREFIX_sae_ids.npy, PREFIX_sae_values.npy and PREFIX_sae.json.\n"
  "  --sae-normalize  apply feature max and IDF after top-k selection\n"
  "  --masked-log-probs=FILE  use a local F32 safetensors LM head. Mask each residue in turn and write\n"
  "              PREFIX_masked_log_probs.npy instead of embeddings (ESM-C or ESM2, no --layer or --sae).\n"
  "  --graph     replay the ESM-C tower for consecutive equal-length FASTA records or masked positions\n"
#if LF_PLM_ESMC_SLAB_DIRECT
  "  --batch-tokens=T     opt-in file-order RowSlab packing for ESM-C FASTA (0 = off)\n"
  "  --direct-load        stream int8 ESM-C weights straight into FP8 arena\n"
  "  --direct-stage-mb=N  device staging buffer size for --direct-load (32..512, default 128)\n"
  "  --stats              print timing and free-VRAM stats to stderr\n"
#endif
  "  --fasta     chains in file order, weights loaded once. All layers share PREFIX_offsets.npy (int64, each\n"
  "              record's first row and then the total) and PREFIX_ids.txt (each header's first word)\n";

#ifndef LF_PLM_ESM2_GROUP
#define LF_PLM_ESM2_GROUP 8
#endif
// Share each int8 expansion across a short run of equal-length records. Bound all per-row scratch
// to 1024 wrapped tokens. Leave room for the largest half matrix and one chain's attention scores.
static int esm2Group(const std::vector<Record>& records, size_t first, int width) {
  const size_t n = records[first].sequence.size(), rows = n + 2;
  int chains = 1;
  while (chains < LF_PLM_ESM2_GROUP && first + chains < records.size() && (chains + 1) * rows <= 1024 &&
         records[first + chains].sequence.size() == n) ++chains;
  if (chains > 1) {
    // x, xn, qkv, ctx, h and output (11C floats), xh (4C halves), ids and rotation table.
    const size_t scratchBytes = chains * rows * (13 * width + 65) * sizeof(float);
    if (!esm2::groupRoom(scratchBytes + 4 * width * width * sizeof(__half) + (width / 64) * rows * rows * sizeof(float))) return 1;
  }
  return chains;
}

// Bound extra scratch to 1024 wrapped tokens. Balance the groups to avoid
// padding all the way to a full batch for the last few positions.
static int maskedGroup(int n) {
  const int limit = FAST ? std::max(1, 1024 / (n + 2)) : 1;
  const int batches = (n + limit - 1) / limit;
  return (n + batches - 1) / batches;
}

#if (LF_PLM_MASKED_OPT & 1)
// M3a: Plan adaptive masked batch copy count (4096..8192 wrapped tokens) BEFORE allocating plm.ids,
// avoiding groupRoom() scratch release UAF and keeping EsmcReplay synchronized to (n, copies).
static int planMaskedCopies(int n, bool esm2Model, int C, int ffn, bool graph) {
  if (!FAST || n <= 1) return 1;
  const int N = n + 2;
  const int budgets[] = {8192, 4096, 2048, 1024};
  for (int bTok : budgets) {
    const int limit = std::min(n, std::max(1, bTok / N));
    const int batches = (n + limit - 1) / limit;
    const int copies = (n + batches - 1) / batches;
    if (copies <= 1) continue;
    const size_t R = (size_t)copies * N;
    if (esm2Model) {
      const size_t scratchBytes = R * (size_t)(13 * C + 65) * sizeof(float) + (size_t)n * C * sizeof(float);
      const size_t extra = (size_t)4 * C * C * sizeof(__half) + (size_t)(C / 64) * N * N * sizeof(float);
      if (esm2::groupRoom(scratchBytes + extra)) return copies;
    } else {
      if (!esmcChainFlashReady(R, C / 64, C)) continue;
      // Conservative ESM-C scratch estimate: x, qkv, qkvg(half), fp8out/h + graph headroom.
      const size_t perRowF = (size_t)(6 * C + 2 * ffn + 64) * sizeof(float);
      const size_t need = R * perRowF + (size_t)n * C * sizeof(float) + (graph ? ((size_t)256 << 20) : 0);
      if (roomFor(need, {"plm.masked.ids", "plm.masked.pos", "plm.masked.wt", "plm.masked.mpos", "plm.chain",
                         "esmc.x", "esmc.qkv", "esmc.qkvg", "esmc.fp8out", "esmc.h", "esmc.rope",
                         "esmc.x8", "esmc.x8scale", "esmc.x8scale2", "esmc.ctxh", "esmc.last"})) {
        return copies;
      }
    }
  }
  return 1;
}
#endif

// Keep each masked copy independent. Gather just the diagonal rows on device
// and apply the head once per record, outside any tower graph.
static void writeMasked(const masked::Head& head, const int* tokens, int n, const esm2::Tower& t, int ffn, int layers,
                        bool graph, EsmcReplay& replay, FILE* file
#if (LF_PLM_MASKED_OPT & 1)
                        , int plannedCopies = 0
#endif
                        ) {
  const int C = head.width, N = n + 2;
  const bool esm2Model = t.layers != 0;
#if (LF_PLM_MASKED_OPT & 1)
  int copies = plannedCopies > 0 ? plannedCopies : maskedGroup(n);
#else
  int copies = maskedGroup(n);
#endif
  // External runs require segmented attention. Fall back to one copy when it cannot launch.
  if (!esm2Model && copies > 1 && !esmcChainFlashReady(copies * N, C / 64, C)) copies = 1;
#if LF_PLM_MASKED_OPT
  if (graph && (replay.length != (size_t)n || replay.copies != copies || !replay.maskedMode)) {
    replay.reset((size_t)n, copies, true);
  }
#endif
  std::vector<EsmcChainBatch> runs;
  if (!esm2Model && copies > 1) runs.push_back({0, N, (size_t)copies});
#if (LF_PLM_MASKED_OPT & 2)
  const bool m3c = copies > 1 && layers >= 2 &&
                   (esm2Model ? (C == t.heads * 64) : (C == (C / 64) * 64)) &&
#if LF_ESMC_ASVD
                   esm2Model &&
#endif
                   !(esm2Model && (!PLM_ESM2_OPT || LF_ESM2_FP8_ENABLED));
  int* wtCompact = m3c ? esm2::cacheScratch<int>("plm.masked.wt", N + 1) : nullptr;
  int* maskPos = m3c ? esm2::cacheScratch<int>("plm.masked.mpos", copies) : nullptr;
  if (m3c) masked_m3c::buildWtMaskIdsK<<<blocks(N + 1), 256, 0, STREAM>>>(tokens, wtCompact, N);
  int* positions = runs.empty() ? nullptr : scratch<int>("plm.masked.pos", copies * N);
  if (m3c && !runs.empty()) masked_m3c::fillWrappedPosK<<<blocks(copies * N), 256, 0, STREAM>>>(positions, N, copies);
  masked_m3c::CollapsePlan plan{wtCompact, maskPos, N, copies};
#else
  constexpr bool m3c = false;
  int* positions = runs.empty() ? nullptr : scratch<int>("plm.masked.pos", copies * N);
#endif
  int* ids = esm2::cacheScratch<int>("plm.masked.ids", copies * N);
  float* states = esm2::cacheScratch<float>("plm.masked.states", (size_t)n * C);
  float* last = esm2Model ? esm2::cacheScratch<float>("plm.last", m3c ? (size_t)copies * C : (size_t)copies * n * C) : nullptr;
  int* chain = esm2Model ? nullptr : scratch<int>("plm.chain", copies * N);
  if (chain) CK(cudaMemsetAsync(chain, 0, copies * N * sizeof(int), STREAM));
  Esmc e{copies * N, C, C/64, ffn, layers, 0, (float)sqrt(layers/36.)};
  for (int first = 0; first < n; first += copies) {
#if (LF_PLM_MASKED_OPT & 2)
    if (m3c) {
      masked_m3c::fillMaskPosK<<<blocks(copies), 256, 0, STREAM>>>(maskPos, N, first, copies);
    } else {
      masked::maskK<<<blocks(copies * N), 256, 0, STREAM>>>(tokens, ids, N, first, copies, positions);
    }
#else
    masked::maskK<<<blocks(copies * N), 256, 0, STREAM>>>(tokens, ids, N, first, copies, positions);
#endif
    if (esm2Model) {
#if (LF_PLM_MASKED_OPT & 2)
      esm2::embedChain(t, ids, n, last, -1, {}, copies, /*oneMask=*/true, m3c ? wtCompact : nullptr, m3c ? maskPos : nullptr);
#else
      esm2::embedChain(t, ids, n, last, -1, {}, copies, /*oneMask=*/true);
#endif
    } else {
      auto forward = [&] {
#if (LF_PLM_MASKED_OPT & 2)
        esmcTower(e, ids, chain, [&](int k, const float* x) {
          if (k == layers) replay.output = m3c ? x : (x + C);
        }, nullptr, nullptr, nullptr, -1, /*singleChain=*/true, /*matchFold=*/true, positions, &runs, m3c ? &plan : nullptr);
#else
        esmcTower(e, ids, chain, [&](int k, const float* x) {
          if (k == layers) replay.output = x + C;
        }, nullptr, nullptr, nullptr, -1, /*singleChain=*/true, /*matchFold=*/true, positions, &runs);
#endif
      };
      if (graph && ++replay.consecutive == 2) replay.capture(forward, 0);
      if (replay.exec) CK(cudaGraphLaunch(replay.exec, STREAM));
      else forward();
    }
    const int liveCopies = std::min(copies, n - first);
    const float* x = esm2Model ? last : replay.output;
#if (LF_PLM_MASKED_OPT & 2)
    if (m3c) {
      CK(cudaMemcpyAsync(states + (size_t)first * C, x, (size_t)liveCopies * C * sizeof(float),
                         cudaMemcpyDeviceToDevice, STREAM));
      continue;
    }
#endif
    // ESM2 strips BOS and EOS. ESM-C returns a wrapped row for every token.
    size_t pitch = (esm2Model ? n + 1 : N + 1) * (size_t)C * sizeof(float);
    CK(cudaMemcpy2DAsync(states + (size_t)first * C, C * sizeof(float), x + (size_t)first * C, pitch,
                         C * sizeof(float), liveCopies, cudaMemcpyDeviceToDevice, STREAM));
  }
  head.write(states, n, file);
}

static int run(int argc, char** argv) {
  processSettings(argc, argv);
  bool graph = false, normalize = false;
  bool exact = false;   // --f32: the float32 reference path (processSettings turns --exact into it and drops --fast)
#if LF_PLM_ESMC_SLAB_DIRECT
  int batchTokens = 0;
  bool directLoadOn = false;
  size_t directStageMb = LF_PLM_DIRECT_STAGE_MB;
  bool statsOn = false;
#endif
  std::string model, input, sequence, fasta, bundle, home, out = "plm", layerArg, saeDir, headFile;
#if LF_ESMC_DAC
  esmc_dac::config() = {};
#endif
#if LF_ESMC_ASVD
  std::string asvdPath;
#endif
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") { fputs(USAGE, stdout); return 0; }
    if (!a.find("--model=")) model = a.substr(8);
    else if (!a.find("--input=")) input = a.substr(8);
    else if (!a.find("--sequence=")) sequence = a.substr(11);
    else if (!a.find("--fasta=")) fasta = a.substr(8);
    else if (!a.find("--layer=")) {
      if (!layerArg.empty() || a.size() == 8) throw std::runtime_error("give --layer once with one or more integers");
      layerArg = a.substr(8);
    } else if (!a.find("--weights=")) {                        // (--bundle=, its old name, rewritten by processSettings)
      // (blank is not "absent": it would fetch and read the default checkpoint without a word)
      if (a.size() == 10) throw std::runtime_error("--weights= names no directory");
      bundle = a.substr(10);
    } else if (!a.find("--weights-dir=")) {
      if (a.size() == 14) throw std::runtime_error("--weights-dir= names no directory");
      home = a.substr(14);
    }
    else if (!a.find("--out=")) out = a.substr(6);
    else if (!a.find("--sae=")) {
      if (!saeDir.empty() || a.size() == 6) throw std::runtime_error("give --sae=DIR once with a snapshot directory");
      saeDir = a.substr(6);
    } else if (!a.find("--masked-log-probs=")) {
      if (!headFile.empty() || a.size() == 19) throw std::runtime_error("give --masked-log-probs=FILE once with an LM head");
      headFile = a.substr(19);
    } else if (a == "--sae-normalize") normalize = true;
    else if (a == "--graph") graph = true;
#if LF_PLM_ESMC_SLAB_DIRECT
    else if (!a.find("--batch-tokens=")) {
      size_t used = 0;
      // stoi THROWS on "abc", on "" and on a value past int; uncaught, main's
      // handler prints what() - "stoi" - and the sentence below is never
      // reached.  --layer does this already at the top of this file.
      try { batchTokens = std::stoi(a.substr(15), &used); }
      catch (const std::exception&) { used = 0; }
      if (!used || used != a.size() - 15 || batchTokens < 0)
        throw std::runtime_error("--batch-tokens expects a non-negative integer");
    }
    else if (a == "--direct-load") directLoadOn = true;
    else if (!a.find("--direct-stage-mb=")) {
      size_t used = 0;
      int mb = 0;
      try { mb = std::stoi(a.substr(18), &used); }
      catch (const std::exception&) { used = 0; }
      if (!used || used != a.size() - 18 || mb < 32 || mb > 512)
        throw std::runtime_error("--direct-stage-mb expects an integer in [32, 512]");
      directStageMb = (size_t)mb;
    }
    else if (a == "--stats") statsOn = true;
#endif
    else if (a == "--f32") exact = true;
#if LF_ESMC_DAC
    else if (!a.find("--dac-")) {
      if (!esmc_dac::option(a.c_str())) throw std::runtime_error("invalid DAC option " + a);
    }
#endif
#if LF_ESMC_ASVD
    else if (!a.find("--asvd=")) {
      if (a.size() == 7) throw std::runtime_error(std::string("--asvd requires a path\n") + USAGE);
      asvdPath = a.substr(7);
    }
#endif
    else throw std::runtime_error("unknown option: " + a + "\n" + USAGE);
  }
  const bool esm2Model = model == "esm2-3b";
  const bool small = model == "esmc-300m", medium = model == "esmc-600m";
  const bool esmcModel = small || medium || model == "esmc-6b";
#if LF_ESMC_DAC
  if (!esmcModel && (esmc_dac::config().enabled() || esmc_dac::config().upto >= 0))
    throw std::runtime_error("--dac-* requires ESM-C");
#endif
  if (normalize && saeDir.empty()) throw std::runtime_error("--sae-normalize requires --sae=DIR");
  if (!saeDir.empty() && (!esmcModel || graph))
    throw std::runtime_error("--sae requires ESM-C without --graph");
  if (!headFile.empty() && ((!esmcModel && !esm2Model) || !saeDir.empty() || !layerArg.empty()))
    throw std::runtime_error("--masked-log-probs requires ESM-C or ESM2 without --sae or --layer");
#if LF_PLM_ESMC_SLAB_DIRECT
  if (!headFile.empty() && (batchTokens > 0 || statsOn))
    throw std::runtime_error("--masked-log-probs does not support --batch-tokens or --stats");
#endif
  if (graph && (!esmcModel || (fasta.empty() && headFile.empty())))
    throw std::runtime_error("--graph requires ESM-C with --fasta or --masked-log-probs");
  if (!home.empty() && !bundle.empty()) throw std::runtime_error("--weights= names the weights, --weights-dir= where they are fetched: give one");
  if (model == "esm3-small") {
    if (!fasta.empty() || !layerArg.empty() || sequence.empty() == input.empty() || out.empty())
      throw std::runtime_error(std::string("ESM3 requires one sequence or JSON input and exports the final layer only\n") + USAGE);
    // af3-any-model's int8 ESM3 (lm/esm3.int8.bin.zst), fetched; --weights= names another (the float lm/esm3.bin.zst)
    if (bundle.empty()) bundle = lf::fetch::blob(home.empty() ? lf::fetch::home() : home, "esm3");
    return esm3forward::embeddings(sequence, input, bundle, out, !exact);
  }
  if (!input.empty()) throw std::runtime_error("--input requires esm3-small");
  if ((!esm2Model && !esmcModel) || sequence.empty() == fasta.empty() || out.empty())
    throw std::runtime_error(std::string("--model and one of --sequence or --fasta are required\n") + USAGE);
  if (!bundle.empty() && lf::isFloat32Export(bundle))
    throw std::runtime_error("--weights=" + bundle + " is a float32 export: cf-plm reads af3-any-model's checkpoint");
  const bool batch = !fasta.empty();
  std::vector<Record> records = batch ? readFasta(fasta) : std::vector<Record>{{"sequence", sequence}};
  for (auto& r : records) checkSequence(r.name, r.sequence);   // (every record, before any weights are fetched)
  const int width = small ? 960 : medium ? 1152 : 2560;
  const int layers = esm2Model ? 36 : small ? 30 : medium ? 36 : 80;
  auto wanted = parseLayers(layerArg, model, layers);
  std::unique_ptr<masked::Head> head;
  if (!headFile.empty()) head = std::make_unique<masked::Head>(headFile, width, esm2Model);
  std::unique_ptr<sae::Encoder> encoder;
  if (!saeDir.empty()) {
    if (wanted.size() != 1) throw std::runtime_error("--sae accepts only one --layer index");
    encoder = std::make_unique<sae::Encoder>(saeDir, width, layers, layerArg.empty() ? -1 : wanted.front());
    wanted.front() = encoder->layer;
  }
  const std::string metadataPath = out + "_sae.json";
  if (batch && !encoder && std::filesystem::exists(metadataPath))
    throw std::runtime_error("replacing FASTA IDs and offsets would leave stale " + metadataPath + ". Use a different --out prefix");
  const int layer = wanted.back();
  if (bundle.empty()) {
    if (home.empty()) home = lf::fetch::home();
    // af3-any-model's int8 towers, all four (the page's int3 ESM-C bundles are 0.38 relRMS from the float model)
    bundle = lf::fetch::blob(home, esm2Model ? "esm2" : small ? "esmc_300m" : medium ? "esmc_600m" : "esmc");
  }
  FAST = !exact;
#if LF_ESMC_DAC
  if (esmc_dac::config().enabled() || esmc_dac::config().upto >= 0) {
#if LF_ESMC_ASVD
    const bool dacAsvd = !asvdPath.empty();
#else
    const bool dacAsvd = false;
#endif
    if (const char* error = esmc_dac::check(FAST && !towerFp8Possible(), dacAsvd, graph))
      throw std::runtime_error(error);
  }
#endif
  if (esm2Model) M.loadBundle(bundle, "e", nullptr, "esm2/blocks/");
  else M.loadBundle(bundle, "c", nullptr, "esmc/blocks/");
#if LF_ESMC_ASVD
  if (!asvdPath.empty()) {
    if (esm2Model || !FAST) throw std::runtime_error("--asvd requires ESM-C on the fast fp16 path (incompatible with --f32 / esm2)");
    if (towerFp8Possible()) throw std::runtime_error("--asvd requires --no-fp8 on FP8-capable GPUs (TOWER_FP8 path bypasses half projections)");
    if (!esmc_asvd::load(asvdPath)) throw std::runtime_error("--asvd failed to load bundle: " + asvdPath);
  }
#endif
  if (esm2Model) {
    auto t = esm2::tower();
    if (t.C != width || t.layers != 36 || t.ffn != 10240) throw std::runtime_error("expected Chai-1's ESM2 3B bundle");
  } else if (!M.has(towerKey("final_norm/scale")) || lenW(towerKey("final_norm/scale")) != (size_t)width ||
             !M.has(towerKey("blocks/" + std::to_string(layers - 1) + "/attn_norm/scale")))
    throw std::runtime_error("ESM-C weights and model disagree");
  if (head && lenW(esm2Model ? "e/esm2/embed/weights" : towerKey("embed/weights")) < (size_t)33 * width)
    throw std::runtime_error("missing mask token in tower embeddings");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  void* workspace; CK(cudaMalloc(&workspace, 64 << 20)); CB(cublasSetWorkspace(H, workspace, 64 << 20));
  const bool streamTower = esmcModel && (encoder || head);
#if LF_PLM_ESMC_SLAB_DIRECT
  size_t free0 = 0, total0 = 0;
  if (statsOn) CK(cudaMemGetInfo(&free0, &total0));
  size_t minFree = free0;
  if (statsOn) plmMinFreeBytes() = free0;
  auto sampleMem = [&] {
    if (!statsOn) return;
    plmSampleFreeBytes();
    if (plmMinFreeBytes() < minFree) minFree = plmMinFreeBytes();
  };
  double loadMs = 0.0;
  auto tLoad0 = std::chrono::steady_clock::now();
  bool usedDirectLoad = false;
  if (!esm2Model && !exact && directLoadOn && layer > 0 && M.has(towerKey("blocks/0/fc2/weights"))) {
    const auto& eFc2 = M.at(towerKey("blocks/0/fc2/weights"));
    int ffnPre = (eFc2.kind == 'q' && M.segs.size() == 1) ? (int)M.segs[0].residentRecs[eFc2.rec].b.rows : (int)M.meta(towerKey("blocks/0/fc2/weights") + "#0");
    usedDirectLoad = sae::directLoadEsmcTower(layer, layers, width, ffnPre, directStageMb);
    sampleMem();
  }
  if (!usedDirectLoad && (!streamTower || !sae::uploadTower(layer)))
    for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  if (statsOn) {
    CK(cudaStreamSynchronize(STREAM));
    loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tLoad0).count();
  }
  sampleMem();
#else
  if (!streamTower || !sae::uploadTower(layer))
    for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
#endif
  if (head) head->upload();
  int ffn = 0;
  if (!esm2Model) {
    CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    ffn = (int)dimOf(towerKey("blocks/0/fc2/weights"), 0);
  }
  std::vector<int64_t> offsets{0};
  for (auto& r : records) offsets.push_back(offsets.back() + (int64_t)r.sequence.size());
  auto outputPath = [&](int k) {
    if (head) return out + "_masked_log_probs.npy";
    return out + (wanted.size() == 1 ? "" : "_layer_" + std::to_string(k)) + "_embeddings.npy";
  };
  std::vector<FILE*> files(layers + 1);
  // Invalidate any previous codebook identity before overwriting this prefix's SAE outputs.
  FILE* metadata = encoder ? openOut(metadataPath, "wb") : nullptr;
  for (int k : wanted) files[k] = openNpy(outputPath(k), {(size_t)offsets.back(), (size_t)(head ? head->vocab : width)});
  const std::string idsPath = out + "_sae_ids.npy", valuesPath = out + "_sae_values.npy";
  FILE* featureIds = encoder ? openIntegerNpy(idsPath, "<i4", offsets.back(), encoder->k) : nullptr;
  FILE* featureValues = encoder ? openNpy(valuesPath, {(size_t)offsets.back(), (size_t)encoder->k}) : nullptr;
  const esm2::Tower esm2T = esm2Model ? esm2::tower() : esm2::Tower{};
  size_t maxLen = 0;
  for (auto& r : records) maxLen = std::max(maxLen, r.sequence.size());
  struct PinnedGuard {
    float* p = nullptr;
    ~PinnedGuard() { if (p) lfFreeHost(p); }
  } hostOutGuard;
  if (!head && (PLM_ESM2_OPT != 0 || PLM_ESMC_OPT != 0) && records.size() > 1 && maxLen > 0) {
    if (cudaHostAlloc(&hostOutGuard.p, maxLen * (size_t)width * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      hostOutGuard.p = nullptr;
    }
  }
  float* hostOut = hostOutGuard.p;
  EsmcReplay replay;
  esm2::PersistW16Scope weightCache(esm2Model);
#if LF_PLM_ESMC_SLAB_DIRECT
  const int slabHeads = width / 64;
  const bool fp8SlabOk = batchTokens > 0 && !esm2Model && !exact && !encoder && !head && !graph && !proc().noFp8 &&
                         (width == 960 || width == 1152 || width == 2560) &&
                         towerFp8Possible() &&
                         towerFp8Decide(layers, width, ffn, layer < layers ? layer : -1) &&
                         TOWER_FP8 == 1;
  const bool useSlab = fp8SlabOk &&
                       esmcChainFlashReady((size_t)batchTokens, slabHeads, width);
  double computeMs = 0.0, ioMs = 0.0;
  int slabCount = 0, soloCount = 0;
  struct EventGuard {
    cudaEvent_t e = nullptr;
    ~EventGuard() { if (e) cudaEventDestroy(e); }
  } evSGuard, evEGuard;
  if (statsOn) {
    CK(cudaEventCreate(&evSGuard.e));
    CK(cudaEventCreate(&evEGuard.e));
  }
  cudaEvent_t evS = evSGuard.e, evE = evEGuard.e;
  auto runEsmcSolo = [&](size_t idx) {
    auto& r = records[idx];
    const int n = (int)r.sequence.size();
    if (graph && replay.length != r.sequence.size()) replay.reset(r.sequence.size());
    std::vector<int> tokens;
    tokens.reserve(n + 2);
    tokens.push_back(0);
    for (char c : r.sequence) tokens.push_back(4 + (int)ALPHABET.find(c));
    tokens.push_back(2);
    int* ids = esm2::cacheScratch<int>("plm.ids", tokens.size());
    CK(cudaMemcpyAsync(ids, tokens.data(), tokens.size()*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    const size_t count = (size_t)n * width;
    bool statsActive = false;
    auto save = [&](int k, const float* x) {
      if (statsActive) {
        CK(cudaEventRecord(evE, STREAM));
        CK(cudaEventSynchronize(evE));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, evS, evE));
        computeMs += ms;
      }
      auto t0 = std::chrono::steady_clock::now();
      if (hostOut) {
        CK(cudaMemcpyAsync(hostOut, x, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
        fwrite(hostOut, sizeof(float), count, files[k]);
      } else {
        auto rows = download(x, count);
        fwrite(rows.data(), sizeof(float), rows.size(), files[k]);
      }
      if (statsOn) ioMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (statsActive) CK(cudaEventRecord(evS, STREAM));
    };
    size_t slot = 0;
    auto earlier = [&](int k, const float* x) {
      if (!files[k]) return;
      if (replay.earlier)
        CK(cudaMemcpyAsync(replay.earlier + slot++ * count, x, count * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      else save(k, x);
    };
    Esmc e{n + 2, width, width/64, ffn, layers, 0, (float)sqrt(layers/36.)};
    int* chain = scratch<int>("plm.chain", n + 2);
    CK(cudaMemsetAsync(chain, 0, tokens.size()*sizeof(int), STREAM));
    auto forward = [&] {
      esmcTower(e, ids, chain, [&](int k, const float* x) {
        if (encoder) encoder->onState(k, x + width, count);
        if (k < layer) earlier(k, x + width);
        if (k == layer) replay.output = x + width;
      }, nullptr, nullptr, nullptr, layer < layers ? layer : -1, /*singleChain=*/true, /*matchFold=*/true);
    };
    if (graph && ++replay.consecutive == 2) replay.capture(forward, (wanted.size() - 1) * count);
    if (statsOn) { CK(cudaEventRecord(evS, STREAM)); statsActive = true; }
    if (replay.exec) CK(cudaGraphLaunch(replay.exec, STREAM));
    else forward();
    if (statsActive) {
      CK(cudaEventRecord(evE, STREAM));
      CK(cudaEventSynchronize(evE));
      float ms = 0.f; CK(cudaEventElapsedTime(&ms, evS, evE));
      computeMs += ms;
      statsActive = false;
      sampleMem();
    }
    if (replay.earlier)
      for (size_t i = 0; i + 1 < wanted.size(); ++i) save(wanted[i], replay.earlier + i * count);
    save(layer, replay.output);
    if (encoder) encoder->write(replay.output, n, normalize, featureIds, featureValues);
    ++soloCount;
  };
  PinnedGuard hostSlabGuard;
  if (useSlab) {
    if (cudaHostAlloc(&hostSlabGuard.p, (size_t)batchTokens * width * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError(); hostSlabGuard.p = nullptr;
    }
  }
  float* hostSlab = hostSlabGuard.p;
  if (useSlab) {
    Esmc eSlab{batchTokens, width, width/64, ffn, layers, 0, (float)sqrt(layers/36.)};
    std::vector<int> tokens(batchTokens), seqIds(batchTokens), posIds(batchTokens);
    const size_t maxBatch = 65535u / (size_t)eSlab.heads;
    for (size_t first = 0; first < records.size(); ) {
      if (records[first].sequence.size() + 2 > (size_t)batchTokens) {
        runEsmcSolo(first++);
        continue;
      }
      struct PackedRec { size_t row0; int n; };
      std::vector<PackedRec> packed;
      std::vector<EsmcChainBatch> extRuns;
      int used = 0, cid = 0;
      while (first < records.size()) {
        int len = (int)records[first].sequence.size() + 2;
        if (used + len > batchTokens) break;
        tokens[used] = 0; seqIds[used] = cid; posIds[used] = 0;
        const std::string& sq = records[first].sequence;
        for (int j = 0; j < (int)sq.size(); ++j) {
          tokens[used + 1 + j] = 4 + (int)ALPHABET.find(sq[j]);
          seqIds[used + 1 + j] = cid;
          posIds[used + 1 + j] = 1 + j;
        }
        tokens[used + len - 1] = 2; seqIds[used + len - 1] = cid; posIds[used + len - 1] = len - 1;
        packed.push_back({(size_t)used, (int)sq.size()});
        if (!extRuns.empty() && extRuns.back().len == len && extRuns.back().count < maxBatch)
          ++extRuns.back().count;
        else
          extRuns.push_back({(size_t)used, len, 1});
        used += len; ++cid; ++first;
      }
      if (used < batchTokens) {
        int pad = batchTokens - used;
        for (int j = 0; j < pad; ++j) {
          tokens[used + j] = 0; seqIds[used + j] = cid; posIds[used + j] = j;
        }
        if (!extRuns.empty() && extRuns.back().len == pad && extRuns.back().count < maxBatch)
          ++extRuns.back().count;
        else
          extRuns.push_back({(size_t)used, pad, 1});
      }
      int* dIds = scratch<int>("plm.slab.ids", (size_t)batchTokens);
      int* dSeq = scratch<int>("plm.slab.seq", (size_t)batchTokens);
      int* dPos = scratch<int>("plm.slab.pos", (size_t)batchTokens);
      CK(cudaMemcpyAsync(dIds, tokens.data(), (size_t)batchTokens * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dSeq, seqIds.data(), (size_t)batchTokens * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dPos, posIds.data(), (size_t)batchTokens * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      auto saveSlab = [&](int k, const float* x) {
        if (!files[k]) return;
        auto t0 = std::chrono::steady_clock::now();
        const size_t copyFloats = (size_t)used * width;
        if (hostSlab) {
          CK(cudaMemcpyAsync(hostSlab, x, copyFloats * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));
          for (const auto& pr : packed)
            fwrite(hostSlab + (pr.row0 + 1) * width, sizeof(float), (size_t)pr.n * width, files[k]);
        } else {
          auto rows = download(x, copyFloats);
          for (const auto& pr : packed)
            fwrite(rows.data() + (pr.row0 + 1) * width, sizeof(float), (size_t)pr.n * width, files[k]);
        }
        if (statsOn) ioMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      };
      if (statsOn) CK(cudaEventRecord(evS, STREAM));
      {
        EsmcNoSplitScope nsGuard(true);
        esmcTower(eSlab, dIds, dSeq, [&](int k, const float* x) {
          if (!files[k]) return;
          if (statsOn) {
            CK(cudaEventRecord(evE, STREAM));
            CK(cudaEventSynchronize(evE));
            float ms = 0.f; CK(cudaEventElapsedTime(&ms, evS, evE));
            computeMs += ms;
            sampleMem();
          }
          saveSlab(k, x);
          if (statsOn && k < layer) CK(cudaEventRecord(evS, STREAM));
        }, nullptr, nullptr, nullptr, layer < layers ? layer : -1, /*singleChain=*/false, /*matchFold=*/true,
                  dPos, &extRuns);
      }
      ++slabCount;
    }
  } else for (size_t first = 0; first < records.size(); ) {
#else
  for (size_t first = 0; first < records.size(); ) {
#endif
    auto& r = records[first];
    if (esm2Model) esm2::admitW16(true);          // (a group that gave the expanded weights up for its buffers does not make them again)
    const int chains = esm2Model && !head && layer > 0 ? esm2Group(records, first, width) : 1;
    const int n = (int)r.sequence.size();
#if (LF_PLM_MASKED_OPT & 1)
    int plannedCopies = head ? planMaskedCopies(n, esm2Model, width, ffn, graph) : 0;
    if (head && !esm2Model && plannedCopies > 1 && !esmcChainFlashReady(plannedCopies * (n + 2), width / 64, width))
      plannedCopies = 1;
#endif
#if LF_PLM_MASKED_OPT
    const int expectedCopies = head ? (
#if (LF_PLM_MASKED_OPT & 1)
        plannedCopies
#else
        ((!esm2Model && maskedGroup(n) > 1 && !esmcChainFlashReady(maskedGroup(n) * (n + 2), width / 64, width)) ? 1 : maskedGroup(n))
#endif
        ) : 0;
    if (graph && (replay.length != (size_t)n || replay.maskedMode != (head != nullptr) ||
                  (head && replay.copies != expectedCopies))) {
      replay.reset((size_t)n, expectedCopies, head != nullptr);
    }
#else
    if (graph && replay.length != r.sequence.size()) replay.reset(r.sequence.size());
#endif
    std::vector<int> tokens;
    tokens.reserve(chains * (n + 2));
    for (int i = 0; i < chains; ++i) {
      tokens.push_back(0);
      for (char c : records[first + i].sequence) tokens.push_back(4 + (int)ALPHABET.find(c));
      tokens.push_back(2);
    }
    first += chains;
    // The last group has no reuse for newly expanded weights.
#if (LF_PLM_MASKED_OPT & 1)
    if (esm2Model && first == records.size() && (!head || plannedCopies == n))
#else
    if (esm2Model && first == records.size() && (!head || maskedGroup(n) == n))
#endif
      esm2::admitW16(false);
    int* ids = esm2::cacheScratch<int>("plm.ids", tokens.size());
    CK(cudaMemcpyAsync(ids, tokens.data(), tokens.size()*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    if (head) {
#if (LF_PLM_MASKED_OPT & 1)
      writeMasked(*head, ids, n, esm2T, ffn, layers, graph, replay, files[layer], plannedCopies);
#else
      writeMasked(*head, ids, n, esm2T, ffn, layers, graph, replay, files[layer]);
#endif
      continue;
    }
    const size_t count = (size_t)n * width;
#if LF_PLM_ESMC_SLAB_DIRECT
    bool statsActive = false;
#endif
    auto save = [&](int k, const float* x) {
#if LF_PLM_ESMC_SLAB_DIRECT
      if (statsActive) {
        CK(cudaEventRecord(evE, STREAM));
        CK(cudaEventSynchronize(evE));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, evS, evE));
        computeMs += ms;
      }
      auto t0 = std::chrono::steady_clock::now();
#endif
      if (hostOut) {
        CK(cudaMemcpyAsync(hostOut, x, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
        fwrite(hostOut, sizeof(float), count, files[k]);
      } else {
        auto rows = download(x, count);
        fwrite(rows.data(), sizeof(float), rows.size(), files[k]);
      }
#if LF_PLM_ESMC_SLAB_DIRECT
      if (statsOn) ioMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (statsActive) CK(cudaEventRecord(evS, STREAM));
#endif
    };
    // Capture copies before the next block overwrites x. Eager runs download each state immediately.
    size_t slot = 0;
    auto earlier = [&](int k, const float* x) {
      if (!files[k]) return;
      if (replay.earlier)
        CK(cudaMemcpyAsync(replay.earlier + slot++ * count, x, count * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      else save(k, x);
    };
    if (esm2Model) {
      float* x = esm2::cacheScratch<float>("plm.last", chains * count);
      esm2::embedChain(esm2T, ids, n, x, layer < layers ? layer : -1,
                       wanted.size() > 1 ? std::function<void(int, const float*)>(earlier) : std::function<void(int, const float*)>{}, chains);
      for (int i = 0; i < chains; ++i) save(layer, x + i * count);
    } else {
      Esmc e{n + 2, width, width/64, ffn, layers, 0, (float)sqrt(layers/36.)};
      int* chain = scratch<int>("plm.chain", n + 2);
      CK(cudaMemsetAsync(chain, 0, tokens.size()*sizeof(int), STREAM));
      auto forward = [&] {
        esmcTower(e, ids, chain, [&](int k, const float* x) {
          if (encoder) encoder->onState(k, x + width, count);
          if (k < layer) earlier(k, x + width);
          if (k == layer) replay.output = x + width;
        }, nullptr, nullptr, nullptr, layer < layers ? layer : -1, /*singleChain=*/true, /*matchFold=*/true);
      };
      // The first call sizes the scratch buffers and warms the cuBLAS plans.
      if (graph && ++replay.consecutive == 2) replay.capture(forward, (wanted.size() - 1) * count);
#if LF_PLM_ESMC_SLAB_DIRECT
      if (statsOn) { CK(cudaEventRecord(evS, STREAM)); statsActive = true; }
#endif
      if (replay.exec) CK(cudaGraphLaunch(replay.exec, STREAM));
      else forward();
#if LF_PLM_ESMC_SLAB_DIRECT
      if (statsActive) {
        CK(cudaEventRecord(evE, STREAM));
        CK(cudaEventSynchronize(evE));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, evS, evE));
        computeMs += ms;
        statsActive = false;
        sampleMem();
      }
      ++soloCount;
#endif
      if (replay.earlier)
        for (size_t i = 0; i + 1 < wanted.size(); ++i) save(wanted[i], replay.earlier + i * count);
      save(layer, replay.output);
      if (encoder) encoder->write(replay.output, n, normalize, featureIds, featureValues);
    }
  }
#if LF_PLM_ESMC_SLAB_DIRECT
  if (statsOn) {
    CK(cudaStreamSynchronize(STREAM));
    sampleMem();
    auto& pc = esmcFp8PlanCache();
    fprintf(stderr, "[PLM_STATS] direct=%d fuse=%d nosplit=%d slabs=%d solos=%d load_ms=%.2f compute_ms=%.2f io_ms=%.2f peak_alloc_mib=%.1f w8_mib=%.1f plans_live=%zu plans_peak=%zu\n",
            (int)usedDirectLoad, (int)(LF_ESMC_FC2_LN_FUSE != 0), (int)(useSlab || (LF_ESMC_FP8_NOSPLIT != 0)), slabCount, soloCount,
            loadMs, computeMs, ioMs,
            (double)(total0 - minFree) / (1024.0 * 1024.0), (double)TOWER_W8_BYTES / (1024.0 * 1024.0),
            pc.entries.size(), pc.peak);
  }
#endif
  for (int k : wanted) closeNpy(files[k], outputPath(k));
  if (encoder) {
    closeNpy(featureIds, idsPath);
    closeNpy(featureValues, valuesPath);
  }
  if (batch) {
    writeOffsets(out + "_offsets.npy", offsets);
    FILE* names = openOut(out + "_ids.txt", "w");
    for (auto& r : records) fprintf(names, "%s\n", r.name.c_str());
    closeNpy(names, out + "_ids.txt");
  }
  if (encoder) {
    fprintf(metadata, "{\"model\":\"%s\",\"layer\":%d,\"codebook_dim\":%d,\"k\":%d,"
                      "\"residual_update\":%s,\"normalized\":%s,\"fasta\":%s,\"residues\":%lld,"
                      "\"encoder_fingerprint\":\"%016llx\"}\n",
            model.c_str(), layer, encoder->features, encoder->k, encoder->difference ? "true" : "false",
            normalize ? "true" : "false", batch ? "true" : "false", (long long)offsets.back(),
            (unsigned long long)encoder->fingerprint);
    closeNpy(metadata, metadataPath);
  }
  replay.reset();
  releaseScratch();
  CB(cublasDestroy(H));
  CK(cudaFree(workspace));
  return 0;
}

#if LF_KSHARD == 0
int main(int argc, char** argv)
#else
static int partMain(int argc, char** argv)      // (never called: it names the kernels this part compiles)
#endif
{
  try { return run(argc, argv); }
  catch (const std::exception& ex) { fprintf(stderr, "cf-plm: %s\n", ex.what()); return 1; }
}
#endif  // driver and parts compiled without explicit lists
#endif  // !(__CUDA_ARCH__ && LF_KSHARD == 0)
