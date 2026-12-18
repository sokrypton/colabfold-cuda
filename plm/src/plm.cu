// The towers used by ESMFold2 and Chai-1, without loading a folding model.
#include "../esmc.cuh"
#include "../esm2.cuh"
#include "../esm3_input.cuh"
#include "../sae.cuh"
#include "../../cpp/featurise/fetch.h"
#include <fstream>

static const std::string ALPHABET = "LAGVSERTIDPKQNFYMHWCX";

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
    throw std::runtime_error(name + ": expected a single protein chain, standard uppercase letters or X");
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

  EsmcReplay() = default;
  EsmcReplay(const EsmcReplay&) = delete;
  EsmcReplay& operator=(const EsmcReplay&) = delete;
  ~EsmcReplay() { reset(); }

  void releaseCopies() {
    if (earlier) releaseScratch({"plm.layers"});
    earlier = nullptr;
  }

  void reset(size_t next = 0) {
    if (exec) CK(cudaGraphExecDestroy(exec));
    exec = nullptr;
    output = nullptr;
    releaseCopies();
    length = next;
    consecutive = 0;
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
  "       [--layer=K[,K...]] [--weights=DIR | --weights-dir=DIR] [--exact] [--no-fp8]\n"
  "       [--sae=DIR [--sae-normalize]]\n"
  "cf-plm --model=esm3-small (--sequence=SEQ | --input=FILE.json) [--out=PREFIX]\n"
  "       [--weights=DIR | --weights-dir=DIR] [--exact]\n"
  "  --layer     state after K blocks (0 for the embedding, -1 for the final normalized state by default)\n"
  "              Give --layer once. Indices must be distinct after resolving negative values.\n"
  "              One layer writes PREFIX_embeddings.npy. A list runs through the deepest requested layer\n"
  "              once and writes PREFIX_layer_K_embeddings.npy per layer using the nonnegative index K.\n"
  "  --sequence  one protein chain, one float32 row per residue\n"
  "  --sae=DIR   Biohub ESM-C snapshot, one layer, no --graph. Give --layer if several are available.\n"
  "              Also writes PREFIX_sae_ids.npy, PREFIX_sae_values.npy and PREFIX_sae.json.\n"
  "  --sae-normalize  apply feature max and IDF after top-k selection\n"
  "  --graph     replay the ESM-C tower for consecutive equal-length FASTA records\n"
  "  --fasta     chains in file order, weights loaded once. All layers share PREFIX_offsets.npy (int64, each\n"
  "              record's first row and then the total) and PREFIX_ids.txt (each header's first word)\n";

static int run(int argc, char** argv) {
  processSettings(argc, argv);
  bool graph = false, normalize = false;
  bool exact = false, fast = false;
  std::string model, input, sequence, fasta, bundle, home, out = "plm", layerArg, saeDir;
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
    } else if (!a.find("--weights=")) bundle = a.substr(10);   // (--bundle=, its old name, rewritten by processSettings)
    else if (!a.find("--weights-dir=")) home = a.substr(14);
    else if (!a.find("--out=")) out = a.substr(6);
    else if (!a.find("--sae=")) {
      if (!saeDir.empty() || a.size() == 6) throw std::runtime_error("give --sae=DIR once with a snapshot directory");
      saeDir = a.substr(6);
    } else if (a == "--sae-normalize") normalize = true;
    else if (a == "--graph") graph = true;
    else if (a == "--exact") exact = true;
    else if (a == "--fast") fast = true;
    else throw std::runtime_error("unknown option: " + a + "\n" + USAGE);
  }
  const bool esm2Model = model == "esm2-3b";
  const bool small = model == "esmc-300m", medium = model == "esmc-600m";
  if (normalize && saeDir.empty()) throw std::runtime_error("--sae-normalize requires --sae=DIR");
  if (!saeDir.empty() && ((!small && !medium && model != "esmc-6b") || graph))
    throw std::runtime_error("--sae requires ESM-C without --graph");
  if (graph && (esm2Model || fasta.empty())) throw std::runtime_error("--graph requires ESM-C and --fasta");
  if (!home.empty() && !bundle.empty()) throw std::runtime_error("--weights= names the weights, --weights-dir= where they are fetched: give one");
  if (model == "esm3-small") {
    if (!fasta.empty() || !layerArg.empty() || sequence.empty() == input.empty() || (fast && exact) || out.empty())
      throw std::runtime_error(std::string("ESM3 requires one sequence or JSON input and exports the final layer only\n") + USAGE);
    // af3-any-model's int8 ESM3 (lm/esm3.int8.bin.zst), fetched; --weights= names another (the float lm/esm3.bin.zst)
    if (bundle.empty()) bundle = lf::fetch::blob(home.empty() ? lf::fetch::home() : home, "esm3");
    return esm3forward::embeddings(sequence, input, bundle, out, !exact);
  }
  if (!input.empty()) throw std::runtime_error("--input requires esm3-small");
  if ((!esm2Model && !small && !medium && model != "esmc-6b") || sequence.empty() == fasta.empty() || out.empty() ||
      (fast && exact))
    throw std::runtime_error(std::string("--model and one of --sequence or --fasta are required\n") + USAGE);
  if (!bundle.empty() && lf::isFloat32Export(bundle))
    throw std::runtime_error("--weights=" + bundle + " is a float32 export: cf-plm reads af3-any-model's checkpoint");
  const bool batch = !fasta.empty();
  std::vector<Record> records = batch ? readFasta(fasta) : std::vector<Record>{{"sequence", sequence}};
  for (auto& r : records) checkSequence(r.name, r.sequence);   // (every record, before any weights are fetched)
  const int width = small ? 960 : medium ? 1152 : 2560;
  const int layers = esm2Model ? 36 : small ? 30 : medium ? 36 : 80;
  auto wanted = parseLayers(layerArg, model, layers);
  std::unique_ptr<sae::Encoder> encoder;
  if (!saeDir.empty()) {
    if (wanted.size() != 1) throw std::runtime_error("--sae accepts only one --layer index");
    encoder = std::make_unique<sae::Encoder>(saeDir, width, layers, layerArg.empty() ? -1 : wanted.front());
    wanted.front() = encoder->layer;
  }
  const int layer = wanted.back();
  if (bundle.empty()) {
    if (home.empty()) home = lf::fetch::home();
    // af3-any-model's int8 towers, all four (the page's int3 ESM-C bundles are 0.38 relRMS from the float model)
    bundle = lf::fetch::blob(home, esm2Model ? "esm2" : small ? "esmc_300m" : medium ? "esmc_600m" : "esmc");
  }
  FAST = !exact;
  if (esm2Model) M.loadBundle(bundle, "e", nullptr, "esm2/blocks/");
  else M.loadBundle(bundle, "c", nullptr, "esmc/blocks/");
  if (esm2Model) {
    auto t = esm2::tower();
    if (t.C != width || t.layers != 36 || t.ffn != 10240) throw std::runtime_error("expected Chai-1's ESM2 3B bundle");
  } else if (!M.has(towerKey("final_norm/scale")) || lenW(towerKey("final_norm/scale")) != (size_t)width ||
             !M.has(towerKey("blocks/" + std::to_string(layers - 1) + "/attn_norm/scale")))
    throw std::runtime_error("ESM-C weights and model disagree");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  void* workspace; CK(cudaMalloc(&workspace, 64 << 20)); CB(cublasSetWorkspace(H, workspace, 64 << 20));
  if (!encoder || !sae::uploadTower(layer))
    for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  int ffn = 0;
  if (!esm2Model) {
    CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    ffn = (int)dimOf(towerKey("blocks/0/fc2/weights"), 0);
  }
  std::vector<int64_t> offsets{0};
  for (auto& r : records) offsets.push_back(offsets.back() + (int64_t)r.sequence.size());
  auto embeddings = [&](int k) {
    return out + (wanted.size() == 1 ? "" : "_layer_" + std::to_string(k)) + "_embeddings.npy";
  };
  std::vector<FILE*> files(layers + 1);
  // Invalidate any previous codebook identity before overwriting this prefix's SAE outputs.
  const std::string metadataPath = out + "_sae.json";
  FILE* metadata = encoder ? openOut(metadataPath, "wb") : nullptr;
  for (int k : wanted) files[k] = openNpy(embeddings(k), {(size_t)offsets.back(), (size_t)width});
  const std::string idsPath = out + "_sae_ids.npy", valuesPath = out + "_sae_values.npy";
  FILE* featureIds = encoder ? openIntegerNpy(idsPath, "<i4", offsets.back(), encoder->k) : nullptr;
  FILE* featureValues = encoder ? openNpy(valuesPath, {(size_t)offsets.back(), (size_t)encoder->k}) : nullptr;
  EsmcReplay replay;
  for (auto& r : records) {
    if (graph && replay.length != r.sequence.size()) replay.reset(r.sequence.size());
    const int n = (int)r.sequence.size();
    std::vector<int> tokens{0};
    for (char c : r.sequence) tokens.push_back(4 + (int)ALPHABET.find(c));
    tokens.push_back(2);
    int* ids = scratch<int>("plm.ids", n + 2);
    CK(cudaMemcpyAsync(ids, tokens.data(), tokens.size()*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    const size_t count = (size_t)n * width;
    auto save = [&](int k, const float* x) {
      auto rows = download(x, count);
      fwrite(rows.data(), sizeof(float), rows.size(), files[k]);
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
      float* x = scratch<float>("plm.last", (size_t)n * width);
      esm2::embedChain(esm2::tower(), ids, n, x, layer < layers ? layer : -1, earlier);
      save(layer, x);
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
      if (replay.exec) CK(cudaGraphLaunch(replay.exec, STREAM));
      else forward();
      if (replay.earlier)
        for (size_t i = 0; i + 1 < wanted.size(); ++i) save(wanted[i], replay.earlier + i * count);
      save(layer, replay.output);
      if (encoder) encoder->write(replay.output, n, normalize, featureIds, featureValues);
    }
  }
  for (int k : wanted) closeNpy(files[k], embeddings(k));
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

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& ex) { fprintf(stderr, "cf-plm: %s\n", ex.what()); return 1; }
}
