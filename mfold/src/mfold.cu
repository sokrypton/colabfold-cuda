// MarinFold in CUDA: residue contacts from a sequence alone, no alignment and no structure.
//
// MarinFold (Open-Athena/MarinFold, Apache-2.0; weights buckets/open-athena/MarinFold) is a 1.47B Qwen3 decoder
// trained to write a "contacts-v1" document: a sequence section naming every residue, then a structure section of
// <contact> <pX> <pY> statements. This port runs its PAIRWISE readout, which is the method its own inference code
// defaults to and the one that produced its published numbers (contacts_v1/inference.py: "ranking by it reproduces
// the exp89 contact-prediction numbers", and rollout did not beat it).
//
// The readout is two conditional distributions over the protein's position tokens, out of one prefix:
//
//   lp1[i]    = log P(<p_i> | prefix, <contact>)
//   lp2[i, j] = log P(<p_j> | prefix, <contact>, <p_i>)
//   P(contact)[i, j] = exp(lp1[i] + lp2[i, j]) + exp(lp1[j] + lp2[j, i])
//
// symmetric because the training documents randomise each pair's orientation. The 2L + 8 prefix tokens and
// the L independent next tokens are all known up front, so their projections can run together in each layer.
//
// The document's two nuisances - where the residue numbering starts in the 2000-index ring, and the order of the
// sequence statements - are randomised per realisation, as they were in training. --ensemble=K averages
// P(contact) over K of them (the Monte-Carlo marginal MarinFold calls "x10 ens").
#include <random>

#include "../../af3/src/common.cuh"
#include "../../cpp/featurise/run_flags.h"
#include "contacts_io.h"
#include "qwen3.cuh"
#include "qwen3_fast.cuh"

static const char* USAGE =
    "cf-mfold - residue contacts from a sequence (MarinFold, pairwise readout)\n"
    "\n"
    "  cf-mfold --seq=MKFLVLLF... [--out=DIR]\n"
    "  cf-mfold --fasta=<file> [--out=DIR]\n"
    "\n"
    "OUTPUT (DIR, default mfold-out/)\n"
    "  contacts.json   every pair |i - j| >= 6 with its score, highest first (MarinFold's own record shape:\n"
    "                  entry_id, n_residues, min_seq_separation, method, pairs 1-based, score)\n"
    "  score.npy       the full [L][L] symmetric score matrix\n"
    "\n"
    "OPTIONS\n"
    "  --seq=<AA>        the sequence, one letter a residue (X and anything unknown become UNK)\n"
    "  --fasta=<file>    its first record instead\n"
    "  --batch=<file>    EVERY record of a FASTA, in one process, writing <out>/<name>/contacts.json each. The\n"
    "                    weights are read once rather than once a protein, which is most of a short protein's wall\n"
    "  --out=<dir>       where to write (default mfold-out)\n"
    "  --name=<id>       the record's entry_id (default the FASTA header, else \"sequence\")\n"
    "  --ensemble=<K>    average over K document realisations (default 1)\n"
#if LF_MFOLD_FAST
    "  --batch-size=<B>  max realisations batched together on LF_MFOLD_FAST=1 --approx (default 8)\n"
#endif
    "  --seed=<N>        the realisations' seed (default 0)\n"
    "  --top=<N>         keep only the N highest-scoring pairs in contacts.json (default all)\n"
    "  --weights=<dir>   the exported weights (default weights/mfold/ beside the binary)\n"
    "\n"
    "PRECISION AND DIAGNOSTICS\n"
#if LF_MFOLD_FAST
#if LF_MFOLD_FAST == 2 && LF_MFOLD_FAST_90
    "  --approx[=1|2]    level 2 permits the BF16 fast path on Hopper with an sm_90a image\n"
#else
    "  --approx[=1|2]    allow approximate paths (enables BF16 fast path when built with -DLF_MFOLD_FAST=1)\n"
#endif
#endif
    "  --mem             the device memory each stage holds\n"
    "\n"
    "The weights are not in the checkout. Export them once:\n"
    "  pip install torch numpy safetensors huggingface_hub\n"
    "  python3 dev/tools/export_mfold.py\n";

// contacts-v1 numbers residues in a ring of 2000 indices, whatever the vocabulary holds (SPEC.md: "we pick a
// random number n in [0, 2000) to be the n-terminal residue ... indices wrap around")
static const int RING = 2000;
static const int MIN_SEP = 6;      // (the format's own: every published number is over |i - j| >= 6)

struct Prompt {
  std::vector<int> ids;            // the prefix, ending at <contact>
  std::vector<int> posToken;       // posToken[k] = the token id of residue k's position
};

// <contacts-v1> <begin_sequence> (<p_k> <AA_k> | <n-term> <p_0> | <c-term> <p_L-1>)* <begin_statements> <contact>
// The statements are shuffled as units and the ring offset is drawn, exactly as a training document was built.
static Prompt buildPrompt(const mfold::Config& c, const std::vector<int>& aa, std::mt19937_64& rng) {
  int L = (int)aa.size();
  int offset = (int)(rng() % (uint64_t)RING);
  std::vector<int> pos(L);
  for (int k = 0; k < L; ++k) pos[k] = c.tokPos0 + (offset + k) % RING;
  std::vector<std::pair<int, int>> stmt;      // (first token, second token)
  stmt.reserve(L + 2);
  for (int k = 0; k < L; ++k) stmt.push_back({pos[k], aa[k] < 0 ? c.tokUnk : c.tokAa[aa[k]]});
  stmt.push_back({c.tokNTerm, pos[0]});
  stmt.push_back({c.tokCTerm, pos[L - 1]});
  for (size_t i = stmt.size(); i > 1; --i) std::swap(stmt[i - 1], stmt[rng() % i]);
  Prompt p;
  p.ids.reserve(3 * (size_t)L + 8);      // room to append the candidates after checking the prefix length
  p.ids.push_back(c.tokContactsV1);
  p.ids.push_back(c.tokBeginSequence);
  for (auto& s : stmt) { p.ids.push_back(s.first); p.ids.push_back(s.second); }
  p.ids.push_back(c.tokBeginStatements);
  p.ids.push_back(c.tokContact);
  p.posToken = pos;
  return p;
}

// log softmax over the whole vocabulary, then the L position columns: what next_token_probs returns (a full
// softmax, the targets gathered out of it, never renormalised over them)
__global__ void gatherLogSoftmaxK(const float* __restrict__ logits, const int* __restrict__ cols, int rows,
                                  int vocab, int n, float* __restrict__ out) {
  int r = blockIdx.x;
  const float* lr = logits + (size_t)r * vocab;
  __shared__ float red[32];
  __shared__ float shMax, shLse;      // (not red[0]: the two reductions would race on it)
  float mx = -INFINITY;
  for (int v = threadIdx.x; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    if (!threadIdx.x) shMax = v;
  }
  __syncthreads();
  float m = shMax, sum = 0.f;
  for (int v = threadIdx.x; v < vocab; v += blockDim.x) sum += __expf(lr[v] - m);
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
  __syncthreads();      // (every thread is past its read of the max)
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (!threadIdx.x) shLse = logf(v) + m;      // (the log normaliser)
  }
  __syncthreads();
  float lse = shLse;
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t)r * n + i] = lr[cols[i]] - lse;
}

// P[i][j] += exp(lp1[i] + lp2[i][j]) + exp(lp1[j] + lp2[j][i]); the floor is next_token_probs' own (1e-30 on a
// probability), applied here as a floor on the log
__global__ void accumulateK(const float* __restrict__ lp1, const float* __restrict__ lp2, float* __restrict__ P,
                            int L, float floorLog) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L) return;
  int i = (int)(t / L), j = (int)(t - (size_t)i * L);
  float a = fmaxf(lp1[i], floorLog) + fmaxf(lp2[(size_t)i * L + j], floorLog);
  float b = fmaxf(lp1[j], floorLog) + fmaxf(lp2[(size_t)j * L + i], floorLog);
  P[t] += __expf(a) + __expf(b);
}

static std::vector<int> readSequence(const std::string& s) {
  std::vector<int> aa;
  for (char ch : s) {
    if (isspace((unsigned char)ch)) continue;
    const char* p = ch ? strchr(mfold::AA_ORDER, toupper((unsigned char)ch)) : nullptr;
    aa.push_back(p ? (int)(p - mfold::AA_ORDER) : -1);
  }
  return aa;
}

static std::string fastaName(const std::string& line) {
  std::string h = line.substr(1);
  return h.substr(0, h.find_first_of(" \t\r\n\v\f"));
}

// Every batch name becomes a directory. Check them all before the first fold.
static std::vector<std::pair<std::string, std::string>> readFastaAll(const std::string& path) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "Error: cannot read %s\n", path.c_str()); lfExit(1); }
  std::vector<std::pair<std::string, std::string>> out;
  std::map<std::string, size_t> first;
  for (std::string line; std::getline(f, line);) {
    if (line.empty()) continue;
    if (line[0] == '>') {
      std::string name = fastaName(line);
      size_t record = out.size() + 1;
      if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\") != std::string::npos ||
          name.find('\0') != std::string::npos) {
        fprintf(stderr, "Error: --batch record %zu: unsafe or empty directory name '%s'\n", record, name.c_str());
        lfExit(1);
      }
      auto [it, inserted] = first.emplace(name, record);
      if (!inserted) {
        fprintf(stderr, "Error: --batch record %zu: duplicate name '%s' (record %zu)\n", record, name.c_str(), it->second);
        lfExit(1);
      }
      out.push_back({name, ""});
    } else if (!out.empty()) out.back().second += line;
  }
  if (f.bad() || out.empty()) { fprintf(stderr, "Error: cannot read FASTA records from %s\n", path.c_str()); lfExit(1); }
  return out;
}

static std::string readFasta(const std::string& path, std::string& name) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "Error: cannot read %s\n", path.c_str()); lfExit(1); }
  std::string seq;
  bool started = false;
  for (std::string line; std::getline(f, line);) {
    if (line.empty()) continue;
    if (line[0] == '>') {
      if (started) break;
      started = true;
      if (name.empty()) name = fastaName(line);
      continue;
    }
    seq += line;
  }
  if (f.bad()) { fprintf(stderr, "Error: cannot read %s\n", path.c_str()); lfExit(1); }
  return seq;
}

#ifndef LF_MFOLD_JOINT
#define LF_MFOLD_JOINT 1
#endif

// One protein: the prefill, the batched step, the accumulation over realisations, and the two files. Every
// device buffer comes from the named scratch pool, which grows but is never freed - so folding a second protein in
// the same process reuses them and pays no allocation.
#if LF_MFOLD_FAST
static bool fastBf16Enabled() {
#if LF_MFOLD_FAST == 2
  // Use the same decision for host-only registration, weight packing
  // and every batch. The older device path keeps its FP32 weights.
#if LF_MFOLD_FAST_90
  return FAST && proc().approx == 2 && ccOf() == 90 &&
         bf16Kernels() && mfold_fast::fast90::available();
#else
  return false;
#endif
#else
  return FAST && approxAllowed(1) && ccOf() >= 80 && bf16Kernels();
#endif
}
#endif

static int foldOne(const mfold::Config& c, const std::vector<int>& aa, const std::string& name,
                   const std::string& out, int ensemble, uint64_t seed, int top, double* secsOut,
                   int batchMax = LF_MFOLD_BATCH_MAX) {
  int L = (int)aa.size();
  int P = 2 * L + 8;                 // the prefix, ending at <contact>
  int cacheRows = P + L;             // the prefix's slots, then one a row of the step
#if LF_MFOLD_FAST
  const bool fastBf16 = fastBf16Enabled() && mfold_fast::st().ready;
  int effB = fastBf16 ? std::max(1, std::min(std::min(batchMax, ensemble), 65535)) : 1;
  if (fastBf16) {
    // Deterministic total-card budget cap (independent of fluctuating free VRAM; cf-mfold has no --memory= flag).
    size_t f = 0, t = 0; deviceMemInfo(&f, &t);
    size_t staticRes = mfold_fast::st().arenaBytes + mfold_fast::st().wsBytes +
                       ((size_t)32 << 20) +  // cuBLAS handle workspace allowance
                       (size_t)(c.headDim / 2) * sizeof(float) +  // invCached
                       spareKept(t, 8) + ((size_t)2 * L * L + L) * sizeof(float) +
                       (size_t)cacheRows * (c.headDim / 2) * sizeof(float2);
    for (const auto& sg : M.segs) if (sg.device) staticRes += sg.deviceBytes;
    for (const auto& [sk, sv] : SCRATCH) {
      if (sk.rfind("mf.", 0) != 0 && sk != "mfold.ids" && sk != "mfold.logits" &&
          sk != "mfold.lp1" && sk != "mfold.lp2" && sk != "mfold.Pacc")
        staticRes += sv.second;
    }
    size_t budget = t > staticRes ? (t - staticRes) : 0;
    size_t perB = (size_t)cacheRows * ((size_t)(c.hidden * 5 + (c.heads + 2 * c.kvHeads) * c.headDim +
                                                2 * c.kvHeads * c.headDim + 3 * c.inter) * sizeof(__nv_bfloat16) +
                                       sizeof(int)) +
                  (size_t)(L + 1) * ((size_t)c.hidden * sizeof(__nv_bfloat16) +
                                     (size_t)(c.vocab + c.hidden) * sizeof(float));
    while (effB > 1 && (size_t)effB * perB > budget) {
      int nextB = std::max(1, effB / 2);
      fprintf(stderr, "mfold_fast: halving batch %d -> %d to fit budget\n", effB, nextB);
      effB = nextB;
    }
    if (effB == 1 && perB > budget) {
      fprintf(stderr, "mfold_fast: warning: single realisation estimate (%.2f GB) exceeds budget (%.2f GB); proceeding with B=1\n",
              perB / 1e9, budget / 1e9);
    }
  }
#else
  (void)batchMax;
  const bool fastBf16 = false;
  const int effB = 1;
#endif
  const bool joint = LF_MFOLD_JOINT && FAST && c.layers > 0;
  size_t kv = fastBf16 ? 1 : (size_t)cacheRows * c.kvHeads * c.headDim * (joint ? 1 : c.layers);
  float* K = fastBf16 ? nullptr : scratch<float>("mfold.K", kv);
  float* V = fastBf16 ? nullptr : scratch<float>("mfold.V", kv);
  int* ids = scratch<int>("mfold.ids", (size_t)effB * cacheRows);
  int* limit = fastBf16 ? nullptr : scratch<int>("mfold.limit", cacheRows);
  int* own = fastBf16 ? nullptr : scratch<int>("mfold.own", cacheRows);
  const int* cols = ids + P;      // the candidate ids are also the gather columns
  float* logits = scratch<float>("mfold.logits", fastBf16 ? (size_t)effB * (L + 1) * c.vocab
                                                          : (size_t)(joint ? L + 1 : P) * c.vocab);
  float* lp1 = scratch<float>("mfold.lp1", L);
  float* lp2 = scratch<float>("mfold.lp2", (size_t)L * L);
  float* Pacc = scratch<float>("mfold.Pacc", (size_t)L * L);
  CK(cudaMemsetAsync(Pacc, 0, (size_t)L * L * sizeof(float), STREAM));

  std::mt19937_64 rng(seed);
  auto t0 = std::chrono::steady_clock::now();
#if LF_MFOLD_FAST
  if (fastBf16) {
    std::vector<int> hIds;
    hIds.reserve((size_t)effB * cacheRows);
    for (int done = 0; done < ensemble; ) {
      int cur = std::min(effB, ensemble - done);
      hIds.clear();
      for (int bi = 0; bi < cur; ++bi) {
        Prompt pr = buildPrompt(c, aa, rng);
        if ((int)pr.ids.size() != P) { fprintf(stderr, "Error: prompt is %zu tokens, not %d\n", pr.ids.size(), P); return 1; }
        hIds.insert(hIds.end(), pr.ids.begin(), pr.ids.end());
        hIds.insert(hIds.end(), pr.posToken.begin(), pr.posToken.end());
      }
      CK(cudaMemcpyAsync(ids, hIds.data(), (size_t)cur * cacheRows * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      mfold_fast::forwardBatch(c, ids, cur, P, L, logits);
      for (int bi = 0; bi < cur; ++bi) {
        const float* lgb = logits + (size_t)bi * (L + 1) * c.vocab;
        const int* colsB = ids + (size_t)bi * cacheRows + P;
        gatherLogSoftmaxK<<<1, 256, 0, STREAM>>>(lgb, colsB, 1, c.vocab, L, lp1);
        gatherLogSoftmaxK<<<L, 256, 0, STREAM>>>(lgb + c.vocab, colsB, L, c.vocab, L, lp2);
        accumulateK<<<blocks((size_t)L * L), 256, 0, STREAM>>>(lp1, lp2, Pacc, L, logf(1e-30f));
      }
      done += cur;
    }
  } else
#endif
  {
    // Only the ids change between realisations. The prefix is causal. Each candidate sees exactly
    // the P prefix keys and its private slot, never an earlier candidate.
    std::vector<int> lim(cacheRows, P), ow(cacheRows, -1);
    for (int r = 0; r < P; ++r) lim[r] = r + 1;
    for (int r = P; r < cacheRows; ++r) ow[r] = r;
    CK(cudaMemcpyAsync(limit, lim.data(), cacheRows * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(own, ow.data(), cacheRows * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    for (int e = 0; e < ensemble; ++e) {
      Prompt pr = buildPrompt(c, aa, rng);
      if ((int)pr.ids.size() != P) { fprintf(stderr, "Error: prompt is %zu tokens, not %d\n", pr.ids.size(), P); return 1; }

      pr.ids.insert(pr.ids.end(), pr.posToken.begin(), pr.posToken.end());
      CK(cudaMemcpyAsync(ids, pr.ids.data(), cacheRows * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      mfold::forward(c, ids, joint ? cacheRows : P, K, V, cacheRows, 0, limit, joint ? own : nullptr,
                     0, 1, logits, joint ? P : 0);
      const float* contact = joint ? logits : logits + (size_t)(P - 1) * c.vocab;
      gatherLogSoftmaxK<<<1, 256, 0, STREAM>>>(contact, cols, 1, c.vocab, L, lp1);
      if (!joint) mfold::forward(c, cols, L, K, V, cacheRows, P, limit + P, own + P, P, 0, logits);
      gatherLogSoftmaxK<<<L, 256, 0, STREAM>>>(joint ? logits + c.vocab : logits, cols, L, c.vocab, L, lp2);

      accumulateK<<<blocks((size_t)L * L), 256, 0, STREAM>>>(lp1, lp2, Pacc, L, logf(1e-30f));
    }
  }
  CK(cudaStreamSynchronize(STREAM));
  *secsOut = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#if LF_MFOLD_FAST
  memReport("mfold: post-fold");
#endif

  std::vector<float> score = download(Pacc, (size_t)L * L);
  for (auto& v : score) v /= (float)ensemble;

  // every pair |i - j| >= 6, highest first: MarinFold's own record
  const std::vector<std::pair<int, int>> pairs = mfold::rankContactPairs(score, L, MIN_SEP, top);

  std::error_code ec;
  std::filesystem::create_directories(out, ec);
  if (ec) { fprintf(stderr, "Error: cannot create %s: %s\n", out.c_str(), ec.message().c_str()); return 1; }
  const std::string jsonPath = out + "/contacts.json";
  FILE* f = openOut(jsonPath, "w");
  bool wrote = false;
  try {
    wrote = mfold::writeContactsJson(f, name, L, MIN_SEP, ensemble, pairs, score);
  } catch (const std::exception& e) {
    std::fclose(f);
    lfFailJob("Error: cannot write " + jsonPath + ": " + e.what());
  }
  closeOut(f, jsonPath);
  if (!wrote) lfFailJob("Error: cannot write " + jsonPath);
  writeNpy(out + "/score.npy", score, {(size_t)L, (size_t)L});

  return 0;
}

// weights/mfold beside the binary. weights/ itself is cf-msap's, and is read only if it holds an older export of this model
static std::string defaultWeights() {
  char self[4096];
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  std::string dir = n > 0 ? std::string(self, n) : ".", first;
  dir = dir.substr(0, dir.rfind('/')) + "/weights";
  std::getline(std::ifstream(dir + "/model.idx"), first);
  return first.rfind("t f/mfold/", 0) == 0 && access((dir + "/mfold/model.idx").c_str(), R_OK) != 0 ? dir : dir + "/mfold";
}

// Both diagnostic paths use the supplied ids as embedding rows, and pos also selects logits columns.
static bool readTokens(const char* ids, const char* probe, const mfold::Config& c,
                       std::vector<int>& want, std::vector<int>& pos) {
  auto append = [&](const std::string& text, const char* field, std::vector<int>& dest) {
    const char* end = text.data() + text.size();
    unsigned v = 0;
    auto r = std::from_chars(text.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || c.vocab <= 0 || v >= (unsigned)c.vocab) {
      fprintf(stderr, "Error: %s: expected a token in [0, %d), got '%s'\n", field, c.vocab, text.c_str());
      return false;
    }
    if (c.ctx <= 0 || want.size() + pos.size() >= (size_t)c.ctx) {
      fprintf(stderr, "Error: %s: too many tokens for context %d\n", field, c.ctx);
      return false;
    }
    dest.push_back((int)v);
    return true;
  };
  if (probe) {
    std::ifstream f(probe);
    if (!f) { fprintf(stderr, "Error: --probe: cannot read %s\n", probe); return false; }
    std::string word;
    bool positions = false;
    if (f >> word && word == "ids") {
      while (f >> word) {
        if (word == "pos" && !positions) { positions = true; continue; }
        if (!append(word, positions ? "--probe pos" : "--probe ids", positions ? pos : want)) return false;
      }
    }
    if (f.bad() || want.empty() || pos.empty()) {
      fprintf(stderr, "Error: --probe needs non-empty 'ids ...' then 'pos ...'\n");
      return false;
    }
  } else {
    std::string list(ids);
    for (size_t i = 0; ; ) {
      size_t j = list.find(',', i);
      if (!append(list.substr(i, j - i), "--ids", want)) return false;
      if (j == std::string::npos) break;
      i = j + 1;
    }
  }
  return true;
}

int main(int argc, char** argv) {
  processSettings(argc, argv);
  FAST = true;
  std::string seqArg, fasta, out = "mfold-out", name, weights, batch;
  const char *idsArg = nullptr, *probe = nullptr;
  int ensemble = 1, top = 0, batchMax = LF_MFOLD_BATCH_MAX;
  uint64_t seed = 0;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { fputs(USAGE, stdout); return 0; }
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--seq=", 6)) seqArg = argv[i] + 6;
    else if (!strncmp(argv[i], "--fasta=", 8)) fasta = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--name=", 7)) {
      name = argv[i] + 7;      // single-record metadata only, never a directory
      if (name.empty()) { fprintf(stderr, "Error: --name cannot be empty\n"); return 1; }
    } else if (!strncmp(argv[i], "--ensemble=", 11)) { if (!lf::intFlag("--ensemble", argv[i] + 11, ensemble, 1)) return 1; }
    else if (!strncmp(argv[i], "--seed=", 7)) { if (!lf::seedFlag(argv[i] + 7, seed)) return 1; }
    else if (!strncmp(argv[i], "--top=", 6)) { if (!lf::intFlag("--top", argv[i] + 6, top, 0)) return 1; }
    else if (!strncmp(argv[i], "--weights=", 10)) {
      weights = argv[i] + 10;  // blank is not "absent": it would fold against the default checkpoint without a word
      if (weights.empty()) { fprintf(stderr, "Error: --weights= names no directory\n"); return 1; }
    }
    else if (!strncmp(argv[i], "--ids=", 6)) idsArg = argv[i] + 6;
    else if (!strncmp(argv[i], "--probe=", 8)) probe = argv[i] + 8;
    else if (!strncmp(argv[i], "--batch=", 8)) batch = argv[i] + 8;
#if LF_MFOLD_FAST
    else if (!strncmp(argv[i], "--batch-size=", 13)) { if (!lf::intFlag("--batch-size", argv[i] + 13, batchMax, 1)) return 1; }
#endif
    else if (!strcmp(argv[i], "--f32")) FAST = false;   // (the float32 reference path, for the oracle arm; processSettings
                                                        //  turns --exact into --f32 and drops --fast)
    else { fprintf(stderr, "Error: unknown flag %s\n\n%s", argv[i], USAGE); return 1; }
  }
  std::vector<int> want, pos;
  mfold::Config cc{};
  if (probe || idsArg) {
    if (probe && idsArg) { fprintf(stderr, "Error: choose --probe or --ids\n"); return 1; }
    if (weights.empty()) weights = defaultWeights();
    M.load(weights);
    cc = mfold::readConfig();
    if (!readTokens(idsArg, probe, cc, want, pos)) return 1;
    CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
    CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    M.upload(0);
  }
  if (probe) {      // (--probe=<ids.txt>: an explicit prompt, lp1 and lp2 written out - the oracle arm)
    int Pp = (int)want.size(), Lp = (int)pos.size(), cr = Pp + Lp;
    printf("probe: prefix %d tokens, %d positions\n", Pp, Lp);
    float* K = dallocT<float>((size_t)cc.layers * cr * cc.kvHeads * cc.headDim);
    float* V = dallocT<float>((size_t)cc.layers * cr * cc.kvHeads * cc.headDim);
    int* di = dallocT<int>(std::max(Pp, Lp)); int* dl = dallocT<int>(std::max(Pp, Lp));
    int* dw = dallocT<int>(Lp); int* dc = dallocT<int>(Lp);
    float* lg = dallocT<float>((size_t)std::max(Pp, Lp) * cc.vocab);      // (the prefill writes Pp rows)
    float* d1 = dallocT<float>(Lp); float* d2 = dallocT<float>((size_t)Lp * Lp);
    { std::vector<int> lim(Pp); for (int r = 0; r < Pp; ++r) lim[r] = r + 1;
      CK(cudaMemcpyAsync(di, want.data(), Pp * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dl, lim.data(), Pp * sizeof(int), cudaMemcpyHostToDevice, STREAM)); }
    mfold::forward(cc, di, Pp, K, V, cr, 0, dl, nullptr, 0, 1, lg);
    CK(cudaMemcpyAsync(dc, pos.data(), Lp * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    gatherLogSoftmaxK<<<1, 256, 0, STREAM>>>(lg + (size_t)(Pp - 1) * cc.vocab, dc, 1, cc.vocab, Lp, d1);
    { std::vector<int> lim(Lp), ow(Lp);
      for (int i = 0; i < Lp; ++i) { lim[i] = Pp; ow[i] = Pp + i; }
      CK(cudaMemcpyAsync(di, pos.data(), Lp * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dl, lim.data(), Lp * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dw, ow.data(), Lp * sizeof(int), cudaMemcpyHostToDevice, STREAM)); }
    mfold::forward(cc, di, Lp, K, V, cr, Pp, dl, dw, Pp, 0, lg);
    gatherLogSoftmaxK<<<Lp, 256, 0, STREAM>>>(lg, dc, Lp, cc.vocab, Lp, d2);
    CK(cudaStreamSynchronize(STREAM));
    writeNpy(out + "-lp1.npy", download(d1, Lp), {(size_t)Lp});
    writeNpy(out + "-lp2.npy", download(d2, (size_t)Lp * Lp), {(size_t)Lp, (size_t)Lp});
    printf("probe: wrote %s-lp1.npy and %s-lp2.npy\n", out.c_str(), out.c_str());
    return 0;
  }
  if (idsArg) {      // (--ids=1,2,3: the model alone, no prompt and no readout - the oracle arm's input)
    int R = (int)want.size();
    float* K = dallocT<float>((size_t)cc.layers * R * cc.kvHeads * cc.headDim);
    float* V = dallocT<float>((size_t)cc.layers * R * cc.kvHeads * cc.headDim);
    int* di = dallocT<int>(R); int* dl = dallocT<int>(R);
    std::vector<int> lim(R); for (int r = 0; r < R; ++r) lim[r] = r + 1;
    CK(cudaMemcpyAsync(di, want.data(), R * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(dl, lim.data(), R * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    float* lg = dallocT<float>((size_t)R * cc.vocab);      // (one causal pass: R rows)
    mfold::forward(cc, di, R, K, V, R, 0, dl, nullptr, 0, 1, lg);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float> h = download(lg + (size_t)(R - 1) * cc.vocab, cc.vocab);
    std::vector<int> ord(cc.vocab); for (int i = 0; i < cc.vocab; ++i) ord[i] = i;
    int count = std::min(8, cc.vocab);
    std::partial_sort(ord.begin(), ord.begin() + count, ord.end(), [&](int a2, int b2) {
      const bool na = std::isnan(h[a2]), nb = std::isnan(h[b2]);
      if (na != nb) return !na;
      return h[a2] > h[b2];
    });
    printf("logits[last] top%d:", count);
    for (int i = 0; i < count; ++i) printf(" %d:%.4f", ord[i], h[ord[i]]);
    double sum = 0; for (float v : h) sum += v;
    printf("\n  sum %.4f", sum);
    for (int i : {0, 143, 2844}) if (i < cc.vocab) printf("  logit[%d] %.4f", i, h[i]);
    printf("\n");
    return 0;
  }
  if (seqArg.empty() && fasta.empty() && batch.empty()) { fputs(USAGE, stderr); return 1; }
  if (ensemble < 1) { fprintf(stderr, "Error: --ensemble must be at least 1\n"); return 1; }
  std::string raw = batch.empty() ? (fasta.empty() ? seqArg : readFasta(fasta, name)) : std::string(MIN_SEP + 1, 'A');
  std::vector<int> aa = readSequence(raw);
  int L = (int)aa.size();
  if (L < MIN_SEP + 1) { fprintf(stderr, "Error: %d residues is too short to hold a |i - j| >= %d pair\n", L, MIN_SEP); return 1; }
  if (L > RING) { fprintf(stderr, "Error: %d residues is past contacts-v1's %d-index ring\n", L, RING); return 1; }
  if (name.empty()) name = "sequence";

  std::vector<std::pair<std::string, std::string>> records;
  if (!batch.empty()) records = readFastaAll(batch);
  if (weights.empty()) weights = defaultWeights();
  if (access((weights + "/model.idx").c_str(), R_OK) != 0) {
    fprintf(stderr, "Error: no MarinFold weights in %s: export them first with\n"
                    "  python3 dev/tools/export_mfold.py\n", weights.c_str());
    return 1;
  }
#if LF_MFOLD_FAST
  if (fastBf16Enabled()) {
    // Check model.idx metadata before M.load so FP32 block linears stay hostOnly on BF16 fast path.
    std::ifstream idx(weights + "/model.idx");
    int hd = 0, nh = 0, nkv = 0;
    for (std::string ln; std::getline(idx, ln); ) {
      std::istringstream in(ln); char k = 0; std::string nm; double val = 0;
      if ((in >> k >> nm >> val) && k == 'm') {
        if (nm == "meta/headDim") hd = (int)val;
        else if (nm == "meta/heads") nh = (int)val;
        else if (nm == "meta/kvHeads") nkv = (int)val;
      }
    }
    if (hd == 64 && nkv > 0 && nh == 4 * nkv) mfold_fast::registerHostOnly(weights);
  }
#endif
#if LF_MFOLD_FFN90
  if (M.hostOnly.empty()) (void)mfold::ffn90::registerHostOnly(weights);
#endif
  M.load(weights);
  mfold::Config c = mfold::readConfig();
  if (c.tokPosCount < RING || (long long)c.tokPos0 + RING > c.vocab) {
    fprintf(stderr, "Error: contacts-v1 needs %d position tokens at tokPos0=%d inside vocab=%d (got posCount=%d)\n",
            RING, c.tokPos0, c.vocab, c.tokPosCount);
    return 1;
  }
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
  M.upload(0);
#if LF_MFOLD_FAST
  if (fastBf16Enabled() && !M.hostOnly.empty() && c.layers > 0 && c.headDim == 64 && c.heads == 4 * c.kvHeads) {
    mfold_fast::prepareWeights(c);
  }
  memReport("mfold: post-upload");
#endif
#if LF_MFOLD_FFN90
  if (!M.hostOnly.empty() && c.layers > 0) {
    bool bf16Active = false;
#if LF_MFOLD_FAST
    bf16Active = fastBf16Enabled() && mfold_fast::st().ready;
#endif
    if (!bf16Active) mfold::ffn90::prepareWeights(c.layers, c.hidden, c.heads, c.kvHeads, c.headDim, c.inter);
  }
#endif
  if (2 * L + 9 > c.ctx) {
    fprintf(stderr, "Error: %d residues need %d tokens, past the model's %d\n", L, 2 * L + 9, c.ctx);
    return 1;
  }

  if (!batch.empty()) {      // every record in one process: the weights are read once, not once a protein
    double total = 0;
    int n = 0;
    for (auto& rec : records) {
      std::vector<int> ba = readSequence(rec.second);
      int bl = (int)ba.size();
      if (bl < MIN_SEP + 1 || bl > RING || 2 * bl + 9 > c.ctx) {
        fprintf(stderr, "  %s: %d residues, skipped\n", rec.first.c_str(), bl);
        continue;
      }
      double s1 = 0;
      if (int rc = foldOne(c, ba, rec.first, out + "/" + rec.first, ensemble, seed, top, &s1, batchMax)) return rc;
      total += s1; ++n;
      printf("  %-24s %4d residues  %.3f s\n", rec.first.c_str(), bl, s1);
    }
    if (n == 0) {
      fprintf(stderr, "Error: --batch skipped all %zu records in %s\n", records.size(), batch.c_str());
      return 1;
    }
    printf("mfold: %d proteins in %.2f s of compute -> %s\n", n, total, out.c_str());
    return 0;
  }
  double secs = 0;
  if (int rc = foldOne(c, aa, name, out, ensemble, seed, top, &secs, batchMax)) return rc;

  printf("mfold: %s, %d residues, %d realisation%s in %.2f s -> %s\n", name.c_str(), L, ensemble,
         ensemble == 1 ? "" : "s", secs, out.c_str());
  return 0;
}
