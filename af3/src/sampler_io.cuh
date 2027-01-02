#pragma once
// Host-only frame streaming and confidence file writers shared by af3.cu and sampler.cuh.
#include "common.cuh"
#include "confidence_output.cuh"
#include "matrixjson.cuh"
#include "frames.cuh"
#include "sampler_io_host.cuh"
#include "sampler_shared.cuh"
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sampler_pdb.cuh"

// --frames=DIR: selected sampler predictions (the denoised positions, the picture the page draws) written to
// DIR/frame-NNNN.pdb WITHOUT the fold waiting for it. The compute stream only snapshots the positions into a
// free slot of a small device ring (a device-to-device copy of a few hundred KB at most) and records an
// event; a second stream - the copy engine - waits on that event and copies the slot to pinned host memory;
// a host thread waits for THAT copy, writes the PDB through the input's template and frees the slot. When
// no slot is free (the writer has fallen behind) the frame is DROPPED: a frame is a picture, and the fold
// never waits for one. Frames are written whole (a temporary file renamed into place).
struct FrameStreamer {
  // 🔴 THE FRAMES ARE PLANNED, NOT CAUGHT: the host queues a fold's steps far ahead of the GPU (a 25-step
  // diffusion is enqueued in a few ms and runs for 50), so a slot cannot free before the next step is
  // offered - a ring of three caught 4 frames of 25. So at most MAX frames, evenly spaced and always the
  // last step, each with its own slot of the tap (common.cuh's AsyncTap, reserved before the fold).
  static constexpr int MAX = 25;
  std::string dir; size_t n3 = 0; int stride = 1, steps = 0, written = 0;
  std::vector<std::string> lines; std::vector<size_t> slots;     // the input's template.pdb, read once
  // OpenDDE: a residue slot's structural atom (residueAtomGather, host; -1 none) - its sampler walks the structural atoms
  // and its PDB gathers the residues' from them, so each frame must too, or every frame is scrambled (metal/af3's 4d26277)
  const int* gather = nullptr;
  std::vector<double> reference; double refCentre[3] = {};
  bool active = false;
  ~FrameStreamer() { if (active) try { finish(); } catch (...) {} }   // (left early: the first error is on its way out already)
  static bool isAtom(const std::string& l) { return l.size() >= 66 && (!l.compare(0, 4, "ATOM") || !l.compare(0, 6, "HETATM")); }
  static int planned(int steps) { return std::min(steps, MAX) + 1; }
  bool start(const std::string& d, size_t atoms3, int totalSteps, const int* residueAtomGather = nullptr, size_t gatherCount = 0) {
    gather = residueAtomGather;
    // The template always names residue slots, even when the sampled coordinates are in structural order.
    const size_t count = gather ? gatherCount : atoms3 / 3;
    std::ifstream tf(heldPath(DATA_DIR + "/template.pdb"));
    if (!tf) { fprintf(stderr, "frames: no %s/template.pdb, none written\n", DATA_DIR.c_str()); return false; }
    for (std::string l; std::getline(tf, l);) {
      lines.push_back(l);
      if (isAtom(l)) {
        size_t slot = 0;
        if (!parseTemplateSlot(l, templateSpill(l), slot))
          lfFailJob("invalid atom slot in template.pdb");
        if (slot >= count) lfFailJob("template.pdb slot " + std::to_string(slot) + " is outside the batch");
        slots.push_back(slot);
      }
    }
    dir = d; n3 = atoms3; steps = totalSteps;
    stride = std::max(1, (steps + MAX - 1) / MAX);
    FRAME_HOOK = [this](const float* p, int step, int) {
      if (step % stride == 0 || step == steps)
        TAP().offer({{p, n3 * 4}}, [this, step](const char* host, const std::vector<size_t>&) { write((const float*)host, step); });
    };
    active = true;
    return true;
  }
  // (the tap's thread) the template's atoms, superposed onto the first frame's - the page draws its own
  // sampler frames fitted to the first: the prediction moves as it settles, not as the walk rotates it
  void write(const float* x, int step) {
    std::vector<double> pts(slots.size() * 3);
    double c[3] = {};
    for (size_t a = 0; a < slots.size(); ++a) {
      const long at = gather ? gather[slots[a]] : (long)slots[a];
      for (int d = 0; d < 3; ++d) { pts[a * 3 + d] = at < 0 ? 0 : x[(size_t)at * 3 + d]; c[d] += pts[a * 3 + d] / slots.size(); }
    }
    for (size_t a = 0; a < slots.size(); ++a) for (int d = 0; d < 3; ++d) pts[a * 3 + d] -= c[d];
    if (reference.empty()) { reference = pts; for (int d = 0; d < 3; ++d) refCentre[d] = c[d]; }
    double R[9]; bestRotation(pts, reference, R);
    std::string out; out.reserve(lines.size() * 82);
    size_t a = 0; char buf[32];
    for (auto& line : lines) {
      if (a < slots.size() && isAtom(line)) {
        const double* p = &pts[a * 3];
        out += line.substr(0, 30);
        for (int d = 0; d < 3; ++d) {
          snprintf(buf, sizeof buf, "%8.3f", R[d * 3] * p[0] + R[d * 3 + 1] * p[1] + R[d * 3 + 2] * p[2] + refCentre[d]);
          out += buf;
        }
        out += templateFrameTail(line); out += '\n'; ++a;
      } else { out += line; out += '\n'; }
    }
    char name[64]; snprintf(name, sizeof name, "/frame-%04d.pdb", step);
    if (writeWhole(dir + name, out.data(), out.size())) ++written;
  }
  void finish() {
    if (active) { FRAME_HOOK = nullptr; active = false; }
    TAP().drain();
  }
};

// AlphaFold 3's confidence files beside a structure: <stem>_confidences.json (atom_plddts in the
// PDB's atom order, pae, token_chain_ids, token_res_ids) and <stem>_summary_confidences.json
// (ptm, iptm, ranking_score with AF3's disorder and clash terms - src/scores.cuh).
// <stem>_confidences.json and <stem>_summary_confidences.json, as the page's archive writes them
// (web/fold-archive.js): the per-atom pLDDTs in the PDB's atom order, the distogram's contact
// probabilities, the PAE; and the scalar scores with their per-chain and per-chain-pair forms, the
// TM ones reduced from the head's per-pair TM term (shared/heads/tm-score.js)
inline std::string confidencesStem(const std::string& pdbPath) {
  return pdbPath.size() > 4 && (pdbPath.substr(pdbPath.size() - 4) == ".pdb" || pdbPath.substr(pdbPath.size() - 4) == ".cif")
    ? pdbPath.substr(0, pdbPath.size() - 4) : pdbPath;
}
// A confidences file whose pages exist before its bytes do. A file's first write costs two to three times one onto pages
// that are there, and the last sample's file is the end of the fold's clock. Half of it - the contact matrix's text - is the
// trunk's, known before a sample's head has run, and what precedes it is the atoms' chain ids and their pLDDT, which prints as
// five characters unless it is below 10 or 100. So while the head runs, and where no file of that name exists: a temporary beside
// it (created exclusively, this sample's own) gets the contact text where it will stand if every pLDDT is of five, and zeros
// over what the PAE's text may take. When the head is in, its text goes onto those pages (the contact text again only if the
// head came out another length), the temporary is cut to its length and renamed. Any failure, and any name that exists
// already: the plain way. The bytes are the same (opus-55-opt-h100's fable #711)
struct ConfidencesAhead {
  int fd = -1;
  std::string path, temp;
  size_t ctAt = 0, ctSize = 0;               // where the contact text stands in it, and how long it is
  ConfidencesAhead() = default;
  ConfidencesAhead(const ConfidencesAhead&) = delete;
  ConfidencesAhead& operator=(const ConfidencesAhead&) = delete;
  ~ConfidencesAhead() { drop(); }
  void drop() {
    if (fd >= 0) { ::close(fd); fd = -1; }
    if (!temp.empty()) { ::unlink(temp.c_str()); temp.clear(); }       // (only ever this sample's temporary)
    ctSize = 0;
  }
  bool put(const char* p, size_t len, size_t at) {
    while (len) {
      const ssize_t w = ::pwrite(fd, p, len, (off_t)at);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w; at += (size_t)w; len -= (size_t)w;
    }
    return true;
  }
};
// how long the file's head is if every pLDDT prints as five characters (slots: the structure's atoms, in any order)
inline size_t confidencesHeadGuess(const std::vector<ScoreAtom>& atoms, int n, int dense, bool contacts) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  std::vector<size_t> idLen(n);
  for (int i = 0; i < n; ++i) idLen[i] = i > 0 && asym[i] == asym[i - 1] ? idLen[i - 1] : chainLabel(asym[i]).size() + 2;
  size_t len = strlen("{\"atom_chain_ids\": [") + strlen("],\n \"atom_plddts\": [") + strlen("],\n");
  for (size_t k = 0; k < atoms.size(); ++k) if (atoms[k].slot / dense < (size_t)n) len += (k ? 4 : 0) + idLen[atoms[k].slot / dense] + 5;
  if (contacts) len += strlen(" \"contact_probs\": ");
  return len;
}
inline void confidencesAhead(ConfidencesAhead& a, const std::string& pdbPath, size_t head, int n, const std::vector<std::string>* contactText) {
  try {
    a.path = confidencesStem(pdbPath) + "_confidences.json";
    struct stat st;
    if (::lstat(a.path.c_str(), &st) == 0 || errno != ENOENT) return;       // (a name that exists: the plain way)
    size_t ct = 0;
    if (contactText) for (auto& p : *contactText) ct += p.size();
    const size_t rest = (size_t)n * n * 7 + (size_t)n * 16 + 256;           // (the PAE's text and the tail, at most or nearly)
    // (the zeros reach past the file's end by a little, and a write over a file-size limit is a signal, not an error)
    struct rlimit lim;
    if (::getrlimit(RLIMIT_FSIZE, &lim) != 0 || (lim.rlim_cur != RLIM_INFINITY && (rlim_t)(head + ct + rest) > lim.rlim_cur)) return;
    static std::atomic<unsigned> serial{0};
    a.temp = a.path + ".part" + std::to_string((long)getpid()) + "-" + std::to_string(serial.fetch_add(1));
    a.fd = ::open(a.temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (a.fd < 0) { a.temp.clear(); return; }
    static const std::vector<char> zeros((size_t)1 << 20, 0);
    size_t at = 0;
    bool ok = true;
    auto fill = [&](size_t len) {
      for (; ok && len; ) { const size_t w = std::min(len, zeros.size()); ok = a.put(zeros.data(), w, at); at += w; len -= w; }
    };
    fill(head);
    if (contactText) {
      a.ctAt = at; a.ctSize = ct;
      for (auto& p : *contactText) { ok = ok && a.put(p.data(), p.size(), at); at += p.size(); }
    }
    fill(rest);
    if (!ok) a.drop();
  } catch (...) { a.drop(); }
}
// <stem>_confidences.json. paeText(): the PAE's text in pieces, asked for once the rest is ready
template <class PaeText>
inline void writeConfidencesFile(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                 const std::vector<float>& plddt, const std::vector<float>& contact,
                                 const std::vector<std::string>* contactText, PaeText&& paeText, bool detailContacts,
                                 ConfidencesAhead* ahead = nullptr) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  // into buffers and out in one pass: a fprintf a number was 27 ms of every sample's file (two 261 x 261 matrices)
  // (a matrix's rows formatted in ordered ranges on threads of their own, each range its own buffer, and the buffers
  // written in order - the bytes one thread wrote: one thread was 10.5 s for two 8,000 x 8,000 matrices)
  std::vector<std::string> id(n);
  for (int i = 0; i < n; ++i) { if (i > 0 && asym[i] == asym[i - 1]) id[i] = id[i - 1]; else { id[i] = "\""; id[i] += chainLabel(asym[i]); id[i] += "\""; } }
  std::string j;
  j.reserve(order.size() * 16 + 4096);
  j += "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; j += id[order[k] / dense]; }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; structure_detail::appendFixed2(j, plddt[order[k]]); }
  j += "],\n";
  std::vector<std::string> own;
  const std::vector<std::string>* ct = nullptr;
  if (detailContacts && !contact.empty()) {
    j += " \"contact_probs\": ";
    if (contactText) ct = contactText;
    else { own = matrixText2(contact.data(), n); ct = &own; }
  }
  const std::string mid = ct ? ",\n \"pae\": " : " \"pae\": ";
  std::string tail = ",\n \"token_chain_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += id[i]; }
  tail += "],\n \"token_res_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += std::to_string(res[i]); }
  tail += "]}\n";
  const std::vector<std::string> pae = paeText();
  if (ahead && ahead->fd >= 0) {
    size_t at = 0, ctLen = 0;
    bool ok = true;
    auto put = [&](const std::string& t) { ok = ok && ahead->put(t.data(), t.size(), at); at += t.size(); };
    put(j);
    if (ct) {
      for (auto& p : *ct) ctLen += p.size();
      if (ahead->ctSize && ahead->ctAt == at && ahead->ctSize == ctLen) at += ctLen;
      else for (auto& p : *ct) put(p);
    }
    put(mid);
    for (auto& p : pae) put(p);
    put(tail);
    ok = ok && ::ftruncate(ahead->fd, (off_t)at) == 0;
    const int fd = ahead->fd;
    ahead->fd = -1;
    ok = ::close(fd) == 0 && ok;
    if (ok && ::rename(ahead->temp.c_str(), ahead->path.c_str()) == 0) { ahead->temp.clear(); return; }
    ahead->drop();                             // (and the file the plain way, which names what is wrong)
  }
  FILE* f = openOut(stem + "_confidences.json", "w");
  auto put = [&](const std::string& t) { fwrite(t.data(), 1, t.size(), f); };
  put(j);
  if (ct) for (auto& p : *ct) put(p);
  put(mid);
  for (auto& p : pae) put(p);
  put(tail);
  closeOut(f, stem + "_confidences.json");
}
// the strongest predicted contact within and between chains, sequence neighbours out ([nc][nc], -1 where a pair has none):
// the trunk's, so the same in every sample's summary
inline std::vector<double> confidencesMaxContact(const std::vector<float>& contact, int n) {
  if (contact.empty()) return {};
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
#if LF_AF3_SAMPLER_IO_FAST
  return sampler_io_host::computeMaxContact(contact.data(), n, L, res);
#else
  const int nc = L.nc();
  std::vector<double> mx((size_t)nc * nc, -1);
  for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
    int a = L.of[i], b = L.of[j];
    if (a < 0 || b < 0 || (a == b && std::abs(res[i] - res[j]) <= 6)) continue;
    double v = contact[(size_t)i * n + j];
    if (v > mx[(size_t)a * nc + b]) mx[(size_t)a * nc + b] = mx[(size_t)b * nc + a] = v;
  }
  return mx;
#endif
}
// the minimum PAE over ordered pairs, row in one chain and column in the other; only a token with a frame has a row
inline std::vector<double> confidencesPaeMin(const float* pae, int n) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
  const int nc = L.nc();
  const std::vector<char> frame = tokenFrameMask(n);
#if LF_AF3_SAMPLER_IO_FAST
  const std::vector<int> at = sampler_io_host::mapAsymToChain(asym, n, L.ids);
  return sampler_io_host::computePaeMin(pae, n, nc, at.data(), frame.data());
#else
  std::vector<int> at(n), cut;                  // (each token's chain by its id, and the ends of the runs of one chain)
  for (int i = 0; i < n; ++i) at[i] = (int)(std::find(L.ids.begin(), L.ids.end(), asym[i]) - L.ids.begin());
  for (int i = 1; i <= n; ++i) if (i == n || at[i] != at[i - 1]) cut.push_back(i);
  const int parts = matrixjson::hostThreads((size_t)n, 256);
  std::vector<std::vector<float>> part(parts, std::vector<float>((size_t)nc * nc, INFINITY));
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      if (!frame[i] || at[i] >= nc) continue;
      const float* row = pae + (size_t)i * n;
      for (size_t r = 0; r < cut.size(); ++r) {
        const int j0 = r ? cut[r - 1] : 0, b = at[j0];
        if (b >= nc) continue;
        float& to = part[k][(size_t)at[i] * nc + b];
        float m = to;
        for (int j = j0; j < cut[r]; ++j) m = row[j] < m ? row[j] : m;
        to = m;
      }
    }
  });
  std::vector<double> mn((size_t)nc * nc, INFINITY);
  for (auto& p : part) for (size_t q = 0; q < mn.size(); ++q) mn[q] = std::min(mn[q], (double)p[q]);
  return mn;
#endif
}
// <stem>_summary_confidences.json (maxContact: confidencesMaxContact's, or null: made here)
inline void writeConfidencesSummary(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                    const std::vector<float>& plddt, const std::vector<float>& pae,
                                    const std::vector<float>& tmTerm, const std::vector<float>& contact,
                                    double ptm, double iptm, double ranking, double meanPlddt,
                                    bool hasClash, double fractionDisordered, double ptmRna = NAN,
                                    const std::vector<double>* maxContact = nullptr) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const float* seq = M.f("batch.seqMask");
  auto chainId = [](int a) { return chainLabel(a); };   // (the job's own ids: structure.h)
  // the chains, by asym id; chain_pair_iptm, chain_ptm and chain_iptm as AlphaFold 3 defines them (cpp/featurise/ptm.h,
  // every port's): tmTerm the INTERFACE term (confidence.cuh's tmChainK), anchored on the tokens with frames
  const ptm::Layout L = ptm::layout(asym, seq, n);
  const std::vector<int>& chains = L.ids;
  const int nc = L.nc();
  const std::vector<char> frame = tokenFrameMask(n);
  ptm::Chains cs;
  std::vector<double> mn;
#if LF_AF3_SAMPLER_IO_FAST
  const std::vector<int> at = sampler_io_host::mapAsymToChain(asym, n, chains);
  auto paeMin = matrixjson::spawn([&] { mn = sampler_io_host::computePaeMin(pae.data(), n, nc, at.data(), frame.data()); });
  if (!tmTerm.empty()) cs = ptm::reduceRows(sampler_io_host::computeTmRowSums(tmTerm.data(), n, L).data(), n, L, frame.data());
  std::vector<double> mxOwn;
  if (!contact.empty() && !maxContact) mxOwn = sampler_io_host::computeMaxContact(contact.data(), n, L, M.i("batch.residueIndex"));
  const std::vector<double> chainPlddt = sampler_io_host::computeChainPlddt(order, n, dense, plddt.data(), asym, chains, at.data());
  std::vector<std::string> labels;
  for (int a = 0; a < nc; ++a) labels.push_back(chainId(chains[a]));
  paeMin.get();
  // (chain_ids: one entry per CHAIN, in the order of chain_pair_iptm and chain_ptm - AlphaFold 3's since
  // google-deepmind/alphafold3 97de3b2; token_chain_ids is the per-token list)
  const std::string text = sampler_io_host::buildSummaryJson(nc, labels, !tmTerm.empty(), cs, !contact.empty(),
                                                             maxContact ? *maxContact : mxOwn, chainPlddt, mn, ptm, iptm, ranking,
                                                             meanPlddt, hasClash, fractionDisordered, ptmRna);
  FILE* f = openOut(stem + "_summary_confidences.json", "w");
  fwrite(text.data(), 1, text.size(), f);
#else
  auto paeMin = matrixjson::spawn([&] { mn = confidencesPaeMin(pae.data(), n); });
  if (!tmTerm.empty()) {
    // (ptm::chainScores: its row sums - each anchor's row summed per chain in j order, no row touching another's - by row
    // ranges, then the same reduction)
    std::vector<double> rows((size_t)n * nc, 0.0);
    matrixjson::forRanges(n, matrixjson::hostThreads((size_t)n, 256), [&](int, int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        if (L.of[i] < 0) continue;
        double* r = rows.data() + (size_t)i * nc;
        for (int j = 0; j < n; ++j) if (L.of[j] >= 0) r[L.of[j]] += tmTerm[(size_t)i * n + j];
      }
    });
    cs = ptm::reduceRows(rows.data(), n, L, frame.data());
  }
  else { cs.pair.assign((size_t)nc * nc, NAN); cs.ptm.assign(nc, NAN); cs.iptm.assign(nc, NAN); }
  const std::vector<double>& chainPtm = cs.ptm; const std::vector<double>& chainIptm = cs.iptm; const std::vector<double>& pairIptm = cs.pair;
  auto num = [](FILE* f, double v) { if (std::isfinite(v)) fprintf(f, "%.2f", v); else fprintf(f, "null"); };
  FILE* f = openOut(stem + "_summary_confidences.json", "w");
  // chain_ids: one entry per CHAIN, in the order of chain_pair_iptm and chain_ptm (AlphaFold 3 since
  // google-deepmind/alphafold3 97de3b2; one per token before it) - token_chain_ids is the per-token list
  fprintf(f, "{\n  \"chain_ids\": [");
  for (int a = 0; a < nc; ++a) fprintf(f, "%s\"%s\"", a ? ", " : "", chainId(chains[a]).c_str());
  fprintf(f, "],\n");
  if (!tmTerm.empty()) {
    fprintf(f, "  \"chain_pair_iptm\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) {
        if (b) fprintf(f, ", ");
        num(f, pairIptm[(size_t)a * nc + b]);
      }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  if (!contact.empty()) {
    std::vector<double> mxOwn;
    if (!maxContact) mxOwn = confidencesMaxContact(contact, n);
    const std::vector<double>& mx = maxContact ? *maxContact : mxOwn;
    fprintf(f, "  \"chain_pair_max_contact\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mx[(size_t)a * nc + b] < 0 ? NAN : mx[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  {   // mean atom pLDDT per chain, over the structure's atoms
    std::vector<double> sum(nc, 0), cnt(nc, 0);
    for (size_t k = 0; k < order.size(); ++k) {
      int a = (int)(std::find(chains.begin(), chains.end(), asym[order[k] / dense]) - chains.begin());
      float v = plddt[order[k]];
      if (a < nc) { sum[a] += v; cnt[a] += 1; }
    }
    fprintf(f, "  \"chain_plddt\": [");
    for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, cnt[a] ? sum[a] / cnt[a] : NAN); }
    fprintf(f, "],\n");
    if (!tmTerm.empty()) {
      fprintf(f, "  \"chain_ptm\": [");
      for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainPtm[a]); }
      fprintf(f, "],\n");
      if (nc > 1) {
        fprintf(f, "  \"chain_iptm\": [");
        for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainIptm[a]); }
        fprintf(f, "],\n");
      }
    }
    paeMin.get();
    fprintf(f, "  \"chain_pair_pae_min\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mn[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
    if (std::isfinite(iptm)) fprintf(f, "  \"iptm\": %.2f,\n", iptm);
    fprintf(f, "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n", ptm, ranking);
    if (std::isfinite(ptmRna)) fprintf(f, "  \"ptm_rna\": %.2f,\n", ptmRna);   // (Nucleo's: pTM over the RNA tokens)
    fprintf(f, "  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
            fractionDisordered, hasClash ? 1.0 : 0.0, meanPlddt);
  }
#endif
  closeOut(f, stem + "_summary_confidences.json");
}
// both files
inline void writeConfidences(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                             const std::vector<float>& plddt, const std::vector<float>& pae,
                             const std::vector<float>& tmTerm, const std::vector<float>& contact,
                             double ptm, double iptm, double ranking, double meanPlddt,
                             bool hasClash, double fractionDisordered,
                             const std::vector<std::string>* contactText = nullptr, std::vector<std::string> paeText = {},
                             double ptmRna = NAN, bool detail = true, bool detailContacts = true) {
  matrixjson::Task<void> writing;
  if (detail)
    writing = matrixjson::spawn([&, ids = chainNames(), failThrows = lfdone::failThrows] {
      struct Set { bool prev; ~Set() { lfdone::failThrows = prev; } } set{lfdone::failThrows};
      lfdone::failThrows = failThrows;
      chainNames() = ids;
      writeConfidencesFile(pdbPath, order, n, dense, plddt, contact, contactText,
                           [&] { return paeText.empty() ? matrixText2(pae.data(), n) : std::move(paeText); }, detailContacts);
    });
  writeConfidencesSummary(pdbPath, order, n, dense, plddt, pae, tmTerm, contact, ptm, iptm, ranking, meanPlddt, hasClash,
                          fractionDisordered, ptmRna);
  if (writing.valid()) writing.get();
}
