// The AF3 lineage's training, in CUDA - the core every recipe shares: the whole training network assembled from a bundle
// (af3embed.cuh, af3tmpl.cuh, af3.cuh, af3denoise.cuh, af3conf.cuh), the example's preparation, the step, the
// optimiser, the checkpoints and data parallelism. A recipe (a struct the core is a template over) decides what is the
// method's own: its crop settings, the rollout's sampler and steps, the truth each loss reads, the losses and their
// weights, which parameters train, its learning rate, and what its smoke gate asks. Two, each a binary:
//   grad/train-of3     recipe_of3.h     OpenFold3's (openfold3/projects/of3_all_atom; OpenBind-0 is OpenFold3 v0.5.0) -
//                                       AlphaFold 3's parameters train by it too, its own training code unpublished
//   grad/train-boltz2  recipe_boltz2.h  Boltz-2's, in its two stages (--stage=structure|confidence), on Boltz-2's own
//                                       parameters (--source)
//
// A step, an example at a time (OpenFold3's model.py OpenFold3.forward, runner.py _training_step_manual_clip):
//   the example   one of --examples (a line each: `input truth [resolution=X] [weight=W] [preferred=i[,j]]`, as
//                 grad/make_of3_example.py writes them), drawn by weight; cropped to --crop tokens (384) by OpenFold3's
//                 three strategies (contiguous, spatial, spatial-interface - the recipe's weights - whole when it fits),
//                 after a chain crop where the recipe asks
//   dropout       pair 0.25 (the triangle updates rowwise, the ending attention columnwise) in every pairformer-style
//                 stack and MSA 0.15 on the pair-weighted averaging, fresh masks a step (--no-dropout: off)
//   the trunk     1 + U{0..3} cycles, the gradient through the last; each cycle's MSA a fresh 1024 rows (the valid
//                 rows in a random order, then invalid ones: MSAModuleEmbedder._subsample_all_msa)
//   the rollout   the recipe's sampler and steps, one sample, no gradient (where the recipe has one); on it the truth
//                 the recipe chooses for the confidence head, which runs on it with every input detached (pLDDT, PDE,
//                 PAE, experimentally resolved)
//   diffusion     --samples (the recipe's) noised copies of the augmented truth, sigma = 16 exp(-1.2 + 1.5 N(0, 1))
//   the losses    the recipe's, on the host
//   the update    of3train.cuh: the example's gradient clipped to norm 10 and accumulated, Adam (0.9, 0.95) - AdamW
//                 with the recipe's decay - after --batch examples with OpenFold3's warmup and decay, the EMA (0.999);
//                 --save / --resume
//
// --check-perm=k disguises example k (copies relabelled, symmetric components renamed) and the permutation must undo it.
// Before training it holds its trunk to af3's runTrunk on the first example (pass 0 and three recycled passes)
// - the composition this file writes, against the port's - and every example's recomputed atom windows to the
// featuriser's own (the windows a crop rebuilds are the same function).
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-of3 grad/train_of3.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
//   (grad/train-boltz2: grad/train_boltz2.cu, the same)
//   grad/train-of3 --bundle=model-openbind0-f32 --family=openbind0 --examples=<file> [--steps=N] [--batch=1]
//       [--crop=384] [--samples=N] [--lr=X] [--warmup=N] [--max-recycles=N] [--save=<ckpt>] [--save-every=N]
//       [--resume=<ckpt>] [--seed=1] [--init=bundle|of3] [--tf32] [--bf16] [--bf16-confidence] [--mem] [--diffusion-saves=auto|keep|recompute] [--offload-pairs] [--transition-chunk=64] [--no-dropout] [--max-kept-saves=N] [--val=<file>] [--smoke]
//       [--sample-batch=8|auto] [--source=<map>]   and the recipe's own: train-of3 [--bond=0], train-boltz2 [--stage=structure|confidence]
// --check-tc-bwd=k: the tcgen05 grid backward's gradients against bwdBf's (the example cropped)
// --check-ckpt=k / --check-perm=k / --check-bf16=k / --check-chunk=k: the recomputation, the truth's permutation, the bf16 trunk and the chunked transitions held
// to their references on example k.
// --init=of3: OpenFold3's from-scratch initialisation instead of the bundle's weights.
// --smoke: the gate's short run - before and after, on the first example whole and on fixed draws, the recipe's
// measure: the loss above its floor (smooth LDDT's 0.196 a weight) must halve, unless the recipe asks otherwise.
#include <array>
#include <filesystem>
#include <sys/wait.h>
#include <fcntl.h>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <tuple>
#include <optional>
#include <random>
#include <sstream>
#include <unordered_map>
#include "../af3/src/trunk.cuh"
#include "../af3/src/diffusion.cuh"
#include "../af3/src/sampler.cuh"
#include "../af3/src/profile.cuh"
#include "../cpp/featurise/af3_weights.h"
#include "../cpp/featurise/featurise.h"
#include "../cpp/featurise/tables.h"
#include "adam.cuh"
#include "af3conf.cuh"
#include "af3denoise.cuh"
#include "af3embed.cuh"
#include "af3tmpl.cuh"
#include "of3loss.h"
#include "of3perm.h"
#include "pxloss.h"
#include "rf3loss.h"
#include "of3train.cuh"
#include "boltz2source.cuh"

namespace g = grad;

// the rollout's step on the device (train-of3's rollout): the centre of the live atoms; the augmented, noised positions
// (as the host made them: R (x - centre) + t + inj noise, zero where an atom is not predicted); the Euler update
struct RolloutStep { double R[9], tr[3], tHat, inj, coef; };
__global__ void rolloutCentreK(const double* xs, const float* mask, int A, double invLive, double* cen) {
  __shared__ double s[3][256];
  double a[3] = {0, 0, 0};
  for (int i = threadIdx.x; i < A; i += blockDim.x)
    if (mask[i] > 0) for (int c = 0; c < 3; ++c) a[c] += xs[(size_t)i * 3 + c] * invLive;
  for (int c = 0; c < 3; ++c) s[c][threadIdx.x] = a[c];
  __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) {
    if ((int)threadIdx.x < w) for (int c = 0; c < 3; ++c) s[c][threadIdx.x] += s[c][threadIdx.x + w];
    __syncthreads();
  }
  if (threadIdx.x < 3) cen[threadIdx.x] = s[threadIdx.x][0];
}
// (the step's draws and its denoiser scalars read off the device, the step counter advanced: one captured step
// replayed for every step after the first two - its kernels' arguments the same each time)
__global__ void rolloutPickK(const RolloutStep* steps, const g::real* scals, int* k, RolloutStep* st, g::real* scal) {
  if (threadIdx.x || blockIdx.x) return;
  *st = steps[*k];
  for (int j = 0; j < 4; ++j) scal[j] = scals[(size_t)*k * 4 + j];
  ++*k;
}
__global__ void rolloutNoiseK(const double* xs, const float* mask, const double* noise, const double* cen, const RolloutStep* stp,
                              const int* k, int A, double* noisy, g::real* xd) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= A) return;
  const RolloutStep& st = *stp;
  noise += (size_t)(*k - 1) * A * 3;
  for (int p = 0; p < 3; ++p) {
    double v = 0;
    if (mask[i] > 0) {
      v = st.tr[p];
      for (int c = 0; c < 3; ++c) v += st.R[p * 3 + c] * (xs[(size_t)i * 3 + c] - cen[c]);
      v += st.inj * noise[(size_t)i * 3 + p];
    }
    noisy[(size_t)i * 3 + p] = v;
    xd[(size_t)i * 3 + p] = (g::real)v;
  }
}
__global__ void rolloutUpdateK(const double* noisy, const g::real* den, const RolloutStep* st, size_t n, double* xs) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) xs[i] = noisy[i] + st->coef * (noisy[i] - (double)den[i]);
}
static g::real* dzeros(size_t n) { g::real* p; GK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(g::real))); GK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(g::real))); return p; }

// --mem: after each phase of a step, the arena's high-water mark over the phase, what it holds, and the device's use
static bool MEM_REPORT = false;
// the tcgen05 grid backward on or off (flash_tc5.cuh's TCB; a float64 build includes no flash kernel)
static void setTcBwd(bool on) {
#ifndef GRAD_F64
  grad::flash::TCB = on;
#else
  (void)on;
#endif
}
static bool profileStep = false;   // --profile
static void memPhase(const char* what) {
  if (!MEM_REPORT) return;
  GK(cudaDeviceSynchronize());
  size_t f, t; GK(cudaMemGetInfo(&f, &t));
  int dev; GK(cudaGetDevice(&dev)); cudaMemPool_t pool; GK(cudaDeviceGetDefaultMemPool(&pool, dev));
  uint64_t pooled = 0; GK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &pooled));
  fprintf(stderr, "  mem %-26s arena: phase high %6.2f GB, held %6.2f GB; stream pool %5.2f GB; device %6.2f GB\n", what,
          grad::ARENA.high / 1e9, grad::ARENA.held() / 1e9, pooled / 1e9, (t - f) / 1e9);
  grad::ARENA.high = grad::ARENA.used;
}

// ---- an example, on the host, at its full size
struct Example {
  std::string input, truthPath;
  double resolution = -1, weight = 1;          // (no resolution: the confidence losses off)
  std::vector<int> preferred;                  // OpenFold3's preferred chain or interface (asym ids), empty for none
  int n = 0, dense = 0, profW = 0, P = 0;
  std::vector<int> aatype, ri, ti, asym, ent, sym, isDna, isRna, isLigand, isMod, refElement, names, uid, pbSlot;
  // (idNames: the atoms' own names, what a truth, bonds, perms or conformers file names them by - the input's display
  // names, where its model names differ: rf3 renames an atomised atom to its element, C25 to C)
  std::vector<int> idNames;
  // (keyAsym: the chain a truth, bonds, perms or conformers file names a token by - the job's own; rf3's featuriser
  // moves an atomised residue bonded to a ligand into the ligand's chain id, its residue still the polymer's)
  std::vector<int> keyAsym;
  std::vector<float> profile, delMean, seqMask, refPos, refMask, refCharge, predMask, bonds, orders;
  std::vector<int> msaCode; std::vector<float> msaDel, msaMask;      // the MSA pool [P][n]
  std::vector<char> msaPaired;                 // [P]: a row of the featuriser's paired block (the query's among them)
  std::vector<unsigned char> msaPairedCell;    // [P][n]: the is_paired feature, where the input has it (batch.msaPairedBits)
  // a slot: the nine-projection embedder's geometry, or (fused: boltz2, protenix2, rf3) its sparse feature rows - K
  // (column, value) pairs a token pair, as the featuriser writes them
  struct Slot { double repeat = 0; std::vector<int> aatype, bin, fidx; std::vector<float> pb, uv, bb, fval; bool geo = false; int K = 0; };
  std::vector<Slot> slots; int templates = 0, featureWidth = 0;
  std::vector<double> xt, gm;                  // the truth [atoms * 3] and its resolved mask [atoms]
  std::vector<double> bf;                      // the truth's B-factors [atoms] (0 where the truth file has none)
  std::string permsPath, confsPath, bondsPath, set = "pdb";
  // (the line it was loaded from; featuriser=: the featuriser's arguments that made its input, one a line with {out} its
  // directory - an entry re-featurised per draw, train-rf3's random atomisation; mirror=: the line of its mirror image,
  // make_of3_example.py --mirror's - loaded beside it, RF3's mirroring draws it)
  std::string line, featArgs, mirrorPath;
  std::string chiralsPath;   // (chirals=: RF3's chirality centres by component and atom name, rf3_chirals.py's)
  std::shared_ptr<const Example> mirror;
  px::Bonds atomBonds;                     // (bonds=: the covalent ligand-polymer bonds, atom slots - pxloss.h)
  // (rf3's chirality centres - the input's chiral.centers and chiral.angles: four atom slots and the ideal signed angle)
  std::vector<std::array<int, 4>> chiral; std::vector<float> chiralAngle; bool chiralIn = false;
  int copies = 1; bool ion = false;            // (the datapoint's copies in the entry, and whether an ion is in it)
  std::string method;                          // (the entry's experimental method, make_of3_example.py's)
  // OpenFold3's fresh conformers (make_of3_example.py's conformers.txt: RDKit ETKDGv3 runs, random seeds, per component):
  // a component instance (asym, residue) -> its code, and a code -> conformers, each atom name -> position
  std::map<std::pair<int, int>, std::string> componentOf;
  std::shared_ptr<std::map<std::string, std::vector<std::map<std::string, std::array<float, 3>>>>> conformers;        // OpenFold3's dataset: pdb, monomer, rna (distillation), disordered
  of3::PermInput perm;                         // the whole entry, for the truth's permutation (of3perm.h)
  size_t atoms() const { return (size_t)n * dense; }
};

template <class T> static std::vector<T> copyOf(const T* p, size_t n) { return std::vector<T>(p, p + n); }

// the atom windows of a token layout (featurise.h's own atomGathers: what the featuriser built, rebuilt for a crop)
static lf::Batch windows(const Example& e, bool padded, bool qblock) {
  lf::Batch b; b.tokens = e.n; b.dense = e.dense;
  std::vector<int> real;
  for (size_t i = 0; i < e.atoms(); ++i) if (e.predMask[i] > 0) real.push_back((int)i);
  lf::atomGathers(b, real, e.pbSlot, padded, qblock);
  return b;
}

// one line of --examples into M and out of it: the input's keys replace the last example's whole (an input's
// `batch.`, `template.` and `job.` keys - a key one input has and the next lacks must not survive), then its arrays
// a line's own fields (resolution, weight, preferred, perms, set) onto an example
static void applyFields(Example& e, const std::string& line) {
  e.line = line;
  e.resolution = -1;
  e.weight = 1;
  e.preferred.clear();
  e.permsPath.clear();
  e.confsPath.clear();
  e.bondsPath.clear();
  e.featArgs.clear();
  e.mirrorPath.clear();
  e.chiralsPath.clear();
  e.set = "pdb";
  e.copies = 1;
  e.ion = false;
  e.method.clear();
  std::istringstream ls(line);
  std::string skip, kv;
  ls >> skip >> skip;
  while (ls >> kv) {
    const size_t eq = kv.find('=');
    const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
    if (k == "resolution") e.resolution = atof(v.c_str());
    else if (k == "weight") e.weight = atof(v.c_str());
    else if (k == "preferred") { std::stringstream ss(v); std::string x; while (std::getline(ss, x, ',')) e.preferred.push_back(atoi(x.c_str())); }
    else if (k == "perms") e.permsPath = v;
    else if (k == "conformers") e.confsPath = v;
    else if (k == "bonds") e.bondsPath = v;
    else if (k == "featuriser") e.featArgs = v;
    else if (k == "mirror") e.mirrorPath = v;
    else if (k == "chirals") e.chiralsPath = v;
    else if (k == "set") {
      e.set = v;
      if (v != "pdb" && v != "monomer" && v != "rna" && v != "disordered" && v != "afdb" && v != "nacomplex") { fprintf(stderr, "example %s: set=%s is not pdb, monomer, rna, disordered, afdb or nacomplex\n", e.input.c_str(), v.c_str()); exit(1); }
    }
    else if (k == "copies") e.copies = std::max(1, atoi(v.c_str()));
    else if (k == "ion") e.ion = atoi(v.c_str()) != 0;
    else if (k == "method") e.method = v;
    else { fprintf(stderr, "example %s: unknown field %s\n", e.input.c_str(), kv.c_str()); exit(1); }
  }
}
static Example loadExample(const std::string& line, bool padded, bool qblock, bool quiet = false) {
  Example e;
  e.line = line;
  { std::istringstream ls(line); ls >> e.input >> e.truthPath; }
  applyFields(e, line);
  for (auto it = M.index.begin(); it != M.index.end();) {
    const std::string& k = it->first;
    if (!k.compare(0, 6, "batch.") || !k.compare(0, 9, "template.") || !k.compare(0, 4, "job.") || !k.compare(0, 7, "oracle.") ||
        !k.compare(0, 7, "chiral."))   // (rf3's chirality centres: the input's, as its batch is)
      it = M.index.erase(it);
    else ++it;
  }
  M.load(e.input);
  e.n = (int)M.meta("batch.tokens"); e.dense = (int)M.meta("batch.dense");
  const int n = e.n; const size_t A = e.atoms(), nn = (size_t)n * n;
  e.profW = (int)(M.len("batch.profile") / n);
  e.aatype = copyOf(M.i("batch.aatype"), n); e.profile = copyOf(M.f("batch.profile"), (size_t)n * e.profW);
  e.delMean = copyOf(M.f("batch.deletionMean"), n); e.seqMask = copyOf(M.f("batch.seqMask"), n);
  e.ri = copyOf(M.i("batch.features.residueIndex"), n); e.ti = copyOf(M.i("batch.features.tokenIndex"), n);
  e.asym = copyOf(M.i("batch.features.asymId"), n); e.ent = copyOf(M.i("batch.features.entityId"), n);
  e.sym = copyOf(M.i("batch.features.symId"), n);
  e.isDna = copyOf(M.i("batch.isDna"), n); e.isRna = copyOf(M.i("batch.isRna"), n);
  e.isLigand = copyOf(M.i("batch.isLigand"), n); e.isMod = copyOf(M.i("batch.isModified"), n);
  e.refPos = copyOf(M.f("batch.refPos"), A * 3); e.refMask = copyOf(M.f("batch.refMask"), A);
  e.refCharge = copyOf(M.f("batch.refCharge"), A); e.predMask = copyOf(M.f("batch.predDenseAtomMask"), A);
  e.refElement = copyOf(M.i("batch.refElement"), A); e.names = copyOf(M.i("batch.refAtomNameChars"), A * 4);
  e.idNames = M.has("batch.displayAtomNameChars") ? copyOf(M.i("batch.displayAtomNameChars"), A * 4) : e.names;
  e.keyAsym = e.asym;
  if (M.has("batch.residueOfToken") && M.has("batch.chainOfResidue")) {
    const int* rot = M.i("batch.residueOfToken"); const float* cor = M.f("batch.chainOfResidue");
    const size_t nr = M.at("batch.chainOfResidue").length;
    for (int t = 0; t < n; ++t) if (rot[t] >= 0 && (size_t)rot[t] < nr) e.keyAsym[t] = (int)cor[rot[t]] + 1;
  }
  e.uid = copyOf(M.i("batch.refSpaceUid"), A);
  if (M.has("batch.bondMatrix")) e.bonds = copyOf(M.f("batch.bondMatrix"), nn);
  if (M.has("batch.bondOrderMatrix")) e.orders = copyOf(M.f("batch.bondOrderMatrix"), nn);
  {
    const int* pi = M.i("batch.tokenAtomsToPseudoBeta.indices"); const float* pmk = M.f("batch.tokenAtomsToPseudoBeta.mask");
    e.pbSlot.assign(n, -1);
    for (int t = 0; t < n; ++t) if (pmk[t] > 0) e.pbSlot[t] = pi[t] - t * e.dense;
  }
  // the MSA pool, unpacked
  {
    lf::MsaPoolView pool;
    if (M.has("batch.msaPacked")) { pool.packed = M.i("batch.msaPacked"); e.P = (int)(M.len("batch.msaPacked") / n); }
    else { pool.codes = M.i("batch.msa"); pool.deletion = M.f("batch.deletionMatrix"); pool.mask = M.f("batch.msaMask"); e.P = (int)(M.len("batch.msa") / n); }
    e.msaCode.resize((size_t)e.P * n); e.msaDel.resize((size_t)e.P * n); e.msaMask.resize((size_t)e.P * n);
    for (int r = 0; r < e.P; ++r)
      lf::unpackMsaRow(pool, r, n, &e.msaCode[(size_t)r * n], &e.msaDel[(size_t)r * n], &e.msaMask[(size_t)r * n]);
    const int paired = M.has("batch.pairedRows") ? std::max(1, (int)M.meta("batch.pairedRows")) : 1;
    e.msaPaired.assign(e.P, 0); for (int r = 0; r < std::min(paired, e.P); ++r) e.msaPaired[r] = 1;
    if (M.meta("batch.msaPairedBits", 0) > 0) for (size_t k = 0; k < (size_t)e.P * n; ++k) e.msaPairedCell.push_back((pool.packed[k] >> 17) & 1);
  }
  // the template slots
  {
    const int passes = (int)M.meta("template.passes");
    e.templates = (int)M.meta("template.templates");
    e.slots.resize(passes);
    for (int k = 0; k < passes; ++k) {
      const std::string S_ = "template." + std::to_string(k) + ".";
      auto& s = e.slots[k];
      s.repeat = M.meta(S_ + "repeat");
      s.aatype = copyOf(M.i(S_ + "aatype"), n);
      if (M.has(S_ + "featuresIdx")) {          // (fused: padding can weigh too, but sets the same columns for every pair)
        s.K = (int)M.meta(S_ + "featuresK");
        s.fidx = copyOf(M.i(S_ + "featuresIdx"), nn * s.K); s.fval = copyOf(M.f(S_ + "featuresVal"), nn * s.K);
        s.geo = s.repeat > 0 && !std::equal(s.fidx.begin() + s.K, s.fidx.end(), s.fidx.begin());
        e.featureWidth = (int)M.meta("template.featureWidth");
      } else if (M.has(S_ + "distogramBin")) {
        s.geo = true;
        s.bin = copyOf(M.i(S_ + "distogramBin"), nn); s.pb = copyOf(M.f(S_ + "pseudoBetaMask2d"), nn);
        s.uv = copyOf(M.f(S_ + "unitVector"), nn * 3); s.bb = copyOf(M.f(S_ + "backboneMask2d"), nn);
      }
    }
  }
  // the truth: `chain residue name x y z [b]`, chain the asymId, residue the residueIndex, name the slot's, b its
  // B-factor (make_of3_example.py writes it; an older truth file has none, and Boltz-2's B-factor loss then masks it out)
  {
    std::ifstream f(e.truthPath);
    if (!f) { fprintf(stderr, "cannot read %s\n", e.truthPath.c_str()); exit(1); }
    std::map<std::tuple<int, int, std::string>, std::array<double, 4>> at;
    for (std::string line; std::getline(f, line);) {
      std::istringstream ls(line);
      int c, r; std::string nm; double x, y, z, b = 0;
      if (!(ls >> c >> r >> nm >> x >> y >> z)) continue;
      ls >> b;
      at[{c, r, nm}] = {x, y, z, b};
    }
    e.xt.assign(A * 3, 0); e.gm.assign(A, 0); e.bf.assign(A, 0);
    int found = 0, wanted = 0;
    for (int t = 0; t < n; ++t)
      for (int k = 0; k < e.dense; ++k) {
        const size_t i = (size_t)t * e.dense + k;
        if (!(e.predMask[i] > 0)) continue;
        ++wanted;
        std::string name; for (int q = 0; q < 4; ++q) { int ch = e.idNames[i * 4 + q]; if (ch > 0) name += (char)(ch + 32); }
        auto it = at.find({e.keyAsym[t], e.ri[t], name});
        if (it == at.end()) continue;
        for (int q = 0; q < 3; ++q) e.xt[i * 3 + q] = it->second[q];
        e.bf[i] = it->second[3];
        e.gm[i] = 1; ++found;
      }
    if (!quiet) printf("example %s: %d tokens, %d of %d atoms resolved, %d MSA rows, %zu template slot(s)%s\n", e.input.c_str(), n, found,
           wanted, e.P, e.slots.size(), e.resolution > 0 ? (", resolution " + std::to_string(e.resolution).substr(0, 4) + " A").c_str() : ", no resolution");
    if (found < wanted / 4) { fprintf(stderr, "%s: the truth names %d of the batch's %d atoms - not this input's structure?\n", e.truthPath.c_str(), found, wanted); exit(1); }
  }
  e.chiralIn = M.has("chiral.centers");
  if (e.chiralIn) {
    const int count = (int)M.meta("chiral.count"); const int* c = M.i("chiral.centers"); const float* ang = M.f("chiral.angles");
    for (int k = 0; k < count; ++k) {
      std::array<int, 4> q{c[k * 4], c[k * 4 + 1], c[k * 4 + 2], c[k * 4 + 3]};
      for (int v : q) if (v < 0 || (size_t)v >= A) { fprintf(stderr, "%s: a chirality centre's atom %d out of %zu\n", e.input.c_str(), v, A); exit(1); }
      e.chiral.push_back(q); e.chiralAngle.push_back(ang[k]);
    }
  }
  // Resolve by file identity before cropping. Protenix / Mol-1 pass full.perm to the matcher even when the
  // token crop removes a partner. Only the loss uses the two-ended subset of atomBonds.
  if (!e.bondsPath.empty())
    e.atomBonds = px::resolve(e.bondsPath, n, e.dense, e.predMask.data(), e.idNames.data(), e.keyAsym.data(), e.ri.data(), &e.perm.bonds);
  // what the truth's permutation reads (of3perm.h): the whole entry's molecules, centres, names and symmetric namings
  {
    of3::PermInput& P = e.perm;
    P.n = n; P.dense = e.dense; P.ent = e.ent; P.sym = e.sym; P.asym = e.asym; P.ri = e.ri; P.xt = e.xt; P.gm = e.gm; P.keyAsym = e.keyAsym;
    const of3::Layout L = of3::makeLayout(n, e.dense, e.predMask.data(), e.names.data(), e.isDna.data(), e.isRna.data(),
                                          e.isLigand.data(), e.isMod.data(), e.asym.data(), nullptr);
    P.molTok.assign(n, 0); P.centre.assign(n, -1); P.ligand.assign(n, 0);
    std::map<int, int> at;
    for (int t = 0; t < n; ++t) {
      P.molTok[t] = at[e.asym[t]]++;
      P.centre[t] = L.atomized[t] ? L.start[t] : L.lddtRep[t];
      P.ligand[t] = e.isLigand[t] != 0;
    }
    P.name.assign(e.atoms(), "");
    for (size_t i = 0; i < e.atoms(); ++i) {
      if (!(e.predMask[i] > 0)) continue;
      for (int q = 0; q < 4; ++q) { int ch = e.idNames[i * 4 + q]; if (ch > 0) P.name[i] += (char)(ch + 32); }
    }
    if (!e.permsPath.empty()) {
      std::ifstream f(e.permsPath);
      if (!f) { fprintf(stderr, "cannot read %s\n", e.permsPath.c_str()); exit(1); }
      std::string line;
      while (std::getline(f, line)) {
        std::istringstream ls2(line); int c, r; ls2 >> c >> r;
        std::string rest; std::getline(ls2, rest);
        std::vector<std::vector<std::string>> namings;
        std::stringstream ps(rest); std::string part;
        while (std::getline(ps, part, '|')) {
          std::vector<std::string> names; std::stringstream ns(part); std::string x;
          while (std::getline(ns, x, ',')) { x.erase(0, x.find_first_not_of(' ')); x.erase(x.find_last_not_of(' ') + 1); names.push_back(x); }
          namings.push_back(names);
        }
        P.perms[{c, r}] = namings;
      }
    }
  }
  // the conformer pool: `component chain residue code` lines, then `conformer code k n` and n `name x y z` lines
  if (!e.confsPath.empty()) {
    std::ifstream f(e.confsPath);
    if (!f) { fprintf(stderr, "cannot read %s\n", e.confsPath.c_str()); exit(1); }
    e.conformers = std::make_shared<std::map<std::string, std::vector<std::map<std::string, std::array<float, 3>>>>>();
    std::string tag;
    while (f >> tag) {
      if (tag == "component") { int c, r; std::string code; f >> c >> r >> code; e.componentOf[{c, r}] = code; }
      else if (tag == "conformer") {
        std::string code; int k, na; f >> code >> k >> na;
        auto& list = (*e.conformers)[code]; list.emplace_back();
        for (int i = 0; i < na; ++i) { std::string nm; float x, y, z; f >> nm >> x >> y >> z; list.back()[nm] = {x, y, z}; }
      } else { fprintf(stderr, "%s: unknown line %s\n", e.confsPath.c_str(), tag.c_str()); exit(1); }
    }
  }
  // chirals=: RF3's chirality centres (atomworks' AddAF3ChiralFeatures), each component's by atom name, onto this input's
  // residues - a residue's (chain, residue) its atoms however the input tokenises them (atomised or not), a centre where
  // the residue has its four atoms - in place of the featuriser's, every one of which must be among them (a standard
  // residue's, a ligand's or a modified residue's alike: a centre the two disagree on is a featuriser bug, not a warning)
  if (!e.chiralsPath.empty()) {
    if (!e.conformers) { fprintf(stderr, "%s: chirals= names centres by component, and the line has no conformers= to say which\n", e.input.c_str()); exit(1); }
    std::ifstream f(e.chiralsPath);
    if (!f) { fprintf(stderr, "cannot read %s\n", e.chiralsPath.c_str()); exit(1); }
    std::map<std::string, std::vector<std::pair<std::array<std::string, 4>, float>>> table;
    for (std::string code, a0, a1, a2, a3; f >> code >> a0 >> a1 >> a2 >> a3;) { float ang; f >> ang; table[code].push_back({{a0, a1, a2, a3}, ang}); }
    std::map<std::pair<int, int>, std::map<std::string, int>> slotOf;
    for (int t = 0; t < n; ++t)
      for (int k = 0; k < e.dense; ++k) {
        const size_t i = (size_t)t * e.dense + k;
        if (!(e.predMask[i] > 0)) continue;
        std::string nm; for (int q = 0; q < 4; ++q) { int ch = e.idNames[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
        slotOf[{e.keyAsym[t], e.ri[t]}][nm] = (int)i;
      }
    std::vector<std::array<int, 4>> c; std::vector<float> ang;
    for (const auto& [res, names] : slotOf) {
      auto code = e.componentOf.find(res);
      if (code == e.componentOf.end()) { fprintf(stderr, "%s: chain %d residue %d has no component in %s\n", e.input.c_str(), res.first, res.second, e.confsPath.c_str()); exit(1); }
      auto rows = table.find(code->second);
      if (rows == table.end()) continue;
      for (const auto& [nm, a] : rows->second) {
        std::array<int, 4> q; bool all = true;
        for (int k = 0; k < 4 && all; ++k) { auto s = names.find(nm[k]); all = s != names.end(); if (all) q[k] = s->second; }
        if (all) { c.push_back(q); ang.push_back(a); }
      }
    }
    std::set<std::pair<std::array<int, 4>, float>> mine;
    for (size_t k = 0; k < c.size(); ++k) mine.insert({c[k], ang[k]});
    for (size_t k = 0; k < e.chiral.size(); ++k)
      if (!mine.count({e.chiral[k], e.chiralAngle[k]})) {
        const int t = e.chiral[k][0] / e.dense;
        auto code = e.componentOf.find({e.keyAsym[t], e.ri[t]});
        fprintf(stderr, "%s: the featuriser's chirality centre at atoms %d %d %d %d (%.4f), on %s %s, is not among %s's (RF3's, from atomworks):"
                " the featuriser and atomworks disagree on this centre - fix the featuriser (cpp/featurise) rather than train on"
                " either; rebuilding chirals.txt with rf3_chirals.py does not change atomworks' answer\n",
                e.input.c_str(), e.chiral[k][0], e.chiral[k][1], e.chiral[k][2], e.chiral[k][3], e.chiralAngle[k],
                e.isLigand[t] ? "ligand" : e.isMod[t] ? "modified residue" : "residue",
                code == e.componentOf.end() ? "?" : code->second.c_str(), e.chiralsPath.c_str());
        exit(1);
      }
    e.chiral = std::move(c); e.chiralAngle = std::move(ang); e.chiralIn = true;
  }
  // its atom windows rebuilt here against the featuriser's own (the function a crop calls)
  {
    lf::Batch w = windows(e, padded, qblock);
    auto same = [&](const char* nm, const lf::Gather& g) {
      const std::string key = std::string("batch.") + nm;
      const size_t c = M.len(key + ".indices");
      bool ok = c == (size_t)g.count;
      for (size_t i = 0; ok && i < c; ++i) ok = M.i(key + ".indices")[i] == g.indices[i] && M.f(key + ".mask")[i] == g.mask[i];
      if (!ok) { fprintf(stderr, "%s: the rebuilt %s is not the featuriser's\n", e.input.c_str(), nm); exit(1); }
    };
    same("tokenAtomsToQueries", w.tokenAtomsToQueries); same("queriesToKeys", w.queriesToKeys);
    same("queriesToTokenAtoms", w.queriesToTokenAtoms); same("tokensToQueries", w.tokensToQueries);
    same("tokensToKeys", w.tokensToKeys); same("tokenAtomsToPseudoBeta", w.tokenAtomsToPseudoBeta);
  }
  return e;
}

// an entry featurised afresh with standard residues atomised (`atomize`, the featuriser's --atomize=: position@chain,
// ...) - its featuriser= arguments run into a scratch directory, the input loaded on a thread of its own (M is thread-
// local: the port's never sees it) and its mapping released, the directory removed. train-rf3's random atomisation
// (atomworks' RandomAtomizeResidues, before the crop) - the featuriser's own atomisation, so its tokens, bonds, MSA
// columns, chirality and conformers are what featurising that entry gives, not a second account of them
static Example refeaturised(const Example& src, const std::string& atomize, bool padded, bool qblock) {
  if (src.featArgs.empty()) { fprintf(stderr, "%s: no featuriser= on its line, so it cannot be re-featurised\n", src.input.c_str()); exit(1); }
  std::ifstream f(src.featArgs);
  if (!f) { fprintf(stderr, "cannot read %s\n", src.featArgs.c_str()); exit(1); }
  char tmpl[] = "/tmp/train-featurised-XXXXXX";
  if (!mkdtemp(tmpl)) { fprintf(stderr, "cannot make a scratch directory: %s\n", strerror(errno)); exit(1); }
  const std::string dir = tmpl;
  std::vector<std::string> args;
  for (std::string a; std::getline(f, a);) { if (a.empty()) continue; if (a == "{out}") a = dir; args.push_back(a); }
  if (!atomize.empty()) args.push_back("--atomize=" + atomize);
  std::vector<char*> argv; for (auto& a : args) argv.push_back(a.data()); argv.push_back(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    const int nul = open("/dev/null", O_WRONLY); if (nul >= 0) dup2(nul, 1);
    execv(argv[0], argv.data()); _exit(127);
  }
  int status = 0; waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status)) { fprintf(stderr, "%s: the featuriser (%s) failed, --atomize=%s\n", src.input.c_str(), args[0].c_str(), atomize.c_str()); exit(1); }
  std::string line = dir + src.line.substr(src.line.find_first_of(" \t"));
  Example e = std::async(std::launch::async, [&] {
    Example x = loadExample(line, padded, qblock, true);
    for (int k = 0; k < (int)M.segs.size(); ++k) M.unload(k);
    return x;
  }).get();
  std::filesystem::remove_all(dir);
  e.line = src.line; e.input = src.input; e.mirror = src.mirror;
  return e;
}

// the example restricted to tokens `keep` (ascending): every per-token, per-atom and per-pair array and the MSA
// pool's columns cut to them, the identifiers (residue and token index, asym, entity) kept as they were - OpenFold3
// crops the structure and featurises the crop, and these are the arrays that featurisation reads
static Example subset(const Example& e, const std::vector<int>& keep, bool whole = true) {
  // (the crop's arrays only: a copy of the whole entry first would move its pair arrays, gigabytes on a large one)
  Example o;
  o.input = e.input; o.truthPath = e.truthPath; o.resolution = e.resolution; o.weight = e.weight; o.preferred = e.preferred;
  o.copies = e.copies; o.ion = e.ion; o.method = e.method;
  o.dense = e.dense; o.profW = e.profW; o.P = e.P; o.templates = e.templates; o.permsPath = e.permsPath; o.set = e.set;
  o.line = e.line; o.featArgs = e.featArgs; o.mirrorPath = e.mirrorPath; o.mirror = e.mirror; o.chiralsPath = e.chiralsPath;
  o.confsPath = e.confsPath; o.componentOf = e.componentOf; o.conformers = e.conformers; o.bondsPath = e.bondsPath;
  o.slots.resize(e.slots.size());
  for (size_t k = 0; k < e.slots.size(); ++k) { o.slots[k].repeat = e.slots[k].repeat; o.slots[k].geo = e.slots[k].geo; o.slots[k].K = e.slots[k].K; }
  o.featureWidth = e.featureWidth;
  const int m = (int)keep.size(), D = e.dense;
  o.n = m;
  auto tok = [&](const auto& v, size_t w) { std::remove_cv_t<std::remove_reference_t<decltype(v)>> r((size_t)m * w);
    for (int a = 0; a < m; ++a) for (size_t q = 0; q < w; ++q) r[(size_t)a * w + q] = v[(size_t)keep[a] * w + q]; return r; };
  auto pair = [&](const auto& v, size_t w) { std::remove_cv_t<std::remove_reference_t<decltype(v)>> r((size_t)m * m * w);
    for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) for (size_t q = 0; q < w; ++q)
      r[((size_t)a * m + b) * w + q] = v[((size_t)keep[a] * e.n + keep[b]) * w + q]; return r; };
  o.aatype = tok(e.aatype, 1); o.profile = tok(e.profile, e.profW); o.delMean = tok(e.delMean, 1); o.seqMask = tok(e.seqMask, 1);
  o.ri = tok(e.ri, 1); o.ti = tok(e.ti, 1); o.asym = tok(e.asym, 1); o.keyAsym = tok(e.keyAsym, 1); o.ent = tok(e.ent, 1); o.sym = tok(e.sym, 1);
  o.isDna = tok(e.isDna, 1); o.isRna = tok(e.isRna, 1); o.isLigand = tok(e.isLigand, 1); o.isMod = tok(e.isMod, 1);
  o.pbSlot = tok(e.pbSlot, 1);
  o.refPos = tok(e.refPos, (size_t)D * 3); o.refMask = tok(e.refMask, D); o.refCharge = tok(e.refCharge, D);
  o.predMask = tok(e.predMask, D); o.refElement = tok(e.refElement, D); o.names = tok(e.names, (size_t)D * 4); o.idNames = tok(e.idNames, (size_t)D * 4); o.uid = tok(e.uid, D);
  o.xt = tok(e.xt, (size_t)D * 3); o.gm = tok(e.gm, D); o.bf = tok(e.bf, D);
  o.atomBonds = px::subset(e.atomBonds, e.n, D, keep);
  o.chiralIn = e.chiralIn;
  {   // (a chirality centre whose four atoms the crop keeps, at their new slots - RF3 finds its centres on the crop)
    std::vector<int> at(e.n, -1); for (size_t a = 0; a < keep.size(); ++a) at[keep[a]] = (int)a;
    for (size_t c = 0; c < e.chiral.size(); ++c) {
      std::array<int, 4> q; bool in = true;
      for (int k = 0; k < 4; ++k) { const int t = at[e.chiral[c][k] / D]; in = in && t >= 0; q[k] = t * D + e.chiral[c][k] % D; }
      if (in) { o.chiral.push_back(q); o.chiralAngle.push_back(e.chiralAngle[c]); }
    }
  }
  if (!whole) return o;     // (per token and per atom alone: what a crop reads to choose)
  if (!e.bonds.empty()) o.bonds = pair(e.bonds, 1);
  if (!e.orders.empty()) o.orders = pair(e.orders, 1);
  o.msaCode.assign((size_t)e.P * m, 0); o.msaDel.assign((size_t)e.P * m, 0); o.msaMask.assign((size_t)e.P * m, 0); o.msaPaired = e.msaPaired;
  for (int r = 0; r < e.P; ++r) for (int a = 0; a < m; ++a) {
    const size_t s = (size_t)r * e.n + keep[a], d = (size_t)r * m + a;
    o.msaCode[d] = e.msaCode[s]; o.msaDel[d] = e.msaDel[s]; o.msaMask[d] = e.msaMask[s];
    if (!e.msaPairedCell.empty()) o.msaPairedCell.push_back(e.msaPairedCell[s]);
  }
  for (size_t k = 0; k < e.slots.size(); ++k) {
    auto& s = o.slots[k]; const auto& f = e.slots[k];
    s.aatype = tok(f.aatype, 1);
    if (f.K) { s.fidx = pair(f.fidx, f.K); s.fval = pair(f.fval, f.K); }
    else if (f.geo) { s.bin = pair(f.bin, 1); s.pb = pair(f.pb, 1); s.uv = pair(f.uv, 3); s.bb = pair(f.bb, 1); }
  }
  return o;
}

// ---- the training templates: for each chain, the recipe's draw of the l templates it has - `draw(l, tokens, rng)`,
// which of them (indices, in slot order) for a chain of `tokens` tokens in the crop; OpenFold3's k = min(U{0..l}, 4) at
// random - here over the slots the input carries. Each new slot is assembled a chain at a time from the slot that chain
// drew (its intra-chain block; pairs across chains masked, as the features are), the rest padding (the gap restype, no
// geometry); all-padding slots folded into one pass.
using TemplateDraw = std::function<std::vector<int>(int, int, std::mt19937_64&)>;
static void sampleTemplates(Example& e, std::mt19937_64& rng, const TemplateDraw& draw) {
  const int n = e.n; const size_t nn = (size_t)n * n;
  if (e.featureWidth) {
    // fused features (boltz2, protenix2): a pair's columns carry both residues' restypes and masks together, so a slot
    // cannot be re-assembled a chain at a time from the rows alone - the draw over the l real slots, the chosen kept
    // whole, the rest weighed zero (the padding these families give an empty slot) and out of the divisor
    std::vector<int> real; for (size_t k = 0; k < e.slots.size(); ++k) if (e.slots[k].geo) real.push_back((int)k);
    if (real.empty()) return;
    const std::vector<int> pick = draw((int)real.size(), n, rng);
    std::vector<char> kept(real.size(), 0); for (int i : pick) kept[i] = 1;
    for (size_t j = 0; j < real.size(); ++j) if (!kept[j]) e.slots[real[j]].repeat = 0;
    e.templates = 0; for (const auto& s : e.slots) e.templates += (int)std::lround(s.repeat);   // (with the padding that weighs)
    return;
  }
  std::vector<int> concrete;                 // each of the e.templates slots -> its pass
  for (size_t k = 0; k < e.slots.size(); ++k) for (int r = 0; r < (int)std::lround(e.slots[k].repeat); ++r) concrete.push_back((int)k);
  const int total = (int)concrete.size();
  if (total == 0) return;
  std::vector<int> chains; for (int t = 0; t < n; ++t) if (std::find(chains.begin(), chains.end(), e.asym[t]) == chains.end()) chains.push_back(e.asym[t]);
  const int GAP = 21;
  // per chain: the concrete slots that carry it (a pass with geometry for a residue of it)
  std::map<int, std::vector<int>> drawn;
  bool any = false;
  for (int c : chains) {
    std::vector<int> avail;
    for (int j = 0; j < total; ++j) {
      const auto& sl = e.slots[concrete[j]];
      if (!sl.geo) continue;
      bool has = false; for (int t = 0; t < n && !has; ++t) has = e.asym[t] == c && sl.pb[(size_t)t * n + t] + sl.bb[(size_t)t * n + t] > 0;
      if (has) avail.push_back(j);
    }
    const int l = (int)avail.size();
    int tokens = 0; for (int t = 0; t < n; ++t) tokens += e.asym[t] == c;
    std::vector<int> chosen; for (int i : draw(l, tokens, rng)) chosen.push_back(avail[i]);
    if ((int)chosen.size() > total) chosen.resize(total);
    drawn[c] = chosen;
    any |= l > 0;
  }
  if (!any) {                                // (no chain has a template: the input's padding stands - cut to the four a
    if (total > 4) {                         // fold reads where the entry carries more)
      Example::Slot pad; pad.aatype.assign(n, GAP); pad.repeat = 4;
      e.slots.assign(1, std::move(pad));
    }
    return;
  }
  // (the slots out: the four a fold reads - n_templates - however many hits the entry carries, --template-slots)
  const int outSlots = std::min(total, 4);
  std::vector<Example::Slot> real; int padding = 0;
  for (int j = 0; j < outSlots; ++j) {
    Example::Slot o; o.aatype.assign(n, GAP);
    bool filled = false;
    for (int c : chains) filled |= (int)drawn[c].size() > j;
    if (!filled) { ++padding; continue; }
    o.geo = true; o.repeat = 1;
    o.bin.assign(nn, -1); o.pb.assign(nn, 0); o.uv.assign(nn * 3, 0); o.bb.assign(nn, 0);
    for (int c : chains) {
      if ((int)drawn[c].size() <= j) continue;
      const auto& src = e.slots[concrete[drawn[c][j]]];
      for (int a = 0; a < n; ++a) {
        if (e.asym[a] != c) continue;
        o.aatype[a] = src.aatype[a];
        for (int b = 0; b < n; ++b) {
          if (e.asym[b] != c) continue;
          const size_t ab = (size_t)a * n + b;
          o.bin[ab] = src.bin[ab]; o.pb[ab] = src.pb[ab]; o.bb[ab] = src.bb[ab];
          for (int q = 0; q < 3; ++q) o.uv[ab * 3 + q] = src.uv[ab * 3 + q];
        }
      }
    }
    real.push_back(std::move(o));
  }
  if (padding) { Example::Slot pad; pad.aatype.assign(n, GAP); pad.repeat = padding; real.push_back(std::move(pad)); }
  e.slots = std::move(real);
}

// an entry carrying more template slots than a fold reads (--template-slots), and the draw a measurement takes of them:
// a chain's first four, as inference takes the top four
static bool moreThanFourSlots(const Example& e) {
  double k = 0; for (const auto& s : e.slots) if (s.geo) k += s.repeat;
  return k > 4;
}
static std::vector<int> firstFour(int l, int, std::mt19937_64&) { std::vector<int> p; for (int i = 0; i < std::min(l, 4); ++i) p.push_back(i); return p; }

// OpenFold3's conformer augmentation (featurization/conformer.py: centre_random_augmentation on each conformer's
// ref_pos): every reference space centred over its live atoms, then a uniform random rotation and an N(0, 1)
// translation - every featurisation, so a fresh pose each step
static void augmentConformers(Example& e, std::mt19937_64& rng, bool fromPool = true) {
  std::normal_distribution<double> nd(0, 1);
  // first a fresh conformer for every component the pool has (OpenFold3: ETKDGv3 at each featurisation; Boltz-2: one of
  // its molecule's cached conformers a residue): one of its runs at random, by atom name; an atom the run lacks keeps
  // the featuriser's position. fromPool false (Protenix: one cached conformer a CCD code): the featuriser's alone
  if (e.conformers && fromPool) {
    std::map<std::pair<int, int>, int> pick;
    for (int t = 0; t < e.n; ++t) {
      auto c = e.componentOf.find({e.keyAsym[t], e.ri[t]});
      if (c == e.componentOf.end()) continue;
      auto pool = e.conformers->find(c->second);
      if (pool == e.conformers->end() || pool->second.empty()) continue;
      auto it = pick.find(c->first);
      if (it == pick.end()) it = pick.emplace(c->first, std::uniform_int_distribution<int>(0, (int)pool->second.size() - 1)(rng)).first;
      const auto& conf = pool->second[it->second];
      for (int k = 0; k < e.dense; ++k) {
        const size_t i = (size_t)t * e.dense + k;
        if (!(e.predMask[i] > 0)) continue;
        std::string nm; for (int q = 0; q < 4; ++q) { int ch = e.idNames[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
        auto at = conf.find(nm);
        if (at != conf.end()) for (int q = 0; q < 3; ++q) e.refPos[i * 3 + q] = at->second[q];
      }
    }
  }
  std::map<int, std::vector<size_t>> spaces;
  for (size_t i = 0; i < e.atoms(); ++i) if (e.predMask[i] > 0) spaces[e.uid[i]].push_back(i);
  for (auto& [uid, atoms] : spaces) {
    double c[3] = {0, 0, 0}, live = 0;
    for (size_t i : atoms) if (e.refMask[i] > 0) { for (int q = 0; q < 3; ++q) c[q] += e.refPos[i * 3 + q]; live += 1; }
    if (live == 0) continue;
    for (double& v : c) v /= live;
    double q4[4], qn = 0; for (double& v : q4) { v = nd(rng); qn += v * v; } qn = std::sqrt(qn); for (double& v : q4) v /= qn;
    const double R[3][3] = {{1 - 2 * (q4[2] * q4[2] + q4[3] * q4[3]), 2 * (q4[1] * q4[2] - q4[0] * q4[3]), 2 * (q4[1] * q4[3] + q4[0] * q4[2])},
                            {2 * (q4[1] * q4[2] + q4[0] * q4[3]), 1 - 2 * (q4[1] * q4[1] + q4[3] * q4[3]), 2 * (q4[2] * q4[3] - q4[0] * q4[1])},
                            {2 * (q4[1] * q4[3] - q4[0] * q4[2]), 2 * (q4[2] * q4[3] + q4[0] * q4[1]), 1 - 2 * (q4[1] * q4[1] + q4[2] * q4[2])}};
    const double t[3] = {nd(rng), nd(rng), nd(rng)};
    for (size_t i : atoms) {
      if (!(e.refMask[i] > 0)) { for (int q = 0; q < 3; ++q) e.refPos[i * 3 + q] = 0; continue; }   // (masked: 0, as there)
      double p[3]; for (int q = 0; q < 3; ++q) p[q] = e.refPos[i * 3 + q] - c[q];
      for (int q = 0; q < 3; ++q) { double v = t[q]; for (int u = 0; u < 3; ++u) v += R[q][u] * p[u]; e.refPos[i * 3 + q] = (float)v; }
    }
  }
}

// ---- OpenFold3's crops (core/data/primitives/structure/cropping.py), over the token centre atoms (CA, C1', an
// atomised token's atom) the truth resolves
struct CropWeights { double contiguous = 0.2, spatial = 0.4, interface = 0.4; };
static std::vector<int> cropTokens(const Example& e, const of3::Layout& L, int budget, const CropWeights& cw, std::mt19937_64& rng,
                                   std::string& strategy, int* centreOut = nullptr) {   // (centreOut: a spatial crop's token, else -1)
  const int n = e.n;
  if (centreOut) *centreOut = -1;
  std::vector<int> all(n); for (int t = 0; t < n; ++t) all[t] = t;
  if (n <= budget) { strategy = "whole"; return all; }
  std::uniform_real_distribution<double> U(0, 1);
  const double r = U(rng) * (cw.contiguous + cw.spatial + cw.interface);
  strategy = r < cw.contiguous ? "contiguous" : r < cw.contiguous + cw.spatial ? "spatial" : "spatial_interface";
  std::vector<char> in(n, 0);
  if (strategy == "contiguous") {
    // AF-Multimer's Algorithm 1 as OpenFold3 fixed it: chains in a random order, each a random-length run
    std::vector<int> chains; for (int t = 0; t < n; ++t) if (chains.empty() || chains.back() != e.asym[t]) chains.push_back(e.asym[t]);
    std::sort(chains.begin(), chains.end()); chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
    std::shuffle(chains.begin(), chains.end(), rng);
    int added = 0, remaining = n;
    for (int c : chains) {
      std::vector<int> toks; for (int t = 0; t < n; ++t) if (e.asym[t] == c) toks.push_back(t);
      const int len = (int)toks.size();
      remaining -= len;
      const int hi = std::min(budget - added, len), lo = std::min(len, std::max(0, budget - added - remaining));
      const int size = std::uniform_int_distribution<int>(lo, std::max(lo, hi))(rng);
      added += size;
      const int start = std::uniform_int_distribution<int>(0, len - size)(rng);
      for (int k = start; k < start + size; ++k) in[toks[k]] = 1;
    }
  } else {
    auto centre = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
    std::vector<int> centres;
    for (int t = 0; t < n; ++t) { const int a = centre(t); if (a >= 0 && e.gm[a] > 0) centres.push_back(t); }
    if (centres.empty()) { fprintf(stderr, "%s: no resolved token centre atoms\n", e.input.c_str()); exit(1); }
    auto pos = [&](int t) { const int a = centre(t); return std::array<double, 3>{e.xt[a * 3], e.xt[a * 3 + 1], e.xt[a * 3 + 2]}; };
    auto d2 = [&](int s, int t) { auto p = pos(s), q = pos(t); double v = 0; for (int k = 0; k < 3; ++k) v += (p[k] - q[k]) * (p[k] - q[k]); return v; };
    std::vector<int> pref;
    for (int t : centres) if (e.preferred.empty() || std::count(e.preferred.begin(), e.preferred.end(), e.asym[t])) pref.push_back(t);
    if (pref.empty()) pref = centres;
    bool multi = false; for (int t : centres) multi |= e.asym[t] != e.asym[centres[0]];
    const bool pairPreferred = e.preferred.size() == 2;
    if (pairPreferred || (strategy == "spatial_interface" && multi)) {
      // the preferred centres within 15 A of another chain's centre (between the pair, when a pair is preferred)
      const auto& pool = pairPreferred ? pref : centres;
      // (the pool binned on a 15 A grid, so each centre asks the 27 cells around it rather than the whole pool: the
      // same predicate in the same arithmetic, so the same set - and 96 ms of a 256-token step's host prep down to ~1 on
      // 1AON's 8,000 centres, the device idle through all of it)
      std::vector<int> face;
      const double cs = 15.0;
      auto cellOf = [&](int t, int k) { return (int64_t)std::floor(pos(t)[k] / cs); };
      auto key = [](int64_t x, int64_t y, int64_t z) { return (x & 0x1fffff) | (y & 0x1fffff) << 21 | (z & 0x1fffff) << 42; };
      std::unordered_map<int64_t, std::vector<int>> grid;
      for (int t : pool) grid[key(cellOf(t, 0), cellOf(t, 1), cellOf(t, 2))].push_back(t);
      for (int s : pref) {
        const int64_t x = cellOf(s, 0), y = cellOf(s, 1), z = cellOf(s, 2);
        bool hit = false;
        for (int64_t dx = -1; dx <= 1 && !hit; ++dx) for (int64_t dy = -1; dy <= 1 && !hit; ++dy) for (int64_t dz = -1; dz <= 1 && !hit; ++dz) {
          auto it = grid.find(key(x + dx, y + dy, z + dz));
          if (it == grid.end()) continue;
          for (int t : it->second) if (e.asym[s] != e.asym[t] && d2(s, t) < 15.0 * 15.0) { hit = true; break; }
        }
        if (hit) face.push_back(s);
      }
      if (!face.empty()) pref = face;
    }
    const int ref = pref[std::uniform_int_distribution<size_t>(0, pref.size() - 1)(rng)];
    if (centreOut) *centreOut = ref;
    std::vector<std::pair<double, int>> by; for (int t : centres) by.push_back({d2(ref, t), t});
    std::stable_sort(by.begin(), by.end());
    for (int k = 0; k < std::min<int>(budget, (int)by.size()); ++k) in[by[k].second] = 1;
  }
  std::vector<int> keep; for (int t = 0; t < n; ++t) if (in[t]) keep.push_back(t);
  return keep;
}

// the permutation's input restricted to tokens `keep` - each token's position in its molecule kept as the whole
// entry numbers it, so a chain-cropped truth's copies still align position by position
static of3::PermInput subsetPerm(const of3::PermInput& P, const std::vector<int>& keep) {
  of3::PermInput o; o.n = (int)keep.size(); o.dense = P.dense; o.perms = P.perms;
  o.bonds = px::subset(P.bonds, P.n, P.dense, keep);
  for (int t : keep) {
    o.ent.push_back(P.ent[t]); o.sym.push_back(P.sym[t]); o.asym.push_back(P.asym[t]); o.molTok.push_back(P.molTok[t]);
    if (!P.keyAsym.empty()) o.keyAsym.push_back(P.keyAsym[t]);
    o.ri.push_back(P.ri[t]); o.ligand.push_back(P.ligand[t]);
    o.centre.push_back(P.centre[t] < 0 ? -1 : P.centre[t] - t * P.dense + (int)(o.ent.size() - 1) * P.dense);
    for (int s = 0; s < P.dense; ++s) {
      const size_t i = (size_t)t * P.dense + s;
      o.name.push_back(P.name[i]); o.gm.push_back(P.gm[i]);
      for (int q = 0; q < 3; ++q) o.xt.push_back(P.xt[i * 3 + q]);
    }
  }
  return o;
}
// OpenFold3's chain crop (crop_chainwise, AF3 SI 2.5.4): past 20 polymer chains, the 20 nearest a random preferred
// (interface) centre - chains by the first of their centres in distance order, ligands held out - plus the preferred
// chains and every ligand chain within 5 A of a kept one (any atoms); all tokens when there are no more than 20
static std::vector<int> chainCrop(const Example& e, const of3::Layout& L, std::mt19937_64& rng, int nChains = 20) {
  std::vector<int> all(e.n); for (int t = 0; t < e.n; ++t) all[t] = t;
  std::set<int> poly, lig;
  for (int t = 0; t < e.n; ++t) (e.isLigand[t] ? lig : poly).insert(e.asym[t]);
  for (int c : lig) poly.erase(c);
  if ((int)poly.size() <= nChains) return all;
  auto centre = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
  std::vector<int> centres;
  for (int t = 0; t < e.n; ++t) { const int a = centre(t); if (a >= 0 && e.gm[a] > 0) centres.push_back(t); }
  auto d2 = [&](int s, int t) { double v = 0; for (int q = 0; q < 3; ++q) { double x = e.xt[centre(s) * 3 + q] - e.xt[centre(t) * 3 + q]; v += x * x; } return v; };
  std::vector<int> pref;
  for (int t : centres) if (e.preferred.empty() || std::count(e.preferred.begin(), e.preferred.end(), e.asym[t])) pref.push_back(t);
  if (pref.empty()) pref = centres;
  if (e.preferred.size() == 2) {
    std::vector<int> face;
    for (int s : pref) for (int t : pref) if (e.asym[s] != e.asym[t] && d2(s, t) < 15.0 * 15.0) { face.push_back(s); break; }
    if (!face.empty()) pref = face;
  }
  const int ref = pref[std::uniform_int_distribution<size_t>(0, pref.size() - 1)(rng)];
  std::vector<std::pair<double, int>> by;
  for (int t : centres) if (!e.isLigand[t]) by.push_back({d2(ref, t), t});
  std::stable_sort(by.begin(), by.end());
  std::vector<int> chosen; std::set<int> seen;
  for (auto& [d, t] : by) if (seen.insert(e.asym[t]).second) { chosen.push_back(e.asym[t]); if ((int)chosen.size() == nChains) break; }
  std::set<int> keepChains(chosen.begin(), chosen.end());
  for (int c : e.preferred) keepChains.insert(c);
  for (int c : lig) {          // a ligand within 5 A of a kept polymer chain (resolved atoms)
    bool near = false;
    for (int t = 0; t < e.n && !near; ++t) {
      if (e.asym[t] != c) continue;
      for (int s = 0; s < e.n && !near; ++s) {
        if (!std::count(chosen.begin(), chosen.end(), e.asym[s])) continue;
        for (int a = 0; a < e.dense && !near; ++a) {
          const size_t i = (size_t)t * e.dense + a; if (!(e.gm[i] > 0)) continue;
          for (int b = 0; b < e.dense && !near; ++b) {
            const size_t j = (size_t)s * e.dense + b; if (!(e.gm[j] > 0)) continue;
            double v = 0; for (int q = 0; q < 3; ++q) { double x = e.xt[i * 3 + q] - e.xt[j * 3 + q]; v += x * x; }
            near = v <= 25.0;
          }
        }
      }
    }
    if (near) keepChains.insert(c);
  }
  std::vector<int> keep; for (int t = 0; t < e.n; ++t) if (keepChains.count(e.asym[t])) keep.push_back(t);
  return keep;
}

// ---- an example on the device: everything the modules read, and what was allocated for it
struct Dev {
  int n = 0, dense = 0, S = 0;
  g::af3::AtomBatch b;
  int *ri, *ti, *asym, *ent, *sym, *aatype, *msaRows;
  unsigned char* pairedRow = nullptr;                           // (the cells' msa_paired flags, where the input has them)
  g::af3::TokenFlags flags{};                                   // (boltz2's target_feat sum reads them)
  g::real *profile, *delMean, *seqMask, *pairMask, *pairMaskT, *bonds = nullptr, *orders = nullptr, *deletion, *msaMask;
  std::vector<g::af3::TemplateSlot> slots; int templates = 0;
  std::vector<void*> owned;
  std::shared_ptr<void> recipeData;   // (a recipe's own per-example device state: Boltz-2's contact conditioning)
  template <class T> T* up(const std::vector<T>& h) {
    T* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)));
    if (!h.empty()) GK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    owned.push_back(d); return d;
  }
  g::real* upR(const std::vector<float>& h) { return up(std::vector<g::real>(h.begin(), h.end())); }
  g::real* upR(const std::vector<double>& h) { return up(std::vector<g::real>(h.begin(), h.end())); }
  g::real* zeros(size_t k) { g::real* d = dzeros(k); owned.push_back(d); return d; }
  void release() { for (void* p : owned) GK(cudaFree(p)); owned.clear(); }
};
static g::af3::Gather devGather(Dev& d, const lf::Gather& q) {
  return g::af3::Gather{d.up(q.indices), d.upR(q.mask), q.count};
}
static void upload(Dev& d, const Example& e, bool padded, bool qblock, int S) {
  d.n = e.n; d.dense = e.dense; d.S = S;   // (S: the most rows a cycle draws)
  const int n = e.n; const size_t nn = (size_t)n * n;
  lf::Batch w = windows(e, padded, qblock);
  g::af3::AtomBatch& b = d.b;
  b.tokens = n; b.dense = e.dense; b.subsets = w.subsets; b.Q = lf::QUERIES; b.K = w.keys;
  b.t2q = devGather(d, w.tokenAtomsToQueries); b.q2k = devGather(d, w.queriesToKeys); b.q2t = devGather(d, w.queriesToTokenAtoms);
  b.tq = devGather(d, w.tokensToQueries); b.tk = devGather(d, w.tokensToKeys);
  b.refPos = d.upR(e.refPos); b.refMask = d.upR(e.refMask); b.refCharge = d.upR(e.refCharge); b.atomMask = d.upR(e.predMask);
  b.uid = d.upR(std::vector<double>(e.uid.begin(), e.uid.end()));
  b.refElement = d.up(e.refElement); b.nameChars = d.up(e.names);
  if (e.chiralIn) {   // (rf3's chirality centres, indexed by atom for chiralGradK)
    const size_t A = e.atoms();
    std::vector<int> centres, offsets(A + 1, 0), entries;
    for (const auto& q : e.chiral) for (int v : q) { centres.push_back(v); offsets[v + 1]++; }
    for (size_t a = 0; a < A; ++a) offsets[a + 1] += offsets[a];
    entries.resize(centres.size());
    std::vector<int> fill(offsets.begin(), offsets.end() - 1);
    for (size_t i = 0; i < centres.size(); ++i) entries[fill[centres[i]]++] = (int)i;   // ((centre << 2) | corner)
    b.chCentres = d.up(centres); b.chOffsets = d.up(offsets); b.chEntries = d.up(entries); b.chAngles = d.upR(e.chiralAngle);
    b.chAtoms = A;
  }
  d.flags = g::af3::TokenFlags{d.up(e.isDna), d.up(e.isRna), d.up(e.isLigand), d.up(e.isMod)};
  d.ri = d.up(e.ri); d.ti = d.up(e.ti); d.asym = d.up(e.asym); d.ent = d.up(e.ent); d.sym = d.up(e.sym); d.aatype = d.up(e.aatype);
  d.profile = d.upR(e.profile); d.delMean = d.upR(e.delMean); d.seqMask = d.upR(e.seqMask);
  std::vector<double> pm(nn), pt(nn);
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pm[(size_t)i * n + j] = pt[(size_t)j * n + i] = e.seqMask[i] * e.seqMask[j];
  d.pairMask = d.upR(pm); d.pairMaskT = d.upR(pt);
  if (!e.bonds.empty()) d.bonds = d.upR(e.bonds);
  if (!e.orders.empty()) d.orders = d.upR(e.orders);
  d.msaRows = d.up(std::vector<int>((size_t)S * n, 0)); d.deletion = d.zeros((size_t)S * n); d.msaMask = d.zeros((size_t)S * n);
  if (!e.msaPairedCell.empty()) d.pairedRow = d.up(copyOf(e.msaPairedCell.data(), (size_t)S * n));
  d.templates = e.templates;
  d.slots.resize(e.slots.size());
  for (size_t k = 0; k < e.slots.size(); ++k) {
    auto& s = d.slots[k]; const auto& f = e.slots[k];
    s.repeat = (g::real)f.repeat; s.aatype = d.up(f.aatype);
    if (f.K) {
      const int W = e.featureWidth;
      std::vector<g::real> dense(nn * W, 0);
      for (size_t r = 0; r < nn; ++r) for (int q = 0; q < f.K; ++q)
        if (f.fidx[r * f.K + q] >= 0) dense[r * W + f.fidx[r * f.K + q]] = f.fval[r * f.K + q];
      s.dense = d.up(dense);
    } else if (f.geo) { s.bin = d.up(f.bin); s.pb = d.upR(f.pb); s.uv = d.upR(f.uv); s.bb = d.upR(f.bb); }
  }
}
// a cycle's MSA rows (the recipe's cycleRows: which of the pool, in which order) into d's - as many as it drew, d.S then
// that count (the buffers hold the recipe's msaRows), so a cycle's MSA module runs over exactly its rows
static void putMsa(Dev& d, const Example& e, const std::vector<int>& chosen) {
  const int n = e.n, S = (int)chosen.size();
  if (S < 1) { fprintf(stderr, "%s: an MSA draw of no rows\n", e.input.c_str()); exit(1); }
  std::vector<int> codes((size_t)S * n); std::vector<g::real> del((size_t)S * n), mask((size_t)S * n);
  std::vector<unsigned char> paired((size_t)S * n);
  for (int k = 0; k < S; ++k) {
    for (int t = 0; t < n; ++t) {
      const size_t s = (size_t)chosen[k] * n + t, o = (size_t)k * n + t;
      codes[o] = e.msaCode[s]; del[o] = e.msaDel[s]; mask[o] = e.msaMask[s];
      if (d.pairedRow) paired[o] = e.msaPairedCell[s];
    }
  }
  d.S = S;
  GK(cudaMemcpy(d.msaRows, codes.data(), codes.size() * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(d.deletion, del.data(), del.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(d.msaMask, mask.data(), mask.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  if (d.pairedRow) GK(cudaMemcpy(d.pairedRow, paired.data(), paired.size(), cudaMemcpyHostToDevice));
}
// OpenFold3's per-cycle rows (MSAModuleEmbedder._subsample_all_msa): S of the valid rows (any unmasked cell) - a random
// S where there are more, else all in order - then invalid ones to S
static std::vector<int> subsampleAllMsa(const Example& e, std::mt19937_64& rng, int S) {
  const int n = e.n;
  std::vector<int> valid, invalid;
  for (int r = 0; r < e.P; ++r) {
    bool any = false; for (int t = 0; t < n && !any; ++t) any = e.msaMask[(size_t)r * n + t] > 0;
    (any ? valid : invalid).push_back(r);
  }
  if ((int)valid.size() >= S) std::shuffle(valid.begin(), valid.end(), rng);
  std::vector<int> chosen(valid.begin(), valid.begin() + std::min<size_t>(valid.size(), S));
  for (size_t k = 0; (int)chosen.size() < S && k < invalid.size(); ++k) chosen.push_back(invalid[k]);
  return chosen;
}
// the pool cut to `rows` (in that order): the codes, deletions, masks and paired flags
static void keepMsaRows(Example& e, const std::vector<int>& rows) {
  const int n = e.n;
  std::vector<int> code(rows.size() * n); std::vector<float> del(rows.size() * n), mask(rows.size() * n); std::vector<char> pr(rows.size());
  std::vector<unsigned char> cell(e.msaPairedCell.empty() ? 0 : rows.size() * n);
  for (size_t k = 0; k < rows.size(); ++k) {
    pr[k] = e.msaPaired[rows[k]];
    std::copy_n(&e.msaCode[(size_t)rows[k] * n], n, &code[k * n]);
    std::copy_n(&e.msaDel[(size_t)rows[k] * n], n, &del[k * n]);
    std::copy_n(&e.msaMask[(size_t)rows[k] * n], n, &mask[k * n]);
    if (!cell.empty()) std::copy_n(&e.msaPairedCell[(size_t)rows[k] * n], n, &cell[k * n]);
  }
  e.msaCode.swap(code); e.msaDel.swap(del); e.msaMask.swap(mask); e.msaPaired.swap(pr); e.msaPairedCell.swap(cell); e.P = (int)rows.size();
}
// (bonds false: without the token-bond matrix, which only the bond loss reads - n x n doubles, 580 MB and ~370 ms on a
// whole 8,500-token entry, where a crop's choice reads the per-token fields alone)
// what a recipe and the core share: the sampler's settings (AF3's, or a recipe's), the step's losses, a crop plan, and
// what a recipe's optimiser set-up sees
struct Sampler {
  double gamma0 = 0.8, gammaMin = 1.0, noiseScale = 1.003, stepScale = 1.5, sMin = 4e-4, sMax = 160, rho = 7; bool tail = false, realign = false;
  const double* drawScales = nullptr; int nDraw = 0;   // (stepScale <= 0: a rollout's drawn from these)
};
struct Losses { double mse = 0, bond = 0, lddt = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, bfactor = 0, total = 0; };
struct OptimizerSetup {
  g::Of3Optimizer& opt; g::Params& ps; g::Boltz2Source& bm;
  const std::vector<char>& confSource;   // (a tensor of the confidence head, by its source name or the port's)
  int Cs; bool hasResolved;
};
static const char* PROG = "train";

static of3::Layout layoutOf(const Example& e, bool bonds = true) {
  of3::Layout L = of3::makeLayout(e.n, e.dense, e.predMask.data(), e.names.data(), e.isDna.data(), e.isRna.data(), e.isLigand.data(),
                                  e.isMod.data(), e.asym.data(), !bonds || e.bonds.empty() ? nullptr : e.bonds.data());
  // (an atom's logits by its rank among the token's atoms, as finishConfidencePlddt reads them: a nucleotide's slot 0 is empty)
  if (M.flag("trunk.dialect.perAtomHeadsByRank"))
    for (int t = 0; t < e.n; ++t)
      for (int k = 0, rank = 0; k < e.dense; ++k) {
        L.headRows.push_back(t * e.dense + rank);
        rank += e.names[((size_t)t * e.dense + k) * 4] != 0;
      }
  return L;
}

template <class Recipe> int trainMain(int argc, char** argv) {
  Recipe rec; PROG = Recipe::prog;
  std::string bundle = "model-openbind0-f32", family = Recipe::defaultFamily, examplesPath, savePath, resumePath, sourceDir;
  int diffSaves = 0;     // --diffusion-saves=auto|keep|recompute (0, 1, 2): the diffusion transformer's block saves kept for its backward
  // --sample-batch=auto's measurements carried from step to step, at `atoms` atoms (0: none yet): a diffusion chunk's
  // arena bytes as shared + per a sample, and the transformer's saves a sample on top where kept; what replaying the
  // transformer costs a sample and what a chunk costs besides its samples, in ms (< 0: not measured yet); the events
  // that time them
  struct { size_t atoms = 0; double shared = 0, per = 0, keptPer = 0, replayMs = -1, chunkMs = -1; std::vector<cudaEvent_t> ev; } sbSeen;
  // the trunk's like it: the pairformer's last `keep` blocks keep their saves from the forward for the backward instead
  // of recomputing them, as many as the step's peak left unused - grown only while the diffusion's chunk plan is its
  // widest (every sample at once, its saves kept), so the trunk takes only memory nothing else would use. perNN: a
  // block's saves' bytes a token pair, measured. (On the B200 at 384 tokens keeping all 48 took a step 1.08 -> 0.95 s
  // for 95 GB; each block's saves grow as n^2, so a crop keeps what its spare holds). nn: the token pairs of the step
  // that set keep - a larger step starts again from none and learns its own (a count taken at 91 tokens kept at 387,
  // a recipe's mirror image, filled the A100: every block 18x, and the rest of the step's peak with it)
  struct { int keep = 0; double perNN = 0; size_t nn = 0; } pfSeen;
  int sampleBatch = 8;   // the diffusion samples a denoiser pass (--sample-batch; 0, --sample-batch=auto: as many as the room holds)
  int maxRecycles = -1;  // a step runs 1 + U{0..max} cycles (--max-recycles; the recipe's: OpenFold3's num_recycles 3)
  int checkBatch = -1;
  int steps = 30, samples = 48, batch = -1, crop = -1, saveEvery = 0, checkCkpt = -1, checkPerm = -1, checkBf16 = -1, checkConfs = -1, checkChunk = -1, checkTcBwd = -1, checkStep = -1; std::string init = "bundle";
  bool dropout = true, dropInFixed = false, bf16Trunk = false, bf16Confidence = false, offloadPairs = false;
  double transitionChunkM = 64;
  int world = 1, rank = 0; std::string dp = "nccl", rendezvous;      // data parallel (of3dist.cuh)
  bool sameDraws = false;   // --same-draws: every rank rank 0's examples and draws (the averaging's check: one process's step)   // (dropInFixed: --check-ckpt's fixed draws with the masks on)
  // (validation uncropped by default, as OpenFold3, Boltz-2 and Protenix validate: --val-crop to bound an entry)
  std::string valPath; int valEvery = 0, valSamples = 5, valSteps = 200, valCrop = 1 << 30; unsigned seed = 1; bool smoke = false, ckpt = true;
  int maxKept = 1 << 30;   // --max-kept-saves=N: at most N pairformer blocks' saves kept past the forward (0: every block recomputed - OpenFold3's blocks_per_ckpt 1, the memory-minimal arm)
  double lrMax = 0; long warmup = -1;
  bool samplesSet = false, lrSet = false, trunkSet = false, confidenceSet = false;
  for (int i = 1; i < argc; ++i) {
    auto opt = [&](const char* k) { const size_t l = strlen(k); return !strncmp(argv[i], k, l) ? argv[i] + l : nullptr; };
    if (auto v = opt("--bundle=")) bundle = v;
    else if (auto v = opt("--family=")) family = v;
    else if (auto v = opt("--examples=")) examplesPath = v;
    else if (auto v = opt("--steps=")) steps = atoi(v);
    else if (auto v = opt("--samples=")) { samples = atoi(v); samplesSet = true; }
    else if (auto v = opt("--sample-batch=")) sampleBatch = !strcmp(v, "auto") ? 0 : std::max(1, atoi(v));
    else if (auto v = opt("--diffusion-saves=")) diffSaves = !strcmp(v, "keep") ? 1 : !strcmp(v, "recompute") ? 2 : 0;
    else if (auto v = opt("--max-recycles=")) maxRecycles = std::max(0, atoi(v));
    else if (auto v = opt("--check-batch=")) checkBatch = atoi(v);
    else if (auto v = opt("--batch=")) batch = std::max(1, atoi(v));
    else if (auto v = opt("--crop=")) crop = atoi(v);
    else if (auto v = opt("--seed=")) seed = (unsigned)atoi(v);
    else if (auto v = opt("--lr=")) { lrMax = atof(v); lrSet = true; }
    else if (auto v = opt("--warmup=")) warmup = atol(v);
    else if (auto v = opt("--save=")) savePath = v;
    else if (auto v = opt("--save-every=")) saveEvery = atoi(v);
    else if (auto v = opt("--resume=")) resumePath = v;
    else if (!strcmp(argv[i], "--smoke")) smoke = true;
    else if (!strcmp(argv[i], "--no-ckpt")) ckpt = false;
    else if (auto v = opt("--max-kept-saves=")) maxKept = atoi(v);
    else if (!strcmp(argv[i], "--no-dropout")) dropout = false;
    else if (!strcmp(argv[i], "--bf16")) { bf16Trunk = true; trunkSet = true; }
    else if (!strcmp(argv[i], "--bf16-confidence")) { bf16Confidence = true; confidenceSet = true; }
    else if (!strcmp(argv[i], "--fp32")) { bf16Trunk = bf16Confidence = false; trunkSet = confidenceSet = true; }
    else if (!strcmp(argv[i], "--mem")) MEM_REPORT = true;
    else if (!strcmp(argv[i], "--profile")) profileStep = true;   // the last step's kernels by GPU time (CUPTI, af3's profile.cuh)
    else if (!strcmp(argv[i], "--no-tc-bwd")) setTcBwd(false);   // bwdBf where bwdTc (the grid backward on tcgen05) would run
    else if (!strcmp(argv[i], "--offload-pairs")) offloadPairs = true;
    else if (auto v = opt("--transition-chunk=")) transitionChunkM = atof(v);
    else if (auto v = opt("--world=")) world = atoi(v);
    else if (auto v = opt("--rank=")) rank = atoi(v);
    else if (auto v = opt("--dp=")) dp = v;
    else if (auto v = opt("--rendezvous=")) rendezvous = v;
    else if (!strcmp(argv[i], "--same-draws")) sameDraws = true;
    else if (auto v = opt("--check-ckpt=")) checkCkpt = atoi(v);
    else if (auto v = opt("--check-step=")) checkStep = atoi(v);
    else if (auto v = opt("--check-perm=")) checkPerm = atoi(v);
    else if (auto v = opt("--check-bf16=")) checkBf16 = atoi(v);
    else if (auto v = opt("--check-chunk=")) checkChunk = atoi(v);
    else if (auto v = opt("--check-tc-bwd=")) checkTcBwd = atoi(v);
    else if (auto v = opt("--check-conformers=")) checkConfs = atoi(v);
    else if (auto v = opt("--init=")) init = v;
    else if (auto v = opt("--source=")) sourceDir = v;
    else if (auto v = opt("--val=")) valPath = v;
    else if (auto v = opt("--val-every=")) valEvery = atoi(v);
    else if (auto v = opt("--val-samples=")) valSamples = atoi(v);
    else if (auto v = opt("--val-steps=")) valSteps = atoi(v);
    else if (auto v = opt("--val-crop=")) valCrop = atoi(v);
    else if (!strcmp(argv[i], "--tf32")) g::TF32 = true;
    else if (rec.arg(argv[i])) {}
    else { fprintf(stderr, "%s: unknown argument %s\n", PROG, argv[i]); return 1; }
  }
  if (examplesPath.empty()) { fprintf(stderr, "%s: --examples=<file> is required\n", PROG); return 1; }
  // the recipe's settings (its checks, its sample count and learning rate - each still a flag)
  if (!rec.configure(family, !sourceDir.empty())) return 1;
  if (!samplesSet) samples = rec.samples;
  if (!lrSet) lrMax = rec.maxLr;
  if (crop < 0) crop = rec.crop;
  // (the recipe's global batch - OpenFold3's 256, 8 devices x 32 nodes - over the ranks)
  if (batch < 0) batch = std::max(1, rec.batch / std::max(1, world));
  // (the recipe's precision - the trunk bf16, the confidence head float32 unless --bf16-confidence; --fp32 for float32 throughout)
  if (!trunkSet) bf16Trunk = rec.bf16Trunk;
  if (!confidenceSet) bf16Confidence = rec.bf16Confidence;
#ifdef GRAD_F64
  bf16Trunk = bf16Confidence = false;   // (a float64 build: the references' arithmetic, no bf16 kernels)
#endif
  if (warmup < 0) warmup = rec.warmup;
  if (maxRecycles < 0) maxRecycles = rec.maxRecycles;
  std::vector<std::string> lines;
  {
    std::ifstream f(examplesPath); std::string l;
    if (!f) { fprintf(stderr, "cannot read %s\n", examplesPath.c_str()); return 1; }
    while (std::getline(f, l)) if (!l.empty() && l[0] != '#') lines.push_back(l);
    if (lines.empty()) { fprintf(stderr, "%s names no example\n", examplesPath.c_str()); return 1; }
  }
  // data parallel: a rank's GPU (NCCL: one each), its own draws, rank 0 alone writing the log and the checkpoint
  if (world > 1) {
    if (rank < 0 || rank >= world || rendezvous.empty() || (dp != "nccl" && dp != "files")) {
      fprintf(stderr, "%s: --world=%d needs --rank in [0, world), --rendezvous=<dir> and --dp=nccl|files\n", PROG, world); return 1;
    }
    int devices = 1; GK(cudaGetDeviceCount(&devices));
    if (dp == "nccl") GK(cudaSetDevice(rank % devices));
    if (rank > 0) { if (!freopen("/dev/null", "w", stdout)) return 1; }
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  g::ARENA.growable();   // (one contiguous range that grows: the arena holds its peak, never a fragmented multiple of it)
  if (offloadPairs && (!ckpt || checkCkpt >= 0)) { fprintf(stderr, "--offload-pairs keeps block inputs only: it needs the blocks recomputed (not --no-ckpt or --check-ckpt)\n"); return 1; }
  std::unique_ptr<g::Comm> comm;
  if (world > 1) {
    if (dp == "nccl") comm.reset(new g::NcclComm(rank, world, rendezvous));
    else comm.reset(new g::FileComm(rank, world, rendezvous));
  }
  std::vector<std::string> walkLines;        // (the weight walk, kept for --source)
  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; walkLines = lf::weights::af3WeightLines(family, S); return walkLines; });
  const lf::FamilyFlags& FF = lf::familyFor(family);
  memPhase("bundle loaded");
  const bool padded = FF.paddedAtomKeys, qblock = FF.qblockAtomKeys;
  std::vector<Example> examples;
  examples.push_back(loadExample(lines[0], padded, qblock));        // (the first in M while the modules read its metas)
  for (const char* f : {"trunk.dialect.chaiTokenEmbedding", "trunk.dialect.structuralTokens",
                        "trunk.dialect.chaiAtomStack", "trunk.dialect.recycleFromInit"})
    if (M.flag(f)) { fprintf(stderr, "%s: %s is not composed here yet\n", PROG, f); return 1; }
  setAdaMode(false);
  const int dense0 = examples[0].dense;
  auto has = [&](const std::string& k) { return M.has(k); };
  g::Params ps;
  // the parameters and their gradients from one growable range (a cudaMalloc a tensor rounds each of 3760 up)
  g::Arena paramSlab; paramSlab.growable();
  auto load = [&](const std::string& nm, g::Param& p, size_t len) {
    p.name = nm; p.n = len; p.w = paramSlab.get(len); p.g = paramSlab.zeros(len); ps.add(p);
    if (M.at(nm).length != len) { fprintf(stderr, "%s: %zu in the bundle, %zu expected\n", nm.c_str(), M.at(nm).length, len); exit(1); }
    std::vector<float> h(len); GK(cudaMemcpy(h.data(), W(nm), len * 4, cudaMemcpyDeviceToHost));
    std::vector<g::real> r(h.begin(), h.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  };
  auto stackFlags = [&](g::af3::AtomStack& st, const std::string& B0) {
    for (auto& b : st.blocks) {
      b.keyMasked = M.flag(B0 + ".keyMaskedAtomAttention"); b.chained = M.flag(B0 + ".chainedAtomLayerNorm");
      b.noResidual = M.flag(B0 + ".diffusionNoResidual"); b.maskActPerBlock = M.flag(B0 + ".maskAtomActPerBlock");
    }
  };
  // ---- target_feat
  g::af3::TargetFeat tfm;
  {
    const std::string E = "targetFeat.encoder";
    g::af3::DiffEncoder& e = tfm.enc;
    e.C = (int)M.meta(E + ".channels"); e.Cp = (int)M.meta(E + ".pairChannels"); e.H = (int)M.meta(E + ".heads");
    e.D = (int)M.meta(E + ".dimension"); e.perToken = (int)M.meta(E + ".perTokenChannels");
    e.Cst = has(E + ".embedTrunkSingleCond") ? (int)(M.at(E + ".embedTrunkSingleCond").length / e.C) : 0;
    e.Cz = has(E + ".embedTrunkPairCond") ? (int)(M.at(E + ".embedTrunkPairCond").length / e.Cp) : 0;
    e.rawCharge = M.flag("trunk.dialect.rawRefCharge"); e.preTrunkQuery = M.flag("trunk.dialect.preTrunkQuery");
    e.keysUidFromQueries = M.flag("trunk.dialect.keysUidFromQueriesLayout"); e.maskPaddedKeys = M.flag("trunk.dialect.maskPaddedKeys");
    int nb = 0; while (M.has(E + ".blocks." + std::to_string(nb) + ".qProjection")) ++nb;
    g::af3::forEachParam(e, E, "targetFeat.reference", nb, M.flag(E + ".pairNormPerBlock"), M.has(E + ".blocks.0.ffwAToB"),
                         M.has(E + ".blocks.0.queryLayerNormScale"), !M.has(E + ".blocks.0.Transition2"), has, load);
    stackFlags(e.stack, E + ".blocks.0");
    tfm.dnCols = M.flag("trunk.dialect.targetDnClass");
    tfm.atomOnly = M.flag("trunk.dialect.targetFeatAtomOnly");       // (boltz2: the encoder's columns plus six token terms)
    if (tfm.atomOnly) {
      const std::string S = E + ".targetFeatSum.";
      g::af3::forEachParam(tfm.sum, e.perToken, (int)(M.at(S + "method").length / e.perToken), has(S + "dnResType"), load);
    }
  }
  // ---- the trunk embedder and the distogram head
  const std::string TE = "trunk.embedder.";
  g::af3::TrunkEmbedder te;
  te.C = (int)M.meta(TE + "pairChannels"); te.Cs = (int)M.meta(TE + "singleChannels"); te.Cm = (int)M.meta(TE + "msaChannels");
  te.F = (int)M.meta(TE + "targetFeatWidth"); te.fromSingle = M.flag("trunk.dialect.pairInitFromSingle");
  te.msaWidth = (int)(M.at(TE + "msaActivations").length / te.Cm);
  g::af3::forEachParam(te, has, load);
  if (has(TE + "boltz2DnMsa")) {   // (a copy, as the bundle's is freed before training starts)
    float* row; GK(cudaMalloc(&row, te.Cm * sizeof(float)));
    GK(cudaMemcpy(row, W(TE + "boltz2DnMsa"), te.Cm * sizeof(float), cudaMemcpyDeviceToDevice));
    te.dnMsa = row;
  }
  g::af3::DistogramHead dh; dh.C = te.C; dh.bins = (int)M.meta("trunk.distogram.bins");
  dh.scale = M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.f;
  if (M.has("trunk.distogram.hidden")) dh.Hd = (int)M.at("trunk.distogram.hiddenBias").length;
  g::af3::forEachParam(dh, has, load);
  // ---- the template embedder (test_af3tmpl.cu's setup)
  g::af3::TemplateEmbedder tm;
  {
    const std::string P = "trunk.template.";
    tm.fused = M.flag(P + "fused"); tm.outer = M.flag("template.outerResidual"); tm.chaiMask = M.flag("trunk.dialect.chaiTemplates");
    tm.d = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
    const int Ct = (int)M.meta(P + "channels"), Cq = (int)(M.at(P + "queryEmbeddingNormScale").length);
    const int width = (int)M.meta("template.featureWidth");
    const int tb = tm.fused ? 0 : (int)(M.at(P + "templatePairEmbedding0").length / Ct);
    int nb = 0; while (M.has(P + "blocks." + std::to_string(nb) + ".pairTransition.transition1")) ++nb;
    const std::string B0 = P + "blocks.0";
    const int Hp = (int)(M.at(B0 + ".pairAttention1.pairBiasProjection").length / Ct);
    const int Dp = (int)(M.at(B0 + ".pairAttention1.qProjection").length / Ct / Hp);
    const int tf_ = (int)(M.at(B0 + ".pairTransition.transition1").length / (2 * (size_t)Ct * Ct));
    g::af3::forEachParam(tm, Cq, Ct, width, tb, nb, Hp, Dp, tf_, M.has(B0 + ".pairAttention1.gatingQueryBias"),
                         M.flag("trunk.dialect.parallelPairformer"), has, load);
  }
  // ---- the MSA stack and the pairformer
  const g::af3::Dialect dl{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
  const bool doubleAdd = M.flag("trunk.dialect.msaDoubleAddPair");
  int nMsa = 0; while (M.has("trunk.msaBlocks." + std::to_string(nMsa) + ".pairChannels")) ++nMsa;
  std::vector<g::af3::MsaBlock> msaB(nMsa);
  for (int k = 0; k < nMsa; ++k) {
    const std::string pre = "trunk.msaBlocks." + std::to_string(k);
    g::af3::MsaBlock& b = msaB[k];
    b.updateFirst = M.flag("trunk.dialect.msaUpdateBeforeOuterProduct"); b.chai = M.flag("trunk.dialect.groupedOuterProduct");
    if (b.chai) { fprintf(stderr, "%s: chai-1's grouped MSA is not composed here yet\n", PROG); return 1; }
    g::af3::forEachParam(b, pre, (int)M.meta(pre + ".pairChannels"), (int)M.meta(pre + ".msaChannels"),
                         (int)M.meta(pre + ".pairAttention1.heads"), (int)M.meta(pre + ".pairAttention1.dimension"),
                         (int)M.meta(pre + ".msaAttention1.heads"), (int)M.meta(pre + ".msaAttention1.dimension"),
                         (int)M.meta(pre + ".outerProductMean.outerChannels"), 1,
                         M.has(pre + ".outerProductMean.leftProjectionBias"), M.has(pre + ".pairAttention1.gatingQueryBias"), load);
    b.opm.biasAfterNorm = M.flag("trunk.dialect.opmBiasAfterNorm");
    b.att.chaiMask = M.flag("trunk.dialect.chaiMsaFeatures");
  }
  // the trunk's blocks: the pairformer's - or Mol-1's (trunk.cuh's runTrunk): its PairMixer stack at the pair's width
  // (pairformer blocks without the triangle attention) first, then the pairformer at its own narrower width between two
  // bias-free adapters (trunkPairIn into it, trunkPairOut back - each overwriting, not a residual); one list, each block
  // at its own width
  int nMix = 0; while (M.has("trunk.pairMixerBlocks." + std::to_string(nMix) + ".singleChannels")) ++nMix;
  int nPf = 0; while (M.has("trunk.pairformerBlocks." + std::to_string(nPf) + ".singleChannels")) ++nPf;
  nPf += nMix;
  std::vector<g::af3::Pairformer> pf(nPf);
  for (int k = 0; k < nPf; ++k) {
    const std::string pre = k < nMix ? "trunk.pairMixerBlocks." + std::to_string(k) : "trunk.pairformerBlocks." + std::to_string(k - nMix);
    const int Cz = (int)M.meta(pre + ".pairChannels"), Cs = (int)M.meta(pre + ".singleChannels");
    const bool grid = M.has(pre + ".pairAttention1.heads");
    g::af3::forEachParam(pf[k], pre, Cz, Cs, grid ? (int)M.meta(pre + ".pairAttention1.heads") : 0, grid ? (int)M.meta(pre + ".pairAttention1.dimension") : 0,
                         (int)M.meta(pre + ".singleAttention.heads"), (int)M.meta(pre + ".singleAttention.dimension"),
                         (int)(M.at(pre + ".pairTransition.transition1").length / (2 * (size_t)Cz * Cz)),
                         (int)(M.at(pre + ".singleTransition.transition1").length / (2 * (size_t)Cs * Cs)),
                         grid && M.has(pre + ".pairAttention1.gatingQueryBias"), true, load, grid, M.flag("trunk.dialect.parallelPairformer"));
  }
  g::Linear mixIn, mixOut;   // (Mol-1's adapters; Cn its pairformer's width)
  const int Cn = nMix ? (int)M.meta("trunk.trunkPairChannels") : 0;
  if (nMix) {
    const int Cw = (int)M.meta("trunk.pairMixerBlocks.0.pairChannels");
    auto adapter = [&](g::Linear& l, const char* nm, int K, int N) {
      l.K = K; l.N = N; l.hasBias = false; l.trans = false; l.w.fanIn = K; load(nm, l.w, (size_t)K * N);
    };
    adapter(mixIn, "trunk.trunkPairIn", Cw, Cn); adapter(mixOut, "trunk.trunkPairOut", Cn, Cw);
  }
  // ---- the denoiser (test_af3denoise.cu's setup)
  g::af3::Denoiser dn;
  {
    const std::string P = "diffusion.conditioning", E = "diffusion.encoder", Dd = "diffusion.decoder", Tn = "diffusion.transformer";
    g::af3::DiffCond& c = dn.cond;
    c.Cz = (int)M.meta(P + ".pairChannels"); c.Cs = (int)M.meta(P + ".seqChannels");
    c.Czt = (int)M.meta(P + ".trunkPairChannels"); c.Cst = (int)M.meta(P + ".trunkSingleChannels");
    c.F = (int)M.meta(P + ".targetFeatWidth"); c.rel = (int)M.meta(P + ".relativeWidth");
    c.nc = (int)M.at(P + ".fourierWeight").length; c.pad = M.flag("trunk.dialect.padSingleCondUnknownDna");
    c.dnCols = M.flag("trunk.dialect.targetDnClass");
    if (c.dnCols && (!c.pad || c.F != 449)) { fprintf(stderr, "%s: a DNA-unknown target_feat is 449 wide into two padded columns, not %d%s\n", PROG, c.F, c.pad ? "" : " unpadded"); return 1; }
    if (c.dnCols && te.F != 63 + tfm.enc.perToken + 2) { fprintf(stderr, "%s: target_feat is %d columns and the trunk reads %d\n", PROG, 63 + tfm.enc.perToken + 2, te.F); return 1; }
    c.split = has(P + ".zTrunkProjection"); c.relpe = !c.split && has(P + ".relpeProjection");
    g::af3::DiffEncoder& e = dn.enc;
    e.C = (int)M.meta(E + ".channels"); e.Cp = (int)M.meta(E + ".pairChannels"); e.H = (int)M.meta(E + ".heads");
    e.D = (int)M.meta(E + ".dimension"); e.perToken = (int)M.meta(E + ".perTokenChannels");
    e.Cst = (int)M.meta(E + ".trunkSingleChannels"); e.Cz = (int)M.meta(E + ".trunkPairChannels");
    e.rawCharge = M.flag("trunk.dialect.rawRefCharge"); e.preTrunkQuery = M.flag("trunk.dialect.preTrunkQuery");
    e.keysUidFromQueries = M.flag("trunk.dialect.keysUidFromQueriesLayout"); e.maskPaddedKeys = M.flag("trunk.dialect.maskPaddedKeys");
    int nbE = 0; while (M.has(E + ".blocks." + std::to_string(nbE) + ".qProjection")) ++nbE;
    int nbD = 0; while (M.has(Dd + ".blocks." + std::to_string(nbD) + ".qProjection")) ++nbD;
    dn.decStack.C = (int)M.meta(Dd + ".channels"); dn.decStack.Cp = (int)M.meta(Dd + ".pairChannels");
    dn.decStack.H = (int)M.meta(Dd + ".heads"); dn.decStack.D = (int)M.meta(Dd + ".dimension");
    g::af3::DiffTransformer& t = dn.tr;
    t.C = (int)M.meta(Tn + ".channels"); t.Cc = (int)M.meta(Tn + ".condChannels"); t.Cz = (int)M.meta(Tn + ".pairChannels");
    t.H = (int)M.meta(Tn + ".heads"); t.D = (int)M.meta(Tn + ".dimension"); t.perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock");
    t.factor = (int)M.meta(Tn + ".transitionFactor"); t.noResidual = M.flag(Tn + ".noResidual");
    int nSuper = 0; while (M.has(Tn + ".superBlocks." + std::to_string(nSuper) + ".pairLogitsProjection")) ++nSuper;
    g::af3::forEachParam(dn, nbE, nbD, nSuper, M.flag(E + ".pairNormPerBlock"), M.has(E + ".blocks.0.ffwAToB"),
                         M.has(E + ".blocks.0.queryLayerNormScale"), !M.has(E + ".blocks.0.Transition2"),
                         M.has(Tn + ".superBlocks.0.blocks.0.ffwAToB"), M.has(Tn + ".superBlocks.0.blocks.0.queryLayerNormScale"), has, load);
    stackFlags(e.stack, E + ".blocks.0");
    stackFlags(dn.decStack, Dd + ".blocks.0");
  }
  // ---- the confidence head (test_af3conf.cu's setup)
  g::af3::ConfidenceHead ch;
  {
    const std::string P = "confidence";
    ch.C = (int)M.meta(P + ".pairChannels"); ch.Cs = (int)M.meta(P + ".singleChannels"); ch.F = (int)M.meta(P + ".targetFeatWidth");
    ch.reembed = M.flag("trunk.dialect.reembedConfidencePair"); ch.globalNorm = M.flag("trunk.dialect.confidenceGlobalNorm");
    ch.binMode = M.flag("trunk.dialect.confidenceCaDgram") ? g::af3::BIN_CA : g::af3::BIN_AF3;
    ch.bins = ch.reembed ? 64 : (int)(M.at(P + ".distogramFeatProject").length / ch.C); ch.dense = dense0;
    ch.preSym = M.flag("trunk.dialect.preSymmetrisedPde");
    ch.d = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
    int nb = 0; while (M.has(P + ".blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
    const std::string B0 = P + ".blocks.0";
    const bool hasGrid = M.has(B0 + ".pairAttention1.heads");
    g::af3::forEachParam(ch, nb, hasGrid ? (int)M.meta(B0 + ".pairAttention1.heads") : 0,
                         hasGrid ? (int)M.meta(B0 + ".pairAttention1.dimension") : 0, (int)M.meta(B0 + ".singleAttention.heads"),
                         (int)M.meta(B0 + ".singleAttention.dimension"),
                         (int)(M.at(B0 + ".pairTransition.transition1").length / (2 * (size_t)ch.C * ch.C)),
                         (int)(M.at(B0 + ".singleTransition.transition1").length / (2 * (size_t)ch.Cs * ch.Cs)),
                         M.has(B0 + ".pairAttention1.gatingQueryBias"), hasGrid, M.flag("trunk.dialect.parallelPairformer"), has, load);
  }
  // the confidence head's parameters: left out of an example's clip and count when its confidence losses weigh zero
  // (runner.py _get_sample_disabled_param_names); they were the last added
  const size_t confFrom = [&] { size_t k = 0; for (auto* p : ps.all) { if (!p->name.compare(0, 11, "confidence.")) break; ++k; } return k; }();
  size_t nparams = 0; for (auto* p : ps.all) nparams += p->n;
  // the transitions a chunk of rows at a time, their hidden layers recomputed in the backward (--transition-chunk:
  // millions of hidden elements a chunk; OpenFold3's transition_ckpt_chunk_size): the pair transition's hidden layer
  // is 8 pairs wide, the largest single save of a pair-stack block
  auto chunkTransitions = [&](double millions) {
    const size_t ce = (size_t)(millions * 1e6);
    auto chunk = [&](g::af3::Pairformer& b) { b.pairTrans.chunkElems = ce; };
    for (auto& b : pf) chunk(b);
    for (auto& b : msaB) { chunk(b.pairHalf); b.trans.chunkElems = ce; }
    for (auto& b : ch.blocks) chunk(b);
    for (auto& b : tm.blocks) chunk(b);
  };
  chunkTransitions(transitionChunkM);
  memPhase("parameters");
  printf("%s (%s): %d MSA blocks, %d pairformer blocks; %zu tensors, %.1f M parameters (%zu in the confidence head)\n",
         family.c_str(), bundle.c_str(), nMsa, nPf, ps.all.size(), nparams / 1e6, ps.all.size() - confFrom);
  const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;

  // (lines naming the same input and truth - an entry's chains and interfaces - share one load, their own fields apart)
  for (size_t k = 1; k < lines.size(); ++k) {
    std::string in, tr; { std::istringstream ls(lines[k]); ls >> in >> tr; }
    size_t same = examples.size();
    for (size_t j = 0; j < examples.size(); ++j) if (examples[j].input == in && examples[j].truthPath == tr) { same = j; break; }
    if (same == examples.size()) { examples.push_back(loadExample(lines[k], padded, qblock)); continue; }
    Example e = examples[same];
    const std::string oldPerms = e.permsPath, oldConfs = e.confsPath, oldBonds = e.bondsPath, oldChirals = e.chiralsPath;
    applyFields(e, lines[k]);
    if (e.permsPath != oldPerms) { fprintf(stderr, "%s: one input, two perms files\n", in.c_str()); return 1; }
    if (e.confsPath != oldConfs) { fprintf(stderr, "%s: one input, two conformers files\n", in.c_str()); return 1; }
    if (e.bondsPath != oldBonds) { fprintf(stderr, "%s: one input, two bonds files\n", in.c_str()); return 1; }
    if (e.chiralsPath != oldChirals) { fprintf(stderr, "%s: one input, two chirals files\n", in.c_str()); return 1; }
    examples.push_back(std::move(e));
  }
  printf("every example's atom windows rebuilt as the featuriser built them\n");
  // the recipe's truth masks on each (an entry they leave nothing of, left out), and what its draws need: an entry it
  // mirrors its mirror image (mirror=, loaded here and masked the same), one it atomises the featuriser that made it
  {
    std::map<std::string, std::shared_ptr<const Example>> mirrors;
    std::vector<Example> kept;
    for (auto& e : examples) {
      if (!rec.prepare(e)) continue;
      // (a recipe that draws no template trains on the padding of an input built without them: real templates in the
      // input drop the padding's weight below N_TEMPLATES, so the template term would be wrong - refused, not warned)
      if (rec.paddingOnly && std::any_of(e.slots.begin(), e.slots.end(), [](const auto& s) { return s.geo; })) {
        fprintf(stderr, "%s: %s has templates, and this recipe trains without them on the padding of an input that has none, so its "
                "template term would be wrong: rebuild the example without --rcsb-templates (make_of3_example.py skips them for "
                "mol1 and rosettafold3 now)\n", PROG, e.input.c_str());
        return 1;
      }
      if (rec.mirrorProb(e) > 0) {
        if (e.mirrorPath.empty()) {
          fprintf(stderr, "%s: %s: the recipe mirrors %.0f%% of its draws and the line has no mirror= (make_of3_example.py --mirror)\n",
                  PROG, e.input.c_str(), 100 * rec.mirrorProb(e));
          return 1;
        }
        auto& m = mirrors[e.mirrorPath];
        if (!m) {
          std::ifstream f(e.mirrorPath); std::string ml;
          while (std::getline(f, ml) && (ml.empty() || ml[0] == '#')) {}
          if (ml.empty()) { fprintf(stderr, "%s: %s: no line\n", PROG, e.mirrorPath.c_str()); return 1; }
          Example me = loadExample(ml, padded, qblock);
          if (!rec.prepare(me)) { fprintf(stderr, "%s: %s: the mirror image's truth masks leave nothing\n", PROG, e.mirrorPath.c_str()); return 1; }
          m = std::make_shared<const Example>(std::move(me));
        }
        e.mirror = m;
      }
      if (rec.atomizes(e) && e.featArgs.empty()) {
        fprintf(stderr, "%s: %s: the recipe atomises residues at random, re-featurising the entry, and the line has no featuriser= "
                "(make_of3_example.py writes one)\n", PROG, e.input.c_str());
        return 1;
      }
      kept.push_back(std::move(e));
    }
    if (kept.empty()) { fprintf(stderr, "%s: no example left\n", PROG); return 1; }
    examples = std::move(kept);
  }
  loadExample(lines[0], padded, qblock);                                   // (M is the first example's again: the port reads it)

  // ---- the activations, sized per step
  // --offload-pairs: the trunk's block inputs (the pair each MSA and pairformer block starts from - what the backward
  // recomputes the block from) kept in pinned host memory instead of on the device. The device holds three of them in
  // a ring: block j reads ring[j % 3] and writes ring[(j + 1) % 3], and its input is copied out on a second stream while
  // block j + 1 runs (block j + 2 overwrites that slot, so it waits for the copy); the backward copies block j - 1's
  // input back while block j's recomputation and backward run. The last block's output - what the heads and the
  // denoiser read - stays on the device. 53 pairs of n^2 x 128 floats: 4 GB at 384 tokens, 16 GB at 768, 28 GB at 1024.
  struct PairOffload {
    g::real* host = nullptr; size_t cap = 0;
    cudaStream_t copy = nullptr;
    std::vector<cudaEvent_t> out, in;     // block j's input: copied to the host, copied back
    void need(size_t elems, int blocks) {
      if (!copy) GK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
      while ((int)out.size() < blocks) { cudaEvent_t a, b; GK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming)); GK(cudaEventCreateWithFlags(&b, cudaEventDisableTiming)); out.push_back(a); in.push_back(b); }
      if (elems <= cap) return;
      if (host) GK(cudaFreeHost(host));
      GK(cudaHostAlloc((void**)&host, elems * sizeof(g::real), cudaHostAllocDefault)); cap = elems;
    }
    // the copy stream after everything already on the compute stream
    void after(cudaStream_t s) { cudaEvent_t e; GK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); GK(cudaEventRecord(e, s)); GK(cudaStreamWaitEvent(copy, e, 0)); GK(cudaEventDestroy(e)); }
    // the compute stream after everything already on the copy stream
    void join(cudaStream_t s) { cudaEvent_t e; GK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); GK(cudaEventRecord(e, copy)); GK(cudaStreamWaitEvent(s, e, 0)); GK(cudaEventDestroy(e)); }
  } offload;
  struct Acts {
    int n = 0, S = 0;
    bool off = false;
    g::real *tf, *zEmb, *prevPair, *prevSingle, *logits, *zIn;
    g::real *mixOut = nullptr, *narrowOut = nullptr;   // (Mol-1: its adapters' inputs)
    std::vector<g::real*> pairs, msas, singles;
    std::vector<void*> owned;
    g::real* z(size_t k) { g::real* p = dzeros(k); owned.push_back(p); return p; }
    void release() { for (void* p : owned) GK(cudaFree(p)); owned.clear(); }
  };
  auto makeActs = [&](int n, int S, bool off = false) {
    Acts a; a.n = n; a.S = S; a.off = off;
    const size_t nn = (size_t)n * n;
    a.tf = a.z((size_t)n * te.F); a.zEmb = a.z(nn * Cz); a.prevPair = a.z(nn * Cz); a.prevSingle = a.z((size_t)n * Cs);
    a.logits = a.z(nn * dh.bins); a.zIn = doubleAdd ? a.z(nn * Cz) : nullptr;
    if (off) {
      offload.need((size_t)(nMsa + nPf) * nn * Cz, nMsa + nPf);
      g::real* ring[3] = {a.z(nn * Cz), a.z(nn * Cz), a.z(nn * Cz)};
      for (int k = 0; k < nMsa + nPf; ++k) a.pairs.push_back(ring[k % 3]);
      a.pairs.push_back(a.z(nn * Cz));
    } else
      for (int k = 0; k <= nMsa + nPf; ++k) a.pairs.push_back(a.z(nn * Cz));
    for (int k = 0; k <= nMsa; ++k) a.msas.push_back(a.z((size_t)S * n * Cm));
    for (int k = 0; k <= nPf; ++k) a.singles.push_back(a.z((size_t)n * Cs));
    if (nMix) { a.mixOut = a.z(nn * Cz); a.narrowOut = a.z(nn * Cn); }   // (Mol-1: its adapters' inputs, for their backward)
    return a;
  };
  // the trunk forward over d's current MSA rows, its saves in the arena
  g::af3::TargetFeatSave tfS; g::af3::EmbedSave emS; g::af3::TemplateSave tmS;
  std::vector<g::af3::MsaSave> msaS(nMsa);
  std::vector<g::af3::PairformerSave> pfS(nPf);
  auto embedBatch = [&](Dev& d) {
    auto eb = g::af3::EmbedBatch{d.ri, d.ti, d.asym, d.ent, d.sym, d.bonds, d.orders, d.msaRows, d.deletion, d.n, d.S};
    eb.pairedRow = d.pairedRow;
    eb.isDna = d.flags.isDna;
    te.pairedQuery = M.flag("trunk.dialect.msaPairedQueryRow") || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && d.S > 1);
    return eb;
  };
  // --offload-pairs: block j's input out to the host once block j is queued; block j waits for block j - 2's (whose
  // slot it writes)
  auto pairOut = [&](Acts& a, int j) {
    if (!a.off) return;
    const size_t nn = (size_t)a.n * a.n;
    offload.after(STREAM);
    GK(cudaMemcpyAsync(offload.host + (size_t)j * nn * Cz, a.pairs[j], nn * Cz * sizeof(g::real), cudaMemcpyDeviceToHost, offload.copy));
    GK(cudaEventRecord(offload.out[j], offload.copy));
  };
  auto pairSlot = [&](Acts& a, int j) { if (a.off && j >= 2) GK(cudaStreamWaitEvent(STREAM, offload.out[j - 2], 0)); };
  // ...and back for the backward: block j's input fetched (once everything queued before is past its slot)
  auto pairIn = [&](Acts& a, int j) {
    if (!a.off || j < 0) return;
    const size_t nn = (size_t)a.n * a.n;
    offload.after(STREAM);
    GK(cudaMemcpyAsync(a.pairs[j], offload.host + (size_t)j * nn * Cz, nn * Cz * sizeof(g::real), cudaMemcpyHostToDevice, offload.copy));
    GK(cudaEventRecord(offload.in[j], offload.copy));
  };
  auto pairReady = [&](Acts& a, int j) { if (a.off) GK(cudaStreamWaitEvent(STREAM, offload.in[j], 0)); };
  auto trunkForward = [&](Dev& d, Acts& a, int keep = 0) {
    const int n = d.n, S = d.S; const size_t nn = (size_t)n * n;
    if (a.off) offload.join(STREAM);    // (the last pass's copies out of the ring done before it is written again)
    auto eb = embedBatch(d);
    g::Range rEmb_("tr.embed");
    tfm.flags = d.flags;
    tfS = g::af3::targetFeatForward(tfm, d.b, d.aatype, d.profile, d.delMean, a.tf);
    emS = g::af3::trunkEmbedForward(te, eb, a.tf, a.prevPair, a.prevSingle, a.zEmb, a.singles[0], a.msas[0]);
    rec.pairInit(d, a.zEmb, n);   // (a recipe's own z_init term: Boltz-2's contact conditioning)
    GK(cudaMemcpyAsync(a.pairs[0], a.zEmb, nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
    tmS = g::af3::templateForward(tm, d.slots, d.templates, a.zEmb, d.pairMask, n, a.pairs[0]);
    memPhase("embed, templates");
    if (doubleAdd) GK(cudaMemcpyAsync(a.zIn, a.pairs[0], nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
    // each block's saves discarded as it finishes (OpenFold3's blocks_per_ckpt 1): the backward recomputes them from
    // the block's input, which pairs/msas/singles keep
    // (--no-ckpt keeps them, for --check-ckpt to hold the recomputation to)
    // (--bf16: the MSA blocks' and the pairformer's bf16 kernels, OpenFold3's bf16-mixed autocast over the MSA module
    // and the pairformer stack; the pair, MSA and single between blocks stay float32)
    const bool prevBf = g::BF16; g::BF16 = bf16Trunk;
    for (int k = 0; k < nMsa; ++k) {
      g::Range r_("tr.msa");
      const g::Arena::Mark mk = g::ARENA.mark();
      pairSlot(a, k);
      msaS[k] = g::af3::msaForward(msaB[k], dl, a.msas[k], a.pairs[k], d.msaMask, d.pairMask, d.pairMaskT, d.seqMask, a.msas[k + 1], a.pairs[k + 1], S, n);
      pairOut(a, k);
      if (k == 0) memPhase("MSA block, forward");
      if (ckpt) g::ARENA.rewind(mk);
    }
    if (doubleAdd) g::add(a.pairs[nMsa], a.zIn, nn * Cz);
    for (int k = 0; k < nPf; ++k) {
      g::Range r_("tr.pairformer");
      const g::Arena::Mark mk = g::ARENA.mark();
      pairSlot(a, nMsa + k);
      pfS[k] = g::af3::pairformerForward(pf[k], dl, a.pairs[nMsa + k], a.singles[k], d.pairMask, d.pairMaskT, d.seqMask, nullptr,
                                         a.pairs[nMsa + k + 1], a.singles[k + 1], n);
      pairOut(a, nMsa + k);
      if (nMix && k + 1 == nMix) {   // (Mol-1: the PairMixer's output kept, the pairformer's input its narrowing)
        GK(cudaMemcpyAsync(a.mixOut, a.pairs[nMsa + k + 1], nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        mixIn.forward(a.mixOut, a.pairs[nMsa + k + 1], nn);
      }
      if (k == 0) memPhase("pairformer block, forward");
      if (k == nPf - 1) pfSeen.perNN = (double)(g::ARENA.used - mk.used) / nn;
      if (ckpt && k < nPf - keep) g::ARENA.rewind(mk);
    }
    if (nMix) {   // (Mol-1: the narrow pair kept, the trunk's pair its widening)
      GK(cudaMemcpyAsync(a.narrowOut, a.pairs[nMsa + nPf], nn * Cn * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
      mixOut.forward(a.narrowOut, a.pairs[nMsa + nPf], nn);
    }
    g::BF16 = prevBf;
    g::af3::distogramForward(dh, a.pairs[nMsa + nPf], n, a.logits);
  };
  // the trunk stacks' dropout seeds for cycle `pass` of a step whose draw is `dropBase` - fresh masks every recycle, as
  // every reference draws them (torch's dropout a call); the last cycle's stay set, so the backward's recomputation
  // regenerates the masks its forward used
  uint64_t dropBase = 0;
  auto seedCycle = [&](int pass) {
    const uint64_t b = dropBase * 1000 + 1000003ull * (uint64_t)pass;
    for (size_t k = 0; k < pf.size(); ++k) pf[k].dropSeed = b + k;
    for (size_t k = 0; k < msaB.size(); ++k) { msaB[k].dropSeed = b + 100 + k; msaB[k].pairHalf.dropSeed = b + 200 + k; }
    for (size_t k = 0; k < tm.blocks.size(); ++k) tm.blocks[k].dropSeed = b + 300 + k;
  };
  // `c` cycles (model.py run_trunk): the first c - 1 without a gradient, each handing its pair and single on; `draw`
  // fills the cycle's MSA rows first
  auto cycles = [&](Dev& d, Acts& a, int c, const std::function<void()>& draw, int keep = 0) {   // (keep: the last pass's)
    const size_t nn = (size_t)d.n * d.n;
    GK(cudaMemsetAsync(a.prevPair, 0, nn * Cz * sizeof(g::real), STREAM));
    GK(cudaMemsetAsync(a.prevSingle, 0, (size_t)d.n * Cs * sizeof(g::real), STREAM));
    for (int pass = 0; pass < c; ++pass) {
      seedCycle(pass);
      draw();
      g::ARENA.reset();
      trunkForward(d, a, pass + 1 == c ? keep : 0);
      if (pass + 1 == c) break;
      GK(cudaMemcpyAsync(a.prevPair, a.pairs[nMsa + nPf], nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(a.prevSingle, a.singles[nPf], (size_t)d.n * Cs * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
    }
  };

  // ---- the composition, against the port: the first example whole, the port's own (prefix) MSA rows - when it is no
  // larger than a crop (both trunks side by side, uncropped, are what this check costs)
  if (examples[0].n > crop) printf("the composition check skipped: the first example (%d tokens) is larger than a crop\n", examples[0].n);
  else {
    const bool bfWas = bf16Trunk; bf16Trunk = false;     // (the composition is float32's, against the float32 port)
    MSA_DRAW = "prefix";
    const float* refTf = buildTargetFeat();
    Trunk t = makeTrunk(nullptr, 64, false, refTf);
    std::map<std::string, std::vector<float>> seams;
    runTrunk<float>(t, [&](const char* nm, const float* p, size_t len) {
      if (strcmp(nm, "z_init_generic") && strcmp(nm, "z_after_template") && strcmp(nm, "z_after_msa")) return;
      std::vector<float> h(len); CK(cudaMemcpyAsync(h.data(), p, len * 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM)); seams[nm] = std::move(h);
    });
    CK(cudaStreamSynchronize(STREAM));
    const Example& e = examples[0];
    const int n = e.n; const size_t nn = (size_t)n * n;
    Dev d; upload(d, e, padded, qblock, t.S);
    {
      // the port's rows in place of a draw
      const size_t rows = (size_t)t.S * n;
      std::vector<float> h(rows);
      GK(cudaMemcpy(d.msaRows, t.msaRows, rows * 4, cudaMemcpyDeviceToDevice));
      GK(cudaMemcpy(h.data(), t.deletion, rows * 4, cudaMemcpyDeviceToHost));
      std::vector<g::real> r(h.begin(), h.end()); GK(cudaMemcpy(d.deletion, r.data(), rows * sizeof(g::real), cudaMemcpyHostToDevice));
      GK(cudaMemcpy(h.data(), t.msaMask, rows * 4, cudaMemcpyDeviceToHost));
      r.assign(h.begin(), h.end()); GK(cudaMemcpy(d.msaMask, r.data(), rows * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    Acts a = makeActs(n, t.S);
    auto hostF = [&](const float* p, size_t len) { std::vector<float> h(len); GK(cudaMemcpy(h.data(), p, len * 4, cudaMemcpyDeviceToHost)); return h; };
    bool ok = true;
    auto cmp = [&](const char* what, const g::real* mine, const float* port, size_t len) {
      const double e_ = g::relRms(g::host(mine, len), hostF(port, len));
      printf("  trunk %-26s against af3's runTrunk: %.3e%s\n", what, e_, e_ < 1e-3 ? "" : "  <-- ABOVE 1e-3");
      ok &= e_ < 1e-3;
    };
    cycles(d, a, 1, [] {});
    CK(cudaStreamSynchronize(STREAM));
    for (auto& [nm, h] : seams) {
      const g::real* mine = nm == "z_after_msa" ? a.pairs[nMsa] : nm == "z_init_generic" ? a.zEmb : a.pairs[0];
      printf("  seam %-18s against the port's: %.3e\n", nm.c_str(), g::relRms(g::host(mine, nn * Cz), h));
    }
    cmp("pair (pass 0)", a.pairs[nMsa + nPf], t.pair, nn * Cz); cmp("single (pass 0)", a.singles[nPf], t.single, (size_t)n * Cs);
    for (int pass = 1; pass < 3; ++pass) {
      if (!t.inPlaceRecycle) CK(cudaMemcpyAsync(t.prevPair, t.pair, nn * t.C * (t.p16 ? 2 : 4), cudaMemcpyDeviceToDevice, STREAM));
      CK(cudaMemcpyAsync(t.prevSingle, t.single, (size_t)t.n * t.Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
      runTrunk<float>(t, [](const char*, const float*, size_t) {});
    }
    cycles(d, a, 3, [] {});
    CK(cudaStreamSynchronize(STREAM));
    cmp("pair (three passes)", a.pairs[nMsa + nPf], t.pair, nn * Cz); cmp("single (three passes)", a.singles[nPf], t.single, (size_t)n * Cs);
    if (!ok) { printf("FAIL: the composed trunk is not the port's\n"); return 1; }
    a.release(); d.release();
    bf16Trunk = bfWas;
  }

  // ---- the sampler (the mini-rollout) and the confidence and diffusion steps
  // (AF3's, as the bundle has it: its N + 1 levels - or the recipe's: N levels then a 0 (tail), the noisy copy
  // rigid-aligned onto each answer before the step (realign), a step scale drawn a rollout)
  Sampler af3S;
  {
    const std::string S = "trunk.dialect.sampler.";
    if (M.has(S + "gamma0")) {
      af3S.gamma0 = M.meta(S + "gamma0"); af3S.gammaMin = M.meta(S + "gammaMin"); af3S.noiseScale = M.meta(S + "noiseScale");
      af3S.stepScale = M.meta(S + "stepScale"); af3S.rho = M.meta(S + "rho"); af3S.sMin = M.meta(S + "sigmaMin"); af3S.sMax = M.meta(S + "sigmaMax");
    }
  }
  Sampler valS = af3S, trainS = af3S;
  if (!rec.samplers(trainS, valS)) return 1;
  auto rotation = [](std::normal_distribution<double>& nd, std::mt19937_64& gen, double R[3][3]) {
    double q[4], qn = 0; for (double& v : q) { v = nd(gen); qn += v * v; } qn = sqrt(qn); for (double& v : q) v /= qn;
    const double Rm[3][3] = {{1 - 2 * (q[2] * q[2] + q[3] * q[3]), 2 * (q[1] * q[2] - q[0] * q[3]), 2 * (q[1] * q[3] + q[0] * q[2])},
                             {2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[1] * q[1] + q[3] * q[3]), 2 * (q[2] * q[3] - q[0] * q[1])},
                             {2 * (q[1] * q[3] - q[0] * q[2]), 2 * (q[2] * q[3] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])}};
    for (int p = 0; p < 3; ++p) for (int c = 0; c < 3; ++c) R[p][c] = Rm[p][c];
  };
  // AF3's Algorithm 18 (OpenFold3's sample_diffusion), one sample, no gradient: the rolled-out positions
  // (every draw made first, in the order the steps made them - only the centring reads the positions - and the steps
  // on the device: each step's positions to the host and back stalled the device on the host 20 times a rollout; the
  // steps after the first two one CUDA graph, captured once and replayed: a step is ~1000 small kernels, and their
  // launches left the device idle ~a quarter of the rollout - 37 of 154 ms on the GH200 at 512 tokens)
  auto rollout = [&](Dev& d, Acts& a, const Example& e, std::mt19937_64& gen, int nsteps, const Sampler& sp) {
    std::normal_distribution<double> nd(0, 1);
    const size_t A = e.atoms();
    std::vector<double> levels(nsteps + 1, 0.0);
    for (int k = 0; k <= nsteps; ++k)
      if (!sp.tail) levels[k] = noiseSchedule((double)k / nsteps, 16, sp.sMin, sp.sMax, sp.rho);
      else if (k < nsteps) levels[k] = noiseSchedule(nsteps == 1 ? 0.0 : (double)k / (nsteps - 1), 16, sp.sMin, sp.sMax, sp.rho);
    auto level = [&](int k) { return levels[k]; };
    const double stepScale = sp.stepScale > 0 ? sp.stepScale : sp.drawScales[gen() % sp.nDraw];
    std::vector<double> xs(A * 3, 0);
    for (size_t i = 0; i < A; ++i) if (e.predMask[i] > 0) for (int p = 0; p < 3; ++p) xs[i * 3 + p] = level(0) * nd(gen);
    std::vector<RolloutStep> steps(nsteps);
    std::vector<double> noise((size_t)nsteps * A * 3, 0);
    for (int k = 1; k <= nsteps; ++k) {
      RolloutStep& st = steps[k - 1];
      const double prev = level(k - 1), lv = level(k);
      st.tHat = prev * (1 + (lv > sp.gammaMin ? sp.gamma0 : 0));
      double R[3][3]; rotation(nd, gen, R);
      for (int p = 0; p < 3; ++p) for (int c = 0; c < 3; ++c) st.R[p * 3 + c] = R[p][c];
      for (int p = 0; p < 3; ++p) st.tr[p] = nd(gen);
      st.inj = sp.noiseScale * sqrt(std::max(0.0, st.tHat * st.tHat - prev * prev));
      st.coef = stepScale * (lv - st.tHat) / st.tHat;
      double* nz = noise.data() + (size_t)(k - 1) * A * 3;
      for (size_t i = 0; i < A; ++i) if (e.predMask[i] > 0) for (int p = 0; p < 3; ++p) nz[i * 3 + p] = nd(gen);
    }
    g::Scratch sc_;
    double* xsD = reinterpret_cast<double*>(g::ARENA.get(A * 3 * 2));
    double* noisyD = reinterpret_cast<double*>(g::ARENA.get(A * 3 * 2));
    double* noiseD = reinterpret_cast<double*>(g::ARENA.get(noise.size() * 2));
    double* cenD = reinterpret_cast<double*>(g::ARENA.get(8));
    float* maskD = reinterpret_cast<float*>(g::ARENA.get(A * sizeof(float) / sizeof(g::real) + 1));
    GK(cudaMemcpy(xsD, xs.data(), xs.size() * sizeof(double), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(noiseD, noise.data(), noise.size() * sizeof(double), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(maskD, e.predMask.data(), A * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<g::real> scals((size_t)nsteps * 4);
    for (int k = 0; k < nsteps; ++k) g::af3::denoiseScalars((g::real)steps[k].tHat, scals.data() + (size_t)k * 4);
    auto* stepsD = reinterpret_cast<RolloutStep*>(g::ARENA.get(nsteps * sizeof(RolloutStep) / sizeof(g::real) + 1));
    auto* stD = reinterpret_cast<RolloutStep*>(g::ARENA.get(sizeof(RolloutStep) / sizeof(g::real) + 1));
    g::real *scalsD = g::ARENA.get(scals.size()), *scalD = g::ARENA.get(4);
    int* kD = reinterpret_cast<int*>(g::ARENA.get(1));
    GK(cudaMemcpy(stepsD, steps.data(), nsteps * sizeof(RolloutStep), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(scalsD, scals.data(), scals.size() * sizeof(g::real), cudaMemcpyHostToDevice));
    GK(cudaMemset(kD, 0, sizeof(int)));
    g::real *xd = g::ARENA.get(A * 3), *od = g::ARENA.get(A * 3);
    // (the conditioning's pair half and the encoder's shared part once for the 20 steps: only the noise level changes)
    const g::af3::CondSave pairC = g::af3::condForward(dn.cond, a.singles[nPf], a.pairs[nMsa + nPf], a.tf, d.ri, d.ti, d.asym, d.ent, d.sym, (g::real)level(0), d.n);
    const g::af3::EncSave encC = g::af3::encShared(dn.enc, d.b, a.singles[nPf], pairC.pairOut);
    const g::af3::DecPre decC = g::af3::decShared(dn, d.b, encC);
    size_t live = 0; for (size_t i = 0; i < A; ++i) live += e.predMask[i] > 0;
    auto step = [&](int k) {
      rolloutPickK<<<1, 32, 0, g::STREAM>>>(stepsD, scalsD, kD, stD, scalD);
      rolloutCentreK<<<1, 256, 0, g::STREAM>>>(xsD, maskD, (int)A, 1.0 / std::max<size_t>(live, 1), cenD);
      rolloutNoiseK<<<g::blocks(A), 256, 0, g::STREAM>>>(xsD, maskD, noiseD, cenD, stD, kD, (int)A, noisyD, xd);
      g::af3::denoiseStepForward(dn, d.b, pairC, encC, decC, a.singles[nPf], d.seqMask, xd, (g::real)steps[k - 1].tHat, od, k == 1, scalD);
      if (sp.realign) rigidAlignK<<<1, 256, 0, g::STREAM>>>(noisyD, od, maskD, (int)A);
      rolloutUpdateK<<<g::blocks(A * 3), 256, 0, g::STREAM>>>(noisyD, od, stD, A * 3, xsD);
    };
    // (the first step makes the transformer's pair logits, and the second - the one the graph captures - runs eagerly
    // first: whatever a step sets up once - cuBLASLt's timed plans, the transformer's buffers, the arena's mapping -
    // done outside the capture)
    const int eager = std::min(nsteps, 2);
    for (int k = 1; k <= eager; ++k) step(k);
    if (nsteps > eager) {
      cudaGraph_t gr; cudaGraphExec_t ge;
      GK(cudaStreamBeginCapture(g::STREAM, cudaStreamCaptureModeThreadLocal));
      step(eager + 1);
      GK(cudaStreamEndCapture(g::STREAM, &gr));
      GK(cudaGraphInstantiate(&ge, gr, 0));
      for (int k = eager + 1; k <= nsteps; ++k) GK(cudaGraphLaunch(ge, g::STREAM));
      GK(cudaGraphExecDestroy(ge)); GK(cudaGraphDestroy(gr));
    }
    GK(cudaMemcpy(xs.data(), xsD, xs.size() * sizeof(double), cudaMemcpyDeviceToHost));
    return xs;
  };

  // --init=of3: OpenFold3's initialisation in place of the bundle's weights (linear_init_config.py and Linear's
  // schemes): default LeCun and relu He fan-in truncated normals, gating and final zeros (a gating bias 1, an
  // adaptive-zero gate's bias -2), LayerNorms 1 and 0, the Fourier embedding N(0, 1) and U(0, 1). Each weight's kind
  // from its name, as OpenFold3's config assigns it to the module it is.
  if (init == "of3") {
    std::mt19937_64 ig(seed * 7919 + 17);
    auto ends = [](const std::string& s, const std::string& t) { return s.size() >= t.size() && !s.compare(s.size() - t.size(), t.size(), t); };
    auto has = [](const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; };
    // the direct weights' input widths (registered without a Linear): what they embed
    auto directFanIn = [&](const std::string& nm, size_t n) -> int {
      for (auto& [suffix, in] : std::vector<std::pair<std::string, int>>{
             {".embedRefPos", 3}, {".embedRefMask", 1}, {".embedRefElement", 128}, {".embedRefCharge", 1}, {".embedRefAtomName", 256},
             {".embedPairOffsets", 3}, {".embedPairDistances", 1}, {".embedPairOffsetsValid", 1}, {"bondEmbedding", 1},
             {"templatePairEmbedding1", 1}, {"templatePairEmbedding4", 1}, {"templatePairEmbedding5", 1}, {"templatePairEmbedding6", 1},
             {"templatePairEmbedding7", 1}, {"msaActivations", te.msaWidth}}) if (ends(nm, suffix)) return in;
      if (ends(nm, "templatePairEmbedding0")) return (int)(n / M.meta("trunk.template.channels"));
      if (ends(nm, "distogramFeatProject")) return (int)(n / ch.C);
      return 0;
    };
    std::normal_distribution<double> tn(0, 1); std::uniform_real_distribution<double> uni(0, 1);
    std::map<std::string, int> kinds;
    for (size_t i = 0; i < ps.all.size(); ++i) {
      g::Param* p = ps.all[i];
      const std::string& nm = p->name;
      const std::string leaf = nm.substr(nm.rfind('.') + 1);
      std::string kind;
      if (has(nm, "fourierWeight")) kind = "fourier-normal";
      else if (has(nm, "fourierBias")) kind = "fourier-uniform";
      else if (ends(leaf, "Scale")) kind = "one";
      else if (ends(leaf, "Offset") || leaf == "qBias" || leaf == "outputB" || ends(leaf, "SingleCondScaleBias") || leaf == "SingleCondScaleBias") kind = "zero";
      else if (ends(leaf, "AdaptiveZeroCondBias")) kind = "minus-two";                      // gating_ada_zero's bias
      else if (ends(leaf, "AdaptiveZeroCondWeights")) kind = "zero";                        // ...its weights
      else if (ends(leaf, "SingleCondBias") || ends(leaf, "SingleCondScaleWeights")) kind = "zero";   // ada_ln: linear_s, linear_g final
      else if (leaf == "gatingQuery" || leaf == "gate" || leaf == "gatingLinear") kind = "zero";      // gating
      else if (leaf == "transition2" || leaf == "outputW" || leaf == "pairMlp3" || leaf == "atomFeaturesToPositionUpdate" ||
               leaf == "embedTrunkSingleCond" || leaf == "embedTrunkPairCond" || leaf == "singleCondEmbeddingProjection" ||
               leaf == "halfLogits" || leaf == "paeLogits" || leaf == "leftHalfDistanceLogits" || leaf == "plddtLogits" ||
               leaf == "experimentallyResolvedLogits" || leaf == "prevEmbedding" || leaf == "prevSingleEmbedding" ||
               (leaf == "outputProjection") || (leaf == "ffwTransition2" && has(nm, "diffusion.conditioning")))
        kind = "zero";                                                                         // final
      else if (leaf == "transition1" || leaf == "ffwTransition1" || leaf == "pairMlp1" || leaf == "pairMlp2" ||
               leaf == "templatePairEmbedding8")
        kind = "relu";
      else kind = "default";                                                                   // LeCun (Transition2 / ffwTransition2 of an ada block included)
      ++kinds[kind];
      std::vector<double> h(p->n);
      if (kind == "one") std::fill(h.begin(), h.end(), 1.0);
      else if (kind == "zero") std::fill(h.begin(), h.end(), 0.0);
      else if (kind == "minus-two") std::fill(h.begin(), h.end(), -2.0);
      else if (kind == "fourier-normal") for (double& v : h) v = tn(ig);
      else if (kind == "fourier-uniform") for (double& v : h) v = uni(ig);
      else {
        const int fan = p->fanIn > 0 ? p->fanIn : directFanIn(nm, p->n);
        if (fan <= 0) { fprintf(stderr, "--init=of3: no input width for %s\n", nm.c_str()); return 1; }
        // trunc_normal_init_: N(0, std) truncated to [-2, 2] standard deviations, std = sqrt(scale / fan) / 0.87962566
        const double sd = std::sqrt((kind == "relu" ? 2.0 : 1.0) / std::max(1, fan)) / 0.87962566103423978;
        for (double& v : h) { double z; do z = tn(ig); while (z < -2 || z > 2); v = z * sd; }
      }
      std::vector<g::real> r(h.begin(), h.end());
      GK(cudaMemcpy(p->w, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    printf("OpenFold3's initialisation:"); for (auto& [k, c] : kinds) printf(" %s %d", k.c_str(), c); printf("\n");
  }
  // --source: the optimiser steps the model's own parameters (boltz2source.cuh: Boltz-2's tensors, by their names),
  // the training graph's are rebuilt from them after every step and their gradients carried back
  g::Boltz2Source bm; const bool fromSource = !sourceDir.empty();
  if (fromSource) {
    if (init == "of3") { fprintf(stderr, "--init=of3 is OpenFold3's initialisation of the port's tensors, not of --source's\n"); return 1; }
    bm.init(ps, walkLines, sourceDir);
  }
  g::Params& optPs = fromSource ? bm.ps : ps;
  std::vector<char> confSource(optPs.all.size(), 0);
  for (size_t i = 0; i < optPs.all.size(); ++i) confSource[i] = !optPs.all[i]->name.compare(0, 18, "confidence_module.");
  g::Of3Optimizer opt; opt.maxLr = lrMax; opt.warmup = warmup; opt.init(optPs);
  opt.skipIdle = rec.skipIdle; opt.clipAfterMean = rec.clipAfterMean; opt.emaWarm = rec.emaWarm;
  memPhase("optimizer");
  // the Fourier noise embeddings are held, never trained (a buffer in OpenFold3; requires_grad off in Boltz-2)
  for (size_t i = 0; i < optPs.all.size(); ++i) if (optPs.all[i]->name.find("fourier") != std::string::npos) opt.frozen[i] = 1;
  // (the recipe's: its weight decay, its own heads, the parameters it holds)
  const OptimizerSetup optSetup{opt, optPs, bm, confSource, Cs, ch.hasResolved};
  if (!rec.optimizer(optSetup)) return 1;
  if (!resumePath.empty()) {
    opt.load(optPs, resumePath); if (fromSource) bm.gather();
    printf("resumed %s at step %ld\n", resumePath.c_str(), opt.step);
  }
  std::mt19937_64 rng(seed + 7919 * (uint64_t)opt.step + 104729ull * (sameDraws ? 0 : rank));   // (each rank its own examples and draws)
  std::normal_distribution<double> N01(0, 1);
  const double sd = 16;

  // one example through the whole network: its losses, and (train) its gradients in the parameters. `fixed` draws
  // everything from a seeded generator and the noise levels from a fixed ladder - a measurement, comparable run to run.
  // training's dropout (OpenFold3: pair 0.25 in every pairformer-style stack - trunk, MSA module, template, confidence -
  // MSA 0.15), fresh masks every recycle (seedCycle); off (eval) for a measurement and validation. The mask's shape is
  // the recipe's: OpenFold's rowwise masks (a draw per (j, channel), shared over i), or Boltz-2's (dropoutLines: a draw
  // a whole row i - or column j, or MSA row - every position and channel of it alike)
  auto setDropout = [&](bool on, uint64_t base) {
    const bool lines = rec.dropoutLines;
    // (the recipe's trunkEval: the trunk stacks in eval while the head trains - Protenix's train_confidence_only)
    const bool tOn = on && !rec.trunkEval;
    for (auto& b : pf) { b.dropRate = tOn ? 0.25f : 0; b.dropLines = lines; }
    for (auto& b : msaB) { b.dropRate = tOn ? 0.15f : 0; b.dropLines = lines; b.pairHalf.dropRate = tOn ? 0.25f : 0; b.pairHalf.dropLines = lines; }
    for (auto& b : tm.blocks) { b.dropRate = tOn ? 0.25f : 0; b.dropLines = lines; }
    for (size_t k = 0; k < ch.blocks.size(); ++k) {
      ch.blocks[k].dropRate = on ? (float)rec.confidenceDropout : 0; ch.blocks[k].dropLines = lines; ch.blocks[k].dropSeed = base * 1000 + 400 + k;
    }
    dropBase = base; seedCycle(0);
  };
  long stepIndex = 0;   // (an example's index in the run, all ranks alike: the synced recycle draw's key)
  // pinned host buffers that grow to the largest call's (the confidence logits and their gradients), and the event their
  // losses' thread waits on
  struct Pinned {
    g::real* p = nullptr; size_t cap = 0;
    g::real* get(size_t n) {
      if (n > cap) { if (p) GK(cudaFreeHost(p)); GK(cudaMallocHost(&p, n * sizeof(g::real))); cap = n; }
      return p;
    }
  };
  // (the confidence logits, their gradients; the distogram's logits, its gradient; a diffusion batch's noised inputs,
  // its predictions, their cotangents)
  std::vector<Pinned> pinned(13);
  cudaEvent_t confCopied; GK(cudaEventCreateWithFlags(&confCopied, cudaEventDisableTiming));
  cudaEvent_t distCopied; GK(cudaEventCreateWithFlags(&distCopied, cudaEventDisableTiming));
  // (--check-step's: one cycle; the recipe's own draws on a fixed example too; the rollout's coordinates frozen - the
  // rollout still run, so every draw after it is the same - and the last one kept)
  int forceCycles = 0; bool checkDraws = false, hostLddt = false; const std::vector<double>* frozenRollout = nullptr; std::vector<double> lastRollout;
  // (--check-step's too: each sample's prediction and the truth it was scored against, for the corners below)
  struct Scored { std::vector<double> x, xt, gm; };
  std::vector<Scored> scored;
  auto runExample = [&](const Example& full, bool train, bool fixed, int nSamples, std::mt19937_64& gen) {
    Losses L;
    setDropout(train && (!fixed || dropInFixed) && dropout, gen());
    std::string strategy = "whole";
    auto now = [] { CK(cudaStreamSynchronize(STREAM)); return std::chrono::steady_clock::now(); };
    auto msOf = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    double tLoss = 0;
    const auto t0 = now();
    std::optional<g::Range> rPrep_; rPrep_.emplace("step.prep");
    std::optional<g::Range> rL_; rL_.emplace("prep.layoutFull");
    const of3::Layout Lfull = layoutOf(full, false);
    rL_.reset();
    // (the recipe's crop: whether a chain crop comes first, then its token crop)
    // the chain crop first (the truth becomes the chain-cropped entry, as there), then the token crop
    std::vector<int> keepC(full.n); for (int t = 0; t < full.n; ++t) keepC[t] = t;
    { g::Range r_("prep.chainCrop"); if (!fixed && rec.chainCrop(full)) keepC = chainCrop(full, Lfull, gen); }
    std::optional<g::Range> rS_; rS_.emplace("prep.subsetC");
    const Example base = keepC.size() == (size_t)full.n ? full : subset(full, keepC, false);
    rS_.reset();
    const of3::PermInput gtPerm = keepC.size() == (size_t)full.n ? full.perm : subsetPerm(full.perm, keepC);
    std::vector<int> keep(base.n); for (int t = 0; t < base.n; ++t) keep[t] = t;
    rS_.emplace("prep.cropTokens");
    if (!fixed) keep = rec.cropTokens(base, keepC.size() == (size_t)full.n ? Lfull : layoutOf(base, false), crop, gen, strategy);
    if (keepC.size() != (size_t)full.n) strategy = "chains " + std::to_string(base.n) + "/" + std::to_string(full.n) + ", " + strategy;
    // (the crop from the whole entry, its tokens mapped through the chain crop)
    std::vector<int> keepFull(keep.size()); for (size_t k = 0; k < keep.size(); ++k) keepFull[k] = keepC[keep[k]];
    rS_.reset(); rS_.emplace("prep.subset");
    Example e = subset(full, keepFull);
    rS_.reset(); rS_.emplace("prep.tmplConf");
    if (!fixed) { sampleTemplates(e, gen, [&](int l, int tok, std::mt19937_64& r) { return rec.templateDraw(l, tok, r); }); augmentConformers(e, gen, rec.conformerPool); rec.msaStep(e, gen); }
    else if (moreThanFourSlots(e)) sampleTemplates(e, gen, firstFour);   // (a measurement: inference's top four)
    rS_.reset();
    const of3::Layout Lay = layoutOf(e);
    typename Recipe::Ex ex = rec.begin(full, e, Lay, gen, train && (!fixed || checkDraws));   // (the recipe's view of the example: its layouts, its confidence truth)
    const int n = e.n; const size_t nn = (size_t)n * n, A = e.atoms();
    const int S = rec.msaRows(e);   // (the most rows a cycle draws: the buffers' size; d.S each cycle's)
    memPhase("step start");
    rPrep_.reset();
    Dev d; { g::Range r_("step.upload"); upload(d, e, padded, qblock, S); }
    d.flags.method = rec.methodId(full);   // (boltz2's method feature: the recipe's reading of the entry)
    rec.upload(ex, d);
    memPhase("example uploaded");
    Acts a = makeActs(n, S, offloadPairs);
    memPhase("activations");
    // (the recipe's: whether the confidence head trains on this example; whether there is a rollout; whether the
    // structure trains at all - diffusion samples, distogram, the trunk's backward)
    const bool confOn = ex.confOn;
    const bool rollOut = rec.rollOut(), structureLosses = rec.structureLosses(), trunkGrad = train && structureLosses;
    const int nAsked = nSamples;   // (a recipe's rollout samples - RF3's confidence stage rolls out its D)
    if (!structureLosses) nSamples = 0;
    // the trunk
    // (model.py: the recycle count from a generator every rank shares - the same number on every rank a step)
    // (keyed by the example, OpenFold3's - or, cyclesPerStep, by the optimiser step, one count for every example of it:
    // Boltz-2's RandomState(global_step), Protenix's RandomState(current_step))
    std::mt19937_64 synced(seed * 1000003ull + (uint64_t)(rec.cyclesPerStep ? opt.step : stepIndex));
    const int c = forceCycles ? forceCycles : fixed ? 4 : 1 + (int)(synced() % (uint64_t)(maxRecycles + 1));
    if (nn > pfSeen.nn) pfSeen.keep = 0;
    const int pfKeep = trunkGrad && !fixed && ckpt && !a.off ? std::min({pfSeen.keep, nPf, maxKept}) : 0;
    cycles(d, a, c, [&] { putMsa(d, e, rec.cycleRows(e, gen, S)); }, pfKeep);
    const auto t1 = now();
    // (a recipe's own head on the trunk's single - Boltz-2's B-factor: its loss, and the trunk's cotangent for the backward)
    g::real* bfDs = rec.trunkSingleHead(ex, e, d, a.singles[nPf], Cs, train, L);
    // the mini-rollout (the recipe's sampler and steps), and on it the confidence head's truth (the recipe's)
    std::vector<double> xp;
    const int R = rollOut ? rec.rolloutSamples(nAsked) : 0;
    if (rollOut && R == 1) {
      g::Scratch sc;
      g::Range r_("rollout");
      Sampler sp = trainS;
      const int nsteps = rec.rolloutSteps(fixed, gen, sp);
      xp = rollout(d, a, e, gen, nsteps, sp);
      if (frozenRollout) xp = *frozenRollout;
      lastRollout = xp;
      memPhase("rollout");
    }
    // the distogram: its loss on the host, its cotangent kept for the backward
    // (its loss and cotangent on a host thread, beside the confidence head and the diffusion samples on the device:
    // the backward is the first to read them. The logits out and the cotangent back through pinned memory: pageable,
    // the copy back was 35 ms the device waited out, behind a stream synchronisation)
    g::real* dLog = d.zeros(nn * dh.bins);
    g::real* hLog = pinned[8].get(nn * dh.bins);
    GK(cudaMemcpyAsync(hLog, a.logits, nn * dh.bins * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
    GK(cudaEventRecord(distCopied, STREAM));
    std::future<void> distFuture;
    auto distogramLaunch = [&] {
      if (!structureLosses) return;
      distFuture = std::async(std::launch::async, [&, hLog, bins = dh.bins] {
        GK(cudaEventSynchronize(distCopied));
        std::vector<double> gd(nn * bins, 0);
        L.distogram = rec.distogramLoss(ex, e, Lay, hLog, bins, gd.data());
        g::real* dst = pinned[9].get(gd.size());
        of3::rowsInParallel(gd.size(), [&](size_t i0, size_t i1) { for (size_t j = i0; j < i1; ++j) dst[j] = (g::real)gd[j]; return 0.0; });
      });
    };
    auto distogramReady = [&] {
      if (!distFuture.valid()) return;
      distFuture.get();
      GK(cudaMemcpyAsync(dLog, pinned[9].p, nn * dh.bins * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
    };
    // the confidence head on the rollout, its inputs detached (no gradient into the trunk: its backward can wait): its
    // logits to the host and their losses on a host thread while the device runs the diffusion samples, then after
    // them the head again, with its saves, and its backward (confidenceStep) - its forward is ~50 ms of the device at
    // 512 tokens, the losses ~430 ms of the host the device used to wait out
    std::vector<g::real> betaH(n * 3, 0);
    if (rollOut && R == 1) for (int t = 0; t < n; ++t) if (e.pbSlot[t] >= 0) for (int p = 0; p < 3; ++p) betaH[t * 3 + p] = xp[((size_t)t * e.dense + e.pbSlot[t]) * 3 + p];
    g::af3::ConfidenceBatch cb{d.ri, d.ti, d.asym, d.ent, d.sym, d.bonds, d.orders};
    // (a recipe's own term on the head's re-embedded pair: Boltz-2's contact conditioning, confidence_module's)
    cb.pairTerm = [&](g::real* z) { rec.confPairInit(d, z, n); };
    cb.pairTermBackward = [&](const g::real* dz) { rec.confPairInitBackward(d, dz); };
    // (the recipe's: in training, the trunk pair into the head kept with probability confidenceEmbProb, else zero -
    // OpenFold3's use_confidence_emb_prob 0.8, model.py / head_modules.py zij * 0; a draw a step)
    std::uniform_real_distribution<double> U01(0, 1);
    const bool confEmb = !train || U01(gen) < rec.confidenceEmbProb;
    const g::real* confPair = confEmb ? a.pairs[nMsa + nPf] : d.zeros(nn * Cz);
    // the head's forward (saves kept in the caller's scratch); its logits into o
    auto confidenceRun = [&](g::af3::ConfidenceLogits& o) {
      g::real* betaD = g::ARENA.get(n * 3);
      GK(cudaMemcpyAsync(betaD, betaH.data(), betaH.size() * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
      // (--bf16-confidence: the head's blocks on their bf16 kernels too - OpenFold3 runs the head in float32 in
      // training, autocast off around it)
      const bool prevBf = g::BF16; g::BF16 = bf16Confidence;
      auto cs = g::af3::confidenceForward(ch, confPair, a.singles[nPf], a.tf, betaD, d.seqMask, d.pairMask, d.pairMaskT, n, o, cb);
      g::BF16 = prevBf;
      return cs;
    };
    std::future<void> confFuture;
    if (!rollOut) distogramLaunch();
    else if (R > 1) {
      // several rollout samples (RF3's confidence stage: the head on each of its D, the losses pooled): one at a time,
      // each its own rollout and draws, the truth reset and resolved on it, the head's forward, the losses on the host
      // at 1 / R of the weight, and its backward - no diffusion samples to overlap with (no structure losses)
      g::Range r_("conf.samples");
      const std::vector<double> xt0 = e.xt, gm0 = e.gm;
      const double w = confOn ? rec.confWeight / R : 0;
      const bool frozen = frozenRollout && frozenRollout->size() == (size_t)R * A * 3;
      std::vector<double> all;
      Losses acc;
      for (int rr = 0; rr < R; ++rr) {
        g::Scratch sc;
        e.xt = xt0; e.gm = gm0;
        Sampler sp = trainS;
        const int nsteps = rec.rolloutSteps(fixed, gen, sp);
        xp = rollout(d, a, e, gen, nsteps, sp);
        if (frozen) xp.assign(frozenRollout->begin() + (size_t)rr * A * 3, frozenRollout->begin() + (size_t)(rr + 1) * A * 3);
        all.insert(all.end(), xp.begin(), xp.end());
        for (int t = 0; t < n; ++t) if (e.pbSlot[t] >= 0) for (int p = 0; p < 3; ++p) betaH[t * 3 + p] = xp[((size_t)t * e.dense + e.pbSlot[t]) * 3 + p];
        g::af3::ConfidenceLogits o{};
        auto cs = confidenceRun(o);
        const size_t nPl = A * ch.PB, nPd = nn * ch.NB, nRs = ch.hasResolved ? A * 2 : 0;
        const auto hPl = g::host(o.plddt, nPl), hPde = g::host(o.pde, nPd), hPae = g::host(o.pae, nPd);
        const auto hRs = nRs ? g::host(o.resolved, nRs) : std::vector<g::real>();
        rec.confidenceTruth(ex, gtPerm, keep, xp, e, gen);
        std::vector<double> gPl(nPl, 0), gPde(nPd, 0), gPae(nPd, 0), gRs(nRs, 0);
        const g::real* const lg[4] = {hPl.data(), hPde.data(), hPae.data(), nRs ? hRs.data() : nullptr};
        std::vector<double>* const gr[4] = {&gPl, &gPde, &gPae, &gRs};
        Losses Lr;
        rec.confidenceLosses(ex, e, Lay, ch, xp, lg, w, gr, Lr);
        acc.plddt += Lr.plddt / R; acc.pde += Lr.pde / R; acc.pae += Lr.pae / R; acc.resolved += Lr.resolved / R;
        if (train && confOn) {
          auto up = [&](const std::vector<double>& v) -> g::real* {
            if (v.empty()) return nullptr;
            std::vector<g::real> h(v.begin(), v.end());
            g::real* p = g::ARENA.get(h.size());
            GK(cudaMemcpyAsync(p, h.data(), h.size() * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
            GK(cudaStreamSynchronize(STREAM));
            return p;
          };
          const bool prevBf = g::BF16; g::BF16 = bf16Confidence;
          g::af3::confidenceBackward(ch, cs, confPair, a.singles[nPf], a.tf, d.seqMask, d.pairMask, d.pairMaskT,
                                     g::af3::ConfidenceLogits{up(gPde), up(gPae), up(gPl), up(gRs)}, nullptr, nullptr, nullptr, cb);
          g::BF16 = prevBf;
        }
      }
      L.plddt = acc.plddt; L.pde = acc.pde; L.pae = acc.pae; L.resolved = acc.resolved;
      lastRollout = all;
      e.xt = xt0; e.gm = gm0;
      memPhase("confidence");
    } else {
      // the logits to pinned host memory by the stream (in order before anything after them reuses their arena), the
      // losses' thread waiting on that copy's event, its gradients narrowed into pinned memory beside it - the device
      // waited ~100 ms on the pageable copies and ~70 on the conversions
      g::Scratch sc;
      g::af3::ConfidenceLogits o{};
      { g::Range r_("conf.fwd"); confidenceRun(o); }
      g::Range r_("conf.loss");
      const size_t nPl = A * ch.PB, nPd = nn * ch.NB, nRs = ch.hasResolved ? A * 2 : 0;
      g::real *hPl = pinned[0].get(nPl), *hPde = pinned[1].get(nPd), *hPae = pinned[2].get(nPd), *hRs = pinned[3].get(nRs);
      GK(cudaMemcpyAsync(hPl, o.plddt, nPl * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
      GK(cudaMemcpyAsync(hPde, o.pde, nPd * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
      GK(cudaMemcpyAsync(hPae, o.pae, nPd * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
      if (nRs) GK(cudaMemcpyAsync(hRs, o.resolved, nRs * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
      GK(cudaEventRecord(confCopied, STREAM));
      // the truth's permutation on the rollout (model.py: before every loss of the step) - on the host while the
      // device runs the head's forward, which reads the rollout and not the truth; then the losses that read both
      { g::Range rp_("permute"); rec.confidenceTruth(ex, gtPerm, keep, xp, e, gen); }
      distogramLaunch();
      const double w = confOn ? rec.confWeight : 0;
      confFuture = std::async(std::launch::async, [&, hPl, hPde, hPae, hRs, nPl, nPd, nRs, w] {
        GK(cudaEventSynchronize(confCopied));
        std::vector<double> gPl(nPl, 0), gPde(nPd, 0), gPae(nPd, 0), gRs(nRs, 0);
        const g::real* const lg[4] = {hPl, hPde, hPae, nRs ? hRs : nullptr};
        std::vector<double>* const gr[4] = {&gPl, &gPde, &gPae, &gRs};
        rec.confidenceLosses(ex, e, Lay, ch, xp, lg, w, gr, L);
        const std::vector<double>* src[4] = {&gPl, &gPde, &gPae, &gRs};
        for (int i = 0; i < 4; ++i) {
          g::real* dst = pinned[4 + i].get(src[i]->size());
          const double* sp = src[i]->data();
          of3::rowsInParallel(src[i]->size(), [&](size_t i0, size_t i1) { for (size_t j = i0; j < i1; ++j) dst[j] = (g::real)sp[j]; return 0.0; });
        }
      });
    }
    auto confidenceStep = [&] {
      if (!confFuture.valid()) return;
      confFuture.get();
      if (!(train && confOn)) return;
      g::Scratch sc;
      g::af3::ConfidenceLogits o{};
      std::optional<g::Range> r_; r_.emplace("conf.fwd");
      auto cs = confidenceRun(o);
      r_.reset(); r_.emplace("conf.bwd");
      auto put = [&](int i, size_t len) -> g::real* {
        if (!len) return nullptr;
        g::real* p = g::ARENA.get(len);
        GK(cudaMemcpyAsync(p, pinned[4 + i].p, len * sizeof(g::real), cudaMemcpyHostToDevice, STREAM)); return p;
      };
      const size_t nPd = nn * ch.NB;
      const bool prevBf = g::BF16; g::BF16 = bf16Confidence;
      g::af3::confidenceBackward(ch, cs, confPair, a.singles[nPf], a.tf, d.seqMask, d.pairMask, d.pairMaskT,
                                 g::af3::ConfidenceLogits{put(1, nPd), put(2, nPd), put(0, A * ch.PB), put(3, ch.hasResolved ? A * 2 : 0)},
                                 nullptr, nullptr, nullptr, cb);
      g::BF16 = prevBf;
      memPhase("confidence");
    };
    const auto t2 = now();
    // the diffusion samples (model.py _train_diffusion), each its own denoiser pass
    g::real *dTs = d.zeros((size_t)n * Cs), *dTp = d.zeros(nn * Cz), *dTf = d.zeros((size_t)n * te.F);
    // (the recipe's: in training, the diffusion conditioning on the trunk's single and pair with probability
    // conditioningProb, else on zeros - the atom encoder still reads the trunk single - and the trunk none of the
    // conditioning's cotangent: OpenFold3's use_conditioning_prob 0.8, model.py / diffusion_conditioning.py; a draw a step)
    const bool useCond = !train || U01(gen) < rec.conditioningProb;
    const g::real* condS = useCond ? nullptr : d.zeros((size_t)n * Cs);
    const g::real* condP = useCond ? nullptr : d.zeros(nn * Cz);
    g::real *xD = d.zeros(A * 3), *xo = d.zeros(A * 3), *dxo = d.zeros(A * 3);
    size_t nRes = 0; for (size_t i = 0; i < A; ++i) nRes += e.gm[i] > 0;
    // (the smooth LDDT's atoms: the recipe's - OpenFold3's disordered set, protein tokens alone)
    const std::vector<double> gmLoss = rec.lddtMask(ex, e);
    int widestBatch = 0; bool diffKept = false;
    of3dev::SmoothLddt sl; sl.init(Lay, e.xt, gmLoss, rec.rf3Lddt);   // (smooth LDDT, quadratic in atoms, on the device)
    memPhase("smooth LDDT set up");
    // the samples in chunks of --sample-batch: one batched denoiser pass a chunk (af3denoise.cuh's denoiseBatchForward:
    // one pair conditioning, the transformer over the chunk's samples at once), each sample's draws as they were
    // (auto: the first step's first chunk 4 samples, measured - its arena peak a sample, the shared part included, so
    // an over-estimate - and the chunks after as many as the device's free memory and the arena's mapped slack hold,
    // less a reserve, made even; the steps after planned whole from the last step's measurement)
    const bool autoSB = sampleBatch == 0;
    const int SB = autoSB ? 0 : std::max(1, sampleBatch);
    int nextS = autoSB ? 4 : SB, widest = 0;
    // the transformer's block saves kept from each batch's forward for its backward (no replay of the 24 blocks: ~200
    // ms of a 512-token step on the A100) where that costs few extra chunks (keepWins): --sample-batch=auto measures
    // its first chunk with them kept and decides; keep forces them (a fixed --sample-batch replays unless told to keep)
    bool keepDiff = SB != 1 && (diffSaves == 1 || (diffSaves == 0 && autoSB));
    // the room a chunk has (the device's free memory and the arena's mapped slack, less a reserve), and the samples of
    // `per` bytes each it holds
    auto room = [&](size_t at0) {
      size_t freeB, total; GK(cudaMemGetInfo(&freeB, &total));
      const size_t slack = g::ARENA.mapped > at0 ? g::ARENA.mapped - at0 : 0, reserve = std::max<size_t>((size_t)1 << 30, total / 20);
      return freeB + slack > reserve ? freeB + slack - reserve : 0;
    };
    auto fitIn = [&](size_t rm, size_t per, int most) { return (int)std::max<size_t>(1, std::min<size_t>(rm / std::max<size_t>(per, 1), (size_t)most)); };
    // the chunks equal (as few as `fit` samples a chunk allows, then as even as they divide): a chunk's fixed cost and
    // its narrower GEMMs made a 4 + 44 split slower than 24 + 24 at 512 tokens on the GH200
    auto even = [](int rest, int fit) { const int c = (rest + fit - 1) / fit; return (rest + c - 1) / c; };
    // the saves kept where the chunks that costs are cheaper than the replay they spare - both measured on this
    // device (on the GH200 at 512 tokens a replay was ~88 ms of a step and a chunk ~25-30: 48 samples in 1 chunk
    // replayed took 757 ms, in 2 kept 698); before both are measured, kept only where that costs no extra chunk
    auto keepWins = [&](int rest, int nK, int nN) {
      if (!nK) return false;
      const int cK = (rest + nK - 1) / nK, cN = (rest + nN - 1) / nN;
      if (sbSeen.replayMs < 0 || sbSeen.chunkMs < 0) return cK <= cN;
      return (cK - cN) * sbSeen.chunkMs <= rest * sbSeen.replayMs;
    };
    // (auto: each chunk timed - events 2 + 2 i, 3 + 2 i - and the transformer's blocks in each forward, events 0, 1)
    struct Timed { int S; bool kept; double bytes; };   // (bytes: the chunk's arena peak less its kept saves, and the
                                                        // stream pool's - the transformer's buffers - at its peak)
    int dev0 = 0; GK(cudaGetDevice(&dev0));
    cudaMemPool_t pool0; GK(cudaDeviceGetDefaultMemPool(&pool0, dev0));
    std::vector<Timed> timed;
    if (autoSB && sbSeen.ev.size() < 2 + 2 * (size_t)nSamples)
      while (sbSeen.ev.size() < 2 + 2 * (size_t)nSamples) { cudaEvent_t e; GK(cudaEventCreate(&e)); sbSeen.ev.push_back(e); }
    // (auto, after a first step: no measuring chunk - the last step's bytes a sample, scaled to this one's atoms,
    // plan every chunk, and whether the saves are kept, before the first)
    bool planned = false;
    if (autoSB && sbSeen.atoms && nSamples) {
      const double sc = (double)A / sbSeen.atoms;
      const size_t rm = room(g::ARENA.at);
      const size_t free = rm > sbSeen.shared * sc ? rm - (size_t)(sbSeen.shared * sc) : 0;
      const int nN = fitIn(free, (size_t)(sbSeen.per * sc), nSamples);
      // (the saves kept only where a sample with them fits at all: fitIn's floor of 1 is a sample that must run)
      const size_t perK = (size_t)((sbSeen.per + sbSeen.keptPer) * sc);
      const int nK = sbSeen.keptPer > 0 && free >= perK ? fitIn(free, perK, nSamples) : 0;
      if (diffSaves == 0) keepDiff = keepWins(nSamples, nK, nN);
      nextS = even(nSamples, keepDiff && nK ? nK : nN);
      planned = true;
    }
    // (RF3's start for the noise, atomworks' featurize_unresolved_residues.py: an unresolved atom of a polymer token
    // placed on its token's representative atom - its centre atom (CA, C1') where that is unresolved too; then every
    // atom of a token with none resolved on the representative of its chain's nearest resolved token in sequence, a tie
    // to the left; a chain with none resolved at 0, as the NaN it had)
    const std::vector<double> rf3Start = rec.noisedUnresolved == 3 ? rf3::noiseStart(Lay, e.asym, e.xt, e.gm) : std::vector<double>();
    for (int s0 = 0, S = 0; s0 < nSamples; s0 += S) {
      g::Scratch sc;
      S = std::min(nextS, nSamples - s0); widest = std::max(widest, S);
      const size_t used0 = g::ARENA.used, high0 = g::ARENA.high, at0 = g::ARENA.at;
      if (autoSB) {
        GK(cudaEventRecord(sbSeen.ev[2 + 2 * timed.size()], STREAM)); dn.run.timed = sbSeen.ev.data();
        uint64_t z = 0; GK(cudaMemPoolSetAttribute(pool0, cudaMemPoolAttrReservedMemHigh, &z));   // (the chunk's own peak)
      }
      g::ARENA.high = used0;
      std::optional<g::Range> rD_; rD_.emplace("diff.noise");
      std::vector<double> sig(S);
      std::vector<g::real*> xin(S), xout(S), dxd(S);
      for (int k = 0; k < S; ++k) {
        const int smp = s0 + k;
        const double sigma = fixed ? sd * exp(-1.2 + 1.5 * (-1.0 + 2.0 * smp / std::max(1, nSamples - 1))) : sd * exp(-1.2 + 1.5 * N01(gen));
        sig[k] = sigma;
        // centre_random_augmentation, then the noise - an unresolved atom as the recipe has it (noisedUnresolved): 0,
        // OpenFold3's (the noisy input times the resolved mask, diffusion_module.py); 1, Protenix's (every atom moved
        // with the resolved ones' centre, its truth the parser's 0, and noised); 2, Boltz-2's (the truth centred on
        // the resolved atoms in the featuriser, then on every real atom by AtomDiffusion.forward, and noised); 3, RF3's
        // (rf3Start: placed on its token's representative atom, or its chain's nearest resolved token's - then
        // centred on the resolved atoms and noised, every atom)
        double R[3][3]; std::normal_distribution<double> nd(0, 1); rotation(nd, gen, R);
        double cen[3] = {0, 0, 0}; for (size_t i = 0; i < A; ++i) if (e.gm[i] > 0) for (int q = 0; q < 3; ++q) cen[q] += e.xt[i * 3 + q] / std::max<size_t>(nRes, 1);
        const int mode = rec.noisedUnresolved;
        auto truth = [&](size_t i, int q) { return mode == 3 ? rf3Start[i * 3 + q] : e.gm[i] > 0 ? e.xt[i * 3 + q] : 0.0; };
        if (mode == 2) {   // (then the mean of every real atom, the unresolved at minus the resolved centre)
          double c2[3] = {0, 0, 0}; size_t real = 0;
          for (size_t i = 0; i < A; ++i) if (e.predMask[i] > 0) { ++real; for (int q = 0; q < 3; ++q) c2[q] += truth(i, q) - cen[q]; }
          for (int q = 0; q < 3; ++q) cen[q] += c2[q] / std::max<size_t>(real, 1);
        }
        const double tr[3] = {nd(gen), nd(gen), nd(gen)};
        g::real* xn = pinned[10].get((size_t)S * A * 3) + (size_t)k * A * 3;   // (pinned: the copy is the stream's)
        std::fill(xn, xn + A * 3, (g::real)0);
        for (size_t i = 0; i < A; ++i) {
          if (!(e.predMask[i] > 0)) continue;
          const bool moved = e.gm[i] > 0 || mode != 0;
          for (int p = 0; p < 3; ++p) {
            double v = 0;
            if (moved) { v = tr[p]; for (int q = 0; q < 3; ++q) v += R[p][q] * (truth(i, q) - cen[q]); }
            const double eps = nd(gen);
            xn[i * 3 + p] = (g::real)(moved ? v + sigma * eps : 0.0);
          }
        }
        xin[k] = g::ARENA.get(A * 3); xout[k] = g::ARENA.get(A * 3); dxd[k] = g::ARENA.get(A * 3);
        GK(cudaMemcpyAsync(xin[k], xn, A * 3 * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
      }
      // (--sample-batch=1: the one-sample path, denoiseForward - the batched path's reference)
      rD_.reset(); rD_.emplace("diff.fwd");
      g::af3::DenoiseSave one{};
      g::af3::DenoiseBatch batch;
      if (SB == 1) one = g::af3::denoiseForward(dn, d.b, a.singles[nPf], a.pairs[nMsa + nPf], a.tf, d.seqMask, xin[0], (g::real)sig[0], d.ri, d.ti, d.asym, d.ent, d.sym, xout[0], condS, condP);
      else {
        std::vector<const g::real*> xs(xin.begin(), xin.end());
        std::vector<g::real> sg(sig.begin(), sig.end());
        dn.run.keep = keepDiff;
        batch = g::af3::denoiseBatchForward(dn, d.b, a.singles[nPf], a.pairs[nMsa + nPf], a.tf, d.seqMask, xs, sg, d.ri, d.ti, d.asym, d.ent, d.sym, xout, 0, condS, condP);
      }
      rD_.reset(); rD_.emplace("diff.loss");
      // (the batch's predictions out and its cotangents back through pinned memory, one synchronisation)
      g::real* hOut = pinned[11].get((size_t)S * A * 3);
      for (int k = 0; k < S; ++k) GK(cudaMemcpyAsync(hOut + (size_t)k * A * 3, xout[k], A * 3 * sizeof(g::real), cudaMemcpyDeviceToHost, STREAM));
      // (the chunk's smooth LDDT on the device at once, from the predictions where they are: its values and
      // gradients come back with them)
      sl.runBatch(std::vector<const g::real*>(xout.begin(), xout.end()), train, STREAM);
      GK(cudaStreamSynchronize(STREAM));
      if (autoSB && SB != 1) {   // (the blocks' time a sample: what the backward replays where the saves are not kept)
        float ms; GK(cudaEventElapsedTime(&ms, sbSeen.ev[0], sbSeen.ev[1]));
        sbSeen.replayMs = ms / S;
      }
      g::real* hDx = pinned[12].get((size_t)S * A * 3);
      for (int k = 0; k < S; ++k) {
        const g::real* xh = hOut + (size_t)k * A * 3;
        std::vector<double> xp(xh, xh + A * 3), dx(A * 3, 0);
        if (checkDraws) scored.push_back({xp, e.xt, e.gm});
        const auto tl = std::chrono::steady_clock::now();
        // (--check-step: the host's float64 smooth LDDT, where the device's pair terms are float32)
        std::function<double(double, std::vector<double>*)> smooth;
        if (!hostLddt) smooth = [&](double sc_, std::vector<double>* g) { if (train && g) sl.addGrad(k, sc_, *g); return sl.value(k); };
        rec.diffusionLoss(ex, e, Lay, xp, sig[k], dx, nSamples, smooth, L);
        tLoss += msOf(tl, std::chrono::steady_clock::now());
        g::real* r = hDx + (size_t)k * A * 3;
        for (size_t i = 0; i < A * 3; ++i) r[i] = (g::real)dx[i];
        GK(cudaMemcpyAsync(dxd[k], r, A * 3 * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
      }
      rD_.reset();
      if (train) {
        g::Range r_("diff.bwd");
        g::real *ts = g::ARENA.zeros((size_t)n * Cs), *tp = g::ARENA.zeros(nn * Cz), *tfd = g::ARENA.zeros((size_t)n * te.F);
        if (SB == 1) g::af3::denoiseBackward(dn, d.b, one, a.singles[nPf], d.seqMask, dxd[0], ts, tp, tfd, nullptr, useCond);
        else {
          std::vector<const g::real*> douts(dxd.begin(), dxd.end());
          g::af3::denoiseBatchBackward(dn, d.b, batch, a.singles[nPf], douts, ts, tp, tfd, {}, useCond);
        }
        dn.run.keep = false; dn.run.saves.clear();
        g::add(dTs, ts, (size_t)n * Cs); g::add(dTp, tp, nn * Cz); g::add(dTf, tfd, (size_t)n * te.F);
      }
      uint64_t pooled = 0;
      if (autoSB) {
        GK(cudaEventRecord(sbSeen.ev[3 + 2 * timed.size()], STREAM));
        GK(cudaMemPoolGetAttribute(pool0, cudaMemPoolAttrReservedMemHigh, &pooled));
        timed.push_back({S, keepDiff, (double)(g::ARENA.high - used0) - (keepDiff ? (double)dn.run.keptBytes : 0.0) + (double)pooled});
        if (keepDiff) sbSeen.keptPer = (double)dn.run.keptBytes / S;
      }
      if (autoSB) {
        const size_t perSample = (g::ARENA.high - used0 + pooled + S - 1) / S;
        const size_t perNo = keepDiff ? (perSample > dn.run.keptBytes / S ? perSample - dn.run.keptBytes / S : 1) : perSample;
        const int rest = nSamples - s0 - S;
        if (rest > 0 && !planned) {
          const size_t rm = room(at0);
          int nK = fitIn(rm, perSample, rest);
          if (s0 == 0 && keepDiff && diffSaves == 0) {   // (kept, measured: off where that costs too many chunks, or
            const int nN = fitIn(rm, perNo, rest);         // where a sample with them does not fit)
            if (rm < perSample || !keepWins(rest, nK, nN)) { keepDiff = false; nK = nN; }
          }
          nextS = even(rest, nK);
        }
      }
      if (s0 == 0) memPhase("diffusion chunk");   // (after the measurements above: it resets the arena's high-water mark)
      g::ARENA.high = std::max(high0, g::ARENA.high);
    }
    // a chunk's own cost and its shared bytes, from the narrowest and the widest chunks (their times less the replays
    // in them, their bytes less the kept saves) - where they differ; else the shared bytes as last measured
    if (autoSB && !timed.empty()) {
      GK(cudaStreamSynchronize(STREAM));
      dn.run.timed = nullptr;
      int lo = 0, hi = 0;
      for (int i = 0; i < (int)timed.size(); ++i) { if (timed[i].S < timed[lo].S) lo = i; if (timed[i].S > timed[hi].S) hi = i; }
      const double sc = sbSeen.atoms ? (double)A / sbSeen.atoms : 1.0;
      sbSeen.shared *= sc; sbSeen.atoms = A;   // (the last step's shared bytes, at this step's atoms)
      if (timed[hi].S > timed[lo].S) {
        const double per = (timed[hi].bytes - timed[lo].bytes) / (timed[hi].S - timed[lo].S), sh = timed[lo].bytes - timed[lo].S * per;
        if (per > 0 && sh >= 0) { sbSeen.per = per; sbSeen.shared = sh; }
        else { sbSeen.per = timed[hi].bytes / timed[hi].S; sbSeen.shared = 0; }
      } else {   // (chunks all one size: the largest of their peaks)
        double most = 0; for (const auto& tm : timed) most = std::max(most, tm.bytes);
        sbSeen.per = std::max(1.0, (most - sbSeen.shared) / timed[hi].S);
      }
      if (timed[hi].S > timed[lo].S && sbSeen.replayMs >= 0) {
        auto own = [&](int i) {
          float ms; GK(cudaEventElapsedTime(&ms, sbSeen.ev[2 + 2 * i], sbSeen.ev[3 + 2 * i]));
          return ms - (timed[i].kept ? 0.0 : timed[i].S * sbSeen.replayMs);
        };
        const double tl = own(lo), th = own(hi), per = (th - tl) / (timed[hi].S - timed[lo].S);
        sbSeen.chunkMs = std::max(0.0, tl - timed[lo].S * per);
      }
    }
    // (what the larger chunks mapped stays mapped - every later phase's arena draws on it first: given back and
    // mapped again the next step it was ~60 ms of a 512-token step on the GH200, the peak the same either way)
    g::af3::releaseRun(dn.run);   // (the transformer's buffers, its widest batch's: given back before the trunk's backward)
    widestBatch = widest; diffKept = keepDiff;
    // (the pairformer's kept blocks for the next step: the memory this one's peak left unused, where the chunk plan
    // was its widest; where it was not - the blocks kept took what the samples would have - half as many)
    if (trunkGrad && !fixed && ckpt && !a.off && pfSeen.perNN > 0) {
      if (autoSB && (widest < nSamples || (!keepDiff && diffSaves == 0))) pfSeen.keep /= 2;
      else {
        size_t freeB, total; GK(cudaMemGetInfo(&freeB, &total));
        uint64_t poolNow = 0, poolHigh = 0;
        GK(cudaMemPoolGetAttribute(pool0, cudaMemPoolAttrReservedMemCurrent, &poolNow));
        GK(cudaMemPoolGetAttribute(pool0, cudaMemPoolAttrReservedMemHigh, &poolHigh));
        const double reserve = std::max<double>((size_t)1 << 30, total / 20.0), block = pfSeen.perNN * nn;
        // (the arena holds its peak mapping, so what its peak left is the device's free memory, less what the stream
        // pool reached past where it is now)
        const double spare = (double)freeB - (double)(poolHigh - std::min(poolHigh, poolNow)) - reserve;
        if (spare > block) pfSeen.keep = std::min(nPf, pfSeen.keep + (int)(0.85 * spare / block));
      }
      pfSeen.nn = nn;
    }
    distogramReady();
    confidenceStep();
    L.total = rec.total(L, confOn);
    sl.release();
    const auto t3 = now();
    // the backward: the distogram's and the denoiser's gradients into the trunk, block by block
    if (trunkGrad) {
      auto eb = embedBatch(d);
      g::real *dp = g::ARENA.zeros(nn * Cz), *dsg = g::ARENA.zeros((size_t)n * Cs);
      g::af3::distogramBackward(dh, a.pairs[nMsa + nPf], n, dLog, dp);
      g::add(dp, dTp, nn * Cz); g::add(dsg, dTs, (size_t)n * Cs);
      if (bfDs) g::add(dsg, bfDs, (size_t)n * Cs);
      if (nMix) {   // (Mol-1: through trunkPairOut to the narrow pair)
        g::real* dn = g::ARENA.zeros(nn * Cn);
        mixOut.backward(a.narrowOut, dp, dn, nn);
        GK(cudaMemsetAsync(dp, 0, nn * Cz * sizeof(g::real), STREAM));
        GK(cudaMemcpyAsync(dp, dn, nn * Cn * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
      }
      pairIn(a, nMsa + nPf - 1);
      for (int k = nPf; k-- > 0;) {
        if (nMix && k + 1 == nMix) {   // (Mol-1: through trunkPairIn back to the PairMixer's output)
          g::Scratch sc;
          g::real* dw = g::ARENA.zeros(nn * Cz);
          mixIn.backward(a.mixOut, dp, dw, nn);
          GK(cudaMemcpyAsync(dp, dw, nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        }
        g::Scratch sc;
        pairReady(a, nMsa + k); pairIn(a, nMsa + k - 1);
        g::real *op = g::ARENA.get(nn * Cz), *os = g::ARENA.get((size_t)n * Cs);   // (the recomputed block's outputs)
        const bool prevBf = g::BF16; g::BF16 = bf16Trunk;
        std::optional<g::Range> rB_; rB_.emplace("bw.pf.recompute");
        auto save = ckpt && k < nPf - pfKeep ? g::af3::pairformerForward(pf[k], dl, a.pairs[nMsa + k], a.singles[k], d.pairMask, d.pairMaskT, d.seqMask, nullptr, op, os, n)
                                             : pfS[k];
        rB_.reset(); rB_.emplace("bw.pf.backward");
        g::real *dpi = g::ARENA.zeros(nn * Cz), *dsi = g::ARENA.zeros((size_t)n * Cs);
        g::af3::pairformerBackward(pf[k], dl, save, d.pairMask, d.pairMaskT, d.seqMask, dp, dsg, dpi, dsi, nullptr);
        g::BF16 = prevBf;
        GK(cudaMemcpyAsync(dp, dpi, nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        GK(cudaMemcpyAsync(dsg, dsi, (size_t)n * Cs * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        if (k == nPf - 1) memPhase("pairformer block, backward");
      }
      g::real* dzIn = doubleAdd ? g::cloneR(dp, nn * Cz) : nullptr;
      const int S = d.S;   // (the last cycle's rows: the one with the gradient)
      g::real* dm = g::ARENA.zeros((size_t)S * n * Cm);
      for (int k = nMsa; k-- > 0;) {
        g::Range r_("bw.msa");
        g::Scratch sc;
        pairReady(a, k); pairIn(a, k - 1);
        g::real *om = g::ARENA.get((size_t)S * n * Cm), *op = g::ARENA.get(nn * Cz);
        const bool prevBf = g::BF16; g::BF16 = bf16Trunk;
        auto save = ckpt ? g::af3::msaForward(msaB[k], dl, a.msas[k], a.pairs[k], d.msaMask, d.pairMask, d.pairMaskT, d.seqMask, om, op, S, n)
                         : msaS[k];
        g::real *dpi = g::ARENA.zeros(nn * Cz), *dmi = g::ARENA.zeros((size_t)S * n * Cm);
        g::af3::msaBackward(msaB[k], dl, save, d.msaMask, d.pairMask, d.pairMaskT, d.seqMask, dm, dp, dmi, dpi);
        g::BF16 = prevBf;
        GK(cudaMemcpyAsync(dp, dpi, nn * Cz * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        GK(cudaMemcpyAsync(dm, dmi, (size_t)S * n * Cm * sizeof(g::real), cudaMemcpyDeviceToDevice, STREAM));
        if (k == nMsa - 1) memPhase("MSA block, backward");
      }
      if (dzIn) g::add(dp, dzIn, nn * Cz);
      g::Range rT_("bw.tmpl.embed");
      g::real* dz = g::cloneR(dp, nn * Cz);
      g::af3::templateBackward(tm, d.slots, tmS, d.pairMask, dp, dz);
      g::real* dtf = g::ARENA.zeros((size_t)n * te.F);
      rec.pairInitBackward(d, dz);
      g::af3::trunkEmbedBackward(te, eb, emS, a.tf, dz, dsg, dm, dtf, g::ARENA.zeros(nn * Cz), g::ARENA.zeros((size_t)n * Cs));
      g::add(dtf, dTf, (size_t)n * te.F);
      g::af3::targetFeatBackward(tfm, d.b, tfS, dtf);
      memPhase("templates, embed backward");
    }
    const auto t4 = now();
    int withTemplates = 0; for (auto& sl : e.slots) if (sl.geo) withTemplates += (int)std::lround(sl.repeat);
    if (!fixed) printf("  %s: %d of %d tokens (%s), %d cycles, %d MSA rows, %d templates; ms: trunk %.0f, rollout+confidence %.0f, diffusion %.0f (host losses %.0f, %d samples a batch at most, transformer saves %s), trunk backward %.0f (%d of %d pairformer blocks' saves kept)\n",
                       full.input.c_str(), n, full.n, strategy.c_str(), c, d.S, withTemplates, msOf(t0, t1), msOf(t1, t2), msOf(t2, t3), tLoss, widestBatch, diffKept ? "kept" : "replayed", msOf(t3, t4), pfKeep, nPf);
    if (a.off) GK(cudaStreamSynchronize(offload.copy));
    a.release(); d.release();
    return std::make_pair(L, confOn);
  };

  // --check-step=k (a float64 build): example k's WHOLE training step held to finite differences - every path the
  // trainer composes (the recipe's conditioning drops, unresolved atoms, MSA rows, its own heads and z_init terms, the
  // sources' scatter) - entry by entry over tensors from every part of the network. As the references differentiate
  // it: one cycle (earlier ones carry no gradient), the rollout frozen (no gradient through it), the structure losses
  // against every tensor but the confidence head's and the confidence losses against the head's (its inputs detached)
  if (checkStep >= 0) {
#ifndef GRAD_F64
    fprintf(stderr, "--check-step is a float64 build's (-DGRAD_F64)\n"); return 1;
#else
    dropInFixed = true; forceCycles = 1; checkDraws = true; hostLddt = true; rec.checkWithoutMse();
    const Example& E = examples.at(checkStep);
    auto run = [&](double& structure, double& confidence) {
      ps.zeroGrad(); scored.clear();
      std::mt19937_64 gen(99);
      const auto r = runExample(E, true, true, 4, gen);
      Losses L = r.first;
      structure = rec.total(L, false); confidence = rec.total(L, r.second) - structure;
      if (fromSource) bm.scatter();
      rec.afterScatter();
      GK(cudaStreamSynchronize(STREAM));
    };
    double S0, C0, S1, C1;
    run(S0, C0);
    const std::vector<double> frozen = lastRollout; frozenRollout = &frozen;
    run(S1, C1); run(S0, C0);
    // (the loss's own run-to-run floor - the batched smooth LDDT's pair terms are float32 even here - which bounds what a
    // difference can resolve: noise / h)
    const double noiseS = std::fabs(S1 - S0), noiseC = std::fabs(C1 - C0);
    printf("  the loss twice: structure %.12f, %.12f; confidence %.12f, %.12f\n", S0, S1, C0, C1);
    std::vector<std::vector<double>> grad(optPs.all.size());
    for (size_t i = 0; i < optPs.all.size(); ++i) grad[i] = g::host(optPs.all[i]->g, optPs.all[i]->n);
    auto isConf = [&](size_t i) { const std::string& nm = optPs.all[i]->name; return !nm.compare(0, 11, "confidence.") || !nm.compare(0, 18, "confidence_module."); };
    // the tensors: the trainable ones a stride apart (a stage that freezes most of the network still checks ~24), and
    // every one of the recipe's own (B-factor, contact conditioning); in each its largest-gradient entry
    std::vector<size_t> pick, live;
    for (size_t i = 0; i < optPs.all.size(); ++i) if (!opt.frozen[i]) live.push_back(i);
    const size_t stride = std::max<size_t>(1, live.size() / 24);
    for (size_t j = 0; j < live.size(); ++j) {
      const size_t i = live[j]; const std::string& nm = optPs.all[i]->name;
      if (j % stride == 0 || nm.find("bfactor") != std::string::npos || nm.find("contact_conditioning") != std::string::npos) pick.push_back(i);
    }
    int checked = 0, bad = 0; double worst = 0, worstOff = 0;
    for (size_t i : pick) {
      const auto& gi = grad[i];
      size_t at = 0; for (size_t k = 1; k < gi.size(); ++k) if (std::fabs(gi[k]) > std::fabs(gi[at])) at = k;
      if (!(std::fabs(gi[at]) > 1e-9)) continue;   // (a tensor this example does not reach)
      g::real* w = optPs.all[i]->w + at;
      g::real w0; GK(cudaMemcpy(&w0, w, sizeof(g::real), cudaMemcpyDeviceToHost));
      // (h: 1e-3 of the weight's scale - the loss's floor sets the smallest step a difference resolves)
      const double h = 1e-3 * std::max(0.05, std::fabs((double)w0));
      double sp, cp, sm, cm;
      auto set = [&](g::real v) { GK(cudaMemcpy(w, &v, sizeof(g::real), cudaMemcpyHostToDevice)); if (fromSource) bm.gather(); };
      // (smooth LDDT scores a pair through |d - d_true|, a corner at d = d_true: a step whose two sides put any resolved
      // pair within 30 A on opposite sides of its corner differences across it, not along the slope - and with thousands
      // of pairs one sits that close often enough (Boltz-2's token transformer, layer 18: the difference creeping toward
      // a right gradient as h^0.5). So a step is halved until no pair changes side between its two runs)
      int corners = 0;
      auto central = [&](double step) {
        set(w0 + step); run(sp, cp); const auto plus = scored; set(w0 - step); run(sm, cm); set(w0);
        corners = 0;
        for (size_t k = 0; k < plus.size() && k < scored.size(); ++k) {
          const Scored &P = plus[k], &M = scored[k];
          const size_t A = P.gm.size();
          auto d = [](const std::vector<double>& x, size_t a, size_t b) {
            double v = 0; for (int q = 0; q < 3; ++q) { const double t = x[a * 3 + q] - x[b * 3 + q]; v += t * t; } return std::sqrt(v);
          };
          for (size_t a = 0; a < A; ++a) if (P.gm[a] > 0)
            for (size_t b = a + 1; b < A; ++b) if (P.gm[b] > 0) {
              const double t = d(P.xt, a, b);
              if (t < 30 && (d(P.x, a, b) > t) != (d(M.x, a, b) > t)) ++corners;
            }
        }
        return isConf(i) ? (cp - cm) / (2 * step) : (sp - sm) / (2 * step);
      };
      double hc = h, fd = central(hc);
      for (int halve = 0; corners && halve < 8; ++halve) fd = central(hc /= 2);
      const int cornersLeft = corners;
      double hUsed = hc;
      // (an entry agrees within 1e-3 relative, or within the floor's reach: 10 x noise / h)
      auto judge = [&](double f, double step, double& diff, double& e) {
        diff = std::fabs(f - gi[at]); e = diff / std::max(std::fabs(f), std::fabs(gi[at]));
        return e > 1e-3 && diff > 10 * (isConf(i) ? noiseC : noiseS) / step + 1e-12;
      };
      double diff, e;
      bool off = judge(fd, hc, diff, e);
      // (an entry off is retried with Richardson's extrapolation, (4 D(h/2) - D(h)) / 3, which cancels the difference's
      // h^2 term: a weight multiplying a large input - the B-factor head's, on Boltz-2's unnormalised trunk single -
      // curves enough at h for the plain difference to read 0.5% off a right gradient)
      if (off) { const double half = central(hc / 2); if (!corners) { fd = (4 * half - fd) / 3; hUsed = hc / 2; off = judge(fd, hUsed, diff, e); } }
      const double floor = 10 * (isConf(i) ? noiseC : noiseS) / hUsed + 1e-12;
      worst = std::max(worst, e); worstOff = std::max(worstOff, off ? e : 0.0); ++checked; bad += off;
      printf("  %-64s [%zu]  analytic % .6e  differences % .6e  rel %.1e (floor %.1e)%s%s%s\n", optPs.all[i]->name.c_str(), at, gi[at], fd, e, floor,
             hc != h ? ("  step /" + std::to_string((int)std::lround(h / hc)) + " (corners)").c_str() : "",
             hUsed != hc ? "  extrapolated" : "", cornersLeft ? "  corners left" : (off ? "  <-" : ""));
    }
    frozenRollout = nullptr; forceCycles = 0; checkDraws = false; hostLddt = false; dropInFixed = false;
    printf("the whole step: %d tensors' largest-gradient entries against central differences, %d off (worst rel %.2e; of those off %.2e)  %s\n",
           checked, bad, worst, worstOff, bad == 0 && checked > 0 ? "PASS" : "FAIL");
    if (bad || !checked) return 1;
#endif
  }
  // --check-ckpt=k: example k (whole, fixed draws) backward twice - recomputing each block's saves, and keeping them -
  // and every parameter's gradient compared: the recomputation must change nothing
  if (checkCkpt >= 0) {
    dropInFixed = true;     // (the recomputation must regenerate the dropout masks too)
    auto grads = [&](bool on) {
      ckpt = on; ps.zeroGrad();
      std::mt19937_64 gen(99);
      runExample(examples.at(checkCkpt), true, true, 2, gen);
      std::vector<double> all;
      for (auto* p : ps.all) { auto h = g::host(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
      return all;
    };
    // (the backward's atomics make two identical runs differ in the last places: the bar is that floor, measured)
    const auto a = grads(true), b = grads(false), c = grads(true);
    auto rel = [](const std::vector<double>& x, const std::vector<double>& y) {
      double num = 0, den = 0; for (size_t i = 0; i < x.size(); ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += y[i] * y[i]; }
      return std::sqrt(num / std::max(den, 1e-300));
    };
    const double e = rel(a, b), floor = rel(a, c);
    const bool ok = e < std::max(4 * floor, 1e-6);
    printf("activation checkpointing: every gradient recomputed against kept saves, relRMS %.3e (two identical runs: %.3e)  %s\n",
           e, floor, ok ? "PASS" : "FAIL");
    ckpt = true; dropInFixed = false;
    if (!ok) return 1;
  }
  // --check-bf16=k: example k (whole, fixed draws, dropout on) with the trunk's MSA blocks and pairformer in bf16 and in float32 -
  // every gradient compared: the bf16 kernels' error (bf16 keeps 8 bits), against the float runs' own floor, and held
  // to a control on the same example - the whole network's GEMMs in TF32 (10 bits) - since how far a rounding moves
  // these gradients is the example's as much as the precision's: TF32 itself reads a median 6.4e-3 per tensor on 6MRR
  // and 6.6e-2 on 1BRS. bf16 passes within 16x the control's median (8x for its three fewer bits, and 2x)
  if (checkBf16 >= 0) {
    dropInFixed = true;
    const bool tf32Was = g::TF32;   // (--tf32's, put back after the control)
    auto grads = [&](bool on, bool tf32 = false) {
      bf16Trunk = on; g::TF32 = tf32; ps.zeroGrad();   // (the baseline float32 whatever --tf32 says)
      std::mt19937_64 gen(99);
      const Losses L_ = runExample(examples.at(checkBf16), true, true, 2, gen).first;
      printf("  %s: loss %.9f (diffusion %.9f, distogram %.9f, pLDDT %.9f)\n", on ? "bf16   " : tf32 ? "TF32   " : "float32", L_.total, L_.diffusion, L_.distogram, L_.plddt);
      std::vector<double> all;
      for (auto* p : ps.all) { auto h = g::host(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
      return all;
    };
    // (the mini-rollout frozen at the first float run's: the truth's permutation against it is a discrete choice - each
    // symmetric side chain's labelling, the chains' - that 8-bit noise tips on a large entry, and a flipped choice is a
    // different target, not bf16's error; 1BRS read 0.2-0.8 run to run against float32, two bf16 runs 0.13 apart)
    const auto b = grads(false);
    const std::vector<double> frozen = lastRollout; frozenRollout = &frozen;
    const auto a = grads(true), c = grads(false), a2 = grads(true), t = grads(false, true);
    frozenRollout = nullptr; g::TF32 = tf32Was;
    auto rel = [](const std::vector<double>& x, const std::vector<double>& y) {
      double num = 0, den = 0; for (size_t i = 0; i < x.size(); ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += y[i] * y[i]; }
      return std::sqrt(num / std::max(den, 1e-300));
    };
    const double e = rel(a, b), floor = rel(c, b);
    // (where it is: each tensor's share of the squared difference, the largest eight, with the tensor's own relRMS -
    // bf16 against float32, then the two bf16 runs against each other)
    auto where = [&](const std::vector<double>& a, const std::vector<double>& b, const char* what) {
      printf("  %s:\n", what);
      const double e = rel(a, b);
      double den = 0; for (double v : b) den += v * v;
      std::vector<std::tuple<double, double, std::string>> by;
      size_t off = 0;
      for (auto* p : ps.all) {
        double num = 0, own = 0;
        for (size_t k = 0; k < p->n; ++k) { const double d_ = a[off + k] - b[off + k]; num += d_ * d_; own += b[off + k] * b[off + k]; }
        by.emplace_back(num, std::sqrt(num / std::max(own, 1e-300)), p->name); off += p->n;
      }
      std::sort(by.begin(), by.end(), [](const auto& x, const auto& y) { return std::get<0>(x) > std::get<0>(y); });
      for (size_t k = 0; k < std::min<size_t>(8, by.size()); ++k)
        printf("    %-64s %5.1f%% of the difference, its own relRMS %.2e\n", std::get<2>(by[k]).c_str(), 100 * std::get<0>(by[k]) / std::max(e * e * den, 1e-300), std::get<1>(by[k]));
    };
    // (per tensor, those with a gradient: the median relRMS, and how many are mostly error - Adam steps each parameter
    // by its own normalised gradient, so a tensor at 0.5 or more takes steps that are mostly noise. The relRMS over
    // every gradient is the largest gradients' number: OpenFold3's own autocast reads 0.31 on it, 99.8% its distogram head)
    // (only tensors with a gradient: two float runs within 5% of each other - a gradient exactly zero in exact
    // arithmetic, a LayerNorm offset reaching a softmax only as a per-row constant, holds rounding alone in any precision)
    auto perTensor = [&](const std::vector<double>& x, const std::vector<double>& y, int& bad, int& count) {
      std::vector<double> r; size_t off = 0;
      for (auto* p : ps.all) {
        double num = 0, own = 0, fl = 0;
        for (size_t k = 0; k < p->n; ++k) {
          const double d_ = x[off + k] - y[off + k], f_ = c[off + k] - y[off + k];
          num += d_ * d_; own += y[off + k] * y[off + k]; fl += f_ * f_;
        }
        if (own > 0 && std::sqrt(fl / own) < 0.05) r.push_back(std::sqrt(num / own));
        off += p->n;
      }
      std::sort(r.begin(), r.end());
      bad = (int)std::count_if(r.begin(), r.end(), [](double v) { return v > 0.5; }); count = (int)r.size();
      return r.empty() ? 0.0 : r[r.size() / 2];
    };
    where(a, b, "bf16 against float32");
    where(a2, a, "bf16 against bf16");
    int bad = 0, count = 0, badT = 0, countT = 0;
    const double med = perTensor(a, b, bad, count), medT = perTensor(t, b, badT, countT);
    const bool ok = count > 0 && med <= 16 * medT;
    printf("bf16 trunk: every gradient against float32's, relRMS %.3e (two float runs: %.3e; two bf16 runs: %.3e); per tensor (those with a gradient): median %.2e, %d of %d mostly error (relRMS > 0.5)\n",
           e, floor, rel(a2, a), med, bad, count);
    printf("  the control, every GEMM in TF32: median %.2e, %d mostly error; bf16 %.1fx its median (at most 16x)  %s\n",
           medT, badT, med / std::max(medT, 1e-300), ok ? "PASS" : "FAIL");
    bf16Trunk = false; dropInFixed = false;
    if (!ok) return 1;
  }
  // --check-tc-bwd=k: example k CROPPED (--crop; the same seeded draws each run - crop, recycles, dropout, noise) with the
  // grid attention's backward on tcgen05 (bwdTc) and on bwdBf - every gradient compared, against two bwdBf runs' floor
  // (the backward's atomics). Cropped, because bwdTc wants Q, K multiples of 128 and a whole entry is rarely one
  if (checkTcBwd >= 0) {
#ifdef GRAD_F64
    fprintf(stderr, "--check-tc-bwd compares two flash kernels: a float build's\n"); return 1;
#endif
    auto grads = [&](bool on) {
      setTcBwd(on); ps.zeroGrad();
      std::mt19937_64 gen(99);
      const auto r = runExample(examples.at(checkTcBwd), true, false, 4, gen);
      std::vector<double> all;
      for (auto* p : ps.all) { auto h = g::host(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
      printf("  (%s: loss %.6f)\n", on ? "bwdTc" : "bwdBf", r.first.total);
      return all;
    };
    const auto a = grads(true), b = grads(false), c = grads(false);
    // relRMS of x against y over the tensors whose names contain `only` ("": all of them)
    auto rel = [&](const std::vector<double>& x, const std::vector<double>& y, const char* only) {
      double num = 0, den = 0; size_t o = 0;
      for (auto* p : ps.all) {
        if (p->name.find(only) != std::string::npos)
          for (size_t i = o; i < o + p->n; ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += y[i] * y[i]; }
        o += p->n;
      }
      return std::sqrt(num / std::max(den, 1e-300));
    };
    // (all of them, and the grid attentions' own - pairAttention1 / 2, the first bwdTc's gradients reach: the whole
    // model's floor is large, float atomics' order through bf16 into near-cancelling sums)
    const double e = rel(a, b, ""), floor = rel(c, b, ""), ge = rel(a, b, "pairAttention"), gfl = rel(c, b, "pairAttention");
    const bool ok = std::isfinite(e) && e < std::max(4 * floor, 1e-5) && std::isfinite(ge) && ge < std::max(4 * gfl, 1e-5);
    printf("tcgen05 grid backward: every gradient against bwdBf's, relRMS %.3e (two bwdBf runs: %.3e); the grid attentions' "
           "%.3e (%.3e)  %s\n", e, floor, ge, gfl, ok ? "PASS" : "FAIL");
    setTcBwd(true);
    if (!ok) return 1;
  }
  // --check-chunk=k: example k (whole, fixed draws, dropout on) with the transitions in chunks of 1000 hidden elements
  // (a handful of rows each) and whole - every gradient compared: the same arithmetic, the weight gradients summed
  // over the chunks in another order
  if (checkChunk >= 0) {
    dropInFixed = true;
    auto grads = [&](double millions) {
      chunkTransitions(millions); ps.zeroGrad();
      std::mt19937_64 gen(99);
      runExample(examples.at(checkChunk), true, true, 2, gen);
      std::vector<double> all;
      for (auto* p : ps.all) { auto h = g::host(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
      return all;
    };
    const auto a = grads(0.001), b = grads(0), c = grads(0);
    auto rel = [](const std::vector<double>& x, const std::vector<double>& y) {
      double num = 0, den = 0; for (size_t i = 0; i < x.size(); ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += y[i] * y[i]; }
      return std::sqrt(num / std::max(den, 1e-300));
    };
    const double e = rel(a, b), floor = rel(c, b);
    const bool ok = e < std::max(1e-10, 100 * floor);
    printf("chunked transitions: every gradient against whole ones', relRMS %.3e (two whole runs: %.3e)  %s\n", e, floor, ok ? "PASS" : "FAIL");
    chunkTransitions(transitionChunkM); dropInFixed = false;
    if (!ok) return 1;
  }
  // --check-conformers=k: example k's conformers drawn from its pool - how many atoms the pool placed, and every pair
  // bonded in the featuriser's conformer (one reference space, under 1.75 A) measured again: a fresh conformer moves the
  // torsions, never the bonds
  if (checkConfs >= 0) {
    const Example& E = examples.at(checkConfs);
    if (!E.conformers) { fprintf(stderr, "--check-conformers: example %d has no conformers= pool\n", checkConfs); return 1; }
    Example x = E; std::mt19937_64 gen(3);
    augmentConformers(x, gen);
    size_t moved = 0, live = 0; double s2 = 0, worst = 0; size_t pairs = 0;
    for (size_t i = 0; i < E.atoms(); ++i) {
      if (!(E.predMask[i] > 0) || !(E.refMask[i] > 0)) continue;
      ++live;
      for (size_t j = i + 1; j < E.atoms() && j < i + 64; ++j) {
        if (!(E.predMask[j] > 0) || !(E.refMask[j] > 0) || E.uid[j] != E.uid[i]) continue;
        double d0 = 0, d1 = 0;
        for (int q = 0; q < 3; ++q) { double a = E.refPos[i * 3 + q] - E.refPos[j * 3 + q], b = x.refPos[i * 3 + q] - x.refPos[j * 3 + q]; d0 += a * a; d1 += b * b; }
        d0 = std::sqrt(d0); d1 = std::sqrt(d1);
        if (d0 >= 1.75) continue;
        s2 += (d1 - d0) * (d1 - d0); worst = std::max(worst, std::fabs(d1 - d0)); ++pairs;
      }
    }
    // (moved: an atom whose intra-space position changed beyond the rigid pose - its distance to the space's first atom)
    std::map<int, size_t> first;
    for (size_t i = 0; i < E.atoms(); ++i) if (E.predMask[i] > 0 && E.refMask[i] > 0 && !first.count(E.uid[i])) first[E.uid[i]] = i;
    for (size_t i = 0; i < E.atoms(); ++i) {
      if (!(E.predMask[i] > 0) || !(E.refMask[i] > 0)) continue;
      const size_t f0 = first[E.uid[i]];
      double d0 = 0, d1 = 0;
      for (int q = 0; q < 3; ++q) { double a = E.refPos[i * 3 + q] - E.refPos[f0 * 3 + q], b = x.refPos[i * 3 + q] - x.refPos[f0 * 3 + q]; d0 += a * a; d1 += b * b; }
      moved += std::fabs(std::sqrt(d1) - std::sqrt(d0)) > 0.05;
    }
    const double rms = std::sqrt(s2 / std::max<size_t>(1, pairs));
    const bool ok = pairs > 0 && rms < 0.05 && worst < 0.2 && moved > live / 10;
    printf("conformers: %zu of %zu atoms placed differently from the featuriser's conformer; %zu bonded pairs, rms %.4f A, worst %.3f A  %s\n",
           moved, live, pairs, rms, worst, ok ? "PASS" : "FAIL");
    if (!ok) return 1;
  }
  // --check-batch=k: example k (whole, fixed draws) with its diffusion samples one at a time and --sample-batch at once:
  // the loss and every gradient compared - the batched pass must be the same function
  if (checkBatch >= 0) {
    auto grads = [&](int sbv, double& loss) {
      const int keep = sampleBatch; sampleBatch = sbv; ps.zeroGrad();
      std::mt19937_64 gen(99);
      loss = runExample(examples.at(checkBatch), true, true, 8, gen).first.diffusion;
      sampleBatch = keep;
      std::vector<double> all;
      for (auto* p : ps.all) { auto h = g::host(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
      return all;
    };
    double l1, lb, l1b;
    const auto a1 = grads(1, l1), ab = grads(std::max(2, sampleBatch), lb), a1b = grads(1, l1b);
    auto rel = [](const std::vector<double>& x, const std::vector<double>& y) {
      double num = 0, den = 0; for (size_t i = 0; i < x.size(); ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += y[i] * y[i]; }
      return std::sqrt(num / std::max(den, 1e-300));
    };
    const double e = rel(ab, a1), floor = rel(a1b, a1);
    // (the same function: in float64 the two agree to 1.4e-14; in float32 the batched GEMMs and atomics sum in another
    // order, 2e-5 on 6MRR, so the bar there is a reordering's)
    const double bar = sizeof(g::real) == 8 ? std::max(4 * floor, 1e-12) : std::max(4 * floor, 1e-4);
    const bool ok = std::fabs(lb - l1) <= 1e-5 * std::fabs(l1) && e < bar;
    printf("batched diffusion samples (%d a pass): loss %.8f against one at a time %.8f; every gradient relRMS %.3e (two one-at-a-time runs: %.3e)  %s\n",
           std::max(2, sampleBatch), lb, l1, e, floor, ok ? "PASS" : "FAIL");
    if (!ok) return 1;
  }
  // --check-perm=k: example k whole, its truth disguised - each repeated molecule's copies relabelled cyclically, every
  // component with a symmetric naming given its first alternative, all rotated, moved and perturbed 0.1 A - must come
  // back: the permuted truth within the noise of the disguise, where the truth as labelled is far
  if (checkPerm >= 0) {
    const Example& E = examples.at(checkPerm);
    const of3::PermInput& P = E.perm;
    std::mt19937_64 gen(5); std::normal_distribution<double> nd(0, 1);
    const std::vector<int> ent = of3::swappableEntities(P);
    std::map<int, std::vector<int>> copies; for (int t = 0; t < P.n; ++t) copies[ent[t]].push_back(P.sym[t]);
    std::map<std::pair<int, int>, int> shift;   // (entity, sym) -> the sym whose coordinates it shows
    for (auto& [en, ss] : copies) {
      std::vector<int> u(ss); std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
      for (size_t q = 0; q < u.size(); ++q) shift[{en, u[q]}] = u[(q + 1) % u.size()];
    }
    std::map<std::tuple<int, int, int>, int> tokOf; for (int t = 0; t < P.n; ++t) tokOf[{ent[t], P.sym[t], P.molTok[t]}] = t;
    std::vector<double> xp(E.atoms() * 3, 0);
    double R[3][3]; rotation(nd, gen, R);
    int relabelled = 0, renamed = 0;
    for (int t = 0; t < P.n; ++t) {
      const int src = tokOf.at({ent[t], shift.at({ent[t], P.sym[t]}), P.molTok[t]});
      relabelled += src != t;
      auto pit = P.perms.find({P.asym[src], P.ri[src]});
      std::map<std::string, std::string> rename;
      if (pit != P.perms.end() && pit->second.size() > 1) for (size_t i = 0; i < pit->second[0].size(); ++i) rename[pit->second[0][i]] = pit->second[1][i];
      for (int s2 = 0; s2 < P.dense; ++s2) {
        const size_t i = (size_t)t * P.dense + s2;
        if (P.name[i].empty()) continue;
        std::string nm = rename.count(P.name[i]) ? rename[P.name[i]] : P.name[i];
        renamed += nm != P.name[i];
        int from = -1; for (int u = 0; u < P.dense; ++u) if (P.name[(size_t)src * P.dense + u] == nm) from = src * P.dense + u;
        if (from < 0) for (int u = 0; u < P.dense; ++u) if (P.name[(size_t)src * P.dense + u] == P.name[i]) from = src * P.dense + u;
        for (int c = 0; c < 3; ++c) {
          double v = 3.0 * (c + 1); for (int q = 0; q < 3; ++q) v += R[c][q] * P.xt[from * 3 + q];
          xp[i * 3 + c] = v + 0.1 * nd(gen);
        }
      }
    }
    std::vector<int> all(P.n); for (int t = 0; t < P.n; ++t) all[t] = t;
    std::vector<double> xo, go; std::string rep;
    of3::permuteTruth(P, all, xp, xo, go, &rep);
    auto rmsdTo = [&](const std::vector<double>& x, const std::vector<double>& m) {
      std::vector<double> w(m); double Rr[3][3], tr[3]; of3::weightedAlign(xp, x, w, Rr, tr);
      double s2 = 0, c = 0;
      for (size_t i = 0; i < m.size(); ++i) if (m[i] > 0) { for (int q = 0; q < 3; ++q) { double v = tr[q] - x[i * 3 + q]; for (int u = 0; u < 3; ++u) v += Rr[q][u] * xp[i * 3 + u]; s2 += v * v; } c += 1; }
      return std::sqrt(s2 / c);
    };
    const double asLabelled = rmsdTo(E.xt, E.gm), permuted = rmsdTo(xo, go);
    const bool ok = permuted < 0.25 && (relabelled + renamed == 0 || asLabelled > 2 * permuted);
    printf("truth permutation: %d tokens relabelled, %d atoms renamed; RMSD to the truth as labelled %.3f A, permuted %.3f A (matched:%s)  %s\n",
           relabelled, renamed, asLabelled, permuted, rep.empty() ? " identity" : rep.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) return 1;
  }
  // ---- validation (runner.py's validation_step): the EMA's weights, 1 + 3 cycles, a full rollout of --val-samples
  // (5) x --val-steps (200), each sample's truth permuted and scored by all-atom lDDT; the sample the confidence head
  // ranks first (its mean pLDDT) reported beside the mean and the best. An entry larger than --val-crop is cropped
  // spatially from a seeded draw.
  std::vector<Example> valExamples;
  if (!valPath.empty()) {
    std::ifstream f(valPath); std::string l;
    if (!f) { fprintf(stderr, "cannot read %s\n", valPath.c_str()); return 1; }
    while (std::getline(f, l)) if (!l.empty() && l[0] != '#') {
      Example v = loadExample(l, padded, qblock);
      if (rec.prepare(v)) valExamples.push_back(std::move(v));   // (the recipe's truth masks, as its training's)
    }
    loadExample(lines[0], padded, qblock);
  }
  auto validate = [&](long atStep) {
    opt.swapEma(optPs); if (fromSource) bm.gather();
    setDropout(false, 0);
    double sumMean = 0, sumTop = 0;
    for (const Example& full : valExamples) {
      std::mt19937_64 gen(777);
      std::string strategy = "whole";
      std::vector<int> keep(full.n); for (int t = 0; t < full.n; ++t) keep[t] = t;
      if (full.n > valCrop) keep = cropTokens(full, layoutOf(full, false), valCrop, CropWeights{0, 1, 0}, gen, strategy);
      Example e = subset(full, keep);
      if (moreThanFourSlots(e)) sampleTemplates(e, gen, firstFour);
      augmentConformers(e, gen, rec.conformerPool);
      const of3::Layout Lay = layoutOf(e);
      const int n = e.n; const size_t nn = (size_t)n * n, A = e.atoms();
      const int Sv = rec.msaRows(e);
      Dev d; upload(d, e, padded, qblock, Sv); d.flags.method = rec.methodId(full);
      Acts a = makeActs(n, d.S, offloadPairs);
      cycles(d, a, rec.valCycles, [&] { putMsa(d, e, rec.cycleRows(e, gen, Sv)); });
      std::vector<double> scores, plddts;
      for (int s = 0; s < valSamples; ++s) {
        g::Scratch sc;
        auto xp = rollout(d, a, e, gen, valSteps, valS);
        std::vector<double> xt, gm;
        of3::permuteTruth(full.perm, keep, xp, xt, gm, nullptr, !strategy.compare(0, 7, "spatial"));
        scores.push_back(of3::lddt(Lay, xp, xt, gm));
        // the head's mean pLDDT on this sample (its ranking)
        std::vector<double> beta(n * 3, 0);
        for (int t = 0; t < n; ++t) if (e.pbSlot[t] >= 0) for (int p = 0; p < 3; ++p) beta[t * 3 + p] = xp[((size_t)t * e.dense + e.pbSlot[t]) * 3 + p];
        g::real* betaD = g::ARENA.get(n * 3);
        { std::vector<g::real> rr(beta.begin(), beta.end()); GK(cudaMemcpy(betaD, rr.data(), rr.size() * sizeof(g::real), cudaMemcpyHostToDevice)); }
        g::af3::ConfidenceBatch cb{d.ri, d.ti, d.asym, d.ent, d.sym, d.bonds, d.orders};
        g::af3::ConfidenceLogits o{};
        g::af3::confidenceForward(ch, a.pairs[nMsa + nPf], a.singles[nPf], a.tf, betaD, d.seqMask, d.pairMask, d.pairMaskT, n, o, cb);
        auto lg = g::host(o.plddt, A * ch.PB);
        double pl = 0, cnt = 0;
        for (size_t i = 0; i < A; ++i) {
          if (!(e.predMask[i] > 0)) continue;
          const g::real* row = &lg[Lay.headRow(i) * ch.PB];
          double mx = -1e300; for (int k = 0; k < ch.PB; ++k) mx = std::max(mx, (double)row[k]);
          double z = 0, ex = 0; for (int k = 0; k < ch.PB; ++k) { const double p = exp(row[k] - mx); z += p; ex += p * (k + 0.5) / ch.PB; }
          pl += ex / z; cnt += 1;
        }
        plddts.push_back(100 * pl / std::max(1.0, cnt));
      }
      (void)nn;
      const size_t top = std::max_element(plddts.begin(), plddts.end()) - plddts.begin();
      double mean = 0; for (double v : scores) mean += v / scores.size();
      const double best = *std::max_element(scores.begin(), scores.end());
      printf("  val %s (%d tokens, %s): lDDT mean %.4f, best %.4f, top-ranked %.4f (pLDDT %.1f)\n", full.input.c_str(), n,
             strategy.c_str(), mean, best, scores[top], plddts[top]);
      sumMean += mean; sumTop += scores[top];
      if (a.off) GK(cudaStreamSynchronize(offload.copy));
      a.release(); d.release();
    }
    opt.swapEma(optPs); if (fromSource) bm.gather();
    printf("validation at step %ld (EMA weights): lDDT mean %.4f, top-ranked %.4f over %zu entries\n", atStep,
           sumMean / std::max<size_t>(1, valExamples.size()), sumTop / std::max<size_t>(1, valExamples.size()), valExamples.size());
  };

  // the smoke test's measurement: the first example whole, every draw seeded, the noise levels on a ladder
  const double lddtFloor = [] { double f = 0; for (double c : {0.5, 1.0, 2.0, 4.0}) f += (1 - 1 / (1 + exp(-c))) / 4; return f; }();
  auto measure = [&](const char* tag) {
    std::mt19937_64 fixedGen(12345);
    auto [L, confOn] = runExample(examples[0], false, true, 4, fixedGen);
    const double above = rec.smokeAbove(L, lddtFloor);
    printf("%s loss %.4f (diffusion %.4f: mse %.4f, smooth lddt %.4f, bond %.4f; distogram %.4f; pLDDT %.3f PDE %.3f PAE %.3f resolved %.3f; B-factor %.3f)\n",
           tag, L.total, L.diffusion, L.mse, L.lddt, L.bond, L.distogram, L.plddt, L.pde, L.pae, L.resolved, L.bfactor);
    return above;
  };
  const double before = smoke ? measure("before ") : 0;
  if (smoke) rec.smokeStart();
  // ---- training
  // (the bundle's device copy was read once, into the parameters, and by the composition check: given back, as is the
  // scratch af3's runTrunk drew from its pool)
  GK(cudaDeviceSynchronize());
  for (auto& sg : M.segs) if (sg.bundle && sg.device) { GK(cudaFree(sg.device)); sg.device = nullptr; }
  trimPool();
  memPhase("training starts");
  // the draw: a dataset by the recipe's mixture (setWeight: OpenFold3's weighted-pdb 0.5, monomer distillation 0.5,
  // disordered 0.02, RNA 0.05; the sets the examples hold, renormalised; a negative weight - Protenix's - no mixture,
  // every line by its own), then a line within it by the recipe's lineWeight
  std::map<std::string, std::vector<size_t>> bySet; std::map<std::string, std::vector<double>> cumOf;
  bool mixed = false;
  for (size_t i = 0; i < examples.size(); ++i) {
    const double w = rec.lineWeight(examples[i]);
    if (!(w > 0)) continue;
    const std::string s = rec.setWeight(examples[i].set) < 0 ? std::string("*") : examples[i].set;
    mixed = mixed || s != "*";
    bySet[s].push_back(i); cumOf[s].push_back((cumOf[s].empty() ? 0 : cumOf[s].back()) + w);
  }
  std::vector<std::string> sets; std::vector<double> setCum;
  for (auto& [s, idx] : bySet) {
    const double w = s == "*" ? 1.0 : rec.setWeight(s);
    if (w > 0) { sets.push_back(s); setCum.push_back((setCum.empty() ? 0 : setCum.back()) + w); }
  }
  if (sets.empty()) { fprintf(stderr, "%s: no example the recipe would draw (its set and line weights all zero)\n", PROG); return 1; }
  if (mixed) { printf("datasets:"); for (size_t k = 0; k < sets.size(); ++k) printf(" %s %.3f (%zu)", sets[k].c_str(), (setCum[k] - (k ? setCum[k - 1] : 0)) / setCum.back(), bySet[sets[k]].size()); printf("\n"); }
  // a set drawn IN ORDER (the recipe's inOrder - OpenFold3's sample_in_order, its protein monomer distillation: the
  // dataset still drawn by the mixture, its lines then taken in the file's order, wrapping, rank r the k-th draw's line
  // k * world + r), each rank's position kept beside the checkpoint (<save>.order.<rank>) - a resume that has a set
  // drawn in order and no position refuses, rather than starting the order over
  std::map<std::string, long> drawn;
  bool anyInOrder = false; for (auto& s : sets) anyInOrder = anyInOrder || rec.inOrder(s);
  auto orderPath = [&](const std::string& base) { return base + ".order." + std::to_string(rank); };
  if (anyInOrder && !resumePath.empty()) {
    std::ifstream f(orderPath(resumePath));
    if (!f) { fprintf(stderr, "%s: --resume=%s: no %s - the position of the sets drawn in order\n", PROG, resumePath.c_str(), orderPath(resumePath).c_str()); return 1; }
    std::string s; long k; while (f >> s >> k) drawn[s] = k;
  }
  auto saveOrder = [&](const std::string& base) {
    if (!anyInOrder) return;
    std::ofstream f(orderPath(base)); for (auto& [s, k] : drawn) f << s << " " << k << "\n";
  };
  int inBatch = 0;
  std::vector<double> stepTotals;   // (each step's training loss: a recipe's smoke may judge these - smokeOnTraining)
  if (profileStep) prof::init();
  steps *= batch;   // (--steps counts optimiser steps; the loop below, examples)
  for (int step = 0; step < steps; ++step) {
    if (profileStep && step == steps - 1) { CK(cudaDeviceSynchronize()); prof::start(); }
    stepIndex = opt.step * batch + inBatch;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0, STREAM);
    const double us = std::uniform_real_distribution<double>(0, setCum.back())(rng);
    const std::string& set = sets[std::min(sets.size() - 1, (size_t)(std::lower_bound(setCum.begin(), setCum.end(), us) - setCum.begin()))];
    const auto& cum = cumOf[set];
    const double u = std::uniform_real_distribution<double>(0, cum.back())(rng);
    const size_t pick = rec.inOrder(set) ? bySet[set][(size_t)((drawn[set]++ * world + rank) % (long)bySet[set].size())]
                                         : bySet[set][std::min(cum.size() - 1, (size_t)(std::lower_bound(cum.begin(), cum.end(), u) - cum.begin()))];
    ps.zeroGrad();
    // (the recipe's draw-time input: the entry's mirror image, then residues atomised - the entry re-featurised)
    // (each variant the drawn line's datapoint - its preferred chain or interface, weight, copies: lines naming one input
    // share its load, and a mirror image's line names none)
    const Example& line = examples[std::min(pick, examples.size() - 1)];
    const Example* drawnEx = &line;
    std::optional<Example> variant;
    auto datapoint = [&](Example& v) { v.preferred = line.preferred; v.weight = line.weight; v.copies = line.copies; v.ion = line.ion; };
    if (const double pm = rec.mirrorProb(line); pm > 0 && std::uniform_real_distribution<double>(0, 1)(rng) < pm) {
      variant = *line.mirror; datapoint(*variant); drawnEx = &*variant;
    }
    if (rec.atomizes(*drawnEx)) {
      const std::string spec = rec.atomizeDraw(*drawnEx, rng);
      if (!spec.empty()) {
        Example v = refeaturised(*drawnEx, spec, padded, qblock);
        if (!rec.prepare(v)) { fprintf(stderr, "%s: %s re-featurised, its truth masks leave nothing\n", PROG, drawnEx->input.c_str()); return 1; }
        datapoint(v); variant = std::move(v); drawnEx = &*variant;
      }
    }
    const auto run = runExample(*drawnEx, true, false, samples, rng);
    const Losses& L = run.first; const bool confOn = run.second;
    if (fromSource) bm.scatter();
    rec.afterScatter();   // (a recipe's own heads' gradients, which no port tensor carries)
    const double norm = opt.clipAndAccumulate(optPs, [&](size_t i) { return !confOn && (fromSource ? confSource[i] != 0 : i >= confFrom); });
    bool stepped = false;
    if (++inBatch == batch) { opt.apply(optPs, comm.get()); if (fromSource) bm.gather(); inBatch = 0; stepped = true; }
    cudaEventRecord(e1, STREAM); CK(cudaStreamSynchronize(STREAM));
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    stepTotals.push_back(L.total);
    printf("step %4d  loss %.4f (diffusion %.4f, distogram %.4f, confidence %.3f%s%s)  |grad| %.3e%s  %.0f ms\n", step, L.total, L.diffusion,
           L.distogram, L.plddt + L.pde + L.pae + L.resolved, confOn ? "" : " off",
           rec.logExtra(L).c_str(), norm,
           stepped ? (std::string("  lr ") + std::to_string(opt.lastLr).substr(0, 8)).c_str() : "", ms);
    if (profileStep && step == steps - 1) { CK(cudaDeviceSynchronize()); prof::stop(45); }
    if (!savePath.empty() && saveEvery > 0 && stepped && opt.step % saveEvery == 0) {
      if (rank == 0) { opt.save(optPs, savePath); printf("saved %s (step %ld)\n", savePath.c_str(), opt.step); }
      saveOrder(savePath);
    }
    if (rank == 0 && !valExamples.empty() && valEvery > 0 && stepped && opt.step % valEvery == 0) validate(opt.step);
  }
  if (rank == 0 && !savePath.empty()) { opt.save(optPs, savePath); printf("saved %s (step %ld)\n", savePath.c_str(), opt.step); }
  if (!savePath.empty()) saveOrder(savePath);
  if (rank == 0 && !valExamples.empty() && (valEvery == 0 || opt.step % valEvery != 0)) validate(opt.step);
  if (world > 1) {
    // the ranks' weights must be one set: a checksum of every weight, every rank's, compared through the same exchange
    double sum = 0, abs = 0;
    for (auto* p : ps.all) { auto h = g::host(p->w, p->n); for (double v : h) { sum += v; abs += std::fabs(v); } }
    std::vector<double> mine{sum, abs};
    g::real* dv; GK(cudaMalloc(&dv, 2 * sizeof(g::real)));
    std::vector<g::real> hv(mine.begin(), mine.end()), all0(hv);
    GK(cudaMemcpy(dv, hv.data(), 2 * sizeof(g::real), cudaMemcpyHostToDevice));
    comm->sumReals(dv, 2);
    GK(cudaMemcpy(hv.data(), dv, 2 * sizeof(g::real), cudaMemcpyDeviceToHost));
    const bool same = std::fabs(hv[0] - world * all0[0]) <= 1e-6 * std::fabs(hv[0]) + 1e-6 && std::fabs(hv[1] - world * all0[1]) <= 1e-6 * hv[1];
    fprintf(stderr, "rank %d: weights checksum %.9e (|w| %.9e), the ranks' mean %.9e  %s\n", rank, all0[0], all0[1], hv[0] / world,
            same ? "in sync" : "OUT OF SYNC");
    if (!same) return 1;
  } else if (sameDraws) {
    double sum = 0, abs = 0;
    for (auto* p : ps.all) { auto h = g::host(p->w, p->n); for (double v : h) { sum += v; abs += std::fabs(v); } }
    fprintf(stderr, "one process: weights checksum %.9e (|w| %.9e)\n", sum, abs);
  }
  if (smoke) {
    // (a recipe whose fixed measurement is not its training's distribution - RF3's confidence stage, whose targets are
    // its own rollouts at 1-4 cycles where the measurement runs 4 - is judged on the training losses: the last four
    // steps' mean against the first four's)
    if (rec.smokeOnTraining()) {
      const size_t k = std::min<size_t>(4, stepTotals.size() / 2);
      double a0 = 0, a1 = 0; for (size_t i = 0; i < k; ++i) { a0 += stepTotals[i] / k; a1 += stepTotals[stepTotals.size() - 1 - i] / k; }
      if (const int v = rec.smokeEnd(a0, a1); v >= 0) return v;
    }
    const double after = measure("after  ");
    if (const int v = rec.smokeEnd(before, after); v >= 0) return v;
    printf("above the floor: %.4f -> %.4f\n", before, after);
    const bool ok = after < 0.5 * before;
    printf("%s\n", ok ? "PASS" : "FAIL: the loss above its floor did not halve");
    return ok ? 0 : 1;
  }
  return 0;
}
