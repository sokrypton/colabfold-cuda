// OpenFold3's training recipe (openfold3/projects/of3_all_atom), for train_core.cuh - grad/train-of3. The network, the
// sample batching, the optimiser and the checkpoints are the core's; this is what OpenFold3 decides about them:
//   the crop      its dataset settings (dataset_configs.py): the distillation sets (monomer, rna) 0.25 contiguous /
//                 0.75 spatial with no chain crop, the others the core's 0.2 / 0.4 / 0.4 after a chain crop
//   the rollout   AF3's sampler as the bundle has it, 20 steps; on it the truth's permutation (of3perm.h: which copy of
//                 a repeated molecule, which naming of a symmetric component), used by every loss after
//   the losses    of3loss.h, held to a transcription of openfold3/core/loss (of3_loss_oracle.py, 1e-14):
//                 4 (w(t) mse + smooth LDDT) + bond (--bond, 0), 0.03 distogram, 1e-4 each confidence term - the
//                 confidence terms zero for a structure outside 0.1-4.0 A (or with no resolution) or not from the PDB,
//                 its head then left out of the step; the disordered set's diffusion terms over protein alone
//   the update    Adam (0.9, 0.95), max lr 1.8e-3, no weight decay
#pragma once

struct Of3Recipe {
  static constexpr const char* prog = "train-of3";
  static constexpr const char* defaultFamily = "openbind0";
  int samples = 48, maxRecycles = 3, crop = 384, batch = 256; long warmup = 1000; double maxLr = 1.8e-3;   // (batch: the global one)
  // --stage (examples/training_yamls): initial (the default) - crop 384, 48 samples, smooth LDDT 4, bond 0, the
  // disordered set's diffusion terms protein-only; finetune1 / finetune2 - crops 640 / 768, 32 samples, bond 4,
  // smooth LDDT 0, the disordered set's whole (disable_non_protein_diffusion_weights false), disordered 0.01 / 0.02;
  // finetune3 (train_confidence_only) - the confidence heads alone on weighted-pdb, crop 768, PAE at 1e-4
  std::string stage = "initial";
  double confidenceDropout = 0.25;   // (the confidence head's pairformer, as every pairformer-style stack)
  bool dropoutLines = false;         // (OpenFold's DropoutRowwise / Columnwise masks)
  // (of3train.cuh's rules, all OpenFold3's off: grad_manager's per-sample clip and participation mean, a zeroed gradient
  // still stepped; its recycle count drawn an example)
  bool skipIdle = false, clipAfterMean = false, emaWarm = false, cyclesPerStep = false;
  // (initial_training.yml: use_conditioning_prob 0.8 - the diffusion conditioning on the trunk outputs - and
  // use_confidence_emb_prob 0.8 - the trunk pair into the confidence head; model_config.py's 1.0 is inference's)
  double conditioningProb = 0.8, confidenceEmbProb = 0.8;
  // (the trunk bf16, as the references train bf16-mixed: --check-bf16 holds it within 16x of a TF32 control - 9.7x on
  // 6MRR, 10.5x on 1BRS; the confidence head float32 unless --bf16-confidence; --fp32 for float32 throughout)
  bool bf16Trunk = true, bf16Confidence = false;
  bool conformerPool = true;   // (a fresh conformer a featurisation: one of the example's pool)
  bool trunkEval = false;      // (the trunk stacks' dropout off in training - Protenix's confidence-only stage)
  bool rf3Lddt = false;        // (smooth LDDT's pairs as RF3 takes them: of3dev::lddtPair)
  int noisedUnresolved = 0;   // (an unresolved atom's noisy input 0: xl_noisy * atom_mask; see the core's noising)
  static constexpr double distWeight = 3e-2, confWeight = 1e-4;
  of3::DiffusionWeights DW;

  bool arg(const char* a) {
    if (!strncmp(a, "--bond=", 7)) { DW.bond = atof(a + 7); bondSet = true; return true; }
    if (!strncmp(a, "--stage=", 8)) { stage = a + 8; return true; }
    // (initial_training.yml's use_conditioning_prob and use_confidence_emb_prob)
    if (!strncmp(a, "--conditioning-prob=", 20)) { conditioningProb = atof(a + 20); return true; }
    if (!strncmp(a, "--confidence-emb-prob=", 22)) { confidenceEmbProb = atof(a + 22); return true; }
    return false;
  }
  bool bondSet = false;
  bool configure(const std::string&, bool) {
    if (stage == "initial") return true;
    if (stage != "finetune1" && stage != "finetune2" && stage != "finetune3") {
      fprintf(stderr, "%s: --stage=%s: initial, finetune1, finetune2 or finetune3\n", prog, stage.c_str()); return false;
    }
    crop = stage == "finetune1" ? 640 : 768;
    if (stage != "finetune3") { samples = 32; DW.lddt = 0; if (!bondSet) DW.bond = 4; }
    return true;
  }
  // (finetune3: the confidence heads alone train - every other tensor held - and no structure loss)
  bool structureLosses() const { return stage != "finetune3"; }
  double setWeight(const std::string& set) const {
    if (stage == "finetune3") return set == "pdb" ? 1.0 : 0.0;
    if (set == "pdb") return 0.5;
    if (set == "monomer") return 0.5;          // (long 0.495 + short 0.005 monomer distillation)
    if (set == "disordered") return stage == "finetune1" ? 0.01 : 0.02;
    if (set == "rna") return 0.05;
    return 0;
  }
  double lineWeight(const Example& e) const { return e.weight; }
  // (ProteinMonomerConfig's sample_in_order: the monomer distillation set's lines in order; the RNA set's at random)
  bool inOrder(const std::string& set) const { return set == "monomer"; }
  int methodId(const Example&) const { return 1; }
  bool samplers(Sampler&, Sampler&) { return true; }
  bool optimizer(const OptimizerSetup& o) {
    if (stage != "finetune3") return true;
    int held = 0;
    for (size_t i = 0; i < o.ps.all.size(); ++i) {
      const std::string& nm = o.ps.all[i]->name;
      if (nm.compare(0, 11, "confidence.") && nm.compare(0, 18, "confidence_module.")) { o.opt.frozen[i] = 1; ++held; }
    }
    printf("finetune3 (train_confidence_only): %d of %zu tensors held\n", held, o.ps.all.size());
    return true;
  }
  bool rollOut() const { return true; }
  int rolloutSamples(int) const { return 1; }   // (the rollout samples the confidence head reads: one)
  // (--check-step: the mse out of the step - its alignment is a stop-gradient the differences cannot follow; the mse with
  // it is held to each reference's own autograd by the loss oracles)
  void checkWithoutMse() { DW.mse = 0; }

  // ---- the MSA. The step's (subsample_main, sample_processing/msa.py - before the cycles, after the crop): each chain's
  // main MSA - its rows past the paired block, a residue of it aligned - cut to k ~ U{1..N} of its N rows, chosen at
  // random and kept in order, within max_rows 16384 less the paired block; the paired block, the query first, kept; the
  // profile the whole MSA's, as there (featurised before). A cycle's (MSAModuleEmbedder._subsample_all_msa): 1024 rows
  int valCycles = 4;                           // (validation: 1 + 3 recycles)
  int msaRows(const Example& e) const { return std::min(1024, e.P); }
  void msaStep(Example& e, std::mt19937_64& gen) const {
    const int n = e.n;
    int paired = 0; while (paired < e.P && e.msaPaired[paired]) ++paired;
    const int lim = std::max(0, 16384 - paired);
    std::vector<int> chains; for (int t = 0; t < n; ++t) if (!std::count(chains.begin(), chains.end(), e.asym[t])) chains.push_back(e.asym[t]);
    std::vector<std::vector<int>> chainKept(chains.size());
    int maxUnpaired = 0;
    for (size_t ci = 0; ci < chains.size(); ++ci) {
      const int c = chains[ci];
      std::vector<int> rows;
      for (int r = paired; r < e.P; ++r) {
        bool own = false;
        for (int t = 0; t < n && !own; ++t) own = e.asym[t] == c && e.msaMask[(size_t)r * n + t] > 0 && e.msaCode[(size_t)r * n + t] != 21;
        if (own) rows.push_back(r);
      }
      if (rows.empty() || lim == 0) continue;
      const int k = std::uniform_int_distribution<int>(1, (int)rows.size())(gen);
      std::vector<int> idx(rows.size()); for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
      for (int i = 0; i < k; ++i) std::swap(idx[i], idx[std::uniform_int_distribution<int>(i, (int)idx.size() - 1)(gen)]);
      idx.resize(k); std::sort(idx.begin(), idx.end()); if ((int)idx.size() > lim) idx.resize(lim);
      chainKept[ci].reserve(idx.size());
      for (int i : idx) chainKept[ci].push_back(rows[i]);
      maxUnpaired = std::max(maxUnpaired, (int)chainKept[ci].size());
    }
    const int newP = paired + maxUnpaired;
    std::vector<int> code((size_t)newP * n, 21);
    std::vector<float> del((size_t)newP * n, 0.f), mask((size_t)newP * n, 0.f);
    std::vector<char> pr((size_t)newP, 0);
    std::vector<unsigned char> cell(e.msaPairedCell.empty() ? 0 : (size_t)newP * n, 0);
    for (int r = 0; r < paired; ++r) {
      pr[r] = e.msaPaired[r];
      std::copy_n(&e.msaCode[(size_t)r * n], n, &code[(size_t)r * n]);
      std::copy_n(&e.msaDel[(size_t)r * n], n, &del[(size_t)r * n]);
      std::copy_n(&e.msaMask[(size_t)r * n], n, &mask[(size_t)r * n]);
      if (!cell.empty()) std::copy_n(&e.msaPairedCell[(size_t)r * n], n, &cell[(size_t)r * n]);
    }
    for (size_t ci = 0; ci < chains.size(); ++ci) {
      const int c = chains[ci];
      for (size_t j = 0; j < chainKept[ci].size(); ++j) {
        const int srcR = chainKept[ci][j], dstR = paired + (int)j;
        for (int t = 0; t < n; ++t) {
          if (e.asym[t] != c) continue;
          code[(size_t)dstR * n + t] = e.msaCode[(size_t)srcR * n + t];
          del[(size_t)dstR * n + t] = e.msaDel[(size_t)srcR * n + t];
          mask[(size_t)dstR * n + t] = e.msaMask[(size_t)srcR * n + t];
          if (!cell.empty()) cell[(size_t)dstR * n + t] = e.msaPairedCell[(size_t)srcR * n + t];
        }
      }
    }
    e.msaCode.swap(code); e.msaDel.swap(del); e.msaMask.swap(mask); e.msaPaired.swap(pr); e.msaPairedCell.swap(cell); e.P = newP;
  }
  std::vector<int> cycleRows(const Example& e, std::mt19937_64& gen, int S) const { return subsampleAllMsa(e, gen, S); }

  // the templates (sample_templates, template.py): a chain of fewer than 5 tokens in the crop none, else
  // k = min(U{0..l}, n_templates 4) of its l, drawn at random (np.random.choice: random order)
  std::vector<int> templateDraw(int l, int tokens, std::mt19937_64& gen) const {
    if (tokens < 5 || l == 0) return {};
    const int k = std::min(std::uniform_int_distribution<int>(0, l)(gen), 4);
    std::vector<int> p(l); for (int i = 0; i < l; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), gen); p.resize(k); return p;
  }

  bool chainCrop(const Example& full) const { return !(full.set == "monomer" || full.set == "rna"); }
  std::vector<int> cropTokens(const Example& base, const of3::Layout& L, int budget, std::mt19937_64& gen, std::string& strategy) const {
    CropWeights cw; if (base.set == "monomer" || base.set == "rna") cw = CropWeights{0.25, 0.75, 0.0};
    std::vector<int> keep = ::cropTokens(base, L, budget, cw, gen, strategy);
    spatialCrop = !strategy.compare(0, 7, "spatial");
    return keep;
  }
  mutable bool spatialCrop = false;   // (the crop's kind reaches the truth's permutation)
  struct Ex { bool confOn = false; std::vector<double> lossAtom; };   // (lossAtom: the disordered set's protein atoms)
  // (a recipe's own z_init term, its device state and its gradient: none here - Boltz-2's contact conditioning)
  void upload(Ex&, Dev&) const {}
  void pairInit(Dev&, g::real*, int) const {}
  void pairInitBackward(Dev&, const g::real*) const {}
  void confPairInit(Dev&, g::real*, int) const {}
  void confPairInitBackward(Dev&, const g::real*) const {}
  Ex begin(const Example& full, const Example& e, const of3::Layout&, std::mt19937_64&, bool) const {
    Ex x;
    x.confOn = full.resolution >= 0.1 && full.resolution <= 4.0 && full.set == "pdb";
    if (full.set == "disordered" && stage == "initial") {
      x.lossAtom.assign(e.atoms(), 0);
      for (int t = 0; t < e.n; ++t) if (!e.isDna[t] && !e.isRna[t] && !e.isLigand[t]) for (int k = 0; k < e.dense; ++k) x.lossAtom[(size_t)t * e.dense + k] = 1;
    }
    return x;
  }
  g::real* trunkSingleHead(Ex&, const Example&, Dev&, const g::real*, int, bool, Losses&) { return nullptr; }
  int rolloutSteps(bool, std::mt19937_64&, Sampler&) const { return 20; }
  // (model.py: the permuted truth before every loss of the step - in place, so the distogram and diffusion read it too)
  void confidenceTruth(Ex&, const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp, Example& e,
                       std::mt19937_64&) const {
    of3::permuteTruth(P, keep, xp, e.xt, e.gm, nullptr, spatialCrop);
  }
  double distogramLoss(const Ex&, const Example& e, const of3::Layout& Lay, const g::real* lg, int bins, double* gd) const {
    return of3::distogramLoss(Lay, e.xt, e.gm, lg, bins, distWeight, gd);
  }
  // lg: pLDDT, PDE, PAE, resolved (null where the head has none); g the same four's gradients
  void confidenceLosses(const Ex&, const Example& e, const of3::Layout& Lay, const g::af3::ConfidenceHead& ch,
                        const std::vector<double>& xp, const g::real* const lg[4], double w, std::vector<double>* const gr[4], Losses& L) const {
    L.plddt = of3::plddtLoss(Lay, xp, e.xt, e.gm, lg[0], ch.PB, w, gr[0]->data());
    L.pde = of3::pdeLoss(Lay, xp, e.xt, e.gm, lg[1], ch.NB, w, gr[1]->data());
    L.pae = of3::paeLoss(Lay, xp, e.xt, e.gm, lg[2], ch.NB, w, gr[2]->data());
    if (lg[3]) L.resolved = of3::resolvedLoss(Lay, e.gm, lg[3], w, gr[3]->data());
  }
  std::vector<double> lddtMask(const Ex& x, const Example& e) const {
    std::vector<double> m(e.gm); if (!x.lossAtom.empty()) for (size_t i = 0; i < m.size(); ++i) m[i] *= x.lossAtom[i];
    return m;
  }
  void diffusionLoss(const Ex& x, const Example& e, const of3::Layout& Lay, const std::vector<double>& xp, double sigma,
                     std::vector<double>& dx, int nSamples, const std::function<double(double, std::vector<double>*)>& smooth,
                     Losses& L) const {
    auto D = of3::diffusionLoss(Lay, xp, e.xt, e.gm, sigma, DW, &dx, 1.0 / nSamples, smooth, x.lossAtom.empty() ? nullptr : &x.lossAtom);
    L.mse += D.mse / nSamples; L.bond += D.bond / nSamples; L.lddt += D.lddt / nSamples; L.diffusion += D.total / nSamples;
  }
  double total(const Losses& L, bool confOn) const {
    return L.diffusion + distWeight * L.distogram + (confOn ? confWeight * (L.plddt + L.pde + L.pae + L.resolved) : 0);
  }
  void afterScatter() {}
  std::string logExtra(const Losses&) const { return ""; }
  // --smoke: the loss above its floor (smooth LDDT's, at its weight) must halve
  double smokeAbove(const Losses& L, double lddtFloor) const { return L.total - DW.lddt * lddtFloor; }
  void smokeStart() {}
  bool smokeOnTraining() const { return false; }
  int smokeEnd(double, double) { return -1; }   // (-1: the core's verdict)
  // (a recipe's draw-time input: the mirror image's probability (an example's mirror=), the residues it atomises at
  // random (re-featurised, featuriser=); and prepare, its view of an example as it loads - its truth's masks, what its
  // line must carry: false leaves the example out - RF3's alone)
  double mirrorProb(const Example&) const { return 0; }
  bool atomizes(const Example&) const { return false; }
  std::string atomizeDraw(const Example&, std::mt19937_64&) const { return ""; }
  bool prepare(Example&) const { return true; }
  static constexpr bool paddingOnly = false;   // (true: it trains on the template padding of an input without templates)
};
