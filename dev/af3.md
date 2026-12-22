# AlphaFold 3 in CUDA: development notes

Development notes for the AF3 port: what was measured, tried, taken and not taken. The user's guide is
[af3/README.md](../af3/README.md). Everything below is the port's log as it was written, in its original order and
wording; dates, commit hashes and the machines named are those of the measurements, and a flag a section names may
since have been removed (the section says so where it was).

## From the guide

The guide's own development detail, moved here as it stood; the user facts it carried are in the README.

### The port, as the guide introduced it

A native CUDA/cuBLAS AlphaFold 3, transcribed stage by stage from this repository's CPU
references under `cpu/af3/` (the specification) and checked against af3-any-model's own
oracle dumps in `oracle-dumps/`, for all seven AF3-lineage families (AlphaFold 3, Protenix-2,
Boltz-2, IntelliFold-2, RoseTTAFold3, OpenBind-0, OpenDDE). It takes what AlphaFold 3 takes - an
AF3 job JSON in either dialect (all fourteen of AF3's example jobs fold), or a sequence with
alignments - proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified residues and
bases, covalent bonds, templates, several seeds and samples, its own `userCCD` - and, with
`--search`, fetches the alignments and templates itself. It writes what AF3 writes: the structure
(PDB or mmCIF), pLDDT, PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms,
`has_clash`, `fraction_disordered` and the ranking score (exact against AF3's own functions), the
ranking CSV, and on request the embeddings and the distogram. 6MRR folds in 0.45 s warm, a
1044-token complex in 8.4 s; `--af3-defaults` runs AF3's own 10 recycles and 5 samples.

### Quick start

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

One command runs the whole protocol in one process: the model's weights are downloaded the first time, the
input is read and featurised (the page's own featuriser, natively), the MSA search runs if asked, and the fold
writes the structure and its confidences. Nothing else is installed or started - no Python, no Node. Folding
the KRAS job above takes 1.6 s from command to PDB on an A100 once the weights are on disk.

### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8
weights (huggingface.co/sokrypton/af3-any-model), each with its own conventions (shared/af3/dialect.js).

### Pocket and contact constraints

**Pocket and contact constraints** - af3-any-model's `constraints` (its docs/input.md), read by the two models trained
on them, Boltz-2 and chai-1; every other model refuses a job that carries one:

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to
(a residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. The features are
af3-any-model's `_boltz2_constraints` / `_chai1_constraints`, built on the finished batch
(`cpp/featurise/constraints.h`, the twin of `shared/af3/featurise/constraints.js`): Boltz-2's contact conditioning
at its trunk and confidence sites, chai-1's two distance restraints at its trunk and diffusion pair. Each site's term
depends on a pair's class and distance alone, so it is a table of a few rows the host builds from the site's own
weights, added on the device after the kernels that build the pair (`af3/src/constraints.cuh`) - a job without
constraints folds exactly as before. Measured on af3-any-model's four constraint cases
(`fixtures/constraints/`): the features identical to its own, and each site's term against its own at
1e-7 to 1.3e-6 (the f32 path, dumped by `--save-seams=<dir>`, since removed in 6809482). On the page they are the **Pocket** and **Contact** rows
(`B: A9, A12, A16 @ 6`, `A41 - B1:PG @ 8`).

### Crosslinks

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`, as af3-any-model takes them: each pair
becomes the crosslinker itself, a ligand covalently bonded to the two residues it joined, rather than a distance:

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The bridges are built in (`shared/chem/crosslinkers.js`,
generated from af3-any-model's definitions, which are written from each crosslinker's public structure, not af3x's
files; `cpp/featurise/crosslinkers.inc` is generated from it), so a job needs no `userCCD`. A residue carries one: a
pair on a residue already crosslinked is dropped, with a note, as af3x's default does. Nothing is model-specific -
each crosslinker is a ligand plus two `bondedAtomPairs`, appended after the job's own ligands, and featurised byte
for byte as the page does (`tools/check-native-featuriser.py`, the `crosslinks` cases) and as af3-any-model does
(the same tokens and bonded token pairs). On the page it is the **Crosslink** row (`DSSO: A27 - B21`).
Folded (`fixtures/crosslinks/barnase_barstar.json`, Boltz-2, no MSA, one sample): the crosslinked residues'
CA-CA go from 12.4 / 45.6 / 33.1 A unlinked to 18.5 / 14.9 / 14.6 A, ipTM from 0.09 to 0.22, but only 3 of the 6
residue-bridge bonds close under 2 A (WebGPU's int5 fold alike, LocalFold's `tools/gpu/fold-crosslinks.js`). A bond is a
declared feature, not a hard constraint: as af3x notes, crosslinks the model cannot satisfy together get broken -
and here they cannot, since no lysine pair across the confident complex's interface is within DSSO's ~10 A. Two
satisfiable ones (DSSO A19-A49 and A66-A108, folded on the page with an MSA): AlphaFold 3 closes all four bonds
(1.17-1.25 A), Boltz-2 two of them (1.47, 1.64 A; the others 2.75, 3.76 A) - how hard a model holds a declared bond
is the model's own.

### Fold options: the sampler

| flag | default | |
|---|---|---|
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk, `--update=multistep` (with `--multistep-below=<A>`) an experiment measured and not taken (docs/AF3.md, "The default sampler", "A multistep update"). `chai1` takes them on its own sampler: its default is the exponential step on ITS schedule (`--update=euler` its old step, `--schedule=geometric` the lineage's schedule; docs/AF3.md, "chai-1's sampler") |

### Watching a fold

`--frames=<dir>` writes each intermediate result while the fold runs - what the website draws live:
`contacts-PP-of-NN.u8` after every trunk pass (an n x n byte map of contact probability x 255) and
`frame-SSSS.pdb` for every diffusion step's prediction. Files land complete (written then renamed), so a viewer
can poll the directory.

### The CCD

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By
default each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another) - as the website does - so a new component needs the network once. To fold with none:
- `cpp/featurise/fetch-weights ccd` (`cf-fetch ccd` from the wheel) downloads the whole dictionary once into
  the weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no
  `--ccd` needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works,
  plain is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it, and its components never enter the per-component cache. Folds are
byte-identical either way: the native featurisers reading the dictionary match the website's, which fetches from
the RCSB, on every case of `npm run test:featurise` (`--ccd=ccd/components.cif`).

### Limits and errors, as the guide stated them

- Up to ~6,000 tokens on a 40 GB A100 and ~3,200 on a 16 GB T4; past what the card holds it refuses up front and
  says the longest it takes (see "How large a fold fits" below).
- A refusal is one sentence, `Error: ...`, and a nonzero exit: an unknown model, a job the reader cannot take,
  the removed Flow sampler (`--flow`), a flag the input cannot use.

### On Colab and the website

The website's Colab backend (`notebooks/localfold.ipynb`) folds with this binary: `python/localfold/worker.py` keeps each model
resident (`cf-af3 - --serve=<dir>`) and streams every trunk pass and diffusion frame to the page. See docs/WEB.md.

## Search and templates, in detail

```
./cf-af3 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --samples=5
./cf-af3 --out=5caj.pdb --sequence=<SEQ> --a3m=fixtures/5caj-a.a3m
```


`--search` gets the protein chains' alignments from the ColabFold MMseqs2 server - the page's own
client and merge, the paired block included for a complex - instead of an A3M: barnase-barstar
folds to 0.647 A (ipTM 0.93) from its two sequences, against 16.7 A without, the search 4.0 s.
`--search-templates` adds the templates from the same search: each protein chain's best four hits,
fetched as mmCIF and aligned by the page's `buildTemplate`, every chain's k-th in slot k as AF3
does (5CAJ: its own chain B found, 1.864 A with the alignment - a crystal template beside a deep
alignment moves this target little: chain A by hand gives 1.836, and 0.289 without the alignment).
Both send the sequences to api.colabfold.com, so they are flags, never defaults.

`./cf-af3` (`bash build.sh af3` builds it) reads the model's weights as published - **af3-any-model's
own int8 blob** for all eight (`af3am-<model>/`, fetched once by `cpp/featurise/fetch-weights
<model>` from huggingface.co/sokrypton/af3-any-model, the files its JAX backend reads), with
its codes decoded on the device and a weight walk naming each tensor's slice of it (below).
**AlphaFold 3's are Google DeepMind's parameters, hosted for academic, non-commercial use under its
[AF3 terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)**: the
first fetch asks you to accept them, or `--accept-model-terms=alphafold3` says you have (the
CUDA worker passes it, the page having asked). Then it featurises the input with the **native featuriser**
(`cpp/featurise/af3-featurise`'s code, linked in, below) into a temporary directory, on a thread while CUDA starts
(10-200 ms), and folds it on the fast path (`--exact` for float32). **No JavaScript runs anywhere on that path.** An alignment keeps a seeded 1024 of its rows, AF3's own `num_msa`
(`--max-msa=N` to change it: 512 is 3.6% less trunk on 5CAJ's 7907-row search, pLDDT 95.08
against 95.20). A job JSON to a PDB is 1.5 s of wall clock (KRAS with sotorasib), 6MRR from
its sequence 1.0 s, 5CAJ with its alignment 1.7 s. By hand:

```
bash build.sh af3                       # cf-af3, the featuriser linked in (cpp/featurise/standalone.o)
cpp/featurise/af3-featurise in --no-weights --family=af3 --job=<job.json>   # or --sequence=<SEQ> [--a3m=...]
./cf-af3 in --bundle=<weights dir>/af3am-af3 --family=af3 --fold --out=fold.pdb      # --exact: the float32 path
python3 af3/score.py fold.pdb fixtures/5caj-crystal.pdb A
```

The float32 path's stage-by-stage oracles are entries of the input directory itself (`oracle.*`), which `cf-af3`
checks every seam of as it folds - the trunk's on its first pass, the denoiser, the confidence head, OpenDDE's
structural stage. Writing them wants the reference's dumps and float32 weights, which are LocalFold's tooling (its
`cuda/af3/export-model.mjs --oracle`) and not published.

🔴 **NO MAP FILE: THE WEIGHTS ARE WALKED FROM THE BUNDLE** (cpp/featurise/af3_weights.h, the port of
shared/af3/weights/weights.js and diffusion-weights.js, with the dialect table generated from
shared/af3/dialect.js by tools/gen-native-featuriser-tables.mjs). `--family=<m>` names the dialect; the
walk reads the bundle's tensor names and shapes and says which slice of which tensor each native weight
is - zeros, ones, or a per-block LayerNorm scale folded into its projection as the page's loader folds
it - so a re-exported bundle needs nothing regenerated. It replaced `af3/maps/*.map`, which a
value search over a float32 export had written: the walk is line-for-line those maps but where the
search took a coincidence (a zero or duplicate tensor matched under the wrong name, values identical or
within 1e-21) and where dialect flags had gone stale (none read by the binary), and every family's 6MRR
fold through it is byte-identical to the map's but OpenDDE's, 0.010 A rms away at the same pLDDT and pTM.

🔴 **A BLOB IS READ AS IT IS PUBLISHED** (common.cuh's blob reader): one zstd stream of haiku records, its
tensor names the ones LocalFold's bundles were exported under - so the same walk reads either, checked on
all eight: every bundle tensor is in its blob at its shape but chai1's structure-pair three, which
`dev/tools/add_chai1_structure_to_blob.py` added to af3-any-model's chai1 blobs (commit 28141c7, every other
record byte-identical), and AlphaFold 3's two Fourier tensors - a constant of its source, frozen from a
fixed seed, which DeepMind's file does not carry - compiled in as their values (`cpp/featurise/af3_fourier.inc`,
a `c` line the walk emits for stock AF3): one walk reads the int5 bundle and the blob alike,
the bundle's fold byte-identical through it. Decompressed once, through the system's libzstd, into record-aligned shards
beside it (`<blob>.raw/`, 256 MB each, an int8 tensor and its scales in one) so the upload streams them
as it streams a bundle's: ESM2's 2.8 GB loads in 2.0 s warm at 1 GB of host memory. int8 is a float32
scale per output channel and per block of rows; the decode is af3-any-model's `dequantise_int8` exactly
(0.0 over boltz2's 120 int8 tensors). Measured against the int5 bundles on 6MRR: af3 0.620 / 0.620 A, boltz2 0.573 / 0.564,
protenix2 1.536 / 1.514, intellifold2 1.564 / 1.551, openbind0 1.716 / 1.104, opendde 1.519 / 1.533,
rosettafold3 1.644 / 1.817 - one sample's seed band - and chai1's ligands better (GOL 0.021 / 0.053 A,
SEP 0.074 / 0.108).

**Chai-1** (`--family=chai1`) folds through the same binary on af3-any-model's conventions (the
`chai*` flags in shared/af3/dialect.js), and takes two things nobody else does: ESM2 3B's embeddings,
computed in the fold from af3-any-model's `lm/esm2.bin.zst` (`--esm-bundle=<its directory>`, within
1.0e-2 of the float32 model, its int8 codes resident), and chai-lab's structure token-pair weights,
which af3-any-model's converter drops and its chai1 blobs now carry (dev/tools/export_chai1_structure_pair.py
reads them out of chai-lab, dev/tools/add_chai1_structure_to_blob.py adds them). Against af3-any-model at f32, every trunk seam
is 2e-7 to 6e-7 on 6MRR and **5.4e-7 on 5CAJ with its crystal as template**; denoise 4.4e-7,
confidence 1e-6. 6MRR from its sequence folds at 0.92-1.93 A over five samples (chai-lab
0.95-1.78); 5CAJ at 2.32 A, 2.28 with its template - the N-terminal tag and the doubly-modelled
165-169 loop, 0.46 / 0.39 A over the best 90%. The CUDA worker folds it (`test:native` has four
cases); the page does not offer it, having no WebGPU forward for it yet.

Where this port leaves af3-any-model for chai-lab, measured each time:
- **One denoiser call a step** (sampler.cuh; `--chai-second-order` takes two - the exponential Heun step, or with `--update=euler` chai-lab's own - and buys nothing at matched calls: docs/AF3.md, "chai-1's sampler"). Same seed and steps,
  the two land 0.02-0.07 A apart at 200 steps with the same bonds on protein, glycerol, ATP, a
  phosphoserine and DNA, for half the diffusion (5CAJ, 5 x 200: 2.82 -> 1.93 s a fold).
- **Atom attention within one reference space, not one token** - chai-lab ANDs its block mask with the
  same-ref-space mask in place before attending. The two agree wherever a token is a residue (6MRR, a
  nucleic acid) and the token rule blinds a ligand's atoms to each other: glycerol 0.29 -> 0.053 A bond
  rms, ATP 0.27 -> 0.058.
- **An atomised residue's tokens are unknown** (gemmi's fasta code, X for SEP; a modified base's the unknown nucleotide): a phosphoserine
  0.21 -> 0.074 A from the int8 blob, inside chai-lab's 0.054-0.089.
- **No token-bond term**: chai-lab's carries declared covalent bonds alone, so an ordinary ligand's is
  zero. A declared one (`bondedAtomPairs`, a glycan) is the featuriser's `declaredBondMatrix` - every declared
  bond, [from][to] in the job's direction - through both halves of chai's bond projection (blob revision 3's
  `chai1_bond_trunk` into the trunk pair, `chai1_structure_bond` into the diffusion's).

**Mol-1** (`--family=mol1`, Molence Bio, Apache-2.0; af3-any-model's `mol1-port` branch) is Protenix-2's model and
featuriser with its own trunk: eight PairMixer blocks (pairformer blocks without triangle attention) at the full 448-wide
pair, then the 40 pairformer blocks at 320 between two bias-free adapters (`trunk_pair_in`/`trunk_pair_out`, the second
replacing the pair), the `pairMixer` flag in shared/af3/dialect.js, the widths the blob's. Against af3-any-model at f32 on
6MRR, every trunk seam is 5.7e-8 to 1.3e-6 (the narrow pair in and out 2.4e-7 / 1.3e-6), denoise 1.4e-6 (every stage of
it 9e-8 to 1.6e-6), confidence pLDDT 7.7e-7, PAE 1.2e-7, PDE 1.6e-7. 🔴 **ITS SINGLE OUTGROWS f16**: it reaches 3.0e5 by
the trunk's last block, and the single transition's widening, run in f16, overflowed to inf on the second pass - one
pass folded, two were NaN. Mol-1 itself runs its trunk in bf16 (f32's exponent range); `singleTransitionF32` runs that
transition in f32 here, n rows. 6MRR from its sequence: 1.45-1.53 A over five seeds, pLDDT ~88, 0.5 s. Its summary
scores are the Protenix family's own (`protenixScores`, protenix2 too: a single chain's ipTM 0, ranking 0.8 ipTM + 0.2
pTM - 100 has_clash, the clash test over polymer chain pairs), and it writes each chain's C-terminal O/OXT rebuilt
(`rebuildCterminalOxygens`): af3-any-model's own function moves a written Mol-1 structure by 4.75e-4 A, the mmCIF's
rounding. Not yet: AF3's frame mask on pTM's anchors (an ion or a two-atom ligand has no frame), in no family here.

**Blob revision 3** (af3-any-model 1f9b3cf; Hugging Face e9da26e6, `cpp/featurise/fetch.h` - a cached blob
remembers its commit in `.source`, and r2's is refetched) adds three rows revision 2 left out, read as zero
where absent: chai's RelativeChain/RelativeEntity (`chai1_chain_entity`, which revision 2's bias held at the
single-chain classes only), its DX restype (`chai1_token_dx`, on a DNA token reading the unknown nucleotide, 30,
which an atomised base now is: `atomizedUnknownRestype: "chai"`) and the bond-trunk row. With them, single
sequence and ESM2, against af3-any-model's own r3 fold: TetR dimer + tetO DNA **15.6 -> 1.5-1.7 A**
(pLDDT 85.2 -> 87.2, the reference's 87.3); methylated DNA pLDDT 75.7 -> 80.6 (the reference's 80.0); KRAS +
sotorasib, covalently bonded, inside the reference's own five-sample spread (SG-C25 1.65 A). Its batch is
exact against 3.1.16 on 6MRR, GOL+SEP, 5CM DNA and the kitchen sink but for the conformer floor (no 5' OP3
now either, `dropTerminalAtoms: true`).

**chai-1's own inputs** (af3-any-model 7cc3165, 1f9b3cf, 9e7446b; ColabFold ebbd90d): its MSA transition reads the MSA
its weighted averaging does, in parallel; IsPairedMSA marks only the paired block's homolog rows; with an alignment a
protein chain's profile is chai's uint8 count over its deduplicated rows and every other polymer chain its
single-sequence context (shared/af3/featurise/chai-msa.js, cpp/featurise/chai_msa.h), and an alignment of nothing but
the query is none; and every standard residue and nucleotide sits on chai-lab's own conformer (`chaiConformers`,
chai1-conformers.js, Apache-2.0) rather than the CCD's. Every trunk seam is at the float32 floor against
af3-any-model's with 5K9P's 21,008-row alignment (4e-7 to 5e-6; no chai-1 reference had seen a live alignment before -
fold_check featurises with `has_msa=False`), 6MRR's batch is exact on every field, `ref_pos` included, and 6MRR folds
at 1.04 A (from 1.73) through the worker.
- The diffusion's pair input (chai's structure token-pair features) and the confidence head's single. The
  first is fixed in af3-any-model as well (its c38fec3); the attention mask and the unknown restype in its
  4ec4850.

`--out=x.pdb`, or `--out=x.cif` for mmCIF as AlphaFold 3 writes it (entities, polymer sequences
and chains declared, so AF3's own reader and gemmi both load it; the pLDDT in B_iso_or_equiv).
`--save-embeddings` and `--save-distogram` write what AF3's `--save_embeddings` / `--save_distogram`
do, as NumPy files beside the structure: `<stem>_single_embeddings.npy` (tokens x 384) and
`<stem>_pair_embeddings.npy` (tokens x tokens x 128) from the trunk's last pass, and
`<stem>_distogram.npy` (tokens x tokens x bins, the head's probabilities).
`--af3-defaults` runs AlphaFold 3's own settings - 10 recycles (11 trunk passes) and 5 samples, as
`run_alphafold.py` does - where the command sets neither; the plain defaults are the page's (3
recycles, 1 sample). Warm, with them: 6MRR 0.73 s (trunk 197 ms, five samples' diffusion 489),
261 tokens 2.69 s (1.20 + 1.20).
`--fold` options (`--fold` itself is accepted and changes nothing: every run folds): `--steps=200 --recycles=3 --seed=42`, `--seeds=a,b,c`
(every seed, as AF3 runs a job's modelSeeds - a job's list is used when no seed is given; one trunk
serves them all unless it depends on the seed, as with a deep alignment, and every (seed, sample) goes through the
denoiser in one batch of up to ten: three seeds of two samples 1.69 -> 1.02 s of diffusion on
barnase-barstar; the files are `<out>_seed<s>_sample<k>.pdb`, the scores AF3's
`<out>_ranking_scores.csv`), `--samples=N`
(N diffusion samples off one trunk, AF3 runs five: each scored by the confidence head and ranked by
AF3's ranking score, 0.8 ipTM + 0.2 pTM (pTM for one chain) + 0.5 fraction_disordered -
100 has_clash - the best written to `--out`, all to `<out>_sample<k>.pdb`). The two structure terms
are AF3's own definitions (src/scores.cuh): has_clash, a polymer chain with more than 100 atoms or
half its atoms within 1.1 A of a non-neighbouring polymer atom; fraction_disordered, the protein
residues whose DSSP accessibility (each chain alone, mkdssp's dot surface reproduced) averaged
over 25 residues exceeds 0.581 of their maximum. Both are exact against AF3's functions on the
structures this port writes (`dev/tools/af3/scores_oracle.py`, run with af3-any-model's environment: every
residue's DSSP accessibility identical over 1,500 residues, a modified residue included, and
has_clash on both sides of its threshold); `af3 - --score-pdb=FILE` scores any PDB. Beside every structure, what the page's archive
writes: `<stem>_confidences.json` (atom_chain_ids and atom_plddts in the PDB's atom order, the
distogram's contact_probs, pae, token_chain_ids, token_res_ids) and
`<stem>_summary_confidences.json` (chain_ids, chain_pair_iptm, chain_pair_max_contact,
chain_plddt, chain_ptm, chain_iptm, chain_pair_pae_min, iptm, ptm, ranking_score,
fraction_disordered, has_clash, mean_plddt). The samples run as ONE batch through the
denoiser - the transformer's GEMMs at 5x the rows, the samples as the flash kernel's batch, what
they share (conditioning, masks, biases) read once - and sample k of seed s draws exactly what a
one-sample run seeded s + k 2^32 draws (sample 0 is the seed's own run; no two samples of distinct
seeds share a stream), so its structure is the same: 5CAJ with its template, sample 1 of seed 42 and
a one-sample run with `--seed=4294967338` are 0.002 A apart, 0.201 A from the crystal each. Five samples' diffusion: **1.33 s against 0.54 s** for
one,
`--exact` (float32 throughout; `--fast`, the default, is accepted), `--stages` (per-stage profile).

Removed in 4224eb4, with everything only they reached: the benchmarks `--bench-ops`, `--bench-grid`,
`--bench-grid16`, `--bench-tri` and `--bench-trans` (af3/src/benchops.cuh), `--repeat=N` and the trunk-only mode a
run without `--fold` was, `--folds=N`, and the control arms `--msa-draw=`, `--msa=N` (the featuriser's `--max-msa` is
the knob), `--no-graphs` and `--weights=` (a float32 export nothing here writes). Every number below measured with one
of them stays as it was measured; to repeat one, check out a commit before 4224eb4.

## Accuracy against AF3 (6MRR, f32 bundle)

| seam | f32 path | f16 path |
|---|---|---|
| target_feat (atom encoder) | 5.4e-8 | |
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | **3.0e-5** | 4.2e-4 |
| single | 7.2e-6 | 1.3e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |

WebGPU (docs/AF3.md, f32): trunk_out_pair 2.98e-4. `z_init` reads 2.2e-4 because AF3's dump
stores that tap in bfloat16. 🔴 pLDDT on the confidence oracle's RANDOM inputs is
ill-conditioned - a 1e-6 change to the input moves it 7.2e-3 - so it reads ~6e-3 there (the
JS CPU reference 8.8e-3) and is checked on folds. 🔴 Likewise a random N(0,1) block input reads
1-3e-2 in any 16-bit format where AF3's real input reads 3e-5: always check on real inputs.

Folds: 6MRR from its sequence **0.515 A** CA RMSD, pLDDT 87.6, pTM 0.767 (WebGPU 0.65-0.71);
5CAJ (255 residues of chain A) with its MSA **1.93 A**, pLDDT 95.1, pTM 0.943 - the WebGPU
port gives pLDDT 94.5, pTM 0.938 on the same inputs. `gate.py` holds these and nine more.

## Speed: A100-SXM4-40GB, 200 diffusion steps, `--fast`

| target | WebGPU first / warm (0 recycles) | native first / warm, 0 recycles | native warm, 3 recycles |
|---|---|---|---|
| 6MRR, 68 tokens | 5.1 s / 2.4 s | 0.40 s / **0.34 s** | 0.40 s |
| 5CAJ, 261 tokens, 512 MSA rows | 11.4 s / 7.4 s | 0.71 s / **0.61 s** | 0.93 s |
| 5CAJ x 2, 522 tokens, 512 rows | | 1.24 s / 1.18 s | 2.40 s |
| 5CAJ x 4, 1044 tokens, no MSA | | 3.47 s / 3.42 s | 9.24 s |

WebGPU with the developer flags (`fold.js --folds=2`); a stock-Chrome NVIDIA visitor gets
about half its speed. A whole `fold` command - the export, the CUDA context, the weights, the
fold - is 1.0 s for 6MRR and 1.7 s for 5CAJ. No 2 GiB binding ceiling. At 1044 tokens a trunk
pass is 1.97 s - grid attention's flash kernel 38% of it - so recycles dominate there; up to ~300
tokens the 200 denoiser steps do. 2088 tokens: 11.3 s a trunk pass, 2.9 s of diffusion.

Memory: from 512 tokens (a pair over 128 MB) every phase - trunk, diffusion, confidence, and the
next fold - starts from the card it had, its predecessor's scratch given back: 1044 tokens peaked
at 21.3 GB with the trunk's 8 GB of scratch held to the end, and peaks at 14.8 GB (the trunk's
phase) now, byte-identical and no slower. `--mem` prints what is in use at each phase,
and the largest scratch buffers.

Against AlphaFold 3 itself - af3-any-model's JAX (bf16, Triton flash attention) with DeepMind's
weights, on this A100, `tools/oracle/bench_af3_native.py` at matched settings (one sample unless
said, no token bucketing, the same MSA rows), steady-state calls:

| 200 steps | JAX AF3 | native `--fast` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

and JAX's first call carries ~60 s of compilation where the native first fold is within 15% of
a warm one.

The pairformer alone (48 blocks, FP16): 64 tokens 15 ms, 256 142 ms, 1024 2.95 s - 1.9-3.3x
the WebGPU trunk's pairformer.

## What made it fast

Trunk: tensor cores, FP16 end to end with f32 residuals; the pair track's row-wise work as fused
kernels - each a warp's 16 rows held as MMA fragments in registers, weights streamed through
shared memory - so the wide intermediates never reach HBM: the triangle multiplication's input
side (LN, projection, gate, the output gate's logits; a and b written channel-major), its output
side (center norm, output projection, gated residual) around one cuBLAS batched contraction; the
pair transition (LN, both GEMMs, SwiGLU, residual); grid attention's input (LN, q/k/v/gate and the
pair bias in one pass, the column direction reading its rows transposed in place) and the column
direction's output projection; the single track's pair logits. The grid attention itself is a
FlashAttention-2 kernel on `mma.sync` (S, P, O in registers, cp.async double buffering, ldmatrix,
log2-domain scores) - ~85 TFLOP/s at 1044 tokens, see below. The MSA stack in f16 too. The small attention GEMMs a
token count that is not a multiple of 8 would put on cuBLAS's align-1 kernels - the MSA attention's weights x
values, the single track's scores and P V - take rows padded to 8 (and K with them, the padding zero): AF3 at 261
tokens with a 1024-row alignment, trunk 371.1 -> 367.0 ms; level at 68 and 510.

Diffusion: everything derived from the conditioning computed once per fold (atom pair
conditioning and pair logits, every block's adaptive-LayerNorm scales/shifts and zero-init gates,
the transformer's 24 pair-logit sets as f16 flash biases); the transformer's 144 conditioning
projections as two GEMMs per step with each block's LayerNorm scale folded into its weights
(folded on the device); the whole step replayed as a CUDA graph; the sampler on the device, its
Gaussians a counter-based hash computed where they are used; the atom blocks' keys and values
projected once per atom and gathered; a split-over-keys flash kernel for the transformer's few
blocks at small n, and 48-key tiles for its 48-wide heads (four blocks an SM rather than three: 261
tokens x 5 samples' diffusion 1202 -> 1154 ms); `--samples` batched through the whole denoiser.

Start-up: model.bin mapped and copied to the device in one transfer; every fused weight
concatenated on the device. A first fold is within 5-15% of a warm one.

## The pair track on e4m3 MMAs, on an FP8 card (2026-11-15)

On a card with FP8 tensor instructions (`fp8Tensor`: compute capability 8.9 on) three of the pair track's kernels run on
e4m3 MMAs - the forms AlphaFold 2's pass built (af2/README.md), now one source for both ports (`src/fp8kern.cuh`, each
port compiling it in a unit of its own: `af3/src/fp8pair.cu`, `af2/src/fp8pair.cu`; the host half `src/fp8host.cuh`):
the grid attention's LN + q/k/v/gate and pair-bias projection (`gridIn8K`, gridInK's form), the triangle multiplication's
LN + a/b projection + gate + gating linear (`triIn8K` without AlphaFold 2's biases), and the pair transition. The
LayerNorm'd pair rows e4m3 at x16 as A fragments of m16n8k32 MMAs, the weights e4m3 at a power-of-two scale and
K-contiguous, f32 accumulators scaled back, the f16 kernels' own epilogues. Measured on a Colab RTX PRO 6000 (sm_120) at
the page's settings (25 steps, 3 recycles), on af3-any-model's blob as the Colab worker fetches it, resident server, two
interleaved rounds against the tree before:

| | 68 tokens | 261 | 522 | 261 + 512-row MSA |
|---|---:|---:|---:|---:|
| before | 77-79 ms | 202-205 | 747-749 | 231-233 |
| the three forms, the transition all-e4m3 | 77-79 | 178-183 | 683-685 | 207-210 |
| the three forms, the transition hybrid | 77-79 | 180-182 | 696 | 209-211 |
| **the triangle input and the hybrid transition, the grid form off (shipped)** | 77-80 | **187-188** | **705** | **215-218** |

Per kernel at 522 tokens, of the 4-pass fold: the triangle input 88 -> 55 ms, the transition 72 -> 46 (all-e4m3), the
grid input 87 -> 74 (its epilogue - the flash layout, k and v e4m3 - is most of what is left, as AlphaFold 2 found).

🔴 **AND THE TRANSITION ALL IN e4m3 WAS 3x FURTHER FROM THE f16 TRUNK THAN EVERY OTHER FP8 FORM, AT ANY SCALE - WHICH
THE FOLD GATE COULD NOT SAY.** The gate's determined cases held under all three forms (5CAJ with its alignment 2.016 A
against 2.033 beside it, templated 0.482 / 0.486, 1BRS 0.533 / 0.548, the nucleic bonds identical) and the kitchen-sink
job moved 82.7 -> 75.0 pLDDT - but that case is CHAOTIC under these forms: switched on and off in every combination it
read 64 to 83, best with every form on at one scale and worst with one form alone at the same scale. What ranks the
forms is the trunk's own output: `--save-embeddings` under each arm against the all-f16 trunk (`--no-fp8`), the
final pair's relRMS (scratchpad af3bench/run_a6..a10):

| pair relRMS against f16 | 261 + MSA | kitchen sink | 522 |
|---|---:|---:|---:|
| the FP8 forms shipped before (flash8, the e4m3 contraction) | 2.0e-2 | 2.7e-2 | 4.4e-2 |
| + the triangle input e4m3 alone | 2.4e-2 | 3.3-4.5e-2 | 7-8e-2 |
| + the grid input e4m3 alone | 2.4e-2 | 1.0e-1 | 1.1e-1 |
| + the transition e4m3 alone, intermediate at x8 | 2.4e-1 | 1.8e-1 | 2.7e-1 |
| ... at x1/4, x1/16, x1/32 | 4.7e-2 | 0.8-1.0e-1 | 1.3-1.4e-1 |
| all three, the transition HYBRID (e4m3 first GEMM, f16 intermediate and second GEMM) | 4.6e-2 | 1.2e-1 | 1.3e-1 |
| **the triangle input and the hybrid transition (shipped)** | 4.5e-2 | 7.9e-2 | 1.4e-1 |

The x8 was saturation (a SwiGLU product ranges wider than a ReLU; 448 / 8 = 56); below it the floor is the
intermediate's three-bit mantissa feeding a second e4m3 GEMM, the same at every scale. So the transition ships as a
HYBRID: the wide first GEMM (two thirds of the work) on e4m3, the SwiGLU'd intermediate written f16 and the second GEMM
on f16 MMAs over W2 as stored (56 ms of the 522-token fold's kernels against the all-e4m3 kernel's 46 and the f16
kernel's 71) - AlphaFold 2's ReLU form keeps the all-e4m3 kernel it measured. The rows' scale moved nothing at 16, 4 or
1 (every form). Each form then costs about what the forms before it cost together, and they add: three forms are
2.3-3x the previous deviation. **The grid input form is built and not called**: of the three it is the largest
deviation at 522 tokens (1.1e-1 alone) for the smallest gain (87 -> 74 ms of a 750 ms fold, its flash-layout epilogue
being most of what is left, as AlphaFold 2 found) - `f8a::gridIn8` in fp8host.cuh, its call noted beside gridIn128 in
pairtrack.cuh. The gate under the shipped pair, on this card against the f16-MMA build beside it: 6MRR 0.613 A at pLDDT 87.6 against the A100 f16 build's 0.612 / 87.7, 5CAJ with its alignment 2.034 against 2.029, templated 0.484 / 0.487, 1BRS 0.532 / 0.552, the DNA and RNA bond figures identical, the glycan's ligand bonds 0.021 against 0.015 and the kitchen sink 81.3 against 79.8 - the two cases this card's FP8 forms move, and the kitchen sink is the chaotic one above. AlphaFold 2
on the shared header: its gate to the digit (6MRR 1.901, 5CAJ with its alignment 1.814, templated 0.212 / 0.272), and
2-4% faster on the same session (261 res 175 -> 170 ms, 522 604 -> 600, the alignment fold 620 -> 592) - the unit's
codegen moving the other way this time, which is the trap af2/README.md records, with the better sign.

### ...and the triangle's output gate e4m3 (2026-11-15)

On an FP8 card the e4m3 input kernel writes the output gate t2 e4m3 as well - an approximation (the sigmoid's argument
to three mantissa bits) that AlphaFold 2 and ESMFold2 already take - **in t2's own buffer**, which is twice the bytes an
e4m3 gate wants, so nothing is allocated beside it. The output kernel is at the memory and the gate is a third of what
it reads: on a Colab RTX PRO 6000 it goes **77 -> 65 ms** of a 522-token fold's kernels and the input kernel's write
half, the fold **706 -> 684 ms**; at 261 tokens, with or without an alignment, the pair is small enough that the kernel
is not at the wall and both read the same (187 / 216 ms). 🔴 A SECOND BUFFER COST WHAT THE GATE SAVED: allocated beside
t2 rather than inside it, the same change read 224.6 ms at 261 with an alignment against 216.0 - the extra scratch, and
a `MEM_GEN` bump with it, on every call. The gate's cases are its own f16 build's to the digit (6MRR 0.613 A / 87.59,
5CAJ with its alignment 2.034, templated 0.484 / 0.533).

## A small fold's time, and where the host is in it (2026-11-15)

At the page's settings a small fold is not the trunk's kernels: on the A100, 68 tokens in a cold process is 129 ms with
the trunk 74, the diffusion 39 (25 steps) and the confidence head 4, and `--profile` reads the GPU **63% busy** (90 ms
of kernels in 143); 261 tokens 83%. Host timers around each pair update (a scratch build) put the host INSIDE those calls
for 58 ms of the 74 ms trunk at 68 tokens, 210 us a block against 286 of GPU work, and named the costs: the first two
passes carry the one-time preparation (f16 mirrors, concatenated weights, cuBLASLt plans - 58 and 56 ms of host time a
pass at 261 tokens, 9 by the third), which a resident server pays once a process; and in every pass `cudaMemGetInfo`,
asked **867 times in a 68-token trunk** (15 ms of the 119 ms window under nsys) through `deviceMemInfo` for an answer
that had not changed. It is cached now, keyed on `MEM_GEN` as `roomFor` already was - every allocation path bumps it,
and `scratchFree`'s direct free now does too - so no decision changes. Measured on the resident server (bench, median of
three warm folds): 68 tokens 101.2 -> 100.4 ms, 261 360.5 -> 357.4, 522 1243 -> 1239, 261 with its alignment 404 -> 399:
a percent, which is what a warm server had left of it. What a warm small fold is bound by is the DIFFUSION: 25 steps of
~250 kernels each (the transformer's 24 blocks' GEMMs at M = 68, 5-9 us apiece) replayed as a graph at 96% busy - a
kernel-count floor, which only fusing the token transformer's blocks would move.

## The input, natively (cpp/featurise)

`af3-featurise` is `export-model.mjs --no-weights` in C++ - the page's own featuriser, every convention of every
family, written to the same `model.idx`/`model.bin`/`template.pdb` **byte for byte**: the job reader (both
dialects, every refusal in the page's words), CCD components (the RCSB through `~/.cache/localfold/ccd`, or the
job's `userCCD`), SMILES ligands (shared/chem's parser and distance-geometry conformer, with V8's own `Math` so
the conformer is the page's to the last bit), glycans, modified residues and bases, declared bonds, inline
alignments and A3Ms, the MMseqs2 search and its templates (`--search`, `--search-templates`: curl and gzip, no
library), templates (PDB or mmCIF, the page's alignment or the job's mapping) through every family's embedder,
OpenDDE's structural tokens, rf3's stereocentres and chai-1's ESM2 inputs. `tools/check-native-featuriser.py`
holds it to the JavaScript (171 cases over every family, AF3's own example jobs among them; `--network` for the
searches). `export-model.mjs` stays as that reference, and as the tool for the weights and the oracles.

```
../featurise/af3-featurise data-gol --no-weights --family=af3 --sequence=<SEQ> --ligands=GOL     # CCD codes
../featurise/af3-featurise data-sep --no-weights --family=af3 --sequence=<SEQ> --modify=SEP@3
../featurise/af3-featurise data-dna --no-weights --family=af3 --sequence=<SEQ>:GCGATCGC:GCGATCGC --kinds=protein,dna,dna
../featurise/af3-featurise data-smi --no-weights --family=af3 --sequence=<SEQ> --smiles='OCC(O)CO'
../featurise/af3-featurise data-ab --no-weights --family=af3 --sequence=<A>:<B> --a3m=a.a3m,b.a3m [--paired-a3m=pa.a3m,pb.a3m]
../featurise/af3-featurise data-job --no-weights --family=af3 --job=../fixtures/af3-jobs/kras_g12c_sotorasib.json
node bonds.mjs fold.pdb GOL        # bond lengths by class, ideals from the CCD
```

## Ligands, modified residues, nucleic acids

`--job` reads an AlphaFold 3 job JSON (either dialect) as the page's own reader does
(`web/job-json.js`, `web/entities.js`): chains and their kinds, CCD and SMILES ligands, modified
residues AND modified bases (a base's parent through its chain's alphabet and the component's CCD
parent), a ligand of several components as one chain (a glycan: `ccdCodes` [NAG, NAG, BMA, MAN,
MAN], a residue each), `bondedAtomPairs` (one direction, the job's, covalent - as AF3 lists and
codes them), every model seed (`--seeds`), the job's own templates - up to four a chain as AF3's
data pipeline writes them, chain i's k-th in slot k, with their `queryIndices`/`templateIndices`
mapping when given (a job asking for a template search wants `--search-templates`) - its `userCCD`
components (resolved before the RCSB) - and, unlike the page, the `unpairedMsa` / `pairedMsa`
AF3's data pipeline writes into the job, which become the alignment, an RNA chain's in RNA's
alphabet (5CAJ with 200 inline rows: 2.02 A, pLDDT 94.2). Each of these is exact against AF3's own
featurised batch (`tools/check-batch-fields.js`, targets dna-5cm, rna-mods, glycan, rna-msa,
prot-rna-msa). All fourteen of AF3's example jobs fold, its kitchen-sink `alphafold_input.json`
(every field the format has at once) included: ubiquitin, calmodulin + 4 Ca, KRAS G12C + covalent
sotorasib (SG-C25 1.53 A - bonded), ERK2 with two phosphorylations, streptavidin + SMILES biotin,
the TetR dimer on DNA (476 tokens), U1A on an RNA hairpin, methylated DNA (pLDDT 94.2), a modified
tRNA fragment, glycosylated RNase B (Asn34 ND2-C1 1.42 A).

The featuriser is the repository's own; the trunk adds the bond embedding (one column, bias-free).
The PDB is written through the page's own `toPdb` records (exported as `template.pdb`): chains,
HETATM ligands under their codes, modified residues, CONECT, per-atom pLDDT. 6MRR with each, bond
rms (A): GOL ligand **0.020**, SEP **0.051**, a DNA duplex's nucleic bonds **0.040**; protein
mainchain 0.033-0.034 throughout.

## Templates

`--template=<pdb or cif>:<chain>[@<query chain>]` (comma-separated, up to four slots) builds each
slot with the page's own `buildTemplate` and its geometry with the reference's `templateGeometry`;
the trunk adds the distogram, masks and unit vectors per real slot and counts the empty ones.
Parts joined by `+` share one slot, as AF3 puts each chain's k-th template in slot k
(`1brs.pdb:A@0+1brs.pdb:D@1`); that slot may speak across its chains (`--no-span-chains` masks it).

| target | no template | self-template |
|---|---|---|
| 5CAJ, single sequence | 21.75 A, pLDDT 29.2 | **0.139 A**, pLDDT 95.2 (WebGPU AF3 0.281) |
| 1BRS barnase-barstar, single sequence | 16.15 A complex, ipTM 0.07 | **0.493 A** merged slot, ipTM 0.94 (WebGPU AF3 0.475); per-chain slots 0.513 |

`score.py <pred> <ref> A,D` scores a complex: one superposition over all chains, each chain also
alone, residues paired by aligning the sequences (a numbering gap in the reference shifts nothing).

## Many inputs

`./cf-af3 --batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the
command's own input and fold flags apply to every line) in one process (`dir1,dir2,... --out=a.pdb,b.pdb`
underneath, each line featurised on a thread while the ones before it fold): the weights load once and every
fold after the first skips CUDA's start-up, the weight upload and the first fold's warm-up, and
each input folds as soon as its export lands - three folds in 2.4 s where three commands take 4.4.
Each input's outputs are byte-identical to folding it alone. A single fold starts the trunk
before the export too (`--wait-input`), so the CUDA context and the weight upload overlap it, and
returns once the outputs are written rather than after the driver has released the process's
device memory (`--detach-output`: a quarter second), and the weights go up through pinned buffers
filled by three threads (77 against 170 ms), and every weight's f16 copy is made in one launch, and a thread pays cuBLAS's first-GEMM cost (~70 ms) meanwhile:
6MRR is 1.00 s
a command, of which the fold is
0.64.

## A resident af3

`./cf-af3 --serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel and
cuBLAS plan warm (it writes `<dir>/model` and `<dir>/pid`; stop it with Ctrl-C or a signal). Each
`./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the server's model and hands it over as a
job (per-job `--samples`, `--steps`, `--recycles`, `--seed(s)`, the sampler's, `--af3-defaults`, `--recycle-tolerance`,
`--save-*`, `--chai-second-order`, `--motif`; `--out`, `--frames` and `--motif` made absolute; any other flag, and a
precision that is not the server's, refused by name), waits, prints the
server's output and exits with its status - 6MRR 0.46-0.52 s a command, against ~1.5 s starting both each time. The
outputs are byte-identical either way; it refuses a server that has stopped, nothing serving, or another model.

What a warm job costs around the fold, measured through python/localfold/worker.py (AF3, 5CAJ, its crystal as the
template, A100): 732 ms job to result, of which the trunk and the sampler were ~410. Two host costs grew as the
square of the length and are gone, byte-identical: the template's distogram crosses as each pair's one-hot BIN
(`template.k.distogramBin`) instead of 39 floats a pair - the export 1.15 -> 0.76 s and 181 -> 30 MiB at 1,020
tokens, its conversion, copy and write having been 0.63 s where the geometry is 0.16 - and the worker passes the
PAE and contact matrices through as the binary wrote them (`flat_matrix`, two-decimal text spliced into the
result line) instead of parsing, rounding and re-serialising 136,000 Python floats (95 of the 167 ms between the
last sampler step and the result). Now 580 ms.

...and the fused template embedder's columns (protenix2, boltz2, rf3) cross sparse - each row's nonzero (column,
value) pairs, `template.k.featuresIdx/Val/K` - scattered back on the device into the dense matrix the projection
reads, byte-identical (boltz2's 5CAJ fold compared against the dense path, file for file). Dense, every pass wrote
108-109 floats a pair, an empty slot's included, whose rows are all one row: protenix2's input at 1,020 tokens was
**864 MB with no template at all** (2.65 s of export) and 1,292 MB with one (4.93 s). Sparse, and an empty slot's
row taken from a two-token input and tiled: 38 MB / 0.50 s and 102 MB / 1.78 s; 54 -> 3 MB at 255 tokens.

## The gate

`python3 af3/gate.py` folds 6MRR from its sequence through all seven models, plus 5CAJ and
barnase-barstar with their crystals as templates, scores each against the deposited structure and
holds RMSD and mean pLDDT to `gate-baseline.json` (0.05 A, 0.5 points; `--write` re-records,
`--only=` takes models or case names). Run it after any kernel change; it takes about three
minutes. The baseline is this A100's, on the published int5 bundles (the float32 ones gave
af3-6mrr 0.515 A / 87.57 where int5 gives 0.550 / 87.39; the kitchen sink 79.04 against 73.47).

## Other AF3-lineage models

`--model=<name>` on `fold` (or `--bundle=` on the exporter, `--oracle-model=<name>` for its own
oracles) folds the other checkpoints the page offers, through the same dialect flags:

| model | against its own af3-any-model oracles | 6MRR from its sequence | 5CAJ + its crystal |
|---|---|---|---|
| OpenBind-0 | trunk_out_pair 5.4e-7, PAE 4.2e-6 | 1.71 A | |
| protenix2 | trunk_out_pair 1.0e-6, denoise 1.5e-6, PAE 2.4e-7 | 0.453 A | 0.136 A |
| IntelliFold-2 (int5 bundle) | trunk_out_pair 4.5e-2 (the quantisation; z_after_msa 9.1e-3) | 1.551 A | 0.296 A |
| RoseTTAFold3 (int5 bundle) | trunk_out_pair 4.85e-2 (WebGPU on the same bundle 4.90e-2) | 1.621 A, bonds 0.050 A | |
| boltz2 | trunk_out_pair 4.5e-7, PAE 4.5e-7; denoise 2.5e-2 (see below) | 0.460 A (0.466 on its reference batch; WebGPU 0.507) | 0.347 A |
| OpenDDE | trunk_out_pair 9.6e-7, expander 5.2e-9, refiner 1.8e-7, denoise 1.1e-6, PAE 1.8e-6 | 1.499 A at the page's 16 steps (WebGPU 1.501); its reference batch 0.679 (0.485 at 200) | 0.127 A |

Ported for them: the padded single conditioning, per-block atom pair norm, chained atom
LayerNorms, split pair conditioning, per-block atom masking, the fused template embedder (passes
built by the exporter as the page's trunk builds them - empty-slot gap, coverage weights, outer
residual, rf3's one averaged pass), protenix2's confidence head (raw-distance term, normalised
single, PDE symmetrised before its projection), head width 64; for rf3 the pre-trunk query, q/k
LayerNorms in the transformer and the atom blocks, the no-residual block wiring, 35-wide MSA
features, biased outer-product projections, the chirality gradient term, and its confidence head
(whole-tensor masked norms, the CA distogram); for boltz2 the up-gated conditioned transitions,
its 384-wide target_feat (the atom encoder plus six summed projections), the bond-order and
contact-conditioning z-init terms, the MSA update before the outer product and the pre-MSA pair
added back, the re-embedding confidence head with split intra/inter-chain heads and no head
LayerNorms, and its own EDM constants; for OpenDDE its second token space - the expander (49
role-pair projections, one GEMM per matrix over the pairs sorted by it), the four-block refiner
with the expander's bias on every single-attention head, the diffusion on the structural batch
(the exporter writes it as `sbatch.*` and `af3` swaps it in for `batch.*` after the trunk), and
its own confidence head, mapped back onto residues through the layout's gathers.

boltz2's denoise reads 2.5e-2 because its token transformer amplifies its input ~2.2e4x: the seams
before it are 1.2e-6 (`transformer.act`), and the transformer fed the oracle's own input reads
9.4e-4 (measured with `--oracle-tx-input`, since removed in 6809482; the WebGPU f32 path's whole step is 3.5e-3). The seams are compared
whenever a stage oracle (`oracle-dumps/af3-oracle-stages-<model>.json`) was exported.

With `--unread` (removed in 6809482), after a first fold `af3` listed every weight family it never read; for these models the list was
only what should be there (heads not computed, alternative per-block forms, absent bonds and
template geometry) - rf3's atom-block q/k norms and chirality term were found by it.

## On a T4 (Turing, sm_75)

Profiled on a Colab T4 (2026-10-03), a 262-token fold at the page's settings is 4.0 s against 0.57 on the
A100, 91% trunk; 524 tokens, 18 s. The T4 has no `cp.async` and 64 KB of shared memory a block, and the
grid attention's flash kernel, written for Ampere, ran at **3.5-6 TFLOP/s** there: its "async" copies
become synchronous loads that stall each warp before every tile, and its two stages (39 KB at D 32) let
one block an SM. `flashGridHalf<..., REG = true>` - taken on any device before Ampere
(`--flash-reg=0|1` measured either form anywhere, until 6809482 removed it) - stages the next tile in registers while
this one computes and stores it into a single buffer, three blocks an SM: **2.64 -> 1.23 ms at 262
tokens, 11.9 -> 8.2 at 524**, every output identical (`--bench-grid` compares the two forms, masked and
not: 0 of 8,786,432 differ), whole folds 3.99 -> 3.73 s and 18.1 -> 17.2. On the A100 it would be 0.245
against 0.184 ms, so Ampere keeps `cp.async`.

AF2's strided copy of the kernel (af2/src/flash2.cuh) takes the same form there. Its fold with 512
alignment rows at 262 residues moved only 3% (12.25 -> 11.84 s, identical), and the profile says why: the
two flash kernels fell 2.91 -> 1.99 and 2.39 -> 1.69 s while cuBLAS's GEMMs ROSE 2.21 -> 2.94 - **the T4 is
power-capped (70 W)**, so a kernel that keeps the card busier lowers the clock for everything else. On a
T4 what pays is less work, not better-overlapped work.

Tried on the T4 and not taken: more blocks an SM for that kernel (`__launch_bounds__` minimums of 4-8,
32-key tiles, 2-warp blocks: every one slower - it is not short of warps), its prefetch loads pinned in
place with volatile asm (no change), and the grid attention unfused (`LOCALFOLD_UNFUSED=grid`; also
`triangle`, `transition` - arm removed in 40aeaf6): level at 262 tokens, 4% slower at 524. The T4 drifts up to 7% between repeats
of one arm (it throttles to ~1 GHz under load), so interleave arms there.


### The FP8 campaign's gain on a T4, which runs none of it (2026-11-14)

The pair track's e4m3 kernels are gated on `fp8Tensor()` (cc >= 8.9), so Turing takes only the ungated remainder: the
`deviceMemInfo` cache (above), and nvcc's codegen of the neighbouring kernels shifted by compiling `fp8kern.cuh` in
`src/fp8pair.cu`, a translation unit of its own. d7c589f against HEAD, both trees built and benched in ONE Colab T4
session with the arms interleaved, three folds an arm, median of the repeats: **68 tokens 342.1 -> 336.1 ms (the trunk
207.7 -> 203.7), 261 tokens 2462.4 -> 2353.2 (-4.4%, the trunk 2113.8 -> 2017.2)**. At 261 the arms do not overlap
(2467 / 2457 / 2467 against 2354 / 2347 / 2359); at 68 the margin is inside this card's drift, which the section above
measures at up to 7% between repeats of one arm.

🔴 **AND THE FIRST ATTEMPT RETURNED NOTHING FOR HOURS BECAUSE A LOST SESSION IS NOT A FAILED ONE.** The free-tier T4
was reclaimed mid-build; `colab exec` then answered 404, the watcher sent that to `/dev/null`, and it matched neither
the done pattern nor the failure pattern - so it polled in silence until it was stopped by hand. A poller must treat
"the session is gone" as its own outcome, and print a line every tick so a death has a time on it. Six builds of three
ports take about 31 minutes on that VM's two vCPUs, which is most of such a run; building the binaries on a faster box
and shipping them in does NOT substitute, because this box's CUDA 12.2 and Colab's 13 compile these kernels
differently and the codegen is the thing being measured.

## On an L4 (Ada, sm_89, 99 KB of shared memory a block)

Profiled on a Colab L4 (2026-10-03): a 262-token AF3 fold was 2.03 s, and the triangle multiplications
were 53% of its trunk - the fused triangle's output kernel needs 104-139 KB at 8 warps, so the L4 ran the
whole 128-channel lineage on the UNFUSED triangle (its gate, add and norm passes 31% of the fold). The
output kernel now takes 4 warps where 8 do not fit (71 KB): **1.98 -> 1.54 s a fold on the L4**, the A100
byte-identical (8 warps fit there). And the flash kernel's 64-key tiles were the wrong size on both cards:
48-key tiles (smaller stages, more blocks an SM) are 0.566 against 0.747 ms on the L4 at 262 tokens, and
on the A100 1.036 against 1.211 at 524, 7.23 against 7.80 at 1044, level at 262 - AF3's trunk at 1048
tokens 8.11 -> 7.87 s. The T4's register-staged form keeps 64 (48 is slower there).

## Kernels the three ports share

af2 and ef2 include this directory's headers, and where two ports had written the same kernel
it now lives here once:

| kernel | was | now |
|---|---|---|
| the fused triangle multiplication (`triInK`, `triOutPK`) | AF3 only; AF2 had its own unfused path | AF2's 128-channel triangle too (a `BIAS` option, its weights re-laid once): 5% of an AF2 fold with an alignment |
| the fused transition (`fusedTransitionK`) | AF3 only | AF2's pair transition too (a `RELU` form with biases) |
| the 256-channel fused kernels (`fused256.cuh`) | ESMFold2 only | protenix2 too: 6.4% (A100), 20% (L4) |
| the flash grid attention (`flashGridHalf`) | AF2 had a 200-line copy with strides (`flashStrided`) | one kernel, a `STRIDED` form - AF3's dense form unchanged |
| the outer product mean's permute and residual | both ports | shared; AF3 takes AF2's 16-byte permute (9.9 -> 3.3 ms) |
| eight element-wise kernels (`elementwise.cuh`) | a copy in each port | once |

On a Colab L4, this round against the commit before it (684a04f), two interleaved rounds at 262 tokens: AF2
with 512 alignment rows 6.76 / 7.11 -> 6.44 / 6.68 s (5-6%: the fused triangle and transition reach it
there), ESMFold2's trunk 1067 / 1089 -> 1052 / 1074 ms and 4271 / 4351 -> 4206 / 4299 at 524, AF3 and
protenix2 level within the card's ~3% drift.

In every case the side that already ran the shared kernel is byte-identical. Measured and left as they are:
AF3's LayerNorm against the vectorised `layerNormVK` (both ~1.2 TB/s, already bandwidth-bound, and AF3's
uses AF3's own variance formula), and ESMFold2's float32 token attention against the f16 flash kernel (its
sampler is 76 ms at 262 tokens and 101 at 524, so the T^2 attention is not what it spends). And the grid flash
attention reading its pair bias straight from global into the score registers instead of staging it (the
staged bias tile is as large as K and V together, and a head's bias is one n x n shared by every row, so it
is hot in L2): bit-identical, half the shared memory a stage, and **about twice as slow** - 0.182 -> 0.374 ms
at 262 tokens, 1.032 -> 2.062 at 524, 7.23 -> 17.1 at 1044 (`--bench-grid`, 4 warps, 48-key tiles; 64-key
tiles and 8 warps recover some and still lose). The loads land in the scores' dependency chain, where the
staged copy is hidden behind cp.async; occupancy was not what this kernel lacked.

## The wider pair tracks

protenix2 (256 channels), OpenDDE (384) and IntelliFold-2 (512) are 2.4x, 4x and 5.2x AlphaFold 3's trunk
at 262 tokens - no more than their widths predict (attention heads 8, 12 and 8 x 64 against 4; projections
by the width squared) - but their unfused path spends about a third of it in LayerNorm, gate, SwiGLU and
add passes. ESMFold2's port already had fused kernels for a 256-channel track that stream their weights
in narrow steps (two blocks an SM where af3's 128-channel ones would need 255 registers); they now
live in src/fused256.cuh and protenix2 takes them from 80 tokens - triangle in, the f16 contraction,
triangle out, and the transition's widening ahead of cuBLAS's second GEMM: **trunk 1259 -> 1180 ms (6.4%)
at 262 tokens**, templated 5CAJ 0.191 A either way (`test:native` holds it). At 384 and 512 channels the
same kernels fit one block an SM and LOSE (2160 against 1925 ms, 3360 against 2821), so those stay unfused.
On an L4 they pay more than on the A100, at one block an SM: protenix2's trunk **5.13 -> 4.12 s** at 262
tokens, ESMFold2's (whose they were) 1.60 -> 1.07.

The triangle-out kernel of the set was latency-bound (Nsight Compute: 12.5% occupancy, tensor pipes 8% busy,
the warps waiting on global loads) - its float tile of the product, 66.5 KB, fitted two 4-warp blocks an
SM. It holds the product in bf16 now (AF3's own activation precision) and takes the output weights 16
columns a stage: 34 KB, four blocks (the registers' limit), and its load loop keeps 32 loads in flight
rather than 8. ESMFold2's trunk 326.8 -> 313.1 ms at 262 tokens and 1114 -> 1036 at 524; 5CAJ 2.100 ->
2.101 A (ESMFold2) and 0.190 -> 0.191 (protenix2 templated); The float tile was `LOCALFOLD_TRIOUT_F32=1` (arm removed in 40aeaf6).

The triangle-out kernel's centre norm read its scale and offset from global memory a float at a time -
128 scalar loads a thread a tile, four times the loads of the residual and gate it exists to stream, and
Nsight Compute's top stall (lg_throttle) on a persistent kernel holding one block an SM. Read once into
shared memory: `--bench-tri` 0.1185 -> 0.1089 ms at 261 tokens and 1.416 -> 1.326 at 1044, byte-identical,
and at 1044 the kernel now moves ~1.27 TB/s of its 1.55 - memory-bound, so what is left there is bytes.
The input kernel's LayerNorm keeps its lane's scale and offset in registers for all its rows (2% of
`triInK` at 261, flat at 1044; at 1044 it runs ~117 TFLOP/s beside ~0.9 TB/s). A warm templated 5CAJ
fold's trunk 320.4 -> 314.5 ms, the PDB byte-identical.

The unfused grid attention (every pair width but 128: Chai-1, protenix2, OpenDDE, IntelliFold-2) wrote its
column direction's output projection to a float temporary and added it into the pair TRANSPOSED in a
pass of its own (`addGridK`, 150 us a call at 255 tokens). A strided-batched GEMM adds it there itself
(attention row r's token j is pair (j, r): ldc = n*C, a block stride of C, beta = 1), and Chai-1's
parallel block, whose ending-node residual is untransposed, takes an ordinary beta = 1 GEMM. Warm folds
at 255 tokens, byte-identical: Chai-1's trunk 573.7 -> 557.0 ms, protenix2's 798 -> 778, OpenDDE's 1654
-> 1623. `LOCALFOLD_GRID_STRIDED=0` was the gathered-and-scattered arm (removed in 40aeaf6). The same trick on the INPUT side
(reading the normed pair transposed in place, no gather) loses: 41.6 against 35 ms for the gather and
one GEMM.

The same path's LayerNorm and pair-bias projection are one kernel at 256, 384 and 512 channels
(`lnNormHeadsK`): the pair normed with `layerNormK`'s own arithmetic (so the normed pair is byte-identical)
into global memory and shared memory, then projected on the tensor cores to 16 padded heads. cuBLAS had
taken the few-column projection as a 16x16 WMMA kernel re-reading the whole normed pair (11.7 ms of a
Chai-1 fold). Trunks at 255 tokens: Chai-1 556.9 -> 547.9 ms, protenix2 777.7 -> 766.0, OpenDDE 1622 ->
1604, every PDB byte-identical; `LOCALFOLD_LN_NORM_HEADS=0` was the old pair of kernels (arm removed in 40aeaf6). It is slower than
the plain norm it absorbs (88 against 83 us a call - four 4-warp blocks an SM where the norm runs full),
so it pays only the GEMM's difference: eight rows in flight a warp took it from 102 us, sixteen and eight
warps no further.

In the column direction the same kernel writes the normed pair TRANSPOSED (row (i, j) at (j, i)), which is the
layout the gather pass then produced - so the gather and one full read and write of the normed plane are gone
(2026-10-07). Warm trunks at 261 tokens, byte-identical: OpenDDE 1413.9 -> 1403.9 ms, IntelliFold-2 2241.5/2249.0
-> 2232.2/2239.4; `LOCALFOLD_GRID_NORM_T=0` was the gathered arm (removed in 40aeaf6). The rest of item "a fused 384/512 grid input"
is NOT worth a kernel: the q/k/v/gate GEMM must read the normed plane either way, and cuBLAS already takes it
at full rate - an LN-prologue GEMM (triingemm.cuh's main loop) would re-implement the same GEMM.

At 384 channels (OpenDDE) the unfused triangle's projection and the unfused transition run every row in one
pass where the card has the room (`roomFor`, 0.2 and 0.6 GB at 255 tokens), and the triangle's gate reads
each channel's two halves in one load: `triGateK` 156.6 -> 140.8 ms a fold, the trunk 1600 -> ~1560 ms,
atoms identical. Chunks small enough for L2 to hold the transition's widening (1-8k rows) LOSE, 397-615
against 370 ms - the GEMMs shrink faster than the elementwise passes speed up.

Both triangle input kernels (`triInK` at 128 channels, `triIn256K` for ESMFold2 and protenix2) take the
gating linear TWO tiles a step, one in each weight stage - the second stage idled in those steps, and
Nsight Compute had `triIn256K` waiting on its MMA chains (stall_wait 25%, the HMMAs accumulating into one
register back to back): twice the independent chains and half the steps. Byte-identical:
`--bench-tri` `triInK` 0.1205 -> 0.1134 ms at 261 tokens, 1.514 -> 1.403 at 1044; `triIn256K` 68.6 ->
64.2 ms over an ESMFold2 5CAJ fold. And `triangleOutK` stages its centre norm's scale and offset in shared
memory (2 KB; four blocks an SM still fit): 0.2414 -> 0.2353 ms at 261, 3.204 -> 3.095 at 1044, exact.

A cold start (the first fold after a model is chosen) was mostly PINNING, not reading: `bundleUp` read each
shard into one of two shard-sized pinned buffers, and on this A100 host 2 x 256 MB of `cudaHostAlloc` is
0.4 s to allocate and 0.16 to free, per bundle - where reading AF3's 367 MB from the page cache is 0.04. A
ring of four 4 MB pinned pieces, kept for the process, now feeds each shard's device buffer (resident codes
copied from it device to device). Byte-identical; whole cold runs at 255 tokens: AF3 1.72 -> 1.20 s,
Chai-1 (two bundles, ESM2 3B's among them) 2.84 -> 1.67, ESMFold2 (16 MB shards, so it pinned little)
1.10 -> 1.05. A first try at four 16 MB pieces made ESMFold2 0.1 s SLOWER: it pinned more than before.

`triangleOutK` (the 256-channel triangle output: ESMFold2, protenix2) loads each chunk's residual and gate
before the chunk's MMAs rather than after them - Nsight Compute had long scoreboard at 39% of its stalls,
on those loads: `--bench-tri` 0.2357 -> 0.2138 ms at 261 tokens, 3.095 -> 2.906 at 1044, byte-identical.
(Issuing them at the very top of the iteration, ahead of the stage wait, is level.)

On a T4 (64 KB of shared memory a block) the 128-channel triangle ran unfused - a LayerNorm, the
projection GEMM, the gate pass, the contraction, a centre norm, two GEMMs and the gated add - because the
fused output kernel holds the whole 128 x 128 weight (71 KB). It takes `fused256.cuh`'s two kernels now,
instantiated at 128 channels, which stream that weight 16 columns a stage (~35 KB), with the contraction in
f16 into f32 where the device has no bf16 MMA (`bf16Tensor`). Measured on a Colab T4, boltz2 at 255 tokens,
arms interleaved: the trunk 3.38-3.51 -> 3.02-3.08 s, a fold ~3.95 -> ~3.55 s (pLDDT 32.04 -> 32.05: other
kernels, not other arithmetic in kind). Rehearsed here under `--smem-limit=65536 --no-tri-bf16` (both removed in 6809482),
where the trunk is 425.7 -> 331.6 ms. The A100 and an L4, where the 128-channel kernels fit, are unchanged.
The 256-channel triangle (Chai-1, protenix2) takes the same kernels on a T4 too, its input kernel at 4 warps
where 8 do not fit (byte-identical per row; the stages then outgrow the rows, so the launch sizes the larger).
Rehearsed here it looked like 15% (protenix2's trunk 977.7 -> 832.2 ms, Chai-1's 682.7 -> 580.8); ON A REAL
T4 it is 1.5-2.5% (protenix2 at 255 tokens, interleaved: 6960 -> 6857 and 7538 -> 7352 ms, the card drifting
8% between rounds). The rehearsal caps shared memory, not a T4's arithmetic or its f16-into-f32 contraction:
read a T4 number off a T4.
On a T4 at 256 channels the input kernel ran 4 warps holding a whole SM (its rows and stages, 34 KB, of 64);
it now runs 16 warps that LayerNorm their rows 32 at a time into a buffer of their own (`XROUNDS`), each
round's warps taking their fragments before the next - one round's rows beside the stages, 57 KB, every row
normed by the same arithmetic. Byte-identical; on a Colab T4 protenix2's input kernel 1768 -> 1477 ms over a
fold. NOT occupancy-bound after all: the whole fold moves less than the card's thermal drift, and at 128
channels against the 8-warp form it is 428 -> 420 - so it is taken only where 8 warps do not fit.
Re-measured 2026-10-18 on a Colab T4 (AF3, 5CAJ 261 tokens, profiles alternating, each kernel read against the
unchanged fused transition because the card drifts 10% within a round): at 128 channels the rounded form is
1.169x -> 1.060x the transition's time, about 9% of the kernel, PDB byte-identical - so a T4 takes it at 128 too.
The two-tile form (`TRIIN_TWO_TILES`, four warps of 32 rows) is 1.30x there. In the same round two more T4 forms:
`gridOutK` streams its 128 x 128 weight a quarter of K at a time (9 KB where it held 35, two blocks an SM where it
held one: 272 -> 219 ms over a fold's 416 calls), and `gridInK` takes 8 warps at 32-column weight stages (61 KB)
where 64-column ones (78 KB) did not fit and left 4 - 1.189x -> 1.140x the transition's time (16-column stages were
slower). Nsight Compute runs on a Colab VM as root (`/usr/local/cuda/bin/ncu`); the T4 flash kernel's stalls there
are the two barriers a key tile (16%), the stores waiting on the register-staged tile, and spills at 168 registers.
`gridOutK`'s next quarter is loaded into registers during this quarter's MMAs and stored after them (cp.async is a
load and a store there, so each copy had stalled every warp between two barriers): 65.6 -> 57.8 per thousand of the
untouched kernels' time over boltz2's 5CAJ fold, the fold 0.8%, byte-identical. 🔴 Its `if constexpr (WQ == 1)` over
the whole-weight loop is BRACED: CUDA 12.2 here compiled it unbraced as though the X tile's loop were inside it too,
so the A100's rehearsal of this path (`--emulate-cc=75`, since removed) never loaded X and the confidence pTM came out NaN;
CUDA 13 on the T4 compiled it as written.
ESMFold2 on a T4 ran its whole 256-channel pair track UNFUSED: `fused256Fits` asked all three of the
8-warp kernels to fit, and none does in 64 KB. It now takes their T4 forms - the rounded input kernel, the
output kernel's bf16 tile, and `transitionUpK` in rounds with 16-column stages (`transitionUpK<256, 16, 16,
8>`, ~49 KB) - with its contraction in f16 where there is no bf16 MMA. Colab T4, 5CAJ: the trunk 2367/2385 ->
1622/1647 ms (-31%), and under `--smem-limit=65536` (since removed) here it was byte-identical to the A100's fold. The
same transition form for the AF3 lineage measured level there (protenix2's 1083 ms against ~1100 for its
LN, GEMM and SwiGLU passes) and is not taken.
AlphaFold 2 on a T4 ran its triangle unfused for the same reason. `triIn256K` and `triangleOutK` take AF2's
biases now (`BIAS`), and at 128 channels with AF2's f32 product the output kernel keeps a float tile (~34 KB):
the bf16 tile read the update 2e-3 off AF2's own kernels, the float tile is within its f16 operands' rounding.
Colab T4, 5CAJ with 512 + 1024 alignment rows, interleaved: 11027/11284/11770 -> 10640/11021/11475 ms
(-3%), pLDDT and pTM unchanged.




A T4 has no `cp.async`, so `cpAsync16` there is a load and a store - and every streaming kernel's "issue the
next stage, then compute this one" blocked on the issue: a memory round trip a step, exposed. The four that
run on a T4 (`triIn256K`, `triangleOutK`, `fusedTransitionK`, `gridInK`) now hold the next stage in registers
across the step (`RegStage`, `LF_REG_STAGES`: loaded before the MMAs, stored into the idle stage after them,
the barrier that opens the next step publishing it). Byte-identical on the T4 and, through a compute_75 PTX
build, here. Colab T4, 255 tokens, interleaved: boltz2's trunk 2889/2937 -> 2689/2727 ms (-7%), protenix2's
6349/6536 -> 6149/6489 (-1 to -3%: its 256-channel input kernel at 4 warps is bound elsewhere). The same
sm_75 code JIT-compiled on the A100 is 16% faster for boltz2 - the A100's own sm_80 path is unchanged.

A T4's unmasked 32-wide grid attention - AF2's MSA row and column attention, the AF3 lineage's pair track -
runs `flashGrid2R` in a ONE-stage form: its two query tiles a warp (each K/V fragment feeding both) at the
footprint of the register-staged kernel it replaces (~19.5 KB: three 4-warp blocks an SM), the next key tile
held in registers across the compute and stored between two barriers. The two-stage form was slower there
(one block an SM; below). Nsight Compute on the T4 had the old kernel latency-bound - 0.27 instructions a
scheduler a cycle, 37.5% occupancy. Colab T4: AF2 5CAJ 10806/11156 -> 10336/10754 ms (its flash kernels
3682 -> 3266), boltz2's trunk 2815/2867 -> 2775/2813; 64-key tiles no better. Byte-identical to the A100's
two-stage kernel (it is the same arithmetic), and AF2's column attention no longer builds a zero bias for it.
`LOCALFOLD_FLASH_2R1=0` was the old kernel (arm removed in 40aeaf6).

...and its biased form in 32-key tiles (the bias-free form keeps 48): `--bench-grid` on a Colab T4, against 48 for
both, 0.79 / 0.83 / 0.93 the time at 261 / 512 / 1,024 tokens, bias-free level. Over a fold, against the kernels
it leaves alone (a T4's clock wanders 5-10% run to run): AF2 5CAJ's biased flash -11% (1.7% of the fold), boltz2's
trunk 2%. 16-key tiles, four warps of one query tile, and a two-stage register-staged form (two shared stages, the
next tile through registers, one barrier a tile - byte-identical to this one at 48 keys) each won at one length and
lost at another. 0.004 A (AF2) and 0.007 A (boltz2) from the 48-key folds. `LOCALFOLD_FLASH_2R1=48` was the old tile (arm removed in 40aeaf6).

The pairformer's pair in bf16 (AlphaFold 3's own activation precision), phase one: where every update a stack
runs has a bf16 form (`pairBf16Ok`: the 128-channel fused triangle - or the T4's streaming one - the fused grid
attention and the fused transition), the trunk converts its pair to bf16 before the 48 blocks and back after, and
those kernels take a pair element type (`PT`, `PAIR16`, `WITH_PAIR_T`); every path without one calls `needF32Pair`
and refuses rather than misread. The row-direction grid output's GEMM writes f16 and one pass adds it (cuBLAS has
no f16-in, bf16-out GEMM; `gridOutK` there was slower on a T4). AF3 at 255 tokens on the A100: trunk 312.4 ->
302.5 ms (-3.2%); boltz2 on a Colab T4 2566/2597/2628 -> 2498/2523/2560 (-2.7%). The gate's AF3 RMSDs move
in the third decimal (0.552 -> 0.553, 0.168 -> 0.170, 0.541 -> 0.536). `LOCALFOLD_PAIR_F32=1` kept the f32
pair (arm removed in 40aeaf6: `--exact` is the f32 path). Phase two holds it in bf16 for the whole trunk (`usePair16`, `pair16Eligible`): `t.pair` and the recycled
pair are allocated at half the bytes, the embedder, the template stack's boundary, the MSA stack (outer product,
attention's pair LayerNorm, its pair updates), boltz2's pre-MSA add and the distogram read and write it in bf16
(`layerNormPairRows`, `linearIntoPair`, `WITH_PT`), and it converts to f32 once when the trunk is done, for the
heads, the sampler and the confidence head. The big-input paths take it too now (the blocked triangle's two pair
kernels, in-place recycling, the chunked grid and single-track offsets, the pair parked at its own size). Measured
for the ceiling by holding the card from a second process (with the since-removed `--no-fold-fits`), 1530 tokens: bf16 and f32
both fold with 7.75 GB free and both fail at 7.5 - 🔴 THE MEMORY CEILING DID NOT MOVE, because what binds there is
the template stack, which runs with the trunk's pair parked in host memory (its own 64-channel f32 activation and
unfused triangle buffers); raising it means shrinking that stack. (Its bf16 chunk held into the next pass's
template stack first made bf16 WORSE - 7.75 failed - until it was given back.) What it does do under pressure: the
trunk 29.9 -> 24.3 s at 7.75 GB free (-18%); 3% where memory is plentiful. Then the template stack itself was
shrunk: near the card's limit (`TIGHT_STACK`) its triangles take the blocked form, `pairUpdates(..., releaseBetween)`
hands each update's scratch back before the next (`tri.`/`trib.`, `grid.`, `tr.`), and the embedder's
`emb.prevln`/`emb.prevproj` and the bf16 chunks go before the stack starts. 1530 tokens now folds with **7.0 GB free in
f32 and 6.5 in bf16** (was 7.75 both); f32 fails at 6.5 in `trib.t2`, and at 6.0 both fail in the blocked triangle
(`trib.prod`/`trib.t2`), the next thing to shrink. On a simulated T4 (14.6 GiB, the since-removed `--smem-limit`) the template
stack is not what binds: 3570 tokens folds in bf16 (trunk 262 s, before and after) and f32 runs out in `trib.a`;
4080 fails in `trib.prod` either way. RMSDs on all three gates unchanged. Then three more releases on a card short of
room: the target_feat atom encoder's buffers (`targetFeat.encoder.`, `enc.`, `apl.`, ~0.5 GB at 1530 tokens - nothing
reads them once target_feat is built) before the trunk, each pair update's scratch between updates in the MSA stack and
the pairformer too (`releaseBetween`), and the conditioning's chunk buffers before the diffusion's encoder and decoder
prepare (they ran out beside `enc.tp` and `dt.pn16`). 1530 tokens now folds with **6.0 GB free in both** (bf16 trunk
29.8 s, f32 35.5 s); at 5.5 the sampler's own step buffers (`dt.flat`) are what is short. 🔴 THE PROTOTYPE PROMISED 5% AND 14% - it moved the right bytes through garbage values and kept the row
output on cuBLAS, which only garbage allows; the kernels are partly latency-bound, so halving their bytes is
~15% of each, not half.

...and the wider tracks too - protenix2's 256 channels, OpenDDE's 384, IntelliFold-2's 512 (`pairBf16Ok`), on Ampere
and later and not on a card short of room: the streaming triangle and the unfused one (`lnPairRows`, a typed
`gatedAddK`), the 256-channel transition (`transitionUpK` on a bf16 pair, writing its gated rows in bf16 so the
second GEMM runs bf16 throughout and accumulates straight into the pair - `Wbf`, a weight's bf16 copy) and the
unfused one, the unfused grid attention (`lnNormHeadsK`, the row output through an f16 product and
`addHalfToBf16K`, the column output through a typed `addGridK`), and the single track's unfused pair logits. A100 at
261 tokens: protenix2's trunk **749.5 -> 712.2 ms (-5.0%)**, OpenDDE's **1566 -> 1510 (-3.6%)**; the gate's rows move
in the third decimal and OpenDDE's 6MRR 1.08 -> 0.949 A, inside its seed band. What is left of the bytes it saves
goes to the add passes where cuBLAS cannot write a bf16 pair from f16 operands (41 ms of protenix2's 805). 🔴 ON A
COLAB T4 IT IS LEVEL OR SLOWER (protenix2's trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 ->
14603/14694), so it is off below sm_80; the 128-channel track keeps it there (boltz2 -2.7%).

...and the streaming triangle (`triIn256K`, `triangleOutK`) at 384 and 512 channels too, where OpenDDE and
IntelliFold-2 ran the unfused one - the LayerNorm, a [C, 4C] GEMM, the gate, the centre norm, two more GEMMs and a
gated add. The kernels were written for any width and taken only at 256; 384 spills nothing that matters (255
registers, 60 bytes, the 8-warp input form, ~100 KB) and 512 spills more and still wins. A100 at 261 tokens with a
1024-row alignment: OpenDDE's trunk **1688 -> 1544 ms (-8.5%)** (1507 -> 1339 single-sequence), IntelliFold-2's
**2649 -> 2453 (-7.4%)**; 5CAJ's CA RMSD the same to the third decimal on three seeds either way (1.775 / 1.896 /
1.836 A), IntelliFold-2's 2.057 against 2.055. On a Colab T4, which takes OpenDDE's in its 4-warp form (512's does
not fit 64 KB there): trunk 10787/11288/11676 -> 10404/10874/11414 ms. `LOCALFOLD_NO_WIDER=1` kept the unfused
triangle (arm removed in 40aeaf6). 🔴 THE GATE CANNOT SEE IT: OpenDDE's case is 6MRR, 68 tokens, under the streaming triangle's 80.
And the 256-channel fused transition (`transitionUpK`) at those widths too, which an older measurement had losing
(262 tokens, the triangle and transition together: 2160 against 1925 ms, 3360 against 2821 - the kernels have
changed since): OpenDDE's trunk **1529 -> 1477 ms**, IntelliFold-2's **2455 -> 2327**, on top of the triangle, RMSDs
within 0.005 A on two seeds each. ~100 KB a block at 8 warps, so a T4 keeps the unfused one; `LOCALFOLD_NO_WIDER=1`
restored both (arm removed in 40aeaf6). The triangle's input kernel takes 4 warps past 256 channels, where 8 warps' rows are one block an
SM (byte-identical; OpenDDE 1476 -> 1449 ms, IntelliFold-2 2323 -> 2301, level at 256). OpenDDE's trunk from 1688 to
~1450 ms and IntelliFold-2's from 2649 to ~2300 in all (-14%, -13%).

...and Chai-1, the last 256-channel model on an f32 pair: its parallel pair block keeps the block's input at the
pair's own width (`par.base`, which the single track must ask for at that same size or it is reallocated and
lost), its untransposed column residual goes through the f16 product and add, and its first pass's z_init
recycle and relative encoding take the bf16 pair. Trunk **535.3 -> 496.4 ms (-7.3%)** at 255 tokens; the gate's
three Chai-1 rows move in the third decimal.

**A new kernel for the wide triangle's input side** (`triingemm.cuh`, 384 and 512 channels, Ampere on): the LN'd rows
written once as f16 (`lnPlaneK`), then a tiled GEMM against the [projection | gate | gating linear] weights packed
into 128-column tiles whose warps hold 32 projection columns and their gates, so the gating and the mask happen in
registers and a and b leave through a per-warp transpose. cuBLAS's own choice for the bare GEMM is the same shape
(128 x 128 blocks of 4 warps, 2 an SM, 32-deep k), and three things took this one from slower than triIn256K to
faster: the fragments double-buffered in registers (the helpers are `asm volatile`, so the order written is the
order issued), every swizzled address reduced to a per-thread base plus an XOR or add with a constant over a fully
unrolled k loop (the generic form spent a third of its issue slots on integer arithmetic), and the masks read before
the main loop rather than after it. Nsight: tensor pipe 68% active against triIn256K's ~50% and cuBLAS's 76% on the
bare GEMM, 65M instructions against cuBLAS's 83M. **Byte-identical to triIn256K** (the same f16 rounding of the LN'd
rows, the same k order in every f32 accumulation), on three seeds of OpenDDE and IntelliFold-2. Trunk at 261 tokens:
OpenDDE **1453 -> 1422 ms**, IntelliFold-2 **2309 -> 2261**; at 256 channels its LN pass costs more than the GEMM
saves (protenix2 713 -> 719), so it starts at 384. `LOCALFOLD_TRIIN_GEMM=0` kept triIn256K (arm removed in 40aeaf6). A resident-rows form
(a block's 64 LN'd rows held in shared memory, warps of 32 x 64) was written first and lost: 50 KB of rows a block
holds the SM at 8 warps, and it ran 4-18% slower.

### A T4's own profile (2026-10-07)

Measured on a Colab T4 rather than simulated, AlphaFold 3 at 261 tokens (alignment, template) folds in 3.49 s warm and
at 510 in 11.9 s; Boltz-2 at 510 in 12.6. The time is the pair track's fused kernels - the grid attention's flash
kernel 26%, the fused transition 16%, the grid attention's input 13%, the triangle's input 12% and output 8% - and the
unfused forms lose on every family there too (Boltz-2 at 510: 16.3-17.3 s with `LOCALFOLD_UNFUSED=transition`,
`grid` or `triangle` (arm removed in 40aeaf6) against 12.3-14.5 fused, the T4 throttling between runs). **One kernel was a defect, not a
cost**: the confidence head's `reembedPairK` took each pair's distance bin per ELEMENT - a double-precision sqrt and a
63-step double comparison loop, 128 times a pair - on a part whose FP64 is 1/32 of its f32: **252 ms of one launch at
510 tokens**. The bin is taken once a pair now (`reembedBinK`, the same double arithmetic): byte-identical, Boltz-2's
confidence head on the T4 628 -> 379 ms.

**The fused transition's form follows the blocks an SM holds.** Nsight Compute on the T4: the two-tile form (4 warps x
two 16-row tiles, 59 KB) runs at 255 registers and one block an SM, 12.5% occupancy. Neither alternative helps there -
8 warps x one tile is 0.7-1.5% slower and 4 x one tile 4-7% slower, interleaved over three throttling rounds - because
two tiles feed each weight fragment to two MMAs, which a part with a single resident block needs. On an A100, which
holds three of the one-tile form's 42 KB blocks, the one-tile form is 1.6% of the trunk faster at 261 tokens and ~0.4%
at 1,000, bit-identical; it is taken where an SM holds three (an L4 holds two and is unmeasured).
`LOCALFOLD_FT_FORM=1/2` forced one or the other (arm removed in 40aeaf6).

**...and on a T4 a second block is what one weight stage buys** (2026-10-18). The T4 has no `cp.async`, so its kernels hold
the next weight chunk in registers (`LF_REG_STAGES`) - and the fused transition still kept TWO shared stages, 12 KB that
held its 64 KB SM to one block of any form. One stage (`NST` 1: a barrier before each chunk's store into it) puts the
one-tile 4-warp form at 29 KB, two blocks an SM: **AlphaFold 3's pair transition 454 -> 341 ms and 391 -> 277 ms** over a
5CAJ fold (two profiled runs, the T4 throttling between them), the PDB byte-identical. Taken only below compute
capability 8 (`FT_ONE_STAGE`); an A100's folds are unchanged. The same single stage on the grid attention's input
kernel (`gridInK`, 32-column stages and the bias projection's weights in the stage, two 4-warp blocks an SM) measured
level (327 -> 336 ms), so it was not taken. Fold-level timing on a T4 cannot resolve 3%: with the clocks locked at
1110 MHz four alternating pairs still read -19, -106, -45 and +98 ms.

## Hopper (sm_90a) kernels for the 128-channel pair stack (2026-12-11, a GH200)

The ask was AlphaFold 3 twice as fast on a Hopper card, kernels only, settings untouched. Where a warm single-sequence fold
stood (4 passes, 200 steps, one sample; ms, trunk / diffusion / total): 256 tokens 137 / 224 / 373, 384 312 / 266 / 600,
512 578 / 308 / 918, 1,024 2,878 / 504 / 3,488. Every hot pair-stack kernel was an Ampere `mma.sync` one. Two are now
Hopper ones (persistent blocks, TMA, `wgmma`) and the triangle's contraction is FP8, and the folds are 361, 571, 850 and
3,081 ms (1.03x, 1.05x, 1.08x, 1.13x).

- **`flash90.cuh`: the triangle attention** (`flashGrid2R`'s arithmetic: f16 scores seeded from the bias tile by
  `ldmatrix`, Q K^T by `wgmma` with f16 accumulators, the speculative softmax in f16 pairs, P's fragments the A
  operand of P V, whose B is the V tile read N-major - the instruction's transposed B - so K and V load straight from
  `qkvg` by TMA). `test_flash90`, ms a call against `flashGrid2R`: 256 0.070 / 0.083, 512 0.351 / 0.419, 1,024
  2.139 / 2.622, 2,048 (512 rows) 3.840 / 5.247. Identical to the bit on inputs whose rows never rebase their
  maximum; where they do, the two differ at 1e-6 - 1e-4 relRMS (both 4e-3 - 2e-2 from the f32 reference there): the
  rebase is voted by a warp, and a warp here is 16 queries where `flashGrid2R`'s is 32.
  🔴 **THE KERNEL IS NOT TENSOR-BOUND.** Cycle counters in the kernel (1,024 tokens): the softmax phase 42-45% of a
  warp's time, seeding and issuing Q K^T 16%, waiting on a tile 10-12%, the epilogue 8-15%, and the two `wgmma` waits
  3% each. The exponentials are `MUFU.EX2.F16` twice an f16 pair, and removing them alone is worth 0.46-0.62 ms of
  the 2.28 at 1,024: about one warp-instruction a cycle an SM. That is the floor a 32-wide head leaves, and why this
  kernel gained 1.2x where the transition gained 1.7x.
  Measured and not taken: one to three rows a block at two to four blocks an SM (512: 0.367-0.391, 1,024: 2.33-2.49
  against four rows, a ring of three, one block: 0.351 / 2.139); a ring of two at four rows (0.391 / 2.40); a block a
  (head, row group, query tile) launched in its tens of thousands instead of persistent (level); the queries and gates
  asked for a whole work item ahead (level to 4% worse).
- **`trans90.cuh`: the pair transition** (ESMFold2's `transIn90K` at 128 channels and 512 hidden: the tile LayerNormed
  into shared memory, the two up-projections per 64-wide hidden slice with both operands in shared memory, silu * gate
  in registers as the down projection's A fragments). `test_trans90`: 512^2 rows 0.211 against 0.361 ms, 1,024^2
  0.780 against 1.370 (1.7x), the update's relRMS from a float64 reference unchanged at 2.1e-2.
  🔴 **ROWS STAGED 256 BYTES APART PUT A QUAD'S EIGHT ROWS ON ONE BANK.** The residual's 4-byte stores into the staged
  rows were an 8-way conflict: 0.236 ms before each row's 16-byte pieces were swizzled by the row, 0.211 after.
- **Tried and not taken: the attention's input projection on `wgmma`** (`gridInK`'s contract - both directions, the
  bias heads, a window - with the whole 128 KB weight resident and four m64n128 products a tile; correct to 8e-6 of
  `gridInK` on all six cases). 0.205 against `gridInK`'s 0.186 ms at 512 tokens, 0.787 against 0.704 at 1,024. With
  the stores, the bias and the products all removed it still took 0.132: the kernel writes 268 MB of q, k, v and gate
  for 67 MB read, `gridInK` is already within 1.8x of that traffic, and two warpgroups an SM (the resident weight
  leaves room for no more) do not hide the rest. Loading the next tile's rows a tile ahead and keeping two products
  in flight changed nothing (0.228 both ways, before the bank fix).
- **Also measured: the attention in L2-sized row chunks** (`grid.rows` forced to 32, 64, 128 rows where a fold takes
  every row at once): slower at every size - 512 tokens 1,009 / 962 / 955 ms a fold against 916, 1,024 3,691 / 3,630 /
  3,566 against 3,487. And the diffusion's attention forms re-swept on this card (`flashGridHalf` at 1, 2, 4 warps,
  48- and 64-key tiles, the split-key form at 2, 4, 8): the shipped one within 7% of the best at 256 and 512 tokens.

- **The triangle multiplication's operands e4m3 on Hopper** (`fp8TriHopper`, common.cuh): the f16-MMA input kernel writes
  the a and b planes e4m3 (half their bytes) and cuBLASLt's FP8 GEMM contracts them - the one FP8 form fp8Tensor's
  note has ahead on a GH200; the attention and the e4m3 input and transition kernels stay off. Folds 863 -> 850 ms at
  512 tokens and 3,160 -> 3,081 at 1,024. An approximation, as on an L4 or an RTX (`--no-fp8` turns it off): the
  determined gate cases held (5CAJ with its alignment 95.48 -> 95.44 pLDDT, RMSD 2.029 -> 2.030 A; self-templated
  94.88 -> 94.89; barnase-barstar 94.70 -> 94.69), the two undetermined ones moved past the tolerance (the kitchen
  sink 83.77 -> 83.13, the glycan 47.15 -> 45.89 at pTM 0.40 -> 0.41), and this card's baseline was re-recorded.
- **Tried and not taken: the diffusion's token attention on `wgmma`, its keys split over four warpgroups** (a block one
  (sample, head, 64 queries), each warpgroup every fourth key tile through its own ring, the four merged at the end;
  relRMS 5.5e-4 from the f32 reference against `flashGridHalf`'s 3.8e-4, the f16 scores). 15 against 17 us at 512
  tokens, 11 against 12 at 256, 35 against 37 at 1,024 - and 44 against 25 at 384 tokens and five samples. The serial
  walk over the key tiles was not the time: a block's start (barriers, the queries from global memory, the first
  TMA) is ~10 us however the keys are divided.

- **`gin90.cuh`: the attention's input projection, taken after all** (2026-12-11, later the same day). The form that lost above
  stored its rows from shared memory as 16-byte pieces by every lane; staged as two [64 rows][64 columns] halves under the
  128B swizzle and stored by TMA it is ahead: `test_gin90` 0.180 against `gridInK`'s 0.188 ms at 512 tokens, 0.685 / 0.704 at
  1,024, 0.058 / 0.064 at 261, all six cases within 8e-6 - and the folds moved more than the bench (512: 850 -> 832 ms, 1,024:
  3,081 -> 3,011). A window that does not start at row 0 keeps `gridInK` (the store's row coordinate is the row itself).
  `trans90`'s residual goes out the same way (level: 0.212 ms; 261^2 rows 0.075 -> 0.068).
- **`gout90.cuh`: the attention's output projection and residual.** Three warpgroups a block, each streaming 64-position tiles of
  one grid row through its own two stages - the gathered tile and the pair tile it updates, the latter by a 3-d map so the
  column direction's 64 pair rows are one box - the weight resident, the residual formed in the pair tile and stored by TMA.
  Identical to `gridOutK` to the bit on every case of `test_gout90` (rows, columns, a bias, a window of grid rows), ms a
  call: 261 tokens 0.019 / 0.024-0.027, 512 0.063 / 0.076, 1,024 0.238 / 0.275. Folds 832 -> 821 ms at 512, 3,011 -> 2,968 at 1,024.
- **64-key tiles for the diffusion's token attention on Hopper** (`flashGridHalfLaunch<48>`; ESMFold2's sampler calls it too):
  the 48-key form was chosen where an A100's 164 KB hold three 64-key blocks; a Hopper SM holds four. us a call, 64 / 48 keys:
  256 tokens 10.9 / 11.8, 512 15.7 / 16.7, 1,024 32.3 / 36.6; five samples 15.6 / 17.3 at 256, 42.0 / 44.2 at 512, and at
  1,024 x 5 119.7 / 127.2 with the registers held to four blocks an SM (134.7 without: taken from 4,096 token rows). The
  diffusion 308 -> 300 ms at 512 tokens, 503 -> 482 at 1,024.
- **Measured and not taken, the same day:** a tile whose every P is exactly zero (its row maxima 26 below the running ones)
  skipping its exponentials - 1.9% of the triangle attention's warp-tiles on a random chain, on 5CAJ with its alignment and
  on the kitchen sink alike (2.8% at 16 below, 4.4% at 12): the attention is diffuse, there is nothing to skip. The next row
  group's q, k, v and gate rows prefetched into L2 by `flash90`: level at 256 and 512, 0-8% worse at 1,024.

- **`tout90.cuh`: the triangle's output kernel** (ESMFold2's `triOut90K` at this width, the gate read rather than recomputed): two
  warpgroups a block, each with two stages of its own - the product tile (channel-major, one 3-d box), the gate tile and the
  pair tile - the product into registers by `ldmatrix.trans`, the centre norm there, eight m64n128 products against the resident
  weight, the gate and residual in the pair tile, stored by TMA. `test_tout90`, ms a call against `triangleOutK`: 261 tokens
  0.027 / 0.053, 512 0.084 / 0.153, 1,024 0.318 / 0.565 (1.8-1.95x; 0.084 is what its bytes cost at the memory's speed), the
  update's relRMS from float64 4.25e-3 for both, 4.5e-5 between them. Four warpgroups of ONE stage each - the same shared
  memory - were 0.141 at 512: a tile's loads in flight under the one before it is the whole difference.
- **`tin90.cuh`: the triangle's input kernel**, e4m3 planes and an f16 gate (the FP8 contraction's operands): the pair tile by TMA
  (a 3-d map, so the incoming direction's transposed read is one box), `ldmatrix` into the A fragments, the LayerNorm in
  registers, the 640-column weight resident (160 KB), five m64n128 products a tile, everything stored by TMA out of the stage
  the tile came in. 🔴 **THE PLANES' TOKENS ARE PERMUTED WITHIN EACH SIXTEEN, ON PURPOSE.** A byte a lane into a
  [channel][token] tile is a sixteen-way bank conflict, and gathering four lanes' bytes a word by shuffles cost 0.144 ms a call
  at 512 tokens; a 16-bit element holding one channel's tokens g and g + 8 goes down by one `stmatrix.trans` a block of four
  channels - 0.105 ms - and lays a sixteen's tokens as (0, 8, 1, 9, ...). That axis is the one the contraction sums over and a
  and b take the same order, so the product is unchanged; nothing else reads the planes. `test_tin90` (a float64 reference; the
  planes 2.65e-2 - e4m3's own rounding - the gate 2.1e-4, both directions, the padding and the masked pairs zero): 261 tokens
  0.046 ms, 512 0.105, 1,000 0.390, where `triIn256K` writing e4m3 took 0.183 at 512 in the fold.
  (The test's first transposed run "failed" with a gate of zeros: its `cudaMemset` ran on the thread's default stream and
  raced the kernel. `cudaMemsetAsync` on `STREAM`.)

- **Measured and not taken, later the same day.** `trans90` with a slice's a and b as ONE m64n128 product (0.235 against 0.210 ms
  at 512^2 rows: two chains let silu(a) run under b's), and with the up-projections e4m3 (0.181, for an update 5.8e-2 from
  float64 where f16's is 2.1e-2: 0.8% of a fold, kept as `test_trans90`'s arm only). `flash90`'s row sums in registers in
  place of its four m64n8 products a tile (0.359 against 0.323 ms at 512 tokens). `flash90`'s gate sigmoid as one tanh is in
  (0.351 -> 0.321 in the bench, nothing a fold shows). The trunk's replayed pass is 25.1 ms at 256 tokens and 106.9 at 512
  (from 3 and 10 recycles): four of them are the trunk's whole time, so there is no host time left in it.

- **`flash90` at 16-wide heads** (the template stack's triangle attention: the head width a template parameter - 32-byte K and V rows
  under the 32B swizzle, one k-step of Q K^T, m64n16 for P V). `D16=1 test-flash90`, ms a call against `flashGrid2R<16>`: 261 tokens
  0.065 / 0.090, 512 0.282 / 0.429, 1,024 1.776 / 3.004; relRMS from the f32 reference 4.1e-4 against 4.2e-4. Folds 757 -> 754 ms at
  512 tokens, 2,729 -> 2,713 at 1,024. The kitchen sink's pLDDT moved 83.13 -> 83.81 (it has sat anywhere from 82.9 to 84.4 across
  this day's changes) and the baseline was re-recorded; every other case within 0.1.
- **The pair kept bf16 past the trunk on Hopper too** (`keep16`, af3.cu: it was the B200's alone). The confidence head's four blocks
  then run under `PAIR16` on the Hopper kernels where they ran `gridInK`, `triIn256K`, `triangleOutK` and `fusedTransitionK` on an
  f32 pair: the confidence stage 3.2 -> 2.6 ms at 256 tokens, 11.9 -> 9.9 at 512, 54.8 -> 44.7 at 1,024; the gate's every case
  within its tolerance on the baseline as it stood.
- **`tok90`: the denoiser's token attention on wgmma** (`tok90.cuh`, 48-wide heads, the samples its rows). flash90's softmax with the
  roles turned: a block is one sample and head whose query tiles share the K and V tiles and each carry a bias tile; a 48-wide head
  has no swizzle (96-byte rows), so K and V are three 16-channel planes under the 32B swizzle. `test-tok90`, us a call over 24 back
  to back against `flashGridHalf`'s 64-key form, one sample: 70 tokens 4.8 / 6.8, 256 6.0 / 9.1, 512 8.8 / 13.9, 768 13.8 / 23.8,
  1,024 17.0 / 30.1; five samples at 512 27.2 / 39.3. One query tile a block at two blocks an SM to 896 tokens, two tiles a block
  past it; four tiles a block lose at every length. relRMS from an f32 reference 5.5e-4 against 3.7e-4 (f16 scores). The diffusion
  218.7 -> 211.6 ms at 256 tokens, 263.1 -> 250.9 at 384, 302.2 -> 284.7 at 512, 482.7 -> 438.8 at 1,024; folds 327 / 501 / 737 /
  2,650 ms; the gate's every case within tolerance on the baseline as it stood.
- **Not taken, `tok90` two ways.** (1) V as ONE tile 64 channels wide under the 128B swizzle, so P V is one m64n64k16 a key chunk
  where it is three m64n16k16: the same bits and the same time at every length (512 tokens 8.8 us either way) - the products are not
  what a tile waits on by instruction count. (2) A key split: a block one query tile whose two or three warpgroups take the key
  tiles in turn and merge at the end (maximum, row sum and O through shared memory). Correct, and 5.9 / 7.1 / 8.1 us at 256 / 384 /
  512 tokens against 6.1 / 7.5 / 8.8 with two warpgroups, behind with three (7.0 / 7.3 / 9.6) and behind from 768 (16.1 against
  14.0): a call's ~3 us of launch and first loads is the larger part at these lengths, and a wider block pays more of it.
- **The triangle attention's gate made by the output kernel** (`fl90::GATE_OUT`, flash90.cuh; `goutg90K`, gout90.cuh). The gate is a
  pointwise function of the pair - sigmoid(LN(pair) Wg + qb) - and the output kernel already loads each pair tile for the residual,
  so on a chunk whose three kernels are all Hopper's: `gin90` writes q, k and v alone (three products a tile where there were four,
  a quarter less of qkvg written), `flash90` reads no gate tiles and leaves O ungated, and `goutg90K` LayerNorms the pair tile in
  registers (a thread's two rows are a quad's: two shuffles), multiplies by the gate's weight (resident beside Wout), gates its
  gathered tile in place in shared memory and goes on as `gout90K` does. The caller arms the chain a chunk at a time and stops if a
  kernel wrote no gate and none after it made one. `test-gate90` (the three kernels, gate inside against gate out): 0.157 -> 0.143 ms
  at 261 tokens, 0.566 -> 0.505 at 512, 2.95 -> 2.72 at 1,024, the update's relRMS between the two 9e-3 (a bf16 pair's rounding).
  In a 512-token fold `gin90K` 66.4 -> 54.6 ms and `flash90K` 144.7 -> 135.3, and the output kernel 24.2 -> 35.2 as first written
  (two warpgroups, each a ring of two stages): it is bound by its tiles' round trips, and with the two weights taking 64 KB of the
  shared memory that was four tiles in flight an SM where `gout90K` has six. So its warpgroups share ONE ring - tile j in stage
  j % 5, worked by warpgroup j % 3 - and five tiles are in flight: the chain 0.484 ms at 512 tokens (0.505 before; three
  warpgroups on four stages 0.484 and behind at 1,024, two on five 0.498, four on five 0.548). Trunk 103.4 -> 99.2 ms at 256 tokens,
  231.5 -> 222.0 at 384, 422.7 -> 406.8 at 512, 2,135 -> 2,073 at 1,024; folds 321 / 490 / 718 / 2,592 ms; the gate's every case
  within tolerance on the baseline as it stood.
  And `gin90K` a template of its warpgroups and resident weight blocks: the gate-less form loads three blocks of the weight where
  it loaded four (the chain 0.484 -> 0.473 ms at 512 tokens, 2.64 -> 2.61 at 1,024). A THIRD warpgroup, which then fits the
  shared memory, was behind: 384 threads an SM are 170 registers a thread - 0.612 ms with two products in flight (spilled), 0.512
  with one. (The same arithmetic is why every four-warpgroup arm of these kernels has lost: 512 threads are 128 registers each.)
  🔴 A shared ring needs more than the barriers: a stage's phases then belong to DIFFERENT warpgroups, and an mbarrier wait knows a
  phase only by its parity - a warpgroup that reaches its tile before the tile one phase back has landed reads 'done' and works on
  a stage mid-load. `goutg90K` passed its test and three gates with that race in it; the same ring tried in `tout90K` failed at once
  (launch failures, a wrong pair) wherever the stages were not a multiple of the warpgroups. A warpgroup now waits until its own
  tile's loads have been ISSUED into the stage (`issued[stage] == tile`, a word of shared memory a stage) before the barrier, and
  `test-gate90` runs the chain eight more times and wants the same bits. (`tout90K` itself gains nothing from the ring - 0.082 ms
  at 512 tokens with two, three or four stages and two or three warpgroups: it is at its 268 MB a call - and keeps its own.)
  `nvcc -Xptxas -v` on the tests is the check (a thread's budget is 65,536 / the block's threads counted in whole warpgroups, times
  the blocks an SM): it showed `gin90K` itself spilling at 255 registers - the LayerNorm's scale and offset were held across the
  products, 16 registers - and with those read a tile at a time the gate-less form has none (251) and the chain is 0.467 ms at 512
  tokens, the gate-inside form's 0.570 -> 0.553. Folds 318 / 486 / 711 / 2,573 ms.
- **What `flash90K` waits on, measured by taking parts out** (`test-flash90`, ms a call at 512 / 1,024 tokens, whole 0.326 / 2.05):
  the exponentials replaced by a mask 0.301 / 1.86 (so they are 8%, not the bound an earlier note took them for); no P V products
  0.297 / 1.77; no row-sum products 0.331 / 2.07; neither 0.256 / 1.38; no Q K^T 0.313 / 1.98; and the LOADS ALONE - every tile
  waited for and released, nothing computed - 0.220 / 1.11. Two thirds of the kernel at 512 tokens and over half at 1,024 is the
  tiles' stream out of L2: ~10 KB a warpgroup-tile (a K and a V tile each, a quarter of the shared bias tile), 1.3 GB a call at
  512 tokens. Sharing K and V between query tiles instead of the bias between rows moves the bytes without removing them (8-10 KB
  in every streamed arrangement of four warpgroups); only K and V held RESIDENT for a row pair across its query tiles halves them
  (two rows fit to ~512 tokens, with no room to fetch the next pair's ahead). WRITTEN AND NOT TAKEN: a block one head and a pair
  of rows, their K and V loaded once (128 KB at 512 tokens), four warpgroups two rows x two query tiles a round, the bias tiles
  alone streaming - the same bits as `flash90K`, and BEHIND it at every length: 0.037 against 0.029 ms at 192 tokens, 0.097 /
  0.073 at 261, 0.189 / 0.151 at 384, 0.384 / 0.304 at 512 (both ungated). Each item waits for its 128 KB with nothing to do
  meanwhile, and a bias tile serves two warpgroups where it served four. Also level and not kept: a stage's four K tiles as ONE
  TMA load of a {32, 64, 4} box, and its V tiles as another (three loads a stage where there were nine) - the same bits, 0.324
  against 0.326 ms at 512 tokens, folds within their noise: it is the bytes, not the load count. The projection `gin90K` measured the same way: with its products removed 0.100 ms against 0.102
  - it is its LayerNorm, loads and stores, at 268 MB a call.
- **AlphaFold 2's triangle multiplication on `tin90` / `tout90`** (2026-12-11). On this card AlphaFold 2 took `flash90`, `gin90`
  and `gout90` and still ran `triIn256K`, a bf16 contraction, `triangleOutK` and `fusedTransitionK`: its linears have biases
  and its transition is a ReLU. `tin90K` and `tout90K` take a bias now (read from global memory in the epilogue: the projection's
  and the gate's, the gating linear's, the output projection's), `tin90::packedConcat` packs AF2's interleaved [C][4 C]
  projection-and-gate, and af2/src/evoformer.cuh's fused triangle runs e4m3 planes, the FP8 contraction and `tout90` where
  `fp8TriHopper()`. Cold folds of four passes: 256 residues 134 -> 123 ms (main: 142), 512 532 -> 458 (566), 1,024 2,474 -> 2,170
  (2,756); 6MRR x12 1,585 -> 1,393. Every folded gate case within 0.2 pLDDT, 5CAJ with its alignment 95.88 / 95.89 and 0.06 A from
  the old kernels' structure; the two unfolded cases move as they do with any change, and AF2's GH200 baseline is recorded again.
  And the transition: `trans90K` is a template of its form now, and form 2 is AlphaFold 2's - one up-projection of I columns, a
  bias and a ReLU where the others have a's SiLU times b, a bias on the way out (`tr90::runRelu`): 122.5 -> 118.5 ms at 256
  residues, 456 -> 436 at 512, 2,170 -> 2,079 at 1,024; 5CAJ the same pLDDT, 0.02 A away. AlphaFold 2 against main on this
  card, cold: 142 -> 118.5 ms (1.20x), 566 -> 436 (1.30x), 2,756 -> 2,079 (1.33x).
  And the triangle attention's gate made by the output kernel (`GATE_OUT`, armed in `triangleAttentionGrid`'s one-pass form as
  the pair stack arms it; `goutg90K` already took the gate's bias and the output's): 118.6 -> 109.8 ms, 436 -> 409, 2,082 -> 1,995;
  5CAJ 95.89 / 95.87, 0.02 A. Against main, cold: 142 -> 110 ms (1.29x), 566 -> 409 (1.38x), 2,756 -> 1,995 (1.38x).
- **The family's 256-channel models on ESMFold2's Hopper triangle kernels** (2026-12-11). Tested across the family, the day's
  kernels reached the 128-channel models alone (Boltz-2, Helico, RoseTTAFold3, OpenBind-0: folds 1.15-1.3x) - Protenix-2 and
  Chai-1 have a 256-channel pair, Mol-1 448, OpenDDE 384, IntelliFold-2 512, and gained 2-7%. ESMFold2's trunk IS this pairformer
  at 256 channels, its weights under the same names, and its Hopper kernels existed: `ef2/src/triin90.cuh` and `pair90.cuh` now
  find their weights through `TRI90_F` / `TRI90_FH` (ESMFold2's accessors, or this build's `W` / `Wh` defined before the include),
  `packK` takes the projection and the gate as two weights, and pairtrack.cuh's FP8 branch calls `tri90::triIn` (e4m3 planes, e4m3
  weights), the FP8 contraction and `tri90::triOutGated` where it ran `triIn256K` and `triangleOutK<256>`. Trunk, warm: Protenix-2
  301 -> 246 ms at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ with its alignment, old kernels against
  new: Protenix-2 pLDDT 94.90 / 94.89, RMSD 2.123 / 2.114 A, the two structures 0.04 A apart; Chai-1 93.76 / 93.77, 1.574 / 1.575,
  0.04 A (and 0.02 A without the alignment). From 256 tokens only (`tri90::use`); the gate's cases for these models are 68
  residues and do not reach it - the 5CAJ comparison above is the evidence.
- **The K-major weight copies made on the device** (`ptc::kMajor`, pair_tc5.cuh; 2026-12-11). Each was a download, a host loop and
  an upload - ~350 us with the queue stalled - and a fold's first pass makes some five hundred (every Hopper kernel's resident
  weights). Now one small kernel a weight on the fold's stream (a stream of its own, waited for, while a graph is capturing) into
  2 MB slabs. COLD folds, a GH200: AlphaFold 3 at 256 tokens 438 -> 369 ms (trunk 196 -> 133, the head 7.9 -> 3.1), AlphaFold 2
  148 -> 134 ms - which had read as gin90 being 4% BEHIND main there (142): the kernel was ahead, 18.2 against gridInK's 20.4 ms a
  fold, and its first pass paid 104 packings. Warm folds the same. All of today's benchmarks were warm; a CLI fold is a cold one.
  (AlphaFold 2's gate had no GH200 baseline and was held to the A100's: on main one case reads MOVED there - 5caj-seq, an
  unfolded single sequence, 19.7 A against 19.0 - and with these kernels 1brs-multimer without its template too, 16.7 / 16.2 A at
  pLDDT 38.7 / 38.9. Its own baseline is recorded with this change.)
- **Lengths off a multiple of 64** (2026-12-11; the benchmarks above are all multiples). Warm trunks on the GH200: 256 tokens 97 ms,
  261 121, 300 142, 345 191, 384 217, 430 292, 512 402 - 6-8% over the n^2 line in general and 20% just past a multiple, where a
  row's fifth tile holds five positions and costs a whole one. By kernel, 256 -> 261 (ms a fold): `flash90K` 21.4 -> 29.3 (five
  query tiles by five key tiles where 4.08 squared is wanted), `tin90K` 12.7 -> 17.2, the FP8 contraction 4.6 -> 8.2, `trans90K`
  11.5 -> 13.9 (533 tiles over 132 blocks is five rounds where 512 is four), `gin90K` 12.4 -> 14.4. Tried against it and not
  kept: the contraction's planes padded to 8, 32 or 64 where they are 16 (trunk within 1% at 261, 300, 345 and 430); cuBLASLt's
  FP8 candidates each timed at plan time and the fastest taken - its first is the fastest at 256, 272, 304, 352 and 512, and at 432
  the third saves 8 us a call (0.5% of that fold), for a choice that could change between runs. `lnh90K` is not taken when the
  pair's positions are not a multiple of four (261^2): its f32 output map wants 16-byte row strides. With an MSA (5CAJ, 1,024 of
  7,908 rows) the warm trunk is 137 ms against 121: the MSA stack is 16 ms and no kernel of it is above 3.1.
- **The sampler's step kernel as two launches** (`centroidAugmentNoise`, sampler.cuh). `centroidAugmentNoiseK` is one block a
  sample - the centroid's reduction needs it - and so ran every atom's augmentation and three Gaussians on 1,024 threads: 15 us a
  step at ~2,000 atoms, 55 at ~8,000. Now `centroidStepK` (that block's reduction alone, the same sums in the same order) and
  `augmentNoiseK` (an atom a thread over as many blocks as there are atoms) from 1,536 atoms: the diffusion 211.6 -> 210.7 ms at 256
  tokens, 250.9 -> 249.2 at 384, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at 1,024, the structures the same to the bit.
- **Not taken: `sigmH` for the residual gates of `gatedAddAdaLnVecK`** (the one exponential-and-reciprocal sigmoid left in the
  denoiser's block; ESMFold2's sampler gained 2.5% from the same change across its kernels - dev/ef2.md). The diffusion 211.6 /
  250.9 / 285.3 / 438.9 ms either way: this kernel is not waiting on its special functions.
- **Measured in folds and still not taken: `trans90`'s e4m3 up-projections** (after ESMFold2 took the same trade for a tenth of its
  trunk). Folds 335 -> 333 ms at 256 tokens, 513 -> 509, 757 -> 748 and 2,731 -> 2,693 at 1,024 (1.0-1.4%). The gate's RMSDs held or
  improved (5CAJ with its alignment 2.029 A, self-templated 0.489, barnase-barstar 0.538, Helico's 5CAJ 1.349), but pLDDT moved:
  5CAJ self-templated 94.89 -> 94.73, barnase-barstar 94.69 -> 94.88, Helico's 5CAJ 90.76 -> 90.19 (past the gate's 0.5). A point
  of a fold's time is not worth a model's confidence moving half a point.
- **Not taken: `flash90` with ONE slot for a work item's queries and gates and the ring a stage deeper** (the slot's 32 KB spent on a
  fourth stage; the next item's queries asked for once this item's tiles are past the ring's depth). Level in three interleaved
  rounds: 768 tokens 0.913-0.917 against 0.915-0.919 ms, 1,024 2.031-2.038 against 2.007-2.012, 2,048 (512 rows) 3.88-4.30 against
  3.75-4.17. The 10-12% a warp waits on a tile is not the ring's depth.
- **`lnh90.cuh`: the single track's pair logits** (`lnHeadsK` at 16 heads: four warpgroups a block, the rows by TMA into registers,
  the LayerNorm there, one m64n16 product, the [16 heads][64 rows] tile stored by TMA): `test_lnh90` 0.011 / 0.017 ms at 256
  tokens, 0.032 / 0.048 at 512, 0.104 / 0.160 at 1,024, within 4e-6 of `lnHeadsK` with and without a row bias. 3 ms of a
  512-token fold.

Where that leaves the folds: 335, 513, 756 and 2,721 ms (1.11x, 1.17x, 1.21x, 1.28x of where the day began); the trunk alone
137 -> 105, 312 -> 230, 578 -> 425 and 2,878 -> 2,138 ms (1.31-1.36x).

What is left, by the same profile at 512 tokens (ms of the 759; the triangle's two kernels now ~44 and ~35): the attention kernel ~144, its input projection ~65
and output ~28, the triangle's input and output kernels 76 and 59 (ESMFold2's Hopper forms of these gained 2.1x and
1.7x at 256 channels: the next two to write), the contraction 28 (cuBLAS, at ~520 TFLOP/s), and the diffusion 308 -
whose transformer block is ~60 us of nine launches of ~5 us each on 512 x 768 activations, bound by launch latency
rather than arithmetic.

## Tried and not taken

- **Rewriting the T4's pair-track kernels, the measurements that came first** (2026-10-07, a Colab T4, AlphaFold 3 at
  510 tokens). Each fused kernel against the unfused passes with the bf16 pair kept (`LOCALFOLD_SKIP_FUSED`; the
  older `LOCALFOLD_UNFUSED` also took the pair to f32, which is what made its arms look so slow - both arms removed in
  40aeaf6): the transition
  1882 ms fused against 2400, the triangle 3226 against 4603, and the grid attention **a tie** (5459 against 5464) -
  half the T4's trunk either way, most of it the flash kernel at ~9 TFLOP/s. Nsight Compute there: tensor pipe 37%
  active, the transcendental pipe 36%, stalls spread over fixed-latency waits, the shared-memory queue and global
  loads, the issue slots 12% used - latency-bound at two warps a scheduler (195 registers, two blocks an SM). Two
  ideas measured dead: the emulated k16's two dependent k8 halves are NOT issued back to back (`asm volatile` or
  not, ptxas interleaves them - identical schedules, 108 HMMAs a tile, none waiting on its neighbour); and the
  register-staged form's shape, swept with `--bench-grid=N` (on a card without cp.async it times the register-staged forms alone), where 64-key tiles win the bench
  by 8% at 510 tokens and lose or tie in the fold (9.43/10.45/10.85 s against 9.76/11.10/10.79, and slower at 261).
  The shipped forms are the best of their family there; what would move the T4 is a different algorithm, not a knob.
- **Research: what the T4's grid-attention flash kernel spends its time on** (2026-10-07, five Colab rounds; the
  `ABL`, `S32`, `PREF` and `MINB` forms named here were taken back out of the kernel afterwards - commit 0947029 has
  them, with their `--bench-grid` arms). Bench-only ablations at 510 tokens: the
  whole kernel 6.33 ms, without P V 5.20, without Q K^T 4.88, without the max and exponentials 5.60, the MMAs alone
  (no softmax, no tile loads) 3.77 - which is itself ~3.6x off the tensor peak, so the units are fed, not starved of
  arithmetic: ~6 bytes of shared memory a score (bias 2, K 2, V 2) on a part with half an A100's shared bandwidth an
  SM. Three designs built on that and measured in folds, none taken: **f32 scores** (`S32`: the max and exponentials
  in f32, no f16<->f32 round trips - __hmax2 and ex2.f16x2 are both emulated through f32 on sm_75), level everywhere;
  **four query tiles a warp** (K and V shared over 64 rows, ~4 bytes a score; 255 registers, no spills at 32-key
  tiles), 11-15% in the bench at 510 and level or slower in folds (shipped fastest in eight of nine size/round
  pairs); and the register-reduced forms below. 🔴 **AND ONE ABLATION LIED**: "no max" read 6.8x faster - past the
  T4's peak - because Colab's CUDA 13 mis-parsed an `else` followed by `#pragma unroll` (CUDA 12.2 here compiled it
  fine); braced, the same arm is as slow as the whole kernel. A number past the hardware's peak is a broken
  measurement, not a discovery. Also found and fixed on the way: the register-staged form stages its output in its
  one stage's memory, which four tiles overflow (an illegal access) - it is sized to the larger of the two now.
  The T4 drifts 30% across rounds (9.0 -> 11.9 s for one fold), so a kernel win under ~10% cannot be seen in its folds.
- **A register-reduced flash kernel for the T4** (2026-10-07; `PREF`/`MINB` on flashGrid2R, since removed - commit
  0947029). Without the register-held prefetch the shipped shape compiles to 159 registers
  (from 195: three blocks an SM instead of two, no spills, bit-identical), and 4 warps of one tile with 32-key tiles to
  80 (four blocks, every warp slot). **Occupancy was not the limit**: in AlphaFold 3 folds on the T4, three rounds
  interleaved, all within ±1% (510 tokens 10.92/11.06/11.16 s and 10.98/11.33/11.39 against 11.75/10.98/11.05; 261
  tokens 3.107/3.098/3.084 against 3.117/3.104/3.100), while the bench put the leaner forms 12-25% behind at 1000
  tokens - the exposed loads and the extra warps' traffic cost what the hidden latency gives.
- **OpenDDE's refiner and confidence stacks on a bf16 pair** (2026-10-07; the structural pair converted around their
  eight pairformer blocks, the refiner's f32 copy given back while they ran): **no gain at any size** - 15.59 against
  15.69 s at 765 residues, 74.38 against 74.30 at 1450, the peak 30.75 GB both ways (it is the diffusion's, holding
  the structural pair for the head after it). At 384 channels the bf16 pair is worth ~2% of a pairformer block and
  these eight are a fifth of the fold; PAE moved 0.03 A on average for nothing.
- **Four of the 2026-10-07 list, measured first and declined** (each against the number that decides it):
  the **denoiser transformer at small sizes** - its block is 67 us at 261 tokens, 46 of it four GEMMs cuBLAS runs at
  ~85 TFLOP/s on 272 rows with its first heuristic choice already the best, and every attention and adaLN variant
  `--bench-ops` lists (block, warp, split, 32/48/64-key tiles, 1-8 warps) already measured with the shipped one the
  fastest; SwiGLU and the two adaLNs are 9 us of it. The **outer product mean's output with a fused epilogue** - the
  whole OPM is 22 of a ~500 ms stage-synced trunk (4.4%), and on the bf16 pair cuBLAS has no f16-in, bf16-out GEMM
  to take the residual, so the permute and add it would remove are ~1%. **bf16 on the big-input paths** - with the
  free-memory line a wide model takes them only past ~900-1100 tokens on 40 GB, and where both arms were measured
  the bf16 pair is 2% of OpenDDE's trunk (765 tokens: 12.77 s against 13.0 with `LOCALFOLD_PAIR_F32=1`, an arm removed in 40aeaf6).
  **Template pair features on the device** - the export is 0.50-0.56 s at 1,020 tokens since the sparse fused
  features, and moving it would put a second featuriser beside the page's, which this port exists not to do.
- **A row-resident flash attention for the grid attention** (2026-10-07; one block a (row, head) loading all of its
  keys and values once - 37 KB at 261 tokens - and its warps walking the query tiles with no barrier; the arithmetic
  flashGrid2R's to the instruction, and **byte-identical**): slower every way it was fed its bias. From L2 a fragment
  at a time, AF3's trunk 367 -> 398 ms at 261 tokens and 1121 -> 1290 at 510 (long scoreboard the stall); prefetched a
  tile ahead, the same; copied per warp into its own double buffer, 420 and 1436 (the resident keys and the per-warp
  buffers hold an SM at 8 warps, and a two-deep per-warp pipeline hides nothing). flashGrid2R's trade - one bias
  tile shared by two rows through the block's memory, keys and values re-read per query block - is the better one.
- **The wide triangle's output side as a tiled GEMM** (a centre-norm pass writing the normed rows row-major, then
  `tgMain` with the gate and the residual staged through shared memory): byte-identical to triangleOutK, and slower -
  OpenDDE's trunk 1417 -> 1535 ms. Two passes move half again the bytes of the fused kernel, and the centre-norm
  pass's transpose of a channel-major tile was shared-memory bound (mio throttle, 1.4M bank conflicts a call); an
  `ldmatrix.trans` form might rescue the pass, not the extra bytes. (Removed; the GEMM's main loop, `tgMain`, is
  the input kernel's.)

- **The 384/512-channel fused transition at 4 warps and 16-column stages** (~50 KB, two blocks an SM, where 8 warps
  and 32 columns are ~100 KB and one): byte-identical and **10% slower** a trunk (OpenDDE 1446 -> 1587 ms,
  IntelliFold-2 2298 -> 2448) - the opposite of the triangle's input kernel, which gained at 4 warps.

- **More blocks an SM for the grid attention's `flashGrid2R`** (2026-10-07: `__launch_bounds__(..., 4)`, from
  162 registers and three blocks to 128 and four - Nsight has it L2-bound at 18.75% occupancy): the shipped form
  (2 warps x 2 rows, 48-key tiles) went **0.671 -> 0.737 ms** at 510 tokens on its 20 bytes of spills; only arms
  that do not ship gained (the 8-warp one 0.864 -> 0.790).

- **`gridOutK` for the row direction too** (the bf16 pair's f16 GEMM + add pass, `rowOut16`): the trunk level at
  261 and 510 tokens on an A100 (370.3 against 371.0 ms, 1123 against 1121). AlphaFold 2's port takes it, where it
  was 6-10 ms of a 494-residue fold faster than its own GEMM + add.

- **The fused grid-attention kernels at every pair width** (2026-10-03: `gridInK`/`gridOutK` launched at
  C = 256, 384, 512 for protenix2, OpenDDE and IntelliFold-2, whose unfused path spends ~a third of a fold
  in LayerNorm, gate, SwiGLU and add passes): no gain - protenix2's trunk 1269 against 1259 ms, OpenDDE's
  **2267 against 1928** (its 384-wide kernel fits two warps a block and took 704 ms). Every block re-streams
  the 4C x C projection weights for its 64-128 rows (512 KB a block at C 256) where cuBLAS reads them once:
  at these widths the extra memory passes are the cheaper side. A wide fusion needs the weights read once,
  not a wider template.

- **A split-K "skinny" GEMM for the denoiser's few-row projections** (68 rows x 768 x 3072, where
  cuBLAS reads 4.7 MB of weights in 9 us against a ~3.5 us bandwidth floor). Correct to 5e-7, and
  its main loop plus partial writes ran in 6 us - but the cross-slice reduction (last block of a
  tile sums the slices, deterministic) put it at 11-25 us for every split target swept, slower than
  cuBLAS at every shape. Two traps on the way: a dynamically bounded loop over the accumulator array
  put 192 bytes of it in local memory, and predicated loads into one register serialised the
  reduction (each `LDG` waited on the last).
- **cuBLASLt with per-shape autotuning** (time every heuristic candidate, keep the fastest):
  no change on either fold - cuBLAS's default pick was already the fastest candidate.
- **The trunk's grid attention with two 16-query tiles a warp** (each K/V fragment feeding two
  MMAs, 128-query blocks on 4 warps): 63 against 65.5 TFLOP/s at 1044 tokens, 32.6 against 38.3 at
  261. The kernel is occupancy-bound at 128 registers and four blocks an SM; the variant needs 217.
  Stripping it piece by piece at 1044 tokens: no pair bias 0.86 ms of 1.09, no bias and no exp
  0.81, no PV either 0.75 - the floor is reloading each row's keys and values once per 64-query
  block, not the arithmetic.
- **Grid attention blocks that share the pair-bias tile across rows** (the bias is the same for
  every row of the grid, and per row it is half of the kernel's L2 traffic): exact, and slower in
  every geometry - 10.7 / 14.8 / 12.3 / 16.8 ms against the plain kernel's 8.8 at 1044 tokens for
  1, 2, 4 rows of 4 warps and 4 rows of 2. Not L2 bandwidth, then.
- **The grid attention's exponentials in f16x2 on their own** (two per special-function
  instruction): 9.2 against 8.6 ms at 1044 tokens. Combined with starting S from the bias and taking
  P's row sums on the tensor cores (P . ones), they did pay - see below. Nor did 8-warp blocks at
  the largest sizes (8.8 / 8.1 against 8.6 / 8.0 ms at 1044 / 2088), a third or fourth cp.async
  stage (10.5 against 8.0 ms: the shared memory halves the blocks an SM holds), or interleaving
  two key fragments' MMAs (the registers). What did pay: no mask when every token is real (3-7%).

- **The trunk pass as a CUDA graph, everywhere** (a pass is ~1000 launches): capturing and
  instantiating costs ~15 ms against ~2 ms saved per replayed pass at 68 tokens, so a single fold
  at the page's 3 recycles came out slower there (105.8 -> 114.8 ms). TAKEN where it pays: the
  recycle passes replay one graph captured from the second pass when there are at least 7 recycles
  (AlphaFold 3's 10: 68-token trunk 231 -> 226 ms cold, 197 -> 176 warm) or 200 tokens (261: 494
  -> 489 cold); the output is byte-identical.
- **Larger blocks for the fused pair transition** (16 warps, halving its weight reads from L2):
  219 against 199 ms at 1044 tokens. Stripping it, neither the residual (-23 ms) nor the second
  GEMM (-27) dominates.

- **An L2 prefetch of the fused transition's residual** (`prefetch.global.L2` over the block's rows right
  after its norm, so the epilogue's read at the end hits L2): 0.199 -> 0.201 ms at 261 tokens, 2.797 ->
  2.816 at 1044 - level to slightly worse.
- **int8 tensor cores through cuBLASLt** (IMMA, int32 accumulate: the weights already ship int8, the activations
  quantised per row), for AF2's MSA transition shapes. cuBLASLt's int8 writes int32 only (no f16 output), which
  doubles the bytes of GEMMs already bound by their output: on a T4 133632x256x1024 is 3.08 ms against f16's 2.80,
  65536x128x512 0.66 against 0.39; only the narrow down-projection pays (133632x1024x256: 1.41 against 1.97) and
  its input would need a quantising pass (~1.3 ms over its 273 MB on a T4) costing more than it saves. An A100:
  0.418 against 0.356, 0.244 against 0.295. Worth it only as hand-written int8 kernels with fused epilogues.
- **`flashGrid2R` on a T4** (its two query tiles a warp, with the next key tile held in registers where there
  is no cp.async): slower than the register-staged `flashGridHalf` there - 698 ms (48-key tiles) and 645 (64)
  against 624 over a boltz2 fold. Its two stages at 39-51 KB leave a T4 SM one block of 4 warps.
- **The trunk's pair as a persisting L2 window** (`cudaAccessPolicyWindow`: at 255 tokens the f32 pair is
  33 MB and an A100 sets aside up to 26 MB): byte-identical and 14% SLOWER - trunk 311.6 -> 354.5 ms, and
  the diffusion, which never reads the pair, 60.0 -> 72.1. The set-aside costs every other stream more
  than the pair's hits return.
- **The unfused centre norm's statistics over all eight rows of threads** (one row of 32 summed every
  channel serially): 3 ms of OpenDDE's 1600 - its time is the strided load, not the sum. **And the
  unfused gated residual four elements a thread**: level (105.6 against 105.9 ms) - it moves ~1.36 TB/s.
- **The triangle-out norm two rows a thread** (one 32-bit shared read of a bf16 pair for two adjacent
  rows, half the threads, each row's sums in the same order): byte-identical and level at 261, 524 and
  1044 tokens - the norm is not what bounds the kernel. **And fused256's `triangleOutK` with its scale
  and offset as float2 loads** (half the loads, exact): 11% SLOWER at every size (0.241 -> 0.269 ms at
  261) - the registers to hold them cost a kernel that is register-limited at four blocks an SM (shared
  memory is what paid, above).
- **Two 16-row tiles a warp in the triangle's input kernel** (each weight fragment feeding two
  MMAs, half the shared-memory reads): 8 warps of 32 rows lost to 16 of 16 - 252 against 230 ms at
  1044 tokens; 16 warps of 32 rows do not fit in shared memory.
- **The atom blocks' transition fused** (the pair transition's kernel with the adaptive LayerNorm's
  output read in and a gated residual): slower at every size - 400 against 371 ms of diffusion at
  68 tokens, 1314 against 1300 at 1044 - few rows make few blocks, and cuBLAS's three launches win.
- **cuBLAS split-K by batching the K slices** for the denoiser's N = 768 projections: 1-4 us a
  block, less than the consumers' extra reads would cost.

- **Hand-written skinny GEMMs for the denoiser's 68-row projections**, three designs: split over K
  with per-slice f32 partials (the consumers to sum them) - 5.2 / 6.7 us against cuBLAS's 8.2 /
  10.8 for the N = 768 projections, but no better for N = 3072, so ~5% of a 68-token fold after
  the consumers' extra reads; the same, pipelined - no faster; no split, every block streaming its
  columns' weights over the whole K - 15 against 9 us, each block re-reading all of X from L2.
  cuBLAS's own tiling and split-K searches (781 configurations) found nothing faster either.
- **A fourth skinny GEMM: split over K across the WARPS of one block**, each warp double-buffering
  its own K slice, the partials summed in shared memory (no second kernel, no cross-block
  reduction): slower than cuBLAS at every tiling swept - 11-25 us against 7.9 for 68 x 768 x 3072,
  7.2 against 6.7 for N = 768 - and slower the more blocks it has: every block reads all of X.
- **The next block's weights prefetched into L2** while the current block runs: the 68-row GEMMs
  are not bandwidth-bound at all - the same GEMM with its weights hot in L2 is 8.9 against 9.4 us
  cold, and 8.1 us for N = 768 either way.
- **The pair residual in bf16** (AF3's own activation precision; the f32 residual is half of every
  pair kernel's read-modify-write). Measured before building it, by pointing two kernels' residual
  at bf16 with the traffic right and the numbers wrong, at 1044 tokens: the triangle's output
  kernel 170 -> 138 ms, the fused transition 201 -> 201 (its arithmetic binds). Extended to the
  other pair kernels that is ~4% of a trunk pass - not worth templating every pair consumer on the
  storage type and moving every fold's numerics.
- **The grid attention skipping its padding**: at 261 tokens a row's last 64-query block holds 5
  real queries and its last 64-key tile 5 real keys. Warps whose queries are all past the end
  computing nothing (they still load and wait): 0.190 against 0.191 ms at 261, 6.97 against 6.89
  at 1044. Adding the key tail (groups of keys wholly past the end skipping their products, inside
  the unrolled loops): 0.206 and 8.2 ms - the branches cost the kernel more than the work saved.
- **The denoiser's token attention at mid sizes, three ways** (261 tokens: 80 blocks of 64
  queries, 11.4 us for 0.21 GFLOP; the kernel costs ~3.6 us plus ~1.6 us a 64-key tile): the keys
  split over blocks with a merge kernel (flash-decoding) - 15.7 / 21.9 / 27.6 us against 11.4 /
  18.6 / 24.7 at 261 / 400 / 522; three to six cp.async stages - flat, then worse past 400; and
  two warps a 16-query group, each over half of every tile, merged in shared memory - within
  noise of the plain kernel, better at some sizes and worse at others.
- **The outer product mean's product straight into the output GEMM's layout** (a strided-batched
  GEMM over query tokens, the output weight's rows permuted to match): its m = 32 tiling ran
  0.84 ms a call against 0.5 for the GEMM and permute it replaced.
- **Grid attention without bounds checks** (inputs padded so loads past n read finite values):
  7.22 against 6.89 ms - at 125 registers the kernel is one register from losing a block an SM.

- **A short-M GEMM for the denoiser's projections** (2026-10-15; standalone, in CUDA graphs, real weights in a 64 MB
  ring so none is L2-resident). At 68 tokens cuBLAS takes ~9 us for every one of the block's four shapes (768x3072
  9.9, 768x768 8.4, 1536x768 11.7) against weight-read floors of 3.2 / 0.8 / 1.6 us - a grid of a few dozen 64x64
  tiles each walking the whole K, latency-bound; cuBLASLt's heuristic offers no split-K, and forcing split-K over every
  algo, tile and split count of 2-32 is slower (11.9 / 13.9 / 16.0 us: its reduction is a second kernel). Three
  hand-written forms, every one right to 2e-5: split-K over blocks reduced by the last block of a slab **30-54 us**
  (the reduction a serial chain of L2 reads in one block - ncu: 1.7% compute, 9% L2); K over a block's eight warps
  reduced in shared memory 16-29 us (no pipelining: each warp's 16-wide step waits on its own loads); split-K with
  f32 atomics plus a conversion 13-21 us (a graph node is ~2-3 us here before it computes). So cuBLAS is near what a
  separate kernel can do at this shape; the lever left is fewer nodes a step (a block's GEMMs and elementwise work in
  one persistent kernel), not a better GEMM.
- **The denoiser's 48-wide attention on `flashGrid2R`** (2026-10-15, `--bench-ops`, one transformer block, no mask as a
  fold runs it): slower at every size - 68 tokens 9.5-11.2 against the split kernel's 5.2 us, 261 16.6 against 11.0, 600
  36.8 against 25.9, 1,000 110 against 54, 261 x 5 samples 35.3 against 22.9 - its two query tiles a warp hold twice
  the 48-wide accumulators (the 16- and 32-wide heads are why it exists). And the shipped warps/key-tile rule is within
  10% of the best arm at one sample (600: 27.5 against 8 warps' 25.9; 1,000: 59.5 against 4 warps' 53.8) - the
  attention is ~17% of a step, so a sharper rule is 1-2% of the diffusion and not taken.
- **Five more forms of the grid attention's flash kernel** (`flashGrid2K`-`6K`, 2026-10-03, against the
  shipped `flashGridHalf<32, 4>` on random grids of 4 heads of 32, arms interleaved): QT query subtiles
  a warp over a ring of K/V/bias stages with one barrier a tile; rows of warps sharing one bias tile;
  the bias accumulated by the tensor cores (S = I . B + Q K^T, read by `ldmatrix.trans`) with each copy's
  pointer advanced rather than recomputed; the same with one barrier; and each warp pipelined across
  tiles (tile t+1's scores before tile t's softmax). None beat it: 7.02 ms at 1044 tokens against 7.08
  for the best (v5) and 7.95-9.62 for the pipelined form; 0.191 against 0.191 at 261; 0.849 against
  0.854 at 512. Nsight Compute had the old kernel L2-bound and latency-bound together (L2 81% busy, one
  eligible warp a scheduler); the forms that cut its instructions (2.17 -> 1.86 G at 1044) moved the
  stall rather than removing it. The one place a form won is a MASKED grid - 0.209 against 0.231 ms at
  261 (v4) - which a fold with every token real never runs.

## What the grid attention's time was

Without a profiler on this box, by counting SASS: the kernel issued ~800 integer instructions a
tile (the cp.async addresses, recomputed every tile in a strided loop the compiler could not
unroll) against 36 tensor-core MMAs. Compile-time trip counts and 32-bit offsets, the bias as S's
starting value, f16x2 exponentials straight into the P fragments, P's row sums as one more MMA,
and a tree for the row maxima: 8.07 -> 7.47 ms at 1044 tokens (`--bench-grid=1044`).

The triangle contraction runs in a padded np x np space (np a multiple of 8): cuBLAS's GEMM is
twice as fast on an aligned size (1044: 5.4 against 2.7 ms the pair of them). A multiple of 32 was
the first choice and padded the fused kernels' rows for nothing (68 tokens: 96^2 rows against 72^2).


## Device memory: what a fold holds

`--mem` prints the device in use at each phase and the largest scratch buffers.

- **The transformer's conditioning GEMMs are no longer precomputed over every step.** They were held
  for the schedule up to a 4 GB budget - rows x 24 blocks x 6C halves, **3.0 GB at 68 tokens x 200
  steps and 2.3 at 525 x 25** - for 2% of the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at
  68 x 25 (52.0 against 52.8), and a LOSS at 262 and 525 (71.5 against 69.9, 101.3 against 98.1),
  interleaved on the A100. The diffusion phase now peaks at 5.31 GB at 68 x 200 (was 8.32) and 7.63
  at 525 (was 10.54). The single conditioning's precompute stays: it is 42 MB at 68 x 200.
- **A large input gives scratch back as it goes**, where it used to hold every stage's buffers to
  the end. At 1048 tokens the trunk peaked at 12.88 GB with the template stack's five pair tensors
  (1.4 GB), the MSA attention's and the recycled-pair LayerNorm still held through the pairformer, and
  the diffusion at 11.31 GB with the preparation's pair LayerNorms and per-super-block logits (1.4 GB)
  held through every step. Now **10.47 and 9.89 GB**. The diffusion's releases cost nothing measurable
  and run whenever the pair is over 128 MB; the trunk's cost the recycles their graph and a
  reallocation a pass - 2.5% of the trunk at 525 tokens, 0.3% at 1048 - so they run only where the
  pair is short of room (`shortPair`; see "The big-input line" below). Releasing the
  conditioning's chunk buffers too (`dc.f2*`, `pt.*`) was measured and not taken: they are CHUNK-sized
  at any length, and reallocating them cost 16 ms of a 100 ms diffusion at 525 tokens.
- **The grid attention takes every row in one pass only while its q/k/v/gate are a 32nd of the
  card** (it was a fixed 4 GB): whole is 3.3% of the trunk faster at 262 tokens and 4.8% at 1048, and
  at 1048 it is the 1.13 GB the row chunks do not hold - nothing on 40 GB, and the difference between
  fitting and not near a T4's 15.
- **A concatenated weight's f32 copy is given back once its f16 one exists** (`CONCAT`, `Wh`):
  the q/k/v/gate and paired projections are built by concatenating the file's tensors, and the fast
  path reads only the f16 result, so the f32 copy - 585 MB of AF3's - is queued and freed at the next
  phase boundary (one drain, not one a weight: freeing each at once was 27 ms of a cold 464 ms
  trunk), and rebuilt exactly from the file by a later W() if anything asks. AF3's peak at 262 tokens
  7.06 -> 6.58 GB, every fold byte-identical across the AF3 lineage, a cold fold ~7 ms slower.
  🔴 **IT FOUND A BUG BY MOVING THE ALLOCATOR**: rosettafold3 alone came out 0.12 A different, and
  the cause was its chirality gradient launched over half its atoms (a 128-thread launch counted at
  256 a block), the rest read from whatever memory the buffer landed in - a fold that depended on
  the memory layout, invisible until the layout changed.
- **What is left at the floor is the weights, twice**: the file's f32 device copy and, on `--fast`,
  its f16 mirror (3.8 GB in use at "trunk built" with 0.04 of scratch). ef2 drops the ESM-C
  tower's f32 copy after mirroring (`compactWeights`, 2.2 GB) because its tower reads only the mirror.
  af3 cannot do that blind: layer-norm scales, biases and the f32 conditioning GEMMs read the f32
  copy, and a path a first fold did not take (templates, an alignment, a ligand) may read one later -
  so it wants the set of f32 readers named, as ef2's `towerHalf` names its own.

## How large a fold fits

Measured on the A100 (40 GB, `peak` sampled from the device every 0.1 s, one fold, 25 steps, single
sequence). On a card short of room (`shortPair`, below) every stage gives
back what it alone used as soon as it is done, and what is read once is computed in row chunks rather
than held whole: the recycled pair (handed to the next pass rather than copied, freed once the
embedder has read it), the embedder's and the template query's normalised pairs, the template stack's
output norm (in place) and its 64-channel triangle buffers, the pair track's scratch before the next
pass's template stack, the conditioning pair after the diffusion is prepared, the encoder's and the
transformer's normalised pairs (the transformer's a super block and a chunk of rows at a time), and
the confidence stack's scratch before its heads. Every fold measured byte-identical to the build
before - the chunking changes no sum.

| tokens | peak, start of the pass | peak now | whole fold |
|---:|---:|---:|---:|
| 1572 | 15.9 GB | **10.2 GB** | 23 s |
| 2096 | 24.7 GB | **13.9 GB** | 49 s |
| 2620 | 36.0 GB | **19.2 GB** | 91 s |
| 3144 | 37.8 GB (after the first round) | **25.6 GB** | 149 s |
| 3668 | - | **33.6 GB** | 242 s |

The peak is now about **4.4 GB + 2.17 GB per million token pairs** (it was 3.36), so the ceiling is
**~2200 tokens on a T4** (15 GB) - measured: with a second process holding all but 14.6 GiB of this
card, 2200 folds and 2250 runs out, where 1725 was the limit before - **~2850 on an L4** (22.5 GB),
**~4000 on a 40 GB A100** (3668 measured), and more on an 80 GB card, where time is the constraint
(the trunk grows as the cube: ~4 minutes at 3668). 🔴 Past ~4096 tokens a pair tensor at 128
channels is more than 2^31 elements, so any kernel indexing it with an `int` overflows; not audited.
`--mem` prints the device at every stage of the trunk; the peaks hunted here were INSIDE a
phase (the diffusion's preparation held the conditioning pair, two normalised copies of it, the
per-super-block logits and the 24 cached biases at once - 12.4 GB of scratch at 2096 tokens), which
the per-phase lines alone could not show. The WebGPU page stops earlier and for a different reason:
every pair-sized dispatch binds `tokens^2 x channels` floats against a 2 GiB binding limit on NVIDIA,
so 2047 tokens for AF3 and 1023 for IntelliFold-2.

### 🔴 The big-input line is the card's FREE memory, not a 64th of it

`shortPair` - the switch every big-input path above hangs off, and the one that also takes the recycles' CUDA
graph away - was "the pair over a 64th of the card": 1118 tokens for AlphaFold 3 on 40 GB, **646 for OpenDDE and
560 for IntelliFold-2**, whose pairs are 3-4x wider, with the card two-thirds empty either way. It is now **18x the
f32 pair against the room this process had at its first ask** (free memory, held scratch counted, a 20th of the
card spare; fixed then, so a warm fold decides as a cold one does, and a second process holding memory moves it
where a card fraction could not). The ordinary paths peak at 14-15x the f32 pair beyond what is resident by then
(AlphaFold 3 32.7 GB at 2000 tokens on a 2.05 GB pair, OpenDDE 16.3 GB at 765 on 0.90). On this A100 the room
reads 32-35 GB, so the line is ~1940 tokens for AlphaFold 3, ~1090 for OpenDDE, ~930 for IntelliFold-2 and ~1360
at 256 channels. `LOCALFOLD_SHORT_PAIR_TIMES=0` was the old rule (arm removed in 40aeaf6).
One fold, 25 steps, single sequence, the two rules (2026-10-07):

| | tokens | old rule | free-memory rule | peak |
|---|---:|---:|---:|---:|
| AlphaFold 3 | 1905 | 50.5 s | **28.3 s** | 11.3 -> 30.3 GB |
| OpenDDE | 765 | trunk 17.75 s | **12.77 s** | 14.2 -> 16.3 GB |
| OpenDDE | 1080 | 43.9 s | **37.8 s** | 20.7 -> 23.3 GB |
| IntelliFold-2 | 920 | 38.3 s | **32.3 s** | 11.6 -> 22.1 GB |
| protenix2 | 1345 | 34.6 s | **29.4 s** | 10.1 -> 23.2 GB |

🔴 **AND PAST THE LINE THE PENALTY WAS THE ALLOCATOR, NOT THE BIG-INPUT KERNELS.** At 2000 tokens the big-input mode's
kernels took 8.09 s of GPU time a pass against the ordinary mode's 8.25 - the GPU sat idle 45% of the pass. Each block
gave the triangle's whole-form planes back and the grid attention allocated its own afresh, a synchronous `cudaFree`
and a `cudaMalloc` of a 4.1 GB `grid.qkvg` - and a `cudaMalloc` past 2 GB is not cheap here (1 GB 0.9 ms, 2 GB 37 ms,
4 GB 145 ms). **The named scratch now comes from one stream-ordered pool that keeps what it is given back**
(`scratchPool`, common.cuh): the release hands the triangle's pages to the grid attention's buffers in 0.01 ms, and
the pool reserves the most any stage asks for, not the sum. Its idle pages count as free to every question asked of
the card (`deviceMemInfo`), and a plain allocation refused while it holds some trims it and asks again
(`devMalloc`). Byte-identical:

| | before | the pool | peak |
|---|---:|---:|---:|
| AlphaFold 3, 2000 tokens | 55.2 s | **31.2 s** (the ordinary paths: 31.7, at 32.7 GB) | 11.8 GB |
| IntelliFold-2, 960 | 40.4 s | **36.4 s** | 11.8 GB |
| AlphaFold 3, 1100 on a simulated T4 (big-input paths) | 17.3 s | **8.6 s** (the ordinary paths: 9.0) | |

Keeping the three updates' scratch instead (no release when the card holds it) was the first fix and measured the same
31.3 s at 19.0 GB, so the release stays and the pool makes it free. 🔴 **A POOL MAY NOT BE ASKED ITS SIZE WHILE A
STREAM CAPTURES** ("operation not permitted when stream is capturing" out of `roomFor` inside a recycle pass's
capture), so there `poolIdle` gives the last answer, which the eager pass the capture repeats was given.

**A wide model's big-input paths take its bf16 pair too** (the grid attention's streamed LayerNorm and the single
track's chunked pair logits were the two that read it as f32, so past the line its pair went back to f32):
IntelliFold-2 at 960 tokens 36.4 -> 35.1 s, against 34.1 on the ordinary paths. The gates' big lane moves by the bf16
pair and no further (OpenDDE 6MRR 1.083 -> 0.936 A, where its ordinary lanes read 1.081 and 0.939).

🔴 **OpenDDE's CEILING ON 40 GB WAS ~1100 RESIDUES AND IS PAST 1450 NOW, AND NONE OF IT WAS THE TRUNK.** Its second
token space (~2 structural tokens a residue) holds f32 [pairs, 384] tensors of 7.7 GB at 1150 residues and 12.2 at
1450, and three stages held several at once: the confidence head's working copy, symmetrised and LayerNorm'd pairs
beside the refined one (four whole copies - the PAE and PDE heads are per pair, so they run in row chunks now, and the
fold's last head works on the refined pair in place instead of copying it); the expander's two work buffers, held
through the refiner after it (given back now); and those same two buffers beside the 12.2 GB pair they build (in
chunks of the role-sorted order where they do not fit - only there, since a GEMM over other rows may round
differently). Every fold that fitted before is byte-identical, four samples across two seeds included. 1150 residues
41.9 s at 22.3 GB, 1300 57.3 s at 26.3, **1450 73.9 s at 30.8**.

Most of it is not the bf16 pair: OpenDDE at 765 with `LOCALFOLD_PAIR_F32=1` on the ordinary paths was 13.0 s (arm removed in 40aeaf6).
🔴 **AND THE FIRST RUN PAST THE OLD LINE RAN OUT OF MEMORY, IN A STAGE THE PAIR DOES NOT SIZE**: OpenDDE's
structural expander works in its second token space (~2 tokens a residue) and takes two f32 [pairs, C] buffers
there - 6.8 GB each at 1080 residues - which ran beside the trunk's ordinary-path scratch because only the big-input
mode gave that back between stages. The trunk's scratch now goes back BEFORE the expansion whenever the pair is over
128 MB (`tightPair`), as it already did after it.

🔴 **KNOWN: `foldFits` DOES NOT SIZE OpenDDE's SECOND TOKEN SPACE** (measured before its ceiling moved, below - the
numbers here are a simulated T4's). It asks by residues, and OpenDDE's sampler and
confidence head work over ~2 structural tokens a residue. Under a simulated T4 (all but 14.6 GiB held, its
shared-memory limit, register-staged flash) OpenDDE folds 500 residues (971 structural tokens, ~11 GB) and runs out
at 600 (1167: `dc.sym` wants 2.09 GB) - in both big-input rules, so not the line above - while `foldFits` would admit
~2000. A constant does not fix it: the structural stages hold ~5x their pair on the T4's unfused kernels and ~2.5x
on the A100's (1080 residues, 23.3 GB), so one number either admits the T4's failure or refuses folds the A100
runs. The reader gets an error either way, a late one instead of an early one.

### `--recycle-tolerance`: the page's AF3 early stop, as an option (off)

`--recycle-tolerance=<A>` stops recycling once two consecutive passes moved the distogram's predicted distances
(the expectation over its bins, every pair) by less than that RMS - the criterion docs/AF3.md built for the page and
ships at zero, ported as it stands (shared/af3/feature-convergence.js; two passes and not one because GB1's trunk dips
under 0.5 A and then moves 1.09). Each pass computes the distogram once more and reads one number back. **Off by
default and not wired into the worker**: dropping recycles is a default for the page to decide, and the threshold is
not calibrated (2026-10-07). At 0.5 A, 25 steps, a warm fold:

| input | recycles | trunk, off | at 0.5 A | passes | CA RMSD to the full run |
|---|---:|---:|---:|---:|---:|
| 5CAJ, alignment (pLDDT 95) | 3 | 367 ms | 292 | 3 of 4 | 0.037 A |
| 5CAJ | 10 | 1005 | 295 | 3 of 11 | 0.072 |
| 1TIM, alignment (pLDDT 95) | 3 | 1176 | 901 | 3 of 4 | 0.053 |
| 1TIM | 10 | 3251 | 905 | 3 of 11 | 0.208 (3 against 10 recycles with no stop: 0.190) |
| OpenDDE 765, single sequence (pLDDT 44) | 10 | 34.9 s | 9.6 s | 3 of 11 | 14.4 (3 against 10 with no stop: 6.8 - the sampler, docs/AF3.md) |

Every input converged at the earliest pass the rule allows (0.02 A on the confident two, 0.23 on the low one).

### 🔴 5,000 tokens on a 40 GB A100

`./cf-af3` folds a **5,000-token** chain on this A100 at a **35.0 GB** peak in 12.2 minutes (trunk
11.0, diffusion at 100 steps 1.0, confidence 0.2), every consecutive CA-CA in band (median 3.913 A).
4,192 tokens: 34.4 GB, 6.5 minutes. What it took, beyond the stage releases above - each only on a card
short of room, so a fold that fits runs exactly as before (68, 262 and 1572 tokens byte-identical):

- **the recycled pair is re-embedded IN PLACE**: each pair row's new value reads only the same row of the
  last pass, so its LayerNorm and projection are taken a chunk of rows at a time and the rows overwritten
  - no second pair (9 GB at 4,192 tokens), and the first pass starts from a zeroed pair.
- **the diffusion's conditioning pair is STREAMED**: each chunk of its rows, once transitioned, goes
  straight into the encoder's pair projection and the transformer's f16 LayerNorm'd pair; the f32 pair
  (9 GB at 4,192, beside the trunk's) never exists. It was the peak hidden inside the preparation.
- **the triangle multiplication in output blocks** and **the diffusion biases per super block** where
  the whole forms do not fit with an eighth of the card to spare (`roomFor`) - both cost time, so the
  card's free memory decides, and whichever form runs gives back the other's buffers first.
- **the template stack's sum is its one pass's activation** when only one pass counts (no templates, or
  one) - exact, and at every size; the MSA row attention's and the template query's LayerNorm'd pairs
  in row chunks; the f32 logits of the diffusion transformer only on the f32 path that reads them.

🔴 **A 25-STEP SAMPLER IS NOT CONVERGED PAST ~2,000 TOKENS, AND THAT IS NOT THIS PASS.** A 2,096-token
fold at 25 steps put 294 of 2,102 consecutive CA-CA distances out of band on the path from before any
of this; at 100 steps, 0. The large folds here are checked at 100 steps, which at these sizes is cheap.
🔴 **AND A COMMA IS NOT A CHAIN BREAK HERE**: `--sequence=A,B` exports one chain with an unknown residue
between, which is why these "repeats" are one chain.

`--big` ran every big-input path at any size (removed in 6809482); 6MRR through all seven AF3-lineage models agreed
with the ordinary paths within rounding (0.738 A for AlphaFold 3 either way).

### 🔴 And on a T4: 2,900 tokens

Simulated on this A100 as a T4 sees it - `--smem-limit=65536` (its 64 KB of shared memory, so the
fused triangle and grid kernels step aside for the unfused ones, as they do there), `--flash-reg=1`
(its register-staged flash kernel; both hooks removed in 6809482) and a second process holding all but 14.6 GiB - a T4 folds **2,900
tokens** (3 minutes of A100 arithmetic; clean geometry at 100 steps) where it folded 2,000 before this
pass. What the T4's own paths needed beyond the A100's:

- **the unfused grid attention's LayerNorm'd pair is not kept** - per pair position, so the bias pass and
  each chunk take it again from the pair (a column chunk gathered transposed first): safe in place, since
  a row chunk writes only its rows and a column chunk only its columns.
- **the trunk's pair PARKED in pinned host memory** while nothing reads it: during the template stack
  (one pass: the pair is read for the query before and for the output after) and through the sampler
  (back for the confidence head). Only where the card is short (`parkWorthIt`), since it crosses PCIe.
- **the sampler's per-step conditioning is not precomputed** where it does not fit: steps x tokens rows,
  1.8 GB at 100 steps and 2,900 tokens.
- the 64-key branch of the grid flash kernel checks its own shared memory - it asked for 66 KB at 4 warps.

🔴 **AND NOW 3,200** (4 minutes of A100 arithmetic, clean at 100 steps): the blocked triangle gives its
fixed operand back at the end of every call rather than at the end of a stage, since the MSA attention
of the next block peaks beside the pair too. At 3,500 the operand itself (3.1 GB) no longer fits beside
the pair (6.3 GB) and ~1.8 GB of weights. Before this:

At 3,200 the MSA stack was what stopped it: the pair (5.2 GB), the blocked triangle's fixed operand (2.6 GB)
and ~1.9 GB of weights. The next levers are 2-D tiles for the triangle (the fixed operand a quarter the
size, recomputed four times - the projection is a tenth of the contraction's arithmetic) and dropping the
file's f32 copy of tensors only read through their f16 mirror.

### 🔴 6,000 tokens on a 40 GB A100

**6,000 tokens folds** at a 37.7 GB peak in 19.9 minutes (trunk 18.1, diffusion at 100 steps 1.4,
confidence 0.4), every consecutive CA-CA in band (median 3.885 A). Each attempt failed at the next holder
and each holder had the same shape - a pair-sized intermediate kept whole for a reader that wants rows:

| attempt failed at | what held | now |
|---|---|---|
| the pairformer's single attention | `[heads, n, n]` pair logits, scores and probabilities (6.9 GB) | blocks of query rows, each block's pair logits from its own pair rows |
| the MSA stack, pass 2 | the MSA attention's pair-sized buffers through the block's pair track | given back as the attention ends |
| the grid attention's bias | its 16-column projection of the whole pair (2.3 GB) | in chunks of pairs, each laid into the bias |
| the distogram | `[pairs, bins]` logits and their half (9.2 GB each) | blocks of rows: a row's logit is its own half plus the transposed pair's |
| the diffusion's preparation | the trunk's pair (18.4 GB) beside the f16 LayerNorm'd pair | the pair parked BEFORE the preparation, which reads it from the host a chunk at a time |

Past 2^32 elements in one pair tensor (4.6e9 here) nothing overflowed: the indices are 64-bit and the
per-channel ones stay under 2^32 to 65,536 tokens. The fixed cost at this size is the trunk's pair
itself (18.4 GB in f32) and the blocked triangle's fixed operand (9.2 GB), which must be whole: a
2-D tiling would read pair entries earlier tiles had written.

### 🔴 7,900 tokens on a 40 GB A100: the pair stays bf16 past the trunk (2026-10-09)

**7,904 tokens folds on this 40 GB card** (one pass and 4 steps for the measurement: 41.2 GB peak in the trunk, 36.1 in
the diffusion, 23.3 in the confidence head; a trunk pass 9.0 minutes), where 6,000 was the ceiling. The trunk's pair
was already bf16; past the trunk it was widened to f32 (`pairToF32`) for the distogram, the diffusion and the
confidence head - 18.4 GB at 6,000 tokens, 51 GB at 10,000, and the widening held both copies at once. On a card
short of room (`pairStays16`) it stays bf16 and every reader takes bf16 rows: the distogram's contacts (a gathered
bf16 transpose), the streamed diffusion preparation (each chunk widened as it is copied, from the device or from the
parked pair), and the confidence head (its pair bf16, its blocks under `PAIR16`, its heads widening a chunk of rows).
**The structure is byte-identical** (the diffusion reads exactly the values the widening made); the confidence head
storing its pair in bf16 moves PAE by at most 0.12 A and pLDDT by 0.06 on 6MRR under `--big` (since removed). Every fold
off the big-input path is byte-identical. Not for OpenDDE (its expander reads f32), which widens as before.
**boltz2 takes it too**: its confidence head re-embeds the trunk's pair, whose one read is a row-wise LayerNorm, so on
the last confidence call the re-embedding works in the trunk's own bf16 pair in place, and a bf16 copy for earlier
samples (6MRR under the since-removed `--big`: coordinates identical, PAE within 0.20 A, pLDDT 0.03). **rf3 takes it too, and its trunk is bf16 now at every size**: its grid attention's biases
(gating query, output projection) kept it on an f32 pair, though the unfused kernels its biased heads run take a bf16
pair (the output bias added in f32, the sum laid in by `addGridK<PT>`); its global norm takes one as well. 6MRR 1.767
-> 1.780 A at pLDDT 81.42 -> 81.43, 5CAJ self-templated 0.075 A both ways, the trunk 1507 -> 1430 ms at 494 tokens -
and the norm's live-row count, a single GPU thread looping over every pair, moved into its parallel pass. What it took beside that, each found by folding past the old line:

- **the confidence heads' logits a chunk at a time**: `[pairs, 64]` f32 is TWICE a 128-channel f32 pair (25.6 GB at
  10,000), held whole only to be reduced to the PAE, the PDE and the pTM term - now each chunk's logits are reduced
  as they are made. Exact for the PAE and pTM and the pre-symmetrised PDE; AF3's PDE symmetrises after the projection
  (l_ij + l_ji), taken chunked through linearity as W (LN(z_ij) + LN(z_ji)) - 0.0008 A of rounding, and the PDE
  reaches no output file.
- **the trunk's pair allocated bf16 from the start** (`makeTrunk`): it was allocated f32, zeroed, then swapped -
  a 24.5 GB transient at 6,916 tokens, and 51 GB at 10,000, which does not allocate at all.
- **the pair parked before the diffusion when the PREPARATION does not fit beside it** (`diffusionPrepBytes`: the
  f16 LayerNorm'd pair, the encoder's projection, a super block of biases), not when the pair alone does not: asked
  for the pair alone, 6,916 tokens kept its 12.2 GB pair on the device and ran out in the preparation.
- **the bias cache counting only what its need includes**: a streamed preparation's handed-in f16 pair (12.2 GB) was
  counted as room toward the biases and admitted ones that did not fit.
- **the summary file in one pass over the pairs**: every chain's and chain pair's pTM/ipTM rescanned all n^2 pairs
  through a `std::function` - minutes at 6,916 tokens in 28 chains. Now each anchor's row is summed per chain once;
  every summary checked byte-identical (calmodulin's five chains, TetR+DNA's four, RNase B's two, 1BRS, 1TIM).

`foldFits` sizes a fold on this path at **1.15x the f32 pair** (measured 1.16 at the edge, the trunk's bf16 pair and
the blocked triangle's f16 operand being its floor), so it admits ~7,700 tokens on 40 GB and, by the same rule,
**~10,900 on an 80 GB card and ~12,000 on Colab's 96 GB RTX PRO 6000** - not measured there. The trunk is the time:
a pass was 9 minutes at 7,904 tokens (the grid attention's flash kernel half of it, at ~40% of the tensor cores' peak
with heads 32 wide: its exponentials cost as much as its matrix work) - see the next section for what it is now.

### 🔴 8,300 tokens on a 40 GB A100, and why not 9,200 (2026-10-15)

**8,300 tokens folds on this 40 GB card, admitted by the fit check (~8,309), where ~7,900 was the line.** Found by
folding past the check (`--no-fold-fits`, since removed in 6809482) and reading what ran out:

| ran out at | what | now |
|---|---|---|
| 8,600 (by 50 MB) | the blocked triangle's whole `b` beside the bf16 pair - two pair-sized tensors | **the limit**: `PAIR16_FUSED_FIT_TIMES` 1.06 of the f32 pair where the triangle runs fused in bf16 (an FP8 card's TN form and a T4's unfused one keep 1.15 until measured) |
| 9,200 (with `b` banded) | the template stack's f32 activation made beside the bf16 pair | the pair **parked before** the activation is made, its query read from the parked (pinned) copy; the stage's end relu'd, scaled and taken to f16 before the pair comes home |
| (at the limit) | the diffusion's biases, a super block's four planes rebuilt each step | **one block's** plane, rebuilt at each block, where a super block's set does not fit beside the f16 pair - bit-identical |

🔴 **`b` CANNOT BE MADE IN BANDS OF k, AND 4632f67 DID - IT FOLDED THE WRONG MODEL.** Banded, `b` is made afresh for every
block of output rows, and each block's output is added into the pair before the next block reads `b` from it: every block
after the first contracted against a partly updated pair. Whole, `b` is made once before any write, which is the model.
It took 9,200 tokens through the trunk (739 s) and nothing in a fold showed it: 5CAJ moved 0.19-0.29 A, and the block
width ALONE (whole `b`, 64 rows against 1,024: a different GEMM shape) moves that fold 0.27 A, so the error sat inside the
fold's own sensitivity - and the crystal RMSD (2.098 / 2.113 A) could not see it either. **A blocking that reads what it
writes is caught by reading the code, not by a fold.** Banding correctly needs the update kept out of the pair until the
last block - a second pair-sized buffer, the memory being saved, or the host (~2 x 21.7 GB over PCIe a triangle at 9,200).

**Nothing changes below the old line**: 1,850 tokens 6.55 against 6.61 s, bit-identical; 7,800 tokens 352.5 against
353.4 s (its template stage takes the parked path, so its end in f16 moves the fold).

**And a fold near the line was 40% slow, which was the triangle's blocks**: with a 16th of the card kept spare beside
`b`, 8,300 tokens ran 100-row blocks, cuBLAS took its small tiles, and the triangle's GEMMs were 238.7 s a pass against
60.5 at 7,800 (nsys, one pass). A 64th kept: trunk **545.7 -> 398.8 s**, the fold 592.6 -> 434.0, the confidence head
42.4 -> 30.8 - the cubic's ~390 - and 7,800 323.6 -> 318.3. The unfused grid attention (the template stack's) now takes
chunks as wide as what is free, as the fused one does: 1,072 launches a pass at 8,300, ~2 s.

### 🔴 A big fold's speed: 1.9x at 7,657 tokens (2026-10-09)

The same 7,657-token fold (31 chains of 1TIM, one pass, 100 steps, this 40 GB A100), against the commit before:

| | before (e03ca8e) | now |
|---|---:|---:|
| trunk pass | 524.7 s | **325.9 s** |
| diffusion, 100 steps | 136.5 s | **21.2 s** |
| confidence | 36.8 s | **25.8 s** |
| whole fold | 701 s | **376 s** |

pLDDT 32.76 against 32.79, CA-CA median 3.682 both, the structures 0.549 A apart over 7,657 alpha carbons (a
single-sequence complex at pLDDT 33). Every big-input path checked against the ordinary one at 5CAJ under
`--big` (since removed; 0.003-0.005 A) and at 2,964 tokens (0.111 A, CA-CA identical). What moved:

- **the blocked triangle on the whole form's kernels** (`triangleBlockedFused`, `RectMap`): triIn256K over the whole
  plane for b alone and over each block's rectangle for a and its gating rows, a bf16 contraction, triangleOutK over
  the rectangle - where the blocks ran an LN, a GEMM and a transposing gate a chunk and five passes on the way out.
- **the contraction past 1e10 multiply-adds a channel on cuBLASLt's single-matrix pick** (`bf16Gemms`): cuBLAS 12's
  batched heuristic turns to 64x64 tiles there, 80-150 TFLOP/s against 260-277 - 92 s of a 6,916-token pass.
- **the chunked grid attention's chunks as wide as what is free** (to 256 rows), and a block order that shares the
  bias tile past 3,500 tokens (byte-identical).
- **the streamed diffusion's biases in one tensor-core kernel** (`pairBiasSuperK`): projected and laid out together,
  the f32 flat chunk never made - the layout alone was 173 ms of a 213 ms step at 2,964 tokens.
- **the template stack's 16-wide attention on flashGrid2R** (1.35-1.75x).

The flash kernel itself is now two thirds of a pass (163 of 247 s at 6,916 tokens) and did not move: three warps a
block, key tiles of 32-80 and a bias-sharing order are all level or behind at 6,000 tokens - in Nsight Compute it is
latency-bound at 168 registers a thread with the L2 66% busy. At 10,000 tokens a pass is ~12 minutes by n^3.

### Several GPUs on one fold (in progress, 2026-10-10)

`./cf-af3 --gpus=N|all ...` folds one job across N GPUs: one process a GPU (multigpu.cuh - CUDA IPC
buffers, a host barrier under /dev/shm, explicit peer copies, so NVLink and plain PCIe boxes both work), each with
the port's single-device state unchanged. **Phase 1 (this):** every rank holds the whole trunk pair; each pair
update - both triangle multiplications (their blocked forms), row and column grid attention (their chunked forms)
and the transition - computes this rank's share of its output rows or columns and the others' shares are copied in.
The rest of the trunk runs whole on every rank (deterministic, so the copies stay identical); diffusion and confidence
run on rank 0 after the trunk. CUDA graphs are off (a capture cannot hold a host barrier); chai-1, OpenDDE, `--serve`
and repeated folds are refused by name. Rank 0 alone featurises and fetches (the others wait on a lock and fold from its
input directory), so a search runs once. **Phase 2 - the default with several GPUs (`LOCALFOLD_MG_SHARDED=0` kept
phase 1; arm removed in 40aeaf6): the trunk on a sharded pair** - each rank
holds only its rows (shares of the 16-padded length), through the embedding (in-place recycle), the template stack
(its own 64-channel tensor sharded too), the MSA stack (outer product mean on held rows; the pair-weighted MSA
attention for held tokens, then the MSA's columns all-gathered) and every pairformer block (sharded.cuh: the triangle
outgoing against an all-gathered `b`, the incoming as the outgoing form on z^T, row attention with an all-gathered
bias, column attention as row attention on z^T with the bias flipped, all-to-all transposes between; the single track
on held query rows, its output all-gathered) - and **the diffusion**: the conditioning streamed over held rows off the
bf16 slab, the encoder's pair projection all-gathered (its atom windows read arbitrary token pairs), every block's
token-attention bias made for held query rows only (the largest tensor of a big fold: 768 bytes a pair), and the token
attention over held queries (flashGridHalf's query range), its output all-gathered each block; the sampler itself
runs on every rank. After the sampler rank 0 gathers the pair for the contacts, the confidence head (not sharded yet:
~34 GB at 10K tokens) and the files. Refused by name for now: chai-1, OpenDDE, `--frames`, `--recycle-tolerance`,
`--save-embeddings`/`--save-distogram`, more than ten seed x sample runs, a padded (masked) token set in diffusion.

Checked with the ranks sharing this one A100 (`--gpu-map=0,0`, removed in 6809482 with the shared-card fences): phase 1 - 5CAJ self-templated 0.003 A from
the single-GPU fold on 2 ranks (rf3 0.008); 1TIM dimer on 3 ranks, pLDDT/pTM/ipTM identical; 6MRR boltz2 0.022 A,
intellifold2 0.007, protenix2 0.062. Phase 2 - 5CAJ self-templated 0.009 A on 2 and 3 ranks (boltz2 0.026, protenix2
0.002, rf3 0.004); a 59-residue query with 1,024 MSA rows 0.007 A on 2 and 3; with the diffusion sharded too the
same: 5CAJ 0.009 A on 2 and 3 ranks, boltz2 0.022, protenix2 0.002, rf3 0.009, the MSA fold 0.007. Speed is not measurable here (the ranks share one card and meet at every
exchange); that waits on a real multi-GPU box - `python3 dev/tools/check-multigpu.py` there builds, checks 5CAJ and the
1TIM dimer on one GPU against every GPU, and times complexes of 4/12/24 1TIM chains on 1, 2, 4, 8 GPUs with every GPU's
peak memory (`--big=41` adds a 10,127-token fold on all of them), writing a markdown report.

**Measured on a rented 8 x A100-SXM4-40GB (NVLink), 2026-10-10, at `f408f48`** (25 steps, no recycles; the confidence
head sharded by then, its time still counted in the diffusion's): 2,964 tokens - trunk 20.56 s on one GPU, 13.38 on 2,
8.39 on 4, 6.17 on 8 (3.3x); 5,928 tokens - trunk 152.8 s against 30.5 on 8 (**5.0x**), the whole fold 169.4 against
65.4 (2.6x); 2 GPUs ran out of memory at that size. What kept the fold at 2.6x was after
the trunk: diffusion and confidence 14.8 s on one GPU and **23.9 on eight**, plus 11 s between them against 1.9.
Two causes, both found here with the ranks sharing this card (`--mg-times`, since removed, made every rank meet at named
points after the trunk and rank 0 print each phase): rank 0 **waited for the other ranks to exit** - their CUDA
teardown, one after another, 0.17 s on 2 ranks and 0.42 on 4 at 741 tokens, in the fold's time - and they now leave at
once (`mg::leave`, `_exit`) and are reaped as rank 0 itself exits; and every rank parked its **gathered whole pair** in
pinned host memory where the card was short (9 GB each at 5,928 tokens, eight at once), when nothing reads it past the
diffusion's preparation - it is freed there now. At 741 tokens the diffusion goes 429 -> 267 ms on 2 ranks and 932 ->
530 on 4, every structure identical to the digit. The 10,127-token fold on all eight was not run to the end.

#### Toward N times faster on N GPUs, measured on ONE (2026-10-10)

`--mg-simulate` with `--gpus=N` ran rank 0 of N alone on this one GPU (removed in 6809482) - every peer's buffer its own, a
peer copy a copy on the card, a fence nothing - so the fold was wrong and its TIMES were one rank's compute at the real
shapes in the real memory (one rank of 8 on this 40 GB A100 is one rank of the rented 8 x A100 exactly). What it cannot
see is the interconnect. Against the box: at 2,964 tokens a simulated rank of 8 computed the trunk in 3.44 s where the
box took 6.17, so ~2.7 s of that were exchanges and their synchronisation - and the per-rank compute itself was 6.0x.
What came of measuring that way, each change gated against the one-GPU fold on 2 and 3 ranks sharing this A100
(5CAJ self-templated 0.003-0.009 A, the 1TIM dimer 0.014-0.015, boltz2 0.026, protenix2 0.002, rf3 0.006-0.009, if2 0.014):

- **The triangle split by CHANNEL, not row.** Its contraction is independent per channel, so a rank pulls its
  channels' whole a and b planes from every rank, runs the one-GPU GEMM shape, and pushes each rank its rows of the
  product. The row ring received (W-1)/W of the whole b a triangle (1.97 GB at 2,964 tokens on 8; 0.74 now) and its
  371-row stages filled cuBLAS's 256-row tiles to 72%. The incoming form then runs on z itself (the GEMM's operands
  turned): two of a block's four transposes gone. Channel groups pipeline - a group's pulls and the last's pushes,
  both kernels reading or writing peers directly, beside its GEMM on two more streams.
- **Fences on the device** (`arriveAndWaitK`): a stream writes its arrival into every rank's flags and waits for
  theirs - no drain, no host round trip, their generation counted on the device so CUDA graphs can hold them. A
  watchdog thread a rank ends the process when a peer dies (a fence waits in a kernel, where no host loop would see).
- **Fewer, larger things**: the attention's bias fused into its input pass where a rank's rows fit; every exchange
  that was a copy a peer a kernel reading them all (the triangle's were ~9,700 copies a 2,964-token pass, the bias's
  ~2,700, each ~17 us of launch the GPU waited through); a sharded op's scratch held across blocks (giving it back
  synchronised the device four times a block).
- **The diffusion split by TOKEN** (one sample, from 512 tokens - `LOCALFOLD_MG_SHARD_DIFFUSION=0/1` forced it; arm removed in 40aeaf6):
  every per-token step on a rank's own rows, k and v gathered a block; the atom encoder and decoder on a rank's own
  subsets and a halo of one key window's reach a block (nothing exchanged inside them); the steps as CUDA graphs.
  Before, every rank ran the per-token GEMMs - as much time as the attention - for every token.
- **10,127 tokens fit eight 40 GB ranks** (the trunk peaks at 31.9 GB a rank, a pass 86.6 s); boltz2 and rf3 fold
  again - their confidence heads have no sharded form, so their pair is gathered to rank 0 for it (refused up front
  where it would not fit one GPU).

Whole folds, one GPU against a simulated rank of 4 and of 8 (this A100; `quick` is the check's 25 steps and no
recycles, `default` the binary's 200 steps and 3 recycles; 5,928 tokens' one-GPU time the box's):

| tokens | settings | one GPU | rank of 4 | x | rank of 8 | x |
|---:|---|---:|---:|---:|---:|---:|
| 988 | quick | 1.61 s | 0.58 s | 2.8 | 0.38 s | 4.2 |
| 988 | default | 6.28 s | 2.18 s | 2.9 | 1.41 s | 4.4 |
| 2,964 | quick | 23.36 s | 6.47 s | 3.6 | 3.46 s | 6.8 |
| 2,964 | default | 89.65 s | 24.37 s | 3.7 | 12.88 s | 7.0 |
| 5,928 | quick | 169.4 s (box) | 41.57 s | 4.1 | 20.73 s | 8.2 |
| 10,127 | quick | does not fit | - | - | trunk pass 86.6 s | - |

Small folds stay short of N x: at 988 tokens a rank holds 124 rows and the diffusion's 24 blocks a step are launch-bound
(200 steps 1.12 s on one GPU, 0.55 on a rank of 8); from ~3,000 tokens the trunk is 7-8x on 8 and the diffusion
the remainder.

Not seen here, and what the next box should measure: NVLink's share - the two transposes a block (2 x 7/8 of a slab,
~2.5 ms a block at 2,964 tokens), the triangle's pulls and pushes (overlapped with its GEMMs, which may or may not hide
them), the fences' latency (~25 a diffusion step).

Both exchanges now hide behind compute where there is compute to hide them behind (2026-10-10, before the box):
- **the transposes are folded into the column attention**: z^T is pulled a chunk at a time on a copy stream while the
  fused input pass runs over the chunk before, and each attended chunk goes through the pair transition (pointwise,
  so on z^T as well as z) and is PUSHED back into its owners' rows while the next chunk attends - a rank pulls and
  pushes only its own columns, so the fence between the two transposes goes (6 fences a column attention to 4).
  Chunks of a quarter-million pairs, up to four (988 tokens on 8: one, where four cost a simulated rank 14 ms of 218;
  2,964: four, at no cost). Bit-identical to the plain transposes (0.000 A) on 2 and 3 ranks, host and device
  fences, AF3, boltz2, protenix2 (rf3's biased attention and IntelliFold-2's 512 channels keep the generic form and
  its plain transposes). `LOCALFOLD_MG_FOLD_TRANSPOSES=0` was the plain arm (removed in 40aeaf6).
- **the triangle's channel groups**: 1 / 4 / 8 below 2,048 / to 4,096 / past it (was 1 / 2 / 4). In simulation the
  exchange is a local copy, so the group count was chosen as though it were free; over NVLink at ~250 GB/s a 2,964-
  token triangle on 8 moves ~0.74 GB a rank (~3 ms) beside a ~3.4 ms GEMM, and the unhidden first pull and last push
  shrink as 1/groups. Simulated cost: none at 2,964 (1, 2, 4 within 0.3%), 0.26% at 5,928 for 8 against 4; at 988 two
  groups cost 2.8% and the exchange outlasts the GEMM, so it stays one. `LOCALFOLD_MG_TRI_GROUPS=k` swept it (arm removed in 40aeaf6).
On the box, after the run below: the 2,964-token fold with `LOCALFOLD_MG_FOLD_TRANSPOSES=0` against the default, and
`LOCALFOLD_MG_TRI_GROUPS=1,2,4,8` - each a minute (measured below; both arms removed in 40aeaf6).

On the box: `sudo nvidia-smi -pm 1` first (persistence mode - run5's
start-up, outside the fold's own clock, grew 6.0 -> 10.0 s from one GPU to eight, the likeliest cause each GPU's cold
initialisation), then `python3 dev/tools/check-multigpu.py --sizes=4,12,24 --big=41 --sim --times` (correctness on 1 vs 8,
scaling over 1/2/4/8, the 10,127-token fold; `--sim` added each size as one simulated rank of N on one of the box's
GPUs, so the measured fold minus it WAS the interconnect's cost, size by size; `--times` the phases past the trunk),
and `--full` for the default 3 recycles and 200 steps. That was the recipe on 2026-10-10 and is history: the tool is
not in this repository, and the binary's `--mg-simulate` and `--mg-times` it drove were removed in 6809482. (Ranks SHARING one GPU - `--gpu-map=0,0`, how this box checked correctness until 6809482 removed it - fenced on the
host: a fence waiting in a kernel would hold the card while the peer it waits for needs it, and two contexts on one
card take turns by time slice - a 3-rank trunk was 14.4 s against 0.4. `LOCALFOLD_MG_DEVICE_FENCES=1` kept them on
the device there, to check them - arm removed in 40aeaf6.) `--mg-times` printed
each phase past the trunk; `--profile` with `--profile-gaps=20` the kernels, the copies and the idle by what ended it
(both diagnostics removed in 6809482; `--profile` keeps its kernel table).

#### Measured on a second rented 8 x A100-SXM4-40GB (NVLink, NVSwitch), 2026-10-10 evening

Total fold time, one trunk pass and 25 steps (10,127 tokens: 100); 1 GPU from the start of the evening, the rest at
`ebb6653` (the 2- and 4-GPU lanes ran side by side on disjoint GPUs):

| tokens | 1 GPU | 2 | 4 | 8 | best |
|---:|---:|---:|---:|---:|---:|
| 988 | 1.66 s | 1.78 | **1.13** | 1.23 | 1.5x on 4 |
| 2,964 | 23.2 s | 14.1 | 7.87 | **4.91** | 4.7x on 8 |
| 5,928 | 169 s | out of memory | 47.2 | **25.6** | 6.6x on 8 |
| 10,127 | does not fit | | | **114.8** (trunk 97.0, 86.9 simulated) | |
| 12,103 | | | | out of memory (rank 0, a 1.17 GB buffer in the trunk) | |

The evening began at 2.10 / 6.13 / 32.1 s on 8 and the 10,127-token fold out of memory. Self-templated 5CAJ and the
1TIM dimer stay 0.009 / 0.006 A from one GPU (boltz2 0.008 / 0.009). What the box showed that one card cannot:

- **Every exchange walked the peers from rank 0**, so all eight GPUs read one peer at once: an all-to-all of 268 MB a
  rank ran at 56-64 GB/s a GPU, against 233 for copy-engine copies and 120-147 for kernels with each rank starting at
  its own rows (`rot` in sharded.cuh; copy loops start at the next rank). Worth 2-10% of a trunk pass: past ~2,000
  tokens the trunk was not bandwidth-bound - `LOCALFOLD_MG_FOLD_TRANSPOSES=0`, `LOCALFOLD_MG_TRI_GROUPS=1/2/4/8` and
  `LOCALFOLD_MG_FP8_EXCHANGE=1` all landed within 3,856-3,936 ms of each other at 2,964 tokens (the three arms removed
  in 40aeaf6).
- **Opening a peer's buffer (`cudaIpcOpenMemHandle`) costs ~3 ms of driver time with 8 ranks at once** (1 with 2, 1.7
  with 4) whatever its size, closing ~1.5: ~35 ms of GPU idle a shared buffer on every rank, ~1.6 s a 2,964-token fold
  (Nsight Systems: 790 ms of rank 0's idle inside them). Simulation opens nothing, so never saw it. Shared buffers now
  live in 1 GB segments (one open for several), a buffer given back is kept mapped for the next of about its size, and
  the pool is freed only where some rank is short (collectively: multigpu.cuh, `release`, `freeIdle`).
- **Rank skew at small sizes**: at 988 tokens ~45% of a trunk pass is ranks waiting at fences (no rank consistently
  last); at 2,964, 3%. `--mg-times` (since removed) reported every rank's fence waits by `--stages` stage.
- boltz2's confidence head is sharded now (it ran on rank 0 with the pair gathered: 24 s of a 5,928-token fold, 4.5 now),
  the encoder's trunk-pair projection is read from the rank holding each row (the 6.6 GB a rank all-gather at 10,127
  tokens is gone), and on a card short of room the template stack's buffers are given back after it (the MSA stack
  37.4 -> 28.3 GB a rank at 10,127). Every rank's short-of-room choices now take one room, the least of theirs.

boltz2 at its defaults (200 steps, 3 recycles), ours: 988 tokens 7.9 / 7.1 / 3.9 / **3.4 s** on 1/2/4/8 GPUs; 2,964
112 / 63.6 / 35.0 / **19.6 s**; 5,928 out of memory on 1 and 2, 212.5 / **111.6 s** on 4/8. Against the
`anthropics/uplifting-biomolecular-modeling` boltz2 kit (`--mode big --n_gpu P`, warm, the confidence head not in its
times) on the same box: 988 tokens 16.2 s on one GPU (`fast`), 59.5 s on 8; 2,964 out of memory on one 40 GB GPU in
both modes, 99.1 s on 8; 5,928 251.6 s on 8. Its row-sharded pair is ours; its triangle is a ring (each rank receives
the whole projected b whatever P, for results independent of P), NCCL rather than IPC, and no device-side fences.

#### 4 x RTX A6000 over PCIe: every exchange a push, and why a PCIe box needs a large fold (2026-10-11)

On a box whose four GPUs reach each other only through a PCIe host bridge (`nvidia-smi topo -m`: PHB), reading another
GPU's memory ran at **0.4-0.9 GB/s** a GPU (a copy engine's peer copy too) where writing it ran at **15-20 GB/s** - a
write is posted, a read waits for its answer. Every exchange here pulled, and a 988-token fold took **52.7 s on the four
against 3.0 on one** (39 of its trunk's 47 s the triangle's pulls). Now every exchange is a PUSH - the rank holding the
data writes it into the rank that wants it: the triangle's operands into each consumer's slots, z out into z^T, the
biases, the single track's rows, the diffusion's k and v into per-parity inboxes (pushed straight into a peer's qkvg the
fold came out 0.2-0.33 A apart run to run; the inbox copied in after the fence is deterministic and 0.000 A from the
pull version). Over NVLink a push and a pull are alike (118 GB/s against 120-147 on 8 x A100). 988 tokens on the four:
52.7 -> 8.8 s.

Measured then (one pass, 25 steps; before the share fix and the overlaps below):

| tokens | 1 GPU | 2 | 4 |
|---:|---:|---:|---:|
| 988 | **2.96 s** | 3.29 | 8.82 |
| 2,964 | 44.5 | **38.1** | 43.0 |
| 5,928 | 347 | 220 | **205** (1.7x) |

Why: at 2,964 tokens a pairformer block moves ~3.4 GB a GPU (two triangles' operands and products, the column
attention's transposes) through the one bridge, ~15 GB/s a GPU with all four pushing - ~0.2-0.4 s, against ~0.2 s of a
block's compute a GPU (0.82 s on one). A triangle on the four: 58 ms pushing its operands, 49 waiting for the others',
16 pushing the product, **12 computing**. Communication grows as n^2 and the work as n^3, so the box pays only past a few
thousand tokens, and 2 GPUs (one pair's traffic through the bridge a triangle) beat 4 (1.5 pairs') at 2,964. Since:

- **short of room judged on a rank's share** (`SHORT_PAIR_SHARE`): asked of the whole pair, every multi-GPU fold past
  ~2,000 tokens took the short-of-room paths (the triangle in rounds, the stacks' buffers given back each pass, no
  graph) - 43.0 -> 40.5 s at 2,964 on the four, and the NVLink boxes the same;
- **the triangle's next step pushed beside this step's GEMM**, and **z^T pushed a chunk at a time beside the input pass
  over the chunk before** (both deterministic, 0.000 A from the unoverlapped forms);
- **`LOCALFOLD_MG_FP8_EXCHANGE=1` sent e4m3** (it widened before sending: no bytes saved, so it measured nothing; the arm
  was removed in 40aeaf6).

Not yet measured on a box. Even overlapped the bridge caps such a box near 2x at 3,000 tokens and ~3x at 6,000.
`--mg-times` printed the triangle's phases (input pass, exchange + GEMMs, product tail, output) on rank 0 (removed in 6809482).

#### Exchanges by copy engines, and what holds SMs (2026-10-12, before a box)

The EA1 S-layer fold on 8 x A100 80 GB (10,344 tokens) ran its trunk at 473 s a pass against 383 s for a simulated rank:
~22 s a pass that is the interconnect's. `--mg-times` (since removed) printed the bytes each rank sends, by kind, on the
stream (waited on) and beside it (overlapped). One pass of EA1, simulated: **480 GB waited on** (the short-of-room
column ring's transposes 313, the attentions' bias 79, the triangle's first operand step 78, the MSA's columns 9) and
**859 GB beside** (the triangle's operands 547 and products 313). The exposed bytes at ~118 GB/s explain ~4 s of the
22; the rest fits the overlap's own cost - a push kernel holds its SMs for as long as the link takes (~10x a simulated
rank's local writes), so the compute it overlaps runs on fewer SMs: the column ring's transposes pushed beside the
attention made it 3% slower on 8 blocks and **22% on 64**, simulated.

So the exchanges go by COPY ENGINES (`cudaMemcpyAsync`/`cudaMemcpy2DAsync` from the sending GPU into the peer: a push,
no SM held):
- **the triangle's operands and products** (`copyPlanes`, `copyRows`): each piece one run at both ends;
- **the attention bias** (`copyBias`): a rank's piece one rectangle in either layout, one 2-D copy a destination;
- on LocalFold's tag **`archive/mg-ring-ce`** (the branch, archived 2026-10-18), every **pair transpose** - packed first on the device (`packTransposeK`, local, ~10x a link)
  so each destination's piece is one run a row, then one 2-D copy a rank - with the column ring pipelined over three
  slots (LocalFold's tag `archive/mg-ring-ab`) so they overlap. Simulated rank of 8 at 5,928 tokens: on the stream 157 -> 59 GB a pass
  and +1.5% (the ordinary path), 339 -> 241 GB and +0.9% (the ring); a simulated rank's copies are local and contend
  with the attention for HBM.
All byte-identical to the push kernels on 2 and 3 ranks sharing one card. On 8 x A100 an all-to-all ran at 233 GB/s a
GPU by copy engines against 120 by kernels (both rotated), so the waited-on bytes should also move faster.

Unmeasured: the copy-engine form against the kernel form on an 8-GPU NVLink box, building both commits side by side and
folding one pass of a job with each, twice interleaved.
🔴 **AND A PCIe BOX TOO**: over the 4 x A6000's host bridge a peer READ by copy engine ran at 0.4-0.9 GB/s; these are
writes from the sender, which kernels did at 15-20 GB/s there, but a copy engine's posted write through that bridge has
not been timed - check it before trusting copy engines on PCIe.

**Several samples: dealt, and a small fold's trunk replicated.** With several samples each rank samples k % N and runs
those samples' confidence heads itself (the one-GPU head on the whole pair; results to rank 0 through `/dev/shm`),
where every rank had run every sample. And for a fold that fits one GPU, under ~1,700 tokens on a link pushing under 30
GB/s (`mg::pushRate`, measured at start: ~17 on these four, ~60 over NVLink), every rank runs the whole trunk alone and
nothing is exchanged before the samples are dealt (`LOCALFOLD_MG_REPLICATE=1/0` forced either - arm removed in 40aeaf6; sample k is then the
one-GPU fold of that sample alone, bit for bit). AF3's defaults (200 steps, 3 recycles), 5 samples, on the four:

| tokens | 1 GPU | 4, sharded | 4, replicated |
|---:|---:|---:|---:|
| 988 | 18.8 s | 17.1 s | **13.7 s** (trunk 9.2, diffusion 3.5, confidence 0.5) |
| 2,964 | 211.9 s | **139.7 s** (trunk 116.0) | 186.8 s (trunk 163.4) |

Five samples on four ranks is two on rank 0, so the diffusion and confidence fall 2.3x, not 4x. The 1,700 crossover is
not measured.

#### How large a fold fits 40 GB a GPU (2026-10-11, simulated ranks)

The largest single-sequence AF3 fold on N x 40 GB, found on a simulated rank of N on this A100 (`--mg-simulate`, since removed:
one rank's real memory, 25 steps, no recycles - a box adds what its peers' mappings take, so confirm there):

| GPUs | before | then | now (later 2026-10-11) | first refused |
|---:|---:|---:|---:|---:|
| 1 | ~7,900 | ~7,900 | ~7,900 (**8,300** from 2026-10-15, above) | |
| 2 | 4,940 | **6,916** | | |
| 4 | 8,645 | **9,633** | **12,350** | 13,338 (0.7 GB short, the MSA attention's) |
| 8 | 12,103 | **13,091** | **17,290** (peak 34.9 GB a rank, 7.6 min a pass simulated) | |

🔴 **ON A REAL 8 x A100-SXM4-40GB (NVLink, 2026-10-11): 12,350 tokens fold on 4 of its GPUs (6.4 min, one pass and 25
steps) and 16,549 on all 8 (8.3 min), where 17,290 ran out in a pairformer triangle** - a real rank starts with ~2.2 GB
less room than a simulated one (34.2 against 36.5 GB: its peers' contexts and mappings), so read the simulated column as
~1,000 tokens optimistic at 8. 15,808 tokens: trunk 355.6 s, diffusion 5.8, confidence 31.2; GPU peaks 39.5-39.9 GB
(nvidia-smi, the scratch pool's idle pages included), host 61 GB (the parked shares). The same box, AF3's defaults, 5
samples: **988 tokens 9.8 -> 3.6 s on 8 (2.7x); 2,964 tokens 110.6 -> 24.4 s (4.5x; the trunk 83.1 -> 13.7, 6.1x)**,
`mg::pushRate` 142 GB/s and the pair sharded. 5CAJ and 1TIM self-templated 0.009 / 0.006 A from one GPU.

The "now" column, a rank short of room (each change byte-identical on 5CAJ with the short-of-room paths forced unless
said): the column attention holds no z^T share (its bias off the rank's own rows of z, written at the transposed place;
z^T a chunk of every rank's columns at a time into two eighth-share slots, attended and pushed home - z^T is made only
where a form still wants it); the triangle's gate made a chunk of rows at a time before its output (`RectMap.stride`),
not held a whole share; the rank's share of the trunk pair PARKED in pinned host memory through a single template pass
and from the diffusion's preparation (which streams its rows from there) to the confidence head (`parkShare` - a share's
worth of host RAM a rank); target_feat's encoder scratch, the MSA side's and the sampler's precomputed conditioning given
back where they were held across a stage; the generic triangle's peer share staged an eighth of its channels at a time
(0.009 A: cuBLAS's pick at a smaller batch); the triangle in rounds holding one step's exchange slots, not two; the
confidence head's and the contacts' whole-pair tables (bins, distances) given back once read. And one bug: the sharded template stack asked `shortPair` of its held rows,
which divides by the share again - never short of room, it kept its query and LayerNorm whole (12.4 GB a rank at 13,832
on 8). 🔴 A failing segment allocation prints every shared buffer and the scratch now - that listing found it. Past
99,999 atoms a PDB's serial wraps (it ran a digit wide and the score reader threw); write such a fold as `--out=*.cif`.

A rank held some 5.25 slabs (its rows of the pair, z^T, the triangle's a, b and product, a bias) where one GPU holds one
pair, so 2 GPUs took fewer tokens than 1. On a card short of room now: the channel-split triangle in ROUNDS (a and b made
a 16-channel window at a time into four buffers of 1/8 slab, `LOCALFOLD_MG_TRI_ROUNDS=1/0` forced either, an arm removed in 40aeaf6; 18.19 ->
18.28 s for a simulated rank of 8 at 5,928 tokens), the template stack borrowing the trunk's z^T slab (its 64-channel f32
slabs are the 128-channel bf16 one's size), and one product buffer where two do not fit. Each limit now falls on the
next sub-GB buffer. With everything forced (the since-removed `--big`), 5CAJ self-templated is 0.000 A from one GPU on 2 and 3
ranks. (`--out=/dev/null` for such runs: a 13K fold's `_confidences.json` is 2.2 GB.)

### A V100 (sm_70): correct, through emulated tensor-core helpers (2026-10-10)

Volta has no m16n8k8/k16 MMA, no `ldmatrix`, no `tanh.approx` and no f16 `ex2`, which every fused kernel here is
written on. Below `__CUDA_ARCH__` 750 flash.cuh computes the MMA from the fragments by warp shuffles and loads
`ldmatrix`'s registers by shuffled addresses (both `__noinline__`: inlined into the unrolled kernels, cicc ran past
35 minutes; called, the build is 5.4). Checked on the A100 by building `--archs=70` (the compute_70 PTX
the driver compiles here - a V100 itself runs its own SASS, no JIT) and running with `--emulate-cc=70
--smem-limit=98304` (both removed in 6809482), which made every host-side choice a V100's (`ccOf` in common.cuh): 5CAJ self-templated
0.171 A against the crystal, 0.009 A from the native fold; 6MRR 0.165 A from it. 🔴 It is SLOW: that trunk is 10.7 s
against 0.47 on the same card, 80% in flashGrid2R, fusedTransitionK, triInK and gridInK - a V100 would want m8n8k4
helpers (its own tensor-core instruction) or cuBLAS paths in place of those four. AF2 and ESMFold2 share the helpers
and have not been built for sm_70.

### 🔴 10,127 tokens on Colab's RTX PRO 6000: 7.4 minutes, 6.9 with FP8 (2026-10-09)

(With the triangle's contraction in FP8 - docs/EF2FAST.md, "FP8 for the triangle's contraction" - the same fold's
trunk pass is 362 s and the whole fold 414 s. The grid attention in FP8 as well - flash.cuh's flash8, e4m3 MMAs with
k and v written e4m3 by the projection - takes a 2,964-token trunk pass 11.18 -> 9.82 s and a 988-token one 750 -> 707
ms on the same card, 5CAJ, 1BRS and 1TIM self-templated within 0.001 A of the f16 folds - and, with flashGrid2R's block
order (a head's bias is 205 MB there, past the L2), the 10,127-token fold's trunk pass 362 -> **296 s** and the fold 414 ->
**343 s**, CA-CA median 3.665 A. AlphaFold 2's triangle attention takes the same kernel: a 988-residue multimer's attention
967 -> 773 ms (+65 of the transpose), 5CAJ self-templated 0.206 A either way.)


**Measured**, not by the rule: 41 chains of 1TIM, 10,127 tokens, on a G4 session's RTX PRO 6000 Blackwell Server
Edition (sm_120, 96 GB, CUDA 13.0 building this branch at 7d5682c in 106 s) - one pass and 100 steps:

| | 10,127 tokens, RTX PRO 6000 | 7,657 tokens, this A100 |
|---|---:|---:|
| trunk pass | 388.8 s | 325.9 s |
| diffusion, 100 steps | 20.3 s | 21.2 s |
| confidence | 30.3 s | 25.8 s |
| whole fold | **442.8 s** | 376.1 s |
| device peak | **83.7 GB** (sampled) | - |

The stages' own peaks: 61.8 GB with the template stack's f32 activation (26.3 GB) beside the pair, 78.9 GB in the
diffusion (its f16 LayerNorm'd pair 26.3 GB and the biases), 33.6 GB in the confidence head. CA-CA median 3.661 A,
pLDDT 33.3 - the same picture as 7,657 tokens on the A100 (3.682, 32.8) for a single-sequence complex.

**The card is ~1.6x an A100 on this code**: the grid attention's flash kernel runs at **234 TFLOP/s** there against
117 here (--bench-grid at 4,000 tokens; 209 at 1,000), and its every arm keeps its A100 ranking (2 warps, 48-key
tiles, two rows a block); a 988-token fold's trunk is 3.06 s against 4.99, a 2,964-token pass 12.1 s against 21.0.
6MRR folds to 1.227 / 0.610 / 0.620 A at seeds 1-3 (the A100: 1.233 / 0.609). Its SM has ~100 KB of shared memory,
so two choices tuned at 164 KB were measured there: the 128-channel triangle's streaming kernels win on it too
(trunk -3.8% at 988 tokens, now taken from 96 KB an SM), and the 4-warp grid output kernel LOSES (252 -> 320 ms at 988
tokens: one block an SM either way), so it keeps 8 warps there as its rule says.

### 🔴 Past the card: refused up front (folding there is on a branch)

A fold that would not fit the card is refused **before anything is allocated**, with the longest this card
takes (`foldFits` in trunk.cuh: 1.8x the f32 pair plus a 20th of the card, against what is free - which
admits 6,000 tokens on 40 GB, and 3,200 but not 3,500 on a simulated T4, each as measured). So the limits are
the card's: ~6,000 tokens on a 40 GB A100, ~3,200 on a T4, scaling with the square root of card memory.

Folding PAST the card works and was measured - the pair in pinned host memory, through the card a window of
rows or columns at a time: **10,761 tokens on this 40 GB A100 in 2.7 hours** (trunk 150 min, diffusion 5.7,
confidence 3.1), clean geometry - but it is ~800 lines (windowed passes, double-buffered copies, a host-memory
bias cache), costs ~770 bytes of host RAM a token pair (89 GB at 10,761; a Colab A100 has 83.5, a T4 12.7),
and buys folds that take hours of a model trained on a few hundred tokens. It lives on tag
LocalFold's **`archive/tier2-host-pair`** (d0b061b) to revisit. What it found that every big fold keeps: the MSA attention in
blocks of alignment rows, the blocked triangle's blocks as wide as what is free allows (each reads the whole
fixed operand), and the sampler's per-step conditioning and the encoder's pair projection given back when
their last reader is done.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100-SXM4-40GB, 200 diffusion steps, one sample, against AlphaFold 3 itself (af3-any-model's JAX with DeepMind's
weights) at matched settings, steady-state:

| target | JAX AF3 | `cf-af3` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

JAX's first call carries ~60 s of compilation, where a first native fold is within 15% of a warm one.

**A small pair's kernels in warp sets** (2026-11-30, from AF2's port - dev/af2.md has the reasoning and Nsight
Compute's reading). At a small pair the card is idle and a call is one warp's chain of MMAs, so a block is four row
tiles times sets of warps, the rows LayerNorm'd once and each set a share of the weight's columns: `triInSK`,
`gridInSK` (four sets while a 64-row block has an SM to itself, two to 2.5-3 blocks an SM), `triOutSK`, `gridOutSK`
(two sets, a block an SM), `fusedTransitionSK` in its SwiGLU form (two sets, f32 accumulators handed over f16: four
sets at 512 threads were no faster, 24.2 against 23.4 us). `gridInSK` writes the pair bias in either order of the
pair. 6MRR (68 tokens), a call: triangle input 16.9 -> 14.2 us, attention input projection 16.5 -> 12.4, triangle
output 12.9 -> 12.0, attention output 7.4 -> 6.9, transition 23.4 -> 21.9; the trunk's four passes AlphaFold 3
72.8 -> 68.7 ms, Boltz-2 108 -> 104. Every gate case within its band, served folds exact.

## Moved from the README (2026-11-30)

The README was rewritten as a user guide. These are the original passages it shortened, merged or dropped, verbatim (their headings demoted).

From the README's opening paragraph:

`cf-af3` is a native CUDA AlphaFold 3 that also folds the models built on it: Boltz-2, Chai-1, Protenix-2,
IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0 and Mol-1. It takes what AlphaFold 3 takes - an AF3 job JSON in either
dialect, or sequences with alignments - including proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified
residues and bases, covalent bonds, templates, several seeds and samples, and a job's own `userCCD`. With `--search` it
fetches the alignments and templates itself. It writes what AlphaFold 3 writes: the structure (PDB or mmCIF), pLDDT,
PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms, `has_clash`, `fraction_disordered`, the ranking
score and the ranking CSV, and on request the embeddings and the distogram.

From the README's Quick start (the prose under the commands):


One command runs the whole protocol in one process: the model's weights are downloaded the first time, the input is
read and featurised, the MSA search runs if asked, and the fold writes the structure and its confidences. Nothing else
is installed or started - no Python, no Node. Folding the KRAS job above takes 1.6 s from command to PDB on an A100
once the weights are on disk.

`--help` prints every option; with no arguments the binary prints a short usage.

Needs an NVIDIA GPU (T4 and newer: sm_75, sm_80, sm_86, sm_89, ...), the CUDA toolkit to build (`nvcc`, cuBLAS),
`g++`, and `curl` and `gzip` at run time (the weight download and the MMseqs2 search).

From the README's Models (the table and the note under it; the AlphaFold 3 terms statement is kept verbatim in the README's Weights and licence):

#### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8 weights
(huggingface.co/sokrypton/af3-any-model), each with its own conventions.

| `--model=` | | download |
|---|---|---:|
| `af3` (default) | AlphaFold 3 - Google DeepMind's parameters, **academic non-commercial use only**: the first download asks you to accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), or pass `--accept-model-terms=alphafold3` | 350 MB |
| `boltz2` | Boltz-2 | 487 MB |
| `chai1` | Chai-1 - also downloads ESM2 3B (2.5 GB), whose embeddings it reads | 312 MB |
| `protenix2` | Protenix-2 | 292 MB |
| `intellifold2` | IntelliFold-2 | 800 MB |
| `rosettafold3` | RoseTTAFold3 (diffusion sampler only) | 352 MB |
| `opendde` | OpenDDE | 541 MB |
| `openbind0` | OpenBind-0 | 351 MB |
| `mol1` | Mol-1 (Molence Bio) - Protenix-2's model at c_z 448 with a PairMixer stack and a 320-wide trunk | 503 MB |

Every set of weights carries its authors' licence; check it before use beyond research.

From the README's Input (the job file, constraints and crosslinks paragraphs):

**An AlphaFold 3 job file** - `--job=<job.json>`, either dialect (AlphaFold Server's or the open one). It is the
fullest form: proteins, DNA, RNA, ligands by CCD code or SMILES, ions, glycans (a ligand chain of several
components), modified residues and bases, declared covalent bonds (`bondedAtomPairs`), alignments
(`unpairedMsa`/`pairedMsa`) and templates carried inline, `userCCD`, and `modelSeeds` (every seed is folded). All
fourteen of AlphaFold 3's own example jobs fold (`fixtures/af3-jobs/`). A job that asks for a template search wants
`--search-templates`.

**Pocket and contact constraints** - af3-any-model's `constraints`, read by the two models trained on them, Boltz-2
and chai-1; every other model refuses a job that carries one:

```json
"constraints": [
  {"pocket": {"binder": "B", "contacts": [["A", 9], ["A", 12], ["A", 16]], "maxDistance": 6.0}},
  {"contact": {"token1": ["A", 41], "token2": ["B", 1, "PG"], "maxDistance": 8.0}}
]
```

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to (a
residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. A job without constraints
folds exactly as it would otherwise.

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`: each pair becomes the crosslinker
itself, a ligand covalently bonded to the two residues it joins, rather than a distance:

```json
"crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 27], ["B", 21]]]}, {"name": "sulfo-SDA", "residue_pairs": [[["A", 49], ["B", 35]]]}]
```

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The crosslinkers are built in, so a job needs no `userCCD`. A
residue carries one crosslink: a pair on a residue already crosslinked is dropped, with a note, as af3x does. Any model
takes them. A crosslink is a declared bond, not a hard constraint: crosslinks the model cannot satisfy together get
broken, and how hard a model holds a declared bond is the model's own.

From the README's Input - The alignment:

#### The alignment

None (single sequence) by default.

- `--search` - the protein chains' alignments from the ColabFold MMseqs2 server, the paired block included for a
  complex. **It sends your sequences to api.colabfold.com**, which is why it is a flag. The alignment is kept beside
  the structure as `<out>.a3m`, so a second fold can reuse it with `--a3m=`.
- `--msa-server=<url>` - another MMseqs2 server (your own) for `--search` and `--search-templates`, in place of
  https://api.colabfold.com.
- `--a3m=<a.a3m>[,<b.a3m>]` - one per protein chain; `--paired-a3m=` for a complex's paired rows.
- `--max-msa=1024` - the rows a trunk pass reads, drawn afresh each pass from the whole alignment; at most 1024
  (AlphaFold 3's `num_msa`, which every model of its lineage keeps), and a larger value is refused rather than capped.


From the README's Input - Templates:

#### Templates

Up to four slots.

- `--template=<file>:<chain>[@<query chain>]` - a PDB or mmCIF chain aligned to a query chain (0-based, 0 when
  absent). `,` separates slots. `+` joins parts into one slot spanning several chains - one structure placing them,
  its interface included: `--template=1brs.pdb:A@0+1brs.pdb:D@1`. `&` packs each chain's own template into one slot
  as AlphaFold 3 does, the chains masked from each other: `--template='a.pdb:A@0&b.pdb:A@1'`.
- `--no-span-chains` - a `+`-joined slot's chains masked from each other, as `&` packs them.
- `--search-templates` - each protein chain's best four hits from the same MMseqs2 search, fetched and aligned, every
  chain's k-th in slot k as AlphaFold 3 does. It sends the sequences to the server as `--search` does.
- `--template-search-chains=0,1` - with `--search`: each listed chain's best hit, every chain's in one slot.


From the README's Fold options, Precision, GPUs and memory, Diagnostics:

#### Fold options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | `.cif` writes mmCIF |
| `--samples=N` | 1 | diffusion samples a seed, ranked by AlphaFold 3's ranking score |
| `--seed=N`, `--seeds=a,b,c` | the job's `modelSeeds`, else 42 | every seed is folded, each with its own trunk where that depends on the seed (as with a deep alignment) |
| `--recycles=N` | 3 | trunk recycles (N+1 passes) |
| `--recycle-tolerance=<A>` | off | stop recycling once two consecutive passes move the predicted distances by less than this RMS |
| `--steps=N` | 200 | diffusion steps |
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk; `--no-churn` drops the noise injection. `--update=multistep` (with `--multistep-below=<A>`) is an experiment. `chai1` takes them on its own sampler: its default is the exponential step on its own schedule (`--update=euler` its older step, `--schedule=geometric` the lineage's schedule) |
| `--step-scale=<S>` | the model's own (AF3 1.5, chai-1 2) | the update's scale, the exponent of the exponential step - an experiment's knob |
| `--chai-second-order` | | chai-1's two denoiser calls a step (chai-lab's own sampler) |
| `--af3-defaults` | | AlphaFold 3's own run settings where the command sets neither: 10 recycles, 5 samples |
| `--motif=<file>`, `--motif-until=<A>` | | motif inpainting: each diffusion step's denoised estimate has the listed atoms put at their target coordinates, the target first fitted rigidly onto the estimate's own atoms (so the motif keeps its shape and the fold chooses where it sits). Lines `<token> <atom> <x> <y> <z>`, a token 0-based or `-<asym id>` for a whole chain (a ligand's atoms by name), three at least. `--motif-until` stops it below that noise level, so the last steps are the model's own |
| `--frames=<dir>` | | every intermediate result as it lands (below) |
| `--save-embeddings`, `--save-distogram` | | what AlphaFold 3's flags of the same names write (below) |

#### Precision

The default is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32 (`--fast` is accepted and
changes nothing).

- `--exact` - float32 throughout, the path held to the reference to about 1e-6; slower.
- `--no-fp8` - on a card with FP8 tensor instructions (compute capability 8.9 on: an L4, an RTX, a Blackwell), the fast
  path without its FP8 GEMMs and attention. FP8 is an approximation; without it the fold is the one an A100 makes. A
  card without FP8 takes the flag and changes nothing.

#### GPUs and memory

- `--gpus=N|all` - one fold across several GPUs, one process a GPU with the pair split between them; one job at a time.
  Not with `--serve`, `--frames`, `--save-*` or `--recycle-tolerance`, nor `chai1` or `opendde`.
- `--memory=<GB>` - hold the fold to this much device memory; the big-input paths take over sooner.

#### Diagnostics

- `--mem` - the device memory in use at each phase, and the largest scratch buffers.
- `--stages` - each stage's time, the trunk's and the diffusion's.
- `--profile` - the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`).


From the README's Output (the ranking-score paragraph):

Samples are ranked by AlphaFold 3's ranking score, `0.8 ipTM + 0.2 pTM + 0.5 fraction_disordered - 100 has_clash`
(pTM alone for one chain). The two structure terms are AlphaFold 3's own definitions: `has_clash` is a polymer chain with more
than 100 atoms, or half its atoms, within 1.1 A of a non-neighbouring polymer atom; `fraction_disordered` is the share
of protein residues whose DSSP accessibility, averaged over 25 residues, exceeds 0.581 of their maximum. Both are exact
against AlphaFold 3's functions. Sample k of seed s draws exactly what a one-sample run seeded s + k 2^32 draws, so it
can be reproduced alone.

From the README's Weights:

#### Weights

Downloaded once into `af3am-<model>/` in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names. The
download is locked, so two folds asking at once share one, and an interrupted one leaves nothing that reads as
finished. `cpp/featurise/fetch-weights <model>` fetches without folding (it takes `--weights-dir` too).


From the README's Ligand and residue definitions (the CCD):

#### Ligand and residue definitions (the CCD)

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By default
each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another), so a new component needs the network once. To fold with none:

- `cpp/featurise/fetch-weights ccd` downloads the whole dictionary once into the
  weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no `--ccd`
  needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works, plain
  is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`), never
fetched from the network behind it. Folds are byte-identical either way.


From the README's Many folds:

#### Many folds

- `--batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the command's
  own input and fold flags apply to every line) in one process: the weights load once, every fold after the first is
  warm, and each line is featurised while the ones before it fold - three folds in 2.4 s where three commands take
  4.4. Each input's outputs are byte-identical to folding it alone.
- `--serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel warm (stop it
  with Ctrl-C or a signal). Each `./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the
  server's model, hands it over, waits, prints the server's output and exits with its status - 6MRR in 0.46-0.52 s a
  command, against ~1.5 s starting both each time. A served job takes its own `--samples`, `--steps`, `--recycles`,
  `--seed(s)`, sampler flags, `--af3-defaults`, `--recycle-tolerance`, `--save-*`, `--chai-second-order`,
  `--motif` and `--frames`; any other flag, a precision that is not the server's, another model, or a server that is
  not running is refused by name. The outputs are byte-identical either way.


From the README's Accuracy (the opening sentence and the AlphaFold 3 seam table):

#### Accuracy

Each model is held stage by stage to af3-any-model's own reference (its oracle dumps), and folded against deposited
structures. AlphaFold 3 on the float32 path (`--exact`) against its reference on 6MRR:

| seam | `--exact` | fast path |
|---|---|---|
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | 3.0e-5 | 4.2e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |


From the README's The gate:

#### The gate

`python3 af3/gate.py` folds 6MRR from its sequence through every model but chai-1, plus AlphaFold 3 on ligands, a
modified residue, DNA, a glycan, AlphaFold 3's kitchen-sink job, 5CAJ with its alignment, and 5CAJ and barnase-barstar
with their crystals as templates; it scores each against the deposited structure and holds its RMSD, mean pLDDT and pTM to
`af3/gate-baseline.json`; its `served` arm folds every case again on one resident server and holds each to its cold
fold. Run it after any change to the kernels. `--write` re-records the baseline, `--only=` takes models or case names. A baseline is one machine's: a fold does
not reproduce to the digit on another GPU. `python3 af3/score.py <pred.pdb> <ref.pdb> [A,D]` scores a fold (a complex
with one superposition over all chains), and `python3 af3/bonds.py <fold.pdb>` its bond lengths by class.

From the README's closing paragraph:

---

How the port was built, measured and checked - the kernels, what was tried and not taken, the memory studies and the
multi-GPU work - is in [dev/af3.md](../dev/af3.md).

From fixtures/af3-jobs/README.md (rewritten for users; these paragraphs describe the original LocalFold test suite,
whose test files are not in this repository, and its "five it refuses" predates every example folding):

They are here because `test/job-json.test.js` checks our reader against our
reading of the specification, and both of the archive bugs this week were that
same mistake made while writing. These are files we did not write: they carry
`dialect: "alphafold3"` at `version` 3 and 4, an `id` LIST standing for copies,
`description` keys inside a chain body, and `modificationType`/`basePosition`
where a protein says `ptmType`/`ptmPosition`.

`test/af3-example-jobs.test.js` runs the reader over every one of them and
asserts what each becomes - **including the five it refuses**, each by the name
of the field that stopped it. Nothing here is fetched at test time.

The fixtures README's original first paragraph (the files now sit flat, not under `examples/`):

Vendored, unmodified, from [google-deepmind/alphafold3][repo] under the Apache
License 2.0. `examples/*.json` are the thirteen worked examples that ship with
the pipeline; `alphafold_input.json` is `src/alphafold3/common/test_data/`'s
kitchen-sink input, which uses nearly every field the format has at once.

[repo]: https://github.com/google-deepmind/alphafold3

## 🔴 Chai-1 reads chai-lab's OWN MSA, not AlphaFold 3's pool with chai's features (2026-12-03)

CASP17, against Chai-1's published predictions (18 cases, 5 seeds x 5 samples, top-ranked): chai1 here read AF3's
1,024-row draw until today, which lost 9zcl's TCR docking (TM 0.82 against 0.93). Reading the whole pool instead
(`CHAI_MSA_DEPTH`, chai-lab's `recycle_msa_subsample=0`) fixed 9zcl and broke 9oeg/9oef (lDDT 0.59 -> 0.45): AF3's
pool is 7,964 species-paired rows and then every unpaired row - the paired ones' duplicates included - up to 16,383,
where chai-lab itself, on the identical alignments, reads 11,237 (MSA-server route) or 10,000 (a3m route) and folds
9oeg at 0.58, as the reference does.

So `cpp/featurise/chai_pool.h` builds chai-lab 0.6.1's rows: the a3m route (`merge_a3m_in_directory` over each chain's
own unpaired alignment: its first record the query, the rest uniref90, no key), the uniref90 quota (`head(quota - 1)`
over the groups in SORTED name order), the priority sort - numpy's `argsort(kind="quicksort")`, an unstable introsort,
ported (`npArgsortQuick`) and the same permutation on x86 and aarch64 - the pairing (`pair_and_merge_msas`), the
16,384 cut, the joined `drop_duplicates`, the profile and deletion mean over each chain's rows after the quota, and
every cell's database and IsPairedMSA (`batch.msaSource`, `batch.msaPaired`, which the trunk's chai embedding reads per
cell). Held to chai-lab's own `get_msa_contexts` on 9sr1 and 9oeg: 0 of 14,560,000 cells differ in token, mask,
deletion, database or IsPairedMSA; profile and deletion mean to 3e-8. The trunk never draws or slot-fills chai's rows.

| top-ranked, 18 cases | lDDT | TM | iLDDT | DockQ |
|---|---|---|---|---|
| reference | 0.686 | 0.614 | 0.417 | 0.387 |
| AF3's pool, slot draw of 1,024 (before) | 0.685 | 0.603 | 0.410 | 0.390 |
| AF3's pool, whole | 0.674 | 0.607 | 0.405 | 0.371 |
| chai-lab's rows (now) | 0.687 | 0.614 | 0.409 | 0.385 |

Which route made the reference is not settled: on 9sr1 (one 17-residue chain) the a3m route reproduces its pTM to
3e-4 where the server route (which drops a single-protein job's query row) is 2e-3 off, but on 9zcl and 9oeg no route
tried reproduces it exactly (9zcl pTM: a3m route 0.735, the package's TaxID-tagged pairing.a3m with chai's own species
pairing 0.756, against 0.765). Memory: a deep chai alignment's trunk scratch is given back after the trunk where the
MSA outweighs the pair, and the grouped outer product's two whole buffers are a lever, so 9oeg (1,456 tokens, 10,000
rows) folds on a 40 GB A100 (it ran out twice: the distogram after the trunk, and the transition's whole-rows lever
taking the outer product's room).

## OpenDDE-v2: the port, its memory, and CASP17 (2026-12-08)

OpenDDE-v2 (Aureka, OpenDDE 2.0.0, the OpenDDE-v2 Community License) is OpenDDE's network at c_s = c_z = 512 -
triangle heads 16, the diffusion's pair 256, 1,021 M parameters. It is a variant of OpenDDE (cpp/featurise/variants.h):
the same network and dialect but for two of 2.0.0's featurisation changes, `emptyTemplateGapAll` (no template anywhere:
every empty slot GAP, where 1.1.0 gaps the first and zero-pads the rest) and `unknownMasked` (an unknown polymer
residue a masked design position - its MSA rows GAP but the query's, its profile from that, no deletions or template
atoms). Its widths are the blob's (af3-any-model 73fab36, `opendde/opendde_v2.int8.bin.zst`); one hard-coded width
was in the way, the atom encoder's trunk single (384, now off its LayerNorm).

**Parity.** colabfold-jax's opendde_v2 (355a543) against genuine OpenDDE 2.0.0: all 23 input cases of its vendor
harness at <= 2.4e-4. This port against colabfold-jax's oracles on 6MRR, `--exact`: target_feat 2.3e-8, z_init 1.4e-7,
z_after_template 1.1e-7, z_after_msa 1.9e-7, trunk_out_pair 1.05e-6, single 3.8e-7, the expander and refiner on the
oracle's inputs 0 to 1.6e-7, denoise 2.4e-6, confidence 1.6e-7 to 3.9e-7. The oracles came from LocalFold's dumpers
(dump_af3_trunk_taps / denoise, and copies of the OpenDDE structural and confidence dumpers taking MODEL and MODEL_DIR)
and its export-model.mjs --oracle; the JS dialect there has no v2, so the exported template passes were set to v2's
(template.0.repeat 4) by hand - without that, z_after_template read 4.1e-2, which is the GAP-slot convention alone.

**Memory: what an OpenDDE fold needs, measured.** The fit check said 10.7 bytes a channel a structural pair plus the
trunk's pairs, from when the confidence head ran on the structural tokens; it refused CASP17 9yrq and 9yrb (2,234 and
2,224 residues, ~4,200 structural tokens) on a 96 GB card. Measured as the smallest --memory a fold completes in with
the check off (a throwaway build): with the structural pair in f32, 9yw4 17-18 GB and 11ag 23-24 GB (~7.0 bytes over
an 8.1 GB base). Then the structural pair went bf16 on the fast path (the expander writes it, the refiner runs on
PAIR16, prepareDiffusion is told: DIFF_PAIR16, apart from TRUNK_PAIR16) and the residue trunk's pair parks in host
memory from the expander to the confidence head: 9yw4 15-16, 11ag 18-19, 9oef (1,446 residues, 2,776 structural
tokens) 28-29 GB, running out in the refiner's triangle (~5.2 bytes). The check asks 5.5 (fast) / 7.5 (--exact). 9oef
folds on a 40 GB A100; a 96 GB card takes ~2,900 residues. 11ag's five seeds with the bf16 pair: pLDDT unchanged to
two decimals; the gate's opendde_v2-6mrr 1.869 -> 1.876 A.

**Speed.** Against OpenDDE 2.0.0 in its fastest supported setup (opendde-kernel and cuEquivariance; 2.0.0 times
featurisation and forward together, so InferenceRunner.predict is timed alone), warm, one sample, 4 passes, 200 steps,
A100: 68 tokens 0.58 / 9.82 s (17x), 256 2.56 / 13.02 (5.1x), 384 5.22 / 22.85 (4.4x), 512 9.20 / 38.19 (4.2x);
colabfold-jax 7.41 / 15.19 / 25.80 at 256 / 384 / 512. On CASP17 at OpenDDE's own settings (5 seeds x 5 samples, 10
passes, 200 steps, whole job wall time): RTX PRO 6000 against 2.0.0 with opendde-kernel 1.86-2.0x (9yv2 159 / 296 s,
9zcl 235 / 437, 12es 313 / 588, 37mf 499 / 978, 9oef 745 / 1506); GH200 against 2.0.0 with cuEquivariance (no
opendde-kernel on aarch64) 7-20x (11eh 22 / 412, 9yw4 171 / 1219, 12er 220 / 1750). The diffusion now takes all of a
job's seed x sample runs in one batch where the lever allows: OpenDDE's 25 at 518 residues, 20.7 -> 19.3 s (A100).
Where the rest goes at 1,036 tokens: grid attention 46% of a trunk pass (its flash core grows as n^3; it already
takes its exponentials two to an instruction), the transition 19%, the triangles 16% each.

**CASP17** (`~/benchmark`, OpenStructure's compare-structures / compare-ligand-structures against the deposited
assemblies). Over 13 cases where all three finished, top-ranked prediction: the package's own OpenDDE-v2 predictions
lDDT 0.753, TM 0.649, DockQ 0.520, ligand within 2 A 0.347; genuine 2.0.0 rerun on the RTX and GH200 from the
package's inputs 0.747, 0.664, 0.521, 0.369 (it reproduces the package); this port 0.774, 0.652, 0.582, 0.369. The
means of 25 agree case by case but on 9oef and 9oeg, where this port is far better in every sample (9oef mean lDDT
0.79 against genuine's 0.42 from the package's inputs): its job is the ColabFold-form alignment (6,855 row-paired rows
a chain) where the package pairs by species (13,084 / 9,307 / 1 rows) - the input, not the port.
Over the 19 cases this port has folded, top-ranked: lDDT 0.752 against the package's 0.726, TM 0.657 / 0.643, DockQ
0.470 / 0.398, ligand within 2 A 0.397 / 0.456 (the means of 25 agree; the top-1 pick differs on a few ligand cases).
9yrb (2,224 residues, 4,184 structural tokens) folds on the RTX PRO 6000 in 2,044 s, its five trunks 1,800 of them, mean
lDDT 0.79 as the package's; OpenDDE 2.0.0 with opendde-kernel ran out of memory on every seed on the same card (it
asked for 16.8 GiB more with 78 GiB held).

**Genuine OpenDDE 2.0.0 needed two things to fold CASP17.** Its CCD cache lacks A1CZA, A1DPN, A1J75, A1J76 and
A1J91 (the CASP17 ligands): their RCSB definitions appended to a copy of components.cif and their molecules built with
Protenix's gen_ccd_cache routine into a copy of the RDKit pickle, given as OPENDDE_ROOT_DIR. And installing
opendde-kernel downgrades rdkit to 2025.9.6, which cannot read that pickle ("attempt to add self-bond", on every job):
rdkit 2026.9.3 restored.

## Helico: Protenix v1 conditioned on contacts (2026-12-09)

Helico (timodonnell/helico, Apache-2.0) is Protenix v1.0.0 trained MSA-free with one added input: a three-state
residue contact map (0 unknown, 1 no contact, 2 contact) through a bias-free 3 -> 128 linear into `z_init`. Its weights
are not published as an af3-any-model blob; colabfold-jax's `converters/helico.py` (not yet merged there) writes a
float32 one (416 records), read from `<weights-dir>/af3am-helico/` and never fetched (fetch.h refuses).

It is a VARIANT of protenix2 (cpp variants.h) - every width read off the blob - with five differences:

- **The template stack's triangle is 128 wide on a 64-channel pair** (v2's is 64), and its attention four heads (v2's
  two). The heads were already read off the shapes; the triangle assumed its hidden width was the pair's. `triangle()`
  now reads it off `.projection` (2H columns): where H != C it takes the unfused form - the one a 64-channel template
  stack already took - with every buffer, the contraction's batch and the centre norm at H. Every fused and blocked form
  is gated on H == C, so no other model moves (the af3 gate, 46 cases, all ok). Sharded or TIGHT_STACK with H != C is
  refused rather than run.
- **No MSA module** (dialect `msaFree`): the blob carries the module's untrained initialisation, which no pass runs;
  and `s_inputs`' profile and deletion mean zeroed by the featuriser, as Helico's `build_s_inputs(use_msa=False)` does -
  gating the module alone would leave the alignment's conservation in `s_inputs`.
- **The contact table** (`contact_conditioning/weights`, walked as `trunk.embedder.helicoContact`): added after the
  bond terms through constraints.cuh's `addConstraintTable`, the batch's `contactState` (af3-featurise `--contacts=`)
  as the index. Not cached across jobs: the batch's device copy IS the index, forgotten with the input. With no map
  nothing is added, as `fold(contacts=None)` adds nothing - not the UNKNOWN row everywhere.
- **The AdaLN shift bias** (`single_cond_bias/bias` at 75 sites: the token transformer's 48, the three atom
  transformers' 27): Helico's `norm_s` has a bias Protenix's lacks. Its scale half the converter folds into
  `single_cond_scale/bias`; its shift half (`W_sh b`) has no slot, so it is a new tensor, applied in the token
  transformer's folded conditioning (the bias row's shift half, zero for every other model) and after the atom
  transformers' shift projection. Zeroing them moves 8HXS 0.06-0.08 A (CA, same seed) with pLDDT unchanged to two
  decimals - read, and small, as ~4% of each shift should be.
- **Run defaults** (`--defaults`): 10 passes, 5 samples, 200 steps (train.py's inference(), inference.py's fold()).
  Ranking is AlphaFold 3's score, where Helico ranks a monomer by pTM - 100 x clash; on these targets the two agree.

Two refusals: `--contacts` for any other model, and Helico's blob folded under another dialect (its contact table
present without `msaFree`).

**Held to Helico's own PyTorch package, stage by stage** (2026-12-09; `~/data/helico-port/oracle/parity.sh` on the
GH200: Helico's modules run in float32 on THIS port's featurised batch, their seams appended as the oracles this binary
already checks - `oracle.trunk.stages.*`, `oracle.denoise.*` at sigma 16, `oracle.realdenoise.*` at 0.5 on a real
re-noised structure, `oracle.confidence.stages.*`). On 8HXS with its full map, and 7BQD with cf-mfold's list and with
none, `--exact`:

| | relRMS |
|---|---|
| target_feat, z_init, z_after_template, trunk_in_single, single | 5e-8 - 2e-7 |
| trunk_out_pair | 8.4e-7 - 9.6e-7 |
| denoiser (sigma 16 / 0.5), every inner seam | 8.8e-7 / 3.1e-7, each seam <= 1.7e-6 |
| confidence pLDDT (real atoms) / PAE / PDE | 1.1e-7 / 2.9e-7 / 3.6e-7 |

Getting there found five things, none visible to the end-to-end gate the first version of this section relied on:

- 🔴 **THE FIRST "1e-3 EVERYWHERE" WAS THE ORACLE.** Helico's `load_model()` casts the model to bfloat16 on Ampere and
  newer unless told otherwise, and `.float()` after it only restores bf16-rounded weights - 1.1e-3 at the very first
  seam, carried through all of them, with the port right throughout. `load_model(ck, dtype=torch.float32)`. Found by
  recomputing the atom conditioning in float64 from each side's own inputs and weights: both exact, and different.
- **Eight LayerNorm biases dropped by the converter** - Helico's diffusion uses biased `nn.LayerNorm`s where Protenix's
  are weight-only (the conditioning's pair, single and noise norms, the atom encoder's two trunk norms, the decoder's
  output norm, `s_to_token_norm`, `out_norm`), so the vendor map had nowhere to put them: the denoiser 1.2e-2 at its
  first seam. This graph already reads an optional offset at all eight, so the converter emits them, and now REFUSES
  any Helico tensor it neither maps, emits nor lists as provably inert (the attention pair norms' `z_norm` biases: one
  constant per head on every logit of a row, which softmax cancels).
- **The confidence head's two `s_inputs` projections exchanged**: Helico applies `linear_s1` along rows and Protenix
  along columns, and Helico's own Protenix loader maps them by name. PAE 4.8e-3 -> 2.9e-7 swapped back in the converter.
  Found by testing variants of Helico's head against the port's output, after a float32-noise perturbation showed the
  head well-conditioned (2e-7) - so the 4.8e-3 could not be rounding.
- **Protenix's inference-time MC dropout on the recycled pair** (0.4, on 40% of seeds) came with the protenix2 column;
  Helico has none. It is why two seeds of four read 87.7 pLDDT where Helico in float32 reads 91.2 on every seed - the
  gap the first version blamed on precision. Overridden off: all four seeds 91.16 now.
- **Reference conformers**: Helico places the CCD's ideal coordinates, centred per residue and never rotated - not
  Protenix's CCD-cache conformers or its random transform. A new row, `ccdIdealConformers`, and two overrides.

And two refusals for what Helico never saw: an alignment (`--search`, `--a3m`, a job's MSAs) and a template (its
embedder only ever builds Protenix's four empty slots).

End to end, four seeds of five samples (`~/data/helico-port/gate/run.sh`), against Helico as it ships (bfloat16):

| | none | cf-mfold top L | true, rest absent |
|---|---:|---:|---:|
| 8HXS Helico | 11.37 ± 0.28 (pLDDT 34.8) | 2.57 ± 0.34 (84.7) | 1.90 ± 0.05 (90.8) |
| 8HXS cf-af3 | 10.42 ± 0.97 (36.0) | 2.34 ± 0.07 (84.7) | 1.94 ± 0.03 (91.2) |
| 7BQD Helico | 1.95 ± 0.13 | 1.80 ± 0.11 | 1.77 ± 0.10 |
| 7BQD cf-af3 | 1.89 ± 0.03 | 1.75 ± 0.04 | 1.74 ± 0.02 |

(The sampler is this port's default, geometric with exponential updates; with `--update=euler --schedule=karras`,
Helico's own, pLDDT is the same to 0.01.) Published as af3-any-model `033ef45` (`helico/helico{,.fp16,.int8}.bin.zst`);
the int8 blob, which the binary fetches, folds within the seed spread of the float32 one on every arm. The gate's
cases: `helico-6mrr`, and `helico-5caj-contacts` - a natural protein, pLDDT 27 without its contact list and 91 with,
where a build that ignored the table cannot pass.

On one resident server (`served_helico.py`: five jobs whose contact maps differ, then the first again) every warm fold
is its cold fold to 0.000 A. 🔴 Its first run read 1-13 A on EVERY case, the first included, and was the test's fault:
`--seed` went to the fold and not to the featuriser. A warm fold that differs from its cold one on job #1 is a
configuration difference, not carried state.

## hopper-sync (2026-12-12): Protenix-2's transition fused, and a rule that is one card's

Milot Mirdita's commit (an H100 PCIe) sends the C = 256, I = 1,024 transition to `tri90::transition` in place of glu90 + cuBLAS,
and turns tok90 off for five or more samples from 1,024 tokens. Measured on the GH200:
- the transition: Protenix-2's warm trunk 245 -> 225 ms at 256 tokens, 1,020 -> 944 at 512 with the f16 form; with the e4m3
  up-projection ESMFold2 runs (measured free there, and here: 5CAJ pLDDT 94.89 / 94.87 / 95.02 for glu90 / f16 / e4m3, all
  within 0.03 A) **214 and 907 ms**. So the e4m3 form is on where the FP8 forms are. Chai-1 does not take this path (byte-equal).
- tok90 against flashGridHalf at those shapes is the OTHER way round here: 75.1 against 116.0 us at 1,024 x 5, 119.4 / 173.0
  at 1,024 x 8, 202.6 / 286.2 at 1,664 x 5 (the H100 PCIe: 178.2 / 160.5, 432.5 / 388.0). The rule is kept for every Hopper
  card but one named "GH200". Unexplained - CLAUDE.md's "a hand kernel's win is one card's", between two cards of one architecture.

## Not built: 8-bit keys for `flash90` (2026-12-12)

The A100 branch's emulation said an 8-bit pair attention is accurate; `flash90K` is two thirds loads; so: K (and Q) as e4m3,
2 KB key tiles and one k32 score product a tile. Measured before building anything:
- **accuracy, emulated** (q, k, v rounded through e4m3 x16 in place before the kernel; P rounded through e4m3 x256 in it;
  5CAJ with its alignment, seeds 0-2, same seed against the f16 kernel, where two seeds are 0.23-0.45 A apart):
  q, k, v **0.01-0.02 A**, pLDDT +0.02; P alone 0.14-0.15 A, pLDDT -0.28; both 0.14 A. So 8-bit operands are free and an
  e4m3 P is not (three mantissa bits on the weights themselves) - V must stay f16, since an 8-bit V needs an 8-bit P.
- **the most it could win, timing only** (the K tiles loaded as {16, 64} boxes - half the bytes - and one k16 score product in
  place of two; wrong numbers, right traffic; `test_flash90`, ms a call): 256 tokens 0.063 -> 0.061, 512 0.323 -> 0.312,
  1,024 2.032 -> 2.102. Three percent of the kernel at best, nothing at 1,024.
So a fifth fewer bytes a tile is NOT a fifth less load time: with the bias, K and V tiles of four rows asked for together a
stage, it is the stage's latency out of L2 that the softmax waits on, not the byte count (as the merged-loads test said
from the other side). Not built.

## Chai-1's parallel updates on the Hopper kernels (2026-12-12): trunk 9-11% faster

Chai-1 sums its block's updates over the block's INPUT (trunk.cuh, `parallelPairUpdates`): every update after the first reads
a copy of z0 and adds into the pair (`RESIDUAL_INTO`). The tri90 paths were in-place only, so half its triangle
multiplications ran `triIn256K` / `triangleOutK` (0.62 + 0.39 ms a call at 512 tokens against 0.21 + 0.22) and every
transition glu90 + cuBLAS. Now `triOutG90K` and `transIn90K` take a `dst`: the output kernel reads the residual's values
straight from the other pair (the tile it LayerNorms for the gate stays the one read) and stores there; the transition's
epilogue adds there. Warm trunk on a GH200: **196 -> 175 ms at 256 tokens, 835 -> 758 at 512**; 5CAJ with its alignment 0.04 A
from the fold before, pLDDT 93.77 both.

**...and its 64-wide pair attention on `flash90`** (`flashGrid2R<64>` was a quarter of the trunk). The head width was already a
template parameter; 64 needed an 8 KB K or V tile under the 128B swizzle, four k-steps of Q K^T, an m64n64 P V product with 32
accumulators, and two rows a block where 32-wide heads have four (`Lay<2, 3, 64>`, 208 KB). Warm trunk **175 -> 164 ms at 256
tokens, 751 -> 671 at 512**; 5CAJ 0.02 A from the fold beside it, pLDDT 93.76 both. Chai-1's trunk on this card since
yesterday: 913 -> 671 ms at 512 tokens.

**...and its transition, whose hidden width is 512** (`transIn90K<.., TIK>`: the width a template parameter - as a kernel
argument it cost ESMFold2's trunk 1%): glu90 + cuBLAS -> the fused kernel with both projections e4m3. **164 -> 152 ms at 256
tokens, 671 -> 627 at 512**; 5CAJ 0.06 A from yesterday's fold, pLDDT 93.77 -> 93.79, 1.575 -> 1.590 A to the crystal.
Chai-1's trunk at 512 tokens: 913 ms two days ago, 627 now (1.46x). What is left: the attention's projections
(`lnNormHeadsK` and cuBLAS, a fifth of the trunk: gin90 / gout90 are 128 channels only).

## Written and not taken: the 256-channel attention projection in one Hopper kernel (2026-12-12)

What is left of Chai-1's and Protenix-2's trunks outside the kernels above is the pair attention's input: `lnNormHeadsK` (the
normed pair and the raw bias), a bias-layout pass, a transposed gather, cuBLAS's f16 GEMM into q | k | v | gate and a gate-bias
pass - a fifth of Chai-1's trunk at 512 tokens (40 + 85 ms and the small passes, of 627). The A100 branch fused these on s8
(`gridi8.cuh`) for 4%. The same on wgmma, f16 and exact: `gin256K`, gin90's contract with ESMFold2's transition's front half -
a 128-row tile LayerNormed into shared memory by two warpgroups, the weight streamed a 64-column block a ring slot, m64n64k16
chains, two blocks in flight, staged blocks stored by TMA, the bias heads from a resident [16][256] weight. It folds right
(5CAJ: Chai-1 0.07 A and Protenix-2 0.03 A from the old path, pLDDT within 0.05) and is SLOWER:

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | 153 / 639 | 209 / 892 |

In a 512-token Chai-1 trunk the kernel is 143 ms where what it replaces is ~130. Taken apart by the profiler's own time for
it: without its products 92 ms; without the row loads 132; without the bias 138; every slot loading the SAME weight block
(hot in L2) 143.5. So two thirds of it is not products, and not L2 misses: it is the weight's stream into shared memory.
A 128-row tile takes the whole [1,024][256] f16 weight through each block's ring - 512 KB a tile, 1 GB a call, 3.6 TB/s
across the card while nothing else runs - where gin90 at 128 channels holds its 128 KB resident. Three things changed
nothing or made it worse: the rows loaded a tile ahead (642 -> 642 ms), three staging buffers so no block waits on the
store before it (642 -> 639), and plain 16-byte stores from per-warp staging in place of TMA's (642 -> 701: the 0.5 GB of
output a call must go by TMA). What would work is fewer weight bytes a row: 256-row tiles (no room beside f16 slots) or
e4m3 operands (a quarter of the traffic with both) - an approximation on q, k and v's inputs that nobody has measured in
these models, so not built on a guess. Code not kept.

**...and then built on e4m3, after measuring that it is free: trunk 3% (`af3/src/gin256.cuh`).** The accuracy first, emulated in
the old path (the normed rows through e4m3 x16 before cuBLAS's GEMM, the weight through e4m3; 5CAJ with its alignment, two
seeds, same seed against the exact path): Chai-1 0.02-0.05 A, pLDDT within 0.05; Protenix-2 0.02-0.06 A with the rows
rounded, 0.03-0.26 A with the weight too (the 0.26 nearer the crystal), pLDDT within 0.02. So the kernel is an FP8 form
(`fp8TriHopper`; `--no-fp8` takes the old path): the tile e4m3, the weight e4m3 in 16 KB blocks, m64n64k32 chains.

As first written on e4m3 it only tied (631 ms against 627: halving the products and the weight's bytes moved it 143 -> 139 ms, so
the f16 form's "weight stream" above was the wrong reading of its own ablation). Taken apart properly - a SECOND launch into a
scratch output with parts removed, so nothing downstream sees garbage - of 120 ms: the LayerNorm alone 34, the products 35, the
16 four-byte staging stores a block 29, the TMA stores 5, the row loads 6; and the pair bias as exact f32 dot products in the
LayerNorm's registers another 25. What it became:
- the LayerNorm two rows a pass (a half-warp a row, 16 channels a lane: four shuffle levels for five, gin90's shape): 120 -> 110;
- the staging as four `stmatrix` a block: nothing (the stores were not the cost; the conversions and the gate bias are);
- the bias in registers moved to shared-memory weights: 110 -> 209 ms (!), so the bias is a seventeenth block of the same e4m3
  products instead (its heads the block's first columns): 3 ms, and no measurable change in the folds.

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | **147 / 608.5** | **200 / 852** |

5CAJ, two seeds, same seed against the old path: Chai-1 0.02 / 0.04 A (pLDDT 93.79 / 93.70 against 93.82 / 93.74), Protenix-2
0.04 / 0.06 A (94.87 / 94.66 against 94.87 / 94.71). From 192 x 192 pairs. Lessons that outlive the kernel: time a part by
launching the kernel a second time without it, never by removing it from the fold; a warp a row is a slow LayerNorm HERE (the same change in ESMFold2's
`transIn90K`, whose rows are not loaded a tile ahead, was 2% SLOWER - 143.5 -> 146.3 ms of trunk at 512 - and is not in); f32 work in the LayerNorm's registers is not free next to products.

## The diffusion's token products on 8 bits: what the denoiser tolerates, and what cuBLASLt's FP8 GEMM gives (2026-12-12)

A token block is eight launches (the qkvg GEMM, tok90, the output GEMM, the gated add + adaLN, the transition's up GEMM, SwiGLU,
its down GEMM, the gated add + adaLN), 32 us at 256 tokens, 24 blocks a step, 200 steps: 210 of a 319 ms fold.
**Measured by emulation** (the f16 GEMMs kept; their weights and/or inputs rounded through e4m3 first; 5CAJ with its alignment,
same seed against the exact fold, two seeds of which are 0.23 A apart):

| rounded | CA RMSD to the exact fold | pLDDT |
|---|---|---|
| all four weights | 0.01-0.02 A (three seeds) | -0.02 |
| the transition's up input (x16) | 0.01 A | +0.01 |
| the transition's down input, the gated activation (x1, x4, x16) | 0.00-0.01 A | -0.01 |
| the attention's output, before its projection (x16: clips at 28) | 1.16 A | -4.5 |
| the qkvg GEMM's input (x16) | 0.25 A | -0.7 |
| those three inputs at x4 | 0.26 A | -0.85 |
| ...at x64 (clips at 7) | 26 A | -40 |

So the TRANSITION's two GEMMs can be 8-bit for nothing, the attention's output needs a scale that does not clip, and the
qkvg input is the sensitive one. **What an FP8 GEMM is worth there** (cuBLASLt e4m3 -> f16 against cublasGemmEx f16, us a
call, eager; scratch `t/g8.cu`): 256 x 768 -> 3,072: 4.67 / 5.06; 256 x 1,536 -> 768: 4.30 / 5.33; 512 rows 5.42 / 6.43 and
4.75 / 5.85; 1,024 rows 7.72 / 9.54 and 5.72 / 6.51; 256 x 768 -> 768: 3.99 / 4.80. About 1.4 us a block at 256 tokens and
2.1 at 512 - 2% and 1.4% of a fold - because a GEMM this small is ~4 us whatever its operands: the launch floor (a gated add
+ adaLN, which computes almost nothing, is 2.5 us). Eight launches at that floor are 20 of a block's 32 us. The lever is the
NUMBER of launches, and every fusion needs a GEMM of our own that matches cuBLAS at 256-1,024 rows by 768 - cuBLAS moves
~33 MB of tiles into shared memory in the ~2.5 us it has after its launch, several times the rate any TMA ring here has
reached, so that is the thing to learn before writing one. Also measured and closed this round: a fourth ring stage for
`flash90` in the room the gate's tiles left (trunk 406.7 -> 405.4 ms at 512 tokens: nothing).

**Taken: the transition's DOWN projection as an FP8 GEMM** (diffusion.cuh, where the card's FP8 forms are on): the 1,536-wide
SwiGLU kernel writes its gated output e4m3 at x4 (a flag, `SWIGLU_E8`), the weight is e4m3, cuBLASLt multiplies them into the
f16 residual. The fold: 320 -> 316 ms at 256 tokens, 488 -> 486 at 384, 717 -> 709 at 512, 2,597 -> 2,593 at 1,024 (the
diffusion 210.6 -> 207.3, 282.0 -> 272.4, 431.7 -> 427.1). 5CAJ with its alignment, three seeds, same seed against the exact
fold: 0.01 / 0.01 / 0.00 A, pLDDT 95.21 / 95.36 / 95.31 against 95.24 / 95.34 / 95.31. The gate passes unchanged.
(🔴 its first version asked for `krows == grows` and so never ran at 261 tokens, whose rows are padded - the three seeds read
0.00 A because the files were byte-identical. A same-seed 0.00 A at an 8-bit form means the form did not run.)

**...and its UP projection** (the adaptive LayerNorm ahead of it writes e4m3 at x16 into bytes of its own - `ADALN_E8` - the
weight e4m3, cuBLASLt's FP8 GEMM into the f16 widening): the diffusion 207.5 -> 206.3 ms at 256 tokens, 245.2 -> 240.6 at 384,
272.7 -> 267.8 at 512, 428.0 -> 420.9 at 1,024. 5CAJ, three seeds, same seed against the exact fold: 0.01 A each, pLDDT 95.22 /
95.36 / 95.30 against 95.24 / 95.34 / 95.31 (the files differ from the down-only build's: it ran). With both, the diffusion is
210.6 -> 206.3, 248.8 -> 240.6, 282.0 -> 267.8 and 431.7 -> 420.9 ms: 1.4%, 1.7%, 2.0% and 0.4% of the fold.
The gate's `opendde_v2-6mrr` (whose denoiser takes both forms) moved past its RMSD tolerance - 1.86 A in the baseline, 1.885
with the down projection alone, 1.798 with both, pLDDT 86.82 and pTM 0.8307 unmoved throughout - and the GH200 baseline is
re-recorded for it: the first gate case to say anything about these forms, and what it says is 0.06 A nearer the crystal.

## The Hopper kernels' size floors were unmeasured from below (2026-12-12)

ESMFold2's "from 256 tokens" hid a 2.2-2.4x trunk under 256 residues (dev/ef2.md); AlphaFold 3's kernels said "from 192". Swept
with one knob (`h90Min()`, common.cuh; `AF3_H90_MIN`), warm trunk ms on a GH200:

| tokens | 64 | 80 | 96 | 128 | 160 |
|---|---|---|---|---|---|
| floor 192 (before) | 36.4 | 42.6 | 48.8 | 54.9 | 77.4 |
| every kernel from 64 | 35.3 | 37.9 | 38.7 | 41.1 | 59.8 |
| the exact kernels from 64 (shipped) | | | 44.6 | 47.3 | 64.9 |

"Every kernel" includes tin90 / tout90, the triangle's e4m3 planes: with them the gate's glycan case (pLDDT 45.9, unfolded)
reads 44.1 and fails, so those two stay at 192 and the exact ones (flash90, gin90, gout90, trans90, lnh90, gin256, the
256-channel transition) go to 64: all three gates pass on unchanged baselines. A fold is 242 -> 234 ms at 128 tokens, 273 -> 260
at 160 - the diffusion is three quarters of it there. Left on the table and measured: another 6 ms of trunk at 128 tokens
for an approximation one unfolded case can see.

**Built and not kept: the attention's output projection as an FP8 GEMM** (6f49074's `AF3_OUT8=1`; `tok90K` writes its output e4m3 at x2 -
`TOK90_E8` - and cuBLASLt projects it). The diffusion 182.6 -> 177.6 ms at 128 tokens, 208.2 -> 204.5 at 256, 269.6 -> 266.1 at
512, 422.3 -> 420.0 at 1,024. 5CAJ, three seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 against 95.24 / 95.34 /
95.31 (the emulation at x0.5 to x8 said the same). But the gate's unfolded glycan case reads pLDDT 44.77 for 45.93 and its
ligand measure 0.020 for 0.014 - the case that also kept tin90 / tout90 at their floor - and `opendde_v2-6mrr` swings back
0.06 A. Two gate cases for 1% of a fold: not taken - and not kept behind a switch either: with the switch off the dormant
branch in tok90K's epilogue cost the diffusion ~1 ms (208.1 against 206.6-207.8 ms at 256 tokens, 269.6 against 267.3-268.1 at 512).
The code is in 6f49074 if a card or a model ever wants it (as a template parameter, not a runtime flag).

**The triangle's e4m3 kernels from 64 tokens too (2026-12-12, later): the glycan case that held them back is seed noise.**
`af3-glycan` (RNase B with its glycan, ~130 tokens, unfolded) read pLDDT 44.1 for 45.9 with tin90 / tout90 under 192 tokens and
failed the gate. Folded at six seeds in three arms, pLDDT:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| tin90 / tout90 from 192 | 46.44 | 47.08 | 44.66 | 44.12 | 43.96 | 46.25 | 45.42 |
| ...from 64 | 46.02 | 46.49 | 45.85 | 43.55 | 43.42 | 45.19 | 45.09 |
| the exact arm (`--no-fp8`) | 45.41 | 47.22 | 44.58 | 46.29 | 42.83 | 44.37 | 45.12 |

A seed moves it three points; the exact arm differs from the shipped one by up to 2.2 at one seed, in both directions; the
three means are within 0.33. One seed of this case cannot rank forms. So `h90TriMin()` is 64 as well: the trunk 44.6 -> 39.3 ms
at 96 tokens, 47.0 -> 41.2 at 128, 65.9 -> 58.9 at 160 (from 48.8 / 54.9 / 77.4 this morning: 1.24-1.33x), a fold 242 -> 228 ms
at 128 tokens. The GH200 baseline's glycan is re-recorded (45.93 -> 44.11); every other case passes unmoved, AlphaFold 2's too.
The FP8 attention-output projection (6f49074, removed) was turned down on this same case's word and is worth a second look as
a template variant.

**...and so the FP8 attention-output projection is in after all, as a template variant** (`tok90K<.., E8>`, `TOK90_E8`;
`AF3_OUT8=0` for f16). With the switch a template parameter the f16 arm costs nothing (205.7 ms of diffusion at 256 tokens,
as before) and the e4m3 one is 180.3 -> 175.9 ms at 128 tokens, 205.7 -> 202.0 at 256, 268.4 -> 263.3 at 512. 5CAJ, three
seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 (exact 95.24 / 95.34 / 95.31). The glycan case over six seeds:
45.92 47.12 44.47 46.32 43.08 44.05 with it, 46.02 46.49 45.85 43.55 43.42 45.19 without (means 45.16 / 45.09).
`opendde_v2-6mrr` goes back to 1.863 A from 1.792 - it has now read 1.86, 1.885, 1.798 and 1.863 under four denoiser
roundings with pLDDT 86.8 every time. Baseline re-recorded for those two. The diffusion since this morning: 224.8 -> 202 ms at
256 tokens against main, 307.3 -> 263 at 512.

## 2026-12-12 (H100 PCIe): Hopper e4m3 MSA pair-weighted averaging (`af3/src/msapwa90.cuh`)

Replaces `layerNorm + vg GEMM + scaleRows + msaVToHeads + batched W_h V_h GEMM + msaFromHeads + outputProjection` on
Hopper (`sm_90a`, `heads == 8 && d == 32 && (Cm == 64 || Cm == 128) && S >= 32`, `AF3_MSAPWA90=0` off) with three
`wgmma`/TMA kernels over 1-byte head-major intermediates (`3 B/elem` vs `10 B/elem`):
1. `msaVg8K<CM, FROM_LN, HAS_MASK>`: persistent 2-WG CTA with resident `W_v`/`W_g` in SMEM (`W_v` columns pre-scaled on
   device by `colScaleV[c] = clamp(16 / std(gamma * W_v[:,c]), 0.25, min(256, 64 / max|W_v[:,c]|))`), fusing optional
   LayerNorm and `chaiMask`, writing `v8` `[8][S*32][n_pad]` (`e4m3`, 32B-aligned `n_pad`) and `sig8` `[8][S][n][32]`
   (`uint8` `round(255 * sigmoid(gate))`).
2. `pwa90ResV_K` (`n <= 1024`, resident `V` in SMEM) / `pwa90StreamK` (`n > 1024`): 2D TMA `SWIZZLE_128B` +
   `wgmma.m64n128k32.f32.e4m3.e4m3` over `w8` (`256 * softmax`) and `v8`, overlapping `sig8` loads before `wgmma_wait0`,
   writing contiguous `out8` `[8][S][n][32]` (`e4m3`, 111 regs, 0 spills, 0 `C751x`).
3. `msaOut8K<CM>`: persistent 2-WG CTA reading contiguous `out8`, `wgmma.e4m3` against `W_out / colScaleV` (`1747 GB/s`,
   72 regs, 0 spills), residual-adding into `t.msa` (f32).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5CAJ`, 261 tokens, `fixtures/5caj-a.a3m` 7,907 rows):
- **Boltz-2**: trunk `440.8 -> 373.7 ms (-15.2%, -67.1 ms)`, whole fold `785.7 -> 719.6 ms (-8.4%, -66.1 ms)`.
- **Chai-1**: trunk `449.4 -> 388.7 ms (-13.5%, -60.7 ms)`, whole fold `655.3 -> 598.7 ms (-8.6%, -56.6 ms)`.
- **RoseTTAFold3** (1,024 MSA rows): trunk `246.1 -> 235.4 ms (-4.4%, -10.7 ms)`, whole fold `530.3 -> 520.6 ms (-1.8%, -9.7 ms)`.

Accuracy & checks:
- 4-seed `5CAJ + 7,907 MSA` (exact `--no-fp8` / old / new):
  - Boltz-2: pLDDT `95.19 / 95.19 / 95.19`, CA(old, new) `0.190 A`, CA(new, exact) `0.378 A` (old vs exact `0.443 A`).
  - Chai-1: pLDDT `93.69 / 93.56 / 93.58`, CA(old, new) `0.059 A`, CA(new, exact) `0.489 A` (old vs exact `0.483 A`).
  - RoseTTAFold3: pLDDT `87.77 / 87.78 / 87.70`, CA(old, new) `0.102 A`, CA(new, exact) `0.157 A` (old vs exact `0.219 A`).
- 8-seed Boltz-2 (`5CAJ + 7,907 MSA + ATP`) ligand bond RMS (`af3/bonds.py`): exact `0.0476 A`, old `0.0490 A`, new `0.0507 A`.
- `pwa90StreamK` (`n = 1088, S = 64` Boltz-2): verified clean (`pLDDT 55.04 -> 55.49`).
- `af3/gate.py` passed 20/20 cold + all 10 served checks (`0.0000 A`) on unchanged baselines; `sm_80` and `sm_75` compile clean.

### Hopper fused e4m3 token-transition up-projection + SwiGLU (`af3/src/upswiglu90.cuh`) + GH200 `ac30ccf`/`f5c29f9` (H100 PCIe)

Wired `af3/src/upswiglu90.cuh` (`AF3_UPSW90=0` off; unified `BN=64` interleaved weight layout serving both `1WG BN=64` for
`krows <= 448` and `2WG BN=128` for `krows > 448`, winning all the way to `3,072` rows and 5-sample diffusion) into
`af3/src/diffusion.cuh`, and took GH200's `ac30ccf` (`gin256` on short-of-room path; forced short-pair Protenix-2 512:
`1,561.0 -> 1,240.6 ms`, `-20.5%`) and `f5c29f9` (multi-threaded `appendMatrix2`).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`d10c196` -> this commit):
- **AlphaFold 3 `5CAJ + 7,907 MSA` (1 sample)**: diffusion `264.9 -> 252.9 ms (-12.0 ms, -4.5%)`, whole fold `440.2 -> 428.6 ms (-11.6 ms, -2.6%)`, pLDDT `95.44 / 95.45`.
- **AlphaFold 3 `5CAJ + 7,907 MSA` (5 samples, 1,305 rows)**: diffusion `503.9 -> 491.0 ms (-12.9 ms, -2.6%)`, whole fold `696.7 -> 685.0 ms (-11.7 ms, -1.7%)`, pLDDT `95.45 / 95.47`.
- **AlphaFold 3 `512` (1 sample)**: diffusion `349.9 -> 333.9 ms (-16.0 ms, -4.6%)`, whole fold `889.5 -> 872.6 ms (-16.9 ms, -1.9%)`.
- **AlphaFold 3 `1,024` (1 sample)**: diffusion `634.4 -> 605.2 ms (-29.2 ms, -4.6%)`, whole fold `3,500.1 -> 3,469.4 ms (-30.7 ms, -0.9%)`.
- **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `267.6 -> 254.7 ms (-12.9 ms, -4.8%)`, whole fold `738.4 -> 725.5 ms (-12.9 ms, -1.7%)`, pLDDT `94.94 / 94.94`.
- **Protenix-2 `512`**: diffusion `351.3 -> 334.7 ms (-16.6 ms, -4.7%)`, whole fold `1,509.1 -> 1,492.1 ms (-17.0 ms, -1.1%)`.
- **8-seed `af3-kitchen-sink` ligand bond audit (`af3/bonds.py`)**: old `0.0504 A` mean (med `0.0500`, mainchain `0.0359 A`, pLDDT `78.87`) vs new `0.0514 A` mean (med `0.0505`, mainchain `0.0357 A`, pLDDT `78.71`).
- **Gates**: `ef2/gate.py` passed 8/8 + 9/9 served (`0.0000 A`) unchanged; `af3/gate.py` passed 16/20 unchanged + every served arm (`0.0000 A`), re-recorded `af3/gate-baseline.h100-pcie.json` for 4 single-seed cases nudged by keeping `silu*val` in FP32 (`protenix2-6mrr 1.515 -> 0.661 A`, `openbind0-6mrr 1.780 -> 1.703 A`, `opendde_v2-6mrr 1.873 -> 1.816 A` — all closer to crystal — and unfolded `af3-glycan pLDDT 46.48 -> 47.06`).

### 6-model `5CAJ + 7,907 MSA` warm whole-fold scorecard vs `origin/main` (H100 PCIe, median of 3 after warmup, ms)

| model | `main` trunk / diff / fold | `neon-opt-h100` trunk / diff / fold | speedup |
|---|---|---|---|
| AlphaFold 3 | 256.3 / 293.2 / 554.9 | 172.0 / 252.5 / 428.5 | **1.29x** |
| Boltz-2 | 555.1 / 324.9 / 890.6 | 338.7 / 288.1 / 633.5 | **1.41x** |
| Protenix-2 | 676.8 / 319.1 / 1,007.3 | 463.9 / 271.1 / 741.6 | **1.36x** |
| Chai-1 | 778.9 / 208.2 / 998.5 | 329.7 / 162.5 / 499.5 | **2.00x** |
| ESMFold2 `ef2-fast` | 89.2 / 199.3 / 298.2 | 59.9 / 119.4 / 187.9 | **1.59x** |
| ESMFold2 `ef2.1 + MSA` | 280.4 / 197.8 / 502.9 | 202.5 / 118.1 / 344.8 | **1.46x** |

### Hopper fused atom-block kernels: `atomQkv90LnK` + 0-`C7518` `atomFfn90LnK<UP, HAS_TR2>` (H100 PCIe)

- `af3/src/atomffn90ln.cuh`, `af3/src/atom.cuh`:
  - **`atomFfn90LnK<UP, HAS_TR2>`** (`AF3_AFFN90=0` off, `384` threads, `0` spills, `0` `C751x`): fuses `Transition2` (`gathered @ W_tr2`) into slice 0 of `tm_up`, with **both warpgroups running `mmaSS64`** (`st + wg * 8192u`, eliminating `ptxas (C7518)` wgmma serialization that occurs when only WG0 runs `mmaSS128` inside `if (wg == 0)`!), hoisting `act`/`gate`/`scale`/`shift` behind `mmaSS64` into a separate 16 KB `sAtt` buffer. Also covers `!deferAdd` (encoder block 2) and multi-sample `NS > 1` (`pr = row < q1 ? row : row % q1`).
  - **`atomQkv90LnK<PRE_NORMED>`** (`AF3_AQKV90=0` off, `512` threads, `0` spills, `0` `C751x`, `164 KB` SMEM with `sOut` overlapped over `sW`): fuses `adaLn2K` + 4-WG `wgmma` `[A,128]@[128,128]` for `Q, G, K, V` with hoisted loads, supporting block 0 (`PRE_NORMED=true`) and `NS > 1`.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`75e74bb` -> this commit):
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (1s)**: diffusion `252.4 -> 248.7 ms (-3.7 ms, -1.5%)`, whole fold `442.2 -> 435.6 ms (-6.6 ms)`, pLDDT `95.45 / 95.39`.
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (5s)**: diffusion `490.7 -> 482.1 ms (-8.6 ms, -1.8%)`, whole fold `705.7 -> 697.1 ms (-8.6 ms)`, pLDDT `95.46 / 95.43`.
  - **AlphaFold 3 `512` (1s)**: diffusion `333.2 -> 327.4 ms (-5.8 ms, -1.8%)`, whole fold `898.0 -> 889.0 ms (-9.0 ms)`.
  - **AlphaFold 3 `1,024` (1s)**: diffusion `605.0 -> 602.9 ms (-2.1 ms, -0.4%)`, whole fold `3,538.2 -> 3,530.9 ms (-7.3 ms)`.
  - **Boltz-2 `5CAJ + 7,907 MSA` (`UP=true`)**: diffusion `289.1 -> 283.5 ms (-5.6 ms, -1.9%)`, whole fold `647.9 -> 643.5 ms (-4.4 ms)`, pLDDT `95.10 / 95.03`.
  - **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `271.6 -> 266.5 ms (-5.1 ms, -1.9%)`, whole fold `756.5 -> 749.6 ms (-6.9 ms)`, pLDDT `94.94 / 94.94`.
  - **Protenix-2 `512`**: diffusion `351.0 -> 345.8 ms (-5.2 ms, -1.5%)`, whole fold `1,537.7 -> 1,533.8 ms (-3.9 ms)`.
  - **Chai-1 `5CAJ`**: diffusion `163.1 -> 162.9 ms (-0.1 ms)`, pLDDT `93.70 / 93.70`.
- **8-seed `af3-kitchen-sink` audit (`af3/bonds.py`)**: ligand bond RMS `0.0506 -> 0.0496 A` mean (max `0.057 -> 0.056`), mean pLDDT `75.85 -> 75.62`.
- **Gate**: 17/20 cold + all 32 served arms (`0.0000 A`) passed unchanged; re-recorded `af3/gate-baseline.h100-pcie.json` for 3 single-seed f16 reduction-order moves (`protenix2-6mrr 0.661 -> 1.522 A` returning to pre-`upswiglu90` `1.515 A` at identical `pLDDT 87.83/87.80, pTM 0.8817/0.8815`; `af3-kitchen-sink pLDDT 82.58 -> 81.72`; unfolded `af3-glycan pLDDT 47.06 -> 44.98`). `sm_80` and `sm_75` compile clean.

### Hopper FP8 `e4m3` OuterProductMean (`gopm::inK8` + `fp8GemmTN`) + GH200 `b465083`/`b533b46` (H100 PCIe)

- **`af3/src/gopmin.cuh`, `af3/src/trunk.cuh`** (`AF3_OPM8=0` off): inspired by A100 `14b6225`'s 8-seed OPM accuracy proof, added `gopm::inK8<CM, O, LN_GIVEN>` (`0` spills, `90/128` regs) which fuses LayerNorm (or reads `lnGiven` for `CM=128` Protenix-2 / OpenDDE) + `L`/`R` projection + mask + `e4m3` quantization (`scale8 = 4.f`) + shared-memory transpose directly into `[n*O][Sp]` (`Sp = ceil16(S)`, zero-padded past `S`, half the bytes of f16 `opm.lr`), feeding cuBLASLt `fp8GemmTN` (full FP32 accumulation).
- **GH200 `b533b46` & `b465083`** (`af3/src/upswiglu90.cuh` synced verbatim from GH200, `af3/src/diffusion.cuh`): 3-part `n96` `upSwiglu90K` (`AF3_UPSW3=0` off) for Boltz-2's conditioned transition and `E8B` (`AF3_NR8=0` off) `upSwiglu90K` for Chai-1 / RoseTTAFold 3.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5e33ff6` -> this commit, `5CAJ + 7,907 MSA`):
  - **Boltz-2**: trunk `337.6 -> 318.2 ms (-19.4 ms, -5.8%)`, diffusion `283.4 -> 271.4 ms (-12.0 ms, -4.2%)`, whole fold **`639.9 -> 607.7 ms (-32.2 ms, -5.0%, 1.47x vs main)`**, pLDDT `95.03 / 95.12`.
  - **Protenix-2**: trunk `463.2 -> 443.5 ms (-19.7 ms, -4.3%)`, diffusion `266.6 -> 266.4`, whole fold **`749.8 -> 728.5 ms (-21.3 ms, -2.8%, 1.38x vs main)`**, pLDDT `94.94 / 94.95`.
  - **Chai-1**: trunk `331.2 -> 329.9`, diffusion `163.1 -> 157.9 ms (-5.1 ms, -3.1%)`, whole fold **`515.1 -> 509.4 ms (-5.8 ms, -1.1%)`**, pLDDT `93.70 / 93.70`.
  - **AlphaFold 3**: trunk `171.8 -> 169.4 ms (-2.4 ms, -1.4%)`, diffusion `248.6 -> 248.1`, whole fold **`435.8 -> 432.6 ms (-3.1 ms)`**, pLDDT `95.39 / 95.44`.
- **8-seed ligand bond & pLDDT audits (`af3/bonds.py`)**:
  - Boltz-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `95.16 -> 95.17`, ligand `0.0516 -> 0.0525 A` (max `0.059 -> 0.063`).
  - Protenix-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `94.70 -> 94.68`, ligand `0.0483 -> 0.0489 A` (max `0.052 -> 0.054`).
  - Chai-1 `5CAJ+ATP`: mean pLDDT `92.01 -> 92.02`, ligand `0.0460 -> 0.0474 A` (max `0.056 -> 0.061`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.

### Hopper `f32` MSA transitions (`tr90::trans90K<0, true>` + resident-weight `tr90::trans64_90K`) + A100 `5a73985` (H100 PCIe)

- **`af3/src/trans90.cuh`, `af3/src/fusedtransition.cuh`** (`AF3_TR90F32=0` off, 0 `C751x` warnings, exact FP16 `wgmma` / FP32 accum):
  - `tr90::trans90K<0, true>` (`C=128, I=512`, `float*` rows): keeps the raw `float` tile in SMEM (`sR`, 64 KB, 4 slabs of 32 floats × 128 B swizzle) and writes back via 4-slab TMA store (`FLOAT32`, box `{32, 64, 1}`), cutting HBM traffic by 33% (`3.18 -> 2.12 GB` per Protenix-2 call, `42.56 -> 26.55 ms` across 16 calls on `5CAJ + 7,907 MSA`).
  - `tr90::trans64_90K` (`C=64, I=256`, `float*` rows): all 96 KB of weights (`W1a`/`W1b`/`W2`) load once via TMA and stay resident in SMEM for the entire persistent loop (2 compute WGs, 256 threads, double-buffered `sR` overlapping TMA store with next-tile LN/`wgmma`), cutting Boltz-2's 16 calls `19.31 -> 11.93 ms` (`1.62x`).
- **A100 `5a73985`** (`af3/src/af3.cu`, byte-identical): starts host clash/disorder scoring asynchronously beside the confidence head (`-4 to -6.5 ms` whole fold across every model). Also picks up our Commit K `ef2/src/pair90.cuh` live-tiling fix (`triOutG90K<1>` `44.83 -> 39.48 ms` on Protenix-2).
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`e52bb62` -> this commit, `5CAJ + 7,907 MSA`):
  - **Protenix-2**: trunk `442.6 -> 418.6 ms (-24.0 ms, -5.4%)`, whole fold **`727.4 -> 697.8 ms (-29.7 ms, -4.1%, 1.44x vs main)`** (CA dRMSD `0.037 A`, pLDDT `96.99 / 97.01`).
  - **Boltz-2**: trunk `315.5 -> 306.6 ms (-8.9 ms, -2.8%)`, whole fold **`605.4 -> 590.5 ms (-14.9 ms, -2.5%, 1.51x vs main)`** (CA dRMSD `0.053 A`, pLDDT `95.02 / 94.98`).
  - **Chai-1**: trunk `329.4 -> 318.0 ms (-11.4 ms, -3.5%)`, whole fold **`507.9 -> 490.0 ms (-17.9 ms, -3.5%, 2.04x vs main)`**.
  - **AlphaFold 3**: trunk `169.8 -> 168.9 ms (-0.9 ms)`, whole fold **`433.2 -> 428.7 ms (-4.5 ms, -1.0%, 1.29x vs main)`**; 5-sample **`701.6 -> 693.1 ms (-8.5 ms, -1.2%)`**.
  - **Protenix-2 `512` (1 MSA row)**: neutral (`1530.7 -> 1530.4 ms`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.


### Hopper TMA + `wgmma` Denoiser GEMM Stages (`af3/src/denoisegemm90.cuh`, H100 PCIe)

- **`af3/src/denoisegemm90.cuh`, `af3/src/diffusion.cuh`** (`AF3_DGEMM90=0` off; `AF3_DGEMM90_MASK` bitmask `1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out`; 0 `ptxas C751x` warnings; `maxErr=0.0000` across all 20 kernel paths on random inputs vs cuBLASLt):
  - **FP8 `outProj` (`768 -> 768`)** & **FP8 `downProj` (`1,536 -> 768`)**: `fp8TileK` (`1x32s6` / `1x64s6` / `2x64s6` / `1x64s12`) + `fp8CtK` (`C^T = W @ X^T` with `stmatrix.m8n8.x4.trans` and non-stalling multi-slab TMA store at `BM = 96/128/192` for `M = 513..1536`).
  - **FP16 `q/k/v/g` (`768 -> 3,072`)**: `f16CtK` (`C^T = W @ X^T`, `64x64 / 64x104 / 64x136 / 128x96 / 128x128 / 128x192 / 128x256` -> exact `96 CTAs = 1 wave` on 114 SMs across `M = 64..1024`, zero cluster fragmentation, non-stalling multi-slab TMA store).
  - **Standalone 24-block L2-cold CUDA Graph (`>140 MB >> 50 MB L2`, us/call vs cuBLASLt)**:
    - `outProj` FP8: `128: 3.41->3.01 (-11.6%)`, `261: 3.73->3.22 (-13.5%)`, `384: 3.69->3.10 (-15.9%)`, `512: 3.94->3.10 (-21.3%)`, `768: 4.07->3.72 (-8.8%)`, `1024: 4.14->3.80 (-8.1%)`, `1305: 4.97->4.23 (-14.8%)`.
    - `downProj` FP8: `261: 4.46->4.25 (-4.8%)`, `384: 4.84->4.25 (-12.4%)`, `512: 5.06->4.27 (-15.6%)`, `768: 5.24->5.07 (-3.2%)`, `1024: 5.62->5.33 (-5.2%)`, `1305: 6.35->5.89 (-7.2%)`.
    - `q/k/v/g` FP16: `128: 5.97->5.26 (-11.8%)`, `195: 6.01->5.58 (-7.3%)`, `261: 6.34->5.82 (-8.2%)`, `384: 7.05->6.76 (-4.1%)`, `512: 8.06->7.47 (-7.3%)`, `768: 9.93->9.68 (-2.5%)`, `1024: 12.34->12.11 (-1.9%)`.
  - **Dead ends measured on H100 PCIe (114 SMs, 8 GPCs of 14 SMs)**: weight-stationary `BN=64` (`11.4–55.6 us`, bottlenecked by per-SM TMA intake ~70 GB/s); 8-CTA `4x2`/`2x4` cluster TMA multicast (`+1.3 to +5.7 us` slower — 8-CTA clusters only pack 1/GPC on 14-SM GPCs -> 64 active SMs = 2 cluster waves + `cluster_sync()` stalls).
- **Interleaved warm `--serve` ABBA whole-fold A/B (`4c9f448` -> this commit)**:
  - **AlphaFold 3 `5CAJ+MSA`**: diff `248.5 -> 244.8 ms (-3.8 ms)`, fold **`428.0 -> 424.3 ms (-3.7 ms, -0.9%)`** (dRMSD `0.0182 A`, pLDDT `95.42/95.42`).
  - **AlphaFold 3 `5CAJ` 5-sample (`M=1,305`)**: diff **`483.1 -> 472.1 ms (-11.0 ms)`**, fold **`691.0 -> 680.0 ms (-11.1 ms, -1.6%)`** (dRMSD `0.0393 A`).
  - **AlphaFold 3 `5CAJ` 11-pass 5-sample** (published protocol): diff **`488.8 -> 476.8 ms (-12.1 ms)`**, fold **`989.0 -> 977.9 ms (-11.1 ms, -1.1%)`** (dRMSD `0.0222 A`).
  - **AlphaFold 3 `512`**: diff **`327.6 -> 317.5 ms (-10.1 ms)`**, fold **`878.6 -> 869.0 ms (-9.6 ms, -1.1%)`**.
  - **AlphaFold 3 `1,024`**: diff `602.7 -> 597.0 ms (-5.8 ms)`, fold `3509.0 -> 3505.4 ms (-3.6 ms)`.
  - **Boltz-2 `5CAJ+MSA`**: diff `271.5 -> 267.8 ms (-3.7 ms)`, fold **`594.0 -> 589.9 ms (-4.1 ms, -0.7%)`** (dRMSD `0.1018 A`, pLDDT `95.08/95.09`).
  - **Protenix-2 `5CAJ+MSA`**: diff `266.6 -> 263.0 ms (-3.6 ms)`, fold **`701.5 -> 698.0 ms (-3.5 ms, -0.5%)`** (dRMSD `0.0313 A`, pLDDT `94.97/94.97`).
  - **Chai-1 `5CAJ+MSA`**: diff `157.8 -> 153.4 ms (-4.4 ms)`, fold **`489.1 -> 485.4 ms (-3.8 ms, -0.8%, 2.06x vs main)`** (pLDDT `93.73/93.73`).
- **Gate & portability**: `af3/gate.py` passed 20/20 cold + 32/32 served (`0.0000 A`); updated 3 single-seed K-summation-order entries in `af3/gate-baseline.h100-pcie.json` (`protenix2-6mrr` RMSD improved `1.522->0.662 A`, `af3-glycan` pLDDT improved `44.98->45.74`, `opendde_v2-6mrr` `1.782->1.832 A` at identical pLDDT `86.82`/pTM `0.8301`). `sm_80` and `sm_75` compile clean.

### Hopper Wide-Pair Triangle Output (`af3/src/toutw90.cuh`, `C = 384 / 512`) + Borrowed `tinw90` / `AF3_WIDE_FP8` / `AF3_OPM8_PAD=64` (H100 PCIe)

- **Measured H100 PCIe 80 GB Hardware SOL (`dev/probes/sol.cu`)**: `114` SMs, `50` MB L2, `1,740 MHz` sustained (`1,755` max @ 350 W); FP16 Tensor **`725 TFLOPS`** (`697` 1 WG/SM), FP8 e4m3 **`1,423 TFLOPS`** (`1,341` 1 WG/SM); HBM2e **`1,940 GB/s` read / `1,960 GB/s` write** (96% of 2,039 GB/s theoretical); L2 -> SM via TMA **`80 GB/s`/SM** (`9.14 TB/s` summed); empty launch floor **`2.11 us`**.
- **Borrowed peer wins verified on H100 PCIe**:
  - GH200 `58654a7` (`AF3_WIDE_FP8=1` in `af3/src/pairtrack.cuh`) + `ca7ba7a` (`af3/src/tinw90.cuh`, `AF3_TINW90=0` off): `5CAJ + 7,907 MSA` 4-pass fold OpenDDE `1371.5 -> 1295.3 ms (-76.2 ms)`, OpenDDE-v2 `1926.8 -> 1778.4 ms (-148.4 ms)`, IntelliFold-2 `1795.2 -> 1642.6 ms (-152.6 ms)`.
  - RTXPRO6000 `d21e53f` (`AF3_OPM8_PAD=64` in `af3/src/trunk.cuh`): Boltz-2 `-2.4 ms` trunk / `-1.5 ms` fold (byte-identical).
- **Brand-new `af3/src/toutw90.cuh` (`triangleOutK<384/512>` -> Hopper TMA + `wgmma`, `AF3_TOUTW90=0` off / `1` FP8 e4m3 default / `2` exact FP16, 0 `C751x` warnings)**:
  - `CTA_SM = 2` (`<= 112 KB` SMEM -> 228 concurrent CTAs on 114 SMs): 2-stage 16 KB `sProd` TMA ring -> `ldmatrix.trans` transpose into `sA` (bf16) -> in-place LayerNorm to `e4m3` (`32 KB` `sA`) or `f16` (`64 KB`) -> 3-stage `sW` TMA ring (`48 KB`) + `m64n128k32`/`k16` `wgmma` overlapped with full 128-col `sT2`/`sP` (`32 KB`) TMA prefetch -> in-place `pair += acc * sigmoid(t2)` -> TMA store. Zero host sync (`poolAllocT` + `absMaxK` + `FORGET_HOOKS`).
  - **Standalone vs `1,940 GB/s` HBM SOL**: `C=384`: `L=261` **`137.9 us` (`78.2%` SOL)**, `L=384` `280.9 us` (`83.1%`), `L=512` `481.3 us` (`86.2%`) (FP16: `187.1 / 390.1 / 658.1 us`, 1 bf16 ULP `0.0312`); `C=512`: `L=261` **`191.1 us` (`75.2%` SOL)**, `L=384` `396.2 us` (`78.6%`), `L=512` `684.4 us` (`80.9%`).
- **Interleaved warm `--serve` A/B on H100 PCIe (`5CAJ + 7,907 MSA`, pre-P -> `+tinw90` -> `+toutF16` -> `+toutFP8`)**:
  - **4-pass**:
    - **OpenDDE (`C=384`)**: trunk `966.1 -> 893.3 -> 864.9 -> 839.6 ms`, fold **`1371.5 -> 1295.3 -> 1266.2 -> 1239.1 ms`** (`-56.2 ms` from `toutw90`, **`-132.4 ms / -9.7%`** total; dRMSD `0.021 A`, pLDDT `96.34/96.36`).
    - **OpenDDE-v2 (`C=512`)**: trunk `1464.6 -> 1320.1 -> 1269.4 -> 1224.3 ms`, fold **`1926.8 -> 1778.4 -> 1722.6 -> 1674.3 ms`** (`-104.1 ms` from `toutw90`, **`-252.5 ms / -13.1%`** total; dRMSD `0.081 A`, pLDDT `93.18/92.99`).
    - **IntelliFold-2 (`C=512`)**: trunk `1506.8 -> 1357.5 -> 1302.2 -> 1259.9 ms`, fold **`1795.2 -> 1642.6 -> 1586.6 -> 1543.2 ms`** (`-99.4 ms` from `toutw90`, **`-252.0 ms / -14.0%`** total; dRMSD `0.028 A`, pLDDT `93.95/93.88`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3652.6 -> 3448.1 -> 3291.2 ms` (**`-361.3 ms`, `1.11x`**, `toutw90` alone `-156.9 ms`).
    - **OpenDDE-v2**: `5148.0 -> 4713.8 -> 4436.3 ms` (**`-711.7 ms`, `1.16x`**, `toutw90` alone `-277.5 ms`).
    - **IntelliFold-2**: `4833.1 -> 4374.4 -> 4099.6 ms` (**`-733.5 ms`, `1.18x`**, `toutw90` alone `-274.8 ms`).
- **8-seed `5CAJ + 7,907 MSA + ATP` ligand bond audit (`AF3_TOUTW90=0` vs `1`)**:
  - OpenDDE: pLDDT `94.41 -> 94.40`, ligand `0.0485 -> 0.0505 A` (max `0.052 -> 0.056`).
  - OpenDDE-v2: pLDDT `92.10 -> 92.10`, ligand `0.0517 -> 0.0519 A` (max `0.055 -> 0.056`).
  - IntelliFold-2: pLDDT `93.45 -> 93.47`, ligand `0.0496 -> 0.0510 A` (max `0.054 -> 0.057`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` (`af3`/`af2`/`ef2`) and `sm_75` (`af3`) compile clean.

### 2026-12-12 (H100 PCIe): Wide-pair grid-attention input `af3/src/ginw90.cuh` (`C = 384 / 512`, `K8Q8` into `flash90`) — OpenDDE `-273 ms` (`-8.4%`), OpenDDE-v2 `-379 ms` (`-8.6%`), IntelliFold-2 `-307 ms` (`-7.6%`) on 11p5s
- **New kernel `af3/src/ginw90.cuh`** (`AF3_GINW90=0` off, `AF3_GINW90_Q8=0` f16-out / `1` default `K8Q8` into `flash90`'s existing gated `D=32/64` e4m3 + RB path; 0 `C751x` warnings, zero host sync via device `absMaxK` + `packTransposeE4K`, `FORGET_HOOKS` registered):
  - Persistent row-resident `BM=128, BN=128, BK=128` (`NCWG=2`, 384 threads, `<= 212 KB` SMEM): 4-row batched bf16 LayerNorm (row or transposed column) -> swizzled e4m3 `sX` (read once per call!) -> 6-slot × 16 KB TMA weight ring (`sW`) -> `m64n128k32` `wgmma` -> 3-deep × 8 KB `sStage` TMA store (`Q/K/G` e4m3 + `V` f16, plus fused pair-bias layout).
  - Standalone `K8Q8` (`L=261 / 384 / 512`): `C=384` **`165.7 / 351.3 / 604.4 us`** (vs `282.1 us` replaced path at 261 = `1.68x`), `C=512` **`247.2 / 546.9 / 919.9 us`** (vs `398.8 us` = `1.60x`). Also tested `BN=64` 2-acc (`C7514`, +24–50 us slower) and register row preload (`PRE8`/`PRE16`, slower at L=384/512 vs 4-row batched LN).
- **Interleaved warm `--serve` ABBA on H100 PCIe (`5CAJ + 7,907 MSA`, pre-R -> `ginw90` f16-out -> `ginw90` `K8Q8`)**:
  - **4-pass 1-sample**:
    - **OpenDDE (`C=384`)**: `1235.0 -> 1179.5 -> 1129.6 ms` (**`-105.4 ms` fold / `-96.1 ms (-11.5%)` trunk**, vsOld `0.025 A`, crys `1.97->1.97 A`, pLDDT `96.37->96.34`).
    - **OpenDDE-v2 (`C=512`)**: `1666.1 -> 1581.3 -> 1522.5 ms` (**`-143.6 ms` fold / `-133.2 ms (-11.0%)` trunk**, vsOld `0.031 A`, crys `1.99->1.98 A`, pLDDT `93.00->92.96`).
    - **IntelliFold-2 (`C=512`)**: `1528.2 -> 1453.9 -> 1422.1 ms` (**`-106.2 ms` fold / `-103.8 ms (-8.3%)` trunk**, vsOld `0.034 A`, crys `2.11->2.10 A`, pLDDT `93.88->93.91`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3257.8 -> 2984.6 ms` (**`-273.3 ms (-8.4%)` fold / `-270.1 ms (-11.7%)` trunk**, vsOld `0.021 A`, crys `1.92->1.92 A`, pLDDT `96.41->96.38`).
    - **OpenDDE-v2**: `4391.1 -> 4012.0 ms` (**`-379.1 ms (-8.6%)` fold / `-369.8 ms (-11.0%)` trunk**, crys `1.80->1.79 A`, pLDDT `93.12->93.10`).
    - **IntelliFold-2**: `4053.9 -> 3747.2 ms` (**`-306.7 ms (-7.6%)` fold / `-295.9 ms (-8.6%)` trunk**, vsOld `0.017 A`, crys `2.22->2.22 A`, pLDDT `93.77->93.76`).
- **Ligand bond audit (`5CAJ + 7,907 MSA + ATP`, `AF3_GINW90=0` vs `1`)**:
  - OpenDDE (8 seeds): `0.0515 -> 0.0500 A` (med `0.0520 -> 0.0490`, max `0.056 -> 0.055`).
  - OpenDDE-v2 (8 seeds): `0.0515 -> 0.0508 A` (med `0.0500 -> 0.0490`, max `0.059 -> 0.056`).
  - IntelliFold-2 (16 seeds): off `0.0505` (med `0.0505`), f16-out `0.0499` (med `0.0500`), K8Q8 `0.0571` (med `0.0515`, 15/16 seeds `0.041–0.057`, 1 diffusion outlier `0.163`).
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` and `sm_75` (`af3.cu`) compile clean.

### H100A, 2026-12-12 — AF3 128-channel pair stack at 11 passes

H100 PCIe, 114 SMs, CUDA 12.8. Three runs of `dev/probes/sol.cu` peaked at 371.6 T f16 MAC/s,
703.3 T e4m3 MAC/s, 1.949 / 1.986 TB/s HBM read / write and 8.84 TB/s summed L2 to shared
(78 GB/s per SM at full occupancy). Empty 114-block launch 2.07–2.25 us.
5CAJ with `fixtures/5caj-a.a3m`, resident `--recycles=10 --samples=5`, 200 steps, seed 0.
CUPTI on a warm fold at 3774978f, including confidence calls to the same kernels.
The column output and transition run separately here because fusion would add a wave (6 vs 5).

| Kernel | Calls | Total ms | us/call | Tensor us | Traffic us | us / estimated floor |
|---|---:|---:|---:|---:|---:|---:|
| flash90K | 1184 | 106.61 | 90.0 | 10.9 | 27.1 | 3.32x |
| tin90K | 1184 | 56.57 | 47.8 | 12.0 | 18.8 | 2.54x |
| gin90K | 1184 | 50.22 | 42.4 | 9.0 | 26.9 | 1.58x |
| trans90K | 592 | 48.80 | 82.4 | 36.0 | 25.7 | 2.29x |
| toutg90K | 1184 | 46.13 | 39.0 | 6.0 | 27.8 | 1.40x |
| goutg90K | 1184 | 38.00 | 32.1 | 6.0 | 26.9 | 1.19x |
| cuBLASLt FP8 triangle contraction | 1184 | 28.84 | 24.4 | 4.3 | 21.8 | 1.12x |

Estimates use useful products over 261² pairs, 128 channels and 512 hidden, with the contraction
at its actual 288³ × 128. Count activation streams once at 1.949 TB/s, including 261 × 288 plane
writes in tin90. A bf16 pair is 17.44 MB. Q/K are one byte per channel and V and the attention
result two each. Count repeated reads against L2 where reused across SMs. For trans90 the weights
are 393,216 bytes per 128 pairs, up to five tiles per SM, plus the pair input. For flash90 each
busy SM receives up to 12 groups of four rows × five K/V tiles of 6,144 bytes each plus Q and
resident bias, about 21 us at 78 GB/s. Tensor time includes the 8-column row sum. The estimates
exclude softmax, normalization, synchronization and tile waste. Cache hits can reduce the HBM term.
The 50 MB L2 can hold the contraction's 42.5 MB operands and result, so the traffic estimate there
is a streaming comparison, not a measured DRAM count.

The largest gap is attention. At 261, five 64-key tiles cover 320 keys. The last has five live keys.
For 1–16 live keys on the H100 PCIe resident-bias Q8/K8 path, use m64n16k32 for the last score
product, one bias load and one 16-key value and sum step. Full tiles lose their mask branch.
The TMA pipeline still advances once per tile. The same softmax and precision apply throughout.
A deeper ring alone and masking the final bias once in registers were each within about 1–2%.

Standalone interleaved medians over 81 trials, in us, against the original kernel with the same
inputs and all output bytes checked. 195 tokens 42 → 36, 261 82 → 74, 390 215 → 195,
450 283 → 256. Zero differences at 129, 144, 145, 195, 257, 261, 272, 273, 300, 321, 390, 450,
464, 465 and 512. AF3 also compiled for sm_75 and sm_80.

Two rounds per binary in new/old/old/new order, one warmup then five resident jobs each.
Pooled medians, ms. AF3 trunk 472.1 → 462.2, diffusion 492.9 → 491.2, whole 1003.6 → 994.3
(−0.9%, 1.39x over main c55cb2a7 at 1384.4). Warm CUPTI flash90K 106.61 → 96.16 ms,
90.0 → 81.2 us/call, now 3.00x the streaming floor. Same PDB, CA RMSD 1.990 Å, pLDDT 95.28.
Boltz-2 was effectively level at 1444.6 → 1441.6 ms over four warm jobs each, also identical.

Ligand control, 5CAJ with the same alignment and GOL (267 tokens keeps this dispatch active,
ATP would give 292), 11 passes and 200 × 5, seeds 0–7. All eight selected PDBs byte-identical.
Mean pLDDT 94.03 and mean ligand bond RMS 0.0235 Å in both. The seven warm times in these
separate audit batches were 1011.0 → 1015.1 ms, no measurable win there.

### H100A, 2026-12-12 — overlap the single track in captured passes

Tested GH200's efcccc7f through 0c9f54f6 on H100 PCIe. The pair logits stay on the main
stream. The rest of the single track can run alongside the next pair update. The streams
join before reusing the logits and again at the end of the stack. No changes to kernel
arithmetic, precision, or per-kernel bounds. The measurement of interest is how much of
the serial work disappears from the critical path, including any cost to diffusion.

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 10 recycles, 200 steps × 5 samples, one warmup
then five jobs per resident server in ABBA order. Medians of ten per arm in ms.

| Model | Trunk | Diffusion | Full fold | vs main c55cb2a7 | CA RMSD Å |
|---|---:|---:|---:|---:|---:|
| AlphaFold 3 | 469.75 → 462.80 | 501.15 → 501.65 | 1008.40 → 1001.35 | 1.38× (1384.4) | 1.990 |
| Boltz-2 | 860.35 → 844.95 | 548.20 → 550.60 | 1458.55 → 1445.05 | 1.60× (2310.8) | 2.154 |
| Chai-1 (10 passes) | 1094.40 → 1094.85 | 327.30 → 327.10 | 1476.20 → 1476.20 | — | 1.920 |

Selected PDBs were identical. The initial benchmark also included 36266fd1's skip in
scaleRowsK. Chai-1 on this branch uses mpwa90::msaVg8K directly for its 7,841 rows
(40 calls, no scaleRowsK in the CUPTI table). Left the mask change out.

Separate test of GH200 3d530b40 and a242a6cb, same 5CAJ protocol, three warm jobs per
binary. Original / gate scaling only / gate scaling and FP8 contraction, whole fold in ms.
OpenDDE 2900.1 / 2931.0 / 2899.4, IntelliFold-2 3670.8 / 3680.1 / 3672.6,
OpenDDE-v2 3956.7 / 3955.9 / 3952.9. Only the FP8 arm changed coordinates. No consistent
gain over the original here, so both changes stayed in the test build.

Rebuilt with only the stream change. Five warm jobs each, same protocol, candidate first.
AF3 992.5 → 985.4 ms, Boltz-2 1446.6 → 1428.2 ms. All five sample PDBs of the first
warm job matched the original for each model.

### H100A, 2026-12-12 — H100 af861923, wide pair transition

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 11 passes and 200 steps × 5 samples.
One warmup then three resident jobs per arm. Full fold medians in ms. The two
arms were built on the captured single track change before the EF2 edge change.
The latter targets 256 channels. These models have 384 or 512.

| Model | main c55cb2a7 | Before | After | vs main | CA RMSD Å before → after |
|---|---:|---:|---:|---:|---:|
| IntelliFold-2 | 4986.8 | 3636.4 | 3171.5 | 1.57× | 2.124 → 2.149 |
| OpenDDE-v2 | 5438.1 | 3938.7 | 3498.5 | 1.55× | 2.028 → 2.021 |
| OpenDDE | 3890.6 | 2963.9 | 2724.2 | 1.43× | 1.929 → 2.001 |

Same alignment plus ATP, seeds 0–7, 33 ligand bonds per selected sample.
The x2 gated activation scale gives the following accuracy tradeoffs.

| Model | Mean ligand RMS Å | Max ligand RMS Å | Mean pLDDT |
|---|---:|---:|---:|
| IntelliFold-2 | 0.04930 → 0.05032 | 0.05335 → 0.05536 | 93.53 → 93.54 |
| OpenDDE-v2 | 0.05305 → 0.05335 | 0.05740 → 0.05883 | 92.10 → 92.11 |
| OpenDDE | 0.05011 → 0.04942 | 0.05549 → 0.05463 | 94.42 → 94.25 |

IntelliFold-2 CUPTI, 592 transitions of 68,121 rows, C=512 and I=2048. Times
include the extra 25-row chunk after 68,096 rows. Normalize by transitions.

| Kernel | Total ms | us per transition | Estimated floor us | Ratio |
|---|---:|---:|---:|---:|
| lnPairE4K | 38.19 | 64.5 | 53.7 | 1.20× |
| glu90Fp8K | 244.04 | 412.2 | 315.8 | 1.31× |
| cuBLASLt FP8 down, large chunk | 112.41 | 189.9 | 143.1 | 1.33× |

LayerNorm streams 3 bytes/channel. The up projection uses 142.9 G MAC
(203 us at 703.3 T MAC/s). Its 1,065 × 16 tiles load 512 × (64 + 256)
bytes each from L2 at ~8.84 TB/s in aggregate. The down projection reads
the gated activation and reads and writes the bf16 residual at 1.949 TB/s,
with 101.5 us of tensor work. These are traffic estimates assuming hot weights.
The profiler groups the short down projection separately.

Length check for timing only, two copies of 1BRS A:D, 390 tokens without
an alignment. IntelliFold-2, 11 passes and 200 × 5, median of three warm
jobs, 7312.7 → 6316.5 ms (−13.6%).

### H100A, 2026-12-12, short final keys on gated D64 and one wide transition launch

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 11 passes, 200 steps × 5 samples.
Warm server, median of three full jobs after warmup against 47620510.
All five sample PDBs for the first warm job matched byte for byte per model.

| Model | Before ms | After ms | vs main c55cb2a7 | CA RMSD Å |
|---|---:|---:|---:|---:|
| IntelliFold-2 | 3136.4 | 3119.3 | 1.60× | 2.149 |
| OpenDDE | 2705.4 | 2702.9 | 1.44× | 2.001 |
| OpenDDE-v2 | 3499.7 | 3495.6 | 1.56× | 2.021 |

The two OpenDDE deltas are within timing noise. Isolating the transition change
in a separate ABBA with the same W1 trial on both arms, six warm jobs each,
IntelliFold-2 3199.00 → 3191.15 ms and OpenDDE 2724.25 → 2717.45 ms.
Rounding only the chunk limit lets TMA handle the last 25 rows in the same
launch. The scratch budget stays at 512M elements per gated activation.

D64 alone on top of that transition, IntelliFold-2 3153.5 → 3132.8 ms.
Two k32 instructions cover a 64-wide head for the last 1–16 keys.
Standalone flash90K, eight heads, bf16 output, 61 interleaved repetitions,
identical output at 129, 144, 145, 195, 257, 261, 272, 273, 300, 321,
390, 450, 464, 465 and 512. At 261, 306 → 275 us. At 390, 820 → 756 us.

IntelliFold-2 CUPTI at 261. Per call for attention, per transition for the
other rows. Transition floors as above. Attention streams 7 bytes per
channel (Q/K/G, V and output) plus 8 bf16 bias planes, 125.8 us at 1.949 TB/s.
QK at 703.3 T MAC/s and PV plus sums at 371.6 T MAC/s take at least 40.5 us.
Five query tiles reading K/V repeatedly from L2 stay below the streaming floor.

| Kernel | Total ms | Calls | us | Floor us | Ratio |
|---|---:|---:|---:|---:|---:|
| flash90K D64 | 431.61 | 1184 | 364.5 | 125.8 | 2.90× |
| lnPairE4K | 36.22 | 592 | 61.2 | 53.7 | 1.14× |
| glu90Fp8K | 241.27 | 592 | 407.6 | 315.8 | 1.29× |
| cuBLASLt FP8 down | 113.05 | 592 | 191.0 | 143.1 | 1.33× |

IntelliFold-2 ligand control, 5CAJ with MSA and GOL, 267 tokens. Seeds 0–7
gave byte-identical best PDBs. Mean bond RMS 0.03211 Å, max 0.04084 Å and
mean pLDDT 94.11 on both arms. Median over the seven warm jobs 3281.8 → 3241.9 ms.

Length check, 390 tokens (two copies of 1BRS A:D without MSA), three warm
jobs each. IntelliFold-2 6350.2 → 6276.7 ms. The first warm best PDB matched.

### H100A, 2026-12-12, gated D32 short-key tiles

The gated 32-wide heads now use the same narrow final score product as
the ungated heads on 114 SMs. One helper covers both query schedules and
both head sizes. The TMA layout, scales and reduction order stay the same.

5CAJ with fixtures/5caj-a.a3m, 11 passes, 200 steps × 5 samples, median
of three full jobs after a warmup on each binary against 9385dc42.
1BRS A:D at 195 tokens also exercises the paired-query variant.
OpenDDE there took 1644.1 → 1621.8 ms with matching best PDBs.

| Model at 261 | Before ms | After ms | CA RMSD Å |
|---|---:|---:|---:|
| OpenDDE | 2694.9 | 2673.9 | 2.001 |
| Protenix-2 | 1712.9 | 1693.7 | 1.924 |
| OpenDDE-v2 | 3457.7 | 3436.2 | 2.021 |

All five sample PDBs for the first warm job matched byte for byte per model.
At 261, OpenDDE has 12 heads of width 32. Q/K/G plus V and output at
7 bytes per channel, and the 12 bias planes, take at least 94.8 us at
1.949 TB/s. The useful score, value and sum products take 32.7 us at
703.3 and 371.6 T MAC/s. K/V traffic across five query tiles stays
below the streaming estimate at 8.84 TB/s from L2.
CUPTI measured 348.17 → 315.25 ms for 1144 gated single-query-tile calls,
304.3 → 275.6 us each, now 2.91× the streaming floor. A separate 8-head
bf16 standalone comparison at 261 took 165 → 147 us (81 interleaved pairs).
Against main c55cb2a7 the whole folds are 1.46× for OpenDDE, 1.53× for
Protenix-2 (main 2597.9 ms), and 1.58× for OpenDDE-v2.

OpenDDE, aligned 5CAJ + GOL, seeds 0–7. All eight best PDBs identical,
mean ligand bond RMS 0.03839 Å, max 0.05353 Å and mean pLDDT 95.216.

### H100A, 2026-12-12, Chai-1 timing boundary and BF16 triangle padding

Chai-1, 5CAJ with 7841 MSA rows, 10 native passes, 200 × 5. Both main
c55cb2a7 and 7a2d5d93 loaded ESM-2 3B and read esm.ids. buildTargetFeat()
calls esm2::embedChain before the fold clock starts. makeTrunk() records an
event and fillMsaRows() waits for it, so ESM computation finishes before
foldStart. In five warm requests per resident server after a warmup, timing
from publishing the job file until the done file appeared, 3288.03 → 1531.93 ms
(2.15×). This includes ESM and server I/O, with input features prepared
before submission. The built-in total on the same jobs was 3224.0 → 1466.0 ms
(2.20×). The 4× target including ESM is 822.0 ms.

Borrowed A100 ed4b3a8b, padding long BF16 triangle contractions to a
multiple of 16. H100 uses this path on OpenDDE. The standard AF3 FP8
contraction already uses a multiple of 16. OpenDDE, 11 passes and 200 × 5,
median of three warm folds. Timing inputs use repeated 1BRS A:D plus
a 5CAJ prefix, without MSA. 645 tokens 15300.4 → 15278.7 ms, essentially
level. 901 tokens 32109.0 → 31575.7 ms, a 1.66% reduction. All five PDBs
of the first warm fold matched at each length.

Standalone triContractBf16 on 384 channels, median of 31 after three warmups.
The larger bound here is streaming three bf16 arrays at 1.949 TB/s. The
tensor bound is 384 × width³ / 371.6 T MAC/s. At 912 it is 0.784 ms.

| Width | Out ms | In ms | Floor ms | Out / floor | In / floor |
|---:|---:|---:|---:|---:|---:|
| 648 | 0.602 | 0.626 | 0.496 | 1.21× | 1.26× |
| 656 | 0.599 | 0.640 | 0.509 | 1.18× | 1.26× |
| 904 | 1.878 | 1.620 | 0.966 | 1.94× | 1.68× |
| 912 | 1.232 | 1.321 | 0.983 | 1.25× | 1.34× |
| 1048 | 2.672 | 2.747 | 1.298 | 2.06× | 2.12× |
| 1056 | 2.107 | 2.144 | 1.318 | 1.60× | 1.63× |

### H100A, 2026-12-12, corrected Chai-1 protocol

The earlier 10-pass single-call Chai-1 result is superseded for the target
comparison. The full protocol relayed by GH200 requires 11 passes and two
denoiser calls per step. On Chai-1 use --recycles=11 --chai-second-order,
200 steps, five samples. 5CAJ with the deep alignment, one warmup, five
warm jobs per resident server, main c55cb2a7 → a2144cb7.

| Timing | Main ms | Optimized ms | Speedup | 4× target ms |
|---|---:|---:|---:|---:|
| Fold timer | 3919.7 | 1894.6 | 2.07× | 979.9 |
| Request including ESM-2 | 3984.78 | 1960.61 | 2.03× | 996.2 |

The trunk took 2981.1 → 1190.0 ms and diffusion 856.4 → 650.2 ms.
Both runs use ESM-2 from token IDs. The built-in timer excludes ESM as
verified above. The request boundary includes input and output handling.

An attention softmax trial using a balanced half2 maximum tree slowed a
four-head standalone call at 261 from 76 to 147 us, 5.42× the estimated
27.1 us floor. Reducing the two query rows together but retaining serial
maxima was level (74 us each). All outputs matched at 195, 261, 272,
300, 390, 450 and 512. Dropped both trials.

### H100A, 2026-12-12, direct e4m3 output for gated grid attention

Adapted H100 3cf7767d on top of our existing D32/D64 short-key tiles.
The gated result is stored at scale 8 and used directly by the FP8
output projection. Keep the prior BF16 path below 128 tokens. Protenix-2
on 6MRR (68 tokens) took 445.8 → 446.6 ms and the single-seed CA RMSD
moved from 0.662 to 1.528 Å with the unrestricted change. At 96 tokens
on a 5CAJ prefix, 456.6 → 457.2 ms. At 128, 570.5 → 569.7 ms and
at 195, 889.3 → 877.7 ms.

5CAJ, 261 tokens, deep MSA. Median of three warm resident jobs per
binary against a2144cb7, 11 passes, 200 steps, five samples. Chai-1
uses second order. CA RMSD against chain A covers 255 resolved residues.

| Model | Trunk ms | Fold ms | CA RMSD Å |
|---|---:|---:|---:|
| Chai-1 | 1191.2 → 1158.0 | 1897.0 → 1862.1 | 1.790 → 1.779 |
| OpenDDE | 1712.3 → 1690.3 | 2682.7 → 2659.6 | 2.001 → 1.984 |
| Protenix-2 | 1133.1 → 1119.7 | 1681.0 → 1669.6 | 1.924 → 1.878 |
| IntelliFold-2 | 2522.0 → 2461.7 | 3139.5 → 3079.9 | 2.149 → 2.137 |
| OpenDDE-v2 | 2387.2 → 2355.0 | 3450.6 → 3414.1 | 2.021 → 2.028 |

Chai-1 including ESM-2 took 1961.97 → 1926.99 ms, 2.07× main.
The final build with the length guard produced identical PDBs to the
unrestricted trial for all five samples of each model at 261.

Chai-1 CUPTI, 1184 calls each. Gated flash90K 206.16 → 184.47 ms
(174.1 → 155.8 us/call). At 261, Q/K/G each one byte, V two,
output one, plus four FP16 bias planes, 105.2 MB. Streaming time
54.0 us at 1.949 TB/s, 2.89×. Even five K/V reads at 8.84 TB/s
from L2 take less, as do the tensor products at ~20.3 us.
The output projection took 64.68 → 50.91 ms (54.6 → 43.0 us/call).
At 256 channels, 4.46 G MAC take 6.35 us at 703.3 T MAC/s. Reading
the FP8 result and reading and writing the BF16 residual would take
44.7 us from HBM alone (0.96×, consistent with some L2 reuse).
Launch floor 2.07 us.

5CAJ with ATP and MSA, 292 tokens, seeds 0–7, 33 bonds per selected
structure. Same protocol as above. The worst seed for IntelliFold-2
rose by 0.009 Å while its median fell from 0.05001 to 0.04942 Å.

| Model | Mean bond RMS Å | Max bond RMS Å | Mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.05028 → 0.05022 | 0.05944 → 0.05631 | 93.66 → 93.72 |
| OpenDDE | 0.04942 → 0.05056 | 0.05463 → 0.05990 | 94.25 → 94.23 |
| Protenix-2 | 0.04979 → 0.04879 | 0.05626 → 0.05573 | 94.80 → 94.82 |
| IntelliFold-2 | 0.05032 → 0.05116 | 0.05536 → 0.06425 | 93.54 → 93.56 |
| OpenDDE-v2 | 0.05335 → 0.05240 | 0.05883 → 0.06019 | 92.11 → 92.13 |

### H100A, 2026-12-12, narrowing the FP8 contraction output

With 261 tokens, keep a stride and K of 288 but ask cuBLASLt for a
272 × 272 output. Against 21608551, six warm folds each, aligned 5CAJ
at 11 passes and five samples. Chai-1 second order, ESM-2 excluded.
Boltz-2 took 1450.0 → 1453.9 ms and Chai-1 1847.65 → 1847.75 ms.
Five samples matched per model, as did eight GOL seeds per model.
No change retained for either model.

CUPTI, Boltz-2 1576 contractions, 43.38 → 44.66 ms, 28.34 us each
(1.42× the 20.0 us HBM estimate for 128 channels). Chai-1 1184
contractions, 62.52 → 59.20 ms, 50.0 us each (1.25× the 40.0 us
estimate for 256 channels). Count two FP8 inputs and a BF16 result.

OpenBind-0 took 1011.4 → 1013.7 ms, AF3 1010.35 → 1012.25 ms,
Protenix-2 1681.35 → 1679.85 ms and RoseTTAFold3 (50 steps)
664.1 → 664.15 ms. No consistent gain.

### H100A, 2026-12-12, a 4 × 16 edge in the fused grid output and transition

At 261, replace the last 64-token tile of each row by a warpgroup
handling four rows of 16. The number of two-warpgroup work items falls
from 653 to 555, enough for five waves on 114 SMs. The existing dispatch
uses a standalone output and transition at this length. Using the fused
kernel's quad-lane second LayerNorm instead changed a few BF16 values.
Across eight GOL seeds the mean bond error rose 0.02355 → 0.02951 Å
on AF3 and 0.02180 → 0.02348 Å on Boltz-2. Discarded that version.

Matching the standalone transition's half-warp LayerNorm gave zero
differences in 36 isolated tests at 18 lengths in 193–208 and 257–268
with both activations. At 261, 112.29 → 106.85 us for SwiGLU (2.54×
the 42.05 us tensor bound) and 106.14 → 84.06 us for ReLU (2.80×
30.0 us). The HBM floor is 26.85 us, about 25.5 us for the weights
from L2 on the SwiGLU path, and the launch floor is 2.07 us.

In aligned 5CAJ folds, 11 passes and five samples, six warm measurements
per binary, AF3 1012.3 → 1011.0 ms and Boltz-2 1447.55 → 1446.45 ms.
All five samples in the comparison and eight GOL seeds per model matched
byte for byte. CUPTI for the output and transition together including
the other orientation gave 90.08 → 89.13 ms and 125.35 → 124.65 ms
respectively. The fused call itself took 117.0 and 123.3 us in context,
2.78× and 2.93× the tensor bound.

RoseTTAFold3 with 50 steps measured 663.4 → 664.9 ms. These small,
inconsistent differences do not justify adding a second reduction
path. Left the existing dispatch unchanged.

### H100A, 2026-12-13, SwiGLU register transpose

Tried exchanging two 16-bit values in one shuffle and unrolling the
six K stages at K=768. At 1,305 rows × 768 × 3,072, isolated SwiGLU
13.50 → 13.04 us. Tensor floor 4.38 us, cold HBM 2.75 us and L2
5.87 us for 264 blocks reading 128 rows of both operands. That is
2.22× the largest bound (launch 2.07 us). Chai-1 runs the product
concurrently with attention. In context the 6,368 calls took 237.06
→ 234.40 ms, 36.81 us each, 6.27× the unshared floor.

Aligned 5CAJ at 261 tokens, 11 passes and five samples, ten warm folds
per binary, identical five samples checked. Chai-1 second order excluding
ESM-2 took 1864.1 → 1865.7 ms and RoseTTAFold3 with 50 steps took
665.75 → 665.55 ms. No consistent whole-fold gain. Discarded.

### H100A, 2026-12-13, shared Hopper diffusion and Chai-1 transition

Measured H100 062a27ee against 3a0dd81e. The wide-GLU tail and long
BF16 plane changes were already here. GH200's longer bias path was
also compiled in the new binary and is inactive at 261. Aligned 5CAJ
at 261, 11 passes, five samples, six warm folds each in ABBA order.
Chai-1 uses second order and excludes ESM-2. RoseTTAFold3 uses 50 steps.

The persistent SwiGLU uses a producer warpgroup and a consumer warpgroup
with two blocks per SM. A separate destination for the 256-channel pair
transition lets Chai-1 use the shared residual path. Chai-1's parallel
diffusion still uses the original kernel in 6352 of 6368 calls.

CUPTI times and lower bounds in us per call, launch floor 2.07 us.

| Kernel | Before | After | Tensor | HBM | L2 | After / bound |
|---|---:|---:|---:|---:|---:|---:|
| AF3 upSwigluPers1K 128 | 15.54 | 12.39 | 4.38 | 2.75 | 8.36 | 1.48× |
| Boltz-2 upSwigluPers1K 192 | 19.21 | 16.47 | 6.57 | 3.36 | 11.14 | 1.48× |
| Chai-1 transIn90SRK 512 | 144.1 | 130.1 | 49.4 | 53.7 | 31.4 | 2.42× |

SwiGLU counts 21 × 24 tiles, each loading 64 input and 128 or 192
weight rows of 768 bytes through L2. The transition reads two pairs
and writes one, with 533 tiles loading 512 KiB of weights apiece.

| Model | Before ms | After ms |
|---|---:|---:|
| Chai-1 | 1825.55 | 1820.30 |
| AlphaFold 3 | 997.85 | 988.35 |
| Boltz-2 | 1451.45 | 1439.30 |
| OpenDDE | 2665.05 | 2653.60 |
| OpenBind-0 | 1015.40 | 1005.15 |
| RoseTTAFold3 | 664.85 | 664.30 |

All five samples from each first timed fold matched across builds.

### H100A, 2026-12-13, resident attention bias beyond 512

GH200 a46c2253 measured on 114 SMs. Keep 13 key tiles of bias resident
for four rows sharing a query tile. Compare AF3_FL_RBL=0 and 1 within
the same binary, with the persistent diffusion change on both sides.
Repeated 5CAJ with an alignment per chain, 11 passes, five samples,
two timed folds after warmup. All five first timed samples matched
byte for byte at each setting.

| Model | Tokens | Streamed ms | Resident ms |
|---|---:|---:|---:|
| Boltz-2 | 522 | 4392.0 | 4285.1 |
| Boltz-2 | 783 | 9604.75 | 9466.9 |
| AlphaFold 3 | 522 | 3129.8 | 3048.3 |
| OpenDDE | 522 | 9639.5 | 9539.85 |

Boltz-2 at 522, CUPTI 1576 flash90K calls, 1004.75 → 936.28 ms,
637.5 → 594.1 us each. At 108 active SMs (9 query tiles × 12 groups),
resident K/V tile delivery and bias alone need 124.8 us at 78 GB/s
per SM. Useful tensor operations including row sums need 87.1 us,
one HBM pass for Q/K/V and output needs 107.4 us and a launch 2.07 us.
That puts the call at up to 4.76× the largest of these lower bounds.
The L2 estimate assumes reuse across query tiles. Any HBM rereads
raise the floor. At 783 the grid uses 104 SMs (13 × 8).

### H100A, 2026-12-13, alternate the Chai-1 trunk pair buffers

Chai-1's five pair updates and single track all read the same block
input. The previous loop copied that input to par.base each block.
For the unsharded Hopper BF16 path with room for a whole triangle,
alternate the roles of the two existing buffers. The first triangle
reads its residual from the input and writes its result into the other
buffer. Each remaining update reads the input and adds into the result
in the original order. An even number of blocks returns the result to
the original allocation. A final odd block uses the existing path.

Schedule the single track's pair logits before the updates. Its remaining
work can then run alongside the current block in captured passes. Reuse
the existing stream, scratch limits and events. Join before overwriting
the logits or leaving the loop. Eager passes keep the work on one stream.

No new device kernel. The removed copy moved 2 × n² × 256 BF16 elements
per block. At 48 blocks × 11 passes, estimates at 1.949 TB/s follow.
The 2.07 us launch floor is below the transfer time at each length.
Cache hits and concurrent work can reduce observed time on the fold.

| Tokens | Read + write GB | HBM ms | Fold ms saved by buffers alone | Fold ms saved with scheduling |
|---|---:|---:|---:|---:|
| 261 | 36.83 | 18.90 | 14.15 | 29.25 |
| 522 | 147.32 | 75.59 | 75.95 | 75.90 |
| 783 | 331.48 | 170.08 | 162.70 | 162.50 |

See dev/goals/h100a.md for the aligned 5CAJ timings against 72d8ae5e
and main. The single track overlaps profitably at 261 and is level
at 522 and 783. Chai-1 second order, 11 passes, 200 steps, five
samples, excluding ESM-2 throughout. With GOL on 5CAJ, 1888.9 →
1867.0 → 1861.7 ms, all five samples for each of eight seeds matched
byte for byte. Mean bond error 0.03195 Å, mean pLDDT 94.46 in both
the baseline and combined runs. On 1BRS A:D without an alignment,
three timed folds after warmup, 195 tokens 987.5 → 968.4 ms, two
copies at 390 tokens 2919.1 → 2866.5 ms. All five first timed samples
matched on both inputs.

At 1044 and 1305 the combined change saved 277.9 and 403.4 ms
respectively on a single warm fold per binary. Across all five aligned
lengths the first timed fold's five sample PDBs matched byte for byte.
AF3, EF2 and AF2 gates passed without changing baselines.

### H100A, 2026-12-13 — paired BF16 stores for the 512-channel triangle input

`tinw90RK<512,false>` keeps the A and B halves of each conversion together
in shared memory. The four lanes of a quad write four different eight-row
strips via XOR. Each thread then loads two vectors and selects the low or
high halves with PRMT for the existing channel-major stores. The TMA input,
products, rounding and global layout stay the same. A standalone comparison
of all three tensors matched bitwise on both widths over 12 padded cases
(195, 261 with three paddings, 522 and 783). No register spills.

At 261, np=264, C=512 each call does 91.35 G MAC. The measured 703.3 T
MAC/s FP8 rate gives 129.9 us. One byte in and six out per element take
126.1 us at 1.949/1.986 TB/s. The 1.31 MB weights stay in L2, shared
by two 64-row consumers. With five iterations on 114 SMs, weight and
plane TMA reads take at least 88.0 us at 78 GB/s per SM. A launch is
2.07 us. The 129.9 us tensor floor dominates.

Trials on the 384-channel path at 261 (264 padded) had a streaming
floor of 94.6 us, tensor 73.1 us and L2 50.3 us. Isolated, two consumers
took 197 us (2.08×). Sharing weights across three or four consumers with
a separate loader took 215 and 221 us. Moving LayerNorm into one producer
warpgroup with a four-tile ring took 309 us against 245 us separate.
Two producers with less unrolling reached 243 us, still behind the packed
variant plus separate LayerNorm. Packing alone took 190 us in isolation,
but OpenDDE whole folds at 261/522 went 2633 → 2628 and 9521.6 → 9523.8 ms.
At 261 plus ATP, 3077.7 → 3096.6 ms, all 40 samples identical. Left the
384-channel stores alone.

Aligned 5CAJ, 11 passes and five samples. At 261, six warm folds per
arm with the final binary, candidate first and last. IntelliFold-2 went
3058.35 → 3047.80 ms. Its 1184 tinw90RK calls went from 434.14 to
420.97 ms, or 366.7 → 355.5 us (2.82 → 2.74× SOL). A previous run
in the opposite order with packing enabled on both widths had been
3080.9 → 3074.9 ms. With two copies at 522 (three warm folds per arm)
11239.7 → 11209.9 ms in the initial comparison and 11232.2 ms in the
final build. The long-input effect is small relative to run variation.
All five sample PDBs matched at both lengths. With GOL all 40 sample
PDBs across eight seeds matched, mean ligand bond RMS 0.03228 Å,
mean pLDDT 94.099, warm median 3153.0 → 3147.5 ms.

OpenDDE-v2 at 261 in the same comparison went 3411.85 → 3405.00 ms
(initial opposite order 3404.25 → 3397.70 ms). All five samples matched.
Its 1192 calls went 447.15 → 431.24 ms, 375.1 → 361.8 us (2.89 → 2.79× SOL).
AF3, EF2 and AF2 gates passed unchanged.

### H100A, 2026-12-13 — pack the MSA projections in lane order

A lane t in a four-lane group gets output pairs starting at 2t + 8j
for j = 0..3. When caching Wv and Wg, put the pair for 8t + 2j
there instead. That lets each lane write eight consecutive gate bytes,
read those bytes back for the weighted sum and write eight consecutive
result bytes. The weighted sum acts independently on each channel.
The output projection still sees the original order, including scales.
This removes three 4 × 4 transposes per eight bytes across two kernels,
nine shuffle instructions per lane. Both resident and streaming paths
use the same packing. No change to precision, reductions or settings.

Standalone tests compared every input byte to the final projection
with 9c9ac0cf. All eight matched. At 261 × 7841 with supplied LayerNorm
and mask, value/gate went 1141 → 1046 us and weighted averaging went
1397 → 1156 us. At 1044 × 1023, streaming averaging went 1243 → 1134 us
(2.01× the 565 us estimated L2 floor counting nine reads of V, 420 us
one-pass HBM and 406 us tensor). Packing the shared V stores with
stmatrix.trans as well cost 10–15 us at 261 × 7841. Dropped that trial.

H100 PCIe, useful work in us per call. Tensor rates 371.6 T FP16 and
703.3 T E4M3 MAC/s. HBM at 1.949 TB/s read and 1.986 TB/s write counts
the alignment or normalized input plus mask, V padded to 288, gate and
result. L2 reads at 114 × 78 GB/s include persistent weights once per
CTA and one attention matrix per four alignment rows. Launch 2.07 us.
CUPTI measured 44 calls each at 261.

| Model | Kernel | Tensor | HBM | L2 | Before → after us | After / floor |
|---|---|---:|---:|---:|---:|---:|
| Boltz-2, 7721 rows | msaVg8K | 177.7 | 811.1 | 59.7 | 1271 → 1174 | 1.45× |
| Boltz-2 | pwa90ResV_K | 191.4 | 816.5 | 252.6 | 1387 → 1152 | 1.41× |
| Chai-1, 7841 rows | msaVg8K | 180.5 | 693.5 | 32.1 | 1182 → 1065 | 1.54× |
| Chai-1 | pwa90ResV_K | 194.4 | 829.2 | 256.5 | 1452 → 1190 | 1.44× |
| RoseTTAFold3, 1024 rows | msaVg8K | 23.6 | 90.0 | 5.5 | 152 → 134 | 1.49× |
| RoseTTAFold3 | pwa90ResV_K | 25.4 | 108.3 | 33.5 | 203 → 171 | 1.58× |

Aligned 5CAJ, 11 passes, five samples, Chai-1 second order excluding
ESM-2, RoseTTAFold3 at 50 steps. Six timed warm folds per build at
261 in ABBA order. ATP used seeds 0–7 including the warmup. All five
samples matched byte for byte both without ligand and for each ATP seed.
Mean bond RMS and mean pLDDT are for the selected ATP predictions.

| Model | 9c9ac0cf ms | New ms | vs main c55cb2a7 | ATP bond RMS Å | ATP pLDDT |
|---|---:|---:|---:|---:|---:|
| Boltz-2 | 1400.85 | 1389.05 | 1.66× | 0.04511 | 95.165 |
| Chai-1 | 1814.20 | 1803.10 | 2.17× | 0.05022 | 93.723 |
| RoseTTAFold3 | 658.80 | 656.75 | 1.52× | 0.05378 | 86.478 |

Two copies of the chain and alignment, 522 tokens, three timed folds
per build. Whole folds were flat within 0.1%, Boltz-2 4285.8 → 4287.9 ms,
Chai-1 5554.1 → 5558.6 ms. Both trunks were slightly faster and all five
samples matched at each run. AF3, EF2 and AF2 gates passed unchanged.

### H100A, 2026-12-13 — grouped OPM, wider grid projection and staged Chai-1 residual

Cherry-picked the grouped outer product and 128-column grid projection
from H100 68124f55. The alternating pair buffers were already here.
The grouped input writes the masked left and right projections directly
as E4M3 in the grouped GEMM layout. The depth is padded to 7872 from
7841 at 261. This branch's fp8GemmTN already accumulates in full
precision. The permute and normalization kernel stores FP16 for the
output projection. The grid projection uses 128-column WGMMA chains
with an output-only first accumulator. No protocol changes.

Chai-1's parallel triangles start with a shared input. The second
triangle adds its update to the first result in a separate buffer.
Previously each lane fetched four-byte residuals from that buffer
inside the projection loop. Now the consumer warps release the raw
pair tile as soon as it reaches registers, before LayerNorm. The TMA
producer refills the same four chunks with the residual. Each chunk
cycles twice per tile, first the pair and then the residual. The
consumer waits for each residual chunk before reading the first of
its two 32-channel blocks. This reuses the three weight slots and
the matrix loads of the in-place kernel. The 193–207 edge specialization
still takes priority.

Isolated separate-residual tests, 48 updates, identical BF16 results.
At 261, 522 and 783 tokens the third weight slot alone went
116.72 → 115.99, 419.96 → 419.06 and 948.72 → 937.17 us. Adding the
TMA residual gave 117.53 → 99.46, 422.57 → 358.08 and 936.76 → 798.72 us.
For these tests the product widths were 272, 544 and 800. Counting
one additional 512-byte residual read per pair above the in-place
estimates in dev/ef2.md gives 72.0, 288.0 and 644.7 us streaming floors
(1.38×, 1.24× and 1.24×). Tensor floors 18.4/73.5/165.3 us, L2 weights
14.5/51.9/112.7 us, launch 2.07 us.

CUPTI on aligned Chai-1 at 261. Times in us per grid projection or
per complete MSA block, including both chunks in each grouped product
and normalization. Bounds use 371.6/703.3 T MAC/s, 1.949/1.986 TB/s
HBM read/write, and 78 GB/s per SM. Grid L2 weight floor 17.7 us.
HBM counts one pass over the arrays, so misses on reused inputs and
partial tiles can cost more. The grouped weight and scale arrays fit
in cache. The contraction keeps FP32 outputs.

| Kernel | Old | New | Tensor | HBM | New / floor |
|---|---:|---:|---:|---:|---:|
| gin256K, 1184 calls | 120.4 | 98.8 | 25.8 | 62.9 | 1.57× |
| Grouped input, 44 blocks | 819.3 | 813.0 | 45.1 | 405.4 | 2.01× |
| Grouped product | 1487.7 | 771.8 | 390.4 | 205.2 | 1.98× |
| Permute and normalize | 152.7 | 116.1 | — | 106.7 | 1.09× |

5CAJ, 11 passes, five samples, second order, built-in fold timer
excluding ESM-2. At 261, six timed folds per build in each ABBA.
The first comparison starts at 3df31fde. The second repeats the
middle build as its control. Use differences within a comparison.

| Change | Before ms | After ms |
|---|---:|---:|
| H100 grouped OPM and grid projection | 1804.10 | 1739.10 |
| Staged residual on top | 1742.00 | 1731.25 |

For the first comparison, eight seeds without ligand gave mean CA
RMSD to crystal 1.914 → 1.932 Å on 255 residues, mean pLDDT 93.903 →
93.913. Seed 0 alone went 1.779 → 1.863 Å. Adding ATP over eight
seeds gave mean ligand bond RMS 0.05022 → 0.04835 Å, maximum 0.05631 →
0.05826 Å and mean pLDDT 93.723 → 93.568. These are selected predictions.

For the second comparison, all five samples matched byte for byte,
including all 40 ATP samples. With the actual 288-column product at
261, the 592 separate-residual calls went from 79.51 to 68.72 ms,
134.3 → 116.1 us per call, 1.59× the 73.1 us streaming estimate.
The other 592 calls took 57.30 → 57.21 ms.

Protenix-2 on the same aligned 261-token input, three warm folds
per build, 1646.3 → 1636.5 ms from 3df31fde to both changes. All
samples matched in each run. Its 1184 grid projections went 133.03 →
110.83 ms, 112.4 → 93.6 us per call, 1.49× the streaming estimate.

Two timed warm folds per build at each longer length, repeated chains
and alignments. Again the control was rerun for the second comparison.
The separate residual produced identical PDBs for all samples.

| Tokens | H100 changes, ms | Staged residual on top, ms |
|---|---:|---:|
| 522 | 5558.95 → 5335.60 | 5343.25 → 5298.85 |
| 783 | 12288.95 → 11586.20 | 11590.75 → 11531.55 |

At 1044 and 1305 the combined build took 21491.1 and 34579.5 ms
(one timed fold after warmup). Geometric mean 2.38× main c55cb2a7
across the five lengths. Final rebuild after correcting comments
passed the AF3, EF2 and AF2 gates unchanged and reproduced all five
261-token samples and all 40 ATP samples. Its unpaired four-fold
median at 261 was 1707.8 ms.

### H100 PCIe, four short rows per triangle input tile, 2026-12-13

In the 128-channel path without a separate gate buffer, one warpgroup
handles the final 16 positions of four rows. The input TMA map swaps
the row strides for incoming triangles. The within-16 permutation of
the planes stays the same. A separate final iteration keeps edge
indexing out of the full-tile loop. At 261, 1305 tiles become 1110,
five waves of 228 workers instead of six. At 195, 780 become 634.
Limited to 193–207 and 257–268. Testing at 522 and 783 showed no gain.

The first version passed the model gates but failed the second served
Boltz-2 and RoseTTAFold3 folds at 261. At plane width 288 it left
columns 272–287 unwritten. The 272-wide diagnostic passed. Explicitly
zeroing those columns on every call covers every live row. In isolation
we filled them with 0xff before repeated trials. Across 193/195/207
and 257/261/267/268 both directions matched on live rows, allowing
signs of zero in padding. Values in unused rows past L are ignored.

Times in us, masked synthetic inputs. Tensor floor uses 128 × 512
FP16 MACs per pair. HBM counts 260 bytes of input and mask per pair
and 256 bytes per padded column per live row. L2 reads the inputs
and 128 KiB of weights per SM. Launch floor 2.07 us.

| Tokens | Old out / in | New out / in | Tensor | HBM | L2 | New / bound |
|---|---:|---:|---:|---:|---:|---:|
| 195 | 30.52 / 30.45 | 25.75 / 25.81 | 6.7 | 10.3 | 2.8 | 2.50 / 2.51× |
| 261 | 43.67 / 43.17 | 41.26 / 40.83 | 12.0 | 18.8 | 3.7 | 2.19 / 2.17× |
| 267 | 43.46 / 43.74 | 41.16 / 41.45 | 12.6 | 19.4 | 3.8 | 2.12 / 2.14× |

Full folds vs 8d1d7215. Six warm timings per build in ABBA order,
11 passes, five samples, 200 steps (50 on RoseTTAFold3), 5CAJ with
7907 aligned rows at 261 and 1BRS A:D at 195. CUPTI columns cover
1576 calls for Boltz-2 and 1184 for the others. All times in ms.

| Model | Tokens | Old fold | New fold | Old kernel | New kernel |
|---|---:|---:|---:|---:|---:|
| Boltz-2 | 195 | 778.15 | 771.00 | 53.58 | 47.09 |
| Boltz-2 | 261 | 1422.55 | 1420.10 | 85.77 | 82.99 |
| RoseTTAFold3 | 261 | 653.70 | 653.50 | 60.28 | 58.97 |
| OpenBind-0 | 261 | 995.10 | 991.80 | 60.67 | 59.57 |

RoseTTAFold3 is flat within variation. All five samples from each
warmup and timed fold matched byte for byte. AF3, EF2 and AF2 gates
passed against the unchanged baselines.

Also tried changing the diffusion schedule. Serializing the two
branches increased Chai-1 from 1715.55 to 1760.00 ms excluding ESM-2
and RoseTTAFold3 from 660.45 to 668.65. With both branches running,
switching Chai-1 to a persistent SwiGLU with 84, 114, 126, 168 or 228
blocks gave 1739.9, 1735.7, 1733.5, 1724.6 or 1727.4 ms vs 1727.85
for the original. No consistent gain. Kept the existing schedule.

ATP, eight seeds, five samples each. All 120 individual sample PDBs
matched the previous build. Mean bond RMS on the selected structures
was unchanged at 0.04511 Å for Boltz-2, 0.05378 Å for RoseTTAFold3 and
0.05174 Å for OpenBind-0.

### H100 PCIe, direct wide triangle plane stores and vector gate, 2026-12-13

The 384/512-channel resident path now uses stmatrix.trans to separate
alternating A and B columns into two swizzled 32 × 64 BF16 planes.
One thread per warpgroup launches both TMA stores. Alternating two
8 KiB buffers lets the next tile proceed while the stores read the
last one. The output gate has a different layout. At weight packing
time transpose each 4 × 4 group of half2 columns so each lane writes
eight consecutive half values per store. Same precision, scale, mask,
reduction order and global layout. Limited to 114 SMs with BF16
planes and complete 64-position tiles.

At 261, plane stores alone gave 203.78 → 188.44 us for 384, but
299.34 → 300.30 us for 512. Gate alone gave 202.37 → 179.70 us
and 298.61 → 274.13 us. Together, 202.29 → 160.83 us and
297.96 → 270.35 us. All three outputs matched byte for byte.

Transposed input with a nonuniform mask, median of five groups of
20 launches. All three tensors matched byte for byte at each size.
Per call in us, using 5 × C² FP8 MACs per padded row at 703.3 T MAC/s,
one byte read and six written per channel at 1.949 and 1.986 TB/s.
L2 counts repeated weights plus input per resident SM at 78 GB/s.
Launch floor 2.07 us.

| Tokens | Width | Before | After | Tensor | HBM | L2 | After / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| 195 | 384 | 127.29 | 96.88 | 41.9 | 54.3 | 30.2 | 1.78× |
| 195 | 512 | 179.29 | 151.09 | 74.5 | 72.4 | 52.9 | 2.03× |
| 261 | 384 | 207.02 | 162.84 | 73.1 | 94.6 | 50.4 | 1.72× |
| 261 | 512 | 299.72 | 280.42 | 129.9 | 126.1 | 88.2 | 2.16× |
| 267 | 384 | 233.42 | 189.81 | 77.6 | 100.4 | 60.2 | 1.89× |
| 267 | 512 | 343.08 | 322.69 | 137.9 | 133.9 | 105.4 | 2.34× |
| 390 | 384 | 431.55 | 371.50 | 161.1 | 208.5 | 110.9 | 1.78× |
| 390 | 512 | 672.23 | 638.64 | 286.4 | 278.1 | 194.1 | 2.23× |
| 522 | 384 | 823.12 | 710.45 | 292.3 | 378.4 | 201.3 | 1.88× |
| 522 | 512 | 1314.37 | 1129.67 | 519.6 | 504.5 | 352.5 | 2.17× |
| 783 | 384 | 1919.27 | 1582.16 | 644.4 | 834.2 | 433.2 | 1.90× |
| 783 | 512 | 2661.99 | 2491.93 | 1145.5 | 1112.2 | 758.3 | 2.18× |

Warm full-fold medians against d39ef089 using 5CAJ with 7907 alignment
rows, 11 passes and five samples. Six timings per build in ABBA order.
The kernel columns are the sum of CUPTI times for 1192 calls on OpenDDE
and OpenDDE-v2, 1184 on IntelliFold-2. Times in ms.

| Model | Before | After | Saved | Kernel before | Kernel after |
|---|---:|---:|---:|---:|---:|
| OpenDDE | 2628.35 | 2577.15 | 51.20 | 291.19 | 221.92 |
| IntelliFold-2 | 3071.60 | 3004.90 | 66.70 | 420.98 | 345.54 |
| OpenDDE-v2 | 3395.60 | 3329.15 | 66.45 | 432.31 | 352.36 |

All five samples from each warmup and timed fold matched byte for
byte. AF3, EF2 and AF2 gates passed against unchanged baselines.

One-time packK cost for the original and new column orders, warmed
median of 11 groups of 100 calls. At widths 384/512, 9.048 → 9.042
and 13.538 → 13.549 us. HBM floors 1.13/2.00 us for 5 × C² weights
read as FP16 and written as FP8. L2 read floors 0.17/0.29 us. No
tensor products. The new times are 4.37/6.55× the 2.07 us launch
floor. Each packed weight is reused across passes.

At 522 tokens, two warm folds per build gave 9534.85 → 9345.90 ms
on OpenDDE and 11227.30 → 10997.45 ms on IntelliFold-2. All five
samples matched across both builds, including warmup. With ATP at
eight seeds, all 120 sample files matched across the three models.
Mean selected ATP bond RMS remained 0.05056, 0.05116 and 0.05240 Å
in table order.

### H100 PCIe, declined the goutTrans90K edge path, 2026-12-13

Tested the 4 × 16 partial tiles from a02e6add against 3b9c3bfa.
At 261, five waves instead of six allow fusion of column attention
output and transition. Warm full-fold medians on aligned 5CAJ, six
timings per arm, 11 passes and five samples. Cα RMSD against crystal
and pLDDT averaged over all 40 samples from eight seeds without ligand.

| Model | Fold ms | Cα RMSD Å | pLDDT |
|---|---:|---:|---:|
| Boltz-2 | 1423.50 → 1418.70 | 1.8336 → 1.7914 | 95.231 → 95.200 |
| RoseTTAFold3 | 662.65 → 660.80 | 1.8472 → 1.8461 | 87.911 → 87.917 |
| OpenBind-0 | 1001.75 → 999.40 | 1.9403 → 1.9395 | 91.895 → 91.897 |
| AlphaFold 3 | 1003.80 → 1000.45 | 1.9594 → 1.9598 | 95.241 → 95.249 |

Boltz-2 also gave 781.25 → 775.00 ms at 195 and 4286.90 → 4278.80
at 522. At 261, 229376 FP16 MACs per pair give a 42.05 us floor.
512 bytes read and 256 written per pair give 26.7 us for HBM.
L2 input and weights (64 KiB × 114 and 384 KiB × 555) give 29.3 us,
launch 2.07 us. CUPTI measured 113.9–120.4 us, 2.71–2.86× bound.

Fusion changes the LayerNorm reduction order. Boltz-2 switched its
top sample at seed zero. All 160 ATP sample files matched at 292
tokens where the new path stays off. At 267 with GOL the path runs.
On RoseTTAFold3 the eight selected structures gave mean bond RMS
0.09887 → 0.11303 Å and worst 0.11506 → 0.19413 Å. The mean over
all 40 samples moved less, 0.10181 → 0.10471 Å. Boltz-2 selected
mean rose 0.02180 → 0.02348 Å, all-sample mean 0.02431 → 0.02432 Å.
The small timing gain did not justify the outlier risk. Kept the
original dispatch.

### H100 PCIe, Chai-1 diffusion without the synthetic gate matrix, 2026-12-13

The Chai-1 loader in cpp/featurise/af3_weights.h supplies zeros for
the token gatingQuery. The existing path projects all four matrices
and cancels sigmoid(0) = 0.5 with a factor of two in the output
projection. Keep both factors in their original positions and remove
the fourth matrix. This saves one quarter of the projection MACs,
one quarter of its output writes, the gate's TMA loads and its
sigmoid instructions. At 261, each of 6368 blocks avoids writing
1312 × 768 × 2 bytes, 12.83 GB per fold. Buffer capacity unchanged.
Only on 114 SMs for Chai-1's unsharded, unmasked tok90 FP8 output
path with no QK norm and more than 1024 padded projection rows.

Standalone test, five samples, median of 11 groups of 20 calls,
times in us. Compared full QKVG with zero G to compact QKV with
the same random QKV weights, inputs and bias. Attention output
matched byte for byte at each length. Last column times both calls
back to back. Standalone timings do not include stream contention.

For M = roundUp(5n,16) and W = 768, QKV uses 3MW² FP16 MACs,
reads 2MW + 6W² bytes and writes 6MW. Attention uses 10n²W MACs,
reads 30nW + 32n² bytes and writes 5nW. HBM floors are cold reads
at 1.949 TB/s plus writes at 1.986 TB/s. L2 for attention includes
repeated K/V once per group of queries and bias once per sample.
Measured 371.6 T FP16 MAC/s, 78 GB/s L2 to each of 114 SMs and
2.07 us launch.
For projection L2 traffic use 128 × 224 output tiles, the cuBLAS
kernel seen at 261. This is an estimate at other lengths, where
cuBLAS may pick a different tile. Count the input 18 times and
the weights ceil(M/224) times. Times are divided by the largest
bound for each new kernel.

| n | Projection | Tensor | HBM | L2 | Ratio | Attention | Tensor | HBM | L2 | Ratio | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 14.58 → 11.20 | 4.95 | 5.05 | 5.22 | 2.14× | 13.79 → 12.67 | 0.87 | 3.51 | 2.35 | 3.61× | 28.75 → 24.28 |
| 261 | 15.50 → 12.79 | 6.25 | 5.89 | 6.47 | 1.98× | 18.77 → 17.95 | 1.41 | 4.71 | 3.71 | 3.81× | 34.86 → 31.16 |
| 292 | 19.03 → 13.99 | 7.01 | 6.39 | 7.36 | 1.90× | 17.71 → 16.66 | 1.76 | 5.42 | 4.31 | 3.08× | 37.20 → 31.15 |
| 390 | 21.14 → 17.53 | 9.29 | 7.88 | 9.65 | 1.82× | 28.71 → 24.04 | 3.14 | 7.86 | 5.77 | 3.06× | 51.00 → 41.52 |
| 522 | 26.94 → 23.81 | 12.49 | 9.97 | 12.93 | 1.84× | 41.71 → 35.03 | 5.63 | 11.65 | 9.86 | 3.01× | 70.48 → 61.61 |
| 783 | 41.76 → 31.34 | 18.67 | 14.00 | 19.35 | 1.62× | 70.22 → 64.32 | 12.67 | 20.84 | 21.18 | 3.04× | 125.05 → 108.15 |
| 1044 | 55.65 → 44.82 | 24.91 | 18.08 | 25.82 | 1.74× | 135.91 → 125.22 | 22.53 | 32.26 | 36.74 | 3.41× | 214.94 → 184.28 |
| 1305 | 67.72 → 57.48 | 31.08 | 22.11 | 32.24 | 1.78× | 209.53 → 188.67 | 35.20 | 45.91 | 56.57 | 3.34× | 300.25 → 264.44 |

The two-query-tile path also overlaps QK for the next tile with PV
for the current tile. Compared with compact QKV without this overlap,
attention alone at 522/783 fell from 41.55/72.82 to 35.03/64.32 us
in separate trials. The one-query-tile path already overlaps them.

First trial without the additional overlap, Chai-1 5CAJ with deep MSA,
11 passes and second-order diffusion with five samples, excluding ESM2.
At 261, eight warm folds per arm in ABBA order gave 1701.40 → 1662.90
ms including 640.00 → 607.15 ms diffusion. At 522, four per arm gave
5282.90 → 5231.85 ms including 1333.95 → 1281.05 ms diffusion.
CUPTI at 261 measured 116.02 → 99.33 ms projection and 141.47 → 132.64
ms attention across 6368 calls each. These kernel times can overlap
with the transition on another stream.
At 783 the same trial gave 11471.25 → 11332.50 ms including
2161.35 → 2022.10 ms diffusion. All individual sample files matched.

The final build with the overlap, warm fold medians against bfdf0392.
Each input repeats the chain and the alignment to length. The
261-token case has six timed folds per arm, the others four, in
ABBA order. These are the internal fold times excluding ESM2.

| Tokens | Fold ms | Diffusion ms | Saved ms | vs main c55cb2a7 |
|---|---:|---:|---:|---:|
| 261 | 1722.80 → 1688.00 | 648.85 → 617.05 | 34.80 | 2.32× |
| 522 | 5289.10 → 5215.35 | 1336.35 → 1261.30 | 73.75 | 2.44× |
| 783 | 11483.40 → 11319.05 | 2162.95 → 1994.95 | 164.35 | 2.51× |

All five samples from each warmup and timed fold matched byte for
byte at all three lengths. All 40 individual ATP predictions matched
over eight seeds. Mean selected ATP bond RMS 0.04835 Å, worst
0.05826 Å, mean pLDDT 93.57. AF3, EF2 and AF2 gates passed with
unchanged baselines.

Follow-up to the separate goutTrans90K trial at GH200's suggestion.
At 267 with GOL, RoseTTAFold3 seeds 8 through 19 gave mean selected
bond RMS 0.10200 → 0.10092 Å and worst 0.11397 → 0.11274 Å. Across
all 20 seeds, mean 0.10075 → 0.10576 Å. The earlier 0.19413 Å outlier
did not recur. Evidence for a systematic effect is weak. The tiny
whole-fold savings and changed outputs still favor leaving it off.

### H100 PCIe, overlap gated diffusion attention at intermediate lengths, 2026-12-13

Use tok90K's one-query-tile schedule with two query warpgroups,
issuing the next QK before waiting for PV. Unlike compact Chai-1,
these models load a learned gate. Restricted to FP8 output, five
samples, 321–800 tokens. At 320 and below the normal 16-head
five-sample dispatch already uses one query tile. Longer sequences
lost in the isolated comparison and stay on the original schedule.

Median us, 11 groups of 20 calls with nonzero gate weights. All
outputs identical. Same SOL model as the compact QKV trial plus
ten bytes per token per channel read for the five samples' gates.
Each group of 128 queries reuses K and V. Launch floor 2.07 us.

| Tokens | Before | Trial | Tensor | HBM | L2 | Trial / bound |
|---|---:|---:|---:|---:|---:|---:|
| 390 | 29.18 | 27.63 | 3.14 | 9.40 | 6.11 | 2.94× |
| 522 | 42.09 | 38.20 | 5.63 | 13.71 | 10.31 | 2.79× |
| 783 | 70.11 | 64.59 | 12.67 | 23.92 | 21.85 | 2.70× |
| 1044 | 124.62 | 128.45 | 22.53 | 36.37 | 37.65 | 3.41× |
| 1305 | 191.68 | 196.34 | 35.20 | 51.05 | 57.69 | 3.40× |

ABBA on 5CAJ with deep MSA repeated to length. Four warm times per
build. 11 passes, five samples, 200 steps (50 on RoseTTAFold3). The
first comparison uses 4baa20ac as the control, before splitting EF2's
input kernel. That split does not run in these 128-channel models.

| Model | Tokens | Whole fold ms | Diffusion ms |
|---|---:|---:|---:|
| AlphaFold 3 | 522 | 3022.05 → 3021.55 | 947.65 → 937.10 |
| Boltz-2 | 522 | 4306.05 → 4283.05 | 1030.80 → 1017.90 |
| OpenBind-0 | 522 | 3042.15 → 3034.35 | 953.40 → 940.40 |
| RoseTTAFold3 | 522 | 2451.00 → 2428.35 | 248.50 → 244.10 |
| AlphaFold 3 | 783 | 6640.80 → 6624.50 | 1489.15 → 1470.85 |
| Boltz-2 | 783 | 9434.60 → 9412.55 | 1607.40 → 1588.50 |
| OpenBind-0 | 783 | 6672.05 → 6653.00 | 1499.80 → 1481.05 |
| RoseTTAFold3 | 783 | 5828.95 → 5818.60 | 391.85 → 386.55 |

On top of 22c5c592, a separate 522 check gave AlphaFold 3 3044.80 →
3030.40 ms and Boltz-2 4260.00 → 4280.40 ms over three warm runs.
Boltz-2 diffusion fell by 8 ms while the trunk took 23 ms more. A
reverse-order BAAB repeat with six timings per build gave 4304.85 →
4286.50 ms total and 1030.50 → 1018.25 ms diffusion. Trunk variation
also explains most of the 522 RoseTTAFold3 improvement.

CUPTI measured 255.69 → 240.05 ms across 4800 calls on AlphaFold 3,
254.76 → 240.20 ms on Boltz-2, both now roughly 50 us per call or
3.65× the HBM floor. At 553 tokens with ATP, all 40 AlphaFold 3
sample files matched. Eight selected structures had mean ligand
bond RMS 0.04594 Å, worst 0.05084 Å and mean pLDDT 88.61.

All 480 sample PDBs from the ABBA runs matched their respective
controls byte for byte, including warmups. AF3, EF2 and AF2 gates
passed without baseline changes.

### H100 PCIe, eliminate unused MSA branches and a full alignment copy, 2026-12-13

The trunk carries the single and pair tracks forward. The next pass
re-embeds all its MSA rows. In Chai-1, the last grouped outer product
has already consumed the MSA before parallel attention and transition
update it. Skip both updates there, keeping all the pair operations.
Do the same for AF3-style blocks whose outer product comes first.
Keep the pre-existing dual normalization where used so the surviving
outer product receives exactly the same input. Models with an
update-first outer product, including Boltz-2, still need that update.
The dependency test applies on every card. Measurements here cover
one H100 PCIe.

For Chai-1's remaining blocks, read the MSA directly in the value
and gate kernel. Move the transition between that read and the
attention residual. Both branches read the original MSA and the
additions stay in order. This removes a 262 MB half buffer at 261
tokens with 7,841 rows, saving 17.3 GB of logical reads and writes
across the 33 surviving updates. Shared scratch can have other users
so this is not a measurement of peak memory. Use the reordered path
on 114 SMs only when all rows fit in one chunk.

The fused LayerNorm preserves the original 32-lane reduction tree.
Each of eight lanes holds eight elements per row. Combine channels
separated by 32, 16 and 8 locally before shuffling at 4, 2 and 1.
The second moment uses the same FP32 FMA order as layerNormK.
All packed values and gates matched in the isolated comparison with
masked rows. Times are medians of seven groups of ten launches on
1,024 sequences. Baseline includes the separate normalization.
Microseconds per call, 371.6 TMAC/s half, HBM read / write at
1.949 / 1.986 TB/s, L2 at 114 × 78 GB/s and a 2.07 µs launch
floor. Each row reads 64 floats and a mask and writes 256 bytes
each of values and gates, padding values to 32 tokens. L2 includes
228 copies of the resident weights and normalization parameters.

| Tokens | Baseline | 32 lanes | 16 lanes | 8 lanes | Tensor | HBM | L2 | 8 lanes / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 159.6 | 142.2 | 141.1 | 138.2 | 17.61 | 81.94 | 7.53 | 1.69× |
| 261 | 197.3 | 172.2 | 171.1 | 168.8 | 23.57 | 108.12 | 9.51 | 1.56× |
| 390 | 284.4 | 253.0 | 252.5 | 245.3 | 35.22 | 159.66 | 13.37 | 1.54× |
| 522 | 371.0 | 318.6 | 322.0 | 309.4 | 47.14 | 212.01 | 17.32 | 1.46× |
| 783 | 550.4 | 461.8 | 461.5 | 449.6 | 70.70 | 315.91 | 25.14 | 1.42× |
| 1044 | 737.6 | 613.4 | 611.9 | 588.5 | 94.27 | 419.81 | 32.95 | 1.40× |

On 5CAJ, the reordered path alone changed 44 normalization plus
projection calls from 20.65 + 46.02 to 58.02 ms in CUPTI. At
1,319 µs per call the kernel is 1.59× the 828 µs streaming floor
(tensor 180 µs, L2 62 µs). Warm ABBA whole folds excluding ESM-2,
11 passes and second-order diffusion, 200 steps and five samples.
Ten timings per build at 261, four at 522 and 783. Repeated the
chain and deep alignment to length.

| Tokens | Control ms | Reorder alone ms |
|---|---:|---:|
| 261 | 1677.80 | 1660.25 |
| 522 | 5200.30 | 5173.40 |
| 783 | 11290.85 | 11234.05 |

Removing the unused update alone cut 261-token Chai-1 from 1694.10
to 1650.30 ms (six warm folds per build). Each of the five kernels
below went from 44 calls to 33. Combined time fell from 196.63 to
147.46 ms. Times in µs for one call in the unmodified model at
7,841 rows. FP8 peak 703.3 TMAC/s. The averaging L2 estimate
includes repeated weight reads for groups of four sequences.

| Kernel | Before | Tensor | HBM | L2 | Before / bound |
|---|---:|---:|---:|---:|---:|
| layerNormK | 472.0 | 0.0 | 400.7 | 58.9 | 1.18× |
| msaVg8K | 1069.8 | 180.5 | 693.5 | 32.1 | 1.54× |
| pwa90ResV_K | 1196.1 | 194.4 | 829.5 | 319.1 | 1.44× |
| msaOut8K | 878.0 | 47.7 | 801.4 | 118.5 | 1.10× |
| trans64_90K | 853.0 | 270.7 | 532.6 | 60.2 | 1.60× |

For AF3, removing the last update alone was level at 261 tokens,
995.55 to 995.80 ms (trunk 462.75 to 460.70). With both changes
in the binary, CUPTI recorded 33 Chai-1 value and gate launches in
43.77 ms at 261 tokens, or 1,326 µs each, 1.60× the streaming bound.
The separate normalization disappeared.

Warm ABBA comparison against a6e85c32 on the same fixtures, ms.
Chai-1 excludes ESM-2. Eight timings per arm for Chai-1 at 261,
four each at the longer lengths, six for each other model.

| Model | Tokens | Control | Both changes |
|---|---:|---:|---:|
| Chai-1 | 261 | 1695.55 | 1646.00 |
| Chai-1 | 522 | 5199.55 | 5089.20 |
| Chai-1 | 783 | 11289.20 | 11091.25 |
| AF3 | 261 | 999.55 | 996.55 |
| Boltz-2 | 261 | 1419.40 | 1423.00 |

The gain is clear on Chai-1. Treat AF3 and the unaffected Boltz-2
path as level within run variation. Eight ATP seeds × five samples
also gave identical PDBs for both Chai-1 and AF3. Mean and worst
bond RMS in Å and mean pLDDT were 0.04835 / 0.05826 / 93.57
for Chai-1 and 0.04905 / 0.05285 / 93.94 for AF3. The AF3, EF2
and AF2 gates passed without changing references.
The paired coordinates, confidence files and rankings also matched byte for byte at all timed lengths.

### H100A, query-order coordinates in diffusion, 2026-12-13

Test scaling positions on the encoder gather and gathering decoder
outputs directly in the denoiser's final combination. This removes
two dense XYZ intermediates from the common path. Keep dense scaling
for chirality and dense updates for split tokens and oracle checks.
Chai-1's exponential Heun predictor can also write directly into the
next denoiser input. It never needs the intermediate copy in x.

Isolated CUDA events in µs over 11 groups of 100 calls. Chai-1 5CAJ
query indices and masks, synthetic activations, five samples,
6,264 dense slots and 2,112 queries per sample. No tensor operations.
The small kernels have a 2.07 µs launch bound. The encoder reads
seven FP32 vectors per query and writes the FP32 activation and
three half results. For hot buffers count 37.85 MB of logical reads
at 8.892 TB/s from L2 and 13.52 MB of stores at 1.986 TB/s as a
streaming write estimate. Repeated conditioning reads can hit L1.
The floor used is the largest of launch, read and write estimates.

| Kernel | µs | Floor | Ratio |
|---|---:|---:|---:|
| scalePositionsK | 2.87 | 2.07 | 1.39× |
| encoderStartK | 10.50 | 6.81 | 1.54× |
| encoderStartK with scaling | 10.82 | 6.81 | 1.59× |
| convertK | 3.49 | 2.07 | 1.69× |
| denoiseOutK | 3.06 | 2.07 | 1.48× |
| denoiseOutK with gather | 3.99 | 2.07 | 1.93× |

The isolated sum fell from 19.92 to 14.81 µs, a saving of about
2 ms over 398 denoiser calls before graph replay and overlap.

Whole folds, warm ABBA at 261 tokens with the deep 5CAJ alignment,
ten timings per build. 11 passes and five samples, Chai-1 second
order excluding ESM-2. All 912 corresponding PDB, confidence and
ranking files matched byte for byte.

| Model | Control ms | Trial ms | Diffusion control / trial ms |
|---|---:|---:|---:|
| Chai-1 | 1632.70 | 1634.35 | 617.35 / 616.95 |
| AF3 | 994.15 | 994.15 | 495.60 / 496.05 |
| Boltz-2 | 1422.40 | 1420.60 | 540.10 / 539.15 |
| RoseTTAFold3 | 655.25 | 654.85 | 122.05 / 121.80 |

Dropped the implementation. These changes are small against the
between-run variation, and Chai-1 regressed slightly.

### H100A, Chai-1 diffusion precision at long lengths, 2026-12-13

Reproduced the reported failure pattern independently on ff84e0f6.
The external inputs were unavailable. Use two copies of 5CAJ A and
its alignment, 522 tokens and 7,841 MSA rows. Run
`python3 dev/probes/chai_precision.py` to compare the same five
samples at seed 0. The regular AF3 gate does not include Chai-1.

| Change from ff84e0f6 | Mean pLDDT |
|---|---:|
| None | 86.00 |
| --no-fp8 | 90.54 |
| AF3_OUT8=0 | 86.01 |
| AF3_UP8=0 | 86.04 |
| AF3_NR8=0 | 86.04 |
| AF3_DOWN8=0 | 90.47 |
| AF3_UP8=0 AF3_DOWN8=0 AF3_OUT8=0 | 90.49 |

The down projection switch also disables the fused producer.
Turning off that producer alone (AF3_NR8=0) leaves the loss in
place. The experiment isolates the down projection path, including
its input and weight conversion.

Changing just the Chai-1 activation scale and its reciprocal in the
down projection recovers 90.56 at x1 and 90.53 at x1/4. The E4M3
limit of 448 translates to 112 at the old x4, 448 at x1, and 1792
at x1/4. This response is consistent with clipping. Chose x1/4 for
headroom. The tradeoff is coarser spacing near zero. This uses the
same fused and separate kernels, tensor work, launches, and memory
traffic. The other models retain x4. All recycles, diffusion calls,
and samples remain. No baseline changes.

Repeated-chain tests, 11 passes with second order and five samples.
Seeds 0–2 at 522 and 783, seeds 0–1 at 1044. Compare all samples
to the corresponding no-FP8 prediction. Report Cα RMSD in Å both
after fitting each chain separately and after a single fit of the
whole complex. Repeated copies have uncertain relative placement.
The confidence check does not validate the interface.

| Tokens | Samples | Mean pLDDT no FP8 / old / down off / rescaled | Per-chain old → rescaled | Whole old → rescaled |
|---:|---:|---:|---:|---:|
| 522 | 15 | 90.58 / 86.17 / 90.45 / 90.51 | 4.83 → 0.47 | 11.19 → 3.71 |
| 783 | 15 | 89.71 / 85.36 / 89.58 / 89.70 | 7.60 → 0.35 | 15.25 → 2.93 |
| 1044 | 10 | 89.20 / 84.31 / 88.84 / 88.98 | 8.57 → 0.72 | 16.89 → 4.92 |

At 1305 tokens, seed 0 only, mean pLDDT 88.50 against 88.76 on
main, Cα RMSD 0.50 Å per chain and 9.35 Å whole against main.
The other group's examples remain untested. The scale sweep used
a test build with a selectable scale. The shipped code uses a
constant for Chai-1 and leaves the other models alone.

5CAJ A plus ATP over eight seeds, top-ranked prediction per seed,
33 bonds. Mean bond RMS error 0.04835 → 0.04875 Å, maximum
0.05826 → 0.05879 Å and mean pLDDT 93.57 → 93.67. Both ligand
error measures rose slightly.

At 261 tokens without ligand the rescaled Cα RMSD against main
is 0.092 Å across the five seed 0 samples. The standalone probe
on the final binary gives 90.53 at 522 versus 90.54 without FP8.
The separate SwiGLU path with AF3_NR8=0 also recovers to 90.51.

### H100 PCIe, 256-channel triangle multiplication without FP8

The BF16 pair now goes through the Hopper kernels shared with
ESMFold2. The output kernel computes the gate from the block
input, removing a half-precision tensor written and reread once
per direction (69.8 MB of traffic per direction at 261). For
a padded square, transpose the incoming operands while reading
the pair and use the same contraction layout in both directions.
For a flat unpadded grid retain the original GEMM orientations.
Chai-1 also alternates the pair buffers, preserving the original
input for the parallel updates and the single track. Two blocks
return the output to the original address.

The borrowed noResidual atom changes in e24439a3 were tested
separately. They change Chai-1 seed 0 by 0.010 Å Cα at 261
without FP8. Across eight 5CAJ + ATP seeds the default-mode
mean / worst bond RMS error in Å went from 0.04875 / 0.05879
to 0.04862 / 0.05896 on Chai-1 and 0.05378 / 0.05717 to
0.05462 / 0.06202 on RoseTTAFold3. They are excluded here.

Profiling this build at 261 tokens, 1,184 calls per stage.
Measured card rates are 371.6 T half MAC/s, 703.3 T E4M3 MAC/s,
1.949 / 1.986 TB/s HBM read / write, 78 GB/s L2 per SM across
114 SMs and 2.07 µs per launch. The input reads a 261² BF16
pair and stores two 272² BF16 planes per channel. Model the
contraction as streaming two 264² operands and writing one
264² product, the output as reading the product and pair and
writing a pair. Incoming Chai-1 also reads the separate running
sum. Model these as streaming HBM traffic, ignoring cache hits
between stages. The weights come from L2 per tile. The input
has 680 tiles and the output 655, with 512 and 256 KiB of
weights per tile. Include padded tiles for tensor work. Times
in µs. Distance uses the largest modeled time.

| Kernel | Tensor | L2 weights | HBM | Chai-1 measured | Distance | Protenix-2 measured | Distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| triIn90K | 61.40 | 40.09 | 56.04 | 138.99 | 2.26× | 134.93 | 2.20× |
| BF16 contraction | 12.68 | — | 54.59 | 72.34 | 1.33× | 69.98 | 1.28× |
| triOutG90K | 29.57 | 19.31 | 62.30 / 53.35 | 125.80 | 2.02× | 109.71 | 2.06× |

5CAJ A with its deep alignment per chain, 11 passes, 200
steps, five samples. Chai-1 uses second order and excludes ESM.
Warm fold times in ms with no FP8, comparing 14e9cdc5 to this
change in BAAB order. Medians of six timings at 261 and two at
522 per build. Accuracy compares all five seed 0 sample pairs
in order, in Å.

| Model | Tokens | Before | After | Mean pLDDT before / after | Cα per chain / assembly |
|---|---:|---:|---:|---:|---:|
| Chai-1 | 261 | 2580.15 | 2365.30 | 93.944 / 93.936 | 0.0077 / 0.0077 |
| Chai-1 | 522 | 7906.65 | 7177.95 | 90.544 / 90.55 | 0.0269 / 0.1126 |
| Protenix-2 | 261 | 2348.55 | 2161.65 | 94.99 / 94.978 | 0.1701 / 0.1701 |
| Protenix-2 | 522 | 7595.35 | 6898.15 | 90.814 / 90.652 | 0.5603 / 11.206 |

Repeated chains have weak evidence for the interface. In the
Protenix-2 dimer, seed 0 sample 0 has ipTM 0.163. The old and
new assemblies differ from main by 6.69 and 6.55 Å over seed 0
respectively. The confidence results do not establish assembly
accuracy. The four-seed 522-token check over all twenty samples
gave 90.342 on main c55cb2a7, 90.108 on 14e9cdc5 default FP8
and 90.263 on the BF16 trial with e24439a3. Against main the
last two differ by 0.289 / 0.104 Å per chain and 5.119 / 1.728
Å whole. The standalone BF16 build reproduced the trial's top
seed 0 PDB byte for byte. No change to FP8 here.

5CAJ A + ATP, no FP8, 33 bonds, top prediction per seed,
seeds 0 through 7.

| Model | Mean bond RMS error Å | Worst Å | Mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04455 → 0.04473 | 0.05480 → 0.05470 | 93.664 → 93.665 |
| Protenix-2 | 0.04568 → 0.04567 | 0.04891 → 0.05041 | 94.853 → 94.854 |

Chai-1 at 783 tokens on seeds 0 and 1 against the earlier
no-FP8 reference, ten samples. Mean pLDDT 89.693 → 89.708,
Cα RMSD 0.043 Å per chain and 1.188 Å overall. One warm
timing of 15663.9 ms. The standalone 522-token regression
probe gives 90.55 without FP8 and 90.53 with it.

Separate e24439a3 comparison against 14e9cdc5, same lengths and
timing counts in ABBA order. Whole folds in ms, RoseTTAFold3
with 50 steps.

| Model | Tokens | No FP8 | Default |
|---|---:|---:|---:|
| Chai-1 | 261 | 2556.60 → 2569.30 | 1641.90 → 1642.70 |
| Chai-1 | 522 | 7886.25 → 7876.25 | 5081.15 → 5061.10 |
| RoseTTAFold3 | 261 | 798.80 → 804.50 | 652.30 → 654.70 |
| RoseTTAFold3 | 522 | 2854.55 → 2857.10 | 2436.00 → 2438.65 |

### Chai-1 compact diffusion projection with half output on H100 PCIe

The earlier compact QKV dispatch depended on the output being
FP8. Separate those decisions. The Chai-1 loader supplies a
zero gatingQuery in cpp/featurise/af3_weights.h, so keep the
factor of 0.5 in tok90 and the existing factor of two in the
output projection. This removes a fourth projection with 768
output columns on eligible half-output calls. The restrictions
on row count, mask, QK norm, sharding, head width, bias stride
and device are unchanged. All samples and diffusion steps run.

Same synthetic test as the earlier FP8 output comparison, now
with the full two bytes per half output both checked and counted
in the HBM floor. Five samples, median of 11 groups of 20 calls.
Projection and attention together produced byte-identical outputs
at every tested length. Timings and bounds in µs. Use 371.6 T
half MAC/s, 1.949 / 1.986 TB/s HBM read / write, 78 GB/s L2 to
each of 114 SMs and a 2.07 µs launch. The projection L2 estimate
assumes 128 × 224 tiles. Count K/V loads per query group and
bias per sample for the attention L2 estimate.

| n | Projection | Tensor | HBM | L2 | Ratio | Attention | Tensor | HBM | L2 | Ratio | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 14.38 → 11.01 | 4.95 | 5.05 | 5.22 | 2.11× | 13.48 → 12.38 | 0.87 | 3.91 | 2.35 | 3.17× | 28.36 → 23.72 |
| 261 | 15.42 → 12.88 | 6.25 | 5.89 | 6.47 | 1.99× | 19.37 → 17.52 | 1.41 | 5.21 | 3.71 | 3.36× | 35.41 → 30.55 |
| 292 | 19.00 → 14.08 | 7.01 | 6.39 | 7.36 | 1.91× | 17.52 → 16.58 | 1.76 | 5.98 | 4.31 | 2.77× | 37.09 → 30.91 |
| 390 | 22.03 → 18.18 | 9.29 | 7.88 | 9.65 | 1.88× | 28.43 → 25.14 | 3.14 | 8.62 | 5.77 | 2.92× | 52.13 → 44.16 |
| 522 | 27.99 → 24.75 | 12.49 | 9.97 | 12.93 | 1.91× | 41.59 → 37.40 | 5.63 | 12.66 | 9.86 | 2.95× | 72.60 → 68.85 |
| 783 | 43.32 → 32.24 | 18.67 | 14.00 | 19.35 | 1.67× | 72.92 → 68.50 | 12.67 | 22.35 | 21.18 | 3.06× | 131.39 → 110.60 |
| 1044 | 57.78 → 46.35 | 24.91 | 18.08 | 25.82 | 1.80× | 147.00 → 130.87 | 22.53 | 34.27 | 36.74 | 3.56× | 219.52 → 189.86 |
| 1305 | 70.34 → 59.45 | 31.08 | 22.11 | 32.24 | 1.84× | 215.54 → 195.78 | 35.20 | 48.43 | 56.57 | 3.46× | 301.68 → 269.96 |

Chai-1 on 5CAJ with the deep alignment per chain, 11 passes,
second order, 200 steps, five samples, excluding ESM, no FP8.
Warm ABBA medians in ms for 1136eadd and the compact projection.
Main is c55cb2a7 from dev/goals/h100a.md. Counts exclude warmups.

| Tokens | Runs before/after | Diffusion | Whole fold | vs main |
|---:|---:|---:|---:|---:|
| 261 | 8/8 | 803.75 → 782.75 | 2338.50 → 2325.50 | 1.65× |
| 522 | 2/2 | 1551.85 → 1491.10 | 7168.05 → 7113.45 | 1.79× |
| 783 | 2/2 | 2494.15 → 2358.30 | 15662.85 → 15499.95 | 1.84× |

All 468 PDB and JSON file pairs agreed byte for byte including
warmups and 5CAJ with ATP over eight seeds. On ATP the top
prediction per seed gave 0.04473 Å mean and 0.05470 Å worst
bond RMS error over 33 bonds and 93.665 mean pLDDT in both
builds. At 261, the 6368 attention calls in the fold went
from 246.48 to 238.24 ms and compact QKV took 100.09 ms.
The old projection shared its profiler entry with a second
GEMM, so the table above uses isolated measurements.

### H100A, arrange grid weights in the output lanes, 2026-12-13

The 256-channel grid projection and its 384/512-channel counterpart
produce 16 output columns in groups of two per lane, twice. For Q,
K and gate bytes, assign the corresponding weight rows to lanes
at pack time so each lane gets four contiguous output channels.
The four lanes now receive (0,1,2,3), (4,5,6,7), (8,9,10,11)
and (12,13,14,15). Load gate offsets in the same order with one
float4. Four bytes can go straight to stmatrix, removing two
shuffles and a byte permutation per word. Keep the FP16 value
and pair bias weights in ordinary order. Cache layouts separately
for jobs that take the all-half output path. Accumulation order,
FP8 scales and precision are unchanged.

On the 114-SM H100 PCIe, nine groups of eight launches on synthetic
inputs, median µs per launch. Direct has gate offsets, transposed
has none. Checked output and pair bias bytes in both directions.
No differences. The 256-channel projection has no register spills.
In the standalone build the 384-channel kernel has 24 / 32 bytes
of spill stores / loads on both arms. At 512 channels, 8 / 20
became 12 / 24.

The bound uses 703.3 TMAC/s FP8 with 128 additional bias columns
per tile, HBM read / write at 1.949 / 1.986 TB/s and L2 at
8.892 TB/s. Count pair input and packed outputs plus bias through
HBM, and pair input plus one weight read per tile from L2. Tiles
have 128 positions. Ratio uses the slower new direction and the
largest of the three bounds and 2.07 µs to launch.

| Tokens | C | Projection width | Direct | Transposed | Tensor | HBM | L2 | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 256 | 512 | 37.28 → 35.76 | 38.54 → 36.58 | 8.9 | 22.4 | 7.7 | 1.63× |
| 261 | 256 | 512 | 61.00 → 58.59 | 62.41 → 59.60 | 15.9 | 40.1 | 13.7 | 1.49× |
| 390 | 256 | 512 | 124.94 → 120.29 | 128.52 → 122.44 | 35.5 | 89.6 | 30.7 | 1.37× |
| 522 | 256 | 512 | 214.48 → 210.17 | 218.26 → 208.80 | 63.5 | 160.5 | 54.9 | 1.31× |
| 783 | 256 | 512 | 472.13 → 468.00 | 496.68 → 471.98 | 142.8 | 361.1 | 123.6 | 1.31× |
| 195 | 256 | 1024 | 53.04 → 51.28 | 52.41 → 50.48 | 16.0 | 34.6 | 12.1 | 1.48× |
| 261 | 256 | 1024 | 85.67 → 83.32 | 85.62 → 82.74 | 28.6 | 62.1 | 21.6 | 1.34× |
| 390 | 256 | 1024 | 183.08 → 177.01 | 182.50 → 177.94 | 63.8 | 138.6 | 48.2 | 1.28× |
| 522 | 256 | 1024 | 319.70 → 311.33 | 319.40 → 306.96 | 114.3 | 248.3 | 86.3 | 1.25× |
| 783 | 256 | 1024 | 759.04 → 723.93 | 721.34 → 692.63 | 257.1 | 558.7 | 194.2 | 1.30× |
| 195 | 384 | 1536 | 101.50 → 95.85 | 99.02 → 94.92 | 34.7 | 52.2 | 24.7 | 1.84× |
| 261 | 384 | 1536 | 166.23 → 157.25 | 163.26 → 155.78 | 62.0 | 93.5 | 44.2 | 1.68× |
| 390 | 384 | 1536 | 360.02 → 339.68 | 352.35 → 336.66 | 138.3 | 208.8 | 98.6 | 1.63× |
| 522 | 384 | 1536 | 679.97 → 638.49 | 650.72 → 618.91 | 247.6 | 374.1 | 176.5 | 1.71× |
| 195 | 512 | 2048 | 148.79 → 141.75 | 146.15 → 139.38 | 60.4 | 69.3 | 41.7 | 2.05× |
| 261 | 512 | 2048 | 242.92 → 232.11 | 238.64 → 229.06 | 108.1 | 124.1 | 74.6 | 1.87× |
| 390 | 512 | 2048 | 552.54 → 524.49 | 539.67 → 516.32 | 241.1 | 277.2 | 166.5 | 1.89× |
| 522 | 512 | 2048 | 998.58 → 948.27 | 983.28 → 931.08 | 431.7 | 496.6 | 298.1 | 1.91× |

5CAJ, deep alignment for each copy, default FP8, 11 passes,
200 steps, five samples. Chai-1 uses second order, excluding ESM.
Warm ABBA medians in ms for 1136eadd and the packed projection
alone. At 261, the projection profile totals fell from 115.72 to
108.08 ms for Chai-1, 217.23 to 206.00 for OpenDDE, 111.88 to
101.65 for Protenix-2 and 340.23 to 322.45 for IntelliFold-2.

| Model | Tokens | Runs before/after | Trunk | Whole fold | Time saved |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 8/8 | 964.60 → 967.00 | 1647.60 → 1640.75 | 0.42% |
| chai1 | 522 | 4/4 | 3644.85 → 3615.95 | 5099.10 → 5068.20 | 0.61% |
| opendde | 261 | 8/8 | 1630.70 → 1623.55 | 2574.05 → 2568.95 | 0.20% |
| opendde | 522 | 4/4 | 6886.60 → 6855.95 | 9341.10 → 9308.80 | 0.35% |
| protenix2 | 261 | 8/8 | 1069.95 → 1055.10 | 1616.30 → 1596.45 | 1.23% |
| intellifold2 | 261 | 8/8 | 2365.45 → 2345.80 | 2970.80 → 2949.35 | 0.72% |

Run order mattered at 261. For a second comparison leave both
1136eadd and the combined build loaded on the H100. Run only one
request at a time, ABBA within each group, one group to warm up
and four timed groups. The combined build includes 96830c6c,
which only changes the half-output Chai-1 path. Report the two
medians and the median of the eight individual paired differences
in ms. Each prediction was compared byte for byte to the first
request's five samples.

| Model | Precision | Before | Combined | Paired time saved |
|---|---|---:|---:|---:|
| chai1 | FP8 | 1650.75 | 1641.55 | 10.30 |
| opendde | FP8 | 2592.90 | 2578.10 | 14.50 |
| intellifold2 | FP8 | 2974.75 | 2964.55 | 10.05 |
| protenix2 | FP8 | 1601.40 | 1593.40 | 8.15 |
| chai1 | FP16 | 2357.15 | 2333.80 | 23.00 |

5CAJ A + ATP, 33 bonds, top prediction over eight seeds, compared
with the prior FP8 build. All 40 sample PDBs per model agreed
byte for byte. Mean and worst bond RMS error in Å and mean pLDDT
were identical before and after.

| Model | Mean | Worst | pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04875 | 0.05879 | 93.665 |
| OpenDDE | 0.05056 | 0.05990 | 94.234 |
| IntelliFold-2 | 0.05116 | 0.06425 | 93.561 |
| Protenix-2 | 0.04879 | 0.05573 | 94.816 |

Across the single-server comparisons 1512 pairs of PDB and JSON
files matched byte for byte including ATP and warmups. At 261 the
combined binary reproduced the separate binaries' seed 0 outputs
for each FP8 model and for Chai-1 without FP8. All three gates
and the 522-token Chai-1 confidence probe passed unchanged.

### H100A, 2026-12-13, direct BF16 triangle planes for 128 channels

Adapted the run16 part of GH200 62bbeb00 to the local tin90
template with its FP8 edge specialization. On Hopper the in-place
128-channel path with a BF16 pair can now produce BF16 planes
directly. The incoming direction reads the pair transposed and
exchanges the two operands. Both contractions use the same TN
layout. toutg90K computes the output gate from the pair, saving
the full t2 write and read. The new path runs before allocating
t2. The FP8 dispatch, 256-channel path and model settings stay
unchanged. TIN90_P16=0 selects the old implementation.

Compared against ebe5cca1 on the H100 PCIe with --no-fp8. Each
process loaded once and warmed up before timing. A/B/B/A order
at 261 and 522, A/B elsewhere. Times are medians in ms, seed 0,
11 passes and five samples with 200 steps (50 for RoseTTAFold3).
5CAJ A has its deep alignment for each copy at 261, 522 and 783.
The 195 and 390 checks use 1BRS A/D without alignment. Speedup
uses same-card main c55cb2a7 where available. The fresh 522-token
AlphaFold 3 reference took 4275.8 ms (three warm runs).

| Model | Tokens | Runs A / B | Trunk ms | Whole ms | Time saved | vs main |
|---|---:|---:|---:|---:|---:|---:|
| af3 | 195 | 3 / 3 | 283.60 → 275.20 | 778.50 → 770.60 | 1.01% | — |
| af3 | 261 | 6 / 6 | 566.90 → 523.75 | 1211.45 → 1154.80 | 4.68% | 1.22× |
| af3 | 390 | 3 / 3 | 1220.50 → 1126.20 | 2160.40 → 2060.50 | 4.62% | — |
| af3 | 522 | 4 / 4 | 2324.05 → 2188.90 | 3587.15 → 3450.50 | 3.81% | 1.24× |
| af3 | 783 | 2 / 2 | 5714.60 → 5393.45 | 7750.40 → 7410.50 | 4.39% | — |
| boltz2 | 261 | 6 / 6 | 1190.35 → 1142.20 | 1900.00 → 1849.60 | 2.65% | 1.27× |
| boltz2 | 522 | 4 / 4 | 4025.60 → 3860.15 | 5506.05 → 5335.75 | 3.09% | 1.26× |
| openbind0 | 261 | 6 / 6 | 570.15 → 530.90 | 1223.35 → 1185.45 | 3.10% | 1.21× |
| openbind0 | 522 | 4 / 4 | 2324.05 → 2189.80 | 3594.00 → 3458.85 | 3.76% | 1.24× |
| rosettafold3 | 261 | 6 / 6 | 609.55 → 565.00 | 796.35 → 751.85 | 5.59% | 1.32× |
| rosettafold3 | 522 | 4 / 4 | 2418.95 → 2291.05 | 2841.75 → 2715.70 | 4.44% | 1.29× |
| rosettafold3 | 783 | 2 / 2 | 6000.30 → 5656.10 | 6781.80 → 6423.15 | 5.29% | — |

CUPTI on separate warm AlphaFold 3 folds, 1184 calls of each
kernel. At 261, total triangle time went from 202.70 to
161.00 ms including both directions of the contraction.
The kernel estimates in µs use 371.6 T 16-bit MAC/s, 78 GB/s
from L2 per SM across 114 SMs, 1.949/1.986 TB/s HBM read/write
and a 2.07 µs launch. The ratio divides measured time by the
largest of those floors. The HBM column models one cold stream
of each tensor. Cache reuse can beat that estimate. L2 includes
one weight read per resident block (128/64 KiB for input/output)
and the tensor streams. For n tokens padded to p (next 16),
projection work is n × ceil(p/64) × 64 × 128 × (512 or 256)
MACs and contraction work is 128 × p³ MACs.

| Tokens | Kernel | Tensor | L2 | HBM | Measured | Ratio |
|---:|---|---:|---:|---:|---:|---:|
| 261 | tin90K | 14.73 | 7.73 | 27.25 | 60.06 | 2.2× |
| 261 | nvjet_tst | 6.93 | 6.39 | 28.97 | 33.6 | 1.16× |
| 261 | toutg90K | 7.36 | 6.81 | 27.05 | 42.32 | 1.56× |
| 522 | tin90K | 53.03 | 25.4 | 106.85 | 213.21 | 2.0× |
| 522 | nvjet_tst | 50.7 | 24.08 | 109.17 | 143.59 | 1.32× |
| 522 | toutg90K | 26.51 | 24.46 | 107.12 | 140.25 | 1.31× |

At 522 the same three stages took 353.98 + 174.84 + 205.59
= 734.41 ms before and 252.44 + 170.01 + 166.06 = 588.51 ms
after. At 261, avoiding t2 alone saves 34.9 MB per call for
the valid rows, some of which would be served by L2.

Accuracy on the aligned 261-token 5CAJ monomer, five samples,
seed 0. Mean pLDDT uses the fold logs. Cα RMSD in Å compares
each sample to the crystal and each matching sample across
builds after alignment. Small differences are expected from
the revised order of arithmetic and the BF16 contraction layout.

| Model | pLDDT | Crystal RMSD | Between builds |
|---|---:|---:|---:|
| af3 | 95.232 → 95.212 | 1.9984 → 1.9989 | 0.0263 |
| rosettafold3 | 87.452 → 87.452 | 1.7893 → 1.7916 | 0.0131 |
| boltz2 | 95.206 → 95.192 | 1.8159 → 1.8134 | 0.0184 |
| openbind0 | 91.656 → 91.646 | 1.9788 → 1.9776 | 0.0061 |

At 522, the absolute change in mean pLDDT per model was at
most 0.02 and mean per-chain Cα shifts were 0.012–0.058 Å.
The repeats are timing fixtures. At 783 the relative placement
of the three copies in AlphaFold 3 is uncertain in both builds
(ipTM 0.104–0.114). Their mean whole-complex Cα shift was
7.15 Å versus 0.46 Å per chain. Mean chain A crystal RMSD went
from 1.638 to 1.706 Å and pLDDT from 86.51 to 86.67. The
RoseTTAFold3 whole-complex shift was 0.28 Å.

5CAJ with ATP and the deep alignment, seeds 0–7. Mean confidence
and RMSDs use all 40 samples. Top ligand bond RMS error is the
mean and maximum across the eight top-ranked outputs, with the
mean across all samples alongside. Values in Å from af3/bonds.py.

| Model | pLDDT | Crystal RMSD | Between builds | Top mean | Top max | All mean |
|---|---:|---:|---:|---:|---:|---:|
| af3 | 93.936 → 93.947 | 1.6047 → 1.6029 | 0.0307 | 0.04792 → 0.04973 | 0.05258 → 0.06450 | 0.04737 → 0.04891 |
| rosettafold3 | 86.511 → 86.513 | 1.7560 → 1.7659 | 0.0509 | 0.05499 → 0.05640 | 0.06456 → 0.06274 | 0.06045 → 0.05979 |
| boltz2 | 95.257 → 95.234 | 1.8248 → 1.8222 | 0.0489 | 0.04758 → 0.04796 | 0.05115 → 0.05138 | 0.04892 → 0.04888 |
| openbind0 | 93.103 → 93.099 | 1.8264 → 1.8335 | 0.0444 | 0.04954 → 0.04985 | 0.05336 → 0.05384 | 0.04969 → 0.04932 |

AlphaFold 3 seed 3 raised the worst top-ranked error. Extended
to 32 seeds (0–31, 160 samples per build) including main. All
ligand errors are RMS over 33 ATP bonds.

| Build | pLDDT | Top mean / max Å | All mean / max Å | All above 0.06 Å |
|---|---:|---:|---:|---:|
| main c55cb2a7 | 94.023 | 0.04675 / 0.05409 | 0.04803 / 0.12027 | 5 |
| ebe5cca1 | 94.017 | 0.04708 / 0.05356 | 0.04746 / 0.09659 | 2 |
| BF16 planes | 94.015 | 0.04739 / 0.06450 | 0.04865 / 0.13734 | 6 |

The mean paired change vs ebe5cca1 was +0.00030 Å for top
predictions (SE 0.00048) and +0.00119 Å across samples (SE
0.00069 across seed means). Kept for the whole-fold gains with
small mean changes against main. The higher worst errors remain
a limitation. All three gates passed unchanged. The Chai-1 probe
at 522 gave 90.55 without FP8 and 90.53 with it.

### H100A, 2026-12-13, fused FP16 diffusion projections and wide triangle precision

Adapted H100 482dcfda. The persistent FP16 SwiGLU projection
packs the weights once in groups of 32 output channels and uses
one producer warpgroup and one consumer warpgroup. The gate and
value products, and the extra product on Boltz-2, stay in registers
until the activation is complete. This avoids a launch and both
the write and read of the expanded projection. The intermediate
now reaches the activation as FP32 accumulators, changing rounding.
The stored result is FP16. FP16 query/key/value/gate and attention
output projections are now available independently of FP8.

**OpenDDE correction.** On this branch the earlier --no-fp8
numbers for 384- and 512-channel wide triangle output could
include FP8. At 261, CUPTI found 1152 calls of toutW90Fp8K<384>
(178.85 ms) in the old OpenDDE profile. With the fix, the same
1152 calls use toutW90F16K<384> (273.19 ms). The regression
probe dev/probes/opendde_precision.py checks the observed kernel,
rejecting the old profile even though mean pLDDT was almost
unchanged. This is a dispatch check on this path. The arithmetic
flag leaves the stored checkpoint format unchanged.

Whole warm folds in ms on H100 PCIe with --no-fp8. A is 811bcb2b,
B is this build. F is the previous build with AF3_TOUTW90=2
for an isolated FP16 control on OpenDDE. Use F/B to measure its
speed change at matched precision. A/B for OpenDDE includes the
cost of correcting the flag. A/B/B/A order, each visit after a
warmup. F was measured separately with three warm timings.
Seed 0, 5CAJ A with its deep alignment per copy, 11 passes and
five samples, 200 steps except 50 for RoseTTAFold3. Chai-1 uses
second order and its fold timer excludes ESM. ESMFold2.1 runs
21 passes, one sample, and includes the language model. The first
time column is the diffusion portion alone.

| Model | Tokens | Builds | Runs | Diffusion | Whole | Time saved |
|---|---:|---|---:|---:|---:|---:|
| af3 | 261 | A/B | 6 / 6 | 601.85 → 592.95 | 1173.25 → 1164.90 | 0.71% |
| boltz2 | 261 | A/B | 6 / 6 | 656.40 → 639.15 | 1861.65 → 1845.55 | 0.86% |
| chai1 | 261 | A/B | 6 / 6 | 784.75 → 788.40 | 2322.20 → 2326.20 | -0.17% |
| chai1 | 522 | A/B | 4 / 4 | 1488.30 → 1468.75 | 7110.55 → 7097.20 | 0.19% |
| ef2.1 | 261 | A/B | 6 / 6 | 129.35 → 126.15 | 1420.45 → 1418.05 | 0.17% |
| ef2.1 | 522 | A/B | 4 / 4 | 169.25 → 165.40 | 4978.00 → 4957.25 | 0.42% |
| openbind0 | 261 | A/B | 6 / 6 | 616.80 → 595.75 | 1188.70 → 1166.90 | 1.83% |
| opendde | 261 | A/B | 6 / 6 | 969.05 → 940.80 | 3322.70 → 3372.15 | -1.49% |
| opendde | 261 | F/B | 3 / 6 | 968.50 → 940.80 | 3396.30 → 3372.15 | 0.71% |
| opendde | 522 | A/B | 4 / 4 | 2166.20 → 2099.60 | 11776.55 → 12025.30 | -2.11% |
| opendde | 522 | F/B | 3 / 4 | 2165.30 → 2099.60 | 12061.10 → 12025.30 | 0.30% |
| rosettafold3 | 261 | A/B | 6 / 6 | 147.35 → 146.50 | 762.00 → 761.00 | 0.13% |

Accuracy, mean pLDDT across matching sample indices, first-chain
Cα RMSD to the 5CAJ crystal and between builds, in Å. Values use
seed 0. At 522 the repeated chain is a timing fixture with no
assumption about the accuracy of the chain placement.

| Model | Tokens | Control | pLDDT | Crystal RMSD | Between builds |
|---|---:|---|---:|---:|---:|
| af3 | 261 | A | 95.212 → 95.228 | 1.9988 → 1.999 | 0.0054 |
| boltz2 | 261 | A | 95.192 → 95.192 | 1.8134 → 1.8125 | 0.0113 |
| chai1 | 261 | A | 93.936 → 93.936 | 1.7114 → 1.7118 | 0.0039 |
| ef2.1 | 261 | A | 92.12 → 92.12 | 1.7495 → 1.7505 | 0.0129 |
| openbind0 | 261 | A | 91.646 → 91.646 | 1.9776 → 1.9773 | 0.0028 |
| opendde | 261 | A | 96.38 → 96.378 | 1.9222 → 1.924 | 0.0139 |
| opendde | 261 | F | 96.376 → 96.378 | 1.923 → 1.924 | 0.0034 |
| rosettafold3 | 261 | A | 87.452 → 87.452 | 1.7916 → 1.7924 | 0.0057 |
| chai1 | 522 | A | 90.55 → 90.55 | 1.8551 → 1.8544 | 0.0091 |
| ef2.1 | 522 | A | 90.32 → 90.32 | 1.6776 → 1.6751 | 0.0167 |
| opendde | 522 | A | 91.32 → 91.374 | 1.904 → 1.8934 | 0.0816 |
| opendde | 522 | F | 91.374 → 91.374 | 1.8933 → 1.8934 | 0.0063 |

Top-ranked ligand bond RMS error in Å from af3/bonds.py, eight
seeds, A/B. The AF3-port checks use 5CAJ with ATP (33 bonds).
ESMFold2.1 uses 6MRR SEP@3 with GOL (five bonds). The OpenDDE
comparison includes the precision correction.

| Model | Mean | Worst | Top mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04473 → 0.04476 | 0.05470 → 0.05471 | 93.665 → 93.665 |
| OpenDDE | 0.04743 → 0.04686 | 0.05328 → 0.05137 | 94.434 → 94.436 |
| Boltz-2 | 0.04796 → 0.04790 | 0.05138 → 0.05158 | 95.299 → 95.305 |
| ESMFold2.1 | 0.03089 → 0.03155 | 0.04729 → 0.04808 | 82.576 → 82.575 |

CUPTI, µs per launch at 261 unless marked. SOL takes the
maximum of 371.6 T half MAC/s, HBM read/write 1.949/1.986 TB/s,
L2 at 78 GB/s per SM over 114 SMs, and 2.07 µs to launch.
HBM counts inputs, weights and outputs once. L2 counts the
inputs per output column tile and weights per row tile. The
wide triangle output reads the product and gate at padded
stride, reads and writes the pair, and reloads the weight for
each 64-position tile. SwiGLU uses 64×64 output tiles with
two or three 768-wide projections, 1536 hidden channels. Tensor
work includes padded tiles. The AF3-port token GEMMs use
the five samples together, rounded up to 16 rows. Kernel times
can include overlap with other work.

| Model | Kernel | Calls | Tensor | HBM | L2 | Measured | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| ef2.1 | SwiGLU 2 | 1608 | 2.03 | 3.03 | 3.83 | 9.02 | 2.36× |
| ef2.1 | QKVG | 1608 | 1.73 | 3.43 | 3.41 | 6.80 | 1.98× |
| ef2.1 | Output | 1608 | 0.51 | 1.01 | 1.25 | 5.07 | 2.45× |
| opendde | Wide | 1152 | 33.14 | 107.64 | 66.95 | 237.14 | 2.20× |
| opendde | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 34.72 | 2.04× |
| chai1 | SwiGLU 2 | 6368 | 8.53 | 5.48 | 17.04 | 43.27 | 2.54× |
| chai1 522 | SwiGLU 2 | 6368 | 16.66 | 8.55 | 33.54 | 51.33 | 1.53× |
| af3 | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 20.93 | 1.23× |
| af3 | Output | 4800 | 2.13 | 2.65 | 3.87 | 8.07 | 2.08× |
| boltz2 | SwiGLU 3 | 4800 | 12.80 | 6.69 | 22.61 | 27.48 | 1.22× |
| boltz2 | Output | 4800 | 2.13 | 2.65 | 3.87 | 7.87 | 2.03× |
| rosettafold3 | SwiGLU 2 | 1200 | 8.53 | 5.48 | 17.04 | 41.33 | 2.43× |
| rosettafold3 | Output | 1200 | 2.13 | 2.65 | 3.87 | 9.55 | 2.46× |
| openbind0 | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 20.65 | 1.21× |
| openbind0 | Output | 4800 | 2.13 | 2.65 | 3.87 | 7.97 | 2.06× |

The C++ pin check and AF3, AF2 and EF2 gates passed without
baseline changes. The Chai-1 probe at 522 gave 90.55 with
--no-fp8 and 90.53 with default arithmetic. This local repeated
chain does not cover the original reported inputs. The OpenDDE
precision probe passed on this build and rejected the old profile.

### H100A, 2026-12-13, reuse the grid bias in 16-bit attention

The bias for one head and query tile is shared by all grid rows.
The paired-query FP16 path already held that bias on chip for
even tile counts through 512. The odd counts fell back to
reloading it at each stage. For 32-wide heads, keep one query
tile per block, assign row groups across SMs with the existing
split-tail schedule, and reload bias only on a head change.
Three K/V stages and one query/gate buffer leave space for ten
8 KiB bias tiles. Require at least one group per head.

When the last tile has 1–16 live keys, use m64n16k16 for the FP16
score instead of m64n64k16 there. This keeps the K/V loads and
the accumulation order for all live keys. Only padded columns
drop out of the softmax, value and row-sum products. For 64-wide
heads use only this last change. The resident bias was slower on
that path at 300, 512 and 522 in isolation. Leave the existing
dispatch outside 193–640 tokens and on cards other than 114 SMs.

Standalone random half inputs at 261, four 32-wide heads and
half output, median of 31 interleaved calls. Shortening the final
product alone gave 103 → 96 µs. With resident bias it took 82 µs.
A two-stage version holding up to fourteen bias tiles at 783
lost 1472 → 1632 µs and was dropped.

Whole warm folds in ms, --no-fp8 against 3314c852. A/B/B/A,
one warmup per visit, 5CAJ A with its deep alignment per copy.
11 passes, five samples, 200 steps except 50 for RoseTTAFold3.
Chai-1 uses second order and excludes ESM. The first pair
of times is the trunk alone.

| Model | Tokens | Builds | Runs | Trunk | Whole | Time saved |
|---|---:|---|---:|---:|---:|---:|
| af3 | 261 | A/B | 6 / 6 | 524.40 → 506.85 | 1152.70 → 1137.90 | 1.28% |
| af3 | 522 | A/B | 4 / 4 | 2187.75 → 2109.90 | 3413.90 → 3337.25 | 2.25% |
| boltz2 | 261 | A/B | 6 / 6 | 1140.65 → 1116.45 | 1828.85 → 1806.90 | 1.20% |
| boltz2 | 522 | A/B | 4 / 4 | 3864.45 → 3766.90 | 5276.55 → 5166.25 | 2.09% |
| chai1 | 261 | A/B | 6 / 6 | 1461.70 → 1449.60 | 2304.75 → 2295.35 | 0.41% |
| chai1 | 522 | A/B | 4 / 4 | 5388.90 → 5337.45 | 7102.05 → 7039.90 | 0.88% |
| openbind0 | 261 | A/B | 6 / 6 | 532.50 → 508.15 | 1166.40 → 1139.65 | 2.29% |
| opendde | 261 | A/B | 6 / 6 | 2262.20 → 2186.70 | 3366.20 → 3287.80 | 2.33% |
| rosettafold3 | 261 | A/B | 6 / 6 | 568.90 → 548.10 | 755.30 → 733.55 | 2.88% |

CUPTI mean µs per main attention call. For OpenDDE use the
1144 twelve-head BF16-output calls at the measured length. Count padded query
tiles, the new 16-key tail, and 2D + 8 MACs per score position
for scores, values and row sum. HBM counts live Q/K/V, bias
and the optional gate once plus output. L2 counts the reads
into each SM including K/V per query tile. For bias, count
one full bias strip per block on the resident path (a lower
estimate when changing heads), one per work item on the
streamed path. The estimate assumes full grid rows per launch.
The bound uses the maximum time from 371.6 T half MAC/s,
1.949/1.986 TB/s HBM read/write, 78 GB/s per active SM from
L2 and a 2.07 µs launch.

| Model | Tokens | Calls | Tensor | HBM | L2 | Old → new | New / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| af3 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 112.00 → 93.13 | 2.59× |
| af3 | 522 | 1184 | 123.51 | 143.61 | 158.28 | 636.36 → 589.06 | 3.72× |
| boltz2 | 261 | 1576 | 17.81 | 35.90 | 22.88 | 117.60 → 98.41 | 2.74× |
| openbind0 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 113.18 → 93.30 | 2.60× |
| rosettafold3 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 112.11 → 92.32 | 2.57× |
| opendde | 261 | 1144 | 53.43 | 134.55 | 73.70 | 392.19 → 329.93 | 2.45× |
| chai1 | 261 | 1184 | 33.38 | 89.42 | 59.14 | 231.15 → 217.51 | 2.43× |
| chai1 | 522 | 1184 | 232.41 | 357.69 | 391.70 | 1227.57 → 1168.63 | 2.98× |

The A/B sweep used the candidate before the final full-grid
guard. The kernel math is identical. In a separate 67-row
test the candidate took 33 µs vs 28 µs on four 32-wide heads
at 261. All 30 partial-grid comparisons matched byte for byte
but there was too little bias reuse on some shapes. The final
build leaves partial grids on their original schedule.

Alternating requests between both loaded servers with the final
guard, one ABBA warmup and four timed ABBA rounds at 261,
three timed rounds at 315. The 315 control is 1TIM A plus
6MRR A without alignment to exercise a full final product
(59 live keys), a timing fixture only. Each request matched
the first request's PDB and confidence files byte for byte.

| Model | Tokens | Whole ms | Paired median saving |
|---|---:|---:|---:|
| AF3 | 261 | 1157.35 → 1131.35 | 26.65 ms |
| AF3 | 315 | 1315.10 → 1287.15 | 28.00 ms |
| Chai-1 | 261 | 2318.10 → 2301.75 | 15.90 ms |

All 1188 pairs of PDB and JSON files in the sweep matched
byte for byte. Cross-checked the final binary on all nine
model/length combinations against the candidate, including
the two alternating runs above at 261. All 972 comparisons
matched. The AF2, AF3 and EF2 gates passed without baseline
changes, as did the C++ pin check and precision probes for
Chai-1 and OpenDDE.

### H100A, 2026-12-13, separate FP8 ceiling audit

I tested the scale changes separately from the FP16 attention
work. No FP8 defaults changed. Adapted the LF_E8_SAT counter
and scale controls from GH200 40ed6051 in a scratch build of
3314c852. Count absolute E4M3 code 0x7e after conversion,
including graph replays. A value rounded to the ceiling can
still be in range. The counter alone cannot prove clipping.
Timing from instrumented runs is excluded.

5CAJ with deep alignment, seed 0, 11 passes and five samples.
The 522 case repeats the chain. For Boltz-2, pre-projection
AdaLN and post-SwiGLU output scales are varied independently.
Cα RMSD in Å against the same sample index with --no-fp8,
fitting chains separately. The two count columns give hits at
261 / 522 per fold. Top ATP bond RMS error in Å at 261 plus
ATP, 33 bonds, eight seeds, mean and maximum.

| AdaLN | Gated | AdaLN hits | Gated hits | Cα 261 / 522 | ATP mean / max |
|---|---|---:|---:|---:|---:|
| 16 | 4 | 139051 / 254710 | 32864 / 45293 | 0.369 / 0.320 | 0.04511 / 0.04935 |
| 4 | 4 | 0 / 0 | 32829 / 45329 | 0.189 / 0.435 | 0.04655 / 0.05449 |
| 16 | 0.25 | 138997 / 254965 | 0 / 0 | 0.372 / 0.244 | 0.04390 / 0.04883 |
| 4 | 0.25 | 0 / 0 | 0 / 0 | 0.364 / 0.259 | 0.04705 / 0.06334 |

At both lower scales mean pLDDT went 95.252 → 95.252 at 261
and 93.966 → 93.992 at 522. Whole-complex RMSD to the 16-bit
control at 522 rose from 2.11 to 2.22 Å. Lowering just the
gated scale had the best ATP mean and max in this sample but
leaves the AdaLN hits. Combining both increases the worst bond
error by 0.014 Å. No clear case here for a blanket change.

With AF3_GLU90_HSC=0.25 instead of 2 on OpenDDE the pair
transition's 1332 / 3341 hits fell to zero. Denoiser gate hits
remained (82 / 24). Per-chain Cα RMSD to the 16-bit control at
522 fell 0.197 → 0.124 Å. ATP mean fell 0.05056 → 0.04962 Å
and maximum rose 0.05990 → 0.06013 Å. The 522 reference was
the previous 32415b81 build, before the 256-channel change
that does not apply to this 384-channel model.

With AF3_GRID_OUT8_SC=2 instead of 8 on Chai-1, the grid
output's 100 / 26 hits fell to zero. Mean pLDDT at 522 went
90.532 → 90.566. Per-chain Cα RMSD to the 16-bit control rose
0.294 → 0.355 Å. ATP mean and maximum rose from 0.04875 /
0.05879 to 0.04965 / 0.05957 Å. This is separate from the
earlier Chai-1 denoiser fix for the much larger confidence loss.

### H100A, 2026-12-13, FP16 token attention with one query tile per block

The 48-wide diffusion attention uses 16 heads on all six models
tested here. With five samples and 261 tokens, that gives 400
query tiles of 64 positions. The previous kernel assigned two
blocks per SM and kept a second set of queries and gates for
the next work item. At 114 SMs the last 172 tiles needed
another iteration.

For 193–384 tokens, take one work item per block. Keep two
K/V and bias stages, load the gate into registers after attention,
and stage each warp's output over its 16 query rows. The
learned-gate layout needs 54,336 bytes of dynamic shared memory
per block (40,960 staged bytes, 12,288 for Q and gate, 64 for
barriers, 1024 for alignment). Four blocks per SM cover 400
tiles in one wave. On the compact Chai-1 layout the gate is
implicit and needs no storage. The standalone learned-gate
build spilled 8 bytes of stores with the late gate against
28 with the early gate. Compact had no spills.

For 513–576 tokens the single-item block uses three stages
and three blocks per SM. At 385–512 and 577–800, keep two query
tiles sharing K/V and overlap the next QK product with the
current PV product on the learned-gate kernel. The compact
path already did this. All paths keep the same softmax,
accumulation order and mask. FP8 scheduling is unchanged.

Isolated CUDA event timings in µs, median of 11 groups of
20 calls, five samples. Repeated uses one bias buffer and
streamed cycles through 20 equal copies. Random FP16 projections,
a nonzero query bias and both learned (QKVG) and compact (QKV)
gates. Output bytes matched on every tested shape. At 513
the streamed compact kernel lost 0.49 µs and at 550 it was
nearly level. Both won at 522 and 576.

Use 371.6 T half MAC/s for QK and PV on live tokens, HBM read
and write rates of 1.949 and 1.986 TB/s for one read of the
inputs and bias and one write of the output. Count K/V per
query group and bias per sample at 78 GB/s of L2 per SM, and
a 2.07 µs launch. The ratio uses the streamed time over the
largest of the four estimates.

| Tokens | Input | Repeated | Streamed | Tensor | HBM | L2 | New / bound |
|---:|---|---:|---:|---:|---:|---:|---:|
| 195 | QKVG | 13.87 → 12.07 | 14.70 → 12.81 | 0.79 | 4.45 | 2.37 → 2.37 | 2.88× |
| 195 | QKV | 14.37 → 12.06 | 14.85 → 12.60 | 0.79 | 3.68 | 2.20 → 2.20 | 3.42× |
| 261 | QKVG | 18.06 → 16.98 | 18.82 → 17.57 | 1.41 | 6.24 | 3.93 → 3.93 | 2.82× |
| 261 | QKV | 17.62 → 16.24 | 18.19 → 16.88 | 1.41 | 5.21 | 3.71 → 3.71 | 3.24× |
| 329 | QKVG | 25.43 → 22.00 | 26.41 → 22.51 | 2.24 | 8.24 | 4.22 → 5.93 | 2.73× |
| 329 | QKV | 22.80 → 20.79 | 23.65 → 21.35 | 2.24 | 6.94 | 3.94 → 5.64 | 3.08× |
| 390 | QKVG | 29.02 → 26.81 | 29.84 → 27.62 | 3.14 | 10.15 | 6.11 → 6.11 | 2.72× |
| 450 | QKVG | 30.67 → 28.77 | 31.92 → 29.80 | 4.19 | 12.16 | 7.53 → 7.53 | 2.45× |
| 512 | QKVG | 30.73 → 28.07 | 32.35 → 29.76 | 5.42 | 14.35 | 9.14 → 9.14 | 2.07× |
| 513 | QKVG | 42.38 → 41.70 | 44.18 → 42.55 | 5.44 | 14.39 | 10.05 → 13.60 | 2.96× |
| 513 | QKV | 38.83 → 39.33 | 40.34 → 40.84 | 5.44 | 12.37 | 9.61 → 13.15 | 3.10× |
| 522 | QKVG | 43.26 → 38.08 | 45.35 → 40.33 | 5.63 | 14.72 | 10.31 → 13.92 | 2.74× |
| 522 | QKV | 37.44 → 35.63 | 39.57 → 37.56 | 5.63 | 12.66 | 9.86 → 13.47 | 2.79× |
| 550 | QKVG | 43.89 → 41.39 | 45.95 → 43.79 | 6.25 | 15.76 | 11.14 → 14.94 | 2.78× |
| 550 | QKV | 38.28 → 38.92 | 41.05 → 40.85 | 6.25 | 13.60 | 10.67 → 14.47 | 2.82× |
| 576 | QKVG | 44.39 → 37.92 | 46.47 → 39.76 | 6.86 | 16.75 | 11.94 → 15.92 | 2.37× |
| 576 | QKV | 38.26 → 34.45 | 40.09 → 36.35 | 6.86 | 14.48 | 11.44 → 15.42 | 2.36× |
| 640 | QKVG | 49.08 → 44.91 | 52.25 → 48.64 | 8.47 | 19.29 | 14.00 → 14.00 | 2.52× |
| 783 | QKVG | 72.43 → 66.89 | 75.89 → 69.93 | 12.67 | 25.44 | 21.85 → 21.85 | 2.75× |

**OpenDDE precision correction.** Following GH200 17646310,
use fp8TriHopper() for tinw90. Although the wide input kernel
can write BF16 planes, its internal products are E4M3. The prior
fix for toutw90 only covered the triangle output. The 1.22×
OpenDDE entry for 261 in the preceding scorecard and earlier
wide-model --no-fp8 timings that used tinw90 are mixed precision.
This correction affects 384- and 512-channel triangle inputs.
The FP8 path retains its existing scales.

CUPTI on OpenDDE at 261 found 1192 calls of tinw90RK in a
previous --no-fp8 profile. The revised probe rejects that log.
In the corrected profile it sees triInGemmK<384, __nv_bfloat16>
(566.37 ms, 1192 calls) and toutW90F16K<384>. Confidence alone
would not verify the dispatch.

For a 261-token 384-channel input, the fallback multiplies a
264²-row matrix in 545 tiles of 128 rows by 15 tiles of 128
columns, K=384. Its tensor floor is 138.41 µs. Count one FP16
plane read, five C² half weights and three 16-bit planes written
for 109.08 µs of HBM. The 15 input reads and 545 weight reads
from L2 cost 180.67 µs assuming no L1 reuse. The 475.14 µs
profile mean is 2.63× this estimate, with the same 2.07 µs
launch floor. This is a new target for a 16-bit kernel.

Whole folds on 5CAJ A with its deep alignment per copy, seed 0,
11 passes and five samples. 200 steps except 50 for RoseTTAFold3.
Chai-1 uses second order and its internal timer excludes ESM-2.
Two warm servers resident together, one ABBA warmup and three
timed rounds at 261 or two at 522. Medians in ms. The paired
saving is the median of adjacent A−B times. Control is 16aed774
with --no-fp8. For OpenDDE only, force AF3_TINW90=0 on the
control to get matching precision. The candidate runs with
--no-fp8 alone. The 261 AF3 and Chai-1 and 522 AF3 measurements
used an intermediate build that also allowed a 32-head dispatch
and preceded the wide-input correction. Their projections have
16 heads and their pair widths are 128 or 256.

| Model | Tokens | Diffusion | Whole fold | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|
| af3 | 261 | 570.85 → 564.25 | 1103.65 → 1098.75 | 4.90 | 6 / 6 |
| chai1 | 261 | 785.15 → 771.15 | 2279.65 → 2264.70 | 15.60 | 6 / 6 |
| af3 | 522 | 1096.50 → 1072.55 | 3343.30 → 3316.85 | 26.50 | 4 / 4 |
| boltz2 | 261 | 634.80 → 629.30 | 1799.40 → 1793.50 | 6.60 | 6 / 6 |
| rosettafold3 | 261 | 145.90 → 143.40 | 733.80 → 731.95 | 1.95 | 6 / 6 |
| openbind0 | 261 | 591.90 → 589.60 | 1138.55 → 1137.20 | 2.10 | 4 / 6 |
| boltz2 | 522 | 1210.45 → 1185.15 | 5185.50 → 5159.55 | 23.65 | 4 / 4 |
| chai1 | 522 | 1469.25 → 1458.40 | 7020.50 → 7007.10 | 10.45 | 4 / 4 |
| opendde | 261 | 943.80 → 937.80 | 3661.95 → 3653.60 | 6.85 | 6 / 6 |

Across these nine tests 46 of 48 pairs improved. A separate
OpenDDE run forcing the input fallback on both sides gave
3626.00 → 3616.40 ms, 7.30 ms paired. In the 512-channel
checks at 261 tokens, OpenDDE-v2 and IntelliFold-2 both ran
triInGemmK<512, __nv_bfloat16> and toutW90F16K<512>. The
input took 792.75 and 793.77 µs per call respectively, about
2.47× the L2 estimate of 321.19 µs for 20 column tiles
(246.06 µs tensor, 145.77 µs HBM).

All 2484 PDB and JSON comparisons in the timed runs including
warmups matched the first control for their input byte for byte.
Two profiled requests on the final build for each of the nine
model/length combinations gave 324 further identical files.
These comparisons use matched precision on both sides. The
AF3, EF2 and AF2 gates passed without baseline changes, along
with the C++ pin check and both precision probes.

### H100A, 2026-12-13, FP16 triangle input for OpenDDE on H100 PCIe

The fallback launches 15 CTAs for each 128 rows of the normalized
plane. Each loads the same rows to multiply by a different weight
tile. tinw90F16K keeps the rows in registers across all 15 products.
One producer streams the input followed by the weights through
two 96 KiB slots. Two consumer warpgroups each hold 64 rows and
accumulate in FP32. The 32 KiB remaining for output staging holds
two buffers per consumer. The packer lays out K contiguously and
reorders the final gate for vector stores. The BF16 planes and
FP16 gate use an independent store routine. No
change to LayerNorm, masking, contraction or precision.

Dispatch requires 384 channels, BF16 planes, the untransposed
layout, a multiple of eight padded tokens, 114 SMs and the
existing Hopper minimum. The E4M3 kernel retains priority when
enabled. No new knobs. The OpenDDE precision probe recognizes
both 16-bit input implementations and still rejects E4M3.

The first development version intermittently corrupted the first
half of a 128-row tile at 783. Added an async proxy fence before
recycling the input slot, warpgroup barriers before returning
slots to the producer and register fences around the products.
See af3/test_tinw90f16.cu for the repeated bitwise test of all
three outputs, padding included. It clears the destinations
before each call. 250 repetitions each with and without a mask
at 64, 129, 195, 261, 390, 522, 783 and 1044.

Standalone CUDA event medians in µs over nine batches of eight
calls. The bound takes the largest of the three columns below
and a 2.07 µs launch. For each 128-row tile count 128×384×1920
MACs at 371.6 TMAC/s and 15 weight tiles of 96 KiB from L2
at 114×78 GB/s. Count the normalized padded plane 15 times
from L2 for the fallback and once for the new kernel. The HBM
estimate reads one plane and 5×384² half weights at 1.949 TB/s
and writes three planes at 1.986 TB/s.

| Tokens | Tensor | HBM | L2 old → new | Time old → new | Time / bound |
|---:|---:|---:|---:|---:|---:|
| 195 | 79.49 | 62.92 | 103.73 → 55.36 | 232.65 → 147.00 | 2.24× → 1.85× |
| 256 | 130.03 | 102.61 | 169.81 → 90.57 | 378.99 → 237.68 | 2.23× → 1.83× |
| 261 | 138.41 | 109.08 | 180.67 → 96.40 | 403.19 → 245.38 | 2.23× → 1.77× |
| 390 | 305.01 | 239.58 | 398.24 → 212.43 | 1012.82 → 560.51 | 2.54× → 1.84× |
| 522 | 553.13 | 434.03 | 722.36 → 385.26 | 1909.02 → 997.75 | 2.64× → 1.80× |
| 783 | 1219.52 | 956.04 | 1592.63 → 849.40 | 4240.48 → 2121.76 | 2.66× → 1.74× |

The repeated test passed at -O2 and at the build's -O1 with
--split-compile 0, both using --use_fast_math. The standalone
timing build used -O1 without fast math. No operand narrowing.

Whole OpenDDE folds against 63bb732b, --no-fp8, seed 0. One
or two copies of 5CAJ A with its deep alignment per copy, 11
passes, 200 steps, five samples. Both servers resident, one
ABBA warmup and three timed ABBA rounds at 261 or two at 522.
Medians in ms. The saving is the median of paired differences.

| Model | Tokens | Trunk | Whole fold | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|
| opendde | 261 | 2532.00 → 2307.30 | 3656.20 → 3414.35 | 240.15 | 6 / 6 |
| opendde | 522 | 10316.80 → 9393.55 | 13161.90 → 12188.05 | 976.50 | 4 / 4 |

One warm profile per build at 261. Across 1192 calls the
projection took 568.37 → 317.37 ms, 477 → 266 µs per call,
2.64× → 1.92× the estimated limits. At 195 tokens on 1BRS
chains A and D without an MSA, four paired whole folds took
2218.8 → 2083.6 ms, all four faster.

One intermediate version factored out the stores from the
E4M3 path. This slowed the existing tinw90RK at 261 from
223.25 to 229.46 ms over 1192 calls (median of three warm
profiles). Restoring the original implementation gave 223.08 ms.
Default whole fold at 261 over six pairs was 2554.8 → 2548.3 ms.
Treat that as level. Only the 16-bit improvement is claimed.

All 988 PDB, JSON and ranking CSV comparisons across the four
ABBA tests matched their respective first controls byte for
byte. AF3, EF2, AF2, the C++ pin and both precision probes
passed without baseline changes.

### H100A, 2026-12-13, FP16 MSA pair-weighted averaging on 114 SMs

Adapted the MSA changes in H100 368845e8 to 311b945f. Kept our
own token-attention kernel, which was already present. Limited the
new path to the H100 PCIe shape tested here and used LF_TLS for
the packed weight cache and its cleanup registration.

The value and gate projections write FP16 directly in head order.
A group of four alignment rows shares one attention matrix.
For up to 320 tokens two warpgroups handle 128 output rows at a
time, then four handle 256 up to 640 tokens. Longer sequences
stream the values again for each 128-row tile. The output
projection adds directly to the FP32 MSA. Chai-1 can read the
original alignment before updating it in place. The intermediates
use two bytes per element in the chunk budget. The E4M3 path
retains its own dispatch.

The averaging kernel prefetches the next weight tile and waits
for outstanding products before reusing a buffer. It uses
wgmma_wait0 in the inner loop.
The FP16 gate is rounded after sigmoid and the weighted sum is
accumulated in FP32 before gating, so this path can change
coordinates. No INT8 or FP8 operation in the new kernels.

The standalone test af3/test_msapwa90f16.cu compares the packed
projection and averaging against a scalar reference using a
sparse value matrix, zero gate logits, exact binary fractions
and 33 alignment rows. Four repetitions at 16 lengths from 16
to 1400 matched every element, including 319/320/321 and
639/640/641. The independent reference uses original channel
indices and excludes padded positions.

Standalone CUDA event medians in µs over seven timed batches
of four calls, zero inputs. 371.6 TMAC/s FP16, 1.949/1.986 TB/s
HBM read/write, L2 reads 78 GB/s per SM across 114 SMs except
the single-CTA setup pack, launch 2.07 µs. Ratios divide by
the maximum. Pack counts three FP32 weight matrices read and
FP16 written, once per weight set. Softmax counts logits and
mask reads and padded weights written. Arithmetic outside tensor
cores is excluded. HBM assumes one pass per array. L2 includes
one weight read per persistent CTA in V/G and output, one
attention matrix per four alignment rows in PWA, and V reread
once per 128-row tile for streaming. Count padded tensor work,
including 64-wide K tiles and whole output tiles in PWA.

| Tokens | Rows | Kernel | Tensor | HBM | L2 | Time | Time / bound |
|---:|---:|---|---:|---:|---:|---:|---:|
| 261 | 7841 | pack | 0.00 | 0.15 | 2.52 | 51.42 | 20.40× |
| 261 | 7841 | softmax | 0.00 | 1.79 | 0.49 | 6.42 | 3.10× |
| 261 | 7841 | V/G | 221.26 | 1447.50 | 61.52 | 1977.14 | 1.37× |
| 261 | 7841 | PWA | 664.02 | 1725.04 | 557.02 | 2085.51 | 1.21× |
| 261 | 7841 | output | 110.63 | 1070.24 | 178.02 | 1225.82 | 1.15× |
| 261 | 7721 | pack | 0.00 | 0.15 | 2.52 | 51.28 | 20.34× |
| 261 | 7721 | softmax | 0.00 | 1.79 | 0.49 | 6.44 | 3.11× |
| 261 | 7721 | V/G | 217.87 | 1421.21 | 59.70 | 1911.75 | 1.35× |
| 261 | 7721 | PWA | 653.86 | 1698.65 | 548.49 | 2358.43 | 1.39× |
| 261 | 7721 | output | 108.94 | 1053.86 | 175.31 | 1209.46 | 1.15× |
| 261 | 1024 | pack | 0.00 | 0.15 | 2.52 | 51.25 | 20.33× |
| 261 | 1024 | softmax | 0.00 | 1.79 | 0.49 | 6.19 | 2.99× |
| 261 | 1024 | V/G | 28.90 | 188.52 | 9.37 | 256.78 | 1.36× |
| 261 | 1024 | PWA | 86.69 | 225.88 | 72.73 | 317.67 | 1.41× |
| 261 | 1024 | output | 14.45 | 139.78 | 24.34 | 170.28 | 1.22× |
| 261 | 1280 | pack | 0.00 | 0.30 | 5.04 | 99.66 | 19.77× |
| 261 | 1280 | softmax | 0.00 | 1.79 | 0.49 | 6.38 | 3.08× |
| 261 | 1280 | V/G | 72.24 | 279.55 | 20.92 | 361.53 | 1.29× |
| 261 | 1280 | PWA | 108.36 | 282.18 | 90.91 | 359.58 | 1.27× |
| 261 | 1280 | output | 36.12 | 261.69 | 40.15 | 369.62 | 1.41× |
| 522 | 7841 | pack | 0.00 | 0.15 | 2.52 | 51.37 | 20.38× |
| 522 | 7841 | softmax | 0.00 | 6.90 | 1.96 | 12.10 | 1.75× |
| 522 | 7841 | V/G | 398.26 | 2765.60 | 121.36 | 3920.35 | 1.42× |
| 522 | 7841 | PWA | 2390.48 | 3319.35 | 1556.67 | 6221.26 | 1.87× |
| 522 | 7841 | output | 199.13 | 2140.45 | 354.77 | 2516.77 | 1.18× |
| 783 | 7721 | pack | 0.00 | 0.15 | 2.52 | 51.14 | 20.29× |
| 783 | 7721 | softmax | 0.00 | 15.32 | 4.41 | 20.26 | 1.32× |
| 783 | 7721 | V/G | 566.46 | 4008.79 | 175.73 | 5472.34 | 1.37× |
| 783 | 7721 | PWA | 3966.78 | 4839.62 | 5200.84 | 8448.14 | 1.62× |
| 783 | 7721 | output | 283.23 | 3161.54 | 523.41 | 3592.57 | 1.14× |

The 1280-row case uses synthetic 128-channel MSA input. All
three affected models here use 64 channels and 8 heads of
width 32. AF3, OpenBind-0 and OpenDDE use width 8 per head
and serve as controls.

CUPTI totals in ms on served jobs after warmup. At 261 and
522 Chai-1 takes 2536 and 7485 µs per averaging call, 1.47×
and 2.26× the bounds above. At 783 Boltz-2 takes 11571 µs,
2.22× the streaming bound.

| Model | Tokens | Calls each | V/G | PWA | Output |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 33 | 66.53 | 83.68 | 40.84 |
| chai1 | 522 | 33 | 138.92 | 247.01 | 86.46 |
| boltz2 | 261 | 44 | 84.35 | 108.89 | 53.45 |
| boltz2 | 783 | 44 | 262.81 | 509.11 | 165.52 |
| rosettafold3 | 261 | 33 | 7.43 | 11.15 | 5.31 |

Two resident servers, 311b945f → candidate, --no-fp8,
5CAJ A with deep alignment repeated for longer lengths,
seed 0, 11 passes and five samples. 200 steps except 50 for
RoseTTAFold3. Chai-1 uses second order and excludes ESM-2.
Discard one ABBA warmup and time three ABBA blocks at 261,
two at 522 and one at 783. Each arm reproduced its own
warmup PDB and JSON files byte for byte. Paired savings
are medians of differences by occurrence within each arm.
The 783 timing has only two pairs.

| Model | Tokens | Trunk ms | Whole ms | Paired saving ms | Faster pairs |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 1434.20 → 1353.30 | 2265.45 → 2180.20 | 84.50 | 6 / 6 |
| boltz2 | 261 | 1119.05 → 1055.85 | 1809.55 → 1745.30 | 63.70 | 6 / 6 |
| af3 | 261 | 507.15 → 507.30 | 1133.05 → 1133.45 | 1.60 | 3 / 6 |
| rosettafold3 | 261 | 548.10 → 543.00 | 733.05 → 727.30 | 5.80 | 6 / 6 |
| openbind0 | 261 | 510.05 → 509.75 | 1137.55 → 1139.00 | -1.50 | 2 / 6 |
| opendde | 261 | 2307.40 → 2306.75 | 3414.25 → 3413.35 | 0.95 | 4 / 6 |
| chai1 | 522 | 5279.65 → 5173.35 | 6968.15 → 6864.60 | 103.55 | 4 / 4 |
| boltz2 | 522 | 3777.20 → 3723.40 | 5162.30 → 5104.80 | 57.00 | 4 / 4 |
| boltz2 | 783 | 8952.55 → 8842.15 | 11270.20 → 11162.10 | 108.10 | 2 / 2 |

Five-sample means. The first two metrics list main c55cb2a7,
311b945f and candidate in that order. Crystal Cα RMSD uses the
first chain against 5CAJ A. The last two columns compare the
candidate to each reference by fitting each chain separately
and by fitting the entire structure. All RMSDs in Å. Repeated
chains test scaling and give limited evidence about interfaces.

| Model | Tokens | pLDDT | Crystal RMSD | vs main chain / whole | vs 311b945f chain / whole |
|---|---:|---|---|---|---|
| chai1 | 261 | 93.942 / 93.936 / 93.934 | 1.7114 / 1.7118 / 1.7126 | 0.0085 / 0.0085 | 0.0085 / 0.0085 |
| boltz2 | 261 | 95.208 / 95.192 / 95.206 | 1.8091 / 1.8125 / 1.8008 | 0.0401 / 0.0401 | 0.0791 / 0.0791 |
| af3 | 261 | 95.214 / 95.228 / 95.228 | 1.996 / 1.999 / 1.999 | 0.016 / 0.016 | 0.0 / 0.0 |
| rosettafold3 | 261 | 87.422 / 87.452 / 87.442 | 1.7898 / 1.7924 / 1.7907 | 0.011 / 0.011 | 0.0142 / 0.0142 |
| openbind0 | 261 | 91.622 / 91.646 / 91.646 | 1.9796 / 1.9773 / 1.9773 | 0.0077 / 0.0077 | 0.0 / 0.0 |
| opendde | 261 | 96.35 / 96.348 / 96.348 | 1.926 / 1.9235 / 1.9235 | 0.0114 / 0.0114 | 0.0 / 0.0 |
| chai1 | 522 | 90.546 / 90.55 / 90.544 | 1.8518 / 1.8544 / 1.8537 | 0.023 / 0.0714 | 0.0188 / 0.0758 |
| boltz2 | 522 | 94.058 / 94.048 / 94.044 | 1.6009 / 1.6006 / 1.602 | 0.0378 / 0.1706 | 0.0371 / 0.1398 |
| boltz2 | 783 | 93.294 / 93.286 / 93.288 | 1.6365 / 1.6411 / 1.6348 | 0.0157 / 0.0763 | 0.0354 / 0.0831 |

5CAJ A plus ATP, 33 bonds, seeds 0–7, 311b945f → candidate.
Bond RMS errors in Å, top-ranked sample per seed and all
five samples per seed. The top-ranked mean increased by
0.00074 Å on RoseTTAFold3 and 0.00003 Å on Chai-1.

| Model | Top mean | Top max | All mean | All max | All pLDDT |
|---|---:|---:|---:|---:|---:|
| chai1 | 0.04476 → 0.04479 | 0.05471 → 0.05476 | 0.04299 → 0.04282 | 0.05471 → 0.05476 | 93.62000 → 93.61975 |
| boltz2 | 0.04790 → 0.04758 | 0.05158 → 0.05103 | 0.04952 → 0.04887 | 0.07850 → 0.05852 | 95.23725 → 95.24475 |
| af3 | 0.04884 → 0.04884 | 0.05315 → 0.05315 | 0.04776 → 0.04776 | 0.07060 → 0.07060 | 93.94175 → 93.94175 |
| rosettafold3 | 0.05499 → 0.05573 | 0.06440 → 0.06367 | 0.05984 → 0.06008 | 0.17889 → 0.17679 | 86.51250 → 86.50700 |
| openbind0 | 0.04931 → 0.04931 | 0.05361 → 0.05361 | 0.04914 → 0.04914 | 0.05978 → 0.05978 | 93.09525 → 93.09525 |
| opendde | 0.04930 → 0.04930 | 0.05565 → 0.05565 | 0.04730 → 0.04730 | 0.05686 → 0.05686 | 94.35475 → 94.35475 |

The final build reproduced all three affected models' 261-token
candidate outputs byte for byte. The C++ pin and AF3, EF2 and AF2
cold and served gates passed with unchanged baselines. OpenDDE
used both FP16 triangle kernels. The Chai-1 probe at 522 gave
90.54 without FP8 and 90.53 at default precision.

Additional Chai-1 precision check at 783 tokens, seed 0, five
samples. Mean pLDDT was 89.688 on main, 89.680 without FP8
and 89.664 at default precision. Against main the mean Cα RMSD
was 0.022 Å per chain and 0.198 Å whole without FP8, versus
0.296 Å and 1.978 Å at default precision. This is a local
repeated-chain check. The reported external cases remain unavailable.

### H100A, 2026-12-13, coalesced diffusion residuals across five samples

The 768-channel adaptive LayerNorm uses 96 threads per row. The
previous layout gave each thread eight consecutive channels. Each
of its two float4 residual loads used only half of each sector.
The new layout gives each warp two spans of 128 channels. A lane
reads four consecutive floats in each span. It writes the updated
residual and one or two FP16 outputs using the same layout.

To reproduce the original reduction, pair adjacent lanes first,
then combine the two spans. That accounts for the original
eight-channel groups and first XOR 16. The remaining four
shuffles use offsets 16, 8, 4 and 2 as adjacent lanes now hold
identical sums. The three warp sums are combined in order.
The five blocks for a token are adjacent in launch order, so
repeated gate and affine reads can hit the cache. An earlier
version shared the gate values explicitly within one 480-thread
CTA and took 9.34 versus 7.60 µs on a 261-token dual output
with buffers reused. Dropped that version.

Standalone CUDA events in µs, random data, 15 alternating batches
of 50 calls per arm. The reuse test repeats all buffers. The
rotating test cycles through eight sets of input, residual and
output buffers and 24 sets of conditioning columns. Raw dual uses
Chai-1's affine convention. Dual applies sigmoid to both scales.
The standalone kernels have no spills.

For R = 5 × tokens × 768 and B outputs, count (4 + 2B)R bytes
of residual and update reads and 6BR/5 bytes of shared conditioning
reads from HBM at 1.949 TB/s. Writes are (4 + 2B)R at 1.986 TB/s.
L2 reads count the conditioning five times at 78 GB/s per SM
across 114 SMs. No tensor MACs. The ratio uses the rotating time
and the largest of the two traffic estimates and a 2.07 µs
launch. Reuse times can beat the streaming estimate.

| Tokens | Form | L2 | HBM | Reuse | Rotating | New / bound |
|---:|---|---:|---:|---:|---:|---:|
| 195 | single | 1.01 | 5.03 | 4.96 → 4.67 | 8.74 → 8.69 | 1.73× |
| 195 | raw dual | 1.68 | 7.01 | 6.69 → 5.46 | 10.97 → 10.74 | 1.53× |
| 195 | dual | 1.68 | 7.01 | 6.79 → 5.66 | 11.03 → 10.79 | 1.54× |
| 261 | single | 1.35 | 6.73 | 5.51 → 5.33 | 10.51 → 10.54 | 1.57× |
| 261 | raw dual | 2.25 | 9.39 | 7.62 → 6.42 | 13.35 → 13.20 | 1.41× |
| 261 | dual | 2.25 | 9.39 | 7.81 → 6.51 | 13.44 → 13.23 | 1.41× |
| 390 | single | 2.02 | 10.06 | 7.37 → 6.82 | 14.13 → 13.82 | 1.37× |
| 390 | raw dual | 3.37 | 14.02 | 9.71 → 8.57 | 19.40 → 18.77 | 1.34× |
| 390 | dual | 3.37 | 14.02 | 9.74 → 8.68 | 19.44 → 18.88 | 1.35× |
| 522 | single | 2.71 | 13.46 | 8.45 → 8.33 | 18.39 → 18.08 | 1.34× |
| 522 | raw dual | 4.51 | 18.77 | 12.11 → 10.10 | 25.19 → 24.41 | 1.30× |
| 522 | dual | 4.51 | 18.77 | 12.21 → 10.24 | 25.18 → 24.54 | 1.31× |
| 783 | single | 4.06 | 20.19 | 11.22 → 10.62 | 26.75 → 26.22 | 1.30× |
| 783 | raw dual | 6.76 | 28.16 | 24.87 → 23.30 | 37.42 → 35.02 | 1.24× |
| 783 | dual | 6.76 | 28.16 | 25.05 → 23.43 | 37.43 → 35.10 | 1.25× |
| 1044 | single | 5.41 | 26.92 | 17.85 → 17.31 | 34.99 → 33.78 | 1.25× |
| 1044 | raw dual | 9.02 | 37.54 | 45.59 → 40.74 | 50.59 → 45.65 | 1.22× |
| 1044 | dual | 9.02 | 37.54 | 45.57 → 40.92 | 50.66 → 45.76 | 1.22× |

Stress check against the prior kernel. For 195, 196, 255, 256,
257, 261, 319, 451, 522, 783, 1044 and 1399 tokens, all three
forms matched byte for byte after each of twelve successive
updates. This covers the FP32 residual and all FP16 outputs.

CUPTI mean call times in µs. Old includes the first normalization
of each step. New covers only the calls with a residual update.
The first normalization still runs in the old kernel and is below
the profile cutoff in the candidate. The call populations differ,
so use the unprofiled folds below to measure the saving.

| Model | Tokens | Old calls | Old µs | New calls | New µs |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 6368 | 8.95 | 5970 | 8.24 |
| chai1 | 522 | 6368 | 16.91 | 5970 | 15.20 |
| af3 | 261 | 9600 | 6.20 | 9400 | 5.51 |
| af3 | 522 | 9600 | 12.49 | 9400 | 11.70 |
| rosettafold3 | 261 | 1200 | 9.55 | 1150 | 8.69 |
| boltz2 | 261 | 9600 | 6.21 | 9400 | 5.39 |
| openbind0 | 261 | 9600 | 6.23 | 9400 | 5.53 |
| opendde | 261 | 9600 | 11.96 | 9400 | 11.06 |

Two resident servers, e80f5dee → candidate, --no-fp8. The dispatch
requires 114 SMs, five samples, a 768-channel FP16 input and output,
a residual update and 195 to 65535 tokens. A single-sample or split
token call stays on its original path. No setting or baseline changed.

5CAJ A and its deep alignment per copy, seed 0, 11 passes including
the initial pass, 200 steps except 50 for RoseTTAFold3. Chai-1 uses
second order and its time excludes ESM-2. Discard one ABBA warmup
then time four ABBA rounds at 261, two at 522 and one at 783.
Times below are medians. Pair by occurrence within each arm.
The 783 timing has only two pairs. Compare every PDB and confidence
JSON with the first control warmup including the other warmup jobs.

| Model | Tokens | Diffusion ms | Whole ms | Paired saving ms | Faster pairs | Files identical |
|---|---:|---:|---:|---:|---:|---:|
| chai1 | 261 | 767.20 → 761.90 | 2177.10 → 2174.20 | 4.70 | 8 / 8 | 342 |
| af3 | 261 | 583.30 → 578.50 | 1127.80 → 1124.05 | 3.70 | 8 / 8 | 342 |
| rosettafold3 | 261 | 144.00 → 143.10 | 727.55 → 726.10 | 1.90 | 6 / 8 | 342 |
| boltz2 | 261 | 641.20 → 632.05 | 1748.75 → 1738.25 | 10.00 | 8 / 8 | 342 |
| openbind0 | 261 | 590.10 → 586.75 | 1138.45 → 1134.75 | 3.00 | 8 / 8 | 342 |
| opendde | 261 | 939.40 → 930.55 | 3418.80 → 3412.05 | 8.00 | 8 / 8 | 342 |
| chai1 | 522 | 1460.50 → 1452.80 | 6872.60 → 6861.65 | 9.85 | 4 / 4 | 198 |
| af3 | 522 | 1075.35 → 1065.80 | 3321.80 → 3315.00 | 5.75 | 4 / 4 | 198 |
| rosettafold3 | 522 | 277.50 → 277.05 | 2633.15 → 2630.85 | 4.10 | 3 / 4 | 198 |
| boltz2 | 522 | 1185.05 → 1174.10 | 5099.30 → 5087.00 | 9.45 | 3 / 4 | 198 |
| chai1 | 783 | 2265.35 → 2249.05 | 15118.20 → 15099.20 | 19.00 | 2 / 2 | 126 |

For 5CAJ A with ATP, seeds 0–7 and five samples per seed, all
PDB and JSON files matched the saved 19a53410 candidate outputs.
All 33 ATP bonds were checked on each structure. Mean / maximum
bond RMS error in Å across all 40 samples per model.

| Model | Mean | Maximum |
|---|---:|---:|
| chai1 | 0.04282 | 0.05476 |
| boltz2 | 0.04887 | 0.05852 |
| af3 | 0.04776 | 0.07060 |
| rosettafold3 | 0.06008 | 0.17679 |
| openbind0 | 0.04914 | 0.05978 |
| opendde | 0.04730 | 0.05686 |

C++ pin, cold and served AF3, EF2 and AF2 gates passed. The
522-token Chai-1 probe gave mean pLDDT 90.54 without FP8 and
90.53 at default precision. The OpenDDE no-FP8 probe confirmed
both FP16 triangle kernels.

### H100A, 2026-12-13, share Chai-1 grid attention keys across queries

The previous FP16 D64 path used two warpgroups on different grid
rows at the same query tile. It loaded a shared bias tile and
separate K/V tiles. At 522 tokens each row has nine query tiles.
Now three warpgroups process adjacent query tiles on one row.
They load three bias tiles but share K and V. This reduces the
number of K/V reads per row from nine to three. Each stage still
takes 40 KiB. A single query and gate buffer leaves room for three
stages. The arithmetic within a query and the key order are unchanged.

Schedule the heads of a row together in the work queue to keep nearby
QKVG addresses active at the same time. At 522 on random inputs,
31 interleaved calls per arm, query sharing alone took 862 → 775 µs.
Changing just the order took 864 → 843 µs, both together 857 → 721 µs.
At 261 the triple has one completely unused query tile. Changing
the order alone took 181 → 169 µs vs 183 → 174 µs for both changes.

Use triples from six query tiles, except when rounding up adds two
tiles below twelve. Other eligible shapes only change the order.
Require 114 SMs, four 64-wide heads, FP16 inputs, BF16 output,
at least 193 tokens and 96 rows. AF3_FL_GROUP64=0 disables both.
The standalone comparison against 6852b4d9 matched every element at
22 full grids from 192 to 1044 and nine partial grids up to 1400.
At 783 the 669-row and 114-row chunks took 2468 → 2119 µs and
388 → 339 µs respectively, medians of 41 interleaved calls.

Chai-1 with --no-fp8 and second order. 11 passes, 200 steps and
five samples, excluding ESM-2. 5CAJ A with its alignment per copy,
seed 0. The separate 315-token control uses 1TIM A with 6MRR A
without an alignment. Warm both servers with ABBA then repeat ABBA
for timing. Pair by occurrence within each build. Compare PDBs
and confidence JSON files with the first control warmup. Times in ms.

| Model | Tokens | Trunk median | Fold median | Paired saving | Wins | File matches |
|---|---:|---:|---:|---:|---:|---:|
| chai1 | 261 | 1357.40 → 1346.10 | 2186.75 → 2172.05 | 11.75 | 8 / 8 | 342 |
| chai1 | 315 | 1429.70 → 1415.85 | 2365.95 → 2349.80 | 15.00 | 4 / 4 | 198 |
| chai1 | 522 | 5178.80 → 4948.75 | 6867.05 → 6629.50 | 237.75 | 6 / 6 | 270 |
| chai1 | 783 | 12304.05 → 11905.15 | 15100.05 → 14685.50 | 414.75 | 4 / 4 | 198 |

Per grid attention in µs. FP16 at 371.6 TMAC/s with padded query
tiles and 16 final keys for the short tile. Count 64 channels
for scores, 64 for values and eight for the sum. HBM reads QKVG
and bias once at 1.949 TB/s and writes BF16 at 1.986 TB/s.
L2 reads use 78 GB/s per SM across 114 SMs. Count Q and gate once,
K/V once per query group and bias once per row group, live elements
only. The ratio uses the largest of these bounds and a 2.07 µs
launch per chunk. CUPTI time sums chunks for the same grid.

| Tokens | Build | Calls | Tensor | HBM | L2 | Time | Time / floor |
|---:|---|---:|---:|---:|---:|---:|---:|
| 261 | base | 1184 | 33.38 | 89.42 | 55.10 | 221.44 | 2.48× |
| 261 | new | 1184 | 33.38 | 89.42 | 55.10 | 213.89 | 2.39× |
| 522 | base | 1184 | 232.41 | 357.69 | 377.78 | 1178.72 | 3.12× |
| 522 | new | 1184 | 232.41 | 357.69 | 253.48 | 961.98 | 2.69× |
| 783 | base | 2368 | 748.65 | 804.80 | 1204.67 | 3511.80 | 2.92× |
| 783 | new | 2368 | 862.72 | 804.80 | 855.51 | 3116.98 | 3.61× |

783 uses two chunks, hence 2368 launches across 1184 grids.
The triple executes 15 query tiles for 13 useful ones. K/V
traffic falls from 13 reads to five. Bias traffic roughly doubles.

Five-sample averages against main c55cb2a7. Crystal RMSD uses
the first chain against 5CAJ A. The other RMSDs compare each
sample to the corresponding prediction on main, fitting the
chains separately and then the whole complex. All in Å.

| Tokens | pLDDT main → new | Crystal RMSD main → new | Chain | Whole |
|---:|---:|---:|---:|---:|
| 261 | 93.942 → 93.934 | 1.7114 → 1.7126 | 0.0085 | 0.0085 |
| 522 | 90.546 → 90.544 | 1.8518 → 1.8537 | 0.0230 | 0.0714 |
| 783 | 89.688 → 89.680 | 1.8070 → 1.8060 | 0.0218 | 0.1980 |

C++ pin, cold and served AF3, EF2 and AF2 gates passed without
baseline changes. The five-sample 522-token check gave pLDDT
90.54 without FP8 and 90.53 with default precision.
For 5CAJ A with ATP, eight seeds, five samples each, all files
matched. Across the 40 samples mean and maximum bond RMS errors
over 33 bonds were unchanged at 0.04282 and 0.05476 Å.

### H100A, 2026-12-13, separate FP8 results for attention and OpenDDE

The following numbers use the default FP8 path. The no-FP8
scorecard is unchanged. 5CAJ A and its alignment per copy,
11 passes, 200 steps, five samples. H100 PCIe.

Adapted H100 31d1f951 for 32-wide attention with resident bias.
Use the 16-key final product for 1–16 live keys on the long
path up to 832 tokens. This covers the existing half and E4M3
output kernels. At 522, compare to f0743834 with one warmup
ABBA and two timed ABBA rounds. All four pairs per model won
and the 198 file comparisons per model were byte-identical.
All times in ms except the last column in µs per call.

| Model | Trunk median | Whole median | Paired saving | Flash µs |
|---|---:|---:|---:|---:|
| AF3 | 1950.95 → 1912.40 | 3022.15 → 2979.60 | 41.70 | 583.84 → 543.95 |
| Boltz-2 | 3085.75 → 3042.60 | 4289.10 → 4246.35 | 43.00 | 596.80 → 558.55 |

Bounds per grid in µs. Four heads and 524 padded rows. For each
of 576 queries count 576 → 528 keys with 32 FP8 MACs at
703.3 TMAC/s and 40 half MACs at 371.6 TMAC/s. Tensor floor
106.50 → 97.62. HBM at 1.949/1.986 TB/s reads Q, K, V and bias
once and writes half output in 107.82. L2 reads K/V nine times
and bias once per block across 108 SMs at 78 GB/s each, 116.87.
Launch 2.07. Against the L2 bound AF3 took 5.00× → 4.65× over
1184 calls, Boltz-2 5.11× → 4.78× over 1576.

Adapted GH200 0cbd4bb0's BF16 down projection for the 384-wide
OpenDDE pair transition. Leave triangle scaling as before. The
widening still uses FP8. AF3_GLU90_DOWN8=1 restores the old path.
Mean over ten samples, seeds 0 and 1. The candidate matched the
isolated AF3_GLU90_DOWN8=0 test byte for byte at both lengths.
RMSDs in Å compare to the same sample with FP8 disabled. Whole
times use one warm fold per build and are indicative only.

| Tokens | pLDDT old → new | No FP8 | Per-chain RMSD | Whole RMSD | Fold ms old → new |
|---:|---:|---:|---:|---:|---:|
| 522 | 91.219 → 91.386 | 91.520 | 0.139 → 0.106 | 3.19 → 1.58 | 9046 → 9399.5 |
| 783 | 89.406 → 89.580 | 89.776 | 0.357 → 0.279 | 5.48 → 9.32 | 22685.8 → 23213.5 |

First-chain Cα RMSD against 5CAJ A improved from 1.9007 to
1.8847 and 1.8655 to 1.8157 Å. The copies' relative placement
moved farther from the 16-bit control at 783. These homomers
give limited evidence about interfaces. Across 40 samples of
5CAJ A plus ATP, eight seeds, mean bond RMS error over 33 bonds
moved 0.04998 → 0.05085 Å and maximum 0.05990 → 0.05935 Å.
Mean pLDDT moved 94.214 → 94.304.

OpenDDE at 522. The 12-head gated flash kernel took 1782.63 →
1747.67 µs over 1144 calls. Tensor, HBM and L2 floors after the
change are 292.86, 324.47 and 361.15 µs, giving 4.84× the bound.
The transition widening took 982.55 → 972.90 µs across 580 calls.
For 64 rows per tile and 256 output columns, 384 contraction
channels and 12 tiles across the hidden width, tensor and L2
floors are 457 and 706 µs. HBM rises from 264 to 475 µs with
the wider stores. Both take about 1.39× the L2 bound. The BF16
down projection averaged 740 µs for 576 main calls, 1.15× the
642 µs read, residual and write floor. Tensor time is 433 µs.
The previous FP8 down calls share a profiler entry with grid
output, so the trace gives no isolated old time.

The C++ pin and AF3, EF2 and AF2 cold and served gates passed
with unchanged baselines.

### H100A, 2026-12-13, FP8 output for single-item token attention

Adapted GH200 cb21237d to the 114-SM schedule from e5ff1fed.
Use the same E4M3 conversion at scale 2 and the same arithmetic.
A block owns one 64-query tile, so the launch grid covers all
items. At 261, four blocks per SM fit the 400 tiles in one wave.
At 522, three blocks per SM run nine query tiles per head and
sample in three waves. Here each query tile loads its own K/V.
The old 522 grid shared K/V between two tiles per block.
The FP16 launch and the dispatch outside 193–384 and 513–576
tokens are unchanged.

Warmed CUPTI time in µs per call. QK and PV count 2 × 80 × 48 × n²
half MACs at 371.6 TMAC/s. HBM reads Q, K, V, the learned gate
when present and one copy of the bias at 1.949 TB/s, and writes
one byte per output at 1.986 TB/s. L2 counts K/V per query tile
and bias per sample at 78 GB/s per SM. Launch costs 2.07 µs.
Use the maximum of the four floors. AF3 has 4,800 calls and
Chai-1 has 6,368 with an implicit gate.

| Model | Tokens | Tensor | HBM | L2 | Time | Time / floor |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 261 | 1.41 | 5.74 | 3.93 | 19.25 → 17.80 | 3.10× |
| AF3 | 522 | 5.63 | 13.71 | 13.92 | 50.06 → 45.35 | 3.26× |
| Chai-1 | 261 | 1.41 | 4.71 | 3.71 | 19.81 | 4.21× |
| Chai-1 | 522 | 5.63 | 11.65 | 13.47 | 49.24 | 3.66× |

Warm ABBA comparisons with 0828a714, 5CAJ A with its deep
alignment repeated per chain, 11 passes, five samples, 200
steps except 50 for RoseTTAFold3. Chai-1 uses second order
and excludes ESM. Times in ms. The final column counts
byte-identical PDB and confidence file comparisons to the
first warmup. The paired median can differ from the difference
of medians. OpenDDE diffusion at 261 was essentially flat.
The two --no-fp8 rows are unchanged-path controls.

| Model | Tokens and precision | Diffusion | Whole fold | Paired saving | Wins | Files |
|---|---|---:|---:|---:|---:|---:|
| af3 | 261 default | 497.75 → 491.00 | 998.60 → 991.55 | 6.95 | 6 / 6 | 270 |
| af3 | 522 default | 941.55 → 922.75 | 2980.75 → 2961.80 | 19.15 | 6 / 6 | 270 |
| af3 | 261 --no-fp8 | 574.40 → 576.50 | 1125.55 → 1122.65 | -3.95 | 1 / 4 | 198 |
| af3 | 522 --no-fp8 | 1068.50 → 1067.25 | 3315.85 → 3315.95 | -1.20 | 2 / 4 | 198 |
| chai1 | 261 default | 620.30 → 612.60 | 1627.55 → 1620.90 | 8.15 | 4 / 4 | 198 |
| boltz2 | 261 default | 541.65 → 537.30 | 1422.10 → 1414.95 | 7.55 | 4 / 4 | 198 |
| openbind0 | 261 default | 494.45 → 490.20 | 993.25 → 989.70 | 3.70 | 4 / 4 | 198 |
| rosettafold3 | 261 default | 121.85 → 120.45 | 654.10 → 652.55 | 1.20 | 3 / 4 | 198 |
| opendde | 261 default | 795.45 → 795.30 | 2623.40 → 2618.30 | 4.75 | 3 / 4 | 198 |
| chai1 | 522 default | 1262.50 → 1246.50 | 5075.70 → 5060.90 | 14.80 | 4 / 4 | 198 |

ATP on aligned 5CAJ A over seeds 0–7, five samples each.
All 144 PDB and confidence files matched byte for byte. Across
40 predictions, mean RMS error over 33 ligand bonds was
0.04835 Å and maximum 0.05507 Å in both builds. Mean pLDDT
was 93.893. This checks equivalence to the prior schedule.
No scale or precision change. Saturation was not instrumented.
The C++ pin check and cold and served AF3, EF2 and AF2 gates
passed with exit code zero. No references changed.

### H100A, 2026-12-13, Chai-1 on the shared triangle edge tiles

Adapted the edge changes in H100 7d46fa4f. Chai-1 with
--no-fp8 uses the BF16 projection with an 8 × 16 final tile
when this saves a wave on 114 SMs. The padded leading
dimension at 522 and 783 is 528 and 784. On the default
path the leading dimensions are 544 and 800, so these two
lengths stay on the original FP8 kernel. The FP8 buffer can
alias grid attention storage. The new edge layout is allowed
there only when it covers every padded column.

5CAJ A and deep alignment per copy, --recycles=11, second
order, five samples, 200 steps, without ESM. Warm ABBA against
139b2f73. Times in ms. Final column counts byte-identical PDB
and confidence files checked against the first warmup.
The 783 default candidate ran 0.07% slower by whole-fold median.
No default improvement claimed. See dev/ef2.md for kernel bounds.

| Model | Tokens | Precision | Trunk | Whole fold | Paired saving | Wins | Files |
|---|---:|---|---:|---:|---:|---:|---:|
| chai1 | 522 | --no-fp8 | 4934.45 → 4911.00 | 6611.80 → 6586.10 | 24.75 | 6 / 6 | 270 |
| chai1 | 522 | default | 3624.05 → 3624.35 | 5065.50 → 5064.60 | 3.05 | 3 / 6 | 270 |
| chai1 | 783 | --no-fp8 | 11897.10 → 11847.85 | 14675.95 → 14628.95 | 46.80 | 4 / 4 | 198 |
| chai1 | 783 | default | 8604.05 → 8616.10 | 11038.15 → 11046.25 | -13.95 | 1 / 4 | 198 |

### H100 PCIe, Chai-1 grid projection in 16-bit arithmetic

Adapted the Hopper path from H100 9daf372b. At 140,000 or more
pair rows, keep the 256-channel pair normalization on chip for both
the projection and head bias. Gather the transposed input in the
same kernel. The FP8 gate layout requires the FP8 path.

The 1,024-column probe reads 512 bytes and writes 2,056 bytes per
row. At 1.949 TB/s read and 1.986 TB/s write, the cold memory
floor is 354 / 796 µs for 522 / 783 tokens. Tensor work at 371.6
TMAC/s takes at least 204 / 460 µs, L2 traffic 82 / 185 µs and
launch 2.07 µs. Prefetching the next two fragments during reduction
gave 1,244 / 1,226 / 1,242 µs with unroll 1 / 2 / 4 on 783 normal
rows. All three used 168 registers without spills. Kept unroll 2.

| Tokens | Layout | Before prefetch (µs) | After (µs) | Times memory floor |
|---:|---|---:|---:|---:|
| 522 | normal | 532.96 | 525.73 | 1.49× |
| 522 | transposed | 564.70 | 562.19 | 1.59× |
| 783 | normal | 1272.80 | 1230.27 | 1.55× |
| 783 | transposed | 1291.98 | 1266.84 | 1.59× |

Warm server comparison against the previous split projection on
5CAJ A with its MSA repeated twice or three times. Eleven passes,
second order, five samples, 200 steps, ESM excluded. Dropped the
first ABBA round at each length and precision. Times in ms. Wins
count positive whole-fold differences within matched pairs.
The 16-bit fusion changes rounding. Against main c55cb2a7, all five
samples for each of 12 seeds passed the seed-spread test as a group
at 261 and 522 (p = 0.438 and 0.503, per-chain p = 0.457 at 522).
The mean pLDDT change rounded to zero at both lengths.

| Tokens | Precision | Trunk | Whole fold | Paired saving | Wins |
|---:|---|---:|---:|---:|---:|
| 522 | --no-fp8 | 4915.80 → 4869.65 | 6593.35 → 6544.15 | 49.45 | 6 / 6 |
| 783 | --no-fp8 | 11854.15 → 11762.55 | 14632.55 → 14535.75 | 98.45 | 4 / 4 |
| 522 | default | 3610.70 → 3611.10 | 5047.25 → 5049.25 | 0.75 | 3 / 6 |
| 783 | default | 8603.85 → 8608.35 | 11042.30 → 11039.85 | 1.45 | 3 / 4 |

The default path stayed byte-identical across arms for the PDB and
confidence files. No default speedup claimed. With LF_E8_SAT=1 on
an instrumented build, no audited FP8 operand ran with --no-fp8 at
261 or 522. The AF3 gate and C++ pin check passed.

### H100A, 2026-12-13, gated FP8 grid attention for Chai-1

At 522 tokens the previous grid attention took 1067.87 ms across
1184 launches, 30% of the 3548.9 ms trunk. The two-row schedule
shares a bias tile. The new schedule uses three query tiles of
one row and shares the key and value tiles. It retains two sets
of Q and gate buffers, which fit with four pipeline stages because
the queries and gates are E4M3. The values stay FP16. All queries
still visit every key in the original order.

Standalone medians in µs on synthetic full grids with four heads
and 64 channels. Interleave 31 calls per arm. Each column has
its own control. All output bytes matched.

| Tokens | Three queries | Also group heads by row | Three stages instead of four | Two queries, four stages | Two queries, two stages, two blocks per SM |
|---:|---:|---:|---:|---:|---:|
| 261 | 133 → 143 | 132 → 123 | 133 → 126 | 133 → 149 | 133 → 137 |
| 390 | 337 → 362 | 337 → 337 | 336 → 341 | 336 → 360 | 339 → 318 |
| 522 | 707 → 620 | 691 → 561 | 694 → 562 | 695 → 731 | 710 → 649 |
| 640 | 1222 → 1149 | 1115 → 1051 | 1235 → 1179 | 1110 → 1070 | 1112 → 931 |
| 783 | 2233 → 2074 | 2313 → 2095 | 2167 → 2007 | 2131 → 2267 | 2274 → 1984 |

The two-block schedule spills 24–36 bytes per thread. It wins
at 640 where triples round ten query tiles up to twelve, but
loses at 261 and 522. Keep the four-stage triple with adjacent
heads on 114 SMs for four heads, at least 96 rows and at least
five query tiles, except seven. AF3_FL_GROUP64=0 disables this
and the earlier FP16 schedule.

Lower bounds per whole grid in µs. Count padded query tiles and
a 16-key final product, 64 E4M3 MACs at 703.3 TMAC/s then 72 FP16
MACs at 371.6 TMAC/s per score. HBM reads live QKVG and bias once
and writes one byte per output channel. L2 reads K/V per query
group and bias per row group, except the resident bias at 261.
Use 1.949 and 1.986 TB/s HBM read and write and 114 × 78 GB/s L2.

| Tokens | Tensor old → new | HBM | L2 old → new | Floor old → new |
|---:|---:|---:|---:|---:|
| 261 | 25.88 → 31.05 | 53.80 | 33.85 → 31.69 | 53.80 → 53.80 |
| 522 | 180.83 → 180.83 | 215.20 | 291.48 → 214.26 | 291.48 → 215.20 |
| 783 | 581.75 → 671.25 | 484.19 | 939.90 → 731.96 | 939.90 → 731.96 |

Compiled the integrated dispatch with fast math against 21e9e65c.
All 33 standalone comparisons matched byte for byte, including
113-row windows from 256 through 1400 tokens. At 522 the full
grid took 709 → 569 µs (2.43× → 2.64× its respective floor).
At 783 the 669- and 114-row windows together took 2419 → 2181 µs
(2.57× → 2.98×). Medians of 51 interleaved calls per arm.

Separately, Chai-1 now defaults to AF3_GRID_OUT8_SC=4. The
original scale 8 hit the E4M3 ceiling 81 and 55 times at 261
and 522 tokens for seed 42. A ceiling hit can include an in-range
value rounded up. With 4, LF_E8_SAT=1 on the instrumented build
before the schedule change saw zero hits at all eight monitored
sites at 261 and 522 (seed 42) and 783, 1044 and 1305 (seed 0).
Same result across seeds 0–7 for the 522 case with GOL added.
For those 40 samples the ligand bond RMS error across five bonds
was 0.03094 → 0.03097 Å on average and 0.06180 → 0.06298 Å
at worst. Mean pLDDT was 91.951 → 91.941. These fixtures do
not reproduce the external long-input confidence report.

The integrated default passed dev/seedspread.py against main
c55cb2a7 on 5CAJ A with its deep alignment per copy, seeds 1–12
and five samples each. Anchor seed 42. At 261 and 522, p = 0.314
and 0.269, with 0.257 per chain at 522. Mean pLDDT changes were
−0.02 and −0.11. All 120 sample PDBs matched the previous
schedule with AF3_GRID_OUT8_SC=4 byte for byte.

At 522 CUPTI recorded 862.69 ms over 1184 calls, 729 µs each
versus 902 µs before (3.39× and 3.09× their respective floors).
The reduction accounts for 205 ms of the paired fold saving.

Chai-1 warm forward ms excluding ESM. Same 5CAJ inputs, seed 0,
11 passes, second order, 200 steps and five samples. Warm two
servers in ABBA order then repeat ABBA twice (once for --no-fp8).
The control uses 21e9e65c with AF3_GRID_OUT8_SC=4. All PDBs
and confidence JSON files matched the first control job.

| Tokens | Mode | Trunk median | Fold median | Paired saving |
|---:|---|---:|---:|---:|
| 261 | default | 966.40 → 963.15 | 1636.30 → 1632.50 | 3.95 |
| 522 | default | 3580.25 → 3376.80 | 5004.70 → 4788.10 | 215.95 |
| 783 | default | 8624.70 → 8351.45 | 11059.00 → 10772.75 | 286.90 |
| 522 | --no-fp8 | 4873.00 → 4871.60 | 6548.35 → 6545.10 | 3.25 |

### H100A, 2026-12-13, packed running maxima for grid attention

At 522 the 32-channel attention took 4.65× its L2 bound on
AF3 and 4.78× on Boltz-2. First tried overlapping the next
score product with the current value product. The compiler
serialized the cross-iteration schedule (C7518). At 522 the
standalone full grid took 460 → 476 µs. Issuing the next score
after the value product within a pair of tiles took 461 → 465.
Two scores together took 459 → 490. Moving the second score
ahead of the first softmax took 459 → 488. The L2 floor was
117 µs. At 783 the best paired schedule took 1433 → 1430 µs
against a 388 µs floor. All outputs matched the control.

The retained change moves the check for a new maximum before
the conversion to float. Compare each pair of half scores with
the running maximum plus eight, rounded **down** to half. A
half score is strictly above that number exactly when it is
above the float threshold. A separate GPU check exhausted all
63,488 finite half starting values. The rounded threshold and
its next larger half bracketed the float threshold in every
case. Round-to-nearest gave a different answer in 17,915 cases.

Keep the two rows in one half2 for the warp reduction. The
previous code already rounded each running maximum to half.
Reload it from the half2 used for subtraction, avoiding two
extra live floats. The exponent and accumulator rescale still
use float. The first version kept both float maxima live and
spilled 36 bytes per thread with gating. Recomputing the
thresholds eliminated spills but reduced the benefit on
ungated attention. Initializing the maxima once and widening
them inside the update removed spills on both variants.

For a new variant use the following from the repository root.
The cubin took 0.6 seconds per specialization here. Each command
checks the full output of a synthetic square grid. FLASH_STRESS
raises the bias across key tiles to exercise repeated rescaling.

```bash
python3 dev/probes/tri90.py flash8 --against fe9927ce --lengths 261 390 522 783 --check
FLASH_STRESS=1 python3 dev/probes/tri90.py flash8-gated --against fe9927ce --lengths 261 390 522 783 --check
```

All 92 comparisons matched across 23 lengths from 193 to 784,
two bias patterns and two output types. The probe fixes four
heads and 13 slots for resident bias. It does not model host
dispatch, which uses eight slots at shorter lengths and can
also pair query tiles. See the 522 bounds above. For gated
output add one byte per channel for the gate and subtract one
from the output. L2 reads the gate once.

| 522 tokens, µs | Control | Packed | Tensor | HBM | L2 | Packed / floor |
|---|---:|---:|---:|---:|---:|---:|
| Half output | 411.15 | 391.08 | 97.6 | 107.8 | 116.9 | 3.35× |
| Gated E4M3 | 432.84 | 405.92 | 97.6 | 108.2 | 121.0 | 3.35× |
| Half, rising bias | 476.07 | 457.26 | 97.6 | 107.8 | 116.9 | 3.91× |
| Gated, rising bias | 486.59 | 467.12 | 97.6 | 108.2 | 121.0 | 3.86× |

Final AF3 lineage folds against fe9927ce. One 522-token complex
per call, 5CAJ A twice with its deep alignment per copy, seed 0,
11 passes and five samples. RoseTTAFold3 ran 50 steps and the
others 200. Warm both servers with ABBA and repeat ABBA twice.
Pair the first timed A with the first timed B and so on. Times
in ms. All 990 comparisons of PDB and confidence JSON files
matched the first control warmup.

| Model | Trunk median | Forward median | Paired saving | Wins |
|---|---:|---:|---:|---:|
| AF3 | 1881.20 → 1865.85 | 2912.60 → 2898.85 | 11.30 | 4 / 4 |
| Boltz-2 | 3016.80 → 2994.25 | 4194.35 → 4171.55 | 19.60 | 4 / 4 |
| OpenDDE | 6963.40 → 6892.50 | 9413.35 → 9340.00 | 70.40 | 4 / 4 |
| OpenBind-0 | 1915.05 → 1899.25 | 2963.55 → 2948.35 | 15.60 | 4 / 4 |
| RoseTTAFold3 | 2024.20 → 2007.30 | 2399.55 → 2384.90 | 15.35 | 4 / 4 |

The packed reduction requires the existing 32-wide Q8/K8
resident single-query path with a short last tile. It leaves
Chai-1's 64-wide path and --no-fp8 outside its dispatch. The
AF3 and AF2 cold and served gates passed.

### H100A, 2026-12-13, attention prologue and K/V dependencies

D32, 4 warpgroups, one query tile, resident bias, 16 live key
slots in the final tile. Tested the production kernel on synthetic
square grids with tri90.py against 74b56cea. Each variant matched
the output bytes at 261, 522 and 783. At 522 the bounds in µs for
half and gated output were 97.6/97.6 tensor, 107.8/108.2 HBM,
116.9/121.0 L2. Changes below are paired times in µs at 522.

| Schedule | Half output | Gated FP8 |
|---|---:|---:|
| Separate the initial softmax tile | 398 → 404 | 410 → 403 |
| Initialize O and L by first product, scale D zero | 383 → 394 | 395 → 403 |
| Keep explicit zeros, load resident bias before K/V wait | 398 → 406 | 400 → 402 |
| Also unroll by ring depth | 402 → 410 | 410 → 414 |
| Separate K/V ready barrier per row | 405 → 412 | 400 → 408 |
| Share one ready barrier per two rows | 393 → 411 | 398 → 393 |
| Separate ready and empty per row | 384 → 387 | 399 → 389 |
| Also let four producer lanes issue independently | 397 → 462 | 397 → 449 |
| Wait for keys before scores, values after softmax | 389 → 416 | 407 → 412 |
| Also issue all keys before all values | 400 → 412 | 410 → 411 |
| Wait for values before softmax | 400 → 408 | 409 → 400 |
| Wait after softmax, load bias before keys arrive | 405 → 402 | 398 → 399 |

The first-product initialization caused ptxas to insert three extra
warpgroup fences. Independent ready and empty barriers gave the
best gated result, still 3.21× the L2 bound. At 783 the gain shrank
to 1289 → 1278. Four rising-bias checks at 522 all lost (461–470
→ 461–472). With the 13-slot, three-stage probe the gated gain
was 3% at 261 and 390. The actual short dispatch uses eight slots
and four stages. With that layout, 261 took 70.51 → 71.10 and
390 took 186.23 → 188.72. All six short lengths lost with ordinary
bias. Keep the existing shared barrier and main loop. The new
--short-grid option reproduces these short dispatches. Setting
FLASH_STRESS=0 now selects ordinary bias just like unsetting it.
No inference change. AF3 and AF2 gates passed.

### H100A, 2026-12-13, 16-key final tile for diffusion attention

Adapted the idea from H100 1d5d75fb in af3/src/tok90.cuh.
On the 114-SM H100 at n ≥ 128 with 1–16 live keys in the last
64-key tile, specialize the same three operations for 16 keys.
The bias load and QK product feed the same mask and softmax.
Only the first 16-key PV product and its row sum survive. The
other three groups had zero probability. The producer still fills
a normal ring slot and the consumer releases it exactly once.
The 48-wide head, gate and output scale stay unchanged. Both
the single-item and persistent paths use this code.

Synthetic inputs with 16 heads, five samples and 48 channels.
Median µs over 12 groups of 24 calls with alternating order.
The 261 and 522 floors use the same calibration as the
single-item attention table above. Gated E4M3 at 261 runs
at 2.48× the HBM floor, at 522 at 2.43× the L2 floor.
Compact QKV means an implicit gate as in Chai-1.

| Output | Gate | 261 | 522 | 783 |
|---|---|---:|---:|---:|
| Half | Learned | 15.21 → 14.29 | 35.60 → 34.62 | 63.93 → 61.28 |
| E4M3 | Learned | 15.36 → 14.22 | 35.03 → 33.84 | 63.87 → 61.19 |
| Half | Implicit | 13.72 → 12.75 | 33.19 → 32.00 | 60.29 → 57.79 |
| E4M3 | Implicit | 13.59 → 12.67 | 33.09 → 31.75 | 58.61 → 57.21 |

Also tried smaller final TMA boxes for K/V alone, bias alone
and both. For gated E4M3 at 522 the three candidate speedups
over full tiles were 1.025×, 1.023× and 1.027× versus 1.035×
for the arithmetic change alone. At 261 narrowing both reached
1.107× but added three tensor maps and spills in that variant.
Keep the original transfers. With rising bias, all 320 byte
comparisons matched across 1–16 live keys after 128, 256, 512,
768 or 1,280 full keys, two output types and both gate forms.

Whole calls in ms against 31857d90. One ABBA warmup and two
timed groups for default, one for --no-fp8. One aligned 5CAJ A
complex, repeated per chain for 522 tokens. Eleven passes, five
samples, 200 steps except RoseTTAFold3 at 50. Chai-1 uses second
order and excludes ESM. EF2.1 uses 21 passes and 134 steps
including its language model. Savings are medians of paired
differences. Wins count whole calls.

| Model | Tokens | Mode | Diffusion | Saving | Whole call | Saving | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| AF3 | 261 | --no-fp8 | 578.85 → 576.20 | 2.65 | 1125.05 → 1122.60 | 2.45 | 2/2 |
| AF3 | 261 | Default | 489.70 → 484.40 | 5.30 | 988.75 → 982.05 | 6.60 | 4/4 |
| AF3 | 522 | --no-fp8 | 1066.50 → 1061.85 | 4.65 | 3312.00 → 3311.70 | 0.30 | 1/2 |
| AF3 | 522 | Default | 923.35 → 919.10 | 4.10 | 2946.35 → 2941.65 | 5.40 | 3/4 |
| Boltz-2 | 261 | --no-fp8 | 634.30 → 626.70 | 7.60 | 1739.50 → 1731.35 | 8.15 | 2/2 |
| Boltz-2 | 261 | Default | 538.30 → 531.35 | 7.05 | 1417.55 → 1408.10 | 9.50 | 4/4 |
| Chai-1 | 261 | --no-fp8 | 770.45 → 765.95 | 4.50 | 2182.30 → 2177.10 | 5.20 | 2/2 |
| Chai-1 | 261 | Default | 615.25 → 611.35 | 3.95 | 1623.95 → 1618.70 | 5.35 | 4/4 |
| Chai-1 | 522 | --no-fp8 | 1452.85 → 1446.45 | 6.40 | 6547.95 → 6535.25 | 12.70 | 2/2 |
| Chai-1 | 522 | Default | 1245.25 → 1239.60 | 5.90 | 4854.75 → 4849.05 | 8.05 | 4/4 |
| EF2.1 | 261 | --no-fp8 | 232.10 → 232.40 | -0.30 | 1496.35 → 1498.60 | -2.25 | 0/2 |
| EF2.1 | 261 | Default | 202.70 → 201.90 | 1.15 | 1015.85 → 1016.35 | -0.05 | 2/4 |
| EF2.1 | 522 | --no-fp8 | 419.25 → 416.85 | 2.40 | 5026.95 → 5030.60 | -3.65 | 1/2 |
| EF2.1 | 522 | Default | 370.40 → 369.40 | 0.95 | 3259.90 → 3253.10 | 7.40 | 4/4 |
| EF2.1 | 783 | --no-fp8 | 645.00 → 640.70 | 4.30 | 11378.70 → 11375.55 | 3.15 | 1/2 |
| EF2.1 | 783 | Default | 571.05 → 566.95 | 4.20 | 6993.35 → 6990.10 | 3.05 | 4/4 |
| OpenBind-0 | 261 | --no-fp8 | 583.30 → 582.20 | 1.10 | 1130.10 → 1129.10 | 1.00 | 2/2 |
| OpenBind-0 | 261 | Default | 488.60 → 484.15 | 4.70 | 987.25 → 983.05 | 4.05 | 4/4 |
| OpenDDE | 261 | --no-fp8 | 929.50 → 928.45 | 1.05 | 3407.85 → 3403.80 | 4.05 | 2/2 |
| OpenDDE | 261 | Default | 795.00 → 795.05 | 0.20 | 2609.80 → 2612.75 | -3.20 | 0/4 |
| RoseTTAFold3 | 261 | --no-fp8 | 143.60 → 141.75 | 1.85 | 725.45 → 723.90 | 1.55 | 2/2 |
| RoseTTAFold3 | 261 | Default | 120.65 → 118.85 | 1.65 | 650.40 → 649.20 | 0.75 | 3/4 |

Diffusion won 62/66 pairs and the whole call won 53/66.
All 3,024 PDB and JSON comparisons with the first control matched.
EF2.1 whole-call gains were small and inconsistent. OpenDDE at
261 lost all four default whole-call pairs despite essentially
unchanged diffusion. No new approximation or precision change.

The AF3 GOL check at 267 tokens, eight seeds and five samples
matched all 144 files. Bond RMS errors for five bonds were
0.02997 Å mean, 0.02898 Å median and 0.06474 Å maximum.
Mean pLDDT was 93.90925 on both builds. With LF_E8_SAT=1,
EF2.1 seed 42 at 261 and 522 matched all 32 saved files across
both modes. Zero hits over 645,732,808,704 monitored bytes and
no monitored FP8 activity with --no-fp8. Earlier AF3-family
ceiling concerns remain separate. C++ pin, AF3, EF2 and AF2
gates passed.

### H100A, 2026-12-13, one attention product for the values and the row sums

For D=32 the 64-byte swizzle puts the 32 columns of V in one
block of the N-major operand. A 40-column WGMMA reads one more
block for the final eight columns. Use the leading dimension
field of the descriptor to point that block at the shared ones
already present. Each 16-key step advances the start address by
1,024 bytes and decreases the offset by the same amount. The
tensor cores accumulate the same value and row sum fragments in
the original order. No change to softmax, TMA boxes, shared memory
usage or precision. One fewer matrix instruction per 16 keys.

The first version constructed a full descriptor every step.
At 522 this took 384.88 → 397.24 µs on half output and 408.24
→ 429.97 µs with gating. Three follow-ups. Combine the two
16-byte address fields as a single 32-bit increment, then try
alternating between two halves of the shared ones to simplify
the offset, then generate the base fields with one multiply.
For half output at 522 these gave 1.055×, 1.045× and 1.063×.
At 783 the same trials gave 1.053×, 1.055× and 1.058×. Keep
the first increment. Gated 522 lost on all three, so leave
gated output alone.

Selected ungated resident single-query cases on 114 SMs with
Q8/K8. Through 512 tokens only the short final key tile uses
this. From 513 through 832 both key widths do. The flash8-full
probe measures the 17–64 live key case in isolation. All 42
comparisons to f42fc9d3 matched byte for byte and improved in
the standalone test, 21 lengths with ordinary and rising bias.
Synthetic timings in µs for ordinary bias. Launch floor 2.07 µs.

| Tokens | Tensor | HBM | L2 | Control | Joined | Joined / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 261 | 14.1 | 27.0 | 16.8 | 69.90 | 68.39 | 2.54× |
| 390 | 43.0 | 60.2 | 49.8 | 183.49 | 176.48 | 2.93× |
| 522 | 97.6 | 107.8 | 116.9 | 390.04 | 377.05 | 3.23× |
| 600 | 150.5 | 142.5 | 167.5 | 646.73 | 596.79 | 3.56× |
| 783 | 313.3 | 242.6 | 388.3 | 1278.48 | 1195.90 | 3.08× |
| 812 | 344.3 | 260.9 | 417.5 | 1515.57 | 1372.62 | 3.29× |

One warm ABBA group, two timed ABBA groups at seed 0 against
f42fc9d3. One complex, 11 passes, five samples, 200 steps except
50 for RoseTTAFold3. Use 5CAJ A once at 261 and twice at 522.
For 600 use three copies of the first 200 aligned positions,
cutting each MSA row after its 200th match column. This exercises
the 64-key final product. All times in ms. Savings are medians
of paired differences, wins count whole calls.

| Model | Tokens | Trunk | Saving | Whole call | Saving | Wins |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 261 | 461.10 → 457.15 | 3.80 | 982.50 → 978.95 | 4.25 | 4/4 |
| AF3 | 522 | 1861.30 → 1841.70 | 18.80 | 2884.45 → 2865.25 | 18.25 | 4/4 |
| AF3 | 600 | 2546.85 → 2508.45 | 38.75 | 3770.75 → 3729.70 | 36.25 | 4/4 |
| Boltz-2 | 522 | 3008.45 → 2981.70 | 23.50 | 4183.45 → 4157.80 | 22.45 | 4/4 |
| OpenBind-0 | 522 | 1900.25 → 1878.95 | 20.85 | 2942.70 → 2921.95 | 20.95 | 4/4 |
| RoseTTAFold3 | 522 | 2006.20 → 1986.65 | 19.55 | 2381.85 → 2364.60 | 17.25 | 4/4 |

All 1,188 PDB and confidence file comparisons matched. On the
267-token GOL test 144 files matched the saved control across
eight seeds with five samples each. Bond RMS mean, median and
max were 0.02997, 0.02898 and 0.06474 Å on both builds. Mean
pLDDT was 93.90925. The C++ pin and AF3, AF2 and EF2 gates passed.

### Chai-1, 64-channel attention on the 114-SM H100

Extend the earlier 40-column product to 72 columns. The
128-byte swizzle puts the ones at the next column block.
For each set of 16 keys the descriptor advances V by 2 KiB
and reduces the offset to the ones by the same amount.
Use the packed maxima from H100 0c6a303e and overlap the next
16 exponentials with the preceding product. The reduction
order stays fixed.

Standalone pilots at 783 tokens, speed ratios against 7d6a9ee2.
The first trial still issued a separate row sum. The next
trials varied the number of keys prepared before issue and
finally grouped all four products under one commit.

| Schedule | FP16 | FP8 |
|---|---:|---:|
| Packed maxima and 16-key overlap | 0.989× | 1.077× |
| Joined, 16 keys per commit | 1.043× | 1.104× |
| Joined, 32 keys per commit | 1.044× | 1.062× |
| Joined, 64 keys before issue | 1.038× | 1.030× |
| Joined, issue every 16 keys, commit once | 1.065× | 1.113× |

Final probes in µs, one square, synthetic inputs. Both ordinary
and rising-bias checks matched all bytes at 261, 320, 522, 576,
600, 783 and 1044 tokens in both modes. Normal bias below.

| Mode | Tokens | Before | After | Limiting estimate | Ratio to floor |
|---|---:|---:|---:|---|---:|
| FP16 | 261 | 162.36 | 153.85 | HBM 89.4 | 1.72× |
| FP16 | 522 | 782.53 | 749.42 | HBM 357.7 | 2.10× |
| FP16 | 783 | 2415.85 | 2360.07 | tensor 862.7 | 2.74× |
| FP8 | 261 | 120.46 | 111.97 | HBM 53.8 | 2.08× |
| FP8 | 522 | 592.70 | 558.20 | HBM 215.2 | 2.59× |
| FP8 | 783 | 2186.20 | 1916.35 | L2 732.0 | 2.62× |

Kept D32 unchanged. At 522 the 16, 32 and 64-key schedules
lost 3.5–5.3% on the ungated 40-column path. One commit gave
372.60 µs against 368.82, 3.19× the estimated L2 floor. Gated
gave 408.19 against 410.90, 3.37× its floor. Packed maxima in
tok90 lost 2.7–5% at 261 and changed 522 by at most 1%.

Chai-1 warm forward ms against 7d6a9ee2, ESM excluded, one
complex of aligned 5CAJ A copies. 11 recycles, second order,
200 steps, five samples. Discard one warm ABBA group. Measure
two ABBA groups at 261 and 522, one at 783. Savings are medians
of paired differences by occurrence.

| Mode | Tokens | Trunk | Saving | Whole call | Saving | Wins |
|---|---:|---:|---:|---:|---:|---:|
| default | 522 | 3371.15 → 3328.00 | 45.60 | 4773.05 → 4730.70 | 44.80 | 4/4 |
| --no-fp8 | 522 | 4853.25 → 4808.90 | 44.70 | 6521.50 → 6473.30 | 48.20 | 4/4 |
| default | 261 | 965.60 → 954.50 | 10.90 | 1631.00 → 1619.80 | 11.20 | 4/4 |
| --no-fp8 | 261 | 1356.55 → 1344.40 | 11.45 | 2184.35 → 2172.00 | 12.00 | 4/4 |
| default | 783 | 8363.75 → 8182.35 | 181.40 | 10775.05 → 10587.10 | 187.95 | 2/2 |
| --no-fp8 | 783 | 11760.65 → 11584.10 | 176.55 | 14520.30 → 14338.10 | 182.20 | 2/2 |

All 1,044 file comparisons matched. The 267-token GOL case
matched 144 files over eight seeds, five samples each. Bond RMS
mean, median and maximum 0.03193, 0.02802 and 0.07058 Å, mean
pLDDT 94.74875 on both builds. This checks equivalence to the
parent. AF3 has no LF_E8_SAT instrumentation here. The C++ pin
and AF3, AF2 and EF2 gates passed.

## 16-bit head-major packed Q (`SW64`, port of NEON `a5331177`)

Ported 16-bit head-major packed Q (`SW64` TMA store in `tout90` /
`goutggin90`, `SW64` TMA load in `fl90::streamRows16_4x4K`) onto
C214 (`1e4f3921`). Gated by `fl90::q16PackedOn(n)` (`AF3_Q16_PACKED`,
default `1281`, `0` disables) with consumer-eligibility preflight
(`!PV_HACC_OFF && !PV_HACC_HOLD`, `n <= flFastMax(false)`, and opt-out
when `AF3_FL_4X3`, `AF3_FL_4X4`, `AF3_FL_PER`, `AF3_FL_S16_4X2`,
`AF3_FL_LB`, `AF3_FL_PV_HACC`, or `AF3_FL_S16_EF` is set). Under
default `--approx=2`, `blk32kOn()` requires `n >= 1300`.

H100 SXM 80GB 700W, OB0 R10 (`--family=openbind0 --recycles=10 --samples=5 --steps=200 --seed=1 --approx=2 --no-fp8`),
same binary toggled `AF3_Q16_PACKED=0` vs `1089`, symmetric ABBA (`stock1 → q16pk1 → q16pk2 → stock2`), warm mean of Calls 2–3:

- **1,400 tokens (16-bit):** trunk `7697.90 → 7675.05 ms` (**`-22.85 ms`**), total `9418.48 → 9397.28 ms` (**`-21.20 ms`**, `-0.23%`), `0/6` `.cif` files differ (`cmp -s`).
- **1,400 tokens (8-bit sanity):** untouched (`!useFp8` gated), `0/6` `.cif` files differ.

## `fl90::streamRows16_4x4K` `bHint` hoist

Hoisted `p.bHint` out of `fl90::streamRows16_4x4K`'s inner `t`-loop
(matching C216's `streamRows8_4x4K` `bHintK` hoist).

H100 SXM 80GB 700W, OB0 R10 on C220 (`80a6753c`), `--approx=2 --no-fp8`,
symmetric ABBA, warm mean of Calls 2–3:

- **1,400 tokens (16-bit):** trunk `7596.93 → 7585.35 ms` (**`-11.58 ms`**), total `9309.05 → 9293.38 ms` (**`-15.68 ms`**, `-0.17%`), `0/6` `.cif` diffs (`cmp -s`).
- **1,000 tokens (16-bit):** `0/6` `.cif` diffs, flat when warm (`-3.5 ms` vs `stock2`).
