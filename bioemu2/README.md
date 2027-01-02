# BioEmu2 in CUDA

`cf-bioemu2` runs BioEmu2 (microsoft/bioemu2, checkpoint `bioemu2-preview`, MIT) natively on an NVIDIA GPU. Given a
sequence or an AlphaFold 3 job, it samples an ensemble of structures: either several likely structures, or samples of
the equilibrium ensemble, or short trajectories from a starting structure. It also writes the contact map from its
distogram. Its numbers are held stage by stage to af3-any-model's port of BioEmu2 on the same input.

The model has a trunk (four passes of 4 MSA layers and 48 PairMixer blocks) and a dual-stream denoiser (16 layers of
a windowed atom transformer and a 768-wide token transformer), sampled with Boltz's realigning EDM sampler, 200 steps
by default. There is **no confidence head** in this checkpoint: the PDB's B-factors are zero and the confidence files
carry `null` pLDDT, PAE and pTM (and say why) beside the contact probabilities.

## Quick start

```
bash build.sh bioemu2                     # builds ./cf-bioemu2 for this GPU
./cf-bioemu2 --job=fixtures/bioemu2/6mrr.json --out=out.pdb
./cf-bioemu2 --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
             --samples=8 --seed=3 --out=out.pdb
./cf-bioemu2 --job=fixtures/bioemu2/6mrr.json --mode=equilibrium --samples=10 --out=ens.pdb
./cf-bioemu2 --job=fixtures/bioemu2/6mrr.json --propagate-from=ens.pdb --lag-ns=1 --propagation-steps=5 \
             --samples=2 --out=traj.pdb
```

The input is featurised in the same process while the GPU starts. The int8 weights (490 MB) are downloaded the first
time into `~/.cache/localfold/af3am-bioemu2`, or under `--weights-dir=<dir>`. `./cf-bioemu2 --help` lists every flag.

## Input

| flag | |
|---|---|
| `--job=<json>` / `--sequence=A:B` | an AlphaFold 3 job (protein, RNA, DNA, CCD and SMILES ligands, modified residues, declared bonds, inline MSAs), or protein chains joined by `:` |
| `--a3m=<a.a3m>[,<b.a3m>]`, `--paired-a3m=<...>` | an alignment, merged over the protein chains or one a chain, and the paired rows of a complex |
| `--pair-by=species\|taxid` | pair one `--a3m` a chain by organism, as AlphaFold-Multimer does (cf-af2's README) |
| `--ccd=<components.cif>`, `--ccd-dir=<dir>` | read CCD components from a local dictionary; where components fetched from the RCSB are cached |

There are no templates and no alignment search: bring an alignment with `--a3m` or inside the job.

## Options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | sample 0 goes here, sample k > 0 to `<stem>_sample-<k>.pdb` |
| `--samples=N` | 5 | samples (all through each denoiser call together); with a propagation, the number of trajectories |
| `--steps=N` | 200 | sampler steps (at least 2) |
| `--seed=N` | a `--job`'s first `modelSeeds`, else 0 | the sampler's noise. This port draws its own noise, so a seed gives a different sample from the reference's |
| `--passes=N` | 4 | trunk passes |
| `--defaults` | | the vendor's `bioemu2` CLI where the command sets none: 8 samples (its `--num-samples`). Its sampler (`edm`), 200 steps and 4 passes are already the defaults |
| `--mode=structure\|equilibrium` | structure (equilibrium with `--propagate-from`) | `equilibrium` samples the equilibrium ensemble (method token 4, step scale 1.0) instead of a structure (7, 1.5) |
| `--contacts=<json>` | none | contact conditioning, BioEmu2's `Contact` form (`[{"token1": {"asym_id", "res_id"[, "atom_name"]}, "token2": ..., "max_distance"}]`; a named atom must be a token's centre). Example: `fixtures/bioemu2/contacts.json` |
| `--propagate-from=<pdb\|cif> [--lag-ns=1] [--propagation-steps=1]` | none (lag 1 ns, 1 step) | propagation: each sample a trajectory of N lag-time steps from that structure (equilibrium sampling, the frame as `coords_cond`, the endpoint superposed on the previous frame); sample `i * N + k` is trajectory i, step k + 1 |
| `--sampler=edm\|edm_gd\|edm_fk\|edm_fkc` | edm | the vendor's samplers. `edm_gd` steers each denoised estimate with physicality potentials (bond lengths and angles, clashes, chirality, planarity); `edm_fk` adds Feynman-Kac resampling across the samples; `edm_fkc` is the Feynman-Kac corrector (slower). A propagation takes `edm_gd` and `edm_fk` (each step's previous frame carried through the steered sampler as its companion), not `edm_fkc` |
| `--potentials=<yaml>` | the vendor's | steering potentials, in the vendor's `--potentials` format. Examples in `fixtures/bioemu2/potentials/` |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |

Advanced options:

| flag | |
|---|---|
| `--fp8` | on a card with FP8 tensor instructions (compute capability 8.9 on), the trunk's FP8 forms. Off by default: about 1% of a job, and every sample is conditioned on the one trunk, so its error moves the whole ensemble - an L4's 5CAJ samples shifted a median 0.27 A (max 1.14) against float32 with it, 0.014 A without (issue #19). `--no-fp8` is the default and still accepted |
| `--step-scale=S` | the sampler's step scale (default: the mode's) |
| `--mem` | device memory in use at each phase, and the largest scratch buffers |
| `<input dir> --weights=<dir>` | fold an already featurised directory, with the weights in `<dir>` |
| `--batch=<file>`, `--serve=<dir>`, `--server=<dir>` | many folds on one warm process ([Many folds](../README.md#many-folds)). A line or a served job may set its own `--seed`, `--steps`, `--samples`, `--step-scale`, `--passes`, `--sampler`, `--potentials`, `--defaults`, `--frames`, `--mode` and the propagation flags. Each output is byte-identical to folding that input alone |

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` | sample 0 |
| `fold_sample-<k>.pdb` | sample k |
| `fold_confidences.json` | the contact probabilities (P(d < 8 Å) from the distogram), token chain and residue ids, null confidences |
| `fold_summary_confidences.json` | the summary's fields, null: BioEmu2 has no confidence head |

## Weights and licence

The weights are Microsoft's `bioemu2-preview` checkpoint (microsoft/bioemu2, MIT), read from af3-any-model's int8 blob
and downloaded on first use. The bond-geometry tables the steered samplers use are fetched from BioEmu2's repository
the first time one is chosen.

## Accuracy

Against af3-any-model's port on six targets (proteins, a modified residue, ligands, RNA and DNA, contacts, a
heteromer), the worst stage relative RMS is 1.6e-6 to 3.6e-6 in float32 and 1.7e-3 to 3.2e-3 on the fast path. The
int8 blob decodes to af3-any-model's own dequantised values, so the int8 fold's residual - trunk 5e-3 to 7e-3,
distogram 2.7e-2, denoiser 2.4e-2 at sigma 160 - is the quantisation, not this port.

Fold accuracy, 6MRR from its sequence alone (CA RMSD to its crystal, 5 samples): 1.55-1.57 Å (mean 1.56). Bond geometry against the CCD's ideals on the same targets, this port against the reference's samples: ligand + SEP 0.084
against 0.077 Å, RNA + DNA 0.037 against 0.036, mainchain 0.034 and side chains 0.052 on both.

## Speed

Against BioEmu2's own code on an A100-SXM4-40GB: warm, 5 samples, 200 steps, the trunk and the sampler timed on both
sides. Seconds, `cf-bioemu2` / the reference:

| | 68 residues | 256 | 384 | 512 | 5CAJ (261) with its alignment |
|---|---:|---:|---:|---:|---:|
| 5 samples | 1.32 / 11.71 · 8.9x | 3.93 / 17.89 · 4.6x | 5.89 / 27.12 · 4.6x | 8.13 / 37.80 · 4.6x | 4.71 / 20.26 · 4.3x |

`cf-bioemu2` measured on 2026-11-30, the reference in November 2026.

## Limits and errors

- No confidence head: no pLDDT, PAE or pTM.
- At least 2 sampler steps.
- A propagation runs with `edm`, `edm_gd` or `edm_fk`; `edm_fkc` refuses it (its denoiser backward takes no companion here).
- A refusal is one line, `Error: ...`, and a nonzero exit.

## Checking it

```
python3 bioemu2/gate.py                   # every arm against the baseline
python3 bioemu2/gate.py --only=folds      # one arm: oracles, folds or served
```

The folds arm folds real targets and holds them to `bioemu2/gate-baseline.json`: 6MRR's CA RMSD to its crystal, the
bond geometry of a ligand, a phosphoserine and two nucleic chains, the equilibrium mode and a propagation. The served
arm folds the same cases again on one resident server. The oracles arm needs reference dumps, which are not shipped;
without them it is skipped. A baseline is one machine's: a fold does not reproduce to the digit on another GPU.

Development notes: [dev/bioemu2.md](../dev/bioemu2.md).
