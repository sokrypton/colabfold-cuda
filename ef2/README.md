# ESMFold2 in CUDA

A native CUDA/cuBLAS ESMFold2 in one binary, `cf-ef2`. It folds from the sequence alone - its language model (ESM-C)
stands in for the alignment - so there is no search to wait for and nothing leaves the machine. It takes proteins,
DNA, RNA, ligands (by CCD code or SMILES), ions, modified residues and declared bonds, and writes the structure with
its confidences: pLDDT (the per-residue confidence), PAE (the predicted aligned error between residues), pTM and, for
a complex, ipTM.

It is checked stage by stage against the references on the same input: the trunk and sampler against biohub's own
forward (the `esm` package), the confidence head against Synthyra's `ConfidenceHead` (biohub ships the checkpoint
without a head; Synthyra trained one on the same frozen trunk).

## Quick start

```
bash build.sh ef2                          # once: builds the binary for this GPU
SEQ=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE     # 6MRR
./cf-ef2 --sequence=$SEQ --out=6mrr.pdb
./cf-ef2 --job=fixtures/af3-jobs/calmodulin_4calcium.json --out=cam.pdb
```

One command does everything in one process: the weights are downloaded the first time, the input is prepared, and
the fold writes the structure and its confidences. Nothing else is installed or started - no Python, no Node.

Requirements: an NVIDIA GPU (T4 or newer); to build, the CUDA toolkit (`nvcc`, cuBLAS) and `g++`; `curl` for the
first download. `--help` prints every option; with no arguments the binary prints a short usage.

More examples:

```
./cf-ef2 --out=1brs.pdb --job=fixtures/af3-jobs/barnase_barstar.json        # a complex
./cf-ef2 --out=gol.pdb --sequence=$SEQ --ligands=GOL --modify=SEP@3
./cf-ef2 --out=dna.pdb --sequence=GCGATCGATCGC:GCGATCGATCGC --kinds=dna,dna
./cf-ef2 --out=lig.pdb --sequence=$SEQ "--smiles=OCC(O)CO"
./cf-ef2 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json
```

## Models

| `--model=` | | download |
|---|---|---:|
| `ef2-fast-600m` (default) | biohub's experimental ESMFold2 on ESM-C 600M, with Synthyra's confidence head | 129 MB + 224 MB (ESM-C) |
| `ef2-fast-300m` | its 300M sibling | 129 MB + 130 MB |
| `ef2-fast`, `ef2` | biohub's two released checkpoints (ESMFold2-Fast and ESMFold2) on ESM-C 6B (below) | 698 MB / 868 MB + 5.5 GB (ESM-C 6B) |
| `ef2.1-fast`, `ef2.1` | their 2.1 releases, with a retrained confidence head (below) | the same |

### The released models: ESMFold2-Fast and ESMFold2

```
./cf-ef2 --out=6mrr.pdb --model=ef2-fast --sequence=$SEQ
Q=$(sed -n 2p fixtures/5caj-a.a3m)
./cf-ef2 --out=5caj.pdb --model=ef2 --sequence=$Q --a3m=fixtures/5caj-a.a3m   # one A3M per protein chain
```

What they add over the two fast models: ESM-C 6B as the language model, a recycle that refines the language model's
pair into the trunk on each pass, AlphaFold 3's distogram and sampler constants (14 steps), and an alignment's profile
and mean deletion as input. ESMFold2 also has 48 trunk blocks (against 24) and an MSA encoder over the alignment.

- An alignment is optional: `--a3m=`, one per protein chain. Without one the profile is the query alone. Rows of
  different chains are stacked unpaired, and past 1,024 rows the alignment is subsampled.
- The weights are sokrypton/af3-any-model's, read as published; ESM-C 6B is kept on the device as 6.4 GB of int8
  codes.
- 5CAJ from its sequence: ESMFold2 **1.97 Å**, pLDDT 97.4; ESMFold2-Fast 1.69-1.91 Å, pLDDT 92.3.
- `ef2.1` and `ef2.1-fast` are biohub's ESMFold2.1 and ESMFold2.1-Fast (2026-12-03): the same weights with a
  retrained confidence head, which no longer over-reports pLDDT on disordered regions. At the same seed a fold's
  coordinates are the 2.0 model's to the bit; only pLDDT, PAE and pTM move:

  | mean pLDDT, 2.0 -> 2.1 | 6MRR | alpha-synuclein | 5CAJ |
  |---|---:|---:|---:|
  | ESMFold2 | 71.6 -> 77.3 | 79.0 -> 74.0 | 97.0 -> 92.0 |
  | ESMFold2-Fast | 74.9 -> 82.0 | 46.7 -> 45.4 | 93.1 -> 92.3 |
- On a T4 (15 GB), ESMFold2.1 folds from a single sequence up to at least 3,000 residues for ESMFold2.1-Fast (2,500 in
  22 min, 3,000 in 31) and 2,500 for ESMFold2.1 (2,000 in 18 min, 2,500 in 33); an alignment takes more. Measured
  2026-12-08 on Colab. The first fold downloads ESM-C 6B (5.5 GB) and the trunk (int8: 225 MB, 181 MB for -Fast).

## Input

- `--job=<job.json>` - an AlphaFold 3 job file: proteins, DNA, RNA, ligands by CCD code or SMILES, ions, glycans,
  modified residues and bases, declared bonds and `userCCD`. Every job in `fixtures/af3-jobs/` folds except
  `alphafold_input.json`, which carries AlphaFold 3 alignments these models do not read.
- or `--sequence=<A>:<B>:...` with
  - `--kinds=protein,dna,rna` - each chain's kind, in order (protein when absent),
  - `--ligands=GOL,ATP` - ligands by CCD code; `--smiles='CCO|c1ccccc1'` - ligands by SMILES, `|`-separated,
  - `--modify=SEP@3[@<chain>]` - modified residues and bases, `CODE@position` (1-based), comma-separated; the chain
    is a number from 0.

**No templates**, and **no alignment for the two fast models**: `ef2-fast-600m` and `-300m` read none, so a
`--template` or `--a3m` is refused by name rather than ignored.

### Ligand and residue definitions (the CCD)

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By
default each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another), so a new component needs the network once. To fold with no network:
- `cpp/featurise/fetch-weights ccd` downloads the whole dictionary once into
  the weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no
  `--ccd` needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works,
  plain is ~30x faster to read).

A run that reads a dictionary reads only that: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it. Folds are the same either way.

## Options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | the structure; the other outputs are named after it |
| `--seed=N` | 0 | the sampler's noise (a job's `modelSeeds` are not read) |
| `--steps=N` | 200 | scheduled sampler steps, of which the levels above sigma 256 are dropped: 200 runs 134 - what biohub's own `ESMFold2Processor.fold` runs. The checkpoint's `inference_num_steps` (14, 10 run; 68 in 2.1) is only its `model.forward` default, and tears per-atom tokens apart; `--steps=64` (44 run) is the cheaper floor for those |
| `--passes=N` | the checkpoint's (its recycles + 1, else 4) | trunk passes |
| `--defaults` | | biohub's own `ESMFold2Processor.fold` settings where unset: 21 passes (its `num_loops` 20). Its 200 steps, its language-model dropout of 0.3 (over the checkpoints' 0.25, a fresh mask each pass) and its MSA handling (a fresh 1,024-row draw every pass, one 10% column mask for the fold) are already the defaults. On the CASP17 12er (5 seeds) 21 passes did not help, mean lDDT 0.82 against 0.84 at 4 - measured before the per-pass draw and the 0.3 |
| `--msa-draw=slot\|native` | slot | how the encoder's 1,024 drawn alignment rows are filled. The alignment is each chain's a3m stacked row for row, so a chain shallower than the deepest is all gap past its own depth, and the draw keeps that ratio (CASP17's 12ER: an 886-row chain present in ~70 of the 1,024). `slot` fills each drawn row's all-gap chain segment from that chain's own undrawn rows, shuffled from the seed (the AF3 ports' slot draw); `native` is biohub's stack as drawn. On CASP17's six cases with a shallow chain (25 seeds): top-ranked lDDT 0.678 -> 0.739, TM 0.450 -> 0.510, DockQ 0.380 -> 0.405; a case with none folds byte-identical. A served job may set its own |
| `--frames=<dir>` | | write intermediate results as they land (see "Watching a fold") |
| `--gpus=N\|all` | 1 | the trunk across several GPUs, one process a GPU - not with `--batch` or `--frames` |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |
| `--batch=<file>` | | every line of `<file>` (`<out> <input flags>`, quoted as a shell would) in one process: the weights load once, every fold after the first is warm, and each line is featurised while the ones before it fold. A line may set its own `--seed`, `--steps`, `--passes` and sampler flags (`fold_s1.cif --job=x.json --seed=1`); the command's input flags apply to every line, its `--seed`/`--steps` to every line that does not set its own. Each output is byte-identical to folding that line alone. A line that cannot be featurised is reported and skipped, and the batch exits 1 |

Advanced options:

| flag | |
|---|---|
| `--inputs-window=N` | the atom inputs' attention window, in atoms (default 128, biohub's reading); `0` attends densely |
| `--update=exponential`, `--schedule=geometric`, `--no-churn` | alternative sampler discretisations (the defaults are Euler, Karras and churn); no default changes |
| `--exact` | float32 throughout - the path held to the reference at ~1e-6; slower. The default is the fast path: f16/bf16 storage on the tensor cores |
| `--no-fp8` | no FP8 form on a card that has them (compute capability 8.9 on: an L4, an RTX, a Blackwell; on Hopper - an H100, a GH200 - only the triangle multiplication's contraction is FP8): FP8 is an approximation, and without it the fold is the one an A100 makes. An Ampere card (an A100, an A10) has INT8 forms in their place - the pair transition's widening - and the flag turns those off too. Any other card without FP8 takes it and changes nothing |
| `--mem` | prints the device memory in use at each phase, and the largest scratch buffers |
| `--profile` | prints the trunk's busiest kernels and the start-up's times (needs CUPTI) |

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` | the structure; B-factors are pLDDT |
| `fold_confidences.json` | per-atom pLDDT, the PAE matrix, contact probabilities, token chain/residue ids - AlphaFold 3's layout |
| `fold_summary_confidences.json` | pTM, ipTM (complexes), mean pLDDT |

### Watching a fold

`--frames=<dir>` writes intermediate results while the fold runs: `contacts-00-of-01.u8` once the trunk is done (an
n x n byte map of contact probability x 255) and `frame-SSSS-NNNN.pdb` for every sampler step (step SSSS of NNNN).
Each file appears complete, so a viewer can poll the directory.

## Weights and licence

The weights carry their authors' licences; check them before use beyond research.

They are downloaded once into `model-esmfold2-int5/` and `model-esmc-600m-int3/` (300M: `model-ef2-fast-300m-int5/`,
`model-esmc-300m-int3/`) in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names.
`cpp/featurise/fetch-weights ef2-fast-600m` downloads them without folding (it takes `--weights-dir` too).

## Accuracy

With `--exact`, every stage agrees with biohub's float32 forward to about 1e-6 (relative), and the confidence head
with Synthyra's. The default fast path moves the trunk by 8.2e-4 and pTM in the fourth decimal (6MRR 0.751067 against
0.750974). The published int5 weights cost some accuracy against float32: 6MRR 0.84 -> 1.42 Å (pLDDT 78.3 -> 77.2),
1BRS 0.53 -> 0.92 Å. Against deposited structures (the gate's cases, on the published weights):

| case | CA RMSD | pLDDT | pTM |
|---|---:|---:|---:|
| 6MRR from its sequence | 1.422 Å | 77.21 | 0.737 |
| 1QYS from its sequence | 0.865 Å | 83.86 | 0.878 |
| 5CAJ from its sequence | 2.077 Å | 90.82 | 0.944 |
| 1BRS A:D from its two sequences | 0.923 Å | 94.46 | 0.967 |
| 6MRR + glycerol + phosphoserine at 3 | 1.625 Å, ligand bonds 0.115 | 80.15 | 0.790 |
| KRAS + sotorasib (AF3's job) | ligand bonds 0.031, SG-C25 1.79 Å | 83.70 | 0.911 |

On the covalent KRAS/sotorasib job the ligand is bonded to Cys12 through the declared bond. The atom-inputs window
(`--inputs-window`) wins on some targets and loses on others: 6MRR 0.92 Å windowed against 1.59 dense, 5CAJ 2.10
against 1.86.

## Speed

Against biohub's `esm` package (3.4.1, its fastest kernel backend) on an A100-SXM4-40GB: `ef2-fast-600m`, warm, one
sample, the checkpoint's own step count, the same targets on both sides. Seconds, `cf-ef2` / `esm`:

| | 6MRR (68 residues) | 5CAJ (261) | 1TIM (494) | 1TIM x 4 (988) |
|---|---:|---:|---:|---:|
| fold | 0.044 / 0.486 · 11x | 0.220 / 0.644 · 2.9x | 0.645 / 1.418 · 2.2x | 2.62 / 4.98 · 1.9x |

`cf-ef2` measured on 2026-11-30, `esm` in November 2026.

On an H100 (a GH200's), against `esm` 3.5.1's `fast` backend, which there runs opt_core's Hopper kernels (and flash-attn): ESMFold2.1-Fast
and ESMFold2.1, random single chains, 68 steps, 3 recycles, warm. Seconds, `cf-ef2` / `esm`:

| | 750 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ESMFold2.1-Fast | 0.75 / 1.36 | 1.29 / 2.17 | 2.89 / 4.58 | 5.36 / 7.58 | 8.88 / 12.4 | 13.3 / 15.8 | 19.2 / 23.1* | 40.2 / - |
| ESMFold2.1 | 1.28 / 2.12 | 2.26 / 3.28 | 5.20 / 7.25 | 9.75 / 12.6 | 16.2 / 21.4 | 24.3 / 30.3 | 35.1 / - | 73.6 / - |

\* `esm`'s `big` memory mode: its default runs out of the card's 96 GB from 3,500 residues, `big` from 4,000. `cf-ef2` keeps its Hopper
kernels to about 3,700 residues there (the bf16 trunk's footprint, 6x the f32 pair, against the room a fold starts with) and folds longer
chains on its short-of-room paths (5,000 residues: 140 s).

On a Hopper card (from 256 tokens) the pair stack's kernels are its own (`src/triin90.cuh`, `src/pair90.cuh`): persistent warpgroups,
TMA, `wgmma`. The triangle's input kernel writes the gated a/b planes; its output kernel reads the pair tile once for the output gate's
LayerNorm and projection and for the residual; the pair transition keeps its 1,024-wide hidden rows on the multiprocessor. At 2,000 residues,
the GPU held at 1,410 MHz for both sides (this GH200 power-caps a long fold to about that; at boost clocks each side's own power draw moves
the other's timings), the four pair-stack kernels against esm 3.5.1's (three rounds): triangle input 988-994 / 1,017 ms, output 821-827 / 856, transition
1,348-1,355 / 1,442, contraction (cuBLAS on both sides) 1,472-1,481 / 1,465; at 3,000 residues 2,220-2,236 / 2,233, 1,850-1,860 / 1,878,
3,043-3,062 / 3,253 and 4,709-4,727 / 4,738. Measured 2026-12-06.

## Limits and errors

- ESMFold2 keeps two 256-channel pair representations, so per token it needs more memory than af3 or af2; large
  inputs take memory-saving paths on their own. From a single sequence the default model folds up to about 3,000
  residues on a T4 (15 GB; 3,200 does not) and 6,000 on a 40 GB A100 (7,000 does not). Across 8 x 40 GB
  (`--gpus=8`) 16,549 tokens fit (estimated from one GPU's share). Measured on 8 x H100 80 GB (2026-12-06, ESMFold2.1-Fast,
  single sequence): 8,500 tokens on one card (9,000 on a 96 GB one), 12,000 on two, 16,000 on four and 23,000 on eight (616 s); the released
  ESMFold2 and ESMFold2.1 with their alignment encoder fold across GPUs too. Past its limit a fold ends in "out
  of device memory" rather than being refused up front.
- A refusal is one sentence, `Error: ...`, and a nonzero exit.

## Checking it

`python3 ef2/gate.py` folds eight cases on the published weights - proteins, a complex, a ligand with a modified
residue, a DNA duplex, an RNA hairpin and AlphaFold 3's KRAS/sotorasib job - scores them against the deposited
structures and CCD bond ideals, and holds them to `gate-baseline.json`. `python3 ef2/gate.py --write` re-records the
baseline after a deliberate change.

---

Development notes: [dev/ef2.md](../dev/ef2.md).
