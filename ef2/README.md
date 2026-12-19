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
| `ef2-fast-600m` (default) | biohub's experimental ESMFold2 on ESM-C 600M, with Synthyra's confidence head | 172 MB + 519 MB (ESM-C) |
| `ef2-fast-300m` | its 300M sibling | 172 MB + 302 MB |
| `ef2-fast`, `ef2` | biohub's two released checkpoints (ESMFold2-Fast and ESMFold2) on ESM-C 6B (below) | 181 MB / 225 MB + 5.5 GB (ESM-C 6B) |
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
| `--save-embeddings`, `--embeddings-only` | | save the [embeddings](#output) with the fold or stop after the trunk (one GPU, without frames, server or oracle) |
| `--seed=N` | a `--job`'s first `modelSeeds`, else 0 | the sampler's noise |
| `--samples=N` | 1 | N diffusion samples (1 to 64) from the one trunk (biohub's `num_diffusion_samples`). Sample k is the sampler from `seed + (k << 32)`, so sample 0 is the one-sample fold, byte for byte. Each is scored by the whole confidence head and written as `<out>_sample<k>` with its two JSONs; `--out` is the best by pTM, or 0.8 ipTM + 0.2 pTM for a complex. Every storage of the trunk pair works (on the card, parked in host memory, row-split): it is copied to host memory once and put back before each sample's head, which costs one copy of the pair in host RAM. Not with `--frames`, `--oracle` or `--embeddings-only` |
| `--steps=N` | 200 | scheduled sampler steps, of which the levels above sigma 256 are dropped: 200 runs 134 - what biohub's own `ESMFold2Processor.fold` runs. The checkpoint's `inference_num_steps` (14, 10 run; 68 in 2.1) is only its `model.forward` default, and tears per-atom tokens apart; `--steps=64` (44 run) is the cheaper floor for those |
| `--passes=N` | the checkpoint's (its recycles + 1, else 4) | trunk passes |
| `--defaults` | | biohub's own `ESMFold2Processor.fold` settings where unset: 21 passes (its `num_loops` 20). Its 200 steps, its language-model dropout of 0.3 (over the checkpoints' 0.25, a fresh mask each pass) and its MSA handling (a fresh 1,024-row draw every pass, one 10% column mask for the fold) are already the defaults. On the CASP17 12er (5 seeds) 21 passes did not help, mean lDDT 0.82 against 0.84 at 4 - measured before the per-pass draw and the 0.3 |
| `--msa-draw=slot\|native` | slot | how the encoder's 1,024 drawn alignment rows are filled. The alignment is each chain's a3m stacked row for row, so a chain shallower than the deepest is all gap past its own depth, and the draw keeps that ratio (CASP17's 12ER: an 886-row chain present in ~70 of the 1,024). `slot` fills each drawn row's all-gap chain segment from that chain's own undrawn rows, shuffled from the seed (the AF3 ports' slot draw); `native` is biohub's stack as drawn. On CASP17's six cases with a shallow chain (25 seeds): top-ranked lDDT 0.678 -> 0.739, TM 0.450 -> 0.510, DockQ 0.380 -> 0.405; a case with none folds byte-identical. A served job may set its own |
| `--frames=<dir>` | | write intermediate results as they land (see "Watching a fold") |
| `--save-plm-embeddings` | | save [per-residue ESM-C states](../plm/README.md#during-folding) for a single local job |
| `--gpus=N\|all` | 1 | the trunk across several GPUs, one process a GPU - not with `--batch` or `--frames` |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |
| `--batch=<file>`, `--serve=<dir>`, `--server=<dir>` | | many folds on one warm process ([Many folds](../README.md#many-folds)). A line or a served job may set its own `--seed`, `--samples`, `--steps`, `--passes`, `--defaults`, `--msa-draw`, sampler flags, `--inputs-window`, `--frames` and the inference options below. Each output is byte-identical to folding that line alone |

Advanced options:

| flag | |
|---|---|
| `--inputs-window=N` | the atom inputs' attention window, in atoms (default 128, biohub's reading); `0` attends densely |
| `--update=exponential`, `--schedule=geometric`, `--no-churn` | alternative sampler discretisations (the defaults are Euler, Karras and churn); no default changes |
| `--exact` | float32 throughout - the path held to the reference at ~1e-6; slower. The default is the fast path: f16/bf16 storage on the tensor cores |
| `--no-fp8` | no FP8 form on a card that has them (compute capability 8.9 on: an L4, an RTX, a Blackwell): FP8 is an approximation, and without it the fold is the one an A100 makes. A card without FP8 takes it and changes nothing |
| `--mem` | prints the device memory in use at each phase, and the largest scratch buffers |
| `--profile` | prints the trunk's busiest kernels and the start-up's times (needs CUPTI) |

### Inference options

The draw and output flags work for a single fold on one GPU or across `--gpus=N`.
On one GPU, a resident server accepts them per request, and a `--batch` line may set
its own.

The draws use the fold's `--seed`. Probabilities range from 0 to 1, so `--lm-mask-rate=0.1`
masks each residue with a 10% probability. An `--oracle` check fixes the draws and
still accepts the output flags.

| flag | default | effect |
|---|---|---|
| `--lm-mask-rate=P` | 0 | Mask each residue with probability P once before ESM-C. Chain boundaries stay intact. |
| `--lm-dropout=P` | 0.3 | Drop elements of the language model pair representation independently each pass on released 6B models. |
| `--msa-max-depth=N` | checkpoint (1024) | Draw up to N alignment rows per pass, including the query. N must be positive. This applies after the featuriser's `--max-msa` limit. |
| `--msa-column-mask-rate=P` | checkpoint (0.1) | Mask non-query rows in selected columns. The same columns are masked across passes. |

The two MSA options require the alignment encoder in `ef2` or `ef2.1`.

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` | the structure with per-atom pLDDT in the B-factor field |
| `fold_confidences.json` | per-token pLDDT (0–100), the PAE matrix, contact probabilities and token chain/residue ids in AlphaFold 3's layout |
| `fold_summary_confidences.json` | pTM, ipTM (complexes), mean pLDDT |
| `fold_sample<k>.pdb` + its two JSONs | with `--samples=N`, each sample; `fold.pdb` is the best of them |
| `fold_single_inputs.npy`, `fold_pair_embeddings.npy` | input embedder single (T, Si) and final trunk pair (T, T, C) in FP32 |

### Optional NumPy arrays

```sh
./cf-ef2 --model=ef2 --sequence="$SEQ" --out=fold.cif --confidence-arrays --distogram-logits
```

Both flags preserve the structure, JSON and frame outputs. Arrays are C-order float32.
T counts tokens and K counts chains in the same order as the summary JSON (ascending `asym_id`).

| flag | additional files for `fold.cif` or `fold.pdb` |
|---|---|
| `--distogram-logits` | `fold_distogram_logits.npy` (T, T, bins), before softmax. The released models use 64 bins and the 300M and 600M models use 128. |
| `--save-distogram` | `fold_distogram.npy` (T, T, bins), the softmax over the bins - the file `cf-af3` and `cf-af2` write under the same flag. |
| `--confidence-arrays` | `fold_plddt.npy` (T,) on the 0–1 scale, `fold_pae.npy` (T, T) in Å, scalar `fold_ptm.npy` and `fold_iptm.npy` (0 for a single chain), and `fold_pair_chains_iptm.npy` (K, K). |

The directional score `pair_chains_iptm[c, a]` takes the mean TM term over tokens of chain c,
then the maximum over anchors in chain a. It uses the full input length for d0, including on
the diagonal. The summary JSON keeps AF3's symmetric `chain_pair_iptm` scores.

Logits take 4 × T² × bins bytes plus a small header (1 GiB at T = 2048 with 64 bins).
The writer stages at most 8 MiB at a time. On several GPUs, rank 0 writes each rank's rows in order.

Run `python3 ef2/check_inference.py` with NumPy to check the exports, batch and resident server.
Add `--full` for the released `ef2` model and its MSA encoder, and `--gpus=2` for sharded folds.
The batch and server checks always run on one GPU.

### Watching a fold

`--frames=<dir>` writes intermediate results while the fold runs: `contacts-00-of-01.u8` once the trunk is done (an
n x n byte map of contact probability x 255) and `frame-SSSS-NNNN.pdb` for every sampler step (step SSSS of NNNN).
Each file appears complete, so a viewer can poll the directory.

## Weights and licence

The weights carry their authors' licences; check them before use beyond research.

All of them are af3-any-model's files, read as published, every trunk and tower as int8
(`esmfold2/esmfold2_lm600m.int8.bin.zst` and `lm/esmc_600m.bin.zst` for the default; the released models'
`esmfold2/esmfold2.int8.bin.zst` and `esmfold2_fast.int8.bin.zst` since 2026-12-16, where they were float32 - on the
gate's four cases the int8 trunks fold within 0.011 Å CA RMSD and 0.41 pLDDT of the float32 ones), downloaded once into
`af3am-<name>/` in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names.
`cpp/featurise/fetch-weights ef2-fast-600m` downloads them without folding (it takes `--weights-dir` too).

## Accuracy

With `--exact`, every stage agrees with biohub's float32 forward to about 1e-6 (relative), and the confidence head
with Synthyra's. The default fast path moves the trunk by 8.2e-4 and pTM in the fourth decimal (6MRR 0.751067 against
0.750974). On the int8 weights 6MRR folds at 0.70 Å median over eight seeds (0.88 mean). Against deposited structures (the gate's cases, seed 1, on an A100):

| case | CA RMSD | pLDDT | pTM |
|---|---:|---:|---:|
| 6MRR from its sequence | 1.674 Å | 78.55 | 0.756 |
| 1QYS from its sequence | 1.004 Å | 85.03 | 0.900 |
| 5CAJ from its sequence | 2.046 Å | 92.03 | 0.949 |
| 1BRS A:D from its two sequences | 0.518 Å | 94.60 | 0.968 |
| 6MRR + glycerol + phosphoserine at 3 | 1.650 Å, ligand bonds 0.040 | 78.81 | 0.765 |
| KRAS + sotorasib (AF3's job) | ligand bonds 0.018, SG-C25 1.86 Å | 88.31 | 0.941 |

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
