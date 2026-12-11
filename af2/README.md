# AlphaFold 2 in CUDA

A native CUDA/cuBLAS AlphaFold 2 in one binary, `cf-af2`: the five monomer models and the five AlphaFold-Multimer v3
models. It takes a sequence (or an AlphaFold 3 job file), an optional alignment and up to four templates, and writes
the structure with its confidences: pLDDT (the per-residue confidence), PAE (the predicted aligned error between
residues), pTM and, for a complex, ipTM. The input is prepared in the same process, so nothing else is installed or
started - no Python, no Node.

It is checked stage by stage against a JAX AlphaFold 2 reference on the same input.

## Quick start

```
bash build.sh af2                          # once: builds the binary for this GPU
SEQ=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE     # 6MRR
./cf-af2 --sequence=$SEQ --search --out=6mrr.pdb
./cf-af2 --job=fixtures/af3-jobs/barnase_barstar.json --model=model_1_multimer_v3 --search --out=1brs.pdb
```

One command does everything: the model's weights are downloaded the first time, the input is prepared, the MMseqs2
search runs if asked, and the fold writes the structure and its confidences.

Requirements: an NVIDIA GPU (T4 or newer); to build, the CUDA toolkit (`nvcc`, cuBLAS, CUPTI's headers) and `g++`; at
run time, `curl`, `gzip` and libzstd (see the [top README](../README.md#what-you-need)). `--help` prints every option; with no arguments the binary prints a short usage.

More examples:

```
./cf-af2 --out=ub.pdb --job=fixtures/af3-jobs/ubiquitin_monomer.json --model=model_3_ptm   # any of the ten
Q=$(sed -n 2p fixtures/5caj-a.a3m)        # 5CAJ's query, the alignment's first sequence
./cf-af2 --out=5caj.pdb --sequence=$Q --a3m=fixtures/5caj-a.a3m
./cf-af2 --out=5caj.pdb --sequence=$Q --template=fixtures/5caj-crystal.pdb:A
./cf-af2 --out=1brs.pdb --job=fixtures/af3-jobs/barnase_barstar.json --model=model_1_multimer_v3 \
    --template=fixtures/1brs-crystal.pdb:A+D
```

## Models

| `--model=` | | download |
|---|---|---:|
| `model_1_ptm` (default), `model_2_ptm` | AlphaFold 2 monomer (pTM heads), with a template embedder | 74 MB, + 43 MB for model 2 |
| `model_3_ptm`, `model_4_ptm`, `model_5_ptm` | the monomer's template-free models | 74 + 43 MB |
| `model_1_multimer_v3` ... `model_5_multimer_v3` | AlphaFold-Multimer v3, all five with templates | 74 MB, + 43 MB for 2-5 |

These are LocalFold's published weights: model 1 of each family stored as int5, models 2-5 as 3-bit
differences on it.

A complex can go through either family. The multimer models were trained on complexes; a monomer model folds the
chains joined with a residue-index gap, with a block-diagonal alignment.

## Input

**Protein chains only.** AlphaFold 2 has no ligands, nucleic acids, modified residues or declared bonds. A job that
carries any of them is refused by name rather than folded without it, and so are the flags `--ligands`, `--smiles`,
`--modify` and `--kinds`. For those, use af3 or ef2.

- `--job=<job.json>` - an AlphaFold 3 job file whose sequences are all proteins (its copies become chains);
- or `--sequence=<A>:<B>:...` - chains joined by `:`.

**The alignment.** By default there is none (a single-sequence fold).
- `--search` - searches the ColabFold MMseqs2 server: each distinct chain is searched, and for a complex the paired
  block is added. The result is merged the way the chosen weights read it (dense within an entity and
  block-diagonal between entities for the multimer, block-diagonal throughout for a monomer). **It sends your
  sequences to api.colabfold.com.** The alignment is kept as `<out>.a3m`. `--msa-server=<url>` sends them to
  another MMseqs2 server instead (your own).
- `--a3m=<a.a3m>[,<b.a3m>]` - one alignment per chain (one file for a single chain); `--paired-a3m=` gives a
  complex's paired rows.
- `--max-msa=512`, `--max-extra=1024` - the number of cluster centres and extra rows; `--seed=N` seeds which rows
  are sampled (default: the first of the job's `modelSeeds`, else 0).

**Templates.** Template-enabled models accept zero to four independent template slots per prediction.

- Omit templates for a template-free prediction. To supply two conformations of the same chain, use a single
  comma-separated argument, e.g. `--template=closed.cif:A@0,open.cif:A@0`. Each slot accepts a PDB or mmCIF
  chain. The supplied order determines the slot order. Query chain indices start at zero. Monomer checkpoints
  accept templates on query chain 0.
- Within a slot, `+` joins parts covering different query chains, e.g. `--template=1brs.pdb:A@0+1brs.pdb:D@1`
  or the shorthand `--template=1brs.pdb:A+D`.
- In a job JSON, each protein's `templates` list supplies inline mmCIFs with optional `queryIndices` and
  `templateIndices`. The first entry from each query chain goes into the first slot, the second into the second
  slot, and so on. Use either the job's templates or template flags. A fifth slot is rejected.
- `--template-search-chains=0,1` (with `--search`) adds each listed chain's best hit to the first slot.

Monomer models 3–5 have no template embedder and refuse template inputs.

## Options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | the structure; the other outputs are named after it |
| `--recycles=N` | 3 | N+1 passes through the network |
| `--tolerance=<A>` | off | stop early once a pass moves the structure less than this (ColabFold's rule, from the second pass on) |
| `--frames=<dir>` | | write every pass's result as it lands (see "Watching a fold") |
| `--relax` | | AlphaFold 2's Amber relaxation of the fold, as `run_alphafold.py` runs it, natively on the GPU ([`omm/relax`](../omm/relax/README.md)): writes `<stem>_relaxed.pdb` beside the fold |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |

Advanced options:

| flag | |
|---|---|
| `--exact` | float32 throughout - the path held to the reference at ~1e-6; slower. The default is the fast path: f16/bf16 storage on the tensor cores |
| `--no-fp8` | no FP8 form on a card that has them (compute capability 8.9 on: an L4, an RTX, a Blackwell): FP8 is an approximation, and without it the fold is the one an A100 makes. A card without FP8 takes it and changes nothing |
| `--mem` | prints the device memory in use at each phase, and the largest scratch buffers |
| `--profile` | prints the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`) |

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` | the structure; B-factors are pLDDT, one chain per input chain |
| `fold_confidences.json` | per-atom pLDDT, the PAE matrix, contact probabilities (monomer models only), token chain/residue ids - AlphaFold 3's layout, so the same viewers read it |
| `fold_summary_confidences.json` | pTM, ipTM (complexes), mean pLDDT |
| `fold.a3m` | the searched alignment (`--search`) |
| `fold_relaxed.pdb` | (`--relax`) the relaxed structure, hydrogens included, B-factors the residue's pLDDT |

### What it prints

One line for each pass (recycle) as it finishes, so you can watch a run converge:

```
AF2 multimer: 199 residues, 1 MSA rows, 1 extra, 4 passes (loaded in 0.3 s)
  pass 1/4: mean pLDDT 37.38  pTM 0.2177  ipTM 0.0871
  pass 2/4: mean pLDDT 38.13  pTM 0.2012  ipTM 0.0789  moved 4.09 A
  pass 3/4: mean pLDDT 39.90  pTM 0.2126  ipTM 0.0839  moved 4.77 A
  pass 4/4: mean pLDDT 42.20  pTM 0.2591  ipTM 0.0906  moved 1.45 A
mean pLDDT 42.20  pTM 0.2591  ipTM 0.0906  -> 1brs.pdb  (4 passes, 495.9 ms)
```

`moved` is how far the structure changed since the previous pass: the RMS change of every CA-CA distance, the same
measure `--tolerance` stops on.

### Watching a fold

`--frames=<dir>` writes every pass while the fold runs: `pass-PP-of-NN.pdb` (the structure), `pass-PP-of-NN.json`
(its pLDDT and pTM/ipTM), and `pae-PP-of-NN.u8` and `contacts-PP-of-NN.u8` (n x n byte maps). Each file appears
complete, so a viewer can poll the directory.

## Weights and licence

AlphaFold 2's parameters are Google DeepMind's, released under CC BY 4.0.

They are downloaded once into `model/`, `model-multimer/` and `model-{mono,multi}-<N>-delta/` in
`~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names. `cpp/featurise/fetch-weights model_3_ptm ...`
downloads them without folding (it takes `--weights-dir` too).

## Accuracy

With `--exact`, the atoms agree with the float32 JAX reference to 2e-5 or better (most cases ~1e-6). On the default
fast path they are within 4e-4 to 5.5e-3, and pLDDT within 0.01. Against deposited structures, on the published
weights (the gate's cases and baseline):

| case | CA RMSD | pLDDT |
|---|---:|---:|
| 6MRR from its sequence | 1.91 Å | 84.6 |
| 5CAJ with its 7907-row alignment | 1.83 Å | 95.9 |
| 5CAJ with its crystal as a template | 0.22 Å | 97.2 |
| 1BRS A:D with its crystal as a template | 0.28 Å | 95.4 |

The published int5 weights cost little against DeepMind's float32 ones: 6MRR 1.88 Å / pLDDT 85.2 and 5CAJ with its
crystal 0.21 Å / 97.4 on float32. This port and ColabFold fold 6MRR and 5CAJ to within 0.02 Å of each other against
the crystal.

## Speed

Against ColabFold 1.6.3 on an A100-SXM4-40GB: warm, `model_1_ptm`, 4 passes (3 recycles, early stop off), the same
inputs and settings on both sides. Seconds, `cf-af2` / ColabFold, and the speed-up:

| | 68 residues | 261 | 522 | 1,044 | 261 + 7,907-row alignment |
|---|---:|---:|---:|---:|---:|
| ColabFold with its fast kernels (colabfold-kernels 0.10) | 0.050 / 0.107 · 2.1x | 0.274 / 0.376 · 1.4x | 1.04 / 1.32 · 1.3x | 5.16 / 6.37 · 1.2x | 1.06 / 1.44 · 1.4x |
| ColabFold, plain JAX | 0.050 / 0.60 · 12x | 0.274 / 3.42 · 12x | 1.04 / 10.1 · 9.7x | 5.16 / 40.1 · 7.8x | 1.06 / 8.93 · 8.4x |

`cf-af2` measured on 2026-11-30, ColabFold in November 2026.

## Limits and errors

- Large inputs switch to memory-saving paths on their own when the whole form would not fit; the answer is the same.
  From a single sequence, AlphaFold 2 folds up to about 4,000 residues on a T4 (15 GB; 4,500 does not) and 7,000 on a
  40 GB A100. Past its limit a fold ends in "out of device memory" rather than being refused up front.
- A refusal is one sentence, `Error: ...`, and a nonzero exit.

## Checking it

`python3 af2/gate.py` folds seven cases (6MRR from its sequence, and twelve copies of it as one monomer input; 5CAJ
from its sequence, with its alignment and with its crystal as a template; 1BRS A:D from its sequences and with its
crystal), scores them against the deposited
structures and holds them to `gate-baseline.json`. `python3 af2/gate.py --write` re-records the baseline after a
deliberate change. The baseline is the machine's own: a fold does not reproduce to the digit on another GPU.

---

Development notes: [dev/af2.md](../dev/af2.md).
