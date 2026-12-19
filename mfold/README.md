# MarinFold in CUDA

`cf-mfold` runs MarinFold ([Open-Athena/MarinFold](https://github.com/Open-Athena/MarinFold), Apache-2.0; weights
[open-athena/MarinFold](https://huggingface.co/buckets/open-athena/MarinFold)) natively on an NVIDIA GPU. It takes a
protein sequence and predicts which residues are in contact — no alignment, no structure, no template. It returns:

- every residue pair at least six apart, ranked by a contact score;
- the full `[L][L]` score matrix.

The model is a 1.47 B-parameter **Qwen3 decoder** (vocabulary 2845, 24 blocks, 2048 wide, 32 query heads over 8
key/value heads of 64, SwiGLU 8192) trained to write a *contacts-v1 document*: a sequence section naming every
residue, then a structure section of `<contact> <pX> <pY>` statements.

## Quick start

```
bash build.sh mfold                              # builds ./cf-mfold
pip install torch numpy safetensors huggingface_hub   # once, for the export below
python3 dev/tools/export_mfold.py                # once: download and export the weights to ./weights/mfold
./cf-mfold --seq=MKFLVLLFNILCLFPVLAADNHGVGPQGAS
./cf-mfold --fasta=my.fasta --out=contacts/ --ensemble=8
```

The first run writes `mfold-out/contacts.json` and `mfold-out/score.npy`. `./cf-mfold` with no arguments prints every
option.

## What it computes

MarinFold's own inference code offers two readouts and defaults to the **pairwise** one, which is what this port
runs: its header says ranking by it reproduces the published contact numbers, and that rollout sampling did not beat
it. Out of one prompt it reads two conditional distributions over the protein's position tokens,

```
lp1[i]    = log P(<p_i> | prefix, <contact>)
lp2[i, j] = log P(<p_j> | prefix, <contact>, <p_i>)

P(contact)[i, j] = exp(lp1[i] + lp2[i, j]) + exp(lp1[j] + lp2[j, i])
```

symmetric because the training documents randomise each pair's orientation. That is **one prefill of 2L + 8 tokens
and one batched step of L rows** against the shared cache — the model runs twice, not L times, however long the
protein.

The document carries two deliberate nuisances from training: where the residue numbering starts in a 2000-index ring,
and the order of the sequence statements. `--ensemble=K` averages `P(contact)` over K draws of them, the
Monte-Carlo marginal MarinFold calls "×10 ens". It is worth having: over the eight NF folds below, mean precision in
the top L/5 goes **0.805 → 0.877** from one realisation to eight, for 0.5 s.

## Input

A sequence, `--seq=<AA>` or `--fasta=<file>` (its first record). One letter a residue; `X` and anything unrecognised
become UNK, which the model understands. A sequence shorter than 7 residues, or longer than the format's 2000-index
ring, is refused.

## Options

| flag | default | |
|---|---|---|
| `--seq=<AA>` | | the sequence |
| `--fasta=<file>` | | its first record instead |
| `--out=<dir>` | `mfold-out` | where to write |
| `--name=<id>` | the FASTA header, else `sequence` | the record's `entry_id` |
| `--ensemble=<K>` | 1 | average over K document realisations |
| `--seed=<N>` | 0 | the realisations' seed |
| `--top=<N>` | all | keep only the N highest-scoring pairs in `contacts.json` |
| `--weights=<dir>` | `weights/mfold/` beside the binary | the exported weights |
| `--probe=<file>` | | an explicit prompt (`ids …` and `pos …` lines): writes `<out>-lp1.npy` and `<out>-lp2.npy` |
| `--ids=<a,b,c>` | | one causal pass over explicit tokens, the last row's top logits printed |

## Output

`contacts.json` is MarinFold's own record shape, so anything that reads their predictions reads these:

```json
{"entry_id": "...", "n_residues": 78, "min_seq_separation": 6, "method": "pairwise",
 "n_ensemble": 1, "pairs": [[3, 70], [5, 68], ...], "score": [12.4, 9.1, ...]}
```

Pairs are 1-based and ranked, highest score first; every pair with `|i - j| >= 6` is listed unless `--top` cuts it.
The score is `P(contact)` as above — higher is more likely, but it is not a probability. `score.npy` is the same
numbers as a symmetric `[L][L]` matrix.

## Accuracy

🔴 **ONE REALISATION IS NOT A MEASUREMENT.** The document's random start and statement order move a protein's
precision by more than most changes worth making: over the 20 FoldBench eval-test proteins, five seeds of this port
give 0.804, 0.817, 0.822, 0.823 and 0.834 (mean 0.820, sd 0.011), and on a single protein the spread is wider. Quote
`--ensemble=8` or a mean over seeds, never one run — and compare a change against the same seed.

With that said, the port **agrees with MarinFold's Python pairwise path, it does not beat it**: 0.820 ± 0.011 here
against 0.812 for the reference in float32 (0.808 in its default bfloat16, whose log-probabilities quantise to steps
of 0.25 and tie pairs that then order arbitrarily). Agreement is the whole claim.

Scored with MarinFold's own metric (precision in the top L/5, L/2 and L over pairs `|i - j| >= 6`) against ConFind
side-chain contacts, in two modes: **full** (all 18 substitutable amino acids placed at every position, ConFind's
default) and **native** (only the residue present, MarinFold's own setting).

The eight **NF folds** — de novo designs from one paper whose topologies do not exist in nature, so no model can have
memorised them — beside two LLM agents given the same sequences:

| fold | L | cf-mfold ×8 | cf-mfold ×1 | Claude Fable 5.2 | Gemini 4 Neon |
|---|---:|---:|---:|---:|---:|
| NF1 7BPL | 100 | 0.700 | 0.800 | 0.50 | 0.42 |
| NF2 7BPM | 66 | **1.000** | 0.923 | 0.90 | 0.97 |
| NF3 7BQE | 101 | 0.750 | 0.550 | **0.88** | 0.65 |
| NF4 7BQC | 116 | 0.913 | 0.870 | 0.38 | — |
| NF5 7BPP | 99 | 0.895 | 0.895 | 0.56 | 0.37 |
| NF6 7BQB | 96 | **1.000** | 0.947 | 0.42 | 0.47 |
| NF7 7BPN | 114 | 0.955 | 0.591 | 0.20 | 0.14 |
| NF8 7BQD (a knot) | 78 | 0.800 | 0.867 | 0.11 | 0.13 |
| **mean** | | **0.877** | 0.805 | 0.494 | 0.416 |

(one realisation in the ×1 column, so read it beside the spread above.)

(full-mode precision in the top L/5; the agents are the mean of three sessions each, reasoning from the sequence with
a shell and no tools.) The gate's four cases, one realisation:

| case | L | full L/5 · L/2 · L | native L/5 · L/2 · L |
|---|---:|---|---|
| 6MRR Foldit1 | 68 | 1.000 · 0.971 · 0.809 | 1.000 · 0.853 · 0.603 |
| 1QYS Top7 | 96 | 1.000 · 0.917 · 0.812 | 0.737 · 0.625 · 0.552 |
| 7BQD NF8 | 78 | 0.867 · 0.744 · 0.667 | 0.733 · 0.487 · 0.436 |
| 7BPM NF2 | 66 | 0.923 · 0.909 · 0.833 | 0.923 · 0.939 · 0.742 |

## Speed

On a GH200, compute a protein (the two forward passes), and the wall clock of one cold process:

| residues | compute | wall |
|---:|---:|---:|
| 50 | 0.040 s | 0.57 s |
| 100 | 0.050 s | 0.57 s |
| 200 | 0.080 s | 0.60 s |
| 400 | 0.180 s | 0.73 s |
| 800 | 0.500 s | 1.13 s |

MarinFold's Python pairwise path on the same card and the same eight proteins is **0.152 s** a protein with the model
resident and 5.4 s to load it, so this is 1.5× on compute and about 9× for one protein cold.

🔴 **MOST OF A COLD RUN IS THE WEIGHT FILE, NOT THE MODEL**: 5.9 GB of float32 read at 14.2 GB/s is 0.40 s of the
0.57 s. So for a sweep, use `--batch` and pay it once. Measured over 58 proteins of 62-300 residues:

| | one process a protein | `--batch` |
|---|---:|---:|
| 58 proteins | 35 s | **2.75 s** |

(1.87 s of compute and 0.88 s of start-up. The per-protein compute also falls — 300 residues in 0.080 s against
0.11 s cold — because the scratch buffers are already allocated.) The output is bit-identical either way.

🔴 **AND THE KERNEL THAT MATTERS IS THE ATTENTION, 88% of compute at 400 residues and 68% over the sweep above.** It is memory-bound rather than
arithmetic-bound: every (row, head) block re-reads K and V, about 5.4 GB a call at 400 residues. Blocking several
query rows into one block would divide that by the row count. The first version of the kernel was **97.7%** of the
port's GPU time — it recomputed each dot product for the softmax's second pass and accumulated the output with 64
shared-memory atomics a key a thread; rewriting it as a single online-softmax pass was 1.5× at 50 residues and 6.3×
at 800, with every score unchanged to the digit.

## Weights

`dev/tools/export_mfold.py` downloads the checkpoint (about 5.9 GB) and writes `weights/mfold/model.idx` and
`weights/mfold/model.bin` in the format the ports read. Every linear is written input-major; q, k and v are concatenated
into one matrix and gate and up into another, so each is a single GEMM; the token ids the port needs come out of the
checkpoint's own `tokenizer.json`, never assumed.

🔴 **TWO THINGS IN THIS CHECKPOINT ARE SILENT IF THEY ARE WRONG**, and both are recorded as metadata by the export so
the port cannot guess them:

- **Qwen3 normalises q and k per head**, over the 64 of one head, *before* the rotation. Llama does not, so a port
  written from a Llama reading drops it.
- **The rotation is llama3-scaled at theta 500000**, not the plain theta-10000 one. A checkpoint read with the plain
  rotation loads, runs, and is 0.77 nats/token worse — MarinFold's own `inference/_config.py` measured it.

## Checking it

```
python3 mfold/gate.py                  # the four cases, determinism, the refusals
python3 mfold/gate.py --write          # re-record this machine's baseline after a deliberate change
python3 mfold/gate.py --only=7bqd_A    # one case
```

The gate holds each case's precision to `gate-baseline.<gpu>.json` and to a floor far below it, so a port that loads
its weights and predicts noise fails before any baseline exists. It also folds one case twice in two fresh processes
and requires byte-identical scores.

Against MarinFold's Python, with torch installed: `cf-mfold --probe=<file>` writes `lp1` and `lp2` for an explicit
prompt, which `marinfold`'s own backend reproduces — measured at correlation 0.998 and 0.9994, the residual being
that path's bfloat16 probabilities against this port's float32. On the same tokens the model's logits match
transformers to four decimal places.

## What is not here

The **rollout** readout: 100 sampled completions voted into a contact map. MarinFold's own code says the pairwise
readout beats it, and rollout needs an incremental decoder with a sampler, a device RNG and the vote aggregation.
`--method` therefore takes no argument yet.
