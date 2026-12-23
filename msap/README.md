# MSA Pairformer in CUDA

`cf-msap` runs MSA Pairformer (Akiyama et al.; [yoakiyama/MSA_Pairformer](https://github.com/yoakiyama/MSA_Pairformer),
weights [yakiyama/MSA-Pairformer](https://huggingface.co/yakiyama/MSA-Pairformer)) natively on an NVIDIA GPU. It
takes a multiple sequence alignment of a protein and predicts which residues are in contact. It returns:
- residue contacts: Cβ, after layer 15, and ConFind, after layer 18;
- the query's 26-token language-model logits;
- optionally, the embeddings;
- optionally, per-position conservation and contacts from the categorical Jacobian (both below).

The model is 22 layers, 111.4 M parameters:
- a 464-wide MSA track and a 256-wide pair track;
- each layer's MSA update is the pair-weighted averaging (AF3's Algorithm 10) followed by a SwiGLU transition;
- the pair is updated by a query-biased outer product (sequences weighted by a differential attention against the query row), then the two triangle multiplications and a transition;
- there is no triangle attention.

## Quick start

```
bash build.sh msap                              # builds ./cf-msap
pip install torch numpy huggingface_hub        # once, for the export below
python3 dev/tools/export_msap.py               # once: download and export the weights to ./weights (see "Weights")
./cf-msap --a3m=fixtures/5caj-a.a3m --out=5caj/
./cf-msap --a3m=fixtures/5caj-a.a3m --out=5caj/ --conservation --jacobian=CERN
```

The first run writes `5caj/cb_contacts.npy`, `5caj/confind_contacts.npy`, `5caj/logits.npy` and `5caj/subsample.a3m`.
`./cf-msap` with no arguments prints every option.

## Input

An alignment in A3M format (`--a3m=<file>`), the query first. For a complex, the chains are concatenated in the query
and the chain breaks given with `--chain-breaks=i,j` or a ColabFold `#len1,len2` header. From the alignment the port
draws a subsample of 512 rows (see "The subsample" below).

## Options

| flag | default | |
|---|---|---|
| `--a3m=<file>` | required | the alignment |
| `--out=<dir>` | required | the output directory |
| `--weights=<dir>` | `weights/` beside the binary | the exported weights |
| `--depth=N` | 512 | the subsample's depth (the reference's default) |
| `--cov=N --qid=N` | 70, 15 | minimum coverage and query identity before greedy selection. Both accept decimal percentages from 0 to 100 inclusive (e.g. `--qid=12.5`). The defaults follow the authors' notebook. Their README example uses `--qid=30` |
| `--chain-breaks=i,j` | none | the residue each chain after the first starts at. A ColabFold `#len1,len2` header gives them too. The token index is shifted by 100 from each break on, as the reference does |
| `--embeddings` | off | also write `query.npy` and `pair.npy` |
| `--contacts-only` | off | stop after layer 18 (0-based; 19 of the 22 layers run): the same contacts, about 15% faster (no logits, no embeddings) |
| `--no-query-bias` | off | uniform sequence weights in the outer product (the reference's `turn_off_query_biasing`) |
| `--conservation` | off | per-position conservation (below) |
| `--jacobian[=AAs]` | off | the categorical Jacobian, over all 20 amino acids or those named (below) |
| `--jacobian-full` | off | with `--jacobian`, also write the whole Jacobian |
| `--batch=N` | what fits, up to 16 | variants a pass for `--conservation` and `--jacobian` |

Advanced options:

| flag | |
|---|---|
| `--no-fp8` | on a card with FP8 tensor instructions (compute capability 8.9 on), the fast path without them |
| `--mem` | device memory in use at each phase, and the largest scratch buffers |
| `--stages` | each stage's time |
| `--oracle=<dump dir> --check` | compare every stage against a reference dump (see "Checking it") |

`--conservation` and `--jacobian` need the fast path and a whole pass: they do not run with `--f32`,
`--contacts-only` or `--check`. `--contacts-only` does not run with `--embeddings` or `--check`.

## Output

| file | |
|---|---|
| `cb_contacts.npy` [L][L] | Cβ contact probabilities (after layer 15) |
| `confind_contacts.npy` [L][L] | ConFind contact probabilities (after layer 18) |
| `logits.npy` [L][26] | the query's language-model logits over 26 tokens, `ARNDCEQGHILKMFPSTWYVXBZUO-` |
| `subsample.a3m` | the rows the model read |
| `seq_weights.npy` [layers][S] | the outer product's sequence weights, rows in `subsample.a3m`'s order |
| `query.npy` [L][464], `pair.npy` [L][L][256] | with `--embeddings`: the final MSA's query row, and the pair after the last layer |
| `conservation.npy` [L][20] | with `--conservation` |
| `jacobian_contacts.npy` [L][L] | with `--jacobian` |
| `jacobian.npy` [L][K][L][20] | with `--jacobian-full` (base minus mutant) |

L is the query's length and S the subsample's depth.

## Conservation and the categorical Jacobian

`--conservation` and `--jacobian[=AAs]` follow the authors' notebook ([MSA_Pairformer_with_MMseqs2.ipynb](https://colab.research.google.com/github/yoakiyama/MSA_Pairformer/blob/main/MSA_Pairformer_with_MMseqs2.ipynb), `run_msa_analysis`):
1. A first pass, with the query biasing on, gives the per-layer sequence weights.
2. Every variant then runs with those weights fixed (the notebook's `fix_weights`) and reads the query row's logits over the 20 amino acids. Conservation masks each query position in turn (L variants). The Jacobian mutates each position to each amino acid: up to 20·L variants, or the ones named, where the notebook's approximation is `--jacobian=CERN`.

Outputs are `conservation.npy` [L][20], `jacobian_contacts.npy` [L][L] (the notebook's `jac_to_con`), and with `--jacobian-full` `jacobian.npy` [L][K][L][20].

The variants run up to 16 a pass (`--batch=N`; by default as many as the free memory takes).


Against the reference on the same `subsample.a3m` (the notebook's procedure):

| 5K9P, 512 × 75, all 20 amino acids (1,501 variants) | this port | reference float32 | reference bf16 (the notebook's) |
|---|---|---|---|
| time | **73 s** (48.5 ms a variant; one pass alone is 184 ms) | 614 s | 214 s |
| conservation, from float32 | 1.8e-4 | | 3.7e-3 |
| Jacobian, from float32 | 3.9e-3 | | 9.0e-2 |
| Jacobian contacts, top-L long-range precision | 0.600 | 0.600 | 0.613 |

At 261 residues (5CAJ) one pass fills the card, so batching buys nothing: 180 ms a variant at 1, 4 or 16, against the reference's 480 ms. Conservation takes 47 s; conservation plus the CERN Jacobian (1,306 variants) takes 3.9 minutes.
On 5CAJ against the float32 reference (conservation and the CERN Jacobian), with the pair bf16 at this length: conservation 2.4e-4 (the same argmax at 260 of 261 positions), the Jacobian's contacts 1.3e-2, top-L long-range precision 0.590 both sides.


## The subsample

The reference (`MSA_Pairformer.dataset.MSA`) does two things:
1. It runs hhfilter (`-id 90 -diff N -cov 70 -qid 30 -qsc -20`).
2. It then greedily adds the row with the largest mean Hamming distance to the rows already chosen, until it has N rows.

Here, step 1 adapts [msa-tools](https://github.com/sokrypton/msa-tools)' filter. It always keeps the query.
Other rows need coverage ≥ 70% and query identity ≥ 15% by default. Both thresholds use exact integer comparisons.
Coverage is the fraction of columns occupied by a non-gap in the row. Identity is the fraction of those residues
matching the query. A query gap counts as a mismatch. An all-gap row has zero identity.

Step 2 is the reference's own greedy, on the device with integer sums. It takes 40-72 ms for up to 21,008 rows.

hhfilter's `-id 90 -diff` is left out. The table is the reference model's top-L long-range Cβ contacts (|i-j| ≥ 24, Cβ < 8 Å against the crystal), with top-L/2 in brackets:

| subsample | 5CAJ | 1TIM | 5K9P |
|---|---|---|---|
| the reference's (hhfilter + greedy) | 0.885 (0.946) | 0.891 (0.959) | 0.853 (0.892) |
| this port before exact thresholding | 0.858 (0.954) | 0.895 (0.943) | 0.813 (0.919) |
| the alignment's first 512 rows | 0.724 | 0.781 | 0.240 |

The greedy stage does the selecting. A redundancy cut before it is quadratic in the depth.

## Weights

`cf-msap` does not download its weights: export them once from the authors' release.

```
pip install torch numpy huggingface_hub
python3 dev/tools/export_msap.py
```

- The script downloads the checkpoint (yakiyama/MSA-Pairformer on Hugging Face, about 223 MB) into
  `~/.cache/localfold/msap-checkpoint`, unless it is already there. `--weights=<dir>` names another checkpoint
  directory, which may also be a plain directory holding `model_cuex.bin`, `contact.bin` and `confind_contact.bin`.
- It writes about 446 MB of float32 weights to `weights/` at the top of the checkout, where `cf-msap` looks
  (git ignores it). Give another directory as its first argument and pass it to `cf-msap --weights=<dir>`.

## License

The weights are under the authors' modified MIT license ("coffee edition", pip `msa-pairformer` 1.0.2; the Hugging Face card names a "pizza-ware" license). They are not redistributed here: export them from the authors' own release.

## Accuracy

Against the reference run in float32 on 5CAJ (512 × 261), every stage of this port's float32 path agrees to a
relative RMS of 1.2e-6 or better. On the fast path, which keeps the pair in bf16, contacts on 5CAJ are 3.2e-3 from the
float32 reference; for comparison, the reference's own bfloat16 is 5.3e-3 from its float32 on contacts (1B70). 1BRS
A:D, which has two chains with a break, matches as closely. Contact precision against crystal structures is in the
subsample table above.

## Speed and size (A100 40 GB, warm, the same rows both sides)

The reference is run in bf16 with cuEquivariance, its README's settings. The time is the best of three warm calls. The native peak is the whole process on the card (nvidia-smi), weights and CUDA context included; the reference's peak is PyTorch's allocator. Where the card has room the triangles take faster whole-plane forms, so a native peak is what a run took on an otherwise empty 40 GB card, not what it needs.

| rows × residues | this port (the default, fast path) | the reference | speed-up |
|---|---|---|---|
| 512 × 247 (1TIM) | 175 ms, 2.5 GB | 437 ms, 2.9 GB | 2.5× |
| 512 × 261 (5CAJ) | 191 ms, 2.6 GB | 480 ms | 2.5× |
| 1,024 × 247 | 304 ms, 3.2 GB | 756 ms, 5.1 GB | 2.5× |
| 2,048 × 247 | 565 ms, 3.8 GB | 1,398 ms, 9.5 GB | 2.5× |
| 4,096 × 247 | 1.09 s, 5.5 GB | 2.71 s, 18.3 GB | 2.5× |
| 512 × 1,023 (1JZ7) | 1.27 s, 7.4 GB | 3.46 s, 13.0 GB | 2.7× |
| 512 × 1,040 (1B70, two chains) | 1.34 s, 7.6 GB | 3.28 s, 13.4 GB | 2.4× |
| 1,024 × 1,023 | 1.86 s, 9.2 GB | 4.97 s, 20.8 GB | 2.7× |
| 2,048 × 1,023 | 2.99 s, 12.6 GB | out of memory | |
| 512 × 2,046 (1JZ7 twice, two chains) | 4.45 s, 17.1 GB | out of memory | |
| 1,024 × 2,046 | 5.73 s, 20.5 GB | out of memory | |
| 512 × 3,069 | 10.1 s | out of memory | |
| 512 × 4,092 | 21.1 s, 27.6 GB | out of memory | |
| 512 × 5,115 | 36.0 s, 38.1 GB | out of memory | |

Measured in November 2026.

With all but 15 GiB of the card held by another process (a T4's room, though a T4 itself keeps the pair f32), 512 × 3,069 runs in 16.1 s.

The pair block (two triangle multiplications and a transition) is ef2's, unchanged. It is 21% of a 261-residue pass and 44% at 1,023.

## Limits and errors

The weights must be exported first. Conservation and the Jacobian cost one pass a variant, up to 20·L for the full
Jacobian. An unsupported combination of flags is refused with a message and a nonzero exit.

## Checking it

`./cf-msap --oracle=<dump dir> --check` reads a reference dump's subsample and compares every stage of the model with
it, printing each stage's relative RMS. The dumps are made with the reference model (`dev/tools/oracle/dump_msap.py`,
which needs torch); they are not shipped.

Development notes: [dev/msap.md](../dev/msap.md).
