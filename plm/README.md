# Protein language models in CUDA

The ESM-C and ESM2 towers run inside `cf-ef2` and `cf-af3` respectively, or on their own with `cf-plm`.

| tower | file | read by | weights |
|---|---|---|---|
| **ESM-C** 600M, 300M, 6B | `esmc.cuh` | ESMFold2 (`ef2`), through its shim `ef2/src/shim.cuh`, which mixes every hidden state (31 at 300M, 37 at 600M, 81 at 6B) | af3-any-model's int8 files (`lm/esmc_300m`, `lm/esmc_600m`, `lm/esmc`), in a fold and in `cf-plm` alike |
| **ESM2** 3B | `esm2.cuh` | Chai-1 (`af3 --model=chai1`), its last state onto each protein token | af3-any-model's `lm/esm2.bin.zst`, resident int8 codes (2.7 GB, not 11) |

- `esmcTower(e, ids, seq, onState)` runs ESM-C over the rows and hands every hidden state - the embedding, each
  block's, the last after the final LayerNorm - to `onState`; attention stays within a chain (`seq`). Its weights are
  the bundle entries named `c/...`; its float32 building blocks are ef2's `ops.cuh`.
- `esm2::embedChain` processes one chain at a time as `[BOS, residues, EOS]` and can expose intermediate states to `cf-plm`.
  Chai-1 uses the final state, as in af3-any-model's `alphafold3/model/esm.py`. The weights are the entries named `e/...` and the kernels are af3's.

Both are held to their references through the models that read them: ESM-C stage by stage in ESMFold2's oracle
checks ([dev/ef2.md](../dev/ef2.md), "Exactness"), ESM2 within 1.0e-2 of the float32 model ([dev/af3.md](../dev/af3.md),
Chai-1).

Chai-1 stays in the AlphaFold 3 family: apart from these embeddings its network is AlphaFold 3's - a pairformer
with an MSA module and templates, the atom transformer, the diffusion sampler, the confidence head - and it runs
on af3's kernels. A language model is a part a model plugs in, not a family.

## Standalone residue states

Build with `bash build.sh plm`. Chains are protein, uppercase, standard residues or X.

```sh
./cf-plm --model=esmc-600m --sequence="$SEQ" --out=example     # one chain
./cf-plm --model=esmc-600m --fasta=chains.fa --out=example      # any number, the weights loaded once
./cf-plm --model=esmc-6b --fasta=chains.fa --layer=40 --out=mid # a middle layer, the blocks past it not run
./cf-plm --model=esmc-600m --fasta=chains.fa --layer=0,12,-1 --out=states
```

Use `esmc-300m` (960 channels, 30 blocks), `esmc-600m` (1152, 36), `esmc-6b` (2560, 80) or `esm2-3b` (2560, 36).
`example_embeddings.npy` holds one float32 row per residue, BOS and EOS excluded. With `--fasta` it holds every
record's rows in file order, `example_offsets.npy` (int64) each record's first row and then the total, and
`example_ids.txt` each record's name (its header's first word); each record's rows are exactly what `--sequence`
gives for it alone. Every record is checked before any weights are fetched.

For long runs of consecutive equal-length ESM-C FASTA records, `--graph` captures the tower on the second record and replays it until the length changes.
Records stay in file order and run one at a time. Capture overhead can outweigh the savings on short runs.
Check eager parity with `python plm/test_replay.py /path/to/esmc_300m`.

`--layer=K` picks the state after K blocks: 0 the embedding, the last (the default) after the final LayerNorm, a
negative K counted back from it (`-1` the last, `-2` the state after all but one block, i.e. the last block's input). The intermediate states
are the raw residual stream, numbered as the `esm` package's `hidden_states[K]` and Hugging Face's for ESM2. No block
past K is run: 200 chains of 100-600 residues on an A100 take 4.9 s at `esmc-6b --layer=18` against 14.9 s at the
last, and 5.9 s against 10.2 s for `esm2-3b` (weight loading included). On ESM-C 600M's float32 weights every layer
matches `esm`'s `hidden_states[K]` to 1.4e-6; ESM2's intermediate layers are not checked against a reference.

For ESM-C and ESM2, a comma-separated list runs once through the deepest requested layer. Indices must be distinct after resolving negative values.
The last example writes `states_layer_K_embeddings.npy` for K = 0, 12 and 36, with shared FASTA offsets and IDs.
With `--graph`, each additional layer needs a device copy of the current record's residue rows.

Weights are af3-any-model's int8 towers, fetched into `~/.cache/localfold` or `--weights-dir=DIR`, or loaded
directly with `--weights=DIR`. The ESM-C models are the ones ESMFold2 reads: at 300M and 600M biohub's
`ESMC-300M-1500000` and `ESMC-600M-1500000`, not the public `ESMC-300M`/`ESMC-600M`. Against the float32 models on
6MRR, the int8 300M and 600M final states are 1.6e-2 relative RMS (per-residue cosine 0.9998 or better) and ESM2
3B's 1.0e-2 ([dev/af3.md](../dev/af3.md), Chai-1); the 6B is not measured. The folds read the same files, so a
fold's `--save-plm-embeddings` is `cf-plm`'s output.

On a card with FP8 (compute capability 8.9 and up: L4, RTX, Hopper, Blackwell) the default runs ESM-C's
int8 weights as e4m3 when there is room for the copy, as the folds do - a further approximation, not measured
against the float models; `--no-fp8` or `--exact` keeps the int8 path. On a card without FP8 (A100, T4) the three
modes are identical on int8 weights, and `--exact` chooses float32 arithmetic only with a float `--weights`. ESM2
has no FP8 form and runs the same in every mode.

## ESM-C sparse autoencoders

`--sae=DIR` runs a [Biohub sparse autoencoder](https://huggingface.co/biohub/ESMC-SAE-Overview) at one ESM-C layer.
Download just `config.json` and `layer_K.safetensors` to that directory. The config gives the dimensions, k and
available layers. A single layer is picked automatically. Otherwise give one `--layer=K` as above.
Layer lists and `--graph` are unsupported with `--sae`.

```sh
hf download biohub/ESMC-300M-sae-layer23-k64-codebook16384 config.json layer_23.safetensors --local-dir sae23
./cf-plm --model=esmc-300m --sae=sae23 --sequence="$SEQ" --out=example

hf download biohub/ESMC-600M-sae-mlp-k64-codebook131072 config.json layer_12.safetensors --local-dir sae12
./cf-plm --model=esmc-600m --sae=sae12 --layer=12 --fasta=chains.fa --out=batch
```

| Biohub release (S = 300M, 600M or 6B) | Input at layer K |
|---|---|
| `ESMC-S-sae-k64-codebook16384`, `ESMC-6B-sae-k64-codebook131072` | `hidden_states[K]` |
| `ESMC-S-sae-layerK-k*-codebook*` (K = 23, 27 or 60 respectively) | `hidden_states[K]` |
| `ESMC-S-sae-mlp-k64-codebook131072` | `hidden_states[K] - hidden_states[K-1]`, the embedding at K = 0 |

The “MLP” releases use the whole block's residual update, as in Biohub's `esm`. The SAE runs in FP32 on
the tower's states, with the same int8 and FP8 approximations as above. `PREFIX_embeddings.npy` still holds
the selected state. Two more arrays have the same residue rows and FASTA offsets, k entries per row.
`PREFIX_sae_ids.npy` holds zero-based feature IDs (int32) and `PREFIX_sae_values.npy` their activations (float32),
largest first, ties by increasing ID. Ignore zero activations. `--sae-normalize` applies `value / max[id] * idf[id]`
after selection, keeping that order. Missing statistics count as ones.

### Atlas annotations

[Biohub's feature table](https://huggingface.co/datasets/biohub/ESMC-SAE-Features) describes the layer-60 SAE
below. The all-layer 6B release has a different codebook at layer 60. The script (NumPy and PyArrow) checks
the table and the encoder recorded in `PREFIX_sae.json`. Keep the JSON, arrays and FASTA IDs from the same run.

```sh
hf download biohub/ESMC-6B-sae-layer60-k64-codebook16384 config.json layer_60.safetensors \
  --revision 8d1b04bd6278c40ed72767d7f5ea5b2e95315e2f --local-dir sae60
hf download biohub/ESMC-SAE-Features uniref90_feature_table.parquet --repo-type dataset \
  --revision c96112e96449231055d73ae6cd0f1dc61912f44b --local-dir atlas
./cf-plm --model=esmc-6b --sae=sae60 --fasta=chains.fa --out=example
python plm/annotate_sae.py --prefix=example --annotations=atlas/uniref90_feature_table.parquet --top-k=3
```

`example_features.tsv` gives the record ID (`sequence` with `--sequence`), residue number from 1 in that record,
feature ID, activation, category and summary. Omit `--top-k` for all positive features. The summaries describe
learned features. They do not establish the sequence's function.

## During folding

Add `--save-plm-embeddings` to a single local Chai-1 or ESMFold2 job on one GPU with the tower enabled.
The file `<prefix>_plm_embeddings.npy` contains final states in protein chain order before token mapping or layer mixing.
For multiple chains, `<prefix>_plm_offsets.npy` stores cumulative residue counts from zero through the total as FP32.
With `cf-ef2` also built, run `python plm/gate.py esmc-600m` to compare standalone and folding outputs for that model.

## ESM3 Small Open

Its weights are af3-any-model's `lm/esm3.int8.bin.zst` (biohub's [esm3-sm-open-v1](https://huggingface.co/biohub/esm3-sm-open-v1), MIT, with its
structure encoder; 1.4 GB), fetched into `~/.cache/localfold/af3am-esm3` or `--weights-dir=DIR` on first use. For the
float weights, download `lm/esm3.bin.zst` (2.2 GB) into a directory of its own and pass `--weights=DIR`. Both were
written by [`dev/tools/export_esm3.py`](../dev/tools/export_esm3.py) from the original checkpoints.
The default uses BF16 backbone projections with FP32 accumulation when supported and memory permits, otherwise FP32.
Structure tokenization stays in FP32. For float32 reference results, use `--exact` with the float weights: against biohub's own model on five 1UTN cases
the largest relative L2 is 1.8e-6 (`--exact`, float weights), 2.6e-3 (the default, float) and 1.1e-2 (the default, int8).

```sh
./cf-plm --model=esm3-small --sequence="$SEQ" --out=seq
./cf-plm --model=esm3-small --input=protein.json --out=structure
```

For structure input, supply one uppercase `sequence` and matching `coordinates` in Å, with N, CA and C or all 37 atoms in atom37 order per residue.
Use `null` for missing atoms or residues.
Both commands write `<prefix>_embeddings.npy` with 1536 FP32 values per residue before final normalization, excluding special tokens.

---

Development notes: [dev/plm.md](../dev/plm.md).
