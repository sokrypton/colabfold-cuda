# Protein language models: development notes

## Moved from the README (2026-11-30)

From the paragraph on how the towers are checked (the README keeps its first sentence):

Moving them here changed no fold: Chai-1 and ESMFold2 are byte-identical across the move.

The README's original reference to ESM-C's oracle checks read "(ef2/README.md, "Exactness")"; that section now lives
in dev/ef2.md, and the README links there.

## Matching folding inference

Standalone ESM-C uses ESMFold2's compiler flags and fused dual LayerNorm to preserve rounding.
ESM2 uses explicit CUDA intrinsics for division and softmax exponentials to match Chai-1's `--use_fast_math`.
Compare both paths on the same GPU with the same input, weights and precision.
Use `--no-fp8` if only one path has enough memory for the FP8 weights.

## ESM-C SAE checks

With NumPy and safetensors, `--refusals-only` checks the CLI and file formats without tower weights.
The default test adds the 300M tower for ties, chunk boundaries, old configs and non-unit normalization
statistics. For each `(name, K)` in `CASES` in [test_sae.py](../plm/test_sae.py), put `config.json` and
`layer_K.safetensors` in `snapshots/ESMC-<name>/` as in the [README](../plm/README.md#esm-c-sparse-autoencoders).
The SAE shards total 1.1 GB for `CASES` and another 10.3 GB for `HEAVY`.

```sh
python plm/test_sae.py --refusals-only
python plm/test_sae.py --snapshots=snapshots          # add --heavy for the full set
python plm/test_annotate_sae.py --annotations=atlas/uniref90_feature_table.parquet
```

The reference is Biohub's `esm==3.5.1` on CUDA with float32 PyTorch, TF32 off. Feed it the states exported
by `cf-plm` without the SAE so tower quantization cancels out. For `use_residual_update_instead_of_states`,
`esm` requests K−1 and K and subtracts the former, except at K = 0. The encoder centers each row, divides by
the sample standard deviation plus `1e-5`, subtracts `b_dec` and projects in FP32. The decoder stays on disk.

Compare the magnitudes at the returned IDs and in rank order with `atol=rtol=2e-5`. Require the same IDs
where the gap at k exceeds that tolerance. PyTorch can pick different IDs for ties. Stable sorts keep
the lowest IDs first across 2048-feature tiles. Scale after selection to preserve the order. The Atlas
test (NumPy and PyArrow, CPU only) checks the published table and rejects another encoder of the same size.

On an H100 NVL (CUDA 13.2, PyTorch 2.14.1+cu130), all 18 comparisons including `--heavy` passed. The largest
absolute difference at a returned ID was `9.54e-6` (6B, 131072 features). The int8 tower reads the matrices
through the requested block directly into their resident slots. Layer 0 skips the block allocation, saving 6.35 GB on 6B.

For 16 sequences of 1024 residues each, the [6B layer-60 example](../plm/README.md#atlas-annotations) took
3.02 s with all positive features and 2.04 s with `--top-k=3` on the same H100. Both are medians of seven
runs with cached weights, from starting `cf-plm` through writing the TSV.

## ESM3 Small Open parity

Build `cf-plm` and set `SNAPSHOT` to the local ESM3 Small Open snapshot containing `data/weights/` and `data/1utn.pdb`.
Generate FP32 references with the ESM SDK (`esm==3.4.3`) on CUDA, then test each blob, in a directory of its own. `SNAPSHOT` is `biohub/esm3-sm-open-v1` (it was
`EvolutionaryScale/esm3-sm-open-v1`).

```sh
python plm/test_esm3.py refs --snapshot "$SNAPSHOT"
python plm/test_esm3.py refs --bundle "$HOME/.cache/localfold/af3am-esm3" --int8 --require-bf16   # (what cf-plm fetched)
python plm/test_esm3.py refs --bundle <a directory holding lm/esm3.bin.zst> --require-bf16
```

Five 1UTN fixtures cover sequence alone, full coordinates, a 10-residue chain, a 32-residue chain with 24 missing frames and an extended chain with a missing frame.
Relative L2 limits are 1e-4 for standard exact, 0.005 for standard fast and 0.02 for both INT8 modes.
Omit `--require-bf16` to allow FP32 fallback, which must match exact output for the same bundle.
