# AlphaFold 2 in CUDA: development notes

Development notes for the AF2 port (`af2/`): what was measured, tried, taken and not taken. The user-facing
reference is [af2/README.md](../af2/README.md). Moved here verbatim from that README; the sections keep their
original order, and a dated section records the state on that date.

## The port, in detail

A native CUDA/cuBLAS AlphaFold 2, monomer and multimer, held stage by stage to af3-any-model's
JAX AF2 on exactly the same input. It runs that reference's ONE graph: every checkpoint goes
through the multimer network, a monomer's parameters converted at export the way the reference
converts them at load (`alphafold3/af2/convert.py`). What differs between the two is a regime
written beside the weights: position scale 10 against 20, the outer product mean after the MSA
stack against before it, and which template embedder runs.

The input is the page's own, built natively: `cpp/featurise/af2-featurise` is `export_input.mjs` in C++ -
`makeA3mFeatures` (shared/input/a3m-features.js, the function the page and `tools/gpu/fold-af2.js` fold with), once
per recycle on a thread each, the page's merges and MMseqs2 search, its atom37 templates - and writes the same
`model.idx`/`model.bin` byte for byte (`tools/check-native-featuriser.py`: 22 cases on both bundles). So a
difference against the browser is the network's, never the featuriser's, and no JavaScript runs on a fold.
`export_input.mjs` stays as the reference it is held to.

## From the guide

### Settings every port shares

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

### What it prints

The pass's confidences come off the device without the fold waiting for them,
and the structure is byte-identical with or without them.

## Run, in detail

```
./cf-af2 --out=ub.pdb --job=fixtures/af3-jobs/ubiquitin_monomer.json --model=model_3_ptm   # any of the ten
./cf-af2 --out=6mrr.pdb --sequence=GWSTELEKHREEL...
./cf-af2 --out=5caj.pdb --sequence=<SEQ> --a3m=fixtures/5caj-a.a3m
./cf-af2 --out=5caj.pdb --sequence=<SEQ> --template=fixtures/5caj-crystal.pdb:A
./cf-af2 --out=1brs.pdb --sequence=<A>:<D> --model=model_1_multimer_v3 \
    --template=fixtures/1brs-crystal.pdb:A+D
./cf-af2 --out=1brs.pdb --sequence=<A>:<D> --model=model_1_multimer_v3 --search
```


`--search` gets the alignment from the ColabFold MMseqs2 server through the page's own client
(shared/input/mmseqs2-api.js). For a complex, each distinct chain is searched, the paired block is
added for distinct chains, and the merge follows the weights' regime: dense within an entity and
block-diagonal between entities for the multimer, block-diagonal throughout for a monomer.
Barnase-barstar from its two sequences folds to **0.584 A, ipTM 0.92**, against 17.4 A without an
alignment, and the search takes 3.5 s of a 5.7 s command. It sends the sequences to
api.colabfold.com, so it is a flag, never a default.

🔴 **Since 2026-12-16 `./cf-af2` reads only af3-any-model's `alphafold2/<model>.bin.zst` - DeepMind's ten checkpoints as
published, every model whole - through the same weight walk; the page bundles and `--delta` below are gone.** The record:
`--model` was `model_1_ptm` (default) or `model_1_multimer_v3`, the two the page publishes whole
(models 2-5 are published as int3 deltas on them: `af2 --weights=../../model --delta=../../model-mono-3-delta
` read one as the page does, bit-exact against shared/bundles/delta-tensor-store.js), and `./cf-af2` folded with the page's own weights: the int5 bundle (`model/`, `model-multimer/`, fetched
once by `cpp/featurise/fetch-weights`), read as it is - its codes decoded on the device - through a
WEIGHT WALK (cpp/featurise/af2_weights.h): the bundle's manifest names every tensor by its AlphaFold
parameter path, and the walk derives from those names and shapes which strided parts of which bundle
tensors make each native one (the triangle projections and gates concatenated, the IPA heads split, the
22-row single projections cut to 21). It replaced `af2/maps/*.map`, written offline by a value
search over the checkpoints, and is byte-identical to all ten. The template
torsions' chi tables are compiled in (`src/chi_tables.cuh`). Chains are joined by `:`. `--template`
takes up to four comma-separated slots (PDB or mmCIF), tested by `python3 cpp/featurise/af2_template_gate.py`. Within each slot, `buildTemplate` aligns the
parts to their chains in atom37 layout (`1brs.pdb:A+D` is A onto chain 0, D onto chain 1).
`--template-search-chains=` with `--search` adds the best hit per listed chain to the first slot,
and `--job=` reads an AlphaFold 3 job with the page's reader. `af2 --tolerance=<A>` stops early by
the page's rule (ColabFold's compute_tol between passes, from the second on), and every fold writes
AlphaFold 3's `<stem>_confidences.json` / `_summary_confidences.json` beside its PDB (expected PAE,
pTM/ipTM, the token layout, contact probabilities where the weights carry a distogram head). The page's monomer bundle carries the templates' single features too (`templateSingle`, float32,
added by `tools/append_template_single.py` without touching a published shard - the exporter's
section scopes had missed them): 5CAJ with its own crystal is 0.217 A / pLDDT 97.22 against
DeepMind float32's 0.205 / 97.4, and 2.531 / 74.5 without them. The int5
cost elsewhere is small - 6MRR 1.900 A / 84.58 against 1.882 / 85.17. Input flags (`--recycles`,
default 3, `--max-msa` 512, `--max-extra` 1024, `--seed`) go to the featuriser and the rest to the fold, which
runs on the fast path unless `--exact` is given.

## What it computes

The embedder (relpos, recycled pair and first row, the recycled distogram); the extra-MSA stack (4
blocks, global column attention); 48 Evoformer blocks; the template embedder:
- the multimer's: unit-vector and backbone-frame features, a 2-block pair stack, and the
  embedding of a BLANK template even when none is given, because that embedding is not zero;
- the monomer's: a 2-block pair stack, point attention over template slots, and torsion-angle MSA
  rows.

Also the structure module (IPA, 8 layers, side chains through the rigid groups), and the heads:
pLDDT, PAE with pTM and ipTM, the distogram, and masked MSA. The output is a PDB with pLDDT in the
B-factor column, one chain per `asym_id`.

## Exactness

`oracle.py` runs the reference's `RunModel.apply` on the features `export_input.mjs` wrote, in
strict float32 (`jax_default_matmul_precision=highest`, XLA attention). It taps every seam by
re-running with fewer blocks; a 0-block stack is one identity block with its output projections
zeroed, because `layer_stack` cannot be empty. `af2 <data> --oracle=<data>/oracle` compares as it
goes.

| input | float32 atoms | `--fast` atoms | pLDDT |
|---|---:|---:|---|
| 59 residues, 512-row alignment (monomer) | 1.3e-6 | 1.4e-3 | 96.60 both |
| 1BRS A:D, single sequence (multimer) | 2.5e-6 | 5.5e-3 | 36.55 / 36.56 |
| 1BRS A:D with its crystal (multimer template) | 4.5e-7 | 3.9e-4 | 92.86 both |
| 5CAJ with its crystal (monomer template) | 2.0e-5 | 1.2e-3 | 47.41 both |
| model_1_ptm, four recycled passes (`--passes 4`) | 1.2e-6 | | |

In the original measurements above, intermediate relative RMS errors were 1e-8 to 5e-7 in
float32 and 1.5e-5 for monomer template torsion rows. Torsions use double precision except
for masked frames with two leading zero points in `--exact`. Those follow GPU JAX float32
arithmetic because the template projection still reads the angle. At strict template distance
bin edges, `--exact` also rounds each squared component before summing.

## `--fast` (the default since 2026-11-16; `--exact` is the float32 oracle path)

- f16 tensor-core GEMMs through cuBLASLt, with bias and ReLU in the epilogue and residual adds as
  beta.
- af3's flash attention for every 16- and 32-wide head. The extra stack's 8-wide heads run unpadded on
  the kernel's D 8 form where it applies (unmasked, from Ampere on), and are padded to 16 elsewhere.
- q/k/v/gate as one GEMM straight into the flash layout.
- A strided copy of the kernel, so column attention and the ending node read their tensor where it
  lies and write into the residual's layout, with no transposes.
- The triangle's three projections as one GEMM, a channel-major centre norm, and a batched f16
  contraction.
- The MSA transition's second bias carried by the product, through a ones column.
- The flash, grid-output and transition kernels accumulate in f16 (`LF_ACC16`, AF2's binary only: P against max + 8,
  16 fewer registers a thread) - an approximation beyond f16 storage, which AF3's binary leaves off because its
  rounding grows with the key count.

Two things listed here before run in BOTH paths, because they do not change the arithmetic: masks that are all ones
are skipped (they add 1e9 (1 - 1) = 0 to every logit; the f32 path skips them too since 2026-11-15), and CUDA graphs
from 2 passes up, captured while the GPU runs the pass before (below) - gated on there being no `--oracle`, not on
`--fast`.

On the A100, 5CAJ (261 residues, 512 + 1024 rows):

| | steady pass | four passes |
|---|---:|---:|
| native `--fast` | **444 ms** | **2.02 s** |
| af3-any-model JAX AF2 (bf16) | 637 ms | 2.55 s |

**Against ColabFold 1.6.3 with its Pallas kernels** (`--use-fast-kernels`), re-measured 2026-10-05 on
this A100: model_1_ptm, 4 passes with early stop off, no relax, exact lengths, 512:1024 alignment
budget, warm (ColabFold's per-model `took` on a repeated length, its compile excluded; native's fold
time after its warm-up pass, median of five; re-run after the 2026-10-05 overnight kernel work). Peak is GPU memory over idle, sampled at 100 ms
(ColabFold with `XLA_PYTHON_CLIENT_PREALLOCATE=false`; its single-sequence figure is the run's peak,
so the 522-residue one). (The harness was a short local script beside each binary: ColabFold timed on its second, warm copy of a query.)

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| native AF2, now | **0.086 s** | **0.39 s** | **1.37 s** | **1.46 s** |
| native AF2, 2026-10-03 | 0.11 s | 0.68 s | 2.67 s | 1.73 s |
| ColabFold 1.6.3, fast kernels | 0.2 s | 1.2 s | 4.6 s | 3.2 s |
| native's speed-up | ~2.3x | 3.1x | 3.4x | 2.2x |
| peak, native | 1.2 GB | 1.6 GB | 2.8 GB | 3.2 GB |
| peak, ColabFold | — | — | 3.2 GB | 3.3 GB |

Longer single chains (5CAJ repeated 4, 6, 8 and 10 times; native median of three, ColabFold its warm
second copy, each length its own process):

| | 1,044 res | 1,566 res | 2,088 res | 2,610 res |
|---|---:|---:|---:|---:|
| native AF2 | **6.4 s** | **16.5 s** | **34.3 s** | **61.0 s** |
| ColabFold 1.6.3, fast kernels | 19.4 s | 47.2 s | 80.7 s | 178.1 s |
| native's speed-up | 3.0x | 2.9x | 2.4x | 2.9x |
| peak, native | 7.2 GB | 10.5 GB | 16.7 GB | 24.6 GB |
| peak, ColabFold | 5.8 GB | 9.8 GB | 14.9 GB | 22.7 GB |

Native spends memory the card has whenever that makes it faster. Grid attention runs over every row in
one pass when the device has the room for its buffers and for the triangle multiplication's whole form
beside them (`roomFor`, free memory at the time); it was capped at a fixed 32nd of the card, which chunked
it from ~1,100 residues on 40 GB with 25 GB free - 17.5 / 35.9 / 63.7 s at 1,566 / 2,088 / 2,610 then,
peaks 7.7 / 11.7 / 16.7 GB. Taken alone, without reserving the triangle's room, it starved the triangle
into its blocked form at 2,610 and the fold went to 104 s. The rest of what native keeps or gives back
by length (the embedder's chunks, stage scratch released past a 64th of the card) was measured at no
time either way here, so it stays lean. Every lean form forced (`--big`, since removed in 6809482, which also turned on
the costly ones such as parking the residual in host memory) is 3.6 GB at 11.4 s at 1,044 against 7.2 GB
at 6.4 s. On a smaller card the chunked forms come in by themselves where the memory runs out.

The earlier table had ColabFold's 261-residue fold at 2.1 s; it measures 1.2 s now under either
allocator and the other three of its numbers are unchanged, so that cell was the outlier. Native
uses the page's int5 weights with TF32/f16; ColabFold DeepMind's float32 with bf16 and its kernels;
both fold 6MRR and 5CAJ to within 0.02 A of each other against the crystal.

`fold`, sequence to PDB in a cold process: 6MRR **0.59 s** (110 ms of it the fold), and 5CAJ with
its 7907-row alignment 2.47 s. On success `af2 --detach-output` prints `af2: done` and closes stdout,
so `fold` returns while the driver releases the device (0.16 s). Weights are read with `pread`
rather than mapped (af3's loader).

### The deep outer product mean: FP8, and its output read in place (2026-10-15)

The deep form (more rows than `OPM_SHALLOW`) contracts the rows into a product laid out `[i][a][j][b]` (f16, scaled by
2^-k), and used to permute it to `[i][j][a][b]`, project it to an f32 Y and add Y into the pair (`opmAddK`). From Ampere
on, `opmOutK` reads the product where it lies instead: af3's 128 x 128 tensor-core main loop (`tgMain`, given a row
stride of 32 and a chunk stride of L * 32, so that each 32-wide k chunk is one `a`) and an epilogue that adds
(bias + 2^k y) / (1e-3 + norm) into the pair. No permuted copy, no f32 Y, no `opmAddK`. A T4 keeps cuBLAS and the permute.

On a card with FP8 tensor instructions (`fp8Tensor`: compute capability 8.9 on; `--no-fp8` keeps f16) the
contraction itself is e4m3. Both projections are transposed to `[L*32][rows]` and padded to 16 rows (`opmToF8K`), and
cuBLASLt's TN FP8 GEMM writes the f16 product.

At 508 clusters, 5,120 extra rows and 4 passes, interleaved, two rounds each (fold time):

| | 600 res | 1,000 res | 1,500 res | 2,500 res |
|---|---:|---:|---:|---:|
| RTX PRO 6000 (Colab G4), f16 + permute | 3.47 s | 8.00 s | 17.16 s | 54.14 s |
| RTX PRO 6000, FP8 + permute | 3.30 s | 7.60 s | 16.31 s | 51.63 s |
| RTX PRO 6000, FP8 + read in place | **3.08 s** | **7.05 s** | **15.16 s** | **47.85 s** |
| A100, permute | 5.26 s | 12.91 s | 25.15 s | |
| A100, read in place | **5.01 s** | **12.23 s** | **23.50 s** | |

At 1,000 residues on the A100, `opmOutK` is 549 ms of the fold where the permute alone was 605. On the G4 it is 296 ms,
and the FP8 contraction is 710 ms where the f16 one was 1,077.

Drift against the f16 + permute build: 5CAJ (7,907-row alignment) 0.016-0.018 A, 1TIM (16,469 rows) 0.013-0.014 A, pLDDT
and pTM unchanged to 0.02 and 0.0002. On the A100 the kernel alone moves 5CAJ 0.011 A (a different summation order). The
operands rounded through e4m3 on the A100 (which has no FP8) move it 0.010-0.012 A, so that is the e4m3 rounding and
not the GEMM. The L4 (sm_89) takes the same path and the same cuBLASLt kernels (`sm89_xmma_gemm_e4m3...`), but it was
not run.

**Tried and not taken: the FP8 GEMM into bf16.** Asked for an f16 product, cuBLASLt picks a 64 x 128 tile, and for a
bf16 one 128 x 128, which is 708 -> 652 ms of the contraction at 1,000 residues on the G4. `opmOutK` then reads bf16
(a bf16 MMA in `tgMain`, the output weights rounded to bf16). The folds: 3.02 / 6.89 / 14.85 / 47.14 s (f16) against
3.02 / 6.85 / 14.78 / 47.24 s (bf16) at 600 / 1,000 / 1,500 / 2,500 residues, so 0.6% at best and slower at 2,500. The
fold moves 0.016-0.027 A (5CAJ, 1TIM) where the f16 product reproduces the shipped build exactly.

**Emulated and not taken: the MSA stack's GEMMs in FP8.** The main MSA's q/k/v/gate projections (~527 ms of a
1,000-residue fold on the G4) and its transition's first layer (~388 ms) could take e4m3 operands (the LayerNorm
writing e4m3, the weights at a power-of-two scale, the output f16/bf16). Emulated on the A100 by rounding exactly those
operands through e4m3: 5CAJ and 1TIM with their alignments move 0.025 / 0.015 A, but from a single sequence 6MRR moves
0.044 A and 1QYS 0.039 against 0.014 for TF32 off (`AF2_NO_TF32`, an arm removed in 40aeaf6: `--exact` is the float32 path), and 5CAJ (pLDDT 31, undetermined) 2.44 A against
0.36. Each half alone is already past TF32: the transition 0.021-0.026 A, the projections 0.020-0.036 A. The OPM's FP8
never reaches a single-sequence fold (one row takes the shallow form); these GEMMs would.

**Tried and lost:** an FP8 GEMM batched over i with m = 32, writing `[i][j][b][a]` straight into the output GEMM's
input with the output weights' rows swapped once. It took 3.43 / 8.24 / 20.10 s on the G4, against 3.30 / 7.59 / 16.27 s
for the permute, at 600 / 1,000 / 1,500 residues: the 32-wide tile wastes most of the tensor core.

### The extra stack's 8-wide heads, unpadded (2026-10-15)

The extra MSA stack's row attention has 8 heads 8 wide, and was padded to 16: the q/k/v/gate projection wrote 512
columns where 256 carry anything, and the flash kernel ran 16-wide MMAs over zeros. `flashGrid2R` now has a D 8 form:
m16n8k8 MMAs for Q K^T, one n8 tile for P V, unpadded 16-byte K and V rows (eight to a conflict-free 128 bytes), and
the 32-wide form's geometry and speculative softmax. It takes the call where the attention is unmasked and cp.async
double-buffers (`flashNarrow`), so `attnWeights` leaves those heads unpadded there. A masked extra stack and a T4 keep
the padded heads.

At 1,000 residues and 5,120 extra rows the kernel is 704 -> 532 ms on the A100 and 393 -> 291 on the G4. The q/k/v/gate
GEMM saves another ~50 ms. The kernel does not halve because at D 8 it is bound by the softmax, not the MMAs. Fold time,
interleaved, two rounds each:

| | 600 res | 1,000 res | 1,500 res | 2,500 res |
|---|---:|---:|---:|---:|
| A100, padded | 5.00 s | 12.22 s | 23.47 s | |
| A100, unpadded | **4.93 s** | **12.00 s** | **23.38 s** | |
| RTX PRO 6000, padded | 3.09 s | 7.03 s | 15.03 s | 47.71 s |
| RTX PRO 6000, unpadded | **3.02 s** | **6.90 s** | **14.78 s** | **46.98 s** |

5CAJ moves 0.011-0.014 A and 1TIM 0.021 A. Geometries measured at 1,000 residues on the A100 (kernel ms): 64-key tiles
577 and with SPEC 532 (taken), 32 keys 579, 96 keys 573, 128 keys 602, four warps one row 578, four query tiles a warp
579; with SPEC, four rows a block 816 (two warps) and 634 (one), eight rows 928, four warps two rows 808. Those forms
are past the launch bound's four warps, so they lose their register cap and their occupancy.

### The triangle multiplication's contraction in FP8 (2026-10-15)

On a card with FP8 tensor instructions, the fused triangle multiplication contracts in e4m3, as af3's does. The
input kernel writes a and b as e4m3 in the outgoing layout for both directions (the incoming one reads the pair
transposed, RectMap's T), on a plane padded to 16, and `triContractTN` writes the bf16 product. The same form in bf16
reproduces the shipped fold exactly on the A100 (0.000 A on 1QYS, 5CAJ and 1TIM), which checks the transposed layout
on a card with no FP8.

| | 600 res | 1,000 res | 2,500 res |
|---|---:|---:|---:|
| RTX PRO 6000, bf16 contraction | 3.02 s | 6.87 s | 46.72 s |
| RTX PRO 6000, FP8 | **2.96 s** | **6.74 s** | **43.32 s** |
| L4, bf16 contraction | 20.7 s | 58.8 s | |
| L4, FP8 | **20.6 s** | **56.1 s** | |

Drift against the bf16 contraction: 5CAJ and 1TIM with their alignments 0.016-0.023 A, 1QYS from a single sequence
0.018 (G4) and 0.027 A (L4), with pLDDT and pTM within 0.2 and 0.002. Single-sequence 5CAJ, which is undetermined
(pLDDT 31), moves 0.43 A (G4) and 0.72 A (L4), against 0.36 for TF32 off on the A100. Emulated on the A100 (a and b
rounded through e4m3), 1QYS moves 0.032 A against TF32's 0.015 and its RMSD to the crystal is unchanged (1.229 ->
1.222 A).

### The extra stack's column global attention and row attention, fused; two input kernels' latency (2026-10-18)

The extra stack (5,120 rows at 64 channels) was a quarter of a fold at 261 residues: 22.3 ms a block, of which the
column global attention was **7.9 ms** - eleven f32 passes over the extra MSA (transposed to columns and back, a
LayerNorm, the attention one block a column recomputing every key and value from 64 channels, the gate and output
GEMMs and their bias passes). It is four kernels now, on the MSA in its own layout (src/globalattn.cuh): the LN and
`[k | v | gate]` on the tensor cores with the masked column sums for the query, the query, a block a column's online
softmax over its 16 key-and-value floats a row, and the gated output projection added into the MSA. **~0.6 ms a
call.** Its column sums were atomics at first, and that was not the 0.01 A it first measured: four more runs of 5CAJ
with its alignment read pLDDT 95.05-95.51, one 0.16 A from the others (recycling carries the order's rounding). Each
row block writes a slab the query kernel sums in order now - byte-identical run to run, the same 1.19 s. The extra row attention takes af3's `gridInK` at 64 channels for its LN
and q/k/v/gate (one pass where a LayerNorm pass and cuBLAS's GEMM were) and `projAdd64K` for its output projection
into the f32 MSA (one pass where cuBLASLt's f32-output GEMM ran a GEMM and then its epilogue over the whole MSA).
🔴 The outer product mean's fused LN and projections (`lnGemmK`) held 128 rows at 256 channels, 67.6 KB a block, and
a T4 allows 64: every AF2 fold with an alignment died there on a Colab T4 until it took one row tile a warp where two
do not fit. A new fused kernel was rehearsed under `--smem-limit=65536` before a T4 round, until 6809482 removed
the hook; build for sm_75 and fold on a T4 now.

Two shared input kernels were waiting on loads they could have issued earlier: `gridInK` read AF2's gate bias from
global memory AFTER its MMAs, so the adds stalled on it (a fifth of the kernel's stall samples, Nsight Compute at 600
residues), and `triIn256K` read each weight fragment just before the MMAs using it (the helpers are `asm volatile`,
issued in the order written). Both read ahead now: `gridInK` 288 -> 191 ms over a 600-residue fold, `triIn256K` 2%,
**byte-identical** (AF3's gate unmoved to the digit).

A100, 4 passes, 508 clusters and 5,120 extra rows, a resident server's third job:

| | before | after |
|---|---:|---:|
| 5CAJ (261 res, its 7,907-row alignment) | 1.522 s | **1.404 s** |
| 600 res, single sequence | 1.74 s | **1.67 s** |
| 600 res, 6,000-row alignment | 4.87 s | **4.57 s** |
| 1,000 res, 6,000-row alignment | ~11.9 s | **11.27 s** |
| 1,500 res, 6,000-row alignment | | 25.1 s |

5CAJ against its crystal 1.81-1.84 A on three seeds either way, pLDDT and pTM unchanged.

The flash kernel (`flashGrid2R`, every 32-wide attention here and AF3's pair attention) now issues its first key
tile's copies before reading its queries, which they overlap - each block waited on the two in turn, and at 261
residues a block has only five key tiles to hide it behind (a tenth of the MSA row attention's stall samples) - and a
warp whose query rows all lie past n (the last query tile's padding) takes the loads and barriers and no arithmetic.
At 261 residues the MSA row attention 116.3 -> 109.7 ms a fold, the triangle attention 72.8 -> 68.9, the extra stack's
8-wide one 69 -> 65; ~1% at 600. Bit-identical (AF3's gate to the digit). What is left at short n is the kernel's
fixed cost a block - the queries, the pipeline's fill, the gate's epilogue - over few key tiles, at three 4-warp
blocks an SM (168 registers and 51 KB each); 48-key tiles, which pad less, measured no better.

On Colab's RTX PRO 6000 (G4), the same settings, a cold process's fold: 5CAJ 0.933 -> **0.845 s**, 600 residues deep
2.89 -> **2.69**, 1,000 deep 6.57 -> **6.21**, 1,500 deep 13.98 -> **13.37**, 2,500 deep 39.96 -> **38.76**; 5CAJ against
its crystal 1.82-1.85 A on three seeds.

**And a block walking several MSA rows** (`ITEMS` row groups a block, the next group's first key tile in flight under
the last one's final tile and epilogue): slower, 110 -> 142 ms of the row attention at 261 residues and 366 -> 449 at
600 with two groups a block. The kernel sits at the 168 registers that hold three blocks an SM; the per-group state
spilled (a 192-byte stack frame against 80), and raising the cap costs the third block.

The flash kernel's gate (the sigmoid factor its epilogue reads per query) is copied into the stage the last key tile
leaves idle, under that tile's compute, where the epilogue read it from global memory and waited - for the 8-wide
heads (the extra stack: 68 -> 63 ms of a 261-residue fold, 228 -> 224 at 600) and the bias-free column attention
(294 -> 291 at 600). Not for the 64-key 32-wide forms (the MSA row and triangle attention): they sit at the register
cap and the copy loop spilled them further, 366 -> 396 ms at 600. Bit-identical.

The MSA16 stack's two attention output projections emit the NEXT module's LayerNorm (src/outln.cuh): the row
attention's writes the column attention's LN'd rows, the column attention's the MSA transition's, where each of those
ran a LayerNorm pass over the whole MSA. One kernel - the projection (bf16 MMA, 64 rows x 256 columns a block), then a
row pass adding bias and residual, rounding, writing the MSA and LayerNorming the rounded row - against cuBLASLt's
GEMM plus the pass it removes: roughly level per call (its residual loads, one row at a time, were 44% of its stall
samples until every row's load was put in flight first), so the fold gains little: 5CAJ 1.398 -> 1.389 s, 600 deep
4.565 -> 4.556, 1,000 deep level. 5CAJ 0.008-0.016 A from the previous build. The single-sequence 5CAJ gate case
(pLDDT 31, 18-21 A from the crystal across seeds) moved within its own seed spread and was re-recorded.

...and its row pass staged as the rounded 16-bit sums rather than f32 accumulators: the residual read into the stages'
memory, each accumulator plus bias plus residual rounded in place, the row pass reading the very values it wrote
before - 44 KB a block against 66.5 (three blocks an A100 SM, not two), 101.8 -> 93.4 ms over 5CAJ's 384 calls,
byte-identical. It takes f16 too, and a T4 (f16 MSA) was measured both ways: 32-row blocks (38 KB) 3% of the fold
behind cuBLAS's GEMM plus the LN pass, every block reading all of Wout; 64-row blocks with the next stage
register-staged (no cp.async there) still 0.9% behind. A T4 keeps cuBLAS.

cuBLASLt's other heuristic algorithms, timed against its first pick on the MSA's GEMM shapes (q/k/v/gate, the
transition's two, the output projection, at 261 and 600 residues): the first pick is the fastest of up to 16 in every
case, so autotuning `ltGemm` would buy nothing.

**Tried and taken back: the LN of a 128-channel row by four lanes rather than a warp** (two shuffle levels where
five were; `triIn256K` -11%, ~1% of a fold). Summing in another order is ~1e-7 apart, yet AF3's kitchen-sink job read
pTM lower on 10 of 12 seeds (mean -0.017) - unexplained, so not worth 1%. Nor the same LN vectorised four channels a
lane (1%, within the drift), nor 48-key tiles for the MSA row attention where 64 pad more (261 residues: no change -
its rate there is not the padding).

### The MSA stack's four GEMMs on the FP8 tensor cores (2026-11-13)

On a card with FP8 tensor instructions (`fp8Tensor`: compute capability 8.9 on; `--no-fp8` keeps f16) the MSA16
stack's row and column attention q/k/v/gate projections and the MSA transition's two layers run as e4m3 x e4m3 GEMMs
(src/fp8msa.cuh): the LayerNorm'd rows written e4m3 at x16 (on 5CAJ's alignment an LN'd row is 0.04-0.2 typical, 6.7 at
most, with 1% of it under 0.003 - e4m3 is normal from 2^-6), the weights once at a power-of-two scale that fills the
range, the transition's ReLU'd intermediate e4m3 at x8 (it reaches 22), each scale undone by the next GEMM's alpha or
carried by the bias, and each output what the next kernel reads: f16 q/k/v/gate for the flash kernel, bf16 into the MSA
for the second layer (beta 1, its bias in cuBLASLt's epilogue). The emitted LayerNorms (outln.cuh) write e4m3 too. On a
cuBLASLt without an epilogue on an e4m3 output, the first layer writes bf16 and a pass converts it.

Emulated on the A100 first (`LF_FP8_EMULATE`, a build switch: the e4m3 operands widened for the f16 GEMMs, an e4m3
output rounded from f16 - the roundings without the speed): the gate's determined cases within 0.01 A (5CAJ with its
alignment 1.826 against 1.830, templated 0.211 against 0.218, 1BRS templated 0.276 against 0.277, 6MRR x12 0.922
against 0.943), the unfolded ones (pLDDT 31-39) 0.1-0.8 A on 16-20. The earlier emulation (above, "Emulated and not
taken") was declined for moving single-sequence folds past TF32's drift; approximations of this size are taken now.

**Measured on a Colab RTX PRO 6000 (sm_120, CUDA 13).** `--no-fp8` turns off every FP8 form - the pair track's
e4m3 triangle attention and contraction too - so the arms below are "all FP8" against "none"; by the kernel tables the
MSA projections' share is ~6% of the alignment fold (the f16 q/k/v/gate GEMMs 121 -> 85 ms of a 4-pass fold, the LN
passes writing e4m3 a little cheaper). On this card the MSA transition keeps `fusedTransitionSplit256`: its cuBLASLt
refuses an FP8 GEMM with an e4m3 output (status 7, so the first layer would write bf16 and a pass convert it), and
that route measured 691 ms against the fused kernel's 646. Resident server, 4 passes, median of three repeats:

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| FP8 off (`--no-fp8`) | 53.3 ms | 194.7 | 729 | 717 |
| FP8 on, as first built | 59.8 | 194.3 | 661 | 646 |
| FP8 on, the triangle attention's e4m3 form from 256 residues | **46.6** | **188.1** | 661 | 646 |

The e4m3 triangle attention (flash8, with `gridInK` writing k8/v8) took the 68-residue fold 53 -> 60 ms - `gridInK` at
2.5x its time, `flash8` no faster than the f16 kernel over five key tiles - and was level at 261, so it runs from 256
residues. The gate's determined cases under FP8 within 0.01 A of the A100's f16 baseline (5CAJ with its alignment
1.834 / 1.818, templated 0.212, 1BRS templated 0.276); the twelve-copy 6MRR read pLDDT 78.4-79.0 against 79.4.

**And the MSA transition in one kernel on e4m3 MMAs** (`f8m::transition8K`, fp8msa.cuh; the FP8 cards' form, ahead of
`fusedTransitionSplit256` there): fusedTransitionSplitK's shape - a pair of warps shares 16 rows and splits each 32-column
chunk of the intermediate - with the LayerNorm'd rows e4m3 at x16 (taken as the column attention emitted them), both
weights e4m3 at their power-of-two scales and K-contiguous (W1 [I][C], W2 [C][I]: every fragment a plain ldmatrix over
16-byte pieces, there being no 8-bit ldmatrix.trans), the ReLU'd intermediate e4m3 at x8 in shared memory, the second
layer accumulated in f32 - in f16 it overflowed, the operands carrying scales of up to 448 each over 1,024 terms, and
every fold was NaN. 48 KB a block against the f16 kernel's 99, half its MMAs: on the RTX PRO 6000 **108 -> 70 ms** of the
4-pass alignment fold's kernels (653 -> 614 ms in all), the gate's 5CAJ-with-alignment case 682 -> 624 ms, its RMSD 1.830
as before; the templated cases 0.212 / 0.275, 6MRR 1.912. Resident server, one session, median of three repeats: the
alignment fold **671 -> 616 ms**, 68 residues 57 -> 50, 261 level (197).

So on that card, in one session (a card differs from the next by up to a tenth: compare within a session), the commit
before this pass (d7c589f) against now: 68 residues 62 -> 50 ms, 261 200 -> 197, 522 686 -> 665, 261 with its alignment
721 -> 616.

**And the pair track's two input kernels on e4m3 MMAs** (`f8p::gridIn8K`, `f8p::triIn8K` - fp8pair.cu, their host half
fp8pair.cuh): gridInK's and triIn256K's forms with the LayerNorm'd pair rows e4m3 at x16 (they peak at 4.7 on 5CAJ, measured),
the weights e4m3 at power-of-two scales and K-contiguous, m16n8k32 e4m3 MMAs, f32 accumulators scaled back before the biases,
and the f16 kernels' own epilogues (the flash layout with k and v e4m3 for flash8, the pair bias; the gated a/b planes and
t2). On the RTX PRO 6000, per 4-pass fold: the triangle input 27 -> 16 ms at 261 residues and 85 -> 53 at 522, the
attention input 50 -> 45 at 261 and level at 522 (its epilogue, writing v into flash8's transposed form byte by byte, is
what it spends there). Resident server, one session, two interleaved rounds against the build before them:

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| before | 49.0 ms | 189.9 | 657.5 | 606.7 |
| with both | 48.1-49.4 | 174.6-180.4 | 629.1-629.9 | 591.8-592.8 |

The gate under them as under the other FP8 forms (5CAJ with its alignment 1.825 A, templated 0.216 / 0.274, 6MRR 1.909;
the twelve-copy 6MRR at pLDDT 78.7 against 79.4).

🔴 **THE TWO KERNELS LIVE IN THEIR OWN TRANSLATION UNIT, AND THAT WAS THE WHOLE DIFFICULTY.** With them in af2.cu, nvcc
compiled their NEIGHBOURS differently: `transition8K` at 146 registers and 10% more instructions where it had 184 and
fewer (its PTX 2,159 lines against 1,645 - the front end's choice, not ptxas's), the MSA attention kernels 8-16% slower
in the kernel tables - and the alignment fold went 607 -> 620 ms with both kernels in, 601 with gridIn8K alone, 634 with
triIn8K alone, while each kernel on its own was faster. It was not the clocks (2.3-2.4 GHz and 420 W of 600 through
both arms, no throttle reason), not the shared-memory carveout (pinning the e4m3 kernels to the largest changed nothing),
not the FP8 weight preparation (traced: once a weight a process) and not e4m3 saturation (the rows peak at 4.7, 28 is the
limit at x16). Stubbing the two kernels' bodies out of af2.cu restored every neighbour's code, so they are compiled apart
(fp8pair.cu, with the few device helpers they use copied in; `build.sh` compiles and links a port's other `src/*.cu`),
and the fold gains what the kernels gain. A device kernel's code depends on the size of the unit it is compiled in; a
kernel added to a unit is measured against the whole fold, never its own line of the table alone.

**The MSA row attention on flash8, measured and not taken (2026-11-14).** The alignment fold's largest remaining
kernels are the MSA attentions (the row and column flash kernels ~170 ms of the 4-pass fold's 620 on the RTX PRO 6000).
af3's e4m3 flash kernel wants k and v e4m3 in its own layout, and on this card no cuBLASLt FP8 GEMM may write e4m3, so
the only route short of a hand projection GEMM (which lost to cuBLASLt at these shapes, above) is a pass converting the
f16 q/k/v/gate's k and v columns (kvToF8K) plus flash8's own v transpose (fp8VtK). Built and run on the row attention
(dense rows; the column attention is strided, which flash8 does not take): flash8 **79 ms against the f16 kernel's 87** -
a tenth, over 261-key rows that fill five key tiles - and the two passes **31 ms** (27.5 + 3.4), so the fold went **620 ->
646 ms** (two interleaved rounds: 620.4 / 619.6 against 655.1 / 645.8; 68 / 261 / 522 unmoved within the drift; the gate's
folds unchanged). The conversion is three and a half times the saving, and an e4m3 k/v written by the projection itself
needs a GEMM cuBLASLt will not run. Reverted; the f16 flash kernels stay for the MSA stack.

**And the pair transition on e4m3 MMAs, and the triangle's gate e4m3 (2026-11-14).** `f8p::pairTransition8K` (fp8pair.cu, the
pair's own unit) is transition8K's form re-laid for 128 channels - the LayerNorm'd pair rows e4m3 at x16 (ln8Rows), W1 [I][C]
and W2 [C][I] e4m3 and K-contiguous, the ReLU'd intermediate e4m3 at x8 in shared memory, a pair of warps sharing 16 rows and
splitting the chunk, f32 accumulators (32 a lane, 105 registers) - at EIGHT row tiles a block (16 warps, 128 rows: the f16
kernel's sm_12x geometry). On the RTX PRO 6000 at 522 residues it is **37 ms of the 4-pass fold's kernels against the f16
kernel's 51**; at four tiles it was 48 and the fold did not move at all (610 ms with it, 610 with the e4m3 gate alone), so
the tile is the whole of it. And `triangleOutK` takes its gate t2 as e4m3 (fused256.cuh's T2, which ESMFold2's FP8 triangle
already used; `triIn8K` writes it so): that kernel reads and writes 1 KB a pair row - the bf16 product, the gate, the pair
in and out - at **1.5 TB/s of this card's 1.8**, so it is at the memory and an e4m3 MMA could not move it; halving the
gate's bytes took it **81 -> 66 ms** at 522 (the input kernel writing half the gate bytes, level). Resident server, one
session, two interleaved rounds:

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| before (87d4f9a) | 52.0 ms | 179.3 | 631 | 619 |
| with both | **47.9** | **168.3** | **597** | **586** |

The gate's determined cases as under the other FP8 forms (5CAJ with its alignment 1.814 A, templated 0.212 / 0.272, 6MRR
1.901); the undetermined ones move (5CAJ from its sequence 19.5 -> 23.5 A at pLDDT 31, 1BRS 16.2 -> 16.8), and the
twelve-copy 6MRR reads 0.894 A at pLDDT 78.2 against 79.4 - the same folds at four tiles and at eight, to the digit. (In
af2.cu's unit, where only the gate's instantiation changed, the MSA flash kernels read 12 and 6 ms faster and transition8K
8 - the unit's codegen moving the other way this time; the kernel tables above are the per-kernel truth, the fold the sum.)

So on that card, the commit before this pass (d7c589f) against now, in one session each (a session differs from the next by
up to a tenth): 68 residues 62 -> 48 ms, 261 200 -> 168, 522 686 -> 597, 261 with its alignment 721 -> 586.

**NVFold 1.6.0 on the same card and inputs** (its evaluation package, `predict --repeat 5 --early-stop off
--recycles 3`, the warm repeats' `call_seconds`; the same FASTA and A3M, its own featurisation): **60 / 254 / 790 /
915 ms** at 68 / 261 / 522 / 261 with the alignment, against this port's 47 / 188 / 662 / 646 - 1.2-1.4x. (Its
glibc 2.38 binary does not run on this box's 22.04; the recipe is in the scratchpad's af2bench/run_nv.sh.)


**And the same comparison on a T4 (Turing, sm_75), which runs none of it.** Every FP8 form here is gated on
`fp8Tensor()` (compute capability 8.9 and up), so a Turing card takes only what is NOT gated: `deviceMemInfo`'s
cached answer, and whatever nvcc's codegen of the neighbouring kernels moved when the e4m3 kernels went into
translation units of their own. d7c589f against HEAD, both trees built and benched in ONE Colab T4 session with the
arms interleaved, three folds an arm, median of the repeats: **68 residues 225.4 -> 221.1 ms, 261 residues 2079.1 ->
2014.4 (-3.1%)**. At 261 the two arms do not overlap at all (2062 / 2073 / 2085 against 1995 / 2012 / 2017); at 68 the
margin is inside the first fold's own spread. More than the 0-2% a card running none of the new kernels was expected
to move, which is the translation-unit trap paying rather than costing for once.

### A single sequence's outer product mean in a kernel of its own (2026-11-29)

With one unmasked MSA row the update is `pair[i][j] += inv * (left[i] . T[.][j] + b)` with K = 32, so the work is the
pair's read and write. It ran as a cuBLASLt bf16 GEMM into the bf16 pair, both f16 operands split in two to keep their
bits (K 136), on a one-stage 256 x 128 tile: 47.5 us a call at 261 residues and 156 at 522, where ColabFold's Pallas
kernel for the same step (`opm_update`) takes 21 and 110 - found by profiling the two side by side. `opmUpdate1K`
(evoformer.cuh) feeds the f16 operands to the MMAs as they are, accumulates 16 x 128 outputs in f32 and adds the
residual in f32: a block is 64 rows i of one column j. Warm folds, 4 passes, A100: 68 / 261 / 522 / 1,044 residues
59.5 -> 57.5, 287.2 -> 279.7, 1058 -> 1045, 5205 -> 5165 ms; with an alignment unchanged (another path). 2 or 4 warps
and 1, 2 or 4 columns a block are level. A determined fold moves 0.015 A (a 68-mer) and 6MRR 1.904 -> 1.907 A; the
undetermined 5CAJ from its sequence 19.54 -> 18.98 A (pLDDT 31.3 -> 31.4), re-recorded.

**The attention's blocks, a row's heads back to back** (`FA2_HEAD_FAST`, flashGrid2R's `sw < 0`; AF2's binary only).
The projection interleaves the heads in each position's record, so a head's q, k, v and gate are 64-byte pieces - half
of each 128-byte line it pulls. The grid ran one head's rows, then the next head's: by the time a row's second head
ran, its lines had left L2. With the head the fast index the other halves are still there. Bit-identical (the same
blocks in another order): 261 / 522 residues 279.7 -> 277.0, 1045 -> 1042 ms, 261 with a 512-row alignment (the MSA row
and column attention take the same kernel) 1065.6 -> 1057.0; level at 68 and 1,044.

**The wide pair kernels from 113 residues, not 80** (`AF2_WIDE_L`). Below, the small forms (triInK, triOutPK, the
4-warp gridInK) are the faster set: 80 / 88 / 104 / 112 residues 68.8 -> 60.1, 74.4 -> 70.2, 79.2 -> 75.0,
82.0 -> 77.7 ms; at 120 the wide forms lead (93.4 against 94.7). Undetermined folds move 0.06-0.13 A.

**A pair kernel's time is a staircase in the pair's size** - measured, nothing taken. The blocks an SM holds are few
(triIn256K four of 128 rows, 432 on the card), a wave of them takes one block's latency whether full or not, and the
blocks left over start only when the first wave ends: triIn256K takes 70 us at 421 blocks (232 residues) and 97 at 450
(240), then nothing more until 648; triangleOutK steps at 864 and 1,296 blocks, gridInK at 540 and 675. A fold: 232 /
240 residues 212 / 242 ms, 256 / 264 260 / 280, 288 / 296 311 / 341. A work queue would not change it (the leftover
tiles still wait for a slot), only tiles a fraction the size would, and those lose more than they save (the 64-row
triangle input kernel above).

Not taken, measured the same day: the triangle input kernel on 64-row blocks or 8 warps for a mid-sized pair (261
residues 287.2 -> 288.7 and 294.1 ms), and the attention's leftover queries (n mod 64) on a one-tile-a-warp launch of
their own (261 residues 279.8 -> 296.3 ms, 522 1045 -> 1090: a second launch cannot overlap the first, and its blocks
walk every key alone - Pallas gets this from one launch with a branch on the block index).

**A single sequence's MSA track** (2026-11-29, from colabfold-kernels' `small.py`, where the idea was found).
Two changes. The column attention's one-key shortcut - its softmax over one key is 1, so the output is the gated
value: a value-and-gate GEMM and the output kernel's VG form, no attention kernel - ran only past 262 residues and now
runs at every length (68 residues 57.7 -> 57.1 ms, 128 95.2 -> 93.4, 256 259.3 -> 255.8, 261 277.0 -> 274.3). And up
to 128 residues the MSA's GEMMs run in `smallGemmK` (smallmsa.cuh): a block owns one 16-column tile of the weight
and 32 rows, so the weight is read once across the grid - the q/k/v/gate projection 6.4 -> 5 us at 72 rows, the
value-and-gate GEMM 6 -> 4.3, the transition's two 14.9 -> 14.0; the column attention emits the transition's
LayerNorm'd rows f16 for it. Together: 68 residues 57.7 -> 55.9 ms, 80 60.1 -> 58.3, 96 71.5 -> 69.9, 112 77.7 -> 75.7.
Past 128 rows cuBLASLt's GEMMs are level (136, 168, 264 rows) or ahead (528: 1043.6 -> 1048), so the kernel stops
there. 🔴 It pays far less here than in Pallas (57 -> 52.5 ms at 68 residues there), where what it replaced was a
GEMM and two or three elementwise kernels a projection; here each was one cuBLASLt GEMM already. Measured on the way:
the LayerNorm inside the kernel (7.8 us, every column block norming its rows again, against 2.7 + 5 apart), bf16
rows converted in the kernel (8.6 against 5.6 us from f16 rows), 1,024-wide rows loaded and stored a chunk at a time
(15.5 us; 8.4 by asynchronous copies), two and four column tiles a block, and 64 rows a block - each level or behind.

Not taken, 2026-11-29 (the step from 232 to 240 residues is three kernels going from four blocks an SM to five:
triIn256K 70 -> 97 us, gridInK 67 -> 81, triangleOutK 57 -> 71): the triangle input kernel on three row tiles a warp
(192-row blocks, three seated: 232 / 240 / 248 / 256 / 296 residues 211.6 -> 224.4, 240.6 -> 242.0, 251.3 -> 252.3,
258.0 -> 260.5, 338.5 -> 349.5 ms; only 288 gains, 309.9 -> 305.8), and its rows normed a round at a time (25 KB a
block, six seated: 211.6 -> 213.4, 240.6 -> 245.1, 251.3 -> 256.0, 258.0 -> 262.8, 261 residues 277 -> 282).

### CUDA graphs from two passes, captured behind the pass before (2026-10-26)

Every pass after the first replays one graph of its ~1,500-1,700 kernels, which closes the gaps between launches - ~2 ms
a pass at any length. The old rule (8 passes) captured at pass 1, on the critical path whenever anything waited on pass
0, and the page's early stop (0.1 A, on by default) syncs after every pass. The capture (~5 ms of host time, ~2.3 to
instantiate) now runs right after pass 0 is launched, while the GPU runs it; a shape the process has not folded runs
pass 0 slowly on the host (its scratch grows), so it captures during pass 1 instead, one replay fewer. The warm-up fold
captures and drops one graph. A100, resident server, 4 passes at 508:1024, two interleaved rounds (new = the process's
first fold at that shape, repeat = the median of the next three), PDBs byte-identical to `--no-graphs` (every pass
launched; the arm was removed in 4224eb4):

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| repeat, no graphs | 64.7 ms | 313.7 | 1103.7 | 1087.3 |
| **repeat, graphs** | **58.4** | **307.4** | 1100.8 | 1082.8 |
| ...early stop 0.1 A, no graphs / graphs | 65.3 / **59.2** | 316.9 / **310.1** | | |
| new shape, no graphs / graphs | 69.6 / 70.2 | 332.1 / **325.9** | 1116.1 / 1113.6 | 1088.2 / 1085.7 |

(Found on branch argon-ptx, Round 5 Module 6, and ported.)

### What hand-written PTX taught (branch argon-ptx, 2026-10-25/26)

Four rounds on branch argon-ptx rewrote the fold's kernels in inline PTX, tuned on an A10. On this A100 they bought 0-4%
(261 residues 314 -> 301 ms, 5CAJ with its alignment level), and their tensor-core GEMM lost to cuBLASLt (its kernels'
tensor pipe 51-55% busy against cuBLASLt's 75-78%, so on compute capability 8.0 that branch hands GEMMs back to
cuBLASLt; on the A10 it had won). Five rounds of measurement, all on argon-ptx's af2/README.md:

- **The ceiling is ~1.5x, and not reachable.** Nsight Compute over ~450 launches mid-fold: every kernel at 80% of its
  busiest unit (tensor pipe, DRAM, shared memory, SFU) - more than cuBLASLt's own GEMMs reach - would make a fold 1.50x
  faster at 522 residues and 1.48x at 5CAJ+MSA. The rest of the way to the FLOP floor (~3.6x) is softmax, LayerNorm
  and memory passes: the computation's layout, not how its instructions are scheduled.
- **The kernels are latency-bound, not throughput-bound.** They issue in 21-50% of cycles; the leading stall is `wait`
  (a fixed-latency MMA dependency) at 2.5-3.9 warps a scheduler. ptxas allocates and schedules whatever PTX it is
  handed, so PTX cannot reach that, and SASS could not either: the triangle attention's loop peaks at 127 live
  registers, so four blocks an SM (128) spill five loop values reloaded at the top of each tile, 15% slower, and no
  register is free to hoist them (CuAssembler round-trips the kernel, but mis-encodes every LDGSTS - reassemble
  nothing whole).
- **What paid was keeping the card fed** - the two sections below: graphs (~2 ms a pass) and five models at once.
- **Measured and not taken:** smaller row tiles or split output columns for the pair kernels at short lengths (a
  short call is a ~10-15 us chain whatever its blocks do); other tilings of the MSA row attention (the shipped one is
  fastest); an INT8 triangle contraction (its per-row scales need a quantising pass costing what it saves).
- **Two process lessons:** that branch broke the T4 build (sm_80-only PTX conversions) with every gate here green -
  `npm run test:t4-build` now compiles each port for sm_75 - and its fastest round broke resident-server folds that
  every per-process gate passed - `test:native` now folds jobs again on warm servers after other jobs.

### AlphaFold 2's five models at once, on threads of one process (2026-10-26)

A short fold leaves most of the card idle: at 68 residues the pair kernels launch 73-81 blocks on an A100's 108 SMs,
and a call is a fixed ~10-15 us chain whatever its blocks do. The page's "All 5" folds one input through five models,
one job after another. Separate processes are separate CUDA contexts, which the GPU time-slices (five at once, no
MPS: slower than in turn); one process's streams overlap, and every AF2 thread already has its own
(`STREAM` is `cudaStreamPerThread`, built `--default-stream per-thread`). So:

- `cf-af2 --multi <args> :: <args> :: ...` runs each group's `foldMain` on a thread - its own bundle and
  delta, warm-up and `--serve` directory. Every mutable global and function-level static the AF2 build reads is
  `LF_TLS` (`thread_local` in this binary only: AF3's cuBLAS warm-up and weight-upload threads read them as the
  process's, so there it is nothing).
- A device-wide synchronisation on one thread while another captures its graph breaks the capture, so the capture
  and every `cudaFree`, `cudaMalloc`, `cudaMallocHost`, `cudaFreeHost` and `cudaDeviceSynchronize` on this path hold
  one process-wide `CAPTURE_MU` (`lfFree`, `lfMalloc`, ...).
- Each thread writes its own job's log: `serveJobs` sets `lfio::log` instead of `dup2` on the process's stdout and
  stderr (the AF2 build reads stdout, stderr and printf through it), syncs its own stream rather than the device
  after a job, and the frame tap's thread takes the offering fold's log for its pass lines.

python/localfold/worker.py runs "All 5" on one `--multi` server (`MultiServer`) when its first job comes - on CUDA, at
most 400 residues (`SWEEP_MAX_RESIDUES`), with no template (models 3-5 have no template embedder) - streams that job's
passes live, and answers the other four jobs from the results and frames it kept (`sweep_key`: the job but its
family). A100:

| five models, one input | 68 res | 150 res | 261 res |
|---|---:|---:|---:|
| one after another (5x one fold) | ~325 ms | ~640 | ~1570 |
| **`--multi`, five threads** | **154** | **458** | **1347** |

| through the worker, five jobs | 6MRR warm | 6MRR cold | 1BRS A+D cold |
|---|---:|---:|---:|
| one model a job | 708 ms | 3,079 | 4,398 |
| **"All 5"** | **287** | **984** | **1,628** |

Every model's structure byte-identical to its job folded alone, at every length and through the worker; a lone fold
is unchanged (68 residues 58.3 ms, 261 306.6); the early stop per model; a changed job refolds; 522 residues folds one
model a job. (Found on branch argon-ptx, Round 5 Modules 8-10, and ported.)

## A deep alignment's featurisation (2026-10-08)

🔴 **SUPERSEDED THE SAME DAY: the featuriser is native now** (`cpp/featurise/af2-featurise`), its nearest-centre
search eight residues a 64-bit word and every recycle on its own thread - an 8000-row, 255-residue alignment
0.50 s against Node's 0.77, byte-identical - so the worker no longer sends the search to the card and the
`--nearest` round trip below is history. The record of the Node path:

The features are the page's own (shared/input/a3m-features.js, through export_input.mjs). For 5CAJ's 7907-row
alignment one recycle's featurisation was ~440 ms in Node - parsing and encoding the A3M 185, the nearest-centre
search 158, the rest ~95 - and the four recycles ran in four workers that **each parsed the whole A3M again**. Now
the alignment is planned once (parse, encode, profile, every recycle's masking) and the workers take only a
recycle's search and finishing: byte-identical (5CAJ, 1TIM's 16469 rows and the 59-residue fixture), 1.0 -> 0.74 s
here and **1.58 -> 1.25 s (5CAJ) and 2.0 -> 1.4 s (1TIM) on two CPUs**, a Colab T4's.

**And the nearest-centre search runs on the card where the machine has fewer cores than recycles** - the page's
device search (webgpu/input/nearest-centres.js) in CUDA (`--nearest=<out>`, a serve job; the zero-byte count and
the first-centre tie of the host loop, integers both ways). The exporter plans and writes the searches
(`--search-out`), the AF2 server assigns them, and the exporter finishes from the assignments (`--assignments`), its
plan held between the two requests by cuda/export_server.mjs's one process. Byte-identical; through a warm
exporter on two CPUs 5CAJ 0.99 -> 0.82-0.92 s and 1TIM 1.04 -> 0.92-0.99, and with thirty cores ~20 ms slower (the
round trips), which is why python/localfold/worker.py takes it only below as many cores as recycles
(`sched_getaffinity`, so a VM's or a `taskset`'s limit counts). A shallow alignment never takes it. Exercised end to
end by the gate's searched AF2 case on two CPUs (`taskset -c 0,1 python3 tools/check-native-worker.py --no-page`).

## Memory

Peak device memory, `--fast`: 783 residues from a single sequence **9.0 → 5.7 GB**; 5CAJ with
512 + 1024 alignment rows 4.5 → 3.5 GB. No slower either way.
- The transitions run in ~128 MB row chunks. The whole widened tensor was 1.26 GB of the pair track
  at 783 residues.
- The transition's f32 buffers are allocated only on the f32 path. Under `--fast` they were made and
  never touched: 1.9 GB at 783.
- The triangle multiplication's five projections are made in row chunks. a and b go to their
  planes and only the output gate is kept whole (`[pairs, 5C]` was 0.78 GB). The centre norm reuses
  the input norm's buffer.

The chunked GEMMs round differently. A converged fold is unmoved (5CAJ 0.000 Å). An unfolded one,
783 residues at pLDDT 34, lands somewhere else, 31.6 Å away, with pLDDT and pTM the same to four digits.
`--mem` prints what is in use after the Evoformer.

## Shared scratch, and its proof (2026-11-16)

`--fast` aliases each module's large scratch (>= 32 MB) to a slot other modules' buffers also use
(af3/src/common.cuh, SHARED SCRATCH; the families and their nesting are `SHARED_FAMILIES`/`SHARED_NESTED` in
af2.cu). A buffer in a family is a claim that it is dead outside its family's turn, and a fold cannot see a
claim that is false until another family writes the slot first - which depends on the length, the card and,
in a resident server, on which earlier job first made each buffer large. 🔴 **The claim is proved by a
scribble, never by a gate**: `python3 dev/scratch_proof.py` builds three TEST binaries of cf-af2
(`build.sh --define=LF_SCRATCH_PROOF=<0|1|2>`; the shipped binary has no switch, no flag and reads no
environment) and folds the gate's seven cases cold, and on resident servers in the gate's served order and in
816-residue -> 5CAJ (7,907 rows) -> 816-residue, holding every fold's ATOM records byte for byte to the
unshared control (0). Mode 1 fills every slot at each change of family, mode 2 does it with every family
buffer over 64 KB shared (a long fold's sharing on a short one), and the shipped build is compared too.
`--define=LF_SCRIBBLE_PATTERN=0xFF` scribbles NaN in f16 and e4m3 alike, `--define=LF_SCRIBBLE_LOG=1`
prints each buffer as it takes a slot (which says whether a path under proof ran at all), and
`--define=LF_SCRATCH_PROOF_FAMILIES='"ftr.,fatt."'` shares only those families - the bisection. Run it where
the path under proof runs: **the FP8 path only on sm_89 and newer** - the A100 that proved the families has
none, which is how 5476ba9's two e4m3 handoff buffers went unproved.

Run 2026-11-16, Colab L4 (sm_89, CUDA 13) and this A100:

| | L4 (FP8 path) | A100 (bf16 path) |
|---|---|---|
| control run twice | identical | |
| mode 1, 0x5A and 0xFF | identical, 7 cold + 12 served | **5CAJ deep alignment 45 A off**, cold and served, and the 816-residue job after it |
| mode 2, 0x5A and 0xFF | identical | **every case run but 6MRR's cold fold, 45-56 A off** (5CAJ's template, the 816-residue job, both served) |
| ...with `ftr.xnfull` private (`TR_LN`) | identical | identical, all 7 cold + 12 served, modes 1 and 2 |
| shipped build | identical | |

The FP8 buffers, by what the slot log says took a slot: `frow.xn8` (34 MB at 5CAJ's 512 rows, so in mode 1
too), `ftri.a8`/`ftri.b8` (85 MB each at 816 residues), `fopm.l8`/`fopm.r8` (mode 2) - all proved where they
are. `ftr.xn8` and `ftr.mid8` belong to the two-GEMM FP8 transition, which no FP8 card reaches (the
one-kernel `transition256` fits every one of their shared memories); proved on the L4 with that kernel refused
in a copy of the tree (its first line `return false`): both took slots (mode 1 and 2), and 6MRR, 1BRS, the
816-residue job and 5CAJ's deep alignment are identical to that copy's control, cold and in both served orders.

🔴 **THE ONE THAT FAILED WAS NOT AN FP8 BUFFER**: the bf16 path's column attention asks for `ftr.xnfull`
(the transition's LayerNorm'd rows, emitted by its output projection) while its own output (`fatt.o16`,
`fatt.o`) is still to be read, and `ftr.` and `fatt.` are not nested - so the two could take one slot, and
under the scribble the projection read the scribble. 5476ba9 made the e4m3 twin of exactly this buffer private
and left the bf16 one shared; it is `TR_LN` now, in no family (outln.cuh). The row attention's rows for the
column attention (`fcol.xn`) stay shared: `fcol.` and `fatt.` are nested and nothing runs between the two
modules, and the scribble agrees.

## Gate

```
python3 af2/gate.py            # folds against gate-baseline.json, oracles against their bounds
python3 af2/gate.py --write    # re-record after a deliberate change
```

Six folds, scored against the deposited structure with af3/score.py:

| case | CA RMSD | pLDDT |
|---|---:|---:|
| 6MRR from its sequence | 1.882 A | 85.17 |
| 5CAJ from its sequence | 21.736 A | 31.93 |
| 5CAJ with its crystal as a template | 0.205 A | 97.39 |
| 1BRS A:D from its sequences | 17.456 A | 37.00 |
| 1BRS A:D with its crystal as a template | 0.287 A | 94.94 |
| 5CAJ with its 7907-row alignment | 1.827 A | 96.07 |

Both arms of each template case are run, because a template proves itself only by moving the
fold. The gate also checks every local `data-*/` that has an `oracle/`, in both precisions, on the atoms
and on the Evoformer's pair: an unconverged fold's structure module amplifies (1BRS from its
sequences turns 3e-4 at its input into 9e-3 on its atoms), so the pair is the seam that separates
a reordered sum from a defect. Those
directories are gitignored. To build one, use a Python environment with the
[af3-any-model](https://github.com/sokrypton/alphafold3) dependencies and run `bash build.sh featurise`
if needed. Set `REFERENCE` to that checkout and `PARAMS` to the directory containing `params_model_1_ptm.npz`.

```bash
export PYTHONPATH="$REFERENCE/src${PYTHONPATH:+:$PYTHONPATH}"
python dev/tools/af2/export_weights.py --model model_1_ptm --params "$PARAMS" \
    --reference "$REFERENCE" --out af2/weights-model_1_ptm
cpp/featurise/af2-featurise af2/data-6mrr --recycles=0 --weights=af2/weights-model_1_ptm \
    --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE
python af2/oracle.py af2/data-6mrr --weights af2/weights-model_1_ptm --model model_1_ptm \
    --params "$PARAMS" --reference "$REFERENCE" --out af2/data-6mrr/oracle
```

The oracles compare against af3-any-model on DeepMind's float32 weights, so their arm runs from
`export_weights.py`'s export (`af2 ... --weights=<dir>`), which is not published. The gate fails when its bounds are tightened under the measured figures (all eight oracle arms
and the fold). The baseline is this machine's.

### The undetermined 1BRS's own bound (2026-11-16)

`data-1brs fast` (barnase-barstar from its two sequences, no alignment, no template) read atoms 2.17e-2 against
2e-2 on every commit from 13 November, and the gate was red for it. It is not a defect; the input is unstable in
the reference's own arithmetic, so its `--fast` figures are a draw from noise. Measured on the A100:

- **Deterministic**: the same 2.166e-2 / 4.202e-3 on every run. Bisected from 45a8037 (3 October: atoms 9.2e-3,
  pair 1.35e-3) to **c57ef1b**, which moved the pair 3.51e-3 -> 5.04e-3 (over 5e-3) by changing the triangle
  contraction's cuBLASLt tile at single sequence - the same bf16 inputs, f32 compute, no split-K: a summation
  order. The next commit, ffaaf69 (`LF_ACC16`), moved the pair back to 4.20e-3 and the atoms 1.42e-2 -> 2.17e-2;
  built with `LF_ACC16 0` at HEAD it reads 5.04e-3 / 1.42e-2 again. Neither number moves monotonically with any
  approximation.
- **The reference amplifies, not the port**: a build that rounds the pair to bf16 ONCE, after the extra stack,
  and runs everything else in float32 (`--exact`) reads after the 48 blocks:

  | input | rounding | block 0 pair | pair | atoms | fold moved (CA, superposed) |
  |---|---:|---:|---:|---:|---:|
  | 1BRS, sequences | 1.85e-3 | 1.79e-3 | **2.78e-3** | **1.57e-2** | 0.262 A |
  | 1BRS, its crystal | 1.79e-3 | 1.75e-3 | 7.3e-4 | 4.9e-4 | 0.001 A |
  | 5CAJ, its crystal | 1.32e-3 | 1.10e-3 | 6.4e-4 | 1.2e-3 | |
  | 59 residues, 512 rows | 1.98e-3 | 1.85e-3 | 2.9e-4 | 1.2e-4 | |

  The determined inputs damp one rounding 3-6x through the stack; the undetermined one grows it, and its
  structure module (pLDDT 36) turns a 5e-4 single into 1e-2 on the atoms.
- **The structure is not worse**: the `--fast` fold and the float32 one (one pass, no oracle) are 18.95 and 18.81 A
  from the crystal (CA, complex), pLDDT 36.55 both; 0.40 A apart, worst in barstar's residues 51-61 (the fold's chain B) - those the single
  bf16 rounding above moves (57-64, 0.26 A). With four passes 16.94 against 16.93 A. Its templated twin's `--fast`
  fold is 0.013 A from the float32 one.

So the gate holds the pair after the FIRST Evoformer block on every input, before 47 blocks can amplify it (fast
5.7e-4..1.1e-3 against 2e-3; float32 2.5e-7..2.6e-6 against 1e-5; tightened to 5e-4 all four fast arms fail), and
`ORACLE_BOUND_CASE` gives `data-1brs fast` alone atoms 5e-2 and pair 1e-2 after the stack - twice the largest draw
seen (2.17e-2, 5.04e-3). Its block-0 pair (8.6e-4) is held to the common bound.

## Traps it cost

- **The flash bias's pad columns must be zero.** The bias is laid out at a stride rounded up to
  8, and the kernel's 16-byte loads read the pad beside the last real column. A reused buffer's
  stale NaN there turned every templated `--fast` fold to NaN, and only a templated one, because
  only the template stack had used the buffer at another head count first.
- **A width typed into a helper is the next stack's bug.** `pairBiasFast` assumed the pair was
  128 wide, and the template stack's is 64. The resulting out-of-bounds read surfaced as cuBLAS
  error 15 several kernels later.
- **The side-chain kernel launched 128 threads over a 256-residue grid**, so it computed the first
  128 residues only. It was invisible on every input shorter than that.

## Shared with af3: the fused triangle multiplication

AlphaFold 2's triangle multiplication at 128 channels is AlphaFold 3's with biases, and it had its own
unfused path (LayerNorm, a [C, 5C] GEMM, a gate kernel, the contraction, a centre norm, the output GEMM, a
gated add). It now runs af3's fused kernels (src/fusedtriangle.cuh: `triInK`, `triOutPK`) through
their raw-pointer launchers, with a BIAS option those kernels gained (AF3's own instantiations unchanged,
byte-identical folds) and the weights re-laid once (AF3 interleaves a and b's columns where AF2 stores the
halves one after the other: `interleaveTriK`). a and b in f16 and the product in f32, as AF2's path had
them. 262 tokens with 512 alignment rows: 1.80 -> 1.71 s on an A100; every `test:native` AF2 case at its
previous RMSD. The template stack's 64-channel triangle keeps the unfused path.

...and the pair stacks' transition (128 channels) on af3's fused transition, in a ReLU-with-bias form
that kernel gained (`fusedTransitionK<..., RELU>`; AF3's SwiGLU instantiation unchanged): the LayerNorm'd
and the 512-wide rows never written. 1% on an A100 (1.71 -> 1.69 s at 262 tokens and 512 rows), where the
GEMMs bind; the bytes it saves are what a T4's or an L4's transition is made of.


...and the pair itself in bf16 (`AF2_P16`, evoformer.cuh), on Ampere and later, where every update both stacks
run has a bf16 form (`af2Pair16Ok`: either fused triangle form or a T4's streaming one, the fused grid attention,
the fused transition, and not a card short of room): af3's pair kernels take it through `PAIR16`, set
around a block's pair updates only; the embedder and the templates add into it; the outer product mean's
folded GEMM goes through an f32 block and an add; the row-direction attention output takes `gridOutK` as the
column one does (cuBLAS has no f16-in, bf16-out GEMM). After the stacks it is converted once into the recycled
pair (f32), which the structure module, the heads, the confidences and the next pass's embedder read - so no
f32 pair is ever kept beside it. A100: 5CAJ with 512 + 1024 rows 1676 -> 1664 ms (-0.7%), 494 residues from a
single sequence 1363 -> 1343 (-1.5%); the gate's AF2 rows move in the third decimal (6MRR 1.903 -> 1.901 A,
5CAJ templated 0.214 -> 0.213, 1BRS's delta 0.285 -> 0.283). 🔴 A COLAB T4 IS 1-3% SLOWER WITH IT (9.76 -> 9.79
s, 9.23 -> 9.50): Turing has no f32 -> bf16 conversion instruction, and its biased float-tile triangle output
went 1237 -> 1520 ms of a 494-residue fold - so it is off below sm_80. Tried and not taken: the outer product
mean's product in f16 to halve its add (14 ms faster at 494 residues, and 6MRR from a single sequence 1.898 ->
2.001 A, pLDDT 84.6 -> 81.1). (`LOCALFOLD_PAIR_F32=1` kept the f32 pair; arm removed in 40aeaf6, `--exact` is the f32 path.) Nor af3's cached cuBLASLt plan for the bf16
contraction (`triContractBf16`, the 128x128 tile from np 200 to 352): 5CAJ 1658 -> 1653 ms, a 494-residue fold
1342 -> 1360 (outside the window the plan's cuBLASLt pick, with no workspace, is slower than cuBLAS's own).

...and the post-fold reductions on the device (`paeTmPairsK`, `contactPairsK`): the expected PAE, each pair's TM term
and the distogram's P(< 8 A) were four host passes over pairs x 64 logits with an exp a bin, behind two 17 MB
downloads - 218 ms between a 261-residue fold's last pass and its result, now 69 (a warm templated 5CAJ job through
the worker 393 -> 237 ms). Same double accumulation in the same bin order; every PAE and contact value, pTM and ipTM
identical at the precision the files carry (5CAJ, 1BRS), the gates unchanged.

Measured and left (2026-10-03, A100, 262 residues, 512 alignment rows): the MSA column attention's
strided flash kernel at 8 warps rather than 4 is slower (235 against 224 ms of strided flash a fold), and
its transposed-copy form (the masked path's) runs the attention at the same speed and adds 110 ms of
transposes - the strided reads are not what it spends. At ~73 TFLOP/s (70 GFLOP a call) it is not the
outlier its time share suggests.

## How large a fold fits

On a card short of room (`shortPair`) AlphaFold 2 takes af3's approach - each stage gives back what
it alone used, and what is read once is taken in chunks of rows rather than held whole - and the levers
that cost time engage only when the whole form would not fit with an eighth of the card to spare
(`roomFor`). A fold that fits runs exactly as before (6MRR byte-identical); `--big` forced every
path at any size, and the whole of `tools/check-native-worker.py` passed under it (the flag was removed in 6809482).

- **the recycled pair re-embedded in place**: every term of a row (the outer sum, the previous positions'
  distogram, the LayerNorm'd old row, the relative encoding) reads only that row, so no second pair.
- **the triangle attention in chunks of attention rows**: the bias from the pair in chunks, then per chunk
  its LayerNorm, q/k/v/gate, the flash kernel and the output - never the LayerNorm'd pair, the q/k/v/gate
  or the output whole, nor the ending node's transposed copy of the pair (its rows are gathered from the
  columns, its mask read transposed: the flash kernel's row offset indexes only the mask).
- **`attentionCore` in chunks of rows** where its buffers would not fit (the MSA row attention's q/k/v/gate
  grow with the alignment's depth), and the row attention's pair bias from the pair in chunks.
- **the triangle multiplication in output blocks** (af3's `triangleBlocked`, with AF2's biases and
  its projection halves one after the other).
- **the structure module's LayerNorm'd pair never stored**: each pair position's mean and inverse (8 bytes)
  and the IPA reads `(pair - mean) * inv * scale + offset` where it needs it - layerNormK's own
  arithmetic, so the same values.
- **the pair heads in chunks**: the PAE logits a chunk of pairs at a time (to the host for the output, into
  the PAE and TM terms for the per-pass frames) and the distogram's contact probabilities a block of rows
  at a time.
- no CUDA graph on such a card (graphs run only at 8+ passes anyway), so a choice made from the free
  memory cannot differ between a pass and its capture.

Measured single sequence, 4 passes: a simulated T4 (`--smem-limit=65536 --flash-reg=1`, since removed, and
a second process holding all but 14.6 GiB) folds **3,500 residues** in 4.8 minutes of A100 arithmetic,
where ~1,300 was its limit; on the A100 3,144 residues peak at 34.9 GB on the whole forms (there is room
for them). At 2,096 residues the big paths against the ordinary ones: pLDDT 20.18 / 20.17, 0.39 A apart
on a fold of pLDDT 20.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100 (40 GB), model_1_ptm, 4 passes with early stop off, 512:1024 alignment budget, warm:

| | 68 res | 261 res | 522 res | 261 + 7,907-row MSA |
|---|---:|---:|---:|---:|
| `cf-af2` | **0.086 s** | **0.39 s** | **1.37 s** | **1.46 s** |
| ColabFold 1.6.3, fast kernels | 0.2 s | 1.2 s | 4.6 s | 3.2 s |
| peak GPU memory, `cf-af2` | 1.2 GB | 1.6 GB | 2.8 GB | 3.2 GB |

Longer chains keep the lead: 2,610 residues in 61.0 s against ColabFold's 178.1 s. Sequence to PDB in a cold process
is 0.59 s for 6MRR and 2.47 s for 5CAJ with its 7907-row alignment.

**The attention's output projection kept resident** (2026-11-29, `gridOutPK`; the idea from colabfold-kernels'
persistent triangle input kernel). A block stages the 35 KB weight once and walks 128-row tiles, the grid what the card
seats (two 8-warp blocks an SM), where a block a tile restaged the weight for every 17 KB of rows. A warm pass's calls
on the A100: 192 residues 29.5 -> 26.6 us, 224 37.3 -> 34.8, 256 46.5 -> 42.8, 320 68.5 -> 67.4, 448 126.1 -> 121.7,
522 169.8 -> 163.6; folds 261 / 522 / 1,044 residues 273.9 -> 273.5, 1043 -> 1040, 5171 -> 5150 ms, 261 with an MSA
1059 -> 1053. Bit-identical (the gate's served arm 0.0000 A). Other shapes at 224 / 256: 4 warps at three blocks an SM
34.3 / 44.5, 4 warps with the next tile's rows in flight (two an SM) 35.0 / 43.6, 2 warps 37.1 / 47.3. Pallas's
(not persistent) is still 36.6 at 256.

Not taken, the same idea for the triangle input kernel (`triIn256K`: 69.8 us at 224 residues, 102.6 at 256). Its
weight is 160 KB, so a resident block holds a group of the 20 weight steps and every row is read once a group:
- rows LayerNorm'd in the kernel, once a group: 5 groups 138 / 167 us (8 warps, two blocks an SM), 144 / 176 (4 warps,
  three), 4 groups 156 / 196, 2 groups 124 / 155 (one 8-warp block an SM) - a row's LayerNorm costs about four weight
  steps;
- rows LayerNorm'd once by a pre-pass (15 / 21 us) and copied in: 5 groups 81 / 99 us, 4 groups 99 / 125, 2 groups
  90 / 113, 10 groups 108 / 138 - before the pre-pass, level with the stepped kernel at best: the rows cross the
  memory bus once a group;
- five blocks an SM of the kernel as it is (540 seats, 256 residues in one wave; rounds for the rows, 102 registers a
  thread): 134 us at 240 residues, 141 at 256 - the registers spill.
Pallas's kernel gets under the step (93 us at 256) with two groups, raw bf16 rows by asynchronous copy into a bf16
MMA, the LayerNorm folded into the weights, and the gating linear left to its output kernel; it is behind at a full
wave (75 against 70 at 224).
Nor the triangle's output kernel in its resident form on the wide path (`triOutPK` at 8 warps for `triangleOutK`: one
70 KB-weight-and-tile block an SM against four): 256 residues 255.4 -> 257.9 ms.

**More on the triangle input kernel's blocks, nothing taken** (2026-11-29, A100).
- Fewer blocks an SM past the first step (`triIn256K` asked for more shared memory): three an SM 98.6 / 102.3 us at
  240 / 256 residues (four: 97 / 102.6), two 128.7 / 134.9. The step is throughput, not a lone block's latency.
- A small pair (68 residues, `triInK` 20.2 us a call against Pallas's 16.1): the weight's 20 steps split over column
  groups, each block holding its group whole, so a block has 4-10 serial steps where it had 20. In one wave of blocks:
  5 groups of 8-warp blocks 19.2 us (the fold 55.9 -> 55.6 ms, inside the spread), 4 groups 20.6, 2 groups 21.4,
  4 groups at two row tiles a warp 23.3; wherever the blocks outnumber the seats (96 residues, or 4-warp blocks at 68)
  27.7-51 us. The weight steps are not what a small block waits for.
- `triInK` at 2 warps (162 blocks at 68 residues) 22.3 us, the fold 55.9 -> 56.8 ms; `MIN_BLOCKS` 108 (the attention's
  projections at 2 warps) 55.9 -> 58.6.

**A single sequence's column attention, the gate in the small GEMM** (2026-11-30). With one key the column attention's
output is the gated value times the output weight; `outLn16K`'s gated form took that at 11.8 us a call at 68 rows
(a 128 KB weight streamed through each 16-row block in eight stages) after the value-and-gate GEMM's 4.9. Now, to 128
residues: `smallGemm`'s `SM_GATE` (the weight tiled eight value columns then their eight gates, so a thread holds a
channel's value and gate: 4.2 us), `SM_ADD` for the output projection (4.6) and `layerNormVK` for the transition's
rows (2.6) - 16.7 -> 11.4 us. 68 / 96 / 128 residues 55.9 -> 55.0, 69.9 -> 69.3, 93.3 -> 92.3 ms. The gated value is
f16 where it was bf16 (6MRR 1.900 -> 1.898 A).

**A small pair's triangle input kernel in warp SETS** (2026-11-30, `triInSK`). Nsight Compute on `triInK` at 68
residues: one 4-warp block an SM, a warp per scheduler, issuing an instruction every 4.4 cycles (77% of cycles no
warp eligible, the top stall a fixed-latency dependency - its own chain of MMAs). The card is idle; a call is one
warp's chain. So a block is four row tiles times SETS sets of warps: the rows LayerNorm'd once by all of them, then
set k takes the weight's steps k, k + SETS, ... through stages of its own - a warp's chain 20 / SETS steps and
16 / SETS rows of LayerNorm. (Splitting the columns over BLOCKS, above, repeated the LayerNorm in every block and did
not pay.) Four sets while every 64-row block has an SM to itself (to 83 residues), two while an SM seats three (to
144), on the small forms' path and the wide one's: a call at 68 residues 20.2 -> 14.5 us; the fold 68 / 80 / 88 / 96 /
104 / 112 residues 55.0 -> 52.8, 57.5 -> 55.2, 70.2 -> 63.7, 69.3 -> 65.7, 75.0 -> 69.2, 77.7 -> 71.4 ms, 120 / 128 /
136 / 144 90.6 -> 86.8, 92.3 -> 88.3, 103.0 -> 99.1, 104.1 -> 100.8. Bit-identical (the same arithmetic a row). Past
its one wave it is worse than what it replaces: 128-row blocks of two sets 94.2 at 128 residues, 118.8 at 160
(streaming kernel 116.8). `AF2_WIDE_L` stays 113: the wide forms at 96 / 104 / 112 residues 66.8 / 70.2 / 72.1.
The remaining step at 113-120 residues (71.4 -> 86.8 ms) is the other kernels' first wave: gridInK 113 blocks on 108
seats, triOutPK 113 tiles on 108 blocks.

**...and the triangle attention's input projection** (`gridInSK`, the same day): four sets of 32-column chunks while
a 64-row block has an SM to itself, two to 2.5 blocks an SM; set 0 makes the pair bias after its chunks. A call at 68
residues 16.3 -> 12.0 us; the fold 68 / 96 / 112 / 128 residues 52.7 -> 51.2, 65.7 -> 65.3, 71.4 -> 71.1,
88.3 -> 87.2 ms (144: 100.8 -> 101.3 with it, so it stops before). Bit-identical.

**...and the pair transition** (`fusedTransitionSK`, the same day): four sets each a quarter of the intermediate's 32
chunks, into f16 accumulators of their own, the sets' sums added in f32 with the bias and residual. Only where a
block has an SM to itself (to 83 residues): a call at 68 residues 23.9 -> 18.6 us, the fold 51.2 -> 50.5 ms (6MRR
1.898 -> 1.899 A: a set's f16 running sum is a quarter as long). Two sets at two or three blocks an SM lose: 96 / 112
/ 128 / 144 residues 65.3 -> 66.5, 71.1 -> 71.9, 87.2 -> 89.9, 100.9 -> 103.1 ms.

**...and the two output kernels** (`triOutSK`, `gridOutSK`, the same day), where a 64-row block has an SM to itself:
two warp sets, a set a half of the output columns and its own epilogue (the triangle's centre norm four lanes a row
where it was two). The triangle's output kernel 12.9 -> 12.0 us a call at 68 residues (four sets 50.6 ms a fold against
two's 49.7), the attention's output projection 7.2 -> 6.8; the fold 50.2 -> 49.5 ms, 80 residues 52.3 -> 51.8.
With all five kernels in sets a 68-residue pass is 12.7 ms of kernels where it was 14.3 (Pallas 12.8).

**Review fixes** (2026-11-30, an independent read of 389cd47..8d8741c). Four changes, every gate green after them and
no timing moved (AF3 6MRR's trunk 68.5-68.9 ms, Boltz-2 103-104; AF2 and ESMFold2 as before):
- `fusedTransitionSK`'s SwiGLU form (AF3's) handed each warp set's f32 sum to set 0 rounded to f16 - a rounding the
  one-set kernel never made, and +inf past 65504. The sets' sums now go over in the accumulators' own type (f32 for
  AF3, f16 for AF2's f16 accumulators): 101 KB a block, still one an SM.
- `gridOutPersist` only for a bf16 pair at 128 channels, as measured: the f32 pair's form spills (192 bytes of stack
  at the block's 128 registers) and the 64-channel template stack's was never timed.
- ESMFold2's fused threshold (`fused256MinTokens`, ef2/src/fused256.cuh) is 60 only where the small-pair forms take
  every length from 60 to 79 (100 SMs or more, the forms fitting), else 80: it also decides EF2_Z16, the trunk's pair
  in bf16, so a T4 or an L4 - where the forms do not run - had taken a different trunk and slower kernels at 60-79.
- The single-sequence column attention's old SM_LIN + outLn16K arm removed: unreachable since the SM_GATE form, whose
  condition its own outer condition implies.
Checked and not a problem: on a B200 `gridInSets` cannot shadow the tcgen05 projection (that one needs the e4m3 k/v
buffers, which `gridInSets` refuses). The T4 build (all three ports at sm_75) compiles.
- ...and the small-pair kernels in warp sets and gridOutPK taken on compute capability 8.0 only (`smallSetsCard`,
  af3/src/fusedtriangle.cuh): every number above is an A100's, and elsewhere they had replaced kernels tuned on that
  card (an RTX PRO 6000's 16-warp forms, an L4's, a B200's) with nothing measured. ESMFold2's threshold is 60 there and
  80 elsewhere. The A100 unchanged (68 / 128 residues 49.5 / 87.2 ms, ESMFold2's trunk at 68 / 80 tokens 23.0 / 24.8,
  AF3 6MRR's 68.0); every gate green.


## Moved from the README (2026-11-30)

From the introduction:

It is held stage by stage to a JAX AlphaFold 2 reference on exactly the same input, and its features are byte for byte
the ones the LocalFold website builds.

The section "On Colab and the website":

## On Colab and the website

LocalFold's Colab backend folds with this binary: its worker (`python/localfold/worker.py` in the LocalFold
repository) keeps the model resident (`cf-af2 - --serve=<dir>`) and streams every pass to the page.

The section "Gate" (the README keeps it without the reference-dump clause):

`python3 af2/gate.py` folds six cases (6MRR from its sequence; 5CAJ from its sequence, with its alignment and with its
crystal as a template; 1BRS A:D from its sequences and with its crystal), scores them against the deposited structures and holds them to `gate-baseline.json`; it also
checks every local reference dump it finds against its bounds. `python3 af2/gate.py --write` re-records the baseline
after a deliberate change. The baseline is the machine's own.

The closing pointer:

Development notes - what was measured, tried, taken and not taken, the kernels, memory, exactness tables and the
traps: [dev/af2.md](../dev/af2.md).
