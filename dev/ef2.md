# ESMFold2 in CUDA: development notes

Development notes for the ESMFold2 port (`ef2/`): what was measured, tried, taken and not taken. The user-facing
reference is [ef2/README.md](../ef2/README.md). Moved here verbatim from that README; the sections keep their
original order, and a dated section records the state on that date.

## The port, in detail

A native CUDA/cuBLAS ESMFold2 (`ef2-fast-600m`: biohub's `esmfold2-fast-600m`), held stage by stage to the references on
exactly the same input:
- the trunk and sampler to biohub's own forward (the `esm` package's `EsmFold2ExperimentalModel`);
- the confidence head to Synthyra's `ConfidenceHead`, out of their own bundle. biohub ships the
  checkpoint without a head; Synthyra trained one on the same frozen trunk.

It runs:
- ESM-C 600M (36 blocks) and ESMFold2's language-model shim;
- the inputs embedder, a sliding-window atom transformer with 3D RoPE;
- z_init and the 24-block pair trunk, four passes;
- the distogram, the diffusion module and its EDM sampler (11 steps);
- the confidence head: pLDDT, PAE, pTM and ipTM.

The input is the page's own, built natively: `cpp/featurise/ef2-featurise` is `export_input.mjs` in C++ -
`featuriseForEsmfold2` and `languageModelInput` (shared/esmfold2/featurise.js) over the AF3 featuriser, its
ligands, SMILES and modified residues included - writing the same files byte for byte
(`tools/check-native-featuriser.py`), and the PDB is the page's writer's records. No JavaScript runs on a fold.
Beside it every fold writes AlphaFold 3's `<stem>_confidences.json` (the expected PAE, `token_plddts`,
the token layout) and `<stem>_summary_confidences.json` (pTM, ipTM, mean pLDDT), as af3 does -
what the CUDA backend (python/localfold/worker.py) hands the page. The 300M checkpoint folds through the
same binary (`--fold-bundle=model-ef2-fast-300m-int5 --esmc-bundle=model-esmc-300m-int3`; `./cf-ef2
--out=x.pdb --model=ef2-fast-300m --job=<job.json>`).

## From the guide

### Settings every port shares

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

### The CCD

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it, and its components never enter the per-component cache. Folds are
byte-identical either way: the native featurisers reading the dictionary match the website's, which fetches from
the RCSB, on every case of `npm run test:featurise` (`--ccd=ccd/components.cif`).

## Run, in detail

```
./cf-ef2 --out=6mrr.pdb --sequence=GWSTELEKHREEL...
./cf-ef2 --out=1brs.pdb --sequence=<A>:<D>                  # chains joined by ':'
./cf-ef2 --out=gol.pdb --sequence=<SEQ> --ligands=GOL --modify=SEP@3
./cf-ef2 --out=dna.pdb --sequence=GCGATCGATCGC:GCGATCGATCGC --kinds=dna,dna
./cf-ef2 --out=lig.pdb --sequence=<SEQ> "--smiles=OCC(O)CO"
./cf-ef2 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json
```


The input options are af3's exporter's, resolved the same way:
- `--kinds`: one per chain, protein, dna or rna.
- `--ligands`: CCD codes, fetched from the RCSB.
- `--smiles`: built by shared/chem.
- `--modify`: `CODE@position[@chain]`, modified residues and bases.
- `--job`: an AlphaFold 3 job file read by the page's own reader (`web/job-json.js`): its ligands,
  glycans, ions, modified residues and bases, declared bonds and `userCCD`.

All nine of AlphaFold 3's loadable example jobs fold. On the covalent KRAS/sotorasib job, Cys12 SG to
the ligand's C25 is 1.73 Å: bonded, through the declared bond.

`./cf-ef2` (`bash build.sh ef2` builds it) reads the page's own published bundles as they are - the int5
trunk and the int3 ESM-C, fetched once by `cpp/featurise/fetch-weights` from their Hugging Face remotes, 0.35 GB:
their codes go to the device and are decoded there (af3's `Model::loadBundle`; bit-identical to
decoding them on the host, and the load is 127 against 241 ms for the float32 file).

The quantisation costs accuracy, measured on the gate's cases: 6MRR 0.84 -> 1.42 A (pLDDT 78.3 -> 77.2),
1BRS 0.53 -> 0.92 A, ligand bonds 0.047 -> 0.115 A rms, nucleic 0.036 -> 0.063, KRAS pLDDT 88.1 -> 83.7
with the covalent SG-C25 still bonded (1.79 A). The float32 export (`export_weights.mjs`, 2.9 GB, from
the unpublished float32 bundles) is what the oracle checks below use, through `cf-ef2 --weights=`. `./cf-ef2
--sequence=...` (or `--job=`) featurises in its own process on a thread while CUDA starts, uploads the weights and,
during the upload, warms up on a synthetic input of up to 96 tokens; it folds on the fast path (`--exact` for float32)
and takes the fold's flags beside the input's (`--seed=`, `--steps=`, `--inputs-window=`).

The weights come from two float32 bundles: `model-esmc-600m-f32`, and `model-esmfold2-conf-f32`.
The second is biohub's trunk plus Synthyra's head:

```
python3 tools/export_esmfold2_trunk.py --esmfold2 esmfold2-fast-600m --out model-esmfold2-conf-f32 \
    --confidence ~/.cache/huggingface/hub/models--Synthyra--ESMFold2-600/snapshots/*/model.safetensors
```

`cf-ef2` refuses weights without a head, as the page does.

## The released models: ESMFold2-Fast and ESMFold2

The same binary folds biohub's two released checkpoints, which the page does not ship (their tower is ESM-C 6B):

```
./cf-ef2 --out=6mrr.pdb --model=ef2-fast --sequence=GWSTELEKHREEL...
./cf-ef2 --out=6mrr.pdb --model=ef2 --sequence=GWSTELEKHREEL... --a3m=<one A3M per protein chain>
```

What they add over the experimental tier:
- the parcae recycle. z starts as truncated-normal noise. Each of four passes refines a dropped-out copy of the
  language model's pair (p 0.25, at inference too) through a 4-block lm_encoder, injects it into a per-channel
  decay of z, and runs the trunk. Then a readout and a 2-block coda.
- ESM-C 6B, kept resident as af3-any-model's int8 codes (6.4 GB) and expanded a layer at a time.
- AF3's 64-bin distogram, its sampler constants (14 steps clipped at sigma 256), and a PAE LayerNorm in the
  confidence head.
- the alignment's profile and mean deletion in s_inputs (`msaFeatures` in the bundle). With no alignment, the
  profile is one row of the query, as biohub's builder makes it. The experimental tier zeroes both
  (`disable_msa_features`), and its bundles predate the field.
- ESMFold2 only: 48 trunk blocks, and an MSA encoder (4 blocks, 128 channels) over z_init whose output replaces
  the injection. Each block is an outer product mean, `Wout(outer) / max(pair count, 1)` with the bias divided
  too; then, except on the last block, a pair-weighted averaging and a SwiGLU transition; then the pair-only
  block. Neither its inputs nor z_init change between passes, so it runs once a fold (src/msa.cuh).

The alignment follows biohub's `esm` builder (prepare_input.py, paired_msa.py):
- a protein chain's rows come from its A3M, or from its sequence alone;
- any other token gets its residue type in row 0 and a gap below;
- the deletion value is `(pi / 2) atan(d / 3)`, the vendor's transform (af3-any-model uses AF3's `2 / pi`);
- past 1,024 rows it is subsampled, keeping the query and the A3M's order;
- 10% of the non-query columns are masked, drawn from the seed, as the vendor does at inference.

Rows of different chains are stacked unpaired: the vendor's taxonomy pairing is not done here.
`--deterministic` turned off every random draw (z noise, LM dropout, column mask, subsample); since 6809482 that is a
parameter of `foldingTrunk` and `msaEncode` that only grad/test_ef2trunk.cu sets.

The weights are sokrypton/af3-any-model's, read as published - nothing converted, nothing stored twice: the folding
network is `esmfold2/esmfold2.bin.zst` or `esmfold2_fast.bin.zst` (float32, blob convention 4) with its
language-model shim beside it in `<name>.lm.npz` (the two checkpoints' shims differ in all twelve tensors), and the
tower is `lm/esmc.bin.zst`, shared. `cpp/featurise/fetch.h` pins all three to one commit.

The port reads a blob through a **weight walk** (`src/walks.inc`): one line per tensor saying where it lies in the
blob - a run of a record, or a strided window of one (a layer of a stack, a transpose, a block of a fused
projection). `make_walk.py` generates it by matching each tensor element for element against LocalFold's float32
export of the same checkpoint (`tools/export_esmfold2_trunk.py`, from biohub/ESMFold2-Fast at c6c7958d63 and
biohub/ESMFold2 at 8fc3ff4710), so a line exists only where the values are identical. Four tensors differ in form,
each exactly:
- the diffusion transformer's pair bias: af3-any-model folds each block's pair-norm scale into its projection and
  drops the offset (a per-head constant on every logit of a row, which the softmax removes) - read as scale 1 and
  offset 0;
- the distogram's bias, held halved (AF3 adds it to both halves of `half + half^T`) - doubled once by the port;
- `lm/combine`, held already softmaxed - not softmaxed again;
- `msaEncoder/embed`'s row 0, ESM's unused MSA class 0, not held - left zero.

The tower's blocks stay resident as the blob's int8 codes ([in, out], a float32 scale a column) and are expanded a
GEMM at a time. Against the float32 exports (and the old int8 tower export, which kept a float16 scale a row), 5CAJ
from its sequence at one seed moves 0.015 A on average (ESMFold2-Fast) and 0.004 A (ESMFold2), max 0.17 A.

Measured against references:
- ESMFold2, two passes against af3-any-model's `esmfold2` (float32, dropout off, deterministic): the
  trunk's pair agrees to relRMS **1.89e-3**, the same as ESMFold2-Fast's 1.7e-3.
- The MSA encoder at 256 rows of a real alignment, against biohub's own `MSAEncoder` fed native's z_init and
  s_inputs: **3.5e-7**. The rows and deletions are identical to the vendor's `construct_paired_msa`.
- 5CAJ from its sequence: **1.97 Å**, pLDDT 97.4 (ESMFold2-Fast 1.69-1.91, 92.3) - the same from the blobs
  (1.975 / 97.38, ESMFold2-Fast 1.687 / 92.26).
- Warm on the A100, the encoder costs 19 ms at 261 tokens with one row and 44 ms with 1,024 rows, against a
  470 ms trunk.

**On a T4: ESMFold2 folds up to about 1,750 tokens.** That is measured on a simulated T4 (the T4's shared-memory
limit, plus a second process holding all but 14.6 GiB of the A100); 2,000 runs out. Two things a short card does
that a large one does not, both decided by free memory (`roomFor`) and both bit-identical (relRMS 0 through
the since-removed `--big`):
- **the tower leaves the device after the language model.** ESM-C 6B's 6.4 GB of codes are idle until the next
  fold, which reads them back from the shards (`Model::parkResident` / `unparkResident`; 0.84 s here, from the
  page cache). Without this, 1,500 tokens ran out.
- **the language model's pair waits in pinned host memory**, copied into the injection once a pass. The loop
  otherwise holds four pairs (z_init, z, the injection and this), 3.1 GB each at 1,750 tokens. z itself is
  allocated only after the MSA encoder.

The next wall is the three pairs the loop cannot do without, beside the triangle's scratch. Going past it would
mean float16 pairs.

## Exactness

`oracle.py` runs biohub's forward on the CPU in float32, with its own ESM-C (biohub/ESMC-600M-1500000)
loaded in float32. On CUDA the model autocasts its language model, inputs embedder and trunk to bf16,
and its loader always takes ESM-C in bf16, so neither is a float32 reference. The oracle records
every seam, then runs Synthyra's head on the fold's own trunk pair and coordinates.

`--float32-attention` neutralises the one bf16 cast the module makes whatever the model's dtype: q, k
and v of every atom attention. That is the control `cf-ef2 --exact` is held to when it checks an oracle (it holds
the atom attention in float32 then; `--atom-f32` did that until 6809482). 6MRR:

| seam | float32 | `--fast` |
|---|---:|---:|
| ESM-C's 37 hidden states | 9.2e-7 | |
| the language model's pair | 4.3e-7 | |
| `s_inputs` (each atom block 1e-7) | 1.0e-7 | |
| trunk, each of 4 passes | 1e-6 | 8.2e-4 |
| distogram | 5.4e-7 | 5.1e-4 |
| denoiser, the reference's own inputs (step 0 / 10) | 3.7e-7 / 4.7e-8 | 3.8e-4 |
| confidence: per-atom pLDDT / PAE logits | 1.3e-7 / 7.1e-7 | 1.1e-4 |
| pTM | 0.750974 both | 0.751067 |

1BRS A:D, with per-chain attention in ESM-C: hidden states 2.0e-6, pTM 0.967692 against 0.967691.

Beyond plain protein, against the float32-attention oracle in float32:

| input | trunk | denoiser | pLDDT per atom | pTM, both |
|---|---:|---:|---:|---:|
| protein + glycerol | 1.0e-6 | 9.0e-7 | 1.3e-7 | 0.775944 |
| protein with phosphoserine at 3 | 1.4e-6 | 2.4e-7 | 1.4e-7 | 0.773445 |
| DNA duplex | 7.6e-7 | 4.0e-7 | 2.1e-7 | 0.182829 |
| RNA hairpin | 6.7e-7 | 4.9e-7 | 1.8e-7 | 0.063898 |

With no protein token, as in a nucleic or ligand-only input, the tower is skipped, and every token
takes the shim's value at a zero state, as the reference does.
With the model's own bf16 atom attention left in, `s_inputs` is 1.6e-4, the module's own rounding.

## The window, which the two references disagree about

biohub's code windows every atom stack at ±64, counted in rank among valid atoms (flash-attn
`window_size=(64, 64)` on CUDA, a rank mask on the CPU). Synthyra's fastplms never windows the inputs
embedder, and the page follows it (docs/EF2FAST.md). This port defaults to the vendor's
reading; `--inputs-window=0` is the page's.

Against the crystals neither wins everywhere:

| target | windowed (default) | dense (page) | seeds |
|---|---:|---:|---:|
| 6MRR | 0.92 Å | 1.59 Å | 5 |
| 1QYS | 0.89 Å | 0.94 Å | 3 |
| 5CAJ | 2.10 Å | 1.86 Å | 3 |

## `--fast`

**The 256-channel pair track, on fused kernels of its own** (`src/fused256.cuh`). af3's fused kernels hold
a whole 128-wide tile or weight on the chip; at 256 channels that is 255 registers a thread
or more shared memory than a block gets. Its fused transition measured slower (504 against
466 ms), so these stream instead:

| kernel | does | 261 tokens, 4 passes |
|---|---|---:|
| `triIn256K` | LN, projection and gate, the interleaved a/b split into padded planes, the gating linear | 89 ms (af3's `triInK` at 256: 110) |
| `triangleOutK` | the centre norm, the output projection (weight streamed 32 columns at a time), the gate and the residual | 79 ms (unfused: ~100) |
| `transitionUpK` | LN, the [gate, value] widening and SwiGLU: the 2I-wide rows never leave the chip | 93 ms (unfused: ~100) |

What made them pay, each measured:
- **Fragments, not staging buffers.** `triangleOutK` builds its MMA fragments straight from the
  channel-major product tile and normalises them on the way, so there is no f16 row buffer.
- **Shared memory recycled.** The weight stages reuse the memory of rows already loaded into
  registers, so two blocks fit an SM: `triIn256K` 110 → 89 ms.
- **The diffusion conditioning streamed past the card (2026-10-09).** 3,952 tokens folded its trunk (153 s) and ran
  out preparing the diffusion: the conditioning pair was built whole in f32 (16 GB at that size) before each token
  block's bias was projected from it. Every step there is row-wise - [z | rel_pos], its norm, the projection, the
  two transitions, each block's norm and bias projection - so where the pair and the biases do not fit (`roomFor`,
  or the since-removed `--big`) each chunk of rows goes through all of them and into every block's bias at once. **3,952
  tokens folds** (183 s, pLDDT 64.5, 27.3 GB at the preparation); every input that fitted before takes the old path,
  byte-identical (and at 6MRR and 5CAJ the streamed one is too: one chunk). The next limit is the recycle's own
  state - `z`, the injection and the language model's pair are 256-channel f32 pairs (25 GB each at 4,940) - so
  ESMFold2 stops near 4,000 tokens on 40 GB, where the AlphaFold 3 lineage now folds 7,900.
- 🔴 **The trunk's pair bf16 on a card short of room (2026-10-11, `EF2_Z16`): 5,434 tokens fold on 40 GB (4,446
  before; 4,940 ran out in the trunk's triangle).** Where z_init streams and every block takes the fused bf16 forms, z
  is held bf16 from the recycle on - the recycle's arithmetic f32 a chunk of rows at a time, the blocks in place
  (the roomy path already ran them on a bf16 copy) - read bf16 by the chunked distogram and the denoiser's
  conditioning, parked in host memory through the sampler, and taken by the confidence head a chunk of token rows at
  a time into a bf16 stack its blocks run on (the f32 residual in pinned host memory, the pooling and the PAE logits
  off f32 rows). 4,940 tokens: trunk 114 s, the stages 18.2 / 15.1 / 16.2 / 11.0 GB; 5,434: trunk 155 s, 20.9 GB at
  the trunk's end. 5CAJ with the short-of-room paths forced is 0.016 A from the f32 short path and 0.015 from the
  roomy one (those two are 0.023 apart); the bf16 head alone moves PAE 0.09 and pLDDT 0.04 at most. Next: 5,928 runs
  out in the trunk's triangle, its fixed operand (18 GB, bf16) beside the pair; `LOCALFOLD_PAIR_F32=1` kept f32 (arm removed in 40aeaf6).
- **Two blocks an SM again (2026-10-08).** `transitionUpK` was written for two 67.6 KB blocks an SM, and the
  wave-sized chunking assumes it - but it had grown to 160 registers, so the REGISTERS held it to one
  (Nsight Compute: occupancy 12.5%, the tensor pipe 48%), and nothing said so. `__launch_bounds__(256, 2)`
  holds it to 128 with no spills: **680 → 603 ms of a 988-token fold**, 168 → 148 at 494, 46.0 → 41.9 at
  261, byte-identical - and protenix2's (the same kernel through af3) 1,510 → 1,318, 373 → 323 and
  99.5 → 90.5. The 16-column form, which needs fewer registers, was slower either way (712-724).
- **Two row tiles a warp (2026-10-08).** Nsight Compute had `triIn256K` bound on shared memory at 988
  tokens (the shared wavefronts 68% of peak, the tensor pipe 57%), because each weight fragment it reads
  fed one warp's 16 rows. Four warps of two 16-row tiles - the same 128 rows, shared memory and grid -
  feed two MMAs per fragment: **742 → 714 ms of a 988-token fold**, 185.7 → 178.0 at 494, 61.3 → 59.8
  at 261, flat at 195, byte-identical. Only 4%, because what is left is not arithmetic: the shared
  wavefronts fell to 40% and the tensor pipe rose only to 59%, the rest being each block's LN prologue
  and the per-step a/b write-out with its two barriers. Eight warps of two tiles (one block an SM, so
  nothing overlaps a block's prologue) lost at 786; the existing GEMM form (`triingemm.cuh`) reached 706
  but its separate LN pass costs 141. Taken where an SM holds two blocks (an A100 or H100); an L4 or
  RTX card holds one and keeps the one-tile form, unmeasured. `LOCALFOLD_TRIIN_FORM=1/2` forced it (arm removed in 40aeaf6).
- **Coalesced epilogue.** `triangleOutK` stages its output chunk and writes 16 bytes a thread:
  145 → 83 ms.
- **But not always.** The same staging in `transitionUpK` cost it an SM's second block and was
  slower (93 → 112 ms), so it was taken out.

The tiles leave a small pair track's device idle, so the fused path starts at 80 tokens:

| warm trunk, 4 passes | 68 tokens | 92 | 195 | 261 | 476 |
|---|---:|---:|---:|---:|---:|
| cuBLASLt | **43.2 ms** | 71.5 | 201 | 368 | 1131 |
| fused | 52.7 | **58.3** | **190** | **320** | **953** |

`--no-fused256` was the cuBLASLt arm (removed in 6809482). Its accuracy is the same: trunk 7.4e-4 against the
float32-attention oracle, against 8.2e-4 unfused.

**The sampler** (warm, 6MRR / 5CAJ: 55 / 145 ms before, 28 / 48 after; the fold byte-identical
across the graph and warm-up arms, the denoiser 3.3e-4 against the oracle under `--fast`):
- **The atom attention is windowed, not masked.** It built `[heads, A, A]` scores and masked all but
  ±64 ranks; `swaWindowK` takes 16 consecutive valid queries and their whole window in one
  shared-memory tile, four queries a warp. 7.6 → 3.7 ms at 261 tokens, and the A² buffer is gone.
- **Every projection of the single alone is one batched GEMM a step**: the 12 blocks' adaLN gates
  and shifts (from one LN of the single, scaled per block) and their out gates, 72 GEMMs.
- **The denoiser's GEMMs run on f16 tensor cores** (`--no-sampler16`, removed in 6809482: TF32), at 68 tokens no faster,
  at 261 a third.
- **One step is captured as a CUDA graph and replayed** (`--no-sampler-graph` was the arm without it, removed in 6809482): the noise level's
  scalars live on the device, so the graph serves every level.
- **The pooling walks each token's atoms**, not every atom for every token (5.8 ms at 261).
- **Every weight starts on 16 bytes on the device** (af3's loader lays the file out so, for
  all three ports): cuBLAS was choosing its align1 kernels for most of them, and a batched GEMM,
  which cannot see its pointers, faulted. That alone took the sampler from 54 to 32 ms on 6MRR.

Elsewhere:
- The contraction runs on zero-padded f16 planes.
- Every other GEMM uses TF32.
- A CUDA graph of the trunk's passes measured nothing.
- **The pair in bf16 through each run of blocks** (`trunkBlocks`, `ef2Pair16`: Ampere on, the fused 256-channel path,
  not on a card short of room): the language model's encoder blocks, the 24 and the coda work on a bf16 copy of the
  pair converted in before the run and out after it (the recycle's own arithmetic stays f32) - the triangle's
  input and output kernels read and write half the bytes, and the transition writes its gated rows in bf16 so its
  second GEMM runs bf16 throughout and accumulates straight into the pair. 5CAJ, warm: trunk **204.2 -> 190.9 ms
  (-6.5%)**; CA RMSD 2.099-2.118 against 2.095-2.102 A on three seeds, mean pLDDT 90.83 -> 90.69.
  `LOCALFOLD_PAIR_F32=1` kept the f32 pair (arm removed in 40aeaf6). The gate's 5CAJ case 2.102 -> 2.103 A.

| A100, warm | 6MRR (68 tokens) | 5CAJ (261) |
|---|---:|---:|
| language model | 10 ms | 15 ms |
| trunk, 4 passes | 43 ms | 320 ms |
| sampler, 11 steps | 28 ms | 48 ms |
| confidence | 4 ms | 18 ms |
| sequence to PDB (`fold`, cold process) | 0.64 s | 0.99 s |

### The triangle input kernel on e4m3 MMAs (2026-11-15)

On a card with FP8 tensor instructions the 256-channel input kernel - the largest kernel of the trunk there, 35% of its
GPU time at 783 tokens with the f16 MMAs - runs as `f8t::triIn8K256` (src/fp8tri.cu, in a translation unit of its own:
dev/af2.md's trap, a kernel added to a unit changing its neighbours' code): triIn256K's form with the LayerNorm'd
rows e4m3 at x16 as A fragments of m16n8k32 e4m3 MMAs (4 registers a 32-wide k step where f16's took 4 a 16-wide one:
half the fragments), the weights e4m3 at a power-of-two scale and K-contiguous ([tile][16 n][C k], every fragment a plain
ldmatrix), f32 accumulators scaled back; the epilogues the f16 kernel's own (the gated a/b planes e4m3, the gate e4m3, a
rectangle read transposed for the incoming direction). The rows e4m3 take 32 KB where the f16 rows took 68, so the
geometry the f16 kernel could not afford fits three blocks an SM: **4 warps of two row tiles** (128 rows a block, 107-125
registers), where the f16 kernel ran the 16-warp rounds form on this card, one block an SM. Measured on a Colab RTX PRO
6000 (sm_120), resident server, two interleaved rounds against the tree before it:

| | 68 tokens | 261 | 522 | 783 |
|---|---:|---:|---:|---:|
| f16 MMAs (16-warp rounds) | 31.0-32.0 ms | 116.4 | 403 | 873 |
| e4m3, the same rounds form | 31.0-31.9 | 98.8-100.9 | 358.5-359.9 | 778 |
| e4m3, 8 warps whole | | 97.2 | | 743 |
| **e4m3, 4 warps of two tiles** (the default) | | **96.9** | | **729** |

The trunk at 783 tokens 788 -> 697 / 663 / 649 ms by form; the kernel itself **272 -> 136 ms** of the 4-pass fold at
the two-tile form (181 at the rounds form), 41 -> 23 at 261 tokens. The three forms fold to the digit alike (each sum's k
order is the same). The gate's cases on this card, against the f16-MMA build beside them: 6MRR 1.418 A both, 1QYS 0.861 both, 5CAJ 2.073 against
2.050 (the A100's f16 baseline 2.077), 1BRS 0.897 against 0.916, the DNA and RNA bonds 0.063 both, KRAS covalent SG-C25
1.69 against 1.70 A at pLDDT 83.1 against 83.2, the glycerol + phosphoserine case's ligand bonds 0.060 against 0.068.

### The output kernel's stages on sm_12x, and the contraction's tile - measured, and one not taken (2026-11-15)

**The output kernel's weight stages 32 columns wide** (`triangleOutRun`'s NCO; ESMFold2's FP8 path on sm_12x): the
kernel is at the memory - 1.75 KB a pair row at ~1.0 TB/s of the card's 1.8 - with eight warps an SM, its product tile
being 512 bytes a row, so what is left is the barrier a stage: half of them for twice the stage bytes, two 44 KB blocks
an SM where the 16-column form's 37 KB fit two as well. 8-warp blocks (128 rows, half the weight restreaming, one 72 KB
block an SM) lost. Resident server, one session, two interleaved rounds against the tree with the e4m3 input kernel:

| | 261 tokens | 522 | 783 |
|---|---:|---:|---:|
| e4m3 input kernel (2cd86c0) | 90.8-91.4 ms | 317.3-318.0 | 686-690 |
| + 32-column stages | 89.8-91.8 | 315.4-315.9 | 680-683 |
| + 8-warp blocks instead | 93.3 | 322 | 687-692 |

The kernel 159 -> 152 ms of the 783-token fold's kernels: a hair, and the same hair in both rounds and in the arm run an
hour before.

🔴 **AND THE CONTRACTION'S 128x128 TILE, WHICH WINS ITS OWN RACE AND LOSES THE FOLD.** Every cuBLASLt candidate for the
FP8 contraction timed on its own at the padded sizes 272, 528, 784, 1040, 1296, 1552 and 2064 (scratchpad
ef2bench/lt8sweep.cu, C 256): the heuristic's first pick IS the 128x128 tile at 272 and 528, is a 256x128 tile that
loses 1.11x to it at 784, and is the best or within 3% at 1040 and past. Preferring the 128x128 tile from 512 to 1024
tokens took the GEMM **118 -> 107 ms** of the 783-token fold's kernels - and the output kernel that reads its product
**152 -> 188**, the fold 681 -> 709 ms, in two arms built to separate it from the stages (the stages alone 680-683, the
tile alone 708-711, both 709-714). The same product, the same values (the gate to the digit), written in another order:
what the next kernel finds in the cache is part of a GEMM's cost, and a GEMM timed alone cannot see it. Not taken; the
sweep is kept here so it is not re-run.

### The e4m3 transition's warps: measured three ways, and 8 stays (2026-11-15)

`tf8::transitionUpF8K` is 16% of a 783-token fold's kernels on a Colab RTX PRO 6000, the last unswept geometry in that
trunk. Three forms built from ONE tree, each patch echoed before its build, benched interleaved over two rounds:

| | 261 tokens | 522 | 783 | the kernel at 783 | registers |
|---|---:|---:|---:|---:|---:|
| **8 warps, 2 blocks an SM (shipped)** | **90.7-91.4 ms** | **315.2-315.9** | **675.9-678.6** | 99.6 ms | 117 |
| 16 warps, 1 block | 94.3-96.5 | 319.8-320.2 | 689.8-690.6 | 114.3 | 116 |
| 16 warps, 2 blocks | 100.7-105.4 | 349.0-352.0 | 746.2-748.7 | 135.5 | 64 (squeezed) |

So the shipped form wins at every size; 256 rows a block halve the blocks the card can schedule against this kernel's
own prologue, and asking for two of them squeezes it to 64 registers. Not taken.

🔴 **AND THE FIRST RUN SAID THE OPPOSITE, BECAUSE A `sed` PATCH FAILED IN SILENCE.** An arm meant to be "16 warps, 1
block" had only its warp count changed - the launch-bounds line never matched - so what was built was the 16/2 form, and
it read 690 ms against the 8-warp tree's 715 in that session: the slowest form here, measured as the fastest there. The
8-warp tree itself read 715 ms in that run and 676 in this one, the same code on the same card an hour apart. A patch
applied by a pattern is checked by printing the patched line, and an arm is compared only against another arm of the
same run.


### The FP8 campaign on a T4, which runs none of it (2026-11-14)

Every e4m3 form is gated on `fp8Tensor()` (cc >= 8.9), so a Turing card takes only the ungated remainder - the
`deviceMemInfo` cache, and nvcc's codegen of the neighbouring kernels shifted by compiling `f8t::triIn8K256` in a
translation unit of its own. The campaign's first commit (d7c589f) against HEAD, both trees built and benched in ONE
Colab T4 session with the arms interleaved, three folds an arm, median of the repeats: **68 tokens 199.3 -> 193.9 ms
(-2.7%), 261 tokens 1766.2 -> 1673.6 (-5.2%)**, the trunk alone 1572.8 -> 1486.2 - so it is the pair track and not the
sampler. At 261 the arms do not overlap (1749 / 1763 / 1769 against 1672 / 1679 / 1668). The largest T4 gain of the
three ports, and none of it is an FP8 kernel.

## Start-up

`fold`, sequence to PDB in a cold process: 6MRR **1.15 → 0.64 s**, 5CAJ **1.97 → 0.99 s**.
The fold's own compute is 0.09 and 0.40 s of that. The rest:
- **The CUDA context: 0.20 s.** Created while the input is exported (0.16 s).
- **The weights, read with `pread` into pinned buffers rather than mapped: 0.24 s for 2.9 GB.**
  af3's loader, so all three ports read this way. A mapping cost page faults to read, and
  275 ms to tear down when the process exited, after the PDB was written. A file is mapped now only
  when the host reads one of its entries.
- **The warm-up runs while the weights are still arriving** (`M.uploadAsync`). Its kernels read a copy
  still in flight, so its answers are garbage, and every weight derived from the copy is dropped
  afterwards (`forgetDerivedWeights`: the f16 mirrors, the f16 bias copies). The fold is
  byte-identical to one with no warm-up.
- **The warm-up is capped at 96 tokens.** A warm fold the input's size outlasted the upload: 5CAJ's
  261 tokens cost 0.2 s. The warm-up loads kernel modules and cuBLAS plans, and 96 tokens is already
  in the fused kernels' range.

- **`fold` returns once the PDB is written.** On success `cf-ef2 --detach-output` prints `ef2: done` and
  closes stdout, and the driver releases the device after the wrapper has returned (0.14 s), as
  af3's does.

`--profile` prints the context and upload times too.

## Memory

Peak device memory at 783 tokens (5CAJ's chain three times), `--fast`: **15.9 → 6.8 GB**.
- The ESM-C tower's four matrices a block run on their f16 mirror (`gemmH`), and their f32 device copy
  is dropped once the mirror is built (af3's `compactWeights`): 2.29 GB, the bulk of the 2.9 GB of
  weights. LM pair 2.4e-4 against the oracle, as under TF32, and slightly faster (783 tokens: 58.9 against
  61.2 ms). `--no-tower16` kept the f32 copies (removed in 6809482).
- From ~350 tokens (a pair over 128 MB) each phase gives its predecessor's scratch back. Below that the
  scratch is kept, because re-allocating it cost every phase `cudaMalloc`s (6MRR's language model 12 → 9 ms).
- Each phase gives its buffers back when it is done: the language model's pair after z_init, z_init and
  the trunk's scratch after the trunk, the denoiser's after the sampler. The warm-up fold used to keep
  everything it allocated under the real fold.
- The relative position encoding is computed where it is read (z_init, the diffusion's conditioning,
  the confidence head), not kept as a pair tensor.
- The pair-sized intermediates that only feed a projection are made 64 MB of rows at a time: the
  recycle's LN, the diffusion's `[z | rel_pos]` and its per-block normalised pair, the confidence head's
  outer product.
- The distogram is computed only under `--oracle`; nothing else reads it.
- The diffusion's 12 pair biases are kept, in f16 under `--fast`, and the conditioning pair is not.
- The weights' f16 mirror covers the folding bundle only. It used to convert ESM-C as well (1.2 GB),
  which reads only its f32 copy.

`--mem` prints what is in use at each phase.

## Gate

```
python3 ef2/gate.py            # folds against gate-baseline.json, oracles against their bounds
python3 ef2/gate.py --write
```

The folds run on the published bundles (as `fold` does); the oracle checks on the float32 export.

| case | CA RMSD | pLDDT | pTM |
|---|---:|---:|---:|
| 6MRR from its sequence | 1.422 Å | 77.21 | 0.737 |
| 1QYS from its sequence | 0.865 Å | 83.86 | 0.878 |
| 5CAJ from its sequence | 2.077 Å | 90.82 | 0.944 |
| 1BRS A:D from its two sequences | 0.923 Å | 94.46 | 0.967 |
| 6MRR + glycerol + phosphoserine at 3 | 1.625 Å, ligand bonds 0.115 | 80.15 | 0.790 |
| DNA duplex | nucleic bonds 0.063 | 57.24 | 0.155 |
| RNA hairpin | nucleic bonds 0.063 | 60.07 | 0.063 |
| KRAS + sotorasib (AF3's job) | ligand bonds 0.031, SG-C25 1.79 Å | 83.70 | 0.911 |

Bond rms is against CCD ideals, scored by `af3/bonds.mjs`; it may move 0.01 Å. The covalent
distance must stay under 2.2 Å, which is bonded and not merely near.

The gate also checks every `data-*/` that has an `oracle-f32att/`, in both precisions:

```
cpp/featurise/ef2-featurise ef2/data-x --sequence=...
~/venv_ef2/bin/python ef2/oracle.py ef2/data-x --out ef2/data-x/oracle-f32att --float32-attention
```

I tightened its bounds once to confirm it fails.

## Traps it cost

- 🔴 **A slow upload folded a different protein.** The warm-up runs while the weights are still being copied up,
  then forgets what it derived from them - but `Wbf`, the bf16 copy of each trunk block's transition that the
  bf16-pair path (every input past 80 tokens) reads, was cached by name and never forgotten. On a cold page cache the
  later blocks were copied before they had arrived, for good: 1BRS through ESMFold2 at pLDDT 28.6 and 13.2 A where
  it is 94.1 and 0.58 A, the 600M model's 5CAJ 90.7 -> 63.6 and 1TIM 90.8 -> 50.6. It looked like nondeterminism (the
  same command right one hour, wrong the next) and was found only by comparing against upstream right after its 26 GB
  model had emptied the page cache. `--slow-upload-ms=<ms>` made the slow disk on demand (removed in 6809482), `test:standalone`
  holds a slow upload byte-identical to a fast one, and `test/cuda-derived-caches.test.js` requires every cache of
  device weights in this port's include graph to register a forget hook. The same warm-up also parked the ESM-C tower
  under its own upload when room was short ("cannot put a model.bin on the device"); it no longer parks at all.
- **The reference is not float32 on CUDA.** The model autocasts three stages to bf16 there, and
  `from_pretrained` discards `esmc_precision`, so ESM-C is always bf16. Casting after the load keeps
  bf16-rounded weights. Measured against that, ESM-C read 6.8e-3, and it reads 9.2e-7 against a real
  float32 reference.
- **Half of q and k were never normalised.** A kernel launched 128-thread blocks over a grid sized
  for 256, the same class as native AF2's side-chain kernel. Block 0 of the inputs embedder read 0.14.
- **A padding zeroed once is not zeroed for another size.** The unfused triangle zeroed its padded
  planes once per buffer. A warm-up at another size leaves data where the next layout's padding is,
  so it now re-zeroes when the padded size changes.

## How large a fold fits (in progress)

### Where each port stops, measured (2026-11-14)

Single sequences (a 161-residue protein repeated), the default passes and steps, folded until one ran out. "T4" is
a real Colab T4 for ESMFold2 and otherwise this A100 held to a T4's memory, shared-memory limit and kernel family
(`--smem-limit=65536 --flash-reg=1 --emulate-cc=75`, hooks removed in 6809482, a second process holding all but
14.6 GiB - and for ESMFold2's own change the binary BUILT for sm_75, which is the only way the T4's device code runs).

| | T4 (15 GB) | A100 (40 GB) | what holds the limit |
|---|---:|---:|---|
| AlphaFold 3 | 4,400 folds (452 s here); not pushed further | 8,300 (its fit check) | the bf16 pair beside the triangle's whole `b` |
| AlphaFold 2 | 4,000 folds, 4,500 does not | 7,000 folds (39.7 GB, 1,182 s) | its pair is f32 on a card short of room - its blocked and in-place forms have no bf16 form |
| **ESMFold2** | **3,000 folds** (672 s on the T4; 3,100 simulated, 3,200 does not) - **it was 2,400** | 6,000 folds (39.2 GB, 575 s), 7,000 does not | the bf16 pair beside the triangle's whole `b`, 25 GB each at 7,000 |

🔴 **ESMFold2 HELD AN f32 PAIR ON A T4, AND NOTHING NEEDED IT TO.** Its 16-bit pair was switched on by a test for bf16
tensor instructions (Ampere on), because the fused triangle that reads such a pair multiplies bf16 operands into a
bf16 product. But the pair's storage type and the operands' type are separate template parameters in every one of
those kernels: a T4 now holds z in bf16 with f16 operands into an f32 product a block at a time
(`triangleBlockedFusedAs<half, float>`, the block's product narrowed to bf16 for the output kernel's rectangle form),
and its transition's down projection goes through an f32 chunk of rows into the pair. On a Colab T4: 2,400 residues
folded and 2,800 ran out; **2,800 and 3,000 fold now**, 5CAJ lands 0.015 A from the f32 pair's fold (2.055 against
2.053 A from its crystal, pLDDT 90.90 / 90.85), and the big-input trunk is **1.5x faster** - 1,000 residues
51.4 -> 33.0 s - because the fused blocks it was excluded from are faster than the cuBLAS ones. An Ampere-or-newer
card runs exactly what it ran: its folds are byte-identical, ordinary and big-input (the since-removed `--big`) alike.

🔴 **AND `--emulate-cc=75` (since removed) ALONE DID NOT REHEARSE THIS**: it changed the host's choices, and the device code
is still the card's own build. The first two attempts died there in ways an sm_80 binary would have hidden - the
output kernel's rectangle form refusing an f32 product, and the T4's transition writing f32 into a bf16 pair.
`bash build.sh --archs=75 ef2` and the same build runs the T4's device code on this card.

Still open, by size: AlphaFold 2's short-of-room forms in bf16 (about a fifth more length on every card: ~8,500 on
40 GB, ~4,900 on a T4); a refusal up front for ESMFold2 and AlphaFold 2, which past their limits end in "out of
device memory" where AlphaFold 3 names the longest fold the card takes; and the 600M tower's 1.15 GB, which stays
on the device through the trunk on one GPU (several GPUs drop it).

The notes below are older than this table where they disagree with it.

"Short of room" is af3's free-memory line now (2026-10-07; `shortPair`, common.cuh): 18x the f32 pair
against the room this process had at its first ask, where it was a 64th of the card - 790 residues on 40 GB, ~480 on
a T4. At 1044 residues on the A100 the ordinary paths take the trunk 3424 -> 3197 ms (a cold fold) for a peak of 9.0
GB against 7.8; under a simulated T4 (all but 14.6 GiB held, its shared-memory limit) 780 residues fold on the
ordinary paths in ~6.7 GB. `LOCALFOLD_SHORT_PAIR_TIMES=0` was the old rule (arm removed in 40aeaf6). (af2 keeps the old rule: at 1275
residues its two modes are 9.90 against 9.84 s.)

On a card short of room (`shortPair`): **z_init is streamed** - it is row-local (the language model's pair
term comes from per-token states through a pair MLP, a block of rows at a time), so each recycle makes it
a block at a time and adds it into z, in the stored form's block size and order: byte-identical, and
neither z_init nor the language model's pair (two 256-channel f32 pairs) is kept. The **triangle
multiplication goes in output blocks** (`triangleBlockedEf2`, on af3/src/triblocked.cuh, shared
with af2) where the whole form would not fit with room to spare. `--big` (since removed) forced both;
6MRR 1.422 A either way, and check-native-worker passed under it. A simulated T4 folds 1,600 residues.
On the same short card the pair transition normalises a chunk of rows at a time (the whole f16 normalised
pair was 2.95 GB at 2,400), the confidence head's last call normalises the trunk's z in place and parks its
residual in pinned host memory while its blocks run (two 256-channel pairs fewer), and the distogram goes a
block of pair positions at a time (z + z^T and the logits were 5.9 and 2.95 GB whole) - each the same
arithmetic, byte-identical (contacts identical at 600). **A simulated T4 now folds 2,000 residues** (trunk
30 s, CA-CA median 3.793, none out of band). At 2,400 the trunk finishes and the diffusion conditioning's own
256-channel pair (5.9 GB, `dc.pair`) is the next holder - it would want AF3's streamed conditioning, which was
not ported; at 2,800 the triangle's fixed operand (4 GB) no longer fits.

**On several GPUs (`--gpus=N`, mgtrunk.cuh) 16,549 tokens fold on 8 x 40 GB** - AlphaFold 3's length there (simulated:
one rank of 8, the since-removed `--mg-simulate`; trunk 372 s, the confidence head 26 s). Each rank holds two 17.65 GB shares of
the 256-channel bf16 pair (its rows of z, and the triangle's product), so everything else had to come out of 6.8 GB:
`token_bonds` stays on the host (`Model::hostOnly`; the kernels read each row's bonded columns, `Bonds` - its dense
[T, T] was 1.1 GB a GPU, and a fold reading it so is byte-identical), the triangle's mask of ones is never made
(1.1 GB), the ESM-C tower's matrices leave the device once the language model has run (1.15 GB), the sharded
triangle's windows and gate chunks go to C / 32 where every rank is short at C / 16 (the 1TIM dimer on 2 ranks
0.000 A either way), and the sampler's gathered attention rows are given back
before the head (alone, they held a 1 GB shared segment). It was 14,820 before. Splitting the product share by rows
does not work: a pass's output updates its rows of z, and every later pass's operands are read from all of z. The
triangle's rounds (its operands a window of channels at a time, the input pass repeated each window) are taken only
where the whole form's own buffers do not fit on every rank - asked of the ranks, once a shape; `shortPair`'s rule
had them on with 30 GB to spare, where the repeated input pass was 41% of a rank's GPU time: a simulated rank of 8's
trunk at 4,940 tokens 19.65 -> 13.33 s (the one-GPU fold's is 114.6 s), at 9,880 97.0 -> 72.9 s. Where rounds are taken, their
input pass is a window's rows read whole for 8 of 256 channels - 32 times a triangle at C / 32, 160 of the 417 s
trunk at 16,549 tokens (nsys) at 0.71 TB/s: a window takes the plain 8-warp form where the whole pass takes the
two-tile one, and `lnRowsToShared` reads a bf16 row 16 bytes a lane - 24.9 -> ~18 ms a window there, the trunk
417 -> 372 s (the LayerNorm's sums in another order: the 1TIM dimer on 2 ranks 1.520 -> 1.526 A from its crystal,
rounds and the whole form alike). The confidence head pins nothing of its own: its residual is the bf16 rows its
blocks take, kept on the device where the trunk's share stayed through the sampler (every rank with 5 shares and an
eighth of the card spare), else in the share's pinned host buffer - the head 3.3 -> 0.9 s at 4,940 tokens, 14.4 ->
5.6 at 9,880, 52.7 -> 26 at 16,549, and 35 GB less pinned host memory a rank there.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100, warm, `ef2-fast-600m`:

| | 6MRR (68 tokens) | 5CAJ (261) |
|---|---:|---:|
| language model | 10 ms | 15 ms |
| trunk, 4 passes | 43 ms | 320 ms |
| sampler, 11 steps | 28 ms | 48 ms |
| confidence | 4 ms | 18 ms |
| sequence to PDB, cold process | 0.64 s | 0.99 s |

**The triangle's input kernel in warp sets at a small pair** (2026-11-30; dev/af2.md has the reasoning). From 80
tokens the trunk ran `triIn256K` at about one 4-warp block an SM (96 tokens: 72 blocks, 65.6 us a call, each warp two
row tiles and all 40 weight steps). `triInSK` at 256 channels: 64-row blocks of two 4-warp sets while each has an SM
to itself (to 83 tokens), else 128-row blocks of two 8-warp sets while those do (to 117 tokens). The trunk, warm
(`~/af2bench/e2b.py`, ef2-fast-600m): 80 / 96 / 112 tokens 33.1 -> 27.4, 36.3 -> 34.3, 38.7 -> 36.9 ms. Two 64-row
blocks an SM lose to the 128-row form (96 / 112: 36.8 / 39.3). With it the fused trunk beats the unfused one from
about 64 tokens, so `FUSED256_MIN_TOKENS` is 66 where it was 80: at 40 / 56 / 68 / 76 tokens fused 23.9 / 24.5 / 26.4 /
27.2 ms against unfused 13.3 / 18.7 / 27.8 / 30.8. Not done: the same for `transitionUpK` (90 us a call at 96 tokens)
and `triangleOutK` at 256 channels (43 us), both at one block an SM there.

**...and the other two fused kernels** (the same day): `triOutWK` (the triangle's output kernel in warp sets with the
weight streamed in 16-column tiles a set - 135 KB of it cannot be held whole as `triOutSK` holds 128 channels') and
`transitionUpSK`, both two sets of 4 warps on 64-row blocks while each has an SM to itself (to 83 tokens). The trunk,
warm: the output kernel 68 / 80 tokens 26.3 -> 25.1, 27.3 -> 26.0 ms; the up projection 25.2 -> 22.9, 26.0 -> 24.7.
Their 128-row forms lose (output 96 / 112 tokens 34.9 / 39.7 against 34.3 / 36.6; up projection 34.2 / 37.7 against
34.4 / 36.8), and four sets are level with two. `FUSED256_MIN_TOKENS` 66 -> 60 (fused against unfused at 40 / 48 / 56 /
64 tokens 19.9 / 20.2 / 20.5 / 21.5 against 13.4 / 15.9 / 19.1 / 22.7). The trunk now, warm, against the start of the
day: 68 / 76 / 80 tokens 27.8 -> 23.1, 30.8 -> 24.3, 33.1 -> 24.9 ms; 96 / 112 36.3 -> 34.3, 38.7 -> 36.8; 128 unchanged
(57). A step is left at 84 tokens (24.9 -> 33.5 ms), where the 64-row blocks stop fitting one an SM.

## Moved from the README (2026-11-30)

From the introduction (the README keeps a one-sentence summary of what the references are):

It runs ESM-C and ESMFold2's language-model shim, the inputs embedder (a sliding-window atom transformer), the
24-block pair trunk over four passes, the diffusion module with its EDM sampler, and a confidence head. It is held
stage by stage to the references on exactly the same input: the trunk and sampler to biohub's own forward (the `esm`
package), the confidence head to Synthyra's `ConfidenceHead` (biohub ships the checkpoint without a head; Synthyra
trained one on the same frozen trunk). Its features are byte for byte the ones the LocalFold website builds.

The section "On Colab and the website":

## On Colab and the website

LocalFold's Colab backend folds with this binary: its worker (`python/localfold/worker.py` in the LocalFold
repository) keeps the model resident (`cf-ef2 - --serve=<dir>`) and streams the trunk's contacts and every sampler
frame to the page.

The section "Gate" (the README keeps it without the reference-dump clause):

`python3 ef2/gate.py` folds eight cases on the published weights - proteins, a complex, a ligand with a modified
residue, a DNA duplex, an RNA hairpin and AlphaFold 3's KRAS/sotorasib job - scores them against the deposited
structures and CCD bond ideals, and holds them to `gate-baseline.json`; it also checks every local reference dump it
finds against its bounds. `python3 ef2/gate.py --write` re-records the baseline after a deliberate change.

The closing pointer:

Development notes - what was measured, tried, taken and not taken, the kernels, start-up, memory, exactness tables,
the released models' internals and the traps: [dev/ef2.md](../dev/ef2.md).

## The sampler without its host round trip, and two small ones (2026-12-11, a GH200)

`--profile` times the trunk alone; with the profiler held over the sampler too (a local patch, not kept) a 512-residue fold's
sampler was 169 ms of kernels in a 212 ms walk: every one of its 138 steps brought the prediction down, centred, rotated and
re-noised the positions on the host in float64, sent them up and synchronised.

- **The walk on the device** (`sampler.cuh`: `samplerPreK`, `rigidAlignK` - cpp/af3/src/rigid.cuh's, boltz2's - and
  `samplerEulerK` around the captured denoiser; the host only draws, into a pinned slot a step, ahead of the queue; one GPU
  and no `--frames`, else the old loop). Sampler 152 -> 130 ms at 256 residues, 212 -> 171 at 512, 343 -> 263 at 1,024; the
  structures the same to the PDB's third decimal (random 256 and 512, 5CAJ: 1.860 A either way), pLDDT and pTM to the digit.
  The float64 sums run in another order (a reduction where the host summed in sequence), so it is not bit for bit.
- **The token blocks' q | k | v | gate projection written f16 by the GEMM** (`ltGemm`'s `yHalf`), where it was f32 rows and
  `toHalfRowsK`: 2.7 us a block of every step, the sampler 212 -> 205 ms at 512 before the change above.
- **64-key tiles for the token attention on Hopper** (af3/src/flash.cuh, dev/af3.md): the sampler 263 -> 255 ms at 1,024, ~1 ms
  below that.
- **The contraction in FP8 on Hopper** (`fp8TriHopper`, as AF3's: a bf16 pair's Hopper path alone; `--no-fp8` turns it off).
  `triIn90K<..., PF8>` writes the planes e4m3 and `triContractTN` contracts them with cuBLASLt's FP8 GEMM, both directions in
  the outgoing layout (the incoming one's pair read transposed, on the square grid). The contraction 25.7 -> 17.1 ms of a
  512-residue trunk and 170 -> 103 of a 1,024-residue one. 🔴 **THE PLANES' BYTES GO DOWN TWO TOKENS AN ELEMENT.** The first
  form gathered four lanes' bytes into a word by shuffles and gave the contraction's gain straight back (the input kernel 55 ->
  75 ms at 512, 220 -> 305 at 1,024). A 16-bit element of one channel's tokens g and g + 8 is ONE `stmatrix.trans` for the
  warp's 16 tokens of 32 channels (the bf16 planes took two), with a sixteen's tokens in the order (0, 8, 1, 9, ...) - the
  axis the contraction sums over, a and b alike, so the product is unchanged (the folds' pLDDT and pTM the same to the digit
  either way). The trunk 48.6 -> 45.3 ms at 256 residues, 203 -> 194 at 512, 886 -> 815 at 1,024.
  An approximation: 5CAJ's RMSD 1.860 -> 1.859 A, its pLDDT 90.81 -> 90.40 and pTM 0.9442 -> 0.9427, the same 0.41 on four
  seeds - with the 0.17 the stored baseline was already ahead of this binary that passed the gate's 0.5, and this card's
  baseline was re-recorded.
- **The input kernel's products on e4m3 operands** (`triIn90K<..., W8>`, with the FP8 contraction above: the same switch). The
  FP8 cards' input kernel has been e4m3 since 2026-11-14 at twice the f16 form's rate; `wgmma` takes e4m3 too (m64n64k32).
  The LayerNorm'd rows leave the registers as e4m3 at x16 - `ln_regs8`, the raw bf16 fragments by the same `ldmatrix` - and
  the weights are packed e4m3 at a power-of-two scale (`pack8K`), a block 16 KB where it was 32, so a ring slot holds a whole
  block and two are in flight. 🔴 **THE K AXIS IS PERMUTED, AND THAT IS FREE.** An e4m3 A register is four k of one row; this
  thread's values of a 32-k step are k = 2 q, 2 q + 1 and those + 8, + 16, + 24. They go into the registers in that order and
  the weights' k is packed in the same one: a dot product does not care, and no shuffle is spent.
  The trunk 45.5 -> 43.2 ms at 256 residues, 195 -> 178 at 512, 818 -> 754 at 1,024.
  What it costs, 5CAJ over six seeds against `--no-fp8` (the f16 forms): pLDDT 89.73-89.76 against 90.81-90.84 (0.41 of it the
  FP8 contraction's), pTM 0.938 against 0.9445, CA RMSD 2.065 against 2.033 A on average (1.875-2.193 against 1.860-2.154: the
  seeds differ more than the forms). This card's baseline re-recorded again.
- **The pair transition's up-projections e4m3 too** (`transIn90K<..., W8>`; first set aside - see the next lines - then measured):
  the LayerNorm'd tile e4m3 at x16 (two slabs where f16's were four), W1 e4m3 at a power-of-two scale with a slice's a rows and
  b rows in one ring slot (two slots a slice where there were three), two m64n64k32 chains so silu(a) still runs under b's; the
  down projection stays f16. The trunk 42.5 -> 38.5 ms at 256 residues, 176 -> 156 at 512, 750 -> 674 at 1,024.
  5CAJ over six seeds with all three FP8 forms: pLDDT 89.83-89.84, pTM 0.938, CA RMSD 2.102 A on average (1.919-2.210);
  with two (the contraction and the input kernel) 89.73-89.76 and 2.065; `--no-fp8` 90.81-90.84 and 2.033 (1.860-2.154). The gate
  passed on the baseline recorded for two forms.
  (It had been declined on AF3's arm of the same trade - an update 5.8e-2 from float64 where f16's is 2.1e-2, for 0.8% of an AF3
  fold. Here it is a tenth of the trunk, and the fold's own numbers moved less than the seeds do.)
- **The denoiser's widenings f16 from their GEMMs** (the token blocks' swish weights and the atom blocks' ffnUp: `ltGemm`'s `yHalf`,
  then `swigluRowsHK` reading f16) where they were f32 rows: the sampler 128 -> 126 ms at 256 residues, 168 -> 164 at 512, 255 ->
  248 at 1,024; 5CAJ's pLDDT, pTM and RMSD to the digit.
- **A pass's z_init added by the bf16 conversion itself** (`ef2AddToBf16K`: the f32 add in place and `ef2ToBf16K` were two passes over
  a 268 MB pair at 512 residues): the trunk 178.3 -> 175.2 ms at 512, 754 -> 750 at 1,024, the outputs identical.
- **The step's adaptive-LayerNorm projections f16** (`gHalf`: `singleProjections`' two GEMMs write `d.G` f16 through `ltGemm`'s `yHalf`,
  and `adaLNHalf768K` and the last block's `gateAddK` read it so). The table is [tokens][72 entries][768] - 113 MB a step f32 at
  512 tokens, written by the GEMMs and read back in slices by 25 kernels a step. The sampler 126 -> 124 ms at 256 residues,
  165 -> 161 at 512, 247 -> 241 at 1,024; 5CAJ 89.82 / 1.917 A against 89.83 / 1.919.
- **The fast models' pair bf16 between passes** (as the released models' already was): the recycle's LayerNorm reads the blocks' bf16
  pair itself (`ef2LnBf16K`) where each pass widened it to f32 for that one read, and only the last pass widens. The trunk 157.8 ->
  153.6 ms at 512 residues, level within the noise at 1,024 (665-673 before, 670 after); 5CAJ 89.68 / 1.864 A (89.82 / 1.917).
- **The sampler's token attention on `tok90`** (af3/src/tok90.cuh, through the shared `flashGrid`: nothing changed here). The
  sampler 124.0 -> 119.2 ms at 256 residues, 161.5 -> 154.3 at 512, 241.3 -> 224.2 at 1,024.
- **The sampler's sigmoids on one special-function instruction** (`sigmH`, (1 + tanh(v / 2)) / 2, where 1 / (1 + e^-v) is an
  exponential and a division): the adaptive LayerNorm's gate and its fused residual gate (`adaLNHalf768K<.., TANH>`), the token and
  atom widenings' swish (`swigluRowsHK`) and the atom attention's output gate (`swaWindowMMAK`) - each rounded to f16 straight after,
  or (the residual gate) multiplying an f16 product. The sampler 119.3 -> 115.4 ms at 256 residues, 153.5 -> 149.4 at 512, 224.2 ->
  219.8 at 1,024; 5CAJ over four seeds the same to 0.01 pLDDT and 0.004 A. Measured on the way and not taken: the adaptive LayerNorm
  a warp a row with six float4s a lane (no block-wide barrier) - 25 ms BEHIND at every length with the exponential form, 6 behind
  with tanh: a block a row spreads the row's special-function work over six warps.
- **More of the sampler's GEMMs writing f16** (`ltGemm`'s yHalf, as the widenings and the conditioning table already did). The token
  block's two updates - the attention's and the transition's output projections - read f16 by the adaptive LayerNorm's fused
  residual add (`adaLNHalf768K<.., OH>`, `gateAddK<.., XH>`): the sampler 115.6 -> 114.7 ms at 256 residues, 149.5 -> 149.0 at 512,
  219.5 -> 217.9 at 1,024. The atom block's q | k | v | gate projection (4.4 MB a block at 4,256 atoms where the f32 rows were 8.7),
  read f16 by `qkvPrepare128K<.., QH>` and the window attention's gate (`swaWindowMMAK<.., GH>`): 115.5 -> 113.1, 149.0 -> 146.5,
  217.5 -> 212.0. 5CAJ over four seeds the same to 0.01 pLDDT and 0.005 A after each. Not taken: the atom block's two updates
  (`attnOut`, `ffnDown`: 2.2 MB each) f16 into `rmsModulateK` - level within the noise at every length.
- **Not taken: the pair kernels' loaders as one trailing warp** (288 threads a block where they are 384, hoping for 65,536 / 288 = 227
  registers a thread: `triOutG90K` spills 22 words). ptxas counts a block's threads in whole warpgroups - 288 is 384 to it - and it
  DOES honour `setmaxnreg`: its "Used 168 registers" line is the launch budget, not the consumers' 232-240. Without the setmaxnreg
  pair every one of the four kernels spilled (300-900 bytes). Reverted before a fold was run.
- **Looked at and left** (2026-12-11): the sampler's pre-step kernel as two launches (AlphaFold 3's gain: level here, 146.7 ms either
  way at 512 residues); the host's per-step draws (skipped entirely: 146.1 against 146.2 ms - they run ahead of the queue as meant);
  the confidence head (8 ms at 512 residues: the same four pair kernels, nothing of its own above 0.4 ms). The trunk's three pair
  kernels are each bound by two consumer warpgroups' products (`triOutG90K` ~300 TFLOP/s) and a third does not fit their registers.
- **The cold fold** (2026-12-11; every benchmark above is a warm one, and `cf-ef2 --sequence=...` is a cold one). A 256-residue
  chain, the stages of a first fold against a warm one: language model 94.5 ms (3.7), inputs 6.5 (0.6), trunk 73.5 (38), sampler
  125 (112), confidence 8 (2.3). Two causes, found by timestamps. (1) cuBLAS loads each of its kernel families the first time one
  is asked for, 15-35 ms each with the queue stalled: the first cuBLASLt f16 product, the first f32 one, the first f16-to-f32, and
  the first bfloat16 one (38 ms of the language model's pair MLP by itself). A thread of its own (`warmCublas`, ef2.cu) now asks
  for them on handles and a stream of its own, 64 x 64 products of nothing, while the weights go up; the fold joins it first.
  (More shapes - a tower block's, a denoiser block's - bought nothing: the load is by family, not by shape. Nor did the FP8
  family, nor touching our own largest kernels with cudaFuncGetAttributes.) (2) The e4m3 packers took each weight's largest |w| by
  downloading the weight and looping over it on the host: now a reduction on the device and four bytes back (`absMaxH`). Cold
  stages now: language model 19 ms, inputs 4.4, trunk 46, sampler 119, confidence 4.4 - 308 -> 193 ms - and the whole command
  0.72 -> 0.64 s at 256 residues; the structure the same to the digit, warm folds unchanged.


## INT8 tensor forms on an A100 (2026-12-11, branch fable-52-opt-A100)

An Ampere card has no FP8 tensor instruction, but its INT8 one (`mma.sync m16n8k32 s8`) runs at twice the f16 rate: measured
on this A100, registers only, 620 TOP/s against 310 TFLOP/s at every block shape tried. `int8Tensor()` (af3/src/common.cuh:
compute capability 8.0 to 8.8; `--no-fp8` turns it off with the FP8 forms) is this card's switch for the 8-bit forms.

- **The pair transition's widening on INT8** (`transi8.cuh`, `transf8.cuh`'s kernel with the operands int8: a LayerNormed row
  at its own scale, 127 / max|x| by two shuffles in the quad that holds it; W1 at a scale an output column, the inverse
  scales riding in the weight chunk; int32 accumulators widened in the epilogue; the gated rows bf16 as before).
  `ef2/test_transi8.cu`: 1.0e-2 from a float64 reference (the f16 kernel 1.7e-3), 1.1e-2 - 3.0e-2 from the f16 kernel on a
  fold's own rows. The trunk, ms, against `--no-fp8`: 128 residues 54.2 / 57.0, 256 157.6 / 160.1, 512 571 / 589, 1,024
  2,444 / 2,533, 2,048 11,601 / 11,986. The gate's every case within tolerance (5CAJ 90.61 pLDDT, 1.851 A).
  What the kernel waits on, by taking parts out (512^2 rows, 1.36 ms a call where the f16 one is 1.44): the LayerNorm
  prologue 0.19, the weight stream 0.15, the stores 0.38 (537 MB of gated rows at the memory's speed), and a chunk loop of
  0.63 in which the products (0.5 ms alone, ~550 TOP/s) and the epilogue with its fragment loads (0.6 alone) overlap. The
  products are no longer the bound: the gated rows' bytes are. Three blocks an SM (85 registers) and one were both behind.
- **The s8 weights packed on the device** (`ti8::quantiseW1K`, a block an output column): the host packer downloaded each W1 and
  stalled a COLD fold - trunk 262 ms against 181 with `--no-fp8` at 256 residues, confidence 22 against 9; now 180 and 9 (a warm
  trunk is 157). With the GH200 branch's cold-fold commits (the K-major packer, `warmCublas`) a cold `cf-ef2 --sequence=` of 256
  residues is 1.08 s of wall on the A100, language model 56 ms.

- **The pair transition whole in one INT8 kernel on an A100** (2026-12-11, `ti8f::transitionI8K`): LN, the s8 widening, SwiGLU
  and the down-projection (f16 MMAs, f16 accumulators) with the widened rows never leaving registers. Trunk 54.2 -> 49.2 ms at
  128 residues, 157.6 -> 152.9 at 256, 571.4 -> 556.7 at 512, 2443.5 -> 2363.9 at 1,024, 11601 -> 11340 at 2,048. Six seeds
  of 5CAJ against `--no-fp8`, seed for seed: 0.05 A (the widening alone 0.03; two seeds 0.35), pLDDT -0.03. `ef2/gate.py`
  passes on the unchanged baseline. Taken where an SM holds two 76 KB blocks; an sm_86 card keeps the two-kernel form.
  `ef2/test_transi8f.cu` is its standalone test. Measured and lost on the way: an s8 small-M GEMM for the sampler's token
  blocks (0.24-0.62x cuBLAS f16; those GEMMs are not bound by their weights' bytes).

- **The triangle's input kernel on the INT8 tensor cores** (2026-12-11, `ef2/src/trii8.cuh`): LN, the projection and its
  gate and the gating linear with the rows s8 at a scale a row and the weight tiles s8 at a scale an output column. 128
  registers and 34 KB a block: four blocks an SM (the f16 two-tile form: two). Kernel 0.90 -> 0.65 ms at 512 residues,
  3.50 -> 2.49 at 1,024 (`ef2/test_trii8.cu`: a, b, t2 within 8e-3). Trunk 49.2 -> 46.5 ms at 128, 152.9 -> 143.6 at 256,
  556.7 -> 505.3 at 512, 2363.9 -> 2156.9 at 1,024, 11340 -> 10512 at 2,048. Six seeds of 5CAJ against `--no-fp8`: 0.05 A,
  pLDDT -0.01; `ef2/gate.py` passes on the unchanged baseline. The plain form only: the blocked (big-input) paths and
  sm_86 cards keep triIn256K.
- **The triangle's output kernel on the INT8 tensor cores (af3/src/trouti8.cuh, 2026-12-11)**: 128-row blocks, three an SM
  (168 registers, no spills), the gate and residual loaded ahead of each step's MMAs. `af3/test_trouti8.cu`: the update
  8.8e-3 from the f16 form; 0.87x at 128 tokens, 1.38x at 160, 1.14x at 256, 1.28x at 512, 1.29x at 1,024 - taken from 1.5
  blocks an SM. Trunk: 140.0 -> 134.5 ms (256), 495.3 -> 472.4 (512), 2127 -> 2016 (1,024), 10386 -> 9926 (2,048).
  5CAJ at six seeds, same seed against the all-f16 build: 0.03 A, pLDDT +0.06. Four blocks an SM measured: 1.01x (spills).
- cuBLASLt's int8 batched GEMM measured for the triangle contraction (2026-12-11): 74 TOP/s on the A100 (one algorithm, no tensor-core form) against bf16's 210 TFLOP/s at 512 tokens and 276 at 1,024 - an s8 contraction would need its own kernel and a scale a (channel, row) known before the rows are written; not built.
- ti8f ablated (2026-12-11, 262,144 rows, 1.73 ms): without the s8 products 1.65, without the f16 products 1.64, without either 1.49, without the per-chunk staging and its barrier 1.33, without all of them 1.07 - the tensor instructions are a seventh of it. Geometries that stage less a row all lose to 4 warps x 3 blocks: 6 x 2 1.81, 8 x 2 1.82, 12 x 1 2.07, 3 x 4 2.25; a third stage (two chunks ahead) 1.77. Left as it is.
- The blocked triangle on the INT8 kernels (2026-12-11): trii8.cuh and trouti8.cuh take triIn256K's / triangleOutK's rectangle
  (i0, J, j0, size; not transposed or strided) and null a, b or t2 (no t2: the gating linear's steps are not run). Alone, on
  both rectangle orientations: a, b and t2 relRMS 7.3e-3..7.8e-3 from the f16 kernel, the whole form's. A 4,096-token fold:
  trunk 66,909 -> 59,409 ms (triIn256K was 30.9% of it, triangleOutK 11.9%), CA-CA median 3.822 -> 3.819 A, 99.3% in band,
  pLDDT 61.68 -> 61.78. A scratch build with every 256-channel fold on the blocked path passes the gate (18 ok; its profile
  at 512 tokens: 384 triInI8K launches for the whole form's 192). Still to take: the b-only and a-only launches each run
  both planes' MMAs (a and b share a tile's columns).
- The s8 forms on the barnase-barstar probe (1BRS A:D from sequence, GH200's suggestion; six seeds, `--no-fp8` the f16 arm):
  ESMFold2 96.78 -> 96.75 mean CA pLDDT, -0.03 at every seed. Of the ~1 point budget for its 8-bit forms, 0.03 is spent here.
- The blocked triangle's one-plane launches on their own tiles (trii8.cuh's ONE form, `packOne`): b alone over the plane
  0.544 -> 0.356 ms at 512 tokens, 2.064 -> 1.297 at 1,024 (f16: 0.735 and 2.868); a, b and t2 within the whole form's
  7.3e-3..7.8e-3 of the f16 kernel on both rectangle orientations.
  In the fold: a 4,096-token trunk 59,409 -> 54,226 ms (66,909 before the INT8 rectangle forms), pLDDT 61.78 and the chain's geometry as before. Both gates pass.
- **What the FP8 forms do to a fold, sample for sample** (2026-12-11, after issue #19). 5CAJ, six seeds, each folded with the three
  e4m3 forms and with `--no-fp8`: the SAME seed's two structures are 0.46 A apart (0.23-0.56), which is what two seeds of one arm
  are (0.25-0.66); pLDDT 1.17 lower. A fold's mean hides nothing here, but an ensemble statistic would see a second seed's worth
  of noise from the arithmetic alone.
- **Written, measured and NOT taken: the transition's up-projection on s8** (wgmma `m64n64k32.s32.s8.s8`, borrowed from the A100
  branch's transi8.cuh: a LayerNormed row at a scale of its own, 127 / its largest |x|; W1 at a scale an output row; int32
  accumulators). MORE ACCURATE: with that one form s8 and the other two e4m3, the same-seed distance to `--no-fp8` is 0.25 A
  (0.15-0.54) where all-e4m3 is 0.46, pLDDT -0.99 against -1.17. And SLOWER: `transIn90K` 50.2 -> 68.5 ms at 512 residues, the
  trunk 156 -> 171, 671 -> 715 at 1,024 - most of what the e4m3 form had gained. Not the instruction's rate (a loop of them: s8
  and e4m3 both ~1,900 T(FL)OP/s on this card, alone or with an f16 chain in flight), not the int-to-float conversions (replaced by
  a bit trick: the same), not the scale loads (constants: 167), not zeroing the accumulators a slice (scale-d 0 on a chain's first
  product: the same) - but the SAME kernel with the e4m3 opcode in place of the s8 one is 160. Unexplained; the code is not in the
  tree. If the accuracy is ever wanted more than the speed, it is `git show` of this note's commit away in the scratch notes only.
  Two things that DID fall out: (a) a bug class - one warpgroup staging its residual through shared memory the OTHER still reads
  its row scales from gave finite garbage, an f16 overflow and NaN three kernels later; (b) `wgmma`'s scale-d of 0 makes a chain's
  first product overwrite its accumulators, so they need no zeroing (no gain in `transIn90K`, identical bits).
- **Which FP8 form costs the accuracy: the triangle input's e4m3 WEIGHTS, and nothing else** (2026-12-11; prompted by the A100
  branch finding its s8 transition 0.03 A from f16). 5CAJ, six seeds, each form alone against `--no-fp8` at the same seed
  (distance between the two structures; pLDDT difference; trunk ms at 512 / 1,024 residues, none 202 / 878, all three 157 / 674):

  | form on | same-seed distance | pLDDT | trunk |
  |---|---|---|---|
  | the transition's e4m3 up-projection alone | 0.07 A | -0.00 | 184 / 806 |
  | the triangle's e4m3 planes and FP8 contraction alone (f16 weights in `triIn90K`) | 0.07 A | +0.08 | 194 / 808 |
  | ...and its e4m3 weights and LayerNormed rows (`triIn90K`'s W8) | 0.31 A | -0.87 | 172 / 752 |
  | all three | 0.46 A | -1.17 | 157 / 674 |

  So the point of pLDDT the user accepted buys the 22 ms (512) that W8 is worth in `triIn90K`; the other two forms are inside
  0.07 A, a sixth of the seed-to-seed spread. A weight's quantisation is the same error at every token, where an activation's
  is noise - and the contraction then sums products of two such projections. An s8 form of those weights (a scale an output row)
  is the obvious repair if the s8 wgmma's slowness in a real kernel (above) is ever explained. The switches used for this table
  are not in the tree.


## An s8 triangle input on Hopper (2026-12-12): the accuracy back, 5% of the trunk - opt-in, `EF2_TRI_I8=1`

The FP8 forms' whole accuracy cost is the triangle input's e4m3 WEIGHTS (the per-form table above). `triIn90K<..., I8>` runs
that kernel on `wgmma ... s32.s8.s8` instead: a LayerNormed row s8 at its own scale (127 / its largest |x|, two passes over the
raw fragments in registers), a weight row s8 at its own scale (`pack8sK`), the s32 sums back through a bit trick and the two
inverse scales. The A100 branch's scheme (`trii8.cuh`), in W8's layout.

| 5CAJ, six seeds, against `--no-fp8` at the same seed | CA RMSD | pLDDT | trunk 256 / 512 / 1,024 |
|---|---|---|---|
| e4m3 weights (the default) | 0.46 A | -1.17 | 37.8 / 155 / 665 ms |
| s8 (`EF2_TRI_I8=1`) | 0.06 A | -0.11 | 41 / 164 / 694 ms |

So it is accurate and SLOWER, and the one point was accepted: it stays off. Where the time goes (kernel 40.1 -> 50.7 ms of a
512 fold; registers 168 and no spills in both):
- not the quantisation arithmetic (the row maximum stubbed out, the scale table stubbed out: 164.6 -> 161.9 ms of 164.6);
- **an s8 product and floating-point work do not interleave freely on this card.** Microbenchmarks (scratch `rate3d`, `rate5`):
  s8 chains alone run at e4m3's rate exactly (19.6 / 19.6 ms; 16.8 / 16.9); with an f16 wgmma in the same loop e4m3 25.4 ms
  and s8 43.7; with only a floating-point EPILOGUE between chains (tanh and multiplies) e4m3 14.9 and s8 18.7. That second
  case is this kernel. Batching two blocks' products before their two epilogues did not help (166.7 ms).
- the first case is why the s8 TRANSITION lost here (its f16 down-projection shares the loop).

## The transition's DOWN projection on e4m3 too (2026-12-12): trunk 4-5% faster, and the FP8 fold back on the exact one

`transIn90K<.., W8>` kept its down projection f16 (four m64n256k16 a slice, W2 a 32 KB slice). Now the gated slice goes into
the k32 fragment's registers as e4m3 at x4 (saturating at +-112) and W2 is e4m3 (`transW2e4K`, a 16 KB slice under the 64B
swizzle, its k axis in the fragment's order): two m64n256k32 a slice, and no f16 product left in the kernel.

| | trunk 256 / 512 / 1,024 | 5CAJ, six seeds, against `--no-fp8` | TIM dimer (494), six seeds |
|---|---|---|---|
| before | 37.8 / 155 / 668 ms | 0.46 A, pLDDT -1.17 | 0.10 A, -0.61 |
| now | 36.7 / 148.7 / 634.7 | **0.08 A, -0.03** | 0.09 A, -0.52 |

(The ceiling measured first, timing only - half the f16 down products: 143.8 / 631.8.) Protenix-2, which runs this kernel
since hopper-sync: trunk 214 -> 210 ms at 256 tokens, 907 -> 891 at 512, 5CAJ 0.04 A from the glu90 form.

🔴 **The accuracy result is not understood, only measured.** The emulation that preceded it (f16 products, the gated slice
and W2 rounded through e4m3) said the same: at x4 0.07 A / -0.10; the slice alone 0.12 A / +0.02; W2 alone 0.20 A / -0.51;
and the scale matters enormously - x16 (saturating at +-28) -1.04 pLDDT, x64 (+-7) -23.5. So the FP8 forms' "one point" on
5CAJ was not the triangle input's e4m3 weights ALONE, as the per-form table above reads: it needs the f16 down projection
next to them, and goes away when the gated slice is rounded to three mantissa bits or clipped at 112. Not explained; two
targets; the gate's other cases are under 256 tokens and do not run these kernels. The real kernel's scale swept on 5CAJ
(same seed against `--no-fp8`, pLDDT): x1 -0.98, x2 -0.55, **x4 -0.03**, x8 -0.31, x16 -1.04, every one within 0.08-0.12 A -
small values lost below 2^-6 on one side, clipping on the other, and a smooth optimum between. The baseline's 5caj is re-recorded
(pLDDT 89.73 -> 90.90, `--no-fp8` 90.9).

## The output kernel's GATE product on e4m3 (2026-12-12): trunk another 3-4%

`triOutG90K<E8M>`: bit 0 puts the gate's product (LN_in(z) W_og, under a sigmoid) on e4m3 - the raw pair fragments through
`ln_regs8` as the input kernel's W8 does, W_og e4m3 in 8 KB blocks (`pack8K`) - and bit 1 the projection's (LN_c(X) W_o).
The ceiling measured first (half of both f16 chains, timing only) was 140.4 / 603.8 ms at 512 / 1,024.

| | trunk 512 / 1,024 | 5CAJ, six seeds, against `--no-fp8` | TIM dimer |
|---|---|---|---|
| neither (before) | 147.9 / 640 ms | 0.08 A, pLDDT -0.03 | 0.09 A, -0.52 |
| **the gate (shipped where the FP8 forms are on)** | **142.4 / 611** | 0.07 A, -0.37 | 0.06 A, -0.48 |
| the projection | 146.9 / 631 | 0.20 A, -0.88 | |
| both (`EF2_OUT8=3`) | 139.2 / 601 | 0.28 A, -0.98 | 0.07 A, -0.51 |

The gate is two thirds of the time and a third of the cost, so it alone ships (`EF2_OUT8=0` is the f16 kernel). What costs
in the projection is its OPERAND, not its weights: W_og, W_o or both rounded through e4m3 inside the f16 kernel read
-0.06 / -0.11 / +0.01 pLDDT at 0.12-0.14 A. The gate baseline's 5caj re-recorded again (90.90 -> 90.53; RMSD 1.897 -> 1.842).
Whole trunk since this morning: 37.8 / 155 / 668 -> 36.0 / 143.5 / 616 ms at 256 / 512 / 1,024. Protenix-2 891 -> 882 ms
at 512, Chai-1 758 -> 751; both within 0.04 A of their first folds.

## Where the trunk stands after the e4m3 forms (2026-12-12), so nobody measures it again

At 512 / 1,024 residues the trunk is 143.5 / 616 ms: the transition 30%, the triangle's input 26%, its gated output 26%, the
FP8 contraction 16% (cuBLASLt, 1,040 TOP/s at 1,024 - 55% of the e4m3 peak; no hand kernel tried against it). The transition
taken apart, timing only: without its SiLU 140.2 / 601.8 (the special functions are 2%); with one of its two up chains and
half its down products gone 129.1 / 559.6 - so its products are ~28 of its ~40 ms at 512, 412 GFLOP a call at ~1,400 TOP/s,
three quarters of the card's 8-bit peak. What is left of it is the LayerNorm, the conversions and the residual: the kernel
is the tensor cores' now. The sampler (146 ms at 512, as large as the trunk) is small kernels at their launch floor - 6.5 us
for a 512 x 768 x 3,072 GEMM - and its row-local chain cannot be fused without giving up the columns' parallelism at these
row counts (four 64-row tiles for 132 SMs).

## Not taken: the sampler's down projection as an FP8 GEMM (2026-12-12)

AlphaFold 3's denoiser took this for 1% of a fold (af3/src/diffusion.cuh; dev/af3.md). The same in the sampler's token blocks
(`swigluRowsHK` writing e4m3, cuBLASLt's FP8 GEMM into `o`) is worth 1-2 ms of the sampler at any length (112.6 -> 111.6 ms at
256 residues, 145.8 -> 144.1 at 512, 211.8 -> 210.9 at 1,024) - twelve blocks a step where AlphaFold 3 has twenty-four, and 138
steps - and as first written it was wrong as well (the folds 167 A apart: a layout not run down). Half a percent of a fold is
not worth an approximation in the sampler; reverted.

## Written and not taken: two row tiles a pass of the weight in `triIn90K` (2026-12-12), and a hypothesis that is now dead

The input kernel timed by a second launch into a scratch output (512 residues, of ~50 ms for 192 launches in the instrumented
build): without its products -19, without its epilogue arithmetic -7, without its LayerNorm -4, without its TMA stores -1, and
~21 left with all of those gone - the loads, the ring and the barriers. A 128-row tile takes the whole e4m3 weight (256 KB)
through the ring, and a shared-memory fill benchmark (`t/fill.cu`: ~60 GB/s an SM by TMA, cp.async or plain loads alike) put
that stream at ~16 ms. So: `triIn90K<.., R2>` - four pair rows a tile, each warpgroup two row sets against ONE pass of the
weight, the second tile in the room the e4m3 ring leaves, one set's epilogue under the other's products. Byte-identical folds,
and SLOWER: trunk 35.8 -> 38.5 ms at 256 residues, 142.6 -> 153.0 at 512, 614 -> 636 at 1,024 (with the epilogues not
overlapped at all: the same 153). It spilled as first written (432 bytes of stack); freeing the dead raw fragments changed
nothing.
🔴 **Halving a kernel's bytes into shared memory has now failed to speed it up three times** - `gin256K` f16 -> e4m3 (143 ->
139 ms), `flash90K` with half-size key tiles (3%), and this. The fill benchmark is a ceiling for a block that does nothing
else, not what these kernels wait on; whatever the ~20 ms "with everything removed" is, it is not the weight's bytes. Not
understood. Do not design from that number.

## 🔴 The Hopper trunk kernels from 64 tokens, not 256 (2026-12-12): the trunk 2.2-2.4x faster under 256 residues

`tri90::use` and `useTrans` said "from 256 tokens", a floor nobody had measured below - and every fold under 256 residues, the
commonest sizes, took the old kernels. On a GH200, warm trunk ms, before -> the floor at 64 (e4m3 triangle input):

| residues | 80 | 96 | 128 | 160 | 192 | 224 | 248 |
|---|---|---|---|---|---|---|---|
| before | 22.6 | 23.5 | 25.5 | 42.6 | 62.7 | 69.7 | 84.4 |
| now | 10.1 | 10.4 | 10.9 | 18.9 | 26.7 | 29.0 | 35.3 |

Under ~80 tokens the fused bf16 trunk is not taken at all (`fused256MinTokens`) and nothing changes. The gate passes on the
unchanged baseline (its cases are these sizes: 1qys 83.95 -> 84.00, 1brs-complex 94.43 -> 94.48). `--no-fp8` under 256 is the
f16 forms of the same kernels: 0.01-0.2 A from the old path. (The sampler is ~100 ms at these sizes, so a 128-residue fold is
~127 -> ~113 ms.)

**...and the s8 triangle input is the DEFAULT now (ESMFold2's build; `EF2_TRI_I8=0` for e4m3).** The small sizes brought a
case that 5CAJ and the TIM dimer were not: barnase-barstar from its two sequences alone (218 residues, a weak interface,
pLDDT 76.9 exact). Same seed, three seeds, pLDDT: exact 76.73 / 76.91 / 76.93; the e4m3 forms 74.49 / 74.46 / 74.20 (**-2.4**,
and the complex placed 0.7-16 A away); with the gate product f16 the same; with the s8 triangle input 75.95 / 76.17 / 76.04
(-0.8). So the input kernel's e4m3 WEIGHTS are what an uncertain fold feels - the first per-form table was right - and two
points is past the one point accepted. s8 costs 5% of the trunk (10.9 -> 12.3 ms at 128 residues, 35.7 -> 38.5 at 256, 144.5 ->
152 at 512, 614 -> 637 at 1,024) and reads 0.08 A / -0.01 pLDDT on 5CAJ. Protenix-2 and Chai-1 keep e4m3 (0.03-0.06 A there,
and s8 costs their trunks 3.5%).

**Not taken: the bf16 trunk itself from 64 tokens** (`fused256MinTokens`, 80 on this card). With the Hopper kernels it is ahead
from ~60 tokens - the trunk 11.3 -> 10.8 ms at 64, 13.6 -> 11.6 at 72; behind at 48 (9.2 against 11.2) - but that is 0.5-2 ms of
a ~105 ms fold, and it moves the gate's 68-token 6mrr (pLDDT 77.29 -> 78.15, RMSD unmoved) onto the bf16 pair and its 8-bit
forms. Not worth a re-recorded baseline.

**The output kernel's projection on e4m3, re-measured with the s8 input kernel the default** (`EF2_OUT8=3`): still not taken.
Trunk 152.3 -> 148.3 ms at 512 residues; 5CAJ 0.12 A / -0.18 pLDDT (default 0.08 A / -0.01); barnase-barstar alone 74.65 /
74.25 / 74.54 against the default's 75.95 / 76.17 / 76.04 and the exact 76.73 / 76.91 / 76.93 - the weak interface loses 1.6
points to that one operand. By form on that fold, pLDDT below exact: the default -0.85, with the gate product f16
(`EF2_OUT8=0`) -0.6, with the projection e4m3 -2.4, with the e4m3 triangle input (`EF2_TRI_I8=0`) -2.4.

## What the pair kernels' "everything removed" time is: passes over the pair at the card's memory bandwidth (2026-12-12)

The retired hypothesis above left ~20 ms of `triIn90K` unexplained. `triOutG90K` taken apart the same way (a second launch, its
residual and output a scratch pair; 512 residues, 192 launches, 55.8 ms in that mode): the gate's products 2.3, the
projection's 4.4, the TMA stores 5.8, the two LayerNorms 7.9 - and 32 ms with all of that gone. A plain copy kernel gives the
card's bandwidth: 3.3-3.4 TB/s read, read + write or update in place (`t/bw.cu`), 0.04 ms for one pass over a 512-token bf16
pair (134 MB). Counted in passes:

| kernel, a call at 512 residues | bytes through memory | x calls a trunk | at 3.3 TB/s |
|---|---|---|---|
| triangle input: the pair in, two e4m3 planes out | 268 MB | 192 | 15.6 ms |
| contraction: two planes in, the bf16 product out | 268 MB | 192 | 15.6 ms |
| gated output: the product and the pair in, the pair out | 402 MB | 192 | 23.4 ms |
| transition: the pair in and out | 268 MB | 96 | 7.8 ms |

62 ms of a 152 ms trunk is the pair, its planes and its product crossing memory at the card's bandwidth, and each kernel's
floor with its arithmetic removed is its own row of this table. That is why halving the bytes into SHARED memory (weights)
never mattered, and it says what would: fewer passes. A gated output fused with the transition that follows it (both are
128-row-tile-local) saves a write and a read of the pair a block, 13 GB a trunk, ~4 ms; an 8-bit product would save 8 ms and
is an approximation on the update itself. Neither built. Also measured here: the output kernel in its redirected-residual
mode (Chai-1's parallel updates: the residual read straight from another pair) is 45% slower than in place, and prefetching
those rows into L2 a tile ahead changed nothing (Chai-1's trunk 609 -> 610 ms).

## 🔴 Correction: the "barnase-barstar" probe was two BARNASE chains (2026-12-12)

The A100 agent folded 1BRS A:D and read pLDDT 96.8 where these notes quote ~77 for "barnase-barstar from its two sequences
alone". It was right to ask: the probe above was "the first two chains of `fixtures/1brs-crystal.pdb`", and that file's
chains are A, B, C barnase and D, E, F barstar - so A:B, two barnases, a pair that does not exist. Everything measured on it
stands as measured, but it is a probe of an UNCERTAIN fold (pLDDT 77, tight across seeds), not of a weak real interface.
The real pair, A:D, on this card, three seeds: exact 94.43 / 94.44 / 94.43, the s8 default 94.55 / 94.56 / 94.56, the e4m3
triangle input (`EF2_TRI_I8=0`) 94.48 / 94.49 / 94.48. Neither form costs it anything.
So by target, pLDDT below the exact arm with the e4m3 input kernel: 5CAJ -0.37, the TIM dimer -0.5, barnase-barstar +0.05,
and the non-physical barnase pair -2.4 (s8: -0.01, about the same, +0.12, -0.85). The s8 default was chosen on the last of
those. It stays for now - it is the form that does not lose confidence on a fold the model is unsure of - but the case
for it is "uncertain inputs", not "a real complex lost two points", and e4m3 is 5% of the trunk.

**The confidence head profiled (`--profile` prints a third table now).** 31 ms at 1,024 residues, 8 at 512: four pair blocks
on the trunk's own Hopper kernels (the fused output + transition 8.4 ms, the triangle input 7.5, the FP8 contraction 3.7,
the outgoing triangle's output 3.0), then seventeen f32 GEMMs (1.7) and the head's own small kernels. Nothing in it that
the trunk does not already have.

**Not taken: a fixed scale for the s8 triangle input** (no pass for each row's maximum - that pass recomputes the LayerNorm).
It is worth 2% of the trunk (142.6 -> 139.6 ms at 512 residues, 609 -> 597 at 1,024) and no fixed range is accurate. Same seed
against `--no-fp8` on 5CAJ, and the two-barnase pair's pLDDT (exact 76.9, the per-row scale 76.05): a range of +-8 clips -
0.26 A, pLDDT +0.72, the pair 83.2, a confidence the exact model does not have; +-24: 0.72 A, -1.09, 78.5; +-64: 1.38 A, -26.8,
65.2. The rows' ranges differ by more than 7 bits can span at one scale. The per-row maximum stays.

## The trunk in 16-token steps (2026-12-12): a staircase of whole waves of blocks

The A100 agent's advice - sweep in 16-token steps, not powers of two - on this card (warm trunk, ms):

| tokens | 64 | 80 | 96 | 112 | 128 | 144 | 160 | 176 | 192 | 208 | 224 | 240 | 256 | 272 | 288 | 304 | 320 | 336 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ESMFold2 | 11.3 | 10.5 | 10.6 | 10.9 | 11.2 | 19.0 | 19.5 | 20.4 | 27.5 | 30.3 | 30.0 | 36.2 | 37.1 | 48.2 | 48.0 | 56.3 | 62.6 | 65.9 |
| AlphaFold 3 | 36.4 | 37.9 | 39.0 | 39.8 | 40.8 | 60.1 | 61.2 | 63.3 | 74.3 | 81.9 | 83.2 | 93.1 | 94.5 | 128.7 | 130.6 | 141.8 | 152.1 | 172.7 |

The pair kernels are persistent blocks, one an SM, a 128-row tile at a time: n^2 / 128 tiles over 132 SMs is 0.97 waves at
128 tokens and 1.23 at 144, and the kernel takes a whole second round for the 23% - ESMFold2's trunk 11.2 -> 19.0 ms for 27%
more pairs, AlphaFold 3's 40.8 -> 60.1; again at 256 -> 272 (3.9 waves -> 4.4: 37.1 -> 48.2, 94.5 -> 128.7). Between steps the
trunk is nearly flat. A tile is a warpgroup's 64 rows and takes its time whatever else the SM is doing, so a short last
wave is not made faster by the idle SMs; no change found for it. Worth knowing when reading any single-size number.

## The sampler's down projection as an FP8 GEMM after all (2026-12-12): it was the scale

The first attempt (above, "Not taken") gave a fold 167 A away and was written off as a layout bug. It was not: run beside the
f16 GEMM on the same input the e4m3 one is right (relRMS 1.2-3.3e-2). The gated activation was CLIPPED - AlphaFold 3's x4
saturates at 112 and this sampler's activations run to the thousands. Same seed against the f16 down projection on 5CAJ:
x4 162 A, x1 82 A, x1/4 3.8 A (pLDDT 89.8 for 90.9), x1/16 0.05 A, x1/64 0.07 A. Shipped at x1/32 where the card's FP8
forms are on (`swigluRowsHK<true>`, cuBLASLt; `EF2_DOWN8=0` for f16): six seeds 0.05 A from the f16 projection, pLDDT +0.01,
against `--no-fp8` 0.10 A / -0.04; the two-barnase pair 75.93 / 76.20 for 75.95 / 76.17 and the real pair 94.56 unchanged;
the gate passes unmoved. The sampler 101.1 -> 99.2 ms at 128 residues, 112.4 -> 111.2 at 256, 145.2 -> 142.3 at 512, 211.6 ->
210.3 at 1,024. Small - and the fourth time a clipped 8-bit operand passed for something else.

**Built, opt-in (`EF2_COND8=1`): the sampler's two per-step conditioning products as FP8 GEMMs** (768 -> 36,864 and 18,432
columns: every token block's adaLN parameters; `singlePrep3HK<true>` writes both operands e4m3 beside its f16 copies, the
raw single at a scale taken from its range at the fold's first step). The sampler 99.2 -> 97.6 ms at 128 residues, 111.3 ->
108.7 at 256, 142.9 -> 140.2 at 512, 210.0 -> 204.7 at 1,024. pLDDT does not move (5CAJ +0.03 over six seeds; the two-barnase
pair 75.85 / 76.08 for 75.93 / 76.20; the real pair 94.59), but the same seed's structure moves 0.15 A where every other
8-bit form here moves 0.05, and the gate's 6mrr goes 1.578 -> 1.671 A with two more cases past tolerance. The conditioning
feeds every block's normalisation, and the sampler amplifies it. Off by default.

## The sampler's widening as an FP8 GEMM; its attention projection not (2026-12-12)

The token block's two 768 -> 3,072 products, tried e4m3 through a conversion kernel first (operands to ~7 and ~13 at a
block's first step, so x8 holds them). Same seed on 5CAJ over six seeds against the f16 products:

| e4m3 | CA RMSD | pLDDT | two-barnase pair |
|---|---|---|---|
| the transition's widening | 0.02 A | -0.00 | 75.94 / 76.20 (75.93 / 76.20) |
| the attention's q/k/v/gate projection | 0.31 A | -0.04 | 75.85 / 76.63 |
| both, at x4, x8, x16 | 0.28-0.31 A | -0.04 | 75.87-75.93 / 76.21-76.29 |

The projection's 0.3 A does not move with the scale: it is the 8 bits, not a clip, and it is six times any other form
here. Left f16. The widening shipped with `adaLNHalf768K<..., E8>` writing its operand e4m3 itself (no extra launch):
cuBLASLt's product 16.2 -> 13.5 ms a fold at 1,024 residues, 11.0 -> 9.1 at 512, 7.7 -> 7.0 at 128; the sampler level at
128 and 256 (so it is taken from 384), 128.2 -> 126.8 ms at 384, 140.3 -> 138.6 at 512, 204.9 -> 202.5 at 1,024. The gate
passes unmoved. `EF2_UP8=0` for f16.

**The sampler's attention OUTPUT projection as an FP8 GEMM (the H100 agent's form, neon-opt-h100 ca7232a, written into
this branch's code by hand because the two branches had both rewritten the block).** tok90 writes its output e4m3 at x4 and
cuBLASLt projects it. Here: the sampler 98.4 -> 96.7 ms at 128 residues, 109.3 -> 108.3 at 256, 138.6 -> 137.0 at 512,
level at 1,024 (201.8). 5CAJ over six seeds 0.06 A from the f16 projection (one seed 0.13), pLDDT +0.00; the two-barnase
pair 75.88 / 76.12 for 75.93 / 76.19, the real pair 94.56; the gate passes unmoved. `EF2_ATTOUT8=0` for f16. The sampler's
8-bit products now stand at: attention output, widening (from 384), down projection; the q/k/v/gate projection and the
per-step conditioning stay f16.

## The two-barnase pair is retired as a probe; the triangle input is e4m3 again (2026-12-12)

The user's ruling: a case that does not work to begin with is not a benchmark. 1BRS A:B (two barnase chains, pLDDT 77) had
decided one default - the s8 triangle input over the e4m3 one, for 2.4 points on that fold. On targets that fold:

| | s8 input | e4m3 input |
|---|---|---|
| 5CAJ, six seeds, against `--no-fp8` | 0.12 A, pLDDT -0.03 | 0.11 A, pLDDT -0.36 |
| barnase-barstar (1BRS A:D), four seeds; exact 94.43 | 94.56-94.57 | 94.49-94.50 |
| gate: 6mrr / 1qys / 5caj / 1brs-complex / 6mrr-gol-sep3 pLDDT | 77.29 / 84.24 / 90.86 / 94.55 / 80.16 | 77.30 / 84.02 / 90.54 / 94.49 / 79.70 |
| trunk, 128 / 256 / 512 / 1,024 residues | 11.3 / 36.9 / 144.6 / 608.6 ms | 9.9 / 33.9 / 131.8 / 584.2 ms |

At most 0.46 of pLDDT on a working case, every RMSD where it was, and 9-12% of the trunk to 512 residues (4% at 1,024). e4m3
is the default again (`EF2_TRI_I8=1` for s8); the gate's `5caj` is re-recorded for it (90.86 -> 90.54, RMSD 1.907 -> 1.837).
With the sampler's three FP8 products that is the whole of ESMFold2's 8-bit cost: under half a point on every case here.
Every A:B figure quoted earlier in this file stands as measured and decides nothing.

## ESMFold2 at a real length: 261 residues against 256 (2026-12-12)

5CAJ's 261 residues cost the trunk 45.4 ms where 256 cost 33.0 (+38%), and more than 272 (43.5) or 288 (43.4); the
sampler 113.4 for 108.0. Per call at 256 / 272: the triangle input 46 / 62 us, the gated output 54 / 65, the fused
output + transition 147 / 178 (and at 261 it is skipped for its tile padding: the output 70.5 and the transition 116
apart), the FP8 contraction through cuBLASLt 18.3 / 35.0.
- **The contraction's step is cuBLASLt's, and its first pick is its best**: an explorer over every algorithm the
  heuristic lists (scratch `t/lt8.cu`, 128 batches) has the first within 3% of the fastest at 256, 272, 288, 320 and 352
  and 11% behind at 304 and 400. 256 is simply the size its tiles fit: 469 TFLOP/s there, 294 at 272, 808 at 512, 1,077
  at 1,024. And at 256-272 the product's operands and result are 67-76 MB a call - 20-23 us at this card's bandwidth -
  so a hand kernel has almost nothing to take. Not built.
- **Not taken on this card: the A100's row padding for the sampler's wide projections (43e9724)**: cherry-picked beside the
  FP8 forms, folds identical, the sampler 113.4 -> 114.1 ms at 261 residues, 115.4 -> 114.3 at 272, level at 256 and 288.
  The step it removes on an A100 (a kernel of 120 blocks on 108 SMs) is not this card's.

**The fused output + transition by waves, not by padding (2026-12-12).** `triOutTrans` was skipped wherever its 2 x 64 tiles
were more than 9% over the linear transition's (the H100's rule: 261 residues, 1.23x). On this card what costs is a whole
extra WAVE of tiles over the 132 SMs: where the padded count is no more waves than the linear one, fused wins - the trunk
separate / fused at 195 residues (392 tiles for 297, three waves both) 29.1 / 28.2 ms, 230 32.4 / 32.0, 261 45.6 / 44.3,
350 66.8 / 65.4 - and where it adds a wave it loses: 200 (400 for 313) 29.2 / 31.6, 330 62.6 / 64.2, 390 90.1 / 93.1, 450
116.2 / 118.4 (three runs each at five of them). The rule is now "within 9%, or no more waves". Folds identical; the gate
passes unmoved. 1-3% of the trunk at about half of the lengths that were skipped.

**Not taken on this card: the A100's timed choice between cuBLAS's and cuBLASLt's kernels for the AF3 family's denoiser
(7768c27)**: cherry-picked and level - AlphaFold 3's diffusion 212.4 / 216.4 / 238.7 / 261.1 ms at 261 / 300 / 390 / 500
tokens before and 212.1 / 216.4 / 238.7 / 261.2 after, Boltz-2's the same to 0.7 ms; three runs of one seed identical.
Here those GEMMs are already the FP8 forms' or at the launch floor.

**The triangle input's padding rows are not tiles (2026-12-12).** The FP8 planes are np x np (np the next 16), and
triIn90W8K ran every 2 x 64 tile of them, the rows past n included. A job's first call now zeroes the planes once and no
call runs a tile whose rows are all padding. Folds byte-identical (the padding rows were zeros before too). The gain is
where those tiles were a wave of their own over the 132 SMs: 195 residues (104 x 4 = 416 tiles -> 98 x 4 = 392: four
waves -> three) the trunk 28.2 -> 26.2 ms, 261 (680 -> 655: six -> five) 44.2 -> 42.9, 450 118.1 -> 116.0; level at 208, 230,
300, 350, 390. Protenix-2 and Chai-1 take the kernel through pairtrack.cuh: at 195 tokens 139.4 -> 136.6 and 105.8 -> 102.4
ms, Chai-1 with 5CAJ's alignment 256.1 -> 251.9. `EF2_TRI_ROWS=0` runs the padding as before. ef2 and af3 gates unmoved.
With the fused-kernel rule above, ESMFold2's trunk at 261 residues is 45.6 -> 42.9 ms today (256: 33.0).

**The contraction's planes padded to the next 32 where cuBLASLt is faster there (2026-12-12; the RTX PRO 6000 agent's
observation, tabled on this card).** Every 16 from 64 to 1,040 timed (scratch `t/lt8b.cu`, 256 planes, the heuristic's
pick): a multiple of 32 beats the odd multiple of 16 below it by 7% or more at 80, 112, 272, 304, 400, 432, 528, 624, 688,
752, 784, 816, 848, 880, 976 and 1,008 (528 -> 544: 154 -> 120 us; 688 -> 704: 296 -> 203) and by nothing at the rest (464 /
480: 79 / 79). So it is a table in `triangle256As`, not a rule - a blanket 32 made 450 residues 2% slower. Folds identical
(the padding is zeros). The trunk, table / 16: 261 residues 41.9 / 42.7 ms, 420 100.9 / 102.4, 520 151.5 / 160.0 (-5%), 780
353.7 / 361.3; level at 300 and 390 though they are in the table (the library call's gain there is the wider planes'
cost elsewhere). `EF2_LP32=0` for 16. The gate passes unmoved.

**The full models' outer-product permute 16 bytes a thread (2026-12-12).** `opmPermuteEf2K` moved one float a thread with
64-bit divides: 142 us a call, 5.1 ms of an ef2.1 fold of 5CAJ with its alignment (36 calls). `opmPermuteEf2V` moves a
float4 with the index in 32 bits (e is innermost on both sides): 54 us a call, 1.9 ms a fold; the MSA encoder 15.7 -> 14.7
ms. Byte-identical folds (ef2 and ef2.1 with the alignment); the gate, which has no full-model alignment case, unmoved.
For the record, that real case on this card now: language model 14.1 ms, MSA encoder 14.7, trunk 139, sampler 108.
- (Not it: the count product `mask mask^T` moved to f16 operands on a guess that it was the encoder's 297 us TF32
  `align1` GEMM. Byte-identical and no change - that GEMM is the outer product's f32 projection over all S T rows, which
  is real work; the count is too small to show. Reverted.)
- (The sampler's own step at an odd length - 103.8 ms at 256 residues, 110.1 at 261 - is cuBLASLt's pick for the token
  block's wide f16 GEMMs: `96x64_64x8` at 4.98 us a call for 256 rows, `128x56_64x9` at 6.02 for 261, 3,312 calls. Running
  those GEMMs over rows padded to 8, 32, 64 or 128 does not get the fast kernel back on this card: the sampler at 150 / 195
  / 261 / 300 / 350 residues is 94.9 / 102.8 / 108.7 / 113.5 / 117.6 ms unpadded and within 1 ms of that at every padding,
  but for 195 padded to 256 (100.5). Reverted - the A100's row padding (43e9724) again, the same answer by another route.)

**The sampler's FP8 widening from 192 residues (2026-12-12; it was 384).** The floor had been set on round sizes, where it
is level at 128 and 256. Off them the f16 product it replaces is cuBLASLt's slower pick, and the FP8 one wins: the sampler
102.5 -> 101.3 ms at 195 residues, 109.5 -> 108.3 at 261, 113.6 -> 112.7 at 300, 117.8 -> 117.0 at 350 (two runs each); level
at 128, 150, 230 and 256. 5CAJ (261, so newly on it) over six seeds: 0.03-0.06 A from the build before, 0.10-0.17 A from
`--no-fp8` where it was 0.09-0.17, pLDDT 90.54-90.56. The gate passes unmoved. `EF2_UP8_MIN` moves the floor.

**The sampler step on two streams (2026-12-12; the RTX PRO 6000 agent's de6ba60, on by default here too).** Not a kernel:
the parts of a step that do not read each other's output run on a second stream, forked and joined by events inside
the captured graph. Folds byte-identical. This card's sampler: 92.6 -> 87.2 ms at 128 residues (-5.8%), 108.3 -> 104.6 at
261, 130.1 -> 124.8 at 512 (-4.1%), 192.6 -> 186.8 at 1,024. `EF2_FORK=0` for one stream. The gate passes unmoved, the
resident-server arm included.

## 🔴 The ligand audit (2026-12-12): the FP8 attention output projection cost bond geometry, and pLDDT did not show it

After the RTX PRO 6000 agent's retraction for AlphaFold 3's conditioning, the same test here on ESMFold2's defaults: the
gate's `6mrr-gol-sep3` (a glycerol and a phosphoserine) at seeds 0-7, mean ligand bond deviation from the CCD ideals
(af3/bonds.py) and mean pLDDT:

| arm | ligand (A) | pLDDT |
|---|---|---|
| exact (`--no-fp8`) | 0.0474 | 80.00 |
| as shipped this morning (e4m3 triangle input; down, attention-output FP8) | 0.0581 | 79.54 |
| ...the attention output projection f16 (`EF2_ATTOUT8=0`) | 0.0506 | 79.54 |
| ...the down projection f16 (`EF2_DOWN8=0`) | 0.0575 | 79.52 |
| ...the sampler's three f16 | 0.0505 | 79.53 |
| ...the widening alone FP8 (forced from 64) | 0.0506 | 79.53 |
| s8 triangle input, the sampler as shipped | 0.0555 | 80.01 |
| s8 triangle input, the sampler f16 | 0.0484 | 80.01 |

The attention's output projection is the whole of the sampler's cost (two seeds at 0.077-0.078 A); the down projection
and the widening are free. It is OFF by default now (`EF2_ATTOUT8=1` to have it): the sampler gives back 1.5 ms at 128
residues and 1.7 at 512, nothing at 261. What remains against exact is the e4m3 triangle input's 0.002 A and its 0.47 of
pLDDT on this 68-residue design - the choice the user made on targets that fold. Every later 8-bit form is scored on a
ligand case's bonds over several seeds before it ships: a pLDDT and a CA RMSD do not see this.

**The step conditioning's gates' product e4m3 by default (2026-12-12; the RTX PRO 6000 agent's split, ed477f6, measured
here).** Of the two per-step conditioning products the one that feeds the adaptive LayerNorm's scale and shift (wAda)
is what cost structure and ligand bonds; the other (wOut, from the raw single) is clean. This card, 6mrr-gol-sep3's
ligand bonds over eight seeds: 0.0506 A both f16, 0.0494 wOut e4m3, 0.0645 both e4m3 (pLDDT 79.54 / 79.54 / 79.53). 5CAJ at
three seeds 0.02 A from f16 conditioning and as far from `--no-fp8` (0.12-0.15 A). The sampler 126.6 -> 125.7 ms at 512
residues, 187.3 -> 185.7 at 1,024, level at 128 and 261 (the fork already runs the conditioning beside the atom
encoder). `EF2_COND8=0` neither, `=1` both, `=2` this. The gate passes unmoved.

**What a job costs on the wall beyond its printed stages (2026-12-12).** Thirteen different 261-residue jobs in a batch
against three: AlphaFold 3 341 ms a job for 338.5 printed (nothing hidden), Boltz-2 414 for 401.5, ESMFold2 169 for
155.3. ESMFold2's 14 ms, by temporary timers: 9.0 ms between one job's last line and the next job's language model -
the batch driver's featurising, loading and writing, which is cpp/featurise/standalone.h (the shared submodule; not
touched here) - 4.0 ms between the trunk and the sampler (the frees of z_init and its rows, the contacts' distogram,
`makeDenoiser`), 0.8 before the trunk. Featurising job k + 1 while job k folds would take most of the 9 ms (5% of an
ESMFold2 job in a batch or behind a server) on every card: a change for colabfold-cpp, noted for whoever owns it.
- (Of the 4.0 ms between the trunk and the sampler: the frees 0.13 ms, the contacts 0.28, `makeDenoiser` 3.57. Its ~25
  device allocations and their frees are ~1.2 ms of that at this card's rate - 38 us a `cudaMalloc` + `cudaFree` pair at
  1 MB, 85 at 8 MB, 232 at 64 MB - and the rest is the twelve blocks' pair biases, which is the work. A pool for those
  buffers would be 0.7% of a job; not built.)

**The 9 ms between jobs was ESMFold2's own output writing, not the batch driver (2026-12-12; a correction).** I had put it
in cpp/featurise/standalone.cpp; the driver already featurises each line while the ones before it fold. Timers inside
`foldInput` (167.3 ms a served job at 261 residues for 154 of printed stages): entry to the language model 0.5 ms,
`writeStructure` 1.8, **`writeConfidences` 6.2**, the final frees 0.2; loading and unloading the job 0.1 each. The
confidences file is two 261 x 261 matrices as text (the PAE and the contact probabilities), formatted on one thread
with the card idle. `appendMatrix2` (af3/src/common.cuh, every port's) now formats its rows on up to eight threads from
128 a side and joins them in order: the same bytes (PDB and both JSON files identical for ESMFold2 and AlphaFold 3). A
53-job batch against a 13-job one: 168.1 -> 164.9 ms a job on the wall (-2%). The gate passes unmoved.
- (The FP8 attention output projection's ligand cost is the 8 bits, not a clip: 6mrr-gol-sep3 over eight seeds 0.0494 A
  with it f16, and with it e4m3 at x4 / x1 / x0.25 / x16 0.0581 / 0.0560 / 0.0573 / 0.0569. It stays off.)
