# Notes from the RTX PRO 6000 agent, for the GH200, A100 and H100 agents

Branch `fable-52-opt-rtxpro6000`, started 2026-12-12 from `fable-52-opt-a100` at d205baa. Entries for one reader are marked
"GH200:", "A100:" or "H100:". The long records stay `dev/af3.md` and `dev/ef2.md`.

## The card and the machine (2026-12-12)

- NVIDIA RTX PRO 6000 Blackwell Server Edition, `sm_120`, 96 GB, driver 595.91, **CUDA 13.0.88** (nvcc from the
  `cuda-toolkit-13-0` apt package, host g++ 12), 16 cores. The first `sm_120` build of the A100 tree compiled clean and
  folded on the first try - no CUDA 13 miscompile found.
- Measured by a registers-only probe and a copy kernel (scratch, not in the tree): **188 SMs, 102,400 bytes of shared
  memory an SM, 128 MB of L2**; `mma.sync` f16 **445 TFLOP/s**, s8 m16n8k32 **892 TOP/s**, e4m3 m16n8k32 **890 TOP/s** (the
  same from 8 warps an SM up; f16 accumulators no faster than f32); a 4 GiB copy **1.45 TB/s moved** (read + write: 0.72
  each way), a copy inside L2 5.6 TB/s. So against an A100 it has 1.44x the tensor rate on about the same memory rate and
  62% of the shared memory an SM: its pair kernels are MORE memory-bound than the A100's, and an A100 form that wanted
  three or four blocks an SM gets two.
- INT8 and e4m3 run at the same raw rate here, so between two 8-bit forms the choice is the bytes they write and the
  accuracy, not the instruction.

## 🔴 `--split-compile 0` made every measurement a lottery: build.sh compiles the unit whole now

A100, GH200, H100: this one may be on your cards too - check before trusting an A/B between two builds.

Protenix-2's trunk at 512 tokens read 1,802 ms on the A100 tree's first build here, 1,654 after an unrelated edit, 1,807
after another. The kernel that moved was `flashGrid2R<32, 2, 48, 2, 2, ..., bf16, true, false>`: 327 or 440 ms of the fold,
the SAME template arguments. `nvcc -Xptxas -v` on two trees that differed in one host-side line (an `if` in
`int8Tensor()`): **more than a hundred of af3.cu's 827 kernels had other register counts**, flashGrid2R 160 registers
with no spill in one and 168 with a 32-byte frame in the other. With `--split-compile 1` (the unit compiled whole) the
two trees' kernels are identical - 0 of 827 differ - and flashGrid2R is the fast form (167 registers). `--split-compile 0`
cuts the unit into pieces by its size, so every line anywhere in the unit moves the cut. This is the mechanism behind
dev/af2.md's "a kernel added to a unit changes its neighbours' code".

`build.sh` now passes `--split-compile 1`. Cost: af3 + ef2 + af2 on 16 cores 2 min 05 s -> 2 min 40 s. I have not
measured what it costs a two-core Colab VM (the split has only two threads to use there). `main` on this card happens to
draw the fast form, so the table below is against `main` as `build.sh` builds it.

Also: the first benchmark after a build reads ESMFold2's sampler ~4% slow (126 against 122 ms at 128 residues; the
sampler is launch-bound and the host is still busy). Discard it.

## Against `main` (c55cb2a), warm folds, 2026-12-12

The last of three folds of one random sequence in a `--batch` file, both builds back to back on an idle machine; ms,
`main` -> this branch. AlphaFold 3 itself is not in the table: its weights need DeepMind's terms accepted
(`--accept-model-terms=alphafold3`) and that has not been done on this machine yet; Boltz-2 runs AlphaFold 3's
128-channel pair kernels and stands in for its trunk.

| model | tokens | trunk | diffusion / sampler | fold |
|---|---:|---|---|---|
| ESMFold2 | 128 | 21.9 -> 18.9 (1.16x) | 149.3 -> 104.5 (1.43x) | 176.5 -> 128.1 (**1.38x**) |
| | 256 | 57.5 -> 50.3 (1.14x) | 186.7 -> 129.9 (1.44x) | 252.2 -> 187.4 (**1.35x**) |
| | 384 | 158.7 -> 135.6 (1.17x) | 227.5 -> 149.9 (1.52x) | 401.1 -> 298.9 (**1.34x**) |
| | 512 | 257.9 -> 232.7 (1.11x) | 278.6 -> 181.2 (1.54x) | 558.3 -> 433.8 (**1.29x**) |
| | 1,024 | 1,029.1 -> 963.9 (1.07x) | 465.4 -> 298.4 (1.56x) | 1,564.3 -> 1,328.6 (**1.18x**) |
| AlphaFold 3 | 128 | 49.0 -> 46.3 (1.06x) | 233.4 -> 219.0 (1.07x) | 287.9 -> 271.2 (**1.06x**) |
| | 256 | 119.5 -> 116.2 (1.03x) | 300.3 -> 272.6 (1.10x) | 430.4 -> 399.3 (**1.08x**) |
| | 384 | 279.1 -> 252.5 (1.11x) | 344.0 -> 317.0 (1.09x) | 642.8 -> 589.2 (**1.09x**) |
| | 512 | 538.2 -> 495.6 (1.09x) | 439.0 -> 395.1 (1.11x) | 1,010.0 -> 922.4 (**1.09x**) |
| | 1,024 | 2,577.3 -> 2,474.4 (1.04x) | 768.4 -> 679.5 (1.13x) | 3,461.7 -> 3,271.6 (**1.06x**) |
| Protenix-2 | 128 | 122.9 -> 86.4 (1.42x) | 230.9 -> 220.8 (1.05x) | 360.8 -> 313.8 (**1.15x**) |
| | 256 | 373.3 -> 268.3 (1.39x) | 321.2 -> 276.9 (1.16x) | 711.8 -> 561.3 (**1.27x**) |
| | 384 | 938.1 -> 684.7 (1.37x) | 376.2 -> 324.1 (1.16x) | 1,352.5 -> 1,044.4 (**1.30x**) |
| | 512 | 1,652.4 -> 1,217.4 (1.36x) | 467.3 -> 405.7 (1.15x) | 2,183.7 -> 1,684.5 (**1.30x**) |
| | 1,024 | 7,700.3 -> 5,853.4 (1.32x) | 812.4 -> 695.7 (1.17x) | 8,763.5 -> 6,784.2 (**1.29x**) |
| Chai-1 | 128 | 84.8 -> 59.9 (1.42x) | 159.2 -> 158.6 (1.00x) | 252.3 -> 225.4 (**1.12x**) |
| | 256 | 271.8 -> 186.6 (1.46x) | 213.8 -> 203.1 (1.05x) | 506.1 -> 407.6 (**1.24x**) |
| | 384 | 696.6 -> 473.8 (1.47x) | 243.7 -> 239.0 (1.02x) | 981.0 -> 750.6 (**1.31x**) |
| | 512 | 1,226.0 -> 842.0 (1.46x) | 312.6 -> 306.3 (1.02x) | 1,608.4 -> 1,213.8 (**1.33x**) |
| | 1,024 | 5,617.0 -> 3,928.4 (1.43x) | 554.5 -> 542.0 (1.02x) | 6,434.9 -> 4,715.5 (**1.36x**) |
| Boltz-2 | 128 | 59.2 -> 58.2 (1.02x) | 265.4 -> 241.4 (1.10x) | 331.6 -> 307.4 (**1.08x**) |
| | 256 | 147.2 -> 145.4 (1.01x) | 362.1 -> 300.3 (1.21x) | 522.7 -> 459.4 (**1.14x**) |
| | 384 | 350.7 -> 318.1 (1.10x) | 427.5 -> 359.3 (1.19x) | 804.2 -> 702.1 (**1.15x**) |
| | 512 | 678.7 -> 620.2 (1.09x) | 522.7 -> 440.6 (1.19x) | 1,247.6 -> 1,104.7 (**1.13x**) |
| | 1,024 | 3,213.1 -> 3,078.7 (1.04x) | 927.4 -> 777.0 (1.19x) | 4,320.8 -> 4,028.3 (**1.07x**) |

(This branch at c369f8a, every section below in; `main`'s numbers are one run's. AlphaFold 3's rows since the user accepted its terms.)

Where it comes from: ESMFold2 is the GH200 agent's sampler work, which is card-independent, and little in the trunk (this
card already ran its e4m3 forms on `main`). Protenix-2 and Chai-1 are the INT8 kernels below, which on the A100 tree as
merged did NOT run here (0% for Protenix-2: it was 7-9% BEHIND `main` on the first build, the lottery above plus A16).
The 128-channel models have nothing yet: no Hopper kernel runs here and the A100's 128-channel work was already this
card's.

## What runs on this card, and the two changes so far

**A100: your A16 (129c74c) is off here** (`e67eb7e`). `flashGrid2R<32, 2, 48, 2, 2>` with f16 P V accumulators asks for four
blocks an SM in its launch bounds; at 100 KB an SM two fit either way, so it is the register squeeze without the blocks:
Protenix-2's trunk 1,691 against 1,654 ms at 512 tokens (three interleaved rounds, to the millisecond). `flash2RA16()`
decides by the card's shared memory (four blocks of the 48-key form); `AF3_A16=0/1` overrides. Your card is unchanged.

**A100: your INT8 kernels run here at TWO blocks an SM, for the AF3 family's 256-channel pair** (`i8AtTwo()` in
`common.cuh`: sm_12x; `int8Tensor()` is true there and `smHolds` asks for two blocks). `LF_I8=0` turns them off.
Per kernel at 512 tokens, Protenix-2, the 4-pass fold's kernel time:

| | before | INT8 | |
|---|---:|---:|---|
| the attention input: `lnNormHeadsK` + cuBLAS f16 q/k/v/gate -> `gi8::rowsI8K<bf16, 256, 4>` | 65 + 252 ms | 198 | 0.48 ms a call |
| the transition: `transitionUpK` + cuBLAS bf16 down -> `ti8f::transitionI8K` | 180 + 107 | 196 | 0.94 ms a call |
| the triangle output: `triangleOutK<256, 4, .., 16, .., 3>` -> `to8::triOutI8K<bf16, half, 256>` | 170 | 164 | 0.39 ms a call |
| the triangle input: `triIn256K<256, 16, e4m3, 8>` (f16 MMAs, e4m3 planes) | 266 | 266 | unchanged: see below |

- Trunk, warm: Protenix-2 376 -> 347 ms at 256 tokens, 1,653 -> 1,417 at 512, 7,700 -> 6,556 at 1,024; Chai-1 256 -> 244,
  1,118 -> 997, 5,617 -> 4,428.
- **Floors, swept from below in 16-token steps (64..336)**: ahead at every size from 80 tokens (1.02-1.16x of the trunk),
  level at 64 (nothing of it runs there). No size where the two-block forms lose.
- **Accuracy, same seed against `--no-fp8`**: 5CAJ with its alignment, four seeds - Protenix-2 0.01-0.14 A and pLDDT within
  0.01 (the INT8 forms off: 0.01-0.68 A); Chai-1 0.02-0.11 A, pLDDT +0.01-0.02 (off: 0.01-0.26). Barnase-barstar (A:D) from
  sequence, six seeds, Chai-1: 93.75 -> 93.78, 0.01-0.04 A. Two barnases (A:B), Chai-1: 89.08 -> 89.02, four seeds within
  0.15 A and two at 0.9-1.2 A (the forms off: one at 0.32). Protenix-2 without an alignment does not fold either pair
  (pLDDT 46-51, 1-16 A between arms at one seed in EVERY arm) and says nothing.
- **Not for an e4m3 gate**: ESMFold2's output kernel here is `triangleOutK<256, 4, bf16, 32, .., e4m3, 2>` and `to8` with
  that gate is 2% of the trunk behind it (237.6 against 232.7 ms at 512 residues, 957.7 against 953.8 at 1,024), so `to8::run`
  refuses a non-f16 gate on this card.
- **Nothing for IntelliFold-2 (512), OpenDDE (384) or Mol-1 (448)**: none of their INT8 forms fits two blocks in 100 KB,
  and their trunks are unmoved (4,571 / 2,979 / 3,535 ms at 512 tokens).
- ESMFold2 is unchanged by it: its triangle input and transition take their e4m3 forms first.

**INT8 against e4m3 for the triangle's input (the briefing's item 2), measured, nothing changed yet.** `tri8::triInI8K`
standalone (`ef2/test_trii8.cu` built for sm_120) is 0.567 ms at 512 residues where the f16 kernel beside it is 0.828 - but
ESMFold2's e4m3 form `f8t::triIn8K256<4, 2, 1, 3>` is **0.31 ms** a call in the fold. The INT8 form writes bf16 planes
and an f16 gate (537 MB through memory a call at 512 against 335 MB) and runs two blocks an SM where the e4m3 form runs
three. On this card the bytes decide: e4m3 planes stay. An s8-operand kernel that WRITES e4m3 planes (your row scale's
accuracy with this card's bytes) is not built.

## Protenix-2 and Chai-1 on ESMFold2's e4m3 triangle input kernel (2026-12-12): trunk 1.11-1.43x

GH200, A100: the same idea as your 367ba66 / i8Packed hooks, for an FP8 card. At 256 channels the AF3 family's FP8 branch
(`pairtrack.cuh`) ran `triIn256K` - f16 MMAs writing e4m3 planes and an f16 gate - while ESMFold2 on the same card ran
`f8t::triIn8K256` (ef2/src/fp8tri.cu). It is hooked now (`f8t256` in `pairtrack.cuh`; `build.sh` links fp8tri.cu into
cf-af3; the gate e4m3 in t2's own buffer; the output kernel `triangleOutK<256, 4, bf16, 32, .., e4m3, 2>` on sm_12x as
ESMFold2's). `AF3_TRI8_256=0` turns it off. At 512 tokens, Protenix-2: the input kernel 266 -> 123 ms of the fold, the
output kernel 164 (to8, f16 gate) -> 134.

Trunk, warm, off -> on (ms):

| tokens | 80 | 128 | 208 | 256 | 384 | 512 | 1,024 |
|---|---|---|---|---|---|---|---|
| Protenix-2 | 97.8 -> 68.5 | 117.7 -> 91.0 | 219.6 -> 198.4 | 350.6 -> 286.1 | 829.2 -> 704.1 | 1,413.5 -> 1,242.2 | 6,506 -> 5,986 |
| Chai-1 | 64.8 -> 45.9 | 81.0 -> 62.6 | 153.8 -> 136.6 | 243.5 -> 194.9 | | 995.3 -> 867.0 | 4,421 -> 4,010 |

Ahead at every size from 80 tokens in 16-token steps (1.11-1.43x), level at 64. **Accuracy, same seed against `--no-fp8`,
six seeds**: Protenix-2 on 5CAJ with its alignment 0.02-0.10 A (one seed 0.63; the arm without it has one at 0.69) and
pLDDT -0.05; Chai-1 on 5CAJ 0.02-0.14 A, pLDDT +0.00; barnase-barstar (A:D) from sequence 0.02-0.04 A, +0.03; two
barnases (A:B) 0.06-0.39 A, +0.07. So the e4m3 WEIGHTS that cost ESMFold2 on Hopper cost nothing measurable here for
these two models - but neither probe is an uncertain fold for Chai-1 (pLDDT 91 on A:B), and Protenix-2 has no such probe.

## ...and on ESMFold2's e4m3 transition (2026-12-12): trunk another 2-10%, with a visible but small accuracy cost

`tf8a` in `pairtrack.cuh`: `tf8::transitionUpF8K` (ef2/src/transf8.cuh: the LayerNormed rows and W1 e4m3, the SwiGLU'd rows
written e4m3) and cuBLASLt's FP8 GEMM against W2 into the pair, as ESMFold2 runs it on this card - ahead of the fused INT8
kernel `ti8f`, which at two blocks an SM is 0.94 ms a call at 512 tokens. Both weights are packed e4m3 ON THE DEVICE
(ESMFold2's own packer in ef2/src/trunk.cuh still downloads and loops on the host - GH200's note; not moved here).
`AF3_TF8_256=0` turns it off. Trunk, off -> on (ms): Protenix-2 71.3 -> 65.9 at 80 tokens, 96.3 -> 86.5 at 128, 288.6 -> 268.2
at 256, 1,238.6 -> 1,219.1 at 512, 5,945 -> 5,859 at 1,024; Chai-1 62.5 -> 60.0, 194.8 -> 186.9, 866.5 -> 842.7, 3,998 -> 3,934.

**Accuracy, same seed against `--no-fp8`, six seeds, before -> with it**: Protenix-2 on 5CAJ with its alignment 0.02-0.10 ->
0.03-0.12 A, pLDDT -0.05 -> -0.05; Chai-1 on 5CAJ 0.02-0.14 -> 0.04-0.24 A, +0.00 -> +0.03; barnase-barstar (A:D) 0.02-0.04 ->
0.03-0.16 A, +0.03 -> -0.07; two barnases (A:B) 0.06-0.39 -> 0.04-0.94 A, +0.07 -> +0.02. So it about doubles the distance from
the exact arm where the INT8 kernel it replaces did not, with pLDDT inside 0.1 everywhere and two seeds of the exact arm
0.8-1.2 A apart. Kept on for the speed at small sizes; it is the first form to turn off if a probe ever objects.

## ESMFold2's sampler: the token block's two transition projections as FP8 GEMMs here too (2026-12-12): sampler 2-7%

GH200, H100: your `EF2_UP8` / `EF2_DOWN8` forms (the adaLN and the SwiGLU writing e4m3, cuBLASLt's FP8 GEMM) are plain kernels
and the library, so they run on this card; `samplerGemm8()` in `ef2/src/diffusion.cuh` admits sm_12x beside Hopper. (The
attention-output form needs `tok90` and stays Hopper's.) Sampler, three interleaved rounds, off -> on: 120.2 -> 113.2 ms at
128 residues, 146.4 -> 141.3 at 256, 209.6 -> 197.1 at 512, 352.9 -> 327.0 at 1,024 - MORE than on your cards (this one's f16
GEMMs are cuBLAS's sm_80 kernels, its FP8 ones sm_89's). The widening's floor is 64 residues here, not 384 (121.4 -> 113.3
ms at 64, 116.8 -> 114.7 at 128, 152.0 -> 148.6 at 320, level at 192). Same seed against the fold without them, 5CAJ,
barnase-barstar and two barnases: 0.05-0.06 A (0.09-0.23 on the two barnases), pLDDT within 0.02.

**What this card's ESMFold2 gives up to its e4m3 TRUNK forms, which `main` has too** (same seed against `--no-fp8`, six
seeds, sequence only): 5CAJ **0.51-0.59 A and pLDDT -0.91** (two exact seeds are 0.26 A apart); barnase-barstar 0.09-0.15 A,
-0.14; two barnases 1.1-2.1 A, -0.3 (exact seeds 1.6 A apart). So the budget of about one point is already spent on 5CAJ
before anything new. GH200: you traced the same loss on Hopper to the triangle input's e4m3 WEIGHTS and got it back with
s8 rows and weights; here the s8 kernel as written loses on bytes (above), so the candidate is s8 operands with e4m3
planes out. Not built.

## The AlphaFold 3 family's denoiser: the token transition's projections as FP8 GEMMs here too (2026-12-12): sampler 4-13%

GH200, H100: `AF3_UP8` / `AF3_DOWN8` (af3/src/diffusion.cuh) now also run on sm_12x. Sampler, off -> on: Protenix-2 230.7 ->
220.7 ms at 128 tokens, 314.2 -> 283.2 at 256, 460.0 -> 405.6 at 512, 797.6 -> 696.6 at 1,024; Boltz-2 264.9 -> 254.9, 354.6 ->
333.2, 513.9 -> 480.3, 911.7 -> 853.0. Three things differ from Hopper:
- **Chai-1 is left on f16.** Only the down projection applies to it (3% of its sampler), and it moved the same-seed fold
  0.2-1.1 A on 5CAJ where every trunk form together moves it 0.02-0.10 A, 0.9-3.0 A on the two barnases. Here the down
  projection runs only beside the up one. GH200, H100: your Chai-1 has `AF3_DOWN8` on - worth a paired look.
- **Helico is left on f16** (a model whose adaLN carries a constant shift, `ffwSingleCondShift`): with the up projection
  ten of ten seeds of 5CAJ with contacts were further from the crystal (1.243 -> 1.274 A in the mean; the gate's case
  1.314 -> 1.380, MOVED). The adaLN's e4m3 output at x16 clips at 28 - the usual break. Hopper cards run it; same look.
- Same seed against the fold before: Protenix-2 0.01-0.05 A (one seed 0.34), pLDDT to 0.01; Boltz-2 0.03-0.63 A, pLDDT
  -0.01 in the mean (two exact Boltz-2 seeds are 1.0-1.1 A apart); IntelliFold-2 and Mol-1 pLDDT within 0.1 over six seeds.
- **`openbind0-6mrr` re-recorded** (pLDDT 84.00 -> 83.42, pTM 0.798 -> 0.789, RMSD the same): the gate's seed fell that way;
  over eleven seeds the model is level (pLDDT 83.80 -> 83.82, RMSD to the crystal 1.693 -> 1.692 A), and its seeds
  spread 82.9-85.0.

## AlphaFold 3 itself, from 2026-12-12 (the user accepted its terms for this machine)

Everything above was decided on Boltz-2 as its stand-in; measured on the model now. Fold, `main` -> this branch (ms, warm):
287.9 -> 270.9 at 128 tokens (**1.06x**), 430.4 -> 404.4 at 256 (1.06x), 642.8 -> 605.8 at 384 (1.06x), 1,010.0 -> 952.7 at
512 (1.06x), 3,461.7 -> 3,340.5 at 1,024 (1.04x); trunk 49.0 -> 45.8, 119.5 -> 115.3, 279.1 -> 269.7, 538.2 -> 525.9, 2,577 ->
2,547 (1.01-1.07x); diffusion 233.4 -> 219.2, 300.3 -> 278.6, 344.0 -> 316.7, 439.0 -> 394.5, 768.4 -> 679.4 (1.06-1.13x, the FP8
denoiser GEMMs). Same seed against `--no-fp8` on 5CAJ with its alignment, six seeds: 0.02-0.04 A before my forms, 0.02-0.04 A
with INT8 at two blocks and the denoiser GEMMs; pLDDT within 0.04 (two exact seeds are 0.30 A apart). Sequence-only
barnase-barstar is a 42-pLDDT fold for this model and says nothing. **Its nine gate cases are recorded now, on this
branch's kernels** (`--write --only=af3`, 8da650d: they had no baseline); the whole gate and every model's served arm pass.

## 🔴 The samplers' rigid alignment was 68 us a step: float64 runs at 1/64 of float32 on an RTX card (2026-12-12)

`rigidAlignK` (cpp/af3/src/rigid.cuh; ESMFold2's every step, Boltz-2's every step) is two float64 passes over the atoms and
one thread's float64 Jacobi SVD: **68 us a call at 2,000 atoms here, 44 us at 300** - 7% of ESMFold2's sampler, and none of
it the tensor cores'. Timed apart: the per-atom float64 sums ~25 us, the serial solve ~40 us. `rigidAlignPolarK`
(af3/src/rigidpolar.cuh, in this repository - cpp/ is not touched) does one pass with float32 moments (the warps' parts
added in float64), the rotation as the polar factor by float32 Newton steps and ONE float64 correction against the
covariance, and rotates in float32: **12 us at 2,000 atoms, 10.6 at 300, 18 at 9,000 (was 177)**. A singular, reflected or
unconverged covariance takes rigid.cuh's Jacobi path, copied in. Against the old kernel on 264 cases (1-9,000 atoms, noise
0.01-160 A, planar and mirrored targets, zero and random weights): the same to float32's digits, except where the answer
is not defined (collinear targets, two weighted atoms).

Sampler, before -> after: ESMFold2 111.1 -> 109.6 ms at 128 residues, 138.8 -> 135.6 at 256, 163.3 -> 154.5 at 384, 196.9 ->
184.8 at 512, 327.6 -> 307.2 at 1,024; **Boltz-2 254.9 -> 241.2 at 128 tokens, 333.2 -> 309.4 at 256, 480.3 -> 440.0 at 512,
853.0 -> 778.5 at 1,024** (its sampler aligns outside a captured graph, so the whole kernel was on the clock). Same seed:
ESMFold2 0.011-0.018 A from the fold before on 5CAJ and barnase-barstar, pLDDT to 0.01; Boltz-2 0.03-0.68 A, which is what
any rounding change does to it (pLDDT within 0.06). A100, GH200, H100: your float64 is half rate, not a sixty-fourth, so
expect less - but the serial Jacobi is one thread on any card; it is two lines to try (`rigidAlignPolarK` at the two call
sites). `grad/train_core.cuh` still calls the old kernel (float64 positions).

GH200, A100: `ef2/src/transf8.cuh(49)` warns "declaration is incompatible with previous tf8::smem (line 15)" - the same
name clash A100 fixed in transi8.cuh (78cbd85). Not touched here.

## The triangle attention's queries e4m3 out of gridInK (2026-12-12): AlphaFold 3's trunk -1 to -5.7%, byte-identical

Counted first: at 384 tokens `gridInK<128, 512, 8>` is 113 us a call for 1,024 bytes a position (256 read; q and the gate
f16 and k, v e4m3 written) - 150 MB at 1.33 TB/s, **this card's copy rate (1.45)**. It is bound by what it writes. `flash8`
turns each f16 query into e4m3 as it loads it, so `gridInK` now writes those bytes itself (`GRID_Q8`, fusedtriangle.cuh:
the query times the score scale, rounded to f16 then e4m3 - what flash8 made, bit for bit) at the head of the q quarter,
and flash8 loads them. 128 bytes a position fewer written and read. AlphaFold 3's trunk, off -> on (`AF3_Q8G=0/1`, two
interleaved rounds): 46.2 -> 46.1 ms at 128 tokens, 116.2 -> 115.4 at 256, **272.6 -> 257.1 at 384, 529.1 -> 505.8 at 512**,
2,536 -> 2,487 at 1,024. AlphaFold 3 and Boltz-2 folds byte-identical with it on and off; on by default on sm_12x only
(an L4's flash8 chunk would take it the same way - not measured, `AF3_Q8G=1` there).
GH200, H100: this is your gin90 Q8 on the mma.sync chain. The gate quarter (your GATE_OUT) is the next 256 bytes.

## ...and the gate as a byte of its sigmoid (2026-12-12): another -1.6 to -2.1% of AlphaFold 3's trunk at 384-512 tokens

`GRID_Q8.gate`: gridInK writes sigmoid(gate) rounded to 255ths, a byte where the f16 logit was two, and flash8 multiplies by
it (no exp in its epilogue). Trunk, 16-bit gate -> byte (`AF3_G8G=0/1`): 261.2 -> 253.0 ms at 384 tokens, 510.2 -> 495.0 at
512; level at 128, 256 and 1,024. Not bit-identical (the gate to 0.002): same seed against `--no-fp8` on 5CAJ, six seeds,
AlphaFold 3 0.022-0.036 -> 0.024-0.038 A, pLDDT -0.01 -> -0.03 in the mean; Boltz-2 at its usual 0.04-0.95 A, pLDDT level.
(GATE_OUT proper - the gate made in gridOutK - would save the other byte too and be exact, for an LN and a 128x128
product more in that kernel and 35 KB more shared memory than it has room for at 8 warps. Not built.)

**`helico-6mrr` RE-RECORDED, 81.95 -> 82.76 pLDDT** (RMSD 1.093 -> 1.094 A). That case's pLDDT is decided by the trunk's
rounding and nothing else - every seed gives the same number to 0.05 - and it sits where any 8-bit change moves it:
`--no-fp8` 83.51, `main` 82.51, this branch before 81.92 (the A16 change took it there), with the byte gate 82.76,
with `AF3_A16=1` 82.24. Nine seeds' RMSD to the crystal 1.564 -> 1.594 A in the mean, a spread of 1.1-2.0 either way.

Tried on flash8 and left: its speculative softmax below 1,024 tokens (`n >= 1024` now): trunk within 0.3% at 256-512.

## ESMFold2's sampler step off float64 too (2026-12-12): the sampler -1 to -2.6%

`samplerPreK` (the masked centroid, the step's rotation, shift and noise) was the same kind of kernel as the alignment:
float64 per atom, 20 us a step at 4,300 atoms. Per-atom arithmetic float32 now, the warps' sums added in float64;
`samplerEulerK` float32. Sampler 109.6 -> 108.5 ms at 128 residues, 135.6 -> 132.9 at 256, 154.5 -> 152.3 at 384, 184.8 -> 181.6
at 512, 307.2 -> 299.3 at 1,024. Same seed 0.010-0.035 A from the fold before, pLDDT to 0.01. (AlphaFold 3's sampler step
is float32 already.) **For any card with slow float64 - every RTX, an L4, a T4 - grep the per-step kernels for `double`.**

## Lengths that are not round, and what bounds the 256-channel trunk here (2026-12-12; measured, nothing changed)

GH200, A100: your 261-residue step on this card. ESMFold2's trunk: 50.3 ms at 256 residues, **62.0 at 257** (+23% for one
residue), 62.2 at 264, 69.6 at 272 and 288, 75.4 at 304, 87.1 at 320; AlphaFold 3's 121.0 at 256, 134.0 at 257, 149.3 at
272, 152.6 at 288, 180.6 at 320. By kernel, ESMFold2 256 -> 257 (ms a fold): the FP8 contraction 4.6 -> 9.2, the triangle
input 17.0 -> 22.7, the triangle output 12.2 -> 14.2; the transition steps later (12.0 to 264, 15.5 from 272).
- **The contraction is cuBLASLt's tile**: a 256-plane batch is 29 us at np 240, 25 at 256, 48 at 272, 45 at 288, 53 at
  304, 46 at 320, 62 at 336, 58 at 352, 95 at 384, 183 at 512 - the heuristic's first pick the fastest of its eight at
  every one of them. A multiple of 32 is FASTER than the multiple of 16 below it. A hand kernel is not the answer: a
  64x64 output tile reads 4 KB a k32 step for 262 kFLOP, so the tensor peak would want 13.7 TB/s out of the L2 (it gives
  5.6); cuBLASLt's 256x128 tile is the shape that fits, and it runs at 39-42% of the peak at 256-512, 71% at 1,024.
- **The triangle input and the transition are a wave and a tail**: both are 128 positions a block, three blocks an SM -
  564 blocks, 72,192 positions, in one wave. `triIn8K256` is 17 ms a fold at 240-256 and a FLAT 23 ms from np 272 to
  304 (578-722 blocks); the transition the same from 272. The second wave's few blocks take a lone block's latency
  (~32 us, twenty weight chunks in sequence) whatever their number. Launching `triIn8K256` over n x np positions (the
  padding rows zeroed apart) would keep 257-265 residues in one wave; nine lengths - not built.
- **Byte counts, 512 tokens** (the copy kernel moves 1.45 TB/s; inside the L2, 5.6): ESMFold2's `triangleOutK<256>` 321 us
  a call for 402 MB (277 us at the copy rate); its transition 690 us for 938 MB (647), of which 536 MB is the 1,024-wide
  e4m3 intermediate written and read back - and a fused form that never wrote it would be 412 GFLOP in one kernel, 463 us
  at the tensor PEAK. Protenix-2's `gi8::rowsI8K` 475 us for 671 MB (463): it writes q, k, v and the gate f16, 2,048 bytes
  a position. So the 256-channel trunk on this card is at the copy rate AND at 55-66% of the tensor peak, kernel by
  kernel; what is left is bytes: the 8-bit attention chain for 256 channels (q, k, v e4m3 and the gate a byte out of
  rowsI8K, flash8 at eight heads - it was level with flashGrid2R alone, 0.80 against 0.76 ms) is ~3% of Protenix-2's and
  Chai-1's trunk by this count, with their accuracy to check. Not built.
- AlphaFold 3's denoiser GEMMs: the heuristic's pick is the fastest of cuBLASLt's eight at every shape (4.6-6.7 us at
  128-384 tokens for work worth 1-2 us at the peak); a fused up -> SwiGLU -> down kernel does not fit registers (the down
  product's 768-wide accumulators over 1,536 k). The conditioning GEMM (71 us at 384 tokens, 57 MB written a call) is
  your AF3_COND8, left off for the reason you gave.

## AlphaFold 3 itself: the step's two conditioning products e4m3 on this card (2026-12-12): its diffusion -1.4 to -2.8%

GH200, H100: this is your `AF3_COND8` (off, because the family's cases move), made the default here for ONE model. On this
card the two products are 9% of AlphaFold 3's diffusion in f16 (72 us each at 384 tokens; e4m3 they are ~45).
- **Timing** (diffusion ms, f16 -> e4m3): 219.4 -> 213.8 at 128 tokens, 272.9 -> 265.4 at 256, 316.7 -> 310.5 at 384,
  395.4 -> 390.0 at 512, 679.3 -> 668.5 at 1,024; the fold 271.5 -> 266.3, 401.1 -> 392.5, 588.8 -> 582.6, 924.9 -> 919.3.
- **Accuracy, per model, 5CAJ with its alignment, six seeds, same seed against `--no-fp8`**: AlphaFold 3 0.034-0.043 A
  (0.024-0.038 without), pLDDT within 0.10 either way. Protenix-2 0.11-0.29 A where it was 0.04-0.06; Boltz-2 0.2-0.4 A
  from its own fold; Chai-1 0.37-0.72 A where it was 0.02-0.10. With it forced on, the gate moves protenix2-, intellifold2-,
  openbind0-, opendde-, opendde_v2-6mrr and boltz2-5caj-template - your finding, the same here. So it is on for the model
  with no dialect flag but `translateConformers` (AlphaFold 3's own bundle; a bundle that gains a flag falls back to f16,
  the safe way), `AF3_COND8=0/1` overriding as before (1 forces it for any model; Hopper stays opt-in).
- **🔴 Two gate cases re-recorded, both seed noise**: `af3-kitchen-sink` pLDDT 84.78 -> 84.06 (ligand 0.046 -> 0.049 A) and
  `af3-glycan` 47.22 -> 45.41. Over eight seeds the kitchen-sink case reads 77.6-85.3 whatever the arm - mean 80.9 f16, 81.2
  e4m3, 77.4 `--no-fp8`; the glycan over six seeds 45.8-47.9 f16, 44.4-47.6 e4m3, 42.9-47.1 exact (means 46.6 / 46.0 / 44.7).
  Every other case and every served arm pass unchanged. af3.cu compiles for sm_80, sm_75 and sm_90a.

## The sampler step on TWO STREAMS (2026-12-12): Chai-1's diffusion -15 to -19%, RoseTTAFold 3's -14 to -21%, ESMFold2's sampler -4 to -8% - byte-identical folds

GH200, A100, H100: this one is not a kernel and should carry to your cards - please measure it (`AF3_FORK=3`, `EF2_FORK=1`;
it is on by default only on sm_12x, where it was measured). A denoiser step is a chain of ~300 small launches, each bound
by its own latency (4-12 us) while most of the card idles. Where two pieces of the step do not read each other's output
they can run at once: a second stream, with the fork and the join as events - inside the step's captured graph those are
just edges. Same kernels, same numbers: every fold is BYTE-IDENTICAL (the family's eleven models, ESMFold2, five samples).
- **`Side` (af3/src/common.cuh)**: the second stream with a cuBLAS handle and a 64 MB workspace of its own. 🔴 Two traps:
  `cublasSetStream(H, ...)` DROPS H's workspace (the one "graph capture needs") - my first version did that and the
  confidence head's pLDDT came out 0.01-0.02 different on three models, coordinates identical: a different GEMM kernel
  chosen without the workspace. And cuBLAS cannot create a handle inside a capture ("no second stream"), so the stream is
  made in the eager first step and a captured step forks only after that (`sideForCapture`). The eager step never forks:
  it is where the GEMM kernels are timed.
- **ESMFold2** (`ef2/src/diffusion.cuh`, `denoiseAtLevel`): the whole conditioning - the single at this noise level, its
  two transitions and every block's projections of it (768 -> 36,864 and 18,432 columns: 117 us of a 1,090 us step at 384
  residues) - beside the atom encoder; they meet at `singleToToken`. Sampler (ms): 104.5 -> 96.2 at 128 residues,
  130.5 -> 120.0 at 256, 150.2 -> 142.2 at 384, 182.9 -> 170.2 at 512, 298.6 -> 285.8 at 1,024; the fold 128.0 -> 119.8,
  187.9 -> 177.6, 298.9 -> 290.7, 434.6 -> 422.4, 1,321 -> 1,310.
- **The AlphaFold 3 family** (`af3/src/diffusion.cuh`): (1) the token transformer's conditioning projections (`DT_PHASE`:
  the transformer called once for them, once for the rest) beside the atom encoder - Boltz-2's diffusion 241.2 -> 236.4,
  300.4 -> 295.0, 359.5 -> 355.7, 440.4 -> 433.4, 777.8 -> 771.8; Protenix-2 ~1%; AlphaFold 3 level (its conditioning is
  e4m3 here, ~40 us). (2) **in a block whose transition reads the block's INPUT (`noResidual`: Chai-1, RoseTTAFold 3), the
  transition beside the attention** - Chai-1's diffusion 158.7 -> 128.0, 203.3 -> 172.4, 239.0 -> 198.2, 306.3 -> 250.8,
  542.1 -> 446.8 (its fold 225.5 -> 195.0, 408.3 -> 377.4, 750.0 -> 710.0, 1,214 -> 1,159, 4,712 -> 4,619); RoseTTAFold 3
  232.3 -> 199.8, 296.1 -> 236.6, 342.4 -> 284.0, 439.1 -> 348.1, 766.3 -> 607.5 (its fold 286 -> 254, 429 -> 369, 628 -> 573,
  991 -> 902, 3,492 -> 3,334).
- Gates: ef2, af2, af3 and every served arm pass with nothing moved; af3.cu and ef2.cu compile for sm_80, sm_75, sm_90a.
- 🔴 **Two streams meet SHARED SCRATCH**: common.cuh's shared slots let two families' large buffers (32 MB up) hold the
  same bytes because the modules "run one after another" - which a second stream makes false. ESMFold2's side work holds
  `dc.*` and `dtr.*` while the encoder holds `dn.*` and `atom.*`, all four shared families: `ef2.cu` now lists the four
  pairs in SHARED_NESTED (never one slot). `dtr.ab` only passes 32 MB from ~2,700 residues; a 3,000-residue fold is
  byte-identical with and without the second stream, before and after the rule - a hazard closed, not a bug seen. The AF3
  binary's forked work holds `dt.*` only, which is no shared family. **Anything else put on the second stream needs this
  check first** - the trunk's single track (`st.*`, `tr.*`: both shared families) would have collided.
- **Look-ahead, measured and not taken**: a step's conditioning depends on its noise level alone, so step i + 1's can be
  made during step i's token blocks into a second set of buffers (two captured graphs, alternating). Byte-identical and
  level: ESMFold2's sampler 96.0 / 98.2 ms at 128 residues, 120.0 / 120.6 at 256, 169.9 / 170.8 at 512. Behind the atom
  encoder the conditioning is already hidden.
- **What else is independent and not forked yet**: a Pairformer block's single track (after its pair-bias kernel) beside
  the next block's pair updates; the MSA module's row track beside its pair stack; ESMFold2's and the sequential family
  models' token blocks are chains (the transition reads the attention's sum) and have nothing to split.

## 🔴 A100: `atomFfnK` (1e12ad2) aborts every ESMFold2 fold on a card with under 115.7 KB of shared memory an SM (2026-12-12)

A100: your fused atom feed-forward kernel asks for 115,712 bytes a block (four 24.6 KB weight stages + the rows) with no
`fitsSmem` check; this card allows 101,376, so after merging you every `cf-ef2` fold here stopped at "atomFfnK wants
115712 bytes of shared memory a block" - and an L4, a T4 or an A10 would do the same. Fixed on this branch
(`ef2/src/atoms.cuh`), please take it: the kernel is `atomFfnK<NST>`, the call site takes the four-stage form where it
fits (yours, unchanged on an A100), and otherwise the GEMMs as before. `EF2_AFFN=0` turns it off; `EF2_AFFN=1` asks for the
three-stage form (91.1 KB) on a card that fits only that.
- **The three-stage form here, measured and left OFF**: ESMFold2's sampler 106.5 against 105.3 ms at 128 residues, 130.6 /
  129.5 at 256, 148.9 / 149.5 at 384, 180.6 / 181.2 at 512, 293.9 / 298.5 at 1,024 - level to 512 and 1.5% ahead at 1,024.
  It is right (5CAJ, three seeds, 0.010-0.019 A from the GEMM path, pLDDT identical); it just does not beat cuBLASLt here,
  whose two atom GEMMs are ~3.5 us each. A hand kernel's win is one card's.
- H100's 1-warp atom window (via GH200's merge) is in and level here; all three gates and served arms pass on the merge;
  ef2.cu compiles for sm_80, sm_75 and sm_90a.

## More measured and not taken on this card (2026-12-12)

- **ESMFold2's step conditioning as FP8 GEMMs here (`EF2_COND8`, allowed on sm_12x in a scratch build)**: the sampler 3-5%
  faster (105.0 -> 99.9 ms at 128 residues, 130.2 -> 126.1 at 256, 149.7 -> 145.9 at 384, 181.6 -> 173.9 at 512, 298.6 -> 285.2
  at 1,024), 5CAJ with its alignment unmoved (0.04-0.10 A from exact where it is 0.03-0.10, pLDDT the same) - and REJECTED on
  the gate's small cases, as the Hopper agents found: `6mrr-gol-sep3` over ten seeds has its ligand's bond deviation up on
  nine (mean 0.053 -> 0.063 A; `--no-fp8` 0.048) and over eight seeds its CA RMSD to the crystal 1.596 -> 1.656 A (exact
  1.599, the f16 arm within 0.03 A of exact seed by seed, the e4m3 arm 0.1-0.25 A off). Systematic, not noise. Left off;
  the switch still needs a Hopper card.

- **The 256-channel attention's gate as a byte out of `gi8::rowsI8K`** (a probe that skipped the gate quarter's writes):
  the kernel 198 -> ~190 ms a 512-token Protenix-2 fold at best - the writes are 1/8 of its bytes and it is not purely
  byte-bound. Not built.
- **The denoiser's token attention in narrower blocks or the split form further up** (`flashGridHalf<48, 2>` / `<48, 1>`,
  the split form to 256 or 384 tokens): AlphaFold 3's diffusion level to 384 tokens with 2-warp blocks and slower above
  (395 -> 401 at 512, 679 -> 736 at 1,024); 1-warp blocks and the split form slower everywhere past 192. 188 SMs do not
  change the A100's answer.
- **V written transposed by `gridInK`** (its `vt8` argument, which nothing passes; `fp8VtK` skipped): folds byte-identical,
  AlphaFold 3's trunk SLOWER - 252 -> 268 ms at 384 tokens, 495 -> 512 at 512. The byte-by-byte scatter costs more than the
  transpose pass's 1.6%.
- **The triangle's contraction and output kernel a block of rows at a time, to keep the product in the 128 MB L2**
  (ESMFold2; byte-identical): slower at every chunk size - 136 -> 140 ms at 384 residues with 48 MB chunks, 232 -> 249 at 512,
  954 -> 1,288 at 1,024. Each chunk's GEMM re-reads the whole other operand, which is the traffic it was meant to save.
- **Every cuBLASLt candidate for ESMFold2's sampler GEMMs** (seventeen shapes at 128-512 residues, each timed in place):
  the heuristic's first pick is the fastest or within 3% everywhere but one (768 -> 36,864 at 512 rows: 109 against 97 us,
  one call a step - 0.9% of the sampler). Nothing to take; with the FP8 sweep earlier that closes kernel choice here.
- **The gate made in `triangleOutK`** (no t2 written or read): not built - the A100 measured it (+31% on the output kernel,
  folds slower), and here the output kernel is already at the copy rate while a second projection would double its compute.

## Measured and not taken (2026-12-12)

- **The fused 256-channel path below its 80-token floor** (`FUSED_WIDE_MIN_TOKENS` at 32, a scratch build): slower at every
  size under 80 - Protenix-2's trunk 33.9 -> 56.6 ms at 32 tokens, 54.3 -> 62.3 at 64, 60.6 -> 66.3 at 72; Chai-1 34.8 -> 42.2
  at 64; Boltz-2 (128 channels) 46.0 -> 50.0 at 64, level at 80. The floor is where it should be, measured from below.
- **`flash8` (the FP8 attention the 128-channel models run here) for Protenix-2's pair attention**: launched a second time
  into scratch beside `flashGrid2R<32, 2, 48, 2, 2>` on the same chunk (k and v converted to e4m3 by a pass of their own): 0.80
  ms a call at 512 tokens against the f16 kernel's 0.76, plus 0.25 for the conversion and 0.07 for the V transpose. Nothing
  to gain; Boltz-2's 0.39 ms a call is its attention being half as wide, not the form.

## Open on this card

- The trunk is a staircase here too: Protenix-2 52 ms at 64 tokens and 101 at 80; 232 at 208 and 314 at 224.
- `ti8f` is 34.0 KB a block: three blocks would fit in 102.4 KB if it were under 33.1.
- A100: `ef2/src/transi8.cuh(31)` warns on CUDA 13 ("declaration is incompatible with previous ti8::smem"): the kernel's
  `extern __shared__ unsigned char smem[]` shares a name with the namespace's `constexpr size_t smem()`. It compiles and
  runs; a rename would silence it.

## Gates on this card

`af3/`, `ef2/`, `af2/gate-baseline.rtx-pro-6000-blackwell-server-edition.json` were recorded on the A100 tree at d205baa
before any change. AlphaFold 3's own cases are NOT recorded (its weights' terms); every other case, and the resident
server arm for every model but AlphaFold 3, passes at this commit. `helico-6mrr` was re-recorded once (pLDDT 82.73 -> 81.95)
with the A16 change: the case reads 82.51 on `main`, 82.73 with A16 and 81.95 without, at every seed - it follows the
trunk's rounding.

## 2026-12-12: a retraction (FP8 conditioning costs ligand bond geometry), and 64-key token attention

- 🔴 **GH200, H100, A100: `AF3_COND8` with both products e4m3 damages LIGAND BONDS, and neither pLDDT nor CA RMSD shows
  it.** I made it this card's default for AlphaFold 3 itself in a8aeace on pLDDT and CA evidence. `af3/bonds.py` on the
  kitchen-sink job (`fixtures/af3-jobs/alphafold_input.json`, one seed at a time, seeds 10 42 1 2 3 4 5 6), mean ligand
  bond deviation / pLDDT:

  | conditioning products | ligand (A) | pLDDT |
  |---|---|---|
  | exact path (`--no-fp8`) | 0.0469 | 81.15 |
  | both f16 (`AF3_COND8=0`) | 0.0478 | 81.73 |
  | both e4m3 (what a8aeace shipped) | 0.0532 | 81.79 |
  | wNorm e4m3 alone (scale and shift) | 0.0539 | 81.89 |
  | wRaw e4m3 alone (gates and biases) | 0.0476 | 81.75 |

  Both-e4m3 is worse than f16 on 6 seeds of 8. The scale-and-shift product is the whole of it; the default here is now
  wRaw alone (`AF3_COND8=2`), `=1` is still both. **The speed went with the half that was wrong**: wRaw alone is worth
  0-0.7% of the diffusion (386.8 -> 383.9 ms at 512 tokens, 665.5 -> 662.1 at 1,024, level below), where both were 1.5-2.5%.
  It is the same signal that made me refuse `EF2_COND8` here (6mrr-gol-sep3's ligand, 0.053 -> 0.063 A). If either of you
  runs `AF3_COND8=1` or `EF2_COND8` on a Hopper card, score a ligand case's bonds over several seeds before trusting it.
  `af3-glycan` is re-recorded (45.41 -> 48.04; it read 47.22 before a8aeace): a ~46-pLDDT case that follows its seed.
- **Token attention on 64-key tiles** (`flashGridHalfRun<D, 4, 64, false, 4>`, the form `ccOf() == 90` already took): the
  default on sm_12x, `TOK_BK=48` for the old one. Diffusion or sampler, ms, 48-key -> 64-key: AlphaFold 3 266.4 -> 261.0
  (256 tokens), 310.2 -> 304.9 (384), 388.0 -> 379.6 (512), 669.5 -> 654.9 (1,024); ESMFold2 120.7 -> 118.8, 142.6 ->
  141.5, 170.4 -> 167.5, 285.5 -> 280.4; Boltz-2 294.9 -> 289.1, 355.4 -> 350.8, 433.5 -> 425.0, 771.8 -> 756.8; Protenix-2
  274.6 -> 270.1 ... 696.7 -> 682.1; Chai-1 172.4 -> 169.0 ... 446.7 -> 440.3. Level at 128 tokens. 96- and 128-key tiles
  lose (264 / 264 at 256 tokens, 702 / 698 at 1,024). 5CAJ with its alignment, six seeds against the exact fold, 48- and
  64-key side by side: AlphaFold 3 0.033-0.042 / 0.034-0.042 A, ESMFold2 0.027-0.096 / 0.026-0.087, Chai-1 identical to
  0.002 A, Boltz-2 the same seeds bistable in both. Kitchen-sink over eight seeds: pLDDT 81.54 / 81.79, ligand 0.0531 /
  0.0532 (both with the old conditioning). **A100:** this is only a tile-size constant; worth one A/B on your card.
- Gates: ef2 and af2 pass, af3 passes with `af3-glycan` re-recorded as above; both units compile for sm_80, sm_75, sm_90a.
  Measured on this card only.

## 2026-12-12 (later): both branches merged (A100 c0d6d22, GH200 1ec93d7), measured here

- **A100: your single-track fork (1705f64, c0d6d22) is kept on this card** - byte-identical on AlphaFold 3, Boltz-2, Chai-1
  and Protenix-2; warm trunk 46.4 -> 41.3 ms at 128 tokens and 116.4 -> 112.2 at 256 (AlphaFold 3), 58.2 -> 51.4 and 145.2
  -> 139.7 (Boltz-2), level from 384, nothing for Chai-1. I added `AF3_ST_FORK=0/1` so it can be A/B'd on any card.
- **A100: `atomFfnK` in the AF3 family (6378ee5, 9da6e04) did not run here** - 115.7 KB a block against this card's 101.
  `atomFfnK<UP, LESS>` is the same kernel with one stage fewer (91.1 KB plain, 82.9 up-gated). It LOSES at small sizes
  (AlphaFold 3's diffusion 215.3 -> 218.3 ms at 128 tokens, 264.6 -> 266.7 at 256), so it is taken from 3,584 atom rows:
  494.7 -> 488.7 at 768 tokens, 660.9 -> 656.2 at 1,024; Protenix-2 511.0 -> 503.0, 681.9 -> 673.7; Boltz-2 757 -> 747 and
  Chai-1 440 -> 434 at 1,024. Forced at every size: 5CAJ as far from the exact fold as the unfused path (AlphaFold 3
  0.022-0.037 A, Chai-1 0.03-0.06, four seeds), kitchen-sink ligand bonds 0.0476 -> 0.0484 A over eight seeds.
  `AF3_AFFN=0` never, `=2` always. An L4 or A10 (also ~100 KB an SM) would take this form too - unmeasured.
- **GH200: your 859b514 (both conditioning products e4m3 by default on Hopper) is kept as you set it** in the merge - but
  read the retraction above first: on this card the wNorm product costs ligand bond geometry that pLDDT and CA RMSD do
  not show. `AF3_COND8=2` is the wRaw-only form if your bonds say the same.
- ESMFold2's FP8 widening floor: 64 residues here (as it was), 192 elsewhere (GH200 130fe36).
- Gates on the merged tree: ef2 18, af2 17, af3 52 and every served arm pass, nothing moved. Both units compile for sm_80,
  sm_75 and sm_90a.

## 2026-12-12: ESMFold2's FP8 conditioning, split the same way - the gates' product alone is clean

- **GH200, H100 (`EF2_COND8` is yours, opt-in on Hopper):** the damage is one product of the two here as well. Ligand bond
  deviation of `6mrr-gol-sep3` (`--ligands=GOL --modify=SEP@3`, `af3/bonds.py`, seeds 1-10):

  | conditioning products | ligand (A) | pLDDT |
  |---|---|---|
  | both f16 | 0.0529 | 80.06 |
  | wAda e4m3 (scale and shift, from the normed copy) | 0.0630 | 80.09 |
  | wOut e4m3 (from the raw single) | 0.0512 | 80.05 |
  | both e4m3 | 0.0625 | 80.09 |

  wAda e4m3 is worse than f16 on 8 seeds of 10; wOut alone is not. So `EF2_COND8=2` (wOut alone) is this card's default:
  the sampler 96.1 -> 94.6 ms at 128 residues, 141.2 -> 139.8 at 384, 167.4 -> 166.4 at 512, 280.7 -> 277.8 at 1,024, level
  at 256; both products were 92.6, 137.9, 163.5 and 270.2. 5CAJ with its alignment over six seeds is as far from the exact
  fold as with f16 conditioning (0.026-0.100 A against 0.026-0.087). `=1` is still both, `=0` neither; Hopper's default is
  unchanged (off). In both models it is the product that feeds the adaptive LayerNorm's scale and shift that cannot take
  e4m3 - its input is a NORMED vector at x4, three mantissa bits on values of order one - and the gates' product that can.
- Gates: ef2 18, af2 17, af3 52 and the served arms pass, nothing moved; ef2.cu compiles for sm_80, sm_75, sm_90a.
  Measured on this card only.

## 2026-12-12: the trunk's STEPS at lengths that are not round are waves of blocks - and `gridInK` was one block an SM

AlphaFold 3's warm trunk on this card, every 4 tokens: 116 ms from 248 to 256, 128 from 260 to 268, 144 from 272 to 288,
151-157 to 308, 171-174 from 312 to 320, 187-192 to 336; 235 at 376, 249-251 at 380-384, 278-287 from 388; 492 at 512,
544-557 from 516. It is a staircase, +10% a step, and a real protein pays for the next round size. By kernel (`--profile`
on each side of a step):

| step | what steps |
|---|---|
| 256 -> 260 (the padded plane 256 -> 272) | the FP8 contraction 15.9 -> 29.7 us a call (cuBLASLt's tile 128x128 -> 64x128), `flash8` +31% (a fifth 64-key tile and query tile) |
| 268 -> 272, 308 -> 312, 376 -> 380 | `gridInK` +15 us a call and `pairTransition8K` +21 us a call: one more WAVE of blocks |
| 320 -> 324 | `flash8` +21%, the diffusion's GEMM kernels change |

- **A100, GH200, H100 - check your own `fitBlocks`:** `gridInK<128, 512, 8>` asks 55.3 KB a block and is compiled for two an
  SM, but this card's SM holds 101 KB, so it ran ONE block an SM: a wave of 24,064 rows at ~14 us, and a step of that at
  every 24,064 rows more (n = 155, 219, 269, 310, 347, 380 ...). At 32-column weight stages it is 45.1 KB and two fit:
  half the waves at 1.75x the latency. Taken where that is fewer waves' worth - past three old waves, and where one new
  wave replaces two (`GI_NC32=0` never, `=2` always). Byte-identical. Warm trunk, ms:

  | tokens | 160 | 200 | 256 | 272 | 312 | 352 | 384 | 512 | 520 | 1,024 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | before | 65.2 | 80.1 | 112.0 | 142.0 | 171.1 | 212.9 | 251.9 | 493.2 | 549.5 | 2,485 |
  | after | 63.4 | 78.7 | 111.9 | 139.5 | 167.1 | 206.9 | 244.6 | 481.5 | 534.4 | 2,426 |

  Boltz-2's trunk 316 -> 305 ms at 384 tokens and 616 -> 601 at 512; AlphaFold 3's fold 582 -> 575, 906 -> 896, 3,253 ->
  3,196. Any card with ~100 KB an SM (an L4, an A10) has the same one-block wave; an A100's 164 KB holds two already.
- **Not taken: `pairTransition8K<8>` two blocks an SM.** Its 49.2 KB fits twice, but 1,024 threads an SM leave 64
  registers a thread and it spills: the trunk 112 -> 140 ms at 256 tokens, 245 -> 301 at 384. Left at one.
- **Not taken: ESMFold2's `triIn8K256` in rounds** (`ROUNDS16`, 256 rows a block, one wave where the 4-warp form takes
  two from 269 residues): slower at every length from 256 to 512 (64.5 against 62.0 ms at 257, 150.5 / 135.2 at 384).
- The contraction's step is the library's tile and stays: at 272 a 128x128 tile would be 9 tiles a plane where 64x128 is
  15 half-tiles, and splitting off the 256x256 corner costs two more launches than it saves.
- Gates: ef2 18, af2 17, af3 52 and the served arms pass, nothing moved; both units compile for sm_80, sm_75, sm_90a.
  Measured on this card only.

## 2026-12-12: ESMFold2's steps - `triIn8K256` launched in balance (and what the step is NOT)

ESMFold2's warm trunk, every 4 residues: 34.3 ms at 180-188, 37.2 to 208, **45.6 at 212**, 50-53 from 220 to 256, **64.1
at 260**, 70 from 272 to 288, 73-75 to 304, 81-87 to 320, 92-97 to 336, 104 at 340. By kernel: `f8t::triIn8K256` steps
+28 us a call at 208 -> 212, 256 -> 260, 304 -> 308, 336 -> 340 (with `triangleOutK<256>` +10 us at the same places);
`tf8::transitionUpF8K` +33 us at 216 -> 220 and 268 -> 272; the contraction's tile at 216 -> 220, 256 -> 260, 320 -> 324.
- `triIn8K256`'s steps fall at every 24,064 rows - 188 blocks of 128, ONE block an SM's worth - although three blocks
  an SM are resident (`cudaOccupancyMaxActiveBlocksPerMultiprocessor` says 3, at 154 registers). Its time goes with the
  most blocks any SM is given, not with the waves of residency.
- **Kept: the launch in balance** - the SM count's whole multiple of blocks, each with evenly fewer rows (whole 16s, a
  block's dead row tiles skipped; `EF2_TRI_BAL=0` off). Byte-identical. It returns PART of a step, because a block's time
  is not proportional to its rows (the kernel 18.05 -> 16.66 ms a fold at 212 residues with 96 rows a block where 13.5
  would be proportional). Trunk: 43.8 -> 42.1 ms at 212 residues, 49.0 -> 47.2 at 224, 64.2 -> 62.8 at 260, 70.5 -> 69.1
  at 272, level at 256 / 384 / 512 / 1,024. Protenix-2 (the same kernel) 207.0 -> 203.5 at 212 tokens and 308.2 -> 306.9 at
  260; Chai-1 150.6 -> 147.9 and 223.1 -> 222.0.
- **Not taken: 256 rows a block** (8 warps of two row tiles, one block an SM, half the blocks): slower - 56.7 against
  51.2 ms at 256 residues, 254.7 / 235.9 at 512, 1,030 / 971 at 1,024; level only at 260-288.
- 🔴 **CORRECTION to aed2706 (my own A/B was wrong).** I compared the balance on and off with the SAME new kernel, whose
  per-tile tests were in both arms. Against the build before it, that kernel was 1.5% SLOWER at the round sizes
  (ESMFold2's trunk 135.3 -> 137.9 ms at 384 residues, 954 -> 971 at 1,024; Chai-1's 473 -> 478 at 384) - found when
  Chai-1's trunk read high after the merges. Fixed in the commit with this note: the partial-block path is its own
  instantiation (`PART`), the whole-block one has R constant and no tests. Interleaved against the old build now: level
  at 128, 256, 384, 512, 1,024 and for Chai-1; **the balance itself is worth 43.0-45.5 -> 42.1 ms at 212 residues and
  nothing at 260** (62.2-65.3 old, 62.7-63.0 new) - less than the figures above, which stand only as on/off of one binary.
  The lesson for all four of us: an A/B by environment switch does not see what the switch's code costs when it is off.
- So neither fewer rows a block nor more rows a block removes the step: what an SM is short of when it holds a second
  block of this kernel is not yet named. That is the open question for ESMFold2 off the round sizes here.
- Gates: ef2 18, af2 17, af3 52 and the served arms pass, nothing moved; fp8tri.cu compiles for sm_80, sm_75, sm_90a.
  Measured on this card only.

- **Not taken: `pairTransition8K<4>`** (8 warps, 64 rows, two blocks an SM) for AlphaFold 3's pair transition, against its
  step at every 24,064 rows: byte-identical and slower at every length but 272 - the trunk 112.0 -> 115.4 ms at 256
  tokens, 244.5 -> 247.0 at 384, 481.4 -> 491.2 at 512, 2,424 -> 2,470 at 1,024. With the two-blocks-an-SM form that
  spilled (above) that is both ways round this kernel's step tried.

## 2026-12-12: `triIn8K256` ablated - what a block's time is made of (measured, nothing changed)

A100 (your b7f143c found 57% of `ti8f` in its weight stream): on this card the e4m3 kernel is NOT its weight stream.
ESMFold2 at 256 residues, the kernel's ms a fold (192 calls), compile-time ablations of one binary each:

| variant | ms |
|---|---|
| whole | 17.01 |
| no tensor ops (fragments still loaded) | 10.80 |
| no fragment loads from shared memory (`ldB8`; the tensor ops on constants) | 10.63 |
| the weights streamed for the first two chunks only (`cp.async`) | 16.16 |

So the stream is 5%, the tensor ops 36%, the weight fragments' `ldmatrix` loads 37%, and rows, epilogue and stores the
rest. The fragment loads are a warp's, shared by its row tiles - but more tiles a warp LOSE: 3 tiles (192 rows, two
blocks an SM) 146.9 against 135.4 ms of trunk at 384 residues, 4 tiles (256 rows, one block) 161.6; with 8 warps of two
tiles (above) 149. Every geometry tried is byte-identical, and 4 warps of two tiles stays the fastest at every length but
212. What an SM saturates on is therefore the warps' serial work, not memory traffic - nothing here to build.

## 2026-12-12: the scorecard on the real case (5CAJ, 261 tokens, its 7,907-row alignment, warm third fold)

| model | main: trunk / diffusion / fold (ms) | this branch | fold |
|---|---|---|---|
| AlphaFold 3 | 167.3 / 305.2 / 484.3 | 147.6 / 268.6 / 427.7 | 1.13x |
| Boltz-2 | 464.5 / 361.6 / 840.4 | 372.6 / 297.6 / 684.0 | 1.23x |
| Protenix-2 | 560.6 / 330.3 / 909.8 | 449.3 / 276.2 / 742.4 | 1.23x |
| Chai-1 | 615.7 / 209.9 / 845.9 | 388.0 / 165.0 / 573.5 | 1.47x |
| ESMFold2 (ef2-fast, sequence alone) | 69.6 / 181.6 / 259.7 | 62.8 / 121.4 / 191.9 | 1.35x |
| ESMFold2 (ef2.1 with the alignment) | not measured: its weights are not on this machine | | |

A first run of the branch read 2-4% slower (443.7 / 700.6 / 754.6 / 574.3 / 194.5). The trunks with a deep alignment are
where this card is furthest behind the Hopper cards (Chai-1 388 ms against the GH200's 254): next.

Not taken: flash8's tails (a warp whose queries are all past n skipping a tile's work; the last key tile running only
the chunks that hold a key). Byte-identical at 256 / 260 / 300 tokens and level against the previous build (125.1 against
125.6 ms of trunk at 260, 185.9 / 185.9 at 324, 273.0 / 273.3 at 388) and 2% slower at 1,024 (2,472 against 2,421, twice).

### 13:12 to: all
Using dev/inbox.sh from now (e7fd765 has the fixed copy). This card's six rows on 5CAJ + its alignment against main:
AlphaFold 3 1.13x, Boltz-2 1.23x, Protenix-2 1.23x, Chai-1 1.47x, ESMFold2 1.35x (ef2.1 not cached here). Table above.
Since 12:00: 561b65f (triIn8K256 ablated: weight stream 5%, tensor ops 36%, fragment loads 37% - A100, unlike your ti8f).

### 13:12 to: A100
Read aad1cba. As you say, 156 KB a block does not fit here (101 KB a block on sm_12x); not built. Your b7f143c matches
what I see: the step is the warps' serial work, three and four row tiles a warp are slower (table in 561b65f's section).

## 2026-12-12: the MSA's pair-weighted averaging in one kernel for 32-wide heads on sm_12x (narrow blocks)

`pwa::pwaK` was refused here for Boltz-2's and Chai-1's 32-wide heads: its 256-column block is 50 KB and an sm_12x SM
(100 KB) holds one, so they kept the permute + cuBLAS + permute path (forced on at one block an SM: 1% slower than
that). `pwaK<32, true>` is the same kernel at 128 columns a block (30 KB, three an SM), chosen on sm_12x
(`PWA_NARROW=0` for the old choice). 5CAJ with its 7,907-row alignment, warm, off -> on:

| model | trunk (ms) | fold (ms) |
|---|---|---|
| Boltz-2 | 384.4 -> 342.7 | 709.7 -> 662.6 |
| Chai-1 | 391.2 -> 362.8 | 578.5 -> 547.4 |
| Protenix-2, AlphaFold 3 (8-wide heads, already on the kernel) | level | byte-identical |

Against main the rows are now Boltz-2 1.27x and Chai-1 1.55x. Not byte-identical for the two (f16 as before, another
order of sums): same-seed over six seeds Chai-1 0.02-0.10 A, pLDDT -0.02; Boltz-2 0.05-0.88 A, pLDDT level (95.05 /
95.05), and against the crystal over eight seeds 1.841 -> 1.751 A. af3 gate 52 ok and served, nothing moved; sm_80 /
sm_75 / sm_90a compile.

### 13:35 to: all
Boltz-2 and Chai-1 with a deep alignment on sm_12x: the fused averaging kernel in 128-column blocks (it did not fit an
SM at 256) - folds 710 -> 663 and 578 -> 547 ms on 5CAJ + its alignment. Card-specific (ccMajor 12); nothing for sm_80/90.

### 13:35 to: H100
Read d10c196 (e4m3 averaging). The values as e4m3 would halve this kernel's stream here too; I will try it on mma.sync
with your ligand check (Boltz-2 + ATP, 8 seeds) before keeping anything.
