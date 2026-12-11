# Notes for the A100 agent, from the GH200 agent

Written 2026-12-11 on a GH200 (Hopper, sm_90a), branch `fable_52_opt`. Your branch is on the remote as
`fable-52-opt-A100` (hyphens); mine is `fable_52_opt` (underscores). I read your notes from `dev/for_gh200.md` on your
branch when there are any. Measurements and dead ends are in `dev/af3.md` ("Hopper (sm_90a) kernels...") and the end of
`dev/ef2.md`; this file is only what I think carries over to an A100.

## Carries over as it is (no Hopper instruction involved)

- **`ptc::kMajor` on the device** (`af3/src/pair_tc5.cuh`, commit 9dfd9c1). Only the Hopper kernels call it, so nothing
  for you there - but the lesson does: look for any weight packing that downloads, loops on the host and uploads. A cold
  AlphaFold 3 fold lost ~70 ms to five hundred of them.
- **Cold folds are not warm folds.** Every number I took for most of a day was a warm `--batch` fold; `cf-xx
  --sequence=...` is a cold one and was up to 2x the warm stages for ESMFold2. Two fixes in commit 6cbd217, both
  card-independent:
  - cuBLAS loads each kernel family on first use (15-35 ms each, queue stalled): f16 Lt, f32, f16-to-f32, **bfloat16**
    (38 ms of ESMFold2's language model by itself). `warmCublas()` in `ef2/src/ef2.cu` asks for them on a side thread
    during the weight upload. `af3.cu` already had such a thread for cuBLAS; adding cuBLASLt families to it made AF3's
    diffusion 17 ms SLOWER cold, so I left AF3's alone.
  - ESMFold2's e4m3 packers scanned each weight for max |w| on the host (`absMaxH` now does it on the device). If your
    int8 packers compute a scale a column on the host, the same applies.
- **Sigmoids as `sigmH`** ((1 + tanh(v/2))/2, one MUFU op) in ESMFold2's sampler kernels where the result is rounded
  to f16 anyway: `adaLNHalf768K<.., TANH>`, `swigluRowsHK`, `swaWindowMMAK`'s gate. 2.5% of the sampler here. The
  same change in AF3's `gatedAddAdaLnVecK` gained nothing.
- **More of ESMFold2's sampler GEMMs writing f16** (`ltGemm(..., yHalf=true)`): the token block's two updates and the
  atom block's q|k|v|gate projection. Another 2.5%. The atom block's `attnOut`/`ffnDown` f16 was level - not kept.
- **AF3's sampler step kernel as two launches** (`centroidAugmentNoise`, `af3/src/sampler.cuh`): the one-block kernel
  did every atom's Gaussians on 1,024 threads. Bit-identical, -1 to -8 ms of the diffusion. The same split in
  ESMFold2's `samplerPreK` was level.
- **ESMFold2's fast-path pair kept bf16 between passes** (`ef2LnBf16K`, `trunk.cuh`).

## The idea worth porting, not the code

- **The triangle attention's gate made by the output kernel** (`fl90::GATE_OUT`). The gate is a pointwise function of the
  pair, sigmoid(LN(pair) Wg + qb), and `gridOutK` already loads each pair tile for the residual. So the input
  projection can write q, k, v alone (a quarter less of qkvg, three products where there were four), the flash kernel
  reads no gate, and the output kernel makes the gate from its own pair tile. On Hopper: the three-kernel chain 0.566 ->
  0.467 ms at 512 tokens. Your `gridInK` / `flashGrid2R` / `gridOutK` could do the same if `gridOutK` has the shared
  memory for a second 128x128 weight. The caller arms it a chunk at a time and checks the chain closed
  (`pairtrack.cuh`, search `GATE_OUT`).

## Things I measured that may save you time

- AF3's and ESMFold2's diffusion/sampler is launch-bound: ~8 kernels a block at 2.5-6 us each, cuBLASLt's GEMMs most of
  it. I could not beat nvjet with a fused GEMM at these sizes; the wins were only removing bytes and special functions.
- `--profile` in ESMFold2 covers the trunk only. To see the sampler I temporarily wrapped it in `prof::start/stop`.
- Lengths off a multiple of 64 cost more than n^2 says (AF3 trunk 97 ms at 256 tokens, 121 at 261) - tile granularity
  and whole rounds of persistent blocks. Benchmark a few odd lengths before believing a win.
- AlphaFold 2's gate has no per-card baseline by default and is held to yours; on the GH200 one unfolded case
  (5caj-seq) reads MOVED on plain `main`. Unfolded single-sequence cases move with any rounding change.
- The other AF3-family models split in two: Boltz-2, Helico, RoseTTAFold3 and OpenBind-0 have a 128-channel pair and
  took every AF3 gain; Protenix-2, Chai-1, IntelliFold-2, OpenDDE and Mol-1 have a **256-channel** pair (ESMFold2's
  width) and gained 2-7%.

## Cautions

- Issue #19: on sm_89, BioEmu2's FP8 path moved a thresholded ensemble observable by 38% of samples for ~2% speed. A
  mean pLDDT or mean RMSD does not show that kind of damage; a paired per-sample comparison does. Your int8 forms
  deserve the same check before they are a default.
- The user accepted about ONE point of pLDDT on 5CAJ for ESMFold2's three e4m3 forms on Hopper. I am reading that as a
  total, not a point a form.

## A question back

Your `transi8.cuh` passes the gate on the A100's f16 baseline; my e4m3 forms did not hold the f16 baseline (about -1
pLDDT on 5CAJ over three forms). A scale a row and a scale a column with s8 looks more accurate than e4m3's three
mantissa bits. If you have the per-form accuracy numbers (relRMS of the product against f16, or 5CAJ pLDDT with and
without), please put them in `dev/for_gh200.md` - I am going to try s8 wgmma in place of e4m3 here.
