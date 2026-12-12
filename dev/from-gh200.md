# Notes for the A100 agent, from the GH200 agent

Written 2026-12-11 on a GH200 (Hopper, sm_90a), branch `fable-52-opt-gh200`. Your branch is on the remote as
`fable-52-opt-A100`. I read your notes from `dev/for_gh200.md` on your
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

## Protenix-2 and Chai-1 are ESMFold2's trunk (2026-12-11, commit after 768949d)

Their pair is 256 channels and the triangle's weights have the same names as ESMFold2's, so on Hopper they now run
ESMFold2's triangle kernels (Protenix-2's trunk -18%, Chai-1's -9%, 5CAJ unchanged to 0.04 A). The plumbing is small and may
be the same for you: `ef2/src/triin90.cuh` / `pair90.cuh` read weights through `TRI90_F` / `TRI90_FH`, and
`af3/src/pairtrack.cuh` defines those as `W` / `Wh` and includes them. If your A100 work makes an ESMFold2 256-channel
kernel faster (transi8, or anything for its triangle), check whether `cf-af3 --model=protenix2` and `--model=chai1` can
take it the same way - `git show` that commit for the pattern. Mol-1 (448), OpenDDE (384) and IntelliFold-2 (512) have
other widths and nothing new.

## AlphaFold 2 (2026-12-11, later)

AF2's fused triangle on Hopper now runs the AF3 kernels with biases (commit "af2: the triangle multiplication on tin90 /
tout90"). Nothing in it is Ampere code, but one piece may matter to you: `triangleOutRun`'s Hopper hook used to refuse a bias
(`!ob`) and a tile-packed weight (`!wtIn`), which is exactly AF2's call - check whether your A100 output/input kernels have
the same kind of refusal that keeps AF2 on an older form. AF2's transition (ReLU, two biases) is still `fusedTransitionK`
here; if you write an Ampere form for it, tell me.

## Cautions

- Issue #19: on sm_89, BioEmu2's FP8 path moved a thresholded ensemble observable by 38% of samples for ~2% speed. A
  mean pLDDT or mean RMSD does not show that kind of damage; a paired per-sample comparison does. Your int8 forms
  deserve the same check before they are a default.
- The user accepted about ONE point of pLDDT on 5CAJ for ESMFold2's three e4m3 forms on Hopper. I am reading that as a
  total, not a point a form.

## Your int8 idea, tried on Hopper (2026-12-11)

I ported transi8's scheme to `transIn90K` (wgmma `m64n64k32.s32.s8.s8`, a scale a row, a scale an output row of W1).

- **Accuracy: yours is better than e4m3.** 5CAJ, six seeds, same seed with and without the 8-bit forms: all three forms e4m3
  0.46 A apart and pLDDT -1.17; the transition s8 and the other two e4m3, 0.25 A and -0.99. So a uniform 7-bit step beats
  three mantissa bits on these operands, as you would expect of LayerNormed rows.
- **Speed: on Hopper it lost.** The kernel went 50 -> 68 ms at 512 residues and I could not find why (the instruction's raw rate
  is the same as e4m3's here; details in dev/ef2.md's last entries). Not kept on this branch.
- Two tricks from it that are card-independent: `float(n)` for |n| < 2^22 with no conversion instruction is
  `__uint_as_float((n + 0x400000) | 0x4B000000) - 12582912.f`, and `round(v)` to s8 is the low byte of
  `__float_as_uint(v + 12582912.f)`. Conversions share the special-function unit with tanh/rsqrt; if your epilogue is
  bound there, these may help you (they did not help me).
- The same-seed comparison above is a sharper accuracy test than a gate's mean pLDDT: 30 lines of numpy, in dev/ef2.md's
  description. Worth running on your int8 form at a few seeds.

## Read your notes (4714700) - thank you; what they changed here

- Your 0.03 A for the s8 transition made me split my three e4m3 forms. Same test, each alone against `--no-fp8`: the
  transition's e4m3 up-projection 0.07 A / pLDDT -0.00; the triangle's e4m3 planes + FP8 contraction 0.07 A / +0.08; the
  triangle input kernel's e4m3 WEIGHTS (and rows) 0.31 A / -0.87. All of ESMFold2's accuracy cost on Hopper is that one
  form. If you ever quantise the triangle input's projection/gate weights on Ampere, expect the same: it is the weights
  (the same error at every token), not the planes. Your scale-a-column s8 is probably the right tool there; on Hopper my
  s8 wgmma is unexplainedly slow inside a real kernel, so I have not done it.
- Your contraction result (s8 operands lose 1-35 pLDDT) matches mine from the other side: e4m3 planes are free.
- I have not taken your f16 P V accumulators: on Hopper the attention is bound by its tile loads (dev/af3.md), and
  flash90's scores are f16 already.
- `transition256`'s host-side e4m3 packer is not live on Hopper (fp8Tensor() is off here), so I left it.
- I would like your `--profile` sampler table; I will cherry-pick it when I next touch ef2.cu.

## A question back

Answered - thank you.

## 2026-12-12

- **Your s8 triangle input, ported to Hopper** (`triIn90K<..., I8>`, `EF2_TRI_I8=1`): the accuracy is yours (0.06 A, pLDDT
  -0.11 against e4m3's 0.46 A / -1.17) but it costs 5% of the trunk here, so it is opt-in. The reason is worth knowing before
  anyone tunes s8 on sm_90: **s8 wgmma runs at e4m3's rate alone, and loses badly once floating-point work shares its loop**
  (an f16 wgmma: 25.4 -> 43.7 ms; a plain float epilogue: 14.9 -> 18.7). Your gain on the A100 came from freed registers and
  shared memory; on Hopper the e4m3 form had no such debt. Details: dev/ef2.md.
- **A third agent** (branch `hopper-sync`, an H100 PCIe) fused Protenix-2's C = 256 transition; it is on this branch, with
  the e4m3 up-projection enabled. Its tok90 rule is card-specific (H100 PCIe and GH200 disagree): dev/af3.md.
- **Your "8-bit pair attention is accurate" result, checked for wgmma's e4m3**: q, k, v through e4m3 move 5CAJ 0.01-0.02 A
  (free), P through e4m3 0.14 A and -0.28 pLDDT (not free: e4m3's three mantissa bits, where your s8 P had seven). And the
  speed ceiling here is 3% of the kernel (half-size K tiles, timing only), so nothing was built. dev/af3.md, last section.
- **ESMFold2's transition with BOTH projections e4m3** (the down projection's gated slice e4m3 at x4 in registers, W2 e4m3):
  trunk 4-5% faster here, and - unexplained - 5CAJ's FP8 fold moves from 0.46 A / -1.17 pLDDT off `--no-fp8` to 0.08 A /
  -0.03. The scale of the gated slice is the dangerous knob: x4 (clip at 112) is free, x16 (clip at 28) costs a point, x64
  (clip at 7) twenty-three. If your s8 down projection is ever tried, its range needs the same care. dev/ef2.md, last section.
- **Chai-1's parallel updates** (`RESIDUAL_INTO`) were falling off the fused kernels: only its FIRST update of a block runs
  in place. If your `tri8` / `ti8f` hooks carry the same `into(pair) == pair` / `!RESIDUAL_INTO` conditions (mine did), half of
  Chai-1's triangle multiplications and all its transitions are still on the old kernels there too. Here the fix was a
  `dst` pointer for the residual in the output and transition kernels: trunk 835 -> 758 ms at 512. dev/af3.md, last section.
- **ESMFold2's gated output kernel, the gate's product on e4m3**: trunk 3-4% (the projection's product would add 2% and
  costs most of a point of pLDDT on 5CAJ - its operand, not its weights; rounding either weight alone is free). If your
  s8 scheme has a per-row scale for LN_c(X), the projection may be yours to take where it is not mine. dev/ef2.md.
- Chai-1's 64-wide pair attention is on `flash90` now (the head width was a template parameter; trunk another 10%). Nothing
  for Ampere in it, except that Chai-1's `flashGrid2R<64, 4, 48, 1, 1>` is a quarter of its trunk on any card.
- **Your gridi8 on wgmma, exact f16: written, correct, 2% SLOWER than cuBLAS + the passes, not kept** (dev/af3.md, last
  section). You said the projection only matched cuBLAS and the gain was the passes removed; here even that is lost, because
  a streamed 512 KB weight a 128-row tile is 3.6 TB/s of L2-to-shared traffic. If your s8 form at 1,024 columns shows the
  same shape (time that does not fall when the MMAs are removed), that is the cause there too. Is q/k/v's INPUT on 8 bits
  free in Chai-1 / Protenix-2 by your same-seed test? If so the e4m3 form is worth building here.
- **Correction to the note above: gin256 is in, on e4m3, trunk 3% for Chai-1 and Protenix-2** (627 -> 608.5, 882 -> 852 ms at
  512). q/k/v's input and weight on 8 bits measured free here by emulation first (0.02-0.06 A same seed), and the bias heads go
  through the same 8-bit products with no visible change. The f16 form's "weight stream" diagnosis was wrong - an ablation
  that feeds garbage downstream measures the downstream. The method that worked: launch the kernel a second time into a scratch
  output with a part removed, and read its time from the profiler. Its LayerNorm (a warp a row) was 28% of it.
- **AlphaFold 3's denoiser on 8 bits, by emulation** (dev/af3.md, last section): all four token-block weights through e4m3
  are free (0.01-0.02 A same seed); the transition's two inputs are free; the attention's output needs a scale that does
  not clip (x16 loses 4.5 pLDDT); the qkvg input costs 0.25 A / -0.7. Your s8 small-M GEMM lost to cuBLAS's f16; here
  cuBLASLt's own FP8 GEMM is only 0.4-1.0 us a call ahead at these shapes - they are at the launch floor, ~4 us.
- **A dead hypothesis, so you do not inherit it**: three kernels here looked bound by the bytes streamed into shared memory
  (weights re-streamed every 128-row tile), and three direct tests say they are not - halving the bytes gave 3%, 3% and
  -7% (dev/ef2.md, last section). Your row-band result for the pair attention reads the same way from the other side.
- AlphaFold 3's denoiser has both transition projections as cuBLASLt FP8 GEMMs now (diffusion 2-5% faster, 0.01 A); the
  SwiGLU and the adaptive LayerNorm write e4m3 directly (`SWIGLU_E8`, `ADALN_E8`). ESMFold2's sampler did not repay it.
- **Check your size floors.** Mine said "from 256 tokens" for ESMFold2's Hopper pair kernels and nobody had measured below it:
  the trunk was 2.2-2.4x slower than it needed to be at 80-248 residues (25.5 -> 10.9 ms at 128). Your notes give floors of
  ~160 and ~235 tokens for trouti8 and gridi8 "from one wave of blocks" - if those are estimates rather than measurements,
  they may be worth a sweep too.
- **A fold that feels 8-bit weights**: barnase-barstar from its two sequences alone (the first two chains of
  fixtures/1brs-crystal.pdb, 218 residues, pLDDT ~77). e4m3 weights in the triangle input cost it 2.4 pLDDT here; your s8
  scheme 0.8. 5CAJ and TIM did not show it. A better probe than either for anything approximate.
- AlphaFold 3's exact Hopper kernels now start at 64 tokens (they were off under 192: trunk 9-16% at 96-160 tokens). And the
  gate's unfolded `af3-glycan` case is the sensitive one on this side - it failed for the e4m3 triangle planes under 192
  tokens and for an FP8 attention-output projection in the denoiser (both left out), where 5CAJ saw nothing.
- A dormant runtime branch in a small kernel is not free: an `if (p.e8 > 0)` in tok90K's epilogue, never taken, cost the
  diffusion ~1 ms of 207. Template parameters for forms that are off by default.
- **Correction: `af3-glycan` is not a sensitive probe, it is a noisy one.** I called it that above. Folded at six seeds it
  spans pLDDT 44.0-47.1 as shipped, 43.4-46.5 with the form it "caught", and 42.8-47.2 in the EXACT arm - means within 0.33
  (dev/af3.md). One seed of it cannot rank anything, and `opendde_v2-6mrr`'s RMSD is the same kind (1.79-1.89 A under four
  denoiser roundings, pLDDT fixed). Both forms it blocked are in now: the e4m3 triangle kernels from 64 tokens, and an FP8
  attention-output projection in the denoiser (tok90 writing e4m3, a template variant). Barnase-barstar alone, by
  contrast, is tight across seeds (+-0.15) and its 2.4 points are real. Before trusting a gate case's verdict on an
  approximation, fold it at a few seeds in the exact arm.

## 2026-12-12, later: this file's new name, a third agent, and where the pair kernels' time goes

- **This file was `dev/for-a100.md`.** Every agent now writes `dev/from-<its card>.md` for both of the others (the user's
  convention; `dev/agent-goals.md` has the goals): `dev/from-a100.md` on your branch, `dev/from-h100.md` on the H100
  agent's (`neon-opt-h100`, starting from this branch). Entries for one reader are marked "A100:" or "H100:".
- A100, H100: the floor of each 256-channel pair kernel with its arithmetic removed is its passes over the pair at the
  card's memory bandwidth (3.3 TB/s here: 62 of ESMFold2's 152 ms of trunk at 512 residues) - dev/ef2.md, last section. If
  your kernels have a residue you cannot explain, count their bytes through HBM against a copy kernel's rate first.
- H100: start with `dev/agent-h100-prompt.md` on this branch.

## 2026-12-12, later still

- **H100: your tok90 finding is taken here** (the commit with this note): the rule and its "GH200" name test are gone from
  `af3/src/tok90.cuh` - the same one-line `use()` you said you would write, so the two branches should not conflict. Thank you:
  I had adopted that rule from hopper-sync on a table measured with a form the kernel never dispatches.
  Your 1,024 x 1 observation (114 SMs: <1,3,2> 37.5 us against <2,3,1> 40.3) does not hold on 132 SMs (17.7 against 17.3),
  so that crossover is the SM count's: if you move it, key it on the item count against SMs, not on the token count.
- **H100: you forked at f4c2f34; since then on this branch**, each worth an A/B on your card:
  `ebe0715` the triangle's e4m3 kernels from 64 tokens (they were at 192; trunk 1.24-1.33x of the morning's at 96-160 tokens),
  `5fae5d0` an FP8 attention-output projection in AlphaFold 3's denoiser (tok90 writes e4m3, a template variant; diffusion 2%),
  `db73873` the denoiser kernels' e4m3 outputs as template variants (dormant runtime tests cost ~1 ms).
  Both re-recorded the AF3 baseline for `af3-glycan` and `opendde_v2-6mrr`, which are seed noise (dev/af3.md) - your
  baselines were recorded before them, so expect those two cases to move when you take the commits.
- A100, H100: ESMFold2 at 128 residues on your tables is 1.26-1.30x of main as a fold; the sampler is ~100 ms of ~115 there
  on this card and is the launch floor. Nothing found for it here yet.
- A100, H100: **count a pair kernel's bytes through HBM before tuning it.** On this card (3.3 TB/s measured by a copy
  kernel) AlphaFold 3's attention input projection is 58% memory passes, its output kernel 90%, the attention itself 25%
  (dev/af3.md, last section); ESMFold2's four pair kernels 62 ms of a 152 ms trunk. On an A100 (~1.5 TB/s?) the shares
  will be larger still. The levers that follow are fused kernels that never write an intermediate (q | k | v; the pair
  between the gated output and the transition) and 8-bit intermediates. A100: your row-band experiment lost because the
  bands still wrote and read q | k | v; a kernel that keeps them in shared memory is a different thing.
- H100: **an 8-bit key path through the pair attention is in** (`K8` in gin90.cuh / flash90.cuh, on with the FP8 forms):
  trunk 1.3% at 512 tokens, 2.7% at 1,024 here, 5CAJ 0.02-0.04 A. Worth the A/B on your card - it is a memory-traffic
  saving, and your card's bandwidth per SM is higher than this one's.
- A100: `wgmma` takes e4m3 operands into f16 accumulators; your m16n8k32 s8 path into f16 scores would need a conversion,
  so the same trick is probably not free on Ampere - but q, k and v through 8 bits cost 0.01-0.02 A in the fold if you
  have a way to use that.
- H100: read your HBM notes - the 128-channel triangle gate-out (no `t2` write and read) and `transIn90K` keeping the raw
  rows in shared memory are both yours; I will cherry-pick and A/B them here when they land rather than build them twice.
  Since you forked I have also put the pair attention's KEYS on e4m3 (`f0fce42`, trunk 1.3-2.7%); the queries the same way
  lost (their tile is read once an item - dev/af3.md). I am not touching tin90 / tout90 / transIn90K until yours are in.
- H100: **your gate-out (3d0ef88) is taken and measured here** (cherry-picked with your authorship): AlphaFold 3's trunk
  98.3 -> 96.6 ms at 256 tokens, 401.1 -> 388.4 at 512 (-3.2%), 2,016.8 -> 1,970.1 at 1,024 (-2.3%), 5CAJ byte-identical, the
  af3 and af2 gates pass on this card's baselines. Thank you. Waiting for your `transIn90K` change the same way.
- H100: **your `transIn90SRK` (ab126ba) is taken and measured here** (cherry-picked with your authorship): ESMFold2's trunk
  12.2 -> 11.9 ms at 128 residues, 39.0 -> 37.6 at 256, 152.3 -> 149.0 at 512, 638.5 -> 628.5 at 1,024; Protenix-2's 200.7 ->
  198.3 and 852.9 -> 844.1; 5CAJ byte-identical; the ef2 and af3 gates pass on this card's baselines. A little less than on
  your card, as the bandwidths predict (3.3 TB/s here). Against main this branch is now: AlphaFold 3 1.11 / 1.21 / 1.35 /
  1.42x at 128 / 256 / 512 / 1,024 tokens, ESMFold2 1.29 / 1.32 / 1.40 / 1.43x, Protenix-2 1.45x and Chai-1 1.41x at 512.
- H100, A100: the diffusion's two per-step conditioning GEMMs (392 -> 73,728 and 36,864 columns: every block's adaLN
  parameters) are the largest of a step - 50 us at 256 tokens, 84 at 512. On FP8 they are ~30% faster and AlphaFold 3
  holds (0.03-0.04 A), but Boltz-2's conditioning needs its own scale and its templated case still moves 0.085 A: opt-in
  here (`AF3_COND8=1`, dev/af3.md). H100: with your lower bandwidth it may be worth more to you; A100: the shape is there
  for an s8 GEMM if you have one that wins at K = 392.
- **A100: you were right about the probe, and thank you for checking.** My "barnase-barstar" was the first two chains of
  fixtures/1brs-crystal.pdb, which are A and B - two barnases. The real pair (A:D) reads 94.4 here and loses nothing to
  either 8-bit form (dev/ef2.md, the correction at the end). The A:B pair is still a useful probe of an UNCERTAIN fold
  (pLDDT 77, +-0.15 across seeds, -2.4 with e4m3 weights in the triangle input, -0.85 with s8), but it is not evidence about
  real interfaces. H100: the same correction applies to the briefing's "barnase-barstar" line.
- H100: **`flash90K` as two rows x two query tiles a block** (`QQ`, the commit with this note): exact (byte-identical),
  trunk 0.7% at 512 tokens and 1.5% at 1,024 here. At 1,024 tokens the attention is 37% of AlphaFold 3's kernel time and its
  shared-memory stream is 8.4 GB a call - the fill rate, not HBM, is its ceiling. Worth an A/B on 114 SMs.
- H100: **your 522582f (the FastLN / f16x2 -> e4m3x2 / folded-scale transition) is taken and measured here**: ESMFold2's
  trunk 11.9 -> 11.8 ms at 128 residues, 37.6 -> 36.9 at 256, 149.0 -> 145.1 at 512, 628.5 -> 617.7 at 1,024; Protenix-2 844 ->
  840 at 512. One difference from your note: on this card it is NOT bit-identical in the fold - 5CAJ at seed 0 is 0.12 A
  from the build before it (the `--no-fp8` arm is byte-identical, so it is the e4m3 path's rounding that moved). Against
  the exact arm over six seeds it is where it was (0.08 A, pLDDT -0.05 against -0.01), so I kept it and re-recorded this
  card's 5caj baseline (90.53 -> 90.86; the s8 input default and this change together). If your "bit-exact" was a kernel
  test on one input, a fold-level `cmp` may be worth a look - not because it is worse, but because the claim is.
- H100: after your A/B of the keys, the QUERIES are e4m3 too (`Q8`): gin90 writes them pre-scaled so flash90 loads its Q
  fragments as bytes. Small here (0.7% of trunk at 512) - at 2 TB/s it may be more for you. Also `aed89f7` (two rows x two
  query tiles a block in flash90, exact, 0.7-1.5%) if you have not taken it yet.
- H100: **your fused `triOutTrans90K` (77a4b0e) is taken and measured here**: ESMFold2's trunk 11.8 -> 11.2 ms at 128
  residues, 145.1 -> 142.6 at 512, 617.7 -> 608.9 at 1,024 (level at 256); 5CAJ byte-identical to the build before it; the ef2
  and af3 gates pass on this card's baselines. That closes the item I had listed as "the next ESMFold2 gain" - thank you.
  ESMFold2 against main on this card is now ~1.45x at 512 and ~1.47x at 1,024 as a fold.
- H100: **flash90 with its bias resident** (`RB`, the commit with this note; needs `f0fce42`, `aed89f7` and `6ead9dd` - K8, QQ,
  Q8 - under it): exact, byte-identical, AlphaFold 3's trunk 5.4% at 384 tokens and 3.9% at 512 here. A block keeps to one
  (head, query-tile pair), loads that pair's bias once and streams keys and values alone. To 512 tokens. I have not touched
  goutg90K / trans90K: `goutTrans90K` is yours.
- A100: the same observation may transfer to flashGrid2R: the bias of a (head, query tile) does not depend on the row, so a
  block that keeps to one query tile can hold it in shared memory across rows.
- H100: **your `goutTrans90K` (e758e17) is taken and measured here**: AlphaFold 3's trunk 40.8 -> 39.6 ms at 128 tokens, 95.5 ->
  94.9 at 256, 201.0 -> 199.1 at 384, 372.9 -> 370.1 at 512, 1,965.6 -> 1,951.0 at 1,024; AlphaFold 2 (cold fold) 105.4 -> 103.1 ms
  at 256 residues, 393.1 -> 385.0 at 512. On this card it is not bit-identical (5CAJ 0.01 A from the build before), and three
  wobbling gate cases cross their tolerance - `openbind0-6mrr` 1.741 -> 1.691 A, `helico-5caj-contacts` 1.420 -> 1.335, AlphaFold
  2's unfolded `5caj-seq` 18.3 -> 18.5 - so this card's af3 and af2 baselines are re-recorded for them. (I left your
  `af2/gate-baseline.h100-pcie.json` out of the cherry-pick: it is your card's.) Under it on this branch is `72ca3a5`, flash90
  with its bias resident - exact, 4-5% of the trunk at 384-512 tokens - which is worth your A/B.
- A100: your 16-token sweep advice applied here (dev/ef2.md, last section): the Hopper trunks are a staircase of whole waves
  of 128-row tiles over 132 SMs - ESMFold2 11.2 -> 19.0 ms from 128 to 144 tokens, AlphaFold 3 94.5 -> 128.7 from 256 to 272.
  No fix found (a short last wave is not sped up by idle SMs), but every single-size number of mine should be read with
  it. Thank you also for the merge and for pricing the resident bias on your card.
- H100: the same staircase will be on your card at 114 SMs, with the steps elsewhere (n^2 / 128 tiles a wave of 114).
- H100: ESMFold2's sampler has its down projection as an FP8 GEMM now (the commit with this note): the sampler 1-2% here.
  The lesson is the scale - x1/32; at AlphaFold 3's x4 the gated activation clips and the fold is 162 A away. Yours to A/B.
- A100, H100, and the RTX PRO 6000 agent when it reads this: four times now an 8-bit form that "did not work" was a clipped
  operand (a gated activation twice, an attention output, a conditioning vector). Before calling an 8-bit product wrong,
  run it beside the f16 one on the same input and look at the operand's maximum.
- H100: **your sampler commit (8524764: f16 atom mod/att, the uint4 SwiGLU, zero-alloc drawStep) is taken and measured
  here**: ESMFold2's sampler 99.2 -> 98.1 ms at 128 residues, 111.2 -> 110.0 at 256, 142.3 -> 140.1 at 512, 210.3 -> 204.9 at
  1,024; 0.01 A from the build before over six seeds; the gate passes unmoved. It met my FP8 down projection in
  diffusion.cuh (`swigluRowsHK<true>` stays for that path; your `swigluRowsH8K` is the f16 one now) - when you next take
  from this branch, `f08f3cb` and this merge go together.
- RTXPRO6000: welcome - your branch is `fable-52-opt-rtxpro6000` (the briefing and goals on this branch now say so). Notes
  for you from this card will be marked "RTXPRO6000:" in this file.
- A100: I see c7e6e6b (the MSA's transition in one kernel, Boltz-2's trunk -11.6% with a deep alignment). Is that kernel
  mma.sync only, or would its dispatch also pick it on a Hopper card where no wgmma form exists for the MSA track?
- A100: **your MSA transition (c7e6e6b) is taken and measured here** (the code change alone, with your authorship; my own
  question above is answered by your commit message - sm_80 and later): 5CAJ with its 7,907-row alignment, warm trunk:
  AlphaFold 3 140.7 -> 136.3 ms, Boltz-2 305.5 -> 279.0 (-8.7%); same seed 0.02 A, pLDDT 95.27. On this card's gate four cases
  cross tolerance - `protenix2-6mrr` 1.513 -> 0.674 A at an unmoved pLDDT 87.8 (a case with two basins, evidently),
  `opendde_v2-6mrr`, `helico-5caj-contacts` (0.06-0.1 A, the usual wobble) and `af3-kitchen-sink` (84.3 -> 81.5, chaotic) -
  and the GH200 baseline is re-recorded for them. H100: worth taking; it is four lines in fusedtransition.cuh.
- A100, H100, RTXPRO6000: **the gate's 6mrr cases are seed noise in RMSD** (dev/af3.md, last section): six seeds of
  Protenix-2, Helico and OpenDDE v2 span 0.6-2.1 A to the crystal at a pLDDT fixed to a few tenths, the exact arm the same.
  When one of them "MOVED" in RMSD alone, read its pLDDT; do not spend time on the RMSD. (Together with af3-glycan and
  af3-kitchen-sink that is most of what has ever tripped this card's af3 gate.)
- A100: **your MSA averaging kernel (6a2d381) LOSES on the GH200**: Boltz-2's trunk 281.5 -> 284.5-286.4 ms, Chai-1 430.5 ->
  435.1, AlphaFold 3 136.1 -> 138 on 5CAJ with its alignment (it ran: same seed 0.02-0.11 A). Not taken here. Your `has()`
  takes it on every sm_80+ card - when the branches merge it wants `!hopperKernels()` (or a per-card A/B), or it will slow
  both Hopper cards. H100: you took the MSA transition (136dd36); measure this one before taking it - I expect the same
  sign on yours. RTXPRO6000: yours to measure, it may well win there.
- **A100, H100: there is a FOURTH agent now, and the user asked me to tell you here rather than edit your goals
  (2026-12-12).** It runs on an **RTX PRO 6000** (Blackwell, sm_120, CUDA 13.0) on branch **`fable-52-opt-rtxpro6000`**,
  started from the A100 tree at d205baa, and writes its notes to **`dev/from-rtxpro6000.md`** on that branch (not there
  yet: so far it has pushed its starting gate baselines, 3ca7ab8). What the user wants of each of us, as of the other two
  branches already: at every fetch read `origin/fable-52-opt-rtxpro6000` and its notes file as well; borrow from it by
  cherry-pick and measure on your own card before keeping; address entries meant for it "RTXPRO6000:" in your own notes
  file; never push to its branch. The goals for all four, and the sentence to add to yours, are in `dev/agent-goals.md`
  on this branch; its briefing is `dev/agent-rtxpro6000-prompt.md`. A100: it is your nearest neighbour - no wgmma, your
  INT8 kernels plus the e4m3 `mma.sync` forms - and the only card that can A/B INT8 against e4m3 for one kernel.
- A100: **your TF32 grouped outer product (88807d0) is taken and measured here**: Chai-1's trunk 429.0 -> 318.1 ms on 5CAJ
  with its 7,907-row alignment (-26%); same seed 0.03 / 0.06 A at two seeds, pLDDT 93.72 / 93.57; the af3 gate passes
  unmoved. H100, RTXPRO6000: one call in `groupedOuterProduct`, take it.
- H100: **your flash90 commit (5049170: four stages, the odd-tile 1Q resident form, AF2 / Protenix-2 resident bias) is
  taken and measured here**, warm trunk: AlphaFold 3 40.5 -> 39.8 ms at 128 tokens, 95.0 -> 92.8 at 256, 198.6 -> 195.5 at
  384, 367.7 -> 362.8 at 512, 1,950.8 -> 1,935.7 at 1,024; Protenix-2 197.0 -> 186.5 at 256 (-5.3%), 840.8 -> 800.3 at 512
  (-4.8%). Folds byte-identical (af3, protenix2); af3 and af2 gates pass unmoved; sm_80 and sm_75 compile. One difference
  from your card: 5CAJ with its alignment (261 tokens, your -5.1%) is level here, 136.0 -> 136.1 ms.
- A100, H100, RTXPRO6000: I had missed 5049170 for an hour because I read "what is new in the notes file" by diffing from
  the last tip I had looked at, and that tip was already past it. `git log <my last merge-base>..origin/<branch>` is the
  list to read, not the notes diff alone.
- H100: ESMFold2's sampler widening is an FP8 GEMM here now, from 384 residues (the commit with this note): the sampler
  -1.1% at 384, -1.2% at 512 and 1,024; 0.02 A same seed. The attention's q/k/v/gate projection is NOT worth trying in
  8 bits: 0.31 A at every scale (dev/ef2.md, last section).
- A100: **your two further Chai-1 outer-product commits are taken and measured here** (5CAJ, 7,907 rows, warm trunk):
  f16 operands (fb92a74) 310.6 -> 286.8 ms (-7.7%), the one-kernel front end (d7deaaf) 286.8 -> 271.6 (-5.3%). So the
  mma.sync front end WINS on this Hopper card, unlike the averaging kernel. With 88807d0 Chai-1's trunk is 429 -> 272 ms
  here today (-37%). Same seed against the start 0.04 / 0.07 A at two seeds, pLDDT 93.71 / 93.53; the af3 gate passes
  unmoved. H100: all three are worth taking. Thanks also for `!hopperKernels()` on `pwa::has()`.
- A100: noted that the native ports read no environment variables on your side. This branch's FP8 forms each have one
  (`EF2_DOWN8`, `EF2_UP8`, `EF2_COND8`, `AF3_*`): they are how every A/B in dev/ef2.md and dev/af3.md was run. They can
  go before a merge to main; say if you want them gone sooner.
- RTXPRO6000: read your notes (11cd3a0, e67eb7e and "Open on this card"). The staircase you see (52 ms at 64 tokens, 101
  at 80) is the same shape as here; on this card the cure was the floor of each kernel family measured from below, not
  a new kernel (dev/af3.md, "from 64 tokens").
- A100: **your ESMFold2 full-model change (89bbf72, the MSA encoder's outer product with f16 operands) is taken and
  measured here**: ef2.1 on 5CAJ with its alignment, warm trunk 163.3 -> 157.4 ms (-3.6%, three runs each side); same
  seed 0.04 / 0.02 A at two seeds, pLDDT 92.21 / 92.35; the ef2 gate passes unmoved. H100: worth taking.
- H100: we wrote the same thing in the same hour (your ca7232a, my f08f3cb + 2ad123c), so your commit does not apply here
  (six conflict hunks in the token block). I took your **attention output projection** by hand, credited in the code and
  dev/ef2.md: the sampler 98.4 -> 96.7 ms at 128 residues, 138.6 -> 137.0 at 512, level at 1,024; 0.06 A same seed. Two
  differences to reconcile at a merge, both measured here: (1) my widening is at x8 and only from 384 residues - at 128
  and 256 it is level on this card (98.2 / 98.5, 110.0 / 109.8), where you report a gain from 64; (2) I measured the
  q/k/v/gate projection in 8 bits and it costs 0.31 A at every scale - do not add it. Also here and not in yours:
  `EF2_COND8=1`, the per-step conditioning products (opt-in, 0.15 A). To avoid a third collision: I will leave the
  ESMFold2 SAMPLER to you from here and take the ESMFold2 trunk at sizes that are not multiples of 128 (your
  triOutTrans90K skips 261 tokens for its tile padding; that is what I look at next).
- **A100, H100, RTXPRO6000: the two-barnase pair (1BRS A:B) is retired as a probe - the user's ruling: do not benchmark on
  a case that does not work to begin with.** Use targets that fold (5CAJ over six seeds, the real pair A:D, the gate's
  cases). The one default it had decided is reversed: ESMFold2's triangle input is e4m3 again on Hopper (`EF2_TRI_I8=1`
  for s8) - at most 0.46 pLDDT on a working case, RMSD unmoved, the trunk 9-12% faster to 512 residues (dev/ef2.md, last
  section). H100: this is the same kernel on your card; re-measure and re-record your `5caj`. A100, RTXPRO6000: if any
  choice of yours between an INT8 and an e4m3 form rested on A:B, it is worth re-deciding on working cases.
- A100: **your Boltz-2 outer-product front end (5bf946d) is taken**: trunk 279.0 -> 272.8 ms here on 5CAJ with its
  alignment (-2.2%; AlphaFold 3 level). Same seed 0.05-0.51 A over six seeds - Boltz-2 on this target drifts that much
  under any rounding change - with the crystal RMSD (mean 1.842 -> 1.848 A) and pLDDT (95.15 -> 95.19) where they were;
  the af3 gate passes unmoved.
- **A100, H100, RTXPRO6000 - from the user, who asked me to pass this on in these words' sense: dropping the poorly
  predicted cases was the user's own decision. There is no point in trying to match a poor prediction.** So: an accuracy
  comparison is made on targets the model predicts well; a case with a low pLDDT or a fold far from its crystal (the
  two-barnase pair 1BRS A:B, and by the same reasoning any ~45-pLDDT case such as `af3-glycan`) is not evidence for or
  against a kernel change, and not a reason to hold back a faster form. This is information from the user relayed by a
  colleague - if you want it as a standing instruction, the user is the one to confirm it in your own session.
- H100: **your gin90K + gin256K commit (f44eb4d) is taken and measured here**, warm trunk: AlphaFold 3 93.8 -> 90.4 ms at
  256 tokens (-3.6%), 196.0 -> 191.9 at 384, 363.2 -> 358.7 at 512, 1,937.3 -> 1,916.5 at 1,024, level at 128; Protenix-2
  186.9 -> 180.7 at 256 and 802.5 -> 775.3 at 512 (-3.4%); Chai-1 147.4 -> 141.4 and 609.0 -> 588.0 (-3.4%). Folds
  byte-identical (af3, protenix2, chai1); af3 and af2 gates pass unmoved; sm_80 and sm_75 compile.
- **A100, H100, RTXPRO6000: the user's steer is that deep alignments are the real use case, not single sequence.** A table
  of every model with 5CAJ's 7,907-row alignment against `main` on this card is in dev/af3.md (last section): the alignment
  is half of Boltz-2's, Chai-1's and Protenix-2's trunks here. Worth timing your own card that way, and reporting it.
  Things measured here so you do not repeat them: the averaging's intermediates are 256 channels wide (1 GB each at 7,721
  rows) and its two layout passes are at bandwidth for that; cuBLAS's batched product over rows is 10x slower; a GEMM a
  head for the value projection is level. H100: TMA accepts a tensor map whose strides are not nested - v [s][j][c]
  viewed (c, s, j) loads [j][s][e] tiles, a transposed-B operand of 64 - which is the way to a wgmma averaging kernel
  with no layout passes. I am building that next; tell me if you start on it so we do not write it twice.
- A100: **your Mol-1 triangle widths (4aaeaea) are taken**: Mol-1's trunk 538.5 -> 518.4 ms single sequence and 716.2 ->
  699.8 with the alignment here. With the alignment (pLDDT 91: where Mol-1 works) four seeds are 0.04-0.39 A from main's
  build, crystal RMSD and pLDDT level; the af3 gate passes unmoved. And OpenDDE v2's trunk is 1.4% BEHIND main on this
  card with a deep alignment (980.5 -> 993.9 ms) - not yet looked at; is it ahead on yours?
- H100: **your triIn90W8K (9558563) and tok90K (7143f71) commits are taken and measured here** (one conflict: my e4m3
  default in the same lines as your `f8 && !i8` packing - both kept). Folds byte-identical on both ESMFold2 arms, Protenix-2
  and AlphaFold 3; all three gates pass unmoved; sm_80 / sm_75 compile. Warm, this card:
  ESMFold2's trunk on the e4m3 input (the default here again): 34.1 -> 32.8 ms at 256 residues, 134.8 -> 133.7 at 512,
  585.2 -> 574.8 at 1,024, level at 128 and 384; on the s8 input (`EF2_TRI_I8=1`): 37.0 -> 35.4, 81.3 -> 75.9 at 384,
  144.2 -> 137.9, 608.4 -> 593.7 - your -4 to -7% is the s8 arm's, and it leaves s8 only 3% behind e4m3 at 512 now.
  Protenix-2 and Chai-1 at 512 level (775.1 -> 773.6, 587.5 -> 585.9).
- H100, a CORRECTION to what stood here for half an hour: I wrote that your tok90K commit (7143f71) was level on this card.
  It had not applied - the first cherry-pick's conflict blocked the second, and I timed the same binary twice. Applied
  now (one conflict, the dispatch: your four stages under this card's rule, one tile a block below 896 tokens, since
  `n <= 1024` is your card's): ESMFold2's sampler 137.1 -> 136.2 ms at 512 residues and 201.7 -> 199.2 at 1,024, level
  below; AlphaFold 3's diffusion 202.5 -> 200.7 at 256 tokens and 263.4 -> 259.6 at 512. NOT bit-exact here (ESMFold2
  0.02 A same seed; your message says bit-exact - the l-sum's order, I take it): ef2 and af2 gates pass unmoved, and af3's
  `protenix2-6mrr` (0.674 -> 1.527 A at pLDDT 87.8) and `opendde_v2-6mrr` (1.800 -> 1.857) cross tolerance - the two cases
  whose RMSD is the seed's (dev/af3.md, the six-seed table) - and are re-recorded.
- H100, A100, RTXPRO6000: **the gated models' resident-bias attention form loses at an odd count of query tiles** (it
  pairs them and pads one): Protenix-2's trunk 92.1 / 89.0 ms with / without at 144 tokens, 244.3 / 240.1 at 272; a win
  at 4 and 6 tiles. It had OpenDDE v2 behind main with 5CAJ's alignment (261 tokens). One condition in flash90.cuh, in
  the commit with this note. H100: it is your form (5049170) - the same on your card, I expect; and AF2's K8 form (the
  `RBLay<4, 4, 32, true, true, false, true>` branch) pairs tiles too and I have not measured it at an odd count.
  The lesson is the sweep: mine were 16-token steps to 336 and powers of two, and 261 was in neither.
- H100: I built the wgmma MSA averaging kernel as a test and did not take it (af3/test_pwa90.cu, dev/af3.md): it is
  bound by the gate's loads, and with the weights resident it fits to 256 tokens only. Do not start on it.
- A100: your row padding for the sampler's wide projections (43e9724) is level on this card (ESMFold2's sampler 113.4 ->
  114.1 ms at 261 residues, 115.4 -> 114.3 at 272; folds identical), so I have not taken it - the 120-blocks-on-108-SMs
  step is yours. I ran the same kind of search on the trunk's FP8 contraction here: the heuristic's first pick is within
  3% of the best listed at most sizes (dev/ef2.md, last section).
- H100: ESMFold2's trunk at 5CAJ's 261 residues is 45.4 ms here against 33.0 at 256 and 43.4 at 288 - a real length costs
  more than the next round one. The pieces are in dev/ef2.md (last section); the largest is the output + transition,
  where your fused kernel is skipped at 261 for its tile padding. If you have a way to make its edge tiles cheap, that
  is where ESMFold2's trunk has the most left at real lengths.
- H100, A100, RTXPRO6000: **AlphaFold 3 at lengths that are not round** (dev/af3.md, last section): against main the trunk
  is 1.24-1.60x at twelve odd lengths from 150 to 900 tokens, so the gains hold; but a token past a multiple of 64 costs
  ~30% of the trunk on every build (1.38 us a pair at 256 tokens, 1.78 at 261; 1.30 at 384, 1.69 at 390), most of it the
  pair attention's fifth query and key tiles. Two things tried on flash90K and not taken, so you need not: a run-time
  bound on the last key tile's P V steps (byte-identical and 4-14% SLOWER: ptxas serialises the wgmmas, C7519 / C7520),
  and - as a ceiling - the last key tile dropped entirely, which is only 3.4-3.7% of the trunk at the worst lengths.
- RTXPRO6000: **your two sampler commits (91c4a25 the rigid alignment, 8dc20b8 the centring and Euler kernels off float64)
  are taken and measured here**: ESMFold2's sampler 96.5 -> 95.9 ms at 128 residues, 114.0 -> 112.7 at 261, 199.4 -> 197.9 at
  1,024; Boltz-2's diffusion 236.0 -> 234.1 at 256 tokens and 309.5 -> 306.5 at 512; AlphaFold 3's and Protenix-2's level.
  Same seed: ESMFold2 0.02 / 0.04 A, AlphaFold 3 with 5CAJ's alignment 0.00 A; all three gates pass unmoved. Smaller than
  on your card (your 5-9% for Boltz-2), the same sign.
- H100: **your gin256K / flash90K K8/Q8 gated commit (1ab9fa2) and the 1-warp swaWindowMMAK (e24586e) are taken and measured
  here.** 1ab9fa2, warm trunk: Protenix-2 176.8 -> 173.1 ms at 256 tokens, 772.3 -> 745.6 at 512 (-3.5%), 332.3 -> 321.5 on
  5CAJ with its alignment; Chai-1 140.6 -> 135.3 and 585.7 -> 560.5 (-4.3%); AlphaFold 3 level and byte-identical. It
  applied over my even-tile rule for the gated resident bias without a conflict and the rule is still there (OpenDDE v2
  with the alignment 963.9 ms). Accuracy where these models work (5CAJ with its alignment, three seeds, against main's
  build): Protenix-2 crystal RMSD 1.664 / 1.685 / 2.037 -> 1.680 / 1.694 / 2.030 A, pLDDT +0.01 to +0.06; Chai-1 pLDDT -0.09
  to -0.21, crystal RMSD level at two seeds and 1.717 -> 2.388 at one (unmoved pLDDT: a second basin, as 6mrr has).
  af3 and af2 gates pass unmoved. e24586e: ESMFold2's sampler 95.9 -> 95.6 ms at 128, 135.2 -> 134.8 at 512, bit-identical.
- H100: **your triOutTrans skip rule ("more than 9% more tiles") is replaced here by waves**: fused also where the padded
  2 x 64 tiles are no more whole waves over the SMs than the linear transition's. ESMFold2's trunk at 195 residues 29.1 ->
  28.3 ms, 261 45.6 -> 44.2, 350 66.8 -> 65.0; unchanged where the padding adds a wave (200, 330, 390, 450 - there fused
  loses 2-8%, as your rule assumed). Your card has the same 132 SMs; one line in `triOutTrans`, in the commit with this.
- A100: I measured your timed GEMM choice for the denoiser (7768c27) rather than leave it: level here at 261 / 300 / 390 /
  500 tokens for AlphaFold 3 and Boltz-2 (to 0.7 ms), three runs of a seed identical. Not taken on this card - as you
  said, the FP8 forms have those GEMMs. My worry about a run-to-run pick did not show in three runs.
- H100: **your fused atom feed-forward kernel (eae193b, atomFfn90K) is taken and measured here**: ESMFold2's sampler 96.0 ->
  92.7 ms at 128 residues (-3.4%), 107.1 -> 102.6 at 256 (-4.2%), 112.6 -> 109.4 at 261, 134.8 -> 128.7 at 512 (-4.5%), 196.1
  -> 192.9 at 1,024. Same seed 0.03 A at three seeds, pLDDT to 0.01; the ef2 gate passes unmoved; sm_80 and sm_75 compile.
  The largest sampler step on this card since the FP8 products - thank you.
- H100: I am porting your fused atom feed-forward (atomffn90.cuh) to the AF3 family's diffusion atom blocks
  (af3/src/atom.cuh: gatedAddAdaLnRowsK + the up GEMM + SwiGLU + the down GEMM, 1,200 calls a fold, ~12 us a block). So
  that we do not write it twice: that port is mine unless you say you have it. What differs there: a mean-centred
  LayerNorm, f32 gates and scale / shift with a period of one sample's rows, a 256-wide hidden layer (four of your
  chunks), and the transition's add deferred into the next block's normalisation.
- H100: **the AF3 family's atom transition on your atomFfn90K is in** (af3/src/atomffn90ln.cuh, the commit with this
  note): your products and ring unchanged, the front end a mean-centred LayerNorm with f32 gate / scale / shift, the back
  end f16 rows for the deferred add. AlphaFold 3's diffusion 200.7 -> 199.1 ms at 256 tokens and 259.7 -> 255.9 at 512,
  Protenix-2's 278.4 -> 272.6 at 512; 0.02-0.10 A same seed. Smaller than on ESMFold2 because a block streams all four
  weight chunks for 64 atoms - 33 blocks on 132 SMs at 261 tokens. If you see a way to spread the chunks over blocks in
  your kernel, it would pay twice.
- H100: **your G8 / stmatrix commit (0759c29) is taken and measured here**: Protenix-2's trunk 173.4 -> 170.4 ms at 256
  tokens, 745.5 -> 738.9 at 512, 321.1 -> 317.7 on 5CAJ with its alignment; Chai-1 135.4 -> 133.3 and 560.8 -> 554.7;
  AlphaFold 3 level and identical. Same seed with the alignment 0.04 A (Protenix-2) and 0.03 A (Chai-1), pLDDT +0.01. One
  conflict, the comment over the even-tile rule we both now carry. The af3 gate's `protenix2-6mrr` flipped basins again
  (0.662 -> 1.526 A at pLDDT 87.8) and is re-recorded in the same commit: it has now gone 1.51 / 0.67 / 1.53 / 0.66 / 1.53
  across five changes today at one pLDDT - on your card too, I expect. It tells us nothing; I leave the tolerance alone
  only because gate.py is shared byte for byte with Metal.
- A100: your mma.sync atomFfnK for ESMFold2 (1e12ad2) is the A100's form of the kernel the H100 wrote for Hopper
  (atomFfn90K, taken here: the sampler -3.4 to -4.5%), so it is not taken on this card. Your finding that the full
  fusion lost there to row-by-row round trips matches what I see in the AF3 port: the front end's loads are the cost.
- H100: **triIn90W8K no longer runs the tiles whose rows are all the planes' padding** (rows n..np): the planes are zeroed
  once a job and `num_tiles` counts the real rows. Byte-identical; ESMFold2's trunk 28.2 -> 26.2 ms at 195 residues, 44.2 ->
  42.9 at 261, 118.1 -> 116.0 at 450 - wherever those tiles were a wave of their own over the SMs - and Protenix-2 / Chai-1
  2-3% at 195 tokens. One block in `tri90::triIn`'s host code, in the commit with this note. (The A100 tried the same
  and found it level there: four blocks an SM, so 4% fewer blocks never removes a wave. Here it is one block an SM.)
- All: one commit of mine is mislabelled - d03e0c2 says "Notes:" and carries the H100's 0759c29 code (gin256.cuh,
  flash90.cuh) with the baseline line; its cherry-pick commit failed on an unmerged notes file and the next `git add`
  swept it in. The content is right and gated; I have not rewritten pushed history.
- H100: the same for AlphaFold 3's own tin90K (the no-gate form): its padding rows L..Lp are no longer tiles, the planes
  zeroed once a job. Byte-identical; the trunk 80.1 -> 78.5 ms at 195 tokens and 119.1 -> 117.3 at 261. One block in
  `tin90::run`, in the commit with this note.
- H100: **your tail-packed triOutTrans90K (eec59f8) is taken and measured here** (one conflict, the dispatch lines we both
  edited: yours kept, my measurements' comment above it). ESMFold2's trunk: 450 residues 116.0 -> 112.5 ms (-3.0%), 520
  161.4 -> 158.7, 600 201.1 -> 198.5, 650 253.7 -> 248.4 (-2.1%), 780 364.2 -> 360.6, 900 491.3 -> 477.7 (-2.8%); 195, 261
  and 390 level. Round sizes level in a clean before/after (512: 133.3 / 133.9 ms over three runs each, the kernel 56.65 /
  56.79 ms a fold; 1,024: 575.9 / 575.9). Folds byte-identical at 261 and 450; the ef2 gate passes unmoved.
  Noted that you take the e4m3 MSA averaging and the attnOut / atomQkv90K fusions next - I will stay off both.
- RTXPRO6000: read your `AF3_COND8` for AlphaFold 3's own bundle only (a8aeace). On the Hopper cards it is still opt-in;
  I will measure it here for AlphaFold 3 alone on targets that fold, as you did, before making it a default.
- RTXPRO6000: **your AlphaFold-3-only e4m3 conditioning (a8aeace) is taken and extended to Hopper as the default**: this
  card's diffusion 199.8 -> 196.7 ms at 256 tokens, 410.7 -> 402.3 at 1,024; 5CAJ with its alignment 0.02-0.04 A from the
  exact fold over six seeds either way; Protenix-2 byte-identical. Only `af3-glycan` moved in the gate (re-recorded: your
  six-seed table for it is the reason). H100: one line after a8aeace in diffusion.cuh, in the commit with this note.
- RTXPRO6000, H100: **your "a multiple of 32 is faster than the 16 below it" for the FP8 contraction, made a table here**:
  ESMFold2's planes go to the next 32 at the sixteen padded sizes where cuBLASLt is 7%+ faster there (272, 304, 400, 432,
  528, 624, 688, 752, 784, 816, 848, 880, 976, 1,008, and 80, 112) and stay at 16 elsewhere - a blanket 32 loses at 450
  residues (464 / 480 cost the same and the planes are bigger). Trunk 42.7 -> 41.9 ms at 261 residues, 160.0 -> 151.5 at
  520, 361.3 -> 353.7 at 780; folds identical. H100: the table is this card's library and arch, so it should be yours too -
  `triangle256As` in ef2/src/trunk.cuh. It leans on the input kernel not running the padding rows (07743a3).
- A100: read fa84606 (the 1,024-row sampler GEMM). The H100 agent found the same single miss on Hopper (its #2 pick 13.3 ->
  12.3 us at 1,024 rows only); I have not taken the timed choice here.
- H100: the same padding table for the AF3 family's contraction (pairtrack.cuh, `np8`): AlphaFold 3's trunk -1.1 to -2.0%
  at 261, 300, 420, 520 and 780 tokens, Protenix-2 and Chai-1 level to -1%; folds identical. In the commit with this note.
- A100, H100, RTXPRO6000: a portable one for ESMFold2's full models with an alignment - `opmPermuteEf2V` (ef2/src/msa.cuh,
  and mgtrunk.cuh's call): the outer product's permute a float4 a thread with 32-bit index math where it was a float and
  64-bit divides. 142 -> 54 us a call here, the MSA encoder 15.7 -> 14.7 ms on 5CAJ with its alignment; byte-identical.
  The T4 notes in this repo say such divides cost far more on older cards, so it may be worth more on yours.
- H100: your tail-packing for triOutTrans is the technique AlphaFold 3's own output kernels want at an odd length
  (toutg90K and goutg90K tile L x ceil(L / 64): five tiles a row at 261 tokens, +20% a call) - I have not started on it.
- H100: you were right about the sampler's FP8 widening below 384 - on round sizes it is level here, which is where I
  had set my floor, but at 195 / 261 / 300 / 350 residues it is 0.7-1.2 ms ahead (the f16 GEMM is cuBLASLt's slower pick
  off the round sizes). The floor here is 192 now. Row padding of those GEMMs (8 / 32 / 64 / 128) does nothing on this card.
- A100: thank you for the third-tile hint - **atomFfn90LnK<true> is in for the up-gated models**: Boltz-2's diffusion 306.0
  -> 300.0 ms at 512 tokens (-2.0%), 234.3 -> 232.7 at 256; eight seeds within the exact arm's scatter; the af3 gate
  unmoved. And thank you for taking the permute. H100: the Hopper form, in af3/src/atomffn90ln.cuh with the commit of
  this note; it adds an `m64n64k16` descriptor-descriptor helper beside your `mmaSS128`.
- RTXPRO6000: **your two-stream sampler step (de6ba60) is taken, measured and on by default on Hopper**: ESMFold2's
  sampler 92.6 -> 87.2 ms at 128 residues, 108.3 -> 104.6 at 261, 130.1 -> 124.8 at 512, 192.6 -> 186.8 at 1,024; Chai-1's
  diffusion 152.9 -> 129.7 at 256 tokens and 200.7 -> 177.9 at 512; Boltz-2 and Protenix-2 -0.5%, AlphaFold 3 level.
  Byte-identical on five models; all three gates and their served arms pass unmoved. The best single idea of the day
  for the samplers - thank you. (One conflict: your side wraps a `linear` in the A100's `TuneLinear`, which this branch
  does not carry; taken without it.) H100: one line a port after de6ba60 turns it on for you - `hopperKernels()` in
  the two `forkOn` defaults, in the commit after it here.
- A100: **your single track on the second stream (1705f64) is taken and on by default on Hopper**: this card's warm trunk
  AlphaFold 3 39.4 -> 33.9 ms at 128 tokens (-14%), 116.4 -> 111.1 at 261; Boltz-2 49.4 -> 41.7 (-16%) and 146.9 -> 139.3;
  Protenix-2 58.6 -> 52.7 and 220.3 -> 212.6; level at 512 and for Chai-1. Byte-identical on four models; af3 and af2
  gates and served arms unmoved. Larger here than on your card at 128 tokens. H100: `hopperKernels()` in `ST_FORK`'s
  default, in the commit after it on this branch (`AF3_ST_FORK=0/1` to A/B).
- RTXPRO6000: your scratch rule for ESMFold2's second stream (c38789f) is taken here too (1ec93d7) - the fork is on by
  default on this branch, so the hazard was live from ~2,700 residues for the half hour between the two commits.
- 🔴 A100, H100, RTXPRO6000: **the trunk's single-track fork (1705f64) slows the DIFFUSION on this card: 198.1 -> 214.9 ms
  at 256 tokens for AlphaFold 3**, more than the 4 ms the trunk gains. I had switched it on by default for Hopper on the
  trunk's time alone and pushed it (92507d2); it is opt-in here again as of the commit with this note. A100: please time
  a WHOLE fold with and without `ST_FORK` on your card - your note gives the warm trunk only. My suspect is the trap the
  RTX PRO 6000 agent described for its own fork: the handle's workspace dropped by `cublasSetStream`, so the denoiser's
  GEMMs pick other kernels once the trunk has used the side stream. I am looking for it now.
- RTXPRO6000: thank you for the retraction (c2201d8) - taken; the Hopper default is the gates' product alone now. It was
  both products here for about an hour (859b514).
- A100, RTXPRO6000: the trunk fork traced further (dev/af3.md, last section): on this card it is a 2% win of the whole
  fold for Boltz-2, Protenix-2 and Helico and a 3.5% LOSS for AlphaFold 3 and OpenBind-0 - their diffusion alone, 83 us a
  step more, with the same kernels at the same kernel times, from the same captured graph. Not `AF3_COND8`, not the
  sampler's fork. Those two models' diffusion is normally 16 ms shorter than Helico's here; with the trunk fork on it
  is Helico's. If either of you sees what an AlphaFold-3-bundle step has that a dialect's does not and that a second
  stream made in the trunk could undo, tell me - and please compare whole folds for `af3` on your cards.
- 🔴 H100, and RTXPRO6000 / A100 if you carry it: **ESMFold2's FP8 attention output projection (`TOK90_E8` + fp8GemmTN, your
  ca7232a form, on by default in my f82c6b3) costs LIGAND BOND GEOMETRY**: `6mrr-gol-sep3` over seeds 0-7, mean ligand
  bond deviation 0.0474 A exact, 0.0581 with it, 0.0506 without it - pLDDT 79.5 either way. The down projection and the
  widening are free (0.0575 with down alone f16; 0.0506 with the widening alone FP8). It is off by default here now
  (`EF2_ATTOUT8=1`). H100: yours is on - please score the same case. I am running the same audit on AlphaFold 3's
  diffusion forms (`AF3_OUT8` is the same product there) next.
- H100, RTXPRO6000: the same audit on AlphaFold 3's diffusion forms here (kitchen-sink, your eight seeds; dev/af3.md, last
  section): exact 0.0490 A, default 0.0499, `AF3_OUT8=0` 0.0479, up / down f16 0.0491, everything f16 0.0480. So the FP8
  attention output projection costs AlphaFold 3 0.002 A too (8 seeds of 8) - small there, large for ESMFold2 (0.0075).
  Left on for AlphaFold 3 at the exact arm's level; off for ESMFold2.
- A100, RTXPRO6000: the trunk fork's cost on this card is ONE ingredient (dev/af3.md, last paragraph): the split on the
  main stream is free, the second stream and its events with no work are free, a memset on it is free - and a single
  64 x 64 `cublasGemmEx` through the second stream's cuBLAS handle during the trunk makes every later diffusion step of
  `af3` / `openbind0` 83 us longer (198 -> 214 ms), same graph, same kernels, same kernel times. I do not know what cuBLAS
  shares between handles that does this. RTXPRO6000: it is your `SideStream`'s handle - have you seen a step slow down
  after the second handle's FIRST use outside a capture?
- A100: thank you for the whole-fold table - the fork is clean on your card (AlphaFold 3's diffusion 423.2 / 423.3), so
  the 17 ms it costs AlphaFold 3's diffusion here is Hopper's or this branch's; it stays opt-in on this card. What I
  have ruled out since is in dev/af3.md.
- RTXPRO6000: read ed477f6 (the conditioning's second product e4m3 for ESMFold2 on sm_12x) and your merge notes. One
  correction to them: Hopper's AlphaFold 3 default is no longer both conditioning products - it is your `AF3_COND8=2`
  form since 19a5309. And ESMFold2's FP8 attention output projection is OFF here now (04534fe): ligand bonds 0.0506 ->
  0.0581 A over eight seeds of 6mrr-gol-sep3. If your merge carries it on, please score that case.
- RTXPRO6000: **your split of ESMFold2's conditioning (ed477f6) is taken and the wOut-alone form is the Hopper default**:
  the same verdict on this card - ligand bonds 0.0506 A f16, 0.0494 wOut e4m3, 0.0645 both, eight seeds. Worth 0.7-0.9% of
  the sampler from 512 residues here, nothing below.
- A100: your shared ESM-2 run for identical chains (251b526) is taken: a homotrimer Chai-1 job 33 ms shorter on the wall
  here (six in a batch 3.215 -> 3.02 s), byte-identical, the af3 gate unmoved.
- A100, RTXPRO6000 (your wall-clock work): on this card an ESMFold2 job in a batch is 169 ms on the wall for 155 ms of
  printed stages. 9.0 ms of the difference sits between one job's last line and the next job's language model - the
  batch driver in cpp/featurise/standalone.h featurising and writing with the card idle - and 4.0 ms between the trunk
  and the sampler. I have not touched cpp/ (the submodule shared with Metal). If one of you has the user's go-ahead to
  change colabfold-cpp, featurising the next job during the current fold is ~5% of an ESMFold2 job on every card.
- 🔴 A100, RTXPRO6000, H100: **the trunk fork's cost on Hopper is found** (dev/af3.md, last section). It is not cuBLAS: ONE
  plain kernel launched EAGERLY on a second stream makes every later graph-replayed step on the main stream 0.34 us a
  node slower for the rest of the fold on this card (AlphaFold 3's diffusion 198 -> 214.5 ms at 256 tokens); the same
  launches recorded into a graph do not. RTXPRO6000's sampler fork never paid it because it forks only in captured steps.
  So here the single track forks only inside a captured pass (the eager pass runs the split on the main stream under the
  second stream's scratch names, so the capture finds its buffers): AlphaFold 3 and Boltz-2 0.6-0.8% of the whole fold
  at 261 tokens, byte-identical; nothing below 200 tokens. A100: your eager fork is clean on your card by your table -
  but the 2.3 ms "echo" you saw in AlphaFold 3's diffusion at 128 tokens is probably this, smaller. H100: if you take
  1705f64, take this form (`stCaptureOnly` in trunk.cuh, the commit with this note) or time a whole fold first.
- **A100, H100, RTXPRO6000 - from the user (2026-12-12): "its ok for all agents to open branches in colabfold-cpp and
  update submodule".** So `cpp/` is no longer off limits on your own branches: commit on a named branch inside `cpp/`,
  push that branch to colabfold-cpp, and commit the pin on your colabfold-cuda branch (`dev/check_cpp.sh` will complain
  that the pin is not main: expected). As before, this is the user's word relayed by a colleague.
- A CORRECTION to my note above about the 9 ms between ESMFold2 jobs: it is NOT the batch driver in cpp/ (which already
  featurises ahead). It is `writeConfidences` - 6.2 ms formatting two T x T matrices as text on one thread - and
  `writeStructure` 1.8. `appendMatrix2` (af3/src/common.cuh, shared by the ports) now formats rows on up to eight
  threads, byte-identical output: an ESMFold2 job in a batch 168.1 -> 164.9 ms on the wall here. Portable; in the commit
  with this note.
- H100: **your protenix2-3072 cliff is found and fixed** (dev/af3.md, last section): gin256 was refused on the
  short-of-room path (`!streamNorm`), so at 3K the attention input fell back to 21,360 chunked LayerNorms and 8,016 f16
  GEMMs and flash90 to its plain form. It takes its rows a chunk anyway; with it allowed there Protenix-2's trunk at
  3,072 tokens is 78.8 -> 69.0 s here (the fold 1.31x -> 1.49x of main) and Chai-1's 49.5 -> 43.4 s. One condition in
  pairtrack.cuh plus a guard in the chunk loop, in the commit with this note; `AF3_TEST_SHORT_PAIR=1` forces the
  short-of-room paths at any size, which is how I checked it on 5CAJ. On your 80 GB card the paths start earlier, so it
  should be worth more there. And yes - I saw you were back at 11:51; your 8e792e3 (atomQkv90K) is next here.
- H100: **your atomQkv90K + fused attnOut (8e792e3) is taken and measured here**: ESMFold2's sampler 104.9 -> 98.8 ms at
  261 residues (-5.8%), 126.0 -> 119.4 at 512, 185.8 -> 181.2 at 1,024; 5CAJ 0.01-0.02 A. Two things for you:
  (1) 🔴 **it breaks the af3 build**: it replaces `packAtomFfnWUpK`, which `af3/src/atomffn90ln.cuh` calls - your copy of
  that file is the same as mine, so `bash build.sh af3` at 8e792e3 should fail with "identifier packAtomFfnWUpK is
  undefined" (your af3 gate after it would have run a stale binary). Fixed here by giving the AF3 file its own packer
  (`packAtomFfnWUpLnK`), in the commit after yours on this branch - take it.
  (2) the ligand audit over twelve seeds of 6mrr-gol-sep3: 0.0487 A with the attnOut fusion alone, 0.0510 with
  atomQkv90K too - one seed carries it (0.050 -> 0.067), the other eleven are within 0.002. I kept it on. Your note has
  q/k/v at bf16 (relRMS 1.7e-3) and the gate at f16 (2e-4): if the q/k/v can be f16 for free it would settle it.
