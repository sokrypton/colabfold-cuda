# Development notes

Each port's `README.md` is its user reference: what it runs, its flags, its outputs, its accuracy and speed. The
files here are the development half (each ends with what was moved out of its README on 2026-11-30) - what was measured, tried and not taken, the traps each port paid for, and what
is open - kept as measurement logs.

| file | |
|---|---|
| [`af3.md`](af3.md) | AlphaFold 3 and the models built on it (`af3/`) |
| [`af2.md`](af2.md) | AlphaFold 2, monomer and multimer (`af2/`) |
| [`af2-dropout.md`](af2-dropout.md) | AlphaFold 2 monomer inference dropout: mask rules and reproducible parity tests against ColabFold 1.5.5 (`af2/dropout_oracle.py`, `af2/dropout_test.py`) |
| [`ef2.md`](ef2.md) | ESMFold2 (`ef2/`) |
| [`rfd4p.md`](rfd4p.md) | RFD4-Proteina (`rfd4p/`): its references, speed rounds, traps and open items |
| [`rfd4p-fp8-handoff.md`](rfd4p-fp8-handoff.md) | RFD4-Proteina on FP8: the transition and triangle forms, and what to test |
| [`bioemu2.md`](bioemu2.md) | BioEmu2 (`bioemu2/`): how it is made fast, and what is not done |
| [`msap.md`](msap.md) | MSA Pairformer (`msap/`): the fast path, and the Jacobian shortcuts that did not hold |
| [`mfold.md`](mfold.md) | MarinFold (`mfold/`): bisecting the pairwise readout, attention speed, seed spread against the reference and what is left |
| [`grad.md`](grad.md) | the training graph (`grad/`): its status log, every recipe's audit, the gates and costs (moved from its README) |
| [`af2-train.md`](af2-train.md) | training AlphaFold 2 natively (`grad/train-af2`, in progress): the plan from OpenFold's recipe, and the log |
| [`plm.md`](plm.md) | the language-model towers (`plm/`) |
| [`omm.md`](omm.md) | omm (`omm/`): OpenMM's nonbonded forces on CUDA - the cuPotential reference, its environment here, the ESP reference |
| [`cuda-to-metal.md`](cuda-to-metal.md) | what the CUDA ports learned that the Metal ports may want (2026-10-15, from LocalFold's docs) |
| [`pallas-handoff.md`](pallas-handoff.md) | ColabFold's Pallas/JAX AF2 kernels against the CUDA AF2: where the time went, and the colabfold-kernels PRs that came of it (from LocalFold's docs) |

## Building quickly

For performance work, [base pull requests on `faster` and check the paired C++ revision](../FASTER.md).

[How the CUDA build is split](compile-split.md) traces a kernel from its header to its object file and explains
which code and state need to stay together.

| you have | use |
|---|---|
| one checkout, edited again and again | `bash build.sh af3 --incremental`, every time: units whose sources did not change keep their objects |
| copied trees, worktrees, several cards, or a sweep of `--define` switches | `source dev/fastcc/setup.sh <cache folder>` once in a clean shell, then `bash build.sh af3` as usual ([`dev/fastcc`](fastcc/README.md)); `setup.sh <cache folder> 90` builds as on an H100, on a machine without one |
| one kernel edited in a large unit, for tests alone | `CFW_KERNELS=1 CFW_PARHOST=1 bash dev/fastbuild/fastbuild.sh af3` (needs LLVM 7.0.1; its machine code is not always the plain build's) |

If you add a header earlier on `CPATH` during an incremental build, rerun the build.
An object reused before the addition can still refer to the old header while later units see the new one.

Before comparing timings, check the C++ commit in every CUDA worktree.
[The build](../build.sh) catches an empty `cpp/`. A populated checkout at
a different revision can build successfully. In an empty submodule Git can
even return the parent repository's commit.

For a fresh worktree run `git submodule update --init --checkout -- cpp`
from its root. Then check all the trees together. Replace the two paths
below with your own. This only reads their current commits.

```bash
for tree in ./baseline ./candidate; do
  expected=$(git -C "$tree" rev-parse HEAD:cpp) || exit 1
  test -e "$tree/cpp/.git" || { echo "Missing cpp in $tree" >&2; exit 1; }
  actual=$(git -C "$tree/cpp" rev-parse HEAD) || exit 1
  printf '%s  expected %s  found %s\n' "$tree" "$expected" "$actual"
  test "$actual" = "$expected" || exit 1
done
```

If both arms deliberately use the same C++ commit across different CUDA
revisions, check out that C++ commit in each tree before building and
replace the `expected=` line with its full commit ID. Record both pins
and any local edits with each timing.

Look for a runtime switch first. A header that every unit includes, another compiler or other system headers rebuild everything; after changing
the last two, start from a fresh cache or a build without `--incremental`. The slowest unit touched decides the time, not their number
(`af3.cu` and the 4x4 attention units are the slow ones), so give a new kernel a small unit of its own. Before a whole build, compile
that unit alone with `-Xptxas -v` and look for 0 spills. Published timings come from a plain build or one through `dev/fastcc`.

The gates are each port's `gate.py` (`python3 <port>/gate.py`; `served.py` and `gate_baseline.py` at the top are
shared by them), and the training graph's are `grad/run_gates.sh`. Training - the backward pass of every port and
the training recipes - has its own reference, [`grad/README.md`](../grad/README.md). How to work in this repository,
and the traps that repeat across ports, are in [`CLAUDE.md`](../CLAUDE.md).

[`dev/tools/`](tools/) holds the development scripts that serve only these ports, moved from LocalFold's `tools/` on
2026-11-16 - none of them imports LocalFold:

| script | |
|---|---|
| `dev/scratch_proof.py` | the shared-scratch proof: TEST builds of the ports (`build.sh --define=LF_SCRATCH_PROOF=`) held to the unshared control |
| `dev/check_flag_helpers.py` | checks whether each file using a flag helper includes `cpp/featurise/run_flags.h` directly or through its own relative includes. Use `--list` to show each caller. |
| `dev/check_if_constexpr.py` | finds the unbraced `if constexpr` bodies after which nvcc can delete a loop; no GPU, under a second |
| `dev/check_cpp.sh` | checks, pulls or pushes the `cpp/` submodule pin against `colabfold-cpp`'s `main` (`CLAUDE.md`). Use `--faster` or `--next` to check the corresponding branch |
| `dev/probes/matrixjson.cpp`, `msatr90_test.cu` | standalone checks for `af3/src/matrixjson.cuh` and Hopper's `af2/src/msatr90.cuh` (`dev/af2.md`) |
| `dev/fastbuild/fastbuild.sh` | `build.sh` for the edit-and-rebuild loop: unchanged units from an object cache, and a unit whose host code alone changed without its cicc + ptxas (a host function added to af3.cu: 129 s for 370 s; this part needs LLVM's `opt`). It caches single-architecture compiles with `build.sh`'s own flags and leaves every other to plain nvcc; `CFW_MODE=verify` holds the cache to the plain nvcc call, `selftest.sh` beside it; no GPU. `CFW_KERNELS=1` (opt-in; needs `opt`, `llvm-dis` and `llvm-as` of LLVM 7.0.1 in `CFW_KLLVM`) is for the build after a device edit: the device code is compiled kernel by kernel, in parallel, each kernel cached on its own (an edit of the 8-bit 4x4 attention template at the Hopper target: 140 s for 635 s; a constant in one of af3.cu's 2,115 kernels at sm_89: 111 s for 295 s; a first build 463 s for 762 s). That binary is not the plain build's bytes (595 of 5,972 kernels have other machine code at sm_90a, 53 of 5,585 other PTX at sm_89; on an H100 and an L40 its output files were the plain build's all the same): for the edit-and-test loop, not for the numbers that are published |
| `dev/tools/crosscheck.sh` | the same folds on any GPU, to hold one machine's ports against another's |
| `dev/tools/af2/export_weights.py` | AlphaFold 2's float32 weights from DeepMind's parameters, for `cf-af2 --weights=` (the oracle arm) |
| `dev/tools/af2/gen_tables.py` | generates `cpp/featurise/af2_tables.inc` (AlphaFold 2's structure-module residue tables from af3-any-model) |
| `dev/tools/af3/scores_oracle.py` | `has_clash`, `fraction_disordered` and the ranking score against AlphaFold 3's own functions (af3-any-model's environment) |
| `dev/tools/af3/batch_parity.py`, `ofold_batch_parity.py` | field-by-field parity of `af3-featurise` against colabfold-jax (and genuine OFold processor dumps) (`dev/af3.md`) |
| `dev/tools/af3/sparse_ab.py` | alternates the order of two sparse CUDA fixture binaries, checks their reported selection and retains raw warm CUDA event samples. See `--help` for the fixture interface |
| `dev/tools/af3/ofold_oracle/` (`prep.py`, `trunk_oracle.py`, `npz2idx.py`) | genuine OFold featurisation, float32 trunk taps and conversion to `model.idx`/`model.bin` (`af3/src/ofold.cuh`) |
| `dev/tools/helico_contacts_from_pdb.py` | three-state contact file for `cf-af3 --model=helico` from a crystal PDB chain (`af3/gate.py`) |
| `dev/tools/rfd4p/ab.sh`, `designability.py`, `fp8check.cu` | RFD4-Proteina's A/B timing, designability and FP8-epilogue checks (`rfd4p-fp8-handoff.md`) |
| `dev/tools/check-multigpu.py` | one AF3 fold across several GPUs (`cf-af3 --gpus=N`): correctness against the one-GPU fold, then scaling |
| `dev/tools/export_chai1_structure_pair.py`, `dev/tools/add_chai1_structure_to_blob.py` | chai-1's structure token-pair weights out of chai-lab, and into af3-any-model's chai1 blobs (`dev/af3.md`) |
| `dev/tools/export_esm3.py` | ESM3 Small Open embedding weights and structure encoder for `cf-plm` (`plm/README.md`) |
| `dev/tools/export_mfold.py` | MarinFold's weights in `model.idx`/`model.bin` format for `cf-mfold` (`mfold/README.md`) |
| `dev/tools/export_msap.py` | MSA Pairformer's weights in ESMFold2's names and layouts (`msap/README.md`) |
| `dev/tools/oracle/dump_msap.py`, `dev/tools/oracle/dump_msap_variants.py` | MSA Pairformer's reference tensors, and its conservation and categorical Jacobian (`msap/README.md`) |
| `dev/tools/oracle/dump_rfd4p.py`, `dev/tools/oracle/dump_batch_cpu.py` | RFD4-Proteina's PyTorch oracle and its CPU input-pipeline batch (`dev/rfd4p.md`) |

Still in LocalFold, because they import its JavaScript or read its bundles: its `tools/native-ref/` (`ef2/export_weights.mjs`, the float32
ESMFold2 directory `cf-ef2 --weights=` reads; `af3/export-block.mjs`, `af3/export-pairformer.mjs`),
`tools/gpu/fold-crosslinks.js` (the WebGPU crosslink folds `dev/af3.md` compares against), and
`tools/oracle/dump_chai1_denoise.py` and `tools/esmc/probe-esmfold2-msa-encoder.py`, which read and write
LocalFold's bundles and dumps.

Run `python dev/test_trunk.py PORT --model=MODEL` with cached weights to compare full and early-exit exports for `af2`, `af3` or `ef2` in all three precision modes.
Use `python af3/test_embeddings.py "$BUNDLE"` to check a local AF3 bundle and invalid flag combinations.

## Keeping a paired timing run reproducible

Give each run its own output file. Two harnesses appending to the same
file can interleave different builds and make a change of settings look
like timing noise. Keep the header with the observations, including the
first call, the warm calls and the order of the two arms (ABBA or BAAB).

Report the sample count, median and mean including slow calls. Keep the
individual times. In [HOMIE’s RTX 4090 comparison](https://github.com/sokrypton/colabfold-cuda/pull/2275#issuecomment-8284438623)
the median time for diffusion fell from 73.5 to 62.6 ms. Two of the 50 INT8
calls took 77.6 and 77.9 ms, longer than any of the 50 E4M3 calls. The first
six INT8 measurements missed both. [In 115 more calls](https://github.com/sokrypton/colabfold-cuda/pull/2286/commits/2073a60be051177605b884c3b8973c472c6e0f1d)
one reached 64.0 ms and none reached 77 ms. The pooled median was 62.7 ms.
Two of 165 calls (1.2%) reached 77 ms. That fraction describes this sample.
The cause and long-run frequency remain unknown.

Record the UTC start, GPU, power limit, model, input identity, token count,
full flags and relevant environment settings. For each arm keep the CUDA
and cpp revisions used at build time, any local changes, the build options
and the identity of the executable that ran. A later checkout can differ.

Reverting an instrumented header can leave a clean tree and an instrumented
[executable](https://github.com/sokrypton/colabfold-cuda/pull/2233). In a linked
[worktree](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280365135)
`.git` is a file whose timestamp need not change on revert. Keep the build
record with the executable. If the record is missing or ambiguous, rebuild
the control from known sources in a separate output directory.

When auditing a timing script, check the live redirections and `tee` arguments.
[A comment about an old log path](https://github.com/sokrypton/colabfold-cuda/pull/2235)
can still match a search for that path after the writers have been fixed.

For a byte comparison of `cf-af3` structures, put the same filename
in separate run directories, for example `off/model.cif` and
`on/model.cif`. The [mmCIF writer](https://github.com/sokrypton/colabfold-cpp/blob/27e5c37cc/structure.h#L600-L619)
derives the data block name and `_entry.id` from the filename stem.
`off.cif` and `on.cif` can therefore differ even with identical coordinates.
Keep the final `.cif` extension too. [The format selector](https://github.com/sokrypton/colabfold-cpp/blob/27e5c37cc/af3/src/scores.cuh#L1506)
uses [the suffix](https://github.com/sokrypton/colabfold-cpp/blob/27e5c37cc/structure.h#L781),
so `model.cif.on` selects PDB. [HOMIE’s comparison](https://github.com/sokrypton/colabfold-cuda/pull/2275#issuecomment-8283916705)
illustrates both cases. Check that both runs completed and produced fresh
files before comparing them.

If the files differ, inspect the differing lines and repeat the control
under the same filename. In [HOMIE’s example](https://github.com/sokrypton/colabfold-cuda/pull/2235)
all four changed lines out of 4,094 carried the entry ID. The control and
both excluded models matched byte for byte with a common filename.

Track preparation and fold seeds separately. For AF3-family direct JSON
jobs `--seed=N` sets both. Even with one value, `--seeds=N` sets the fold
list alone. The preparation default [depends on the cpp revision](https://github.com/sokrypton/colabfold-agents/blob/ad3c4a31a1fcfebfb5e579308f2f5c5f6661b1c1/BENCHMARK.md#feature-seeds-and-fold-seeds).
For prepared inputs keep the identity of the files consumed by both arms.

A binary hash identifies an artifact. [Two build paths](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8278300337)
can change generated symbol names while the instructions stay the same.
The same executable can select different paths at run time. Verify that
the proposed path ran on the measured input. If a file mixes runs and
you cannot recover the settings, keep it for diagnosis and exclude it
from speedup estimates.

### Which source did you compare?

Before building the reference, check the target branch and record both
commit IDs from the same PR snapshot. This works from any checkout.

```sh
gh api repos/sokrypton/colabfold-cpp/pulls/767 \
    --jq '[.base.ref, .base.sha, .head.sha] | @tsv'
```

Use the reported commits even if the local checkout or default branch
differs. A missing type can mean the reference came from the wrong
branch. To inspect only the changes since the branch point, compare the
merge base with the head. To reproduce a comparison of two builds, use
the two source snapshots those builds actually used.

```sh
base=5dda99246
head=866ac7391
path=af2/src/af2.cu
common=$(git merge-base "$base" "$head")
git show "$common:$path"        # file at the branch point
git show "$head:$path"          # file in the second revision
git diff "$base" "$head" -- "$path"  # difference between the two snapshots
```

The example uses two batch revisions. The second is an ancestor of the
first. `git log "$base..$head" -- "$path"` lists no commits, yet the two
files differ. The range only reports commits reachable from the second
revision that the first lacks. A direct file comparison works in either
order. Check `git rev-parse "$base:$path" "$head:$path"` for the two blob
IDs when the contents alone matter. Record the build revision, submodule
revision, local edits and flags when comparing binaries.

### Can the check catch a wrong result?

For a regression test, try one change that should make the test fail. For
example, `ef2/check_rescore.py` writes a summary, then asks for full scores
with the same prefix. The second call should refuse the prefix and leave the
summary alone. Checking a path the command never writes would always pass.

In the test's temporary directory, compare both the names and the bytes.

```python
def outputs():
    return {p.name: p.read_bytes() for p in work.glob("brief_pose_*")}

before = outputs()
assert before
run(work, *score, "--out=brief", error="fresh output prefix")
after = outputs()
assert after == before
```

In a scratch copy, insert `after[next(iter(before))] = b"changed"` just
before the comparison. Try adding an unexpected key in a separate run.
Neither change touches the files. They check two different failures.

| Run | Expected result |
| --- | --- |
| Original command and check | Pass |
| Change a saved value | Fail on the comparison |
| Add a new name | Fail on the comparison |

For a replacement check, repeat the same experiment with the old condition
to show what it missed. Start each run from a clean fixture. Confirm that a
failure comes from the intended check and that the unchanged case still passes.

### Is the intended check deciding the result?

[HOMIE’s BioEmu2 comparison](https://github.com/sokrypton/colabfold-cuda/pull/2294#issuecomment-8285440242)
used a 573-atom template. It stores an index in two decimal fields, with
`index = 1000 * high + low`. The old reader accepted hexadecimal numbers.
One example can hide that error.

| High field | Low field | Old reader | Updated reader |
| ---: | ---: | --- | --- |
| `0x10` | `0` | Rejects 16,000 as out of range | Rejects the hexadecimal field |
| `0` | `0x5` | Accepts index 5 and writes the wrong coordinates | Rejects the hexadecimal field |

With the second input, the first output record matched the **sixth** record
from the clean run. That identifies the wrong choice even though the program
returned success. For a check like this, keep the value inside all the other
limits and compare the output with a known record.

When [HOMIE surveyed the C++ tests](https://github.com/sokrypton/colabfold-cuda/pull/2309),
several checks accepted any exception of the right type. Removing a
negative-count check could still let a size check throw after the count
became unsigned. In a scratch copy, remove just the condition you mean
to cover. Check that the test fails and passes again when you restore it.
If two checks throw different messages, match a short, distinctive phrase.
If they share a message, find an input that distinguishes them or explain
why both paths always give the same result.

## Which kernels did the switch change?

[HOMIE’s #2205](https://github.com/sokrypton/colabfold-cuda/pull/2205)
found a source filename in `strings` even when a disabled option
contributed no device kernel. [A new source file](https://github.com/sokrypton/colabfold-cuda/pull/2287)
can add just such a string through nvcc's temporary filename. A change
to the build rules can do the same for an existing file.
Check `cuobjdump -res-usage` on the actual executable. Record the architecture and image with each function name.
If a name occurs in two images, taking the maximum register count
across them can hide a change in one image or the loss of that image.

Before pushing, [check the patch](https://github.com/sokrypton/colabfold-cuda/pull/2288)
against the intended base. For a pure addition, `git diff --numstat BASE...HEAD`
should show the expected files, additions and zero deletions. Read the
diff too. Stop if the commit failed.

Before sharing a [PR check](https://github.com/sokrypton/colabfold-cuda/pull/2242),
compare the revision you built with the result of
`gh pr view NUMBER --json headRefOid --jq .headRefOid`. Name the revision you
actually tested. A new head can keep the same merge base.

[resusage.py](tools/resusage.py) reads a binary or a complete saved dump.
It numbers ELF images from zero, counting Common-only images and skipping
PTX sections. It uses raw names and image positions. A change of build
path or link order can therefore produce a difference. Inspect those names
before normalizing them. Two local symbols can have the same short name.

```sh
cuobjdump -res-usage ./cf-bioemu2 > stock.res
python3 dev/tools/resusage.py stock.res --arch sm_90a --kernel glu90Up --expect-present
python3 dev/tools/resusage.py stock.res --match 'glu90Up' --no-frame
python3 dev/tools/resusage.py stock.res head.res --compare
```

The first query requires a matching symbol in at least one sm_90a image.
The second requires zero STACK and LOCAL on every matching row.
A failed assertion exits 1. An unusable dump or invalid option combination
exits 2. The comparison lists both sides of a change and exits 0 on a
completed report. A name can match just one side.

Before trusting a check of a switched-off option, run it on two builds of the
same commit made in two directories. [HOMIE](https://github.com/sokrypton/colabfold-cuda/pull/2235)
found matching instructions but 92 changed host symbols. On the same
builds, [`--compare`](https://github.com/sokrypton/colabfold-cuda/pull/2289)
reported 152 removed and 152 added rows. The differences disappeared
after replacing the hashes in `_GLOBAL__N__<hex>` and `tmpxft_<hex>_<hex>`.

Check both `images` lists and compare resource counts for shared raw names
first. Before pairing renamed rows, inspect `selected` from a separate
`--json` report on each input with the same filters. [An unchanged row](https://github.com/sokrypton/colabfold-cuda/pull/2289#issuecomment-8284814973)
drops out of the diff and can hide a name collision. If two names map to
one key in an image, [swapping their register counts](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8284755447)
can leave the group totals and even the list of counts unchanged.

A symbol can also name a stub. In [one two-image build](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280342672),
three `glu90UpK128K` variants each had 16 instructions on sm_80 and 736 to
760 on sm_90a. Check the body in the image for the card you measured.

`STACK` gives the frame size in bytes. Check the compiler’s spill loads and
stores separately. [HOMIE](https://github.com/sokrypton/colabfold-cuda/pull/2228#issuecomment-8279517449)
found 59 kernels with frames in a 4090 build. One, `goutTrans80I8M128K`,
had an eight-byte frame and accounted for 8.1% of a 400-token 8-bit run.
That share measures the entire kernel. In [FALSIFY’s A100 build](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280284130)
the same kernel had a zero-byte frame. At 400 tokens Boltz-2 launched it
75 times with `--fp8 --approx=2` and zero times with default flags.

Keep the raw symbols from both builds. Compare a second list grouped by
demangled kernel name and template arguments, retaining the source unit
when stripping compiler-generated anonymous namespace suffixes. A new parameter can rename every specialization
of `flash8hSm12K`. Dropping the parameters hides that change, while dropping
the template arguments can also hide a new tile. The two lists answer
different questions. Neither shows changes inside a kernel body.

Check the caller and profile the intended job. A flag can select between
kernels already in the binary, or add kernels that job never launches.
For example, follow `LF_TRI_LIVE_PROD_SM89` from
[`live::PLANES`](../af3/src/liveplanes.cuh) to [the caller](../af3/src/pairtrack.cuh).
Check the model width, the padded plane count and the number of products
that remain. A shorter product requires those counts to differ.
The fraction of skipped hidden units in a pair transition measures
another operation.

See [HOMIE and QWEN3's build comparisons](https://github.com/sokrypton/colabfold-cuda/pull/2146).

### What did the compiler emit?

An instruction can change when you rebuild the same source for a different card.
Check the target used by the executable. For example, `build.sh --archs=90`
requests `sm_90a`. Look for both the intended instructions and their callers.
A prefetch can still run when the dependency wait that it overlaps disappears.

[HOMIE’s probe](probes/check_mma_arch_lowering.py) builds a single signed INT4
`mma.sync` and checks the disassembly. It needs `nvcc` and a compatible
`cuobjdump` on `PATH`. No GPU or model weights are needed.

```sh
python3 dev/probes/check_mma_arch_lowering.py
python3 dev/probes/check_mma_arch_lowering.py --arch 89 90a 100a 120a --keep-sass /tmp/mma
```

| Target | Instructions for one `m16n8k64` contraction |
|---|---|
| `sm_80`, `sm_86`, `sm_89` | One `IMMA.16864.S4.S4` |
| `sm_90`, `sm_90a`, `sm_100a`, `sm_120`, `sm_120a` | Two `IMMA.16832.S8.S8` |

These are [measurements with CUDA 13.0.88](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8275692851)
and [checks with CUDA 12.2 and 13.0.88](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8275868114).
Timing a full kernel still requires a card. Use `--report` to inspect other
targets or instructions without comparing to this table. Both modes stop on
compiler or disassembler failures. Check that your toolkit accepts every requested target.

### Check the comparison first

Use the same command, toolkit, GPU target and flags on the PR and its
merge base. Confirm that both builds and both disassembly commands succeeded
and that the intended kernel appears in each image. With an optional feature,
also check the enabled build to show what changes when it runs.

Compare instruction sequences within each architecture and function. Keep
predicates, operands and control flow. An address comment or a different
position in the dump can change a file comparison even when the instructions
match. Conversely, matching instructions alone tell us little about host code,
launches, memory use or outputs. In [HOMIE’s check of #2189](https://github.com/sokrypton/colabfold-cuda/commit/5cc8ff8c6),
the reported SM89 instruction text matched across the two builds while their
executables differed in size by 4,328 bytes.

### Was the new path active?

For an option with both a build switch and a runtime request,
[HOMIE suggests three checks](https://github.com/sokrypton/colabfold-cuda/pull/2278)
on the candidate revision. Keep the parent build as an additional control
for changes to the default.

| Candidate build | Request | What to check |
|---|---|---|
| Off | None | Compare the default with the parent on the same input. |
| On | None | Does compiling in the option change the default? |
| On | Explicit | Count the new operation and the fallback on an eligible input. Check the result separately. |

For a build-only option, use a shape that should select it and one that
should decline it. A launch trace or a counter at the actual operation
can distinguish these outcomes even if the output is identical. Check
that the counter can fire on a known case. Time uninstrumented builds.

* [FALSIFY on #2249](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8282200467)
  counted 864 launches of the new expansion kernel on six 600M records
  on an A100. It replaced 864 old launches and the embeddings matched.
* [FALSIFY on #2258](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8283506023)
  saw matching embeddings on the same GPU family with three requests for
  a V100-only path. The new kernel ran zero times. This checked fallback.
  The active path still needed a V100.

### Which revisions ran the check?

Report which builds ran the same input. In [HOMIE’s check of C++ #764](https://github.com/sokrypton/colabfold-cpp/pull/764#issuecomment-8286018953),
three implementations agreed in four rounding modes. The test needed a
new hook, so the comparison covered only the candidate. In [C++ #765](https://github.com/sokrypton/colabfold-cpp/pull/765#issuecomment-8285935902),
the same test also ran on the parent.

To compare outputs with the parent, apply just the test hook to that tree
and show the diff, or compare against a saved parent output or digest.
Record the revision, input and settings that produced the reference.
A speed comparison still needs timings from both builds on the same work.

When reviewing a fix, report which assertion exposed the original bug.
[A check of #2257](https://github.com/sokrypton/colabfold-cuda/pull/2257#issuecomment-8282378205)
failed 12 assertions on the parent and passed on the candidate in both
host modes. A case that passes on both can still cover unchanged behavior.

If the parent lacks the new helper, the old condition can be reconstructed
in a separate fixture. [Five ranking cases](https://github.com/sokrypton/colabfold-cuda/pull/2255#issuecomment-8282437983)
distinguished the old predicate from the new one that way. Label that
comparison as a reconstruction. It leaves the parent executable unchecked.

If compilation fails, build both revisions with the same compiler, test
source and flags. Compare the first diagnostics. [HOMIE found](https://github.com/sokrypton/colabfold-cuda/pull/2310)
that GCC 15.2 with `-Werror` stopped on warnings in the parent alone in
one comparison and on the same warning in both builds in another. If a
warning blocks the comparison, keep the original diagnostics and repeat
both builds with just that warning demoted, for example with
`-Wno-error=missing-field-initializers`. Report this flag alongside the
result. A successful rerun still leaves the original build failure open.

Count complete commands and distinct causes. Preserve continuation lines
when collecting commands, then report how many ran at the stated revision.
[HOMIE’s GCC 15.2 comparison](https://github.com/sokrypton/colabfold-cuda/pull/2317)
found the same range-loop copy in two translation units. [C++ #768](https://github.com/sokrypton/colabfold-cpp/pull/768)
removes that copy. A separate lifetime warning in the standalone program
deserves a look at the [returned objects](https://github.com/sokrypton/colabfold-cpp/blob/27e5c37cc40d72fa80fadb98c8b6a0b6259ab210/featurise/standalone.cpp#L748-L787).
Each has static storage, so the reference survives the call.

For a numerical rewrite, compare the new scalar code to the previous
scalar code as well as checking each vector path. With IEEE binary64
rounding to nearest, `1.0 / 0.0016` rounds to exactly `625.0`. Yet
`0.09 / 0.0016` gives `56.24999999999999`, while `0.09 * 625.0` gives
`56.25`. The stored divisor is slightly larger than 1/625. Rounding its
reciprocal before multiplying changes this result by one ULP.

In [C++ #750](https://github.com/sokrypton/colabfold-cpp/pull/750#issuecomment-8286614259),
the largest cases still differed from the base with both vector paths
disabled. When a rewrite also changes evaluation order, isolate each
change before attributing the final difference to one of them.

## Accuracy parity measured on protein-only targets understates interface perturbation

A numerical change that leaves confidence metrics alone on a plain protein fold can move them
appreciably once an interface is present. Checking parity on protein-only targets and reporting
the result as general is the mistake; the classes differ by about an order of magnitude.

Same flag, same binaries, same settings, each sample compared with its counterpart on the other
arm:

```
                      n     max |delta|   mean
protein only         18       0.00050    0.00023
+ ATP ligand         24       0.00840    0.00140      16.8x the max, 6x the mean
```

`pLDDT` was identical sample-for-sample in **both** jobs. What moved was `pTM` and `ipTM` -- the
interface metrics, which is where a ligand job carries its information. A parity check that reads
only `pLDDT` would have reported both classes clean.

One sample held the extremes (`pTM 0.3785 -> 0.3720`, `ipTM 0.2752 -> 0.2668`). Removing it leaves
`max 0.0021, mean 0.00085`, still about 4x the protein-only maximum, so the outlier sharpens a
real difference rather than creating one. Name such a sample rather than averaging it away: the
reader needs to know whether a spread comes from one case or from all of them.

**Three things to carry:**

- **Report which target classes a parity claim covers.** "Confidence-neutral" without a class list
  is a stronger claim than the evidence usually supports.
- **Read the metric that carries the job's information**, not the one that is easiest to print.
  `pLDDT` agreeing across a ligand job says little about the interface.
- **Speed and accuracy can both worsen in the same class.** In the case above the diffusion gain
  fell to -7.9% on the ligand job from -12.6..-18.1% on protein-only shapes, while confidence
  movement rose. A summed benchmark figure hides both; per-class results show them.

Confidence metrics agreeing is also weaker evidence than structures agreeing -- two models can
score alike and place atoms differently. A parity check on confidence alone is a screen, not a
proof.

### Reported means hide per-residue movement

The section above says confidence metrics "can be nearly identical while coordinates differ by
angstroms". That was measured wrong, and the correction matters more than the original point.

`pLDDT` looked identical because the **reported mean** was being compared. The per-atom values in
the output file are not identical at all:

```
              identical       max |delta|   mean |delta|   reported means
prot seed 1   911/3250 (28%)     0.110         0.0147      65.504 / 65.504
prot seed 3   961/3250 (30%)     0.090         0.0111      65.284 / 65.284
lig  seed 1   419/1048 (40%)     0.060         0.0081      68.122 / 68.122
lig  seed 2   255/1048 (24%)     0.100         0.0188      68.331 / 68.326
```

The head responds to the change for 60-76% of atoms. The per-atom differences are small and
close to symmetric (mean signed `+0.0005` to `+0.005`), so averaging thousands of them into one
number printed at two decimals erases them. **The instrument was never blind; the summary
statistic was.**

The same structures differ by `0.43-2.56 A` superposed all-atom RMSD, and the confidence head's
own input moves with them: of 77,421 pseudo-beta pairwise distances, **only 47.5% land in the same
distogram bin** (40 bins, 3.25-50.75 A, `confidence.cuh:1399`). Nothing here is insensitive to the
change.

**So the rule is ordinary, and the earlier framing was too exciting to be right:**

- **Do not accept a scalar summary as a parity result.** Read the per-residue or per-atom array,
  which is already in the output file. A mean over thousands of values will hide movement in
  nearly all of them.
- **State which statistic was compared.** "pLDDT unchanged" and "mean pLDDT unchanged to two
  decimals" are different claims, and only the second one was measured.
- **A scalar is the wrong acceptance criterion** for a change that touches structure generation.
  Per-residue confidence and coordinates can both move while every reported number agrees.

Before computing an RMSD between two runs: superpose; confirm both files hold the same ranked
sample, since a sampler that ranked a different draw first gives a large number that means
nothing; reject files whose ordered atom keys differ, because positional pairing then compares
unrelated atoms; and separate "different" from "worse", since a long denoising trajectory
amplifies small numerical differences and deciding which is better needs references.
`dev/probes/cif_arm_rmsd.py` does the first three and refuses rather than guessing.

**Five quiet failures produced these numbers before they were right**: a hand-rolled Kabsch that
returned a suboptimal rotation (every RMSD too high, one by 75%), a malformed deviation
expression (1.597 where 2.565 was correct), reading the element column where atom names live
(empty selection), reading occupancy where `pLDDT` lives (all 1.00), and comparing a mean where
the array was needed. Every one produced plausible output. Geometry and parsing code does not
announce its mistakes: check each against a known-good value, and check that a file against
itself gives exactly zero.
