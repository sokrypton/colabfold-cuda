# Working on colabfold-cuda

The native CUDA ports, split out of LocalFold (2026-11-10) with their history. Each port's README is its user
reference and `dev/<port>.md` its development notes (what was measured, tried and not taken); this file is how to
work here and the traps that cost time more than once.

## The rules of this repository

- **One binary a model, at the top:** `bash build.sh` writes `./cf-af3`, `./cf-af2`, `./cf-ef2`, `./cf-bioemu2`,
  `./cf-rfd4p`, `./cf-msap`. A folder holds a port's source, its `gate.py` and its README; its development notes
  are `dev/<port>.md`.
- **No JavaScript; Python only for gates and tools.** The JavaScript a port is compared against is LocalFold's
  (`tools/native-ref/`, `npm run test:featurise` there, and RFD4-Proteina's byte-for-byte gate on its
  `opus-55-opt`); `rfd4p/gate.py` here folds RFD4-Proteina natively.
- **`cpp/` is sokrypton/colabfold-cpp (public), a git SUBMODULE here and in colabfold-metal** - the featurisers, the
  weight fetcher, the host headers; one copy (a subtree on 2026-12-04, a submodule since). Clone with `--recursive`, or
  `git submodule update --init`; `build.sh` refuses an empty `cpp/`. To change it: commit INSIDE `cpp/` (a branch, not
  the detached HEAD), `dev/check_cpp.sh push`, commit the pin here, then `dev/check_cpp.sh pull` and commit the pin in
  colabfold-metal. `dev/check_cpp.sh` alone fails unless `cpp/` is checked out at the pinned commit, clean, and that commit is
  colabfold-cpp's main - run it before pushing. A Colab tarball is `git ls-files --recurse-submodules | tar -cf - -T -`.
- **`omm/openmm-opt` is gelnesr/openmm-opt, a git SUBMODULE** - omm's engine (`src/`) and its OpenMM plugin; `omm/src/md.cu`
  and `nbtest.cu` build against it. Change it there, then commit the new pin here. `omm/relax/` does not use it.
- **Still shared by hand, byte for byte:** `af2/gate.py` (whose header differs on the Metal side), `ef2/gate.py`,
  `rfd4p/gate.py`, `af3/score.py`, `af3/bonds.py`, `served.py` and `gate_baseline.py`, which Metal runs as they are -
  a change to one is made in both repositories (`diff` them before committing).
- **The featuriser's tables are colabfold-cpp's:** `cpp/featurise/tables.inc` and `dialects.inc` are edited there
  (`featurise/check_dialects.py` holds the dialects to af3-any-model's `model_config.py`), `crosslinkers.inc` is
  generated there from af3-any-model (`featurise/gen_crosslinkers.py`). Nothing downstream writes them: LocalFold's
  `tools/check-native-tables.mjs` holds the web's copies to `featurise dump-tables` (cpp/README.md).
- **Weights:** `~/.cache/localfold`, or `--weights-dir`, for every binary and both backends.
- **A change is gated here, then LocalFold bumps its `cuda/` pin** and runs `npm run test:native`,
  `test:featurise` and `test:standalone` against it.

## Gates

`python3 <port>/gate.py` for af3, af2, ef2 and bioemu2: every case against its crystal and this A100's baseline,
and every case again on one resident server (`served`). `python3 rfd4p/gate.py`: forty RFD4-Proteina jobs from the
published int8 bundle (`--weights=`, else `~/.cache/localfold/model-rfd4p-int8`), each a chain that keeps its motif and
holds its signature, and twenty-three refusals. `bash grad/run_gates.sh` for training (hours).
`--write` re-records a baseline after a deliberate change - only then.

## The traps that repeat

🔴 **A RESIDENT SERVER IS NOT A FRESH PROCESS, AND EVERY <port>/gate.py FOLDS IN A FRESH PROCESS.** Three bugs of one
class in a week, all invisible to per-process gates: AF2 holding an emitted LayerNorm in a SHARED scratch slot across
the pair stack (argon-ptx), BioEmu2 recognising its cached step conditioning by the buffer's ADDRESS (bed641ad: the
next job is recomputed into the same address), and "All 5"'s first job (191197b3). Never key a cross-job cache on an
address; forget it at the start of a job. `npm run test:native` folds a job AGAIN on a warm server after other jobs
(AF3, AF2, ESMFold2, BioEmu2) and requires the same structure - add such a case with any new resident state.

🔴 **INLINE PTX IS AN ARCHITECTURE CLAIM, AND THIS MACHINE ONLY EVER COMPILES sm_80.** argon-ptx's conversion helpers
(`cvt.rn.f16x2.f32`, `max.f16x2`: sm_80 instructions) broke the T4 build of every port while every gate here passed.
Guard each instruction by `__CUDA_ARCH__` with a fallback, and run `npm run test:t4-build`.

🔴 **A HAND KERNEL'S WIN IS ONE CARD'S.** argon-ptx's tensor-core GEMM beat cuBLASLt on the A10 it was tuned on and lost
to it on this A100 (51-55% of the tensor pipe against 75-78%). A/B a hand kernel against the library on each card it
will run on, and keep the library where it wins (dev/af2.md, "What hand-written PTX taught").


🔴 **AND COLAB COMPILES THE NATIVE PORTS WITH CUDA 13; THIS BOX HAS 12.2.** A construct one accepts the other can
misread without a word: an `else` followed directly by `#pragma unroll` compiled cleanly here and, built on a Colab
T4, made an ablation arm read 6.8x faster than the kernel - past the T4's peak - until it was braced (dev/af3.md,
the T4 research). Brace every `if constexpr`/`else` body that a pragma opens, compile for sm_75 here before
a T4 round, and treat a number past the hardware's peak as a broken measurement, never a discovery. 🔴 **AND IT
BREAKS THE OTHER WAY TOO**: a braceless `if constexpr (WQ == 1)` over a `for` in `gridOutK` was compiled by THIS box's
12.2 as though the NEXT loop were inside it as well, so the T4 path rehearsed here (`--emulate-cc=75`, since removed) never
loaded its input tile and the confidence head's pTM came out NaN - while CUDA 13 on the T4 was exact. A printf in the
loop made it go away, which is the tell of a miscompile rather than a race.
