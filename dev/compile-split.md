# How the CUDA build is split

The compiler used to finish most of the small files and then spend minutes on one driver.
A single kernel definition in an included header can expand into hundreds of compiled versions.
We separated a few components behind small interfaces and divided the remaining expensive
definitions across six to twelve numbered workers. Each program still produces one executable.

## Follow a kernel from source to object

Start with [`fusedtransition.cuh`](../af3/src/fusedtransition.cuh). Two functions in that file
illustrate why ownership is per definition. `fusedTransitionK` belongs to worker 2 and
`fusedTransitionSK` to worker 1. The callers still use the same names and template arguments.

```text
af3.cu                         LF_KSHARD=0    main and host dispatch, no kernels
kshard1_tu.cu  includes af3.cu LF_KSHARD=1    fusedTransitionSK and other kernels
kshard2_tu.cu  includes af3.cu LF_KSHARD=2    fusedTransitionK and other kernels
kshard3_tu.cu  includes af3.cu LF_KSHARD=3    bodies guarded by LF_OWN(3)
kshard4_tu.cu  includes af3.cu LF_KSHARD=4    bodies guarded by LF_OWN(4)
kshard5_tu.cu  includes af3.cu LF_KSHARD=5    bodies guarded by LF_OWN(5)
kshard6_tu.cu  includes af3.cu LF_KSHARD=6    bodies guarded by LF_OWN(0)
kshard7_tu.cu  LF_DIFF_OWNER=1                diffusion and sampler kernels
kshard8_tu.cu  LF_OFOLD_SHARD=8               OFold group 0, pair fusion and diffusion AdaLN
kshard9_tu.cu  LF_OFOLD_SHARD=9               OFold dense linear and mixture of experts
kshard10_tu.cu LF_DIFF_TC_OWNER=1             Tensor Core and auxiliary diffusion kernels
kshard11_tu.cu includes af3.cu LF_KSHARD=11   triIn256K and other kernels
kshard12_tu.cu includes af3.cu LF_KSHARD=12   flashGridHalf and other kernels
```

[Worker 2](../af3/src/kshard2_tu.cu) sets its number before including the driver.
[`kshard.h`](../af3/src/kshard.h) makes `LF_OWN(2)` true there. The other workers and the driver
see the same signature followed by a semicolon. A consumer that leaves `LF_KSHARD` undefined
gets every guarded body, so it can still include the header on its own.

```cpp
template <int C>
__global__ void example(float* output)
#if LF_OWN(2)
{
    // Kernel body.
}
#else
;
#endif
```

Each program has a driver, numbered workers and separate implementation files.
Count only the numbered `kshardN_tu.cu` files in the middle column.

| Driver | Workers | Where `LF_OWN(0)` compiles |
| --- | ---: | --- |
| [AF3](../af3/src/af3.cu) | 12 | Worker 6 |
| [AF2](../af2/src/af2.cu) | 8 | Worker 6 |
| [MSAP](../msap/src/msap.cu) | 6 | Worker 6 |
| [BioEmu-2](../bioemu2/src/bioemu2.cu), [RFD4-Proteina](../rfd4p/src/rfd4p.cu) | 6 | Worker 6 |
| [ESMFold2](../ef2/src/ef2.cu) | 8 | Worker 6 |
| [PLM](../plm/src/plm.cu) | 6 | Worker 6 |

All seven drivers define `LF_ZERO_PART` as 6. Their device passes are empty.
Their host passes still launch kernels. PLM's [SAE worker](../plm/src/sae_tu.cu)
owns the four SAE kernels and CUB's segmented sort. It is separate from the
six numbered PLM workers. ESMFold2 also defines `LF_MORE_PARTS`, so
`LF_OWN2(n, m)` selects worker `m` there and owner `n` elsewhere.

`LF_OWN3(n, ef2, af3)` lets ESMFold2 and AF3 choose different workers while other
drivers keep `LF_OWN(n)`. For example, [gridIn16Gemm80K](../af3/src/grid80.cuh)
uses `LF_OWN3(2, 6, 5)`. ESMFold2 assigns it to worker 6 and AF3 assigns it to
worker 5. Other drivers that include this kernel assign it to worker 2.
`LF_OWN_AF2(n, m)` and `LF_OWN_AF3(n, m)` change the worker for one program.
The [ownership header](../af3/src/kshard.h) defines these selectors.

The driver still has `LF_KSHARD == 0` when its host code compiles. A raw test of that
number misses the remapping. For example, RFD4-Proteina translates the numbers around
the include of `cpp/rfd4p/src/generate.cuh`, which still uses the original numbering.

For example, the AF2 workers include `af2.cu` and inherit the driver's thread-local settings.
A kernel may emit different versions, or none, in a particular program. In PLM and MSAP,
only the driver defines `main`. Workers see the same calls inside a file-local `partMain`.
It gives the compiler the template arguments without adding a second entry point.

To see the current assignments from the repository root, read the signature above each match.

```sh
git grep -n -E -B 6 '^#if LF_OWN\([1-5]\)' -- af3/src/fusedtransition.cuh
git grep -n -E '^#if (LF_OWN([23]?\(|_AF[23](\(|_GRID)|_DIFF)|LF_OFOLD_OWN\()' -- af3/src af2/src ef2/src bioemu2/src rfd4p/src plm/src msap/src
```

**Give each new kernel in a shared header an owner.** Preserve the signature and template
arguments on both sides of the guard. Keep a kernel with the code that writes its device state.
Use `LF_OWN_DIFF` for AF3 diffusion state. Keep the definition and declaration of an empty
probe consistent with `LF_PROBE`. Run both source checks from the root.

```sh
python3 dev/check_kshard.py
python3 dev/check_host_drivers.py
```

The [ownership check](check_kshard.py) follows local includes from all seven drivers
and reports source locations that appear to lack an owner. The [host check](check_host_drivers.py)
uses a C++ preprocessor and CUDA headers to look for kernel bodies in files with empty
device passes. A host stub can link even when the device code is absent. This happened
when ESMFold2 kept `rigidAlignPolarK` in its driver. A successful link alone cannot catch it.

Also compare the compiled kernel inventory and check device symbols. For example,
[AF2's template code](../af2/src/templates.cuh) keeps the `CHI_*` constants and all three
`cudaGetSymbolAddress` helpers together in worker 6. The driver calls the helpers to get
live pointers. Neither source check establishes that a pointer belongs to the right object.

## How a worker gets its template arguments

For a worker such as [AF3 part 1](../af3/src/kshard1_tu.cu), the include at the
bottom supplies [explicit instantiations](../af3/src/kshard_forms/1.inc).
The ownership guards still select the definitions. The list tells the compiler
which template arguments to use. Ordinary kernels need no list entry.

[The build](../build.sh) prepares a source tree for kernel workers with
[host_cut.py](host_cut.py). In that copy, a host function such as
`inline void f(int x) { work(x); }` can become `inline void f(int x);`.
Line numbers stay the same. Device functions, kernel bodies and definitions
needed for compile-time evaluation stay in the copy. Incremental builds keep
the regular and wide copies under `.kcut/v1` and `.kcut/v1w` respectively.

For incremental and `fastcc` builds, [device_cut.py](device_cut.py) also prepares
a copy for eligible host drivers, omitting device definitions. A kernel-only
edit can then leave the host object unchanged. This also applies to the
[OFold driver](../af3/src/ofold_driver_tu.cu). Worker 8 compiles its device
definitions from the original headers.

### Regular and wide AF3 builds

The regular build keeps the output heads in `af3.cu`. A wide build moves their
host code to [heads_driver_tu.cu](../af3/src/heads_driver_tu.cu) and can divide
the template lists of workers 1–6 into two jobs each. The owner numbers and
list filenames stay the same. Workers 7–12 stay whole.

The automatic choice requires at least 20 compiler jobs, a 28 GiB build
memory budget and a target set that can omit Hopper attention. Set
`LF_BUILD_WIDE=0` or `LF_BUILD_WIDE=1` in the environment for a controlled
comparison. More parallel jobs can cost more compiler CPU time. Check both
the elapsed time and the available memory on the build host.

### When adding a kernel or changing its arguments

1. Edit the original header and its callers. Keep the existing ownership rules.
2. Build the full version of the worker with the same architecture and feature
   flags used to reproduce the change. Use `--incremental` to keep the object.
3. Check the list against that **full** object. Checking only an object built
   from the list itself can miss exactly the forms you just added.
4. Regenerate the affected list, inspect the diff and compare the normal
   build with the full build. Put the list change in the same PR.

Use the regular layout to compare one full object to one short object. For AF3
worker 2 on an A100, run these commands from the repository root.

```sh
LF_BUILD_WIDE=0 bash build.sh af3 --archs=80 --incremental --define=LF_KSHARD_EXPLICIT=0
python3 dev/gen_kshard_forms.py --check af3 2 cf-af3.kshard2_tu.o
```

A difference gives exit status 1. To update the list and check the new build,
keep a copy of the full object before compiling again.

```sh
tmp=$(mktemp -d)
cp cf-af3.kshard2_tu.o "$tmp/full.o"
python3 dev/gen_kshard_forms.py af3 2 "$tmp/full.o"
git diff -- af3/src/kshard_forms/2.inc
LF_BUILD_WIDE=0 bash build.sh af3 --archs=80 --incremental
python3 dev/fastcc/kernels.py --by-cubin "$tmp/full.o" cf-af3.kshard2_tu.o
```

For **AF2 parts 7 and 8**, check or refresh both lists with the same full
`cf-af2.kshard7_tu.o`. In a full build part 7 contains all the grid input
kernels and part 8 is empty. The generator divides the grid input kernels
between the two lists for explicit builds. Compare the full part 7 with the
union of the two explicit parts.

[The generator](gen_kshard_forms.py) uses `cuobjdump` and `c++filt`, then reads
source declarations to recover `__grid_constant__`. Check any compiler retry in
the build log before interpreting an equal comparison. Both objects could
otherwise be full builds. A changed model path also needs a runtime check.
If the header is shared by AF3 and AF2, compare the standalone AF2 program as
well as the joint build. In [Batch 71](../FASTER.md#batch-71), an early build
omitted 16 Hopper kernels needed by standalone 8-bit ColabFold. After restoring
them, all 330 ColabFold comparisons matched across three models.

### How a contributor can keep building

A failed short compile retries that worker from the original sources with
`LF_KSHARD_EXPLICIT=0`. An unresolved template at link time can identify
one or more workers by name. A new template family can require a full pass
over the remaining short workers. The build retries the link once. A failed
full build still reports an error. Use `--define=LF_KSHARD_EXPLICIT=0` to
select the full path directly. The full path also covers a missing Python
interpreter.

Builds that include an `sm_7x` target use the short workers too.
`LF_BUILD_SHORT_SM7X=0` in the environment gives them the full path. A worker that
falls back is then compiled at host `-O0`, like every worker of the full path in such
a build. Regenerate a list from a full object for `sm_80` or later: a full `sm_7x`
object lacks the forms whose launches that device pass skips.

### First AF3 measurements

The initial `sm_80` comparison ran three or four compiler jobs concurrently on
one machine. All 1,742 kernel entries matched in machine code. These are
elapsed seconds per worker, with overlap between workers.

| AF3 worker | Kernel entries | Full (s) | List and host cut (s) |
| ---: | ---: | ---: | ---: |
| 1 | 238 | 141 | 101 |
| 2 | 113 | 104 | 63 |
| 3 | 176 | 122 | 82 |
| 4 | 176 | 146 | about 100 |
| 5 | 268 | 117 | 77 |
| 6 | 771 | 135 | 96 |

## Leave host-only code out of kernel workers

The [ESMFold2 driver](../ef2/src/ef2.cu) reads model weights using [walks.inc](../ef2/src/walks.inc)
and [small_walk.cuh](../ef2/src/small_walk.cuh) and compiles the full
[rescoring code](../ef2/src/rescore.cuh). With `LF_KSHARD_EXPLICIT=1`, the workers get their
template arguments from [per-worker lists](../ef2/src/kshard_forms) and see declarations
for both groups of host functions controlled by [host_once.h](../ef2/src/host_once.h).
When the build falls back to `LF_KSHARD_EXPLICIT=0`, workers keep the inline
definitions and use the calls in `foldInput` to instantiate kernels.
The weight-walk placeholders are file-local so the linker cannot select them in place
of the driver's implementation.

In the original `sm_90a` measurement, omitting host-only code reduced compiler time
for a worker with no assigned kernels from 73 seconds to 52 seconds.
To apply the pattern elsewhere, first check that no worker can call the omitted
code at runtime and that it supplies no device definitions.

## Components with their own source files

| Component | What moved | What the caller keeps |
| --- | --- | --- |
| OFold | [`ofold_driver_tu.cu`](../af3/src/ofold_driver_tu.cu) includes the model and owns its precision setup. | AF3's diffusion unit owns the sampler and its callbacks. [`ofold_driver.h`](../af3/src/ofold_driver.h) connects them. |
| Sampler support | [`sampler_options.h`](../af3/src/sampler_options.h), [`sampler_shared.cuh`](../af3/src/sampler_shared.cuh) and [`sampler_pdb.cuh`](../af3/src/sampler_pdb.cuh) give both units the helpers they need. | AF3 parses the process flags. OFold saves the explicit `--no-fp8` choice before deriving its effective precision. |
| ESMFold2 host functions | [Trunk driver](../ef2/src/trunk_driver_tu.cu) owns the `LF_ONCE_EF2T` functions. [Heads driver](../ef2/src/heads_driver_tu.cu) owns the `LF_ONCE_EF2H` functions, including the MSA encoder, sampler and confidence writer. | [Main driver](../ef2/src/ef2.cu) sees declarations for both groups. Standalone consumers without `LF_EF2_MAIN_TU` keep inline definitions. |
| ESMFold2 Hopper projections | [Part 1](../ef2/src/ef2gemm90_tu.cu) defines the QKV and output wrappers and `ef2gemm90::project`. [Part 2](../ef2/src/ef2gemm90_b_tu.cu) defines `ef2gemm90::launchF16ZeroY192`. [`tma_encoder.cuh`](../af3/src/tma_encoder.cuh) supplies tensor-map support. | [`diffusion.cuh`](../ef2/src/diffusion.cuh) uses the small [interface](../ef2/src/ef2gemm90.h) when linked and the implementation for standalone consumers. |
| AF3 input | [`bundle_driver_tu.cu`](../af3/src/bundle_driver_tu.cu) compiles the model weight walk. | [`bundle_driver.h`](../af3/src/bundle_driver.h) exposes it to the driver. |
| AF3 pair track | [`pair_driver_tu.cu`](../af3/src/pair_driver_tu.cu) compiles the pair track without the MSA and template stacks. | The trunk keeps the calls. Both files include the declarations through `pairtrack.cuh`. |
| AF3 trunk | [`trunk_driver_tu.cu`](../af3/src/trunk_driver_tu.cu) instantiates six host functions for `half` and `float`. Its device pass is empty. | [`trunk_driver.h`](../af3/src/trunk_driver.h) supplies `extern template` declarations to callers. Kernel ownership stays with the workers. |
| AF3 diffusion | [`diffusion_driver_tu.cu`](../af3/src/diffusion_driver_tu.cu) owns the diffusion and sampler implementations. | [`diffusion_driver.h`](../af3/src/diffusion_driver.h) exposes the calls to AF3. The driver still uses [`sampler_io.cuh`](../af3/src/sampler_io.cuh) for input and output. |
| Hopper attention | AF3 and AF2 link the `af3/src/flash90*.cu` objects. | AF2 checks whether it can reuse a matching AF3 object with its `LF_TLS=thread_local` setting. |

[`build.sh`](../build.sh) queues the workers early so the long compilations overlap.
The driver and the workers use host `-O1`. There g++ drops the host functions that nothing in a
worker calls, which `-O0` compiles: 21 s for 56 in one AF3 worker, and an object of 10 MB for 48.
In builds that include a card before `sm_80` the full workers keep `-O0`, because the driver names launchers
of kernels that have no code on those cards.
A short worker names its kernels one by one, so it stays at `-O1` there too.
Worker objects go last at link time so the optimized
objects can supply shared weak host functions. CUDA 13 defaults to local template launch stubs.
The driver and its workers use `--static-global-template-stub=false` so a launch can resolve
across objects. See [the NVCC documentation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#static-global-template-stub).

### When a target can skip Hopper attention

With no `sm_90` or `compute_90` in the requested images, `build.sh` can omit Hopper-only
attention files. It keeps all of them if `NVCC_PREPEND_FLAGS` or `NVCC_APPEND_FLAGS`
could add an image. Both [the dispatcher](../af3/src/flash90_4x4_8_tu.cu) and
[the hot unit](../af3/src/flash90_4x4_8_hot_tu.cu) must still build. The second file defines
a selector used on Blackwell. [The build test](test_build_share.sh) checks the file lists
and defines. A real link and a device comparison cover the implementations.

Standalone AF2 and joint AF3 + AF2 builds differ. The default standalone build defines
`LF_AF2_ONLY=1` for the driver and every numbered worker. Check both configurations
after a guard change.

### Follow the AF3 sampler offsets

[Worker 7](../af3/src/kshard7_tu.cu) sets `LF_DIFF_OWNER=1` before including
[the diffusion driver](../af3/src/diffusion_driver_tu.cu). That makes `LF_OWN_DIFF`
true for the kernels that read `LF_DT_OFF`. Keep the offsets, their writers and
the readers together. Worker 7 also supplies `rigidAlignK` for the sampler.

The separate host compilation of the diffusion driver sets `LF_KSHARD=-1` and
`LF_DIFF_OWNER=0`. The main AF3 driver and workers 1–6 also set `LF_DIFF_OWNER=0`.
In a program with numbered workers that leaves `LF_DIFF_OWNER` undefined,
`LF_OWN_DIFF` follows `LF_OWN(0)`.

### Follow an OFold kernel

[Worker 8](../af3/src/kshard8_tu.cu) and [worker 9](../af3/src/kshard9_tu.cu)
both set `LF_KSHARD=-1`. The [OFold selector](../af3/src/ofold_moe_flags.h)
uses `LF_OFOLD_SHARD` instead. Each worker includes
[ofold_driver_tu.cu](../af3/src/ofold_driver_tu.cu) with its own number.
That file sets `LF_OFOLD_ZERO_PART=8`, so worker 8 compiles the bodies under
`LF_OFOLD_OWN(0)` alongside its own. Worker 9 keeps the linear and mixture
of experts kernels.

For example, [nfpK](../af3/src/ofold_net3.cuh) still has the group 0 guard.
Look for its device code in worker 8. The driver keeps `LF_OFOLD_SHARD=0`
and owns the host entry point and precision setup. An independent consumer
without a shard selector still sees all three sets of bodies.

### Cold builds with 16 CPUs

Cold builds without the object cache on 16 CPUs, batch 58 against batch 59, each pair in one container. Wall time, and the compilers' CPU time for the `.cu` files.

| Program | Card | Batch 58 | Batch 59 | Wall time | CPU time |
|---|---|---|---|---|---|
| ColabFold | `sm_80` | 121 s | 80 s | −34% | 641 to 515 s |
| ColabFold | `sm_90a` | 220 s | 173 s | −21% | 2,816 to 1,982 s |
| AF3 | `sm_120` | 143 s | 116 s | −19% | 2,279 to 1,858 s |
| AF3 | `sm_80` | 137 s | 123 s | −10% | 1,540 to 1,286 s |
| AF3 | `sm_89` | 147 s | 132 s | −10% | 1,737 to 1,485 s |
| AF3 | `sm_90a` | 385 s | 293 s | −24% | 5,870 to 4,330 s |
| ESMFold2 | `sm_90a` | 143 s | 130 s | −9% | 1,579 to 1,507 s |
| BioEmu-2 | `sm_90a` | 133 s | 82 s | −38% | 724 to 598 s |
| MSA Pairformer | `sm_90a` | 141 s | 127 s | −10% | 940 to 852 s |
| Language models | `sm_90a` | 93 s | 86 s | −8% | 441 to 399 s |
| RFD4-Proteina | `sm_80` | 109 s | 75 s | −31% | 432 to 419 s |
| RFD4-Proteina | `sm_90a` | 167 s | 155 s | −7% | 1,163 to 1,063 s |

Containers differ by up to half in CPU time, so compare within a row only. What remains in the
kernel parts is the compilation of kernels that are used.

### When AF2 can reuse an AF3 object

In a joint, non-incremental build, AF3 starts first and keeps eligible `flash90*.cu`
objects in the build's private directory. AF2 compares the architecture, compiler
split settings and math mode, then compares the preprocessed source with and without
its thread-local override. A difference or a missing object makes AF2 compile its
own copy. AF2 can finish independently even if the AF3 build fails.

Setting `NVCC_CCBIN`, or supplying `NVCC_PREPEND_FLAGS` or `NVCC_APPEND_FLAGS`,
disables this sharing. For example, the same relative options filename can resolve
to different code generation flags in the two program directories. Incremental builds
continue to use each program's own object cache.

## C++ input processing and startup

The command-line featuriser and the CUDA programs link the same `cpp/featurise/standalone.o`.
The build compiles five C++ files concurrently and combines them with a relocatable link.
`tool_main.cpp` supplies the command-line entry point.

| Part | Source in `cpp/featurise/` | Main work |
| --- | --- | --- |
| 0 | `standalone_tools.cpp` | Runner and command-line implementation |
| 1 | `standalone_part1.cpp` | AF3 export |
| 2 | `standalone_part2.cpp` | BioEmu-2, ESMFold2 and InChI conversion |
| 3 | `standalone_part3.cpp` | Job input, protein and chemical features, OFold export and conformer tables |
| 4 | `standalone_part4.cpp` | AF2 export, templates, pairing, bonds and output assembly |

In `feat_parts.h`, `LF_PART_FN(n)` sets the linkage and `LF_PART_HAS(n)` selects the body.
Keep them on the same number. The unsplit case leaves the functions inline. Check for
file-local state before moving a function. If you change the C++ layout, compare the tool's
output files and at least one call through a CUDA program.

The partial link reads only this build's private directory. An interrupted build may
have left obsolete part objects beside `standalone.o`.

A single CPU and memory budget covers all the compilation jobs in one build. The automatic
limit accounts for available RAM and cgroups. `--jobs=N` overrides both limits with a fixed
number of jobs. AF3 also tries to load code for the workers while reading weights.
Use `--define=LF_KSHARD_PRELOAD=0` for a comparison with loading on first use. Keep the
loader declarations visible in all parts. In a comparison of nine fresh processes per
arm on H100 at 400 tokens, early loading showed no clear wall-time gain. OpenBind-0
took 1,348 ms with it and 1,278 ms without. Protenix-2 took 1,589 and 1,569 ms.
Time fresh and repeated processes separately.

## Name the two sides of a new split

Use `*_tu.cu` for a separately compiled implementation. For new code the two role markers
are local to the sources that need them. A test using `defined` treats a definition of zero
as present. Leave inactive markers undefined, including on the compiler command line.

| Context | Marker | Header supplies |
| --- | --- | --- |
| Implementation | `LF_<FAMILY>_TU` | Definitions owned by this file |
| Linked caller | `LF_<FAMILY>_TU_SPLIT` | Declarations for the external calls |
| Standalone consumer | Neither | Complete local implementation |

A shared header should diagnose both markers being present for the same family.
Earlier splits sometimes use a group marker. AF2's `LF_PAIR90_TU_SPLIT`, for example, also
controls the caller path in [`tout90.cuh`](../af3/src/tout90.cuh). Check which side each
marker selects before moving a guard between branches. `LF_KSHARD` is a separate numeric
selector, where zero explicitly selects the driver.

## Before moving another definition

1. **Choose the boundary.** Use measured compile time and the expanded kernel list for each
   target. A private implementation behind a small header can also reduce rebuilds.
   Check the actual include chain. A shared header can still rebuild several workers.
2. **Preserve the declaration.** Keep qualifiers, default arguments and alternative signatures
   visible in every compilation. Move a macro used outside a guarded body to a shared location.
   Give exported host helpers one owner. For example, the other attention units call
   `fl90::failLong4xDomain` in the driver.
3. **Check device state.** The sampler writes two step offsets in `LF_DT_OFF`. A separately
   compiled kernel can read a private copy even when its instructions match exactly.
   Keep those readers with the writers or pass the live address explicitly. Exercise different
   nonzero offsets and distinguishable data at step zero and the selected step.
4. **Check the final executable.** Compare launch symbols, device entries and machine code.
   Compare outputs on matched inputs and seeds, including graph replay, a long input and a
   second job in the same process. If a result changes, reproduce it on the same seed first.
   Additional paired seeds help separate a systematic shift from run-to-run variation.
5. **Measure the edit loop.** Match the toolchain, CPU and memory limits, targets and flags.
   Time a clean build through link, two unchanged [incremental builds](README.md#building-quickly),
   a private-body edit and a shared-header edit. Record the slowest unit and the number rebuilt.
   The C++ featuriser can finish later than the last measured CUDA job.
