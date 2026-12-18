# omm - development notes

(Since 2026-12: the engine (`src/`) and the OpenMM plugin (`openmm/`) these notes describe live on in
[openmm-opt](https://github.com/gelnesr/openmm-opt), a git submodule at `omm/openmm-opt`; `omm/src` keeps the drivers
`md.cu` and `nbtest.cu`. The paths below are as they were.)

Started 2026-11-23. The goal: an open CUDA engine for OpenMM's nonbonded forces (and what it takes around them -
integrator, constraints) faster than NVIDIA cuPotential 0.3.5, whose plugin source is Apache-2.0
(`plugins/openmm/`: the integrator, SETTLE, bonded forces, the barostat) but whose pair and long-range kernels are
`libcupo.so`, a proprietary binary under the NVIDIA Software License Agreement.

## The reference environment (this A100)

`~/md-bench`: OpenMM 8.4.0 (conda-forge) and nv-openmm-plugin 0.3.5 from cuPotential's release conda channel,
built with micromamba. Two workarounds, both needed:

- **glibc.** The plugin needs `GLIBC_2.38` and this box has 2.35. `~/md-bench/run <script>` runs the env's
  python3.12 under conda-forge's glibc 2.39 loader (`sysroot_linux-64`).
- **NVRTC.** The plugin pins CUDA 13.4. OpenMM compiles its kernels at run time, and 13.4's PTX is refused by the
  580 driver (CUDA 13.0): `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. conda-forge's `cuda-compat` tops out at 13.3, so
  it does not help. `env/lib/libnvrtc.so.13` and `libnvrtc-builtins.so.13.0` point at NVRTC 13.0.88 instead (the
  13.4 files are still in `env/targets`); the lookup is through `$ORIGIN/..`, so `--library-path` alone does not
  reach it. cuPotential's own kernels are prebuilt and unaffected.

## Measured

Force error, relative RMS, against stock PME at tolerance 1e-6 in double precision (1e-7 returns ~1e31 kJ/mol on
ApoA1 - OpenMM's, not ours). amber14 + TIP3P, 0.9 nm cutoff, tolerance 5e-4, mixed precision:

| system | arm | force error | energy vs reference |
|---|---|---:|---:|
| DHFR (23,558 atoms) | stock PME | 6.3e-4 | -1.8 kJ/mol |
| DHFR | cuPotential (prolate) | 3.9e-4 | +1.2 |
| DHFR | cuPotential (its Ewald split) | 6.3e-4 | -1.9 |
| ApoA1 (92,224 atoms) | stock PME | 5.5e-4 | -48.9 |
| ApoA1 | cuPotential (prolate) | 3.6e-4 | +2.2 |

cuPotential's log says how: a **35^3** mesh on DHFR with the prolate split against 56^3 with its Ewald split
(60^3 on ApoA1), and a **direct "compact" convolution on the mesh** (support 11^3 to 22^3) that it times against
cuFFT at setup and picks over it on both systems.

### Speed (2026-11-23, A100-SXM4-40GB, idle; amber14/TIP3P, 0.9 nm, 2 fs, HBonds, mixed, Langevin middle)

| system | ensemble | stock | cuPotential | cuPotential, its Ewald split |
|---|---|---:|---:|---:|
| DHFR | NVT | 660 ns/day | **1430** (2.17x) | 1225 |
| DHFR | NPT | 542 | **1319** (2.43x) | 1116 |
| ApoA1 | NVT | 243 | **525** (2.16x) | 421 |
| ApoA1 | NPT | 194 | **464** (2.39x) | 383 |

So the prolate split is worth only 1.17-1.25x of cuPotential's gain; its Ewald arm is already 1.7-2.0x stock.
The rest is the pair kernel, the neighbour list and the fused integrator.

Kernel time a step (nsys, `--capture-range=cudaProfilerApi` with `bench_openmm.py --profile`, so the timed steps
only - cuPotential autotunes dozens of pair-kernel variants at setup and a whole-run trace is mostly that). Sums of
kernel times; both run several streams, so wall time is less (DHFR stock 262 us, cuPotential 121 us):

| DHFR, us/step | stock | cuPotential |
|---|---:|---:|
| pair forces | 75 (`computeNonbonded`) | 48 (`ca_piece_416_force`, prolate) |
| neighbour list | ~95 (`findBlocksWithInteractions`, sorts, buckets, every step) | ~10 (`cuda_matrix_rowsort` + `migrate`) |
| long range | ~97 (spread 32, 56^3 FFTs ~53, interpolate 12) | ~37 (spread 14, compact transforms ~13, interpolate 9) |
| exclusion correction | in the pair kernel | 8 (`cuda_exclusion_cancel_windows`) |
| integrator, constraints, COM, bonded | ~45 | ~33 (`fusedLangevinMiddleStep` 14, `grouped_bonded` 10) |
| total | 364 | 144 |

ApoA1: stock 1107 us (pair 260, `sortShortList2` 131, FFTs ~100), cuPotential 378 us of which the **pair kernel is
175 (46%)**, bonded 35, interpolate 28, spread 27, fused step 24. The pair kernel is where to beat it: ~14 M pairs
inside 0.9 nm at ~150 neighbours an atom, so 175 us is ~80 G pairs/s - roughly a quarter of the A100's FP32 peak
at ~60 flops a pair.

## The numpy reference

`ref/esp.py` against exact Ewald (`ewald_exact`, self-consistent to 2.6e-9 in energy and 4.8e-10 in force), 300
charges, 3 nm box, 0.9 nm cutoff:

| c | P | c1 | mesh | energy | force rel RMS |
|---:|---:|---:|---:|---:|---:|
| 9.99 | 5 | 10.99 | 11^3 | 5.4e-5 | 9.4e-4 |
| 9.99 | 6 | 12.00 | 11^3 | 2.1e-5 | 3.4e-4 |
| 11.68 | 6 | 13.00 | 13^3 | 4.2e-6 | 1.6e-4 |
| 14.08 | 8 | 16.00 | 15^3 | 5.6e-7 | 1.1e-5 |

The split identity holds: the long-range part g(r/rc)/r is the inverse 3D transform of 4 pi/k^2 chihat(k rc) to
six digits (`check_prolate.py`). c here is chosen as psi_0^c(1)/psi_0^c(0) = eps, which gives slightly smaller c
than the paper's Table 2 (9.26 against 9.54 at 1e-3).

## The short-range kernel (2026-11-23)

`omm/src/nbtest.cu` (`nvcc -O3 -std=c++17 -arch=sm_80 -o omm/nbtest omm/src/nbtest.cu -lcufft -lcuda`) builds the list and
runs the short-range kernels on an exported system; `ref/check_shortrange.py <file.ommsys>` holds its forces to the numpy
reference's pairs + exceptions. ψ0 is computed in C++ (`src/prolate.h`: the Legendre eigenproblem by inverse
iteration, then a Chebyshev fit in u = x^2) and agrees with scipy to ~3e-11.

Correct: force rel RMS 8.1e-6 (DHFR), 9.7e-6 (ApoA1) against the float64 reference - the fp32 floor. Pg at degree
7 in u is that floor (degree 9: 5.0e-6, degree 6: 6.4e-5, degree 5: 5.0e-4); the energy is 4e-6 off at degree 7.
One sign bug on the way: the exception kernel removing the mesh's share of an excluded pair adds +2 q Pg'/rc^3 to
force/r, not minus (energy exact, forces 9% off, which is how it showed).

Speed, skin 0, forces only (the energy path costs +18%):

| pair kernel | list efficiency | DHFR | ApoA1 |
|---|---:|---:|---:|
| 32x32 cluster tiles, Z-order, half list, j forces rotated by shuffle | 7% | 260 us | 848 us |
| 8-atom groups (xy columns 0.35 nm, padded to 8) x atom lists, full list | 23% | 233 | 699 |
| ... Horner at a compile-time degree (it was a runtime loop over constant memory) | | 170 | 535 |
| ... degree 7, image codes in the list (no per-pair wrap), energy only when asked | | **134** | **446** |
| per-atom lists (a thread an atom, full) - not taken: too few warps on DHFR, gathers | 73% at skin 0.1 | 304 | 483 |
| half list (each pair once), the 8 lanes sharing an entry reduce j's force by shuffle each step | | 122 | 301 |
| ... the list cut into chunks of 64 a warp (DHFR has only ~3,000 groups) | | 89 | 294 (unchunked) |
| **half list, transposed: a lane an entry, the group's 8 atoms from shared memory, j's force kept in the lane, the 8 i forces summed once at the end** | | **59** | **165** |
| ... at skin 0.1 (what a list that lives several steps needs) | 28% | 68 | 197 |
| ... columns 0.45 nm | | **62** | **187** |
| 4-atom groups instead (any column width) - not taken: a j load serves 4 atoms | | 75 | 275 |
| chunking the transposed kernel - not taken: each chunk pays the 24-value reduction | | 70 | 249 |
| cuPotential's `ca_piece_*_force` (its own list settings) | | 48 | 175 |

List efficiency (real pairs / evaluated slots, numpy on DHFR at skin 0.1): Z-order 32x32 tiles 6%, xy columns
32x32 9%, 32 x atom list 22%, 8x8 tiles 22%, 8 x atom list 35%, 4 x atom list 45%. Nsight Compute on the group
kernel (ApoA1, before the last row): the FP32 pipe 74% busy, 22 of 32 lanes active on average, 87 instructions a
warp step - it is bound by arithmetic on slots that are not pairs. The rebuild is 364 us (DHFR) / 990 us (ApoA1),
amortised over the steps a list lives.

**At skin 0.1: 62 us against cuPotential's 48 on DHFR (1.3x behind), 187 against 175 on ApoA1 (1.07x).** Nsight
Compute (transposed, DHFR): FP32 pipe 67%, 19.5 of 32 lanes active (the in-range path runs for each of the 8 atoms
whenever any lane needs it, and ~35% of entry-atom slots are in range), 35% of warps resident (64 registers and only
~3,000 groups). The rebuild (338 us DHFR, 784 us ApoA1 at skin 0.1) is not yet amortised or tuned: cuPotential's
list upkeep is ~10 us a step.

## The mesh on the GPU (2026-11-23)

`src/mesh.cuh`, driven by `nbtest --mesh` and held by `ref/check_nonbonded_gpu.py` to the numpy reference (8.1e-6 DHFR,
9.8e-6 ApoA1 at the same parameters) and to OpenMM's PME at 1e-6: **3.3e-4 (DHFR) and 2.9e-4 (ApoA1), cuPotential
3.9e-4 and 3.6e-4**. Parameters: split c 9.99, window P = 5 with c1 = 12, the mesh ceil(c L / (pi rc)) rounded up to
2,3,5,7-smooth (24^3 DHFR, 40^3 ApoA1; cuPotential 35^3 and 60^3, stock 56^3). From a numpy sweep on DHFR: P = 6
reaches 2.95e-4 but costs 216 points an atom against 125; P = 4 cannot beat 4e-4 below a 45^3 mesh; oversampling the
mesh does not help at a fixed window (the window's c1 sets the error: P 5 best at c1 12, P 6 at 12, P 4 at 10-11).

Spreading, DHFR / ApoA1 (cudaEvent, launch gaps included):

| spread | DHFR | ApoA1 |
|---|---:|---:|
| a thread an atom, P^3 global atomics (P = 6) | 136 us | 406 |
| a block a column into a shared-memory sub-mesh (smem atomics) | 138 | 254 |
| gather, a thread a point over the staged atoms (P = 5 from here) | 86 | 235 |
| gather, a thread an (x, y) line of an 8-deep z slab | 62 | 156 |
| scatter, P^2 threads an atom, strided order | 133 | 404 |
| tiles: staged atoms scattered into a shared slab | 113 | 277 |
| **dense: (q wx wy) x (wz over the slab), branch-free, a thread a (line, quarter of the atoms)** | **30** | **87** |

Global float atomics are the wall (2.9M on DHFR take ~130 us whatever the order): a 24^3 mesh puts ~200 atoms' windows
on every point, so the smaller mesh that makes the prolate split cheap makes scattering into it contended - gather it.
FFT + influence + inverse: 22 us of GPU time on DHFR (cuFFT, 24^3); interpolation 10-12 us.

## One engine, three streams (2026-11-23)

`src/nonbonded.cuh` is the nonbonded force as one object (setup, rebuild, gather, forces, addForces, flags) that nbtest
and the MD driver share. Slots keep the periodic image fixed at the rebuild, so a slot's position is continuous until
the next rebuild and the list's image codes stay valid; a displacement check flags an atom past half the skin.

The spread, continued (GPU time, nsys): the dense slab product was half shared-memory float atomics (a CAS loop on
A100) and its zeroing; **a copy of the slab a quarter, plain stores, summed at the flush: 26 -> 19 us (DHFR), 93 -> 71
(ApoA1)**. Not taken: bucketing atoms by window start (the bookkeeping cost more: 37 / 113 us), dense X/Y vectors with
x-sorted atoms (37 / 113).

The step's nonbonded work as a graph: pairs on the main stream, the mesh and the exceptions each on a stream of their
own, joined (all three add into the slot forces atomically): 122 -> 111 us (DHFR), 351 -> 336 (ApoA1).

The pair list, continued. Each entry's byte is now an INTERACT mask - the group atoms within reach of j at build, minus
exceptions - and entries with none are dropped (1.22M -> 1.00M on DHFR); each group's entries are counting-sorted by it.
The kernel prefetches the next entry's j. Pair kernel alone: **65 us DHFR (cuPotential 48), 168 ApoA1 (175)**; the step
107 / 314 us. Disabling j's force atomics changed nothing (they are not the cost); the kernel is FP32-bound with ~43% of
(entry, atom) slots in range, and on DHFR latency-bound too (35% of warps resident). Not taken: a two-phase kernel
(stage 128 entries, queue the in-range pairs per atom with ballot/popc, then run each queue on full warps): 92 / 283 us.

## omm-md: dynamics (2026-11-23)

`src/md.cu` (CUDA 12.4+ for graph conditionals; on this box the conda CUDA 13.0 at `~/md-bench/cuda13`, since the
system nvcc is 12.2): NVT, Langevin middle (OpenMM's), the bonded forces in OpenMM's forms (`bonded.cuh`), constraints
(`integrate.cuh`). `--check`: all forces at the start against OpenMM's - **3.1e-4 (DHFR), 2.9e-4 (ApoA1)**, bonded
alone 5e-5 / 1.2e-4. DHFR NVT 22 ps: 300.6 K mean; with no friction the total energy holds (no drift over 2 ps beyond
the +/-100 kJ/mol fluctuation); constraints held to < 1e-6 relative. ApoA1's potential climbs ~300,000 kJ/mol in the
first picoseconds while the temperature dips to 198 K - and stock OpenMM does exactly the same on the same system
(-1,157,350 at step 200 against omm's -1,156,765; -1,074,096 against -1,076,680 at step 1000): the CHARMM-equilibrated
PDB relaxing under amber14 (`tools/openmm_trajectory.py`).

Bugs on the way, each caught by a number: torsion forces with two sign conventions mixed (energies exact - amber's
phases are 0 or pi, so E(phi) is even - forces 30% off: now GROMACS's do_dih_fup form); v = (x' - x)/dt after the
constraints, which averages the velocities either side of the thermostat's kick and settled the system at 153 K (now
OpenMM's v += (x'_c - x'_u)/dt); a list rebuilt on a fixed count of steps (H atoms at 300 K move half a 0.1 nm skin in
~4 steps; now OpenMM's criterion, an atom past half the skin, decided on the device every step through a graph
conditional).

Speed, DHFR (A100, wall):

| change | us a step | ns/day |
|---|---:|---:|
| first correct run (iterated SHAKE/RATTLE, 10 kernels of integration) | 310 | 558 |
| SETTLE for waters, exact velocity constraints | 267 | 648 |
| list build: group boxes first, counting sort, exception partners in slots | 221 | 783 |
| the whole integration step one kernel (a thread a constraint cluster) | 192 | 900 |
| noise in single precision; bonded beside the pairs; fused clears | 177 | 977 |
| no per-group sort of list entries (it slowed the pair kernel) | 171 | 1010 |
| relist without re-sorting (a full re-sort every 4th rebuild) | 169 | **1021** |

ApoA1: **346 ns/day** (499 us a step). cuPotential: 1430 / 525. Under nsys the GPU is busy 79% of a DHFR step: ~40 us
of launch and dependency gaps between ~25 graph nodes. Skin 0.08-0.2 nm: 760-846 ns/day before the last rows.

## Toward cuPotential (2026-11-23, later)

Same protocol (A100, NVT, 2 fs, HBonds, amber14/TIP3P, 0.9 nm), cuPotential re-measured in the same sitting:
**DHFR 1461-1481 ns/day, ApoA1 521-523**; stock OpenMM 660 / 243.

| change | DHFR ns/day | ApoA1 ns/day |
|---|---:|---:|
| (before this section) | 1021 | 346 |
| early-exit relist kernels instead of CUDA graph conditionals (a conditional node cost ~11 us a step on the A100 whether its body ran or not: the frozen-position step with nothing but the two conditionals in it went 46 -> 24 us when they were removed) | 1318 | 366 |
| bonded terms and exceptions: a thread a term writing slots numbered atom by atom, summed a warp at a time - no float atomics | 1355 | 388 |
| the integration kernel without local memory: clusters are waters or stars, so every index is a compile-time constant (704 bytes of stack a thread before; 67 -> 40 us on ApoA1) | 1369 | 406 |
| list search: a neighbouring column a lane, groups found by binary search on their z at the re-sort; exception partners as (group, mask) pairs | 1374 | 411 |
| exceptions between constrained atoms left out of the dynamics (the constraint removes their force exactly; energy reports keep them) | 1374 | 420 |
| window polynomial at degree 8; no integer division in the mesh's wraps | 1393 | 430 |
| the pair kernel skips LJ where epsilon is zero (water hydrogens); single-precision SETTLE | 1424 | 442 |
| **branch-free pair inner loop** (58 -> 50 us DHFR, 166 -> 155 ApoA1 alone) | **1465** | **446** |
| list build: box pre-test, independent loads | **1485** | **448** |

**DHFR is level with cuPotential (1485 against 1461-1481); ApoA1 is not (448 against 521).** On ApoA1 the GPU is
~99% busy, so only less work counts. Summed kernel time a step: pair 155, list building ~73 (a relist ~250 us every
~4.4 steps - phase 2, testing the candidates' atoms, is ~230 of it; 7.9M candidate atoms for 3.9M entries), spread 45,
integration 40, bonded slots 27 + sums 27, FFT ~22, interpolation 16. Against cuPotential's (from its own profile):
pair 175, list upkeep ~17, spread 27, integration ~36, bonded 35 + exceptions 18, transforms ~25, interpolation 28.
The list upkeep is the gap.

Measured and not taken: dynamic pruning (outer list at +0.3 nm, inner cut from it: a prune over the outer list costs
about a pair-kernel pass - 56 us on DHFR - and at inner skins small enough to pay it runs every ~2 steps: 1054-1110
ns/day); 16-atom groups (pair kernel 50 -> 75 us DHFR); a direct-DFT replacement for cuFFT (correct; 17 / 39 us against
cuFFT's 18 / 22 - launch-bound either way); per-atom window records shared by spread and interpolation (the record
kernel alone was 32 / 115 us); four lanes a constraint cluster in the integrator (139 us on ApoA1); the skin, 0.1-0.2 nm
(flat: the rebuild cost grows as fast as its frequency falls); a smaller mesh (DHFR 22^3 is 4.15e-4, past cuPotential's
3.9e-4, so 24^3 stays; ApoA1 36^3 is 4.3e-4 against its 3.6e-4).

## Next

1. Time stock and cuPotential (NVT and NPT, DHFR and ApoA1) and profile where each spends a step.
2. CUDA: spread, the mesh convolution (cuFFT and the direct compact form, both), interpolate; then the fused
   short-range LJ + ESP pair kernel with its neighbour list; held to `ref/esp.py` and to stock OpenMM.
3. The OpenMM plugin: a drop-in for `NonbondedForce` (and the integrator, where cuPotential's Apache-2.0 code can
   be taken with attribution).

## Beyond the two systems (2026-11-23, later)

Same sitting, interleaved, ns/day on the A100 (omm / cuPotential). The two systems everything above was tuned on, plus
OpenMM benchmark.py's own set - its `amber20-dhfr` (JAC: the Amber20 suite's prmtop, 6.16 nm box) and its protocol,
4 fs with hydrogen mass 1.5 amu (`tools/systems.py` builds every system for both the exporter and the harness):

| system | protocol | omm | cuPotential |
|---|---|---:|---:|
| DHFR (amber14) | 2 fs | **1712** | 1429-1478 |
| ApoA1 | 2 fs | **526** | 519-525 |
| JAC (Amber20 prmtop) | 2 fs | **1596** | 1381-1421 |
| DHFR | 4 fs, H 1.5 amu | 2636 | **2856-2900** |
| JAC | 4 fs, H 1.5 amu | 2681 | **2815-2820** |
| ApoA1 | 4 fs, H 1.5 amu | 830 (952 at skins 0.15 / 0.2 nm) | **1048** |

**The 4 fs protocol loses**: the skins were tuned at 2 fs, and at 4 fs the list is rebuilt every ~2 steps (best skins
there 0.15 / 0.2: every 4.9 steps, still 9% behind). A skin chosen for one time step is overfitting, and the rebuild's
cost (~240 us on ApoA1) is the gap. **Cellulose (409k atoms) and STMV (1.07M) do not run**: their boxes are orthorhombic
and omm takes a cube only.

Also measured and not taken: the mesh stream at high priority (no change: the pairs slow by what the mesh gains); the
relist's branch captured before the mesh (2.6 us slower); the list kernels on a grid sized to the device, looping over
groups (11 us slower: the early exits were not the cost); every integrator load hoisted to the start (12 us slower).

### After: non-cubic boxes, skins by timing (2026-11-23, later still)

The whole set, interleaved with cuPotential in one sitting, ns/day (omm chooses its skins by timing at the start):

| system | atoms | protocol | omm | cuPotential |
|---|---:|---|---:|---:|
| DHFR (amber14) | 23,558 | 2 fs | **1718** | 1429-1478 |
| JAC (Amber20 prmtop) | 23,558 | 2 fs | **1743** | 1381-1421 |
| ApoA1 | 92,224 | 2 fs | **536** | 519-525 |
| DHFR | | 4 fs, H 1.5 amu | **3073** | 2856-2900 |
| JAC | | 4 fs, H 1.5 amu | **3224** | 2815-2820 |
| ApoA1 | | 4 fs, H 1.5 amu | 1002 | **1045-1048** |
| Cellulose (Amber20) | 408,609 | 2 fs | 123.0 | **148.5-148.7** |
| STMV (Amber20) | 1,067,095 | 2 fs | 50.3 | **58.0** |

Forces against OpenMM PME (all forces): DHFR 3.12e-4, ApoA1 2.87e-4, JAC 3.06e-4, Cellulose 3.55e-4 (cuPotential
4.22e-4, stock 5.68e-4 against the same 1e-5 reference), STMV 3.46e-4 (3e-5 reference: OpenMM's PME in double breaks below).

What closed the 4 fs gap on the small systems was not a kernel: the skins. 0.05 / 0.15 nm was tuned on DHFR and ApoA1 at
2 fs; the best is 0.04-0.13 / 0.12-0.17 at 2 fs and 0.13-0.18 / 0.12-0.24 at 4 fs, depending on the system. A grid of
6 x 4 skins timed at the start (whole graphs, >= 0.15 s a trial); a coordinate search stuck at 0.07 / 0.077 on ApoA1 at 4 fs.

On the large systems the list is rebuilt when the fastest of a million atoms passes its half skin - every ~3 steps at
the old skins - and the per-atom cost of a rebuild is the same as on ApoA1. STMV against cuPotential's profile (us a step,
skins 0.13 / 0.17): pairs 1775 / 1666, list ~470 / ~150 (a sort and migrate every step, no rebuilds), spread 422 / 140,
integrator 360 / 263 (with its centre-of-mass passes), bonded + exceptions 408 / 333, interpolation 153 / 308.

Taken, each measured interleaved: rectangular boxes; the spread tile's rows odd in length (an even row put an atom's 25
lines in 2 shared-memory banks: STMV 4155 -> 3918 us a step); groups closed at gaps in a column (a group bridging a small
void was 4 nm tall on ApoA1 and 10 on STMV, and the tallest group set every group's z search: phase 1 972 -> 540 us a
rebuild on STMV); lighter spread blocks; a build record a slot for the list's atom phase.

Not taken: an exact list-validity check (atoms past their half skin checked against their neighbours: the rebuild interval
7.1 -> 8.1 steps on DHFR, 3.3 -> 4.2 on STMV - most rebuilds are real - for a check costing 21 us a step on DHFR); one graph
conditional around the relist (11 us a step, +10 on DHFR, -31 on STMV); the mesh stream at high priority (no change); a
grid sized to the device for the list kernels (11 us slower); register caps on the integrator (spills); 2 x 2 and 3 x 3
column tiles (flat); a thread a mesh line sweeping z-sorted atoms with a register window, no shared atomics (spread 1524 us on
STMV: a thread walks every atom of its column); a thread an (atom, x row) in the spread, and z margins instead of wraps
(fewer instructions, more bank conflicts or a 40% bigger tile: ApoA1 +7 to +10 us); a 4-point window (the numpy study:
4e-4 needs a 6.6x bigger mesh).

### Overflow atoms (2026-11-23, later still)

An atom past its half skin is an overflow atom for the next step: its slj.x sign is flipped (the pair kernel reads its
charge and LJ as zero, for nothing a pair) and its pairs are computed directly from the columns, a warp an atom with the
column runs packed end to end; the list is rebuilt only past a cap (`--overflow`, 0..4096; 0 is OpenMM's criterion).
Every other pair still meets the list's condition. `--check` runs the dynamics until a step hands on overflow atoms and
holds that step's nonbonded forces to a fresh list's (4.8e-7 DHFR, 6.5e-7 ApoA1); the reporting path rebuilds first.
The skins and the cap are chosen together by timing (a 4 x 3 x 4 grid, then the skins refined at the best cap): the
small systems keep cap 0, ApoA1 takes 1024, Cellulose and STMV 4096.

Interleaved with cuPotential, two rounds each, ns/day:

| system | protocol | omm | cuPotential |
|---|---|---:|---:|
| DHFR | 2 fs | **1693-1697** | 1446-1481 |
| JAC | 2 fs | **1727** | 1380-1448 |
| ApoA1 | 2 fs | **564** | 523-530 |
| DHFR | 4 fs, H 1.5 amu | **3034-3038** | 2875-2943 |
| JAC | 4 fs, H 1.5 amu | **3185-3186** | 2818-2821 |
| ApoA1 | 4 fs, H 1.5 amu | **1054** | 1039-1048 |
| Cellulose | 2 fs | 129.5 | **148.5** |
| STMV | 2 fs | 53.7 | **58.0** |

On STMV the median step is now 2980 us - cuPotential's mean - and the mean 3269: what is left is the rebuilds (every 12.5
steps, ~3.7 ms each) and the overflow kernel (~100 us a step, as much on Cellulose with 2.6x fewer atoms). On Cellulose
the pair kernel is also 744 us against cuPotential's 654.

Not taken: one graph conditional around the relist, now that rebuilds are rare (STMV -33 us, Cellulose +16, ApoA1 +27);
the mesh stream at high priority, again (STMV -14, ApoA1 +6.5); waters and the rest in two integrator kernels (slower on
all three: the second launch is serial); 4-atom groups (ApoA1 307 -> 436 us a step, STMV 3219 -> 4804).

The list kernels take their groups from a counter on a grid the device holds at once, where the full grid would not fit
(STMV -33 us a step, Cellulose -17; on DHFR, where it fits, the counter only cost 4 us, so it is used only past that).
Re-timed against cuPotential: Cellulose 130.9 / 148.3, STMV 53.8 / 57.9 ns/day. Not taken: capped grids for recordRef and
groupBoxes (no change: those launches overlap the spread). `--check` tries several graph lengths for a final step with
overflow atoms: at fixed relist points (DHFR at cap 4096 relists every ~23 steps) a 50-step graph always ended just after
one.

Measured and not taken on the large systems (Cellulose, STMV), each against the build before it at fixed settings:
integrator reads trimmed (no sortRef, mass from 1/invm, float charges: within 0.5% either way); the polynomial at degree 6
(1%, force error 2.87 -> 2.99e-4); slot-level z trimming of the overflow search (binary searches: +7 / +14 us); the pair
list split into atoms with LJ and without, the second part with no LJ code (+8% on STMV: each part ends in a partial pass
and the hydrogens' part reloads slj to find overflow atoms); the list build's 8 distance tests against precomputed squared
reaches (no change); the re-sort every 100 or 200 steps (flat); 4-point windows at larger split parameters (numpy against
OpenMM on DHFR: 1.0-2.3e-3 at c 12-18, c1 9-11, against 4.2e-4 for P 5 - cuPotential's order-4 spread is a different
window).

Also not taken: the list rebuilt in the background on a low-priority stream, joined three steps later (a timing-only
bound, the forces wrong on purpose: STMV 3196 -> 3256 us - the GPU has no idle capacity to hide 3 ms of build in); a water
kernel by oxygen index beside the rest, no cluster record to load (STMV -25 us, DHFR +3.6); 4-point windows with the mesh
oversampled (numpy against OpenMM on DHFR: best 5.1e-4 at oversampling 2, c1 10.7 - short of cuPotential's 3.9e-4).

## The OpenMM plugin, NPT, validation (2026-11-23, later still)

`omm/openmm`: OmmNonbondedForce replaces a NonbondedForce on OpenMM's CUDA platform (see omm/README.md). Each evaluation
is one of two CUDA graphs on OpenMM's stream (launched kernel by kernel the host was a quarter of a DHFR step: 783 -> 1020
ns/day); OpenMM's positions come in and the half-skin check runs in one pass, and the slot forces go straight into
OpenMM's fixed-point buffer (1020 -> 1050). Box changes go through Nonbonded::setBox on the stream, with the box's
constants (and the column widths, which were kernel arguments) read at run time, so a barostat's move keeps the graphs
and the list: DHFR NPT 618 -> 753 ns/day, density 1023.0 against stock's 1022.7 kg/m^3 over 1 ns.

The validation found two things in omm-md, neither in the forces: single-precision SETTLE and velocity constraints lost
energy every step (-1240 to -1580 kJ/mol/ns on DHFR without a thermostat, at 1 fs worse per ns, so not integration
error), fixed in double at no cost; and the reported potential left out the dispersion correction (-2157 kJ/mol on DHFR:
the exports carry OpenMM's coefficient now). OpenMM reports a LangevinMiddleIntegrator's kinetic energy from its half-step
velocities, as omm-md does, so NVE is compared with LangevinMiddle at zero friction in every arm.

## The plugin's speed pass (2026-11-23)

Profiled the plugin under omm's integrator (DHFR, 2 fs) through nsys with graph nodes traced: 148 us a step, the GPU
86% busy. Each step's first ~18 us were two 8-byte memset graph nodes (the relist flag and overflow count, the list
counters) and the latency around them. Taken, each against the build before it, ns/day omm+int (plugin under
OpenMM's integrator):

| change | DHFR | ApoA1 |
|---|---:|---:|
| before | 1288 (1046) | |
| no memset nodes: the flags zeroed by ommOut for the next evaluation, slot forces/mesh/counters by the gather | 1422 (1093) | |
| constrained exceptions left out while omm's integrator captures (as omm-md) | 1449 | |
| the integrator's inverse atom map at a run's start and after a reorder, not a step; the noise counter a graph argument | 1468 | |
| ommOut in OpenMM's order (a gathered slot read, coalesced writes; was three scattered read-modify-writes) | 1488 (1106-1114) | 502 |
| the integrator's step kernel in blocks of 32 (128: ~80 blocks on 108 SMs) | 1497 | |
| the force forked onto its own stream under omm's integrator, joined just before integrating: OpenMM's bonded kernel (37 us of ApoA1 alone before) beside the pairs, ommOut atomic | 1555 | 518 |
| the mesh stream at the highest priority, graphs instantiated with node priorities (the FFTs had waited for the pair kernel to leave the SMs, then trailed it by ~30 us) | 1559 | 541 |

The GPU is 99% busy after the memsets went: what is left is work. Measured and not taken: not calling
`cu.reorderAtoms()` in the integrator (neutral; OpenMM's behaviour kept); dropping the force's internal-index map once
ommOut stopped using it (neutral, kept for simplicity - it is gone); integrator blocks of 64 (1491 against 32's 1497);
list skins and the overflow cap re-swept under omm's integrator on ApoA1 (0.04-0.07 / 0.10-0.15, cap 0-4096: 485-502,
the size-chosen default best); omm-md's graph with node priorities (DHFR +1%, ApoA1 -1.1% in three pairs: left out; its
step kernel in blocks of 32 kept, 1695 -> 1704). Validation after the last: DHFR NVE 500 ps +7 kJ/mol/ns, NVT 500 ps
-298290 +- 23 against stock -298237 +- 24 (300.40 / 300.22 K), forces 3.12e-4. Against cuPotential with its own
integrator, in one sitting: DHFR 1560 / 1449, JAC 1479 / 1386, ApoA1 541 / 526, Cellulose 128.1 / 148.4, STMV
54.4 / 57.9.

## The plugin's correctness pass (2026-11-23)

`openmm/test_integrator.py`, new: what a user does between `step()` calls and what OpenMM asks of the system beside
omm's integrator, each against a control. What it found, all fixed:

- **omm's integrator never called `updateContextState()`**: the System's CMMotionRemover (every benchmark system has one,
  frequency 1) and a MonteCarloBarostat were silently ignored. The omm+int speeds of the two passes before were taken
  without the momentum removal every other arm pays (cuPotential's integrator does remove it: 1.5e-4 nm/ps). Now: one
  step at a time it calls OpenMM's, and inside a graph it removes the momentum itself (summed by a block-reduced kernel,
  taken out in ommIntegrate - before the forces in OpenMM, which do not read velocities). A graph only when every force
  is known to be safe in one (a whitelist: the bonded, custom bonded and external forces, omm's, the CMMotionRemover),
  where it was every force but a barostat. Density under omm's integrator 1022.9 against stock 1022.7; the graph and
  direct steps agree to the control (6e-7 nm over 100 steps).
- **A box set between `step()` calls was ignored by the graphs** (0.12 nm from a fresh context in 100 steps, control
  6e-7): the integrator compares the box and captures again; the force rebuilds its list on any box change (an imaged
  atom's slot moves with the box), which costs the plugin's NPT 786 -> 721 ns/day.
- **Positions set far away (setPositions, setState: a replica swap) relisted from atoms that could be anywhere**: under
  omm's integrator silently wrong (-297670 against -298423 kJ/mol 100 steps on) or a group's candidates past their cap;
  under OpenMM's integrator right only because the scheduled rebuild happened to fall on the next step. The force now
  rebuilds when OpenMM's reorder counter moved by more than one step since its last evaluation (setPositions calls
  reorderAtoms; a step moves it by one), and omm's integrator takes its first steps directly after a stateChanged.
- **Nobody checked the force's flags under omm's integrator** (its graphs replay the force without calling it): now every
  4 graphs and at the end of a `step()`, through the process's force.
- **The forked force raced OpenMM's virtual-site force distribution** (finishComputation moves a site's force onto its
  atoms on OpenMM's stream while omm's were still being added): no fork for a System with virtual sites; and the
  integrator now calls computeVirtualSites after each step (it never placed them). A TIP4P-Ew box's M sites stay within
  6e-8 nm of where their waters put them.
- **A group's list room was a constant 1536**, and a TIP4P-Ew box (four sites a water) needs 1567: now from the density
  (1.35 x the atoms within reach of a group, at least 1536), PC.lcap. Massless sites take the heavy atoms' skin.
- **Seed 0 was always 12345**; it is a fresh seed now, as OpenMM's.
- **The force silently ignored** an Ewald tolerance tighter than it delivers, a separate reciprocal-space force group,
  and no direct space: refused now (tolerance below 4e-4).
- **No kernel off CUDA**, so OpenMM's minimizer - which moves to Reference when a clashing start's forces are too large
  for mixed precision - failed on any such start: Reference and CPU now compute the force with OpenMM's NonbondedForce
  for the same parameters (equal to the digit).
- Found by the speed check on the fixes themselves: an edit had folded `ic.tol = ...` into a comment, so SHAKE ran to its
  iteration limit (ommIntegrate 13 -> 292 us). And the integrator's step kernel had shipped in blocks of 64, not the 32
  the last pass's log and commit say (the sweep's last arm): 32 now.

After: DHFR omm+int 1503 ns/day (cuPotential with its own integrator 1449), JAC 1430 (1386), ApoA1 528 (526), Cellulose
124.7 (148.4), STMV 53.3 (57.9); the plugin under OpenMM's integrator 1104 / 1056 / 439 / 112.2 / 45.5. DHFR NVE 500 ps
+42 kJ/mol/ns (stock -158), NVT -298325 +- 23 (the plugin under OpenMM's -298355; stock -298237 +- 24). TIP4P-Ew NVT
50 ps, four seeds: stock -96072, plugin -96071, omm+int -96100 (stock's seeds span 221). Not covered: exceptions are
taken at the minimum image whatever `exceptionsUsePeriodicBoundaryConditions` says (the same for any molecule shorter
than half the box); one context with the force a process.

## Cellulose and STMV, another pass (2026-11-23)

Profiled under omm's integrator (GPU 99.6% busy on both) and omm-md: on STMV the plugin's step is omm-md's (3268 / 3258
us), so the gap to cuPotential (~2984 us) is the engine's: the spread (~420 us in the step against its 140), the list
(relists ~3.2 ms every ~12 steps, ~264 us a step, against its ~150) and the pair kernel (1724 / 1666).

Taken: **the spread at four blocks an SM.** Nsight Compute on STMV: 324 us alone, 37.5% occupancy (three blocks: a
32 KB tile and 9.2 KB of staging for 128 atoms). Not issue-bound after all - its main loop rewritten without the
per-item divisions or the z-wrap test (90.6M -> 71.7M warp instructions) ran 322.8 us - and not atomic-bound either (the
atomics replaced by plain read-modify-writes, wrong on purpose: 354 us). Staging 96 atoms a pass fits a fourth block:
288 us (64 312, 80 300, 88 293, 104-112 288; the old loop at 96: 299). The step: STMV 3213 -> 3180 us, Cellulose
1332 -> 1327, ApoA1 and DHFR unchanged; omm+int Cellulose 124.7 -> 125.6, STMV 53.3 -> 53.9 ns/day.

Measured and not taken: the list's skins and cap re-swept under omm's integrator on Cellulose (0.07-0.11 / 0.12-0.18,
cap 2048-4096: 124.1-125.2 ns/day, flat); overflow caps past 4096 (EXCAP raised to 32768: STMV 8192 / 16384 3200 / 3206
us against 3183, the relists every 12.5 -> 16.7 steps; Cellulose 1326 / 1358 against 1328); the centre-of-mass sum
block-reduced with one final block instead of every block's atomics on one address (46 us of kernel, nothing in the
step - kept, as it is no slower). The relist's phase 2 (2.35 ms on STMV, SM-bound at 76%, 50% occupancy) stalls first on
the candidate atoms' dependent gathers (36% of samples) and spends 37% of its instructions on the 8 distance tests: what
is left there is a different list (cuPotential sorts and migrates every step and never rebuilds), not a tuning.

## The sorted layout: sort and migrate every step, no list (2026-11-23) - measured, not the default

cuPotential's profile (ApoA1, from the first rounds) has no list build at all: a `matrix_rowsort` (~10 us) and a
`matrix_migrate` (~7 us) a step, and a pair kernel of 174 us against omm's list kernel's 165. omm's columns are already
rows sorted by z, so `--sorted` (omm-md; `NonbondedParams::sorted`, src/sorted.cuh) tries the same shape: every step each
atom is put back in the column it is in (`sortOut`: the leavers into the destination's inbox) and each column re-sorted
by z in shared memory with a z index rebuilt (`sortIn`, a block a column, bitonic), and `columnPairs` finds each group's
partners from the columns: every column of the half-plane within the cutoff of the group's box, the z run that can reach
it (two loads from the index), each candidate against the group's box, the survivors through a 64-entry ring to the 8
pairs with every lane busy. Exclusions by atom index: bit d - 1 of a 64-bit mask per atom for the exception (a, a + d)
(the five systems' widest is 56, ApoA1's lipids; wider is refused). No skins, no relists, no overflow atoms.

It is right: DHFR's forces against OpenMM 3.12e-4 as the list's, and the same 3,473,714 pairs in the cutoff a step as
the list kernel computes (counted on both). The sort and migrate are cheap - STMV sortIn 163 + sortOut 37 us a step,
against the list's ~400 (relists, overflow atoms, re-sorts). It is slower: DHFR 134 / 102 us a step, ApoA1 407 / 306,
Cellulose 1763 / 1328, STMV 4402 / 3182. The pair kernel is the whole of it: it keeps fewer j than the list holds (950k
against 1105k on DHFR, the list's skin gone) but filters 1.56M candidates a step to get them, and the filter alone - the
pairs skipped, timed - is 101 us on DHFR and 2.09 ms on STMV, more than the list kernel's whole step (72 us, 1.72 ms).
The list pays that filtering once every ~12 steps. Tried on the filter: walking the runs one at a time instead of packed
end to end (DHFR 166, STMV 4925 - the loads serialise), each kept candidate's exclusion and own-column mask computed
before the ring (146 / 4465), columns 0.35 nm (STMV 4820). So cuPotential's pieces must avoid per-atom filtering
altogether - a list over cells that does not change - which this layout's sort and migrate could feed; it is kept behind
the flag for that.

Also: the previous round's block-reduced centre-of-mass sum is reverted - neutral on the large systems, it cost DHFR's
plugin 2% (1503 -> 1472 ns/day, A/B against the commit before it): its last block's serial reduction is a tail on a
110 us step.

## AlphaFold 2's relax natively (2026-11-23)

AlphaFold 2 publishes its predictions after an amber relax (alphafold/relax: PDBFixer's cleaning, amber99sb in vacuum,
heavy-atom restraints, L-BFGS, a violation-driven outer loop). omm/relax does it natively - cf-af2 --relax, omm-relax
- held to AlphaFold's own code (af2_reference.py: AmberRelaxation with run_alphafold.py's settings; ~/.venv-af2relax:
OpenMM 8.6.1 and PDBFixer over ~/.venv-colabfold's alphafold, jax and haiku).

What it took, in the order the pieces were held to the reference:
- **The force field, exact.** gen_amber99sb.py has OpenMM parameterise every amber99sb protein template in short peptides
  built as the cleaning leaves them (PDB names, OXT, Modeller's hydrogens), and writes each residue's terms relative to it.
  Three things the tables alone could not hold: a term through the next residue depends on whether it is a proline (the
  terms are tagged); OpenMM orders an improper's atoms by atom index where two are one element, so the impropers are
  redone in C++ with _matchImproper's own rules on the real order (a tabulated one was wrong for every residue whose
  order differs from the generator's peptide); and "inf" in the hydrogen table. Then: every term count identical and
  forces 2e-9 from createSystem's on AlphaFold's own cleaned structures.
- **The cleaning.** PDBFixer puts the OXT at O + 2v (away from the C-CA axis, not across it) and relies on minimizing it
  in its soft force field (soft.xml) - so that minimization is reproduced (OXT exact to 0.001 A); Modeller's hydrogens start
  with an unseeded random tilt, so two AlphaFold runs differ by 1.2 A rms in their hydrogens and ours by the same from
  either.
- **The minimizer:** OpenMM 8.6's CPU platform's (ReferenceMinimize: liblbfgs, strong Wolfe, constraints as springs
  stiffened tenfold until they hold). Its GPU platform's minimizer (CommonMinimizeKernel) is a different one, not matched.
- **The violations:** find_structural_violations with its quirks (the CA-C-N angle at the C-N bond's sigma; residues by
  number across chains; atom14 slot 5 never a clash) - the same residues as AlphaFold's on ten structures.

The result lands inside AlphaFold's own spread (omm/relax/README.md: heavy atoms 0.06-0.11 A from AlphaFold's where its
runs differ by 0.08-0.14; final energies among its runs'), 7-25x faster. Measured and left: the hydrogens' force field
on the host (2 s of an 816-residue pass, from a neighbour list; was 3.6 s at 494 residues without one); the nonbonded
kernel over a 2D grid (an evaluation 1.79 -> 0.57 ms at 3758 atoms; now launch-bound).

The reference first used was ColabFold's fork of alphafold/relax, which converts the minimizer's tolerance per A - 2.39
kcal/mol/A = 100 kJ/mol/nm. AlphaFold's own code minimizes at 2.39 kcal/mol = 10 in every release (OpenMM 7, an energy)
and in its main since the 2025-09-02 unit fix (2.39 kcal/mol/nm): the default is AlphaFold's now. Against DeepMind's
relax at that tolerance the agreement is tighter (heavy atoms 0.023-0.041 A from it, where its own runs differ by
0.026-0.045), the minimization ~3x the evaluations.

## The relax, everything per evaluation on the GPU (2026-11-23)

Where the time went first (A100, 7,516 atoms, one pass): the cleaning 1.14 s (the hydrogens' force field on the host),
the minimizer 0.45 s of which 0.58 ms an evaluation was host liblbfgs (its serial dot products over 22,548 doubles, a
latency-bound add chain) against 0.70 ms on the GPU - and that GPU kernel was 20 blocks of 128 threads at 1,170 atoms
(467 us), 472 at 7,516. Now, with the CUDA context up (cf-af2's case): 6MRR 0.27 -> 0.024 s, 1BRS 0.98 -> 0.087, 1TIM
1.29 -> 0.099, 5CAJ 1.65 -> 0.13, 1TIM's dimer 2.49 -> 0.22; heavy atoms still 0.022-0.041 A from DeepMind's relax.
In order of what it bought:
- **The hydrogens on the GPU** (cleaning 1.14 -> 0.07 s): Modeller's 1/r^4 term over every pair with a hydrogen in
  1 nm, through the same tile kernel as the amber pairs (tiles beyond the cutoff culled by bounding boxes), no
  neighbour list.
- **L-BFGS on the GPU** (lbfgs_gpu.cuh): liblbfgs's control flow on the host, every vector on the device. First as one
  kernel a two-loop step (11 launches an iteration, 38 us at 1,170 atoms), then one cooperative kernel with grid syncs
  (35 us: the 12 syncs), then the compact form - every dot product the recursion takes in one pass, kept as small Gram
  matrices, the recursion on scalars, the direction in a second pass (18 us; its 31 sums reduced together, not one
  block reduction each). The next line search's first trial rides in the update's graph and is taken back when the
  tests stop the run; the kernels read the step and write their partial sums straight to pinned host memory (no copy
  nodes: 108 -> 82 us an evaluation at 1,170 atoms). Held to host liblbfgs on the same energy at 3, 10, 30 iterations
  and to convergence: the same evaluations and energies to the printed digit.
- **The pair kernel**: tiles of 32 x 32, a warp a row of up to three (one below 3,000 tiles: fewer warps lose more than
  the atomics saved), positions in float from each block's origin, j forces by shuffle; then the pair's arithmetic cut
  to what it needs (x_i plus the origin offset once a tile, q, sigma/2 and sqrt(4 eps) packed per atom, rsqrt.ftz,
  FMAs) - 467 -> 15 us at 1,170 atoms; at 7,516 the first tiled version's 258 -> 123 us. Measured and not the lever: a branch-free path for full
  tiles and float energy sums a tile (nothing); the atomics after the rows (2 us of 150). What is left is issue-bound
  FP32: 28 M pairs an evaluation, no cutoff, as AlphaFold's NoCutoff asks.
- **The bonded terms** fused into one kernel on a second branch of the graph, beside the pairs.
- **The clash check** on the GPU (24 -> 1 ms at 494 residues, 77 -> 1.7 at 816): the same residues on 12 structures.
- **The host's bookkeeping**: atom names and classes interned (buildSystem 24 -> 12 ms, the same term lists to the last
  digit; the cleaning's (chain, residue, name) map and its hydrogen-definition scan likewise, the cleaned structures
  byte-identical).
- cf-af2 holds its capture lock (CAPTURE_MU) around the relax - it allocates and captures graphs, which would break a
  --multi thread's capture (the committed relax allocated unlocked too); every copy that feeds a stream goes on that
  stream (cf-af2 builds with a per-thread default stream). Two --multi lanes, six relaxed jobs: all clean.

Not bit-reproducible run to run (atomics; the hydrogens' 50-iteration minimization amplifies the last bits): structures
0.001-0.006 A apart (three runs each of 6MRR, 1TIM, 5CAJ, one seed), against DeepMind's own 0.026-0.045.

Double-checked the same day: the hydrogens' GPU terms against the committed host formula (energy 1e-8, forces 6e-7 on
three structures); the masked minimizer against host liblbfgs (same status and evaluations, <= 2e-4 A after 50
iterations, fixed atoms unmoved); a tolerance-0 run to line-search failure (same status, 0.002 A); amber energies with
disulfides and two chains (1e-6). An independent review of lbfgs_gpu.cuh and relax_gpu.cuh found no bug; its two
notes taken (the relax's streams non-blocking; the far exceptions' comment, which overstated "exact"). 5CAJ minimizes
into two basins here (-6083 at 0.023 A from DeepMind's relaxed, -6048 at 0.061, 5:3 over eight runs - the committed
binary alike); DeepMind's own eight spread -6059..-6092, 0.046-0.076 A - wider than the three runs the README had.
af2_reference.py fell back to the installed ColabFold fork when --deepmind-relax named a directory without
DeepMind's files (it produced -5800 and 0.11 A, a different relax); it refuses now.

## NPT: the barostat inside the graphs (2026-11-23)

DHFR at 1 bar, MonteCarloBarostat every 25 steps, omm's integrator: 835 -> 1115 ns/day (NVT 1501, cuPotential with
its own barostat 1310); omm's force under OpenMM's integrator 725 -> 811. Density over 120 ps: 1023.9 kg/m^3 (omm's
integrator), 1024.4 (stock OpenMM), 1024.3.
- **Graphs between moves.** OpenMM's barostat counts its updateContextState calls and moves on every 25th. The
  integrator takes that step directly (the barostat and omm's force see the move as on any direct step) and the 24
  between as one graph (graphs cached by length: the first alignment's 22 too), then moves the barostat's counter on
  with 24 calls that cannot fire. The graphs stay across a new box: omm's force reads its box from the device, and
  the step kernel's box constants are rewritten when it changes (a periodic custom force beside a barostat takes the
  box as a launch argument: then one at a time). 835 -> 888.
- **The scale.** OpenMM's scalePositions takes a thread a molecule and walks its atoms serially - DHFR's chain is one
  thread over 2489 atoms, twice: 540 us a move, more than the 24 steps' graph's half. OmmBarostat.cuh subclasses
  OpenMM's CommonApplyMonteCarloBarostatKernel (its save, restore and kinetic energy kept) and scales in parallel
  (each atom's position into its molecule's centre by atomics, then each atom moved): 19 us. Registered for the CUDA
  platform's ApplyMonteCarloBarostat kernel, given to a context only when its System has omm's force.
- **No rebuild after a graph.** The force took the run's two reorder-count steps (its graphs move the count without
  calling it) for positions set from outside and rebuilt at the barostat's first energy; the integrator now sets the
  count it last saw after each graph. With the scale: 888 -> 1040.
- **setBox's host.** The PME window's transform at each mesh frequency was evaluated on the host every new box (190 us
  a move): its argument has no box in it (2 pi |f| / L * P h / 2 = pi P |f| / n), so it is cached and only the factor
  P h / 2 scaled. 1040 -> 1117.
- **Measured and not taken: the list kept across a new box.** Each move still rebuilds the list twice when rejected
  (the trial box, then the old) - ~350 us of GPU a move. Kept instead: each atom's references moved by its slot's
  image times the change (the slot frame then measures displacement exactly), the groups' re-sort z scaled with the
  box and the z bins rebuilt, the searches' slack raised by the change and the half skins cut by half of it (a pair
  across the box's face is x_i - x_j + L apart: it moves by the change with neither atom moving). Under a barostat's
  near-affine moves it matched a rebuilt list at the control's level (forces 1e-7; largest atom 0.001 kJ/mol/nm at
  0.3-1.9%) and gained 5% (1117 -> 1172); with the atoms left where they are and the box shrunk 0.5-1% it missed pairs
  (largest atom 0.017-0.09 kJ/mol/nm against 0.002), and a barostat's protein moves rigidly, a small case of that. The
  cause was not found; reverted. test_integrator.py's box-keep (a 0.02 nm skin, affine and fixed-atom changes, per-atom
  against the rebuilt-vs-rebuilt control) is the bar for another attempt. On the way, a lesson in the metric: shrinking
  the box with the atoms fixed by 1.5% pushes atoms at opposite faces into each other - forces of 1e6, whose float
  rounding (differences of exactly 0.5, 1, 16) read as missed pairs until the differences were seen to be powers of two.

**The order-4 spread, measured and not taken.** omm's mesh window is a prolate spheroidal function over P points an
axis (P = 5: 125 an atom; cuPotential's B-splines take 64). P = 4 at the mesh the split asks for reaches only 7e-4
(DHFR forces against OpenMM at 1e-6; P = 5 3.1e-4, cuPotential 3.9e-4) whatever the window's shape (c1 6-12) or the
split's (c 8-11). With the mesh oversampled and the shape retuned the error falls - c1 = 11, 1.875x the mesh's points
an axis: 4.1e-4; 2.25x: 3.6e-4; 2.5x, c1 = 11.5: 3.3e-4, never under P = 5's - and the FFT and the spread's tiles grow
with the mesh's cube: DHFR 102.8 -> 107.8 / 112.0 us a step, Cellulose 1308 -> 1358 / 1403, STMV 3160 -> 3410 (at 2.25x
its tile passes the 160 KB the spread takes). Halving the points an atom costs more than it saves once the mesh must
grow to hold the accuracy; P stays 5.

## Parity with OpenMM's NonbondedForce: the Ewald error tolerance (2026-11-24)

omm took one accuracy (3.1-3.6e-4) and refused a tolerance under 4e-4. Now the tolerance is a bound, as OpenMM's PME
means it (and keeps it less well: DHFR at 5e-4 6.3e-4, at 2e-4 2.6e-4). The error is set mostly by the split's shape c
(the real-space truncation, and the mesh, which grows with c), the window (P points, shape c1) keeping up; P = 6 at
c = 8 / 9 / 9.99 / 11 / 12 floors at 1.6e-3 / 6.6e-4 / 2.8e-4 / 1.2e-4 / 7.2e-5 whatever c1, and past c = 12 it rises
again (the float mesh). Four tiers, each measured on all five systems (OmmForce.cu's accuracyFor): >= 4e-4 the default;
P 5, c 11, c1 11.5 (1.8-2.4e-4, +0-1.5% a step); P 6, c 11, c1 13 (1.0-1.3e-4, +2-9%); P 6, c 12, c1 13 (7e-5 on DHFR and
JAC, 1.1-1.25e-4 on the three whose references stop at 1e-5..3e-5; +3-11%). Under 1e-4: refused. The loose side buys
nothing: a smaller c shrinks the FFT, not the spread (P^3 an atom), and P = 4 cannot hold 5e-4 at any c.

Found on the way: the spread tile's width was ceil(CG nm / ncx) computed in float at setup and in double in setBox; an
exact integer rounded up on one side only, and setup refused ApoA1 and Cellulose at c = 12 as "the box changed shape
too far for the spread tile" - and a barostat run landing on such a ratio would have exited. In integers both places now.

**The LJ switching function** (2026-11-24): OpenMM's S = 1 - 10x^3 + 15x^4 - 6x^5 on each pair's LJ past the switching
distance (the exceptions unswitched, as OpenMM's), in the list's pair kernel, the overflow atoms' and the sorted
layout's (shortrange.cuh's ljSwitch: fr S - E S' / r); the dispersion correction OpenMM's own, through the switch. DHFR
switched at 0.75 and 0.85 nm, with and without the correction: forces 3.12e-4 and energy +0.59 kJ/mol from OpenMM's
PME in double - the default's numbers exactly, where the switch itself moves the energy 19 kJ/mol. Off, the branch costs
nothing measurable (1501 ns/day). openmm/test_parity.py: setting by setting against stock OpenMM.

**Global parameters, parameter offsets, updateParametersInContext** (2026-11-24): OpenMM's alchemical mechanism - a
particle's charge, sigma and epsilon (and an exception's) plus a context parameter times a scale - taken as OpenMM
takes it: at a new value the effective parameters go to the device (the charges, the LJ - and into the slots' copy at
once, so a captured graph's next replay reads them; omm's integrator takes direct steps after setParameter anyway, so
the force sees the change on a step it is called on), with the self and background energies. The dispersion correction
follows OpenMM's rule, which this measured: through setParameter OpenMM keeps the one computed at the context's
creation (its offsets at their defaults: from 0.2 to 1.0 on DHFR's 300-atom region the energy sits 78.7 kJ/mol off a
fresh context's - exactly disp(0.2) - disp(1.0)), and updateParametersInContext recomputes it. omm did the physical
thing first and differed from stock by that; it does OpenMM's now. updateParametersInContext the same way, applied at
once (a run of graphs reads the device); from Python through a C entry point taking the changed NonbondedForce and the
Context as SWIG pointers (omm_openmm.updateParametersInContext - there is no Python class for omm's force). Held: an
update before the first evaluation (the engine's setup read the context's copy of the force and lost it - the
parameters are held from initialize now). test_parity.py: lambda 0.5 / 0.2 / 1 / 0 against stock at 3.1e-4 and +0.6
kJ/mol each; an update 3.1e-4 and +0.62 (it moved the energy 3646); a setParameter and an update partway through a run
under omm's integrator 2.5e-7 nm from a context made with the new values (control 2.3e-7); the Reference platform's
delegate exact.

**The reciprocal space in its own force group, and no direct space** (2026-11-24): NonbondedForceImpl's rule - the
direct space in the force's group (and only with setIncludeDirectSpace), the reciprocal in its own group if it has one -
passed down as a part mask: the engine's forces() takes the mesh, or the pairs with the overflow atoms and the
exceptions (which carry the excluded pairs' mesh corrections), or both; the ordinary path keeps a graph per part set.
The constants as stock puts them, measured on two charges in a box: the self and background energies with the
reciprocal group (stock's direct group reads 0 without the dispersion correction), the dispersion correction with the
direct one. The two groups are omm's split, not OpenMM's: on DHFR omm's reciprocal forces are 0.041 of the whole where
OpenMM's are 0.088 (a smoother slow part), and the groups' energies differ from stock's by 915269 kJ/mol each way (the
two splits' self terms) while summing to it. test_parity.py: the groups summing to the whole at 1e-7, the whole against
OpenMM at 3.3e-4 and +0.59 kJ/mol; no direct space exactly the reciprocal group; MTSIntegrator in NVE (reciprocal at
4 fs, the rest at 2) drifting -0.2 kJ/mol/ps with fluctuation 7.4, stock -0.8 and 6.6. Speed: DHFR under
MTSLangevinIntegrator 846 ns/day against plain LangevinMiddle's 1104 (stock: 547 against 657) - OpenMM's custom
integrator costs more than half a mesh saves at 4 fs; omm's lead holds. The ordinary step is unchanged (1500 ns/day
with omm's integrator).

**More than one context a process, more than one omm force a context** (2026-11-24): OpenMM makes each Context a CUDA
context of its own (cuCtxCreate in libOpenMMCUDA), and the engine's __constant__s are per CUDA context - so contexts
were never sharing device constants; what tied omm to one force a process was host globals between the force and omm's
integrator (the active engine, its reorder count, the dynamics-only flag, the join event). Those are a registry keyed by
the CudaContext now (OmmShared: each force's link, the flag, a generation that moves when a force joins or leaves so the
others capture again). Two omm forces in one context share its constants: the engine keeps them whole in pinned mirrors
(every write goes there and is uploaded from there), and with another engine beside it each evaluation starts with the
upload (two memcpy nodes in a graph), and runs on OpenMM's stream rather than forked. test_parity.py: two contexts (the
default and a switched one) evaluated in turn, each 3.12e-4 from stock; the NonbondedForce split into a charge force at
0.9 nm and an LJ force at 1.0 switched (its own group: OpenMM's rule of one cutoff a group), 3.12e-4 and +0.59 kJ/mol;
omm's integrator over the split force 6.2e-7 nm from one force after 100 steps (two runs of one: 6.4e-7). Speed alone
unchanged (1500 / 1090 ns/day).

**The reaction field, and exceptions at the atoms' own positions** (2026-11-24): CutoffPeriodic is OpenMM's reaction
field, qq (1/r + krf r^2 - crf) inside the cutoff - which is the pair kernel's form qq (1/r - Pg(u)/rc) with
Pg = rc crf - krf rc^3 u, so it is the same list and kernels with a degree-1 polynomial and no mesh (setup and setBox
skip it; no self or background energy). Stock's rules, measured on two charges: excluded pairs nothing, exceptions their
own Coulomb and LJ at any distance, no self term. DHFR at the default dielectric, at 1 and switched with the dispersion
correction: omm's forces are exactly as far from stock's double as stock's own mixed precision is (2.2e-5; 4.4e-4 at
dielectric 1, where the force does not go to zero at the cutoff and a pair at the edge falls on either side), energies
within 0.02 kJ/mol. And the exceptions: omm took each at the nearest image, where OpenMM's default
(setExceptionsUsePeriodicBoundaryConditions false) takes the atoms' own positions - the same for any whole molecule,
not for an exception between atoms imaged apart. Both now (the own positions as the slot plus its image at the
rebuild); and with the mesh the excluded pair's share is taken at that same displacement, as OpenMM does - measured:
the share at the nearest image with the term at the own positions was 1.8 kJ/mol off stock on five exceptions between
protein atoms and far waters, and both at one displacement +0.59, the default's figure.

**CutoffNonPeriodic and NoCutoff** (2026-11-24). NoCutoff: every pair (allpairs.cuh) - 32-atom tiles, a warp a tile
pair, the j atoms in shared memory and their forces rotating round the warp; every exception masked inside its tile
from host-built 32-bit masks, never computed and subtracted (a bonded pair's LJ is ~1e6 kJ/mol: the difference of two
float sums would be the error budget); the energy summed in double (in float, the whole DHFR's was 2.6 kJ/mol off).
CutoffNonPeriodic: the reaction field's pair list, in an internal box each width 1.5x the extent + the cutoff + 2 nm,
so no image is within the cutoff. Three things keep it right however the atoms move: ommIn's bounding box (its last
block compares it with the box's width less the cutoff) sets a device flag past which the list's own pair kernel
takes every pair within the cutoff tile by tile instead (one launch either way: groupForcesT's FB variant) - a
setPositions moves OpenMM's reorder counter by one, like a step, so a jump is not seen on the host first; the extent
published to mapped memory, and the engine built again in a bigger box at the next direct call (omm's integrator steps
directly when a force asks); and before each host-side rebuild the positions' column layout checked against the
slots (a spread molecule's groups close early at gaps). Found on the way, in the periodic code as much as here: an
atom's exception partners in more than EXG = 16 groups lost the rest of its exclusions, silently, until a check 100
calls later (a sparse layout, 3x spread: forces 8e-3 off) - such a slot is marked now and the list build walks its
partners itself; and an energy evaluation, which synchronises anyway, checks the engine's flags. The engine frees its
memory (a destructor: it had always gone with its CUDA context).
DHFR's solute in vacuum (2489 atoms) and the whole system, against stock in double (stock's mixed-precision error
beside): NoCutoff 5.33e-5 (5.33e-5) and 2.20e-5 (2.20e-5), energy within 0.01 kJ/mol; CutoffNonPeriodic 5.36e-5,
switched 5.33e-5, whole 2.38e-5, each stock's own; the solute spread 3x through setPositions and back 1.5e-6 / 5.4e-5.
NVE under omm's integrator: drift +6.8 and +2.2 kJ/mol/ps (stock +4.4, +0.6), fluctuation 17.8 and 20.7 (49.5, 20.4).
Speed, ns/day (stock / omm's force under OpenMM's integrator / with omm's): solute NoCutoff 2930 / 2446 / 2908,
CutoffNonPeriodic 2858 / 1827 / 2621; whole NoCutoff 154 / 123 / 128 (the tile kernel is FP32-bound at ~225 Gpair/s,
70% of the A100's issue for its ~32 operations a pair; a variant with fewer selects measured the same), CutoffNonPeriodic
939 / 919 / 1588, CutoffPeriodic 870 / 1165 / 1572. The small solute is per-evaluation overhead: ommIn's extent and the
fallback were a kernel each (4 and 2.7 us of a 97 us step) and are folded in.

**Small and all-pairs speed** (2026-11-24, later). Five things, each measured.
- *An all-pairs path for an evaluation.* NoCutoff and a small CutoffNonPeriodic system skip the list's machinery
  (forcesAllPairs: the pair kernel and the exceptions, concurrently on a second stream, then ommOut zeroing as it
  writes).
- *CutoffNonPeriodic below 5,000 atoms takes every pair* (the cutoff in the pair kernel) rather than the list in its
  internal box. The crossover was measured on TIP3P droplets (us a LangevinMiddle step, all pairs / list; stock beside):

  | atoms | all pairs | list | stock |
  |---:|---:|---:|---:|
  | 774 | 46 | 91 | 44 |
  | 1,692 | 56 | 105 | 50 |
  | 3,222 | 74 | 115 | 102 |
  | 5,310 | 132 | 129 | 117 |
  | 8,301 | 229 | 133 | 137 |
  | 12,255 | 444 | 145 | 157 |
  | 21,384 | 1214 | 184 | 174 |

  Every system took all pairs for one session, and whole-DHFR CutoffNonPeriodic fell to 117 ns/day.
- *Work items along a row.* A warp takes a run of up to 8 tile pairs along one row, its i forces in registers and
  landing once, where there are 8 runs a warp or more; otherwise one tile pair a warp, numbered over the triangle so
  no warp walks the lower half. On 23,558 atoms this is 230 -> 254 Gpair/s, while a run of 8 on 2,489 atoms is 76
  against 106. The force atomics were 8 of the small kernel's 28 us.
- *rsq in float is rsqrt.approx.ftz.* rsqrtf wraps each MUFU in a three-instruction denormal fixup, and a squared
  distance is never denormal (OpenMM builds with fast math). With ir2 factored out of the force too, the tile kernel
  goes from 254 to 273 Gpair/s.
- *Measured and not taken:* two j atoms a step in two rotating chains of 16 (more instruction-level parallelism):
  225 Gpair/s large, 112 small, so the chain is not what bounds it. Occupancy 40 / 48 / 64 warps an SM: the same. The
  small kernel is one wave of 3,081 tile pairs at ~1,660 instructions each, issuing every ~9 cycles.

Then three more, and a regression found on the way.
- *The all-pairs path writes OpenMM's buffer itself.* The pair and exception kernels add 32.32 fixed point at each
  atom's OpenMM index (ommIn writes the map), so ommOut is gone - 2.7 us of the solute's ~30 us force. The sum is now
  also deterministic.
- *A CutoffNonPeriodic tile pair wholly past the cutoff* (the two tiles' boxes, by warp reductions) is skipped. A tile
  with neither diagonal, exclusion nor padding tests only the distance. This is worth ~1 us on the compact solute and
  nothing on a droplet: a solvent box's waters are not in spatial order, so every tile spans the droplet.
- *The list path's host check only after a jump.* Every re-sort outside a capture called outgrown(), which downloads
  every position (context.getPositions). Under OpenMM's integrator that came every ~10 steps. Whole DHFR
  CutoffNonPeriodic under OpenMM's integrator went 917 -> 1150 ns/day (stock 940). A routine re-sort keeps the device's
  checks: the extent each evaluation and layoutCommit.
- *Regression:* those two cutoff tile paths, compiled into the list kernel's fallback (groupForcesT's FB, which inlines
  the all-pairs body), cost whole DHFR CutoffNonPeriodic under omm's integrator 1550 -> 1460-1490 ns/day. The
  slowdown was spread over every kernel in the profile and showed in interleaved A/B, alternating two plugin builds in
  one sitting. Calling the fallback through __noinline__ (an 88-byte stack frame) recovered only half. They are behind
  a template flag now, off in the fallback; 1541-1559 against 1550-1553.

Now, in ns/day (stock / omm's force under OpenMM's integrator / with omm's):

| system | stock | omm, OpenMM's integrator | omm, omm's integrator |
|---|---:|---:|---:|
| solute NoCutoff | 2952 | 3095 | 4857 |
| solute CutoffNonPeriodic | 2863 | 2853 | 4370 |
| whole NoCutoff | 154 | 152 | 159 |
| whole CutoffNonPeriodic | 940 | 1150 | 1570 |
| whole CutoffPeriodic | 877 | 1164 | 1554 |

*OpenMM's positions where they are.* That was 26.8 us against stock's 26.0 for the solute's CutoffNonPeriodic force,
the difference ommIn (2.5 us), which gathers positions into system order. OpenMM keeps the system's own atom order
unless its own nonbonded utilities have a cutoff: ComputeContext::reorderAtoms, measured here. So with that order
(checked in setup, which no capture contains, and again at each reorder outside a capture), the all-pairs kernels
read OpenMM's posq directly, the charges from their own array, up to 5,000 atoms. OpenMM 8.4's own integrator
captures its steps too, so the captured graphs need the order known before the first capture. With a cutoff in
OpenMM's utilities a capture never takes this path, since a graph replayed across a reorder would read the old
order. test_parity.py's "nonperiodic order" covers it, including a TIP3P droplet that OpenMM does reorder (a
zero-energy CustomNonbondedForce with a cutoff): forces 1.0e-6 from stock's after 1000 steps. The solute's force is
now 25.2 us against stock's 25.3 (NoCutoff 21.1 against 23.8).
Two measured costs shaped it, both found by interleaved A/B:
- A runtime test for the separate charges in every position read cost whole DHFR CutoffNonPeriodic 5%, through the
  list kernel's inlined fallback, and NoCutoff on 23,558 atoms 2%. It is a compile-time variant now (QS), instantiated
  only in the all-pairs kernels.
- Past 5,000 atoms the kernel reading the charge from w is the faster, so ommIn stays there.

A list in an internal box is a poor shape for an evaporating droplet: hot molecules leaving keep the groups sparse
and the list rebuilding every step. A 1,692-atom TIP3P droplet on the list was 105 us a step against stock's 49. The
5,000-atom crossover keeps such systems on all pairs.

NVE drift under omm's integrator over eight velocity seeds (solute NoCutoff, 4 ps): stock -7.6 to +22.5 kJ/mol/ps,
omm under OpenMM's integrator -2.8 to +9.5, under omm's -1.9 to +12.8. The suite's NVE gates (nonperiodic-run, ljpme
run, mts) bound the drift by four standard errors of the fitted slope as well as by 20 kJ/mol/ps and three times
stock's. A fixed 20 was two standard errors on DHFR with LJPME (fluctuation ~50) and failed about one run in ten.

**Triclinic boxes** (2026-11-24). OpenMM's reduced form (a along x, b in x y; |b_x|, |c_x| <= a_x/2, |c_y| <= b_y/2).
Everything the engine lays out is in fractional coordinates now: columns are ranges of (f_x, f_y), a slot's position
is in the cell (each f in [0, 1)), z - which only c has - is the column's sort, so every periodic shift is an index
shift along one axis and the column search, the z runs and the spread tile keep their shape. Displacements take
OpenMM's own z-then-y-then-x reduction (wrap3; omm's integrator's constraint wrap too, in double); a list entry's image
code is that reduction as integers, which from slots in the cell runs to two boxes along x - 45 codes, 6 bits (slot << 6;
2^25 slots). The search's reach in f_x, f_y is the sphere's (|grad f|) plus the group box's corners, and a triclinic
column is tested against it as a rectangle in (f_x, f_y) (the rectangular box keeps its circle). The mesh is in mesh
units t = n f: the window along the box's own axes, the force through the Jacobian (F = -q J^T g), the influence
function over the reciprocal lattice (k = 2 pi M m) with the window's transform in mesh units ((P/2) chihat: the h's
cancel). Two things measured. The mesh along a lattice vector's LENGTH, not the diagonal: the mesh's frequencies are a
parallelepiped whose inscribed sphere is pi n_k / |a_k| along each face - from the diagonal, DHFR in a dodecahedron
(c 6.8 nm long, 4.8 high) was 8e-4 from PME at any tolerance. And a triclinic box 1.2 times as many points: Coulomb
force error in the relaxed dodecahedron / octahedron by length alone 9.2e-4 / 7.1e-4 (rectangular DHFR 3.4e-4), at 1.1
5.4e-4 / 4.8e-4, at 1.2 3.4e-4 / 3.5e-4 - where 1.25 moves the rectangular box only to 3.1e-4 (it is not
resolution-limited; a skewed mesh is). The test systems: DHFR solvated by Modeller in each shape, relaxed with stock
(minimised, 10 ps) and cached (tools/systems.py: dhfr-dodec, dhfr-octa). test_parity.py's whole suite on each: every
case ok (PME 3.09e-4 / 3.19e-4, the exact methods at stock's mixed-precision error); test_integrator.py's too (NPT,
the kept list after a box change, graphs, TIP4P sites). NPT in the dodecahedron: stock 1037.2 kg/m^3, omm 1038.9 (both
still settling from Modeller's box). ns/day stock / omm's force / with omm's integrator: dodecahedron 697 / 1096 / 1479,
octahedron 665 / 1077 / 1420. Rectangular unchanged: DHFR 3.12e-4, 1490; ApoA1 2.87e-4, 422 / 507 (before 424 / 511);
STMV 53.4 (53.6).

**LJPME** (2026-11-24). Stock's, measured on two atoms at 1e-6 first: inside the cutoff a pair's LB LJ, its energy
shifted by its LB LJ and C6 g(beta rc)/rc^6 at the cutoff (C6 = 4 sqrt(eps_i eps_j) sigma_i^3 sigma_j^3, geometric; g = 1 -
e^-x (1 + x + x^2/2), x = (beta r)^2); past it -C6 g(beta r)/r^6 from the reciprocal sum; the switch on the LB LJ alone
(the shift unchanged); excluded pairs nothing, exceptions their own LJ; the dispersion correction ignored. omm: a second
mesh over the same window and plans, spreading c = 2 sqrt(eps) sigma^3 (C6 = c_i c_j), its influence function the
dispersion kernel's transform, -(pi^3/2 beta^3 / V) f(|k| / 2 beta) / W^2 with k = 0 kept (OpenMM's -pi^3/2 beta^3 / 6V (sum
c)^2); the self term +beta^6/12 sum c^2; each pair inside the cutoff adds C6 g/r^6 back - a degree-11 polynomial in
u = r^2/rc^2, fitted at setup (~1e-5 of its largest in fp32 Horner, derivative too) - in the list kernel's LJPME variant,
the overflow path and, for exceptions, the exception kernel (the function itself past the cutoff). beta = 2.9 / rc: of
2.6 / 2.9 / 3.2 / 3.5 the best at both 5e-4 and 1e-4 against stock converged (forces 3.2e-4 and 7.6e-5) - the split's
missing tail below it, the mesh above. The shift was first taken in its limit (C6 / rc^6), which put the energy +8.7 from
the converged - but the direct energy then jumps at the cutoff by C6 (1 - g(beta rc))/rc^6, ~1% a pair, and NVE drifted 5x
stock's; at OpenMM's own shift, at omm's beta, each pair is continuous and NVE matches stock's (drift a few kJ/mol/ps
either way), and the energy is +30.6 from the converged - stock's own at its default tolerance is +73.8. With a given
alpha (setLJPMEParameters) omm takes it: +1.9 kJ/mol and 3.1e-4 from stock at that alpha. test_parity.py ljpme: switched,
given alpha, exceptions at the nearest image, the reciprocal group (sums to the whole at 1e-7), offsets, both triclinic
boxes (3.1e-4, 3.2e-4), NVE. ns/day stock / omm's force / with omm's integrator: DHFR 475 / 870 / 1105, ApoA1 177 / 360 /
417.

**Several GPUs a context, and given PME parameters** (2026-11-24). A context over several devices (DeviceIndex "0,1"):
omm's force runs on the first device's CudaContext, whose force buffer OpenMM's multi-device kernel sums the others'
into after the forces are computed. The one hazard is ordering: OpenMM clears each device's buffer on that device's own
work thread while omm's force is called on the context's thread, so a force added before the clear would be lost - the
force flushes the first device's work thread first (and the sum, issued on that thread afterwards, is ordered after
the force's kernels on the same stream). Tested on this one A100 with DeviceIndex "0,0" (OpenMM's multi-device path,
two contexts on one card): five evaluations 3.12e-4 each, 100 steps of OpenMM's integrator 6.1e-7 nm from one device
(one against one 6.3e-7); omm's integrator refuses such a context by name. Given PME parameters (setPMEParameters): omm's
split is its own, so it reads them as the accuracy they imply, OpenMM's NonbondedForceImpl::calcPMEParameters inverted
- 0.5 exp(-(alpha rc)^2) for alpha and (2 alpha L / 3 n)^5 for each grid, the coarser - and holds its forces under it
(3.2 /nm with 72 points: 2.1e-4 implied, 1.2e-4 measured), refusing what it cannot reach (3.5 /nm, 128 points: 2.5e-5).

**Two more gaps, from a sweep for what was left** (2026-11-24). omm's integrator drew its noise from a counter of its own,
from 0, which a checkpoint does not hold: three runs loaded from one checkpoint ended 0.11 nm apart after 200 steps. The
counter is the context's step count now (which the checkpoint restores): 1.05e-5 nm apart, stock's integrator and force
2.7e-5. And the stock-kernel fallback was registered for Reference and CPU only, so a System with omm's force could not
be made on OpenCL; it is registered for every platform but CUDA now. Checked and not gaps: OpenMM 8.4's NonbondedForce has
no parameter derivatives; the anisotropic, membrane and flexible barostats run with omm's force (volumes and energies
stock's after 6 ps); a double-precision context gets omm's float forces (7e-5 at 1e-4, stock's double 1.3e-4).

**Sizes, and errors as exceptions** (2026-11-24). Every engine error ended the process (exit(1): a Jupyter kernel gone);
they are exceptions now (omm::fail, the CUDA check too), handed on by the plugin as OpenMMException and caught by
omm-md's main. And three limits stock does not have: a box under twice the cutoff and skin (2.14 nm at a 0.9 nm
cutoff; stock takes 1.8) - the skins chosen are cut to fit, a tenth to spare, and given ones that do not fit are refused;
4096 columns (the sort key's 12 bits: ~29 nm square) - 16 bits now, z quantised to L/65536 (it orders a column and finds
its gaps), and wider columns past 65536; 1024 atoms a column (~50 nm of water) - COLMAX 2048, and narrower columns if
the fullest at the start holds over half. Testing the small box found a bug: the column search capped its reach at
(n - 1)/2 columns a side, so a box of an even count of columns (a 2 nm box: 4) never visited the opposite one - pairs
one column apart across the box missed, forces 2.5e-3 and -29 kJ/mol off; each column once now, all of them when the
reach spans the box (large boxes visit the same set as before). And a water box's dynamics-only evaluation has no
exceptions left (every one between atoms SETTLE holds), a zero-block launch, which broke the integrator's capture. 2.0
nm water box 7.5e-5 and +0.33 kJ/mol, and 2000 steps under omm's integrator; DHFR tiled 1x1x10 (235,580 atoms, 62 nm tall)
3.46e-4, 6x6x1 (848,088, 37 nm square) 3.48e-4; a box squeezed under twice the cutoff between steps raises. DHFR,
ApoA1, STMV speed and accuracy unchanged.

**No evaluation wrong for want of room** (2026-11-25). The engine's rooms - a group's list (lcap), a group's candidate
groups (GCAP), a spread tile (tileW), a column's sort (COLMAX), the slots (maxSlots) - were checked every 100 calls
(every 4 graphs under omm's integrator) and an overflow ended the run; in between, forces were wrong. Each is
self-correcting now, inside the evaluation that meets it: a group whose candidates or list overflow is marked (buildLists)
and its half of the pairs computed from the columns by the pair kernel's own warp (directPairs - the overflow atoms' path,
generalised: OpenMM's terms with energy), and the host grows the lists at the next check (stale until rebuilt: the
force rebuilds, omm's integrator steps directly and captures again); a spread tile past its room is listed and spread
by spreadSpill (one block a pass, returning at once with none: inside spreadTile its registers took the kernel from 32
to 64 and ApoA1 lost 18%; in passes over the tile, spills cost 2%; 32 blocks cost DHFR 1.5%, one block 0.7%); a re-sort
computes its layout into scratch and takes it only if it fits (layoutCommit) - else the old layout stays, relisted
from where the atoms are, and the engine is built again at the next check; after a jump (a box changed, positions set)
the host checks the layout before the forces, the old one being no guide then. Re-sorts stay inside omm's integrator's
graphs (keeping them out cost ApoA1 18%: atoms drifting from their columns). And a barostat squeezing a small box: the
list's reach is a device constant now, the skins cut to fit (a tenth to spare) as the box narrows and grown back as it
widens; only past twice the cutoff (stock's bound) is it refused. test_parity.py overflow: a 0.8 nm skin set at a third
of the density, then the density restored - 944 groups past their room, 2.84e-4 in that evaluation, the list grown to
3936 and 2.84e-4 in the next; a shear (x moved 0.4 sin(2 pi z / L)) past the spread tile's room 1.7e-4; slabs (0.3 nm, 0.6
apart) past the slots at a rebuild 1.3e-5; the 2.0 nm water box squeezed to 1.86 7.9e-5. Speed: DHFR 1475 / 1092 (omm's
integrator / OpenMM's), ApoA1 506 / 421, STMV 53.0.

**Double precision** (2026-11-25). omm computed in float whatever a context asked for and refused tolerances under 1e-4.
Now a double context, or a tolerance under 1e-4, takes double kernels: the slots' positions and forces in double (from
the caller's double positions and charges), the pair kernel, the overflow and direct paths, all-pairs and the exceptions
templated on the precision (the float instantiations compile to what they were: DHFR 1472 / 1090, ApoA1 506 / 422 after),
their constants in a double __constant__ twin (PCD: the split and LJPME's term to degree 20 - ~1e-13 of their largest
for shapes to 22, where float's degree 7 is its floor), and the mesh in double (MCD: the window to degree 20; a 64-bit
tile was past shared memory at the finer meshes, so each atom adds its P^3 weights with global double atomics; cuFFT
D2Z/Z2D; the influence function stored in double). The list stays in float: it only decides which pairs are near, with a
skin's slack. Tiers below 1e-4: first chosen on 1,200 random charges against numpy's classical Ewald (P 8 c 12 8.4e-6, P 8
c 21 5.4e-7, P 10 c 18 6.1e-8) - but DHFR was 2-5x worse at those, so swept again on DHFR in double against stock's classical
Ewald at 1e-8 (its PME at 1e-8 returns garbage, energies of 1e31, and at 1e-7 is good only to ~1e-7): P 8 c 15 c1 16
3.4e-6, P 8 c 24 c1 17.6 5.9e-7, P 10 c 24 c1 21 7.9e-8, the floor ~8e-8 from c 21 up at P 10; 0.6 / 0.6 / 0.9 ms an
evaluation. Under 1e-7 refused. test_parity.py double (the NonbondedForce alone: in a mixed context OpenMM's own bonded
forces are float's, 2e-5 of the whole) and the whole suite with --precision=double: every case ok, the exact methods
6e-8 from stock's double (stock's mixed 2e-5). DHFR in a double context 561 / 650 ns/day (OpenMM's integrator / omm's),
stock 316; NVE 2 ps drift -6.5 kJ/mol/ps, fluctuation 2.1 (stock -3.5, 5.7). omm_openmm.NonbondedForce takes the mesh by
hand now (window_points, split, window_shape: an expert's setting, as the skins are).

**omm's integrator, past its own kernel** (2026-11-24). It refused single precision, constraint clusters other than
waters and X-H stars, a context over several GPUs and (without a kernel registered) every platform but CUDA. Each is
now stepped by OpenMM's LangevinMiddleIntegrator kernel, held by the integrator with its settings - OpenMM's own step
loop, omm's forces evaluated as under any of OpenMM's integrators (dynamicsOnly never set). getKernelNames names
OpenMM's step kernel, which every platform has; CUDA's still gets omm's in initialize. The refusals that mean "not this
kernel" are OmmNotNative, caught there; anything else (graphSteps < 1) still throws. Against OpenMM's integrator with the
same seed, in nm after 100 steps (control: OpenMM's against itself):
- single precision: 4.5e-6 (control 4.1e-6);
- 530 H-H constraints added to DHFR's stars (HAngles' shapes, CCMA's): 6.1e-7 (6.5e-7);
- the CPU platform, 10 steps: 6.1e-9 (6.7e-9);
- two devices: 6.3e-7 (6.1e-7).

**Past omm's reach, OpenMM's kernel** (2026-11-24). A tolerance under 1e-7, or given PME parameters implying one, was
refused: at construction, and in setup from the box. Now OmmNonbondedForceImpl::initialize gives such a force OpenMM's
NonbondedForce kernel, through the delegate the other platforms use, with the reason printed. Its forces are stock's to
the bit (test_parity's pme-parameters past and tolerance 1e-8). Stock's own PME breaks there: DHFR at 1e-8 in mixed
precision has an energy of 1.1e16 kJ/mol, and omm now reports the same. That is parity, chosen over the old refusal.
The run-time check stays for a box squeezed past reach since setup, which a kernel cannot be swapped for mid-run.

**Tall boxes** (2026-11-24). The float spread's tile holds a column's whole height in shared memory, so a box past
160 KB of it was refused: tileW^2 x nz x 4 bytes, 9 points across at the default accuracy, so ~505 mesh points or
~130 nm on DHFR's spacing. The same refusal came for a box reshaped past the tile it was set up with. Both now spread
without tiles (spreadDirect: a thread a slot, global atomics, the double mesh's way). DHFR tiled 1x1x24, 149 nm tall
and 540 mesh points, refused before: 3.5e-4 from stock's at 1e-5. The README's ~100 nm limit was an estimate. 124 nm
(1x1x20) had always fitted.

**Cellulose against cuPotential, kernel by kernel** (2026-11-24; omm-md 130 ns/day, cuPotential with its integrator
148). Per step, from nsys with graph nodes traced:

| | omm | cuPotential |
|---|---:|---:|
| short-range pairs | 735 us, plus 145 for the overflow atoms computed directly | 661 (its autotuned piece kernels), plus 62 for the exclusion cancel |
| spread | 177 | 55 (order 4) |
| interpolate | 62 | 113 |
| integrator | 142 | 69 |
| bonded | 120 + 61 for the slot sums | 104 |

The integrator's 142 us is off the critical path: sorting the units by shape (one constraint branch a warp) gained
3 us of 1327, and 128-thread blocks lost 5. Not taken. What separates the two is the pair kernel with its overflow,
and the spread's 125 points an atom against 64. The order-4 study above is why the second stays.

**Exception pairs in updateParametersInContext** (2026-11-24). OpenMM's NonbondedForce refuses to change which particles
an exception joins, or how many exceptions there are, in a live context. omm's force refused the same. The kernel now
keeps its own copy of the pairs. When an update changes them it is set up again at the next evaluation, because the
exclusions are part of its layout. omm's integrator is told through the link's wantsDirect and the shared generation,
so its graphs are dropped and that step is taken directly, setup being no thing to capture. test_parity's update-pairs
adds two exceptions to DHFR (one with a pair term) and moves one: 3.1e-4 from a context made with the changed force,
and mid-run under omm's integrator 2.2e-7 nm after 60 steps, against a control of 2.2e-7. Where OpenMM's kernel computes
the force (other platforms, accuracy past omm's reach), OpenMM's refusal stands.

**What a cluster-pair list would buy, measured first** (2026-11-24). The pair kernel's j forces are three global atomics
an entry. A cluster-pair list (j atoms in clusters too, their forces summed in registers) would remove most of them.
Its upper bound is the kernel with the j atomics removed (timing only, the forces wrong): Cellulose's pair kernel goes
908 -> 829 us under ncu, -9%, with compute throughput rising 75 -> 82% and L2 falling 51 -> 9%. That is ~65 us of a
1310 us step, ~5% - not the 12% to cuPotential. The kernel is bound by arithmetic, and the force term's polynomial is
already at float's floor (degree 6 in the force). cuPotential's pair kernels (ca_piece_*_tc16_force, autotuned by list
length) are named for 16-wide tensor-core tiles; distances on the tensor cores are a different design altogether, and
the one left that could close the gap.

## Closing on cuPotential on the large systems (2026-11-24, later)

Cellulose, omm-md, fixed skins 0.07 / 0.12 nm and 4096 overflow atoms, each change against the build before it,
interleaved: **1314 -> 1222 us a step (131.5 -> 141.4 ns/day; cuPotential 148.5)**. What the profile said first: the
GPU runs a step's kernels one after another whatever streams they are on (a kernel's blocks are handed out only after
the blocks of the one submitted before it), so a step is the sum of its kernels' work; a step with no list work was
1167 us, cuPotential's mean, and the list (a rebuild every 10 steps, 930 us; the overflow atoms' steps before it) the rest.

Taken:

- **The momentum in bins** (-33 us). The integrator's warps each added their momentum into one total: 14,000 double
  atomics on three addresses, serialised, 30 us of its 140 with nothing else wrong. Now 256 bins (a warp's by its
  index), summed and zeroed by the next step's gather. Found by stripping the kernel: without its constraints and
  random numbers it still took 130 us.
- **The pair kernel's first loads issued together** (-14 us): the list's length, its first entries and their atoms
  beside the group's own, where they were five waits one after another before a block's first pair (a kernel with no
  entries took 37 us, one pass of entries 84 more, each later pass 49).
- **The integrator's loads in four rounds and its unit records compact** (-8 us): a unit is its atoms and a shape (a
  table of a few tens: counts, bond lengths, inverse masses), 20 bytes for 80 and no inverse-mass array; the atom's
  half skin rides in its reference's w; no copy of the unconstrained positions (the velocity carries -x/dt through the
  constraints) and no charge rewritten. The kernel is bound by the bytes it moves once the atomics are gone.
- **Bonded slots numbered kind by kind** (-29 us): numbered atom by atom across the kinds, each kind's terms wrote a
  strided part of every atom's stretch; within a kind the writes are dense. termForces 120 -> 90 us and the spread
  beside it 177 -> 128.
- **A slot's atom in its w** (-8 us): the sum reads one array.

Measured and not taken:

- 12-byte slots: unaligned stores, termForces 137-173 us for 120.
- 32-byte position and velocity records: no change.
- The integrator in 64- or 128-thread blocks: no change.
- Every integrator load hoisted to the top (194 registers, 8 warps an SM) was -13 us, the four rounds (144 registers,
  12 warps) +6 - both measured before the momentum fix, when the atomics hid everything else. The four rounds were
  kept and the two were not compared again.
- Skipping a group's atoms no entry of a pass needs. The pair kernel's 690 us are ~330 of pair arithmetic (41 us a
  group atom: computing 6 of 8 statically is -84), 90 of j atomics, and the rest per entry (its loads); 60% of the
  evaluated slots are within reach. Entries sorted by the span of their masks would skip 22% of the evaluations, but a
  test an atom in the loop gave back only 16 us of the 75 (the branches cost the interleaving), and the sorted order
  cost 13 in locality. The LJ parameters' own load is 7 us: packing them with the position is not worth it.
- A cluster-pair list would not remove the j atomics after all: there is one triple an entry either way.
- The drift since the sort bounded from the reference check instead of read (16 bytes an atom): the bound is looser
  by the half skin, and the list build's wider search costs what the read saves.

**Kernels beside the pair kernel** (2026-11-24, later still). The overflow atoms' kernel ran for 230 us beside the pair
kernel without lengthening it: submitted first, with few blocks that all fit at once, where a kernel submitted later
waits until the earlier one's blocks are all handed out. Tried on the rest, each against the build before it:

- overflowForces from a counter on four blocks an SM (a warp took one atom on a grid of cap warps, which past ~2,000
  atoms did not fit at once: the pair kernel then waited behind it): kept, -3 us on Cellulose.
- termForces from a counter on one block an SM: a plain step 1090 -> 1049 us (the pair kernel starts at 108 us, not
  241, and takes 743 for 680), Cellulose 1221 -> 1205 on average, STMV 2948 -> 2910; two blocks an SM 1209, four 1227.
  DHFR and ApoA1 lose 0.5% to it, so it is used where the plain grid is over 16 blocks an SM.
- the slot sum fused into that kernel behind a count of blocks done: no change. The spread from a counter: +3 us.
  So the GPU is close to work-conserving here; what the first two gained was mostly the spread running alone.
- Bonded forces added atomically into the atoms, no slots: 1263 us for 1221, and 1257 with the terms interleaved so
  that neighbouring threads touch different atoms (the interleaving costs the slot version 120 us: its writes'
  locality).
- An overflow cap of 8192: no change; 16384 and 32768: 1259 and 1449 us. Graphs of 20, 100, 200 steps: 1244, 1208,
  1218 for 50's 1201.
- A kernel of the waters alone (three atoms, no shape to branch on): +21 us, as before.
- j forces a 32-byte sector each (timing only): the pair kernel 742 -> 921 us. The atomics cost by the sectors they
  touch, and neighbours in consecutive slots already share them.

Cellulose **143.7 ns/day (1202 us a step) against cuPotential's 148.2, STMV 58.8 against 57.9**, interleaved. What is
left on Cellulose is the list: a plain step is 1049 us, under cuPotential's mean, and the rebuilds (930 us every 10
steps, compute-bound) with the overflow steps before them are the other 150.

**The plugin's integrator** got the same two changes: the momentum summed by ommIntegrate into bins for the next step's
removal (a graph's first step still sums the velocities itself: they may have been set since the last graph), where a
pass over every velocity opened each step, and its loads in rounds. With the old build in one sitting: Cellulose 124.2
-> 130.5 ns/day, DHFR 1495 -> 1521. Its step on Cellulose is still 200 us longer than omm-md's: OpenMM's bonded kernel
(240 us for omm-md's 150), the exceptions (68, atomics), and the copies in and out of OpenMM's arrays (62 + 18).

## The list rebuild (2026-11-24, last)

Cellulose's rebuild was 1099 us (the candidate groups 374, their atoms 724) every 10 steps, and the re-sort every 50
another 500. Now **the rebuild is 886 us (303 + 583)** and the re-sort's extra 460; a step 1202 -> 1171 us:
**Cellulose 143.7 -> 147.3 ns/day (cuPotential 148.2), STMV 58.8 -> 60.9 (57.9), ApoA1 574 -> 588**, DHFR and JAC as
they were. Forces against OpenMM unchanged on all four systems. What the per-instruction profile (ncu, source
counters) said: the atom phase issues on 79% of its cycles, so it is bound by its instruction count (290 a pass of 32
candidate atoms) - and a quarter of its samples sat on two loads its "pipelining" did not pipeline.

Taken, each timed as the kernel's mean when it runs (nsys) and checked with --check:

- **The atom phase's loads really a pass early** (724 -> 673 us). A pass's records were loaded a pass ahead and then
  tested for validity in the same statement, so the warp waited there; and the candidate group's index was loaded and
  used at once. Now the index is loaded two passes ahead, the records one, and nothing is read before its pass.
- **Two sets of registers, alternating** (673 -> 630). With one, the compiler moved the record just asked for into the
  current pass's register straight after the load: 16% of the samples on one move. A pass now loads into the set it is
  not reading. The same in the candidate phase's box tests and in the overflow atoms' pair loop.
- **Two stages in the atom phase** (630 -> 592): the image and the box test, the atoms that pass (445 of 739 a group;
  342 become entries) packed through a ring in shared memory into whole warps for the 8 distance tests, the exceptions
  and the entry. Less than the count suggests (the first stage is still 100 instructions a pass), but the tests ran on
  every lane for the 6 in 10 that needed them.
- **The candidate phase** (374 -> 303): a column that ends before the group has nothing for a half list and is not
  searched (its two z searches were dependent loads); a group's box one 32-byte record, not two arrays; the column's
  coordinates without an integer division a lane.
- **The exception table written as far as it is read** (slotExclusions 318 -> 166 us a re-sort): its pairs and one end
  mark, where all 16 pairs a slot - 52 MB on Cellulose - were written. The slot's exception range, read by nothing since
  the filter, is gone.
- groupBoxes' loads before its stores (51 -> 32 us); layoutColumns' keys 8 at a time (107 -> 69); the exception table's
  first pair asked for before the distance tests; no image search for a group whose box, widened by the reach, is
  inside the cell (583 from 596).
- **The overflow atoms' pairs**: the slot's atom, LJ and position loaded together and a pass early (each waited for the
  one before behind a branch), and the exceptions walked only where the slot's filter says a partner's group might be
  this one. The last overflow step of a cycle +121 -> +102 us.

Measured and not taken:

- **Skins by speed** (an atom's half skin alpha base + (1 - alpha) base |v| / mean |v|, capped at 1.5 base, set at each
  build): the list 1.6-3.7% shorter and the rebuilds every 8.3 and 7.1 steps for 10 at alpha 0.5 and 0.3 - 1222 and
  1243 us a step for 1202. Over the 20 fs between builds an atom's speed does not say who will have moved.
- A column searched over the sphere's chord at its distance, not the diameter (the list search and the overflow
  atoms'): no change in either - the box tests of the extra groups are not what those phases wait for.
- Candidate groups tested against the group's 8 atoms, not its box: 93.4 -> 81.0 a group, where 64.4 hold an entry;
  the atoms it removes are ones the first stage rejects cheaply, for 8 tests a candidate - not written.
- Overflow caps of 6144, 8192, 12288 with the cheaper paths: 1170, 1171, 1187 us for 4096's 1170. Skins 0.06 / 0.12
  and 0.07 / 0.10, caps 1024 and 2048: all slower; the timing search still lands on 0.07-0.09 / 0.12 and 4096.
- A dual list (an outer list pruned every relist): the outer skin must cover the drift to the next re-sort, ~0.2 nm,
  which doubles its entries to what the build's candidates already are - argued from the counts, not built.

What a rebuild still is: 739 candidate atoms a group for 342 entries, each tested against 8 atoms - the groups'
granularity - at 0.81 instructions a scheduler cycle. A cycle on Cellulose is now 5 plain steps at 1049 us, three with
overflow atoms (+11, +47, +102) and the relist step at +855.

## The plugin's step on Cellulose (2026-11-25)

Standalone omm-md 147.3 ns/day, the plugin under omm's integrator 132.8: a step's kernels side by side (nsys, graph
nodes). OpenMM's bonded kernel started with the step, on OpenMM's stream, beside omm's positions in, gather and relist:
gatherSlots 20 -> 117 us, ommIn 38 -> 67, and the pair kernel - the step's long one - started at 416 us where omm-md's
starts at 212. Taken: OpenMM's stream waits on an event recorded after the relist (OmmForce.cu, `release`), so its
bonded kernel runs beside the pairs: 132.7 -> 138.8 (138.9 in the table's sitting); DHFR, ApoA1 and STMV within 1%.
Holding it only to the gather: 137.4. Not taken: the relist ahead of the mesh's fork as well (139.6, an engine flag for
0.4%). What is left against omm-md is work, not order: the exceptions' own kernel (~70 us beside the others; omm-md's
are in termForces), ommIn 38 us and ommOut 19. ommIn folded into the gather was sized at 1-2% and not written.
Not usable: the plugin timed without the bonded forces - the system flies apart (cuPotential's too).
Seen and not followed: at 4 fs (H 1.5 amu) the plugin under omm's integrator is 2410 on DHFR, 2445 on JAC and 936 on
ApoA1 against cuPotential's 2896, 2811 and 1041 - behind there, where at 2 fs it is ahead.

## The plugin at 4 fs (2026-11-25)

The plugin's skins came from the system's size alone, fitted at 2 fs; at 4 fs (H 1.5 amu) the list rebuilt too often.
Left out, they now follow the integrator's step as it is at setup (OmmForce.cu, byStep; 2 fs unchanged, 4 fs: 0.13 /
0.20 under 50,000 atoms, 0.11 / 0.17 under 200,000, 0.13 / 0.20 above; between in proportion). Under omm's integrator
against cuPotential with its own, one sitting, ns/day: DHFR 2410 -> 2819 (2847), JAC 2445 -> 2856 (2780), ApoA1 936 ->
997 (1043), Cellulose 258.2 -> 260.7 (296.8), STMV 106.5 (115.9). omm-md, which times its skins, at 4 fs: DHFR 3080,
JAC 3214, ApoA1 1100. Cellulose and STMV do not move with the skins: open.
(omm-md's --dt is in ps: --dt=4 is 4 ps and ends in an illegal memory access, not a message.)

## Cellulose at 4 fs: the engine, not the plugin (2026-11-25)

omm-md on Cellulose with H 1.5 amu at 4 fs: 274.1 ns/day (1261 us a step, the list rebuilt every 5.6 steps), the
plugin under omm's integrator 260.7, cuPotential 296.8 - 1165 us a step, the same as at 2 fs (148.4), so its cost does
not move with the step and omm's does: a step without list work is ~1049 us, a rebuild adds ~857, and at 4 fs there
are twice as many. Flat against the settings: skins 0.088/0.12 1259 us, 0.10/0.14 1263, 0.12/0.16 1265, 0.14/0.18
1267, 0.07/0.12 1297; EXCAP 8192 at 0.088/0.12 1258, 16384 1281. Sized and not written: PH1's candidate groups kept
across relists - a margin that outlasts one more relist (~0.2 nm on a reach of ~1 nm) is ~1.7x the candidates in
PH2's first stage, about what PH1 costs every other relist. What would close it is a rebuild 40% cheaper again.
(the export: tools/export_system.py --system=cellulose --hmass=1.5 --ref-tolerance=1e-5; at 1e-6 OpenMM's PME breaks)

## The pair kernel, profiled (2026-11-25)

groupForcesT on Cellulose, per instruction (ncu source counters): 861 us, 0.68 instructions a scheduler cycle, no warp
eligible 32% of cycles; 18% of the samples on the instruction after the next list entry's load (the entry read and
used for its j's address in the same pass). Tried: the entry loaded a pass before (ent2). The wait went (largest
3.8%) and the kernel did not get faster: 876 us, a step 1169 -> 1189. Not taken. With the wait gone the samples follow
the instruction counts - FFMA 27% of instructions, FMUL 16%, FADD 10% - so the kernel is bound by its arithmetic, and
a warp parked on that load was one the scheduler did not need. What is left is the count: 150M pair evaluations a step
for 408,609 atoms, 368 an atom against ~153 inside the cutoff (the skins ~1.4x, the groups of 8 the rest).

## A barostat's move, timed (2026-11-25)

DHFR, omm's integrator: NVT 110 us a step, NPT 155.5 - a move every 25 steps costs ~1130 us, cuPotential's own barostat
~280 (1474 -> 1267). One move (nsys; 1320 us traced, medians of 7): OpenMM's barostat asks for the old box's energy (a
full evaluation), scales, asks for the trial box's (the PME influence 42 us, a full re-sort and list ~260, an
evaluation), and when rejected the box goes back (the influence and the re-sort again); then the step taken directly
evaluates the forces a third time. Of the 1320: waiting on the device 750 (synchronisations 416, read-backs 330),
launching its 74 kernels ~300 traced, the host between calls 160. No one piece is large: the two rebuilds were ~5%
when a kept list removed them (above). Reaching cuPotential's needs a move of about one evaluation, which OpenMM's
MonteCarloBarostat's flow (two energies, then the step's forces) cannot be: a barostat of omm's own, its move on the
device inside the graph. Not started.
Seen on the way: graphSteps other than 50 costs 5% in NVT (DHFR 1564 at 50; 1482-1497 at 5, 10, 25, 200). The force's
re-sort is counted at capture (every RESORT = 50 evaluations), so a graph of another length replays a re-sort every
graph or never. A barostat's 24-step graphs are not affected (each move rebuilds). Fixed after: the integrator's
graphs are kept by length and by each force's count at the graph's first step (25: 1474 -> 1549, 30: 1545, 10: 1538,
7 - fifty graphs - 1519, 50: 1556).
(nsys --cuda-graph-trace=node makes cudaGraphLaunch ~500 us with the device idle: not real - without it 82 us.)

## The plugin's list by timing (2026-11-25)

omm's integrator times the force's list settings in a run's first graphs (OmmIntegrator.cuh, Tune; omm-md's search
made local: the force's table values and the eight skins around them at x0.8 / x1.25, then the other overflow caps at
the best, then once more around a best that moved; each candidate two direct steps, a graph untimed, then graphs for
0.05 s). Only with one omm force whose three settings were left out and no barostat; tune_list=False turns it off.
At equal warm-up (30,000 steps, 15,000 on ApoA1, 5,000 on Cellulose), tune off / on, ns/day: JAC 1462 / 1546 (0.094 /
0.109, cap 128), JAC at 4 fs 2856 / 2913 (0.163 / 0.160), DHFR 1544 / 1545, ApoA1 533 / 534, Cellulose 136.9 / 136.9 -
where the table was right it is kept or a neighbour within the noise is. The search costs a run its first second or
two at within a few percent of the table's speed (DHFR's 20,000 steps from a cold start: 1494 against 1560).
bench_openmm.py --warm: the steps before the timed ones. test_integrator.py: its cases run with tune off (they compare
runs); 'tune' compares forces against a fresh context mid-search and after it (3.3e-7).

## The barostat, tried from inside OpenMM's flow (2026-11-25)

A move's wall time on DHFR, timed in the plugin (us; ~1200 with the timers): the first energy 370 (omm's force 264 -
its kernels launched one by one, 80 - OpenMM's bonded energy, read-back and kinetic energy ~100), the save and scale
55, the trial box's energy 575 (the influence function, a full re-sort and list, the evaluation, two
synchronisations), the rest ~200. Three moves in four are rejected (OpenMM holds the acceptance between a quarter and
three quarters).
- **Taken: the step after a move takes no third evaluation.** Every kernel behind the barostat's two energies fills
  the force buffer too, so after the move it holds the forces of the state the move left: the trial's when accepted,
  and when rejected the ones the barostat kernel now saves and puts back beside the coordinates (OmmBarostat.cuh);
  the list alone is brought back to the old box (executeIn's listOnly). Not with virtual sites; only if omm's force
  was called between the last integration and the save. 1106-1114 -> 1128-1135 ns/day. Density over 90 ps 1023.3
  kg/m^3 (sd 2.5), 300.1 K; test_integrator's npt-forces 1.1e-7.
- **Not taken: a second engine for the trial box** (its own list and constants; the first never sees a rejected box).
  It worked - 300 trials, none fell back, the first engine rebuilt only on the 86 accepted - and gained nothing
  (1118-1126): the first engine, no longer rebuilt at every move, is due its routine re-sort every 50 steps again, and
  that lands on the barostat's first energy. Rebuilds a move: 0.75 x 2 + 0.25 before; 1 + 0.5 + 0.25 with it. Twice
  the engine's memory for the same count. (The patch: not kept.)
- UseBlockingSync is not it: 'true' is slower (904), the default here does not block.
What is left is the list: a rebuild is two to three steps of DHFR and a trial needs one, where cuPotential's whole move
is about two steps (its cost a step does not move with the list at all). Inside OpenMM's MonteCarloBarostat, with two
energies and a list for the trial box, the floor is ~800 us a move; ~1100 now.

## What is left, sized (2026-11-25)

Three ways on, each measured or read off timelines already taken, none built:
- **The bonded terms in omm's own kernel under the plugin** (OpenMM's computeBondedForces replaced in the graphs by
  termForces + sumSlots, the exceptions with them): not a gain. Beside the pair kernel on Cellulose OpenMM's bonded
  kernel is 140 us and omm's exceptionForces 68; omm-md's termForces + sumSlotsChunk, exceptions included, 190 + 49.
- **A dual list** (an outer list built at the re-sort, pruned every few steps to a small inner skin): the pair kernel
  hardly moves with the skins. A step with no list work on Cellulose, by skins: 0.14 / 0.20 1116 us, 0.10 / 0.16 1078,
  0.07 / 0.12 1049, 0.05 / 0.09 1033, 0.035 / 0.06 1018, 0.02 / 0.04 1007. A list pruned every step to no skin at all
  would save ~45 us of the pairs, and the prunes and the wider outer build must come out of the 89 us the relists cost
  now: 2-3% at best at 2 fs, ~5% at 4 fs. The pairs computed beyond the cutoff are the groups' extent (8 atoms'
  box), not the skin.
- **The plugin's copies folded away** (ommIn into the gather, ommOut into the integration): 38 + 19 us of a 1237 us
  Cellulose step are on its critical path and perhaps 30 would go: ~2.5% there, nothing on a small system.

## What else is OpenMM's, timed; and an unstable run that ended the process (2026-11-25)

DHFR by configuration, ns/day (stock OpenMM / omm's force under OpenMM's integrator / omm's force and integrator):
- constraints: HBonds 656 / 1115 / 1543; HAngles 284 / 347 / 342; AllBonds 309 / 372 / 369 (omm's integrator steps
  aside for both: OpenMM's constraint solver is most of the step); none (rigid water), 1 fs 367 / 629 / 840.
- OpenMM's integrators with omm's force: Verlet 703 -> 1249, Langevin 653 -> 1118, NoseHoover 475 -> 677 (omm's own,
  LangevinMiddle, 1543).
- barostats: MonteCarloBarostat 543 / 826 / 1134; Anisotropic 536 / 819 / 944, Membrane 533 / 818 / 943, Flexible 501
  / 735 / 832 (omm's integrator steps these three one at a time).
- precision: single 679 / 1185 / 1193 (omm's integrator steps aside), mixed 657 / 1108 / 1547, double 317 / 551 / 654.
- the energy read every N steps: never 652 / 1110 / 1549; 1000: 658 / 1105 / 1490; 100: 652 / 1057 / 935; 10: 597 /
  894 / 1067. Under omm's integrator a step() call's steps past its last whole graph are taken one at a time.
- LocalEnergyMinimizer, 200 iterations: 1.72 s stock, 1.65 with omm's force.
Found by it: BrownianIntegrator at 2 fs and HAngles at 4 fs blow up - stock OpenMM says "Particle coordinate is NaN" -
and with omm's force the process ended on CUDA_ERROR_ILLEGAL_ADDRESS (as omm-md does at --dt=4, ps). Fixed in the
plugin: ommIn holds each position to finite and to half the box from the list's reference for it (the last re-sort's
at a routine re-sort; none after a jump or after OpenMM reorders its atoms), gives the engine the reference in a bad
one's place and sets a flag checkFlags raises on - "a particle's position is not a number, or it moved more than half
the box between two builds of the pair list". A water thrown at 20 nm/ps: forces 3e-7 from a fresh context; at 60,
200, 2000: the exception, under either integrator (test_integrator.py's blown). omm-md after: its step kernel holds
its positions the same way, and --dt=4 (ps) ends with that message and exit 1 (speeds unchanged: 1712, 147.5).

## A call's last steps, and an energy read between calls (2026-11-25)

Under omm's integrator, DHFR with the energy read every 100 steps ran at 935 ns/day (1549 never read). Two causes: a
step() call's steps past its last whole graph were taken one at a time, and the graphs were kept by the force's count
toward its next re-sort, which each energy read moved by one - fifty graphs of 50 steps captured, one after another.
Now a graph is kept by its length and by whether its first step re-sorts (the integrator sets the force's count: a
re-sort at the first step when the count is within half the graph of the interval, none otherwise), and a call's last
steps (4 or more) are a graph of their length. Read every 1000 steps 1490 -> 1552, every 100: 935 -> 1508, every 10:
1067 -> 1187 (stock 656, 647, 602). graphSteps 25 and 30 as 50 still; forces after 20,000 steps at 25 a graph 3.7e-7
from a fresh context, Cellulose at 30 4.7e-7.

## The other Monte Carlo barostats in graphs (2026-11-25)

omm's integrator took only MonteCarloBarostat's steps between moves as graphs; the anisotropic, membrane and flexible
ones count their calls the same way and move the box through the same kernel, and now get the same (the barostat's
ForceImpl found by its owner; a move on a call that should only count is an exception). DHFR, ns/day under omm's
integrator: anisotropic 944 -> 1123, membrane 943 -> 1126, flexible 832 -> 973 (stock 536, 535, 508). After 45,000
steps: forces against a fresh context 3.8e-7 and 3.3e-7, density 1021.0 and 1022.7 kg/m^3 (anisotropic, membrane).
The flexible barostat: density over 60 ps 1011.9 under omm's integrator, 1010.3 with OpenMM's, stock 1005.3 - all
three still climbing from ~998 (stock's isotropic 1021.8), the barostat's own slow start; forces 1.8e-4 from a fresh
context under either integrator, a fresh engine's own mesh for the box now triclinic (not looked into further).

## omm_openmm.VerletIntegrator (2026-11-25)

OpenMM's VerletIntegrator over omm's force ran at 1242 ns/day on DHFR where omm's own integrator does 1543. omm's
LangevinMiddle at zero friction is the leapfrog scheme, so omm_openmm.VerletIntegrator is that: 1549, positions 8.2e-7
nm from OpenMM's VerletIntegrator after 100 steps (OpenMM's twice 7.8e-7). Its kinetic energy is the half-step
velocities' (60529 against OpenMM's Verlet's 59788, which moves them half a step on by the forces): not matched.
Not written: the older LangevinIntegrator's scheme (LangevinMiddle is its replacement) and NoseHoover (the chain needs
the kinetic energy between the kick and the drift: the fused step in two passes).

## omm_openmm.NoseHooverIntegrator (2026-11-25)

OpenMM's NoseHooverIntegrator over omm's force: 673 ns/day on DHFR (stock 475). Its scheme is LangevinMiddle's with the
chain's velocity scaling where the friction and noise are (its kernels read out of the library: noseHooverIntegrator's
MiddlePart1-3, noseHooverChain.cc's propagateNoseHooverChain), and the chain needs the kinetic energy after the kick -
so omm's step in two passes (ommIntegrate's phase: 1 the kick, the velocities' constraints and the kinetic energy into
bins; ommChain, one thread, the chain as OpenMM's - the step and frequency through float as its kernel takes them -
into a scale; 2 the drift, the scale, the drift, the constraints). 100 steps from one state: 6.5e-7 nm from OpenMM's
(OpenMM's twice 5.7e-7 to 8.8e-7); 299 K after 20 ps. 1182 ns/day at first: the chain's thread was 31 us of a 147 us
step - its beads read and written through device memory, and loops over a runtime length kept them out of registers.
exp by its series under 0.03 (nothing by itself), the beads in locals (1206), the length a template argument (1337).
Not native (constraints other than HBonds', single precision): an error, not OpenMM's kernel in its place. One chain
over all atoms only; the chain's state is not in a State or a checkpoint.

## AllBonds / HAngles under omm's step (2026-11-25)

The constraint components past a water or a star, each a block of ommBigStep: the whole step with the constraints
solved in the kernel behind barriers, no host in the loop (OpenMM's CCMA reads its convergence back every iteration).
ns/day, LangevinMiddle, mixed precision, tolerance 1e-5, against OpenMM's integrator over omm's force:

| | omm | OpenMM's integrator |
|---|---:|---:|
| DHFR AllBonds | 649 | 371 |
| DHFR HAngles | 597 | 343 |
| DHFR AllBonds, 4 fs, hydrogens 1.5 amu | 1035 | 697 |
| DHFR HAngles, 4 fs, hydrogens 1.5 amu | 892 | 583 |
| DHFR AllBonds, double precision | 384 | 278 |
| DHFR HAngles, Monte Carlo barostat | 531 | 314 |
| DHFR AllBonds, tolerance 1e-7 / 1e-9 | 434 / 378 | 297 / 239 |
| JAC AllBonds | 550 | 361 |
| ApoA1 AllBonds / HAngles (162 components) | 307 / 282 | 217 / 185 |
| Cellulose AllBonds (108 components) | 123 | 77 |

Right: Verlet over 100 steps is OpenMM's to rounding on each (6-9e-7 nm, OpenMM against itself 5-7e-7), the worst
constraint within the tolerance, 296-305 K; test_integrator.py's `constraints` (AllBonds, HAngles, stars made rigid, a
tolerance that cannot be reached ending with its message).

How it got there, each measured (DHFR AllBonds, us a step in the kernel):
- LINCS's series, then conjugate gradients on the step's own coupling matrix: 44 passes a step (86 on HAngles), 815
  us. The passes were not the cost, though - what follows was:
- CCMA's idea (Eastman & Pande): K, the inverse of the coupling matrix at the reference angles (a third constraint's
  triangle, else the HarmonicAngleForce's angle), computed once on the host - reverse Cuthill-McKee, a banded Cholesky
  (the bandwidth is 14-15 on DHFR), a column a constraint on 16 threads, elements under 0.02 dropped (10-16 a row):
  0.3-0.5 s on ApoA1 and Cellulose. A pass is then r -> K r -> the atoms moved: 5.2 passes for the velocities, 4.5
  for the positions. And still 1140 us: 10 passes cost what 44 had.
- Why: a block is one SM, and an SM reads about ONE CACHE LINE of device memory a cycle. A load whose 32 lanes are on
  32 lines is 32 cycles, and every vector here was a gather through device memory: 115,000 lines a pass. Timed by
  repeating one part of a pass ten times (ncu will not run OpenMM under sudo: 'Invalid or unsupported charset').
- The gathered vectors (the atoms' corrections, the residuals, the constraints' corrections) in the block's shared
  memory, in float, a constraint's fields in one 64-byte record: 420 us. The multiply by K was 221 of it - a record a
  thread is still a line a lane.
- Every array a field with a warp's 32 lanes side by side; K a warp's 32 rows at a time, element q of the 32 on one
  line (place and value in 16 bits each), the constraints numbered by their rows' lengths so the padding to the
  longest of 32 is small; the atoms' constraints the same way, the atoms numbered by how many they have; where the
  constraints need positions or velocities in double, the atoms put them in the shared memory first: 162 us.
- What is left is ~7 us a pass (the residuals 1.7, K 3.7, the atoms 1.9) at ten passes, and ~45 us of the atoms in
  and out and the drift. K's multiply is no longer memory: a (warp, element) is ~5 cycles, the gather from shared
  memory's bank conflicts and the instructions themselves.
- A tolerance under 1e-6: the float corrections are added into the doubles once the worst constraint is within 1e-5
  and start again from zero - 1e-8 converged only some of the time without (a float's own rounding of a correction),
  and converges to 1e-10 with.

The passes, counted (DHFR AllBonds; the worst constraint's log10 after each, averaged):
- with the force field's angles: velocities -1.27, -2.86, -3.63, -4.23, -4.67, -5.09 - the first pass 0.03, the
  later ones 0.17 rising to 0.38. Dropping fewer of K's elements changed nothing (0.005, 0.001: the same numbers,
  wider rows). The constraints still over half the worst at the fifth: the five histidines' ring bonds, every time.
  A five-ring's angles are not its force field's equilibrium ones (120 degrees each there, 105-110 in the ring), so K
  was wrong exactly there.
- K built at the first step, with the structure's own angle wherever it is more than 0.12 in its cosine from the
  reference (596 of 9,122 couplings): velocities 5.2 passes to 4.5, positions 4.5 to 3.0 (-3.85, -4.77, -5.46), and
  HAngles more. Every angle from the structure is worse than none (its thermal motion: HAngles 10 velocity passes),
  0.06 worse on HAngles, 0.2 a little worse.
- a little of the pass before added to each pass (0.012: the second-order iteration for K M within 0.22 of the
  identity): another third of a velocity pass, 2.7% of a step. 0.02 and 0.03: no gain. A step of 1.1 or 0.9 times
  K r: worse.
- the velocities started from the last step's solution: the first residual -2.14 for -1.27, a pass less, 3% - and not
  taken: it is state a checkpoint does not carry, so a run continued and the same run restarted would differ at the
  tolerance, not at rounding. Extrapolated from two steps: no better.
What is left is the angles' thermal motion about K's (0.2 a pass), which no K built once can know.

A component past a block (2026-11-26). A block's shared memory holds ~5,800 atoms under AllBonds (12 bytes an atom,
16 a constraint, of sm_80's 163 KB): a chain past ~370 residues did not fit and went to OpenMM's kernel. Now it is
ommGrid*: the same passes, each loop a kernel over every SM (a kernel's end the barrier), the vectors in device memory
and kept a constraint - the multiplier and F = S lam B in double, an atom's correction gathered from its constraints'
where it is wanted (so no float correction to fold back: it converges to 1e-13).
- A graph has no branch: a solve is P residual-and-pass pairs, each returning at once when the solve is done. With
  P = 24: DHFR AllBonds 310 ns/day (the block 547, OpenMM's 372 in that harness) - the kernels that only return are
  1.35 us each and there were 82 a step, 110 us, against 88 for the 16 that work.
- P what the solves need (6 for the velocities, 5 for the positions, more for a tolerance under 1e-5), then one
  kernel, a block, that finishes a solve the pairs did not - pass after pass behind barriers, no count to run out
  of; and P raised by two when that kernel ran in more than a tenth of a call's steps (the graphs captured again).
  DHFR, 30,000 steps: AllBonds 638 (block 626), JAC 652 (604), tolerance 1e-7 528 (475), double 437 (411), HAngles
  at 4 fs 918 (955).
- Many components: Cellulose AllBonds 86 on the grid, 123 in blocks - blocks finish each when it is done, the grid's
  components all take the passes the worst needs. So the default (constraint_kernel='auto') is a block where the
  component fits one, the grid where not; 'block' and 'grid' ask for one.
- STMV AllBonds: its RNA is one component of 30,327 atoms (and 60 capsid chains of 2,266). Verlet over 100 steps
  2.4-2.6e-6 nm from OpenMM's (OpenMM twice 1.8-1.9e-6); 39 ns/day with everything on the grid, 48 with the capsid
  chains in blocks and the RNA on the grid (the default), against 31 with OpenMM's integrator (HBonds: 58).
- A test that was not one: ApoA1's 162 components joined into one by a constraint between each and the next - rods
  nanometres long with no angle term. OpenMM's applyConstraints returns NaN on it and omm's diverges. (And the NaN
  positions were an illegal address in the force's setup - a column index from one: now its message.)
NoseHoover with such components (2026-11-26): the two phases ommIntegrate has. The block kernel takes the phase (1: to
the velocities' constraints, their kinetic energy into the chain's bins, the velocities, positions and directions
kept in its arrays; 2: the rest, scaled by the chain's factor), the grid's kernels split where they already were (an
ommGridKE between the velocities' solve and the chain). OpenMM's NoseHooverIntegrator's positions over 100 steps to
rounding (6-8e-7 nm, OpenMM twice 5-6e-7); DHFR AllBonds 596 (block) / 662 (grid) ns/day, HAngles 549 / 624, against
303 and 286 with OpenMM's own over omm's force. Not tried: the atoms in and out of the block kernel as kernels over
every SM (~15 us of 270); CUDA's conditional graph nodes (a while loop in the graph: no P, no tail; CUDA 12.4).

Not ours to speed up: OpenMM builds its own CCMA matrix when the Context is made, whatever integrator steps it - 49 s
on ApoA1 with HAngles (1.5 s with AllBonds), 13 s on Cellulose AllBonds, the same with its own integrator. And STMV
with HAngles spends over ten minutes in app.AmberPrmtopFile.createSystem (Python) before any of this: not run.

## The barostat's move on the device (2026-11-25)

NPT was the slowest common ensemble against NVT (DHFR 1133 ns/day for 1543) and against cuPotential's own barostat
(1312): OpenMM's MonteCarloBarostat asks for two energies around its scaling, on the host, with a list rebuilt for
the trial box and again for a rejected move - ~1130 us a move, most of it waiting. Now the move is kernels in the
integrator's graphs (OmmBarostat.cuh; `barostat='device'`, the default; `'openmm'`: the old way), ns/day:

| NPT, MonteCarloBarostat every 25 steps | OpenMM's moves | on the device | cuPotential, its barostat |
|---|---:|---:|---:|
| DHFR | 1133 | 1402 | 1312 |
| ApoA1 | 435 | 498 | 465 |
| Cellulose | 117.1 | 128.8 | 131.6 |
| STMV | 48.3 | 53.4 | 51.1 |

What a step that moves does (the 25th since the last): the forces as ever but with omm's energy and the list rebuilt
whatever the drift (evaluate's beforeOut; no overflow atoms - their path has no energy); then, before the forces go
out to OpenMM's buffer: the volume change drawn (Philox, the barostat's seed), the molecules' centres summed, the
engine's forces and influence function saved, the trial's positions written into the engine's system-order array
(each atom by its molecule's centre times s - 1), the box's constants written where the kernels read them (a kernel
writes PC, MC, IC through their symbols' addresses: a later kernel of the same graph reads it), the influence function
for the trial box, the gather, pairs and mesh again with energy, the choice; rejected, the box, the forces and the
influence function go back; accepted, OpenMM's positions are scaled after its bonded kernel has read them, and the
next step's relist flag is set. The bonded terms are not evaluated at the trial: each is inside a molecule, which
moves rigidly (so no CustomExternalForce, and no virtual sites yet).
- The list is not rebuilt for the trial. A pair's distance changes by |s - 1| (r + rho_i + rho_j) at most (rho: an
  atom's distance from its molecule's centre) and the list holds pairs to the cutoff plus both half skins, built at
  these positions a moment before: each atom needs |s - 1| (reach / 2 + rho) under 0.9 of its half skin. A trial past
  that is not taken and the largest change cut by a tenth, said once (never seen: DHFR's protein allows 1.5% in
  length, a move is ~0.03%). The earlier kept-list attempt failed on keeping the list through later steps; here
  the step after an accepted move relists (a flag kernel beside ommIn), so nothing measures drift across the change.
- The host reads the device's box every fourth graph (and before a direct step, and at a call's end): until then the
  context's box is behind the device's, which nothing reads between graphs (OpenMM reorders atoms, by the host's box,
  only with a cutoff of its own utilities - then every graph). setBox(deviceHas) moves the engine's mirrors alone.
- Right: the last move's dE as the device had it against a second context's energies at the two states, 0.01-0.04
  kJ/mol in mixed precision on DHFR (LJPME, a 1e-5 tolerance, a reaction field, the dodecahedron and octahedron) and
  0.0000 in double; ApoA1 0.12 against a double-precision context and 0.01 against a mixed one - the float kernels'
  own difference from the double ones, not the move's (the pair energy's per-thread sum in double changed nothing).
  Positions 42 steps on, a move at the 30th, against a run with no barostat stepped to there, scaled by hand and
  stepped on: 1.5-2.4e-6 nm accepted or rejected (control 1.2-2.1e-6; 1e-12 in double; AllBonds, HAngles, NoseHoover,
  LJPME, the dodecahedron). Density over 400 ps of DHFR: 1023.16 +- 0.23 and 1023.24 +- 0.32 kg/m^3; OpenMM's moves
  under omm's integrator 1022.62 +- 0.35 and 1023.15 +- 0.23; OpenMM's integrator 1023.36 +- 0.43; 28-33% accepted.
- A move step on DHFR is ~360 us for a plain step's 100 (nsys): the relist 98, the two evaluations with energy (the
  pair kernel 63-67 each for ~45), the trial's mesh ~65, the influence function 15. Taken on the way: the centres by
  warps (a molecule's lanes summed by prefix sums, one atomic a run: the protein's 2,489 atomics on three addresses
  were 18 us, now 3.5); the influence function over a quarter of a rectangular box's wavevectors, mirrored, and each
  wavevector's 48-point quadrature across 8 lanes (one thread a wavevector was a 42 us chain however few there were:
  14.6); a conditional relist after an accepted move where a re-sort after every move was (1338 -> 1396); the host's
  read-back every fourth graph and its mirrors without the influence kernel (-> 1402-1413).
- Found by the test: the count to the next move began a step late on a new context (the force's engine is not there
  at the first step to say it takes the moves), so a move came on the 31st step, not the 30th.
- A call of fewer than four steps is taken directly, and a move needs a graph: a due move makes the call's steps a
  graph whatever their number (130 calls of one step: 5 moves).
- The anisotropic and membrane barostats the same way (after: OpenMM 8.4's Impls read from its source - the axis
  loop, lengthScale = V'/V along one axis or its root along x and y, the volume kept by z, dA, the largest change
  and the counts an axis, every vector's components scaled by their axes; and MonteCarloBarostat's cap is 0.3 of the
  volume before the move, which the first version had as the volume after an accepted one). DHFR 1397 and 1398
  ns/day against 1142 and 1145 with OpenMM's moves; density over 300 ps 1023.91 +- 0.43 against 1023.53 +- 0.65
  (anisotropic), 1022.45 +- 0.70 against 1023.24 +- 0.53 (membrane). A one-axis move's first tries - 1% of the
  volume in one length - are past the skins for DHFR's protein: 2-5 not taken in 6,000, the largest cut to fit.
  test_integrator's barostat-move holds six configurations' scales, dA and choice to OpenMM's rule (no move of w <=
  0 rejected, none over 30 kT accepted) beside the energies.
- Virtual sites (after): a site is in its molecule and moves with it, and OpenMM spreads a site's force by its
  molecule's own geometry, which a rigid move keeps - so the same move, through the force's other branch (with sites
  its kernels are on OpenMM's stream). A TIP4P-Ew box of 28,496 particles: 1179 ns/day against 966 with OpenMM's
  moves (NVT 1270); density over 200 ps 994.32 +- 0.51 against 994.40 +- 0.30; dE within 0.02 kJ/mol.
- The flexible barostat (after; OpenMM 8.4's Impl and its kernel read): six draws move the box's elements by up to a
  length (0.01 V^(1/3) at first), the molecules' centres are scaled by the diagonal's ratios alone, and w = dE + P dV
  - (N - 2) kT ln(V'/V) - kT ln(a_x'^2 b_y' / a_x^2 b_y). The shear moves no atom, so a pair across a face changes by
  it: half of it an atom is added to what the skins must cover; a trial that leaves reduced form is not taken (its
  images are the list's). boxConsts sets PC.tric. DHFR 1427 ns/day against 1009; density over 300 ps 1017.16 +- 0.32
  against 1017.12 +- 0.89 (both still settling: its first changes are 0.06 nm an element, none accepted - by either -
  until it has cut them); dE within 0.07 kJ/mol at triclinic trial boxes. (OpenMM takes a triclinic box only in a
  context whose System has this barostat: the test's reference is the same System, its barostat's frequency 0.)
Not done: the overflow atoms' path with energy at a move step (sized again: an atom near its half skin fails the
trial's criterion, so nearly every move step would relist anyway); the barostat's adapted step in a checkpoint.

## A plain step on DHFR, laid out (2026-11-25)

Where a 100 us step goes (nsys, graph nodes; plain steps' medians): the momentum's bins 0-2.5 us, OpenMM's buffers
cleared to 4.7, positions in to 8.1, the gather to 10.9, the relist's four kernels returning at once to 21, the pairs
21.8-79.4, the mesh beside them (the spread 11-32, then its transforms and interpolation in the gaps the pairs leave,
done at 82), the forces out at 85, the step kernel to 98.6.
- **Taken: omm's force starts from the end of the step before** (OmmShared's evPrev), not from OpenMM's stream as the
  force is called - behind the momentum kernel and OpenMM's clear, which only the forces' way out needs (evaluate's
  waitOut). From a graph's second step on; the first joins the capture as before. Against the commit before, one
  sitting: DHFR 1491 -> 1525 ns/day, ApoA1 536 -> 541, Cellulose 138.5 -> 138.5.
- **Measured and not taken: the pairs beside the relist's kernels.** The pair kernel launched twice, gated on the
  relist flag - at once, running when the flag is clear, and after the relist's kernels, running when it is set - so
  the nine steps in ten with no relist do not wait for four early exits. The pairs then started at 9.4 us, not 21.8,
  and the step was no shorter (1528 -> 1535, inside the noise): they ended at 71.8 for 79.4 and the mesh at 78.4 for
  82 - the device is full while the pairs run (their blocks hold every SM's registers), so the mesh's small kernels
  wait for blocks to finish either way, and a step is its kernels' work, not their order. What is left on a system
  this size is work: the step kernel alone at the end (13.7 us, 2.6 warps an SM: its own chain of double
  arithmetic), the spread (21), OpenMM's bonded kernel (27 beside the pairs).

## A run's start (2026-11-25)

Timed from the import to the 200th step, omm's force and integrator against stock: nothing of omm's own is slow
(its engine ~0.6 s on STMV) but one line was - `omm_openmm.NonbondedForce(nb)`: DHFR 0.33 s, ApoA1 2.0, Cellulose
8.6, STMV 19.4. It wrote the NonbondedForce as XML in Python, changed the type and read it back: every particle and
exception through text, twice. Now the node handed to the XmlSerializer carries the force's address (ommFrom) and
omm's settings, and the plugin's proxy copies the force in C++: STMV 0.08 s, Cellulose 0.06. A serialized
OmmNonbondedForce is the whole force as before (test_parity's serialize). What is left of a start is OpenMM's:
createSystem (STMV 36 s, in Python) and setPositions (4 s).

## What was left, each taken up (2026-11-25)

- **A crash in d3ac702, fixed.** The step's-end event (evPrev) was made once in OmmShared, which is kept by the
  CudaContext's address and outlives it: a later context at the same address recorded a dead context's event - a
  segmentation fault in test_integrator's 35th case, not in the cases run alone. The event is the integrator kernel's
  now, published to the shared record at each captured step.
- **The forces' way out folded into the step kernel** (no ommOut: ommIntegrate reads each atom's share from the
  engine's slots): DHFR 1525 -> 1537, ApoA1 541 -> 539, Cellulose 138.5 -> 138.8. Under 1%: not taken.
- **The step kernel's chain.** ncu on omm-md's stepUnits (the same kernel; ncu will not run OpenMM): 2,024
  instructions a warp, a warp eligible on 12% of cycles, 2.3 warps an SM - a unit's work is one dependent chain of
  double arithmetic (the noise alone 2.3 of 13.7 us, timed by removing it). A lane an atom, not a unit, would shorten
  the per-atom parts (~3 us of a 95 us DHFR step) and cost a large system a third more lanes where the kernel is bound
  by the bytes it moves: not written.
- **The list at 4 fs (Cellulose 260 against cuPotential's 297).** The re-sort every 25 or 100 steps for 50: 257 and
  258 for 260. Group sizes of 4 and 16 were measured before (both worse). Sized and not written:
  - a relist of only the atoms past their half skins (a pair can be missing only if one of its atoms is past): every
    atom passes within a re-sort's 50 steps, 1-2% of them a step, each in a different group - 8-15% of the groups
    rebuilt every step is the full relist's cost again; and appending such an atom to other groups' lists needs "is it
    there already", which the references alone do not say once lists have been appended to (a scan of 340 entries a
    candidate group: more than the relist).
  - light relists filtering the old list and a shell kept beside it, a full build every third: ~19% of the list's work
    (~2% of a step at 2 fs) for gathers where the build reads runs.
  - the build's 8 distance tests behind one test against a central atom: ~10% of the atom phase.
  What a tie at 4 fs needs is list work of ~116 us a step for 153; none of these reaches it.
- **OpenMM's own start-up.** A Context with HAngles (49 s on ApoA1): IntegrationUtilities builds a
  ReferenceCCMAAlgorithm over every constraint that is not a water's or a lone X-H star's - 101,114 on ApoA1 - which
  inverts the coupling matrix a column at a time against a dense right-hand side: quadratic in their number, though
  the matrix is thousands of 3-6 constraint blocks. It is built in the CudaContext for the Context's own System, before
  any integrator's kernel: a plugin has no way in, and taking the constraints out of the System would change what
  OpenMM reports and minimises (its degrees of freedom; a constrained bond has no force term). The fix is OpenMM's:
  invert a connected component at a time. createSystem (STMV 36 s) is OpenMM's Python reader.

## The list at 4 fs: two designs built, neither kept (2026-11-25)

Cellulose, hydrogens 1.5 amu, 4 fs, omm-md at skins 0.088 / 0.12 and 4096 overflow atoms: 1265 us a step (273 ns/day;
cuPotential 297). By step (nsys): plain 1065 us (24% of steps), with overflow atoms 1105 (56%), with a relist 2003
(20%: every fifth) - the list 188 us a step, the overflow atoms 22. By instructions (ncu, a window of steps): the pair
kernel 273M warp instructions a step (65%), a relist 350M (64M a step, 15%), the spread 31M, the interpolation 22M,
the step kernel 9M, the bonded terms 7M.

- **Two lists** (an outer list with wider half skins - each atom's plus a slack - built from the columns only when
  enough atoms are past their slack; the pair kernel's list pruned from it, no search, at each relist flag; an atom
  past its slack at a prune an overflow atom until the next outer build). Written whole in a scratch copy (outerCount,
  pruneLists, recordRefLatch; --check 3.4e-7 against a fresh list). A prune of today's list is 253 us for a build's
  917, and a build at skins 0.25 / 0.30 only 1137 - which is what suggested it. But for the outer list to last 25-50
  steps its slack must be 0.12-0.15 nm (fewer than a quarter of the cap past it), its skins 0.39 / 0.48, and then it
  holds 2-3 times the inner list and a prune is 658 us where a build is 950; the atoms past their slack are overflow
  atoms on every step besides. Cellulose at 4 fs: 1280 us a step with the outer list built every 50 steps, 1300 at
  25, 1312-1322 at 12-17, against 1265 with one list. DHFR 117-121 for 103. The earlier sizing ("the outer list's
  entries are the build's candidates") was right.
- **The list in two runs by Lennard-Jones** (the atoms with a term first, the build partitioning as it writes; the
  pair kernel's passes past them without the LJ arithmetic). LJ is 27% of the pair kernel's instructions (it without
  any: 271M -> 198M, 866 -> 786 us alone), and half of Cellulose's entries are water hydrogens. Built: forces and
  energy unchanged, the kernel's instructions 266M -> 238M - and its time 856 -> 932 us, a step on DHFR 104 -> 117.
  A pass's 32 atoms are no longer neighbours in the slots (every third slot, the oxygens): three times the cache
  lines for its gathers and its force atomics, and warps with nothing eligible 33% -> 45% of cycles. The kernel answers
  to the lines it touches more than to its instructions.
- (And before these: the re-sort every 25 or 100 steps for 50, 257 and 258 ns/day for 260 under the plugin.)

What the numbers say: a relist is 1.3 pair kernels of instructions and within ~2.4x of its own arithmetic, and it
comes every fifth step because 1% of the atoms pass their half skins in 20 fs whatever the step; a list that lasts
longer is a list that much bigger. cuPotential keeps no list and pays ~10% more for its pairs every step: at 2 fs
the two come out level, at 4 fs the list is rebuilt twice as often and it does not.

## The plugin's step at 2 fs, against omm-md's (2026-11-26)

Cellulose under omm's integrator 138.5 ns/day (1258 us a step), omm-md 147.5 (1171), cuPotential with its integrator
148.3. The two timelines side by side (nsys, graph nodes; a plain step 1130 us against 1057): the plugin's own passes
over every atom - ommIn 39 us and ommOut 19, each alone on the device - and its pair kernel starting at 202 us where
omm-md's starts at 108. All of them are bound by memory, not arithmetic: ommIn moves 92 bytes an atom, 37 MB in 39 us,
~1 TB/s; the step kernel 70 MB in 85 us. So a pass folded into another kernel saves the bytes it no longer moves and
its launch, not its time.

Taken (OmmForce.cu's OmmNextIn, OmmSlotForces, RELIST_FIRST_MIN; Nonbonded::relistFirst), where omm's force is the
context's one, every atom is one of the step kernel's units and nothing moves atoms or forces behind it (mixed
precision, no virtual sites, the force whole in the integration's groups):
- **The next step's positions from the step kernel**, from a graph's second step on: the float position at the atom's
  system index, the half-skin and blown checks, the drift - ommIn's work, where the position is in registers. No ommIn:
  -39 us, the step kernel +25 with the reference, the sort's reference, the half skin and the charge read (56 bytes an
  atom), +17 with the half skin from the reference's w and the charge left where it is.
- **The forces read by the step kernel from the engine's slots**: no ommOut (a one-thread kernel zeroes the flags in
  its place), and OpenMM's buffer holds the other forces alone.
- **The relist ahead of the mesh and the exceptions from 50,000 atoms**, both waiting for it: ApoA1 +3.2% under omm's
  integrator and +1.9% under OpenMM's, Cellulose +0.5%, STMV +0.2%; DHFR and JAC lose 0.5-1.5% by it and keep the old
  order. omm-md loses by it at every size (ApoA1 587 -> 550): its bonded terms are on the exception stream, OpenMM's
  bonded kernel is held until the relist is in.

One sitting, the commit before against this, ns/day (cuPotential with its integrator beside):

| omm's force and integrator | before | now | cuPotential |
|---|---:|---:|---:|
| DHFR | 1594 | 1632 | |
| JAC | 1601 | 1646 | |
| ApoA1 | 540 | 559 | 528 |
| Cellulose | 138.5 | 140.4 | 148.2 |
| STMV | 57.9 | 58.8 | 57.9 |
| DHFR, NPT | 1431 | 1462 | |
| ApoA1, NPT | 499 | 514 | |
| Cellulose, NPT | 128.4 | 130.1 | |
| ApoA1, 4 fs | 1002 | 1034 | |
| Cellulose, 4 fs | 259.7 | 262.9 | |

Cellulose's plain step is 1111 us now: the gather to 28, the relist's kernels to 39, the pairs 176-985, the step
kernel 989-1108 (119 us: 85 before, with ommIn's and ommOut's reads).

Measured and not taken:
- **The launch order alone** (the relist, the exceptions, the mesh and the pairs captured in six orders, no
  dependencies changed): 138.5-138.6 each. The device runs what is ready; the order of capture is not a priority.
- **The gather from the step kernel too** (the position at the atom's slot less its image, the slot's force zeroed,
  the mesh zeroed behind its interpolation): Cellulose 140.4 -> 138.7, STMV 58.8 -> 56.9, ApoA1 557 -> 552, DHFR
  +0.5%. Its writes are scattered from the units' order where the gather's are in slot order.
- Not written: the drift since the sort bounded per atom by the reference's own drift (16 bytes an atom fewer in the
  step kernel, ~0.5%).

What is left of the gap on Cellulose (5%) is the same bytes: the step kernel's 119 us and the gather's 28 are passes
over OpenMM's arrays - positions with their corrections, velocities in double, forces in 64-bit fixed point, 240
bytes an atom - which omm-md's own layout does not move, and OpenMM's bonded kernel with its buffers' clear. Closing it
means omm's own bonded terms and state inside the graphs, OpenMM's arrays written at a graph's end: not started.
(test_integrator.py --system=apoa1: its 5 barostat cases' bounds are DHFR's and fail there before and after alike.)


## A barostat's moves past the list's skins, on a large molecule (2026-11-26)

test_integrator.py --system=apoa1 failed five barostat cases, before the step kernel's changes and after alike. Not the
dynamics: stock OpenMM's own force and barostat take ApoA1's benchmark structure the same way (1287 -> 1077 nm^3 in
30,000 steps; omm with its moves on the device 1281 -> 1097), and the device's moves hold the density OpenMM's do.
What failed was the start: OpenMM's first changes are 1% of the volume, a one-axis move puts all of it in one length,
and for ApoA1's molecules that is past what the half skins cover - a trial not taken, the largest change cut by a
tenth, a dozen times over (12 of the first 30 one-axis moves; 28 of 1,200 in a run).
- **The cut is to what fits** (OmmBarostat.cuh: ommBaroTrial keeps the worst atom's need over its half skin,
  ommBaroDecide cuts the largest change to the drawn one over that, less 2%): 3 of the first 30 not taken, 3 of 1,197.
- barostat_state's `last_tight`; the test holds a move's energy to the reference only when it was taken (a trial past
  the list has no energy to hold to: the flexible barostat's 0.74 kJ/mol was that), and counts those it checked.
ApoA1: 0 failed of the barostat cases; DHFR 50 of 50.

## The step kernel under OpenMM: five ways measured, none taken; a launch that failed in silence (2026-11-26)

After the copies were folded away the plugin's step kernel is 119 us of Cellulose's 1111 (omm-md's stepUnits 98).
Each of these against 140.4 ns/day on Cellulose, 559 on ApoA1, 1633 on DHFR, 58.8 on STMV, one sitting:
- The sort's reference not read (timing only - the drift bounded per atom by the reference's own, 16 bytes an atom
  fewer): 140.4, 560, 1638. Not written.
- The inverse mass from velm.w (8 bytes an atom fewer): 140.7, 558, 1634.
- The stores of what changed alone (a position's and a correction's xyz, a velocity's xyz): 139.2, 545, 1631 - three
  scalar stores for one vector's.
- omm-md's Unit and UnitShape for the Cluster and the inverse masses (80 and 8 bytes a unit and an atom to 20 and a
  table): 140.8, 556, 1617, STMV 59.1.
- Its blocks 64, 128, 256 threads for 32: 140.3 / 140.1 / 138.3, DHFR 1615 / 1613 / 1524.
So under OpenMM's arrays the kernel does not answer to its bytes as stepUnits did (dev notes, 2026-11-24); it is the
double state and the fixed-point forces, four atoms a thread, at 8 blocks an SM.
- **Blocks of 384 threads and more read 145.5 ns/day on Cellulose - and integrated nothing**: past the device's
  registers the launch fails, nothing checked it, and the run went on with the forces alone. Now
  `CK(cudaGetLastError())` behind the step's kernels: "too many resources requested for launch", seen with the block
  put at 512.
- The mesh's transforms held until the pairs are done (omm-md's order, by its launch order's accident): Cellulose
  137.1, ApoA1 506, DHFR 1328.

What is left between the plugin and omm-md (Cellulose 140.4 against 147.5, ApoA1 559 / 587, DHFR 1633 / 1741) is
omm-md's loop whole - its own state, its bonded terms on the exception stream, no buffer cleared - and no part of it
taken alone came to anything. Running that loop inside the plugin's graphs (the System's bonds, angles and torsions
as omm's terms, read again when OpenMM says a parameter changed - Integrator::stateChanged - the state written to
OpenMM's arrays at a call's end) would be NVT without a barostat, Langevin, HBonds, one omm force: ~5% there for a
second integrator beside the first. Sized, not built.


## omm-md's loop inside the plugin's graphs (2026-11-26)

Built: OmmIntegrator.cuh's Native (LangevinMiddleIntegrator's `native_loop`, on by default). Where the System is what
omm-md runs - one omm force, HarmonicBond / HarmonicAngle / PeriodicTorsion forces, a CMMotionRemover of frequency 1 or
none, waters and X-H stars, no barostat, no virtual sites, mixed precision, no cutoff of OpenMM's own (it would reorder
the atoms) - a graph is md.cu's: the re-sort, then each step's gatherAndClear, the engine's forces with termForces and
sumSlotsChunk on its exception stream, and integrate.cuh's stepUnits on x, v in double in system order. No kernel of
OpenMM's runs in it.
- **OpenMM's arrays** are read (ommNativeIn: posq + its correction, velm; the momentum into the bins the first gather
  sums) before a call's first such graph and after a step taken directly, and written (ommNativeOut) before anything
  else reads them - a step taken directly, the call's end. Between calls everything is OpenMM's as before.
- **The noise** is the step on OpenMM's arrays': the same counter (the context's step count, moved by each step's
  gather), the same atoms' indices. 100 steps without noise 6.5e-7 nm from that step (the loop twice 6.3e-7); 30 with
  the thermostat and one seed 1.2e-7.
- **The bonded terms** from the System's forces, read again when OpenMM says a force changed (ContextImpl::systemChanged
  reaches an integrator as stateChanged(State::Energy)) or a parameter did. **The exceptions** the constraints leave
  among the terms too (the engine's own values, read back from the device; OmmShared::paramGeneration moves when the
  force changes them or builds its engine again - then steps taken directly first, which bring the force's charges in).
  With LJPME or no mesh they stay the engine's kernel's.
- termForces takes every term by the nearest image, OpenMM's bonded forces as they stand unless told otherwise: the
  same until a term is half a box wide. ommNativeSpan: the widest such term (and exception) as a part of the box, at a
  call's ends; at 0.4 the loop is left for that context, said once (test_integrator.py's native wide-bond).
- TermSet moved from md.cu to bonded.cuh for both.

What each part was worth, ns/day (omm-md beside; `native_loop=False` the step on OpenMM's arrays):

| | on OpenMM's arrays | the loop, the engine's exception kernel | + the exceptions among the terms | + the graph's priorities by size | omm-md |
|---|---:|---:|---:|---:|---:|
| DHFR | 1630 | 1652 | 1684 | 1680 | 1707 |
| JAC | 1635 | 1632 | | 1684 | 1742 |
| ApoA1 | 559 | 566 | 578 | 579 | 587 |
| Cellulose | 140.4 | 143.1 | | 148.6 | 147.7 |
| STMV | 58.8 | 60.3 | | 60.8 | 60.9 |

At 4 fs (hydrogens 1.5 amu): DHFR 3040 (2916 on OpenMM's arrays), JAC 3166 (3065), ApoA1 1083 (1034), Cellulose 277.2
(262.9), STMV 111.0 (108.0); cuPotential 2900, 2777, 1043, 296.9, 115.8.

- **The graph's node priorities** (the mesh's stream above the pairs'): with them the transforms and the interpolation
  run beside the pair kernel and both slow (ApoA1's pairs 183 us against 163, the step the same 277); without, as
  md.cu's graph, the mesh waits for the pairs' last blocks. Once the exceptions were among the terms: ApoA1 566 with,
  580 without; Cellulose 148.6 with, 145.5 without; STMV 60.8 / 60.4; DHFR the same. NATIVE_PRIORITY_MIN = 200,000 atoms.
- The relist beside the mesh in the loop (relistFirst off), as omm-md.
- The flags' check every 20 graphs for every 4: DHFR +0.25%. Not taken.
- JAC's 3% to omm-md is the list: omm-md's grid finds skins 0.136 / 0.136, the integrator's ring around the force's
  0.094 / 0.109 does not reach them (1687 with them given, before the exceptions moved).

**The benchmark's numbers before this were short of a warm-up.** bench_openmm.py's --warm=5000 ended inside the
list's timing on DHFR and JAC (a candidate is 0.05 s - 500 steps there - and there are twenty or so), and partly on
ApoA1: the timed steps held captures and steps taken directly (ApoA1's call of 8,000: 2 captures, 2 direct steps). With
3,000 timed steps DHFR read 1499 for 1680. Now 25,000 / 12,000 / 8,000 / 6,000 by size.
**And it started from rest**, where the first picoseconds relist less: the list's first candidate - the force's own
choice - read 283 us a step on ApoA1 for the 298 it runs at, 5% ahead of every other. Now from velocities at 300 K, as
OpenMM's benchmark.py (the first candidate 291-295).


## The loop under a barostat, CMAP and RB torsions; the list's timing (2026-11-26)

- **The device barostat's moves in omm-md's loop** (nativeCapture's mv): the move's step evaluates with the energy
  after an unconditional relist, baroHook(loop) takes the molecules' centres and the trial from the loop's positions
  (OmmBarostat.cuh's kernels on double3 with an identity index), an accepted move scales nat.x, and the step after ors
  the choice into its relist flag. The exceptions stay among the terms only where every one is inside a molecule (a
  move's energies are the engine's; a rigid molecule's own do not change). NPT, ns/day, the loop against OpenMM's
  arrays: DHFR 1527 / 1470, JAC 1462 / 1402, ApoA1 538 / 517, Cellulose 138.1 / 130.2, STMV 56.3 / 54.2 (cuPotential
  1316, 1236, 466, 131.8, 50.9). test_integrator.py's barostat, barostat-move and npt-forces cases run it.
- **CMAPTorsionForce and RBTorsionForce in the loop** (bonded.cuh's cmapForces, rbForces: a thread a term, atomics,
  on the exception stream; the map's coefficients OpenMM's own, CMAPTorsionForceImpl::calcMapDerivatives). 400 terms
  of each on DHFR, 100 steps: 7.1e-7 and 1.1e-6 nm from OpenMM's kernels (the loop twice 6.6e-7). Still on OpenMM's
  arrays: Custom forces (CHARMM's impropers are a CustomTorsionForce), virtual sites, the Nose-Hoover chain.
- **The list's timing** (tuneAfterGraph), four things:
  - a candidate at least 4 graphs and 0.12 s (2 and 0.05): the cap 128 against 0 on JAC is 1.3% and was within a
    trial's scatter;
  - each stage times its own centre again and is judged among its own candidates - a best carried from an earlier
    stage was the least of nine timings and of an earlier moment (JAC kept 128 overflow atoms by it: 1687 for 1710);
  - the first ring's centre last, and rings again around a best that moved (two at most): JAC 0.094 / 0.109 ->
    0.117 / 0.109, 1684 -> 1705;
  - omm_openmm.tune_list(context) times it again, list_tuned(context) says when it is chosen. A start still settling
    favours small skins: ApoA1 from its benchmark structure chose 0.04 / 0.096 in the first 10 ps (573 ns/day) and
    0.05 / 0.12 once settled (580) - steady state 572 against 579.5 for the two given by hand.
  It takes 5-10 s on DHFR and ApoA1 now, ~30 s on STMV. bench_openmm.py times the list again after --equil steps and
  waits for it: a table of five arms run with --warm alone had the timing inside half its omm rows (DHFR 1579 for 1675).
- **Large systems at 4 fs, looked at again**: omm-md --sorted (no list) on Cellulose at 4 fs is 212.8 ns/day against
  the list's 274.0. Nothing new to build; cuPotential 296.


## Custom forces in omm-md's loop (2026-11-26)

What still ran on the older step (the step on OpenMM's arrays), measured on DHFR / ApoA1 against the loop (1679 / 579.5
NVT, 1528 / 539.5 NPT): the loop off 1638 / 559.5; a CustomTorsionForce, CustomBondForce or CustomExternalForce
1635-1641 / 558-560; a CMMotionRemover every 10 steps 1646 / 559.6; Nose-Hoover 1393 / 513; NPT with a
CustomTorsionForce 1464 / 518; NPT with a periodic CustomExternalForce 946 / 385 (one step at a time: OpenMM's kernel
takes the box as a launch argument, and its energy changes with a move); a CustomCVForce 984 / 416 (the host every step).

Built: OmmIntegrator.cuh's ExtForce. Each CustomBondForce, CustomAngleForce, CustomTorsionForce and CustomExternalForce
is a kernel of the loop's own: the expression parsed and differentiated by Lepton and written out by OpenMM's
ExpressionUtilities (as CommonCalcCustom*ForceKernel does), inside a kernel compiled through CudaContext::createModule
that takes the loop's positions (the engine's system-order float4), the box from the device (the step kernel's IC; a
trial's from the barostat's state) and per-term and global parameters as arrays, and adds into the loop's forces on the
exception stream beside the bonded terms. The geometry is bondForce.cc's, angleForce.cc's and torsionForce.cc's, written
without OpenMM's vector operators (createModule does not bring them); periodic or not as the force says - no span check.
- **The device barostat with a CustomExternalForce**: the step that moves keeps each restrained particle's force and the
  energy; the trial evaluates the force again at the trial's positions and box; ommBaroPropose / ommBaroDecide add the two
  energies to the engine's, and an accepted move swaps the forces (ommExtAccept). Bonded custom forces are inside
  molecules and are not evaluated again.
- **Outside the loop** (baroOn asks nativeCore): a CustomExternalForce's moves are OpenMM's, and a periodic one beside a
  barostat steps one at a time, as before - said once with why the loop is not on.
- **Measured** (DHFR / ApoA1, ns/day): CustomTorsionForce 1699 / 576, CustomBondForce 1701 / 579, CustomExternalForce
  1710 / 581; NPT with a CustomTorsionForce 1533 / 542, with a periodic CustomExternalForce 1541 / 541 (from 946 / 385).
- **Gates**: test_integrator.py's external (the loop against OpenMM's kernels; a trial's energy change against the
  context's own, 0.018 kJ/mol of changes to 6049; an accepted move's forces) and custom.
- **A bug found on the way**: omm_openmm.list_tuned never came true where the steps cannot be graphed (a CustomCVForce):
  bench_openmm.py's wait on it never ended.
- **Left on the older step**: Nose-Hoover (two passes over the atoms a step with the chain between - the loop would
  recover only its own few percent), a CMMotionRemover of another frequency, CustomCompoundBondForce, virtual sites,
  constraints past waters and X-H stars, double precision; and what needs the host every step (CustomCVForce, OpenMM's
  NonbondedForce, another plugin's force).

## Everything else into omm-md's loop (2026-11-26)

After the custom forces, what the older step still took, each now the loop's (DHFR / ApoA1 ns/day unless said):
- **A CMMotionRemover of any frequency**: gatherSlots' StepStart.cmFreq zeroes the momentum total on the steps whose
  count the frequency does not divide (1646 / 559.6 -> 1678 / 579).
- **Nose-Hoover**: stepUnits as a body of three phases (stepUnits, stepUnitsKick, stepUnitsRest), the plugin's ommChain
  between the two passes: 1393 / 513 -> 1462 / 536. The second pass over the atoms is the scheme's.
- **Virtual sites** (two- and three-atom averages, out of plane, local coordinates of up to four atoms): no unit of the
  step kernel's; ommSiteForces / ommLocalForces move a site's force (the loop's and its engine slot's) to its atoms before
  the step, ommSitePlace / ommLocalPlace place it after, in double, with the list's bookkeeping (ommNatOut). The local
  site's force is its virtual work, derived here (the kernel's header). A 6.2 nm TIP4P-Ew box 1182 -> 1288 NVT,
  1080 -> 1150 NPT; TIP5P 850 -> 911.
- **Constraint components past a water or a star** (AllBonds, HAngles): ommBigStep, ommGridIn and ommGridOut take a
  StepArgs - its x set, the loop's arrays in place of OpenMM's, the same bookkeeping. DHFR AllBonds 660 -> 669, HAngles
  605 -> 599 (the solve is the step).
- **CustomCompoundBondForce and CustomCentroidBondForce** (no tabulated functions): OpenMM's prepareExpression rewrites
  the functions of particles (groups) as functions of points, and the forces are the expression's derivatives by each
  point's coordinates; the generated code needs OpenMM's vectorOps and pointFunctions sources (exported, in no header:
  declared in OmmIntegrator.cuh). A centroid bond: the groups' centres (ommGroupCentres), the compound kernel over
  them, the groups' forces back by weight (ommGroupSpread). OpenMM's own centroid kernel is not known to run in a graph:
  outside the loop its steps are one at a time.
- **A hole closed**: the device barostat evaluates no bonded term at a trial - right only where each is inside one of
  OpenMM's molecules, which bonds and centroid bonds make and angles, torsions and compound bonds do not. spanMol: one
  across two molecules, and the moves are OpenMM's own (test_integrator.py's barostat span).
- **Not the loop's**: double precision (the loop's forces and bonded terms are float), a SymmetrySite, tabulated
  functions in compound and centroid bonds, forces outside the integration's groups, several omm forces or devices;
  and what OpenMM evaluates with the host in every step (CustomCVForce, its own NonbondedForce or cutoff forces).

## CustomCVForce, tabulated functions, and updates without a capture (2026-11-26)

- **Tabulated functions** in compound and centroid bonds and in a CustomCVForce: OpenMM's placeholders for the parser,
  its coefficients (computeFunctionCoefficients) on the device, a table a pointer in the kernel's `tabs` and a macro by
  its width for the name the generated code reads. The generated blocks declare their own `index`: a term's parameters
  are read through `ommI`.
- **CustomCVForce** whose variables are custom forces of the loop's kinds: a pass of each variable's kernel with forces
  off (its energy the variable's value), ommCVOuter - one thread, the expression's derivative by each variable, OpenMM's
  on the host - then each variable's kernel again with its forces scaled (the kernel's `scale`). Beside the device's
  barostat: the energy at the step and at the trial into the move's (extE), and the forces after the choice from where
  the atoms then are (ommPosBack puts a rejected trial's positions back first). DHFR 984 -> 1591 ns/day, ApoA1
  416 -> 560; NPT 814 -> 1419.
- **A force's update keeps the graphs**: nativeBuild returns whether what a graph holds changed. The custom forces'
  arrays are asked for in the same order each build and written in place where the sizes are those (extBuf); the bonded
  terms are built again only where a hash of what the forces hold differs. A bias table updated every 500 steps:
  1335 -> 1477 ns/day (every 100: 841 -> 1166).
- **list_tuned again**: true too where a force only the loop can graph meets a context outside the loop (no graph, no
  timing).
- **A force outside the integration's force groups** is left out of the loop's step (beside a barostat a
  CustomExternalForce or CustomCVForce so placed keeps the loop off: a move takes every force's energy).
- **RMSDForce** (the System's own or a CustomCVForce's variable): ommRmsdSums (positions, positions x the centred
  reference, |x|^2 - one pass), ommRmsdSolve (one thread: Horn's 4x4 matrix, its largest eigenpair by Jacobi rotations in
  double, the rotation, the RMSD) and ommRmsdForces. OpenMM's kernel takes the sums to the host for the eigenproblem.
  The System's own beside a barostat: OpenMM's moves (its energy changes with a move; as a variable it is taken at the
  trial with the CustomCVForce).
- **SymmetrySite** (ommSymForces, ommSymPlace: R p + t, in the box's fractional coordinates where it says so, the box
  the step kernel's) and **harmonic bonds, angles and periodic torsions as a CustomCVForce's variables** (OpenMM's forms
  as expressions through the custom forces' kernels). A site that is a copy across the box has exclusions with its
  molecule that wide: the loop only where the exceptions use periodic boundary conditions.
- **What is left, and why**: a force OpenMM evaluates through its own nonbonded utilities (CustomNonbondedForce - NBFIX,
  soft-core alchemy - CustomGBForce, CustomHbondForce, its NonbondedForce) needs the pairs omm's engine lists: a pair
  kernel compiled from the expression over the engine's list, with its overflow atoms, its overflowed groups, a second
  evaluation at a barostat's trial and the long-range correction - a project of its own, and a second pass over the
  pairs. Double precision needs the step kernel, the bonded terms and the custom kernels in double. Single precision
  and other platforms are OpenMM's integrator's by construction.

## CustomNonbondedForce in omm-md's loop (2026-11-26)

Measured first: a System that keeps a CustomNonbondedForce beside the omm force (zero strength, every pair, the
exclusions the exceptions) was stepped one at a time - DHFR 635 ns/day against 1674, ApoA1 239 against 579.

Built: ommPair, a pair kernel compiled from the force's expression (ExpressionUtilities, as the bonded custom kernels)
and launched through Nonbonded::afterPairs - after the engine's pair kernel, on its stream, over its list: a group a
warp, a lane an entry of each 32, the entry's image from its code and the box (PC's, the trial's at a barostat's
trial), its mask the group's atoms in reach and not excluded. Forces into the engine's slots (a rejected trial's go
back with the engine's), the energy into the engine's (the move's dE takes it).
- **What it needs**: CutoffPeriodic with a cutoff within the omm force's (the list's reach), exclusions equal to the
  omm force's exceptions (the list's masks), no computed values, at most 32 interaction groups (two words an atom; a
  pair counted once a group that holds it - OpenMM's, measured with two overlapping groups).
- **No overflow atoms** with such a force (nativeCapture's cap 0: an atom past its half skin is a relist): the kernel
  takes the list alone. A group whose list overflowed its room (the engine takes its pairs from the columns until the
  host grows the list) takes every later slot by the nearest image with the exclusions from exStart / exList -
  checked by a build with every group sent that way (6.7e-8 nm from OpenMM's in 20 steps, control 2.9e-8).
- **The long-range correction** (a barostat's move): its coefficient by Gauss-Legendre over classes of equal
  parameters, OpenMM's formula - -261079.94 against OpenMM's -261079.90 on the test's force. OpenMM's own helper
  (CustomNonbondedForceImpl::prepareLongRangeCorrection) returns Lepton's compiled expressions, whose layout depends on
  LEPTON_USE_JIT and asmjit's headers, not installed: a crash. With interaction groups and a barostat: OpenMM's own.
- **OpenMM's utilities' cutoff** made the loop refuse (its atoms are reordered after a step): under the loop
  cu.reorderAtoms is not called - OpenMM's arrays are not the loop's - and is on the steps taken directly.
- **Speed**: DHFR 635 -> 1155 ns/day, ApoA1 239 -> 377, NPT 1030. The kernel is a second pass over the pairs and is
  plain (each lane loads the group's atoms; a branch a pair): room left.
- **Computed values** (each a per-particle expression of the particle's parameters and the globals: evaluated on the
  host once a class of parameters, one more parameter a particle - in the correction's integrals too) and **64
  interaction groups** (two 64-bit words an atom).

## The engine in double under the loop (2026-11-26)

An Ewald tolerance under 1e-4 puts the omm force's engine in double (prm.dbl) inside a mixed-precision context; the
loop refused it (nextIn). Now: stepUnitsD / KickD / RestD (the body's DBL: the slots' forces from fslotD, the positions
out to the engine's double array too), ommNatOut and ommNativeIn the same, the sites' and the big components' kernels
reading fslotD, a CustomNonbondedForce's kernel adding into fslotD (OMM_FT), afterPairs in forcesD. The bonded terms
and the custom kernels stay single precision, as OpenMM's are in a mixed context. DHFR at 2e-5: 407 ns/day against 404
on OpenMM's arrays, NPT 370 against 367 - the gain is the loop's few microseconds of a step four times as long.
- (A double-precision context: the next section. A percent was this case's gain; a double context's is 4-5%.)

## A double-precision context in omm-md's loop (2026-11-26)

Built after all (the goal was every case): in a double context every force sum is double.
- **The sums**: nat.fD (double4, zeroed a step) in nat.f's place - StepArgs.fD for stepUnitsD and the big components'
  loads; the sites' kernels, ommExtAccept, ommGroupPos / Spread and ommRmsd* are templates on the sums' and positions'
  types; the compiled kernels write OMM_F and read the engine's double positions (N.outD / sysPosD; a trial's the same,
  ommPosBack putting both back). Parameters, scales and kept forces are double arrays in every context (a kernel casts
  them to its precision).
- **The bonded terms**: omm's term kernels are single precision. In a double context HarmonicBond, HarmonicAngle,
  PeriodicTorsion and RBTorsion forces go through the compiled kernels (as a CustomCVForce's variables do), in double
  from the double positions, each term as OpenMM's own - no nearest image, no span check; CMAP by ommCmapD.
- **OpenMM's own precision, matched** (found by the loop against the step on OpenMM's arrays, which came to 8e-9 nm in
  12 steps with every kernel in double): its harmonic and torsion kernels hold their parameters in single precision in
  any context (-> 4e-11), and the periodic torsion's multiplies k by the periodicity in single precision (-> 2e-14);
  the custom bond / angle / torsion / external kernels' per-term parameters and every custom force's globals are
  single precision too, the compound and centroid bonds' per-bond ones double. The pair kernel's cutoff and switch
  constants in full precision, its image shifts from PCD.
- **The big components' kernel**: its shared memory's size is an attribute of the instantiation the context set up
  (ommBigStep<double4> in a double context): the loop launches that one.
- **Measured**: the loop against the step on OpenMM's arrays, 12 steps - plain, Nose-Hoover, external, custom, TIP4P-Ew
  1.8e-14 nm (control 2.5e-15); centroid, CV, pair 1-5e-12; AllBonds 4e-11 (control 2e-12: the solver's float
  corrections). A barostat's trial energy against the context's own: 1e-8 kJ/mol.
- **Speed** (DHFR, double precision): 724 ns/day against 686 on OpenMM's arrays, NPT 633 against 606.

## The pair kernel, tuned (2026-11-27)

The first numbers (1155 ns/day on DHFR) were of an expression of zero strength, which Lepton folds away: with a real
one the first kernel was 852 (a Lennard-Jones term), 750 (a table by type), ApoA1 249 - against 312 / 259 / 173 stepped
by OpenMM's own, and 1665 / 580 with no such force.
- **As the engine's pair kernel** (852 -> 1105, 750 -> 1012, ApoA1 249 -> 343): the group's atoms and parameters in
  shared memory; every one of its eight atoms computed, an excluded or out-of-range pair a zero by select (a branch a
  pair ran whenever any lane of the warp took it); the next entry's position and parameters loaded a pass ahead; the
  parameters gathered into slot order each step (ommSlotParams: one load deep, not two through the slot's atom), single
  precision in a mixed context; the globals read once; the expression's function inlined.
- **The switching function** without its branch (1007 -> 1049).
- **Interaction groups**: an entry no group holds with the group's atoms is passed over, a group none of whose atoms is
  in any set returns; where every group has a set of under a twentieth of the atoms (an alchemical term) an entry's
  position and parameters are loaded only past that test, its bits alone a pass ahead (DHFR 1298 -> 1350, ApoA1
  420 -> 445; OpenMM's own, which visits those atoms' tiles alone: 1147 / 433). Dense groups 1198.
- **Not taken**: a block's occupancy hint (__launch_bounds__(128, 8): 1105 -> 732, registers spilled; (128, 5): the
  table 1017 -> 1047, the Lennard-Jones 1104 -> 1052).
- **Where it stands**: the kernel costs what the engine's own pairs do (~50 us of DHFR's step) - a second pass over the
  list. NBFIX itself is a Lennard-Jones table by type pair: in the engine's own kernel it would be nearly free.
- **A test's fault found**: the double group's `state` shadowed the helper the virtual sites' group calls - the suite
  stopped there (in the commit pushed as bd48bcb); and the custom and external comparisons at 300 steps were at their
  systems' chaos (100 now).

## A Lennard-Jones table in the engine's own pair kernel (2026-11-27)

The pair kernel above is a second pass over the pairs. NBFIX - the case that matters - is a Lennard-Jones term by a
table of types, which the engine's own kernel can take in its own pass.
- **Found by value**: pairLJTable evaluates the force's expression (Lepton, on the host) for every pair of classes at
  two distances for A and B and a third to hold them; the classes are atoms of equal custom parameters and equal omm
  sigma and epsilon (the table: the custom A, B plus the Lorentz-Berthelot term's), up to 200; class 0 the atoms whose
  row is all zero (a water's hydrogens: the kernel's uniform skip, as its own for an atom without LJ). It needs the omm
  force's cutoff and switch, no interaction groups, no parameter offsets, a single-precision engine without LJPME.
- **The engine**: groupForcesT's TAB (a template flag last, default off: the plain kernel's code is what it was) -
  the group's classes in shared memory, an entry's class loaded a pass ahead, A and B one load from tab[ci * n + cj];
  directPairs takes the table too (overflow atoms and a group past its room), so the engine's every pair path does and
  the force needs no kernel of its own. Nonbonded::ljTab / ljCls / ljNc are set for the loop's graphs alone: on a
  step taken directly OpenMM's own kernel evaluates the force.
- **The slots' arrays once a graph**: the re-sort lays the slots out and a relist rebuilds lists, not slots - the
  classes (ommSlotClass) and the separate kernel's parameters (ommSlotParams) are gathered after nb.rebuild, not every
  step (the separate kernel: 1102 -> 1351 with it and the fold's other changes; a table of 600 classes, not folded, 1032).
- **Steps** (DHFR / ApoA1, every LJ term in a 15 / 21-type table; plain 1665 / 580; OpenMM's own 544 / 202): the first
  fold 1579 / 484; overflow atoms kept (the table in directPairs: no forced cap 0) 1612 / 501; the plain kernel's
  launch bound on the TAB variant too (64 registers, 8 blocks an SM: it fits) 1676 / 560. NPT 1501.
- **Test faults of mine found on the way**: a comment put mid-line commented out the long-range correction's setting
  (the correction's test then compared nothing); the fold's state was not cleared at a rebuild.

## A sparse interaction group's few atoms without the list (2026-11-27)

An alchemical term's CustomNonbondedForce - a few atoms against the rest - walked the engine's whole list for the pairs
of those few: DHFR 1384 ns/day against the plain system's 1676, ApoA1 457 (580).
- **The direct pass**: where every group's smaller set is under a twentieth of the atoms and their union (the special
  atoms) is at most 128, with at most 4096 exclusions among them, ommPairDirect replaces the list kernel: a thread a
  slot against every special atom by the nearest image - their positions, parameters, group bits and excluded partners
  in shared memory - a pair of two special atoms taken by the later one's thread alone, the special atoms' forces summed
  a warp at a time into shared memory and once a block into their slots. The slots' ranks among them, the special
  atoms' slots and their excluded partners' slots are found once a graph with the slot-order parameters (ommSpSlots,
  ommSpExcl).
- **The cull**: in a rectangular box a warp bounds its 32 slots at the current positions and, past the cutoff from the
  special atoms' box, reads nothing more - the slots are in space's order, so most warps stop there. A triclinic box
  evaluates every warp (the nearest-image of two boxes' centres is not a bound there).
- **Beside the engine's pairs, not after them**: the step's own evaluation launches it on the exceptions' stream (the
  engine's `extra` hook, ahead of the bonded terms); a trial's or a host step's evaluation keeps it after the pairs.
- **Steps** (DHFR / ApoA1, 30 atoms against the rest): after the pairs 1170 / 488; whole warps without a pair skip the
  expression, the set split over the grid's y in 8 1475 / 521; the slots once a graph 1497 / 524; the cull 1508 / 523;
  on the exceptions' stream 1629 / 519; and there the y split dropped - each split repeats the cull - **1676 / 544**
  (plain 1676 / 580). NPT 1478 at the y split.
- **Overflow atoms kept**: a pair force of the list kernel forces the engine's overflow cap to 0 (that kernel walks
  the list alone); a direct pass reads the slots, so with direct passes only the engine keeps its overflow atoms - the
  plain system's whole ApoA1 difference at a fixed list (0.05 / 0.12 nm, 1024: plain 581, the direct pass not launched
  558, so 13 us of a step were the cap, not the pass): **ApoA1 544 -> 562**, DHFR 1686 (its cap was 0 already), NPT
  1511 / 523 (plain 1533 / 540). The 0.02 nm skins of the `pair direct overflow` test overflow on 2451 of 2498 steps.
- **Not taken**: a bitmap of special slots for the list walk (one word an entry for two): 1363 / 463, nothing; a stream
  of its own forked from the exceptions' 1584 / 522; y splits of 2, 4, 16, 32 on the list's side and 2, 4 beside it.
- **A cache's fault found**: kernelOf keyed its kernels by source alone, so a second kernel of one source got the
  first's function (CUDA_ERROR_INVALID_VALUE at its launch); modules by source, kernels by source and name now. And
  a failed launch of the direct pass names CUDA's error.
- **Tests**: `pair direct` (two overlapping groups, 80 special atoms, beside the barostat without the long-range
  correction - groups with the correction under a barostat are the host's), `pair direct overflow`, `double pairdirect`.

## The list kernel beside the engine's pairs (2026-11-27)

A CustomNonbondedForce the engine cannot fold (a switch or cutoff of its own, another form, groups not sparse) is a
second pass over the list, launched after the engine's pairs on their stream. DHFR's pair kernel is a partial wave
(2945 groups, 736 blocks of 128 against the 864 an A100 holds at 8 a SM), so a second kernel after it waits on its tail.
- **Forked after the relist**: the engine calls `besidePairs` (new, both precisions) just before its pair kernel; the
  loop's step forks the list kernels there onto a stream of its own (the pairs' priority) and `afterPairs` joins them.
  Any evaluation that does not fork them (a trial's, a host step's) has `afterPairs` launch them itself, so no path
  can skip them. (A first build forked them from the float path alone, and the double engine's tests caught it.)
- **Steps** (DHFR): a switched Lennard-Jones term of its own 1062 -> **1112**, two dense interaction groups 1229 ->
  **1329**, NPT 975; ApoA1 330 either way (its pair kernel fills the device). The folded and direct cases unchanged
  (1669, 1683).
- **Where it stands**: the kernel itself is ~65 us of DHFR's step against the engine's 53 - a second walk of the list;
  only compiling the expression into the engine's own kernel would remove that.

## A correctness pass over the pair work (2026-11-27)

An independent read of 3d39a2f..9ae9400 (the table fold, the direct pass, the overflow cap, the list kernel beside the
pairs) found no definite fault; these were tightened, and the triclinic boxes and ApoA1 run.
- **The fold's form test**: A and B from 0.25 and 0.4 nm, the form held at 0.7 nm alone - an expression with a cap at
  short range or a piece of its own past 0.7 nm would have folded as plain A/r^12 - B/r^6. Now held at six more
  distances (0.12, 0.18, 0.55, 0.7, midway to the cutoff, 0.98 of it), and the table's B symmetric as well as its A.
- **The direct pass's bounds**: its shared memory is static, so a double context's many parameters could pass 48 KB and
  fail the compile instead of taking the list kernel - the bytes are counted and the list kernel taken past 48 KB; and a
  group with an empty set (no special atoms, OMM_NSP 0) takes the list kernel.
- **Tests**: `pair fold overflow` (the table through the engine's overflow atoms and a group past its room, 0.02 nm skins);
  `pair table wide` (250 types, past the 200 classes: the separate kernel's tabulated functions, which `pair table` no
  longer reached once it folded); and every pair case now checks the plugin's own report that the table engaged - or
  did not - so a fold that silently fell back cannot pass. The pair cases pass on the triclinic DHFR boxes (dodecahedron,
  truncated octahedron: the direct pass's unculled minimum-image path) and on ApoA1.

## The expression in the engine's own pair kernel (2026-11-27)

The list kernel beside the engine's pairs was a second walk of the list (DHFR: ~65 us against the engine's 53). Now a
CustomNonbondedForce that is neither a table, sparse nor direct rides in a copy of the engine's pair kernel,
`ommPairFused` (NVRTC, the same source as the list kernel): the engine's terms - OpenMM's Coulomb by the engine's split
polynomial, its constants baked in as literals, and the Lorentz-Berthelot LJ switched - and the expression's, each under
its own cutoff, one list walk, a pair's two forces summed before the atomics. A group whose list overflowed its room
takes every later slot by the nearest image, both terms (the engine's own kernel takes those from the columns).
- **The engine's hook** `ownPairs`: in place of the plain float pair kernel (not the table's, LJPME's, the all-pairs or
  internal-box paths, nor double). `afterPairs` fails loudly if an evaluation's pairs did not take the force, and
  `besidePairs` does not fork it. A float engine and context only; one such force (others keep the list kernel).
- **Steps**: DHFR switched LJ 1112 -> **1308**, NPT 975 -> **1139**, two dense groups 1329 -> **1368**; ApoA1 switched
  LJ 330 -> **405** (plain 580). The fused kernel is 88 us of DHFR's step (the two were 53 + 65); `__launch_bounds__`
  at 6 blocks an SM the same, at 8 it spills (1156 ns/day).
- **Tests**: each pair case checks the plugin's report of which engine path it took - the table, the expression in the
  engine kernel, or neither - against what the system says it must (`engine_paths`: the table where its classes, the
  force's parameters with each atom's own sigma and epsilon, are at most 200; fused where not a table, sparse or direct).
  On ApoA1 the fold cases are past 200 classes (CHARMM's types times the case's twelve) and fuse instead, and the groups
  case is sparse. All suites pass (integrator 114, parity, plugin; the pair cases on the triclinic boxes and ApoA1).

## A race in the all-pairs path inside the graphs (2026-11-28)

Found while sizing implicit solvent: OpenMM's DHFR protein in vacuum (2,489 atoms, NoCutoff) under omm's force and
integrator blew up - NaN energy, velocities ~1e8 nm/ps - within 400 steps, and its step kernel read 249 us (the
constraints iterating on garbage). Only with the System's CMMotionRemover, only inside graphs (graph_steps=1 matched
OpenMM's own to 2.4e-4 nm/ps at friction 0), and at any of its frequencies - 1000 too, with no removal due: an empty
kernel in place of the momentum's two did the same. The cause was ordering, not arithmetic: inside a capture omm's
force runs on its own stream, from a graph's second step waiting only for the step before's end (evPrev), its forces'
way into OpenMM's buffer waiting for that buffer's clearing (waitOut). The all-pairs path has no way out of its own - its
pair and exception kernels add into OpenMM's buffer as they go - and never waited: it raced the clear, and a kernel at
the step's start (the remover's) moved the clear late enough to wipe forces already added.
- **Fixed**: the all-pairs kernels wait for waitOut too. The protein runs at 4276 ns/day (NoCutoff; 3872 with a
  2 nm cutoff) where it was 610, and matches OpenMM's own to 3.1e-7 nm after 100 steps.
- **Test**: `vacuum` and `vacuum cutoff` in test_integrator.py - the protein with its remover, 100 steps in 50-step
  graphs against a step at a time (1.1e-12 nm) and OpenMM's own; with the wait taken out they read 6.6e-2 and 6.18 nm.
  Nothing ran a non-periodic System in graphs before.

## CustomGBForce in omm's own kernels (2026-11-28)

Implicit solvent (OpenMM's app: amber14 with implicit/gbn2.xml, gbn.xml, obc1/2.xml, hct.xml) is a CustomGBForce of one
shape: a computed value over pairs (I, exclusions not applied), a value of each atom alone (the Born radius B), two energy
terms of each atom and one of pairs. OpenMM's kernel was ~180 us of DHFR's protein's (2,489 atoms) 240 us step, and took
omm's integrator off its graphs ("needs the host between steps"). OmmGB.cuh: OpenMM's CUDA kernel for a CustomGBForce
is now omm's where the System has omm's force on one GPU (the barostat's rule), and the shape is this one - the first
computed value over pairs, the rest of single atoms, no exclusions on a pair term, no periodic cutoff, no atom position in
an expression, no energy derivatives, single or mixed precision. Anything else - and any System without omm's force or
over several GPUs - is OpenMM's own kernel from its CUDA factory (said so, with the reason).
- **Five passes** in OpenMM's order: the pair value (a warp a pair of 32-atom tiles, every pair once, both atoms' shares),
  the atoms' values and their energy terms, the pair energy terms (forces, and their derivatives by both atoms' values),
  the chain through the atoms' values to the pair value's, the pair value's forces. NVRTC from the expressions (OpenMM's
  expression utilities, its tabulated functions), on OpenMM's stream, forces into its fixed-point buffer, OpenMM's atom
  order throughout (parameters by atomIndex); the energy read back only when asked. omm's integrator takes the force into
  its graphs (OmmShared::deviceForces).
- **Accuracy**: energy within 0.006 kJ/mol of OpenMM's (-20066 kJ/mol), forces 4-5e-7 relative, 100 steps at friction 0
  3e-7 nm apart - GBn2 and OBC2, every pair and a 2 nm cutoff; a parameter changed in the context the same.
- **Steps**, DHFR's protein, ns/day (stock / omm's force under OpenMM's integrator / omm's force and integrator):
  OBC2 888 / 992 / 1196, with a 2 nm cutoff 813 / 945 / 1150; GBn2 724 / 820 / 957, cutoff 702 / 793 / 929.
- **What is left is arithmetic**: the passes are 40 (value), 30 (pair energy), 60 us (the value's derivative by r, both
  directions: GBn2's Born integral - a log, reciprocals, two table lookups - twice a pair), no spills (40-56 registers).
  Tile I's atoms read from shared memory instead of passed around the warp: no change. Storing each pair's derivative in
  the value pass (25 MB here, N^2) would trade the 60 us for its writes and reads and a heavier value pass: not built.
- **Tests**: `gb gbn2`, `gb gbn2 cutoff`, `gb obc2`, `gb obc2 cutoff` (energy, forces, 100 steps in omm's graphs against
  OpenMM's own, and that omm's kernels took it), `gb parameters` (updateParametersInContext), `gb fallback` (exclusions
  on the pair term - the NonbondedForce's exceptions, OpenMM's rule - left to OpenMM's kernel, said so).

## GBSAOBCForce (2026-11-28)

OpenMM's built-in OBC (amber99_obc.xml and the like; implicit/*.xml give CustomGBForces) as the CustomGBForce
OpenMM's own documentation gives for it (CustomGBForce.h: the Born integral with its engulfed-sphere correction, offset
0.009 nm, alpha 1, beta 0.8, gamma 4.85, the ACE surface term), its dielectrics and surface energy as constants, through
the kernels above (OmmGB.cuh's OmmCalcGBSAOBCKernel; updateParametersInContext builds it again).
- **With a cutoff OpenMM's kernel shifts each pair's term to zero there**: -pre q1 q2 (1/f - 1/rc), the self term not -
  the documented form left the energy 8349.04 kJ/mol off at 2 nm on DHFR's protein, the forces the same; that number is
  pre/rc times the sum of q1 q2 inside the cutoff, to the hundredth. Now -0.002 kJ/mol.
- **Only under omm's integrator.** OpenMM's GBSAOBC kernel is hand-written, and step for step faster than omm's generic
  ones (Born sums 38 us, pair energy 32, the chain folded into its nonbonded kernel; omm's 27 + 31 + 48 - the derivative of
  the Born integral through max, abs and step): under OpenMM's integrator omm's would cost (962 against 1062 ns/day), so
  there the factory keeps OpenMM's. In omm's graphs: 1051 -> **1153** ns/day, with a 2 nm cutoff 936 -> **1108**.
- **Tests**: `gb gbsaobc`, `gb gbsaobc cutoff` (energy within 0.003 kJ/mol, forces 6-7e-7, 100 steps 3e-7 nm).
- Seen in passing, not GB's: omm's force alone under OpenMM's integrator on a non-periodic protein trails stock (990 /
  1051 without a cutoff, 836 / 936 with one - and before any of this, 705 / 723 with GBn2): the all-pairs path stepped
  outside graphs. Not taken up.

## omm's force under OpenMM's integrator, a non-periodic protein (2026-11-28): measured, nothing taken

OpenMM's DHFR protein in vacuum (2,489 atoms), OpenMM's LangevinMiddleIntegrator, us a step: stock 65.3 / omm's force
66.7 with every pair, 66.6 / 74.1 with a 2 nm cutoff. Under omm's integrator the cutoff case is 44.5 (3879 ns/day, 1.5x
stock) - the answer for such a System is omm's integrator. One step side by side (cutoff): omm's all-pairs kernel 25.9
us against OpenMM's nonbonded 24.2, its exceptions (12.5 us) beside it on OpenMM's stream, OpenMM's bonded kernel after
omm's join where stock runs it first - the same work in another order.
- **The exceptions' atomics skipped for a zero** (7,084 of the protein's 13,640 are exclusions: no mesh, so no term) and
  the all-pairs path leaving out the constrained pairs as the list path does: 66.7 / 74.1 -> 67 / 74. Not taken.
- **omm's graph on a stream of its own, joined at the evaluation's end** (OpenMM's ForcePostComputation), so OpenMM's
  bonded kernel runs beside the pairs: 70.5 / 76 - slower. Not taken.
- **The list in an internal box instead of every pair** (CNP_ALLPAIRS_MAX 0): 172 us under OpenMM's integrator, 146 under
  omm's. The threshold stands; the cutoff kernel already skips tile pairs whose boxes are past the cutoff.
- The forces against stock's after 200 steps read 1.8e-4 relative with positions 4e-7 nm apart - at HEAD before these
  arms too, so not theirs.

## Moved from the README (2026-11-30)

From omm/README.md, section "The OpenMM plugin" (everything after the build line and the first code block; the README now summarises it):

`omm_openmm.NonbondedForce(nb, skin=, skin_h=, overflow=)` takes omm's list settings; left out they are chosen from the
system's size and the integrator's step - and under omm's integrator by timing (below). The force is OpenMM's own Force
class in the plugin, made from the NonbondedForce in place and saved and loaded by OpenMM's XmlSerializer, so there is
no wrapper to build (making it: 0.08 s for STMV's million atoms). It takes everything a
NonbondedForce can be set to:

- every nonbonded method: PME and Ewald (omm's mesh); LJPME (the dispersion's long range on a second mesh: DHFR 1105
  ns/day against stock's 475, forces 3.2e-4 from stock's converged against stock's own 6.3e-4 at the same tolerance);
  CutoffPeriodic (OpenMM's reaction field: the same pair list and kernels with its polynomial where the split's is);
  CutoffNonPeriodic (the same, in an internal box no image comes within the cutoff of - rebuilt bigger when the atoms
  spread toward its edge, and an evaluation that finds them past it takes every pair within the cutoff directly);
  NoCutoff (every pair, 32x32 tiles, exclusions masked in the tile; CutoffNonPeriodic below 5,000 atoms too, with the
  cutoff in the tile - whole DHFR NoCutoff 156 ns/day against stock's 154). The exact methods match stock's forces and
  energy to stock's own mixed-precision error;
- any box OpenMM takes, triclinic too (Modeller's rhombic dodecahedron and truncated octahedron: DHFR at 1479 and 1420
  ns/day against stock's 697 and 665, PME 3.1-3.2e-4 from stock's in double);
- the Ewald error tolerance (below), or given PME parameters (setPMEParameters: omm's split is its own, so it takes the
  accuracy they imply by OpenMM's own rules, alpha = sqrt(-ln(2 tol)) / rc and a grid of 2 alpha L / (3 tol^(1/5)), and
  past its reach hands the force to OpenMM's own kernel); given LJPME parameters (the alpha, as given);
- the LJ switching function, the dispersion correction, the reaction field dielectric, exceptions at the atoms' own
  positions or (setExceptionsUsePeriodicBoundaryConditions) the nearest image;
- global parameters and parameter offsets, updateParametersInContext (below), a reciprocal-space force group and
  setIncludeDirectSpace (below);
- any number of contexts a process and of omm forces a context (two in one context share its device constants, each
  putting its own back at the start of its evaluation), and a context over several GPUs (DeviceIndex "0,1": omm's force
  on the first, which OpenMM sums the others' forces into; omm's integrator hands such a context to OpenMM's step kernel);
- every platform: on CUDA omm's kernels, elsewhere (Reference, CPU, OpenCL) OpenMM's own NonbondedForce kernel;
- boxes from twice the cutoff across (the list's skins cut to fit a small one) of any shape up to
  ~67 million atoms at water's density (65,536 columns, widened as a box widens, of at most 1,024 atoms at the start)
  (DHFR tiled to 850k atoms, and to 149 nm tall: 3.5e-4 - past ~130 nm the mesh's spread goes without its tiles), a barostat squeezing a small box to twice the cutoff (the
  skins cut to fit as it goes); an error - a limit passed - is an OpenMMException, never the process ended;
- nothing an evaluation finds past its room makes it wrong: a group's list past its room has its pairs computed
  directly (and the list grown at the next check), a spread tile past its room is spread straight into the mesh, a
  re-sort whose layout does not fit is not taken (the old layout relisted) and the engine is built again for it.

Double precision: a double-precision context, or an accuracy float cannot reach (a tolerance under 1e-4), takes omm's
double kernels - positions, pairs, exceptions and the mesh in double, the list in float - and its accuracy tiers to
1e-7 (DHFR against stock's classical Ewald in double: 3.4e-6 at 1e-5, 5.9e-7 at 1e-6, 7.9e-8 at 1e-7; the exact methods
6e-8 from stock's double, where stock's mixed precision is 2e-5). DHFR in a double context: 561 ns/day with OpenMM's
integrator and 650 with omm's, stock's 316. Under 1e-7 (or given PME parameters implying it), past omm's reach, OpenMM's
own NonbondedForce kernel computes the force, saying so - stock's numbers, whatever they are (DHFR's PME energy at
1e-8 in mixed precision is 1.1e16 kJ/mol from stock's kernel; classical Ewald or double precision is the way there).

```python
integrator = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002)   # K, 1/ps, ps; graph_steps=50, seed=, constraint_tolerance=, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True
```

`native_loop`: where the System is what omm-md runs - one omm force, HarmonicBond, HarmonicAngle, PeriodicTorsion,
RBTorsion and CMAPTorsion forces, CustomBond, CustomAngle, CustomTorsion, CustomCompoundBond, CustomCentroidBond,
CustomExternal, CustomCV and CustomNonbonded forces (below), a CMMotionRemover or none, any constraints (HBonds, AllBonds, HAngles), virtual sites, a
Langevin, Verlet or Nose-Hoover step, no barostat or one whose moves are made on the device (below), mixed or double precision - the graphs are omm-md's own loop: positions and velocities in its own arrays, the bonded terms and the exceptions omm's, its step kernel.
OpenMM's arrays are read at a call's start and written at its end (and around a step taken directly), so everything
between calls - states, checkpoints, setPositions, energies, a force's updateParametersInContext - is as before; the
scheme and the noise are the same, and the positions those of the step on OpenMM's arrays to the forces' rounding
(`test_integrator.py`'s native). `omm_openmm.native_loop(context)` says whether the graphs run it, or why not; any other
System, or `native_loop=False`, is stepped on OpenMM's arrays. The loop's bonded kernel takes every term by the nearest
image: a bonded term without periodic boundary conditions that comes to 0.4 of the box wide (checked at each call's
ends) ends the loop for that context, said once. A custom force - CustomBondForce, CustomAngleForce, CustomTorsionForce
(CHARMM's impropers, a distance restraint), CustomCompoundBondForce, CustomCentroidBondForce (a restraint between
centres of mass; their tabulated functions too), CustomExternalForce (a restraint to a place) - is a kernel of the loop's own,
its expression compiled as OpenMM compiles it (OpenMM's geometry and arithmetic; periodic or not as the force says;
per-term and global parameters), reading the box from the device: so a periodic restraint beside a barostat stays in
the graphs, and the device's barostat takes a CustomExternalForce's energy at each trial (`test_integrator.py`'s
external and custom). Outside the loop OpenMM's kernels evaluate them, a CustomExternalForce's barostat moves are
OpenMM's own, and a periodic one beside a barostat, or a CustomCentroidBondForce, RMSDForce or CustomCVForce, is stepped one step at
a time. An RMSDForce is the loop's too (its superposition solved on the device), and a CustomCVForce whose collective
variables are these custom forces, RMSDForces or harmonic bonds, angles and periodic torsions (metadynamics, umbrella
sampling) as well: each variable's value from its force's kernel, the expression's derivatives - its tabulated bias in
them - in one thread on the device (OpenMM evaluates it on the host), the variables' forces scaled by them; beside the
device's barostat its energy is taken at the trial and its forces after the choice. A force's
updateParametersInContext (a bias table changed every few hundred steps) writes into the arrays the graphs hold - no
capture again: DHFR with a two-variable bias updated every 500 steps 1477 ns/day (1581 with none; 797 on OpenMM's
arrays), 1333 under NPT. Virtual
sites (an average of two or three atoms, out of their plane, local coordinates of up to four atoms, a symmetry copy:
TIP4P, OPC, TIP5P)
are the loop's too - a site's force moved to its atoms, the site placed from them after the step - and the constraint
components past a water or an X-H star run their kernels on the loop's arrays. A force outside the integration's force
groups is no part of the loop's step. A CustomNonbondedForce beside the omm force (CHARMM's NBFIX, a soft-core alchemical term) is
a pair kernel of the loop's, compiled from its expression and run over the engine's own list after the engine's pairs -
per-particle and global parameters, computed values, tabulated functions, the switching function, up to 64
interaction groups, the long-range correction in a barostat's move - where it is periodic with a cutoff within the omm force's and its exclusions are the
omm force's exceptions. One whose every pair energy is A / r^12 - B / r^6 (CHARMM's NBFIX: a table by type), with the
omm force's cutoff and switch and no interaction groups, is not a second kernel at all: its table goes into omm's own
pair kernel with the omm force's Lennard-Jones term (up to 200 classes of atoms) - DHFR with every Lennard-Jones term
in such a table 1676 ns/day (544 stepped by OpenMM's own; 1665 the plain system), ApoA1 560 (202; 580), NPT 1501.
Any other: DHFR with a switched Lennard-Jones term over every pair 1063 (312 by OpenMM's own), ApoA1 347 (173); a few
atoms against the rest (an interaction group: at most 128 such atoms, a pass of their own beside the engine's pairs,
no list) 1686, ApoA1 562 (433). An Ewald tolerance under 1e-4 (the omm force's engine in
double inside a mixed-precision context) is the loop's too: it takes the engine's forces and gives it its positions in
double (DHFR at 2e-5: 407 ns/day against 404 - the engine's pairs in double are the step). A double-precision context is the loop's too -
every force sum, the bonded terms and the custom kernels in double (the bonded and custom forces' parameters the
single-precision values OpenMM's own kernels hold in any context): its step is the step on OpenMM's arrays to
rounding (1e-14 nm in 12 steps; 1e-12 with centroid, CV and pair forces - `test_integrator.py`'s double). What stays on
OpenMM's arrays: more than one omm force,
a SymmetrySite beside a barostat (OpenMM's moves) - and what OpenMM evaluates with the host in every step (a CustomCVForce over other kinds of force,
OpenMM's NonbondedForce, CustomGBForce, CustomHbondForce or CustomManyParticleForce, a CustomNonbondedForce without a
periodic cutoff, another plugin's force) is stepped one
step at a time.

`omm_openmm.VerletIntegrator(0.002)` is the same kernel with no thermostat - OpenMM's VerletIntegrator's positions step
for step (DHFR 1549 ns/day against 1242 with OpenMM's VerletIntegrator over omm's force, stock 698); its kinetic energy
is the half-step velocities', ~1% from OpenMM's Verlet's.

`omm_openmm.NoseHooverIntegrator(300, 1, 0.002)` (K, collision frequency 1/ps, ps; chain_length=3, num_mts=3,
num_yoshida_suzuki=7) is OpenMM's NoseHooverIntegrator - one chain over every atom, its scheme and its chain's
arithmetic - in the same kernel: the positions OpenMM's gives from the same state, step for step, at 1337 ns/day on DHFR
against 671 with OpenMM's own over omm's force (stock 472). The chain's state is not kept in a checkpoint.

`tune_list`: when the force's skin, skin_h and overflow were all left out (and there is no barostat), the run's first
graphs are timed under list settings around the force's own choice - its skins scaled by 0.8 and 1.25, the overflow
caps, then again around a best that moved - and the fastest kept: a few seconds of the run's own steps (a setting
changes the list, not the forces), said once on stderr. A system still settling moves its atoms at another pace:
`omm_openmm.tune_list(context)` after an equilibration times them again. The settings, and with
them the forces' last digits, can then differ from run to run: `tune_list=False`, or settings given to the force, for
runs that must repeat.

OpenMM's LangevinMiddle scheme with its update fused into one kernel a constraint cluster (SETTLE for waters, SHAKE
for the X-H stars HBonds makes), and runs of 50 steps - every force's evaluation included - replayed as one CUDA
graph. Under it omm's force leaves out the exceptions between constrained atoms (the constraints take them) and runs
beside OpenMM's bonded terms. The graph is used when every force in the System is one it knows to be safe in one (the
bonded forces, the custom bonded and external ones, omm's) - it removes a CMMotionRemover's momentum itself; with
one of OpenMM's four Monte Carlo barostats (isotropic, anisotropic, membrane, flexible) its moves are made on the GPU
inside the graphs (`barostat='device'`, below); with `barostat='openmm'` the step that
moves the box is taken directly (OpenMM's barostat as ever) and the steps between are one graph; anything else
(another plugin's force) and it steps one at a time OpenMM's way, the forces' updates included.

The barostat on the device: OpenMM's barostats' move - an axis chosen (the anisotropic and membrane ones'), a volume
change drawn, each molecule moved rigidly by its centre, accepted on dE + P dV - tension dA - N kT ln(V'/V), the
largest change adapted an axis to accept a quarter to three quarters, each barostat's own rules - with no host in it. The trial's energy and forces come from omm's pairs and mesh alone, on the list as it
stands (rebuilt just before, and a trial whose change the list's skins do not cover is not taken): the bonded terms
are inside molecules, which do not change. An accepted move's step integrates from the trial's forces; a rejected
one's from the forces it had. The System's barostat object is read for its pressure, temperature (the context's
parameters, as they are at each `step()` call), frequency and seed, and its own moves are called only where a
call ends before any graph (a parameter or positions set every step or two), and once after its frequency changes;
`omm_openmm.barostat_state(context)` gives the moves tried and accepted and the last move. Taken when the System
has one omm force (whole in the integration's force groups), a CustomExternalForce only in omm-md's loop, and every angle,
torsion and compound bond inside one of OpenMM's molecules (a move keeps a molecule rigid and evaluates no bonded term
again) - virtual sites move with their
molecules (a TIP4P-Ew box: 1179 ns/day against 966, NVT 1270) - otherwise the moves are OpenMM's own, said once. NPT on DHFR: 1402 ns/day against 1133 with OpenMM's moves (NVT 1496;
cuPotential with its own barostat 1312); ApoA1 498 against 435 (465), Cellulose 128.8 against 117.1 (131.6), STMV
53.4 against 48.3 (51.1); DHFR under the anisotropic, membrane and flexible barostats 1397, 1398 and 1427 against
1142, 1145 and 1009 (the flexible one moving molecules rigidly, its default; a trial that shears the box past what the
list's skins cover, or out of reduced form, is not taken). The same move as made from the host: its energy difference within 0.04 kJ/mol of a second
context's at the two states (exact in double precision), and the positions 42 steps on - through an accepted move or a
rejected one - to rounding (test_integrator.py's barostat-move, which also holds each barostat's scales, area change
and choice to OpenMM's rule); the density over 400 ps of DHFR 1023.2 kg/m^3 +- 0.3 against 1022.6-1023.2 with OpenMM's
moves (anisotropic 1023.9 +- 0.4 against 1023.5 +- 0.7, membrane 1022.5 +- 0.7 against 1023.2 +- 0.5). Under OpenMM's own integrators, or `barostat='openmm'`, a move scales
the molecules on the GPU in parallel (OmmBarostat.cuh: OpenMM's kernel walks each molecule's atoms on one thread - a
protein's chain).
Positions, velocities, the box or parameters set between `step()` calls are seen; virtual sites are placed after each
step. Mixed or double precision; seed 0 is a fresh seed, as OpenMM's.

Constraints: waters (SETTLE) and X-H stars (SHAKE) in the unit kernel; anything else - AllBonds' chains, HAngles'
triangles - a block a connected component, its constraints solved inside the kernel (CCMA's approximate inverse,
computed once on the host, at the first step - from the structure's angles where a ring's are not the force field's; every pass and its convergence test on the GPU, where OpenMM's reads back each iteration).
OpenMM's positions step for step under Verlet, the constraints to the tolerance (down to 1e-10), and on DHFR

| ns/day, LangevinMiddle | omm's integrator | OpenMM's, over omm's force |
|---|---:|---:|
| AllBonds, 2 fs | 649 | 371 |
| HAngles, 2 fs | 597 | 343 |
| AllBonds, 4 fs, hydrogens 1.5 amu | 1035 | 697 |
| HAngles, 4 fs, hydrogens 1.5 amu | 892 | 583 |

(ApoA1 AllBonds 307 against 217, Cellulose AllBonds 123 against 77, STMV AllBonds 48 against 31.) A component that
fits one block's shared memory (about 5,800 atoms under AllBonds on an A100) is solved in that block; a larger one - a
chain past ~370 residues, STMV's 30,327-atom RNA - by the same passes as kernels over the whole GPU
(`constraint_kernel='auto'`; `'block'` or `'grid'` for one of them). (The seconds a Context with HAngles takes to make
are OpenMM's own constraint setup, with any integrator.)

What its step kernel does not take - single precision, a context over
several GPUs, a platform other than CUDA - is stepped by OpenMM's own LangevinMiddleIntegrator kernel in its stead, the
same scheme and settings, with the reason printed once (test_integrator.py's not-native: the same dynamics as
OpenMM's integrator to the forces' summation order). The NoseHooverIntegrator takes the same constraints (DHFR
AllBonds 596-662 ns/day against 303 with OpenMM's NoseHooverIntegrator over omm's force, HAngles 549-624 against 286).

On a platform other than CUDA (OpenMM's minimizer moves to Reference when a clashing start's forces are too large for
mixed precision) `OmmNonbondedForce` is computed by OpenMM's own NonbondedForce for the same parameters. The
NonbondedForce's Ewald error tolerance is taken as a bound on the forces' relative error, and omm chooses its split and
window to stay under it (DHFR against PME in double, ns/day with omm's integrator; stock OpenMM at the same tolerance
beside):

| tolerance | omm error | omm | stock error | stock |
|---|---:|---:|---:|---:|
| 5e-4 (OpenMM's default) | 3.1e-4 | 1506 | 6.3e-4 | 661 |
| 3e-4 | 2.0e-4 | 1505 | 3.8e-4 | 657 |
| 2e-4 | 1.2e-4 | 1467 | 2.6e-4 | 636 |
| 1.2e-4 | 7.2e-5 | 1462 | 1.6e-4 | 623 |

Under 1e-4 it is double precision's (below), and under 1e-7 OpenMM's own kernel's. A reciprocal-space force group of its own
(multiple-time-step integrators) and `setIncludeDirectSpace(false)` are taken as OpenMM takes them, with one difference
to know: omm's two parts are its own split, not OpenMM's erfc one, so each group's forces and energy are omm's (its
reciprocal part is 4% of DHFR's force where OpenMM's is 9%) and only their sum matches OpenMM's. The self and
background energies go with the reciprocal group and the dispersion correction with the direct one, as in OpenMM. OpenMM's LJ switching function is taken as OpenMM computes it (and its dispersion correction through
the switch). So are global parameters and parameter offsets (alchemical regions: Context.setParameter between steps,
under omm's integrator too), with OpenMM's own rule for the dispersion correction - kept at the parameters the context
was made with through setParameter, recomputed on an update - and NonbondedForce's updateParametersInContext: in
Python, change the NonbondedForce omm's was made from and call `omm_openmm.updateParametersInContext(force, context)`.
Past OpenMM's own, it takes exceptions added, removed or moved to other particles, the engine built again for them at
the next evaluation; OpenMM's kernel refuses those, and so does omm wherever OpenMM's kernel computes the force (other
platforms, accuracy past omm's reach).
`openmm/test_parity.py` holds each NonbondedForce setting omm takes to stock OpenMM's PME in double.

From omm/relax/README.md, section "Against AlphaFold's own" (the notes under the table):

(5CAJ's minimizations spread on both sides. Eight runs each of one prediction: here -6083 kcal/mol at 0.022-0.024 A
from AlphaFold's relaxed (five) or -6048 at 0.061-0.062 (three); AlphaFold's own eight -6059 to -6092, 0.046-0.076 A
from that same relaxed structure.)

At ColabFold's looser tolerance the same holds against its fork (heavy atoms 0.057-0.11 A where its runs differ by
0.08-0.14). An 816-residue prediction that does not relax clean takes all three passes on both sides (violations left:
9 here, 14 AlphaFold's; 11 s against 77 s, measured with the host minimizer and hydrogen placement this one replaced). With the minimizer capped (`--max-iterations=20`) the outer loop runs as
AlphaFold's (2-3 passes, 6-13 residues released) and both land in the same wide spread.

The force field is exact: on AlphaFold's own cleaned structures every term count matches `createSystem`'s and the
forces agree to 2e-9 (4e-10 with disulfides; `test_ff.cpp` against `af2_terms.py`). The violation check gives the same
residues as AlphaFold's on every structure tried, raw predictions with violations included.

Not the same: AlphaFold run with `use_gpu=True` minimizes with OpenMM's GPU minimizer (CommonMinimizeKernel), a
different implementation; this one follows the CPU platform's. A system with an exception further than 128 atoms
apart in order (a disulfide) is handled exactly but outside the mask.

From omm/relax/README.md, section "On the GPU":

## On the GPU

Everything per evaluation and per iteration is on the device; the host keeps liblbfgs's control flow and a few
scalars.

- **The energy** (`relax_gpu.cuh`): every nonbonded pair once, over tiles of 32 x 32 atoms, a warp a row of up to
  three tiles - positions in float relative to each 32-atom block's first (as exact as a double difference rounded to
  float), the j forces passed lane to lane by shuffle, a row's i forces added once. The bonded terms, the far
  exceptions, the restraints and the constraint springs in one kernel on a second branch of the evaluation's graph,
  beside the pairs. On an A100 the pair kernel is 15 us at 1,170 atoms and 123 us at 7,516 (28 M pairs); the forces
  agree with the host's double to 2e-6 relative.
- **L-BFGS** (`lbfgs_gpu.cuh`): liblbfgs's algorithm - its line search, tests and constants - with every vector on the
  device. A trial (x = xp + step d, the energy, g, g.d) is one graph; an iteration's update (s, y, the norms, the
  two-loop recursion in its compact form: one pass for every dot product it takes, the recursion on scalars, one pass
  for the direction; a cooperative kernel) is another, with the next line search's first trial at step 1 in the same
  graph, taken back if the tests stop the run. The kernels read and write their scalars in pinned host memory.
  Against host liblbfgs on the same energy: the same evaluations and energies to the printed digit, the same
  positions to 1e-4 A (the dot products sum in another order).
- **The hydrogens** (`cleanup.h`): Modeller's force field over every pair with a hydrogen within 1 nm (tiles beyond
  the cutoff skipped by their bounding boxes) and its 50 L-BFGS iterations, on the same two kernels and minimizer.
- **The violation check**: the clash test (every atom pair of every residue pair, in double) a thread a residue pair;
  the same residues as the host's on every structure tried.

Left on the host: PDB text, the bookkeeping that builds the system and places the hydrogens' starts (strings
interned, ~1-14 ms), the OXT's soft minimization (a few atoms), the final SHAKE (under 0.3 ms), the outer loop. An
evaluation inside the minimizer costs 82 us at 1,170 atoms and 206 us at 7,516, everything included; the
stiffening passes of OpenMM's constraint scheme set how many there are (250-1,600 a relax on the targets above).
The run is not bit-reproducible: forces are summed by atomics, and the hydrogens' capped minimization amplifies the
last bits (three runs of one input, one seed: heavy atoms 0.001-0.006 A apart, inside AlphaFold's own spread).

From omm/relax/README.md, section "Files":

## Files

- `gen_amber99sb.py` -> `amber99sb.inc`; `gen_af2_violations.py` -> `af2_violations.inc` (generated, not edited)
- `relax.h` (structure, force field, host energy), `cleanup.h`, `relax_gpu.cuh`, `lbfgs_gpu.cuh`, `minimize.h`, `violations.h`, `pipeline.h`
- `relax_main.cu` (`omm-relax`), `relax_lib.cu` (what cf-af2 links)
- `af2_reference.py` (AlphaFold's relax, the reference), `af2_terms.py` (its cleaned structure and OpenMM's energies),
  `test_ff.cpp`, `test_clean.cu`, `test_gpu.cu`, `test_relax.cu`
