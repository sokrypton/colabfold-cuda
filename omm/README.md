# omm

Molecular dynamics on CUDA, open source: OpenMM's physics (amber/CHARMM-style force fields, PME-class electrostatics,
Lennard-Jones, bonded terms, constraints, a Langevin thermostat) with its nonbonded forces computed by ESP - Ewald
summation with prolate spheroidal windows (Liang, Lu, Barnett, Greengard, Jiang,
[arXiv:2505.09727](https://arxiv.org/abs/2505.09727)), the method NVIDIA's [cuPotential](https://docs.nvidia.com/cuda/cupotential)
builds its default splitting on. cuPotential's compute core is a closed binary; this is the whole thing, readable.

## What you can use today

| Part | Status | What it is |
|---|---|---|
| AlphaFold 2's amber relax: `cf-af2 --relax`, `omm/omm-relax` | works | the relax step AlphaFold 2 runs on a prediction, on the GPU, held to AlphaFold's own relax - see [`relax/`](relax/README.md) |
| The OpenMM plugin, [`openmm-opt/`](https://github.com/gelnesr/openmm-opt) (a git submodule) | works; you `pip install` it into your own OpenMM | a drop-in replacement for OpenMM's `NonbondedForce` on the CUDA platform, and optional faster integrators. Your scripts stay OpenMM scripts |
| `omm-md` | for benchmarking and checking | a standalone NVT engine. It runs only systems exported by `omm/tools/export_system.py` (the benchmark systems in `omm/tools/systems.py`), prints energies, temperature and speed, and writes no trajectory |

There is no `cf-` command for omm at the top of the checkout. The plugin is installed and `omm-md` built by hand (below), on
Linux with the CUDA toolkit (`nvcc` on the PATH). The build lines use `-arch=native`, which compiles for the GPU in
this machine; give a compute capability instead (`-arch=sm_80` for an A100) to build for another.

## Quick start

The OpenMM plugin is [openmm-opt](https://github.com/gelnesr/openmm-opt), a git submodule at `omm/openmm-opt` (clone
this repository with `--recursive`, or `git submodule update --init`). It needs OpenMM 8.1 or later with its CUDA
headers (conda-forge's `openmm` has them), a CUDA toolkit with `nvcc` of the same major version as OpenMM's CUDA, CMake
3.24+ and `scikit-build-core`:

```
pip install scikit-build-core "cmake>=3.24"
pip install --no-build-isolation ./omm/openmm-opt
```

Then any script that does `import openmm` computes its `NonbondedForce` with omm's engine on the CUDA platform, with no
change. For the most speed, also use its integrator:

```python
from openmm_opt import LangevinMiddleIntegrator   # in place of: from openmm import LangevinMiddleIntegrator
```

AlphaFold 2's relax:

```
./cf-af2 --sequence=... --out=fold.pdb --relax                  # fold, then relax: fold_relaxed.pdb
```

## The OpenMM plugin

The plugin, its integrators (LangevinMiddle, Verlet, Nose-Hoover), its Monte Carlo barostat moves on the GPU, its
options and its tests are openmm-opt's: see its [README](https://github.com/gelnesr/openmm-opt#readme). The engine it
runs, `omm/openmm-opt/src`, is the one `omm-md` below is built from.

## omm-md

```
nvcc -O3 -std=c++17 -arch=native -o omm/omm-md omm/src/md.cu -lcufft -lcuda     # CUDA 12.4 or later
python omm/tools/export_system.py --system=dhfr --out=dhfr.ommsys       # (or jac, apoa1, cellulose, stmv: tools/systems.py)
omm/omm-md --system=dhfr.ommsys --steps=100000 [--dt=0.002] [--check]
```

The exporter needs OpenMM in Python. jac, cellulose and stmv also need the Amber20 benchmark suite
(`--amber-suite=<dir>`, from https://ambermd.org/Amber20_Benchmark_Suite.tar.gz); `--hmass=1.5` repartitions hydrogen
mass for a 4 fs step.

| Flag | Default | Meaning |
|---|---|---|
| `--system=<file.ommsys>` | required | the exported system |
| `--steps=N` | 10000 | steps to run; must be past `--report` |
| `--dt=<ps>` | 0.002 | time step |
| `--temperature=<K>` | 300 | thermostat temperature |
| `--friction=<1/ps>` | 1 | Langevin friction |
| `--seed=N` | 1 | random seed |
| `--report=N` | 1000 | steps between printed reports; a multiple of `--graph`. The first interval warms up untimed |
| `--graph=N` | 50 | steps in one CUDA graph; even, at least 2 |
| `--tolerance=` | 1e-5 | constraint tolerance |
| `--check` | | compare the forces with OpenMM's (the export carries them); run 2,000 steps after a 2,500-step warm-up, failing unless the temperature changes from report to report and stays within 10% of `--temperature` (the mean within 5%), the worst constraint stays under `--tolerance` and the list is rebuilt; then run until the list hands on atoms past their half skins, comparing that step's forces with a fresh list's |
| `--skin=`, `--skin-h=`, `--overflow=N` | by timing | the list's skins (nm) and overflow cap; chosen by timing at the start unless given |

Advanced options: `--c=`, `--P=`, `--c1=`, `--col=`, `--nf=` set the ESP split and mesh by hand; `--sorted` uses the
sorted layout with no pair list (measured, not the default).

It prints the system's size, a line per report (potential energy, temperature, total energy, worst constraint) and the
speed at the end.

## AlphaFold 2's relax

`cf-af2 --relax` and `omm/omm-relax` run AlphaFold 2's amber relax on the GPU: see [`relax/README.md`](relax/README.md).

## Speed

A100-SXM4-40GB, mixed precision, HBonds, 0.9 nm cutoff, 300 K; each pair timed alternately in one sitting; ns/day.
OpenMM 8.4, cuPotential 1.0 (`nv_openmm_plugin`).

omm-md against cuPotential with its own integrator (its fastest configuration):

| system | atoms | step | omm-md | cuPotential | stock OpenMM |
|---|---:|---|---:|---:|---:|
| DHFR (amber14, TIP3P) | 23,558 | 2 fs | **1716** | 1446-1481 | 655 |
| JAC (Amber20 suite) | 23,558 | 2 fs | **1743** | 1380-1448 | 685 |
| ApoA1 | 92,224 | 2 fs | **588** | 523-530 | 242 |
| DHFR | 23,558 | 4 fs, H 1.5 amu | **3080** | 2847-2943 | |
| JAC | 23,558 | 4 fs, H 1.5 amu | **3214** | 2780-2821 | |
| ApoA1 | 92,224 | 4 fs, H 1.5 amu | **1100** | 1039-1048 | |
| Cellulose (Amber20 suite) | 408,609 | 2 fs | 147.3 | **148.2** | 66.1 |
| STMV (Amber20 suite) | 1,067,095 | 2 fs | **60.9** | 57.9 | 23.1 |

(Measured before the engine moved to openmm-opt.) The plugin's speed against stock OpenMM is in openmm-opt's
[README](https://github.com/gelnesr/openmm-opt#speed).

## Accuracy and validation

(Measured before the engine and plugin moved to openmm-opt.) Forces against OpenMM's PME at a 1e-6 tolerance in
double precision (relative RMS, all forces):

| | DHFR | JAC | ApoA1 | Cellulose | STMV |
|---|---:|---:|---:|---:|---:|
| omm | 3.1e-4 | 3.1e-4 | 2.9e-4 | 3.6e-4 | 3.5e-4 |
| cuPotential | 3.9e-4 | | 3.6e-4 | 4.2e-4 | |
| stock OpenMM (its default 5e-4) | | | | 5.7e-4 | |

(Cellulose's reference is at 1e-5 and STMV's at 3e-5: OpenMM's PME in double breaks below those.) Dynamics on DHFR at
2 fs against stock OpenMM (`tools/validate.py`): energy drift without a thermostat over 500 ps omm-md +50, the plugin
-152, stock -137 to -158 kJ/mol/ns (the plugin under omm's integrator +42); mean potential energy over 200 ps at 300 K
-298385, -298290, -298250 (+-35) (over 500 ps: the plugin under omm's integrator -298325 +- 23, under OpenMM's -298355,
stock -298237 +- 24); density over 1 ns at 1 bar 1023.0 (the plugin, OpenMM's integrator) and 1022.9 (omm's) against
1022.7 kg/m^3. A TIP4P-Ew box (2078 waters, virtual sites) over 50 ps, four seeds each: stock -96072, the plugin -96071,
with omm's integrator -96100 kJ/mol (stock's own seeds span -95945 to -96166). openmm-opt's `tests/test_integrator.py` holds its
integrator to what a user does between steps (the box, positions, CMMotionRemover, barostat, seeds, virtual sites).

The forces' error against the Ewald error tolerance (DHFR against PME in double, ns/day with omm's integrator; stock
OpenMM at the same tolerance beside):

| tolerance | omm error | omm | stock error | stock |
|---|---:|---:|---:|---:|
| 5e-4 (OpenMM's default) | 3.1e-4 | 1506 | 6.3e-4 | 661 |
| 3e-4 | 2.0e-4 | 1505 | 3.8e-4 | 657 |
| 2e-4 | 1.2e-4 | 1467 | 2.6e-4 | 636 |
| 1.2e-4 | 7.2e-5 | 1462 | 1.6e-4 | 623 |

The exact nonbonded methods match stock OpenMM's forces and energy to stock's own mixed-precision error.

## Limits

- Linux and NVIDIA GPUs only; omm's kernels run on OpenMM's CUDA platform. Elsewhere the plugin's force is OpenMM's own
  NonbondedForce kernel.
- A limit passed is an `OpenMMException`, never the process ended.
- An Ewald error tolerance under 1e-7 is past omm's reach: OpenMM's own kernel computes the force, saying so.
- omm's integrators do not take single precision, a context over several GPUs or another platform; OpenMM's own
  LangevinMiddleIntegrator kernel steps those, saying so.
- `omm-md` is NVT only, runs only exported benchmark systems, and writes no trajectory.

## Checking it

There is no `gate.py` for omm. Its checks need OpenMM in Python and a GPU:

```
python -u omm/openmm-opt/tests/test_parity.py        # each NonbondedForce setting against stock OpenMM
python -u omm/openmm-opt/tests/test_integrator.py    # the integrators against what a user does between steps
python omm/tools/validate.py nve|nvt|npt --system=dhfr --sys-file=dhfr.ommsys --ps=200   # long runs against stock OpenMM: drift, energy, density
```

These need the plugin installed, and `validate.py`'s default arms `omm/omm-md` and the exported system (`--sys-file=`,
the export above; or `--arms=omm,stock` without them). Each test prints ok or FAIL with its numbers. `omm-md --check` compares an exported system's forces with OpenMM's.

## Credits and licence

ESP is by Liang, Lu, Barnett, Greengard and Jiang ([arXiv:2505.09727](https://arxiv.org/abs/2505.09727)). The physics,
force fields and the plugin interface are OpenMM's. The code here is the repository's own (see the top-level
[README](../README.md)); the engine and plugin are [openmm-opt](https://github.com/gelnesr/openmm-opt) by [Gina El Nesr](https://github.com/gelnesr) (COFFEE-WARE); `relax/lbfgs` is liblbfgs (Copyright (c) 1990 Jorge Nocedal, 2007-2010 Naoaki Okazaki), under
the permission notice in its own files.

## Layout

- `openmm-opt/` - the engine (`src/`: `nonbonded.cuh`, `pairlist.cuh`, `mesh.cuh`, `bonded.cuh`, `integrate.cuh`) and the
  OpenMM plugin, its Python package and its tests: [openmm-opt](https://github.com/gelnesr/openmm-opt), a git submodule
- `src/` - the drivers `md.cu` (omm-md) and `nbtest.cu`, built against `openmm-opt/src`
- `ref/` - the numpy reference (the prolate split, ESP, exact Ewald) and the checkers holding the CUDA code to it
- `tools/` - `systems.py` (the benchmark systems), `export_system.py`, `validate.py`

Development notes: [dev/omm.md](../dev/omm.md).
