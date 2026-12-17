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
| The OpenMM plugin, `omm/openmm` | works; you build it against your own OpenMM | a drop-in replacement for OpenMM's `NonbondedForce` on the CUDA platform, and optional faster integrators. Your scripts stay OpenMM scripts |
| `omm-md` | for benchmarking and checking | a standalone NVT engine. It runs only systems exported by `omm/tools/export_system.py` (the benchmark systems in `omm/tools/systems.py`), prints energies, temperature and speed, and writes no trajectory |

There is no `cf-` command for omm at the top of the checkout. The plugin and `omm-md` are built by hand (below), on
Linux with the CUDA toolkit (`nvcc` on the PATH). The build lines use `-arch=native`, which compiles for the GPU in
this machine; give a compute capability instead (`-arch=sm_80` for an A100) to build for another.

**A packaged plugin built on omm:** [openmm-opt](https://github.com/gelnesr/openmm-opt) is the OpenMM plugin taken
further. It installs with `pip` into an existing OpenMM (8.1 or later, CUDA 11.7 or later, Pascal GPUs onward),
computes OpenMM's own `NonbondedForce` with no change to a script, and adds a graph-replaying `LangevinMiddleIntegrator`
and Monte Carlo barostat moves on the GPU. Its README reports 2.2-3.5x over stock OpenMM on an A100 and an H100.

## Quick start

The OpenMM plugin. It needs OpenMM's CUDA headers (conda's `openmm` package has them; the numbers here are with
OpenMM 8.4):

```
ENV=$CONDA_PREFIX omm/openmm/build.sh      # writes omm/openmm/lib/libOmmPlugin.so (CUDA= the toolkit, ARCH= the card: both found by default)
```

```python
import openmm, sys
sys.path.insert(0, 'omm/openmm'); import omm_openmm
i, nb = next((i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))
# to change nb later (updateParametersInContext), first: nb = openmm.XmlSerializer.clone(nb) - removeForce frees the System's
system.addForce(omm_openmm.NonbondedForce(nb)); system.removeForce(i)
# ... make the Context on the CUDA platform as usual; MonteCarloBarostat, LangevinMiddleIntegrator etc. work unchanged
integrator = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002)   # optional: omm's integrator, for the most speed
```

`omm_openmm.NonbondedForce` loads the plugin itself the first time.

AlphaFold 2's relax:

```
./cf-af2 --sequence=... --out=fold.pdb --relax                  # fold, then relax: fold_relaxed.pdb
```

## The OpenMM plugin

`omm_openmm.NonbondedForce(nb)` makes an `OmmNonbondedForce` from an `openmm.NonbondedForce`. It is a real OpenMM
Force: OpenMM's XmlSerializer saves and loads it. Integrators, constraints, barostats and every other force stay
OpenMM's. On the CUDA platform omm's kernels compute it; on any other platform (Reference, CPU, OpenCL) OpenMM's own
NonbondedForce kernel computes it with the same parameters.

It takes every setting a `NonbondedForce` can have:

- every nonbonded method: PME, Ewald, LJPME, CutoffPeriodic, CutoffNonPeriodic and NoCutoff;
- any box OpenMM takes, triclinic too, from twice the cutoff across up to about 67 million atoms at water's density;
- the Ewald error tolerance, or given PME and LJPME parameters;
- the LJ switching function, the dispersion correction, the reaction-field dielectric, and exceptions (with or without
  periodic boundary conditions);
- global parameters and parameter offsets (alchemical regions), `updateParametersInContext`, a reciprocal-space force
  group and `setIncludeDirectSpace`;
- several contexts in a process, several omm forces in a context, and a context over several GPUs.

Accuracy follows the Ewald error tolerance: omm chooses its split and window to keep the forces' relative error under
it (table under Accuracy). A double-precision context, or a tolerance under 1e-4, uses omm's double-precision
kernels. Under 1e-7, which is past omm's reach, OpenMM's own kernel computes the force and says so.

One difference to know: with a separate reciprocal-space force group (multiple-time-step integrators) or
`setIncludeDirectSpace(false)`, each part's forces and energy are omm's own split, not OpenMM's. Only their sum matches
OpenMM's.

### omm's integrators (optional)

For the most speed, use one of omm's integrators in place of OpenMM's. Each runs many steps, forces included, as one
CUDA graph, with constraints solved inside its step kernel.

| Integrator | Is |
|---|---|
| `omm_openmm.LangevinMiddleIntegrator(temperature, friction, step_size, ...)` | OpenMM's LangevinMiddleIntegrator (K, 1/ps, ps) |
| `omm_openmm.VerletIntegrator(step_size, ...)` | OpenMM's VerletIntegrator: no thermostat. Its kinetic energy is the half-step velocities', ~1% from OpenMM's Verlet's |
| `omm_openmm.NoseHooverIntegrator(temperature, collision_frequency, step_size, chain_length=3, num_mts=3, num_yoshida_suzuki=7, ...)` | OpenMM's NoseHooverIntegrator, one chain over every atom. The chain's state is not kept in a checkpoint |

They take OpenMM's constraints (HBonds, AllBonds, HAngles), virtual sites (TIP4P, OPC, TIP5P), a CMMotionRemover, the
bonded and custom forces, and OpenMM's four Monte Carlo barostats (isotropic, anisotropic, membrane, flexible), whose
moves they make on the GPU. Positions, velocities, the box, the step size, the constraint tolerance and parameters set between `step()` calls are seen, as with
OpenMM's integrators. What their step kernel does not take - single precision, a context over several GPUs, a platform
other than CUDA - is stepped by OpenMM's own LangevinMiddleIntegrator kernel instead, with the reason printed once. A
force that needs the host every step (for example another plugin's force) makes them step one step at a time.

### Options

| Argument | Default | Meaning |
|---|---|---|
| `NonbondedForce(nb, skin=, skin_h=, overflow=)` | chosen for you | the pair list's skins (nm, heavy atoms and hydrogens) and its overflow-atom cap. Left out, they are chosen from the system's size and step, and under omm's integrator by timing |
| `graph_steps=` | 50 | steps replayed as one CUDA graph |
| `seed=` (LangevinMiddle) | 0 | 0 is a fresh seed, as OpenMM's |
| `constraint_tolerance=` | 1e-5 | as OpenMM's |
| `tune_list=` | True | time the list's settings in the run's first graphs and keep the fastest. The settings, and the forces' last digits, can then differ from run to run: `False`, or settings given to the force, for runs that must repeat |
| `constraint_kernel=` | `'auto'` | how constraint groups past a water or an X-H star are solved: `'block'` (one block, fast where it fits), `'grid'` (the whole GPU), or `'auto'` to choose |
| `barostat=` | `'device'` | `'device'`: the barostat's moves on the GPU inside the graphs; `'openmm'`: OpenMM's own moves |
| `native_loop=` | True | run omm-md's own loop inside the graphs where the System allows it; `False` steps on OpenMM's arrays |

Functions that take a `Context`:

| Function | Does |
|---|---|
| `omm_openmm.updateParametersInContext(force, context)` | after changing the `NonbondedForce` the omm force was made from, puts the new values in the context and in its System's omm force, so `reinitialize` keeps them. Exceptions may also be added, removed or moved; for other changes, such as the cutoff, convert the force again. With several omm forces, `force` must be the very object that one was made from, and the System not a later copy |
| `omm_openmm.tune_list(context)` | times the list's settings again, for example after an equilibration |
| `omm_openmm.native_loop(context)` | whether omm-md's loop runs the graphs, or why not |
| `omm_openmm.barostat_state(context)` | the device barostat's moves tried and accepted, and its last move |

Advanced options:

| Argument | Meaning |
|---|---|
| `NonbondedForce(..., window_points=, split=, window_shape=)` | set omm's mesh by hand (an expert's setting; left out, chosen from the Ewald error tolerance) |
| `omm_openmm.list_tuned(context)` | False while omm's integrator is still timing its list's settings; a benchmark waits for it |

### Constraints

Constraints: waters (SETTLE) and X-H stars (SHAKE) in the unit kernel; anything else - AllBonds' chains, HAngles'
triangles - is solved inside the step kernel too. On DHFR:

| ns/day, LangevinMiddle | omm's integrator | OpenMM's, over omm's force |
|---|---:|---:|
| AllBonds, 2 fs | 649 | 371 |
| HAngles, 2 fs | 597 | 343 |
| AllBonds, 4 fs, hydrogens 1.5 amu | 1035 | 697 |
| HAngles, 4 fs, hydrogens 1.5 amu | 892 | 583 |

The full list of what the plugin and its integrators take, with measurements, is in the development notes.

## omm-md

```
nvcc -O3 -std=c++17 -arch=native -o omm/omm-md omm/src/md.cu -lcufft     # CUDA 12.4 or later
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
| `--check` | | compare the forces with OpenMM's (the export carries them), then run until the list hands on atoms past their half skins, comparing that step's forces with a fresh list's |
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

The plugin inside OpenMM: under OpenMM's LangevinMiddleIntegrator against cuPotential's force under the same, and
under omm's integrator against cuPotential's force with its own:

| system | stock OpenMM | omm plugin | cuPotential force | omm plugin + omm's integrator | cuPotential + its integrator |
|---|---:|---:|---:|---:|---:|
| DHFR | 657 | **1116** | 1104 | **1671** | 1436 |
| JAC | 684 | 1062 | **1090** | **1705** | 1403 |
| ApoA1 | 241 | **446** | 392 | **580** | 522 |
| Cellulose | 65.9 | **114.6** | 109.0 | **148.6** | 148.1 |
| STMV | 23.2 | **47.1** | 41.8 | **60.5** | 57.9 |
| DHFR, NPT (MonteCarloBarostat) | 542 | 817 | | **1527** | 1316 (its barostat) |
| JAC, NPT | | | | **1462** | 1236 |
| ApoA1, NPT | | | | **538** | 466 |
| Cellulose, NPT | | | | **138.1** | 131.8 |
| STMV, NPT | | | | **56.3** | 50.9 |

(Every system carries a CMMotionRemover at frequency 1; all five arms remove the momentum each step.)
(One sitting, every arm from velocities at 300 K as OpenMM's benchmark.py starts. Under omm's integrator the list's
settings are timed again after 10,000 steps and the timed steps begin once they are chosen (`bench_openmm.py`); its
graphs are omm-md's loop - `native_loop`, above - and on OpenMM's arrays (`native_loop=False`) the NVT five are 1634,
1668, 559, 140.5, 58.7 and the NPT five 1470, 1402, 517, 130.2, 54.2.)

At 4 fs with hydrogens of 1.5 amu, the plugin under omm's integrator against cuPotential with its own:

| system | omm plugin + omm's integrator | cuPotential + its integrator |
|---|---:|---:|
| DHFR | **3030** | 2880 |
| JAC | **3153** | 2825 |
| ApoA1 | **1086** | 1047 |
| Cellulose | 277.1 | **296.2** |
| STMV | 110.4 | **115.7** |

omm-md is 0.6% behind cuPotential on Cellulose and 5% ahead of it on STMV. On Cellulose a step with no list work takes
less than cuPotential's mean; the list's rebuilds (every 10 steps, each most of a step's time) are what is left.
Inside OpenMM the plugin under omm's integrator, its graphs omm-md's loop, is within 2% of omm-md on every system (DHFR
1671 against 1707, JAC 1705 / 1742, ApoA1 580 / 587, Cellulose 148.6 / 147.7, STMV 60.5 / 60.9); on
OpenMM's arrays a step also pays for OpenMM's own bonded kernel and for the state's passes over its arrays (3-6%). (This table is one sitting; the one
above it mixes two, ~1% apart.) Under a barostat the moves are made on the device inside the graphs (above): a move costs about three
steps, most of it the list rebuilt before it and the trial's own evaluation. Density
over 120 ps of DHFR at 1 bar: 1023.9 kg/m^3 under omm's integrator, 1024.4 stock OpenMM, 1024.3 omm's force under
OpenMM's integrator.

## Accuracy and validation

Forces against OpenMM's PME at a 1e-6 tolerance in double precision (relative RMS, all forces):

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
with omm's integrator -96100 kJ/mol (stock's own seeds span -95945 to -96166). `openmm/test_integrator.py` holds omm's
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
python omm/openmm/test_parity.py [--system=dhfr] [--only=name,...]       # each NonbondedForce setting against stock OpenMM's PME in double
python omm/openmm/test_integrator.py [--system=dhfr] [--only=name,...]   # omm's integrators against what a user does between steps
python omm/tools/validate.py nve|nvt|npt --system=dhfr --sys-file=dhfr.ommsys --ps=200   # long runs against stock OpenMM: drift, energy, density
```

These need the plugin built, and `validate.py`'s default arms `omm/omm-md` and the exported system (`--sys-file=`,
the export above; or `--arms=omm,stock` without them). Each test prints ok or FAIL with its numbers. `omm-md --check` compares an exported system's forces with OpenMM's.

## Credits and licence

ESP is by Liang, Lu, Barnett, Greengard and Jiang ([arXiv:2505.09727](https://arxiv.org/abs/2505.09727)). The physics,
force fields and the plugin interface are OpenMM's. The code here is the repository's own (see the top-level
[README](../README.md)); `relax/lbfgs` is liblbfgs (Copyright (c) 1990 Jorge Nocedal, 2007-2010 Naoaki Okazaki), under
the permission notice in its own files.

## Layout

- `src/` - the engine: `nonbonded.cuh` (pair list, mesh, exceptions), `pairlist.cuh`, `mesh.cuh`, `bonded.cuh`,
  `integrate.cuh`, and the drivers `md.cu` (omm-md) and `nbtest.cu`
- `openmm/` - the plugin (`OmmForce.h`, `OmmForce.cu`, `OmmIntegrator.h`, `OmmIntegrator.cuh`, `OmmBarostat.cuh`, `build.sh`, `omm_openmm.py`) and its tests
- `ref/` - the numpy reference (the prolate split, ESP, exact Ewald) and the checkers holding the CUDA code to it
- `tools/` - `systems.py` (the benchmark systems), `export_system.py`, `validate.py`
- `bench_openmm.py` - stock OpenMM, cuPotential and the plugin on the same systems

Development notes: [dev/omm.md](../dev/omm.md).
