"""omm as an OpenMM force on the CUDA platform.

    import omm_openmm
    omm_openmm.load()                                   # the plugin (omm/openmm/lib), once a process
    i, nb = next((i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))
    # to change nb later, first: nb = openmm.XmlSerializer.clone(nb) - removeForce frees the System's
    system.addForce(omm_openmm.NonbondedForce(nb)); system.removeForce(i)

The NonbondedForce (PME or Ewald, a rectangular box; its switching function, global parameters and offsets, Ewald error
tolerance down to 1e-4 taken as OpenMM takes them) is replaced by omm's ESP electrostatics with the same LJ and
exceptions; omm_openmm.updateParametersInContext(nonbondedForce, context) after changing that NonbondedForce. Integrators, constraints, barostats and the other forces are OpenMM's own. skin, skin_h (nm) and
overflow (atoms) tune omm's pair list; left out, they are chosen from the system's size.
"""
import itertools, os, re
import openmm

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib')
_loaded = False
_sources = itertools.count(1)

def load():
    global _loaded
    if _loaded: return
    if not os.path.exists(os.path.join(LIB, 'libOmmPlugin.so')): raise RuntimeError(f'no plugin in {LIB}: run omm/openmm/build.sh')
    openmm.Platform.loadPluginsFromDirectory(LIB)
    failures = openmm.Platform.getPluginLoadFailures()
    if failures: raise RuntimeError('the omm plugin did not load: ' + '; '.join(failures))
    _loaded = True

def NonbondedForce(force, skin=None, skin_h=None, overflow=None, window_points=None, split=None, window_shape=None):
    """an OmmNonbondedForce standing in for `force` (an openmm.NonbondedForce), copied from it in the plugin (the
    force's address handed over in a node of omm's type: no XML of its particles - 19 s of an STMV run's start).
    window_points (5, 6; 8, 10 in double), split (the ESP split's shape c) and window_shape (c1) set omm's mesh by hand
    - an expert's setting: left out, they are chosen from the Ewald error tolerance"""
    load()
    if not isinstance(force, openmm.NonbondedForce): raise ValueError('not a NonbondedForce')
    if not hasattr(force, '_omm_source'): force._omm_source = next(_sources)   # (for updateParametersInContext)
    xml = (f'<?xml version="1.0" ?>\n<Force type="OmmNonbondedForce" version="1" ommFrom="{int(force.this)}" ommSource="{force._omm_source}"'
           f' ommSkin="{-1 if skin is None else skin}" ommSkinH="{-1 if skin_h is None else skin_h}"'
           f' ommOverflow="{-1 if overflow is None else int(overflow)}"'
           f' ommP="{-1 if window_points is None else int(window_points)}" ommC="{-1 if split is None else split}" ommC1="{-1 if window_shape is None else window_shape}"/>')
    return openmm.XmlSerializer.deserialize(xml)

def updateParametersInContext(force, context):
    """after changing `force` - the openmm.NonbondedForce an omm force in `context` was made from (its particles' and
    exceptions' parameters, its offsets' scales) - the new values into the context, as NonbondedForce's own
    updateParametersInContext (the same particles and offsets' targets; exceptions may be added, removed or moved to
    other particles, which OpenMM's own refuses)"""
    import ctypes
    load()
    lib = ctypes.CDLL(os.path.join(LIB, 'libOmmPlugin.so'))
    err = ctypes.create_string_buffer(1024)
    if lib.ommUpdateParametersInContext(ctypes.c_void_p(int(force.this)), ctypes.c_void_p(int(context.this)), err, len(err), getattr(force, '_omm_source', 0)):
        raise openmm.OpenMMException(err.value.decode())

def barostat_state(context):
    """the device barostat of `context`'s omm integrator (barostat='device'): a dict - its moves tried and accepted,
    those not taken for the pair list's skins (tight), the largest volume change it tries along each axis (nm^3; an
    isotropic barostat's is the first), and its last move (accepted, not taken (last_tight), its axis, the three length scales, dV and dA, the
    engine's energies before and at the trial, the energy's volume term times the volume, the box before the move, the
    trial's and the one now: the diagonal then b_x, c_x, c_y; a flexible barostat's volume_scale[0] is its largest
    change of a box element, nm) - or None when the moves are OpenMM's own"""
    import ctypes
    load()
    lib = ctypes.CDLL(os.path.join(LIB, 'libOmmPlugin.so'))
    out = (ctypes.c_double * 35)(); err = ctypes.create_string_buffer(1024)
    r = lib.ommBarostatState(ctypes.c_void_p(int(context.this)), out, err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r: return None
    return dict(tried=int(out[0]), accepted=int(out[1]), tight=int(out[2]), volume_scale=list(out[22:25]), last_accepted=bool(out[3]), last_tight=bool(out[34]), last_axis=int(out[4]),
                last_scale=list(out[25:28]), last_dV=out[5], last_dA=out[6], last_e_old=out[7], last_e_new=out[8], e_volume=out[9], last_box_old=list(out[10:16]), last_box_trial=list(out[28:34]), box=list(out[16:22]))

def tune_list(context):
    """time the pair list's settings again in `context`'s omm integrator's next graphs (its tune_list, which times them in
    a run's first graphs): after an equilibration - a system still warming or cooling moves its atoms at another pace,
    and the settings timed then are that pace's (ApoA1 begun from its benchmark structure: 1.2% slower than the settings
    timed once it had settled)"""
    import ctypes
    load()
    lib = ctypes.CDLL(os.path.join(LIB, 'libOmmPlugin.so'))
    err = ctypes.create_string_buffer(1024)
    r = lib.ommTuneList(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r: raise openmm.OpenMMException("tune_list: the context's integrator is not omm's")

def list_tuned(context):
    """False while `context`'s omm integrator is still timing its list's settings (tune_list) in the run's graphs - a
    benchmark waits for it; True once they are chosen, or where they are not timed"""
    import ctypes
    load()
    lib = ctypes.CDLL(os.path.join(LIB, 'libOmmPlugin.so'))
    err = ctypes.create_string_buffer(1024)
    r = lib.ommListTuned(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r == 2: raise openmm.OpenMMException("list_tuned: the context's integrator is not omm's")
    return r == 0

def native_loop(context):
    """whether `context`'s omm integrator runs omm-md's loop inside its graphs (LangevinMiddleIntegrator's native_loop):
    (True, '') once a graph of it has run, or (False, why not)"""
    import ctypes
    load()
    lib = ctypes.CDLL(os.path.join(LIB, 'libOmmPlugin.so'))
    err = ctypes.create_string_buffer(1024)
    r = lib.ommNativeLoop(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    return (r == 0, err.value.decode())

def NoseHooverIntegrator(temperature, collision_frequency, step_size, chain_length=3, num_mts=3, num_yoshida_suzuki=7, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's NoseHooverIntegrator (one chain over every atom, its leapfrog-middle scheme and chain arithmetic) under
    omm's step kernel and graphs. temperature K, collision frequency 1/ps, step ps. What omm's step kernel does not take
    (single precision) is an error here: openmm.NoseHooverIntegrator steps that. The chain's state is not in a
    checkpoint or a State. constraint_kernel, native_loop: LangevinMiddleIntegrator's."""
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    import openmm.unit as u
    v = lambda q, unit: q.value_in_unit(unit) if hasattr(q, 'value_in_unit') else float(q)
    load()
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{constraint_tolerance!r}" temperature="{v(temperature, u.kelvin)!r}" friction="0.0" randomSeed="0" graphSteps="{int(graph_steps)}" '
           f'tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nhChain="{int(chain_length)}" nhMTS="{int(num_mts)}" nhYS="{int(num_yoshida_suzuki)}" nativeLoop="{int(bool(native_loop))}" '
           f'nhFrequency="{v(collision_frequency, u.picosecond**-1)!r}" integrationForceGroups="-1"/>')
    return openmm.XmlSerializer.deserialize(xml)

def VerletIntegrator(step_size, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's VerletIntegrator (leapfrog, no thermostat) under omm's step kernel and graphs: omm's LangevinMiddle
    integrator at zero friction, which is that scheme - the same positions as OpenMM's VerletIntegrator from the same
    state to the forces' rounding (test_integrator.py's verlet). The kinetic energy it reports is the stored half-step
    velocities' (as LangevinMiddle's), ~1% from OpenMM's VerletIntegrator's, which moves them half a step on first."""
    return LangevinMiddleIntegrator(0, 0, step_size, graph_steps=graph_steps, constraint_tolerance=constraint_tolerance, tune_list=tune_list, constraint_kernel=constraint_kernel, barostat=barostat, native_loop=native_loop)

def LangevinMiddleIntegrator(temperature, friction, step_size, graph_steps=50, seed=0, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """omm's LangevinMiddle integrator: OpenMM's scheme, its update fused into one kernel a constraint cluster (waters,
    X-H stars: HBonds) and runs of graph_steps steps - forces included - replayed as one CUDA graph when no force in the
    system needs the host every step (another plugin's force does: then a step at a time). temperature K, friction 1/ps, step ps
    (plain floats or openmm.unit quantities). tune_list: the force's pair-list settings (skin, skin_h, overflow), when
    all three were left out, chosen by timing the run's first graphs (again on omm_openmm.tune_list(context), after an
    equilibration) - the steps are the run's own; the settings, and
    with them the forces' last digits, can differ from run to run (False: the force's table by size and step).
    constraint_kernel: how constraint components past a water or an X-H star (AllBonds, HAngles) are solved - 'auto': a
    component in one block where it fits its shared memory (faster), in kernels over the whole GPU where it does not (a
    chain past ~370 residues); 'block' or 'grid': that one for every component.
    barostat: the moves of a System's Monte Carlo barostat (OpenMM's isotropic, anisotropic, membrane or flexible one) -
    'device': made on the GPU inside the graphs (the same move and acceptance rule, its random numbers omm's own) where
    they can be: one omm force, no CustomExternalForce; 'openmm': OpenMM's barostat's own, each on a
    step taken directly.
    native_loop: omm-md's own loop inside the graphs - its state and its bonded terms, OpenMM's arrays read at a call's
    start and written at its end (the same scheme and noise; ~5% faster) - where the System is what omm-md runs: one omm
    force, HarmonicBond/HarmonicAngle/PeriodicTorsion/RBTorsion/CMAPTorsion forces, CustomBond/CustomAngle/CustomTorsion/CustomExternal
    forces, CustomCompoundBond/CustomCentroidBond forces, a CustomCVForce over these and a CustomNonbondedForce (each
    expression a kernel of the loop's), a CMMotionRemover or none, any constraints, virtual sites, no barostat or one whose moves are on the device, mixed or double precision; any other System is stepped on OpenMM's arrays (omm_openmm.native_loop(context) says
    which, and why). False: on OpenMM's arrays whatever the System."""
    import openmm.unit as u
    v = lambda q, unit: q.value_in_unit(unit) if hasattr(q, 'value_in_unit') else float(q)
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    load()
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{constraint_tolerance!r}" temperature="{v(temperature, u.kelvin)!r}" friction="{v(friction, u.picosecond**-1)!r}" '
           f'randomSeed="{int(seed)}" graphSteps="{int(graph_steps)}" tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nativeLoop="{int(bool(native_loop))}" integrationForceGroups="-1"/>')
    return openmm.XmlSerializer.deserialize(xml)
