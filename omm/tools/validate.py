"""Long-run checks of omm against stock OpenMM (mixed precision, the same system and time step).

  run omm/tools/validate.py nve --system=dhfr --ps=200      total-energy drift without a thermostat (LangevinMiddle at zero
                                                            friction): omm-md, OpenMM with omm's plugin, and stock OpenMM
  run omm/tools/validate.py nvt --system=dhfr --ps=200      mean potential energy and temperature, LangevinMiddle at 300 K
  run omm/tools/validate.py npt --system=dhfr --ps=200      mean density with OpenMM's MonteCarloBarostat (1 bar, 300 K)

Drift is fitted as a line through the total energy sampled every --sample-ps and reported in kJ/mol/ns per degree of
freedom; the first --equil-ps are dropped (OpenMM's arms equilibrate those in NVT first; omm-md runs them without a
thermostat, from the export's positions).
"""
import argparse, os, re, subprocess, sys
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import systems
try:   # installed, openmm-opt computes every NonbondedForce (its .pth loads it): off, so the stock arm is stock OpenMM - the
    import openmm_opt; openmm_opt.set_drop_in(False)   # omm arms ask for openmm-opt's force by name
except ImportError: pass
ap = argparse.ArgumentParser()
ap.add_argument('what', choices=['nve', 'nvt', 'npt'])
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None)
ap.add_argument('--ps', type=float, default=200); ap.add_argument('--equil-ps', type=float, default=20); ap.add_argument('--sample-ps', type=float, default=1)
ap.add_argument('--dt', type=float, default=2.0); ap.add_argument('--hmass', type=float, default=None)
ap.add_argument('--arms', default='omm-md,omm,stock', help='which of omm-md (the standalone engine), omm (the plugin), omm+int (the plugin and its integrator), stock')
ap.add_argument('--sys-file', default=None, help='the .ommsys export for the omm-md arm (default <system>.ommsys in the current directory)')
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')
dt = a.dt * 1e-3; steps = int(round(a.ps / dt)); sample = int(round(a.sample_ps / dt)); equil = int(round(a.equil_ps / dt))

def build(arm, barostat=False):
    s, pos, box = systems.make(a.system, 0.9, 5e-4, a.hmass, a.amber_suite)
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(True)
    if arm in ('omm', 'omm+int'):
        import openmm_opt as omm_openmm
        i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
        s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i)
    if barostat: s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    return s, pos

def dof(s):
    n = s.getNumParticles(); return 3 * n - s.getNumConstraints() - 3

def run_openmm(arm):
    s, pos = build(arm, a.what == 'npt')
    # NVE is LangevinMiddle at zero friction after an NVT equilibration: omm-md's algorithm, and OpenMM reports its kinetic
    # energy as omm-md does (from the half-step velocities)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dt * u.picoseconds)
    if arm == 'omm+int':   # (omm's integrator: NVE as a second one at zero friction, the state handed over)
        import openmm_opt as omm_openmm
        integ = omm_openmm.LangevinMiddleIntegrator(300, 1, dt)
    c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(pos); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(equil)
    if a.what == 'nve':
        if arm == 'omm+int':
            st0 = c.getState(getPositions=True, getVelocities=True); del c
            integ = omm_openmm.LangevinMiddleIntegrator(300, 0, dt)
            c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(st0.getPositions()); c.setVelocities(st0.getVelocities())
        else: integ.setFriction(0)
    mass = sum(s.getParticleMass(i).value_in_unit(u.dalton) for i in range(s.getNumParticles()))
    t, E, PE, T, rho = [], [], [], [], []
    nd = dof(s); kB = 0.00831446261815324
    for k in range(steps // sample):
        integ.step(sample)
        st = c.getState(getEnergy=True)
        pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
        t.append((k + 1) * a.sample_ps); E.append(pe + ke); PE.append(pe); T.append(2 * ke / (nd * kB))
        rho.append(mass * 1.66054 / st.getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3))
    return np.array(t), np.array(E), np.array(PE), np.array(T), np.array(rho), nd

def run_ommmd():
    path = a.sys_file or f'{a.system}.ommsys'
    exe = os.path.join(here, '..', 'omm-md')
    rep = sample; tot = steps + equil
    tot = (tot // rep + 1) * rep
    args = [exe, f'--system={path}', f'--dt={dt}', f'--steps={tot}', f'--report={rep}']
    if a.what == 'nve': args.append('--friction=0')
    if a.what == 'npt': raise SystemExit('omm-md has no barostat: NPT runs through the plugin (the omm arm)')
    out = subprocess.run(args, capture_output=True, text=True); assert out.returncode == 0, out.stderr
    rows = [(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))) for m in
            re.finditer(r't ([\d.]+) ps\s+potential ([-\d.]+) kJ/mol\s+temperature ([\d.]+) K\s+total ([-\d.]+)', out.stdout)]
    nd = int(re.search(r'(\d+) degrees of freedom', out.stdout).group(1))
    t = np.array([r[0] for r in rows]); keep = t > a.equil_ps
    return t[keep] - a.equil_ps, np.array([r[3] for r in rows])[keep], np.array([r[1] for r in rows])[keep], np.array([r[2] for r in rows])[keep], None, nd

for arm in a.arms.split(','):
    if a.what == 'npt' and arm == 'omm-md': continue
    t, E, PE, T, rho, nd = run_ommmd() if arm == 'omm-md' else run_openmm(arm)
    if a.what == 'nve':
        slope = np.polyfit(t, E, 1)[0] * 1000   # kJ/mol per ns
        print(f'{a.system} {arm} NVE {a.ps:g} ps at {a.dt:g} fs: drift {slope:+.2f} kJ/mol/ns ({slope / nd:+.2e} per degree of freedom), '
              f'fluctuation {np.std(E - np.polyval(np.polyfit(t, E, 1), t)):.1f} kJ/mol, temperature {np.mean(T):.1f} K', flush=True)
    elif a.what == 'nvt':
        print(f'{a.system} {arm} NVT {a.ps:g} ps: potential {np.mean(PE):.0f} +- {np.std(PE) / np.sqrt(len(PE)):.0f} kJ/mol (sd {np.std(PE):.0f}), '
              f'temperature {np.mean(T):.2f} K', flush=True)
    else:
        print(f'{a.system} {arm} NPT {a.ps:g} ps: density {np.mean(rho):.1f} +- {np.std(rho) / np.sqrt(len(rho)):.1f} kg/m^3, '
              f'potential {np.mean(PE):.0f} kJ/mol, temperature {np.mean(T):.2f} K', flush=True)
