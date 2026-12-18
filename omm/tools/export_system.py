"""Export an OpenMM system's NonbondedForce to omm's flat binary, with OpenMM's own nonbonded forces as reference.

  run omm/tools/export_system.py --system=dhfr|apoa1|jac|cellulose|stmv --out=<file.ommsys> [--hmass=1.5] [--amber-suite=<dir>]
(the systems: tools/systems.py)

Layout (little endian):
  int32 magic 0x4f4d4d31 ('OMM1'), int32 N, int32 nexc
  float64 box[3], cutoff (nm), ewald tolerance
  float64 pos[N][3] (nm), q[N] (e), sigma[N] (nm), epsilon[N] (kJ/mol)
  int32 exc_i[nexc], exc_j[nexc]; float64 exc_qq[nexc] (e^2), exc_sigma[nexc], exc_eps[nexc]
  float64 ref_force[N][3] (kJ/mol/nm) and ref_energy: the NonbondedForce alone, PME at --ref-tolerance (1e-6) in double precision,
  no dispersion correction
then the rest of the system (omm-md reads it; nbtest stops before it):
  float64 mass[N] (dalton)
  int32 nbond;    nbond x (int32 i, j; float64 r0 nm, k kJ/mol/nm^2)            E = k/2 (r - r0)^2
  int32 nangle;   nangle x (int32 i, j, k; float64 theta0 rad, k kJ/mol/rad^2)    E = k/2 (theta - theta0)^2
  int32 ntorsion; ntorsion x (int32 i, j, k, l, periodicity; float64 phase rad, k kJ/mol)  E = k (1 + cos(n phi - phase))
  int32 nconstraint; nconstraint x (int32 i, j; float64 distance nm)
  float64 all_force[N][3], all_energy: every force together (the same PME, double, no dispersion correction)
  float64 disp: the long-range dispersion correction's coefficient (kJ/mol nm^3: the correction is disp / V), OpenMM's at
  the export (older files end before it: no correction)
"""
import argparse, os, sys, struct
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
try:   # installed, openmm-opt computes every NonbondedForce (its .pth loads it): off, so the reference is stock OpenMM's
    import openmm_opt; openmm_opt.set_drop_in(False)
except ImportError: pass

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--out', required=True)
ap.add_argument('--cutoff', type=float, default=0.9)
ap.add_argument('--hmass', type=float, default=None, help='hydrogen mass (amu), repartitioned from the heavy atom')
ap.add_argument('--amber-suite', default=None, help='the extracted Amber20 benchmark suite (jac, cellulose, stmv)')
ap.add_argument('--ref-tolerance', type=float, default=1e-6, help="the reference PME's error tolerance (OpenMM in double returns ~1e31 kJ/mol on Cellulose at 1e-6, and cannot plan STMV's FFT)")
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import systems
s, positions, _ = systems.make(a.system, a.cutoff, a.ref_tolerance, a.hmass, a.amber_suite)
nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
nb.setUseDispersionCorrection(False)
assert not nb.getUseSwitchingFunction()
for f in s.getForces(): f.setForceGroup(1 if isinstance(f, mm.NonbondedForce) else 0)   # (swig hands back a new proxy each call: `is` never matches)
N = s.getNumParticles()
q = np.zeros(N); sig = np.zeros(N); eps = np.zeros(N)
for i in range(N):
    qi, si, ei = nb.getParticleParameters(i)
    q[i] = qi.value_in_unit(u.elementary_charge); sig[i] = si.value_in_unit(u.nanometer); eps[i] = ei.value_in_unit(u.kilojoule_per_mole)
E = nb.getNumExceptions()
ei = np.zeros(E, np.int32); ej = np.zeros(E, np.int32); eqq = np.zeros(E); es = np.zeros(E); ee = np.zeros(E)
for k in range(E):
    i, j, qq, sg, ep = nb.getExceptionParameters(k)
    ei[k], ej[k] = i, j; eqq[k] = qq.value_in_unit(u.elementary_charge**2)
    es[k] = sg.value_in_unit(u.nanometer); ee[k] = ep.value_in_unit(u.kilojoule_per_mole)
bv = [np.array(v.value_in_unit(u.nanometer)) for v in s.getDefaultPeriodicBoxVectors()]
assert all(abs(bv[k][j]) < 1e-9 for k in range(3) for j in range(3) if j != k), f'a triclinic box (omm takes a rectangular one): {bv}'
box = np.array([bv[k][k] for k in range(3)])
pos = np.array(positions.value_in_unit(u.nanometer))
c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('CUDA'), {'Precision': 'double'})
c.setPositions(positions)
st = c.getState(getForces=True, getEnergy=True, groups={1})
F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer)
En = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
assert abs(En) < 1e3 * N, f'the reference nonbonded energy is {En:.3g} kJ/mol: OpenMM\'s PME broke (try a looser --ref-tolerance)'
with open(a.out, 'wb') as f:
    f.write(struct.pack('<3i', 0x4f4d4d31, N, E)); f.write(struct.pack('<5d', *box, a.cutoff, a.ref_tolerance))
    for arr in (pos, q, sig, eps): f.write(np.ascontiguousarray(arr, '<f8').tobytes())
    f.write(ei.astype('<i4').tobytes()); f.write(ej.astype('<i4').tobytes())
    for arr in (eqq, es, ee): f.write(arr.astype('<f8').tobytes())
    f.write(np.ascontiguousarray(F, '<f8').tobytes()); f.write(struct.pack('<d', En))
    f.write(np.array([s.getParticleMass(i).value_in_unit(u.dalton) for i in range(N)], '<f8').tobytes())
    hb = [g for g in s.getForces() if isinstance(g, mm.HarmonicBondForce)]
    ha = [g for g in s.getForces() if isinstance(g, mm.HarmonicAngleForce)]
    pt = [g for g in s.getForces() if isinstance(g, mm.PeriodicTorsionForce)]
    known = (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce, mm.NonbondedForce, mm.CMMotionRemover)
    other = [type(g).__name__ for g in s.getForces() if not isinstance(g, known)]
    assert not other, f'forces omm-md does not have: {other}'
    bonds = [g.getBondParameters(k) for g in hb for k in range(g.getNumBonds())]
    f.write(struct.pack('<i', len(bonds)))
    for i, j, r0, kk in bonds: f.write(struct.pack('<2i2d', i, j, r0.value_in_unit(u.nanometer), kk.value_in_unit(u.kilojoule_per_mole/u.nanometer**2)))
    angles = [g.getAngleParameters(k) for g in ha for k in range(g.getNumAngles())]
    f.write(struct.pack('<i', len(angles)))
    for i, j, k_, t0, kk in angles: f.write(struct.pack('<3i2d', i, j, k_, t0.value_in_unit(u.radian), kk.value_in_unit(u.kilojoule_per_mole/u.radian**2)))
    tors = [g.getTorsionParameters(k) for g in pt for k in range(g.getNumTorsions())]
    f.write(struct.pack('<i', len(tors)))
    for i, j, k_, l, per, ph, kk in tors: f.write(struct.pack('<5i2d', i, j, k_, l, per, ph.value_in_unit(u.radian), kk.value_in_unit(u.kilojoule_per_mole)))
    cons = [s.getConstraintParameters(k) for k in range(s.getNumConstraints())]
    f.write(struct.pack('<i', len(cons)))
    for i, j, dd in cons: f.write(struct.pack('<2id', i, j, dd.value_in_unit(u.nanometer)))
    st = c.getState(getForces=True, getEnergy=True)
    f.write(np.ascontiguousarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer), '<f8').tobytes())
    f.write(struct.pack('<d', st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)))
    # the dispersion correction's coefficient: OpenMM's, from the nonbonded energy with it and without, at this box
    nb.setUseDispersionCorrection(True)
    cd = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('CUDA'), {'Precision': 'double'}); cd.setPositions(positions)
    Ed = cd.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); del cd
    nb.setUseDispersionCorrection(False)
    f.write(struct.pack('<d', (Ed - En) * box[0] * box[1] * box[2]))
    print(f'  {len(bonds)} bonds, {len(angles)} angles, {len(tors)} torsions, {len(cons)} constraints; all forces energy '
          f'{st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole):.2f} kJ/mol')
print(f'{a.system}: {N} atoms, {E} exceptions ({(eqq != 0).sum()} with charge, {(ee != 0).sum()} with LJ), box {box} nm, '
      f'nonbonded energy {En:.2f} kJ/mol -> {a.out}')
