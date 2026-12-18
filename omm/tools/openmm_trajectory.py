"""Stock OpenMM, NVT (Langevin middle, 2 fs, HBonds, mixed, PME 5e-4, no dispersion correction): potential and
temperature every 100 steps - the trajectory omm-md is compared against.  run omm/tools/openmm_trajectory.py dhfr|apoa1 <steps>"""
import sys, os, openmm as mm, openmm.app as app, openmm.unit as u
try:   # installed, openmm-opt computes every NonbondedForce (its .pth loads it): off, so the reference is stock OpenMM's
    import openmm_opt; openmm_opt.set_drop_in(False)
except ImportError: pass
D=os.path.join(sys.prefix,'share/openmm/examples/benchmarks'); name=sys.argv[1]
pdb=app.PDBFile(os.path.join(D,{'dhfr':'5dfr_solv-cube_equil.pdb','apoa1':'apoa1.pdb'}[name]))
ff=app.ForceField('amber14-all.xml','amber14/tip3p.xml')
s=ff.createSystem(pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=0.9*u.nanometer,constraints=app.HBonds,ewaldErrorTolerance=5e-4)
for f in s.getForces():
    if isinstance(f,mm.NonbondedForce): f.setUseDispersionCorrection(False)
i=mm.LangevinMiddleIntegrator(300*u.kelvin,1/u.picosecond,0.002*u.picoseconds); i.setRandomNumberSeed(1)
c=mm.Context(s,i,mm.Platform.getPlatformByName('CUDA'),{'Precision':'mixed'}); c.setPositions(pdb.positions); c.setVelocitiesToTemperature(300*u.kelvin,1)
dof=3*s.getNumParticles()-s.getNumConstraints()-3
for k in range(int(sys.argv[2])//100+1):
    st=c.getState(getEnergy=True)
    ke=st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
    print(f'step {k*100}  potential {st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole):.1f}  temperature {2*ke/(dof*0.00831446261815324):.2f}', flush=True)
    i.step(100)
