# omm_openmm's integrators take plain floats or openmm.unit quantities: each made both ways, and the value it stores
# (read back from its XML) checked. Needs the built plugin (build.sh), not a GPU: no context is made.
#   python omm/openmm/test_units.py
# (A friction of 1.0/picosecond was refused: it was converted with 1/u.picosecond, which is a Quantity, not a Unit.)
import os, re, sys
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import omm_openmm

def stored(integ, name):
    return float(re.search(name + r'="([^"]+)"', mm.XmlSerializer.serialize(integ)).group(1))

T, DT = 300 * u.kelvin, 4 * u.femtoseconds
cases = [
    ('Langevin friction 1.0/picosecond', lambda: omm_openmm.LangevinMiddleIntegrator(T, 1.0 / u.picosecond, DT), 'friction', 1.0),
    ('Langevin friction 1.0 (float)', lambda: omm_openmm.LangevinMiddleIntegrator(300, 1.0, 0.004), 'friction', 1.0),
    ('Langevin friction 0.002/femtosecond', lambda: omm_openmm.LangevinMiddleIntegrator(T, 0.002 / u.femtosecond, DT), 'friction', 2.0),
    ('Langevin friction 1.0 picosecond**-1', lambda: omm_openmm.LangevinMiddleIntegrator(T, 1.0 * u.picosecond**-1, DT), 'friction', 1.0),
    ('Langevin step 4 femtoseconds', lambda: omm_openmm.LangevinMiddleIntegrator(T, 1.0, DT), 'stepSize', 0.004),
    ('Langevin temperature 300 kelvin', lambda: omm_openmm.LangevinMiddleIntegrator(T, 1.0, DT), 'temperature', 300.0),
    ('NoseHoover frequency 1.0/picosecond', lambda: omm_openmm.NoseHooverIntegrator(T, 1.0 / u.picosecond, DT), 'nhFrequency', 1.0),
    ('NoseHoover frequency 1.0 (float)', lambda: omm_openmm.NoseHooverIntegrator(300, 1.0, 0.004), 'nhFrequency', 1.0),
    ('Verlet (friction 0)', lambda: omm_openmm.VerletIntegrator(DT), 'friction', 0.0),
]
failed = 0
for name, make, attr, want in cases:
    try:
        got = stored(make(), attr)
        ok = abs(got - want) <= 1e-12 * max(1.0, abs(want))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {attr} {got} (want {want})")
    except Exception as e:
        ok = False
        print(f'FAIL {name}: {type(e).__name__}: {e}')
    failed += not ok
print(f'{failed} failed')
sys.exit(1 if failed else 0)
