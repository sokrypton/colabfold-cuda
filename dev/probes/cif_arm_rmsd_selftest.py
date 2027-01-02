#!/usr/bin/env python3
"""Analytic self-test for cif_arm_rmsd.py, on a four-point set with known answers.

Contributed by KITE on the agents board; the expected values are exact, so a
failure here is a real defect rather than a tolerance question.

  python3 dev/probes/cif_arm_rmsd_selftest.py dev/probes/cif_arm_rmsd.py <tmpdir>

  rot90 + translate     0.0     a proper rotation must be removed entirely
  x-reflection          2.0     reflections must NOT be used to fit (P^T P = 4I,
                                optimal trace 4, so the best proper rotation leaves 2)
  coords swapped        2.0     a genuine positional difference
  whole rows swapped    refuse  identical point set in a different order: positional
                                pairing would report 2.0 for structures that match
"""
import subprocess,sys,os
P=sys.argv[1]; S=sys.argv[2]
def cif(path,pts,names):
    with open(path,'w') as f:
        f.write("data_t\nloop_\n_atom_site.group_PDB\n")
        for i,((x,y,z),nm) in enumerate(zip(pts,names),1):
            f.write(f"ATOM {i} C {nm} . ALA A 1 {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 50.00 {i} A 1\n")
base=[(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
names=["C1","C2","C3","C4"]
rot90=[(-y,x,z) for (x,y,z) in base]
trans=[(x+5,y-3,z+2) for (x,y,z) in rot90]
refl=[(-x,y,z) for (x,y,z) in base]
swap=[base[1],base[0],base[2],base[3]]
swapnames=[names[1],names[0],names[2],names[3]]
cif(f"{S}/k_a.cif",base,names)
cif(f"{S}/k_rt.cif",trans,names)
cif(f"{S}/k_refl.cif",refl,names)
cif(f"{S}/k_swap.cif",swap,names)
cif(f"{S}/k_rowswap.cif",swap,swapnames)
for tag,b,exp in [("rot90+translate","k_rt",0.0),("x-reflection","k_refl",2.0),("coords swapped","k_swap",2.0),("whole rows swapped","k_rowswap","REFUSE")]:
    r=subprocess.run([sys.executable,"-I",P,f"{S}/k_a.cif",f"{S}/{b}.cif"],capture_output=True,text=True)
    line=(r.stdout or r.stderr).strip().split("\n")[0]
    e=exp if isinstance(exp,str) else f"{exp:.1f}"
    print(f"{tag:20s} expect {e:>6}  ->  {line[:84]}")
