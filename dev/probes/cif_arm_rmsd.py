#!/usr/bin/env python3
"""Superposed all-atom RMSD between two CIFs written by two arms of one experiment.

A confidence-only parity check can miss a structural difference of several angstroms
(see dev/README.md). This computes the difference directly.

  python3 dev/probes/cif_arm_rmsd.py a.cif b.cif [--per-residue] [--no-superpose]

Exits 1 if the files cannot be compared, 0 otherwise.  The RMSD is printed, never
judged: "different" is not "worse", and deciding which arm is better needs a
reference structure, not agreement between the two arms.
"""
import argparse, math, sys

try:
    import numpy  # noqa: F401  (kabsch needs it; fail early with a clear message)
except ImportError:
    sys.exit("this probe needs numpy: python3 -m pip install numpy, or run it inside the build env")


def atoms(path):
    """(residue label, element, x, y, z) per ATOM/HETATM, in file order."""
    out = []
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            f = line.split()
            if len(f) < 13:
                continue
            try:
                res = f"{f[5]}{f[8]}" if len(f) > 8 else (f[5] if len(f) > 5 else "?")
                out.append((res, f[2], float(f[10]), float(f[11]), float(f[12])))
            except ValueError:
                continue
    return out


def kabsch(P, Q):
    """Rotation aligning centred P onto centred Q (Kabsch), via numpy's SVD.

    Implemented with numpy deliberately. A hand-rolled eigen-decomposition stood here
    first and returned a *suboptimal* rotation: every RMSD it produced was too high,
    by 0.007 A on one pair of structures and by 0.32 A (75%) on another. Optimal
    superposition minimises the RMSD, so a too-high number is the only symptom, and
    nothing about the output looks wrong. Do not replace this with a pure-python
    substitute unless you check it against a known-good implementation first.
    """
    import numpy as np
    H = np.asarray(P).T @ np.asarray(Q)
    U, _s, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--per-residue", action="store_true", help="worst 10 residues by deviation")
    ap.add_argument("--no-superpose", action="store_true", help="raw coordinates (measures framing too)")
    args = ap.parse_args()

    A, B = atoms(args.a), atoms(args.b)
    if not A or not B:
        print(f"no atoms parsed ({len(A)} vs {len(B)}) -- is this a CIF with ATOM/HETATM records?", file=sys.stderr)
        return 1
    if len(A) != len(B):
        print(f"atom counts differ: {len(A)} vs {len(B)}. Different systems, or different sample "
              f"counts in one file -- comparing them position-by-position is meaningless.", file=sys.stderr)
        return 1
    if [x[1] for x in A] != [x[1] for x in B]:
        print("element sequences differ: the files are not the same system in the same order.", file=sys.stderr)
        return 1

    P = [list(x[2:]) for x in A]
    Q = [list(x[2:]) for x in B]
    n = len(P)
    if not args.no_superpose:
        cp = [sum(r[i] for r in P) / n for i in range(3)]
        cq = [sum(r[i] for r in Q) / n for i in range(3)]
        P = [[r[i] - cp[i] for i in range(3)] for r in P]
        Q = [[r[i] - cq[i] for i in range(3)] for r in Q]
        R = kabsch(P, Q)
        P = [[sum(R[i][j] * r[j] for j in range(3)) for i in range(3)] for r in P]

    dev = [math.dist(P[i], Q[i]) for i in range(n)]
    rms = math.sqrt(sum(d * d for d in dev) / n)
    over = sum(1 for d in dev if d > 1.0)
    how = "raw (NOT superposed)" if args.no_superpose else "superposed"
    print(f"atoms {n}  RMSD {rms:.4f} A ({how})  max {max(dev):.3f} A  >1A {over} ({100.0*over/n:.1f}%)")

    if args.per_residue:
        worst = {}
        for (res, _el, *_), d in zip(A, dev):
            worst[res] = max(worst.get(res, 0.0), d)
        for res, d in sorted(worst.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  residue {res:>6}  worst atom {d:7.3f} A")

    print("\nBefore trusting this number, confirm BOTH files hold the same ranked sample:")
    print("  match each run's reported score against its per-sample list. A sampler that")
    print("  ranked a different draw first gives a large RMSD that means nothing.")
    print("'Different' is not 'worse' -- a long denoising trajectory amplifies small")
    print("  numerical differences. Deciding which arm is better needs a reference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
