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


BACKBONE = ("N", "CA", "C", "O")


def atoms(path, select="all"):
    """(residue label, atom key, x, y, z) per ATOM/HETATM, in file order.

    Raises ValueError on a short row or an unreadable/non-finite coordinate, naming
    the file and line. It must not skip them: ORBIT showed that a row dropped from
    BOTH files is invisible to every later check. Six points differing in one place
    give RMSD 3.5367 A; replace that point's x with "?" on both sides and the probe
    reported 5 atoms, RMSD 0.0000 A, exit 0 -- perfect agreement, because the only
    atom that differed had been silently discarded from both sides.

    Column note, because getting it wrong yields plausible numbers rather than an
    error: f[2] is the ELEMENT and f[3] is the ATOM NAME. Selecting on f[2] silently
    matches nothing for "CA", and the empty selection only shows up as a crash deep
    inside the superposition.
    """
    out = []
    for lineno, line in enumerate(open(path), 1):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        f = line.split()
        if len(f) < 13:
            raise ValueError(f"{path}:{lineno}: short ATOM/HETATM row ({len(f)} fields, need 13). "
                             f"Refusing rather than skipping it: a row dropped from both files "
                             f"would be invisible to the count and key checks.")
        name = f[3]
        # Element checks: a calcium ion is named CA, and unrelated HETATM names can match
        # N, C or O. Without this, --select ca silently includes ions.
        if select == "ca" and (name != "CA" or f[2] != "C"):
            continue
        if select == "backbone" and (name not in BACKBONE or f[2] not in ("N", "C", "O")):
            continue
        if select == "pseudobeta":
            # What an AF3-style confidence distogram actually gathers: CB, except
            # glycine which has none and contributes CA. Selecting plain CA instead
            # measures a different set -- same count, different atoms, and no error.
            resname = f[5] if len(f) > 5 else ""
            # Check the ELEMENT too: a calcium ion is named CA and would otherwise be
            # selected as a backbone alpha carbon.
            if f[2] != "C":
                continue
            if name != ("CA" if resname == "GLY" else "CB"):
                continue
        try:
            xyz = [float(f[10]), float(f[11]), float(f[12])]
        except ValueError:
            raise ValueError(f"{path}:{lineno}: unreadable coordinate "
                             f"({f[10]!r} {f[11]!r} {f[12]!r}). Refusing rather than skipping it.")
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"{path}:{lineno}: non-finite coordinate ({xyz}). "
                             f"Refusing rather than skipping it.")
        # A TUPLE, never a concatenated string: "A1" at residue 2 and "A" at 12 collide
        # once joined. label_seq_id (f[8]) is "." for every nonpolymer atom, so it cannot
        # identify a residue on its own; auth_seq_id is the third field from the end, with
        # or without B factors, and the insertion code sits at f[9].
        comp, chain = f[5], f[6]
        label_seq, ins = f[8], f[9]
        auth_seq = f[len(f) - 3]
        key = (chain, comp, label_seq, auth_seq, ins, name)
        res = f"{comp}{auth_seq}{'' if ins in ('?', '.') else ins}"
        out.append((res, key, *xyz))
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
    ap.add_argument("--select", choices=("all", "ca", "backbone", "pseudobeta"), default="all",
                    help="atoms to compare: all (default), ca, backbone (N CA C O), or "
                         "pseudobeta (CB, or CA for glycine -- what a confidence distogram gathers)")
    args = ap.parse_args()

    try:
        A, B = atoms(args.a, args.select), atoms(args.b, args.select)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if not A or not B:
        what = f"--select {args.select} matched nothing" if args.select != "all" else "no ATOM/HETATM records"
        print(f"{what} ({len(A)} vs {len(B)} atoms). Atom names live in column 4 of these CIFs.",
              file=sys.stderr)
        return 1
    if len(A) != len(B):
        print(f"atom counts differ: {len(A)} vs {len(B)}. Different systems, or different sample "
              f"counts in one file -- comparing them position-by-position is meaningless.", file=sys.stderr)
        return 1
    ka, kb = [x[1] for x in A], [x[1] for x in B]
    for label, keys in ((args.a, ka), (args.b, kb)):
        if len(set(keys)) != len(keys):
            seen, dup = set(), None
            for k in keys:
                if k in seen:
                    dup = k
                    break
                seen.add(k)
            print(f"{label}: duplicate atom key {dup}. Keys must identify atoms uniquely "
                  f"or the comparison is not well defined.", file=sys.stderr)
            return 1
    if ka != kb:
        if sorted(ka) == sorted(kb):
            bad = next(i for i in range(len(ka)) if ka[i] != kb[i])
            print(f"same atoms in a DIFFERENT ORDER (first at index {bad}: "
                  f"{'/'.join(ka[bad])} vs {'/'.join(kb[bad])}).\n"
                  "Positional pairing would compare unrelated atoms and report a large RMSD for\n"
                  "what may be identical structures. Reorder the files, or compare them with a\n"
                  "tool that matches on atom keys.", file=sys.stderr)
        else:
            print("atom keys differ: the files are not the same system "
                  "(chain/comp/label_seq/auth_seq/ins/atom-name sequences do not match).",
                  file=sys.stderr)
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
    what = {"all": "atoms", "ca": "CA", "backbone": "backbone", "pseudobeta": "pseudo-beta"}[args.select]
    print(f"{what} {n}  RMSD {rms:.4f} A ({how})  max {max(dev):.3f} A  >1A {over} ({100.0*over/n:.1f}%)")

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
