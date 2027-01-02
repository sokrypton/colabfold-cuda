#!/usr/bin/env python3
"""Confidence-distogram agreement between two CIFs written by two arms of one experiment.

An AF3-style confidence head does not read coordinates directly: it reads BINNED
pairwise distances between pseudo-beta atoms. So "did the head's input change?" is
answered by bin agreement, not by RMSD -- a deformation that preserves the distance
matrix, or moves distances within their existing bins, is invisible to it however
large the coordinate change.

  python3 dev/probes/cif_dgram_diff.py a.cif b.cif [--bins 40] [--dmin 3.25] [--dmax 50.75]

Binning replicates af3/src/confidence.cuh confidenceBinK for the rf3 path: the bin is
the count of strict `distance > dmin + k*((dmax-dmin)/(bins-1))` for k in 0..bins-2,
clamped to [0, bins-1]. At bins=40, dmin=3.25, dmax=50.75 the spacing is 1.217949 and
the last threshold is 49.532051 A, so 50 and 51 A both stay in bin 39.

The distance is computed as the kernel computes it: the squared displacement is
accumulated in FLOAT, then `sqrt((double)sq + 1e-10)`. Both details are load-bearing
at a threshold. A fixture displaced by exactly (3.25, 0, 0) gives sq = 10.5625 and a
distance of 3.25000000001538, which is strictly past the first threshold and lands in
bin 1 -- where a plain float64 norm gives exactly 3.25 and lands in bin 0. Thanks to
KITE for that case; ordinary distances are unaffected.

Do NOT write the thresholds as linspace(dmin, dmax, bins-1): that gives spacing
(dmax-dmin)/(bins-2) and is wrong at every bin, not just at a boundary. Thanks to
KITE for that check.

Exits 1 if the files cannot be compared.
"""
import argparse, math, sys

try:
    import numpy as np
except ImportError:
    sys.exit("this probe needs numpy: python3 -m pip install numpy, or run it inside the build env")


def pseudobeta(path):
    """One representative position per residue: CB, or CA for glycine (which has no CB).

    Raises on a short row or an unreadable/non-finite coordinate rather than skipping
    it -- a row dropped from both files is invisible to every later check.
    """
    res, order = {}, []
    for lineno, line in enumerate(open(path), 1):
        if not line.startswith("ATOM"):
            continue
        f = line.split()
        if len(f) < 13:
            raise ValueError(f"{path}:{lineno}: short ATOM row ({len(f)} fields, need 13).")
        if f[3] not in ("CA", "CB"):
            continue
        try:
            xyz = [float(f[10]), float(f[11]), float(f[12])]
        except ValueError:
            raise ValueError(f"{path}:{lineno}: unreadable coordinate "
                             f"({f[10]!r} {f[11]!r} {f[12]!r}).")
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"{path}:{lineno}: non-finite coordinate ({xyz}).")
        key = (f[6], f[8])
        if key not in res:
            res[key] = {}
            order.append(key)
        res[key][f[3]] = xyz
        res[key]["resname"] = f[5]
    out, keys = [], []
    for k in order:
        v = res[k]
        want = "CA" if v.get("resname") == "GLY" else "CB"
        pick = want if want in v else ("CA" if "CA" in v else None)
        if pick:
            out.append(v[pick])
            # The key records WHICH atom was taken. A non-glycine residue missing its CB
            # falls back to CA, and without this the key would match a file that supplied
            # CB for the same residue -- comparing two different atoms under one name.
            keys.append(f"{k[0]}/{v.get('resname','?')}{k[1]}/{pick}")
    return np.asarray(out, dtype=np.float32), keys


def thresholds(bins, dmin, dmax):
    step = (dmax - dmin) / (bins - 1)
    return np.array([dmin + k * step for k in range(bins - 1)]), step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--dmin", type=float, default=3.25)
    ap.add_argument("--dmax", type=float, default=50.75)
    args = ap.parse_args()

    try:
        A, ka = pseudobeta(args.a)
        B, kb = pseudobeta(args.b)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if len(A) == 0 or len(B) == 0:
        print(f"no pseudo-beta atoms parsed ({len(A)} vs {len(B)}).", file=sys.stderr)
        return 1
    if ka != kb:
        print(f"residue keys differ ({len(ka)} vs {len(kb)}); the files are not the same system "
              f"in the same order, so pairwise distances are not comparable.", file=sys.stderr)
        return 1

    thr, step = thresholds(args.bins, args.dmin, args.dmax)
    n = len(A)
    iu = np.triu_indices(n, 1)

    def kernel_distance(X):
        """sqrt((double)sq + 1e-10) with sq accumulated in float, as confidenceBinK does.

        X must already be float32: the kernel takes `const float* beta`, so each COORDINATE
        is rounded before any subtraction. Subtracting float64 values and casting the result
        is a different computation and differs at a threshold. PLUMB's case: x of 15.123 and
        18.373 gives 3.2500000000153846 (bin 1) the wrong way, and 3.2499991197005116
        (bin 0) with the inputs rounded first.
        """
        d = X[:, None, :] - X[None, :, :]
        sq = (d * d).sum(-1, dtype=np.float32)
        return np.sqrt(sq.astype(np.float64) + 1e-10)[iu]

    da = kernel_distance(A)
    db = kernel_distance(B)
    ba = np.clip((da[..., None] > thr).sum(-1), 0, args.bins - 1)
    bb = np.clip((db[..., None] > thr).sum(-1), 0, args.bins - 1)
    same = ba == bb

    print(f"pseudo-beta {n}   pairs {len(da)}   bins {args.bins} "
          f"[{args.dmin}, {args.dmax}]  spacing {step:.6f}  last threshold {thr[-1]:.6f} A")
    print(f"  bin assignments identical: {100.0 * same.mean():.2f}%  ({(~same).sum()} differ)")
    print(f"  |distance delta|: mean {np.abs(da - db).mean():.4f} A   max {np.abs(da - db).max():.3f} A")
    if (~same).any():
        d = np.abs(ba - bb)[~same]
        print(f"  of differing pairs: 1 bin {100.0 * (d == 1).mean():.1f}%  "
              f"2 bins {100.0 * (d == 2).mean():.1f}%  >2 bins {100.0 * (d > 2).mean():.1f}%")
    print("\nThis is an ESTIMATE from the printed coordinates: the writer rounds them, and the")
    print("  kernel may fuse the multiply-add, so a pair sitting within rounding of a threshold")
    print("  can bin either way. Treat the percentage as approximate, not as the kernel's answer.")
    print("High agreement here means the head's INPUT barely moved, whatever the coordinate")
    print("  RMSD says. Low agreement means the input moved and any stability in the reported")
    print("  confidence is the summary statistic, not the model: read the per-atom array.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
