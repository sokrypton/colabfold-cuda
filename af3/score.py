"""CA RMSD of a predicted PDB against a reference, after Kabsch superposition, plus the chain
check every fold tool here asserts (consecutive CA about 3.8 A).

    python3 af3/score.py <predicted.pdb> [reference.pdb] [reference chain]
    python3 af3/score.py <predicted.pdb> <reference.pdb> A,D    # a complex

For a complex, pair predicted chains in order of first CA appearance with the listed reference
chains. Fit all of them together (two chains can each be right and placed wrongly), then fit
each chain alone. Only the first model in each file is used.
"""
import math
import sys

# 🔴 NUMPY WHERE THERE IS ONE, AND THE SAME ARITHMETIC BY HAND WHERE THERE IS NOT. Every Mac in this tree runs
# the system python3 from the Command Line Tools, which has no numpy and cannot be given one without installing
# into a managed interpreter - so this script raised `ModuleNotFoundError` there and took two whole gates with
# it: `metal/af2/gate.py` reported "unscored: No module named numpy" on all seven cases, and
# `metal/af3/gate.py` printed `RMSD   -` on nineteen and called every one of them MOVED, which reads as a moved
# fold rather than an absent scorer. The arrays here are a few hundred alpha carbons; the only real work is a
# 3 x 3 SVD, and Kabsch needs its singular VALUES alone (the rotation never appears in the RMSD), which are the
# square roots of the eigenvalues of a symmetric 3 x 3 - closed form. Same precedent as
# `cpp/featurise/jsnum.h`'s `__APPLE__` branch for `to_chars`.
try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def _centre(v):
    n = len(v)
    c = [sum(r[k] for r in v) / n for k in range(3)]
    return [[r[k] - c[k] for k in range(3)] for r in v]


def _eig3(a):
    """The eigenvalues of a symmetric 3 x 3, descending (Smith's closed form)."""
    p1 = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2
    if not math.isfinite(p1):
        raise ValueError("non-finite matrix")
    if p1 == 0:
        vals = [a[0][0], a[1][1], a[2][2]]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("non-finite matrix")
        return sorted(vals, reverse=True)
    q = (a[0][0] + a[1][1] + a[2][2]) / 3
    p2 = (a[0][0] - q) ** 2 + (a[1][1] - q) ** 2 + (a[2][2] - q) ** 2 + 2 * p1
    if not math.isfinite(q) or not math.isfinite(p2):
        raise ValueError("non-finite matrix")
    p = math.sqrt(p2 / 6)
    b = [[(a[i][j] - (q if i == j else 0)) / p for j in range(3)] for i in range(3)]
    r = _det3(b) / 2
    if not math.isfinite(r):
        raise ValueError("non-finite matrix")
    phi = math.acos(max(-1.0, min(1.0, r))) / 3
    e1 = q + 2 * p * math.cos(phi)
    e3 = q + 2 * p * math.cos(phi + 2 * math.pi / 3)
    return [e1, 3 * q - e1 - e3, e3]


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _median(xs):
    v = sorted(xs)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _steps(order):
    return [math.dist(order[i], order[i + 1]) for i in range(len(order) - 1)]


def _ca_chains(path):
    """CA records by chain in order of first appearance, from the first model only."""
    chains = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            out = chains.setdefault(line[21], {})
            number = int(line[22:26])
            key = (number, line[26]) if line[26] != " " else number
            if key in out:
                continue          # an alternate location: the first one counts
            out[key] = (line[17:20], [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return chains


def ca(path, chain=None):
    """{residue number (with insertion code if present): (name, xyz)} for one chain."""
    chains = _ca_chains(path)
    return next(iter(chains.values()), {}) if chain is None else chains.get(chain, {})


def paired(pred, ref):
    """CA pairs by aligning the two chains' residue-name sequences (a gap or a numbering jump in
    the reference shifts no residue), and the predicted chain's CAs in order."""
    import difflib
    # Stable sort keeps insertions at the same number in file order.
    def number(k):
        return k[0] if isinstance(k, tuple) else k
    pk, rk = sorted(pred, key=number), sorted(ref, key=number)
    match = difflib.SequenceMatcher(None, [pred[k][0] for k in pk], [ref[k][0] for k in rk], autojunk=False)
    pairs = [(pk[a + i], rk[b + i]) for a, b, size in match.get_matching_blocks() for i in range(size)]
    p = [pred[i][1] for i, _ in pairs]
    r = [ref[j][1] for _, j in pairs]
    return (np.array(p) if np is not None else p, np.array(r) if np is not None else r,
            [pred[k][1] for k in pk])


def kabsch_rmsd(p, q):
    if len(p) == 0 or len(p) != len(q):
        raise ValueError(f"cannot compute RMSD on mismatched or empty arrays ({len(p)} vs {len(q)})")
    if np is not None:
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("non-finite coordinates")
        p = p - p.mean(0)
        q = q - q.mean(0)
        u, s, vt = np.linalg.svd(p.T @ q)
        d = np.sign(np.linalg.det(u @ vt))
        r = u @ np.diag([1, 1, d]) @ vt
        return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))
    # 🔴 THE SINGULAR VALUES ALONE, because the rotation cancels out of the residual:
    # `N rmsd^2 = sum|p|^2 + sum|q|^2 - 2 (s1 + s2 + sign(det H) s3)` for `H = p^T q`. So there is no SVD to
    # write - the singular values are the square roots of the eigenvalues of `H^T H`, which is symmetric.
    if not (all(math.isfinite(v) for row in p for v in row) and all(math.isfinite(v) for row in q for v in row)):
        raise ValueError("non-finite coordinates")
    p, q = _centre(p), _centre(q)
    n = len(p)
    h = [[sum(p[t][i] * q[t][j] for t in range(n)) for j in range(3)] for i in range(3)]
    hth = [[sum(h[t][i] * h[t][j] for t in range(3)) for j in range(3)] for i in range(3)]
    sv = [math.sqrt(max(0.0, e)) for e in _eig3(hth)]
    if _det3(h) < 0:
        sv[2] = -sv[2]
    sq = sum(v * v for r in p for v in r) + sum(v * v for r in q for v in r)
    val = (sq - 2 * sum(sv)) / n
    if not math.isfinite(val):
        raise ValueError("non-finite RMSD")
    return math.sqrt(max(0.0, val))


def main():
    refChains = sys.argv[3].split(",") if len(sys.argv) > 3 else [None]
    if len(refChains) > 1:
        pred = _ca_chains(sys.argv[1])
        ref = _ca_chains(sys.argv[2])
        if len(pred) < len(refChains):
            raise ValueError(f"predicted PDB has {len(pred)} CA chains, fewer than {len(refChains)} requested")
        ps, rs, alone = [], [], []
        for chain, rc in zip(pred.values(), refChains):
            if rc not in ref:
                raise ValueError(f"no CA records for reference chain {rc!r} in the first model")
            pk, rk, order = paired(chain, ref[rc])
            steps = _steps(order)
            median = f"{_median(steps):.3f}" if steps else "-"
            alone.append(f"{rc} {kabsch_rmsd(pk, rk):.3f} A over {len(pk)} (CA-CA median {median})")
            ps.append(pk); rs.append(rk)
        cat = (lambda xs: np.concatenate(xs)) if np is not None else (lambda xs: [r for x in xs for r in x])
        print(f"complex CA RMSD {kabsch_rmsd(cat(ps), cat(rs)):.3f} A over "
              f"{sum(len(x) for x in ps)}; alone: " + ", ".join(alone))
        sys.exit(0)
    p, r, chainOrder = paired(ca(sys.argv[1]), ca(sys.argv[2] if len(sys.argv) > 2 else "fixtures/6mrr-crystal.pdb",
                                                  refChains[0]))
    steps = _steps(chainOrder)
    stats = f"{_median(steps):.3f} min {min(steps):.3f} max {max(steps):.3f}" if steps else "- min - max -"
    print(f"CA RMSD {kabsch_rmsd(p, r):.3f} A over {len(p)}   CA-CA median {stats}")


if __name__ == "__main__":
    main()
