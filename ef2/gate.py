"""The native ESMFold2's regression gate, three arms:

  folds    - real targets through ./cf-ef2 (the default path), scored against the deposited structure
             (af3/score.py: CA RMSD after superposition, the chain check). Each case's
             signature (CA RMSD, mean pLDDT, pTM) is held to gate-baseline.json.
  oracles  - every ef2/data-*/ that carries an oracle-f32att/ (oracle.py --float32-attention:
             biohub's forward with its bf16 atom attention neutralised, Synthyra's confidence head),
             run in float32 (--f32: an oracle check there holds the atom attention in float32 too) and in --fast:
             the last trunk pass, the first denoiser call and the per-atom pLDDT held to it - 1e-5 in float32 (they
             are 1e-7..1e-6), 5e-3 in --fast.
             The data directories are gitignored and built by hand (export_input.mjs + oracle.py).
  served   - the fold cases again on one resident server, as the worker runs it (served.py), each held to
             its own cold fold: what a fresh process cannot see (state one job leaves the next).
  batch    - the fold cases again as one --batch, with a line that cannot be read among them: each held to its
             own cold fold, the broken line reported by its number and skipped, the batch exiting 1 (served.py).
  samples  - --samples=N on a chain and a complex: sample 0 byte for byte the one-sample fold (PDB and both JSONs),
             --out the best sample, sample 1 the same at N = 2 and 3; then N = 3 on a resident server and in a
             --batch, each held to its cold N = 3 fold (served.py).

    python3 ef2/gate.py                 # both arms against the baseline
    python3 ef2/gate.py --write         # re-record the fold baseline
    python3 ef2/gate.py --only=folds    # one arm (or a case name)
    python3 ef2/gate.py --tmp=<dir>     # its folds' files there (default /tmp/ef2-gate)

A baseline is this machine's: a fold does not reproduce to the digit on another GPU.
"""
from decimal import Decimal
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures")
BASELINE = os.path.join(HERE, "gate-baseline.json")
def tmp_dir(default):
    """--tmp=<dir>: where the gate's folds write their files (default: a fixed directory under /tmp)."""
    named = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--tmp=")]
    if any(a == "--tmp" for a in sys.argv) or (named and not named[-1]):
        sys.exit("--tmp= names a directory: --tmp=<dir>")
    return named[-1] if named else default


TMP = tmp_dir("/tmp/ef2-gate")
# On a Mac the same cases fold through colabfold-metal's ./cf-ef2 (this file is the same in both repositories),
# held to this chip's own baseline (gate_baseline.py) with the A100's printed beside it
METAL = sys.platform == "darwin"
if METAL:
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    A100, BASELINE = BASELINE, gate_baseline.baseline(HERE, write="--write" in sys.argv)
    TMP = tmp_dir("/tmp/metal-native-ef2-gate")
else:   # (this card's own baseline, else the A100's: gate_baseline.py cuda_baseline)
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    BASELINE = gate_baseline.cuda_baseline(HERE, write="--write" in sys.argv)
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
# RMSD may move 0.05 A or 1% of itself, whichever is more: the no-template arms are unfolded answers
# (17-22 A), whose RMSD swings a twentieth of an angstrom with an f16 path's rounding; pLDDT 0.5 points
TOL_RMSD, TOL_RMSD_REL, TOL_PLDDT, TOL_PTM = 0.05, 0.01, 0.5, 0.01
# atoms, and the Evoformer's pair (the seam a kernel change reaches first): on an unconverged fold
# (1BRS from its sequences, pLDDT 36) the structure module turns a 3e-4 change in its input into
# 4e-3 in its atoms, so atoms alone cannot tell a reordered sum from a defect there
ORACLE_BOUND = {"f32": 1e-5, "fast": 5e-3}
ORACLE_SEAMS = ["trunk pass 3 out", "denoiser, step 0", "confidence pLDDT per atom"]


def chain_sequence(pdb, chain):
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}
    seen, out = set(), ""
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")) and line[12:16] == " CA " and line[21] == chain:
            key = line[22:27]
            if key in seen:
                continue
            seen.add(key)
            out += three.get(line[17:20], "X")
    return out


def fold_cases():
    c6mrr, c1qys, c5caj, c1brs = (os.path.join(FIX, f"{t}-crystal.pdb") for t in ("6mrr", "1qys", "5caj", "1brs"))
    return [
        ("6mrr", [f"--sequence={SEQ_6MRR}"], [c6mrr]),
        ("1qys", [f"--sequence={chain_sequence(c1qys, 'A')}"], [c1qys, "A"]),
        ("5caj", [f"--sequence={chain_sequence(c5caj, 'A')}"], [c5caj, "A"]),
        ("1brs-complex", [f"--sequence={chain_sequence(c1brs, 'A')}:{chain_sequence(c1brs, 'D')}"], [c1brs, "A,D"]),
        # what a plain protein never reaches - a ligand and an atomised modified residue, a DNA duplex, an
        # RNA hairpin - scored on bond geometry too (af3/bonds.py: rms against CCD ideals, A)
        ("6mrr-gol-sep3", [f"--sequence={SEQ_6MRR}", "--ligands=GOL", "--modify=SEP@3"], [c6mrr], "GOL,SEP"),
        ("dna-duplex", ["--sequence=GCGATCGATCGC:GCGATCGATCGC", "--kinds=dna,dna"], None, "DA,DC,DG,DT"),
        ("rna-hairpin", ["--sequence=GGCGCUUCGGCGCC", "--kinds=rna"], None, "A,C,G,U"),
        # AlphaFold 3's own covalent-inhibitor job: sotorasib bonded to Cys12 (a declared bond)
        ("kras-sotorasib", [f"--job={os.path.join(FIX, 'af3-jobs', 'kras_g12c_sotorasib.json')}"], None, "MOV"),
    ]


def run_fold(name, inputs, ref, codes=None):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    p = subprocess.run([os.path.join(REPO, "cf-ef2"), f"--out={pdb}", *inputs], capture_output=True, text=True)
    text = p.stdout + p.stderr
    m = re.search(r"mean pLDDT ([\d.]+)\s+pTM (\S+)", text)
    if p.returncode or not m or not os.path.exists(pdb):
        return {"error": text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"}
    if not re.fullmatch(r"\d+(?:\.\d+)?", m.group(2)):
        return {"error": f"invalid pTM {m.group(2)}"}
    rmsd = None
    if ref:
        s = subprocess.run([sys.executable, os.path.join(REPO, "af3", "score.py"), pdb, *ref],
                           capture_output=True, text=True)
        r = re.search(r"CA RMSD ([\d.]+) A", s.stdout)
        if not r:
            return {"error": "unscored: " + (s.stdout + s.stderr).strip().splitlines()[-1]}
        rmsd = float(r.group(1))
    timing = re.search(r"sampler ([\d.]+) ms", text)
    got = {"rmsd": rmsd, "plddt": float(m.group(1)), "ptm": m.group(2), "ms": float(timing.group(1)) if timing else None}
    if codes:
        b = subprocess.run([sys.executable, os.path.join(REPO, "af3", "bonds.py"), pdb, codes], capture_output=True, text=True).stdout
        for cls in ("ligand", "nucleic"):
            v = re.search(cls + r" ([\d.]+)", b)
            if v: got[cls] = float(v.group(1))
    if name == "kras-sotorasib":           # the declared covalent bond, Cys12 SG to the ligand's C25
        atoms = {}
        for line in open(pdb):
            if line.startswith(("ATOM", "HETATM")):
                key = ("SG" if line[17:20] == "CYS" and int(line[22:26]) == 12 and line[12:16].strip() == "SG" else
                       "C25" if line.startswith("HETATM") and line[12:16].strip() == "C25" else None)
                if key: atoms[key] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        got["covalent"] = round(sum((a - b) ** 2 for a, b in zip(atoms["SG"], atoms["C25"])) ** 0.5, 2)
    return got


def oracle_cases():
    return [(e, os.path.join(HERE, e)) for e in sorted(os.listdir(HERE))
            if e.startswith("data-") and os.path.isfile(os.path.join(HERE, e, "oracle-f32att", "model.idx"))]


def run_oracle(data, fast):
    cmd = [os.path.join(REPO, "cf-ef2"), data, f"--weights={os.path.join(HERE, 'weights')}",
           f"--oracle={data}/oracle-f32att", f"--out={TMP}/oracle.pdb"] + ([] if fast else ["--f32"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + p.stderr
    got = {}
    for seam in ORACLE_SEAMS:
        m = re.search(re.escape(seam) + r"\s+relRMS ([\d.e+-]+)", text)
        if m:
            got[seam] = float(m.group(1))
    if p.returncode or len(got) != len(ORACLE_SEAMS):
        return None, text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"
    return got, None


def batch_arm():
    """The fold cases again as one --batch (served.py batched), each held to its own cold fold above."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import batch_arm as arm
    return arm("ef2", [(c[0], c[1], os.path.join(TMP, c[0] + ".pdb")) for c in fold_cases()], TMP)


def served_arm():
    """The fold cases again on one resident ef2-fast-600m server, as python/localfold/worker.py runs it (the default path, the
    --warm=96,800 warm-up), each held to its own cold fold above (served.py). Not the two-rank case: the worker
    serves one GPU."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import served, split, weights
    trunk, tower = weights("ef2-fast-600m")
    server = [os.path.join(REPO, "cf-ef2"), "-", f"--weights={trunk}", f"--esmc-weights={tower}",
              "--warm=96,800"]
    jobs = []
    for case in fold_cases():
        name, inputs = case[0], case[1]
        featurise, fold = split(inputs)
        jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), "{dir}", f"--weights={trunk}",
                            *featurise], fold, os.path.join(TMP, name + ".pdb")))
    print("served on one ef2-fast-600m server:", flush=True)
    problems = served("ef2", server, jobs, TMP)
    for p in problems:
        print(f"{'served':24s} FAILED: {p}", flush=True)
    print(f"{'served':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


SAMPLES_CASES = ("6mrr", "1brs-complex")


def samples_arm():
    """--samples=N against the one-sample fold: what a sample must keep whatever N is, and whatever process folds it."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import batch_arm as batch, served, split, weights
    os.makedirs(TMP, exist_ok=True)
    problems = []
    side = lambda pdb: [pdb, pdb[:-4] + "_confidences.json", pdb[:-4] + "_summary_confidences.json"]
    same = lambda a, b: all(os.path.exists(x) and os.path.exists(y) and open(x, "rb").read() == open(y, "rb").read()
                            for x, y in zip(side(a), side(b)))
    sample = lambda pdb, k: pdb[:-4] + f"_sample{k}.pdb"
    cases = [c for c in fold_cases() if c[0] in SAMPLES_CASES]
    cold3 = {}
    for name, inputs, _ in cases:
        outs = {}
        for n in (1, 2, 3):
            pdb = os.path.join(TMP, f"{name}-samples{n}.pdb")
            p = subprocess.run([os.path.join(REPO, "cf-ef2"), f"--out={pdb}", *inputs, f"--samples={n}"],
                               capture_output=True, text=True)
            outs[n] = (pdb, p.stdout + p.stderr, p.returncode)
        bad = [f"--samples={n} exit {c}: {t.strip()[-200:]}" for n, (_, t, c) in outs.items() if c]
        if not bad:
            one, three, two = outs[1][0], outs[3][0], outs[2][0]
            best = re.search(r"best: sample (\d+)", outs[3][1])
            for what, ok in (("sample 0 is the one-sample fold", same(one, sample(three, 0))),
                             ("--out is the best sample", bool(best) and same(three, sample(three, int(best.group(1))))),
                             ("sample 1 the same at N = 2 and 3", same(sample(two, 1), sample(three, 1))),
                             ("the samples differ", not same(sample(three, 0), sample(three, 1)))):
                if not ok: bad.append(what)
            cold3[name] = three
        print(f"{name + ' samples':24s} " + ("ok" if not bad else "FAILED: " + "; ".join(bad)), flush=True)
        problems += [f"{name}: {b}" for b in bad]
    if cold3:
        trunk, tower = weights("ef2-fast-600m")
        server = [os.path.join(REPO, "cf-ef2"), "-", f"--weights={trunk}", f"--esmc-weights={tower}", "--warm=96,800"]
        jobs = []
        for name, inputs, _ in cases:
            if name not in cold3: continue
            featurise, fold = split(inputs)
            jobs.append((name + "-samples3", [os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), "{dir}",
                                              f"--weights={trunk}", *featurise], [*fold, "--samples=3"], cold3[name]))
        print("--samples=3 served on one ef2-fast-600m server:", flush=True)
        problems += served("ef2", server, jobs, TMP)
        problems += ["batch"] * batch("ef2", [(n + "-samples3", [*i, "--samples=3"], cold3[n])
                                              for n, i, _ in cases if n in cold3], TMP)
    print(f"{'samples':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def main():
    write = "--write" in sys.argv
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    if METAL and os.path.exists(A100):
        a100 = json.load(open(A100))
        print("A100 baseline: " + ", ".join(f"{k} {v.get('rmsd')} / {v.get('plddt')}" for k, v in sorted(a100.items())))
    failed = 0
    if not only or "folds" in only or any(c[0] in only for c in fold_cases()):
        for case in fold_cases():
            name, inputs, ref = case[:3]
            codes = case[3] if len(case) > 3 else None
            if only and "folds" not in only and name not in only:
                continue
            got, want = run_fold(name, inputs, ref, codes), base.get(name)
            verdict = "recorded" if write else "NEW (no baseline)"
            if "error" in got:
                verdict, failed = "FAILED: " + got["error"], failed + 1
            elif want and not write:
                # Round each difference to the precision printed by the fold or scorer.
                ok = round(abs(got["plddt"] - want["plddt"]), 2) <= TOL_PLDDT
                if want.get("ptm") is not None:
                    ok = ok and round(abs(float(got["ptm"]) - float(want["ptm"])), 4) <= TOL_PTM
                if want.get("rmsd") is not None:
                    # Evaluate the percentage in decimal, without rounding its threshold to the printed grid.
                    rmsd_tol = max(TOL_RMSD, float(Decimal(str(TOL_RMSD_REL)) * Decimal(str(want["rmsd"]))))
                    ok = (ok and got["rmsd"] is not None and
                          round(abs(got["rmsd"] - want["rmsd"]), 3) <= rmsd_tol)
                for cls in ("ligand", "nucleic"):        # bond rms may move 0.01 A
                    if cls in want: ok = ok and cls in got and round(abs(got[cls] - want[cls]), 3) <= 0.01
                if "covalent" in want: ok = ok and got.get("covalent", 99) < 2.2     # bonded, not merely near
                verdict = ("ok" if ok else "MOVED") + f" (baseline {json.dumps(want)})"
                failed += not ok
            if write and "error" not in got:
                base[name] = {k: got[k] for k in ("rmsd", "plddt", "ptm", "ligand", "nucleic", "covalent") if k in got}
            extra = "".join(f"{k} {got[k]:.3f}  " for k in ("ligand", "nucleic", "covalent") if k in got)
            rmsd = f"RMSD {got['rmsd']:.3f} A  " if got.get("rmsd") is not None else "RMSD   -      "
            body = "" if "error" in got else \
                f"{rmsd}pLDDT {got['plddt']:6.2f}  pTM {got['ptm']:>6s}  {extra}{got['ms']:7.1f} ms  "
            print(f"{name:24s} {body}{verdict}", flush=True)
    if not only or "oracles" in only:
        for name, data in ([] if METAL else oracle_cases()):   # (the oracle arms are this card's)
            for arm, fast in (("f32", False), ("fast", True)):
                got, error = run_oracle(data, fast)
                if error:
                    print(f"{name + ' ' + arm:24s} FAILED: {error}"); failed += 1; continue
                ok = all(v <= ORACLE_BOUND[arm] for v in got.values())
                failed += not ok
                print(f"{name + ' ' + arm:24s} " + "  ".join(f"{k.split(',')[0]} {v:.1e}" for k, v in got.items())
                      + f"  (bound {ORACLE_BOUND[arm]:.0e})  {'ok' if ok else 'FAILED'}", flush=True)
    if not only or "served" in only:
        failed += served_arm()
    if not only or "batch" in only:
        failed += batch_arm()
    if not only or "samples" in only:
        failed += samples_arm()
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
