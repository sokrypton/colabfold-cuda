"""The native BioEmu2's regression gate, three arms:

  oracles  - every fixtures/bioemu2 job that has a dump in oracle-dumps/bioemu2-<name>.json
             (tools/oracle/dump_bioemu2.py: af3-any-model's own port, stage by stage) folded with --oracle on the
             float32 blob, in float32 and in --fast: every stage's relRMS (s_inputs, z_init, each trunk pass, the
             distogram, the denoiser's static context, every denoise level and the propagation arm) held to
             1e-5 in float32 (they are 1e-7..5e-6) and 5e-3 in --fast (2e-3..3e-3). A dump that is missing is
             skipped and says so: dumps are gitignored, made by hand.
  folds    - real targets through ./cf-bioemu2 (the default path, the int8 blob, 200 steps, 5 samples, seed 0), held
             to gate-baseline.json: 6MRR's CA RMSD to its crystal (each sample's, the mean and the best), the
             bond geometry of a ligand, an atomised phosphoserine and two nucleic chains (af3/bonds.py: rms
             against the CCD's ideals), the equilibrium mode and a propagation chain from a sample.
  served   - the fold cases again on one resident server, as the worker runs it (served.py), each held to
             its own cold fold: what a fresh process cannot see (state one job leaves the next).
  batch    - the fold cases again as one --batch, with a line that cannot be read among them: each held to its
             own cold fold, the broken line reported by its number and skipped, the batch exiting 1 (served.py).

    python3 bioemu2/gate.py                 # both arms against the baseline
    python3 bioemu2/gate.py --write         # re-record the fold baseline
    python3 bioemu2/gate.py --only=folds    # one arm (or a case name)
    python3 bioemu2/gate.py --tmp=<dir>     # its folds' files there (default /tmp/bioemu2-gate)
    python3 bioemu2/gate.py --weights-f32=<dir> --weights=<dir>   # (the oracle's float32 blob; the folds' weights dir)

A baseline is this machine's: a fold does not reproduce to the digit on another GPU.
"""
import glob
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures")
JOBS = os.path.join(FIX, "bioemu2")
DUMPS = os.path.join(REPO, "oracle-dumps")
BASELINE = os.path.join(HERE, "gate-baseline.json")
# (this card's own baseline, else the A100's: gate_baseline.py cuda_baseline)
sys.path.insert(0, os.path.dirname(HERE))
import gate_baseline  # noqa: E402
BASELINE = gate_baseline.cuda_baseline(HERE, write="--write" in sys.argv)
def tmp_dir(default):
    """--tmp=<dir>: where the gate's folds write their files (default: a fixed directory under /tmp)."""
    named = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--tmp=")]
    if any(a == "--tmp" for a in sys.argv) or (named and not named[-1]):
        sys.exit("--tmp= names a directory: --tmp=<dir>")
    return named[-1] if named else default


TMP = tmp_dir("/tmp/bioemu2-gate")
ORACLE_BOUND = {"f32": 1e-5, "fast": 5e-3}
# the denoiser's VJP (src/vjp.cuh, edm_fkc's reverse pass) against jax.grad: tools/check-bioemu2-denoiser.js's bars - the
# network part of d/dx 1e-3, d/dsigma 5e-3 - because the reference's own float32 backward is ~1.4e-4 off its float64 and
# both sums cancel (docs/BIOEMU2.md)
VJP_BOUND = {"d/dx": 1e-3, "d/dsigma": 5e-3}
# a fold's RMSD may move 0.15 A (a BioEmu2 sample is a sample: five of them at one seed span ~0.5 A), its mean 0.1,
# a bond rms 0.01
TOL_RMSD, TOL_MEAN, TOL_BOND = 0.15, 0.10, 0.01


def option(name, fallback):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), fallback)


def oracle_cases():
    # (name, job, extra export flags, extra binary flags)
    out = []
    for name, job, export, flags in [
        ("6mrr", "6mrr", [], []),
        ("6mrr-gol-sep", "6mrr-gol-sep", [], []),
        ("rna-dna", "rna-dna", [], []),
        ("smiles", "smiles", ["--smiles-from=" + os.path.join(DUMPS, "bioemu2-smiles.json")], []),
        ("6mrr-eq-contacts", "6mrr", ["--mode=equilibrium", "--contacts=" + os.path.join(JOBS, "contacts.json")], []),
        ("heteromer", "heteromer", [], ["--passes=1"]),        # (its dump runs one trunk pass)
    ]:
        out.append((name, os.path.join(JOBS, job + ".json"), os.path.join(DUMPS, f"bioemu2-{name}.json"), export, flags))
    return out


def expected_stages(odir):
    """Only tensors the native port compares. A level's .x selects the whole check."""
    expected = set()
    with open(os.path.join(odir, "model.idx")) as f:
        for row in f:
            fields = row.split()
            if len(fields) < 2 or fields[0] != "t" or not fields[1].startswith("o/"):
                continue
            name = fields[1][2:]
            if (name in {"s_inputs", "s_init", "z_init", "distogram", "ctx.z", "ctx.q0", "ctx.p"} or
                    re.fullmatch(r"pass\d+\.(single|pair)", name)):
                expected.add(name)
            elif re.fullmatch(r"denoise\d+\.x", name):
                expected.update((name[:-2] + " (own trunk)", name[:-2] + " (reference trunk)"))
            elif name == "denoise_dyn.x":
                expected.add("denoise, propagation (reference trunk)")
            elif re.fullmatch(r"vjp\d+\.x", name):
                expected.update((name[:-2] + ", d/dx (network)", name[:-2] + ", d/dsigma"))
    return expected


def oracle_results(text, expected, fast):
    got = {}
    for line in text.splitlines():
        if re.search(r"\(no oracle |length \d+ against the oracle's |"
                     r"missing or wrong-length oracle tensor|model has no o/", line, re.I):
            return None, line.strip()
        if not line[:1].isspace() or " relRMS " not in line:
            continue
        label, _, value = line.lstrip().partition(" relRMS ")
        label = label.rstrip()
        # The tape's forward comparison is a diagnostic, repeated once per VJP, not a dump key.
        forward = label.startswith("(the tape's D against this port's denoise:")
        try:
            v = float(value.partition(";")[0] if forward else value.split()[0])
        except (ValueError, IndexError):
            return None, f"invalid oracle line: {line.strip()}"
        if not math.isfinite(v) or v < 0:
            return None, f"{label}: invalid relRMS {v}"
        if forward:
            if v > ORACLE_BOUND["fast" if fast else "f32"]:
                return None, line.strip()
            continue
        # The index identifies a level even when two sigmas print identically with %g.
        stage = re.sub(r"^(denoise\d+|vjp\d+) sigma [^ ,]+", r"\1", label)
        if stage in got:
            return None, f"duplicate oracle stage: {stage}"
        got[stage] = v
    missing, extra = expected - got.keys(), got.keys() - expected
    if missing:
        return None, "missing oracle stages: " + ", ".join(sorted(missing))
    if extra:
        return None, "unexpected oracle stages: " + ", ".join(sorted(extra))
    if not got or all(k.startswith("vjp") for k in got):
        return None, "no ordinary oracle stages"
    return got, None


def run_oracle(name, job, dump, export, flags, weights, fast):
    data, odir = os.path.join(TMP, "in-" + name), os.path.join(TMP, "oracle-" + name)
    if not os.path.exists(os.path.join(odir, "model.idx")):
        subprocess.run([sys.executable, os.path.join(HERE, "oracle_input.py"), dump, odir], check=True, capture_output=True)
    if not os.path.exists(os.path.join(data, "model.idx")):
        subprocess.run([os.path.join(REPO, "cpp", "featurise", "bioemu2-featurise"), data, "--job=" + job, *export], check=True,
                       capture_output=True)
    cmd = [os.path.join(REPO, "cf-bioemu2"), data, f"--weights={weights}", f"--oracle={odir}", "--samples=0",
           *flags] + ([] if fast else ["--f32"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + "\n" + p.stderr
    got, error = oracle_results(text, expected_stages(odir), fast)
    if p.returncode:
        reason = text.strip().splitlines()[-1] if text.strip() else "no output"
        if error and error != reason:
            reason += f" ({error})"
        return None, f"exit {p.returncode}: {reason}"
    return got, error


def ca(pdb, chain=None):
    out = []
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")) and line[12:16] == " CA " and line[16] in " A" and (chain is None or line[21] == chain):
            out.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def kabsch_rmsd(p, q):
    import numpy as np
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))


def chain_ok(pdb):
    """Every consecutive CA within 3.4-4.2 A, the chain check every port's gate makes (cis-prolines aside)."""
    import numpy as np
    x = np.asarray(ca(pdb))
    d = np.linalg.norm(x[1:] - x[:-1], axis=1)
    return float(np.median(d)), bool(np.median(d) > 3.6 and np.median(d) < 4.0)


def fold(name, inputs, flags=()):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    for f in glob.glob(os.path.join(TMP, f"{name}_sample-*.pdb")):
        os.remove(f)
    p = subprocess.run([os.path.join(REPO, "cf-bioemu2"), f"--out={pdb}", *inputs, "--samples=5", "--steps=200", "--seed=0", *flags],
                       capture_output=True, text=True)
    text = p.stdout + p.stderr
    if p.returncode or not os.path.exists(pdb):
        return None, text, None
    samples = [pdb] + [os.path.join(TMP, f"{name}_sample-{k}.pdb") for k in range(1, 100)
                       if os.path.exists(os.path.join(TMP, f"{name}_sample-{k}.pdb"))]
    return samples, text, re.search(r"sampler ([\d.]+) ms", text)


def bonds(pdb, codes):
    b = subprocess.run([sys.executable, os.path.join(REPO, "af3", "bonds.py"), pdb, codes], capture_output=True, text=True).stdout
    return {cls: float(m.group(1)) for cls in ("ligand", "nucleic") for m in [re.search(cls + r" ([\d.]+)", b)] if m}


def fold_cases(weights):
    crystal = os.path.join(FIX, "6mrr-crystal.pdb")
    w = [f"--weights-dir={weights}"] if weights else []
    cases = {}

    def score6mrr(samples):
        ref = ca(crystal)
        r = [kabsch_rmsd(ca(s)[:len(ref)], ref) for s in samples]
        return {"rmsd": round(r[0], 3), "mean": round(sum(r) / len(r), 3), "best": round(min(r), 3),
                "caca": round(chain_ok(samples[0])[0], 3)}

    cases["6mrr"] = (["--job=" + os.path.join(JOBS, "6mrr.json")], w, score6mrr)
    cases["6mrr-equilibrium"] = (["--job=" + os.path.join(JOBS, "6mrr.json"), "--mode=equilibrium"], w, score6mrr)
    cases["6mrr-gol-sep"] = (["--job=" + os.path.join(JOBS, "6mrr-gol-sep.json")], w,
                             lambda s: {**score6mrr(s), **bonds(s[0], "GOL,SEP")})
    cases["rna-dna"] = (["--job=" + os.path.join(JOBS, "rna-dna.json")], w, lambda s: bonds(s[0], "A,C,G,U,DA,DC,DG,DT"))
    return cases


def propagation(weights, sampler=None):
    """Two 1 ns steps from the 6MRR fold's first sample: each frame stays a chain and near where it started. With
    sampler (edm_gd), the same chain steered: the previous frame is carried through the steered sampler as its
    companion (colabfold-jax's steered propagation), and a frame lands where the unsteered chain's does."""
    start = os.path.join(TMP, "6mrr.pdb")
    if not os.path.exists(start):
        return {"error": "no 6mrr fold to propagate from (run the folds arm)"}
    w = [f"--weights-dir={weights}"] if weights else []
    samples, text, timing = fold("6mrr-propagate" + (f"-{sampler}" if sampler else ""),
                                 ["--job=" + os.path.join(JOBS, "6mrr.json"), "--propagate-from=" + start,
                                  "--lag-ns=1", "--propagation-steps=2"], w + ([f"--sampler={sampler}"] if sampler else []))
    if not samples:
        return {"error": text.strip().splitlines()[-1] if text.strip() else "failed"}
    ref = ca(start)
    # sample i * 2 + k is trajectory i, step k + 1
    first = [kabsch_rmsd(ca(samples[i * 2]), ref) for i in range(len(samples) // 2)]
    return {"frames": len(samples), "step1": round(sum(first) / len(first), 3), "caca": round(chain_ok(samples[-1])[0], 3),
            "ms": float(timing.group(1)) if timing else None}


# A steered propagation, as the served and batch arms fold it. #1199 gave the steered sampler resident state - each
# step's previous frame, carried as the denoiser's companion - and CLAUDE.md's rule is that resident state gets a case
# on a warm server. The featuriser writes the steering tables only when asked (--steering), which the standalone
# derives from the sampler for itself (cpp/featurise/standalone.cpp, BIOEMU2's lineExtra); a caller that featurises
# separately, as served.py does, has to ask.
def propagation_case(sampler="edm_gd"):
    """(name, the standalone's flags, the cold fold's PDB) for a steered propagation. ALWAYS the case, never None: a
    reused TMP with the ordinary references but no steered cold fold must report that, not quietly drop the case and
    pass. served() and batched() each report a missing cold fold themselves, so the arms just register it."""
    cold = os.path.join(TMP, "6mrr-propagate-" + sampler + ".pdb")
    flags = ["--job=" + os.path.join(JOBS, "6mrr.json"), "--propagate-from=" + propagation_start(), "--lag-ns=1",
             "--propagation-steps=2", f"--sampler={sampler}"]
    return "6mrr-propagation-" + sampler, flags, cold


def propagation_start():
    """The frame --propagate-from continues. The folds arm writes it; no shared helper knows to look for it."""
    return os.path.join(TMP, "6mrr.pdb")


def missing_propagation_start(sampler="edm_gd"):
    """This gate's own prerequisite for the steered case, when the folds arm has not written it - the shared helpers
    check the cold fold and nothing else, so an absent start would otherwise read as a fold that simply failed."""
    start = propagation_start()
    if os.path.exists(start):
        return None
    return f"6mrr-propagation-{sampler}: no --propagate-from start at {start} (run the folds arm first)"


def main():
    write = "--write" in sys.argv
    only = option("only", None)
    only = only.split(",") if only else None
    weights_f32 = option("weights-f32", "")      # BioEmu2's float32 export (the oracle arm's weights): --weights-f32=<dir>
    weights = option("weights", "")
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    failed = 0
    if not only or "oracles" in only:
        for name, job, dump, export, flags in oracle_cases():
            if not weights_f32 or not os.path.isdir(weights_f32):
                print(f"{name:24s} skipped: no float32 export (--weights-f32=<dir>)")
                continue
            if not os.path.exists(dump):
                print(f"{name:24s} skipped: no {os.path.relpath(dump, REPO)} (tools/oracle/dump_bioemu2.py)")
                continue
            # (the dump's own SMILES conformer, af3-any-model's seeded RDKit draw: only LocalFold's JavaScript
            # exporter takes one - `--smiles-from`, which the native featuriser does not read)
            if any(e.startswith("--smiles-from=") for e in export):
                print(f"{name:24s} skipped: --smiles-from is LocalFold's exporter's (tools/native-ref/bioemu2/export_input.mjs)")
                continue
            for arm, fast in (("f32", False), ("fast", True)):
                got, error = run_oracle(name, job, dump, export, flags, weights_f32, fast)
                if error:
                    print(f"{name + ' ' + arm:24s} FAILED: {error}"); failed += 1; continue
                vjp = {k: v for k, v in got.items() if k.startswith("vjp")}
                got = {k: v for k, v in got.items() if not k.startswith("vjp")}
                ok = all(math.isfinite(v) and 0 <= v <= ORACLE_BOUND[arm] for v in got.values())
                worst_at = max(got, key=got.get)
                failed += not ok
                print(f"{name + ' ' + arm:24s} {len(got)} stages, worst {got[worst_at]:.2e} ({worst_at})"
                      f"  (bound {ORACLE_BOUND[arm]:.0e})  {'ok' if ok else 'FAILED'}", flush=True)
                for k, v in vjp.items():
                    bound = VJP_BOUND["d/dx" if "d/dx" in k else "d/dsigma"]
                    good = math.isfinite(v) and 0 <= v <= bound
                    failed += not good
                    print(f"{'':24s} {k}: {v:.2e} (bound {bound:.0e})  {'ok' if good else 'FAILED'}", flush=True)
    if not only or "folds" in only or any(c in only for c in ("6mrr", "6mrr-equilibrium", "6mrr-gol-sep", "rna-dna", "propagation")):
        for name, (inputs, flags, score) in fold_cases(weights).items():
            if only and "folds" not in only and name not in only:
                continue
            samples, text, timing = fold(name, inputs, flags)
            got = {"error": text.strip().splitlines()[-1] if text.strip() else "failed"} if not samples else score(samples)
            if samples and timing: got["ms"] = float(timing.group(1))
            failed += report(name, got, base, write)
        if not only or "folds" in only or "propagation" in only:
            failed += report("6mrr-propagation", propagation(weights), base, write)
            failed += report("6mrr-propagation-gd", propagation(weights, "edm_gd"), base, write)
    if not only or "served" in only:
        failed += served_arm(weights)
    if not only or "batch" in only:
        failed += batch_arm(weights)
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


def batch_arm(weights):
    """The fold cases again as one --batch (served.py batched), each held to its own cold fold above - its first
    sample. The settings the cold folds take go on the command, every line's."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import batch_arm as arm
    cases = [(name, inputs, os.path.join(TMP, name + ".pdb")) for name, (inputs, _, _) in fold_cases(weights).items()]
    cases.append(propagation_case())               # a --batch line names its own sampler; the binary featurises it
    missing = missing_propagation_start()
    if missing:
        print(f"{'batch':24s} FAILED: {missing}", flush=True)
    problems = arm("bioemu2", cases, TMP, [*([f"--weights-dir={weights}"] if weights else []), "--samples=5", "--steps=200", "--seed=0"])
    return problems + (1 if missing else 0)


def served_arm(weights):
    """The fold cases again on one resident server, as python/localfold/worker.py runs it, each held to its own
    cold fold above - its first sample (served.py; bed641ad, the step conditioning recognised by its buffer's
    address, was this class)."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import served, split, weights as fetched
    server = [os.path.join(REPO, "cf-bioemu2"), "-", f"--weights={weights or fetched('bioemu2')[0]}"]
    jobs = []
    for name, (inputs, _, _) in fold_cases(weights).items():
        featurise, fold = split(inputs)
        jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "bioemu2-featurise"), "{dir}", *featurise],
                     fold + ["--samples=5", "--steps=200", "--seed=0"], os.path.join(TMP, name + ".pdb")))
    name, flags, cold = propagation_case()
    featurise, fold = split(flags)
    # the steering tables, which the standalone asks its own featuriser for and a separate one must be told
    jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "bioemu2-featurise"), "{dir}", *featurise, "--steering"],
                 fold + ["--samples=5", "--steps=200", "--seed=0"], cold))
    print("served on one bioemu2 server:", flush=True)
    problems = served("bioemu2", server, jobs, TMP)
    missing = missing_propagation_start()
    if missing:
        problems = problems + [missing]
    for p in problems:
        print(f"{'served':24s} FAILED: {p}", flush=True)
    print(f"{'served':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def report(name, got, base, write):
    if "error" in got:
        print(f"{name:24s} FAILED: {got['error']}")
        return 1
    want = base.get(name)
    verdict, bad = ("recorded", 0) if write else ("NEW (no baseline)", 0)
    if want and not write:
        ok = True
        for k, v in want.items():
            if k == "ms":
                continue
            if k not in got or got[k] is None:
                ok = False
                continue
            tol = TOL_MEAN if k == "mean" else TOL_RMSD if k in ("rmsd", "best", "step1") else TOL_BOND if k in ("ligand", "nucleic") \
                else 0.05 if k == "caca" else 0
            ok = ok and abs(got[k] - v) <= tol
        verdict, bad = ("ok" if ok else "MOVED") + f" (baseline {json.dumps({k: v for k, v in want.items() if k != 'ms'})})", int(not ok)
    if write:
        base[name] = got
    print(f"{name:24s} " + "  ".join(f"{k} {v}" for k, v in got.items()) + f"  {verdict}", flush=True)
    return bad


if __name__ == "__main__":
    main()
