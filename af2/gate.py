"""The native AlphaFold 2's regression gate, three arms:

  folds    - real targets through ./cf-af2 (the default path), scored against the deposited structure
             (af3/score.py: CA RMSD after superposition, the chain check). Each case's
             signature (CA RMSD, mean pLDDT, pTM) is held to gate-baseline.json.
  oracles  - every af2/data-*/ that carries an oracle/ (oracle.py: af3-any-model's JAX AF2 on
             the same features), run in float32 and in --fast: the pair after the first Evoformer block,
             the pair after the stack and the atoms, held to ORACLE_BOUND (below: what each reads, and why
             the undetermined 1BRS has its own). For --passes dumps, check the pair and atoms at every
             pass without a block-0 tap. The data directories are gitignored and built by hand.
  served   - the fold cases again on one resident server a model, as the worker runs it (served.py), each
             held to its own cold fold: what a fresh process cannot see (state one job leaves the next).
  batch    - the fold cases again as one --batch, with a line that cannot be read among them: each held to its
             own cold fold, the broken line reported by its number and skipped, the batch exiting 1 (served.py).
  multi    - cf-af2 --multi, the worker's "All 5": two models' lanes in one process, each lane's fold held to its
             own cold fold, and a lane that cannot start ending the process rather than leaving its client waiting.
  refusals - a template on a template-free model, a fifth template slot: refused by name, nonzero.

    python3 af2/gate.py                 # both arms against the baseline
    python3 af2/gate.py --write         # re-record the fold baseline
    python3 af2/gate.py --only=folds    # one arm (or a case name)
    python3 af2/gate.py --tmp=<dir>     # its folds' files there (default /tmp/af2-gate)

A baseline is this machine's: a fold does not reproduce to the digit on another GPU.
"""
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


TMP = tmp_dir("/tmp/af2-gate")
# On a Mac the same cases fold through colabfold-metal's ./cf-af2 (this file is the same in both repositories),
# held to this chip's own baseline (gate_baseline.py) with the A100's printed beside it
METAL = sys.platform == "darwin"
if METAL:
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    A100, BASELINE = BASELINE, gate_baseline.baseline(HERE, write="--write" in sys.argv)
    TMP = tmp_dir("/tmp/metal-native-af2-gate")
else:   # (this card's own baseline, else the A100's: gate_baseline.py cuda_baseline)
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    BASELINE = gate_baseline.cuda_baseline(HERE, write="--write" in sys.argv)
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
# RMSD may move 0.05 A or 1% of itself, whichever is more: the no-template arms are unfolded answers
# (17-22 A), whose RMSD swings a twentieth of an angstrom with an f16 path's rounding; pLDDT 0.5 points
TOL_RMSD, TOL_RMSD_REL, TOL_PLDDT, TOL_PTM = 0.05, 0.01, 0.5, 0.01
# (atoms, the Evoformer's pair after the stack, its pair after block 0), relRMS against the reference after one
# pass. Block 0 is the seam a kernel change reaches before 47 more blocks can amplify it, so it is held to the same
# bound on every input. Measured on an A100 (2026-11-16): float32 atoms 3e-7..2e-5, pair 2.6e-7..1.2e-5 (the
# template torsions), block 0 2.5e-7..2.6e-6.
# The default path is held twice, because --oracle runs the path a fold runs (bf16 pair, bf16 main-stack MSA):
#   fast         as this card folds: on an Ampere or later card the pair is bf16 from the embedder to the end of the
#                stacks. Its error is bf16 storage's, not a kernel's: ~25 pair updates to block 0, each one rounding
#                (~1.1e-3), give ~5.5e-3. A100 (2026-12-19), the determined inputs (6MRR, 5CAJ, 6MRR on its crystal):
#                atoms 8.6e-3..4.2e-2, pair 1.6e-2..1.8e-2, block 0 6.1e-3..6.7e-3. That is the reference's own
#                bf16 noise: its use_bfloat16 run against its float32 run gives atoms 7.1e-3..1.9e-2, pair
#                9.9e-3..1.0e-2, block 0 4.3e-3..1.2e-2 on the same inputs.
#   fast-pair32  the float32-pair route (AF2_TEST_PAIR32) a card without the bf16 forms runs - a T4, a card short of
#                room - and the seam a kernel change reaches first, so its block 0 keeps the strict bound: atoms
#                7.6e-3..4.1e-2 (the bf16 MSA's, mostly on the template rows), pair 1.5e-3..4.7e-3, block 0
#                9.1e-4..1.3e-3.
# (Before, --oracle turned both bf16 forms off, and the one default arm saw atoms 1e-3..6e-3 - a path no fold ran.)
# Bounds are ~1.5x the largest draw.
ORACLE_BOUND = {"f32": (1e-4, 1e-4, 1e-5), "fast": (6e-2, 3e-2, 1e-2), "fast-pair32": (6e-2, 8e-3, 2e-3)}
# 1BRS from its two sequences alone is UNDETERMINED (pLDDT 36, 17-19 A from the crystal), and the reference itself
# is unstable there: one bf16 rounding of the pair before the Evoformer, everything else float32, GROWS to 2.8e-3
# on its pair and 1.6e-2 on its atoms (the three determined inputs damp the same rounding to 3e-4..7e-4 and
# 1e-4..1.2e-3), and moves the fold 0.26 A (CA, superposed) - in barstar's 57-64, where the --fast fold differs
# from the float32 one (0.40 A; both 18.9 / 18.8 A from the crystal, pLDDT 36.55 both). So its --fast figures are a
# draw from that noise, not a measure of the arithmetic: a same-precision change of cuBLAS tile for the triangle
# contraction (c57ef1b) moved its pair 3.5e-3 -> 5.0e-3, and f16 accumulation (ffaaf69) moved it back to 4.2e-3
# while its atoms went 1.4e-2 -> 2.2e-2. Its block-0 pair (8.6e-4) is held to the common bound above; its
# whole-pass pair and atoms to twice the largest draw seen (dev/af2.md, "Gate"): A100 (2026-12-19) fast 0.21 / 3.5e-2,
# fast-pair32 7.4e-2 / 1.6e-2 (the reference's bf16 run: 8.0e-2 / 3.1e-2).
ORACLE_BOUND_CASE = {("data-1brs", "fast"): (5e-1, 7e-2, 1e-2), ("data-1brs", "fast-pair32"): (1.5e-1, 3e-2, 2e-3)}
MULTIMER = "model_1_multimer_v3"
# --defaults is job mode's (cpp standalone.cpp expands it from run_defaults.h): the served arm folds its expansion, as
# written here - ColabFold 1.6.3's for model 1 - so the two disagreeing is a served fold off its cold one
DEFAULTS = {"model_1_ptm": ["--recycles=3", "--max-msa=512", "--max-extra=5120"]}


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
    c6mrr, c5caj, c1brs = (os.path.join(FIX, f"{t}-crystal.pdb") for t in ("6mrr", "5caj", "1brs"))
    s5caj = chain_sequence(c5caj, "A")
    a, d = chain_sequence(c1brs, "A"), chain_sequence(c1brs, "D")
    out = [
        ("6mrr", [f"--sequence={SEQ_6MRR}"], [c6mrr]),
        # a template must MOVE the fold: 5CAJ is ~20 A from its sequence alone (both arms run)
        ("5caj-seq", [f"--sequence={s5caj}", "--recycles=0"], [c5caj, "A"]),
        ("5caj-template", [f"--sequence={s5caj}", f"--template={c5caj}:A", "--recycles=0"], [c5caj, "A"]),
        ("1brs-multimer", [f"--sequence={a}:{d}", f"--model={MULTIMER}"], [c1brs, "A,D"]),
        ("1brs-multimer-template", [f"--sequence={a}:{d}", f"--model={MULTIMER}", f"--template={c1brs}:A+D"],
         [c1brs, "A,D"]),
        # the MONOMER on a complex, where nearly every pair is across chains: a cross-chain pair took the multimer's
        # relpos row, which a monomer's projection has as zeros, and the single-sequence alignment was one joined row
        # where ColabFold gives each copy its own - twelve copies read pLDDT 50, then 69 with the relpos fixed, and
        # 79 with the rows, where ColabFold reads 81 (chain A scored; the pLDDT is what moves)
        ("6mrr-x12-monomer", [f"--sequence={':'.join([SEQ_6MRR] * 12)}"], [c6mrr]),
    ]
    a3m = os.path.join(FIX, "5caj-a.a3m")   # checked in: when it lived in the ignored oracle-dumps/ and went
    # missing, this case was skipped in silence - and that is how a scratch-sharing bug that cost 10 pLDDT on a deep
    # alignment passed this gate (af3.cu, SHARED_NESTED)
    # the MSA and extra stacks at depth (512 + 1024 of 7907 rows)
    out.append(("5caj-msa", [f"--sequence={s5caj}", f"--a3m={a3m}"], [c5caj, "A"]))
    # --defaults (ColabFold 1.6.3's: 5120 extra rows for model 1, not 1024) - only an alignment deeper than the default
    # depths can tell it from the default
    out.append(("5caj-msa-defaults", [f"--sequence={s5caj}", f"--a3m={a3m}", "--defaults"], [c5caj, "A"]))
    # the other checkpoints: model 2 (a template embedder of its own), model 3 (template-free), a multimer of 5
    out += [
        ("5caj-template-model2", [f"--sequence={s5caj}", f"--template={c5caj}:A", "--recycles=0", "--model=model_2_ptm"],
         [c5caj, "A"]),
        ("5caj-seq-model3", [f"--sequence={s5caj}", "--recycles=0", "--model=model_3_ptm"], [c5caj, "A"]),
        ("1brs-multimer-template-model5", [f"--sequence={a}:{d}", "--model=model_5_multimer_v3",
                                           f"--template={c1brs}:A+D"], [c1brs, "A,D"]),
        # a SECOND template slot must reach the fold: an unrelated template (6MRR) first, the crystal second - with
        # the second slot dropped this reads the first alone, 24 A from the crystal; with it, 0.21 A
        ("5caj-two-slots", [f"--sequence={s5caj}", f"--template={c6mrr}:A@0,{c5caj}:A@0", "--recycles=0"], [c5caj, "A"]),
    ]
    return out


# (name, flags, the sentence the refusal must contain)
def refusal_cases():
    t = os.path.join(FIX, "6mrr-crystal.pdb") + ":A@0"
    return [
        ("template on model 3", [f"--sequence={SEQ_6MRR}", "--model=model_3_ptm", f"--template={t}"], "no template embedder"),
        ("a fifth template slot", [f"--sequence={SEQ_6MRR}", f"--template={','.join([t] * 5)}"], "at most four template slots"),
    ]


def multi_arm():
    """cf-af2 --multi as python/localfold/worker.py's "All 5" starts it (a lane a model: "-", its weights, --warm, its own
    --serve), with two lanes: model 1 folds 6mrr and model 3 5caj-seq-model3 at the same time, each held to its cold
    fold (the folds arm's PDB); then a --multi whose second lane cannot start must END (a lane that died used to
    leave its serve directory unanswered while the first lane kept the process up)."""
    import shutil
    import time
    sys.path.insert(0, os.path.dirname(HERE))
    from served import compare, split, weights, TOL_RMS, TOL_MAX
    cases = {c[0]: c for c in fold_cases()}
    lanes = [("model_1_ptm", "6mrr"), ("model_3_ptm", "5caj-seq-model3")]
    root = os.path.join(TMP, "multi")
    shutil.rmtree(root, ignore_errors=True)
    problems, command = [], [os.path.join(REPO, "cf-af2"), "--multi"]
    for k, (model, name) in enumerate(lanes):
        cold = os.path.join(TMP, name + ".pdb")
        if not os.path.exists(cold):
            return [f"{name}: no cold fold at {cold} (run the folds arm first)"]
        w = weights(model)[0]
        featurise, _ = split(cases[name][1])
        p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "af2-featurise"), os.path.join(root, name),
                            f"--weights={w}", *featurise], cwd=REPO, capture_output=True, text=True)
        if p.returncode:
            return [f"{name}: featurising failed: {(p.stdout + p.stderr).strip()[-300:]}"]
        os.makedirs(os.path.join(root, f"jobs-{k}"))
        command += (["::"] if k else []) + ["-", f"--weights={w}", "--warm=64,8,8,0", f"--serve={os.path.join(root, f'jobs-{k}')}"]
    log = open(os.path.join(root, "server.log"), "w")
    proc = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    try:
        while open(log.name).read().count(": serving ") < len(lanes):
            if proc.poll() is not None:
                return [f"cf-af2 --multi exited: {open(log.name).read()[-400:]}"]
            time.sleep(0.05)
        for k, (model, name) in enumerate(lanes):      # (both handed before either is awaited: the lanes fold together)
            _, fold = split(cases[name][1])
            job = os.path.join(root, f"jobs-{k}", "000")
            with open(job + ".tmp", "w") as f:
                f.write("\n".join([os.path.join(root, name), f"--out={os.path.join(root, name + '.pdb')}",
                                   *[x for x in fold if not x.startswith("--model=")]]) + "\n")
            os.rename(job + ".tmp", job + ".job")
        for k, (model, name) in enumerate(lanes):
            job = os.path.join(root, f"jobs-{k}", "000")
            while not os.path.exists(job + ".done"):
                if proc.poll() is not None:
                    return problems + [f"cf-af2 --multi died folding {name}: {open(log.name).read()[-400:]}"]
                time.sleep(0.01)
            code, out = int(open(job + ".done").read()), os.path.join(root, name + ".pdb")
            got = compare(os.path.join(TMP, name + ".pdb"), out) if not code and os.path.exists(out) else f"exit {code}"
            ok = not isinstance(got, str) and got[0] <= TOL_RMS and got[1] <= TOL_MAX
            print(f"  multi {model:24s} {name:24s} " + (f"against its cold fold: rms {got[0]:.4f} A  max {got[1]:.3f} A  "
                  + ("ok" if ok else "MOVED") if not isinstance(got, str) else got), flush=True)
            if not ok:
                problems.append(f"--multi {model} {name}: {got if isinstance(got, str) else f'rms {got[0]:.3f} A from its cold fold'}")
    finally:
        if proc.poll() is None:
            for k in range(len(lanes)):
                q = os.path.join(root, f"jobs-{k}", "~quit")
                with open(q + ".tmp", "w") as f:
                    f.write("quit\n")
                os.rename(q + ".tmp", q + ".job")
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
    # a lane that cannot start (its foldMain returns 1: an unknown flag) ends the whole process, nonzero
    os.makedirs(os.path.join(root, "dead-0")); os.makedirs(os.path.join(root, "dead-1"))
    try:
        p = subprocess.run([os.path.join(REPO, "cf-af2"), "--multi", "-", f"--weights={weights('model_1_ptm')[0]}",
                            f"--serve={os.path.join(root, 'dead-0')}", "::", "-", f"--weights={weights('model_1_ptm')[0]}", "--no-such-flag",
                            f"--serve={os.path.join(root, 'dead-1')}"], cwd=REPO, capture_output=True, text=True, timeout=120)
        ok = p.returncode != 0
        said = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
        print(f"  multi a lane that cannot start ends the process: exit {p.returncode}  {said[0][:100]}  " + ("ok" if ok else "FAILED"))
    except subprocess.TimeoutExpired:
        ok = False
        print("  multi a lane that cannot start: the process was still up after 120 s  FAILED")
    if not ok:
        problems.append("--multi with a lane that cannot start did not end")
    return problems


def run_fold(name, inputs, ref):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    p = subprocess.run([os.path.join(REPO, "cf-af2"), f"--out={pdb}", *inputs], capture_output=True, text=True)
    text = p.stdout + p.stderr
    # the FINAL line (each pass prints its own "  pass k/n: mean pLDDT ..." first, and the first of those is not the fold)
    m = re.search(r"^mean pLDDT ([\d.]+)\s+pTM (\S+)", text, re.M)
    if p.returncode or not m or not os.path.exists(pdb):
        return {"error": text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"}
    if not re.fullmatch(r"\d+(?:\.\d+)?", m.group(2)):
        return {"error": f"invalid pTM {m.group(2)}"}
    s = subprocess.run([sys.executable, os.path.join(REPO, "af3", "score.py"), pdb, *ref],
                       capture_output=True, text=True)
    r = re.search(r"CA RMSD ([\d.]+) A", s.stdout)
    if not r:
        return {"error": "unscored: " + (s.stdout + s.stderr).strip().splitlines()[-1]}
    timing = re.search(r"passes, ([\d.]+) ms", text)
    return {"rmsd": float(r.group(1)), "plddt": float(m.group(1)), "ptm": m.group(2),
            "ms": float(timing.group(1)) if timing else None}


def oracle_cases():
    out = []
    for entry in sorted(os.listdir(HERE)):
        data = os.path.join(HERE, entry)
        if not entry.startswith("data-") or not os.path.isfile(os.path.join(data, "oracle", "model.idx")):
            continue
        meta = open(os.path.join(data, "oracle", "model.idx")).read()
        # --passes=1 also has per-pass outputs instead of the usual layer taps.
        passes = len(set(re.findall(r"o/pass(\d+)/", meta)))
        out.append((entry, data, passes or 1, bool(passes)))
    return out


def run_oracle(data, passes, weights, fast, per_pass=False, pair32=False):
    os.makedirs(TMP, exist_ok=True)
    cmd = [os.path.join(REPO, "cf-af2"), data, f"--weights={weights}", f"--oracle={data}/oracle",
           f"--recycles={passes - 1}", f"--out={TMP}/oracle.pdb"] + ([] if fast else ["--exact"])
    env = dict(os.environ, AF2_TEST_PAIR32="1") if pair32 else None
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    text = p.stdout + p.stderr
    if per_pass and not p.returncode:
        # oracle.py --passes exports a pair and coordinates at every pass, without block-0 taps.
        rms = r"(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)"
        rows = re.findall(rf"^pass (\d+):\s+pair\s+relRMS {rms}\s+atom37 positions\s+relRMS {rms}$", text, re.M)
        if [int(i) for i, _, _ in rows] != list(range(passes)):
            return None, f"expected pair and atom37 errors for all {passes} passes"
        atoms = max(float(a) for _, _, a in rows)
        pair = max(float(v) for _, v, _ in rows)
        return (atoms, pair, None), None
    worst = [float(v) for v in re.findall(r"atom37 positions\s+relRMS ([\d.e+-]+)", text)]
    pair = [float(v) for v in re.findall(r"evoformer pair\s+relRMS ([\d.e+-]+)", text)]
    block0 = [float(v) for v in re.findall(r"evoformer block 0 pair\s+relRMS ([\d.e+-]+)", text)]
    if p.returncode or not worst or not pair or not block0:
        return None, text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"
    return (max(worst), max(pair), max(block0)), None


def main():
    write = "--write" in sys.argv
    selection = [a for a in sys.argv[1:] if a == "--only" or a.startswith("--only=")]
    if len(selection) > 1 or "--only" in selection:
        sys.exit("use one --only=<name>[,<name>...]")
    only = selection[0].split("=", 1)[1].split(",") if selection else None
    folds = fold_cases()
    if only:
        valid = {"folds", "oracles", "served", "batch", "refusals"} | {c[0] for c in folds}
        if not METAL:
            valid.add("multi")
        for name in only:
            if name not in valid:
                sys.exit(f"unknown --only selection {name!r}. Choose from {', '.join(sorted(valid))}")
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    if METAL and os.path.exists(A100):
        a100 = json.load(open(A100))
        print("A100 baseline: " + ", ".join(f"{k} {v.get('rmsd')} / {v.get('plddt')}" for k, v in sorted(a100.items())))
    failed = 0
    if not only or "folds" in only or any(c[0] in only for c in folds):
        for name, inputs, ref in folds:
            if only and "folds" not in only and name not in only:
                continue
            got, want = run_fold(name, inputs, ref), base.get(name)
            verdict = "recorded" if write else "NEW (no baseline)"
            if "error" in got:
                verdict, failed = "FAILED: " + got["error"], failed + 1
            elif want and not write:
                ok = abs(got["plddt"] - want["plddt"]) <= TOL_PLDDT and got["rmsd"] is not None \
                    and abs(got["rmsd"] - want["rmsd"]) <= max(TOL_RMSD, (0.1 if METAL and want["plddt"] < 50 else TOL_RMSD_REL) * want["rmsd"])
                # Compare the absolute pTM change at the four decimals printed by the binary.
                ok = ok and round(abs(float(got["ptm"]) - float(want["ptm"])), 4) <= TOL_PTM
                verdict = ("ok" if ok else "MOVED") + f" (baseline {json.dumps(want)})"
                failed += not ok
            if write and "error" not in got:
                base[name] = {k: got[k] for k in ("rmsd", "plddt", "ptm")}
            body = "" if "error" in got else \
                f"RMSD {got['rmsd']:.3f} A  pLDDT {got['plddt']:6.2f}  pTM {got['ptm']:>6s}  {got['ms']:7.1f} ms  "
            print(f"{name:24s} {body}{verdict}", flush=True)
    if not only or "oracles" in only:
        cases = oracle_cases()
        if only and not cases:
            print("No af2/data-*/oracle/model.idx found. No oracle comparisons ran. "
                  "For export options, run python3 af2/oracle.py --help in your af3-any-model environment.")
            failed += 1
        for name, data, passes, per_pass in cases:
            weights = os.path.join(HERE, "weights-" + read_model(data))
            for arm, fast, pair32 in (("f32", False, False), ("fast", True, False), ("fast-pair32", True, True)):
                worst, error = run_oracle(data, passes, weights, fast, per_pass, pair32)
                if error:
                    print(f"{name + ' ' + arm:24s} FAILED: {error}"); failed += 1; continue
                (atoms, pair, block0) = worst
                atomBound, pairBound, block0Bound = ORACLE_BOUND_CASE.get((name, arm), ORACLE_BOUND[arm])
                ok = atoms <= atomBound and pair <= pairBound and (per_pass or block0 <= block0Bound)
                block = "block 0 n/a" if per_pass else f"block 0 {block0:.2e} (bound {block0Bound:.1e})"
                failed += not ok
                print(f"{name + ' ' + arm:24s} atoms {atoms:.2e} (bound {atomBound:.1e})  pair {pair:.2e} (bound "
                      f"{pairBound:.1e})  {block}  "
                      f"{passes} pass{'es' if passes > 1 else ''}  {'ok' if ok else 'FAILED'}", flush=True)
    if not only or "refusals" in only:
        for name, flags, want in refusal_cases():
            p = subprocess.run([os.path.join(REPO, "cf-af2"), f"--out={TMP}/refused.pdb", *flags], capture_output=True, text=True)
            said = p.stdout + p.stderr
            ok = p.returncode != 0 and want in said
            failed += not ok
            print(f"{'refused: ' + name:40s} " + ("ok" if ok else f"FAILED: exit {p.returncode}: {said.strip()[-200:]}"), flush=True)
    if not only or "served" in only:
        failed += served_arm()
    if not only or "batch" in only:
        failed += batch_arm()
    if (not only or "multi" in only) and not METAL:     # (colabfold-metal's cf-af2 has no --multi)
        problems = multi_arm()
        for p in problems:
            print(f"{'multi':24s} FAILED: {p}", flush=True)
        print(f"{'multi':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
        failed += len(problems)
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


def batch_arm():
    """The fold cases again as one --batch a model (served.py batched), each held to its own cold fold above. A line
    takes no --defaults (the command's), so it carries what --defaults expands to, as the served arm does."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import batch_arm as arm
    out = []
    for name, inputs, _ in fold_cases():
        model = next((f.split("=", 1)[1] for f in inputs if f.startswith("--model=")), "model_1_ptm")
        if "--defaults" in inputs:
            inputs = [f for f in inputs if f != "--defaults"] + DEFAULTS[model]
        out.append((name, inputs, os.path.join(TMP, name + ".pdb")))
    return arm("af2", out, TMP)


def served_arm():
    """The fold cases again on one resident server a model, as python/localfold/worker.py runs it (the default path, the
    --warm=64,8,8,0 warm-up), each held to its own cold fold above (served.py). This is the arm that sees a
    warm-up then a template fold (1a3b313b: pTM 0.0000)."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import served, split, weights
    by_model = {}
    for name, inputs, _ in fold_cases():
        model = next((f.split("=", 1)[1] for f in inputs if f.startswith("--model=")), "model_1_ptm")
        if "--defaults" in inputs:
            inputs = [f for f in inputs if f != "--defaults"] + DEFAULTS[model]
        by_model.setdefault(model, []).append((name, inputs))
    problems = []
    for model, cases in by_model.items():
        dirs = weights(model)
        server = [os.path.join(REPO, "cf-af2"), "-", f"--weights={dirs[0]}", "--warm=64,8,8,0"]
        jobs = []
        for name, inputs in cases:
            featurise, fold = split(inputs)
            # (--recycles both reads; --seed is the alignment's, the featuriser's alone: standalone.cpp's af2)
            jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "af2-featurise"), "{dir}",
                                f"--weights={dirs[0]}", *featurise],
                         [f for f in fold if not f.startswith("--seed=")], os.path.join(TMP, name + ".pdb")))
        print(f"served on one {model} server:", flush=True)
        problems += served("af2", server, jobs, TMP)
    for p in problems:
        print(f"{'served':24s} FAILED: {p}", flush=True)
    print(f"{'served':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def read_model(data):
    """The parameter set an input was exported for (export_input.mjs records it as meta/model)."""
    for line in open(os.path.join(data, "model.idx")):
        if line.startswith("m meta/model "):
            return line.split()[2]
    sys.exit(f"{data}: no meta/model - re-export it with cpp/featurise/af2-featurise")


if __name__ == "__main__":
    main()
