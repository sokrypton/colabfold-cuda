"""Every gate case again, on ONE resident server - each port's gate.py's `served` arm.

🔴 A RESIDENT SERVER IS NOT A FRESH PROCESS (CLAUDE.md, "The traps that repeat"), and every case a gate folds runs in a
fresh one, so state one job leaves for the next - a cache keyed on an address, a kernel attribute a warm-up set, a
shared scratch slot - is invisible to it. Four bugs of that class reached the worker in a month, and the last
(1a3b313b: a warm-up then a templated fold, pTM 0.0000) was caught only because test:native happened to fold a
template after a warm-up. This arm starts the port's server as python/localfold/worker.py does (its flags, its
--warm), featurises every case with the port's featuriser binary, folds them in the gate's order and then the first
again, and holds each warm fold to the SAME case's cold fold from the gate's folds arm: the same atoms, within
TOL_RMS / TOL_MAX angstroms. A fold that carried state reads angstroms; one that did not reads ~0.

    served(port, server, cases, tmp) -> problems
      server  the server's argv before --serve (binary, "-", the worker's flags)
      cases   [(name, featurise argv with "{dir}" for the input directory, fold flags, the cold fold's PDB)]
"""
import json
import math
import os
import shlex
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = HERE
FEATURISE = os.path.join(HERE, "cpp", "featurise")
# a warm fold against its cold one: the atoms' RMS and largest move (A). Measured 0.000-0.0xx where nothing is carried
# (a resident server's roomFor choices see a different free memory, which may pick another kernel)
TOL_RMS, TOL_MAX = 0.05, 0.5
# the flags only a featuriser reads (cpp/featurise/standalone.h, inputFlags; and standalone.cpp's BIOEMU2_INPUT)
INPUT_FLAGS = {"job", "sequence", "a3m", "paired-a3m", "search", "search-templates", "template", "template-search-chains",
               "kinds", "ligands", "smiles", "modify", "max-msa", "max-extra", "msa-mask", "template-pad",
               "no-span-chains", "ccd", "mode", "contacts", "propagate-from", "lag-ns", "propagation-steps"}
# the dictionary the standalone hands its featuriser when it is on disk (standalone.cpp ccdFlag: fetch.h's
# ccdPath(home()), $HOME/.cache/localfold/ccd/components.cif). It was this checkout's ccd/, which nothing writes, so the
# served arm's featuriser read the RCSB's components one by one where the cold fold read the whole dictionary - two
# HEMs on the GH200 (the dictionary's, and the RCSB's revision of 2026-11-20 with Kekule bond orders), and the
# kitchen sink 6.8 A from its cold fold with nothing carried between jobs
CCD = os.path.join(os.environ.get("HOME", ""), ".cache", "localfold", "ccd", "components.cif")


def weights(model):
    """A model's weight directories, as fetch-weights names them (python/localfold/worker.py, model_weights)."""
    out = subprocess.run([os.path.join(FEATURISE, "fetch-weights"), model], cwd=REPO, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"fetch-weights {model}: {(out.stdout + out.stderr).strip()[-300:]}")
    return [line.split(": ", 1)[1] for line in out.stdout.splitlines() if line.startswith(model + ": /")]


def split(flags):
    """A standalone command's flags as its featuriser's and its fold's, as standalone.cpp splits them: the featuriser is
    handed every flag (it ignores what it does not read) and the CCD, the fold all but the input flags and --model."""
    name = lambda f: f[2:].split("=", 1)[0] if f.startswith("--") else ""
    inputs = [f for f in flags if name(f) != "model"] + ([f"--ccd={CCD}"] if os.path.exists(CCD) else [])
    fold = [f for f in flags if name(f) not in INPUT_FLAGS and name(f) != "model"]
    return inputs, fold


def atoms(pdb):
    out = []
    with open(pdb) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                out.append((line[12:27], float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return out


def compare(cold, warm):
    """The warm fold's atoms against the cold one's, in place (no superposition: one seed, one frame): (rms, max) or
    a problem."""
    a, b = atoms(cold), atoms(warm)
    if not a or not b:
        return f"empty structure ({len(a)} cold atoms, {len(b)} warm)"
    if len(a) != len(b) or any(x[0] != y[0] for x, y in zip(a, b)):
        return f"{len(b)} atoms where the cold fold has {len(a)} (or in another order)"
    d = [math.dist(x[1:], y[1:]) for x, y in zip(a, b)]
    return math.sqrt(sum(v * v for v in d) / len(d)), max(d)


def check_outputs(port, flags, cold, out):
    """Check the main fold and every requested sample against the cold fold in both modes."""
    problems = []

    def structure(suffix):
        try:
            got = compare(cold[:-4] + suffix, out[:-4] + suffix)
        except (OSError, ValueError) as e:
            got = str(e)
        if isinstance(got, str):
            problems.append(f"{suffix}: {got}")
            return got
        rms, top = got
        detail = f"rms {rms:.4f} A  max {top:.3f} A"
        if not (rms <= TOL_RMS and top <= TOL_MAX):
            problems.append(f"{suffix}: {detail} from its cold fold")
        return detail

    def identical(suffix):
        try:
            with open(cold[:-4] + suffix, "rb") as a, open(out[:-4] + suffix, "rb") as b:
                if a.read() != b.read():
                    problems.append(f"{suffix} differs from its cold fold")
        except OSError as e:
            problems.append(f"{suffix}: {e}")

    def expected_seeds():
        seeds, job = None, None
        for f in flags:
            if f.startswith("--seeds="):
                seeds = [int(s) for s in f.split("=", 1)[1].split(",") if s.strip()]
            elif f.startswith("--seed="):
                seeds = [int(f.split("=", 1)[1])]
            elif f.startswith("--job="):
                job = f.split("=", 1)[1]
        if port != "af3":
            return [None]
        if seeds is not None:
            return seeds or [42]
        if job and job.lower().endswith(".json"):
            path = job if os.path.isabs(job) else os.path.join(REPO, job)
            try:
                with open(path) as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    data = data[0]
                raw = data.get("modelSeeds") if isinstance(data, dict) else None
                if isinstance(raw, list) and raw:
                    return [int(s) for s in raw]
            except (OSError, ValueError, TypeError) as e:
                problems.append(f"--job={job}: {e}")
        return [42]

    detail = structure(".pdb")
    options = dict(f.split("=", 1) for f in flags if f.startswith("--") and "=" in f)
    samples = int(options.get("--samples", 1))
    seeds = expected_seeds()
    # BioEmu2's gate compares the first sample only, written directly to --out.
    # AF3 writes numbered files when seeds > 1 OR samples > 1 (af3/src/af3.cu); EF2 when samples > 1.
    if port != "bioemu2" and (len(seeds) > 1 or samples > 1):
        for seed in seeds:
            prefix = f"_seed{seed}" if len(seeds) > 1 else ""
            for k in range(samples):
                stem = f"{prefix}_sample{k}"
                structure(stem + ".pdb")
                identical(stem + "_confidences.json")
                identical(stem + "_summary_confidences.json")
    if "--affinity" in options or os.path.exists(cold[:-4] + "_affinity.json"):
        identical("_affinity.json")
        if not problems:
            detail += "  affinity identical"
    return detail, problems


def served(port, server, cases, tmp):
    problems = []
    root = os.path.join(tmp, f"served-{port}")
    shutil.rmtree(root, ignore_errors=True)
    jobs = os.path.join(root, "jobs")
    os.makedirs(jobs)
    # every input featurised first, so the server folds back to back as it does a reader's jobs
    for name, featurise, _, cold in cases:
        if not os.path.exists(cold):
            problems.append(f"{name}: no cold fold at {cold} (run the folds arm first)")
            continue
        p = subprocess.run([a.replace("{dir}", os.path.join(root, name)) for a in featurise], cwd=REPO,
                           capture_output=True, text=True)
        if p.returncode:
            problems.append(f"{name}: featurising failed: {(p.stdout + p.stderr).strip()[-300:]}")
    if problems:
        return problems
    log = open(os.path.join(root, "server.log"), "w")
    proc = subprocess.Popen([*server, f"--serve={jobs}"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    try:
        while "serving" not in open(log.name).read():
            if proc.poll() is not None:
                return [f"the {port} server exited: {open(log.name).read()[-400:]}"]
            time.sleep(0.05)
        order = list(cases) + [cases[0]]                  # ...and the first again, after everything else
        for k, (name, featurise, fold, cold) in enumerate(order):
            out = os.path.join(root, f"{name}-{k}.pdb")
            job = os.path.join(jobs, f"{k:03d}")
            with open(job + ".tmp", "w") as f:
                f.write("\n".join([os.path.join(root, name), f"--out={out}", *fold]) + "\n")
            os.rename(job + ".tmp", job + ".job")
            while not os.path.exists(job + ".done"):
                if proc.poll() is not None:
                    said = open(job + ".log").read().strip() if os.path.exists(job + ".log") else ""
                    print(f"  served #{k + 1:<2d} {name:24s} the server died", flush=True)
                    return problems + [f"{name} (served #{k + 1}, after {', '.join(c[0] for c in order[:k]) or 'nothing'}):"
                                       f" the {port} server died: {(said or open(log.name).read())[-400:]}"]
                time.sleep(0.01)
            code = int(open(job + ".done").read())
            said = open(job + ".log").read() if os.path.exists(job + ".log") else ""
            if code or not os.path.exists(out):
                problems.append(f"{name} (served #{k + 1}): exit {code}: {said.strip()[-300:]}")
                print(f"  served #{k + 1:<2d} {name:24s} FAILED", flush=True)
                continue
            detail, errors = check_outputs(port, [*server[1:], *featurise, *fold], cold, out)
            print(f"  served #{k + 1:<2d} {name:24s} against its cold fold: "
                  + (f"FAILED: {errors[0]}" if errors else f"{detail}  ok"), flush=True)
            if errors:
                after = ", ".join(c[0] for c in order[:k]) or "nothing"
                problems.extend(f"{name} (served #{k + 1}, after {after}): {e}" for e in errors)
    finally:
        if proc.poll() is None:
            with open(os.path.join(jobs, "~quit.tmp"), "w") as f:
                f.write("quit\n")
            os.rename(os.path.join(jobs, "~quit.tmp"), os.path.join(jobs, "~quit.job"))
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
    return problems


def batched(port, command, cases, tmp):
    """The same cases as ONE --batch (the shared standalone's, cpp/featurise/standalone.cpp servedBatch): every line
    featurised while the ones before it fold on one resident process, each held to its own cold fold as served() holds
    a served one - plus a line that cannot be read, which must be reported by its line number and skipped, the rest
    folding and the batch exiting 1.
      command  the standalone and the flags every line shares ([.../cf-af3, --model=boltz2, ...])
      cases    [(name, the line's flags (its input's and its own settings), the cold fold's PDB)]"""
    root = os.path.join(tmp, f"batch-{port}-{len(cases)}-{cases[0][0]}")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    problems, lines = [], []
    for name, flags, cold in cases:
        if not os.path.exists(cold):
            return [f"{name}: no cold fold at {cold} (run the folds arm first)"]
        lines.append(shlex.join([os.path.join(root, name + ".pdb"), *flags]))
    broken = len(lines) // 2 + 1                         # (its line number in the file, counted from 1)
    unreadable = os.path.join(root, "unreadable.pdb")
    lines.insert(broken - 1, shlex.join([unreadable, f"--job={os.path.join(root, 'no-such-job.json')}"]))
    with open(os.path.join(root, "lines.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    p = subprocess.run([*command, f"--batch={os.path.join(root, 'lines.txt')}"], cwd=REPO, capture_output=True, text=True)
    said = p.stdout + p.stderr
    if p.returncode != 1:
        problems.append(f"the batch exited {p.returncode}, not 1 (one line cannot be read): {said.strip()[-400:]}")
    if f"Error (line {broken}, " not in said:
        problems.append(f"the unreadable line {broken} was not reported by its number: {said.strip()[-400:]}")
    if os.path.exists(unreadable):
        problems.append(f"the unreadable line {broken} wrote {unreadable}")
    for name, flags, cold in cases:
        out = os.path.join(root, name + ".pdb")
        if not os.path.exists(out):
            problems.append(f"{name} (batched): no fold")
            print(f"  batched {name:24s} FAILED", flush=True)
            continue
        detail, errors = check_outputs(port, [*command[1:], *flags], cold, out)
        print(f"  batched {name:24s} against its cold fold: "
              + (f"FAILED: {errors[0]}" if errors else f"{detail}  ok"), flush=True)
        problems.extend(f"{name} (batched): {e}" for e in errors)
    return problems


def batch_arm(port, cases, tmp, shared=()):
    """A gate's `batch` arm: its fold cases [(name, flags, cold PDB)] as one --batch a model (--model is the command's),
    each held to its cold fold (batched above). Prints and returns the number of problems."""
    by_model = {}
    for name, flags, cold in cases:
        model = next((f for f in flags if f.startswith("--model=")), None)
        by_model.setdefault(model, []).append((name, [f for f in flags if not f.startswith("--model=")], cold))
    problems = []
    for model, group in by_model.items():
        print(f"batched on one {model[8:] if model else port} process:", flush=True)
        problems += batched(port, [os.path.join(REPO, f"cf-{port}"), *([model] if model else []), *shared], group, tmp)
    for p in problems:
        print(f"{'batch':24s} FAILED: {p}", flush=True)
    print(f"{'batch':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)
