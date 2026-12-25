"""The native port's regression gate: every AF3-lineage model folds 6MRR from its sequence, plus
AlphaFold 3 on 5CAJ with its crystal as a template and on the barnase-barstar complex, each
scored against the deposited structure. The signature of every case (CA RMSD, mean pLDDT, pTM, and for
Boltz-2's affinity case its log10 IC50 and binder probability) is held to gate-baseline.json; a fold that moves past the tolerance fails the gate. The `served` arm folds every
case again on one resident server a model, as the worker does, and holds each to its own cold fold (served.py). The `batch`
arm folds them again as one --batch a model, a broken line among them, each held to its cold fold too.

    python3 af3/gate.py                    # check against the baseline
    python3 af3/gate.py --write            # re-record it (after a deliberate change)
    python3 af3/gate.py --only=boltz2,af3  # a subset
    python3 af3/gate.py --tmp=<dir>        # its folds' files there (default /tmp/af3-gate)

A baseline is this machine's: a fold does not reproduce to the digit on another GPU.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

if "-h" in sys.argv or "--help" in sys.argv:   # (the usage above, before anything runs)
    sys.exit(__doc__)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures")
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


TMP = tmp_dir("/tmp/af3-gate")
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
# RMSD may move this much (A), pLDDT this much (points) before the gate fails: an f16 path
# reorders sums, so a kernel change that is right still moves the last digits
TOL_RMSD, TOL_PLDDT, TOL_PTM = 0.05, 0.5, 0.01
# ...and Boltz-2's affinity this much (log10 IC50, binder probability): its second pass runs in f32, but the crop it
# reads is cut from the first fold, whose f16 path may move a coordinate
TOL_AFFINITY, TOL_BINDER = 0.05, 0.01
# ATP as its 4- anion: Boltz-2 standardises an affinity binder's SMILES (cpp's smiles_standardise.h) and this one
# comes out neutral, so the case cannot pass on a binder featurised as written
ATP_4MINUS = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
ATP_STANDARDISED = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"


def chain_sequence(pdb, chain):
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}
    seen, out = set(), ""
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")) and line[12:16] == " CA " and line[21] == chain:
            key = line[22:27]       # residue number + insertion code; alternate locations count once
            if key in seen:
                continue
            seen.add(key)
            out += three.get(line[17:20], "X")
    return out


def cases():
    crystal_5caj = os.path.join(FIX, "5caj-crystal.pdb")
    crystal_1brs = os.path.join(FIX, "1brs-crystal.pdb")
    out = []
    for model in ["af3", "protenix2", "protenix1", "boltz2", "intellifold2", "rosettafold3", "openbind0", "openfold3", "opendde", "opendde_v2", "mol1", "helixfold3"]:
        out.append((f"{model}-6mrr", model, [f"--sequence={SEQ_6MRR}"], [],
                    [os.path.join(FIX, "6mrr-crystal.pdb")]))
    # the paths a plain protein never reaches: a ligand and an atomised modified residue, and a DNA
    # duplex - scored on bond geometry too (bonds.py: rms against CCD ideals, A)
    out.append(("af3-6mrr-gol-sep3", "af3", [f"--sequence={SEQ_6MRR}", "--ligands=GOL", "--modify=SEP@3"], [],
                [os.path.join(FIX, "6mrr-crystal.pdb"), "A"], "GOL,SEP"))
    out.append(("af3-dna-duplex", "af3", ["--sequence=GCGATCGATCGC:GCGATCGATCGC", "--kinds=dna,dna"], [], None, "DA,DC,DG,DT"))
    # modified bases: AlphaFold 3's own methylated-DNA example (5CM at four CpG sites, both strands)
    out.append(("af3-dna-5cm", "af3", [f"--job={os.path.join(FIX, 'af3-jobs', 'methylated_dna.json')}"], [], None,
                "DA,DC,DG,DT,5CM"))
    # AF3's kitchen-sink input, every field the format has at once: two seeds, a template with an explicit
    # residue mapping, modified residues and bases (HY3, P1L, 6OG, 6MA, 2MG, 5MC), a two-component
    # ligand chain, a SMILES ATP, ions, an RNA alignment beside paired protein ones, declared bonds
    out.append(("af3-kitchen-sink", "af3", [f"--job={os.path.join(FIX, 'af3-jobs', 'alphafold_input.json')}"], [], None,
                "DA,DC,DG,DT,A,C,G,U,HY3,P1L,6OG,6MA,2MG,5MC,NAG,FUC,HEM,ATP"))
    # a glycan: five components as one ligand chain, bonded to each other and to Asn34
    out.append(("af3-glycan", "af3", [f"--job={os.path.join(FIX, 'af3-jobs', 'rnaseb_glycosylated.json')}"], [], None,
                "NAG,BMA,MAN"))
    seq = chain_sequence(crystal_5caj, "A")
    a3m = os.path.join(FIX, "5caj-a.a3m")   # checked in: when it lived in the ignored oracle-dumps/ and went
    # missing, this case was skipped in silence - and that is how a scratch-sharing bug that cost 10 pLDDT on a deep
    # alignment passed this gate (af3.cu, SHARED_NESTED)
    # the MSA stack at depth (1024 of its 7907 rows, AF3's num_msa)
    out.append(("af3-5caj-msa", "af3", [f"--sequence={seq}", f"--a3m={a3m}"], [], [crystal_5caj, "A"]))
    out.append(("af3-5caj-template", "af3", [f"--sequence={seq}", f"--template={crystal_5caj}:A"], [],
                [crystal_5caj, "A"]))
    # openfold3 (OpenFold3 preview-2) keeps an alignment's repeated rows where openbind0 deduplicates them (7907 rows
    # of 5CAJ's search against 7841), and reads a real template through openbind0's template stage
    out.append(("openfold3-5caj-msa", "openfold3", [f"--sequence={seq}", f"--a3m={a3m}"], [], [crystal_5caj, "A"]))
    out.append(("openfold3-5caj-template", "openfold3", [f"--sequence={seq}", f"--template={crystal_5caj}:A"], [],
                [crystal_5caj, "A"]))
    # boltz2 divides its template term by the templates present, not the padded slots (3daf8f8e): by four, its one
    # template reached the trunk at a quarter strength and this read 1.6-2.3 A where native Boltz-2 reads 0.26-0.43
    out.append(("boltz2-5caj-template", "boltz2", [f"--sequence={seq}", f"--template={crystal_5caj}:A"], [],
                [crystal_5caj, "A"]))
    # Protenix-v1's template stack is the one place its network is not protenix2's at another width: a 128-wide triangle
    # multiplication on a 64-channel pair, through the unfused form (pairtrack.cuh, H != C). 6MRR runs it only on Protenix's
    # empty slots; a real template is what makes it carry geometry - 5CAJ is a natural protein that does
    # not fold from its sequence alone, so a stack that computed the wrong thing cannot pass
    out.append(("protenix1-5caj-template", "protenix1", [f"--sequence={seq}", f"--template={crystal_5caj}:A"], [],
                [crystal_5caj, "A"]))
    # helixfold3 with its own crystal as the template: HelixFold3's 108 template channels (templates.h hf3Rows) and its
    # template stack, whose mask is the chains' own (TEMPLATE_STACK_MULTICHAIN_MASK). A self-template given as --template
    # is a coordinate target: AF2's template prefilter, which HelixFold3 runs on a SEARCHED hit, would drop it
    out.append(("helixfold3-5caj-template", "helixfold3", [f"--sequence={seq}", f"--template={crystal_5caj}:A"], [],
                [crystal_5caj, "A"]))
    # helixfold3's ligand, DNA and RNA paths (its atom-token features, the nucleic RESTYPE and chain-type rows), each held
    # to colabfold-jax's trunk seams (1e-5) and its spread over five seeds before it was added: a CCD ligand scored on
    # bonds, AF3's DNA duplex, and the protein + RNA of AF3's own U1A example
    out.append(("helixfold3-6mrr-gol", "helixfold3", [f"--sequence={SEQ_6MRR}", "--ligands=GOL"], [],
                [os.path.join(FIX, "6mrr-crystal.pdb"), "A"], "GOL"))
    out.append(("helixfold3-dna-duplex", "helixfold3", ["--sequence=GCGATCGATCGC:GCGATCGATCGC", "--kinds=dna,dna"], [], None,
                "DA,DC,DG,DT"))
    out.append(("helixfold3-u1a-rna", "helixfold3",
                ["--sequence=AVPETRPNHTIYINNLNEKIKKDELKKSLYAIFSQFGQILDILVSRSLKMRGQAFVIFKEVSSATNALRSMQGFPFYDKPMRIQYAKTDSDIIAKMKGTFV"
                 ":AAUCCAUUGCACUCCGGAUUU", "--kinds=protein,rna"], [], None, "A,C,G,U"))
    # Boltz-2's binding affinity (--affinity): the binder's SMILES standardised, the first fold's best sample cropped
    # to 256 tokens around it (223 of 292 here), the crop folded again with its own alignment rows, then the head
    # (--affinity is the featuriser's flag as well as the fold's: it standardises the binder and records the input's flags)
    out.append(("boltz2-5caj-atp-affinity", "boltz2", [f"--sequence={seq}", f"--a3m={a3m}", f"--smiles={ATP_4MINUS}",
                "--affinity=B"], [], [crystal_5caj, "A"]))
    # Helico: from the sequence alone, and a NATURAL protein with a contact list (fixtures/5caj-a.contacts, the crystal's
    # CB pairs within 8 A, dev/tools/helico_contacts_from_pdb.py) - where the contact table is the whole fold (pLDDT 27
    # without it, 91 with), so a build that dropped the table, or read it wrong, cannot pass. A designed protein could:
    # Helico folds those from the sequence alone
    out.append(("helico-6mrr", "helico", [f"--sequence={SEQ_6MRR}"], [], [os.path.join(FIX, "6mrr-crystal.pdb")]))
    out.append(("helico-5caj-contacts", "helico", [f"--sequence={seq}", f"--contacts={os.path.join(FIX, '5caj-a.contacts')}"],
                [], [crystal_5caj, "A"]))
    if os.path.exists(crystal_1brs):
        a, d = chain_sequence(crystal_1brs, "A"), chain_sequence(crystal_1brs, "D")
        out.append(("af3-1brs-template", "af3",
                    [f"--sequence={a}:{d}", f"--template={crystal_1brs}:A@0+{crystal_1brs}:D@1"], [],
                    [crystal_1brs, "A,D"]))
        # a complex through helixfold3: relposSameResidue across chains and the template stack's per-chain mask
        out.append(("helixfold3-1brs-template", "helixfold3",
                    [f"--sequence={a}:{d}", f"--template={crystal_1brs}:A@0+{crystal_1brs}:D@1"], [],
                    [crystal_1brs, "A,D"]))
    return out


def run(name, model, inputs, fold, ref, codes=None):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    cmd = [os.path.join(REPO, "cf-af3"), f"--out={pdb}", f"--model={model}", *inputs, *fold]
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + p.stderr
    # Use the final summary, which follows any per-seed and per-sample lines.
    m = re.search(r"^mean pLDDT ([\d.]+)\s+pTM (\S+)", text, re.M)
    if p.returncode or not m or not os.path.exists(pdb):
        return {"error": text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"}
    if not re.fullmatch(r"\d+(?:\.\d+)?", m.group(2)):
        return {"error": f"invalid pTM {m.group(2)}"}
    r = None
    if ref:
        s = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), pdb, *ref], capture_output=True, text=True)
        r = re.search(r"CA RMSD ([\d.]+) A", s.stdout)
        if s.returncode or not r:
            detail = (s.stdout + s.stderr).strip().splitlines()
            return {"error": "unscored: " + (detail[-1] if detail else f"exit {s.returncode}")}
    timing = re.search(r"total ([\d.]+) ms", text)
    got = {"rmsd": float(r.group(1)) if r else None, "plddt": float(m.group(1)), "ptm": m.group(2),
           "ms": float(timing.group(1)) if timing else None}
    if "--affinity=B" in inputs:
        a = re.search(r"^affinity: log10\(IC50 / uM\) (-?[\d.]+)\s+binder probability ([\d.]+)", text, re.M)
        if not a or not os.path.exists(pdb[:-4] + "_affinity.json"):
            return {"error": "no affinity result"}
        if f"-> {ATP_STANDARDISED}" not in text:
            return {"error": "the binder was not standardised as Boltz-2 does it"}
        got["affinity"], got["binder"] = float(a.group(1)), float(a.group(2))
    if codes is not None:
        b = subprocess.run([sys.executable, os.path.join(HERE, "bonds.py"), pdb, codes], capture_output=True, text=True)
        if b.returncode:
            detail = (b.stdout + b.stderr).strip().splitlines()
            return {"error": "bonds failed: " + (detail[-1] if detail else f"exit {b.returncode}")}
        for cls in ("ligand", "nucleic"):
            v = re.search(cls + r" ([\d.]+)", b.stdout)
            if v: got[cls] = float(v.group(1))
    return got


def served_seeds():
    """🔴 A RESIDENT SERVER MUST FOLD A JOB AT THAT JOB'S --seed: it parsed the flag and then folded at its own
    start-up seed, so two folds of one input at two seeds were one fold (fixed 2026-10-30). Every case above runs
    in a fresh process and cannot see it. Through the binary's own resident mode - `./cf-af3 --serve=<dir>`, then
    each fold handed to it with `--server=<dir>` - and the third fold, seed 1 again, must also be a fresh fold's.
    Returns a problem, or None."""
    binary, serve = os.path.join(REPO, "cf-af3"), os.path.join(TMP, "served-seeds")
    log = open(os.path.join(TMP, "served-seeds.log"), "w")
    server = subprocess.Popen([binary, f"--serve={serve}", "--steps=25"], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if server.poll() is not None or "serving" in open(log.name).read():
                break
            time.sleep(0.1)
        if server.poll() is not None:
            return "the resident server did not start: " + open(log.name).read().strip()[-200:]
        out = {}
        for tag, seed in (("a", 1), ("b", 2), ("c", 1)):
            pdb = os.path.join(TMP, f"served-seed-{tag}.pdb")
            subprocess.run([binary, f"--server={serve}", f"--sequence={SEQ_6MRR}", f"--seed={seed}", f"--out={pdb}"],
                           check=True, capture_output=True)
            out[tag] = [l for l in open(pdb) if l.startswith("ATOM")]
        cold = os.path.join(TMP, "served-seed-cold.pdb")
        subprocess.run([binary, f"--sequence={SEQ_6MRR}", "--steps=25", "--seed=1", f"--out={cold}"],
                       check=True, capture_output=True)
        if out["a"] == out["b"]:
            return "seeds 1 and 2 folded the same structure on the resident server"
        if out["a"] != out["c"]:
            return "seed 1 folded twice on the resident server came back different"
        if out["a"] != [l for l in open(cold) if l.startswith("ATOM")]:
            return "seed 1 on the resident server is not a fresh process's seed 1"
        return None
    finally:
        server.terminate()
        server.wait()
        log.close()


def command_seeds():
    """🔴 A COMMAND'S --seed WINS OVER A JOB'S modelSeeds IN --batch AND --serve, AS IN ONE FOLD: the server a batch starts
    with the command's flags, and `--serve --seed=N`, folded a job naming modelSeeds at the job's seed, with only the
    conformers at N (reported by Anthropic, 2026-12). Each must be the cold `--job --seed=1` fold, atom for atom; and a
    batch line's own --seed wins over the command's. Returns a problem, or None."""
    binary, job = os.path.join(REPO, "cf-af3"), os.path.join(FIX, "af3-jobs", "ubiquitin_monomer.json")   # (modelSeeds 42)
    root = os.path.join(TMP, "command-seeds")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    atoms = lambda pdb: [l for l in open(pdb) if l.startswith("ATOM")]
    def fold(*args):
        p = subprocess.run([binary, *args], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"{' '.join(args)}: exit {p.returncode}: {(p.stdout + p.stderr).strip()[-200:]}")
    try:
        for seed in (1, 7):
            fold(f"--job={job}", "--steps=25", f"--seed={seed}", f"--out={root}/cold{seed}.pdb")
        lines = os.path.join(root, "lines.txt")
        open(lines, "w").write(f"{root}/batch1.pdb --job={job}\n{root}/batch7.pdb --job={job} --seed=7\n")
        fold(f"--batch={lines}", "--steps=25", "--seed=1")
        serve = os.path.join(root, "q")
        log = open(os.path.join(root, "server.log"), "w")
        server = subprocess.Popen([binary, f"--serve={serve}", "--steps=25", "--seed=1"], stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if server.poll() is not None or "serving" in open(log.name).read():
                    break
                time.sleep(0.1)
            if server.poll() is not None:
                return "the resident server did not start: " + open(log.name).read().strip()[-200:]
            fold(f"--server={serve}", f"--job={job}", f"--out={root}/served1.pdb")
        finally:
            server.terminate()
            server.wait()
    except RuntimeError as e:
        return str(e)
    if atoms(f"{root}/batch1.pdb") != atoms(f"{root}/cold1.pdb"):
        return "--batch --seed=1 over a job with modelSeeds is not the cold --job --seed=1 fold"
    if atoms(f"{root}/batch7.pdb") != atoms(f"{root}/cold7.pdb"):
        return "a --batch line's own --seed=7 did not win over the command's --seed=1"
    if atoms(f"{root}/served1.pdb") != atoms(f"{root}/cold1.pdb"):
        return "a job with modelSeeds on a --serve --seed=1 server is not the cold --job --seed=1 fold"
    return None


def served_arm():
    """The cases again on one resident server a model, as python/localfold/worker.py runs it (--fold), each
    held to its own cold fold above (served.py) - a model's server folds everything of that model in the gate's
    order, then its first case again."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import served, split, weights
    by_model = {}
    for case in cases():
        by_model.setdefault(case[1], []).append(case)
    problems = []
    for model, group in by_model.items():
        dirs = weights(model)
        server = [os.path.join(REPO, "cf-af3"), "-", f"--weights={dirs[0]}", f"--family={model}",
                  *([f"--esm-weights={dirs[1]}"] if len(dirs) > 1 else []), "--fold"]
        jobs = []
        for name, _, inputs, fold, *_ in group:
            featurise, more = split(inputs)
            jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "af3-featurise"), "{dir}", "--no-weights",
                                f"--family={model}", *featurise], more + list(fold), os.path.join(TMP, name + ".pdb")))
        print(f"served on one {model} server:", flush=True)
        problems += served("af3", server, jobs, TMP)
    for p in problems:
        print(f"{'served':22s} FAILED: {p}", flush=True)
    print(f"{'served':22s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def batch_arm():
    """The cases again as one --batch a model (served.py batched), each held to its own cold fold above."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import batch_arm as arm
    return arm("af3", [(c[0], [f"--model={c[1]}", *c[2], *c[3]], os.path.join(TMP, c[0] + ".pdb")) for c in cases()], TMP)


def run_defaults_rows():
    """--defaults (cpp/featurise/run_defaults.h) has a row for every model cf-af3 fetches (fetch.h's list, through
    tables.inc's aliases): a model without one is refused by --defaults, which a user reads as a broken flag."""
    feat = os.path.join(REPO, "cpp", "featurise")
    fetch = open(os.path.join(feat, "fetch.h")).read()
    models = re.findall(r'"([^"]+)"', re.search(r'static const std::vector<std::string> m = \{([^}]*)\}', fetch).group(1))
    aliases = dict(re.findall(r'\{"([^"]+)", "([^"]+)"\}', re.search(r"familyAliases\(\).*", open(os.path.join(feat, "tables.inc")).read()).group(0)))
    rows = set(re.findall(r'\{"([^"]+)", \{\d+, \d+, \d+(?:, \w+)?\}\}', open(os.path.join(feat, "run_defaults.h")).read()))
    missing = [m for m in models if aliases.get(m, m) not in rows]
    return None if not missing else "no --defaults row for " + ", ".join(missing)


def main():
    write = "--write" in sys.argv
    selection = [a for a in sys.argv[1:] if a == "--only" or a.startswith("--only=")]
    if len(selection) > 1 or "--only" in selection:
        sys.exit("use one --only=<name>[,<name>...]")
    only = selection[0].split("=", 1)[1].split(",") if selection else None
    folds = cases()
    if only:
        valid = {"defaults", "served", "batch"} | {key for case in folds for key in case[:2]}
        for name in only:
            if name not in valid:
                sys.exit(f"unknown --only selection {name!r}. Choose from {', '.join(sorted(valid))}")
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    failed = 0
    for case in folds:
        name, model, inputs, fold, ref = case[:5]
        codes = case[5] if len(case) > 5 else None
        if only and model not in only and name not in only:
            continue
        got = run(name, model, inputs, fold, ref, codes)
        want = base.get(name)
        verdict = "recorded" if write else "NEW (no baseline)"
        if "error" in got:
            verdict, failed = "FAILED: " + got["error"], failed + 1
        elif want and not write:
            ok = abs(got["plddt"] - want["plddt"]) <= TOL_PLDDT
            # Compare the absolute pTM change at the four decimals printed by the binary.
            ok = ok and round(abs(float(got["ptm"]) - float(want["ptm"])), 4) <= TOL_PTM
            if want.get("rmsd") is not None: ok = ok and got["rmsd"] is not None and abs(got["rmsd"] - want["rmsd"]) <= TOL_RMSD
            for cls in ("ligand", "nucleic"):     # bond rms may move 0.01 A
                if cls in want: ok = ok and cls in got and abs(got[cls] - want[cls]) <= 0.01
            for key, tol in (("affinity", TOL_AFFINITY), ("binder", TOL_BINDER)):
                if key in want: ok = ok and key in got and abs(got[key] - want[key]) <= tol
            verdict = ("ok" if ok else "MOVED") + f" (baseline {json.dumps(want)})"
            failed += not ok
        if write and "error" not in got:
            base[name] = {k: got[k] for k in ("rmsd", "plddt", "ptm", "ligand", "nucleic", "affinity", "binder") if k in got}
        extra = "".join(f"{cls} {got[cls]:.3f}  " for cls in ("ligand", "nucleic") if cls in got)
        if "affinity" in got: extra += f"log10 IC50 {got['affinity']:.4f}  p {got['binder']:.4f}  "
        rmsd = f"RMSD {got['rmsd']:.3f} A  " if got.get("rmsd") is not None else "RMSD   -      "
        ms = f"{got['ms']:7.1f} ms  " if got.get("ms") is not None else "   -    ms  "
        line = (f"{name:22s} " + (f"{rmsd}pLDDT {got['plddt']:6.2f}  pTM {got['ptm']:>6s}  {extra}"
                                   f"{ms}" if "error" not in got else "") + verdict)
        print(line, flush=True)
    if not only or "defaults" in only:
        problem = run_defaults_rows()
        print(f"{'--defaults rows':22s} " + ("ok" if problem is None else "FAILED: " + problem), flush=True)
        failed += problem is not None
    if not only or "served" in only:
        os.makedirs(TMP, exist_ok=True)
        problem = served_seeds()
        print(f"{'served seeds':22s} " + ("ok" if problem is None else "FAILED: " + problem), flush=True)
        failed += problem is not None
        problem = command_seeds()
        print(f"{'command seeds':22s} " + ("ok" if problem is None else "FAILED: " + problem), flush=True)
        failed += problem is not None
    if not only or "served" in only:
        failed += served_arm()
    if not only or "batch" in only:
        failed += batch_arm()
    if write:
        if failed:
            print(f"not writing {BASELINE} ({failed} case(s) failed)")
        else:
            json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True, allow_nan=False)
            print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
