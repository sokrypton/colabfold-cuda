"""Score a run (run.py) with FoldBench's own evaluation: its evaluate.py, with one later correction of FoldBench's
(foldbench_eval.py: each interface gets its own DockQ) (OpenStructure 2.8 and DockQ v2 on
every sample against the ground truth) and task_score_summary.py (the highest-ranked available result, with success rate for an
interface - DockQ >= 0.23, or ligand RMSD < 2 A with lDDT-PLI > 0.8 - and mean lDDT for a monomer).

    <venv with biotite>/python bench/foldbench/score.py --run=<dir> --foldbench=<FoldBench clone> --truth=<ground truth dir>
           --ost=<the FoldBench conda env's bin>

Each sample is first given FoldBench's postprocessing (algorithms/Protenix/postprocess.py: occupancy 1, B-factor 0, an
entity table of polymer and non-polymer), as every model on its leaderboard was. Writes <run>/eval/ (FoldBench's
layout, the run as one algorithm), <run>/summary.csv, and <run>/coverage.csv: per task, how many of the subset's
interfaces or chains have a score in the target's top sample, and how many of the rest FoldBench cannot score
even with the crystal as the prediction (its evaluate.py run on the crystal in <run>/eval-self/). FoldBench's
summary can rank after dropping missing metrics. Coverage always ranks first, breaking ties by seed then sample. The
crystal stands in as an AF3-family model would write it: its selenomethionines (MSE) as methionine (MET), the residue
every such model writes there (AlphaFold 3's and Protenix's featurisers both convert it) - OpenStructure's ligand scorer
fails on the mismatch (8ork), so no AF3-family prediction can be scored on such an interface.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile

import biotite.structure.io.pdbx as pdbx

from foldbench_eval import LOOKUP, PENDING, top_rows, top_samples

TASKS = ["interface_protein_protein", "interface_antibody_antigen", "interface_protein_ligand", "interface_protein_peptide",
         "interface_protein_dna", "interface_protein_rna", "monomer_protein", "monomer_dna", "monomer_rna"]
DOCKQ_TASKS = ("interface_protein_dna", "interface_protein_rna")
NAME = "run"


def postprocess(src, dst):
    """FoldBench's PostProcess.process_file, as it is."""
    cif = pdbx.CIFFile.read(src)
    block = cif.block
    site = block.get("atom_site")
    n = len(site["group_PDB"])
    site["occupancy"] = pdbx.CIFColumn(pdbx.CIFData(["1"] * n))
    site["B_iso_or_equiv"] = pdbx.CIFColumn(pdbx.CIFData(["0"] * n))
    kind = {}
    for entity, group in zip(site["label_entity_id"].as_array().tolist(), site["group_PDB"].as_array().tolist()):
        if entity not in kind:
            kind[entity] = ("polymer" if group == "ATOM" else "non-polymer", group)
        elif kind[entity][1] != group:
            kind[entity] = ("polymer", group)
    block["entity"] = pdbx.CIFCategory({"id": list(kind), "type": [kind[k][0] for k in kind]})
    cif.write(dst)


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--foldbench", required=True)
ap.add_argument("--truth", required=True)
ap.add_argument("--ost", required=True, help="the bin/ of FoldBench's conda environment (ost, its python)")
args = ap.parse_args()
run, fb = os.path.abspath(args.run), os.path.abspath(args.foldbench)
ev = os.path.join(run, "eval")
post = os.path.join(ev, "post")
os.makedirs(post, exist_ok=True)
os.makedirs(os.path.join(ev, NAME), exist_ok=True)

# A failed fold may already have written its ranking table. Archives can lack status rows or keep only samples.
status_path = os.path.join(run, "status.csv")
failed = set()
if os.path.exists(status_path):
    for r in csv.DictReader(open(status_path)):
        t = r["pdb_id"]
        out = os.path.join(run, "pred", t, f"{t}.cif")
        empty = os.path.exists(out) and (not os.path.isfile(out) or os.path.getsize(out) == 0)
        if r["exit"] != "0" or empty:
            failed.add(t)
targets = sorted(set(os.listdir(os.path.join(run, "pred"))) - failed)
refs = []
for pdb_id in targets:
    d = os.path.join(run, "pred", pdb_id)
    ranks = os.path.join(d, f"{pdb_id}_ranking_scores.csv")
    if not os.path.exists(ranks):
        continue                                   # (not folded: counted as unscored)
    rows = list(csv.DictReader(open(ranks)))
    several = len({r["seed"] for r in rows}) > 1
    for r in rows:
        name = f"{pdb_id}_seed{r['seed']}_sample{r['sample']}.cif" if several else f"{pdb_id}_sample{r['sample']}.cif"
        dst = os.path.join(post, f"{pdb_id}_seed{r['seed']}_sample{r['sample']}.cif")
        if not os.path.exists(dst):
            postprocess(os.path.join(d, name), dst)
        refs.append({"pdb_id": pdb_id, "seed": r["seed"], "sample": r["sample"], "ranking_score": r["ranking_score"],
                     "prediction_path": dst})
# Missing markers identify old runs. A failed rescore must remain distinguishable
# from an old run even if it stops between rewriting the ranking and the scores.
lookup = os.path.join(ev, "lookup.txt")
with open(lookup, "w") as f:
    f.write(PENDING + "\n")
with open(os.path.join(ev, NAME, "prediction_reference.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
    w.writeheader()
    w.writerows(refs)

# the run's targets: FoldBench's task files cut to the subset the run was given (run.json), so an unfolded target stays
subset = set(open(json.load(open(os.path.join(run, "run.json")))["subset"]).read().split())
tdir = os.path.join(ev, "targets")
os.makedirs(tdir, exist_ok=True)
present = []
for task in TASKS:
    rows = list(csv.DictReader(open(os.path.join(fb, "targets", f"{task}.csv"))))
    keep = [r for r in rows if r["pdb_id"] in subset]
    if not keep:
        continue
    present.append(task)
    with open(os.path.join(tdir, f"{task}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep)

if not present:
    sys.exit("no task has a scored target")
env = {**os.environ, "PATH": args.ost + os.pathsep + os.environ["PATH"]}
py = os.path.join(args.ost, "python")
r = subprocess.run([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "foldbench_eval.py"), "--targets_dir", tdir, "--evaluation_dir", ev, "--algorithm_name", NAME,
                    "--ground_truth_dir", os.path.abspath(args.truth), "--targets", *present],
                   cwd=fb, env=env, capture_output=True, text=True)
open(os.path.join(ev, "evaluate.log"), "w").write(r.stdout + r.stderr)
if r.returncode:
    sys.exit(f"evaluate.py failed (exit {r.returncode}): see {ev}/evaluate.log")

# coverage: each task's interfaces (or chains) with a score at their top-ranked sample, of those the subset asks for
def as_predicted(src, dst):
    """The crystal src as an AF3-family model writes it, to dst: MSE as MET (Se as the S of SD), so the self-check asks
    whether a perfect prediction in the model's own residues could be scored. False when src has no MSE (use src)."""
    cif = pdbx.CIFFile.read(src)
    a = cif.block["atom_site"]
    comp = a["label_comp_id"].as_array()
    mse = comp == "MSE"
    if not mse.any():
        return False
    def put(col, fn):
        if col in a:
            v = a[col].as_array().astype(object)
            v[mse] = [fn(x) for x in v[mse]]
            a[col] = pdbx.CIFColumn(pdbx.CIFData(v.astype(str)))
    put("label_comp_id", lambda x: "MET")
    put("auth_comp_id", lambda x: "MET")
    put("group_PDB", lambda x: "ATOM")
    put("label_atom_id", lambda x: "SD" if x == "SE" else x)
    put("auth_atom_id", lambda x: "SD" if x == "SE" else x)
    put("type_symbol", lambda x: "S" if x.upper() == "SE" else x)
    if "entity_poly_seq" in cif.block:
        e = cif.block["entity_poly_seq"]
        v = e["mon_id"].as_array().astype(object)
        v[v == "MSE"] = "MET"
        e["mon_id"] = pdbx.CIFColumn(pdbx.CIFData(v.astype(str)))
    cif.write(dst)
    return True


def key(x):
    return (x["pdb_id"], x.get("interface_chain_id_1", x.get("native_chain_id_1", x.get("chain_id", ""))),
            x.get("interface_chain_id_2", x.get("native_chain_id_2", x.get("chain_id", ""))))


def raw_table(evdir, task):
    tool = "dockqv2" if task in DOCKQ_TASKS else "ost"
    return os.path.join(evdir, NAME, "raw", f"{task}_{tool}.csv")


def raw_rows(path):
    if not os.path.isfile(path):
        return
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        if "pdb_id" in (rows.fieldnames or []):
            yield from rows


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def chosen(evdir):
    with open(os.path.join(evdir, NAME, "prediction_reference.csv"), newline="") as f:
        best, _ = top_samples(csv.DictReader(f))
    return best


def scored_in(evdir, task, best=None):
    """The scored keys for the selected samples, or any sample for the upstream summary."""
    rows = raw_rows(raw_table(evdir, task))
    if best is not None:
        rows = top_rows(rows, best)
    if task == "interface_protein_ligand":
        # FoldBench writes lddt-pli. Both measurements must come from the same sample.
        return {key(x) for x in rows if finite(x.get("rmsd")) and finite(x.get("lddt-pli", x.get("lddt_pli")))}
    metric = "dockq_score" if task.startswith("interface") else "lddt"
    return {key(x) for x in rows if finite(x.get(metric))}


want = {t: {key(x) for x in csv.DictReader(open(os.path.join(tdir, f"{t}.csv")))} for t in present}
best = chosen(ev)
scored = {t: want[t] & scored_in(ev, t, best) for t in present}

# FoldBench cannot summarize an empty table. For DNA and RNA it also reads lDDT from OST before DockQ v2.
summed = []
for t in present:
    # FoldBench drops missing metrics before ranking. Keep its task list independent of coverage.
    if not scored[t] and not (want[t] & scored_in(ev, t)):
        continue
    if t in DOCKQ_TASKS:
        ost = os.path.join(ev, NAME, "raw", f"{t}_ost.csv")
        if not any(x.get("lddt") is not None and key(x) in want[t] for x in raw_rows(ost)):
            continue
    summed.append(t)
if not summed:
    sys.exit("no task has a scored target")
r = subprocess.run([py, "task_score_summary.py", "--evaluation_dir", ev, "--target_dir", tdir,
                    "--output_path", os.path.join(run, "summary.csv"), "--algorithm_names", NAME,
                    "--targets", *summed, "--metric_type", "rank"], cwd=fb, env=env, capture_output=True, text=True)
open(os.path.join(ev, "summary.log"), "w").write(r.stdout + r.stderr)
if r.returncode:
    sys.exit(f"task_score_summary.py failed (exit {r.returncode}): see {ev}/summary.log")

# an unscored one FoldBench cannot score even with the crystal as the prediction (7uyn's modified DNA: DockQ v2 fails on
# the crystal against itself; 8ork's selenomethionines, which every AF3-family model writes as MET) is no model's
# failure: the crystal, as such a model would write it (as_predicted), through the same evaluate.py, says which
missing = {t: want[t] - scored[t] for t in present if want[t] - scored[t]}
unscorable = {t: set() for t in present}
if missing:
    selfev = os.path.join(run, "eval-self")
    os.makedirs(os.path.join(selfev, NAME), exist_ok=True)
    os.makedirs(os.path.join(selfev, "targets"), exist_ok=True)
    pdbs = sorted({k[0] for ks in missing.values() for k in ks})
    os.makedirs(os.path.join(selfev, "crystal"), exist_ok=True)
    def stand_in(p):
        src = os.path.join(os.path.abspath(args.truth), f"{p}.cif")
        dst = os.path.join(selfev, "crystal", f"{p}.cif")
        return dst if as_predicted(src, dst) else src
    with open(os.path.join(selfev, NAME, "prediction_reference.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
        w.writeheader()
        w.writerows({"pdb_id": p, "seed": 0, "sample": 0, "ranking_score": 1, "prediction_path": stand_in(p)} for p in pdbs)
    self_best = chosen(selfev)
    for t in missing:
        rows = [x for x in csv.DictReader(open(os.path.join(tdir, f"{t}.csv"))) if key(x) in missing[t]]
        with open(os.path.join(selfev, "targets", f"{t}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # A table left by an earlier self-check cannot confirm that this one ran.
    expected = [raw_table(selfev, t) for t in missing]
    for path in expected:
        if os.path.isfile(path):
            os.remove(path)
    r = subprocess.run([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "foldbench_eval.py"), "--targets_dir", os.path.join(selfev, "targets"), "--evaluation_dir", selfev,
                        "--algorithm_name", NAME, "--ground_truth_dir", os.path.abspath(args.truth),
                        "--targets", *missing], cwd=fb, env=env, capture_output=True, text=True)
    open(os.path.join(selfev, "evaluate.log"), "w").write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"self evaluate.py failed (exit {r.returncode}): see {selfev}/evaluate.log")
    for path in expected:
        if not os.path.isfile(path):
            sys.exit(f"self evaluate.py did not write {path}: see {selfev}/evaluate.log")
    for t in missing:
        unscorable[t] = missing[t] - scored_in(selfev, t, self_best)

cov = [{"task": t, "asked": len(want[t]), "scored": len(scored[t]), "unscorable": len(unscorable[t]),
        "unscorable_ids": " ".join(sorted({f"{k[0]}:{k[1]}-{k[2]}" for k in unscorable[t]}))} for t in present]
with open(os.path.join(run, "coverage.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cov[0]))
    w.writeheader()
    w.writerows(cov)
with tempfile.TemporaryDirectory(dir=ev) as tmp:
    done = os.path.join(tmp, "lookup.txt")
    with open(done, "w") as f:
        f.write(LOOKUP + "\n")
    os.replace(done, lookup)
print(open(os.path.join(run, "summary.csv")).read())
for c in cov:
    print(f"{c['task']:28s} scored {c['scored']} of {c['asked']}"
          + (f"  ({c['unscorable']} unscorable, even the crystal as an AF3-family model writes it: {c['unscorable_ids']})" if c["unscorable"] else ""))
