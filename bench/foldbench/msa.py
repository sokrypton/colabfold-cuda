"""The subset's inputs as folded: each job with its protein chains' alignments inline, searched ONCE on the ColabFold
MMseqs2 server (cpp's msa-search: unpaired a distinct chain, paired across them) and kept, so every branch and card
folds the same input. SENDS THE PROTEIN SEQUENCES TO api.colabfold.com (or --msa-server=<url>); the targets are
public PDB entries. One target at a time, to be gentle on a shared server.

    python3 bench/foldbench/msa.py --data=<dir> --subset=<subset.txt> --msa-search=<cpp/featurise/msa-search>

Reads <data>/jobs/<pdb_id>.json, writes <data>/inputs/<pdb_id>.json. A target already written is skipped, and a search
already answered is kept by msa-search itself (<data>/msa/<pdb_id>.json.searches/), so an interrupted run resumes.
No templates: a search now would find the deposited targets themselves (FoldBench's cutoff is 2023-01-13).
Nucleic-acid chains get no alignment (the server searches proteins).
"""
import argparse
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--subset", required=True)
ap.add_argument("--msa-search", required=True)
ap.add_argument("--msa-server", default="")
args = ap.parse_args()

os.makedirs(os.path.join(args.data, "msa"), exist_ok=True)
os.makedirs(os.path.join(args.data, "inputs"), exist_ok=True)
targets = [t for t in open(args.subset).read().split() if t]
failed = []
for n, pdb_id in enumerate(targets, 1):
    out = os.path.join(args.data, "inputs", f"{pdb_id}.json")
    if os.path.exists(out):
        continue
    job = json.load(open(os.path.join(args.data, "jobs", f"{pdb_id}.json")))
    proteins = [e["protein"] for e in job["sequences"] if "protein" in e]
    if proteins:
        found = os.path.join(args.data, "msa", f"{pdb_id}.json")
        if not os.path.exists(found):
            t0 = time.time()
            cmd = [args.msa_search, found, "--sequence=" + ":".join(p["sequence"] for p in proteins), f"--name={pdb_id}"]
            if args.msa_server:
                cmd.append(f"--msa-server={args.msa_server}")
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                failed.append((pdb_id, r.stderr.strip().splitlines()[-1:] or ["?"]))
                print(f"[{n}/{len(targets)}] {pdb_id}: search FAILED: {failed[-1][1][0][:200]}", flush=True)
                continue
            print(f"[{n}/{len(targets)}] {pdb_id}: {len(proteins)} protein entities searched in {time.time() - t0:.0f} s", flush=True)
        by_seq = {e["protein"]["sequence"]: e["protein"] for e in json.load(open(found))["sequences"]}
        for p in proteins:
            got = by_seq[p["sequence"].upper()]
            p["unpairedMsa"], p["pairedMsa"], p["templates"] = got["unpairedMsa"], got["pairedMsa"], []
    json.dump(job, open(out + ".part", "w"))
    os.replace(out + ".part", out)
print(f"{len(targets) - len(failed)} of {len(targets)} inputs ready" + (f"; {len(failed)} failed:" if failed else ""))
for pdb_id, why in failed:
    print(f"  {pdb_id}: {why[0][:300]}")
sys.exit(1 if failed else 0)
