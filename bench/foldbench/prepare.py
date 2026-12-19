"""FoldBench's inputs, rebuilt: one AlphaFold 3 job a target, made from its ground-truth mmCIF by AlphaFold 3's own
Input.from_mmcif, in the form FoldBench's published inputs take (examples/alphafold3_inputs.json: JSON version 2,
every copy of an entity in one entry). Checked against all four published examples, which it reproduces exactly.

    <alphafold3 venv>/python bench/foldbench/prepare.py --foldbench=<FoldBench clone> --truth=<ground_truth dir> --out=<dir>

Writes <out>/jobs/<pdb_id>.json (no alignments: msa.py adds them) and <out>/manifest.csv, a row a target: its tasks
(the FoldBench target files that name it), its token and chain counts, and what it holds.
"""
import argparse
import csv
import glob
import json
import os
import sys

from alphafold3 import structure
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components

SEEDS = ["42", "66", "101", "2024", "8888"]      # FoldBench's five (every published input carries them)


def foldbench_form(job):
    """The current AF3's from_mmcif in FoldBench's form: JSON version 2, every copy of an entity in one entry (the
    current AF3 joins only adjacent copies). A null bondedAtomPairs is left out, as FoldBench's inputs leave it."""
    merged, at = [], {}
    for entry in job["sequences"]:
        (kind, body), = entry.items()
        key = (kind, json.dumps({k: v for k, v in body.items() if k != "id"}, sort_keys=True))
        ids = body["id"] if isinstance(body["id"], list) else [body["id"]]
        if key in at:
            have = merged[at[key]][kind]
            have["id"] = (have["id"] if isinstance(have["id"], list) else [have["id"]]) + ids
        else:
            at[key] = len(merged)
            merged.append({kind: dict(body)})
    out = {**job, "version": 2, "sequences": merged, "modelSeeds": SEEDS}
    if out.get("bondedAtomPairs") is None:
        out.pop("bondedAtomPairs", None)
    return out


def upper_ids(cif):
    """The mmCIF with every chain the default bioassembly makes named by upper-case letters alone, which AF3's input
    requires: 131 FoldBench assemblies name a symmetry copy "A-2". Each such chain takes the next free name (AF3's
    order: A..Z, AA, BA, ...); the others keep theirs. The model's chain names do not matter to the score - OpenStructure
    maps the model's chains onto the reference's. None when every name is already one."""
    struc = structure.from_mmcif(cif, fix_mse_residues=True, fix_arginines=True, fix_unknown_dna=True,
                                 include_water=False, include_other=False, include_bonds=True)
    struc = struc.generate_bioassembly(None)
    ids = list(struc.group_by_chain.chain_id)
    if all(i.isalpha() and i.isupper() for i in ids):
        return None
    taken = {i for i in ids if i.isalpha() and i.isupper()}
    def name(n):
        s = ""
        while True:
            s += chr(ord("A") + n % 26)
            n = n // 26 - 1
            if n < 0:
                return s
    rename, n = {}, 0
    for i in ids:
        if i in taken:
            continue
        while name(n) in taken:
            n += 1
        rename[i] = name(n)
        taken.add(name(n))
    return struc.rename_chain_ids(rename).to_mmcif()


def describe(job):
    """Token and chain counts: a residue or nucleotide a token, a ligand's every heavy atom one (AF3's tokenisation;
    the atom count from the CCD)."""
    d = {"protein_chains": 0, "rna_chains": 0, "dna_chains": 0, "ligand_copies": 0, "residues": 0,
         "longest_chain": 0, "ligand_atoms": 0, "modified": 0}
    for entry in job["sequences"]:
        (kind, body), = entry.items()
        n = len(body["id"]) if isinstance(body["id"], list) else 1
        if kind in ("protein", "rna", "dna"):
            d[f"{kind}_chains"] += n
            L = len(body["sequence"])
            d["residues"] += n * L
            d["longest_chain"] = max(d["longest_chain"], L)
            d["modified"] += n * len(body.get("modifications") or [])
        else:
            d["ligand_copies"] += n
            for code in body.get("ccdCodes") or []:
                comp = CCD.get(code)
                heavy = sum(1 for t in comp["_chem_comp_atom.type_symbol"] if t != "H") if comp else 0
                d["ligand_atoms"] += n * heavy
    d["tokens"] = d["residues"] + d["ligand_atoms"]
    return d


ap = argparse.ArgumentParser()
ap.add_argument("--foldbench", required=True, help="a FoldBench clone (its targets/)")
ap.add_argument("--truth", required=True, help="the ground-truth mmCIF directory (FoldBench's referenced CIFs)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
CCD = chemical_components.Ccd()
os.makedirs(os.path.join(args.out, "jobs"), exist_ok=True)

tasks = {}
for path in sorted(glob.glob(os.path.join(args.foldbench, "targets", "*.csv"))):
    task = os.path.basename(path)[:-4]
    for row in csv.DictReader(open(path)):
        tasks.setdefault(row["pdb_id"], set()).add(task)

rows, failed = [], []
for i, pdb_id in enumerate(sorted(tasks)):
    cif = os.path.join(args.truth, f"{pdb_id}.cif")
    try:
        text = open(cif).read()
        try:
            parsed = folding_input.Input.from_mmcif(text, CCD)
        except ValueError as e:
            if "IDs must be upper case letters" not in str(e):
                raise
            parsed = folding_input.Input.from_mmcif(upper_ids(text), CCD)
        job = foldbench_form(json.loads(parsed.to_json()))
    except Exception as e:      # (reported, not fatal: one structure AF3 cannot read must not stop the other 1,500)
        failed.append((pdb_id, f"{type(e).__name__}: {e}"))
        continue
    job["name"] = pdb_id
    json.dump(job, open(os.path.join(args.out, "jobs", f"{pdb_id}.json"), "w"), indent=1)
    rows.append({"pdb_id": pdb_id, "tasks": " ".join(sorted(tasks[pdb_id])), **describe(job),
                 "bonded_pairs": len(job.get("bondedAtomPairs") or [])})
    if (i + 1) % 100 == 0:
        print(f"{i + 1} / {len(tasks)}", flush=True)

with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} jobs written, {len(failed)} failed")
for pdb_id, why in failed:
    print(f"  FAILED {pdb_id}: {why[:200]}")
