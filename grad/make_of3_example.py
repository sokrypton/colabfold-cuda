#!/usr/bin/env python3
"""A training example for grad/train-of3 from a deposited structure: the AF3 job its chains are, the truth its
atoms are, and the featurised input the trainer reads.

    ~/venv/bin/python grad/make_of3_example.py <entry.cif> <out dir> --family=openbind0 [--a3m-dir=<dir>] [--search]

Writes <out dir>/job.json, <out dir>/truth.txt and <out dir>/input/ (cpp/featurise/af3-featurise's output), and
<out dir>/example.txt - the trainer's lines, `input truth [resolution=X] perms=... set=... preferred=... weight=...`: one
a chain and one an interface (chains within 5 A), weighted as AF3 SI 2.5.1 weighs them (--whole: one line, none preferred).

The job: the first model's chains by label_asym_id, waters and hydrogens left out. A polymer is its entity's FULL
sequence (_entity_poly_seq, so an unresolved residue is in the job and masked in the truth, as OpenFold3 trains), a
modified residue its parent's letter with the component as a modification; every other chain a ligand of its
components in order. The chain ids in the job are A, B, ... in that order.

The truth: one line an atom, `chain residue name x y z b` - chain the job's chain index from 1 (the batch's asymId),
residue the label_seq_id (a polymer) or the component's place in its ligand chain from 1 - the first altloc, and only
atoms with occupancy above zero (OpenFold3's resolved mask); b the deposited B-factor (Boltz-2's B-factor head trains on it).

The covalent bonds: _struct_conn's covale*, disulf and modres (no metalc) between atoms the truth keeps, the asymmetric
inter-chain ones dropped (AF3 SI 5.1) - those with a ligand side into the job's bondedAtomPairs (the input's token
bonds), and a non-ion ligand's to a polymer into <out dir>/bonds.txt, `chain residue name chain residue name` in the
truth's keys (Protenix's bond loss, grad/pxloss.h; `bonds=` on the example line). For protenix2 and mol1 the other
explicit inter-component links between retained atoms are recorded as `#perm` comments for symmetry alone, including
links excluded from the input and loss by the asymmetry filter.

--distillation=monomer|rna|afdb: the file is a PREDICTED model of one chain (an mmCIF or a PDB file) - one whole line
of that set, no resolution, the truth's B-factor column the model's own - its pLDDT, which RF3 masks its monomer
distillation by (below 70 unresolved) and Boltz-2's B-factor head never reads (recipe_boltz2.h zeroes a predicted set's).

--family=rosettafold3 adds featuriser= to the lines: <out dir>/featurise.args, the featuriser's arguments that made
input/ (a search's alignment read back with --searched=), checked here to make the input again - train-rf3 re-featurises
an entry per draw to atomise residues at random. --mirror (rosettafold3) adds mirror=: <out dir>/mirror/, the entry's
mirror image as RF3's RandomlyMirrorInputs makes one - the truth through z, each amino acid its D form (CCD; glycine
itself), any other residue or ligand of 3 atoms or more its mirror image (its CCD entry with z negated and R/S swapped,
named MIR0, MIR1, ... in mirror/components.cif) - with its own input, truth, conformers (negated, under the mirror's
codes) and featuriser; none for an entry with a nucleic acid, which RF3 never mirrors. Then, for rosettafold3, run
grad/rf3_chirals.py (~/venv_rf3: atomworks) on <out dir> and on <out dir>/mirror for chirals=.

Without --a3m-dir or --search every chain folds from its own sequence (an empty alignment); --a3m-dir=<dir> reads
<dir>/<label_asym_id>.a3m for a protein or RNA chain where one exists, and <label_asym_id>.uniprot.a3m beside a protein
chain's as its UniProt hits, paired across chains by species; --search lets the featuriser run its MMseqs2 search (alignments and template hits).
"""
import argparse
import datetime
import json
import math
import os
import re
import string
import subprocess
import sys

import gemmi
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def earliest_release_date(values):
    valid = []
    for v in values:
        s = str(v).strip().strip("'\"")
        if not _ISO_DATE_RE.match(s):
            continue
        try:
            datetime.date.fromisoformat(s)
        except ValueError:
            continue
        valid.append(s)
    return min(valid) if valid else None


def chain_ids():
    for c in string.ascii_uppercase:
        yield c
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            yield a + b


def ccd_blocks(path, codes):
    """the CCD's data blocks for `codes` (a scan for each `data_X` line rather than a parse of 50,000 components)"""
    text = open(path).read()
    out = {}
    for code in codes:
        m = re.search(r"^data_" + re.escape(code) + r"\s*$", text, re.M)
        if not m: continue
        end = text.find("\ndata_", m.end())
        out[code] = gemmi.cif.read_string(text[m.start(): end if end >= 0 else len(text)]).sole_block()
    return out


def symmetry_permutations(block, max_permutations=1000, elements_only=False):
    """OpenFold3's conformer permutations (core/data/primitives/structure/conformer.py get_cropped_permutations): RDKit's
    GetSubstructMatches of the component against itself, uniquify off, chirality ignored, at most 1000 - over its heavy
    atoms as the CCD gives them (elements, charges, bond orders, aromaticity). Each permutation as atom names: perm[i]
    the name atom i maps to. None when only the identity."""
    atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge", "pdbx_aromatic_flag"])
    bonds = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"])
    names, idx = [], {}
    mol = Chem.RWMol()
    for row in atoms:
        el = row[1].strip().capitalize()
        if el in ("H", "D"): continue
        a = Chem.Atom(el if el != "X" else "C")
        try: a.SetFormalCharge(int(row[2]))
        except ValueError: pass
        a.SetIsAromatic(row[3] == "Y")
        idx[row[0].strip('"')] = mol.AddAtom(a); names.append(row[0].strip('"'))
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for row in bonds if bonds else []:
        a, b = row[0].strip('"'), row[1].strip('"')
        if a not in idx or b not in idx: continue
        bt = Chem.BondType.AROMATIC if row[3] == "Y" else order.get(row[2].upper(), Chem.BondType.SINGLE)
        mol.AddBond(idx[a], idx[b], bt)
        if bt == Chem.BondType.AROMATIC: mol.GetBondBetweenAtoms(idx[a], idx[b]).SetIsAromatic(True)
    if elements_only:   # (RF3's rule: no charges or bond orders, so a carboxylate's two oxygens swap)
        for a in mol.GetAtoms(): a.SetFormalCharge(0); a.SetIsAromatic(False)
        for b in mol.GetBonds(): b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in mol.GetAtoms(): a.SetIsotope(a.GetDegree())   # (only prunes the search, which a tungstate cluster would stall)
    m = mol.GetMol()
    try: m.UpdatePropertyCache(strict=False)
    except Exception: pass
    perms = m.GetSubstructMatches(m, uniquify=False, maxMatches=max_permutations, useChirality=False)
    perms = [p for p in perms if list(p) != list(range(len(names)))]
    if not perms: return None
    return [names] + [[names[j] for j in p] for p in perms]


def align_pairs(q, t):
    """a semi-global affine-gap alignment of q onto t (match +2, mismatch -1, gap open -5, extend -1, end gaps free):
    the aligned (q index, t index) pairs - a template's residue mapping"""
    n, m = len(q), len(t)
    NEG = -1e9
    M = [[NEG] * (m + 1) for _ in range(n + 1)]; X = [[NEG] * (m + 1) for _ in range(n + 1)]; Y = [[NEG] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): M[i][0] = 0
    for j in range(m + 1): M[0][j] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            M[i][j] = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]) + (2 if q[i - 1] == t[j - 1] else -1)
            X[i][j] = max(M[i - 1][j] - 5, X[i - 1][j] - 1)
            Y[i][j] = max(M[i][j - 1] - 5, Y[i][j - 1] - 1)
    # (free trailing gaps: start the traceback at the best cell of the last row or column)
    best, bi, bj = NEG, n, m
    for j in range(m + 1):
        v = max(M[n][j], X[n][j], Y[n][j])
        if v > best: best, bi, bj = v, n, j
    for i in range(n + 1):
        v = max(M[i][m], X[i][m], Y[i][m])
        if v > best: best, bi, bj = v, i, m
    i, j = bi, bj
    state = max((M[i][j], 0), (X[i][j], 1), (Y[i][j], 2))[1]
    pairs = []
    while i > 0 and j > 0:
        if state == 0:
            pairs.append((i - 1, j - 1))
            prev = M[i][j] - (2 if q[i - 1] == t[j - 1] else -1)
            state = 0 if M[i - 1][j - 1] == prev else 1 if X[i - 1][j - 1] == prev else 2
            i -= 1; j -= 1
        elif state == 1:
            state = 0 if X[i][j] == M[i - 1][j] - 5 else 1
            i -= 1
        else:
            state = 0 if Y[i][j] == M[i][j - 1] - 5 else 2
            j -= 1
    return pairs[::-1]


def rcsb_templates(seq, before, exclude, raw, rows=4):
    """AF3 SI 2.4's training templates for one protein chain: RCSB's sequence search (MMseqs2, e-value 0.1) over
    entries released before `before` (the target's release less 60 days), the target itself excluded; each hit as
    the job's own template - its chain alone as an mmCIF, and the alignment's residue mapping"""
    import urllib.request, gzip
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "sequence", "parameters": {"evalue_cutoff": 0.1, "identity_cutoff": 0.0,
                                                                     "sequence_type": "protein", "value": seq}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date",
                                                               "operator": "less", "value": before}}]},
        "return_type": "polymer_instance",
        "request_options": {"paginate": {"start": 0, "rows": 4 * rows}, "scoring_strategy": "sequence"}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r: body = r.read()
    except Exception as e:
        print(f"template search: {e} - no templates for this chain"); return []
    hits = [h["identifier"] for h in (json.loads(body).get("result_set") or []) if body] if body else []
    out = []
    for ident in hits:
        pdb, asym = ident.split(".")
        if pdb.upper() == exclude.upper(): continue
        path = os.path.join(raw, f"{pdb.lower()}.cif")
        if not os.path.exists(path):
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz", timeout=120) as r:
                open(path, "wb").write(gzip.decompress(r.read()))
        st = gemmi.read_structure(path); st.setup_entities(); st.remove_hydrogens(); st.remove_waters()
        st.remove_ligands_and_waters()
        sub = next((sc for ch in st[0] for sc in ch.subchains() if sc.subchain_id() == asym), None)
        ent = st.get_entity_of(sub) if sub is not None else None
        if sub is None or ent is None or ent.polymer_type != gemmi.PolymerType.PeptideL: continue
        tseq = gemmi.one_letter_code([m.split(",")[0] for m in ent.full_sequence]).upper()
        pairs = align_pairs(seq, tseq)
        if len(pairs) < 10: continue
        # the one chain alone, its entity's sequence kept (the mapping indexes it)
        keep = gemmi.Structure(); keep.cell = st.cell; keep.spacegroup_hm = st.spacegroup_hm
        model = gemmi.Model("1"); chain = gemmi.Chain("A")
        for res in sub: chain.add_residue(res)
        model.add_chain(chain); keep.add_model(model)
        e2 = gemmi.Entity("1"); e2.entity_type = gemmi.EntityType.Polymer; e2.polymer_type = ent.polymer_type
        e2.full_sequence = list(ent.full_sequence); e2.subchains = ["A"]; keep.entities.append(e2)
        for res in keep[0]["A"]: res.subchain = "A"; res.entity_id = "1"
        keep.setup_entities()
        out.append({"mmcif": keep.make_mmcif_document().as_string(),
                    "queryIndices": [p_[0] for p_ in pairs], "templateIndices": [p_[1] for p_ in pairs]})
        if len(out) == rows: break
    return out


def etkdg_conformers(block, k=8, seed=0):
    """OpenFold3's fresh conformers (core/data/primitives/structure/conformer.py compute_conformer): RDKit ETKDGv3
    with hydrogens, random seeds, the hydrogens then removed - k runs of the component, each heavy atom by name. []
    when the embedding fails (the featuriser's conformer then stands, as OpenFold3's stored fallback does)."""
    from rdkit.Chem import AllChem
    atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge"])
    bonds = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"])
    mol = Chem.RWMol(); idx, names = {}, []
    for row in atoms:
        el = row[1].strip().capitalize()
        if el == "X": return []
        at = Chem.Atom(el if el != "D" else "H")
        try: at.SetFormalCharge(int(row[2]))
        except ValueError: pass
        at.SetNoImplicit(True)
        idx[row[0].strip('"')] = mol.AddAtom(at); names.append(row[0].strip('"'))
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for row in bonds if bonds else []:
        a, b = row[0].strip('"'), row[1].strip('"')
        if a in idx and b in idx: mol.AddBond(idx[a], idx[b], order.get(row[2].upper(), Chem.BondType.SINGLE))
    m = mol.GetMol()
    try: Chem.SanitizeMol(m)
    except Exception: return []
    # (the component's stereochemistry, from its CCD coordinates: a bare graph embeds as a random stereoisomer a run)
    for tag in ("pdbx_model_Cartn_{}_ideal", "model_Cartn_{}"):
        xyz = [[gemmi.cif.as_number(v) for v in row] for row in block.find("_chem_comp_atom.", [tag.format(c) for c in "xyz"])]
        if xyz and all(v == v for p in xyz for v in p): break
    else: return []
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(xyz): conf.SetAtomPosition(i, p)
    m.AddConformer(conf); Chem.AssignStereochemistryFrom3D(m)
    params = AllChem.ETKDGv3(); params.randomSeed = seed
    if hasattr(params, "timeout"): params.timeout = 30   # (seconds, OpenFold3's: a chlorophyll can take minutes to fail)
    ids = [cid for cid in AllChem.EmbedMultipleConfs(m, numConfs=k, params=params) if cid >= 0]
    out = []
    for cid in ids:
        conf = m.GetConformer(cid)
        out.append([(names[i], conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms()) if m.GetAtomWithIdx(i).GetSymbol() != "H"])
    return out


# AF3 SI table 9's crystallisation aids, removed from training structures
CRYSTALLISATION_AIDS = {"SO4", "GOL", "EDO", "PO4", "ACT", "PEG", "DMS", "TRS", "PGE", "PG4", "FMT", "EPE", "MPD", "MES", "CD", "IOD"}


def af3_filter(subs):
    """AF3 SI 2.5.4 (OpenFold3's structure cleanup): crystallisation aids out; a polymer chain with fewer than 4
    resolved residues out, and one whose residues are all unknown; of two chains that clash (more than 30% of either's
    atoms within 1.7 A of the other's), the one with the larger clashing fraction out (ties: the larger chain index)."""
    import numpy as np
    keep = []
    for sub, ent in subs:
        if ent.entity_type != gemmi.EntityType.Polymer:
            if all(res.name in CRYSTALLISATION_AIDS for res in sub): continue
        else:
            resolved = [res for res in sub if res.label_seq is not None and len(res) > 0]
            if len(resolved) < 4: continue
            if all(res.name in ("UNK", "N", "DN") for res in resolved): continue
        keep.append((sub, ent))
    xyz = [np.array([[at.pos.x, at.pos.y, at.pos.z] for res in sub for at in res]) for sub, _ in keep]
    drop = set()
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            if i in drop or j in drop or not len(xyz[i]) or not len(xyz[j]): continue
            d = np.sqrt(((xyz[i][:, None, :] - xyz[j][None, :, :]) ** 2).sum(-1))
            close = d < 1.7
            fi, fj = close.any(1).mean(), close.any(0).mean()
            if fi > 0.3 or fj > 0.3:
                drop.add(i if fi > fj else j if fj > fi else max(i, j))
    return [x for k, x in enumerate(keep) if k not in drop]


def read_input(d):
    """a featurised input's entries: name -> (kind, values or a meta's text)"""
    import numpy as np
    blob = open(os.path.join(d, "model.bin"), "rb").read()
    out = {}
    for line in open(os.path.join(d, "model.idx")).read().splitlines():
        p = line.split()
        if len(p) < 3: continue
        if p[0] == "m": out[p[1]] = ("m", p[2])
        else: out[p[1]] = (p[0], blob[4 * int(p[2]): 4 * (int(p[2]) + int(p[3]))])
    return out


def write_featuriser_args(cmd, out):
    """<out>/featurise.args: the featuriser's arguments, {out} its output directory and a search read back from the input
    (--searched=) - then run into a scratch directory and held to the input entry for entry (a search's template hits
    aside: train-rf3 draws no template)"""
    import tempfile
    inp = cmd[1]
    args = [cmd[0], "{out}"] + [f"--searched={inp}" if x == "--search" else x for x in cmd[2:]]
    with open(os.path.join(out, "featurise.args"), "w") as f: f.write("\n".join(args) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([tmp if x == "{out}" else x for x in args], capture_output=True, text=True)
        if r.returncode: sys.exit(f"featurise.args does not run: {r.stderr.strip()}")
        mine, again = read_input(inp), read_input(tmp)
    keep = lambda k: not k.startswith("template.")
    differ = sorted(k for k in set(mine) | set(again) if keep(k) and mine.get(k) != again.get(k))
    if differ: sys.exit(f"featurise.args makes a different input: {', '.join(differ[:8])}")
    print(f"featurise.args: the input again, {sum(1 for k in mine if keep(k))} entries the same")



D_FORM = {"ALA": "DAL", "SER": "DSN", "CYS": "DCY", "PRO": "DPR", "VAL": "DVA", "THR": "DTH", "LEU": "DLE", "ILE": "DIL",
          "ASN": "DSG", "ASP": "DAS", "MET": "MED", "GLN": "DGN", "GLU": "DGL", "LYS": "DLY", "HIS": "DHI", "PHE": "DPN",
          "ARG": "DAR", "TYR": "DTY", "TRP": "DTR", "GLY": "GLY"}   # (atomworks mirror_transform.py MIROR_IMAGE_MAPPING)
THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
         "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
         "X": "UNK"}


def mirrored_block(doc, block, name):
    """a CCD entry's mirror image under `name`: its coordinates (model and ideal) through z, its R and S swapped"""
    b = doc.add_copied_block(block)
    b.name = name
    b.set_pair("_chem_comp.id", name)
    for tag in ("_chem_comp_atom.comp_id", "_chem_comp_bond.comp_id"):
        col = b.find_values(tag)
        for i in range(len(col)): col[i] = name
    for tag in ("_chem_comp_atom.model_Cartn_z", "_chem_comp_atom.pdbx_model_Cartn_z_ideal"):
        col = b.find_values(tag)
        for i in range(len(col)):
            if col[i] not in ("?", "."): col[i] = f"{-float(col[i]):.3f}"
    col = b.find_values("_chem_comp_atom.pdbx_stereo_config")
    for i in range(len(col)): col[i] = {"R": "S", "S": "R"}.get(col[i], col[i])


def build_mirror(a, job, truth, cmd):
    """RF3's RandomlyMirrorInputs, made once: <out>/mirror/ (see --mirror)"""
    import copy
    d = os.path.join(a.out, "mirror"); os.makedirs(d, exist_ok=True)
    heavy = lambda blk: sum(1 for t in blk.find_values("_chem_comp_atom.type_symbol") if t.strip().upper() not in ("H", "D"))
    job = copy.deepcopy(job)
    need, renamed = set(), {}
    codes = set()     # (one scan of the CCD for every code the job names)
    for entry in job["sequences"]:
        kind, e = next(iter(entry.items()))
        codes.update(m["ptmType"] for m in e.get("modifications", []))
        codes.update(THREE.get(c, "UNK") for c in e.get("sequence", "")); codes.update(e.get("ccdCodes", []))
    blocks = ccd_blocks(a.ccd, sorted(c for c in codes if c not in D_FORM) + sorted(set(D_FORM.values())))
    def mirror_code(code):
        if code in D_FORM: return D_FORM[code]
        blk = blocks.get(code)
        if blk is None: sys.exit(f"--mirror: {code} is not in {a.ccd}")
        if heavy(blk) < 3: return code
        if code not in renamed: renamed[code] = f"MIR{len(renamed)}"
        return renamed[code]
    for entry in job["sequences"]:
        kind, e = next(iter(entry.items()))
        if kind == "protein":
            given = {m["ptmPosition"]: m["ptmType"] for m in e.get("modifications", [])}
            mods = []
            for pos, letter in enumerate(e["sequence"], start=1):
                code = mirror_code(given.get(pos, THREE.get(letter, "UNK")))
                if code != "GLY": mods.append({"ptmType": code, "ptmPosition": pos}); need.add(code)
            e["modifications"] = mods
        elif kind == "ligand":
            e["ccdCodes"] = [mirror_code(c) for c in e["ccdCodes"]]; need.update(e["ccdCodes"])
        else:
            sys.exit(f"--mirror: a {kind} chain - RF3 never mirrors an entry with a nucleic acid")
    doc = gemmi.cif.Document()
    for code in sorted(c for c in need if c not in renamed.values()): doc.add_copied_block(blocks[code])
    for code, name in renamed.items(): mirrored_block(doc, blocks[code], name)
    doc.write_file(os.path.join(d, "components.cif"))
    with open(os.path.join(d, "job.json"), "w") as f: json.dump(job, f, indent=1)
    with open(os.path.join(d, "truth.txt"), "w") as f:
        for line in truth:
            c, r_, nm, x, y, z, b = line.split()
            f.write(f"{c} {r_} {nm} {x} {y} {-float(z):.3f} {b}\n")
    with open(os.path.join(a.out, "conformers.txt")) as fi, open(os.path.join(d, "conformers.txt"), "w") as fo:
        for line in fi:
            p = line.split()
            # (each component under its mirror image's code - a D form, MIRn, or its own - and every conformer through z)
            if p[0] == "component": fo.write(f"component {p[1]} {p[2]} {mirror_code(p[3])}\n")
            elif p[0] == "conformer": fo.write(f"conformer {mirror_code(p[1])} {p[2]} {p[3]}\n")
            else: fo.write(f"{p[0]} {p[1]} {p[2]} {-float(p[3]):.3f}\n")
    import shutil
    for name in ("perms.txt", "bonds.txt"): shutil.copy(os.path.join(a.out, name), os.path.join(d, name))
    inp = cmd[1]
    mc = [cmd[0], os.path.abspath(os.path.join(d, "input"))]
    for x in cmd[2:]:
        if x.startswith("--job="): x = f"--job={os.path.abspath(os.path.join(d, 'job.json'))}"
        elif x.startswith("--ccd="): x = f"--ccd={os.path.abspath(os.path.join(d, 'components.cif'))}"
        elif x == "--search": x = f"--searched={inp}"
        mc.append(x)
    r = subprocess.run(mc, capture_output=True, text=True)
    if r.returncode: sys.exit(f"--mirror: the featuriser: {r.stderr.strip()}")
    write_featuriser_args(mc, d)
    print(f"mirror image: {len(renamed)} component(s) mirrored ({', '.join(f'{k} as {v}' for k, v in renamed.items()) or 'none'}) -> {d}")
    return d



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cif"); ap.add_argument("out")
    ap.add_argument("--family", default="openbind0")
    ap.add_argument("--a3m-dir", default="")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--rcsb-templates", action="store_true",
                    help="the protein chains' templates from RCSB's sequence search, released at least 60 days before the "
                         "entry and never the entry itself (AF3 SI 2.4), with --search for the alignments")
    ap.add_argument("--ccd", default=os.path.join(REPO, "ccd", "components.cif"))
    ap.add_argument("--distillation", choices=["monomer", "rna", "afdb"],
                    help="the file is a PREDICTED model of one chain (mmCIF or PDB): OpenFold3's protein (monomer) or RNA (rna) "
                         "monomer distillation, Boltz-2's AFDB distillation (afdb) - set= that, one whole line, no "
                         "resolution (the confidence losses off), the truth's B-factor column the model's pLDDT (RF3 masks by "
                         "it; Boltz-2's recipe zeroes it)")
    ap.add_argument("--set", default="pdb", choices=["pdb", "monomer", "rna", "disordered", "afdb"],
                    help="OpenFold3's dataset the entry belongs to: its loss weights and crops (dataset_configs.py)")
    ap.add_argument("--n-clust", type=float, default=1.0,
                    help="the entry's cluster size, AF3 SI 2.5.1's N_clust (OpenFold3 counts the datapoints in a 40%%-identity cluster)")
    ap.add_argument("--whole", action="store_true", help="one line for the entry, no preferred chain or interface")
    ap.add_argument("--mirror", action="store_true",
                    help="(rosettafold3) the entry's mirror image beside it, mirror/ - RF3's RandomlyMirrorInputs draws it")
    ap.add_argument("--af3-filters", action="store_true",
                    help="AF3 SI 2.5.4's training-set filters: crystallisation aids, polymer chains of under 4 resolved "
                         "residues, all-unknown chains and clashing chains removed (as OpenFold3's cleanup does)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mirror and a.family != "rosettafold3": sys.exit("--mirror: RF3's (--family=rosettafold3)")
    if a.distillation:
        a.set, a.whole = a.distillation, True
        if a.af3_filters or a.rcsb_templates: sys.exit("--distillation: a predicted model takes no AF3 filters and no RCSB templates")
    # (these recipes draw no template, and train on the padding that only an input without templates carries)
    if a.rcsb_templates and a.family in ("mol1", "rosettafold3"):
        print(f"--rcsb-templates: none fetched, as {a.family}'s recipe trains without templates")
        a.rcsb_templates = False

    st = gemmi.read_structure(a.cif)
    # (--rcsb-templates: the cutoff, the entry's first release less 60 days)
    tmpl_before, entry_id = None, os.path.basename(a.cif).split(".")[0]
    if a.rcsb_templates:
        dates = gemmi.cif.read(a.cif).sole_block().find_values("_pdbx_audit_revision_history.revision_date")
        first_date = earliest_release_date(dates)
        if first_date is None: sys.exit(f"{a.cif}: no release date, so no template cutoff")
        tmpl_before = (datetime.date.fromisoformat(first_date) - datetime.timedelta(days=60)).isoformat()
        tmpl_raw = os.path.join(a.out, "templates-raw"); os.makedirs(tmpl_raw, exist_ok=True)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_waters()
    model = st[0]
    is_cif = not a.cif.lower().endswith((".pdb", ".ent"))
    block = gemmi.cif.read(a.cif).sole_block() if is_cif else None
    # each polymer entity's full sequence (_entity_poly_seq), the first of any microheterogeneity
    seq_of = {}
    eps = block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]) if block else []
    for row in eps:
        ent, num, mon = row[0], int(row[1]), row[2]
        seq_of.setdefault(ent, {}).setdefault(num, mon)
    # (a model with no _entity_poly_seq - a PDB file, as OpenFold3's monomer distillation is - its residues are its
    # sequence, numbered from 1)
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and ent.name not in seq_of:
            if not ent.full_sequence:
                sub = next(sc for ch in model for sc in ch.subchains() if sc[0].entity_id == ent.name)
                ent.full_sequence = [res.name for res in sub]
            seq_of[ent.name] = {i + 1: gemmi.Entity.first_mon(m) for i, m in enumerate(ent.full_sequence)}
    st.assign_label_seq_id(force=False)
    # (a polymer's selenomethionine as methionine, its SE the SD - AF3 SI 2.1)
    for mons in seq_of.values(): mons.update({num: "MET" for num, mon in mons.items() if mon == "MSE"})
    for res in (res for ch in model for res in ch if res.name == "MSE" and res.entity_type == gemmi.EntityType.Polymer):
        for atom in res:
            if atom.name == "SE": atom.name = "SD"
    if a.distillation:
        polymers = [e for e in st.entities if e.entity_type == gemmi.EntityType.Polymer]
        want = gemmi.PolymerType.Rna if a.distillation == "rna" else gemmi.PolymerType.PeptideL
        chains = [sc for ch in model for sc in ch.subchains()]
        if len(chains) != 1 or len(polymers) != 1 or polymers[0].polymer_type != want:
            sys.exit(f"{a.cif}: --distillation={a.distillation} wants one {'RNA' if a.distillation == 'rna' else 'protein'} chain")
    kind_of = {e.name: e.polymer_type for e in st.entities}

    sequences, truth = [], []
    kinds, heavy = [], []    # each job chain's molecule type, and its resolved heavy atoms (for the interfaces)
    ents, ions = [], []      # each job chain's entity, and whether it is an ion (a ligand chain of one heavy atom)
    components = []          # (chain index, residue index, component code): what the permutations are written for
    jids, where = [], {}     # each job chain's id; a residue (label_asym_id, seqid, name) -> (chain index, residue key)
    ids = chain_ids()
    # label_asym_id chains (a gemmi subchain is one), polymers first and then the rest, each in file order: the
    # featuriser orders a job's chains that way, and the truth's chain index is the batch's asymId
    subs = [(sub, st.get_entity_of(sub)) for chain in model for sub in chain.subchains()]
    subs = [x for x in subs if x[1] is not None]
    subs.sort(key=lambda x: x[1].entity_type != gemmi.EntityType.Polymer)
    if a.af3_filters:
        subs = af3_filter(subs)
    for sub, ent in subs:
            label = sub.subchain_id()
            jid = next(ids)
            index = len(sequences) + 1
            jids.append(jid)
            if ent.entity_type == gemmi.EntityType.Polymer:
                pt = ent.polymer_type
                kind = ("protein" if pt in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)
                        else "dna" if pt == gemmi.PolymerType.Dna else "rna" if pt == gemmi.PolymerType.Rna else None)
                if kind is None:
                    sys.exit(f"{label}: polymer type {pt} is not one AF3 folds")
                mons = seq_of[ent.name]
                letters, mods = [], []
                for pos in sorted(mons):
                    mon = mons[pos]
                    info = gemmi.find_tabulated_residue(mon)
                    if info is not None and info.is_standard():
                        letters.append(info.one_letter_code.upper())
                        continue
                    parent = info.one_letter_code.upper() if info is not None and info.one_letter_code.strip() not in ("", "?") else ("X" if kind == "protein" else "N")
                    letters.append(parent)
                    mods.append({"ptmType": mon, "ptmPosition": pos} if kind == "protein" else {"modificationType": mon, "basePosition": pos})
                entry = {"id": jid, "sequence": "".join(letters)}
                if mods: entry["modifications"] = mods
                if kind == "protein":
                    # (<label>.a3m the chain's alignment; <label>.uniprot.a3m its UniProt hits, which the featuriser
                    # pairs across chains by the species in their headers - AF3's and OpenFold3's rule, 600 rows a
                    # species - and strikes from the unpaired rows)
                    a3m = os.path.join(a.a3m_dir, f"{label}.a3m") if a.a3m_dir else ""
                    uni = os.path.join(a.a3m_dir, f"{label}.uniprot.a3m") if a.a3m_dir else ""
                    if a3m and os.path.exists(a3m):
                        entry["unpairedMsa"] = open(a3m).read(); entry["templates"] = []
                        entry["pairedMsa"] = open(uni).read() if os.path.exists(uni) else ""
                    elif not a.search:
                        entry["unpairedMsa"] = ""; entry["pairedMsa"] = ""; entry["templates"] = []
                    if tmpl_before:
                        # (twenty hits, AF3 SI 2.4's: the trainer's recipe draws its four from them a step)
                        entry["templates"] = rcsb_templates(entry["sequence"], tmpl_before, entry_id, tmpl_raw, rows=20)
                        print(f"chain {jid}: {len(entry['templates'])} templates released before {tmpl_before}")
                elif kind == "rna":
                    # (an RNA chain's alignment, precomputed - OpenFold3's and Protenix's are nhmmer's over Rfam,
                    # RNAcentral and nt, unpaired; neither the featuriser's search nor this script makes one)
                    a3m = os.path.join(a.a3m_dir, f"{label}.a3m") if a.a3m_dir else ""
                    if a3m and os.path.exists(a3m): entry["unpairedMsa"] = open(a3m).read()
                    elif not a.search: entry["unpairedMsa"] = ""
                sequences.append({kind: entry})
                kinds.append("nuc" if kind in ("dna", "rna") else "prot"); heavy.append([]); ents.append(ent.name); ions.append(False)
                for pos in sorted(mons): components.append((index, pos, mons[pos]))
                for res in sub:
                    if res.label_seq is None: continue
                    where[(res.subchain, str(res.seqid), res.name)] = (index, res.label_seq)
                    for atom in res:
                        if atom.altloc not in ("\0", "A") or atom.occ <= 0: continue
                        p = atom.pos
                        truth.append(f"{index} {res.label_seq} {atom.name} {p.x:.3f} {p.y:.3f} {p.z:.3f} {atom.b_iso:.2f}")
                        heavy[-1].append((p.x, p.y, p.z))
            else:
                codes = [res.name for res in sub]
                sequences.append({"ligand": {"id": jid, "ccdCodes": codes}})
                kinds.append("ligand"); heavy.append([]); ents.append(ent.name)
                ions.append(len(codes) == 1 and sum(1 for at in sub[0] if at.element.name != "H") == 1)
                for k, res in enumerate(sub, start=1):
                    components.append((index, k, res.name))
                    where[(res.subchain, str(res.seqid), res.name)] = (index, k)
                    for atom in res:
                        if atom.altloc not in ("\0", "A") or atom.occ <= 0: continue
                        p = atom.pos
                        truth.append(f"{index} {k} {atom.name} {p.x:.3f} {p.y:.3f} {p.z:.3f} {atom.b_iso:.2f}")
                        heavy[-1].append((p.x, p.y, p.z))
    # the covalent bonds (_struct_conn: covale*, disulf, modres - Protenix's rewrite_biotite.py; no metalc) between atoms
    # the truth keeps, the asymmetric inter-chain ones gone (AF3 SI 5.1, Protenix's remove_asymmetric_polymer_ligand_bonds)
    kept = {(int(c), int(r_), nm) for c, r_, nm, *_ in (line.split() for line in truth)}
    bonds = []
    for conn in st.connections:
        if not (conn.type in (gemmi.ConnectionType.Covale, gemmi.ConnectionType.Disulf) or conn.name.startswith("modres")):
            continue
        ends = []
        for p in (conn.partner1, conn.partner2):
            cra = model.find_cra(p, ignore_segment=True)
            w = where.get((cra.residue.subchain, str(cra.residue.seqid), cra.residue.name)) if cra.residue and cra.atom else None
            if w is None or (w[0], w[1], cra.atom.name) not in kept: break
            ends.append((w[0], w[1], cra.atom.name, cra.residue.name))
        if len(ends) == 2 and ends[0][:3] != ends[1][:3]: bonds.append(tuple(ends))
    polymer = lambda c: kinds[c - 1] != "ligand"
    inter = [b for b in bonds if b[0][0] != b[1][0] and (polymer(b[0][0]) or polymer(b[1][0]))]
    copies, partners = {}, {}
    for (c1, r1, a1, n1), (c2, r2, a2, n2) in inter:
        e1, e2 = ents[c1 - 1], ents[c2 - 1]; key = tuple(sorted([e1, e2]))
        copies.setdefault((key, e1), set()).add(c1); copies.setdefault((key, e2), set()).add(c2)
        partners.setdefault(((e1, r1, n1, a1), e2), set()).add(c2); partners.setdefault(((e2, r2, n2, a2), e1), set()).add(c1)
    asymmetric = set()
    for b in inter:
        (c1, r1, a1, n1), (c2, r2, a2, n2) = b
        e1, e2 = ents[c1 - 1], ents[c2 - 1]; key = tuple(sorted([e1, e2]))
        k = min(len(copies[(key, e1)]), len(copies[(key, e2)]))
        (pc, pr, pa, pn), (lc, *_) = (b[1], b[0]) if not polymer(c1) else (b[0], b[1])
        if len(partners[((ents[pc - 1], pr, pn, pa), ents[lc - 1])]) != k: asymmetric.add(b)
    # Symmetry must preserve the deposited attachments even when a link is not a training target.
    external = [b for b in bonds if b[0][:2] != b[1][:2]] if a.family in ("protenix2", "mol1") else []
    bonds = [b for b in bonds if b not in asymmetric]
    # (into the job, where a ligand is a side - AF3 reads token bonds there alone; and the bond loss's file: a ligand that
    # is not an ion to a polymer, Protenix's get_ligand_polymer_bond_mask)
    pairs = [[[jids[c - 1], r_, nm] for c, r_, nm, _ in b] for b in bonds if not (polymer(b[0][0]) and polymer(b[1][0]))]
    fixed = {}
    with open(os.path.join(a.out, "bonds.txt"), "w") as f:
        scored = set()
        for b in bonds:
            (c1, r1, a1, _), (c2, r2, a2, _) = b
            if polymer(c1) != polymer(c2) and not ions[(c1 if not polymer(c1) else c2) - 1]:
                f.write(f"{c1} {r1} {a1} {c2} {r2} {a2}\n")
                scored.add(b)
        for b in external:
            for c, r_, nm, _ in b: fixed.setdefault((c, r_), set()).add(nm)
            if b not in scored:
                f.write("#perm " + " ".join(f"{c} {r_} {nm}" for c, r_, nm, _ in b) + "\n")
    print(f"{len(bonds)} covalent bonds ({len(asymmetric)} asymmetric left out), {len(pairs)} into the job")
    job = {"name": os.path.basename(a.cif).split(".")[0], "modelSeeds": [1], "sequences": sequences,
           "dialect": "alphafold3", "version": 2}
    if pairs: job["bondedAtomPairs"] = pairs
    with open(os.path.join(a.out, "job.json"), "w") as f: json.dump(job, f, indent=1)
    with open(os.path.join(a.out, "truth.txt"), "w") as f: f.write("\n".join(truth) + "\n")
    cmd = [os.path.join(REPO, "cpp", "featurise", "af3-featurise"), os.path.abspath(os.path.join(a.out, "input")), "--no-weights",
           f"--family={a.family}", f"--job={os.path.abspath(os.path.join(a.out, 'job.json'))}", "--template-slots=20"]
    if os.path.exists(a.ccd): cmd.append(f"--ccd={os.path.abspath(a.ccd)}")
    # (the featuriser's ColabFold MMseqs2 search: the protein chains' alignments, and their template hits - every
    # chain's best four, which train-of3 then draws from per step; an entry with no protein chain has nothing to search)
    # (templates only with --rcsb-templates: the search's own hits carry no release-date cutoff, and a training
    # entry's templates must predate it - AF3 SI 2.4)
    if a.search and "prot" in kinds: cmd += ["--search"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    if r.returncode: sys.exit(r.returncode)
    if a.family == "rosettafold3": write_featuriser_args(cmd, a.out)
    # the symmetric-atom permutations of every component that has any (AF3 SI 4.2: the truth's atoms renamed to the
    # prediction's best match), `chain residue identity-names | permuted-names | ...`
    blocks = ccd_blocks(a.ccd, sorted({c for _, _, c in components})) if os.path.exists(a.ccd) else {}
    rf3 = a.family == "rosettafold3"
    perm_of = {code: symmetry_permutations(b, elements_only=rf3) for code, b in blocks.items()}
    # the conformer pool (OpenFold3 embeds a fresh ETKDGv3 conformer per featurisation; train-of3 draws one of these)
    import random
    with open(os.path.join(a.out, "conformers.txt"), "w") as f:
        for chain, res_i, code in components: f.write(f"component {chain} {res_i} {code}\n")
        for code, blk in blocks.items():
            for k, conf in enumerate(etkdg_conformers(blk, 8, random.randint(0, 10 ** 9))):
                f.write(f"conformer {code} {k} {len(conf)}\n")
                for nm, p in conf: f.write(f"{nm} {p.x:.3f} {p.y:.3f} {p.z:.3f}\n")
    with open(os.path.join(a.out, "perms.txt"), "w") as f:
        for chain, res, code in components:
            p = perm_of.get(code)
            # Filter per instance, leaving the CCD cache intact for other copies of the same component.
            pins = fixed.get((chain, res))
            if p and pins:
                slots = [i for i, nm in enumerate(p[0]) if nm in pins]
                p = [x for x in p if all(x[i] == p[0][i] for i in slots)]
            if p and rf3 and polymer(chain) and "OXT" in p[0]:   # (RF3's residues have no OXT for their O to swap with)
                p = [x for x in p if x.index("OXT") == p[0].index("OXT")]
            if p and len(p) > 1: f.write(f"{chain} {res} " + " | ".join(",".join(x) for x in p) + "\n")
    # the experimental method (Boltz-2's method feature, const.method_types_ids: lower case, spaces as underscores)
    methods = block.find_values("_exptl.method") if block else []
    method = str(methods[0]).strip("'\"").lower().replace(" ", "_") if methods and not a.distillation else ""
    # the resolution, which gates the confidence losses (OpenFold3: 0.1 to 4.0 A, none outside or without one; none
    # for a distillation model)
    res = (st.resolution if st.resolution is not None and math.isfinite(st.resolution)
           and st.resolution > 0 and not a.distillation else None)
    # the datapoints (AF3 SI 2.5.1, OpenFold3's WeightedPDBDataset): every chain, and every pair of chains with heavy
    # atoms within 5 A, each weighted (w_type / N_clust) (3 n_prot + 3 n_nuc + 1 n_ligand) and preferred by the crop
    import numpy as np
    def line_of(d):
        return (f"{os.path.abspath(os.path.join(d, 'input'))} {os.path.abspath(os.path.join(d, 'truth.txt'))}"
                + (f" resolution={res:.2f}" if res else "") + f" perms={os.path.abspath(os.path.join(d, 'perms.txt'))} conformers={os.path.abspath(os.path.join(d, 'conformers.txt'))}"
                + f" bonds={os.path.abspath(os.path.join(d, 'bonds.txt'))}"
                + f" set={a.set}" + (f" method={method}" if method else "")
                + (f" featuriser={os.path.abspath(os.path.join(d, 'featurise.args'))}" if a.family == "rosettafold3" else ""))
    base = line_of(a.out)
    if a.mirror:
        if "nuc" in kinds: print("no mirror image: RF3 never mirrors an entry with a nucleic acid")
        else:
            md = build_mirror(a, job, truth, cmd)
            with open(os.path.join(md, "example.txt"), "w") as f: f.write(line_of(md) + "\n")
            base += f" mirror={os.path.abspath(os.path.join(md, 'example.txt'))}"
    a_of = {"prot": 3.0, "nuc": 3.0, "ligand": 1.0}
    # (each datapoint's copies - the chains of its entity, or the contacting chain pairs of its entity pair - and
    # whether an ion is in it: Protenix divides a weight by the first and never samples the second, dataset.py)
    lines = []
    if a.whole:
        lines.append(base)
    else:
        for i, k in enumerate(kinds):
            if heavy[i]: lines.append(f"{base} preferred={i + 1} weight={0.5 / a.n_clust * a_of[k]:.4g} copies={ents.count(ents[i])} ion={int(ions[i])}")
        xyz = [np.array(h) if h else np.zeros((0, 3)) for h in heavy]
        faces = []
        for i in range(len(kinds)):
            for j in range(i + 1, len(kinds)):
                if not len(xyz[i]) or not len(xyz[j]): continue
                d = np.sqrt(((xyz[i][:, None, :] - xyz[j][None, :, :]) ** 2).sum(-1)).min()
                if d < 5.0: faces.append((i, j))
        pair_of = lambda i, j: tuple(sorted((ents[i], ents[j])))
        for i, j in faces:
            copies = sum(1 for p, q in faces if pair_of(p, q) == pair_of(i, j))
            lines.append(f"{base} preferred={i + 1},{j + 1} weight={1.0 / a.n_clust * (a_of[kinds[i]] + a_of[kinds[j]]):.4g}"
                         f" copies={copies} ion={int(ions[i] or ions[j])}")
    with open(os.path.join(a.out, "example.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(sequences)} chains, {len(truth)} resolved atoms -> {a.out}")


if __name__ == "__main__":
    main()
