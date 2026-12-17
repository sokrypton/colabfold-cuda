"""Boltz-2's affinity crop against ours, on one structure: genuine Boltz-2's pre_affinity structure cropped by its own
AffinityCropper, and the same structure's token centres handed to cpp/featurise (--affinity-coords) - the residues
each keeps, compared.

  ~/venv_boltz/bin/python af3/boltz2_affinity_crop_check.py <boltz out_dir> <record id> <featuriser binary> <job.json> <binder chain> <work>
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
from boltz.data.types import Manifest, StructureV2
from boltz.data.module.inferencev2 import load_input
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.crop.affinity import AffinityCropper

out, rid, featurise, job, binder, work = sys.argv[1:7]
res = Path(out) / f"boltz_results_{Path(job).stem}"
if not res.exists():
    res = next(Path(out).glob("boltz_results_*"))
manifest = Manifest.load(res / "processed" / "manifest.json")
record = next(r for r in manifest.records if r.id == rid)
inp = load_input(record=record, target_dir=res / "predictions", msa_dir=res / "processed" / "msa",
                 constraints_dir=res / "processed" / "constraints", template_dir=res / "processed" / "templates",
                 extra_mols_dir=res / "processed" / "mols", affinity=True)
tok = Boltz2Tokenizer().tokenize(inp)
cropped = AffinityCropper().crop(tok, max_tokens=256, max_atoms=2048)
theirs = sorted((int(t["asym_id"]), int(t["res_idx"])) for t in cropped.tokens if t["mol_type"] != 3)
lig_theirs = sum(1 for t in cropped.tokens if t["mol_type"] == 3)

# every token's centre (Boltz's center_coords), one per token in Boltz's token order
centres = np.array([t["center_coords"] for t in tok.tokens], dtype=np.float32)

def entries(d):
    idx = {}
    for line in open(Path(d) / "model.idx"):
        k, name, *rest = line.split()
        idx[name] = (k, rest)
    raw = open(Path(d) / "model.bin", "rb").read()
    def get(name):
        k, (off, n) = idx[name]
        dt = np.int32 if k == "i" else np.float32
        return np.frombuffer(raw, dtype=dt, count=int(n), offset=int(off) * 4)
    meta = lambda name: float(idx[name][1][0])
    return get, meta

w = Path(work); w.mkdir(parents=True, exist_ok=True)
subprocess.run([featurise, str(w / "full"), f"--job={job}", "--no-weights", "--family=boltz2"], check=True, capture_output=True)
get, meta = entries(w / "full")
T, D = int(meta("batch.tokens")), int(meta("batch.dense"))
assert T == len(tok.tokens), (T, len(tok.tokens))
coords = np.repeat(centres[:, None, :], D, axis=1).astype(np.float32)   # every slot of a token at its centre
coords.tofile(w / "coords.f32")
p = subprocess.run([featurise, str(w / "crop"), f"--job={job}", "--no-weights", "--family=boltz2",
                    f"--affinity-coords={w / 'coords.f32'}", f"--affinity-binder={binder}"], capture_output=True, text=True)
print(p.stdout.strip().splitlines()[-2:], p.stderr.strip()[-300:])
get, meta = entries(w / "crop")
asym, resi, lig = get("batch.asymId"), get("batch.residueIndex"), get("batch.isLigand")
ours = sorted((int(a) - 1, int(r) - 1) for a, r, l in zip(asym, resi, lig) if not l)
print(f"Boltz keeps {len(theirs)} polymer tokens + {lig_theirs} ligand; ours {len(ours)} + {int(lig.sum())}")
print("identical" if ours == theirs and lig_theirs == int(lig.sum()) else
      f"DIFFER: only Boltz {sorted(set(theirs) - set(ours))[:20]}  only ours {sorted(set(ours) - set(theirs))[:20]}")
