# ours_today.py <model ...>: ColabFold (CUDA) cf-af3 on the b512 case, as the page measures it - warm: the second fold of a
# two-line --batch in one process ("total N ms"); end to end: one fold in a fresh process, launch to saved file, run twice
# (the second is the number: every cache warm, as for the references). 4 passes, 200 steps, 1 sample, single sequence.
import json, os, pathlib, re, subprocess, sys, time
C = os.path.expanduser("~/colabfold-cuda/cf-af3")
seq = json.load(open("cases.json"))["b512"][0]; os.makedirs("ours_today", exist_ok=True)
F0 = ["--steps=200", "--samples=1", "--accept-model-terms=alphafold3"]
# 4 trunk passes on every side. cf-af3's --recycles counts passes AFTER the first, except chai-1's, which counts TOTAL passes
# (chai-lab's num_trunk_recycles); and chai_fair.py runs chai-lab's two-call sampler, so chai-1 takes --chai-second-order.
FLAGS = {"chai1": ["--recycles=4", "--chai-second-order"]}
out = {}
for m in sys.argv[1:]:
    F = F0 + FLAGS.get(m, ["--recycles=3"])
    # A fold is a measurement only if it reached disk: a zero exit and a "total N ms"
    # marker alone can describe a run that saved nothing. Every reference arm is gated
    # on a saved structure (if2_fast.py, rf3_kit.py, mol1_fast.py, opendde_fastln.py);
    # clear the targets first so a stale file from an earlier run cannot stand in.
    warm_pdbs = [pathlib.Path(f"ours_today/{m}_{i}.pdb") for i in range(2)]
    for w in warm_pdbs: w.unlink(missing_ok=True)
    open("ours_today/b.batch", "w").write("".join(f"ours_today/{m}_{i}.pdb --sequence={seq}\n" for i in range(2)))
    p = subprocess.run([C, f"--model={m}", "--batch=ours_today/b.batch", *F], capture_output=True, text=True)
    folds = re.findall(r"total ([\d.]+) ms", p.stdout + p.stderr)
    warm_saved = all(w.is_file() and w.stat().st_size for w in warm_pdbs)
    e2e = []
    e2e_pdb = pathlib.Path(f"ours_today/{m}_e2e.pdb")
    for k in range(2):
        e2e_pdb.unlink(missing_ok=True)
        t0 = time.time(); q = subprocess.run([C, f"--model={m}", f"--sequence={seq}", f"--out={e2e_pdb}", *F], capture_output=True, text=True); e2e.append(time.time() - t0)
        if q.returncode or not (e2e_pdb.is_file() and e2e_pdb.stat().st_size): e2e[-1] = None
    # A late failure can leave both structures and timing lines on disk.
    warm_ok = p.returncode == 0 and len(folds) > 1 and warm_saved
    out[m] = {"warm_ms": round(float(folds[1])) if warm_ok else None, "warm_saved": warm_saved, "e2e_s": [round(x, 2) if x else None for x in e2e], "rc": p.returncode}
    print("ours", m, out[m], flush=True)
# A single-model rerun must not blank the node's other models: this file is read as one
# row covering every model (RESULTS.md:81).
jf = pathlib.Path(f"ours_today/ours-{os.uname().nodename}.json")
rec = json.loads(jf.read_text()) if jf.is_file() else {}
rec.update(out); jf.write_text(json.dumps(rec, indent=1))
