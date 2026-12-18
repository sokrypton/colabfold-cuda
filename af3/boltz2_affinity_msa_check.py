"""Boltz-2's affinity pass, its MSA features against ours: genuine Boltz-2 2.2.1 run with its featuriser hooked, so the
affinity pass's own features (the whole cropped MSA's profile, deletion mean and depth, and the head's one-hot query
profile) are saved, then the same features from cf-af3's affinity directory (<out stem's work>/affinity, model.idx).

  ~/venv_boltz/bin/python af3/boltz2_affinity_msa_check.py dump <input.yaml> <out_dir> [boltz predict flags...]
  ~/venv_boltz/bin/python af3/boltz2_affinity_msa_check.py compare <out_dir> <our affinity featurised dir>

The two sides are compared token by token in their own (cropped) orders, which the crop check
(boltz2_affinity_crop_check.py) shows are the same tokens. Both must have searched the same alignment: run cf-af3 with
--search and Boltz with --use_msa_server, or hand both the same files.
"""
import sys
from pathlib import Path

import numpy as np


def dump(yaml, out, flags):
    import torch
    from boltz.data.feature import featurizerv2

    orig = featurizerv2.Boltz2Featurizer.process

    def process(self, data, *a, **k):
        feats = orig(self, data, *a, **k)
        if k.get("compute_affinity"):
            keep = {n: feats[n] for n in ("profile", "deletion_mean", "msa", "msa_paired", "profile_affinity",
                                          "deletion_mean_affinity", "asym_id", "residue_index", "token_pad_mask")}
            np.savez(Path(out) / "affinity_feats.npz", **{n: v.detach().cpu().numpy() if torch.is_tensor(v) else v
                                                           for n, v in keep.items()})
        return feats

    featurizerv2.Boltz2Featurizer.process = process
    from boltz.main import cli
    Path(out).mkdir(parents=True, exist_ok=True)
    sys.argv = ["boltz", "predict", yaml, "--out_dir", out, *flags]
    try:
        cli()
    except SystemExit as e:
        if e.code:
            raise


def ours(d):
    idx = {}
    for line in open(Path(d) / "model.idx"):
        k, name, *rest = line.split()
        idx[name] = (k, rest)
    raw = open(Path(d) / "model.bin", "rb").read()

    def get(name):
        k, (off, n) = idx[name]
        return np.frombuffer(raw, dtype=np.int32 if k == "i" else np.float32, count=int(n), offset=int(off) * 4)
    return get, lambda name: float(idx[name][1][0])


def compare(out, mine):
    g = np.load(Path(out) / "affinity_feats.npz")
    live = g["token_pad_mask"].astype(bool)
    T = int(live.sum())
    get, meta = ours(mine)
    t = int(meta("batch.tokens"))
    print(f"tokens: Boltz {T}, ours {t}")
    if t != T:
        raise SystemExit("token counts differ")
    rows = g["msa"].shape[0]
    print(f"MSA rows: Boltz {rows} ({int(g['msa_paired'][:, live].any(axis=1).sum())} with a paired column), "
          f"ours {int(meta('batch.sequences'))}")
    bad = [] if rows == int(meta("batch.sequences")) else ["row count"]
    # Boltz's 33 classes (const.tokens: <pad>, -, the 20 amino acids, UNK, A G C U N, DA DG DC DT DN) in our 31 (the
    # amino acids 0-19, UNK 20, the gap 21, A G C U N 22-26, DA DG DC DT 27-30): <pad> and DN have no class of ours
    # and must be empty
    to31 = {1: 21, 22: 20, **{k: k - 2 for k in range(2, 22)}, **{k: k - 1 for k in range(23, 32)}}

    def in31(p):
        p = p.reshape(T, 33)
        if np.abs(p[:, [0, 32]]).max() > 0:
            raise SystemExit("Boltz's profile puts weight on <pad> or DN, which this comparison has no class for")
        out = np.zeros((T, 31))
        for k, v in to31.items():
            out[:, v] += p[:, k]
        return out
    for name, theirs in (("batch.profile", in31(g["profile"][live])), ("batch.deletionMean", g["deletion_mean"][live]),
                         ("batch.affinityProfile", in31(g["profile_affinity"][live]))):
        mine_v = get(name).astype(np.float64)
        theirs = theirs.astype(np.float64).reshape(T, -1)
        if mine_v.size != theirs.size:
            raise SystemExit(f"{name}: {mine_v.size} values against Boltz's {theirs.size} ({T} tokens x {theirs.shape[1]})")
        d = np.abs(mine_v.reshape(theirs.shape) - theirs)
        print(f"{name}: max |ours - Boltz| {d.max():.3e}" + (f" (worst token {int(d.max(axis=1).argmax())})" if d.max() > 1e-5 else ""))
        if d.max() > 1e-5:
            bad.append(name)
    if float(np.abs(g["deletion_mean_affinity"][live]).max()) != 0.0:
        bad.append("Boltz's affinity deletion mean is not zero")
    print("identical" if not bad else "DIFFER: " + ", ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
