#!/usr/bin/env python3
"""The native featuriser's batch (af3-featurise model.idx/bin) against colabfold-jax's (dump_af3_batch.py), field by
field, every value exactly.

    python3 dev/tools/af3/batch_parity.py <af3-featurise --no-weights dir> <dump.json> [--show=<field>|all]

The dump is LocalFold's js/tools/oracle/dump_af3_batch.py run against a colabfold-jax checkout (dev/af3.md, HelixFold3).
ref_pos is also compared frame-free (every live intra-token distance), which separates a conformer from its pose.

Per-token fields elementwise; per-atom fields on the dense token x 24 grid where either side's ref_mask is live;
the MSA as its live rows (query first), unpacked from msaPacked; the atom-layout gathers as the dense index each
LIVE flat query, key and token atom maps to (the two sides pad their subsets differently: jax to tokens*24/32, the
native port to its real atom count). Exit 1 on any difference.
"""
import json
import sys
import numpy as np


def read_bin(d):
    raw = np.fromfile(f"{d}/model.bin", dtype="<u4")
    out = {}
    for line in open(f"{d}/model.idx"):
        p = line.split()
        if p[0] == "m":
            out[p[1]] = float(p[2])
        else:
            off, n = int(p[2]), int(p[3])
            a = raw[off:off + n]
            out[p[1]] = a.view(np.float32) if p[0] == "t" else a.view(np.int32)
    return out


def main():
    a = sys.argv[1:]
    show = next((x[7:] for x in a if x.startswith("--show=")), "")
    rtol = float(next((x[14:] for x in a if x.startswith("--ref-pos-tol=")), "0"))
    pos = [x for x in a if not x.startswith("--")]
    N = read_bin(pos[0])
    D = json.load(open(pos[1]))["inputs"]
    J = {k: np.asarray(v["data"], np.float64).reshape(v["shape"]) for k, v in D.items()}
    T = int(N["batch.tokens"])
    fails = []
    report = []

    def cmp(name, ours, theirs, tol=0.0, mask=None):
        ours = np.asarray(ours, np.float64).reshape(theirs.shape) if ours.size == theirs.size else ours
        if ours.shape != theirs.shape:
            fails.append(f"{name}: shape {ours.shape} native, {theirs.shape} jax")
            return
        d = np.abs(ours - theirs)
        if mask is not None:
            d = np.where(mask, d, 0)
        bad = d > tol
        n = int(bad.sum())
        report.append(f"{'ok  ' if n == 0 else 'DIFF'} {name}: {n} of {bad.size} differ (max {d.max() if d.size else 0:.3g})")
        if n:
            fails.append(name)
            if show in (name, "all"):
                idx = np.argwhere(bad)[:12]
                for i in idx:
                    print(f"   {name}{tuple(i)}: native {ours[tuple(i)]} jax {theirs[tuple(i)]}")

    if int(J["aatype"].shape[0]) != T:
        print(f"token count: native {T}, jax {J['aatype'].shape[0]}")
        sys.exit(1)
    for ours, theirs in [("aatype", "aatype"), ("asymId", "asym_id"), ("entityId", "entity_id"), ("symId", "sym_id"),
                         ("residueIndex", "residue_index"), ("tokenIndex", "token_index"), ("seqMask", "seq_mask"),
                         ("isDna", "is_dna"), ("isRna", "is_rna"), ("isLigand", "is_ligand"),
                         ("deletionMean", "deletion_mean"), ("profile", "profile")]:
        if f"batch.{ours}" in N and theirs in J:
            cmp(theirs, N[f"batch.{ours}"], J[theirs])
    # per-atom, dense grid
    live = (np.asarray(N["batch.refMask"]).reshape(T, 24) > 0) | (J["ref_mask"] > 0)
    for ours, theirs, w in [("refMask", "ref_mask", 1), ("refElement", "ref_element", 1), ("refCharge", "ref_charge", 1),
                            ("refAtomNameChars", "ref_atom_name_chars", 4), ("refSpaceUid", "ref_space_uid", 1),
                            ("predDenseAtomMask", "pred_dense_atom_mask", 1), ("refPos", "ref_pos", 3)]:
        m = live if w == 1 else np.repeat(live[..., None], w, -1)
        o = np.asarray(N[f"batch.{ours}"], np.float64).reshape(J[theirs].shape)
        th = J[theirs]
        if theirs == "ref_space_uid":
            # a partition: same space <=> same label, labels arbitrary
            def canon(x):
                lab, out = {}, np.zeros_like(x)
                for i, v in np.ndenumerate(x):
                    if live[i]:
                        out[i] = lab.setdefault(v, len(lab))
                return out
            o, th = canon(o), canon(th)
        cmp(theirs, o, th, tol=rtol if theirs == "ref_pos" else 0.0, mask=m)
    # ref_pos frame-free: every live intra-token pairwise distance
    o = np.asarray(N["batch.refPos"], np.float64).reshape(T, 24, 3); th = J["ref_pos"]
    worst = 0.0
    for t in range(T):
        m = live[t]
        if m.sum() < 2:
            continue
        do = np.linalg.norm(o[t][m][:, None] - o[t][m][None], axis=-1)
        dj = np.linalg.norm(th[t][m][:, None] - th[t][m][None], axis=-1)
        worst = max(worst, float(np.abs(do - dj).max()))
    report.append(f"     ref_pos intra-token distances: worst {worst:.3g} A apart (a rotation/translation is invisible here)")
    # MSA
    packed = np.asarray(N["batch.msaPacked"]).reshape(-1, T)
    nm = {"msa": packed & 0xff, "del": (packed >> 8) & 0xff, "mask": (packed >> 16) & 1}
    nm["msa"] = np.where(nm["msa"] > 127, nm["msa"] - 256, nm["msa"])
    jl = J["msa_mask"].any(-1)
    jmsa, jdel, jmask = J["msa"][jl], J["deletion_matrix"][jl], J["msa_mask"][jl]
    report.append(f"     msa rows: native {packed.shape[0]}, jax {int(jl.sum())} live (of {J['msa'].shape[0]})")
    if packed.shape[0] != jmsa.shape[0]:
        fails.append("msa rows")
    else:
        cmp("msa", nm["msa"], jmsa)
        cmp("deletion_matrix", nm["del"], jdel)
        cmp("msa_mask", nm["mask"], jmask)
    # gathers: the dense index each live slot maps to, in order
    def live_list(prefix_n, name_j):
        oi = np.asarray(N[f"batch.{prefix_n}.indices"]); om = np.asarray(N[f"batch.{prefix_n}.mask"])
        ji = J[f"{name_j}:gather_idxs"].ravel(); jm = J[f"{name_j}:gather_mask"].ravel()
        return oi, om, ji, jm
    for prefix_n, name_j, per in [("tokenAtomsToQueries", "token_atoms_to_queries", 32),
                                  ("tokensToQueries", "tokens_to_queries", 32),
                                  ("queriesToKeys", "queries_to_keys", 128), ("tokensToKeys", "tokens_to_keys", 128)]:
        oi, om, ji, jm = live_list(prefix_n, name_j)
        n_sub = int(N["batch.subsets"])
        o2, j2 = oi.reshape(n_sub, per), ji.reshape(-1, per)
        om2, jm2 = om.reshape(n_sub, per), jm.reshape(-1, per)
        # the subsets with any live slot on either side must agree, and the rest must be dead
        k = max(n_sub, j2.shape[0])
        bad = 0
        first = None
        qlive = [False] * k
        for s in range(k):
            qa = np.asarray(N["batch.tokenAtomsToQueries.mask"]).reshape(n_sub, 32)
            qb = J["token_atoms_to_queries:gather_mask"].reshape(-1, 32)
            qlive[s] = (s < n_sub and qa[s].any()) or (s < qb.shape[0] and qb[s].any())
        for s in range(k):
            if per == 128 and not qlive[s]:
                continue    # keys of a subset with no live query are read by nothing
            a_i = o2[s] if s < n_sub else np.zeros(per); a_m = om2[s] if s < n_sub else np.zeros(per)
            b_i = j2[s] if s < j2.shape[0] else np.zeros(per); b_m = jm2[s] if s < j2.shape[0] else np.zeros(per)
            diff = (a_m != b_m) | ((a_m > 0) & (a_i != b_i))
            if diff.any():
                bad += int(diff.sum())
                first = first or (s, int(np.argmax(diff)), a_i[np.argmax(diff)], a_m[np.argmax(diff)], b_i[np.argmax(diff)], b_m[np.argmax(diff)])
        report.append(f"{'ok  ' if bad == 0 else 'DIFF'} {name_j}: {bad} live slots differ" + (f" (first subset {first[0]} slot {first[1]}: native {first[2]}/{first[3]} jax {first[4]}/{first[5]})" if first else ""))
        if bad:
            fails.append(name_j)
    for prefix_n, name_j in [("queriesToTokenAtoms", "queries_to_token_atoms"), ("tokenAtomsToPseudoBeta", "token_atoms_to_pseudo_beta")]:
        # these index the FLAT query layout: compare masks, and indices where live (flat positions agree when the
        # queries layout does - checked above)
        oi, om, ji, jm = live_list(prefix_n, name_j)
        diff = (om != jm) | ((om > 0) & (oi != ji))
        report.append(f"{'ok  ' if not diff.any() else 'DIFF'} {name_j}: {int(diff.sum())} of {diff.size} differ")
        if diff.any():
            fails.append(name_j)
            if show == name_j:
                for i in np.flatnonzero(diff)[:10]:
                    print(f"   {name_j}[{i}]: native {oi[i]}/{om[i]} jax {ji[i]}/{jm[i]}")
    # templates (slot 0..3)
    if "template_aatype" in J:
        slots = int(N.get("template.templates", 0))
        ta = [N.get(f"template.{s}.aatype") for s in range(4)]
        ours = np.stack([np.asarray(t) if t is not None else np.zeros(T) for t in ta]) if any(t is not None for t in ta) else None
        if ours is not None:
            # (the native port writes a slot's aatype per pass: template.<k>.aatype, repeat counts the identical ones)
            rep = [int(N.get(f"template.{s}.repeat", 1)) for s in range(4)]
            rows = []
            for s in range(4):
                if ta[s] is not None:
                    rows += [np.asarray(ta[s])] * rep[s]
            rows = rows[:4] + [np.zeros(T)] * (4 - len(rows))
            cmp("template_aatype", np.stack(rows), J["template_aatype"])
    for r in report:
        print(r)
    print(f"{len(fails)} fields differ" if fails else "every compared field identical")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
