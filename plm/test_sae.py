"""Compare cf-plm with Biohub's FP32 encoder on identical tower states. See dev/plm.md."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import save_file

EXE = Path(__file__).resolve().parents[1] / "cf-plm"
SEQ = "ACDEFGHIKLMNPQRSTVWYX" * 3
TOL = 2e-5
CASES = [
    ("300M-sae-layer23-k64-codebook16384", 23),
    ("600M-sae-layer27-k64-codebook16384", 27),
    ("6B-sae-layer60-k64-codebook16384", 60),
    ("300M-sae-k64-codebook16384", 0),
    ("300M-sae-k64-codebook16384", 12),
    ("300M-sae-k64-codebook16384", 30),
    ("300M-sae-layer23-k16-codebook8192", 23),
    ("300M-sae-layer23-k512-codebook8192", 23),
]
HEAVY = [("300M-sae-mlp-k64-codebook131072", l) for l in (0, 12, 30)] + [
    ("600M-sae-mlp-k64-codebook131072", 12),
    ("6B-sae-mlp-k64-codebook131072", 80),
    ("6B-sae-k64-codebook16384", 0),
    ("6B-sae-k64-codebook16384", 60),
    ("6B-sae-k64-codebook131072", 60),
]


def refusals(work):
    (work / "esmc.bin.zst").touch()  # reject the SAE before opening the tower, with no cache or download
    cfg = dict(d_model=960, codebook_dim=4, k=2, available_layers=[0])
    config = work / "config.json"
    shard = work / "layer_0.safetensors"

    def reject(reason, *flags, model="esmc-300m", sae=True):
        cmd = [EXE, f"--model={model}", "--sequence=ACD", f"--weights={work}"]
        if sae:
            cmd.append(f"--sae={work}")
        r = subprocess.run([*cmd, *flags], cwd=work, capture_output=True)
        assert r.returncode == 1 and reason.encode() in r.stderr, (cmd, r.stderr)

    reject("config.json")
    reject("give --sae", "--sae=", sae=False)
    reject("give --sae", f"--sae={work}")
    reject("requires --sae", "--sae-normalize", sae=False)
    reject("--sae requires ESM-C without --graph", "--graph")
    for model in ("esm2-3b", "esm3-small"):
        reject("--sae requires ESM-C", model=model)
    config.write_text("{")
    reject("config.json")
    config.write_text('{"k":1,"k":2}')
    reject("config.json")
    for key, value in [("d_model", 1152), ("k", 0), ("k", 5), ("k", 1.5), ("codebook_dim", -1),
                       ("available_layers", [31]), ("available_layers", [0, 0]), ("available_layers", []),
                       ("model_type", "other"), ("future_flag", True), ("use_residual_update_instead_of_states", 1)]:
        config.write_text(json.dumps({**cfg, key: value}))
        reject(key)
    config.write_text(json.dumps({**cfg, "available_layers": [0, 1]}))
    reject("specify --layer")
    config.write_text(json.dumps(cfg))
    reject("layer_0.safetensors")
    reject("available_layers", "--layer=1")
    reject("only one", "--layer=0,1")
    shard.write_bytes(struct.pack("<Q", 2**64 - 1))
    reject("invalid header")
    tensors = {"W_enc": np.zeros((960, 4), dtype=np.float32), "b_dec": np.zeros(960, dtype=np.float32)}
    for name, tensor, reason in [("W_enc", np.zeros((4, 960), dtype=np.float32), "shape"),
                                ("W_dec", np.zeros((4, 960), dtype=np.float16), "F32"),
                                ("b_dec", np.zeros(960, dtype=np.float16), "F32"),
                                ("b_enc", np.zeros(4, dtype=np.float32), "unexpected tensor")]:
        save_file({**tensors, name: tensor}, shard)
        reject(reason)
    save_file({"b_dec": tensors["b_dec"]}, shard)
    reject("missing W_enc")
    save_file(tensors, shard)
    raw = shard.read_bytes()
    shard.write_bytes(raw[:-1])
    reject("--sae:")
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:start])
    for record in header.values():
        a, b = record["data_offsets"]
        record["data_offsets"] = [0, b-a]
    h = json.dumps(header).encode()
    shard.write_bytes(struct.pack("<Q", len(h)) + h + raw[start:])
    reject("overlapping")
    print("PASS refusals")


def outputs(prefix):
    return tuple(np.load(f"{prefix}_{key}.npy") for key in ("embeddings", "sae_ids", "sae_values"))


def check_selection(work, cli):
    # Legacy config, tied positives, fewer than k active features and nontrivial post-selection scaling.
    (work / "config.json").write_text(json.dumps(dict(d_model=960, codebook_dim=6, k=4, available_layers=[0])))
    shard = work / "layer_0.safetensors"
    w = np.zeros((960, 6), dtype=np.float32)
    w[0] = [0, 2, 0, 3, 2, -1]
    tensors = dict(W_enc=w, b_dec=np.full(960, -50., dtype=np.float32), W_dec=w.T.copy())
    save_file(tensors, shard)
    cmd = [*cli, "--model=esmc-300m", "--sequence=" + "ACDE" * 32 + "A", f"--sae={work}"]
    for name, flags in [("raw", []), ("identity", ["--sae-normalize"])]:
        subprocess.run([*cmd, *flags, f"--out={name}"], cwd=work, check=True)
    _, ids, v = outputs(work / "raw")
    meta = json.loads((work / "raw_sae.json").read_text())
    assert not meta["normalized"] and not meta["fasta"]
    np.testing.assert_array_equal(ids, [[3, 1, 4, 0]] * 129)
    np.testing.assert_array_equal(v[:, -1], 0)
    for a, b in zip(outputs(work / "raw"), outputs(work / "identity")):
        np.testing.assert_array_equal(a, b)
    stats = dict(max=np.array([1, 1, 1, 4, 2, 1], dtype=np.float32),
                 idf=np.array([1, 3, 1, 1, 2, 1], dtype=np.float32))
    save_file({**tensors, **stats}, shard)
    subprocess.run([*cmd, "--sae-normalize", "--out=scaled"], cwd=work, check=True)
    _, order, scaled = outputs(work / "scaled")
    assert json.loads((work / "scaled_sae.json").read_text()) == {**meta, "normalized": True}
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_allclose(scaled, v / stats["max"][ids] * stats["idf"][ids], rtol=1e-6)
    w[0].fill(1)
    save_file(tensors, shard)
    subprocess.run([*cmd, "--out=tied"], cwd=work, check=True)
    assert json.loads((work / "tied_sae.json").read_text())["encoder_fingerprint"] != meta["encoder_fingerprint"]
    np.testing.assert_array_equal(outputs(work / "tied")[1], [[0, 1, 2, 3]] * 129)
    stats["max"][0] = 0
    save_file({**tensors, **stats}, shard)
    bad = subprocess.run([*cmd, "--sae-normalize", "--out=scaled"], cwd=work, capture_output=True)
    assert bad.returncode == 1 and b"invalid max" in bad.stderr
    assert not (work / "scaled_sae.json").read_bytes()  # stale encoder identity invalidated
    print("PASS ties, zero padding, legacy config, normalization")

    # Ties span 2048-element tiles. The final tile has just three entries.
    # Make its last feature strongest before scaling and weakest afterwards.
    d = 4 * 2048 + 3
    w = np.zeros((960, d), dtype=np.float32)
    w[0, ::2] = 1
    w[0, -1] = 2
    w[-1, -2] = -1  # distinct final word in the partial upload chunk, clipped by ReLU
    maxima = np.ones(d, dtype=np.float32)
    maxima[-1] = 4
    save_file(dict(W_enc=w, b_dec=tensors["b_dec"], max=maxima), shard)
    # Check the streamed hash against a single pass in file-independent tensor order.
    fingerprint = 14695981039346656037
    for tensor in (w, tensors["b_dec"]):
        for word, in struct.iter_unpack("<Q", tensor):
            fingerprint = ((fingerprint ^ word) * 1099511628211) % (1 << 64)
    for k in (1, 512, 1024, 1025):
        # k=1024 needs several reduction passes, k=1025 uses the whole-row fallback.
        cfg = dict(d_model=960, codebook_dim=d, k=k, available_layers=[0])
        (work / "config.json").write_text(json.dumps(cfg))
        subprocess.run([*cmd, "--sae-normalize", "--out=tiles"], cwd=work, check=True)
        assert json.loads((work / "tiles_sae.json").read_text())["encoder_fingerprint"] == f"{fingerprint:016x}"
        _, ids, values = outputs(work / "tiles")
        expected = np.r_[d-1, 2*np.arange(k-1)]
        np.testing.assert_array_equal(ids, np.tile(expected, (129, 1)))
        if k > 1:
            np.testing.assert_array_equal(2 * values[:, 0], values[:, 1])
    print("PASS cross-tile ties, partial tiles, post-selection scaling and large k")


def compare(work, cli, snapshot, layer, mode):
    import torch
    from annotate_sae import CODEBOOK, MODEL
    from esm.models.esmc import EsmcConfig, EsmcModel, EsmcSaeModel

    model = "esmc-" + snapshot.name.split("-")[1].lower()
    sae = EsmcSaeModel.from_pretrained(snapshot, device="cpu", dtype=torch.float32)
    sae.initialize_layers([layer])
    cfg, module = sae.config, sae.layers[str(layer)]
    k = cfg.k
    # Use esm's own state selection, subtraction and scaling with cf-plm's states.
    # No transformer blocks are needed to run the registered SAE.
    ref = EsmcModel(EsmcConfig(hidden_size=cfg.d_model, num_attention_heads=cfg.d_model // 64, num_hidden_layers=0))
    ref.add_sae_models([module])
    layers = ref._sae_layers_to_collect()
    diff = len(layers) > 1
    cmd = [*cli, f"--model={model}", *mode]
    fasta = work / "in.fa"
    seqs = [SEQ[:7], SEQ, SEQ[3:16]]
    fasta.write_text("".join(f">r{i} more\n{s}\n" for i, s in enumerate(seqs)))
    subprocess.run([*cmd, "--fasta=in.fa", "--layer=" + ",".join(map(str, layers)), "--out=ref"], cwd=work, check=True)
    states = [np.load(work / (f"ref_layer_{l}_embeddings.npy" if diff else "ref_embeddings.npy")) for l in layers]
    if len(cfg.available_layers) > 1:
        cmd.append(f"--layer={-1 if layer == 30 and model == 'esmc-300m' else layer}")
    cmd.append(f"--sae={snapshot}")
    subprocess.run([*cmd, "--fasta=in.fa", "--out=batch"], cwd=work, check=True)
    subprocess.run([*cmd, f"--sequence={SEQ}", "--out=solo"], cwd=work, check=True)
    x, ids, values = outputs(work / "batch")
    meta = json.loads((work / "batch_sae.json").read_text())
    assert meta["model"] == model and meta["layer"] == layer and meta["residual_update"] == diff
    assert meta["fasta"] and meta["residues"] == len(x)
    assert json.loads((work / "solo_sae.json").read_text()) == {**meta, "fasta": False, "residues": len(SEQ)}
    atlas = snapshot.name == Path(MODEL).name
    assert (meta.items() >= CODEBOOK.items()) == atlas  # includes the other 6B codebook at layer 60
    assert x.shape == (sum(map(len, seqs)), cfg.d_model) and x.dtype == np.float32
    assert x.tobytes() == states[-1].tobytes()
    assert (work / "batch_ids.txt").read_text() == "r0\nr1\nr2\n"
    offs = np.load(work / "batch_offsets.npy")
    assert offs.dtype == np.int64
    np.testing.assert_array_equal(offs, np.cumsum([0, *map(len, seqs)]))
    assert ids.shape == values.shape == (offs[-1], k)
    assert ids.dtype == np.int32 and values.dtype == np.float32
    assert np.all((ids >= 0) & (ids < cfg.codebook_dim))
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    assert np.isfinite(values).all() and (values >= 0).all() and (np.diff(values, axis=1) <= 0).all()
    for a, b in zip((x, ids, values), outputs(work / "solo")):
        np.testing.assert_array_equal(a[offs[1]:offs[2]], b)
    if layer == 0 and cfg.codebook_dim == 131072:
        # At layer 0 the same residue always has the same input. Row 65 is a one-row GEMM tail.
        for prefix, n in (("full", 128), ("tail", 65)):
            subprocess.run([*cmd, f"--sequence={(SEQ*3)[:n]}", f"--out={prefix}"], cwd=work, check=True)
        for full, short in zip(outputs(work / "full"), outputs(work / "tail")):
            np.testing.assert_array_equal(full[:65], short)

    ref.cuda()
    hidden = torch.from_numpy(np.stack(states)).cuda().unsqueeze(1)
    mask = torch.ones((1, len(x)), dtype=torch.bool, device="cuda")
    expected = ref._get_sae_outputs(hidden, layers, mask)[f"layer{layer}"].to_dense()
    # PyTorch doesn't promise stable tie IDs. Check actual selected magnitudes and the
    # kth cutoff independently, including any nonzero feature omitted by the native path.
    inputs = hidden[-1, 0] - hidden[0, 0] if diff else hidden[-1, 0]
    scores = torch.relu((module._zscore_normalize_representation(inputs) - module.b_dec) @ module.W_enc)
    index = torch.from_numpy(ids).long().cuda()
    selected = scores.gather(1, index)
    target = expected.topk(k).values
    actual = torch.from_numpy(values).cuda()
    for ref_values in (selected, target):
        torch.testing.assert_close(actual, ref_values, atol=TOL, rtol=TOL)
    # If the gap is clear, the selected feature set must be identical.
    top = scores.topk(k + 1)
    boundary = top.values[:, k-1]
    clear = boundary - top.values[:, k] > TOL * (1 + boundary)
    assert torch.equal(index[clear].sort().values, top.indices[clear, :k].sort().values)
    best_missing = scores.scatter_(1, index, -1).amax(1)
    cutoff = selected.amin(1)
    assert torch.all(best_missing <= cutoff + TOL * (1 + cutoff))
    if atlas:
        assert clear.any()
        subprocess.run([*cmd, "--fasta=in.fa", "--sae-normalize", "--out=norm"], cwd=work, check=True)
        _, order, scaled = outputs(work / "norm")
        np.testing.assert_array_equal(ids, order)
        want = ref._get_sae_outputs(hidden, layers, mask, normalize_sae=True)[f"layer{layer}"].to_dense()
        torch.testing.assert_close(torch.from_numpy(scaled).cuda()[clear], want.gather(1, index)[clear],
                                   atol=TOL, rtol=TOL)
    print("PASS", snapshot.name, layer, *mode, "max abs", (selected-actual).abs().max().item(),
          "clear boundaries", int(clear.sum()), "/", len(x), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-dir", type=Path, default=Path.home() / ".cache/localfold")
    p.add_argument("--snapshots", type=Path, help="local snapshot root, one directory per repo name")
    p.add_argument("--heavy", action="store_true", help="include 131072-feature and additional 6B cases")
    p.add_argument("--refusals-only", action="store_true")
    args = p.parse_args()
    if args.heavy and not args.snapshots:
        p.error("--heavy requires --snapshots")
    cli = [EXE, f"--weights-dir={args.weights_dir.resolve()}"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        refusals(work)
        if args.refusals_only:
            return
        check_selection(work, cli)
        if not args.snapshots:
            return
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            for name, layer in CASES + (HEAVY if args.heavy else []):
                snapshot = args.snapshots.resolve() / ("ESMC-" + name)
                compare(work, cli, snapshot, layer, [])
                if name == CASES[0][0]:
                    for mode in (["--no-fp8"], ["--exact"]):
                        compare(work, cli, snapshot, layer, mode)


if __name__ == "__main__":
    main()
