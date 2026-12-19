"""Prepare local FP32 SDK references or check a native build against them."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def references(snapshot, dest):
    import torch
    from esm import pretrained
    from esm.sdk.api import ESMProtein
    from esm.utils.constants import esm3

    pretrained.data_root = esm3.data_root = lambda _: snapshot.resolve()
    model = pretrained.ESM3_sm_open_v0("cpu").float().cuda().eval()
    protein = ESMProtein.from_pdb(str(snapshot / "data/1utn.pdb"))
    seq = protein.sequence
    xyz = protein.coordinates.cpu()
    dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, sequence, coords in [
            ("S", seq, None), ("SX", seq, xyz),
            ("short", seq[:10], xyz[:10].clone()),
            ("sparse", seq[:32], xyz[:32].clone()),
            ("chunk", seq + seq[:40], torch.cat((xyz, xyz[:40] + 150))),
        ]:
            if name == "sparse":
                coords[4:28] = float("nan")
            if name == "chunk":
                coords[10] = float("nan")
            payload = dict(sequence=sequence)
            tokens = model.encode(ESMProtein(sequence=sequence, coordinates=coords))
            args = dict(sequence_tokens=tokens.sequence[None])
            if coords is not None:
                payload["coordinates"] = [[a.tolist() if a.isfinite().all() else None for a in row] for row in coords]
                args.update(structure_tokens=tokens.structure[None], structure_coords=tokens.coordinates[None],
                            per_res_plddt=tokens.coordinates.isfinite().all(-1).any(-1).float()[None])
            (dest / (name + ".json")).write_text(json.dumps(payload, allow_nan=False))
            output = model(**args).embeddings[0, 1:-1]
            np.save(dest / (name + ".npy"), output.cpu().numpy())


def check_storage(blob, int8):
    # Inspect the records actually used by the loader, including a pre-existing cache.
    blob = blob.resolve()
    dtypes = {}
    for shard in blob.with_name(blob.name + ".raw").glob("[0-9]*"):
        with shard.open("rb") as f:
            while header := f.read(20):
                scope, name, dtype, rank, size = struct.unpack("<5i", header)
                key = f.read(scope).decode() + "/" + f.read(name).decode()
                dtypes[key] = f.read(dtype).decode()
                f.seek(4 * rank + size, os.SEEK_CUR)
    matrices = {f"blocks/{i}/{layer}/weights" for i in range(48)
                for layer in ("qkv", "attn_out", "fc1", "fc2")}
    assert all(dtypes.get(k) == ("int8" if int8 else "uint16") for k in matrices), "wrong projection dtype"
    scales = {k + "__q_scale" for k in matrices} if int8 else set()
    assert {k for k in dtypes if k.endswith("__q_scale")} == scales
    assert all(dtypes[k] == "float32" for k in scales)


ESM3_SINCE = "e469ca1e7cb5c2fe0a86d80aeb873b2f4ded5438"   # (cpp/featurise/fetch.h: the esm3 entry's since)


def check(bundle, refs, work, int8, require_bf16):
    blob = bundle / ("esm3.int8.bin.zst" if int8 else "esm3.bin.zst")
    if list(bundle.glob("*.bin.zst")) != [blob] or (bundle / "manifest.json").exists():
        raise ValueError(f"expected a separate directory containing only {blob.name} as the weight bundle")
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    cli = [exe, "--model=esm3-small", f"--weights={bundle.resolve()}"]
    for name in ["S", "SX", "short", "sparse", "chunk"]:
        path = (refs / (name + ".json")).resolve()
        data = json.loads(path.read_text())
        seq = data["sequence"]
        arg = "--sequence=" + seq if name == "S" else f"--input={path}"
        y = np.load(refs / (name + ".npy"))
        for mode in ("exact", "fast"):
            prefix = name + mode
            run = subprocess.run([*cli, arg, "--" + mode, "--out=" + prefix], cwd=work, stderr=subprocess.PIPE)
            assert run.returncode == 0, run.stderr.decode()
            if name == "S" and mode == "exact":
                check_storage(blob, int8)
            x = np.load(work / (prefix + "_embeddings.npy"))
            assert x.shape == y.shape == (len(seq), 1536) and x.dtype == np.float32
            if mode == "exact":
                exact = x
            elif b"using FP32" in run.stderr:
                np.testing.assert_array_equal(x, exact)
                print(name, "FP32 fallback")
                assert not require_bf16, run.stderr.decode()
            else:
                assert not np.array_equal(x, exact), "fast matched exact without reporting fallback"
            err = np.linalg.norm(x-y) / np.linalg.norm(y)
            print(name, mode, x.shape, "relative L2", err)
            assert err < (0.02 if int8 else 1e-4 if mode == "exact" else 0.005)
        if name == "SX":
            data["coordinates"] = [row[:3] for row in data["coordinates"]]
            (work / "bb.json").write_text(json.dumps(data))
            subprocess.run([*cli, "--input=bb.json", "--out=bb"], cwd=work, check=True)
            np.testing.assert_array_equal(x, np.load(work / "bb_embeddings.npy"))
    assert len(list(work.glob("*.npy"))) == 11
    cache = work / ".cache/localfold/af3am-esm3"
    cache.mkdir(parents=True)
    args = [exe, "--model=esm3-small", "--input=" + str((refs / "SX.json").resolve())]
    root = f"--weights-dir={cache.parent}"
    for flags in ([root, cli[-1]], [cli[-1], "--fasta=x.fa"], [cli[-1], "--layer=1"]):
        result = subprocess.run([*args, *flags], cwd=work, capture_output=True)
        assert result.returncode == 1 and b"cf-plm:" in result.stderr
    # --exact is retired (af3/src/common.cuh processSettings): refused by name, before anything runs
    result = subprocess.run([*args, cli[-1], "--exact"], cwd=work, capture_output=True)
    assert result.returncode == 1 and b"--exact is retired" in result.stderr
    if int8:
        # the cache as cf-plm's fetch leaves it (fetch.h: the int8 blob and its .source), so nothing is downloaded
        (cache / blob.name).symlink_to(blob.resolve())
        (cache / ".source").write_text(f"https://huggingface.co/sokrypton/af3-any-model/resolve/{ESM3_SINCE}/lm/{blob.name}")
        for flags, home in [([], work), ([root], work / "empty")]:
            subprocess.run([*args, *flags, "--out=cached"], cwd=work, env=dict(os.environ, HOME=str(home)), check=True)
            check_storage(cache / blob.name, int8)
            cached = work / "cached_embeddings.npy"
            np.testing.assert_array_equal(np.load(cached), np.load(work / "SXfast_embeddings.npy"))
            cached.unlink()
    for data in ('{"sequence":"X","coordinates":[]}', '{"sequence":"X","coordinates":[[1,2,3]]}',
                 '{"sequence":"X","sequence":"X"}', '{"sequence":"A|A"}'):
        (work / "bad.json").write_text(data)
        result = subprocess.run([*cli, "--input=bad.json"], cwd=work, capture_output=True)
        assert result.returncode == 1 and b"cf-plm:" in result.stderr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path)
    mode.add_argument("--bundle", type=Path)
    parser.add_argument("--int8", action="store_true", help="check the optional quantized bundle")
    parser.add_argument("--require-bf16", action="store_true", help="fail if fast falls back to FP32")
    args = parser.parse_args()
    if args.snapshot:
        references(args.snapshot, args.refs)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.bundle, args.refs, Path(tmp), args.int8, args.require_bf16)
