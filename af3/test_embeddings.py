"""GPU regression test using the repository fixture and a local AF3 bundle."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--family", default="af3")
    parser.add_argument("--f32", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "features").mkdir()
        family = f"--family={args.family}"
        fixture = root / "fixtures/bioemu2/6mrr.json"
        source = f"--job={fixture}"
        if args.family != "af3":
            source = "--sequence=" + json.loads(fixture.read_text())["sequences"][0]["protein"]["sequence"]
        subprocess.run([root / "cpp/featurise/af3-featurise", "features", "--no-weights", family, source],
                       cwd=work, check=True)
        base = [root / "cf-af3", "features", f"--weights={args.bundle.resolve()}",
                family, *(["--f32"] if args.f32 else []), "--no-fp8", "--recycles=1", "--steps=2", "--seed=1"]
        runs = [("full", ["--save-embeddings", "--save-distogram"]), ("only", ["--embeddings-only"]),
                ("early", ["--embeddings-only", "--save-distogram"])]
        for name, flags in runs:
            run = subprocess.run([*base, *flags, f"--out={name}.pdb"], cwd=work, stdout=subprocess.PIPE, check=True)
            if name == "only":
                used_bf16 = b"the pair in bf16" in run.stdout
        for kind in ("pair", "single"):
            suffix = f"_{kind}_embeddings.npy"
            if not filecmp.cmp(work / ("full" + suffix), work / ("only" + suffix), shallow=False):
                raise AssertionError(f"{kind} output changed")
        if sorted(p.name for p in work.glob("only*")) != [
            "only_pair_embeddings.npy", "only_single_embeddings.npy"
        ]:
            raise AssertionError("unexpected side effects")
        # The distogram head reads only the trunk's pair, so stopping at the trunk writes the file a fold writes.
        for kind in ("pair_embeddings", "single_embeddings", "distogram"):
            if not filecmp.cmp(work / f"full_{kind}.npy", work / f"early_{kind}.npy", shallow=False):
                raise AssertionError(f"{kind} changed with --embeddings-only --save-distogram")
        if len(list(work.glob("early*"))) != 3:
            raise AssertionError("unexpected side effects with --save-distogram")
        pair = subprocess.run([*base, "--embeddings-only", "--pair-precision=fp32", "--out=fp32"],
                              cwd=work, capture_output=True, check=True)
        assert b"the pair in fp32" in pair.stdout and b"the pair in bf16" not in pair.stdout
        for kind in ("pair", "single"):
            suffix = f"_{kind}_embeddings.npy"
            original, selected = work / ("only" + suffix), work / ("fp32" + suffix)
            assert original.stat().st_size == selected.stat().st_size
            if args.f32:
                assert filecmp.cmp(original, selected, shallow=False)
            elif used_bf16 and kind == "pair":
                assert not filecmp.cmp(original, selected, shallow=False), "pair stayed at BF16"
        presets = ("--defaults", "--af3-defaults") if args.family == "af3" else ()
        for preset in presets:
            cmd = [*base, "--embeddings-only", preset, f"--out={preset[2:]}.pdb"]
            result = subprocess.run(cmd, cwd=work, capture_output=True)
            if not result.returncode or b"--embeddings-only requires one sample" not in result.stderr:
                raise AssertionError(preset)
            subprocess.run([*cmd, "--samples=1"], cwd=work, check=True)
            for kind in ("pair", "single"):
                suffix = f"_{kind}_embeddings.npy"
                if not filecmp.cmp(work / ("only" + suffix), work / (preset[2:] + suffix), shallow=False):
                    raise AssertionError((preset, kind))
        for flags in [["--pair-precision=fp32"], ["--embeddings-only", "--samples=2"]]:
            result = subprocess.run([*base, *flags, "--out=invalid.pdb"], cwd=work, capture_output=True)
            if not result.returncode or b"--embeddings-only" not in result.stderr:
                raise AssertionError(flags)


if __name__ == "__main__":
    main()
