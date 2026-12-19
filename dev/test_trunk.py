"""Compare trunk exports from a full fold and the early exit."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", choices=["af2", "af3", "ef2"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path.home() / ".cache/localfold")
    args = parser.parse_args()
    seq = json.loads((ROOT / "fixtures/bioemu2/6mrr.json").read_text())["sequences"][0]["protein"]["sequence"]
    cli = [ROOT / ("cf-" + args.port), "--model=" + args.model, "--sequence=" + seq,
           "--weights-dir=" + str(args.weights_dir.resolve())]
    if args.port != "af2":
        cli += ["--steps=2", "--seed=1"]
    single = "single_inputs" if args.port == "ef2" else "single_embeddings"
    for flags in (["--f32"], ["--no-fp8"], []):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name, flag in [("full", "--save-embeddings"), ("only", "--embeddings-only")]:
                subprocess.run([*cli, *flags, flag, "--out=" + name + ".pdb"], cwd=work, check=True)
            if not (work / "full.pdb").is_file() or (work / "only.pdb").exists():
                raise AssertionError("incorrect structure output")
            for key in (single, "pair_embeddings"):
                suffix = "_" + key + ".npy"
                if not filecmp.cmp(work / ("full" + suffix), work / ("only" + suffix), shallow=False):
                    raise AssertionError((args.model, flags, key))
            print("PASS", args.model, *flags)


if __name__ == "__main__":
    main()
