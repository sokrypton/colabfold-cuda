"""Compare final residue states with the same tower during a single-chain fold."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"esmc-300m": "ef2-fast-300m", "esmc-600m": "ef2-fast-600m",
          "esmc-6b": "ef2-fast", "esm2-3b": "chai1"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--weights-dir", type=Path, default=Path.home() / ".cache/localfold")
    args = parser.parse_args()
    seq = json.loads((ROOT / "fixtures/bioemu2/6mrr.json").read_text())["sequences"][0]["protein"]["sequence"]
    fold = MODELS[args.model]
    port = "cf-af3" if fold == "chai1" else "cf-ef2"
    for flags in (["--f32"], ["--no-fp8"], []):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            common = [f"--sequence={seq}", f"--weights-dir={args.weights_dir.resolve()}", *flags]
            subprocess.run([ROOT / port, f"--model={fold}", *common, "--save-plm-embeddings",
                            "--steps=2", "--out=fold.pdb"], check=True, cwd=work)
            subprocess.run([ROOT / "cf-plm", f"--model={args.model}", *common, "--out=solo"], check=True, cwd=work)
            if not filecmp.cmp(work / "fold_plm_embeddings.npy", work / "solo_embeddings.npy", shallow=False):
                raise AssertionError((args.model, flags))
            print("PASS", args.model, *flags)


if __name__ == "__main__":
    main()
