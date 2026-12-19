"""Check cf-plm --graph against eager ESM-C FASTA inference on the same GPU."""
import argparse
import filecmp
from pathlib import Path
import random
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--model", default="esmc-300m")
    args = parser.parse_args()
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    cli = [exe, "--model=" + args.model, "--weights=" + str(args.weights.resolve())]
    rng = random.Random(42)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Grow scratch, then return to the original length with new tokens.
        with (work / "test.fa").open("w") as f:
            for i, n in enumerate([15]*7 + [223]*3 + [15]*4 + [8]):
                print(f">r{i}", "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=n)), sep="\n", file=f)
        for invalid in (["--model=esmc-300m", "--sequence=ACD"], ["--model=esm2-3b", "--fasta=test.fa"]):
            result = subprocess.run([exe, "--graph", *invalid], cwd=work, capture_output=True)
            assert result.returncode and b"--graph requires" in result.stderr
        for flags in ([], ["--no-fp8"], ["--f32"]):
            for layer in (0, 12, -1):
                cmd = [*cli, *flags, f"--layer={layer}", "--fasta=test.fa"]
                subprocess.run([*cmd, "--out=eager"], cwd=work, check=True)
                run = subprocess.run([*cmd, "--graph", "--out=replay"], cwd=work, capture_output=True)
                assert not run.returncode and run.stderr.count(b"replaying ESM-C") == 3, run.stderr
                for kind in ("embeddings.npy", "offsets.npy", "ids.txt"):
                    assert filecmp.cmp(work / ("eager_" + kind), work / ("replay_" + kind), shallow=False), (flags, layer, kind)


if __name__ == "__main__":
    main()
