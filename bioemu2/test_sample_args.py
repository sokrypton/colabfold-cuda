"""Check cf-bioemu2's --seed and --samples in direct and batch jobs (af3/test_sample_args.py, for BioEmu2).

A malformed value exits 1 with its sentence (cpp/featurise/run_flags.h) and writes nothing; in a --batch it fails its
line alone, leaves the lines beside it as they were, and a line setting the defaults explicitly (the job's seed, five
samples) folds the default fold byte for byte. Fetches BioEmu2's weights as any cf-bioemu2 run does.

    python3 bioemu2/test_sample_args.py
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    cmd = [root / "cf-bioemu2", "--steps=4", "--passes=1"]
    job = "--job=job.json"
    invalid = {
        "--seed": ("", "-1", "+7", " 7", "18446744073709551616", "7x", "0x7"),
        "--samples": ("", "-1", "+2", "2 ", "999999999999", "2x", "00x"),
    }
    sentence = {"--seed": "--seed requires", "--samples": "--samples requires"}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "job.json").write_bytes((root / "fixtures/bioemu2/6mrr.json").read_bytes())   # modelSeeds [1]
        (work / "default").mkdir()
        lines = [f"default/fold.pdb {job}\n"]
        for flag, values in invalid.items():
            for value in values:
                arg = f"{flag}={value}"
                r = subprocess.run([*cmd, job, arg, "--out=bad.pdb"], cwd=work, capture_output=True, text=True, timeout=120)
                assert r.returncode == 1 and sentence[flag] in r.stderr, (arg, r.stderr[-400:])
                lines.append(f"bad{len(lines)}.pdb {job} '{arg}'\n")
            # unset, so a value a refused line leaked could not be masked by an override
            (work / flag[2:]).mkdir()
            lines.append(f"{flag[2:]}/fold.pdb {job}\n")
        (work / "explicit").mkdir()
        lines.append(f"explicit/fold.pdb {job} --seed=1 --samples=5\n")
        lines.append(f"two.pdb {job} --seed=7 --samples=2\n")
        (work / "jobs").write_text("".join(lines))
        r = subprocess.run([*cmd, "--batch=jobs"], cwd=work, capture_output=True, text=True, timeout=600)
        assert r.returncode == 1 and not list(work.glob("bad*")), (r.stdout[-400:], r.stderr[-400:])

        def outputs(folder):
            return {p.name: p.read_bytes() for p in (work / folder).glob("fold*")}

        expected = outputs("default")
        assert "fold.pdb" in expected and "fold_sample-4.pdb" in expected and "fold_sample-5.pdb" not in expected, \
            sorted(expected)
        for flag, values in invalid.items():
            assert outputs(flag[2:]) == expected, flag
            assert (r.stdout + r.stderr).count(sentence[flag]) == len(values), flag
        assert outputs("explicit") == expected
        assert (work / "two_sample-1.pdb").exists() and not (work / "two_sample-2.pdb").exists()
    print("bioemu2 sample args: ok")


if __name__ == "__main__":
    main()
