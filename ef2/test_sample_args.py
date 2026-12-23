"""Check cf-ef2's --seed and --samples in direct and batch jobs (af3/test_sample_args.py, for ESMFold2).

A malformed value exits 1 with its sentence (cpp/featurise/run_flags.h) and writes nothing; in a --batch it fails its
line alone, leaves the lines beside it as they were, and a line setting the defaults explicitly folds the default fold
byte for byte. Fetches ef2-fast-600m's weights as any cf-ef2 run does.

    python3 ef2/test_sample_args.py
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"


def main():
    root = Path(__file__).resolve().parents[1]
    cmd = [root / "cf-ef2", "--steps=8", "--passes=1"]
    job = f"--sequence={SEQ}"
    invalid = {
        "--seed": ("", "-1", "+7", " 7", "18446744073709551616", "7x", "0x7"),
        "--samples": ("", "0", "-1", "+2", "2 ", "999999999999", "2x"),
    }
    sentence = {"--seed": "--seed requires", "--samples": "--samples requires"}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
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
        # (ef2 takes at most 64 samples: refused with its own sentence)
        r = subprocess.run([*cmd, job, "--samples=65", "--out=bad.pdb"], cwd=work, capture_output=True, text=True, timeout=120)
        assert r.returncode == 1 and "--samples=N takes 1 <= N <= 64" in r.stderr, r.stderr[-400:]
        lines.append(f"bad{len(lines)}.pdb {job} --samples=65\n")
        (work / "explicit").mkdir()
        lines.append(f"explicit/fold.pdb {job} --seed=0 --samples=1\n")
        lines.append(f"two.pdb {job} --seed=7 --samples=2\n")
        (work / "jobs").write_text("".join(lines))
        r = subprocess.run([*cmd, "--batch=jobs"], cwd=work, capture_output=True, text=True, timeout=600)
        assert r.returncode == 1 and not list(work.glob("bad*")), (r.stdout[-400:], r.stderr[-400:])

        def outputs(folder):
            return {p.name: p.read_bytes() for p in (work / folder).glob("fold*")}

        expected = outputs("default")
        assert set(expected) == {"fold.pdb", "fold_confidences.json", "fold_summary_confidences.json"}, set(expected)
        for flag, values in invalid.items():
            assert outputs(flag[2:]) == expected, flag
            assert (r.stdout + r.stderr).count(sentence[flag]) == len(values), flag
        assert outputs("explicit") == expected
        assert (work / "two_sample1.pdb").exists() and not (work / "two_sample2.pdb").exists()
    print("ef2 sample args: ok")


if __name__ == "__main__":
    main()
