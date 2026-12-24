"""Check cf-af3 sampling arguments in direct and batch jobs with a local AF3 bundle."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cmd = [root / "cf-af3", f"--weights={args.bundle.resolve()}", "--steps=8", "--recycles=1"]
    job = "--job=job.json"
    invalid = {
        "--seeds": ("2,,3", "", ",2", "2,", "-1", "2,+3", "2, 3", "18446744073709551616", "2,x", "7,7", "7,007"),
        "--seed": ("", "-1", "+7", " 7", "18446744073709551616", "7x"),
        "--samples": ("", "0", "-1", "+2", "2 ", "999999999999", "2x"),
    }
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "job.json").write_bytes((root / "fixtures/bioemu2/6mrr.json").read_bytes())
        (work / "default").mkdir()
        lines = [f"default/fold.cif {job}\n"]
        for flag, values in invalid.items():
            for value in values:
                arg = f"{flag}={value}"
                r = subprocess.run([*cmd, job, arg, "--out=bad.cif"], cwd=work, capture_output=True, text=True, timeout=60)
                assert r.returncode == 1 and flag + " requires" in r.stderr, (arg, r.stderr)
                lines.append(f"bad{len(lines)}.cif {job} '{arg}'\n")
            # Leave all three options unset so a leaked value cannot be masked by an override.
            (work / flag[2:]).mkdir()
            lines.append(f"{flag[2:]}/fold.cif {job}\n")
        lines.append(f"good.cif {job} --samples=1 --seeds=0,7\n")
        (work / "jobs").write_text("".join(lines))
        r = subprocess.run([*cmd, "--batch=jobs"], cwd=work, capture_output=True, text=True, timeout=240)
        assert r.returncode == 1 and not list(work.glob("bad*")), (r.stdout, r.stderr)

        def outputs(folder):
            return {p.name: p.read_bytes() for p in (work / folder).glob("fold*")}

        expected = outputs("default")
        assert set(expected) == {"fold.cif", "fold_confidences.json", "fold_summary_confidences.json"}
        for flag, values in invalid.items():
            assert outputs(flag[2:]) == expected, flag
            assert (r.stdout + r.stderr).count(flag + " requires") == len(values), flag
        with (work / "good_ranking_scores.csv").open() as f:
            assert [row["seed"] for row in csv.DictReader(f)] == ["0", "7"]


if __name__ == "__main__":
    main()
