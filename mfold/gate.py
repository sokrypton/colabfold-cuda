#!/usr/bin/env python3
"""MarinFold's gate, natively: every case through ./cf-mfold from the exported weights alone - no Python model, no
torch.

    python3 mfold/gate.py [--write] [--only=<case or arm>] [--weights=<dir>] [--tmp=<dir>]

Three arms:

  contacts    the four cases in data/cases.jsonl, each scored against its ConFind contacts with MarinFold's own
              metric (precision in the top L/5, L/2 and L over pairs |i - j| >= 6, both truths), and held to its
              recorded signature. A case must also clear a floor far below its baseline, so a port that loads but
              predicts noise fails even before a baseline exists.
  repeat      one case folded twice in two fresh processes: byte-identical scores. The port must not carry a seed,
              a clock or an address into its answer.
  refusals    inputs the port must refuse by name - a sequence too short to hold a pair, one past contacts-v1's
              2000-index ring, an unknown flag, a missing weights directory.

🔴 WHAT THIS DOES NOT DO: hold the port to MarinFold's Python. That is a separate check with torch installed -
`cf-mfold --probe=<ids>` writes lp1 and lp2 for an explicit prompt, which `marinfold`'s own backend reproduces
(measured: correlation 0.998 and 0.9994, the residual that path's bf16 probabilities). This gate is what a change
here must not move: the contacts this binary predicts for these four sequences.

🔴 A BASELINE IS ONE MACHINE'S (gate_baseline.py). Another card sums the attention in another order and settles a
place or two down the ranking, so a moved number on a different GPU is a question, not a failure.
"""
import argparse
import ast
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gate_baseline

BINARY = os.path.join(os.path.dirname(HERE), "cf-mfold")
CASES = os.path.join(HERE, "data", "cases.jsonl")
# a port that loads its weights and predicts noise scores about 0.1 here; every case is above 0.45 on both truths
FLOOR = 0.35
TOL = 0.02      # (the attention's order of summation moves a borderline pair between runs of different builds)


def cases():
    with open(CASES) as f:
        return [json.loads(line) for line in f]


def run(seq, out, weights, extra=()):
    cmd = [BINARY, "--seq=" + seq, "--out=" + out, "--name=gate"]
    if weights:
        cmd.append("--weights=" + weights)
    cmd += list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def precision(pairs, truth, L, cut):
    """MarinFold's: the fraction of the top `cut` predicted pairs that are contacts (pairs are 1-based)."""
    want = {(int(i), int(j)) for i, j in truth}
    top = pairs[:cut]
    return sum(1 for i, j in top if (i - 1, j - 1) in want) / max(1, len(top))


def fold(c, out, weights):
    r = run(c["sequence"], out, weights)
    if r.returncode != 0:
        sys.exit("%s: cf-mfold exited %d (%s)" % (out, r.returncode, (r.stderr or r.stdout).strip()[-200:]))


def read_pairs(path, L):
    """Without --top every eligible pair must occur exactly once, highest score first."""
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict) or type(d.get("n_residues")) is not int or d["n_residues"] != L:
        raise ValueError("expected %d residues" % L)
    pairs, scores = d.get("pairs"), d.get("score")
    n = (L - 6) * (L - 5) // 2
    if not isinstance(pairs, list) or len(pairs) != n or not isinstance(scores, list) or len(scores) != n:
        raise ValueError("expected %d pairs and scores" % n)
    seen = set()
    previous = math.inf
    for pair, score in zip(pairs, scores):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid pair")
        i, j = pair
        if type(i) is not int or type(j) is not int or not (1 <= i < j <= L and j - i >= 6) or (i, j) in seen:
            raise ValueError("invalid or duplicate pair %s" % pair)
        seen.add((i, j))
        if type(score) not in (int, float) or not math.isfinite(score) or score > previous:
            raise ValueError("expected finite, non-increasing scores")
        previous = score
    return pairs


def contacts_arm(selected, weights, tmp):
    rows, bad = {}, []
    for c in selected:
        out = os.path.join(tmp, c["case"])
        fold(c, out, weights)
        try:
            if c["L"] != len(c["sequence"]):
                raise ValueError("case length does not match sequence")
            pairs = read_pairs(os.path.join(out, "contacts.json"), c["L"])
        except (OSError, ValueError, OverflowError) as e:
            bad.append("%s: contacts.json: %s" % (c["case"], e))
            continue
        sig = {}
        for truth, name in ((c["contacts_full"], "full"), (c["contacts_native"], "native")):
            for cut, label in ((max(1, c["L"] // 5), "L5"), (max(1, c["L"] // 2), "L2"), (c["L"], "L")):
                sig["%s_%s" % (name, label)] = round(precision(pairs, truth, c["L"], cut), 4)
        rows[c["case"]] = sig
        if sig["full_L5"] < FLOOR:
            bad.append("%s: full P@L/5 %.3f is under the floor %.2f - the port is not predicting contacts"
                       % (c["case"], sig["full_L5"], FLOOR))
        print("  %-8s L=%3d  full %.3f / %.3f / %.3f   native %.3f / %.3f / %.3f"
              % (c["case"], c["L"], sig["full_L5"], sig["full_L2"], sig["full_L"],
                 sig["native_L5"], sig["native_L2"], sig["native_L"]))
    return rows, bad


def read_scores(path, L):
    """Check openNpy's v1, little-endian float32 matrix before comparing the whole file."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 10 or data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("invalid NPY signature")
    end = 10 + int.from_bytes(data[8:10], "little")
    if end % 16 or len(data) != end + 4 * L * L or data[end - 1:end] != b"\n":
        raise ValueError("invalid NPY header or payload length")
    header = ast.literal_eval(data[10:end].decode("ascii"))
    if (header != {"descr": "<f4", "fortran_order": False, "shape": (L, L)}
            or header["fortran_order"] is not False or any(type(n) is not int for n in header["shape"])):
        raise ValueError("expected a %d x %d float32 matrix" % (L, L))
    if any(not math.isfinite(x) for x, in struct.iter_unpack("<f", data[end:])):
        raise ValueError("non-finite score")
    return data


def repeat_arm(c, weights, tmp):
    scores = []
    for tag in ("rep-a", "rep-b"):
        out = os.path.join(tmp, tag)
        fold(c, out, weights)
        try:
            scores.append(read_scores(os.path.join(out, "score.npy"), len(c["sequence"])))
        except (OSError, ValueError, SyntaxError, TypeError) as e:
            return ["repeat: %s/score.npy: %s" % (tag, e)]
    x, y = scores
    print("  %s folded twice: %s" % (c["case"], "identical" if x == y else "DIFFERENT"))
    return [] if x == y else ["repeat: two folds of %s differ" % c["case"]]


def refusals_arm(seq, weights, tmp):
    want = [("MKFLV", "too short", ["too short"]),
            ("A" * 2001, "past the ring", ["ring"]),
            (seq, "unknown flag", ["unknown flag"], ["--nonsense"]),
            (seq, "no weights", ["export them first"], [], "/nonexistent-weights")]
    bad = []
    for spec in want:
        s, label, expect = spec[0], spec[1], spec[2]
        extra = spec[3] if len(spec) > 3 else []
        w = spec[4] if len(spec) > 4 else weights
        r = run(s, os.path.join(tmp, "refuse"), w, extra)
        said = (r.stderr or "") + (r.stdout or "")
        ok = r.returncode != 0 and any(e in said for e in expect)
        print("  %-14s %s" % (label, "refused" if ok else "NOT REFUSED"))
        if not ok:
            bad.append("refusals: %s was not refused by name (exit %d)" % (label, r.returncode))
    return bad


def read_baseline(path):
    try:
        with open(path) as f:
            base = json.load(f)
    except FileNotFoundError:
        return {}
    if not isinstance(base, dict):
        raise ValueError("expected a mapping of cases")
    for case, record in base.items():
        for key in ("full_L5", "full_L2", "full_L", "native_L5", "native_L2", "native_L"):
            v = record.get(key) if isinstance(record, dict) else None
            if type(v) not in (int, float) or not 0 <= v <= 1 or not math.isfinite(v):
                raise ValueError("invalid baseline for %s %s" % (case, key))
    return base


def write_baseline(path, base):
    tmp = tempfile.NamedTemporaryFile("w", dir=os.path.dirname(path), delete=False)
    try:
        with tmp:
            json.dump(base, tmp, indent=1, sort_keys=True, allow_nan=False)
            tmp.flush()
        os.replace(tmp.name, path)
    except BaseException:
        os.unlink(tmp.name)
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true", help="re-record this machine's baseline")
    p.add_argument("--only", help="one arm (contacts, repeat, refusals) or one case")
    p.add_argument("--weights", default="", help="the exported weights (default weights/mfold/ beside the binary)")
    p.add_argument("--tmp", default="/tmp/mfold-gate")
    a = p.parse_args()
    data = cases()
    selected = [c for c in data if a.only in (None, "contacts", c["case"])]
    if a.only not in (None, "contacts", "repeat", "refusals") and not selected:
        sys.exit("unknown --only=%s" % a.only)
    if not data:
        sys.exit("no cases in %s" % CASES)
    if not os.path.exists(BINARY):
        sys.exit("no %s: build it first with `bash build.sh mfold`" % BINARY)
    path = gate_baseline.cuda_baseline(HERE, write=a.write)
    try:
        base = read_baseline(path)
    except (OSError, ValueError) as e:
        sys.exit("%s: %s" % (path, e))

    os.makedirs(a.tmp, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=a.tmp)
    print("outputs: %s" % tmp)
    if selected:
        print("contacts")
    rows, bad = contacts_arm(selected, a.weights, tmp)
    ran = len(rows)
    if a.only in (None, "repeat"):
        print("repeat")
        bad += repeat_arm(data[0], a.weights, tmp)
        ran += 1
    if a.only in (None, "refusals"):
        print("refusals")
        bad += refusals_arm(data[0]["sequence"], a.weights, tmp)
        ran += 1
    if not ran and not bad:
        sys.exit("no checks ran")

    if not a.write:
        for case, sig in rows.items():
            if case not in base:
                print("  (%s has no baseline: --write records it)" % case)
                continue
            for k, v in sig.items():
                was = base[case][k]
                if not math.isfinite(v) or abs(v - was) > TOL:
                    bad.append("%s %s: %.4f, baseline %.4f" % (case, k, v, was))
    if bad:
        print("\nFAILED")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    if a.write and rows:
        base.update(rows)
        try:
            write_baseline(path, base)
        except (OSError, ValueError) as e:
            sys.exit("cannot write %s: %s" % (path, e))
        print("wrote %s" % path)
    print("\nok")


if __name__ == "__main__":
    main()
