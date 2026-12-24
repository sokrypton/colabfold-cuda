"""Check fold tolerances at the precision of the reported metrics."""
import ast
from decimal import Decimal
import json
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "gate-baseline.json").read_text(encoding="utf-8"))


def fold_check():
    # Importing gate.py probes the device. Compile just the tolerances and the baseline branch.
    path = HERE / "gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def names(expr):
        return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}

    limits = [n for n in tree.body if isinstance(n, ast.Assign)
              and any(key.startswith("TOL_") for key in names(n.targets[0]))]
    branch, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and names(n.test) == {"want", "write"}]
    return compile(ast.Module([*limits, branch], type_ignores=[]), str(path), "exec")


CHECK = fold_check()


def held(got, want):
    state = dict(got=got, want=want, write=False, failed=0, json=json, Decimal=Decimal)
    exec(CHECK, state)
    return state["failed"] == 0


class FoldGateTests(unittest.TestCase):
    def test_printed_boundaries(self):
        # Limits in units of the last printed digit, computed independently in decimal.
        metrics = (("plddt", 100, 50), ("ptm", 10000, 100), ("rmsd", 1000, 50),
                   ("ligand", 1000, 10), ("nucleic", 1000, 10))
        cases = dict(BASE)
        # A 0.50 pLDDT step across 64 can subtract to slightly more than 0.50.
        cases["relative"] = {"plddt": 63.51, "rmsd": 10.000}
        cases["fractional"] = {"plddt": 64.01, "rmsd": 10.099}  # 0.10099 allows 0.100 but not 0.101
        for rmsd in (5.800, 10.100, 19.400):
            cases[f"relative-equality-{rmsd}"] = {"plddt": 90.0, "rmsd": rmsd}
        for name, want in cases.items():
            for key, scale, limit in metrics:
                if want.get(key) is None:
                    continue
                center = Decimal(str(want[key])) * scale
                if key == "rmsd":
                    limit = max(limit, center / 100)
                for sign in (-1, 1):
                    for step in (int(limit) - 1, int(limit), int(limit) + 1):
                        value = (center + sign * step) / scale
                        got = dict(want)
                        got[key] = f"{value:.4f}" if key == "ptm" else float(value)
                        with self.subTest(case=name, metric=key, value=got[key]):
                            self.assertEqual(held(got, want), step <= limit)

    def test_missing_metrics(self):
        want = BASE["1qys"]
        self.assertFalse(held(dict(want, rmsd=None), want))
        self.assertTrue(held(want, {"plddt": want["plddt"]}))
        self.assertTrue(held(want, dict(want, ptm=None, rmsd=None)))
        for key in ("ligand", "nucleic", "covalent"):
            want = next(row for row in BASE.values() if key in row)
            got = dict(want)
            del got[key]
            self.assertFalse(held(got, want), key)

    def test_covalent_is_strict(self):
        want = BASE["kras-sotorasib"]
        for distance in (2.19, 2.20, 2.21):
            self.assertEqual(held(dict(want, covalent=distance), want), distance < 2.2)

    def test_iptm_is_not_compared(self):
        row = BASE["1brs-complex"]
        self.assertTrue(held(dict(row, iptm="0.9000"), dict(row, iptm="0.1000")))


if __name__ == "__main__":
    unittest.main()
