from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import score


def ca_line(chain, num, x, name="ALA", ins=" ", alt=" ", record="ATOM"):
    return (f"{record:<6}{1:5}  CA {alt}{name:>3} {chain}{num:4}{ins}   "
            f"{x:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n")


class ScorePdbTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_first_model_and_insertions(self):
        path = self.tmp / "models.pdb"
        path.write_text("MODEL        1\n" + ca_line("Z", 11, 8) + ca_line("Z", 10, 0) +
                        ca_line("Z", 10, 4, ins="A", alt="A") + ca_line("Z", 10, 5, ins="A", alt="B") +
                        "ENDMDL\nMODEL        2\n" + ca_line("Z", 12, 12) + ca_line("X", 1, 0) + "ENDMDL\n")
        a = score.ca(path)
        self.assertEqual(set(a), {10, (10, "A"), 11})
        self.assertEqual(score.ca(path, "X"), {})
        self.assertEqual([xyz[0] for xyz in score.paired(a, a)[2]], [0, 4, 8])

    def test_complex_uses_observed_chains(self):
        pred = self.tmp / "pred.pdb"
        ref = self.tmp / "ref.pdb"
        pred.write_text(ca_line("L", 1, 9, "LIG", record="HETATM") +
                        ca_line("Z", 1, 0) + ca_line("3", 1, 4, "GLY"))
        ref.write_text(ca_line("A", 1, 4, "GLY") + ca_line("B", 1, 0))
        with patch.object(sys, "argv", ["score.py", str(pred), str(ref), "B,A"]), redirect_stdout(StringIO()) as out:
            with self.assertRaises(SystemExit) as done:
                score.main()
        self.assertEqual(done.exception.code, 0)
        self.assertIn("complex CA RMSD 0.000 A over 2", out.getvalue())
        self.assertIn("CA-CA median -", out.getvalue())

    def test_one_residue_has_no_spacing(self):
        path = self.tmp / "single.pdb"
        path.write_text(ca_line("A", 1, 1))
        with patch.object(sys, "argv", ["score.py", str(path), str(path)]), redirect_stdout(StringIO()) as out:
            score.main()
        self.assertIn("CA-CA median - min - max -", out.getvalue())


class ScoreKabschTests(unittest.TestCase):
    def test_pure_python_rejects_nan_and_inf_coordinates(self):
        saved_np = score.np
        try:
            score.np = None
            ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            nan_pred = [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            inf_pred = [[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            with self.assertRaises(ValueError):
                score.kabsch_rmsd(nan_pred, ref)
            with self.assertRaises(ValueError):
                score.kabsch_rmsd(inf_pred, ref)
            self.assertAlmostEqual(score.kabsch_rmsd(ref, ref), 0.0, places=9)
        finally:
            score.np = saved_np

    def test_numpy_path_rejects_nan_when_available(self):
        if score.np is None:
            self.skipTest("numpy not installed")
        ref = score.np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        nan_pred = score.np.array([[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            score.kabsch_rmsd(nan_pred, ref)


if __name__ == "__main__":
    unittest.main()
