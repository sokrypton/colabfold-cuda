"""Both resident gate arms must notice missing references without a GPU."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrerequisiteTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.object(sys, "path", sys.path.copy()))
        stack.enter_context(mock.patch.object(sys, "argv", ["gate.py"]))
        self.helpers = load("served", HERE.parent / "served.py")
        stack.enter_context(mock.patch.dict(sys.modules, {"gate_baseline": mock.Mock(), "served": self.helpers}))
        self.gate = load("gate", HERE / "gate.py")
        self.gate.TMP = tmp
        self.gate.fold_cases = lambda weights: {}
        self.start = Path(tmp) / "6mrr.pdb"
        self.cold = Path(tmp) / "6mrr-propagate-edm_gd.pdb"
        self.output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(mock.patch.object(self.helpers.subprocess, "Popen", side_effect=AssertionError))

    def test_missing_cold_fold_reaches_both_reference_checks(self):
        self.start.touch()
        for arm in (self.gate.batch_arm, self.gate.served_arm):
            with self.subTest(arm=arm.__name__):
                self.output.seek(0)
                self.output.truncate()
                self.assertEqual(arm("weights"), 1)
                self.assertIn("6mrr-propagation-edm_gd: no cold fold", self.output.getvalue())

    def test_missing_start_fails_even_when_helpers_succeed(self):
        self.cold.touch()
        with mock.patch.object(self.helpers, "served", return_value=[]), \
             mock.patch.object(self.helpers, "batch_arm", return_value=0):
            for arm in (self.gate.served_arm, self.gate.batch_arm):
                with self.subTest(arm=arm.__name__):
                    self.output.seek(0)
                    self.output.truncate()
                    self.assertEqual(arm("weights"), 1)
                    self.assertIn("no --propagate-from start", self.output.getvalue())
            self.start.touch()
            self.assertEqual(self.gate.served_arm("weights"), 0)
            self.assertEqual(self.gate.batch_arm("weights"), 0)


if __name__ == "__main__":
    unittest.main()
