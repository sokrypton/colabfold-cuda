#!/usr/bin/env python3
"""CPU-only unit tests for dev/ptxas_unit.py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ptxas_unit as pu


SAMPLE_PTXAS = """
ptxas info    : (C7520) Potential Performance Loss: wgmma.mma_async instructions are serialized in the function '_ZZ6kernB_iPfENKUlvE_clEv'
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z6kernA_iPf' for 'sm_90a'
ptxas info    : Function properties for _Z6kernA_iPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 2 barriers, 32768 bytes smem, 448 bytes cmem[0]
ptxas info    : Compile time = 4.250 ms
ptxas info    : Compiling entry function '_Z6kernB_iPf' for 'sm_90a'
ptxas warning : Registers are spilled to local memory in function '_Z6kernB_iPf', 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Function properties for _Z6kernB_iPf
    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 168 registers, used 3 barriers, 65536 bytes smem, 512 bytes cmem[0]
ptxas info    : Compile time = 30.500 ms
ptxas info    : Function properties for _ZZ6kernB_iPfENKUlvE_clEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
"""


class TestPtxasUnit(unittest.TestCase):
    def test_normalize_arch(self):
        self.assertEqual(pu.normalize_arch("90"), "90a")
        self.assertEqual(pu.normalize_arch("sm_90a"), "90a")
        self.assertEqual(pu.normalize_arch("9.0"), "90a")
        self.assertEqual(pu.normalize_arch("8.9"), "89")
        self.assertEqual(pu.normalize_arch("120"), "120a")
        with self.assertRaises(ValueError):
            pu.normalize_arch("sm_90;rm -rf /")

    def test_parse_and_sort(self):
        kernels, warnings = pu.parse_ptxas_output(SAMPLE_PTXAS)
        self.assertEqual(len(kernels), 2)
        self.assertEqual(len(warnings), 2)
        by_spills = pu.sort_kernels(kernels, "spills")
        self.assertEqual(by_spills[0]["mangled"], "_Z6kernB_iPf")
        self.assertEqual(by_spills[0]["regs"], 168)
        self.assertEqual(by_spills[0]["stack"], 32)
        self.assertEqual(by_spills[0]["spill_stores"], 16)
        self.assertEqual(by_spills[0]["spill_loads"], 24)
        self.assertEqual(by_spills[0]["smem"], 65536)
        self.assertAlmostEqual(by_spills[0]["compile_ms"], 30.5)
        self.assertEqual(len(by_spills[0]["warnings"]), 2)
        self.assertEqual(by_spills[1]["mangled"], "_Z6kernA_iPf")
        self.assertEqual(by_spills[1]["regs"], 128)
        self.assertEqual(by_spills[1]["smem"], 32768)
        self.assertAlmostEqual(by_spills[1]["compile_ms"], 4.25)
        by_compile = pu.sort_kernels(kernels, "compile")
        self.assertEqual(by_compile[0]["mangled"], "_Z6kernB_iPf")

    def test_cli_validation(self):
        with tempfile.TemporaryDirectory() as td:
            dummy = Path(td) / "a.cu"
            dummy.write_text("")
            self.assertEqual(pu.main([str(dummy), "--top", "0"]), 1)
            self.assertEqual(pu.main([str(dummy), "--filter", "["]), 1)

    def test_diff(self):
        base, _ = pu.parse_ptxas_output(SAMPLE_PTXAS)
        cur = json.loads(json.dumps(base))
        cur[1]["regs"] = 144
        cur[1]["spill_stores"] = 0
        diff = pu.format_diff(base, cur)
        self.assertIn("regs:168->144(-24)", diff)
        self.assertIn("spill_stores:16->0(-16)", diff)
        self.assertEqual(pu.format_diff(base, base), "Diff: 0 kernel resource changes.")

    def test_build_cmd(self):
        root = Path("/tmp/repo")
        unit = root / "af3/src/goutw90_tu.cu"
        cmd = pu.build_nvcc_cmd("/usr/local/cuda/bin/nvcc", root, unit, Path("/tmp/a.o"), "90a", ["LF_GOUTW90=1"], None, True)
        self.assertIn("--use_fast_math", cmd)
        self.assertIn("-Xptxas", cmd)
        self.assertIn("-v", cmd)
        self.assertIn("--split-compile=0", cmd)
        self.assertIn("-DLF_GOUTW90=1", cmd)


if __name__ == "__main__":
    unittest.main()
