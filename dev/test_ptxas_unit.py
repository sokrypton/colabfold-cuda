#!/usr/bin/env python3
"""CPU-only unit tests for dev/ptxas_unit.py."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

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
        cur[1]["barriers"] = 5
        cur[1]["cmem0"] = 640
        diff = pu.format_diff(base, cur)
        self.assertIn("regs:168->144(-24)", diff)
        self.assertIn("barriers:3->5(+2)", diff)
        self.assertIn("spill_stores:16->0(-16)", diff)
        self.assertIn("cmem0:512->640(+128)", diff)
        self.assertEqual(pu.format_diff(base, base), "Diff: 0 kernel resource changes.")

    def test_interleaved_warning_attribution(self):
        # Diagnostic naming kernB appearing after kernA's resource lines must attach to kernB, not kernA.
        interleaved = """
ptxas info    : Compiling entry function '_Z6kernA_iPf' for 'sm_90a'
ptxas info    : Function properties for _Z6kernA_iPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 2 barriers
ptxas info    : (C7520) Potential Performance Loss: wgmma.mma_async instructions are serialized in the function '_Z6kernB_iPf'
ptxas info    : Compiling entry function '_Z6kernB_iPf' for 'sm_90a'
ptxas info    : Function properties for _Z6kernB_iPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers, used 3 barriers
"""
        kernels, warnings = pu.parse_ptxas_output(interleaved)
        by_mangled = {k["mangled"]: k for k in kernels}
        self.assertEqual(len(warnings), 1)
        self.assertEqual(len(by_mangled["_Z6kernA_iPf"]["warnings"]), 0)
        self.assertEqual(len(by_mangled["_Z6kernB_iPf"]["warnings"]), 1)

    def test_filtered_diff_and_json_diff(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dummy = td_path / "a.cu"
            dummy.write_text("")
            base_kernels, _ = pu.parse_ptxas_output(SAMPLE_PTXAS)
            base_json = td_path / "base.json"
            base_json.write_text(json.dumps({"kernels": base_kernels}))

            fake_proc = mock.Mock(returncode=0, stdout=SAMPLE_PTXAS)
            buf = io.StringIO()
            with mock.patch("shutil.which", return_value="/usr/local/cuda/bin/nvcc"), \
                 mock.patch.object(pu, "ptxas_supports_split_compile", return_value=True), \
                 mock.patch("subprocess.run", return_value=fake_proc), \
                 mock.patch("sys.stdout", buf):
                rc = pu.main([str(dummy), "--arch", "90a", "--filter", "kernB", "--diff", str(base_json), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["kernel_count"], 1)
            self.assertIn("diff", payload)
            self.assertEqual(payload["diff"], {"changed": [], "added": [], "removed": []})

            # Save a filtered baseline, then diff an unfiltered run against it -> 0 false additions.
            filt_json = td_path / "filt_base.json"
            with mock.patch("shutil.which", return_value="/usr/local/cuda/bin/nvcc"), \
                 mock.patch.object(pu, "ptxas_supports_split_compile", return_value=True), \
                 mock.patch("subprocess.run", return_value=fake_proc), \
                 mock.patch("sys.stdout", io.StringIO()):
                rc_save = pu.main([str(dummy), "--arch", "90a", "--filter", "kernB", "--save-json", str(filt_json)])
            self.assertEqual(rc_save, 0)

            buf2 = io.StringIO()
            with mock.patch("shutil.which", return_value="/usr/local/cuda/bin/nvcc"), \
                 mock.patch.object(pu, "ptxas_supports_split_compile", return_value=True), \
                 mock.patch("subprocess.run", return_value=fake_proc), \
                 mock.patch("sys.stdout", buf2):
                rc_diff = pu.main([str(dummy), "--arch", "90a", "--diff", str(filt_json), "--json"])
            self.assertEqual(rc_diff, 0)
            payload2 = json.loads(buf2.getvalue())
            self.assertEqual(payload2["kernel_count"], 2)
            self.assertEqual(payload2["diff"], {"changed": [], "added": [], "removed": []})

    def test_build_cmd(self):
        root = Path("/tmp/repo")
        unit = root / "af3/src/goutw90_tu.cu"
        cmd = pu.build_nvcc_cmd("/usr/local/cuda/bin/nvcc", root, unit, Path("/tmp/a.o"), "90a", ["LF_GOUTW90=1"], None, True)
        self.assertIn("--use_fast_math", cmd)
        self.assertIn("-Xptxas", cmd)
        self.assertIn("-v", cmd)
        self.assertIn("--split-compile=0", cmd)
        self.assertIn("-DLF_GOUTW90=1", cmd)

        relax = root / "omm/relax/relax_lib.cu"
        relax_cmd = pu.build_nvcc_cmd("/usr/local/cuda/bin/nvcc", root, relax, Path("/tmp/r.o"), "90a", [], None, False)
        self.assertIn("--use_fast_math", relax_cmd)
        self.assertIn(f"-I{root / 'omm' / 'relax'}", relax_cmd)
        self.assertIn(f"-I{root / 'cpp' / 'relax'}", relax_cmd)


if __name__ == "__main__":
    unittest.main()
