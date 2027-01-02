"""Check projection probe extraction against the checkout without CUDA or a split."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
q = runpy.run_path(str(HERE / "warp-quick.py"))
files = q["snapshot"](HERE.parents[2])
TIN = "tin90K<false,2,tin90::Params,true>"
GOUT = "goutTrans3F16K<gout90::ParamsTE,true,true,false,true,true,true,true,true>"
GT8 = "goutTrans3K<gout90::ParamsT,true,true,true,true,true,false>"
GT_TIN = "goutTrans3TinE8K<true,true,gout90::ParamsTTin8E,true,4,0>"
E8 = "atomAttentionWg90E8K<6,false,true>"


class ProjectionProbes(unittest.TestCase):
    def test_live_specializations(self):
        labels = [TIN, GOUT, GT8, GT_TIN, E8]
        jobs = q["probe_jobs"](files, labels)
        self.assertEqual(set(jobs), set(labels))
        self.assertEqual(jobs[E8], q["probe_jobs"](files, [E8])[E8])
        for label, ns, param in (
            (TIN, "tin90", "Params"), (GOUT, "gout90", "ParamsTE"),
            (GT8, "gout90", "ParamsT"), (GT_TIN, "gout90", "ParamsTTin8E"),
        ):
            with self.subTest(label=label):
                code, tag = jobs[label]
                name = label.replace(",", ", ")
                inst = f"template __global__ void {ns}::{name}(const __grid_constant__ {ns}::{param});"
                self.assertEqual(code.count(inst), 1)
                self.assertEqual(code.count("template __global__ void "), 1)
                path = f"af3/src/{ns}.cuh"
                if ns == "gout90" and "af3/src/gout90_16_kernels.cuh" in files:
                    path = f"af3/src/gout90_{16 if label == GOUT else 8}_kernels.cuh"
                body = q["kernel"](files[path].decode(), label.split("<")[0])
                self.assertEqual(bool(tag), "&fl90::LF_FL_PVOVF" in body)
                self.assertEqual("qbuild_bind_" in code, bool(tag))
                if tag:
                    body = body.replace("&fl90::LF_FL_PVOVF", "qb_ptr.flag")
                self.assertEqual(code.count(body), 1, "Missing kernel body")

    def test_inline_and_split(self):
        # Keep exercising the single-header lookup after the native split.
        src = dict(files)
        path = "af3/src/gout90.cuh"
        labels = [GOUT, GT8, GT_TIN]
        if "af3/src/gout90_8_kernels.cuh" in src:
            src[path] = b"\n".join(src.pop(f"af3/src/gout90_{bits}_kernels.cuh") for bits in (8, 16))
        else:
            # Pre-C459 checkout. Put the actual bodies behind the two includes.
            src[path] = b'#include "gout90_8_kernels.cuh"\n#include "gout90_16_kernels.cuh"\n'
            for bits, names in ((8, [GT8, GT_TIN]), (16, [GOUT])):
                bodies = [q["kernel"](files[path].decode(), name.split("<")[0]) for name in names]
                src[f"af3/src/gout90_{bits}_kernels.cuh"] = ("\n" + "\n".join(bodies)).encode()
        self.assertEqual(q["probe_jobs"](src, labels), q["probe_jobs"](files, labels))

    def test_split_inputs(self):
        path = "af3/src/gout90.cuh"
        header = "af3/src/gout90_16_kernels.cuh"
        if header not in files:
            self.skipTest("Before C459")
        original = files[path]
        modified = dict(files)
        del modified[header]
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous projection header"):
            q["probe_jobs"](modified, [GOUT])
        include = b'#include "gout90_16_kernels.cuh"'
        for edited in (original + b"\n" + include, original.replace(include, b"// " + include)):
            with self.assertRaisesRegex(ValueError, "Missing or ambiguous projection header"):
                q["probe_jobs"]({**files, path: edited}, [GOUT])
        q["probe_jobs"](files, [GOUT])
        self.assertEqual(files[path], original)

    def test_overflow_comment(self):
        addr = "&fl90::LF_FL_PVOVF"
        comment = "// legacy " + addr
        self.assertEqual(q["wire"](comment, "test"), (comment, False))
        live, wired = q["wire"]("atomicExch(" + addr + ", 1u); " + comment, "test")
        self.assertTrue(wired)
        self.assertEqual(live, "atomicExch(qb_ptr.flag, 1u); " + comment)

    def test_split_declarations(self):
        jobs = q["probe_jobs"](files, [TIN, GOUT, GT8, GT_TIN])
        kern = files["af3/src/kern_dev.cuh"].decode()
        gout = files["af3/src/gout90_dev.cuh"].decode()
        pitch = q["block"](kern, "__host__ __device__ __forceinline__ int stPlPitch(", "\n}")
        for label in (TIN, GOUT, GT8, GT_TIN):
            self.assertEqual(jobs[label][0].count(pitch), int(label in (TIN, GT_TIN)), label)
        for label in (TIN, GOUT):
            code = jobs[label][0]
            self.assertEqual(code.count(q["block"](kern, "constexpr float LOG2E", ";")), 1)
            self.assertIn("namespace tr90 {", code)
            self.assertIn("namespace gin90 {", code)
            for helper in ("float lnR(", "float lnM(", "uint32_t lnQ16("):
                decl = q["block"](kern, "template <bool ON>\n__device__ __forceinline__ " + helper, "\n}")
                self.assertEqual(code.count(decl), 1, (label, helper))
        ptr = q["block"](kern, "__device__ __forceinline__ uint32_t pTrim16FxC(", "\n}")
        self.assertEqual(jobs[TIN][0].count(ptr), 1)
        self.assertIn("void pfTmaps(", jobs[TIN][0])
        for struct in ("struct ParamsT {", "struct ParamsTE : ParamsT {", "struct LayT3 {"):
            self.assertEqual(jobs[GOUT][0].count(q["block"](gout, struct)), 1, struct)

    def test_ambiguous_namespace(self):
        path = "af3/src/gout90_dev.cuh"
        changed = files[path] + b"\nnamespace gout90 {}\n"
        with self.assertRaisesRegex(ValueError, "Unexpected namespace"):
            q["probe_jobs"]({**files, path: changed}, [TIN, GOUT])

    def test_unexpected_kernel(self):
        path = "af3/src/gin90_dev.cuh"
        start = b"namespace gin90 {"
        changed = files[path].replace(start, start + b"\n__global__ void extra() {}", 1)
        with self.assertRaisesRegex(ValueError, "Unexpected kernel"):
            q["probe_jobs"]({**files, path: changed}, [TIN])

    def test_trim_edit(self):
        path = "af3/src/kern_dev.cuh"
        marker = b"#define AF3_LNTRIM16_T "
        edit = marker + b"/* probe edit */ "
        changed = files[path].replace(marker, edit, 1)
        self.assertNotEqual(changed, files[path])
        jobs = q["probe_jobs"]({**files, path: changed}, [TIN, GOUT])
        for label in (TIN, GOUT):
            self.assertEqual(jobs[label][0].count(edit.decode()), 1, label)


if __name__ == "__main__":
    unittest.main()
