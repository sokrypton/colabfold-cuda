#!/usr/bin/env python3
"""Offline CPU-only regression test for grad/run_gates.sh --define= host-TU wiring.

Runs grad/run_gates.sh in an isolated temporary directory with stub nvcc and
stub port_archive.sh executables on PATH, records every command line, and
verifies that LF_GRAD_B2_CROP_HOST, LF_GRAD_PX_CROP_HOST, and
LF_GRAD_B2_BFACTOR_HOST are:
  1. Accepted by --define= (0, 1, bare key) and rejected for invalid values.
  2. Never leaked into global DEFS (port_archive.sh or unrelated drivers).
  3. Always paired 1-to-1 with their matching grad/*_host.cpp file on the exact
     set of drivers that use each host TU.
  4. Properly defaulted (B2_BFACTOR=1, LF_GRAD_CROP_HOST=1 -> both crop keys)
     and cleanly overridable via --define=...=0 / =1.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_GATES = REPO_ROOT / "grad" / "run_gates.sh"

HOST_TUS = {
    "LF_GRAD_B2_BFACTOR_HOST": (
        "grad/boltz2_bfactor_host.cpp",
        {"grad/train-boltz2", "grad/train-boltz2-f64"},
    ),
    "LF_GRAD_B2_CROP_HOST": (
        "grad/boltz2crop_host.cpp",
        {"grad/train-boltz2", "grad/train-boltz2-f64", "grad/test-boltz2crop"},
    ),
    "LF_GRAD_PX_CROP_HOST": (
        "grad/protenixcrop_host.cpp",
        {
            "grad/train-protenix",
            "grad/train-protenix-f64",
            "grad/train-mol1",
            "grad/test-protenixcrop",
        },
    ),
    "LF_GRAD_OF3_LOSS_HOST": (
        "grad/of3loss_host.cpp",
        {
            "grad/train-of3",
            "grad/train-of3-gemm80",
            "grad/train-of3-f64",
            "grad/train-protenix",
            "grad/train-protenix-f64",
            "grad/train-mol1",
            "grad/train-rf3",
            "grad/train-rf3-f64",
            "grad/train-boltz2",
            "grad/train-boltz2-f64",
            "grad/test-of3loss",
            "grad/test-boltz2loss",
        },
    ),
}

STUB_NVCC = """#!/usr/bin/env python3
import fcntl, json, os, sys
log = os.environ["STUB_NVCC_LOG"]
with open(log, "a", encoding="utf-8") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps(sys.argv[1:]) + "\\n")
    f.flush()
    fcntl.flock(f, fcntl.LOCK_UN)
# Create a no-op executable at -o so built() marks the build ok and run() exits fast.
out = None
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "-o" and i + 1 < len(args):
        out = args[i + 1]
        break
if out:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("#!/bin/sh\\nexit 0\\n")
    os.chmod(out, 0o755)
sys.exit(0)
"""

STUB_PORT_ARCHIVE = """#!/usr/bin/env bash
exec python3 -c '
import fcntl, json, os, sys
log = os.environ["STUB_ARCHIVE_LOG"]
with open(log, "a", encoding="utf-8") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps(sys.argv[1:]) + "\\n")
    f.flush()
    fcntl.flock(f, fcntl.LOCK_UN)
' "$@"
"""


def make_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def run_case(
    args: list[str],
    extra_env: dict[str, str] | None = None,
    expect_arg_error: bool = False,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]], list[list[str]]]:
    with tempfile.TemporaryDirectory(prefix="run_gates_test_") as tmp:
        root = Path(tmp)
        (root / "grad").mkdir()
        (root / "bin").mkdir()
        # Copy run_gates.sh with LF endings so bash runs identically on Linux and Windows-mounted checkouts.
        (root / "grad" / "run_gates.sh").write_bytes(
            RUN_GATES.read_bytes().replace(b"\r\n", b"\n")
        )
        make_executable(root / "grad" / "port_archive.sh", STUB_PORT_ARCHIVE)
        make_executable(root / "bin" / "nvcc", STUB_NVCC)

        nvcc_log = root / "nvcc.jsonl"
        arch_log = root / "archive.jsonl"
        nvcc_log.write_text("", encoding="utf-8")
        arch_log.write_text("", encoding="utf-8")

        env = {
            "PATH": f"{root / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(root / "empty_home"),
            "STUB_NVCC_LOG": str(nvcc_log),
            "STUB_ARCHIVE_LOG": str(arch_log),
        }
        (root / "empty_home").mkdir()
        if extra_env:
            env.update(extra_env)

        proc = subprocess.run(
            ["bash", str(root / "grad" / "run_gates.sh"), "--jobs=8", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        nvcc_calls = [
            json.loads(line)
            for line in nvcc_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        arch_calls = [
            json.loads(line)
            for line in arch_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if expect_arg_error:
            assert proc.returncode == 1, f"expected exit 1 for {args}, got {proc.returncode}"
            assert not nvcc_calls and not arch_calls, f"expected early exit before builds for {args}"
        return proc, nvcc_calls, arch_calls


def output_of(argv: list[str]) -> str:
    idx = argv.index("-o")
    return argv[idx + 1]


def verify_case(
    name: str,
    args: list[str],
    expected_enabled: set[str],
    extra_env: dict[str, str] | None = None,
    expected_global_defines: set[str] | None = None,
) -> None:
    proc, nvcc_calls, arch_calls = run_case(args, extra_env=extra_env)
    assert len(arch_calls) == 2, f"{name}: expected 2 port_archive.sh calls, got {len(arch_calls)} (stderr={proc.stderr!r})"
    assert len(nvcc_calls) >= 50, f"{name}: expected >=50 nvcc calls, got {len(nvcc_calls)}"

    # No host-TU macro may ever leak into port_archive.sh global DEFS.
    for ac in arch_calls:
        for key in HOST_TUS:
            for tok in ac:
                assert key not in tok, f"{name}: leaked {key} into port_archive.sh: {ac}"
        if expected_global_defines:
            for gd in expected_global_defines:
                assert gd in ac, f"{name}: missing global define {gd} in port_archive.sh: {ac}"

    seen_targets: dict[str, list[str]] = {}
    for argv in nvcc_calls:
        out = output_of(argv)
        seen_targets[out] = argv
        # Global pairing invariant: every -D<KEY>=* must be paired 1-to-1 with its *_host.cpp.
        for key, (cpp_file, valid_drivers) in HOST_TUS.items():
            d_toks = [t for t in argv if t == f"-D{key}" or t.startswith(f"-D{key}=")]
            c_toks = [t for t in argv if t == cpp_file]
            if key in expected_enabled and out in valid_drivers:
                assert d_toks == [f"-D{key}=1"], f"{name} ({out}): expected single -D{key}=1, got {d_toks} in {argv}"
                assert c_toks == [cpp_file], f"{name} ({out}): expected single {cpp_file}, got {c_toks} in {argv}"
            else:
                assert not d_toks, f"{name} ({out}): unexpected {d_toks} in {argv}"
                assert not c_toks, f"{name} ({out}): unexpected {c_toks} in {argv}"

        if expected_global_defines:
            for gd in expected_global_defines:
                assert gd in argv, f"{name} ({out}): missing global define {gd} in {argv}"

    # Verify all expected drivers were actually built in this run.
    for key in expected_enabled:
        _, valid_drivers = HOST_TUS[key]
        missing = valid_drivers - set(seen_targets)
        assert not missing, f"{name}: expected drivers missing for {key}: {missing}"

    print(f"PASS: {name} ({len(nvcc_calls)} nvcc calls, {len(arch_calls)} archive calls)")


def main() -> int:
    # 1. Syntax check on grad/run_gates.sh (normalized to LF for Windows-mounted checkouts).
    with tempfile.NamedTemporaryFile(suffix=".sh", delete=False) as tf:
        tf.write(RUN_GATES.read_bytes().replace(b"\r\n", b"\n"))
        tmp_sh = Path(tf.name)
    try:
        syn = subprocess.run(["bash", "-n", str(tmp_sh)], capture_output=True, text=True)
        assert syn.returncode == 0, f"bash -n failed: {syn.stderr}"
    finally:
        tmp_sh.unlink(missing_ok=True)

    # 2. Default: B2_BFACTOR=1 only.
    verify_case("default", [], {"LF_GRAD_B2_BFACTOR_HOST"})

    # 3. Env LF_GRAD_CROP_HOST=1: B2_BFACTOR + B2_CROP + PX_CROP.
    verify_case(
        "env LF_GRAD_CROP_HOST=1",
        [],
        {"LF_GRAD_B2_BFACTOR_HOST", "LF_GRAD_B2_CROP_HOST", "LF_GRAD_PX_CROP_HOST"},
        extra_env={"LF_GRAD_CROP_HOST": "1"},
    )

    # 4. --define=LF_GRAD_B2_CROP_HOST=1 alone (previously leaked to DEFS & broke link).
    verify_case(
        "--define=LF_GRAD_B2_CROP_HOST=1",
        ["--define=LF_GRAD_B2_CROP_HOST=1"],
        {"LF_GRAD_B2_BFACTOR_HOST", "LF_GRAD_B2_CROP_HOST"},
    )

    # 5. --define=LF_GRAD_PX_CROP_HOST=1 alone (previously leaked to DEFS & broke link).
    verify_case(
        "--define=LF_GRAD_PX_CROP_HOST=1",
        ["--define=LF_GRAD_PX_CROP_HOST=1"],
        {"LF_GRAD_B2_BFACTOR_HOST", "LF_GRAD_PX_CROP_HOST"},
    )

    # 6. --define=LF_GRAD_B2_BFACTOR_HOST=0 (previously collided with hardcoded =1).
    verify_case(
        "--define=LF_GRAD_B2_BFACTOR_HOST=0",
        ["--define=LF_GRAD_B2_BFACTOR_HOST=0"],
        set(),
    )

    # 7. --define=LF_GRAD_B2_BFACTOR_HOST (bare key =1, must not duplicate).
    verify_case(
        "--define=LF_GRAD_B2_BFACTOR_HOST (bare)",
        ["--define=LF_GRAD_B2_BFACTOR_HOST"],
        {"LF_GRAD_B2_BFACTOR_HOST"},
    )

    # 8. Env LF_GRAD_CROP_HOST=1 overridden selectively by --define=...=0.
    verify_case(
        "LF_GRAD_CROP_HOST=1 + --define=LF_GRAD_B2_CROP_HOST=0",
        ["--define=LF_GRAD_B2_CROP_HOST=0"],
        {"LF_GRAD_B2_BFACTOR_HOST", "LF_GRAD_PX_CROP_HOST"},
        extra_env={"LF_GRAD_CROP_HOST": "1"},
    )

    # 9. Mixed host-TU defines + ordinary global --define=FOO=42.
    verify_case(
        "mixed host + global define",
        [
            "--define=LF_GRAD_B2_CROP_HOST=1",
            "--define=LF_GRAD_OF3_LOSS_HOST=1",
            "--define=LF_GRAD_B2_BFACTOR_HOST=0",
            "--define=LF_TEST_CUSTOM_FLAG=42",
        ],
        {"LF_GRAD_B2_CROP_HOST", "LF_GRAD_OF3_LOSS_HOST"},
        expected_global_defines={"-DLF_TEST_CUSTOM_FLAG=42"},
    )

    # 10. Invalid values for the new host keys must fail fast.
    for bad in (
        "--define=LF_GRAD_B2_CROP_HOST=2",
        "--define=LF_GRAD_PX_CROP_HOST=yes",
        "--define=LF_GRAD_B2_BFACTOR_HOST=2",
    ):
        proc, _, _ = run_case([bad], expect_arg_error=True)
        assert "expected 0 or 1" in proc.stderr, f"expected diagnostic for {bad}, got {proc.stderr!r}"
        print(f"PASS: rejected {bad}")

    print("ALL grad/run_gates.sh HOST-TU DEFINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
