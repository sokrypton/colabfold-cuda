#!/usr/bin/env python3
"""Check Hopper16 terminal bias masking with host-only register loads."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined")
    args = parser.parse_args()
    try:
        common = (args.repo / "af3/src/flash90_4x4_common.cuh").read_text()
        loads = excerpt(common, "template <int N, int STG, bool BIAS_T = false>\nFL90_DEVI void loadBias4x4(", "\n}")
        select = excerpt(common, "FL90_DEVI void selectTail8(", "\n}")
        full = excerpt(common, "FL90_DEVI void maskTail64(", "\n}")
        # Keep the immediate from each device instruction so changing a selector changes the test.
        prmt = r'asm\("prmt.b32 %0, %1, %1, (0x[0-9a-f]+);" : "=r"\((\w+)\) : "r"\((\w+)\)\);'
        full, nprmt = re.subn(prmt, r"\2 = permuteBytes(\3, \1);", full)
        if nprmt != 2:
            raise ValueError("expected two packed terminal PRMT instructions")
        start = "template <int N, bool IS_LAST, int STG, bool BIAS_T = false, "
        flags = "bool MASK64 = false, bool MASK32 = false>\n"
        tail = excerpt(common, start + flags + "FL90_DEVI void loadBiasMaskXor4x4(", "\n}")
        mask = excerpt(common, start + "bool SELECT_TAIL = false, " + flags +
                       "FL90_DEVI void loadBiasMask4x4(", "\n}")
        for value in (32, 64, 96):
            asm = f'asm volatile("xor.b32 %0, %1, {value};" : "=r"(a) : "r"(b0));'
            if tail.count(asm) != 1:
                raise ValueError(f"expected one XOR address instruction with offset {value}")
            tail = tail.replace(asm, f"a = b0 ^ {value}u;")
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-terminal-bias-") as directory:
        work = Path(directory)
        (work / "terminal_bias.inc").write_text("\n".join((loads, select, full, tail, mask, "")))
        binary = work / "terminal_bias"
        for packed in (0, 1):
            subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{work}",
                            f"-DLF_FL16_PACKED_TAIL_MASK={packed}",
                            str(HERE / "hopper16_terminal_bias_cases.cpp"), "-o", str(binary)], check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()
