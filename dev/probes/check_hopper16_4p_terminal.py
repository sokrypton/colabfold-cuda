#!/usr/bin/env python3
"""Check the Hopper16 four-row pipeline's terminal bias carry on the host."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one four-row pipeline instruction {old!r}")
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined")
    args = parser.parse_args()
    try:
        kernel = (args.repo / "af3/src/flash90_4x4_16_tu.cu").read_text()
        common = (args.repo / "af3/src/flash90_4x4_common.cuh").read_text()
        select = excerpt(common, "FL90_DEVI void selectTail8(", "\n}").removeprefix("FL90_DEVI ")
        quad = excerpt(kernel, "#define STEP4_16_QWG(", "#undef STEP4_16_QWG")
        fill = excerpt(quad, "            if constexpr ((NLAST) && (NW) < 64) {", "\n            } \\")
        fill = "\n".join(line.removesuffix("\\").rstrip() for line in fill.splitlines()
                         if '_Pragma("unroll")' not in line)
        reload = excerpt(kernel, "      auto biasTo4P = ", "\n      };")
        reload = replace_once(reload, 'asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0));', "a = b0 ^ 96u;")
        reload = replace_once(reload, 'asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(hold[i]));', "S[i] = hold[i];")
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-4p-terminal-") as directory:
        work = Path(directory)
        (work / "terminal_select.inc").write_text(select + "\n")
        (work / "terminal_fill.inc").write_text(fill + "\n")
        (work / "terminal_reload.inc").write_text(reload + "\n")
        for select_reload in (0, 1):
            binary = work / f"terminal_carry_{select_reload}"
            subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{work}",
                            f"-DLF_FL16_4P_RELOAD_SELECT={select_reload}",
                            str(HERE / "hopper16_4p_terminal_cases.cpp"), "-o", str(binary)], check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()
