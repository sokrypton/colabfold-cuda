#!/usr/bin/env python3
"""Exercise the static packed Hopper8 remainder-one PAIR8 scheduler on the host."""
import argparse
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .check_hopper16_masks import compiler_command, compiler_flags, excerpt
else:
    from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers, e.g. undefined")
    args = parser.parse_args()
    try:
        src = args.repo / "af3/src"
        kernel = (src / "flash90_4x4_8_tu.cu").read_text()
        common = (src / "flash90_4x4_common.cuh").read_text()
        declarations = excerpt(common, "struct BalSched {", "\nstatic inline BalSched computeBalSched(int").rsplit("\n", 1)[0]
        divisors = excerpt(common, "static inline void fillFastDivs(", "b.sT = fT.s;\n}")
        balance_guard = excerpt(kernel, "  constexpr bool canBalance =", ";")
        host = excerpt(kernel, "  const int perRowP8 = p8Rem1 ?", "    bal.kvFirst = kvfSaved;\n  }\n#endif")
        geometry = excerpt(kernel, "  const bool p8Rem1 = (PAIR8 == 2)", "totalItemsP8 = rg8 * heads * perSgP8;\n#endif")
        fast_div = excerpt(kernel, "  auto bDiv =", "\n  };")
        decoder = excerpt(kernel, "  auto itemAt =", "    } else if (st.on) {")
        decoder = decoder.removesuffix(" else if (st.on) {") + "\n    return false;\n  };"
        # The production scalar fallback uses ordinary division for both the balanced
        # launch permutation and the mapping of each item to its head and row group.
        scalar = decoder.replace("auto itemAt =", "auto scalarAt =")
        scalar = scalar.replace("#if LF_FL_FASTDIV", "#if 0").replace("#elif LF_FL_DIVFREE", "#elif 0")
        cc = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(cc)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper8-static-schedule-") as directory:
        tmp = Path(directory)
        (tmp / "schedule_common.inc").write_text(declarations + "\n" + divisors + "\n")
        (tmp / "schedule_host.inc").write_text(balance_guard + "\n" + host + "\n")
        (tmp / "schedule_device.inc").write_text("\n".join((geometry, fast_div, decoder, scalar)) + "\n")
        binary = tmp / "pair_schedule"
        subprocess.run([*cc, *flags, "-std=c++17", "-O2", f"-I{tmp}",
                        str(HERE / "hopper8_pair_schedule_cases.cpp"), "-o", str(binary)], check=True, timeout=45)
        subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == "__main__":
    main()
