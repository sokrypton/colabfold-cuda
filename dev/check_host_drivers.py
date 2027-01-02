#!/usr/bin/env python3
"""No kernel body stands in a file whose device pass is empty.

A kernel with a body there can compile and link even though its launch finds no code on the card.
Preprocess as the host compiler sees it, including both the joint and standalone AF2 configurations.
    python3 dev/check_host_drivers.py [tree]      Needs g++ and CUDA's headers (CUDA_HOME).
Source checks complement the compiled kernel inventory. They do not verify the owner of device data.
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DRIVERS = {f"{p}/src/{p}.cu" for p in ("af3", "af2", "ef2", "msap", "bioemu2", "rfd4p", "plm")}
DRIVERS.add("af3/src/trunk_driver_tu.cu")
DRIVERS.add("af3/src/pair_driver_tu.cu")
DRIVERS.add("af3/src/heads_driver_tu.cu")
DRIVERS.add("af3/src/diffusion_driver_tu.cu")
DRIVERS.add("af3/src/ofold_driver_tu.cu")
DRIVERS.add("af2/src/evoformer_driver_tu.cu")
DRIVERS.add("ef2/src/trunk_driver_tu.cu")
DRIVERS.add("ef2/src/heads_driver_tu.cu")
# Blank literals before looking for markers or counting brackets. Keep digit separators in numbers.
LITERAL = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^\s()\\]{0,16})\(.*?\)\1"|'
                     r'"(?:[^"\\\n]|\\.)*"|'
                     r"(?:(?:u8|[LuU])'|'(?<!\w'))(?:[^'\\\n]|\\.)*'", re.S)
ATTR = re.compile(r"\b__(?:(?:attribute|location)__\s*\(|global__\b)")
PARENS = re.compile(r"[()]")
GLOBAL = re.compile(r"(?:^|,)\s*(?:global|__global__)\s*(?:,|$)")


def files(root):
    # Check known drivers even if an edit changes the spelling or position of the guard.
    paths = DRIVERS.copy()
    for src in root.glob("*/src/*.cu"):
        path = src.relative_to(root).as_posix()
        if path in paths:
            continue
        s = src.read_text(errors="replace")
        if "LF_KSHARD" not in s or "__CUDA_ARCH__" not in s:
            continue
        s = LITERAL.sub(" ", s.replace("\\\n", ""))
        if re.search(r"^\s*#\s*define\s+LF_ZERO_PART\b|^\s*#\s*if\b(?=[^\n]*__CUDA_ARCH__)[^\n]*LF_KSHARD\s*==\s*0\b"
                     r"|^\s*#\s*ifndef\s+__CUDA_ARCH__\s*#\s*define\s+LF_KSHARD\b", s, re.M):
            paths.add(path)
    for name in sorted(paths):
        yield name, ()
        if name in ("af2/src/af2.cu", "af2/src/evoformer_driver_tu.cu"):
            yield name, ("-DLF_AF2_ONLY=1",)


def markers(text):
    # Accept e.g. __attribute__ ((global, aligned(16))) and __location__(global).
    stop = 0
    for m in ATTR.finditer(text):
        if m.start() < stop:
            continue
        if m[0] == "__global__":
            yield m.end()
            continue
        depth = 1
        for token in PARENS.finditer(text, m.end()):
            depth += 1 if token[0] == "(" else -1
            if depth == 0:
                stop = token.end()
                args = text[m.end():token.start()].strip()
                if args.startswith("(") and args.endswith(")"):
                    args = args[1:-1]
                if GLOBAL.search(args):
                    yield stop
                break


def scan(text):
    text = LITERAL.sub(" ", re.sub(r"^#.*$", "", text, flags=re.M))
    count, out = 0, []
    for start in markers(text):
        count += 1
        depth = 0
        for i in range(start, len(text)):
            c = text[i]
            if c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
            elif depth == 0 and c in "{;":
                if c == "{":
                    # The final parameter list usually follows the name. Keep unknown forms in the failure count.
                    e, level = i - 1, 0
                    while e >= start:
                        level += (text[e] == ")") - (text[e] == "(")
                        if text[e] == "(" and level == 0:
                            break
                        e -= 1
                    name = re.search(r"([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*$", text[start:e])
                    out.append(name[1] if name else "?")
                break
    return count, out


def main(argv):
    root = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parents[1]).resolve()
    cuda = next((Path(d) / "include" for d in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr")
                 if d and (Path(d) / "include/cuda_runtime.h").is_file()), None)
    if not cuda:
        sys.exit("no CUDA headers: set CUDA_HOME")
    version = re.search(r"^\s*#\s*define\s+CUDART_VERSION\s+(\d+)", (cuda / "cuda_runtime_api.h").read_text(), re.M)
    if not version:
        sys.exit("cannot determine CUDA header version in " + str(cuda))
    major, minor = divmod(int(version[1]), 1000)
    flags = [os.environ.get("CXX", "g++"), "-std=c++17", "-E", "-x", "c++", "-D__CUDACC__", "-D__NVCC__",
             f"-D__CUDACC_VER_MAJOR__={major}", f"-D__CUDACC_VER_MINOR__={minor // 10}", "-D__CUDACC_VER_BUILD__=0",
             "-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1", "-include", "cuda_runtime.h"]
    if cuda != Path("/usr/include"):
        flags.append(f"-I{cuda}")
    if (cuda / "cccl").is_dir():
        flags.append(f"-I{cuda / 'cccl'}")

    def check(config):
        name, extra = config
        label = name + (" (standalone)" if extra else "")
        path = root / name
        if not path.is_file():
            return label, 0, [], "missing driver"
        r = subprocess.run([*flags, *extra, "src/" + path.name], cwd=path.parent.parent,
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            return label, 0, [], "does not preprocess: " + r.stderr[-400:]
        n, bodies = scan(r.stdout)
        return label, n, bodies, "no kernel markers found" if name in DRIVERS and not n else ""

    todo = list(files(root))
    bad = errors = 0
    with ThreadPoolExecutor(4) as pool:
        for name, n, bodies, err in pool.map(check, todo):
            if err:
                print(f"{name}: {err}")
                errors += 1
                continue
            bad += len(bodies)
            print(f"{name}: {n} markers, {len(bodies)} with a body" + (": " + ", ".join(bodies[:20]) if bodies else ""))
    print(f"{len(todo)} configurations, {bad} kernel bodies, {errors} scan errors")
    return int(bool(bad or errors))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
