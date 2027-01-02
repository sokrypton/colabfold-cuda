"""List translation units wholly behind a literal default-off switch.

This recognizes one source layout, independent of the target architectures.
Keep anything else, in particular host stubs in an outer #else. No nvcc
or preprocessor invocation is needed.
"""
import re
import sys
from pathlib import Path

SYSTEM = {"#include <" + h + ">" for h in
          ("cuda_runtime.h", "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h", "cstddef", "cstdint")}


def lines(path):
    text = path.read_text().replace("\\\n", "")
    if (any(mark in text for mark in ('/*', '%:', '??'))
            or ('R"' in text and re.search(r'\b(?:u8|[LuU])?R"', text))
            or ('\\' in text and re.search(r'\\[ \t]+\n', text))):
        return []
    return [s for s in (line.partition("//")[0].strip() for line in text.split("\n")) if s]


def guarded(body, flag):
    """A single #if with no alternative and nothing after it."""
    if not body or body[0] not in ("#if " + flag, "#if " + flag + " != 0") or body[-1] != "#endif":
        return False
    depth = 1
    for line in body[1:-1]:
        if not line.startswith("#"):
            continue
        m = re.match(r"#\s*(\w+)", line)
        if not m:
            return False
        op = m[1]
        if op in ("if", "ifdef", "ifndef"):
            depth += 1
        elif op == "endif":
            depth -= 1
            if not depth:
                return False
        elif depth == 1 and (op == "else" or op.startswith("elif")):
            return False
    return depth == 1


def dormant(unit, overrides):
    src = lines(unit)
    if "LF_TLS" not in overrides and src[:3] == ["#ifndef LF_TLS", "#define LF_TLS thread_local", "#endif"]:
        src = src[3:]
    if not src:
        return False
    inc = re.fullmatch(r'#include "(\w+\.(?:h|cuh))"', src[0])
    if not inc:
        return False
    src = src[1:]
    while src and src[0] in SYSTEM:
        src = src[1:]
    gate = re.fullmatch(r"#if (LF_\w+)(?: != 0)?", src[0]) if src else None
    if not gate or gate[1] in overrides or not guarded(src, gate[1]):
        return False
    flag = gate[1]
    decl = unit.with_name(inc[1])
    if not decl.is_file():
        return False
    header = lines(decl)
    if not header or header[0] != "#pragma once":
        return False
    # Only unconditional includes of standard types, literal defaults and
    # a declaration block guarded by the very same switch are recognized.
    i = 1
    disabled = False
    while i < len(header):
        if header[i] in SYSTEM:
            i += 1
            continue
        m = re.fullmatch(r"#ifndef (LF_\w+)", header[i])
        if not m:
            # A range check with a single diagnostic is inert at zero.
            if (disabled and i + 2 < len(header) and header[i+1].startswith("#error ") and
                    header[i+2] == "#endif" and header[i] in (
                        "#if " + flag + " != 0 && " + flag + " != 1",
                        "#if " + flag + " < 0 || " + flag + " > 7")):
                i += 3
                continue
            return disabled and guarded(header[i:], flag)
        if i + 2 >= len(header) or header[i + 2] != "#endif" or m[1] in overrides:
            return False
        value = re.fullmatch(r"#define " + m[1] + r" (-?[0-9][0-9.fuF]*)", header[i + 1])
        if not value:
            return False
        if m[1] == flag:
            if disabled or value[1] != "0":
                return False
            disabled = True
        i += 3
    return disabled


if __name__ == "__main__":
    if all(re.fullmatch(r"-DLF_\w+(?:=[\w.+-]+)?", arg) for arg in sys.argv[2:]):
        overrides = {arg[2:].split("=", 1)[0] for arg in sys.argv[2:]}
        print(" ".join(u.name for u in sorted(Path(sys.argv[1]).glob("*_tu.cu"))
                       if re.fullmatch(r"\w+_tu\.cu", u.name) and dormant(u, overrides)))
