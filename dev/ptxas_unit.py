#!/usr/bin/env python3
"""Compile a single CUDA translation unit with build.sh flags and report ptxas resource usage.

Compiles one .cu file into a temporary object (discarded on exit), never links or executes the
target, and prints a compact sorted table of registers, stack frame, spill stores/loads, shared
memory, and ptxas warnings (e.g. C7520 / C7512). Supports JSON export and before/after diffs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time


_ARCH_RE = re.compile(r"^[0-9]+a?$")
_COMPILING_RE = re.compile(r"ptxas info\s*:\s*Compiling entry function '([^']+)' for '([^']+)'")
_STACK_LINE_RE = re.compile(
    r"^\s*(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads"
)
_USED_RE = re.compile(r"ptxas info\s*:\s*Used (\d+) registers(?:,\s*used (\d+) barriers)?(.*)")
_COMPILE_MS_RE = re.compile(r"ptxas info\s*:\s*Compile time\s*=\s*([0-9.]+)\s*ms")
_SMEM_RE = re.compile(r"(\d+) bytes smem")
_CMEM_RE = re.compile(r"(\d+) bytes cmem\[0\]")
_WARN_RE = re.compile(r"ptxas (?:warning\s*:\s*(.*)|info\s*:\s*(\(C\d+\).*))")
_WARN_FUNC_RE = re.compile(r"in (?:the )?function '([^']+)'")


def normalize_arch(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("sm_"):
        s = s[3:]
    elif s.startswith("compute_"):
        s = s[8:]
    if "." in s:
        parts = s.split(".")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            s = parts[0] + parts[1]
    if not _ARCH_RE.fullmatch(s):
        raise ValueError(f"Invalid --arch '{raw}' (expected e.g. 90a, 89, 80, 120a)")
    if s in ("90", "100", "120"):
        s += "a"
    return s


def detect_arch() -> str:
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise RuntimeError("nvidia-smi not found; pass --arch (e.g. --arch 90a)")
    r = sp.run(
        [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True, capture_output=True, timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("nvidia-smi did not report a GPU; pass --arch (e.g. --arch 90a)")
    first = r.stdout.strip().splitlines()[0].strip()
    return normalize_arch(first)


def detect_port(repo_root: Path, unit: Path) -> str:
    if unit.name == "relax_lib.cu":
        return "af2"
    try:
        rel = unit.resolve().relative_to(repo_root.resolve())
        if rel.parts:
            return rel.parts[0]
    except ValueError:
        pass
    return "af3"


def find_cupti_include(nvcc_bin: str, cuda_home: str | None) -> Path | None:
    roots = []
    if cuda_home:
        roots.append(Path(cuda_home))
    nvcc_real = Path(nvcc_bin).resolve()
    roots.append(nvcc_real.parent.parent)
    roots.append(Path(nvcc_bin).parent.parent)
    for root in roots:
        inc = root / "extras" / "CUPTI" / "include"
        if (inc / "cupti.h").is_file():
            return inc
    return None


def ptxas_supports_split_compile(nvcc_bin: str) -> bool:
    ptxas = Path(nvcc_bin).resolve().parent / "ptxas"
    if not ptxas.is_file():
        ptxas_path = shutil.which("ptxas")
        if not ptxas_path:
            return False
        ptxas = Path(ptxas_path)
    r = sp.run([str(ptxas), "--help"], text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=15)
    return "--split-compile" in r.stdout


def build_nvcc_cmd(
    nvcc_bin: str,
    repo_root: Path,
    unit: Path,
    obj_out: Path,
    arch: str,
    defines: list[str],
    cuda_home: str | None,
    use_split_compile: bool,
) -> list[str]:
    port = detect_port(repo_root, unit)
    cmd = [
        nvcc_bin,
        "-O1",
        "-std=c++17",
        "-gencode", f"arch=compute_{arch},code=sm_{arch}",
        "--default-stream", "per-thread",
    ]
    if port in ("af3", "af2"):
        cmd.append("--use_fast_math")
    if use_split_compile:
        cmd.extend(["-Xptxas", "--split-compile=0"])
    cmd.extend(["-Xptxas", "-v"])
    cupti = find_cupti_include(nvcc_bin, cuda_home)
    if cupti is not None:
        cmd.append(f"-I{cupti}")
    if unit.name == "relax_lib.cu":
        cmd.extend([f"-I{repo_root / 'omm' / 'relax'}", f"-I{repo_root / 'cpp' / 'relax'}"])
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.extend(["-c", str(unit), "-o", str(obj_out)])
    return cmd


def demangle_names(names: list[str]) -> dict[str, str]:
    if not names:
        return {}
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return {n: n for n in names}
    r = sp.run(
        [cppfilt],
        input="\n".join(names) + "\n",
        text=True, capture_output=True, timeout=30,
    )
    if r.returncode != 0:
        return {n: n for n in names}
    out = r.stdout.splitlines()
    if len(out) != len(names):
        return {n: n for n in names}
    return dict(zip(names, out))


def parse_ptxas_output(text: str) -> tuple[list[dict], list[str]]:
    """Parse nvcc -Xptxas -v stderr/stdout into per-kernel resource dicts and warnings."""
    kernels: list[dict] = []
    warnings: list[str] = []
    named_warnings: list[tuple[str, str]] = []
    cur: dict | None = None
    pending_props_for: str | None = None

    for raw in text.splitlines():
        line = raw.strip()
        wm = _WARN_RE.search(line)
        if wm:
            msg = (wm.group(1) or wm.group(2)).strip()
            warnings.append(msg)
            fm = _WARN_FUNC_RE.search(msg)
            if fm:
                named_warnings.append((fm.group(1), msg))
            elif cur is not None:
                cur["warnings"].append(msg)
            continue

        cm = _COMPILING_RE.search(line)
        if cm:
            if cur is not None:
                kernels.append(cur)
            cur = {
                "mangled": cm.group(1),
                "arch": cm.group(2),
                "regs": 0,
                "barriers": 0,
                "stack": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "smem": 0,
                "cmem0": 0,
                "compile_ms": 0.0,
                "warnings": [],
            }
            pending_props_for = None
            continue

        if "Function properties for " in line:
            parts = line.split("Function properties for ", 1)[1].strip()
            pending_props_for = parts.split()[0] if parts else None
            continue

        if pending_props_for is not None:
            sm = _STACK_LINE_RE.match(raw)
            if sm and cur is not None and cur["mangled"] == pending_props_for:
                cur["stack"] = int(sm.group(1))
                cur["spill_stores"] = int(sm.group(2))
                cur["spill_loads"] = int(sm.group(3))
            pending_props_for = None
            continue

        um = _USED_RE.search(line)
        if um and cur is not None:
            cur["regs"] = int(um.group(1))
            if um.group(2):
                cur["barriers"] = int(um.group(2))
            tail = um.group(3) or ""
            smem = _SMEM_RE.search(tail)
            if smem:
                cur["smem"] = int(smem.group(1))
            cmem = _CMEM_RE.search(tail)
            if cmem:
                cur["cmem0"] = int(cmem.group(1))
            continue

        ctm = _COMPILE_MS_RE.search(line)
        if ctm and cur is not None:
            cur["compile_ms"] = float(ctm.group(1))
            continue

    if cur is not None:
        kernels.append(cur)

    # Associate explicitly named diagnostics (e.g. C7520 on a kernel or nested lambda) with their entry kernel.
    for fn, msg in named_warnings:
        for k in kernels:
            mangled = k["mangled"]
            if fn == mangled or (mangled.startswith("_Z") and fn.startswith("_ZZ" + mangled[2:] + "E")):
                k["warnings"].append(msg)
                break

    demangled = demangle_names([k["mangled"] for k in kernels])
    for k in kernels:
        k["name"] = demangled.get(k["mangled"], k["mangled"])
    return kernels, warnings


def sort_kernels(kernels: list[dict], key: str) -> list[dict]:
    if key == "name":
        return sorted(kernels, key=lambda k: k["name"])
    if key == "regs":
        return sorted(kernels, key=lambda k: (-k["regs"], -(k["spill_stores"] + k["spill_loads"]), -k["stack"], k["name"]))
    if key == "stack":
        return sorted(kernels, key=lambda k: (-k["stack"], -(k["spill_stores"] + k["spill_loads"]), -k["regs"], k["name"]))
    if key == "compile":
        return sorted(kernels, key=lambda k: (-k["compile_ms"], -(k["spill_stores"] + k["spill_loads"]), -k["regs"], k["name"]))
    # default: spills
    return sorted(kernels, key=lambda k: (-(k["spill_stores"] + k["spill_loads"]), -k["stack"], -k["regs"], k["name"]))


def format_table(kernels: list[dict], top: int | None = None) -> str:
    rows = kernels[:top] if top is not None else kernels
    if not rows:
        return "(no kernels matched)"
    lines = [
        f"{'REGS':>4} {'STACK':>6} {'SPILL_S':>7} {'SPILL_L':>7} {'SMEM':>7} {'WARN':>4}  KERNEL",
        f"{'-'*4} {'-'*6} {'-'*7} {'-'*7} {'-'*7} {'-'*4}  {'-'*40}",
    ]
    for k in rows:
        lines.append(
            f"{k['regs']:4d} {k['stack']:6d} {k['spill_stores']:7d} {k['spill_loads']:7d} "
            f"{k['smem']:7d} {len(k['warnings']):4d}  {k['name']}"
        )
    return "\n".join(lines)


def filter_kernels(kernels: list[dict], pat: re.Pattern[str] | None) -> list[dict]:
    if pat is None:
        return kernels
    return [k for k in kernels if pat.search(k.get("name", "")) or pat.search(k.get("mangled", ""))]


def compute_diff(base_kernels: list[dict], cur_kernels: list[dict]) -> dict:
    base_by = {k["mangled"]: k for k in base_kernels}
    cur_by = {k["mangled"]: k for k in cur_kernels}
    added = [
        {
            "mangled": k["mangled"],
            "name": k.get("name", k["mangled"]),
            "regs": k["regs"],
            "stack": k["stack"],
            "spill_stores": k["spill_stores"],
            "spill_loads": k["spill_loads"],
            "smem": k["smem"],
        }
        for k in (cur_by[m] for m in sorted(cur_by.keys() - base_by.keys()))
    ]
    removed = [
        {"mangled": k["mangled"], "name": k.get("name", k["mangled"])}
        for k in (base_by[m] for m in sorted(base_by.keys() - cur_by.keys()))
    ]
    changed = []
    for m in sorted(base_by.keys() & cur_by.keys()):
        b, c = base_by[m], cur_by[m]
        deltas = {}
        for fld in ("regs", "barriers", "stack", "spill_stores", "spill_loads", "smem", "cmem0"):
            bv = b.get(fld, 0)
            cv = c.get(fld, 0)
            if bv != cv:
                deltas[fld] = {"before": bv, "after": cv, "delta": cv - bv}
        if deltas:
            changed.append({"mangled": m, "name": c.get("name", m), "deltas": deltas})
    return {"changed": changed, "added": added, "removed": removed}


def format_diff(base_kernels: list[dict], cur_kernels: list[dict]) -> str:
    diff = compute_diff(base_kernels, cur_kernels)
    lines = []
    if not diff["added"] and not diff["removed"] and not diff["changed"]:
        return "Diff: 0 kernel resource changes."
    if diff["changed"]:
        lines.append(f"Changed ({len(diff['changed'])}):")
        for item in diff["changed"]:
            parts = [
                f"{fld}:{d['before']}->{d['after']}({d['delta']:+d})"
                for fld, d in item["deltas"].items()
            ]
            lines.append(f"  ~ {item['name']}: {', '.join(parts)}")
    if diff["added"]:
        lines.append(f"Added ({len(diff['added'])}):")
        for k in diff["added"]:
            lines.append(f"  + {k['name']} (regs={k['regs']} stack={k['stack']} spill={k['spill_stores']}/{k['spill_loads']})")
    if diff["removed"]:
        lines.append(f"Removed ({len(diff['removed'])}):")
        for k in diff["removed"]:
            lines.append(f"  - {k['name']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("unit", type=Path, help="Path to a single .cu translation unit (e.g. af3/src/goutw90_tu.cu)")
    ap.add_argument("--arch", help="Target SM architecture (e.g. 90a, 89, 80, 120a; default: nvidia-smi)")
    ap.add_argument("--define", action="append", default=[], metavar="NAME[=VAL]", help="Preprocessor -D define (repeatable)")
    ap.add_argument("--cuda-home", help="Optional CUDA toolkit root (for CUPTI include)")
    ap.add_argument("--filter", help="Regex to filter displayed kernel names (mangled or demangled)")
    ap.add_argument("--sort", choices=("spills", "stack", "regs", "compile", "name"), default="spills")
    ap.add_argument("--top", type=int, help="Limit displayed rows to top N kernels")
    ap.add_argument("--json", action="store_true", help="Emit full JSON report on stdout")
    ap.add_argument("--save-json", type=Path, help="Write full JSON report to path")
    ap.add_argument("--diff", type=Path, help="Compare against a previously saved JSON report")
    args = ap.parse_args(argv)

    if args.top is not None and args.top <= 0:
        print("ERROR: --top must be >= 1", file=sys.stderr)
        return 1

    filter_pat = None
    if args.filter:
        try:
            filter_pat = re.compile(args.filter)
        except re.error as exc:
            print(f"ERROR: invalid --filter regex: {exc}", file=sys.stderr)
            return 1

    diff_base = None
    base_filter_pat = None
    if args.diff:
        try:
            diff_base = json.loads(args.diff.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: failed to read --diff {args.diff}: {exc}", file=sys.stderr)
            return 1
        base_filter = diff_base.get("filter")
        if base_filter:
            try:
                base_filter_pat = re.compile(base_filter)
            except re.error as exc:
                print(f"ERROR: invalid filter regex in --diff {args.diff}: {exc}", file=sys.stderr)
                return 1

    repo_root = Path(__file__).resolve().parent.parent
    unit = args.unit.resolve()
    if not unit.is_file():
        print(f"ERROR: unit not found: {args.unit}", file=sys.stderr)
        return 1

    nvcc_bin = shutil.which("nvcc")
    if not nvcc_bin:
        print("ERROR: nvcc not found on PATH", file=sys.stderr)
        return 1

    try:
        arch = normalize_arch(args.arch) if args.arch else detect_arch()
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    use_split = ptxas_supports_split_compile(nvcc_bin)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ptxas-unit-") as td:
        obj = Path(td) / (unit.stem + ".o")
        cmd = build_nvcc_cmd(nvcc_bin, repo_root, unit, obj, arch, args.define, args.cuda_home, use_split)
        cwd = unit.parent.parent if unit.parent.name == "src" else repo_root
        r = sp.run(cmd, cwd=cwd, text=True, stdout=sp.PIPE, stderr=sp.STDOUT)
    wall_s = time.monotonic() - t0

    if r.returncode != 0:
        print(f"ERROR: nvcc failed (rc={r.returncode}) in {wall_s:.2f}s:\n{r.stdout}", file=sys.stderr)
        return r.returncode

    kernels, warnings = parse_ptxas_output(r.stdout)
    kernels = sort_kernels(filter_kernels(kernels, filter_pat), args.sort)

    diff_kernels_base = None
    diff_kernels_cur = None
    diff_obj = None
    if diff_base is not None:
        diff_kernels_base = filter_kernels(diff_base.get("kernels", []), filter_pat)
        diff_kernels_cur = filter_kernels(kernels, base_filter_pat)
        diff_obj = compute_diff(diff_kernels_base, diff_kernels_cur)

    payload = {
        "unit": str(unit),
        "arch": f"sm_{arch}",
        "defines": args.define,
        "filter": args.filter,
        "wall_s": round(wall_s, 3),
        "kernel_count": len(kernels),
        "warning_count": len(warnings),
        "warnings": warnings,
        "kernels": kernels,
    }
    if diff_obj is not None:
        payload["diff"] = diff_obj
    if args.save_json:
        args.save_json.write_text(json.dumps(payload, indent=2) + "\n")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        spilling = sum(1 for k in kernels if k["spill_stores"] > 0 or k["spill_loads"] > 0 or k["stack"] > 0)
        max_regs = max((k["regs"] for k in kernels), default=0)
        print(
            f"{unit.name} (sm_{arch}) compiled in {wall_s:.2f}s: "
            f"{len(kernels)} kernels, max_regs={max_regs}, spilling/stack={spilling}, ptxas_warnings={len(warnings)}"
        )
        print(format_table(kernels, args.top))
        if warnings:
            print(f"\nptxas warnings ({len(warnings)}):")
            for w in warnings[:20]:
                print(f"  ! {w}")
        if diff_kernels_base is not None and diff_kernels_cur is not None:
            print("\n" + format_diff(diff_kernels_base, diff_kernels_cur))
    return 0


if __name__ == "__main__":
    sys.exit(main())
