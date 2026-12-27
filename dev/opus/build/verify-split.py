#!/usr/bin/env python3
"""Exercise the split and pinning logic with tiny CUDA sources. Built executables are never launched."""

from pathlib import Path
import runpy
import tempfile
import sys
import re
import subprocess as sp

here = Path(__file__).resolve().parent
script = here / "warp-split.py"


def check_flash_tags():
    """Exercise the declaration dependency without needing a model checkout."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    extract = runpy.run_path(str(quick))["flash_body_switches"]
    name = "streamRows8_4x4K"
    tag = "template <bool V> struct HintTag { static constexpr bool value = V; };\n"
    body = "\ntemplate <int N>\n__global__ void " + name + "(int i) {\n  feed(HintTag<true>{});\n}\n"
    if extract(tag + body, name) != tag or extract(body.replace("HintTag<true>{}", "i"), name):
        raise RuntimeError("The flash slice did not preserve the expected tag dependencies")
    for decl in ("", tag + tag, tag.replace("= V;", "= !V;")):
        try:
            extract(decl + body, name)
        except ValueError as exc:
            if "HintTag" in str(exc):
                continue
            raise
        raise RuntimeError("An unrecognized flash hint declaration passed the check")
    print("Flash slice checks passed")


def check_quick_helpers():
    """Exercise late flash selectors, optional variants and fused atom launchers."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    q = runpy.run_path(str(quick))

    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise RuntimeError(f"{fn.__name__} accepted an incompatible declaration")

    short = q["gg_short16_selector"]
    takes = "short16To4x3(n)"
    sel = "inline bool short16To4x3(int n) {\n  return n > 0;\n}\n"
    if short("", "") or short(sel, "") or short(sel, takes) != sel:
        raise RuntimeError("Incorrect short-tail layout selector")
    for bad in ("", sel + sel, sel.replace("int n", "long n"), sel.replace("return", "#if 0\nreturn")):
        reject(short, bad, takes)

    isolate = q["gg_kv_policy"]
    kernel = "__global__ void kv8pFillK(int n) {\n}\n"
    proto = "void kv8pPadFill(uint8_t* buf, int n, int T)"
    wrapper = "inline " + proto + " {\n  kv8pFillK<<<1, 1>>>(n);\n}\n"
    body = kernel + wrapper
    if isolate("old") != "old" or isolate("pre\n" + body + "post") != "pre\n" + proto + ";\npost":
        raise RuntimeError("Unexpected shared padding helper in launcher")
    for bad in (kernel, wrapper, body + body, body.replace("int T", "long T"),
                body + "__global__ void extra() {}", body + "other<<<1, 1>>>();"):
        reject(isolate, bad)

    helper = q["flash_selector_decl"]
    for route, name, args in (
        ("flash8", "flQ8Slots2", "int n, int lastKeys"),
        ("flash16", "flMultiProd48", "int n"),
    ):
        call = name + "(n)"
        decl = f"inline bool {name}({args}) " + "{\n  return n > 0;\n}\n"
        if helper(decl, call, route) != decl or helper(decl, "", route) or helper(decl, call, "tok90"):
            raise RuntimeError("Host selector extraction failed")
        for bad in ("", decl + decl, decl.replace("int n", "long n"),
                    decl.replace("return n > 0;", "{ return false; }"),
                    decl.replace("return n > 0;", "#if 0\n#endif")):
            reject(helper, bad, call, route)

    check = q["check_known_variants"]
    check("flashd16", ["a"], ["a"], "decl", "decl")
    check("tok90", ["a"], ["a", "b"], "decl", "decl\nother")
    reject(check, "flashd16", ["a"], ["a", "b"], "decl", "decl\nother")
    reject(check, "flashd16", ["a"], ["a"], "decl", "changed")
    reject(check, "tok90", ["a"], [], "decl", "")
    reject(check, "tok90", ["a"], ["a"], "decl", "changed")

    outputs = q["affn_output_args"]
    for isq, launcher, old, extra, names in (
        (True, "runQkvLn", "const __nv_bfloat16* act16 = nullptr",
         "__nv_bfloat16* stActOut16 = nullptr, bool* didStAct16 = nullptr", ["stActOut16", "didStAct16"]),
        (False, "runLn", "bool* didActOut16 = nullptr",
         "bool skipAct32 = false, bool* didSkipAct32 = nullptr", ["skipAct32", "didSkipAct32"]),
    ):
        proto = "inline void " + launcher + "(" + old
        full = proto + ", " + extra + ")"
        if outputs(proto + ")", isq) or outputs(full, isq) != names:
            raise RuntimeError("Atom launch arguments are out of order")
        reject(outputs, full + full, isq)
        reject(outputs, full.replace("bool*", "long*"), isq)
    for func, marker in (("affn_fusion_declarations", "FUSEQ"), ("affn_start_declarations", "STARTQ")):
        if q[func]("", ""):
            raise RuntimeError("Unused atom state leaked into the launcher")
        reject(q[func], "", marker)


def check_token_epilogues():
    """Only token launchers that call the runtime predicate need its declaration."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    declare = runpy.run_path(str(quick))["tok_epi_decl"]
    body = "p.halfEpi = tokH2EpiOn();"
    decl = "inline bool tokH2EpiOn() {\n  return true;\n}\n"
    if declare(decl, body) != "bool tokH2EpiOn();\n" or declare(decl, "") or declare("", ""):
        raise RuntimeError("The token epilogue predicate was not bound to the original build")
    for source in ("", decl + decl, decl.replace("bool", "int"), decl.replace("()", "(int mode)")):
        try:
            declare(source, body)
        except ValueError as exc:
            if "epilogue predicate" in str(exc):
                continue
            raise
        raise RuntimeError("Unexpected token epilogue declaration accepted")
    print("Token epilogue checks passed")


def check_header_order(tmp):
    """A new higher-priority header leaves the previous dependency byte-identical."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    import os
    from unittest.mock import patch

    q = runpy.run_path(str(quick))
    a, b = tmp / "include-first", tmp / "include-second"
    a.mkdir()
    b.mkdir()
    src = tmp / "sample.cu"
    src.write_text('#include <tile_value.h>\nextern "C" __global__ void tile(int *p) { *p = value; }\n')
    early, late = a / "tile_value.h", b / "tile_value.h"

    def check(hit, extra=()):
        bank = q["ObjectBank"](tmp / "objects")
        try:
            _, used = bank.compile(tc, src, tmp / "sample.o", tmp / "sample.log", ("-Xptxas=-v", *extra))
        finally:
            bank.close()
        if "NVCC_CCBIN" in os.environ and not bank.uncached:
            raise RuntimeError("Compiler override did not bypass the object cache")
        if used != hit:
            raise RuntimeError(f"Expected cache hit={hit} with first header present={early.exists()}")

    with patch.dict(os.environ, CPATH=os.pathsep.join((str(a), str(b)))):
        tc = q["Toolchain"].detect()
        reusable = "NVCC_CCBIN" not in os.environ
        late.write_text("constexpr int value = 1;\n")
        if reusable:
            # An override must neither seed the default cache nor reuse a warm entry.
            with patch.dict(os.environ, NVCC_CCBIN=tc.gxx):
                check(False)
        check(False)
        check(reusable)
        if reusable:
            with patch.dict(os.environ, NVCC_CCBIN=tc.gxx):
                check(False)
            # Explicit selection lets nvcc compile even with an empty environment override.
            with patch.dict(os.environ, NVCC_CCBIN=""):
                check(False, ("-ccbin", tc.gxx))
        late.write_text("constexpr int value = 2;\n")
        check(False)
        check(reusable)
        early.write_text("constexpr int value = 3;\n")
        check(False)
        check(reusable)
        early.unlink()
        check(False)
        check(reusable)


def check_scan(folder):
    """A non-owner cannot stand in for a missing entry, even with a successful exit."""
    from unittest.mock import patch

    scan = runpy.run_path(str(script))["scan"]
    (folder / "part1.syms").write_text("_Z1av\n_Z1bv\n")
    with patch.object(sp, "Popen") as popen:
        proc = popen.return_value.__enter__.return_value
        proc.wait.return_value = 0
        for probe in (False, True):
            proc.stdout = [b"Function : _Z1av\n", b"Function : _Z1cv\n", b"c[0x3]\n"]
            try:
                scan(folder, 1, probe)
            except ValueError as exc:
                if "_Z1bv" not in str(exc):
                    raise
            else:
                raise RuntimeError("Missing assigned kernel passed the scan")
            proc.stdout.extend([b"Function : _Z1bv\n", b"c[0x4]\n"])
            if scan(folder, 1, probe) != {"_Z1bv"}:
                raise RuntimeError("Incorrect device-global ownership")


def check_registration_tail(base, tmp):
    """Truncate a private copy around a device-global kernel and compare the assignments."""
    v = runpy.run_path(str(script))
    pins = v["pins"]
    keep = pins["names"](base / ".sp-pin")
    folder = base / ".sp"
    text = (folder / "stub.c").read_text()
    marker = "__cudaRegisterEntry("
    starts = [m.start() for m in re.finditer(re.escape(marker), text)]
    if len(starts) < 3:
        raise RuntimeError("Need several generated registrations for the truncation test")
    stub = tmp / "test.stub.c"
    out = tmp / "tail-check"
    out.mkdir()
    for cut in (starts[1], starts[1] + len(marker) + 1, starts[-1] + len(marker) + 1):
        stub.write_text(text[:cut])
        _, recovered = pins["entries"](stub)
        if not recovered:
            raise RuntimeError("Missing recovery of a buffered registration")
        if cut == starts[1] and not any(k in keep for _, _, k in recovered):
            raise RuntimeError("Test did not cover a pinned registration")
        v["assign"](stub, out, 2, keep)
        for i in range(3):
            for suffix in ("inc", "syms"):
                name = f"part{i}.{suffix}"
                if (folder / name).read_bytes() != (out / name).read_bytes():
                    raise RuntimeError("Tail recovery changed " + name)
    short = text[: starts[1]]
    for malformed in (
        short.replace("__cudaLaunch(", "__badLaunch(", 1),
        short.replace("((void ( *)(", "((void ( *)(long, ", 1),
        short + marker + "invalid);",
        short.replace("__cudaRegisterEntry(", "__badRegistration(", 1),
    ):
        stub.write_text(malformed)
        try:
            pins["entries"](stub)
        except ValueError:
            continue
        raise RuntimeError("Invalid kernel inventory accepted")
    print("Registration tail, pin, declarations and malformed wrapper checks passed.")


def call(*args, expected=True):
    proc = sp.run([sys.executable, "-B", str(script), *args], capture_output=True, text=True)
    if bool(proc.returncode) == expected:
        print(proc.stdout, proc.stderr)
        raise RuntimeError(f"Unexpected result from {args}")
    return proc.stdout


def test():
    check_flash_tags()
    check_token_epilogues()
    check_quick_helpers()
    with tempfile.TemporaryDirectory(prefix="warp-smoke-") as tmp:
        tmp = Path(tmp)
        check_header_order(tmp.resolve())
        check_scan(tmp)
        src = tmp / "input"
        p = src / "af3/src"
        for name in ("af3/src", "cpp/featurise", "ef2/src", "af2/src", "plm"):
            d = src / name
            d.mkdir(parents=True)
            (d / "empty.h").write_text("#pragma once\n")
        host = src / "cpp/featurise/standalone.cpp"
        host.write_text("int host_value(int a){return a+1;}\n")
        fp8_hdr = p / "fp8_extra.cuh"
        fp8_hdr.write_text("#pragma once\n")
        (p / "fp8pair.cu").write_text('#include "fp8_extra.cuh"\nint unused_peer(int i){return i*5;}\n')
        code = """#include <cuda_runtime.h>
__device__ int counter;
struct Param { int* p; };
template<int C>
__global__ void demo(const __grid_constant__ Param a) {
    if constexpr(C==3) atomicAdd(&counter,1);
    a.p[threadIdx.x]=C;
}
void launch(Param a) {
"""
        code += "".join(f"  demo<{k}><<<1,32>>>(a);\n" for k in range(12))
        code += "}\nint main(){return 0;}\n"
        (p / "af3.cu").write_text(code)
        base = tmp / "first"
        opts = ["--src", src, "--parts", "2"]
        for flag, value in [("--jobs", "0"), ("--jobs", "-2"), ("--nvcc-threads", "-1"), ("--split-compile", "-1")]:
            invalid_slot = tmp / "invalid-budget"
            call(*opts, flag, value, "--slot", invalid_slot, expected=False)
            if invalid_slot.exists():
                raise RuntimeError(f"Bad {flag} reached staging")
        print(call(*opts, "--slot", base))
        print(call("--replay", base))
        check_registration_tail(base, tmp)
        pins = (base / ".sp-pin").read_text().splitlines()
        if not any("demoILi3E" in k for k in pins):
            raise RuntimeError("The kernel writing the device global was not pinned on this toolkit")
        call(*opts, "--slot", base, expected=False)
        new = tmp / "next"
        (p / "af3.cu").write_text(code.replace("a.p[threadIdx.x]=C;", "a.p[threadIdx.x]=C+1;"))
        print(call(*opts, "--slot", new, "--previous", base))
        print(call("--replay", new))
        if (new / ".sp/pass1.p0.csv").exists():
            raise RuntimeError("Unexpected second compilation")
        call(*opts, "--slot", tmp / "missing", "--overlap-front-end", expected=False)
        fast = [*opts, "--previous", base, "--overlap-front-end"]
        same = tmp / "same"
        out = call(*fast, "--slot", same, "--jobs", "2")
        print(out)
        if "Overlapped inventory verified" not in out or (same / ".sp/discarded").exists():
            raise RuntimeError("Body change should keep the same owners")
        print(call("--replay", same))
        for i in range(3):
            for suf in ("inc", "syms", "gl"):
                if not i and suf == "gl":
                    continue
                name = f".sp/part{i}.{suf}" if suf != "gl" else f".sp/p{i}.gl"
                if (same / name).read_bytes() != (new / name).read_bytes():
                    raise RuntimeError("Different generated files: " + name)
        if (same / ".sp-pin").read_bytes() != (new / ".sp-pin").read_bytes():
            raise RuntimeError("Different pin set")

        def instructions(root, count=12):
            text = sp.check_output(["cuobjdump", "-sass", str(root / "cf-af3-sp")], text=True)
            result = {}
            for part in text.split("Function : ")[1:]:
                name = part.splitlines()[0].strip()
                body = re.findall(r"/\* 0x([0-9a-f]{16}) \*/", part)
                if not body or len(body) % 2 or name in result:
                    raise RuntimeError("Bad instruction sequence for " + name)
                result[name] = tuple(body)
            if len(result) != count:
                raise RuntimeError(f"Expected {count} CUDA functions")
            return result

        discovery = tmp / "discovery"
        out = call(*opts, "--slot", discovery, "--jobs", "2", "--discover-pins")
        print(out)
        reports = discovery / ".sp/discovery"
        if out.count("Probed part") != 2 or out.count("Compiled part") != 3 or "Repeating with" in out:
            raise RuntimeError("Expected two device probes and one complete object pass")
        if {p.name for p in reports.glob("*.csv")} != {"p1.csv", "p2.csv"}:
            raise RuntimeError("Missing or unexpected discovery timings")
        for pinfile in (reports / "pins", discovery / ".sp-pin"):
            if pinfile.read_bytes() != (same / ".sp-pin").read_bytes():
                raise RuntimeError("Discovery missed a pin")
        if any(reports.glob("*.cubin")) or instructions(discovery) != instructions(same):
            raise RuntimeError("Unexpected intermediate images or different linked instructions")
        print(call("--replay", discovery))
        invalid = tmp / "bad-discovery"
        call(*opts, "--slot", invalid, "--discover-pins", "--previous", base, expected=False)
        call("--replay", discovery, "--discover-pins", expected=False)
        if invalid.exists():
            raise RuntimeError("Discovery accepted with a previous assignment")

        hints = tmp / "pins.txt"
        exported = sp.check_output(
            [sys.executable, "-B", str(here / "warp-pins.py"), base, "--stub", base / ".sp/stub.c", "--include-existing"]
        )
        hints.write_bytes(exported + b"_Z6absentv\n")
        seeded = tmp / "hints"
        out = call(*opts, "--slot", seeded, "--pin-hints", hints)
        if out.count("Compiled part") != 3 or "Probed part" in out:
            raise RuntimeError("Expected one complete object pass from text hints")
        if (seeded / ".sp-pin").read_bytes() != (same / ".sp-pin").read_bytes():
            raise RuntimeError("Stale hints survived the current assignment")
        if instructions(seeded) != instructions(same):
            raise RuntimeError("Different linked instructions with hints")
        print(call("--replay", seeded))
        hints.write_bytes(b"")
        empty = tmp / "empty-hints"
        out = call(*opts, "--slot", empty, "--pin-hints", hints)
        if "Repeating with" not in out or instructions(empty) != instructions(same):
            raise RuntimeError("Failed to recover a missing hint")
        hints.write_text("invalid hint\n")
        call(*opts, "--slot", invalid, "--pin-hints", hints, expected=False)
        if invalid.exists():
            raise RuntimeError("Bad hints reached staging")

        candidate = instructions(same)
        if candidate != instructions(new) or candidate == instructions(base):
            raise RuntimeError("Edited code did not match across the two build methods")
        serial = tmp / "serial"
        out = call(*fast, "--slot", serial, "--jobs", "1", "--nvcc-threads", "1", "--split-compile", "1")
        if "Overlapped inventory verified" not in out or (serial / ".sp/discarded").exists():
            raise RuntimeError("Serial validation failed")
        call("--replay", serial)
        for i in range(3):
            for kind in ("inc", "syms"):
                name = f".sp/part{i}.{kind}"
                if (serial / name).read_bytes() != (new / name).read_bytes():
                    raise RuntimeError("Worker budget changed assignment " + name)
        if (serial / ".sp-pin").read_bytes() != (new / ".sp-pin").read_bytes():
            raise RuntimeError("Serial build changed the pin set")
        print(
            "All 12 changed device functions checked against the conventional split.",
            sum(candidate[k] != v for k, v in instructions(base).items()),
            "bodies differ from the original build.",
        )
        changed = tmp / "new-kernel"
        (p / "af3.cu").write_text(code.replace("}\nint main()", " demo<12><<<1,32>>>(a);\n}\nint main()"))
        out = call(*fast, "--slot", changed, "--jobs", "2")
        print(out)
        if "Assignment changed" not in out or not (changed / ".sp/discarded").is_dir():
            raise RuntimeError("Need to discard stale assignment")
        if "13 template declarations" not in call("--replay", changed):
            raise RuntimeError("New specialization was skipped")

        # demo<3> was pinned. Its new sibling demo<12> also uses the device global.
        added = (p / "af3.cu").read_text().replace("C==3", "C==3 || C==12")
        (p / "af3.cu").write_text(added)
        hints.write_bytes(exported)
        family = tmp / "family.json"
        family.write_bytes(sp.check_output([sys.executable, "-B", here / "export-family.py", base]))
        reference = None
        for label, args, expected in (
            ("plain", [], [0, 2]),
            ("text", ["--pin-hints", hints], [1, 2]),
            ("family", ["--family-hints", family], [2]),
        ):
            slot = tmp / ("fresh-" + label)
            out = call(*opts, "--slot", slot, *args)
            counts = re.findall(r"13 template declarations, (\d+) assigned to main", out)
            if list(map(int, counts)) != expected or out.count("Repeating with") != len(expected) - 1:
                raise RuntimeError(f"Unexpected {label} placement or retries\n{out}")
            if label == "family" and out.count("Compiled part") != 3:
                raise RuntimeError("Expected a single complete object pass with family hints")
            call("--replay", slot)
            main = (slot / ".sp/part0.syms").read_text()
            if set(re.findall(r"demoILi(\d+)E", main)) != {"3", "12"}:
                raise RuntimeError(f"Unexpected {label} owners: {main}")
            image = instructions(slot, 13)
            if reference is not None and image != reference:
                raise RuntimeError(f"Different linked instructions with {label} hints")
            reference = image
        print("Family hints avoided a retry. All three replays and 13 linked instruction sequences match.")

        # CRC32 assigns demo<8> and <9> to one part and <10> to the other.
        for label, added, expected in [
            ("same-name", (8,), 2),
            ("one-side", (8, 9), 2),
            ("two-sides", (8, 10), 3),
        ]:
            condition = " || ".join(f"C=={k}" for k in (3, *added))
            (p / "af3.cu").write_text(code.replace("C==3", condition))
            extra = tmp / label
            out = call(*fast, "--slot", extra, "--jobs", "2")
            print(out)
            if "Overlapped inventory verified" not in out or out.count("Repeating with") != 1:
                raise RuntimeError("Expected one retry after an unchanged assignment")
            pins = (extra / ".sp-pin").read_text()
            if any(f"demoILi{k}E" not in pins for k in added):
                raise RuntimeError("Missing new device-global pin")
            print(call("--replay", extra))
            changed_parts = set()
            for i in range(3):
                for ext in ("inc", "syms"):
                    name = f".sp/part{i}.{ext}"
                    if (extra / name).read_bytes() != (base / name).read_bytes():
                        changed_parts.add(i)
            rebuilt = {i for i in range(3) if (extra / f".sp/pass1.p{i}.csv").exists()}
            if len(changed_parts) != expected or rebuilt != changed_parts or out.count("Compiled part") != 3 + expected:
                raise RuntimeError(f"Retry changed {changed_parts} but recompiled {rebuilt}")
            # With the settled pins a new slot builds all three parts in a single pass.
            control = tmp / (label + "-settled")
            print(call(*opts, "--slot", control, "--previous", extra))
            print(call("--replay", control))
            if (control / ".sp/pass1.p0.csv").exists() or instructions(extra) != instructions(control):
                raise RuntimeError("Retry and fresh compilation disagree")

        # Same template names, now reading host-updated constants on both sides.
        constants = code.replace("__device__ int counter;", """__device__ int counter;
__constant__ int scale, table[64];
void update(int s, const int* t) {
    cudaMemcpyToSymbol(scale, &s, sizeof(s));
    cudaMemcpyToSymbol(table, t, sizeof(table));
}""").replace("a.p[threadIdx.x]=C;", """int v = C;
    if constexpr(C==8) v += scale;
    if constexpr(C==10) v += table[threadIdx.x & 63];
    a.p[threadIdx.x] = v;""")
        (p / "af3.cu").write_text(constants)
        for label, args in [("cold", opts), ("warm", fast)]:
            slot = tmp / ("constants-" + label)
            print(call(*args, "--slot", slot, "--jobs", "2"))
            print(call("--replay", slot))
            main = (slot / ".sp/part0.syms").read_text()
            if set(re.findall(r"demoILi(\d+)E", main)) != {"3", "8", "10"}:
                raise RuntimeError(f"Unexpected {label} constant ownership: {main}")

        (p / "af3.cu").write_text("this input should fail compilation\n" + code)
        invalid = tmp / "invalid"
        call(*fast, "--slot", invalid, expected=False)
        if (invalid / "cf-af3-sp").exists():
            raise RuntimeError("Invalid source linked")
        (p / "af3.cu").write_text(code)
        # A failed auxiliary compilation must block linking, even on a verified overlap.
        pair = p / "fp8pair.cu"
        original = pair.read_bytes()
        pair.write_text("#error auxiliary compilation failure\n")
        bad_pair = tmp / "bad-pair"
        call(*fast, "--slot", bad_pair, "--jobs", "2", expected=False)
        if (bad_pair / "cf-af3-sp").exists():
            raise RuntimeError("Linked despite failed fp8pair compilation")
        pair.write_bytes(original)
        host.write_text("int different(int i){return i;}\n")
        call(*opts, "--slot", tmp / "changed", "--previous", base, expected=False)
        other = new / ".sp/part1.inc"
        other.write_text(other.read_text() + "//changed\n")
        call("--replay", new, expected=False)

        # Verify --host-only fast relink: positive host edit + mtime preservation + fail-closed checks.
        host.write_bytes((base / "cpp/featurise/standalone.cpp").read_bytes())
        (p / "af3.cu").write_text(code + 'extern "C" int host_only_sentinel_1(){return 1;}\n')
        p0_mtime_before = (base / ".sp/p0.o").stat().st_mtime_ns
        ho_ok = tmp / "host-only-ok"
        ho_out = call("--src", src, "--slot", ho_ok, "--previous", base, "--host-only")
        if "Host-only built" not in ho_out or (base / ".sp/p0.o").stat().st_mtime_ns != p0_mtime_before:
            raise RuntimeError("Host-only relink failed or modified previous p0.o")
        if "host_only_sentinel_1" not in sp.check_output(["nm", str(ho_ok / "cf-af3-sp")], text=True):
            raise RuntimeError("Host-only relink did not link updated host code")
        if instructions(ho_ok) != instructions(base):
            raise RuntimeError("Host-only relink changed linked device instructions")
        # Chained --host-only on top of a host-only slot.
        (p / "af3.cu").write_text(code + 'extern "C" int host_only_sentinel_2(){return 2;}\n')
        ho_chain = tmp / "host-only-chain"
        call("--src", src, "--slot", ho_chain, "--previous", ho_ok, "--host-only")
        chain_nm = sp.check_output(["nm", str(ho_chain / "cf-af3-sp")], text=True)
        if "host_only_sentinel_2" not in chain_nm or "host_only_sentinel_1" in chain_nm:
            raise RuntimeError("Chained host-only relink did not update host code")
        if instructions(ho_chain) != instructions(base):
            raise RuntimeError("Chained host-only relink changed linked device instructions")
        # Fail-closed: side-owned template specialization edit via if constexpr.
        (p / "af3.cu").write_text(code.replace("a.p[threadIdx.x]=C;", "int v=C; if constexpr(C==8) v+=1; a.p[threadIdx.x]=v;"))
        side_fail = sp.run(
            [sys.executable, "-B", str(script), "--src", src, "--slot", tmp / "host-only-side-dev", "--previous", base, "--host-only"],
            capture_output=True, text=True,
        )
        if side_fail.returncode == 0 or "Device IR changed" not in side_fail.stderr:
            raise RuntimeError(f"Expected Device IR changed rejection, got rc={side_fail.returncode}: {side_fail.stderr}")
        (p / "af3.cu").write_text(code)
        # Fresh auxiliary rebuild: #ifndef __CUDA_ARCH__ host-only header edit in fp8_extra.cuh (leaving fp8pair.cu untouched).
        fp8_hdr.write_text('#pragma once\n#ifndef __CUDA_ARCH__\nextern "C" int verify_fp8_host_sentinel() { return 42; }\n#endif\n')
        ho_fp8 = tmp / "host-only-fp8-hdr"
        call("--src", src, "--slot", ho_fp8, "--previous", base, "--host-only")
        nm_out = sp.check_output(["nm", str(ho_fp8 / "cf-af3-sp")], text=True)
        if "verify_fp8_host_sentinel" not in nm_out:
            raise RuntimeError("Host-only relink did not rebuild fp8pair.o with updated host header")
        fp8_hdr.write_text("#pragma once\n")
        print(
            "Split, worker limits, seeded build, overlap, assignment change, global change, invalid source, auxiliary failure, host-input check, host-only relink and replay passed."
        )


if __name__ == "__main__":
    test()
