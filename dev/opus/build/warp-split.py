#!/usr/bin/env python3
"""Build a fresh Hopper CUDA split from trusted local sources. Never runs the target."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import threading
import zlib

HERE = Path(__file__).resolve().parent
pins = runpy.run_path(str(HERE / "warp-pins.py"))
stage = runpy.run_path(str(HERE / "warp-stage.py"))
ensure = pins["ensure"]


def split_args(args):
    result, start, depth = [], 0, 0
    for i, c in enumerate(args):
        depth += (c in "<(") - (c in ">)")
        if c == "," and not depth:
            result.append(args[start:i].strip())
            start = i + 1
    if args[start:].strip():
        result.append(args[start:].strip())
    return result


def family_hints(path):
    """Read a portable first-pass prediction, never declarations or objects."""
    def unique(items):
        obj = dict(items)
        ensure(len(obj) == len(items), "Duplicate family hint field")
        return obj

    return validate_family(json.loads(pins["text"](path), object_pairs_hook=unique))


def validate_family(seed):
    ensure(isinstance(seed, dict) and set(seed) == {"positive", "family", "mixed"}, "Invalid family hints")
    for key, values in seed.items():
        pattern = r"(?:\w+::)*\w+" if key == "family" else r"_Z[A-Za-z_0-9]+"
        ensure(isinstance(values, list) and all(isinstance(v, str) and re.fullmatch(pattern, v) for v in values),
               "Invalid family hints for " + key)
        ensure(len(values) == len(set(values)), "Duplicate family hints for " + key)
    keep, side, mixed = (set(seed[k]) for k in ("positive", "family", "mixed"))
    ensure(side or mixed, "Missing side hints")
    ensure(keep.isdisjoint(mixed), "Conflicting ownership hints")
    return keep, (side, mixed)


def assign(stub, out, n, keep, families=None):
    """Fable's extern-template partition. Keep CUDA's by-value const attribute."""
    ready, recovered = pins["entries"](stub)
    if recovered:
        print(f"Recovered {len(recovered)} buffered registrations from launch wrappers", flush=True)
    matches = ready + recovered
    names = [entry[2] for entry in matches]
    plain = sp.run(
        ["c++filt"], input="\n".join(names) + "\n", check=True, capture_output=True, text=True
    ).stdout.splitlines()
    ensure(len(plain) == len(names), "Demangler count differs")
    rows = []
    seen = set()
    for (sig, _, name), desc in zip(matches, plain):
        if name in seen:
            continue
        seen.add(name)
        m = re.fullmatch(r"void ([^(]*<.*>)\((.*)\)", desc)
        if not m:
            continue
        args, original = split_args(m[2]), split_args(sig)
        if len(args) != len(original):
            continue
        ps = [
            ("const __grid_constant__ " if s.startswith("const ") and "*" not in s and "&" not in s else "")
            + p
            for p, s in zip(args, original)
        ]
        decl = "extern template __global__ void " + m[1] + "(" + ", ".join(ps) + ");\n"
        pin = name in keep
        if families is not None:
            # New specializations go to main unless their entire family previously lived on the side.
            # Keep exact side names for families that previously had mixed ownership.
            side, mixed = families
            pin |= name not in mixed and m[1].partition("<")[0] not in side
        rows.append((decl, name, 0 if pin else 1 + zlib.crc32(name.encode()) % n))
    ensure(rows, "No template declarations")
    rows.sort(key=lambda t: t[0])
    for idx in range(n + 1):
        (out / f"part{idx}.inc").write_text("".join(d for d, _, owner in rows if owner != idx))
        (out / f"part{idx}.syms").write_text("".join(v + "\n" for _, v, owner in rows if owner == idx))
    print(
        len(names),
        "registrations,",
        len(rows),
        "template declarations,",
        sum(not owner for _, _, owner in rows),
        "assigned to main",
        flush=True,
    )


def replay(root):
    root = root.resolve(strict=True)
    folder, owners, _, _, keep = pins["inventory"](root)
    with tempfile.TemporaryDirectory(prefix="warp-assignment-") as tmp:
        out = Path(tmp)
        assign(folder / "stub.c", out, len(owners) - 1, keep)
        generated = list(out.iterdir())
        for part in generated:
            ensure(part.read_bytes() == (folder / part.name).read_bytes(), "Mismatch in " + part.name)
        print(len(generated), "partition files match")
    pins["audit"](root, "final")


def prepare(src, root, previous):
    src = src.resolve(strict=True)
    ensure(
        re.fullmatch(r"/[0-9A-Za-z_./+-]+", str(root)) and root.name not in ("", ".", ".."),
        "Use a simple absolute slot path",
    )
    ensure(not os.path.lexists(root) and src not in root.parents, "Need a new slot outside the source")
    if previous:
        pins["audit"](previous, "final")
        stage["stage"](previous, src, root)
        return
    initial = stage["snapshot"](src)
    root.mkdir(mode=0o700)
    for name, data in initial.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    ensure(stage["snapshot"](root) == initial == stage["snapshot"](src), "Source changed during copy")
    host = root / stage["HOST"]
    sp.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-c",
            str(host.with_suffix(".cpp")),
            "-o",
            str(host),
        ],
        check=True,
    )
    print(
        len(initial), "source files, host SHA256", hashlib.sha256(host.read_bytes()).hexdigest(), flush=True
    )


_INTERNAL_MOD_RE = re.compile(rb"_INTERNAL_[0-9a-fA-F]{8}_(\d+_[A-Za-z0-9_]+_)[0-9a-fA-F]{8}")


def normalized_gpu_sha256(path):
    """Hash cicc device IR while ignoring #line directives and path-derived anonymous module IDs."""
    h = hashlib.sha256()
    for line in path.read_bytes().splitlines(keepends=True):
        if line.startswith(b"# ") or line.startswith(b"#line "):
            continue
        h.update(_INTERNAL_MOD_RE.sub(rb"_INTERNAL_<MOD>_\1<MOD>", line))
    return h.hexdigest()


def run(cmd, cwd, log):
    with log.open("wb") as stream:
        r = sp.run(cmd, cwd=cwd, stdout=stream, stderr=sp.STDOUT)
    ensure(r.returncode == 0, f"{cmd[0]} returned {r.returncode}. See {log}")


@contextmanager
def compiler(cmd, cwd, log, env=None):
    """Stop only the compiler session that this invocation starts."""
    with log.open("wb") as stream:
        proc = sp.Popen(cmd, cwd=cwd, env=env, start_new_session=True, stdout=stream, stderr=sp.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait()


def frontend(work, flags, folder):
    fe = folder / "fe"
    fe.mkdir()
    cmd = [*flags, "--keep", "--keep-dir", str(fe), "-c", "src/af3.cu", "-o", str(fe / "x.o")]
    stub = fe / "af3.cudafe1.stub.c"
    gpu = fe / "af3.cudafe1.gpu"
    prev = None
    same = 0
    with compiler(cmd, work, folder / "fe.log") as proc:
        while proc.poll() is None:
            if stub.is_file() and gpu.is_file():
                sizes = (stub.stat().st_size, gpu.stat().st_size)
                same = same + 1 if sizes == prev and min(sizes) > 0 else 0
                prev = sizes
                if same >= 4:
                    break
            time.sleep(1)
        ensure(proc.poll() in (None, 0), "Front end failed. See " + str(folder / "fe.log"))
        shutil.copyfile(stub, folder / "stub.c")
        (folder / "af3.gpu.sha256").write_text(normalized_gpu_sha256(gpu) + "\n")
    pins["registered"](folder / "stub.c")


def scan(folder, i, probe=False):
    raw = folder / (f"p{i}.cubin" if probe else f"p{i}.raw.o")
    refs = set()
    seen = set()
    count = 0
    current = None
    with (
        (folder / f"p{i}.sasserr").open("wb") as log,
        sp.Popen(["cuobjdump", "-sass", str(raw)], stdout=sp.PIPE, stderr=log) as proc,
    ):
        for line in proc.stdout:
            if b"Function :" in line:
                current = line.split()[2].rstrip(b":").decode()
                seen.add(current)
                count += 1
            # sm_90a can read __constant__ data directly from bank 3.
            # Pin these readers too so host updates reach the same module.
            if b"c[0x4]" in line or b"c[0x3]" in line:
                ensure(current, "Unattributed device-global reference")
                refs.add(current)
        ensure(proc.wait() == 0 and count > 0, f"Failed disassembly scan of part {i}")
    # Other entries in the image can hide a missing template in the count.
    owners = pins["names"](folder / f"part{i}.syms")
    missing = owners - seen
    if missing:
        image = "discovery image" if probe else "object disassembly"
        raise ValueError(f"Incomplete {image} for part {i}. Missing assigned name {min(missing)}")
    report = [f"#functions {count}", pins["owner_tag"](owners), *sorted(refs)]
    (folder / f"p{i}.gl").write_text("\n".join(report) + "\n")
    return refs & owners


def checked_overlap(work, flags, folder, previous, n, compile_part, build_extra, workers):
    """Compile with the old assignments while independently producing new ones."""
    old = previous / ".sp" / "stub.c"
    stub = folder / "stub.c"
    keep = pins["names"](previous / ".sp-pin")
    assign(old, folder, n, keep)
    stop = threading.Event()
    started = time.monotonic()

    def validate():
        # Keep this slot until queued compilers know whether the old layout is usable.
        try:
            frontend(work, flags, folder)
            current = pins["preflight"](previous, stub, True)
            with tempfile.TemporaryDirectory(dir=folder, prefix="validate-") as path:
                expected = Path(path)
                assign(stub, expected, n, current)
                same = pins["registered"](old) == pins["registered"](stub)
                for i in range(n + 1):
                    for suffix in ("inc", "syms"):
                        name = f"part{i}.{suffix}"
                        if (expected / name).read_bytes() != (folder / name).read_bytes():
                            same = False
            if not same:
                stop.set()
            return current, same
        except BaseException:
            stop.set()
            raise

    def auxiliary():
        try:
            build_extra()
        except BaseException:
            stop.set()
            raise

    # Only the caller waits for futures. A serial worker validates the old layout
    # first and leaves all compilation of parts to the regular path.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        front = pool.submit(validate)
        pair = pool.submit(auxiliary)
        parts = []
        if workers > 1:
            parts = [pool.submit(compile_part, i, stop) for i in range(n + 1)]
        try:
            current, same = front.result()
            pair.result()
            elapsed = time.monotonic() - started
            if same:
                print(
                    f"Overlapped inventory verified after {elapsed:.1f} s, {2 * (n + 1)} files match",
                    flush=True,
                )
                for part in parts:
                    part.result()
                return current, bool(parts)
            print(f"Assignment changed after {elapsed:.1f} s, discarding provisional objects", flush=True)
        finally:
            stop.set()
    # Workers have exited. Move only files from this fresh invocation out of the link directory.
    retired = folder / "discarded"
    retired.mkdir()
    for i in range(n + 1):
        for suffix in ("raw.o", "log", "csv"):
            old_file = folder / f"p{i}.{suffix}"
            if old_file.exists():
                old_file.rename(retired / old_file.name)
    return current, False


def split_build(
    src, root, previous, n, overlap=False, *, jobs=None, nvcc_threads=0, split_compile=4,
    discover=False, pin_hints=None, family_seed=None,
):
    ensure(not discover or previous is None, "Discovery is only for cold splits")
    ensure(pin_hints is None or (previous is None and not discover), "Pin hints need a separate cold split")
    hints = pins["names"](pin_hints) if pin_hints is not None else None
    families = None
    if family_seed is not None:
        ensure(previous is None and not discover and hints is None, "Family hints need a separate cold split")
        hints, families = family_hints(family_seed)
    workers = n + 3 if jobs is None else min(jobs, n + 3)
    ensure(workers >= 1, "Use at least one worker")
    ensure(nvcc_threads >= 0 and split_compile >= 0, "CUDA compiler thread counts cannot be negative")
    nvcc = shutil.which("nvcc")
    ensure(
        nvcc and shutil.which("cuobjdump") and shutil.which("objcopy"),
        "Put the CUDA toolkit and binutils on PATH",
    )
    ensure(
        not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "Clear implicit nvcc flags first",
    )
    nvcc = Path(nvcc).resolve()
    target = ["-gencode", "arch=compute_90a,code=sm_90a"]
    base = [
        str(nvcc),
        "-O1",
        "-std=c++17",
        "--threads",
        str(nvcc_threads),
        *target,
        "--split-compile",
        str(split_compile),
        "--default-stream",
        "per-thread",
        "--use_fast_math",
        "-I" + str(nvcc.parent.parent / "extras/CUPTI/include"),
    ]
    flags = base.copy()
    if "--static-global-template-stub" in sp.check_output([nvcc, "--help"], text=True):
        flags.append("-static-global-template-stub=false")
    flags += ["-diag-suppress", "20279"]
    prepare(src, root, previous)
    start = time.monotonic()
    work = root / "af3"
    folder = root / ".sp"
    folder.mkdir()
    wrapper = folder / "af3_sp.cu"
    wrapper.write_text(f'#include "{root}/af3/src/af3.cu"\n#include SP_LIST\n')
    pair = folder / "fp8pair.o"
    ids = range(n + 1)

    def compile_part(i, stop=None, *, probe=False):
        out = folder / "discovery" if probe else folder
        inc = out / f"part{i}.inc"
        keep_dir = (folder / "p0keep") if (i == 0 and not probe) else None
        if keep_dir is not None:
            shutil.rmtree(keep_dir, ignore_errors=True)
            keep_dir.mkdir(exist_ok=True)
        cmd = [
            *flags,
            *(["--keep", "--keep-dir", str(keep_dir)] if keep_dir is not None else []),
            "--time",
            str(out / f"p{i}.csv"),
            "-I" + str(work / "src"),
            f'-DSP_LIST="{inc}"',
            "--cubin" if probe else "-c",
            str(wrapper),
            "-o",
            str(out / (f"p{i}.cubin" if probe else f"p{i}.raw.o")),
        ]
        log = out / f"p{i}.log"
        if stop is None:
            run(cmd, work, log)
        else:
            if stop.is_set():
                return
            with compiler(cmd, work, log) as proc:
                while proc.poll() is None:
                    if stop.wait(0.1):
                        return
                ensure(proc.returncode == 0, f"Part {i} failed. See {log}")
        if keep_dir is not None:
            p0_stub = keep_dir / "af3_sp.cudafe1.stub.c"
            p0_gpu = keep_dir / "af3_sp.cudafe1.gpu"
            if p0_stub.is_file() and p0_gpu.is_file():
                shutil.copyfile(p0_stub, folder / "p0.stub.c")
                (folder / "p0.gpu.sha256").write_text(normalized_gpu_sha256(p0_gpu) + "\n")
            shutil.rmtree(keep_dir, ignore_errors=True)
        print("Probed part" if probe else "Compiled part", i, flush=True)

    def build_extra():
        run([*base, "-c", "src/fp8pair.cu", "-o", str(pair)], work, folder / "fp8.log")

    print(f"Using {n} side parts, at most {workers} jobs, --threads {nvcc_threads} --split-compile {split_compile}", flush=True)
    ready = False
    if overlap:
        ensure(previous is not None, "Overlap needs a previous complete split")
        keep, ready = checked_overlap(work, flags, folder, previous, n, compile_part, build_extra, workers)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            front = pool.submit(frontend, work, flags, folder)
            extra = pool.submit(build_extra)
            front.result()
            print(f"Front end {time.monotonic() - start:.1f} s", flush=True)
            keep = pins["preflight"](previous, folder / "stub.c", True) if previous else (hints or set())
            extra.result()

    # Use device images only to suggest initial pins. Never link them.
    # The ordinary object builds, scans and validation below are mandatory.
    if discover:
        probes = folder / "discovery"
        probes.mkdir()
        assign(folder / "stub.c", probes, n, keep)
        sides = range(1, n + 1)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda i: compile_part(i, probe=True), sides))
                keep.update(*pool.map(lambda i: scan(probes, i, probe=True), sides))
        finally:
            for i in sides:
                (probes / f"p{i}.cubin").unlink(missing_ok=True)
        (probes / "pins").write_text("".join(k + "\n" for k in sorted(keep)))
        print("Device-only discovery found", len(keep), "pins", flush=True)

    def layout(i):
        return tuple(
            hashlib.sha256((folder / f"part{i}.{ext}").read_bytes()).digest()
            for ext in ("inc", "syms")
        )

    # The staged source, wrapper and flags stay fixed within this invocation.
    # On a retry, only reuse clean side parts with identical generated inputs.
    clean = {}
    producer = {i: 1 for i in ids}
    for attempt in range(1, 4):
        if not ready:
            assign(folder / "stub.c", folder, n, keep, families if attempt == 1 else None)
            if hints is not None and attempt == 1:
                # Freeze actual main ownership for retries, dropping stale hints.
                keep = pins["names"](folder / "part0.syms")
                if families is None:
                    print("Using", len(keep), "of", len(hints), "pin hints", flush=True)
                else:
                    print(len(keep & hints), "matching pins and", len(keep - hints), "family predictions", flush=True)
        (root / ".sp-pin").write_text("".join(k + "\n" for k in sorted(keep)))
        pins["audit"](root, "front")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if not ready:
                rebuild = [i for i in ids if i not in clean or layout(i) != clean[i]]
                if attempt > 1:
                    print(f"Recompiling {len(rebuild)} of {len(ids)} parts", flush=True)
                    for i in rebuild:
                        for ext in ("csv", "log"):
                            (folder / f"p{i}.{ext}").rename(folder / f"pass{producer[i]}.p{i}.{ext}")
                        producer[i] = attempt
                list(pool.map(compile_part, rebuild))
            ready = False
            results = list(pool.map(lambda i: scan(folder, i), range(1, n + 1)))
        new = set().union(*results)
        (folder / "newpin").write_text("".join(k + "\n" for k in sorted(new)))
        if not new:
            break
        ensure(attempt < 3, "Device-global ownership did not settle")
        keep.update(new)
        print("Repeating with", len(new), "more kernels assigned to the main module.", flush=True)
        clean = {i: layout(i) for i, refs in enumerate(results, 1) if not refs}
    objects = [folder / f"p{i}.o" for i in ids]
    shutil.copyfile(folder / "p0.raw.o", objects[0])
    for i in range(1, n + 1):
        obj = folder / f"p{i}.raw.o"
        loc = folder / f"p{i}.loc"
        syms = sp.check_output(["nm", str(obj)], text=True).splitlines()
        local = [v[2] for s in syms if len(v := s.split()) >= 3 and v[1] in set("TDBRSGC")]
        ensure(local, f"No strong symbols in part {i}")
        loc.write_text("".join(t + "\n" for t in local))
        sp.run(["objcopy", "--localize-symbols=" + str(loc), obj, objects[i]], check=True)
    target_file = root / "cf-af3-sp"
    cmd = [
        str(nvcc),
        *target,
        *objects,
        pair,
        root / stage["HOST"],
        "-lcublas",
        "-lcublasLt",
        "-ldl",
        "-o",
        target_file,
    ]
    run(cmd, work, folder / "link.log")
    pins["audit"](root, "final")
    print(f"Built {target_file} in {time.monotonic() - start:.1f} s. No GPU execution.")


def host_only_build(src, root, previous):
    """Fast host-only relink reusing cached device fatbins when cudafe++ device IR is unchanged."""
    ensure(previous is not None, "--host-only requires --previous")
    nvcc = shutil.which("nvcc")
    ensure(nvcc and shutil.which("objcopy"), "Put the CUDA toolkit and binutils on PATH")
    ensure(
        not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "Clear implicit nvcc flags first",
    )
    nvcc = Path(nvcc).resolve()
    pins["audit"](previous, "final")
    prev_sp, owners, _, _, _ = pins["inventory"](previous)
    n = len(owners) - 1
    prev_p0_stub = prev_sp / "p0.stub.c"
    prev_full_sha_file = prev_sp / "af3.gpu.sha256"
    ensure(
        prev_p0_stub.is_file() and prev_full_sha_file.is_file(),
        "Reference split lacks p0.stub.c / af3.gpu.sha256 (build it with this warp-split.py first)",
    )
    target = ["-gencode", "arch=compute_90a,code=sm_90a"]
    base_nvcc = [
        str(nvcc),
        "-O1",
        "-std=c++17",
        *target,
        "--default-stream",
        "per-thread",
        "--use_fast_math",
        "-I" + str(nvcc.parent.parent / "extras/CUPTI/include"),
        "-diag-suppress",
        "20279",
    ]

    prepare(src, root, previous)
    start = time.monotonic()
    work = root / "af3"
    folder = root / ".sp"
    folder.mkdir()
    hr = folder / "host_relink"
    hr.mkdir()

    def preprocessed_sha256(cu_dir, cu_rel):
        r = sp.run(
            [*base_nvcc, "-E", "-I" + str(cu_dir / "src"), cu_rel],
            cwd=cu_dir, stdout=sp.PIPE, stderr=sp.PIPE,
        )
        ensure(r.returncode == 0, f"Preprocessing {cu_rel} failed: {r.stderr.decode(errors='replace')[-500:]}")
        h = hashlib.sha256()
        for line in r.stdout.splitlines(keepends=True):
            if line.startswith(b"# ") or line.startswith(b"#line "):
                continue
            h.update(line)
        return h.hexdigest()

    prev_fp8_sha = preprocessed_sha256(previous / "af3", "src/fp8pair.cu")
    cur_fp8_sha = preprocessed_sha256(work, "src/fp8pair.cu")
    ensure(
        prev_fp8_sha == cur_fp8_sha,
        "af3/src/fp8pair.cu (or its included headers) changed; run a full split build instead of --host-only",
    )

    # Copy split metadata and side objects from the verified previous split.
    shutil.copyfile(previous / ".sp-pin", root / ".sp-pin")
    for name in ("stub.c", "p0.stub.c", "af3.gpu.sha256", "newpin", "fp8pair.o"):
        shutil.copyfile(prev_sp / name, folder / name)
    for i in range(n + 1):
        for ext in ("inc", "syms"):
            shutil.copyfile(prev_sp / f"part{i}.{ext}", folder / f"part{i}.{ext}")
        if i > 0:
            shutil.copyfile(prev_sp / f"p{i}.o", folder / f"p{i}.o")
            shutil.copyfile(prev_sp / f"p{i}.gl", folder / f"p{i}.gl")

    # Extract cached .nv_fatbin from previous p0.o without modifying previous/.sp/p0.o.
    fatbin_raw = hr / "p0.fatbin"
    discard_obj = hr / "p0.discard.o"
    sp.run(
        ["objcopy", "--dump-section", f".nv_fatbin={fatbin_raw}", str(prev_sp / "p0.o"), str(discard_obj)],
        check=True,
    )
    discard_obj.unlink(missing_ok=True)
    fatbin_c = hr / "p0.fatbin.c"
    fatbin_c.write_text(
        '#include "fatbinary_section.h"\n'
        '__asm__(\n'
        '".section .nv_fatbin,\\"a\\"\\n"\n'
        '".balign 8\\n"\n'
        '"fatbinData:\\n"\n'
        f'".incbin \\"{fatbin_raw}\\"\\n"\n'
        '".text\\n"\n'
        ');\n'
        '#ifdef __cplusplus\nextern "C" {\n#endif\n'
        'extern const unsigned long long fatbinData[];\n'
        'static const __fatBinC_Wrapper_t __fatDeviceText __attribute__ ((aligned (8))) '
        '__attribute__ ((section (".nvFatBinSegment"))) = { 0x466243b1, 1, fatbinData, 0 };\n'
        '#ifdef __cplusplus\n}\n#endif\n'
    )

    wrapper = folder / "af3_sp.cu"
    wrapper.write_text(f'#include "{root}/af3/src/af3.cu"\n#include SP_LIST\n')
    flags = [*base_nvcc]
    if "--static-global-template-stub" in sp.check_output([nvcc, "--help"], text=True):
        flags.append("-static-global-template-stub=false")
    p0_flags = [*flags, "-I" + str(work / "src"), f'-DSP_LIST="{folder / "part0.inc"}"']

    p0_obj = folder / "p0.o"
    keep_tmp = hr / "tmp"
    keep_tmp.mkdir()
    try:
        dry = sp.run(
            [*p0_flags, "--keep", "--keep-dir", str(keep_tmp), "--dryrun", "-c", str(wrapper), "-o", str(p0_obj)],
            cwd=work, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, check=True,
        )
        dry_cmds = [ln[3:].strip() for ln in dry.stdout.splitlines() if ln.startswith("#$ ")]
        env_exports = {}
        pre_dev = cicc_cmd = pre_host = cudafe_host = gxx_cmd = None
        for c in dry_cmds:
            if "=" in c and not c.startswith(("gcc", "g++", "cudafe++", "nvcc", '"')):
                k, v = c.split("=", 1)
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                    env_exports[k] = v.strip('"')
            elif pre_dev is None and (" -E " in c) and ("cpp1.ii" in c):
                pre_dev = c
            elif cicc_cmd is None and ("cicc" in c) and ("--gen_device_file_name" in c):
                cicc_cmd = c
            elif pre_host is None and (" -E " in c) and ("cpp4.ii" in c):
                pre_host = c
            elif cudafe_host is None and c.startswith("cudafe++ ") and ("cpp4.ii" in c):
                cudafe_host = c
            elif (" -c " in c) and (str(p0_obj) in c):
                gxx_cmd = c
        ensure(
            pre_dev and cicc_cmd and pre_host and cudafe_host and gxx_cmd,
            "Failed to parse nvcc --dryrun device/host commands",
        )

        stub_c = hr / "af3_sp.cudafe1.stub.c"
        gpu_out = hr / "af3_sp.cudafe1.gpu"
        dev_stub = hr / "af3_sp.dev.stub.c"
        cicc_cmd = re.sub(r'--gen_device_file_name\s+"[^"]+"', f'--gen_device_file_name "{gpu_out}"', cicc_cmd)
        cicc_cmd = re.sub(r'--stub_file_name\s+"[^"]+"', f'--stub_file_name "{dev_stub}"', cicc_cmd)
        cudafe_host = re.sub(r'--stub_file_name\s+"[^"]+"', f'--stub_file_name "{stub_c}"', cudafe_host)
        ensure(str(gpu_out) in cicc_cmd and str(stub_c) in cudafe_host, "Failed to redirect front-end outputs")
        run_env = dict(os.environ)
        run_env.update(env_exports)

        def run_stage(label, cmd_str):
            t0 = time.monotonic()
            r = sp.run(["bash", "-lc", cmd_str], cwd=work, env=run_env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
            (folder / f"host_{label}.log").write_text(r.stdout)
            if r.returncode != 0:
                tail = "\n".join(r.stdout.splitlines()[-20:])
                ensure(False, f"Host-only {label} failed (rc={r.returncode}). See {folder / f'host_{label}.log'}\n{tail}")
            return time.monotonic() - t0

        def run_dev_gpu_pass():
            run_stage("pre_dev", pre_dev)
            # cicc emits the complete .cudafe1.gpu and .stub.c before LLVM codegen; stop once both stabilize.
            with compiler(["bash", "-lc", cicc_cmd], work, folder / "host_cicc.log", env=run_env) as proc:
                prev_sizes = None
                same = 0
                while proc.poll() is None:
                    if gpu_out.is_file() and dev_stub.is_file():
                        sizes = (gpu_out.stat().st_size, dev_stub.stat().st_size)
                        same = same + 1 if sizes == prev_sizes and min(sizes) > 0 else 0
                        prev_sizes = sizes
                        if same >= 4:
                            break
                    time.sleep(0.5)
                ensure(proc.poll() in (None, 0), f"Host-only cicc front end failed. See {folder / 'host_cicc.log'}")
            ensure(gpu_out.is_file() and gpu_out.stat().st_size > 0, "cicc did not emit device IR")

        def run_host_pass():
            run_stage("pre_host", pre_host)
            run_stage("cudafe_host", cudafe_host)

        t_fe0 = time.monotonic()
        # Verify unpartitioned src/af3.cu device IR (covers all side-owned template specializations),
        # then run part 0's host/stub front-end pass sequentially to avoid peak-RAM contention.
        frontend(work, flags, folder)
        run_host_pass()
        run_dev_gpu_pass()
        t_fe = time.monotonic() - t_fe0

        # Fail closed if any unpartitioned device IR or registered kernel set changed (p0 or side parts).
        prev_full_sha = prev_full_sha_file.read_text().strip()
        cur_full_sha = (folder / "af3.gpu.sha256").read_text().strip()
        ensure(
            cur_full_sha == prev_full_sha,
            f"Device IR changed ({prev_full_sha[:12]} -> {cur_full_sha[:12]}); run a full split or warp-quick.py instead",
        )
        ensure(
            pins["registered"](folder / "stub.c") == pins["registered"](prev_sp / "stub.c"),
            "Registered kernel set changed; run a full split build instead of --host-only",
        )
        ensure(
            pins["registered"](dev_stub) == pins["registered"](prev_p0_stub),
            "Part 0 registered kernel set changed; run a full split build instead of --host-only",
        )

        # Splice cached .nv_fatbin wrapper into this slot's verified stub and compile host C++ only.
        stub_txt = dev_stub.read_text()
        stub_txt = re.sub(r'#include\s+"[^"]*fatbin\.c"', f'#include "{fatbin_c}"', stub_txt)
        if str(fatbin_c) not in stub_txt:
            stub_txt = f'#include "{fatbin_c}"\n' + stub_txt
        stub_c.write_text(stub_txt)

        t_gxx = run_stage("gxx", gxx_cmd)
    finally:
        shutil.rmtree(keep_tmp, ignore_errors=True)
    objects = [folder / f"p{i}.o" for i in range(n + 1)]
    target_file = root / "cf-af3-sp"
    t_link0 = time.monotonic()
    run(
        [
            str(nvcc),
            *target,
            *objects,
            folder / "fp8pair.o",
            root / stage["HOST"],
            "-lcublas",
            "-lcublasLt",
            "-ldl",
            "-o",
            target_file,
        ],
        work,
        folder / "link.log",
    )
    t_link = time.monotonic() - t_link0
    pins["audit"](root, "final")
    print(
        f"Host-only built {target_file} in {time.monotonic() - start:.1f} s "
        f"(front-end {t_fe:.1f}s, g++ {t_gxx:.1f}s, link {t_link:.1f}s; "
        f"unpartitioned device IR SHA256 {cur_full_sha[:12]} verified). No GPU execution.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Verify assignment files and scan reports in an existing split"
    )
    parser.add_argument("--src", type=Path, help="Root of a trusted source tree")
    parser.add_argument("--slot", type=Path, help="New directory for all build artifacts")
    parser.add_argument("--previous", type=Path, help="Previously checked split on this host")
    parser.add_argument("--parts", type=int, default=10, help="Number of side units in the layout (default 10)")
    parser.add_argument("--jobs", type=int, help="Concurrent build tasks, including the front end and fp8pair (default parts + 3)")
    parser.add_argument("--nvcc-threads", type=int, default=0, help="Pass --threads to nvcc (default 0)")
    parser.add_argument("--split-compile", type=int, default=4, help="Pass --split-compile to nvcc (default 4)")
    parser.add_argument(
        "--overlap-front-end",
        action="store_true",
        help="Compile using a previous assignment while regenerating and comparing every assignment file",
    )
    parser.add_argument(
        "--host-only",
        action="store_true",
        help="Fast host-only relink reusing cached device fatbins from --previous (fails closed if device IR changed)",
    )
    cold = parser.add_mutually_exclusive_group()
    cold.add_argument(
        "--pin-hints", type=Path, help="Cold builds only. Seed ownership with a text file of template names",
    )
    cold.add_argument(
        "--family-hints", type=Path, help="Cold builds only. Predict main ownership from a prior split's family hints",
    )
    cold.add_argument(
        "--discover-pins", action="store_true",
        help="Cold builds only. Scan device images before compiling the objects for linking",
    )
    args = parser.parse_args()
    if (args.discover_pins or args.pin_hints or args.family_hints) and (args.previous or args.replay):
        parser.error("--discover-pins, --pin-hints and --family-hints are only for cold splits")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    if min(args.nvcc_threads, args.split_compile) < 0:
        parser.error("--nvcc-threads and --split-compile must be nonnegative")
    if args.overlap_front_end and not args.previous:
        parser.error("--overlap-front-end requires --previous")
    if args.host_only and not args.previous:
        parser.error("--host-only requires --previous")
    if args.host_only and (args.overlap_front_end or args.discover_pins or args.pin_hints or args.family_hints or args.replay):
        parser.error("--host-only cannot be combined with --overlap-front-end, --discover-pins, --pin-hints, --family-hints, or --replay")
    if args.replay:
        if args.src or args.slot or args.previous:
            parser.error("--replay is a separate read-only check")
        replay(args.replay)
        return
    if not (args.src and args.slot and 1 <= args.parts <= 64):
        parser.error("Use --src and --slot, with 1 to 64 parts")
    root = args.slot.parent.resolve(strict=True) / args.slot.name
    prev = args.previous.resolve(strict=True) if args.previous else None
    if args.host_only:
        host_only_build(args.src, root, prev)
        return
    split_build(
        args.src, root, prev, args.parts, args.overlap_front_end,
        jobs=args.jobs, nvcc_threads=args.nvcc_threads, split_compile=args.split_compile,
        discover=args.discover_pins, pin_hints=args.pin_hints, family_seed=args.family_hints,
    )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, OSError, sp.SubprocessError) as exc:
        sys.exit(f"Split stopped. {exc}")
