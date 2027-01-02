#!/usr/bin/env python3
"""Every kernel that a split driver reads has one owner (af3/src/kshard.h).

The seven split drivers compile in six or seven files each, and all of them read the same headers. A kernel whose body stands there
without `#if LF_OWN(n)` is compiled in every one of them, or fails to link. Walks each driver's includes and names such kernels.
    python3 dev/check_kshard.py [tree]        exit 1 if there is one
A new kernel in a shared header is written as
    __global__ void myKernelK(...)
    #if LF_OWN(3)
    { ... }
    #else
    ;
    #endif
with any n from 1 to 5; 0 for the driver itself (a sixth part where LF_ZERO_PART
is defined). LF_OWN2(n, m) selects m in ESMFold2 and n elsewhere.
A kernel that reads LF_DT_OFF, which the driver sets on the card, takes `#if LF_OWN_DIFF`."""
import os, re, sys

DRIVERS = [f"{p}/src/{p}.cu" for p in ("af3", "af2", "ef2", "bioemu2", "rfd4p", "plm", "msap")]
# AF3's driver no longer includes diffusion.cuh, sampler.cuh, or ofold.cuh directly.
DRIVERS.append("af3/src/diffusion_driver_tu.cu")
DRIVERS.append("af3/src/ofold_driver_tu.cu")

OWNER_ATOM = re.compile(
    r"^(?:LF_OWN\s*\(\s*\d+\s*\)|LF_OWN2\s*\(\s*\d+\s*,\s*\d+\s*\)|LF_OWN3\s*\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)|LF_OWN_AF3\s*\(\s*\d+\s*,\s*\d+\s*\)|LF_OWN_AF2\s*\(\s*\d+\s*,\s*\d+\s*\)|LF_OWN_AF2_GRID"
    r"|LF_OFOLD_OWN\s*\(\s*\d+\s*\)"
    r"|LF_OWN_DIFF|LF_OWN_DIFF_TC|LF_KSHARD\s*==\s*\d+|\d+\s*==\s*LF_KSHARD)$"
)
DIFF_OWNER_ATOM = re.compile(r"^LF_OWN_DIFF$")


def blank(t):   # comments blanked, every offset kept
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), t, flags=re.S)


def _strip_outer_parens(expr):
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level(expr, op):
    parts = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    k = len(op)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and expr.startswith(op, i):
            parts.append(expr[start:i])
            i += k
            start = i
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def is_owner_cond(op, expr, atom_re=OWNER_ATOM):
    """Conservative positive single-owner predicate check.

    Accepts `#if`/`#elif` expressions that are a positive owner atom or a
    conjunction (`&&`) containing one; rejects `#ifdef`/`#ifndef`/`#else`,
    negations (`!LF_OWN(...)`), disjunctions (`LF_OWN(...) || ...`), and
    `defined(LF_OWN_DIFF)` / `defined(LF_KSHARD)`.
    """
    if op not in ("if", "elif"):
        return False
    s = _strip_outer_parens(expr)
    if not s:
        return False
    # colabfold-cpp's form for headers that programs without parts read too: every such program, and one part of a split one.
    s = re.sub(r"^!\s*defined\s*\(\s*LF_KSHARD\s*\)\s*\|\|\s*(?=LF_KSHARD\s*==\s*\d+$)", "", s)
    # Any top-level disjunction can expose a kernel to multiple shards.
    if len(_split_top_level(s, "||")) > 1:
        return False
    for term in _split_top_level(s, "&&"):
        atom = _strip_outer_parens(term)
        if atom_re.match(atom):
            return True
    return False


def owned(b):   # the lines that stand behind a positive single-owner condition on the part
    out, stack = [], []
    for l in b.split("\n"):
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", l)
        if m:
            op, cond = m[1], m[2]
            if op in ("if", "ifdef", "ifndef"):
                stack.append(is_owner_cond(op, cond))
            elif op == "elif" and stack:
                stack[-1] = is_owner_cond(op, cond)
            elif op == "else" and stack:
                stack[-1] = False
            elif op == "endif" and stack:
                stack.pop()
        out.append(any(stack))
    return out


def wrong_offset_owner(text):
    # Part zero can be a worker. Only the diffusion owner sees the driver's
    # device copy of LF_DT_OFF. Include both loads and the sampler's writes.
    if "LF_DT_OFF" not in text: return
    stack = []
    for n, line in enumerate(blank(text).splitlines(), 1):
        directive = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if directive:
            op, cond = directive.groups()
            if op in ("elif", "else", "endif") and stack: stack.pop()
            if op != "endif": stack.append(is_owner_cond(op, cond, DIFF_OWNER_ATOM))
            continue
        if "LF_DT_OFF" not in line or any(stack): continue
        line = re.sub(r'"(?:\\.|[^"\\])*"', '', line)
        if not re.search(r"\bLF_DT_OFF\b", line): continue
        if re.search(r"\b__device__\b[^;{}]*\bLF_DT_OFF\s*\[\s*2\s*\]\s*;", line): continue
        if re.search(r"\bcuda(?:MemcpyToSymbol(?:Async)?|GetSymbolAddress)\s*\([^;]*\bLF_DT_OFF\b", line): continue
        yield n


def _strip_literals(line):
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', lambda m: " " * len(m[0]), line)


def _unowned_conditional_body(rest, outer_owned):
    """Return True if a kernel signature followed by `#...` defines a body `{` on an unowned branch."""
    stack = []  # each entry: [is_owned: bool, entry_brace_depth: int]
    brace_depth = 0
    seen_terminator = False
    for line in rest.split("\n"):
        dm = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if dm:
            op, cond = dm[1], dm[2]
            if op in ("if", "ifdef", "ifndef"):
                stack.append([is_owner_cond(op, cond), brace_depth])
            elif op == "elif" and stack:
                brace_depth = stack[-1][1]
                stack[-1][0] = is_owner_cond(op, cond)
            elif op == "else" and stack:
                brace_depth = stack[-1][1]
                stack[-1][0] = False
            elif op == "endif" and stack:
                stack.pop()
                if not stack and brace_depth == 0 and seen_terminator:
                    return False
            continue
        clean = _strip_literals(line)
        for ch in clean:
            if ch == "{":
                if brace_depth == 0 and not (outer_owned or any(frame[0] for frame in stack)):
                    return True
                brace_depth += 1
            elif ch == "}":
                if brace_depth > 0:
                    brace_depth -= 1
                    if brace_depth == 0:
                        seen_terminator = True
                        if not stack:
                            return False
            elif ch == ";" and brace_depth == 0:
                seen_terminator = True
                if not stack:
                    return False
    return False


def unguarded(text):
    b = blank(text); own = owned(b)
    for m in re.finditer(r"__global__", b):
        if re.search(r"\bstatic\b[^;{}]*$", b[max(0, m.start() - 300):m.start()]) or re.match(r"\s*(void\s+)?static\b", b[m.end():]): continue
        d, i, name = 0, m.end(), None
        while i < len(b):
            c = b[i]
            if c == "(":
                if d == 0:
                    w = re.search(r"(\w+)\s*$", b[m.end():i])
                    if w and not w[1].startswith("__"): name = w[1]
                d += 1
            elif c == ")": d -= 1
            elif d == 0 and c in ";{#": break
            elif d == 0 and b.startswith("LF_PROBE", i): name = None; break      # (an empty kernel of kshard.h's)
            i += 1
        if i >= len(b) or not name or b[i] == ";": continue
        outer_owned = own[b.count("\n", 0, m.start())]
        rest = b[i:]
        if rest[0] == "#":
            if _unowned_conditional_body(rest, outer_owned):
                yield text.count("\n", 0, m.start()) + 1, name
            continue
        if outer_owned: continue      # the whole definition stands behind an owner
        yield text.count("\n", 0, m.start()) + 1, name


def scan_tree(root):
    bad = []; offsets = []; seen = set()
    for d in DRIVERS:
        todo = [os.path.join(root, d)]; own = set()
        while todo:
            f = os.path.normpath(todo.pop())
            if f in own or not os.path.exists(f): continue
            own.add(f)
            with open(f, errors="replace") as fh:
                t = fh.read()
            b = blank(t); own_line = owned(b)
            for m in re.finditer(r'(?m)^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', b):
                if own_line[b.count("\n", 0, m.start())] and os.path.basename(f) != "kshard.h": continue
                inc = m[1]
                todo += [os.path.join(p, inc) for p in (os.path.dirname(f), os.path.join(root, "af3/src")) if os.path.exists(os.path.join(p, inc))][:1]
        for f in own - seen:
            seen.add(f)
            with open(f, errors="replace") as fh:
                source = fh.read()
            for line, name in unguarded(source): bad.append((os.path.relpath(f, root), line, name))
            for line in wrong_offset_owner(source): offsets.append((os.path.relpath(f, root), line))
    return seen, bad, offsets


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = os.path.abspath(argv[0] if argv else os.path.join(os.path.dirname(__file__), ".."))
    seen, bad, offsets = scan_tree(root)
    for f, line, name in sorted(bad): print(f"{f}:{line}: {name} has no owner (af3/src/kshard.h)")
    for f, line in sorted(offsets): print(f"{f}:{line}: LF_DT_OFF needs #if LF_OWN_DIFF (af3/src/kshard.h)")
    print(f"{len(seen)} files, {len(bad)} kernels without an owner")
    return int(bool(bad or offsets))


if __name__ == "__main__":
    sys.exit(main())
