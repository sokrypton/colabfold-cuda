#!/usr/bin/env python3
"""Find the unbraced `if constexpr` / `else` bodies that can make nvcc delete the code after them. Needs no GPU.

CUDA 12.8 to 13.5 compile this, with A false, as though the second loop were not there, and say nothing:

    if constexpr (A)
      for (...) { ... }
    #pragma unroll
    for (...) ...            // gone

It takes three things: the branch is discarded; its body is an unbraced loop or switch holding a {...} block (or an
unbraced `if` around one); and the next statement is a loop opened by an unroll pragma (`unroll`, `unroll N` or
`nounroll`). CUDA 12.2 and 12.3 do not need the third: after an `if constexpr` body, not an `else`, they delete ANY next
statement, `y[0] = x[0];` too. 12.4 to 12.6 delete nothing. (760 small variants, PTX with and without braces, #774.) A
pragma on the discarded body itself changes nothing. Braces round the body cure it. This reports the first two, whatever
follows today, since the next edit may add the third.

    python3 dev/check_if_constexpr.py                 the ports' sources; exits 1 if it finds one
    python3 dev/check_if_constexpr.py --self-test     the scanner on small cases
    python3 dev/check_if_constexpr.py --nvcc=nvcc     does this compiler do it? (compiles to PTX)
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTS = ("af2", "af3", "ef2", "bioemu2", "rfd4p", "msap", "mfold", "plm", "omm", "grad")


def blank(text):
    """Comments, strings and character literals as spaces, so that every offset stays."""
    # A spliced newline continues a line comment across physical source lines.
    pattern = (
        r'//(?:[^\n]*\\[ \t]*\r?\n)*[^\n]*|/\*.*?\*/'
        r'|R"([^\s()\\]{0,16})\(.*?\)\1"'
        r'|"(?:\\.|[^"\\\n])*"'
        r'|(?:(?<![0-9A-Za-z_])|\b(?:u8|[uUL]))\'(?:\\.|[^\'\\\n])+\''
    )
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)


LABEL_EXCLUDED = frozenset(
    ("if", "else", "for", "while", "do", "switch", "case", "return", "goto", "break", "continue")
)


def at_bol(t, i):
    """Whether only horizontal white space precedes i on its line (not a continued line)."""
    bol = t.rfind("\n", 0, i) + 1
    if t[bol:i].strip() != "":
        return False
    if bol >= 2:
        prev = t.rfind("\n", 0, bol - 1) + 1
        if t[prev:bol - 1].rstrip(" \t\r").endswith("\\"):
            return False
    return True


def skip_ws(t, i):
    """Past white space and backslash-newline line continuations."""
    n = len(t)
    while i < n:
        if t[i].isspace():
            i += 1
        elif t[i] == "\\":
            j = i + 1
            while j < n and t[j] in " \t":
                j += 1
            if j < n and t[j] == "\r":
                j += 1
            if j < n and t[j] == "\n":
                i = j + 1
            else:
                break
        else:
            break
    return i


def directive_info(t, i):
    """Return (keyword, end) for the preprocessor directive starting at `#` at i."""
    end, n = i, len(t)
    while end < n:
        nl = t.find("\n", end)
        if nl < 0:
            end = n
            break
        cont = t[end:nl].rstrip(" \t\r").endswith("\\")
        end = nl + 1
        if not cont:
            break
    j = skip_ws(t, i + 1)
    return (word(t, j) if j < end else ""), end


def cond_block(t, i):
    """For `#if`/`#ifdef`/`#ifndef` at i, return (arm_starts, has_else, after_endif)."""
    _, cur = directive_info(t, i)
    arms, has_else, depth, n = [cur], False, 1, len(t)
    while cur < n:
        nl = t.find("\n", cur)
        line_end = n if nl < 0 else nl + 1
        j = cur
        while j < line_end and t[j] in " \t":
            j += 1
        if j < line_end and t[j] == "#" and at_bol(t, j):
            kw, d_end = directive_info(t, j)
            if kw in ("if", "ifdef", "ifndef"):
                depth += 1
            elif kw == "endif":
                depth -= 1
                if depth == 0:
                    return arms, has_else, d_end
            elif depth == 1 and kw in ("elif", "elifdef", "elifndef", "else"):
                if kw == "else":
                    has_else = True
                arms.append(d_end)
            cur = d_end
        else:
            cur = line_end
    return arms, has_else, n


def skip_to_endif(t, i):
    """Given an unmatched `#else`/`#elif*` at i, return the offset past its matching `#endif`."""
    _, cur = directive_info(t, i)
    depth, n = 1, len(t)
    while cur < n:
        nl = t.find("\n", cur)
        line_end = n if nl < 0 else nl + 1
        j = cur
        while j < line_end and t[j] in " \t":
            j += 1
        if j < line_end and t[j] == "#" and at_bol(t, j):
            kw, d_end = directive_info(t, j)
            if kw in ("if", "ifdef", "ifndef"):
                depth += 1
            elif kw == "endif":
                depth -= 1
                if depth == 0:
                    return d_end
            cur = d_end
        else:
            cur = line_end
    return n


def skip(t, i):
    """Past white space, line continuations, and preprocessor directive lines."""
    while i < len(t):
        i = skip_ws(t, i)
        if i < len(t) and t[i] == "#" and at_bol(t, i):
            kw, d_end = directive_info(t, i)
            i = skip_to_endif(t, i) if kw in ("else", "elif", "elifdef", "elifndef") else d_end
        else:
            break
    return i


def closing(t, i):
    """Past the bracket that closes the one at i."""
    depth = 0
    while i < len(t):
        depth += (t[i] in "([{") - (t[i] in ")]}")
        i += 1
        if depth == 0:
            break
    return i


def word(t, i):
    m = re.compile(r"[A-Za-z_]\w*").match(t, i)
    return m[0] if m else ""


def step_prefix(t, i):
    """Advance past one C++17 `[[...]]` attribute, `_Pragma(...)`, or statement label, or return None."""
    if t[i:i + 2] == "[[":
        return closing(t, i)
    w = word(t, i)
    if w == "_Pragma":
        j = skip(t, i + len(w))
        if j < len(t) and t[j] == "(":
            return closing(t, j)
    if w and w not in LABEL_EXCLUDED:
        j = skip(t, i + len(w))
        if j < len(t) and t[j] == ":" and t[j:j + 2] != "::":
            return j + 1
    return None


def skip_prefix(t, i):
    """Past white space, directives, C++17 `[[...]]` attributes, `_Pragma(...)`, and statement labels."""
    while True:
        i = skip(t, i)
        nxt = step_prefix(t, i) if i < len(t) else None
        if nxt is None:
            return i
        i = nxt


def branch_starts(t, i, prefixes=True):
    """Every reachable statement (or token) start from i across `#if`/`#elif`/`#else` branches."""
    out, emitted, visited, stack = [], set(), {i}, [i]
    while stack and len(out) < 64:
        pos = stack.pop()
        while pos < len(t):
            pos = skip_ws(t, pos)
            if pos < len(t) and t[pos] == "#" and at_bol(t, pos):
                kw, d_end = directive_info(t, pos)
                if kw in ("if", "ifdef", "ifndef"):
                    arms, has_else, after_endif = cond_block(t, pos)
                    targets = list(arms) + ([] if has_else else [after_endif])
                    for nxt in reversed(targets):
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                    pos = None
                    break
                pos = skip_to_endif(t, pos) if kw in ("else", "elif", "elifdef", "elifndef") else d_end
                continue
            if prefixes and pos < len(t):
                nxt = step_prefix(t, pos)
                if nxt is not None:
                    pos = nxt
                    continue
            break
        if pos is not None and pos not in emitted:
            emitted.add(pos)
            out.append(pos)
    return out


def head_open(t, i):
    """Offset of `(` opening a control header, skipping preprocessor directives."""
    n = len(t)
    while i < n:
        i = skip(t, i)
        if i >= n:
            return -1
        if t[i] == "(":
            return i
        w = word(t, i)
        i += len(w) if w else 1
    return -1


def head(t, i):
    """Past `for (...)`, `if constexpr (...)` and the like."""
    lp = head_open(t, i)
    return closing(t, lp) if lp >= 0 else len(t)


def statement(t, i):
    """Past the statement at i."""
    i = skip_prefix(t, i)
    if i >= len(t) or t[i] == "}":
        return i
    if t[i] == "{":
        return closing(t, i)
    w = word(t, i)
    if w in ("for", "while", "switch"):
        return statement(t, head(t, i))
    if w == "if":
        end = statement(t, head(t, i))
        after = skip(t, end)
        return statement(t, after + 4) if word(t, after) == "else" else end
    if w == "do":
        i = skip(t, statement(t, i + 2))
    while i < len(t) and t[i] not in ";}":
        if t[i] == "#" and at_bol(t, i):
            i = skip(t, i)
        else:
            i = closing(t, i) if t[i] in "([{" else i + 1
    return i + 1 if i < len(t) and t[i] == ";" else i


def has_block(t, i, depth=0):
    """Whether any preprocessor branch of the statement at i contains `{`."""
    if depth > 8:
        return False
    for p in branch_starts(t, i):
        if p >= len(t):
            continue
        if t[p] == "{":
            return True
        w = word(t, p)
        if w in ("for", "while", "switch"):
            if has_block(t, head(t, p), depth + 1):
                return True
        elif w == "do":
            if has_block(t, p + 2, depth + 1):
                return True
        elif w == "if":
            body = head(t, p)
            if has_block(t, body, depth + 1):
                return True
            for b in branch_starts(t, body):
                for a in branch_starts(t, statement(t, b), prefixes=False):
                    if word(t, a) == "else" and has_block(t, a + 4, depth + 1):
                        return True
        elif "{" in t[p:statement(t, p)]:
            return True
    return False


def risky_positions(t, i, depth=0):
    """Offsets of unbraced risky bodies reachable from i across preprocessor branches."""
    if depth > 8:
        return []
    hits = []
    for pos in branch_starts(t, i):
        w = word(t, pos)
        if w in ("for", "while", "switch", "do"):
            if "{" in t[pos:statement(t, pos)] or has_block(t, pos + 2 if w == "do" else head(t, pos), depth + 1):
                hits.append(pos)
        elif w == "if":
            lp = head_open(t, pos)
            if lp >= 0 and word(t, skip(t, pos + 2)) != "constexpr":
                body = closing(t, lp)
                if risky_positions(t, body, depth + 1):
                    hits.append(pos)
                    continue
                for b in branch_starts(t, body):
                    if any(word(t, a) == "else" and risky_positions(t, a + 4, depth + 1)
                           for a in branch_starts(t, statement(t, b), prefixes=False)):
                        hits.append(pos)
                        break
    return hits


def risky(t, i):
    """Is the body at i unbraced, and a loop or switch with a block in it (or an `if` round one)?"""
    return bool(risky_positions(t, i))


def find(text):
    t, lines = blank(text), []
    for m in re.finditer(r"\bif(?:\s|\\[ \t]*\r?\n)+constexpr\b", t):
        # Each preprocessor arm can supply its own condition and statement.
        for start in branch_starts(t, m.end(), prefixes=False):
            body = head(t, start)
            for pos in risky_positions(t, body):
                lines.append(t.count("\n", 0, pos) + 1)
            elses = set()
            for b in branch_starts(t, body):
                for after in branch_starts(t, statement(t, b), prefixes=False):
                    if word(t, after) == "else" and after not in elses:
                        elses.add(after)
                        for pos in risky_positions(t, after + 4):
                            lines.append(t.count("\n", 0, pos) + 1)
    return sorted(set(lines))


def self_test():
    loop, after = "for (;;) { f(); }", "\n#pragma unroll\nfor (;;) g();"
    bad = ["if constexpr (A)\n" + loop + after, "if constexpr (A) { f(); } else\n#pragma unroll\n" + loop + after,
           "if constexpr (A) { } else if constexpr (B)\n" + loop, "if constexpr (A) for (;;)\nfor (;;) { f(); }",
           "if constexpr (A) if (x) " + loop, "if constexpr (A) switch (x) { default: f(); }",
           "if constexpr (A) if (x) f(); else " + loop,
           "if constexpr (A) do { f(); } while (0);" + after,
           "if constexpr (A)\n#ifdef FOO\n" + loop + "\n#endif\n",
           "#if X\nif constexpr (A) { f(); } else\n#endif\n#pragma unroll 1\n" + loop,
           "char q = '\"'; if constexpr (A)\n" + loop,
           "int n = 1'000; if constexpr (A)\n" + loop + " // don't"]
    good = ["if constexpr (A) { " + loop + " }" + after, "if constexpr (A) f();" + after, "if constexpr (A) for (;;) f();",
            "if constexpr (A) { f(); } else { " + loop + " }", "if (x) " + loop + after,
            "// if constexpr (A)\n" + loop, "if constexpr (A) { } else if constexpr (B) { " + loop + " }",
            "if constexpr (A) do f(); while (0);",
            "if constexpr (A) { f(); }\n#else\n" + loop + "\n#endif\n",
            "const char* s = R\"(if constexpr (A) for (;;) { f(); })\";",
            "char b = '{'; if constexpr (A) { " + loop + " }"]
    wrong = [s for s in bad if len(find(s)) != 1] + [s for s in good if find(s)]
    for s in wrong:
        print("wrong on:\n" + s)
    print("self-test: %d of %d right" % (len(bad) + len(good) - len(wrong), len(bad) + len(good)))
    return bool(wrong)


KERNEL = """template <bool A> __global__ void probeK(float* y, const float* x) {
  if constexpr (A) %s
    for (int i = 0; i < 4; ++i) { y[i + 8] = 1.f; }
  %s
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = x[i];
}
void launch(float* y, const float* x) { probeK<false><<<1, 1>>>(y, x); }
"""


def ask_compiler(nvcc):
    stores = []
    with tempfile.TemporaryDirectory() as d:
        for braces in (("{", "}"), ("", "")):
            src, ptx = Path(d) / "probe.cu", Path(d) / "probe.ptx"
            src.write_text(KERNEL % braces)
            subprocess.run([nvcc, "-std=c++17", "-ptx", str(src), "-o", str(ptx)], check=True)
            stores.append(ptx.read_text().count("st.global"))
    print("stores: %d braced, %d unbraced - this nvcc %s" % (stores[0], stores[1],
          "deletes the loop" if stores[1] < stores[0] else "keeps the loop"))


def main():
    for a in sys.argv[1:]:
        if a == "--self-test":
            return self_test()
        if a.startswith("--nvcc="):
            return ask_compiler(a[7:])
        sys.exit("unknown argument " + a)
    files = sorted(f for p in PORTS for e in ("*.cu", "*.cuh", "*.h") for f in (ROOT / p).rglob(e))
    hits = [(f, n) for f in files for n in find(f.read_text(errors="replace"))]
    for f, n in hits:
        print("%s:%d: brace this body: nvcc can delete the code that follows it" % (f.relative_to(ROOT), n))
    print("%d files, %d to brace" % (len(files), len(hits)))
    return bool(hits)


if __name__ == "__main__":
    sys.exit(main())
