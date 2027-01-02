#!/usr/bin/env python3
"""Writes <port>/src/kshard_forms/<N>.inc: the kernels of part N of a driver (af3/src/kshard.h), one explicit instantiation a line.

    dev/gen_kshard_forms.py <port> <N> <object>        the object of kshard<N>_tu.cu compiled with --define=LF_KSHARD_EXPLICIT=0
    dev/gen_kshard_forms.py --check <port> <N> <object>        rc 1 if the list and the object's kernels differ

For AF2 parts 7 and 8, pass the full part 7 object to both commands. The full
part 8 is empty. Only explicit builds divide gridInK between the two parts.

The kernels of a part are the same on every card from sm_80 on; an sm_7x device pass skips some, so generate from an object
for sm_80 or later. A list that lacks a form does not break a build: build.sh compiles that part the full way and says so in
its log.
"""
import glob, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'dev', 'fastcc'))
import kernels


def split(s):
    out, depth, item = [], 0, ''
    for c in s:
        depth += (c in '<([{') - (c in '>)]}')
        if c == ',' and depth == 0:
            out.append(item.strip())
            item = ''
        else:
            item += c
    return out + [item.strip()] if item.strip() else out


def end_of_list(t, i):
    depth = 1
    while depth and i < len(t):
        depth += (t[i] == '(') - (t[i] == ')')
        i += 1
    return i


def declarations():
    """Which arguments of a kernel are __grid_constant__ (its symbol does not say)."""
    marked = {}
    name = re.compile(r'(\w+)\s*\(')
    files = [f for d in ('*/src/', 'cpp/*/src/') for e in ('*.cuh', '*.cu', '*.h') for f in glob.glob(os.path.join(ROOT, d + e))]
    for f in files:
        with open(f, encoding='utf-8', errors='replace') as h:
            t = re.sub(r'/\*.*?\*/|//[^\n]*', '', h.read(), flags=re.S)
        for m in re.finditer(r'__global__', t):
            k = name.search(t, m.end())
            while k and k[1] in ('__launch_bounds__', '__attribute__', '__maxnreg__'):
                k = name.search(t, end_of_list(t, k.end()))
            if k:
                end = end_of_list(t, k.end())
                if end <= k.end() or t[end - 1] != ')':
                    continue
                a = split(t[k.end():end - 1])
                s = frozenset(i for i, x in enumerate(a) if '__grid_constant__' in x)
                if s:
                    marked.setdefault(k[1], set()).add((len(a), s))
    return marked


def forms(obj, *, skip_cub=False):
    marked = declarations()
    found = sorted({n[len('.text.'):] for n, sm, h in kernels.kernels(obj)[0] if n.startswith('.text.')})
    out = set()
    for x in subprocess.run(['c++filt'], input='\n'.join(found), capture_output=True, text=True, check=True).stdout.splitlines():
        x = re.sub(r'\b(?:CUB|THRUST)_\d+(?:_\d+)*(?:_\w+?)?_NS::', '', x)      # (an inline namespace named after the target card)
        # PLM's sae_tu.cu owns the SAE sort. Leave incidental CUB forms out of the numbered
        # workers' lists because the toolkit chooses their names and policy types.
        if skip_cub and x.startswith('void cub::'):
            continue
        m = re.match(r'^void ((?:\w+::)*(\w+))<', x)
        if not m:
            continue                           # not a template: its definition is enough
        i, depth = m.end(), 1
        while depth and i < len(x):
            depth += (x[i] == '<') - (x[i] == '>')
            i += 1
        if depth != 0:
            raise ValueError(f'unbalanced template arguments in demangled symbol: {x!r}')
        if i >= len(x) or x[i] != '(':
            raise ValueError(f'missing parameter list in demangled symbol: {x!r}')
        close = x.rfind(')')
        if close <= i:
            raise ValueError(f'unclosed parameter list in demangled symbol: {x!r}')
        name, targs, args = m[2], split(x[m.end():i - 1]), split(x[i + 1:close])
        if any(not a for a in args):
            raise ValueError(f'empty parameter in demangled symbol: {x!r}')
        for k, a in enumerate(args):
            if 'is_same_v' in a:               # TriOutAux<TP, BIAS> of af3/src/fusedtriangle.cuh: the symbol leaves out what is compared
                if name not in ('triOutK', 'triOutPK'):
                    raise ValueError(f'unexpected is_same_v parameter in {name}: {x!r}')
                args[k] = 'unsigned int*' if targs[2:4] == ['__half', 'false'] else 'float const*'
        if name in marked:
            same = [s for n, s in marked[name] if n == len(args)]
            # (no declaration of that length: an #if stands inside the list. The structs passed by value among the marked places)
            at = same[0] if same else {k for n, s in marked[name] for k in s if k < len(args) and args[k] and args[k][-1] != '*' and '_' in args[k]}
            args = ['const __grid_constant__ ' * (k in at) + a for k, a in enumerate(args)]
        out.add(f'template __global__ {x[:i]}({", ".join(args)});')
    return sorted(out)


def made_in_headers():
    """Forms a header instantiates itself beside the lists (under LF_KSHARD_EXPLICIT): in a list too, they would be defined twice."""
    out = set()
    for d in ('*/src/', 'cpp/*/src/'):
        for e in ('*.cuh', '*.h'):
            for f in glob.glob(os.path.join(ROOT, d + e)):
                with open(f, encoding='utf-8', errors='replace') as h:
                    t = h.read()
                for block in re.findall(r'^#if [^\n]*(?<!!)\bLF_KSHARD_EXPLICIT\b[^\n]*\n(.*?)^#(?:else|elif|endif)', t, flags=re.S | re.M):
                    out.update(re.sub(r'\s', '', x) for x in re.findall(r'^template __global__ void ([^(]+)\(', block, flags=re.M))
    return out


def made_in_worker(port, n):
    """Manual instantiations alongside this worker's list, including nested feature guards."""
    path = os.path.join(ROOT, port, 'src', f'kshard{n}_tu.cu')
    try:
        with open(path, encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        return set()
    # Workers put the list and their own optional forms under #if LF_KSHARD_EXPLICIT.
    # An inner feature's #endif must not hide a second feature later in the block.
    depth, body = 0, []
    for line in lines:
        if not depth:
            if re.match(r'^\s*#\s*if\s+LF_KSHARD_EXPLICIT\b', line):
                depth = 1
        elif re.match(r'^\s*#\s*if(?:def|ndef)?\b', line):
            depth += 1
        elif re.match(r'^\s*#\s*endif\b', line):
            depth -= 1
        elif depth == 1 and re.match(r'^\s*#\s*(?:else|elif)\b', line):
            depth = 0
        else:
            body.append(line)
    return {re.sub(r'\s', '', x) for x in re.findall(
        r'^[ \t]*template\s+__global__\s+void\s+([^;({]+)\(', ''.join(body), flags=re.M)}


def guarded(text):
    """The blocks of a list that stand under a switch: [(text of the block, its forms)], and the list's other lines."""
    blocks, rest, block = [], [], None
    for l in text.splitlines():
        if block is None and l.startswith('#if'):
            block = [l]
        elif block is None:
            rest.append(l)
        else:
            block.append(l)
            if l.startswith('#endif'):
                blocks.append(('\n'.join(block) + '\n', {b for b in block if not b.startswith('#')}))
                block = None
    if block is not None:
        raise RuntimeError('a kernel list has an #if without its #endif')
    return blocks, rest


def main(argv=None):
    cli = sys.argv[1:] if argv is None else list(argv)
    check = bool(cli) and cli[0] == '--check'
    rest = cli[1:] if check else cli
    if len(rest) != 3 or any(not a for a in rest) or any(a.startswith('-') for a in rest[:2]):
        print('usage: dev/gen_kshard_forms.py [--check] <port> <N> <object>', file=sys.stderr)
        sys.exit(2)
    port, n, obj = rest
    path = os.path.join(ROOT, port, 'src', 'kshard_forms', n + '.inc')
    worker = made_in_worker(port, n)
    own = made_in_headers() | worker
    listed = [f for f in forms(obj, skip_cub=(os.path.normpath(port) == 'plm'))
              if re.sub(r'\s', '', f[len('template __global__ void '):].split('(')[0]) not in own]
    header = f'// The kernels of kshard{n}_tu.cu. Written by dev/gen_kshard_forms.py.'
    if os.path.normpath(port) == 'af2' and n in ('7', '8'):
        # Without explicit instantiations all gridInK forms live in part 7.
        # Reproduce the checked-in split in demangled order. Keep the first
        # two forms in 7, then alternate between 7 and 8 (31 and 29 of 60).
        grid = [f for f in listed if f.startswith('template __global__ void gridInK<')]
        if not grid or len(grid) == len(listed):
            sys.exit('AF2 parts 7 and 8 both need the full kshard7_tu.o (LF_KSHARD_EXPLICIT=0)')
        part8 = set(grid[3::2])
        listed = [f for f in listed if (f in part8) == (n == '8')]
        if n == '7':
            header = '// The kernels of kshard7_tu.cu (first half of gridInK + lnGemmK + outLn90K).'
        else:
            header = '// The kernels of kshard8_tu.cu (second half of gridInK under LF_KSHARD_EXPLICIT).'
    try:
        with open(path, encoding='utf-8') as f:
            before = f.read()
    except FileNotFoundError:
        if check:
            raise
        before = ''
    # A block under a switch stays as it is where the object has all of its forms or none of them (the switch was on, or off).
    blocks, plain = guarded(before)
    blocks = [(b, fs) for b, fs in blocks if fs <= set(listed) or not fs & set(listed)]
    under = {f for b, fs in blocks for f in fs}
    text = (header + '\n' +
            ''.join(f + '\n' for f in listed if f not in under) + ''.join(b for b, fs in blocks))
    # guarded() retains optional blocks even when the object has none of their forms.
    # An old copy in such a block still collides with an explicit form in the worker.
    if worker:
        duplicates = worker & {re.sub(r'\s', '', x) for x in re.findall(
            r'^template __global__ void ([^(]+)\(', text, flags=re.M)}
        if duplicates:
            sys.exit(f'{path}: also instantiated in kshard{n}_tu.cu: {", ".join(sorted(duplicates))}')
    if check:
        old = set(plain) | {f for b, fs in guarded(before)[0] for f in fs if f not in under}
        new = {l for l in text.splitlines() if l not in under and not any(l in b.splitlines() for b, fs in blocks)}
        for l in sorted(new - old):
            print('missing ', l)
        for l in sorted(old - new):
            print('not in the object ', l)
        sys.exit(old != new)
    out_dir = os.path.dirname(path)
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f'.{os.path.basename(path)}.', suffix='.tmp', dir=out_dir)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        os.chmod(tmp_path, 0o644)      # (mkstemp's file is its owner's alone)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    print(f'{port} part {n}: {text.count(chr(10)) - 1} forms')


if __name__ == '__main__':
    main()
