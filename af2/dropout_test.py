"""AF2 dropout checks on prepared input (test build) or an A3M (normal CLI). See dev/af2-dropout.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from oracle import read_native


def prediction(path):
    ca = np.array([[float(s[k:k+8]) for k in (30, 38, 46)]
                   for s in path.read_text().splitlines() if s.startswith('ATOM') and s[12:16] == ' CA '])
    raw = json.loads(path.with_name(path.stem + '_raw_confidences.json').read_text())
    values = dict(ca=ca, plddt=np.array(raw['plddt']), ptm=np.array(raw['ptm']), pae=np.array(raw['pae']))
    assert len(ca) == len(values['plddt']) > 0 and len(ca)**2 == len(values['pae'])
    assert all(np.isfinite(v).all() for v in values.values())
    return values


def masks(path, length, templates, passes):
    """Check all per-site dimensions, keep rates and independence across blocks, slots and passes."""
    seen, digests = set(), []
    for p in range(passes):
        data = Path(f'{path}.masks-{p}.bin').read_bytes()
        digests.append(hashlib.sha256(data).hexdigest())
        mask = np.frombuffer(data, np.uint8)
        assert mask.max() == 1
        offset = 0
        for blocks, pair, msa in [(4, 128, 64), (48, 128, 256), (2 * templates, 64, 0)]:
            for _ in range(blocks):
                for channels in [pair] * 4 + ([msa] if msa else []):
                    count = length * channels
                    part = mask[offset:offset+count]
                    offset += count
                    key = hashlib.sha256(part).digest()
                    assert key not in seen, 'reused dropout mask'
                    seen.add(key)
                    rate = .85 if channels == msa else .75
                    assert abs(part.mean() - rate) < 6 * np.sqrt(rate * (1 - rate) / count)
        assert offset == len(mask)
    return digests


def reference(oracle, mode, run, root, templates):
    # The same one-pass atom37, final pair and block-zero pair bounds as gate.py.
    exact = mode == 'exact'
    bounds = (1e-4, 1e-4, 1e-5) if exact else (.02, .005, .002)
    env = dict(os.environ, AF2_TEST_MASKS=str(oracle))
    path = root / 'oracle.pdb'
    log = run(path, ['--use-dropout', '--recycles=0', f'--oracle={oracle}'], env)
    checks = list(zip(('atom37 positions', 'evoformer pair', 'evoformer block 0 pair'), bounds))
    if exact and templates:
        # A masked pre-omega at a padded start still reaches the template projection.
        checks.insert(0, ('template torsion features', 1e-4))
    for label, bound in checks:
        match = re.search(rf'{label}\s+relRMS (\S+)', log)
        assert match and float(match[1]) <= bound, (label, bound, log)
    # Also use normal storage/fusion (--oracle uses float pair and MSA
    # storage). If available, replay the reference draws through a graph.
    for p in (0, 3):
        data = oracle / f'pass-{p}.npz'
        if p and not data.exists():
            continue
        path = root / ('normal.pdb' if not p else 'recycled.pdb')
        log = run(path, ['--use-dropout', f'--recycles={p}'], env)
        if p:
            assert 'graph replay' in log
        errors = compare(prediction(path), np.load(data))
        print(mode, 'pass', p, 'CA RMSD, pLDDT MAE, |delta pTM|, PAE MAE:', *errors)
        # One-pass tolerances. Recycle feedback can switch discrete distance
        # bins, so report later differences without applying one-pass limits.
        assert np.isfinite(errors).all()
        if not p:
            limits = (.005, .01, .0001, .005) if exact else (.3, .5, .01, .3)
            assert all(x < limit for x, limit in zip(errors, limits)), (errors, limits)


def compare(pred, ref):
    x, y = [a - a.mean(0) for a in (pred['ca'], ref['ca'].astype(float))]
    u, _, v = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ v)
    rmsd = np.sqrt(np.mean(np.sum((x @ u @ v - y)**2, axis=1)))
    return [rmsd] + [np.abs(pred[k] - ref[k].ravel()).mean() for k in ('plddt', 'ptm', 'pae')]


def check(args, mode, root, x):
    passes = 4
    length, templates = int(x['meta/tokens']), int(x.get('meta/templates', 0))
    assert x['meta/passes'] >= passes, 'prepare at least four passes (--recycles=3)'
    common = [f'--weights={args.weights}']
    if mode == 'exact':
        common.append('--exact')
    env = dict(os.environ, AF2_TEST_DUMP='1')

    def run(out, flags, environ):
        cmd = [args.binary, args.input, *common, f'--out={out}', '--raw-confidences', *flags]
        p = subprocess.run(cmd, env=environ, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        out.with_suffix('.log').write_text(p.stdout)
        assert p.returncode == 0, p.stdout
        return p.stdout

    if args.oracle:
        reference(args.oracle, mode, run, root, templates)

    def flags(seed, default=None):
        opts = [f'--recycles={passes - 1}']
        if seed is not None:
            opts.append('--use-dropout')
            if seed != default:
                opts.append(f'--seed={seed}')
        return opts

    def same(a, b):
        other = prediction(b)
        for k, v in prediction(a).items():
            np.testing.assert_allclose(v, other[k], atol=.001 if k == 'ca' else 1e-5, rtol=1e-6)

    a, b, off, direct = [root / (name + '.pdb') for name in ('a', 'b', 'off', 'direct')]
    for out, seed in [(a, 7), (b, 8), (off, None)]:
        assert 'graph replay' in run(out, flags(seed), env), 'use a test build with CUDA graphs'
    assert 'graph replay' not in run(direct, flags(7), dict(env, AF2_TEST_NO_GRAPH='1'))
    same(a, direct)

    def digests(out):
        return masks(out, length, templates, passes)

    ah, bh = digests(a), digests(b)
    assert ah == digests(direct) and set(ah).isdisjoint(bh)
    assert not np.array_equal(prediction(a)['pae'], prediction(b)['pae'])
    # The server supplies seed 7 only to enabled jobs. Override it for B, then inherit it again.
    jobs = root / 'jobs'
    jobs.mkdir()
    order = [(a, 7), (b, 8), (a, 7), (off, None), (a, 7)]
    for i, (_, seed) in enumerate(order):
        lines = [str(args.input), f'--out={root}/{i}.pdb', '--raw-confidences', *flags(seed, default=7)]
        (jobs / f'{i}.job').write_text('\n'.join(lines) + '\n')
    # Reject duplicate seeds in a single request, as the C++ exporter does.
    bad = [str(args.input), f'--out={root}/bad.pdb', *flags(7), '--seed=8']
    (jobs / 'duplicate.job').write_text('\n'.join(bad) + '\n')
    (jobs / 'quit.job').write_text('quit\n')
    subprocess.run([args.binary, '-', *common, f'--serve={jobs}', '--seed=7', '--warm=64,8,8,0'],
                   env=env, check=True, timeout=300)
    assert (jobs / 'duplicate.done').read_text().strip() != '0' and 'seed' in (jobs / 'duplicate.log').read_text()
    assert not (root / 'bad.pdb').exists()
    for i, (cold, seed) in enumerate(order):
        assert (jobs / f'{i}.done').read_text().strip() == '0', (jobs / f'{i}.log').read_text()
        warm = root / f'{i}.pdb'
        same(warm, cold)
        if seed is not None:
            assert digests(warm) == (ah if seed == 7 else bh)
        else:
            assert not list(root.glob(f'{i}.pdb.masks-*'))
    print(mode, 'graph/direct and cold/resident A-B-A-off-A passed. Seed 7 SHA-256 per pass:', *ah)
    return ah, bh


def sample(args, root):
    """Exercise the ordinary command, including both template-enabled models."""
    with args.a3m.open() as f:
        next(line for line in f if line.startswith('>'))
        query = next(f).strip()
    slots = args.template.split(',')
    assert query and len(slots) == 4 and all(slots), 'provide a single-chain A3M and four template slots'
    for model in (1, 2):
        for count in range(5):
            flags = [args.binary, f'--model=model_{model}_ptm', '--defaults', '--use-dropout',
                     f'--sequence={query}', f'--a3m={args.a3m}', '--raw-confidences']
            if args.weights_dir:
                flags.append(f'--weights-dir={args.weights_dir}')
            if count:
                flags.append('--template=' + ','.join(slots[:count]))
            prefix = f'm{model}-t{count}'
            for i, seed in enumerate([7, 8, 9, 10, 11, 7]):
                out = root / f'{prefix}-{i}.pdb'
                p = subprocess.run([*flags, f'--seed={seed}', f'--out={out}'], text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
                out.with_suffix('.log').write_text(p.stdout)
                assert p.returncode == 0, p.stdout
                r = prediction(out)
                assert len(r['ca']) == len(query) and 0 <= r['ptm'] <= 1
                summary = json.loads((root / (out.stem + '_summary_confidences.json')).read_text())
                detail = json.loads((root / (out.stem + '_confidences.json')).read_text())
                assert np.isfinite([summary['mean_plddt'], summary['ptm']]).all()
                assert np.isfinite(detail['atom_plddts']).all()
                for key in ('pae', 'contact_probs'):
                    matrix = np.asarray(detail[key])
                    assert matrix.shape == (len(query), len(query)) and np.isfinite(matrix).all()
                if i == 0:
                    first = r
                elif i == 5:
                    for k, v in first.items():
                        np.testing.assert_array_equal(v, r[k])
            print(prefix, 'five seeds and repeat passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='./cf-af2')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input', type=Path, help='prepared features for a test build')
    inputs.add_argument('--a3m', type=Path, help='single-chain A3M for the five-seed normal CLI check')
    parser.add_argument('--template', help='four comma-separated slots for the CLI check')
    parser.add_argument('--weights-dir', type=Path, help='normal CLI checkpoint cache')
    parser.add_argument('--weights', type=Path, help='exported float32 weights for --input')
    parser.add_argument('--oracle', type=Path, help='optional dropout_oracle.py export for this input')
    parser.add_argument('--out', type=Path, help='keep results in this new directory')
    args = parser.parse_args()
    if args.a3m:
        if not args.template or args.weights or args.oracle:
            parser.error('--a3m takes --template and optionally --weights-dir')
        with tempfile.TemporaryDirectory() as tmp:
            if args.out:
                args.out.mkdir(parents=True)
            return sample(args, args.out or Path(tmp))
    if not args.weights or args.template or args.weights_dir:
        parser.error('--input takes --weights and optionally --oracle')
    subprocess.run([args.binary, '--test-dropout'], check=True, timeout=60)
    x = read_native(args.input)
    with tempfile.TemporaryDirectory() as tmp:
        hashes = []
        for mode in ('exact', 'fast'):
            root = (args.out or Path(tmp)) / mode
            root.mkdir(parents=True)
            hashes.append(check(args, mode, root, x))
        assert hashes[0] == hashes[1], 'masks changed with precision'


if __name__ == '__main__':
    main()
