"""Export a monomer pass and its actual Bernoulli draws from ColabFold 1.5.5's AF2.

Run with alphafold-colabfold==2.3.6 in an isolated test environment. The
prepared features are the native oracle's. Both graphs use the same original
NPZ weights (dev/tools/af2/export_weights.py for the CUDA side).
"""
import argparse
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from oracle import exclude_missing_torsions, read_native, write_native


def common_frame(src, dest, x, t, length):
    """Make an independent fixture. Never rewrite an existing input."""
    dest.mkdir(parents=True)
    for name in ('model.idx', 'model.bin'):
        shutil.copyfile(src / name, dest / name)
    if not t:
        return
    # The first pre-omega has two zero-padded atoms. Roundoff
    # normalising a degenerate frame can yield an arbitrary unit vector.
    # Place N at (1, 0, 0) to make that cancellation exact in both graphs
    # without also degenerating the first phi.
    xyz = x['t/positions'].reshape(t, length, 37, 3)
    mask = x['t/mask'].reshape(t, length, 37)
    assert mask[:, 0, 0].all(), 'common frame requires the first N in each template'
    xyz[:] = (xyz - xyz[:, :1, :1] + np.array([1, 0, 0], np.float32)) * mask[..., None]
    offset = next(int(s.split()[2]) for s in (dest / 'model.idx').read_text().splitlines()
                  if s.startswith('t t/positions '))
    with (dest / 'model.bin').open('r+b') as out:
        out.seek(offset * 4)
        xyz.tofile(out)


def batch(x, w, p):
    l, n, e = (int(x['meta/' + key]) for key in ('tokens', 'msa_rows', 'extra_rows'))
    t = int(x.get('meta/templates', 0))
    aa = x['aatype']
    # CUDA's converted monomer drops the (always zero) between-segment column.
    result = dict(aatype=aa, residue_index=x['residue_index'], seq_mask=x['seq_mask'],
                  target_feat=np.eye(22, dtype=np.float32)[aa + 1],
                  atom14_atom_exists=w['c/atom14_mask'].reshape(-1, 14)[aa],
                  atom37_atom_exists=w['c/atom37_mask'].reshape(-1, 37)[aa],
                  residx_atom37_to_atom14=w['c/atom37_to_atom14'].reshape(-1, 37)[aa])
    for key in ['msa_feat', 'msa_mask', 'extra_msa', 'extra_has_deletion',
                'extra_deletion_value', 'extra_msa_mask']:
        shape = (n, l, 49) if key == 'msa_feat' else (n if key == 'msa_mask' else e, l)
        result[key] = x[f'f{p}/{key}'].reshape(shape)
    if t:
        a = x['t/aatype'].reshape(t, l)
        pos = x['t/positions'].reshape(t, l, 37, 3)
        mask = x['t/mask'].reshape(t, l, 37)
        pb = (np.arange(t)[:, None], np.arange(l), np.where(a == 7, 1, 3))
        result.update(template_aatype=a, template_all_atom_positions=pos, template_all_atom_masks=mask,
                      template_mask=np.ones(t, np.float32), template_pseudo_beta=pos[pb],
                      template_pseudo_beta_mask=mask[pb])
    return result


# CUDA stores multiplication out/in, attention start/end and then the MSA row.
SITES = ('triangle_multiplication_outgoing', 'triangle_multiplication_incoming',
         'triangle_attention_starting_node', 'triangle_attention_ending_node',
         'msa_row_attention_with_pair_bias')


def pack(draws, length, templates):
    """Check execution order, configured rate and sharing before serialising."""
    it = iter(draws)

    def stack(blocks, pair, msa):
        out = []
        order = [4, 0, 1, 2, 3] if msa else [2, 3, 0, 1]
        for _ in range(blocks):
            block = {}
            for i in order:
                name, rate, keep = next(it)
                assert name == SITES[i], (i, name)
                assert np.isclose(rate, .85 if i == 4 else .75)
                c = msa if i == 4 else pair
                assert keep.shape == ((length, 1, c) if i == 3 else (1, length, c)), keep.shape
                block[i] = keep.astype(np.uint8).tobytes()
            out.extend(block[i] for i in sorted(block))
        return b''.join(out)

    template = stack(templates * 2, 64, 0)
    extra = stack(4, 128, 64)
    main = stack(48, 128, 256)
    assert next(it, None) is None
    return extra + main + template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--params', required=True, help='directory containing params_model_1_ptm.npz etc.')
    parser.add_argument('--model', default='model_1_ptm')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--common-frame', action='store_true',
                        help='translate template origins and save the identical input for CUDA under OUT/input')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--passes', type=int, default=1)
    parser.add_argument('--no-dropout', action='store_true')
    args = parser.parse_args()
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from alphafold.model import all_atom, config, modules, utils
    exclude_missing_torsions(all_atom)
    jax.config.update('jax_default_matmul_precision', 'highest')
    x = read_native(args.input)
    w = read_native(args.weights)
    l, t = int(x['meta/tokens']), int(x.get('meta/templates', 0))
    assert not w['meta/multimer'] and 1 <= args.passes <= x['meta/passes']
    assert 0 <= args.seed < 2**32
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('use a new or empty --out directory to avoid stale masks')
    if args.common_frame:
        common_frame(args.input, args.out / 'input', x, t, l)
    cfg = config.model_config(args.model).model
    cfg.global_config.eval_dropout = not args.no_dropout
    cfg.global_config.bfloat16 = False
    cfg.rank_by = 'plddt'
    evo = cfg.embeddings_and_evoformer
    assert not t or evo.template.enabled
    evo.template.enabled = bool(t)
    for stack in (evo.evoformer, evo.template.template_pair_stack):
        for name in SITES[:2]:
            stack[name].fuse_projection_weights = True
    with np.load(os.path.join(args.params, f'params_{args.model}.npz'), allow_pickle=False) as npz:
        params = utils.flat_params_to_haiku(npz, fuse=True, to_jnp=True)

    # get_confidence_metrics replaces the head with the PAE matrix in the
    # returned dictionary. Keep the unrounded head logits for --oracle too.
    confidence = modules.confidence.get_confidence_metrics

    def metrics(prediction_result, **kwargs):
        return dict(confidence(prediction_result, **kwargs),
                    pae_logits=prediction_result['predicted_aligned_error']['logits'])

    def forward(features):
        return modules.AlphaFold_noE(cfg)(features, is_training=False, return_representations=True)

    # Observe the reference's own random.bernoulli. A callback runs for every
    # actual iteration of hk.scan, including separate template slots.
    draws = []
    original, bernoulli = modules.dropout_wrapper, jax.random.bernoulli

    def observe(module, *a, **kw):
        assert kw['is_training'] is False
        if module.name not in SITES:
            assert module.config.dropout_rate == 0, module.name

        def draw(key, p, shape):
            keep = bernoulli(key, p, shape=shape)
            jax.debug.callback(lambda k: draws.append((module.name, p, np.asarray(k))), keep, ordered=True)
            return keep
        with patch.object(jax.random, 'bernoulli', draw):
            return original(module, *a, **kw)

    # Take the gate's block-zero pair directly from this stochastic pass.
    # Rerunning shorter stacks would change the reference's random keys.
    taps = {}

    def intercept(next_fn, a, kw, ctx):
        m = ctx.module
        result = next_fn(*a, **kw)
        if ctx.method_name == '__call__' and isinstance(m, modules.EvoformerIteration):
            key = 'o/extra1/pair' if m.is_extra_msa else 'o/evo1/pair'
            jax.debug.callback(lambda v: taps.setdefault(key, np.asarray(v)), result['pair'], ordered=True)
        if ctx.method_name == '__call__' and m.name == 'template_single_embedding':
            jax.debug.callback(lambda v: taps.setdefault('o/tmpl/feat', np.asarray(v)), a[0], ordered=True)
        return result

    prev = dict(prev_msa_first_row=jnp.zeros((l, 256)), prev_pair=jnp.zeros((l, l, 128)),
                prev_pos=jnp.zeros((l, 37, 3)))
    run = jax.jit(hk.transform(forward).apply)
    key = jax.random.PRNGKey(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with hk.intercept_methods(intercept), patch.object(modules, 'dropout_wrapper', observe), \
            patch.object(modules.confidence, 'get_confidence_metrics', metrics):
        for p in range(args.passes):
            draws.clear()
            key, subkey = jax.random.split(key)
            r = jax.device_get(run(params, subkey, {**batch(x, w, p), 'prev': prev}))
            jax.effects_barrier()
            prev = r['prev']
            if args.no_dropout:
                assert not draws
            else:
                (args.out / f'masks-{p}.bin').write_bytes(pack(draws, l, t))
            print(f'pass {p}: {len(draws)} masks, pLDDT {r["mean_plddt"]:.5f}, pTM {r["ptm"]:.6f}', flush=True)
            np.savez(args.out / f'pass-{p}.npz', ca=prev['prev_pos'][:, 1], plddt=r['plddt'],
                     ptm=r['ptm'], pae=r['predicted_aligned_error'])
            if p == 0:
                write_native(args.out, {
                    **taps,
                    'o/full/msa_first_row': prev['prev_msa_first_row'], 'o/full/pair': prev['prev_pair'],
                    'o/full/single': r['representations']['single'],
                    'o/full/final_atom_positions': prev['prev_pos'],
                    'o/full/plddt_logits': r['predicted_lddt']['logits'],
                    'o/full/pae_logits': r['pae_logits'],
                    'o/full/distogram_logits': r['distogram']['logits'],
                })


if __name__ == '__main__':
    main()
