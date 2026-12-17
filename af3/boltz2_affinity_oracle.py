"""Genuine Boltz-2 (2.2.1) affinity run, recording what each affinity module is handed and what it computes - the
oracle af3/test_affinity.cu holds src/affinity.cuh to.

  <python with boltz 2.2.1> af3/boltz2_affinity_oracle.py <input.yaml> <outdir> [boltz predict flags...]
  e.g. a protein with `msa: empty`, a ligand, `properties: [{affinity: {binder: <its id>}}]`, and --seed 42

Writes <outdir>/m{1,2}/<name>.f32 (raw float32, one file a tensor): the module's inputs as the port takes them (z: the trunk pair, already
cross-masked by boltz2.py; s: s_inputs; rep: token_to_rep_atom @ x_pred; binder, receptor: 0/1 per token), the pair at
three seams (zIn: after the s_to_z terms - the conditioner's input; zCond: after the conditioner - the stack's input;
zStack: the stack's output), g (the masked mean, out_mlp's input) and the outputs (value, logit).
"""
import os
import sys

import numpy as np
import torch

from boltz.model.modules import affinity as affmod

OUT = None
CALL = [0]


def _np(t):
  return t.detach().float().cpu().numpy()


_orig_forward = affmod.AffinityModule.forward


def forward(self, s_inputs, z, x_pred, feats, multiplicity=1, use_kernels=False):
  rec = {}
  hooks = []
  def grab(name, which='in'):
    def hook(mod, args, kwargs, out=None):
      if which == 'in':
        rec[name] = _np(kwargs['z_trunk'] if 'z_trunk' in kwargs else args[0])
      else:
        rec[name] = _np(out)
    return hook
  hooks.append(self.pairwise_conditioner.register_forward_pre_hook(grab('zIn'), with_kwargs=True))
  hooks.append(self.pairformer_stack.register_forward_pre_hook(grab('zCond'), with_kwargs=True))
  hooks.append(self.pairformer_stack.register_forward_hook(
      lambda m, a, o: rec.__setitem__('zStack', _np(o))))
  hooks.append(self.affinity_heads.affinity_out_mlp.register_forward_pre_hook(
      lambda m, a: rec.__setitem__('g', _np(a[0]))))
  try:
    out = _orig_forward(self, s_inputs, z, x_pred, feats, multiplicity=multiplicity, use_kernels=use_kernels)
  finally:
    for h in hooks:
      h.remove()
  x = x_pred.reshape(-1, x_pred.shape[-2], 3) if x_pred.dim() == 4 else x_pred
  rep = torch.bmm(feats['token_to_rep_atom'].float(), x.float())
  pad = feats['token_pad_mask'].float()
  rec.update(
      z=_np(z[0]), s=_np(s_inputs[0]), rep=_np(rep[0]),
      binder=_np((feats['affinity_token_mask'].float() * pad)[0]),
      receptor=_np(((feats['mol_type'] == 0).float() * pad)[0]),
      value=_np(out['affinity_pred_value']).reshape(-1),
      logit=_np(out['affinity_logits_binary']).reshape(-1))
  for k in ('zIn', 'zCond', 'zStack'):
    rec[k] = rec[k][0]
  rec['g'] = rec['g'].reshape(-1)
  CALL[0] += 1
  out_dir = os.path.join(OUT, f'm{CALL[0]}')
  os.makedirs(out_dir, exist_ok=True)
  for k, v in rec.items():
    np.ascontiguousarray(v, dtype=np.float32).tofile(os.path.join(out_dir, f'{k}.f32'))
  print(f'[dump] affinity_m{CALL[0]}: {rec["z"].shape[0]} tokens, value {rec["value"][0]:.6f} '
        f'logit {rec["logit"][0]:.6f}', flush=True)
  return out


affmod.AffinityModule.forward = forward

if __name__ == '__main__':
  yaml, OUT = sys.argv[1], sys.argv[2]
  os.makedirs(OUT, exist_ok=True)
  torch.set_float32_matmul_precision('highest')
  from boltz.main import cli
  sys.argv = ['boltz', 'predict', yaml, '--out_dir', OUT, '--no_kernels'] + sys.argv[3:]
  cli()
