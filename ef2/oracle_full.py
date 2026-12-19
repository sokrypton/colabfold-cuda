"""biohub's RELEASED ESMFold2 (esm 3.5.0's EsmFold2Model: the MSA encoder, the LM encoder, the parcae recycle) on the
native port's OWN input - the oracle the released model's stages are held to. ef2/oracle.py is the pre-release
EsmFold2ExperimentalModel's (ESMFold2-Fast 600M with no alignment); nothing held the released model to biohub until this.

    ef2ref/bin/python ef2/oracle_full.py <export dir> --out <dir> [--loops 1] [--steps 4]

The input is ef2-featurise's export, alignment included, given to the model as its forward takes it. Made comparable:
  - float32 throughout: autocast off, TF32 off, the atom attention's bfloat16 cast neutralised, ESM-C in float32
  - no random draw before the sampler: the recycle's pair starts at ZERO (biohub draws a truncated normal), the
    language model's per-pass dropout is off, every alignment row is kept and no column is masked - the native port
    under --oracle does the same (trunk.cuh foldingTrunk's `deterministic`, msa.cuh msaEncode's)
so an export with at most msaMaxDepth (1024) rows is compared stage by stage: cf-ef2 <dir> --f32 --oracle=<out>.

Seams (o/...): lm_hidden, lm_z, s_inputs, z_init_1, z_init_2, rel_pos, token_bonds, and per pass k
loop<k>/lmenc (the LM encoder's refined pair), loop<k>/msa (the MSA encoder's pair), loop<k>/inject (their sum, into
the recycle norm), loop<k>/in and /out (the trunk's pair); distogram; cond/single, cond/pair; step<k>/x_noisy,
x_denoised (every denoiser call, m step<k>/t_hat); coords; conf/plddt_logits, conf/pae_logits.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle import read_native, write_native  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="biohub/ESMFold2")
    ap.add_argument("--loops", type=int, default=1, help="num_loops (passes = loops + 1)")
    ap.add_argument("--steps", type=int, default=4, help="num_sampling_steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    _autocast = torch.amp.autocast
    torch.amp.autocast = lambda device_type, *a, **k: _autocast(device_type, enabled=False)
    _autocast2 = torch.autocast
    torch.autocast = lambda device_type, *a, **k: _autocast2(device_type, enabled=False)
    torch.Tensor.bfloat16 = lambda self: self
    from esm.models.esmfold2 import EsmFold2Model
    from esm.models.esmfold2 import model as model_mod
    model_mod.EsmFold2Model._init_pair_state = lambda self, ref: torch.zeros_like(ref, dtype=torch.float32)

    x = read_native(args.input)
    T, A = int(x["meta/tokens"]), int(x["meta/atoms"])
    S = int(x["meta/msa_depth"])
    dev = args.device
    model = EsmFold2Model.from_pretrained(args.model, esmc_precision="fp32", device=dev).eval()
    model.set_kernel_backend(None)
    model.config.lm_encoder.lm_dropout = 0.0
    msa_cap = int(model.config.msa_encoder.max_depth)
    if S > msa_cap:
        sys.exit(f"{S} alignment rows: past msa max_depth {msa_cap} the model subsamples them - cut the input to {msa_cap}")

    L = lambda v: torch.as_tensor(np.asarray(v, np.int64), device=dev).reshape(1, -1)
    rows = torch.as_tensor(x["msa/rows"].astype(np.int64), device=dev).reshape(1, S, T)
    raw = np.nan_to_num(x["msa/deletion"].astype(np.float32)).reshape(1, S, T)
    feats = dict(
        token_index=L(x["token_index"]), residue_index=L(x["residue_index"]), asym_id=L(x["asym_id"]),
        sym_id=L(x["sym_id"]), entity_id=L(x["entity_id"]), mol_type=L(x["mol_type"]), res_type=L(x["res_type"]),
        input_ids=L(x["input_ids"]),
        token_bonds=torch.as_tensor(x["token_bonds"], device=dev).reshape(1, T, T, 1),
        token_attention_mask=torch.ones(1, T, dtype=torch.bool, device=dev),
        ref_pos=torch.as_tensor(x["ref_pos"], device=dev).reshape(1, A, 3),
        ref_element=L(x["ref_element"]),
        ref_charge=torch.as_tensor(x["ref_charge"].astype(np.int8), device=dev).reshape(1, A),
        ref_atom_name_chars=L(x["ref_atom_name_chars"]).reshape(1, A, 4),
        ref_space_uid=L(x["ref_space_uid"]),
        atom_attention_mask=torch.as_tensor(x["atom_mask"] > 0, device=dev).reshape(1, A),
        atom_to_token=L(x["atom_to_token"]), distogram_atom_idx=L(x["distogram_atom_idx"]),
        msa=rows, msa_attention_mask=torch.ones(1, S, T, dtype=torch.bool, device=dev),
        has_deletion=torch.as_tensor(raw > 0, device=dev),
        deletion_value=torch.as_tensor((math.pi / 2) * np.arctan(raw / 3.0), device=dev),
        deletion_mean=torch.as_tensor(x["deletion_mean"], device=dev).reshape(1, T),
    )

    out, metas = {}, {}
    first = lambda v: v[0] if isinstance(v, (tuple, list)) else v
    np_ = lambda v: first(v).detach().float().cpu().numpy()[0]
    hooks, counts = [], {}

    def every(module, key, take=lambda i, o: o):
        def hook(_m, inputs, output):
            k = counts.get(key, 0); counts[key] = k + 1
            out[key.format(k=k)] = np_(take(inputs, output))
        hooks.append(module.register_forward_hook(hook))

    def once(module, key, take=lambda i, o: o):
        def hook(_m, inputs, output):
            if key not in out:
                out[key] = np_(take(inputs, output))
        hooks.append(module.register_forward_hook(hook))

    _lm = model._compute_lm_hidden_states
    def lm_hidden(*a, **k):
        h = _lm(*a, **k)
        out.setdefault("o/lm_hidden", h.detach().float().cpu().numpy()[0])
        return h
    model._compute_lm_hidden_states = lm_hidden
    once(model.language_model, "o/lm_z")
    once(model.inputs_embedder, "o/s_inputs")
    for n in ("z_init_1", "z_init_2", "rel_pos", "token_bonds"):
        once(getattr(model, n), "o/" + n)
    every(model.lm_encoder, "o/loop{k}/lmenc")
    every(model.msa_encoder, "o/loop{k}/msa")
    every(model.parcae_input_norm, "o/loop{k}/inject", lambda i, o: i[0])
    every(model.folding_trunk, "o/loop{k}/in", lambda i, o: i[0])
    every(model.folding_trunk, "o/loop{k}/out")
    diffusion = model.structure_head.diffusion_module
    once(diffusion.conditioning, "o/cond/single", lambda i, o: o[0])
    once(diffusion.conditioning, "o/cond/pair", lambda i, o: o[1])
    steps = []
    def step_hook(_m, inputs, keywords, output):
        k = len(steps); steps.append(k)
        out[f"o/step{k}/x_noisy"] = keywords["x_noisy"].detach().float().cpu().numpy().reshape(-1, 3)
        out[f"o/step{k}/x_denoised"] = output["x_denoised"].detach().float().cpu().numpy().reshape(-1, 3)
        metas[f"o/step{k}/t_hat"] = float(torch.as_tensor(keywords["t_hat"]).reshape(-1)[0])
    hooks.append(diffusion.register_forward_hook(step_hook, with_kwargs=True))

    torch.manual_seed(args.seed)
    result = model(**feats, num_loops=args.loops, num_sampling_steps=args.steps, num_diffusion_samples=1,
                   msa_max_depth=msa_cap, msa_column_mask_rate=0.0)
    for h in hooks:
        h.remove()
    trunk_calls = counts.get("o/loop{k}/in", 0)
    if trunk_calls != args.loops + 1:     # (a coda run through the same module would be counted here)
        print(f"note: the trunk module ran {trunk_calls} times for {args.loops + 1} passes")
    out["o/distogram"] = result["distogram_logits"].detach().float().cpu().numpy()[0]
    out["o/coords"] = result["sample_atom_coords"].detach().float().cpu().numpy().reshape(-1, 3)
    for k in ("plddt_logits", "pae_logits", "pde_logits"):
        if k in result and torch.is_tensor(result[k]):
            v = result[k].detach().float().cpu().numpy()
            out["o/conf/" + k] = v[0] if v.shape[0] == 1 else v
    for k in ("ptm", "iptm"):
        if k in result and torch.is_tensor(result[k]):
            metas["o/conf/" + k] = float(result[k].reshape(-1)[0])
    metas["o/loops"] = trunk_calls
    metas["o/steps"] = len(steps)
    n = write_native(args.out, out, metas)
    print(f"{trunk_calls} trunk passes, {len(steps)} denoiser calls; {len(out)} tensors, {n * 4 / 2**20:.0f} MiB -> {args.out}")
    for k, v in out.items():
        if not k.startswith("o/step"):
            print(f"  {k:22s} {list(v.shape)}")
    print({k: v for k, v in metas.items() if k.startswith("o/conf")})


if __name__ == "__main__":
    main()
