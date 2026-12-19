# RFD4-Proteina on CUDA

`./cf-rfd4p` runs RFD4-Proteina, a generative protein design model. You describe what to build in a job file - a
length, a contig of segments, an input structure to keep parts of, and conditions on them - and it samples a new
all-atom protein (backbone, sequence and side chains) by flow matching and writes it as PDB or mmCIF. One job file
in, one structure out, in a single process: the featuriser, the trunk, the autoencoder and the flow sampler are all
here, with no Python, JavaScript or PyTorch on the path.

It runs every task RFD4-Proteina's shipped presets cover; the table under "Example jobs" lists them.

## Quick start

```
bash build.sh rfd4p                                    # builds ./cf-rfd4p (a plain `bash build.sh` does not)

./cf-rfd4p --job=cpp/rfd4p/featurise/gate-fold.json --out=design.pdb
generated 53 residues, 458 atoms over 60 steps (120 trunk passes) -> design.pdb
  sampling 0.68 s

./cf-rfd4p --job=cpp/rfd4p/featurise/gate-oracle-ppi.json --designs=3 --out=binder.pdb
./cf-rfd4p --job=cpp/rfd4p/featurise/gate-raw-6mrr.json --seed=7 --out=scaffold.cif
```

Each run writes the featurised job beside the job file (`<job>.featurised/` and `<job>.featurised-gen/`);
`--work-dir=<dir>` puts them elsewhere (`<dir>` and `<dir>-gen`). Without it, simultaneous runs of one job file take
`<job>.2.featurised/` and so on.
The first run downloads the int8 weights (361 MB, from
[sokrypton/af3-any-model](https://huggingface.co/sokrypton/af3-any-model/tree/main/rfd4p)) into `~/.cache/localfold`,
or into `--weights-dir=<dir>`.

## Example jobs

Every job below is a working file in `cpp/rfd4p/featurise/`. The structures they design against are in
`fixtures/examples/`, and raw deposited entries in `fixtures/rcsb/`. A path inside a job is read relative to the
job file.

| task | example job | what it does |
|---|---|---|
| unconditional | `gate-fold.json`, `gate-pair.json` (two chains), `gate-oracle-uncond.json` | contig segments only, no input |
| fold-conditioned | `gate-metrics.json`, `gate-conditions-interactions.json` | secondary structure (`C_SEC`) and CATH (`C_CATH`) conditions |
| motif scaffolding, indexed | `gate-oracle-motif.json` | a motif kept at fixed positions in a new scaffold |
| motif scaffolding, unindexed | `gate-unindexed.json` | the motif placed wherever the model puts it |
| internal coordinate groups | `gate-oracle-groups.json`, `gate-crdgroups.json` | motifs that keep their shape but not their frame (`C_CRDGRP`) |
| protein-protein interface | `gate-oracle-ppi.json`, `gate-oracle-binder.json`, `gate-examples.yaml` (`--example=binder`) | a binder against a target chain, with hotspots (`C_HOT`) |
| DNA binding | `gate-oracle-dna.json`, `gate-raw-bcif.json` | a protein against a DNA duplex |
| small-molecule binding | `gate-oracle-sm.json`, `gate-oracle-disco.json` | a binder around a ligand, chirality kept |
| a raw PDB entry as input | `gate-raw-6mrr.json`, `gate-raw-1brs.json`, `gate-structure-contig.json` | a contig and conditions over a deposited structure |
| mixed polymers | `gate-mixed.json` | protein, DNA and RNA segments generated together |
| partial diffusion | `gate-partial-1brs.json`, `gate-partial.json`, `gate-partial-t.json`, `gate-partial-couple.json` | a known structure noised part-way and denoised: a diversified scaffold |
| inverse folding | `gate-inverse.json` | the backbone held, the sequence and side chains redesigned |
| sampler settings | `gate-sampling.json` | upstream's `sampling` block |

Many of these run only 3 to 25 steps, because they exist to reach one part of the featuriser quickly. Set `nsteps`
to 60 for a real design.

## The job file

A job is RFD4-Proteina's condition spec, written as JSON or YAML. Field names are accepted in upstream's snake case
or in camel case.

### Two complete jobs

The simplest kind of job builds a chain from nothing. This is `gate-fold.json`: three protein segments - a
24-residue helix, a 5-residue loop, a second 24-residue helix - and nothing else.

```json
{
  "contig": "h1:24-24P,l1:5-5P,h2:24-24P",
  "nsteps": 60,
  "recycleSchedule": "low"
}
```

A job with an input structure keeps part of it and designs the rest. This is `gate-raw-6mrr.json`: it takes residues
1-68 of chain A of a deposited entry, holds the coordinates of residues 1-30 and the sequence of the whole chain,
and generates the rest.

```json
{
  "input": "../../../fixtures/rcsb/6mrr.cif.zst",
  "contig": "A1-68",
  "conditions": {
    "C_CRD": { "true": [ { "select": "sel('A/*/[1-30]')" } ] },
    "C_SEQ": { "true": [ { "select": "sel('A')" } ] }
  },
  "nsteps": 4
}
```

### Fields

| field | |
|---|---|
| `contig` | the chain or chains to build, segments joined by `,`. `name:min-maxP` is a new segment whose length is drawn from the range (suffix `P` protein, `D` DNA, `R` RNA; the name lets a condition select it), `50-50` an unnamed one, `A16-35` residues 16-35 of the input's chain A kept as they are, and `/0` a chain break. Required when there is no input |
| `input` | an input structure: mmCIF or BinaryCIF, plain, gzip or Zstandard; a path or a list of paths |
| `conditions` | `{condition: {value: [{"select": ...}, ...]}}`. Each arm applies its value to the atoms its selections match. Arms apply in the order the file writes them, so the last one wins an atom that two select |
| `input_as_annotated_cif` | `true` means the input already carries its conditions as annotations (the presets' `.cif.zst` files) and is the whole job. Otherwise the input is a raw structure, prepared as upstream prepares one: one alternate conformer, waters and hydrogens dropped, missing atoms added, link chemistry applied, assembly 1 of a deposited entry |
| `nsteps` | sampler steps, 60 by default |
| `recycleSchedule` | the trunk's recycle depth per step: `none`, `low`, `medium` (the default), `high`, each also as `/flat`, `/front_loaded`, `/midpeak`, the `thinking_*` names, or a number for a fixed depth |
| `partialTrajectoryFractionSteps` | partial diffusion starting from this fraction of the schedule (`partial_trajectory_fraction_steps`); `partialTBackbone`, `partialTLatent` and `couplePartialT` are upstream's other forms |
| `inverseFolding` | `true` redesigns the sequence and side chains on the input's backbone |
| `sampling` | upstream's sampler config: `bb_ca` and `local_latents`, each with `schedule`, `gt` (`p`, `clamp_val`) and `simulation_step_params` (`sampling_mode` `vf_tsr` - the released sampler and the default - `vf` or `sc`; `center_every_step`) |
| `metrics_tags` | upstream's tags, which decide which metrics `--metrics=` computes and which refolding `--refold` scores |

A spec written in upstream's per-example shape takes only `input`, `input_as_annotated_cif`, `contig` and
`conditions`, and refuses any other field by name.

A YAML file may hold several named examples, with a `global_args` block folded into each; `--example=<name>` picks
one, and such a file with no `--example=` is refused. `gate-examples.yaml` is one.

### Selections

A selection names atoms in upstream's query language, evaluated as atomworks evaluates it:

```
sel('chain/res_name/res_id/atom_name')
```

Any field may be `*`, a list (`[16-35,52-71]`) or a range, and selections join with `or`, `and`, `not`, `|` and `&`.
Atomworks' derived annotations (`has_nan_coord()` and the rest) are available. Residue numbers are the input's own.
A nucleic acid's primed atom names (`C1'`) must be written in double quotes.

### Conditions

Every condition RFD4-Proteina's editor offers:

| condition | values | |
|---|---|---|
| `C_CRD` | `true` / `false` | keep these atoms' coordinates |
| `C_CRDGRP` | a group id from 1 | internal coordinate groups: atoms that move together, shape kept |
| `C_SEQ` | `true` / `false` | keep the residue's identity |
| `C_SEQ_PROB_<token>` | a probability | sequence probabilities (they must sum to one where fully given) |
| `C_IDX`, `C_IDXGRP` | `true`/`false`, a group | indexed or unindexed motif, and its index groups (`group:` is read only under `C_IDX: false`) |
| `C_HOT` | `true` | hotspots the design must contact |
| `C_SEC` | `HELIX`, `SHEET` (or `STRAND`), `LOOP` | secondary structure |
| `C_CATH` | a CATH label, e.g. `3.40.50` | fold class |
| `C_CENTROID` | three numbers | a chain's centroid |
| `C_MCOORD` | `METAL`, `COORDINATING` | metal coordination |
| `C_RAS` | `BURIED`, `INTERMEDIATE`, `EXPOSED` | relative solvent accessibility |
| `C_HB` | `DONOR`, `ACCEPTOR`, `BOTH` | hydrogen bonds |
| `C_SALT` | `POSITIVE`, `NEGATIVE` | salt bridges |
| `C_PICATION` | `AROMATIC`, `CATION`, `BOTH` | pi-cation contacts |
| `C_PISTACK`, `C_HPHOB` | `true` | pi-stacking, hydrophobic contacts |
| `C_NA_SS_STATE` | `PAIR`, `LOOP` | nucleic-acid secondary structure (base pairs, `C_BP`, are read from an annotated input; a two-body condition cannot be written in a job) |
| `C_NTR`, `C_CTR` | `true` | terminus flags (accepted; this checkpoint reads neither) |

`gate-conditions.json`, `gate-conditions-interactions.json` and `gate-conditions-termini.json` set all of them on
1PRW.

A job upstream would refuse is refused here too, in upstream's words and naming the check: an overlapping or
out-of-range segment, a duplicate segment name, an unknown condition or enum value, a coordinate group over a
`C_CRD` atom, sequence probabilities that do not sum, two preserved segments too far apart to be bonded, and the
rest of upstream's batch invariants.

## Options

```
./cf-rfd4p --job=<spec.json|yaml> [--out=design.pdb] [options]
```

| flag | default | |
|---|---|---|
| `--job=<file>` | | the job (JSON or YAML) |
| `--example=<name>` | | which example of a spec holding several |
| `--out=<path>` | `design.pdb` | a `.cif` name writes mmCIF; design 2 onwards goes to `<stem>_2`, ... |
| `--designs=N` | 1 | N designs from one featurisation with the weights loaded once, each with its own noise (seed + design) |
| `--seed=N` | 0 | the job's seed, for the featuriser and the sampler alike |
| `--metrics=<file.json>` | | upstream's design metrics and pre-oracle filters, one file per design |
| `--refold[=af3\|af2]` | `af3` | with `--metrics=`: refold each design that passes the filters |
| `--weights=<dir>` | fetched | af3-any-model's `rfd4p*.bin.zst` and `config.json`, read from this directory |
| `--weights=<dir>` | | float32 weights exported from NVIDIA's checkpoint, instead |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |
| `--config=<config.json>` | the one beside the weights | the checkpoint's `config.json` |
| `--work-dir=<dir>` | `<job>.featurised` | where the featurised input is written (and `<dir>-gen` beside it) |
| `--ccd-dir=<dir>` | `~/.cache/localfold/ccd` | where components fetched from the RCSB (for a raw structure's non-standard residues) are cached |

### Advanced options

| flag | |
|---|---|
| `--no-fp8` | on a card with FP8 tensor instructions (compute capability 8.9 on), the fast path without them |
| `--mem` | print the device memory in use at each phase, and the largest scratch buffers |

`./cf-rfd4p <input dir> (--weights=<dir> | --weights=<dir>) ...` designs from an already featurised directory, and
`--oracle=`, `--gen-oracle=`, `--enc-oracle=` and `--dump-sample=` compare the port with its references stage by
stage. Those are development arms, described in [`dev/rfd4p.md`](../dev/rfd4p.md).

## Output

- The design, PDB or mmCIF. Anything kept from the input keeps its chain letter. A contig numbers each chain from 1,
  as upstream does (`A17-131` becomes 1-115); without one, the numbers are the input's, shifted after a new segment.
  The design is aligned onto the input's frame where the job conditions coordinates. A multi-chain design is
  written as chains. Only generated and indexed residues are written; an unindexed motif's context tokens are not.
- One line per design: residues, atoms, steps and trunk passes, and the sampling time.
- With `--metrics=<file.json>`, upstream's design metrics for each design, keyed as upstream keys them
  (`clash_metrics.frac_atoms_clashing_1p5A`, `sse_accuracy.overall_accuracy`, ...): amino-acid composition, bond
  lengths, clashes, hotspot obedience, sequence adherence, P-SEA secondary structure against `C_SEC`, sequence
  identity to the input, the motif RMSDs, and the pre-oracle verdict filter by filter. Which are computed follows
  the job's `metrics_tags`; an untagged job gets the composition and the unknown-residue filter alone.
- With `--refold`, each design that passes the filters is refolded from its sequence with `./cf-af3` (or `./cf-af2`
  with `--refold=af2`, protein-only designs), which must be built beside `cf-rfd4p`, as upstream's evaluation
  refolds with AlphaFold 3 or 2. It writes `<design>.refold.json` - the oracle's confidences, the
  design-against-refold RMSDs and the pass criteria under the job's refolding tags - and, under
  `<design>_refold/`, the refold's job, files and structure.

## Weights and licence

RFD4-Proteina's weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the
Institute for Protein Design, University of Washington; released by NVIDIA).

The port reads NVIDIA's checkpoint as [af3-any-model](https://huggingface.co/sokrypton/af3-any-model/tree/main/rfd4p)
publishes it: the state dict as records with the checkpoint's own `config.json`, int8 by default (361 MB against the
float32 file's 1.5 GB; the matrices coded per channel and block, decoded on the device, the rest float16; relative
RMS 5.4e-3 over the model). A design from it is a different sample from the float32 checkpoint's at the same seed,
not a worse one. `--weights=<dir>` reads such a directory (`rfd4p.bin.zst`, the float32 file, works too), and
`--weights=<dir>` float32 weights exported from NVIDIA's checkpoint.

## Accuracy

Against LocalFold's CPU (JavaScript) reference, stage by stage on the float32 checkpoint, the trunk's worst stage is 5.80e-07 with
`--f32` and 1.09e-03 on the default path. A design is a chain - consecutive CA-CA around 3.8 Å - and keeps its
motif; inverse folding holds the input backbone to 0.0005 Å. The sampler is chaotic, so a design reproduces at the
same seed on the same GPU and lands on another member of the distribution on another card.

## Speed

An unconditioned monomer, 60 steps, the `medium` recycle schedule (180 trunk passes), the default (fast) path, the warm design of
`--designs=3`; seconds:

| | 128 tokens | 256 | 512 |
|---|---:|---:|---:|
| A100 | 1.18 | 3.22 | 11.23 |
| RTX PRO 6000 | 0.74 | 1.97 | 8.34 |
| L4 | 3.04 | 13.31 | 56.26 |

Against PyTorch on an A100, at 100 tokens with the same settings: `cf-rfd4p` 0.96 s against 5.34 s for RFD4-Proteina's
own compiled run, its warm design (5.6x). `--designs=N` pays for the weights once: about 0.27 s a design after the first
on a short job. The A100 row was measured on 2026-11-30; the RTX PRO 6000 and L4 rows and the PyTorch run in November
2026.

## Limits

- Classifier-free guidance (`sampling.guidance_w` other than 1): upstream cannot run it on an RFD4 batch either.
- The guidance model (`contract_ca` and its kin), which needs a backward pass through the decoder.
- An input assembly that makes several copies of a chain, or places one by an operator other than "1".
- A sequence condition on a contig with no input structure: it could not apply, so it is refused rather than
  dropped.
- A comma between selection terms (`sel(a),sel(b)`): write `sel(a) | sel(b)` or `or`.
- A centroid of other than three numbers.
- New DNA and RNA segments (`D`, `R`) run here, but upstream refuses them and says that the model supports only
  protein ones.
- Refolding: a covalently attached modifier, a non-standard polymer residue, two instances of one chain id, a ligand
  chain id that sorts before a polymer's, Rosetta's developability criterion, and a two-chain design under
  `motif_scaffold_refolding` with `--refold=af2`.
- `motif_rmsd_filter` and `insertion_rmsd_filter` read keys no upstream metric produces, so they are indeterminate.
- The terminus flags (`C_NTR`, `C_CTR`) are accepted and reach nothing this checkpoint reads.
- Unlike upstream's, a design's mmCIF does not carry the job's conditions, so a job that refines it must state them again.

## Checking it

```
python3 rfd4p/gate.py [--only=<case or arm>] [--weights=<weights dir>] [--tmp=<dir>] [--write]
```

Forty jobs through `./cf-rfd4p --job` from af3-any-model's int8 weights alone: the converged designs (each a chain,
each keeping its motif, each held to its recorded signature), the short jobs that each reach a part of the
featuriser, a two-chain design in PDB and mmCIF, `--designs=3`, an unindexed motif's residue count, and twenty-three
refusals by name. A baseline is one machine's; `--write` re-records it after a deliberate change.

Development notes: [dev/rfd4p.md](../dev/rfd4p.md).
