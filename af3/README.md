# AlphaFold 3 in CUDA

`cf-af3` runs AlphaFold 3 natively on an NVIDIA GPU, and also the models built on it: Boltz-2, Chai-1, Protenix-2,
Protenix-v1, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenDDE-v2, OpenBind-0, OpenFold3, Mol-1, HelixFold3, Helico and Nucleo. It takes what AlphaFold 3 takes: an AlphaFold 3 job file,
or sequences with alignments. That covers proteins, DNA, RNA, ligands (by CCD code or SMILES), ions, glycans,
modified residues and bases, covalent bonds, templates, crosslinks, and several seeds and samples. It writes what
AlphaFold 3 writes: the structure and its confidence scores.

## Quick start

```
bash build.sh af3                          # once: the binary for this GPU (and the featuriser it links)
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
./cf-af3 --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE --model=boltz2 --search --out=6mrr.pdb
./cf-af3 --job=fixtures/af3-jobs/barnase_barstar.json --samples=5 --out=complex.cif
```

One process does everything: it downloads the weights the first time, featurises the input, runs the MSA search if
asked, and folds. No Python or Node is needed. The KRAS job takes 1.6 s from command to PDB on an A100 once the
weights are on disk. `--help` prints the options; a few advanced ones appear only in this README.

Requirements: an NVIDIA GPU (T4 and newer: sm_75, sm_80, sm_86, sm_89, ...), the CUDA toolkit to build (`nvcc`,
cuBLAS, CUPTI's headers), `g++`, and at run time `curl`, `gzip` and libzstd (the weight download and the MMseqs2
search). See the [top README](../README.md#what-you-need).

## Models

`--model=` picks the checkpoint. All run through this one binary on af3-any-model's published int8 weights
(huggingface.co/sokrypton/af3-any-model), each with its own conventions.

| `--model=` | model | download (about twice that on disk) | differences |
|---|---|---:|---|
| `af3` (default) | AlphaFold 3 | 350 MB | its weights need DeepMind's terms accepted (see [Weights and licence](#weights-and-licence)) |
| `boltz2` | Boltz-2 | 487 MB | reads pocket and contact constraints; a contact may name a ligand atom |
| `chai1` | Chai-1 | 312 MB | also downloads ESM2 3B (2.5 GB, about 5 GB on disk), whose embeddings it reads; reads pocket and contact constraints; its own sampler; chai-lab's ipTM, which reads lower than AlphaFold 3's, most of all with an ion or only short chains; no `--gpus` |
| `protenix2` | Protenix-2 | 292 MB | |
| `protenix1` | Protenix-v1 (Protenix v1.0.0's checkpoint) | 261 MB | Protenix-2's network and featurisation at AlphaFold 3's widths (128-channel pair), but for a template stack twice as wide as its 64-channel pair; no `--gpus` |
| `intellifold2` | IntelliFold-2 | 800 MB | wider pair: fewer tokens fit on a card |
| `rosettafold3` | RoseTTAFold3 | 352 MB | diffusion sampler only |
| `opendde` | OpenDDE | 541 MB | wider pair: fewer tokens fit on a card; no `--gpus` |
| `opendde_v2` | OpenDDE-v2 (OpenDDE 2.0.0; Aureka's OpenDDE-v2 Community License: a service for others needs notice to Aureka) | 749 MB | OpenDDE's network at 512 channels, 2.0.0's featurisation (every empty template slot GAP; an unknown residue a masked position); widest pair: fewest tokens fit; no `--gpus` |
| `openbind0` | OpenBind-0 | 351 MB | |
| `openfold3` | OpenFold3 preview-2 (OpenFold3 0.4.5) | 352 MB | OpenBind-0's network with its own weights; the token transformer's pair LayerNorm per block, the column attention's pair bias transposed, and an alignment's repeated rows kept |
| `mol1` | Mol-1 (Molence Bio) | 503 MB | built on Protenix-2, with a wider pair representation (448 channels) and a different trunk |
| `helixfold3` | HelixFold3 (Baidu PaddleHelix, 2025-07-14 weights; **non-commercial** (NC-SA): its code and weights are licensed for non-commercial use only, under Attribution-NonCommercial-ShareAlike terms that also forbid incorporating it into unauthorised automated systems (screening or design workflows)) | 357 MB | its own template embedder (108 channels), RoPE in the diffusion transformer and its atom attention, an atom-level confidence head that re-encodes the sampled atoms, 4,096 MSA rows, 10 passes with `--defaults`; writes an OXT only at a chain's last residue and an OP3 only at its first, and ranks by 0.8 ipTM + 0.2 pTM - has_clash. Proteins, DNA, RNA, CCD ligands, alignments and templates; a modified residue, an `X`, a SMILES ligand, a free standard residue as a ligand and chains out of its order (protein, RNA, DNA) are refused by name |
| `helico` | Helico (Open-Athena) | 232 MB | Protenix v1 trained without alignments and conditioned on a residue contact map instead (`--contacts=`, [below](#contacts-helico)); takes no alignment and no template (both refused) |
| `nucleo1` | Nucleo (`nucleo_post_casp` v1.0.3, Apache-2.0) | not published: `--weights=<dir>` of a blob converted from its checkpoint (1.0 GB in float32) | Protenix v1 retrained for RNA, without its template and contact-map conditioning: reads an RNA chain's alignment (`unpairedMsa`) as well as a protein's, takes no template (refused), counts every chain as its own entity, and adds `ptm_rna` - the pTM over the RNA tokens at US-align's RNA d0 - to the summary |

Every model other than Boltz-2 and Chai-1 refuses a job that carries pocket or contact constraints.

## Input

### A job file

`--job=<job.json>` reads an AlphaFold 3 job file in either dialect (AlphaFold Server's or the open one),
including glycans (a ligand chain of several components), covalent bonds (`bondedAtomPairs`), inline alignments
(`unpairedMsa`/`pairedMsa`) and templates, `userCCD`, and `modelSeeds` (every seed is folded). All fourteen of
AlphaFold 3's own example jobs fold; they are in `fixtures/af3-jobs/`. A job that asks for a template search needs
`--search-templates`. A job needs at least one polymer chain, and the fields that name another file (`unpairedMsaPath`,
`pairedMsaPath`, `mmcifPath`, `userCCDPath`) are refused: give their contents inline, or an alignment with `--a3m`.

**Pocket and contact constraints.** af3-any-model's `constraints` field, read by the two models trained on them,
Boltz-2 and Chai-1. Examples are in `fixtures/constraints/`.

```json
"constraints": [
  {"pocket": {"binder": "B", "contacts": [["A", 9], ["A", 12], ["A", 16]], "maxDistance": 6.0}},
  {"contact": {"token1": ["A", 41], "token2": ["B", 1, "PG"], "maxDistance": 8.0}}
]
```

A pocket asks the binder chain to sit within `maxDistance` of each listed residue. A contact asks two tokens to (a
residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. A job without constraints
folds exactly as it would otherwise.

**Crosslinks.** [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks` field. Each pair becomes the crosslinker
itself, a ligand covalently bonded to the two residues it joins, rather than a distance. An example is
`fixtures/crosslinks/barnase_barstar.json`.

```json
"crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 27], ["B", 21]]]}, {"name": "sulfo-SDA", "residue_pairs": [[["A", 49], ["B", 35]]]}]
```

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) bonds the residue's last side-chain atom. The crosslinkers are built in, so a job needs no `userCCD`.
A residue carries one crosslink; a second pair on it is dropped with a note, as af3x does. Every model takes
crosslinks. A crosslink is a declared bond, not a hard constraint: the model may break crosslinks it cannot satisfy
together.

### Flags

For the common cases, instead of a job file:

| flag | |
|---|---|
| `--sequence=<A>:<B>:...` | the chains, joined by `:` (a comma inside a sequence is one chain with an unknown residue) |
| `--kinds=protein,dna,rna` | each chain's kind, in order (protein when absent) |
| `--ligands=GOL,ATP` | ligands by CCD code, one copy each |
| `--smiles='CCO\|c1ccccc1'` | ligands by SMILES, `\|`-separated; the conformer is built natively |
| `--modify=SEP@3[@<chain>]` | modified residues or bases, `CODE@position` (1-based), comma-separated; the chain is a number from 0 |
| `--cyclic-chains=0,1` | Chai-1 experimental cyclic sequence offsets for the listed protein chains (0-based, polymers first) |

For Chai-1 macrocycles, `--cyclic-chains` ports the experimental `cyclic_chains` relative-offset hack from
`chai-lab`: the first and last residues become neighbors in the sequence-separation features read by both the
trunk and diffusion. For a peptide by itself:

```sh
./cf-af3 --model=chai1 --sequence=GAAL --cyclic-chains=0 --out=cyclic.pdb
```

For a target followed by a cyclic peptide, use `--sequence=<target>:<peptide> --cyclic-chains=1`.
An AF3 job JSON can instead carry the native extension `"cyclicChains": ["PEP"]`, selecting its protein chain IDs
(see [the example job](../fixtures/chai1-cyclic.json)). Copies with separate IDs can be selected independently.
The period is the chain's residue count, including modified residues, and wraps only pairs within that chain.
This matches `chai-lab`'s active implementation, including its ties-to-even rounding for even-length rings.
It is an experimental prediction bias and does not guarantee peptide closure. Any desired terminal C–N bond or
distance restraint must be supplied explicitly through `bondedAtomPairs` or `constraints`.

### Alignments

The default is none (single sequence).

| flag | |
|---|---|
| `--search` | fetch the protein chains' alignments (paired for a complex) from the ColabFold MMseqs2 server. **It sends your sequences to api.colabfold.com.** The alignment is saved as `<out>.a3m` for reuse with `--a3m=`. A job's chain whose `unpairedMsa` is `""` gets no alignment, unless every protein chain's is |
| `--msa-server=<url>` | another MMseqs2 server (your own) for `--search` and `--search-templates`, in place of https://api.colabfold.com |
| `--a3m=<a.a3m>[,<b.a3m>]` | one alignment per protein chain |
| `--paired-a3m=<...>` | a complex's paired rows |
| `--pair-by=species\|taxid` | pair one `--a3m` a chain by organism, as AlphaFold-Multimer does (cf-af2's README) |
| `--max-msa=1024` | the rows a trunk pass reads, drawn afresh each pass; the default and the limit are 1024 (AlphaFold 3's `num_msa`), 1280 for OpenDDE and 16384 for Boltz-2. Chai-1, Protenix-2 and Mol-1 can read their whole alignment unless this is below 1024 |

### Templates

Up to four slots.

| flag | |
|---|---|
| `--template=<file>:<chain>[@<query chain>]` | a PDB or mmCIF chain aligned to a query chain (0-based, 0 when absent). `,` separates slots. `+` joins parts into one slot spanning several chains, interface included: `--template=fixtures/1brs-crystal.pdb:A@0+fixtures/1brs-crystal.pdb:D@1`. `&` packs each chain's own template into one slot as AlphaFold 3 does, the chains masked from each other: `--template='a.pdb:A@0&b.pdb:A@1'` |
| `--no-span-chains` | mask a `+`-joined slot's chains from each other, as `&` packs them |
| `--search-templates` | each protein chain's best four hits from the same MMseqs2 search, fetched and aligned, every chain's k-th hit in slot k as AlphaFold 3 does. It sends the sequences to the server as `--search` does |
| `--template-search-chains=0,1` | with `--search`: each listed chain's best hit, every chain's in one slot |

### Contacts (Helico)

`--model=helico` folds from a contact map where the other models read an alignment: it was trained with none, so it
has no MSA module, and an alignment or `--search` is refused rather than dropped - as is a template, since its template
embedder only ever saw empty slots. Without `--contacts` it folds from the
sequence alone, which a designed protein survives and most natural ones do not (8HXS, 100 residues: 11.8 Å without,
2.3 Å with cf-mfold's predicted contacts, 1.9 Å with the true ones).

| flag | |
|---|---|
| `--contacts=<file>` | the map: [`cf-mfold`](../mfold/README.md)'s `contacts.json` as it writes it, or text with a pair a line, `i j` (the first chain) or `A:i B:j` (A the first polymer chain, B the second, ...), each optionally followed by `present` or `absent`. Residues are 1-based within their chain |
| `--contacts-top=N` | take the first N pairs of the file - for a `contacts.json`, whose pairs are ranked, L (the residue count) by default; for a text file all of them |

A pair the file does not list is UNKNOWN, not absent: a top-N list cannot tell "not a contact" from "did not make the
cut", and Helico was trained on exactly that. A pair fewer than 6 residues apart in one chain is dropped, because the
model never saw one asserted. Listing the ABSENT pairs too is worth having when they are known: on 8HXS the same
true contacts with every other pair marked absent fold to 1.9 Å.

    ./cf-mfold --sequence=$SEQ --out=mf && ./cf-af3 --model=helico --sequence=$SEQ --contacts=mf/contacts.json --defaults

### Ligand and residue definitions (the CCD)

A component named by its CCD code is read from wwPDB's chemical component dictionary (the CCD). By default each
component is fetched from the RCSB on first use and cached in `~/.cache/localfold/ccd` (`--ccd-dir=<dir>` names
another). To fold with no network, either run `cpp/featurise/fetch-weights ccd` once (the whole dictionary, 519 MB,
~6 s, into the weights directory, read by every fold after), or pass `--ccd=<components.cif>` for a dictionary you
already have (`.gz` works; plain is ~30x faster to read). With a local dictionary, a code it lacks is refused rather
than fetched. Folds are byte-identical either way.

## Options

| flag | default | |
|---|---|---|
| `--model=<model>` | `af3` | the checkpoint (see [Models](#models)) |
| `--out=<path>` | `fold.pdb` | a `.cif` name writes mmCIF |
| `--samples=N` | 1 | diffusion samples per seed, ranked by AlphaFold 3's ranking score unless `--confidence=none` |
| `--confidence=full\|summary\|none` | `full` | `summary` omits the detailed JSON while keeping the summary, ranking and pLDDT values in the structure. `none` requires one GPU and skips scoring and ranking. It writes all samples with zero B-factors and uses the first for `--out` and trunk exports. Affinity requires scoring. Use a fresh output prefix. |
| `--seed=N`, `--seeds=a,b,c` | the job's `modelSeeds`, else 42 | every seed is folded, each with its own trunk where that depends on the seed (as with a deep alignment) |
| `--recycles=N` | 3 | trunk recycles (N+1 passes; N for Chai-1) |
| `--recycle-tolerance=<A>` | off | stop recycling once two consecutive passes move the predicted distances by less than this RMS |
| `--steps=N` | 200 | diffusion steps |
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule. `--update=euler --schedule=karras` is AlphaFold 3's own sampler; `--no-churn` drops the noise injection. Chai-1's default is the exponential step on its own schedule |
| `--af3-defaults` | | AlphaFold 3's own run settings where the command sets neither: 10 recycles, 5 samples |
| `--msa-draw=slot\|pass` | `slot` | the alignment rows a trunk pass reads. `slot`: AlphaFold 3's fresh draw of 1,024 rows each pass (Chai-1: its first rows), then every chain whose part of a drawn row is all gaps takes that part from one of its own unused rows that has residues - paired rows stay whole. `pass`: AlphaFold 3's own draw, which leaves a chain with few homologs beside deep ones out of most passes (CASP17's 9oef/9oeg antigen: 13 rows beside 10-14k, antigen DockQ ~0.03 under every model's own draw, 0.5-0.7 slot-drawn). Protenix keeps its own draw either way |
| `--defaults` | | the model's own package's run settings where the command sets none (`cpp/featurise/run_defaults.h`, each read from its source): AlphaFold 3 10 recycles (11 passes) / 5 samples, Boltz-2 3 (4 passes) / 1, Chai-1 3 passes / 5 with its second-order sampler (`--chai-second-order`, chai-lab's `DiffusionConfig.second_order`), Protenix-2, Protenix-v1, OpenDDE, OpenDDE-v2, HelixFold3, Helico and Nucleo 10 passes (`--recycles=9`) / 5, Mol-1 20 passes (`--recycles=19`) / 5, IntelliFold-2 10 recycles (11 passes) / 5, OpenBind-0 and OpenFold3 3 recycles (4 passes) / 5, all 200 steps, and RoseTTAFold3 10 passes / 5 at 50 steps. Every model has a row |
| `--native-sampler` | | match the model's upstream diffusion sampler and per-pass MSA draw where unset: `--update=euler --schedule=karras --msa-draw=pass` (plus `--chai-second-order` for Chai-1). Combine with `--defaults` or `--af3-defaults` for full upstream reproducibility |
| `--motif=<file>`, `--motif-until=<A>` | | motif inpainting: at each diffusion step the listed atoms are placed at their target coordinates, fitted rigidly so the motif keeps its shape and the fold chooses where it sits. Lines `<token> <atom> <x> <y> <z>` (a token 0-based, or `-<asym id>` for a whole chain), three at least. An atomised residue is one token an atom: that includes a ligand-bonded one in OpenBind-0 and RF3, and an X in RF3. `--motif-until` stops it below that noise level |
| `--frames=<dir>` | | write every intermediate result as it lands (see [Output](#output)) |
| `--save-plm-embeddings` | | save [per-residue ESM2 states for Chai-1](../plm/README.md#during-folding) for a single local job |
| `--save-embeddings`, `--save-distogram` | | write what AlphaFold 3's flags of the same names write (see [Output](#output)) |
| `--affinity=<chain>` | | `boltz2`: that ligand chain's binding affinity, as genuine Boltz-2 2.2.1 predicts it. After the fold, a second pass folds the best sample cropped to the 256 tokens nearest the ligand (Boltz's `AffinityCropper`, featurised again in `cpp/featurise/boltz_affinity.h`: method "other", no templates, the whole alignment) at Boltz's affinity settings - 5 recycles, 200 steps, 3 samples - and Boltz-2's two affinity modules read its trunk and its best-ipTM sample. Takes a job or a sequence, one GPU, and a blob that carries the head (af3-any-model `e576f94a` on). On a resident server it is each job's flag (`cf-af3 --server=<dir> --affinity=<chain> ...`), not the server's; a featurised directory takes it when `af3-featurise` was given the same `--affinity=<chain>`, which records the input's flags in `affinity.args` for the second featurisation. In a `--batch`, give it on a line, or on the command for every line that names none (one target, many ligands). An mmCIF job takes it as a JSON job does. Not on several GPUs |
| `--fast-affinity` | off | With `--affinity=<chain>`, use the [fast path](../bench/affinity/README.md) for the pocket fold. This may include FP8 matrix products. A batch takes it for the whole command or on a line. |
| `--pair-precision=fp32` | | keep the trunk pair and recycled pair in FP32 with `--embeddings-only`. This doubles storage for these buffers relative to BF16. Fast mode and FP8 settings still apply. Pair-dependent kernels can change. |
| `--embeddings-only` | | write the same trunk arrays as `--save-embeddings` and skip diffusion and confidence scoring (one GPU, seed and sample, without frames or distogram output; a served job may carry it) |
| `--load-pair-embedding=<npy>`, `--load-single-embedding=<npy>` | | fold from given trunk embeddings, as `--save-embeddings` writes them, in place of running the trunk: float32, tokens x tokens x pair width and tokens x single width, both together. One input and one GPU, not with `--embeddings-only` or `--affinity`; a served job may carry them. The pair is kept in FP32 |
| `--no-fp8` | | on a card with FP8 (compute capability 8.9 and up: L4, RTX, Blackwell; not Hopper, where the FP8 forms measured slower and are off), skip the FP8 matrix products, an approximation, and fold as an A100 does. Elsewhere it changes nothing |
| `--gpus=N\|all` | 1 | one fold split across several GPUs. Not with `--batch`, `--serve`, `--frames`, `--save-*` or `--recycle-tolerance`, nor with `chai1`, `opendde`, `opendde_v2`, `protenix1` or `helixfold3` |
| `--memory=<GB>` | | hold the fold to this much device memory; the memory-saving paths for large inputs take over sooner |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |
| `--accept-model-terms=alphafold3` | | accept DeepMind's terms without the prompt |

### Advanced options

| flag | |
|---|---|
| `--step-scale=<S>` | the update's scale, the exponent of the exponential step (the model's own by default: AF3 1.5, Chai-1 2) - an experiment's knob |
| `--update=multistep`, `--multistep-below=<A>` | an experimental diffusion update |
| `--chai-second-order` | Chai-1's two denoiser calls a step (chai-lab's own sampler) |
| `--mem` | the device memory in use at each phase, and the largest scratch buffers |
| `--stages` | each stage's time, the trunk's and the diffusion's |
| `--profile` | the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`) |

If a later `--profile` table looks surprising, repeat that input in a fresh process. In a
[standalone CUDA 13.0 test on an H100](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8090316437)
that rebuilt conditional graphs, the table sometimes showed kernel names from earlier calls even when
the total launch count was correct.

### Experimental OpenBind-0 recycle reuse

This option changes the math and may move predictions and rankings. It is off by default.
Build with `bash build.sh af3 --define=LF_OB_REUSE=1` and run with
`--family=openbind0 --no-fp8 --approx=2 --recycles=10` on one SM 8.0 card.

During recycles 1 and 2, sample 1,024 pair positions at each boundary of eleven groups
of four Pairformer blocks. For each group, compare the two residuals, each defined as
output minus input. At each position divide the norm of their difference by the norm of
the second output. The RMS of those ratios must be below 5% in every group. Calibration
uses about 6 MiB. A failed check leaves the remaining passes dense.

If the check passes and there is room, recycle 3 records the input to block 2, the output
of block 45 and 43 intermediate pair biases for the single track. Recycles 4 through 6
use the recorded output plus half the difference between the new and recorded inputs.
The factor of one half limits the influence of changes fed back into later recycles. Each single update still runs,
using the saved biases for blocks 2 through 44 and a fresh projection at block 45. Each
pass makes its own MSA draw. The last four passes run fully. The diffusion sampler,
confidence head, step count and sample count are unchanged.

Storage for an active fold is about 3,264 bytes per token pair, or 3.3 GB at 1,000
tokens. No pair state is shared between seeds or requests. Look for `OB_REUSE` in stderr.
An `active=0` result means the fold used the dense path. Other models, cards, short-memory
paths, inputs outside 64–2,048 tokens, fewer than eight recycles, frame output, stage
timers and early-convergence requests retain their original behavior.

### Many folds

`--batch`, `--serve` and `--server` work as for every port ([Many folds](../README.md#many-folds)).

- `--batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags> [its own settings]`) in one process -
  three folds in 1.0 s where three commands take 2.4. A line that fails is reported and skipped, and the batch exits 1.
- `--serve=<dir> [--model=<model>]` stays up with that model's weights on the device (stop it with Ctrl-C);
  `./cf-af3 --server=<dir> --job=... --out=...` folds 6MRR on it in about 0.2 s a command.
- A batch line or a served job may set `--confidence`, `--samples`, `--steps`, `--recycles`, `--seed(s)`, sampler flags, `--sigma-max`,
  `--defaults`, `--af3-defaults`, `--msa-draw`, `--recycle-tolerance`, `--save-*`, `--chai-second-order`, `--motif`
  and `--frames`. The outputs are byte-identical to folding each input alone.
- One exception, for both: later folds in a process count about 1 GB less room than the first. An input just under the
  size at which the memory-saving paths take over may therefore take them, and differ by their rounding. One near
  the card's limit may be refused though it folds alone.

## Output

With `--out=fold.pdb` and the default `--confidence=full`, the following files are available.
For CIF inputs and JSON jobs with `--prepared`, both `summary` and `none` stage the sample CIFs in a temporary directory.
`summary` also stages both confidence JSON files per sample until the frontend restores the original chain IDs.

| file | |
|---|---|
| `fold.pdb` (or `.cif`) | the structure (the best sample when there are several); B-factors are pLDDT, the per-atom confidence |
| `fold_confidences.json` | `atom_chain_ids` and `atom_plddts` in the structure's atom order, the PAE matrix (`pae`, the predicted aligned error), `contact_probs`, `token_chain_ids`, `token_res_ids` - AlphaFold 3's layout |
| `fold_summary_confidences.json` | `ptm`, `iptm`, `chain_ptm`, `chain_iptm`, `chain_pair_iptm`, `chain_pair_pae_min`, `chain_pair_max_contact`, `chain_plddt`, `mean_plddt`, `has_clash`, `fraction_disordered`, `ranking_score`; Nucleo's `ptm_rna` too (not from a `--gpus` fold) |
| `fold_sample<k>.pdb` + its two JSONs | each sample (`fold_seed<s>_sample<k>.pdb` with several seeds) |
| `fold_ranking_scores.csv` | seed, sample, ranking score |
| `fold.a3m` | the searched alignment (`--search`) |
| `fold_single_embeddings.npy`, `fold_pair_embeddings.npy` | `--save-embeddings`: the trunk's last pass (the best sample's seed), tokens x single width and tokens x tokens x pair width (384 and 128 for AlphaFold 3) |
| `fold_affinity.json` | `--affinity`: Boltz's `affinity_pred_value` (log10 of IC50 in uM) and `affinity_probability_binary`, the two modules' average, and each module's (`..._value1`, `..._binary1`, `2`) |
| `fold_distogram.npy` | `--save-distogram`: tokens x tokens x bins, the head's probabilities (the best sample's seed) |

Chains are named A, B, C, ... in the job's order, polymers before ligands, whatever ids the job gave them.

The mmCIF is written as AlphaFold 3 writes it (entities, polymer sequences and chains declared, pLDDT in
`B_iso_or_equiv`), so AlphaFold 3's own reader and gemmi both load it.

Samples are ranked by AlphaFold 3's ranking score, `0.8 ipTM + 0.2 pTM + 0.5 fraction_disordered - 100 has_clash`
(pTM alone for one chain); `has_clash` and `fraction_disordered` are exact against AlphaFold 3's own functions.
Protenix-2, Mol-1, Nucleo, OpenDDE and OpenDDE-v2 use Protenix's score and clash test instead: `0.8 ipTM + 0.2 pTM - 100 has_clash`,
with ipTM 0 for one chain.
Sample k of seed s draws exactly what a one-sample run seeded s + k 2^32 draws, so it can be reproduced alone. Give that
seed with `--seed` if the first run used it, and with `--seeds` otherwise: only `--seed` also draws the reference conformers.

**Watching a fold.** `--frames=<dir>` writes each intermediate result while the fold runs: `contacts-PP-of-NN.u8`
after every trunk pass (an n x n byte map of contact probability x 255) and `frame-SSSS.pdb` for every diffusion
step's prediction. Files land complete (written, then renamed), so a viewer can poll the directory.

## Weights and licence

The weights are downloaded once into `af3am-<model>/` under `~/.cache/localfold` (or `--weights-dir=<dir>`). Two
folds starting at once share one download, and an interrupted download is never mistaken for a finished one.
`cpp/featurise/fetch-weights <model>` fetches without folding (it takes `--weights-dir` too).

AlphaFold 3 - Google DeepMind's parameters, **academic non-commercial use only**: the first download asks you to accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), or pass `--accept-model-terms=alphafold3`.

Every set of weights carries its authors' licence; check it before use beyond research.

## Accuracy

Each model is checked stage by stage against af3-any-model's reference implementation and folded against deposited
structures. The table gives the relative error of the trunk's pair output against the reference, and the CA RMSD of
6MRR folded from its sequence on the published int8 weights (one sample, the gate's case and default settings):

| model | trunk pair against its reference | 6MRR |
|---|---|---:|
| AlphaFold 3 | 3.0e-5 | 0.612 Å |
| Boltz-2 | 4.5e-7 | 0.579 Å |
| Protenix-2 | 1.0e-6 | 1.504 Å |
| Protenix-v1 | 8.5e-7 | 0.772 Å |
| IntelliFold-2 | 4.5e-2 (measured on a quantised copy: the quantisation) | 1.575 Å |
| RoseTTAFold3 | 4.85e-2 (measured on a quantised copy) | 1.014 Å |
| OpenBind-0 | 5.4e-7 | 1.718 Å |
| OpenFold3 | 6.5e-7 | 1.612 Å |
| OpenDDE | 9.6e-7 | 0.821 Å |
| OpenDDE-v2 | 1.05e-6 | 1.869 Å |
| Chai-1 | 2e-7 to 6e-7 | 0.92-1.93 Å over five samples |
| Mol-1 | 5.7e-8 to 1.3e-6 | 1.45-1.53 Å over five seeds |
| HelixFold3 (against colabfold-jax) | 1.4e-3 | 1.440 Å |
| Helico (against its own PyTorch modules) | 9.6e-7 | 1.109 Å |

With their crystals as templates, 5CAJ folds to 0.49 Å and barnase-barstar to 0.55 Å (AlphaFold 3, single
sequence); 5CAJ with its alignment folds to 2.02 Å, pLDDT 95.3.

Helico is held to its own PyTorch package (Open-Athena/helico) rather than to af3-any-model's, run in float32 on this
port's own featurised input: every trunk seam, one denoiser call at sigma 16 and 0.5, and the confidence head's pLDDT,
PAE and PDE agree to 1e-7 - 9.6e-7, on 8HXS and 7BQD, with and without a contact map. End to end, four seeds of five
samples, CA RMSD of the best-ranked sample to the crystal, against Helico as it ships (bfloat16):

| | no contacts | cf-mfold's top L | true contacts, the rest absent |
|---|---:|---:|---:|
| 8HXS (natural, 100 residues), Helico | 11.37 ± 0.28 Å | 2.57 ± 0.34 Å | 1.90 ± 0.05 Å |
| 8HXS, `cf-af3 --model=helico` | 10.42 ± 0.97 Å | 2.34 ± 0.07 Å | 1.94 ± 0.03 Å |
| 7BQD (de novo, 78 residues), Helico | 1.95 ± 0.13 Å | 1.80 ± 0.11 Å | 1.77 ± 0.10 Å |
| 7BQD, `cf-af3 --model=helico` | 1.89 ± 0.03 Å | 1.75 ± 0.04 Å | 1.74 ± 0.02 Å |

On 8HXS with the full map, mean pLDDT is 91.16 here against Helico's 91.15 in float32 (90.19 in its default
bfloat16). The contacts are worth 9 Å on the natural protein and almost nothing on the designed one, which Helico
folds from its sequence alone - which is why the gate's contact case is a natural protein (5CAJ: pLDDT 27 without
its contact list, 91 with).

## Speed

Against each model's own code on an A100-SXM4-40GB: warm (weights resident), single sequence, 4 trunk passes (3
recycles), 200 diffusion steps, one sample. Seconds, `cf-af3` / the reference, and the speed-up. Each reference is timed
over its own forward pass, with featurisation (and Chai-1's ESM2 embedding) outside the timing on both sides. AlphaFold 3
and Chai-1 pad their input up to a size bucket, so their cells are only at lengths that are already a bucket.

| model | 68 | 256 | 384 | 512 |
|---|---|---|---|---|
| AlphaFold 3 |  | 0.68 / 3.04 · 4.5x | 1.10 / 4.61 · 4.2x | 1.67 / 6.85 · 4.1x |
| Boltz-2 (with cuEquivariance) | 0.37 / 9.16 · 24x | 0.80 / 9.57 · 12x | 1.31 / 10.71 · 8.2x | 2.08 / 14.97 · 7.2x |
| Protenix-2 | 0.40 / 9.92 · 25x | 1.10 / 10.49 · 9.6x | 1.99 / 12.14 · 6.1x | 3.26 / 15.52 · 4.8x |
| IntelliFold-2 | 0.47 / 42.9 · 91x | 2.19 / 50.1 · 23x | 4.56 / 109.2 · 24x | 8.01 / 113.1 · 14x |
| RoseTTAFold3 | 0.34 / 14.07 · 41x | 0.70 / 16.85 · 24x | 1.15 / 22.59 · 20x | 1.75 / 31.15 · 18x |
| Chai-1 |  | 0.74 / 17.41 · 23x | 1.37 / 30.94 · 23x | 2.27 / 50.42 · 22x |
| OpenDDE | 0.53 / 9.24 · 18x | 1.97 / 11.56 · 5.9x | 3.89 / 16.88 · 4.3x | 6.66 / 27.4 · 4.1x |
| OpenDDE-v2 (with opendde-kernel and cuEquivariance) | 0.58 / 9.82 · 17x | 2.56 / 13.02 · 5.1x | 5.22 / 22.85 · 4.4x | 9.20 / 38.19 · 4.2x |
| Mol-1 | 0.45 / 8.51 · 19x | 1.80 / 10.46 · 5.8x | 3.58 / 13.35 · 3.7x | 6.13 / 19.31 · 3.1x |
| OpenBind-0 | 0.35 / 13.22 · 38x | 0.72 / 12.8 · 18x | 1.15 / 14.24 · 12x | 1.74 / 18.79 · 11x |

With an alignment (5CAJ, 261 residues, 7,907 rows): Boltz-2 0.92 / 10.6 (12x), Protenix-2 1.40 / 10.98 (7.8x), IntelliFold-2 2.46 / 105.9 (43x), RoseTTAFold3 0.82 / 17.4 (21x), OpenDDE 2.11 / 12.12 (5.8x), Mol-1 2.39 / 10.81 (4.5x), OpenBind-0 0.81 / 12.82 (16x); AlphaFold 3 and Chai-1 pad 261 to 384.

The references: AlphaFold 3 through af3-any-model's JAX with DeepMind's weights, Boltz 2.2.1, Protenix-v2 (Protenix-2), IntelliFold-2
(v2), RoseTTAFold3 (foundry), Chai-1 0.6.1 with ESM2 3B, OpenDDE 1.1.0, OpenDDE-v2 on OpenDDE 2.0.0 (with its opendde-kernel
and cuEquivariance, its fastest supported setup; 2.0.0 logs featurisation and forward as one time, so its forward pass,
`InferenceRunner.predict`, is timed alone), Mol-1, and OpenBind-0 through OpenFold3 0.5.0
with its `of3-ob` checkpoint, each in bf16 where it offers it. A first fold in a fresh process is within about 10% of a
warm one; JAX AlphaFold 3's first call adds a minute or more of compilation, and OpenFold3's first adds 4-10 s of Triton
compilation. `cf-af3` was measured on 2026-11-30 and the references in November 2026; the OpenDDE-v2 row, both sides, on 2026-12-08.

## Limits and errors

- How large a fold fits depends on the card's memory: about 8,300 tokens on a 40 GB A100, about 3,200 on a 16 GB T4,
  and about 10,900 on an 80 GB card by the same rule; 10,127 tokens folded on a 96 GB RTX PRO 6000 in 7.4 minutes at
  one pass and 100 steps. The memory-saving paths for large inputs take over automatically when the card is short of
  room. A fold that would not fit is refused before anything is allocated, with the longest this card takes. The
  figures are AlphaFold 3's; OpenDDE and IntelliFold-2, whose pairs are 3-4x wider, take fewer tokens. OpenDDE folds
  past its trunk on ~2 structural tokens a residue: OpenDDE-v2 takes about 1,450 residues on a 40 GB A100 (CASP17 9oef)
  and about 2,900 on a 96 GB card - CASP17 9yrb (2,224 residues, 4,184 structural tokens) folded on an RTX PRO 6000 in
  34 minutes at OpenDDE's own settings (5 seeds x 5 samples), where OpenDDE 2.0.0 runs out of memory on the same card.
- For large folds, use 100 diffusion steps: at 25 the sampler is not converged past ~2,000 tokens.
- A refusal is one line, `Error: ...`, and a nonzero exit: an unknown model or flag, a job the reader cannot take, a
  flag the input cannot use.

## Checking it

`python3 af3/gate.py` folds 6MRR from its sequence through every model but Chai-1, plus AlphaFold 3 on ligands, a
modified residue, DNA, a glycan, AlphaFold 3's kitchen-sink job, 5CAJ with its alignment, and 5CAJ and
barnase-barstar with their crystals as templates. It scores each against the deposited structure and holds its RMSD,
mean pLDDT and pTM to `af3/gate-baseline.json`; it also folds every case again on one resident server and holds each
to its cold fold. `--only=` takes models or case names, and `--write` re-records the baseline. A baseline is one
machine's: a fold does not reproduce to the digit on another GPU.

To score your own folds: `python3 af3/score.py <pred.pdb> <ref.pdb> [A,D]` gives the RMSD (for a complex, one
superposition over all the chains), and `python3 af3/bonds.py <fold.pdb>` the bond lengths by class.

Development notes: [dev/af3.md](../dev/af3.md).
