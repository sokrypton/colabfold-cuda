# colabfold-cuda

Protein structure prediction on an NVIDIA GPU: AlphaFold 2, AlphaFold 3 and the models built on it, ESMFold2
and BioEmu2, as native CUDA programs. Each model is one command at the top of the checkout (`./cf-af3`, `./cf-af2`,
`./cf-ef2`, ...). You give it a sequence or an AlphaFold 3 job file and it writes a structure with its confidence
scores. It downloads the weights the first time, featurises the input and runs the alignment search if asked, all
in one process. Nothing else needs installing: no Python, no Node, no PyTorch or JAX.

**[Case studies: structure prediction in C++ and CUDA](https://sokrypton.github.io/colabfold-cuda/)** - how this was
built with coding agents, and how it measures against the original implementations (AlphaFold2, OpenFold3 and the
AlphaFold 3 lineage) on an A100 and a GH200.

These are the native backends of [LocalFold](https://github.com/sokrypton/localfold), whose
[web page](https://localfold.org) and Colab notebook fold through them. This repository also stands alone.

Implementing everything in standalone C++ and CUDA, dropping Python, JAX and PyTorch altogether, grew out of
discussions with [Milot Mirdita](https://github.com/milot-mirdita) and
[Christian Dallago](https://github.com/sacdallago), and we all converged on it. Their own Pallas and CUDA
implementations then set the daily targets this one was pushed against.

In the [case studies](https://sokrypton.github.io/colabfold-cuda/), every reference is run at its fastest (the
authors' documented speed options, and Anthropic's kit where it covers the model); how to reproduce each number is in
[bench/references](bench/references/REPRODUCE.md).

## What is here

| Command | What it runs | Source and reference |
|---|---|---|
| `./cf-af3` | AlphaFold 3 and thirteen models built on it: Boltz-2, Chai-1, Protenix-2, Protenix-v1, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenDDE-v2, OpenBind-0, OpenFold3, Mol-1, HelixFold3 (**non-commercial** (NC-SA)), Helico (contact-conditioned, from `cf-mfold`'s contacts). Proteins, DNA, RNA, ligands (CCD or SMILES), glycans, modified residues, covalent bonds, templates | [`af3/`](af3/README.md) |
| `./cf-af2` | AlphaFold 2: the five monomer models and the five multimer models | [`af2/`](af2/README.md) |
| `./cf-ef2` | ESMFold2: a fold from the sequence alone, no alignment (fast models on ESM-C 600M and 300M, and the released models on ESM-C 6B, with their 2.1 releases) | [`ef2/`](ef2/README.md) |
| `./cf-bioemu2` | BioEmu2: an ensemble of structures rather than one | [`bioemu2/`](bioemu2/README.md) |
| `./cf-rfd4p` | RFD4-Proteina, a design model | [`rfd4p/`](rfd4p/README.md) |
| `./cf-msap` | MSA Pairformer: residue contacts from an alignment | [`msap/`](msap/README.md) |
| `./cf-mfold` | MarinFold: residue contacts from the sequence alone, no alignment (a 1.5B Qwen3 decoder) | [`mfold/`](mfold/README.md) |
| `grad/train-of3`* | Training (experimental): the backward pass of every port, and OpenFold3's training recipe for the AF3 lineage | [`grad/`](grad/README.md) |
| `grad/train-boltz2`* | Training (experimental): Boltz-2's own recipe, its structure and confidence stages | [`grad/`](grad/README.md) |
| `grad/train-protenix`* | Training (experimental): Protenix's own recipe for Protenix-2 | [`grad/`](grad/README.md) |
| `cf-af2 --relax` | AlphaFold 2's amber relax on the GPU; also an OpenMM plugin for molecular dynamics (omm) | [`omm/`](omm/README.md) |
| `./cf-plm` | Per-residue states from ESM-C, ESM2 and ESM3 Small Open | [`plm/`](plm/README.md) |
| | The featurisers (a job JSON in, each port's input out), the weight fetcher, and the C++ shared with [colabfold-metal](https://github.com/sokrypton/colabfold-metal) | `cpp/` |

`build.sh` builds the `cf-` commands into the top of the checkout. The starred training commands, omm's
molecular-dynamics tools and the OpenMM plugin are built by hand, with the commands in their READMEs. Each folder
holds a method's source and its README: every option, what each model takes, its outputs, its accuracy and its
speed. The `cf-` ports also have a regression gate (`gate.py`; MSA Pairformer's is its README's check).
Development notes are in [`dev/`](dev/README.md).

## What you need

- **Linux with an NVIDIA GPU**, a T4 or newer (compute capability 7.5 and up: T4, A10, L4, A100, H100, RTX, Blackwell).
  `nvidia-smi` should list it.
- **The CUDA toolkit**, 12.x or 13.x (12.8 or newer for Blackwell: B200, RTX 50-series, RTX PRO 6000), which provides
  `nvcc`, cuBLAS and the CUPTI headers (`nvcc --version` to check), and a driver that supports it.
- **`g++`** with C++17 (g++ 9 or newer); **`curl`** and **`gzip`** for the weight downloads and the alignment search;
  and **libzstd** (`libzstd1`, already installed on most distributions), which reads the AlphaFold 3-lineage and
  BioEmu2 weights.
- **Disk for the weights**, downloaded the first time a model is used into `~/.cache/localfold`: 74-117 MB for an
  AlphaFold 2 model, about 350 MB for ESMFold2's default model, and for an AlphaFold 3-lineage model about twice its
  290-800 MB download, since it is kept compressed and decompressed (Chai-1's ESM2 language model adds about 5 GB).
  ESMFold2's two large released models add about 6.5 GB; BioEmu2 about 1 GB; RFD4-Proteina about 470 MB.
- Python 3 only to run the gates (the regression tests).

## Install

```
git clone --recursive https://github.com/sokrypton/colabfold-cuda
cd colabfold-cuda
bash build.sh                       # ./cf-af3, ./cf-af2 and ./cf-ef2 for the GPU in this machine
bash build.sh bioemu2 rfd4p msap    # the others, by name, when you want them
```

- A build takes a few minutes (about 3 on a many-core machine, longer on a two-core Colab VM). `build.sh` says what it
  is compiling and, at the end, which binaries are ready; if a build fails it prints the end of its log
  (`/tmp/localfold-cuda-build.log`).
- It rebuilds only what changed, so run it again after `git pull`.
- To build for other GPUs, or on a machine without one: `bash build.sh --archs="75 80 89"` (compute capabilities).
- The featurisers alone (no GPU, no CUDA toolkit): `bash build.sh featurise`.
- On Google Colab, `bash colab_setup.sh --accept-model-terms=alphafold3` builds `cf-af3`, `cf-af2` and `cf-ef2` and
  fetches their weights in one step. The flag accepts AlphaFold 3's terms (below): without it the build completes
  but the script stops, with an error, at AlphaFold 3's weights.

## Your first fold

```
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
SEQ=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE     # 6MRR, 68 residues
./cf-af3 --sequence=$SEQ --model=boltz2 --search --out=6mrr.pdb
./cf-af2 --sequence=$SEQ --search --out=6mrr-af2.pdb
./cf-ef2 --sequence=$SEQ --out=6mrr-ef2.pdb
bash build.sh bioemu2 && ./cf-bioemu2 --sequence=$SEQ --samples=10 --out=6mrr-ensemble.pdb
```

- The first `cf-af3` fold with the default model asks you to accept DeepMind's AlphaFold 3 terms (y/N). Without a
  terminal (a script, Colab) it stops and asks for `--accept-model-terms=alphafold3` instead.

- `--model=` picks the checkpoint, `--search` fetches alignments and templates from the ColabFold MMseqs2 server,
  and `--help` lists everything else.
- Besides the PDB (or mmCIF), a fold writes AlphaFold 3-style confidence files: pLDDT, PAE, pTM, and ipTM for a
  complex (and, from `cf-af3`, the ranking score).
- The KRAS job above takes about 1.6 s on an A100 once its weights are on disk.
- A complex from one alignment per chain: `--a3m=a.a3m,b.a3m --pair-by=species` pairs their rows by organism as
  AlphaFold-Multimer does (`cf-af3`, `cf-af2` and `cf-bioemu2`; [`af2/README.md`](af2/README.md)).
- Many folds, the same three ways for `cf-af3`, `cf-af2`, `cf-ef2` and `cf-bioemu2` (see "Many folds" below).

### Many folds

Each port loads its weights and starts CUDA in about a second, which is most of a small fold. Three flags pay
that once:

- `--batch=<file>` folds every line of `<file>` in one process. A line is `<out> <input flags> [its own settings]`,
  quoted as a shell would; `#` starts a comment. The command's flags apply to every line, and a line's own settings
  win over them:

  ```
  # lines.txt
  a_s1.pdb --job=a.json --seed=1
  a_s2.pdb --job=a.json --seed=2
  b.cif    --sequence=MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ --steps=50
  ```

  `./cf-af2 --batch=lines.txt --model=model_1_multimer_v3` folds them on one warm process, each line featurised
  while the ones before it fold (a few lines ahead at most, each line's input removed once it is folded). Each output
  is byte-identical to folding that line alone. A line that cannot be read or featurised is reported by its line
  number and skipped; the rest fold, and the batch exits 1. `--frames` goes on the lines it is for, a folder each.
- `--serve=<dir>` stays up with the model's weights on the device. Each `./cf-<port> --server=<dir> --job=...
  --out=...` then featurises its input, hands it to the server, waits, and exits with the server's status: about 0.1-0.4 s a
  command for a small protein, and byte-identical to a cold fold.
- A batch line and a served job may set the same settings: the ones that change a fold but not the loaded model
  (`--seed`, `--steps`, `--samples`, `--recycles`, sampler flags and the like - each port's `--help` lists its own).
  Anything else, another model or precision, or a server of another port is refused by name. A served job's
  `--no-fp8` (or BioEmu2's `--fp8`) is taken where the server already folds that way and refused otherwise; the
  server's own `--seed` is every job's that names none, over the job's `modelSeeds`, as in a single fold.

## Speed

On an A100-SXM4-40GB, warm, against each model's own released code at matched settings; the ranges cover the lengths
in each README's table (68 residues up to 512 or 1,044, depending on the model):

| Command | Reference | Speed-up |
|---|---|---:|
| `cf-af2` | ColabFold 1.6.3, plain JAX | 7.8-12x |
| `cf-af2` | ColabFold 1.6.3 with its fast kernels (colabfold-kernels 0.10) | 1.2-2.1x |
| `cf-af3 --model=af3` | AlphaFold 3 (JAX) | 4.1-4.5x |
| `cf-af3`, the other nine models | each model's PyTorch code (Boltz-2, Protenix-2, Chai-1, ...) | 3.1-91x |
| `cf-ef2` | biohub's `esm` package (PyTorch) | 1.9-11x |
| `cf-bioemu2` | BioEmu2 (PyTorch) | 4.3-8.9x |
| `cf-rfd4p` | RFD4-Proteina (PyTorch, compiled) | 5.6x |
| `cf-msap` | MSA Pairformer (PyTorch, bf16 with cuEquivariance) | 2.4-2.7x |

The per-length tables, settings and reference versions are in each README's Speed section. This repository's
binaries were last timed on 2026-11-30; the references in November 2026.

### Precision

Every binary folds on one precision path: it stores in f16/bf16 on the tensor cores and accumulates in float32.
(`--fast` is retired and ignored. Each port's gates check it against a float32 path, `--f32` (`--exact`, its old
name, still works), held to its float32 reference at about 1e-6; that is a test arm, not a mode to fold in. It takes no
FP8 form. It is float32 arithmetic, not bit-for-bit IEEE: af3 and af2 are built with `--use_fast_math`, and ef2 keeps
its ESM-C tower in f16; on the int8 weights it computes on the quantised values.) On a
card with FP8 tensor instructions (compute capability 8.9 and up: L4, RTX, Blackwell; not Hopper, where these forms
measured slower) the default also takes FP8 forms of the largest matrix products, an approximation `--no-fp8` turns
off; without them a fold is the one an A100 makes. What differs is the weights and that FP8 default:

| Command | Weights (af3-any-model's, unless noted) | FP8 by default |
|---|---|---|
| `cf-af3` | int8, decoded on the device | yes |
| `cf-af2` | int8 | yes |
| `cf-ef2` | int8 trunk and ESM-C tower | yes |
| `cf-plm` | int8 towers | yes |
| `cf-rfd4p` | int8; its fast path is TF32 and f16 | yes |
| `cf-bioemu2` | int8 | no: `--fp8` asks (every sample shares one trunk, so its error moves the whole ensemble) |
| `cf-msap` | float32, exported by you; its fast path keeps the pair in bf16 | yes |

How far each path lands from the reference is in each README's Accuracy section.

## Weights and their terms

A model's weights download the first time it is used, into `~/.cache/localfold` (or `--weights-dir=<dir>`), where
every binary - and LocalFold, and colabfold-metal on a Mac - finds the same copy. They come from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model), every file from one pinned revision of it.
`--weights=<dir>` names a model's weights already on disk instead, on every binary: af3-any-model's checkpoint as
published (a `*.bin.zst`), or a float32 export for the stage oracles (`model.idx`) - which one is read off the directory.
The second model a port reads beside its own is named the same way: ESMFold2's ESM-C tower `--esmc-weights=`, Chai-1's
ESM2 `--esm-weights=`. (`--bundle=`, `--int8=`, `--fold-bundle=`, `--esmc-bundle=` and `--esm-bundle=`, the old
names, are still read.)

**The weights are not this repository's, and each carries its authors' licence.** Check it before any use beyond
research:

- **AlphaFold 3** is Google DeepMind's, for academic non-commercial use only. The first download asks you to accept
  the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md); passing
  `--accept-model-terms=alphafold3` (to `cf-af3` or `cpp/featurise/fetch-weights`) accepts them.
- **AlphaFold 2** is under DeepMind's
  [CC BY 4.0 parameters licence](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE).
- **RFD4-Proteina**'s weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the Institute for Protein Design, University of
  Washington; released by NVIDIA). It reads the checkpoint as af3-any-model publishes it (int8, fetched the first
  time, or `--weights=`) or float32 weights exported from NVIDIA's checkpoint. See [`rfd4p/README.md`](rfd4p/README.md).
- **OpenDDE-v2** (`--model=opendde_v2`) is Aureka's, under the
  [OpenDDE-v2 Community License](https://huggingface.co/sokrypton/af3-any-model/blob/main/opendde/LICENSE-OpenDDE-v2.md):
  free for research and internal use; **running it as a service for others needs prior notice to Aureka**
  (ai@aureka.com). Its converted weights carry that licence and a notice of what the conversion changed.
- **HelixFold3** (`--model=helixfold3`) is Baidu PaddleHelix's, **non-commercial** (NC-SA): its code and weights are
  licensed for non-commercial use only, under Attribution-NonCommercial-ShareAlike terms that also forbid incorporating
  it into unauthorised automated systems (screening or design workflows).
- **BioEmu2** is Microsoft's (MIT), and **MSA Pairformer** its authors' (a modified MIT licence; its weights are not
  redistributed: you export them, see [`msap/README.md`](msap/README.md)).
- **The other models** - Boltz-2, Chai-1, Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0, OpenFold3, Mol-1,
  ESMFold2 and the ESM-C and ESM2 language models, and Synthyra's ESMFold2 confidence head - keep the licence of
  their own release; check each one's repository or model card before use beyond research.

## Is it right? The gates

Every port is held to its reference, stage by stage, as its README and its development notes in `dev/` record. Each port also has a regression gate:
it folds a fixed set of cases, scores them against the deposited crystal structures in `fixtures/`, and holds each
to a recorded baseline.

```
python3 af3/gate.py       # ten of the eleven AF3-lineage models (not Chai-1), ligands, nucleic acids, templates, a complex
python3 af2/gate.py
python3 ef2/gate.py
python3 bioemu2/gate.py
python3 rfd4p/gate.py     # forty RFD4-Proteina jobs from the published int8 bundle, and its refusals
bash grad/run_gates.sh    # the training graph (hours; needs the reference environments, grad/README.md)
```

- A baseline is one machine's. These were recorded on an A100, and a fold does not reproduce to the last digit on
  another GPU.
- Each gate's `served` arm folds every case again on one long-running server, the way LocalFold's worker runs it,
  and requires the identical structure.
- `--write` re-records a baseline after a deliberate change.

## How it fits with LocalFold and colabfold-metal

- **LocalFold** carries this repository as its `cuda/` submodule. Its server and Colab notebook fold through these
  binaries.
- **The JavaScript references stay in LocalFold.** LocalFold's JavaScript featuriser is the reference the native
  featurisers are held to, byte for byte, by its `npm run test:featurise`. The JavaScript exporters, the ColabFold
  parity tools and LocalFold's JavaScript RFD4-Proteina reference stay there with it, so this repository has no JavaScript.
- **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)** is the same set of ports for Apple silicon.
  `cpp/` is the same files, byte for byte, in both repositories, so a change to the featuriser merges from one to
  the other.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, so its history and its authors are LocalFold's.

The models are their authors'. The ports were checked against
[af3-any-model](https://github.com/sokrypton/alphafold3), which runs these models on one JAX code base, and against
each model's own released code. For the method, cite the publication of each model you use (AlphaFold 2,
AlphaFold 3, Boltz-2, Chai-1, ESMFold2 and so on): each model's own repository names it.

The `--search` alignments come from the ColabFold MMseqs2 server (`--msa-server=<url>` names another):

> Mirdita M, et al. ColabFold: making protein folding accessible to all. *Nature Methods* 19, 679–682 (2022).

Built on, besides the models themselves:

- **The Anthropic uplifting kit's `opt_core` kernels**
  ([anthropics/uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling)), as
  biohub's `esm` 3.5.1 ships them in its "fast" backend for ESMFold2.1. ESMFold2's Hopper pair-stack kernels
  (`ef2/src/triin90.cuh`, `ef2/src/pair90.cuh`) follow their design, and were measured against them kernel by kernel.
- **FlashAttention-2** (Tri Dao): the algorithm of the attention kernels (`af3/src/flash.cuh` and AlphaFold 2's).
- **[colabfold-kernels](https://github.com/mirditalab/colabfold-kernels)** (Milot Mirdita's Pallas kernels): the
  daily comparison target the CUDA ports were measured against.
- **[RDKit](https://www.rdkit.org)**: the featuriser reimplements its canonical atom ranking (`CanonicalRankAtoms`), so
  that SMILES atoms are named as the models' own featurisers name them.
- **V8's math routines** (from fdlibm): ported so that the C++ featuriser's sine and cosine match the reference to the
  last bit.
- **NVIDIA's cuBLAS and cuBLASLt** for the dense matrix multiplications.
- **[Ramith Hettiarachchi](https://github.com/ramithuh)**: RFD4-Proteina's fused triangle-multiplication output kernel
  ([#1](https://github.com/sokrypton/colabfold-cuda/pull/1)).

Contributors (their pull requests are in the history):
- **[Kieran Didi](https://github.com/kierandidi)**: annotated-mmCIF input and the installable wheels.
- **[David Hyunyoo Jang](https://github.com/daylight-00)**: ESM-C and ESM3 residue states, and packing deep Chai-1 MSAs.
- **[Diego Javier Zea](https://github.com/diegozea)**: AlphaFold 2's inference-time dropout and multi-template input.
- **[Danial Gharaie](https://github.com/Danialgharaie)**: ESMFold2's inference options.
- **[Arne Elofsson](https://github.com/arneelof)**: the requests and test data behind `--batch` and `--pair-by`.
