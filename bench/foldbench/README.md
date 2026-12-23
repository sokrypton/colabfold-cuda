# FoldBench

[FoldBench](https://github.com/BEAM-Labs/FoldBench) is 1,522 low-homology PDB assemblies, from 2023-01-13 on, in nine
tasks: protein, DNA and RNA monomers, plus protein–protein, antibody–antigen, protein–peptide, protein–ligand,
protein–DNA and protein–RNA interfaces. This harness folds a subset with one of this port's models and scores it with
FoldBench's own evaluation, without changes: OpenStructure 2.8 and DockQ v2 against the ground truth, each target's
top-ranked sample, `--metric_type rank`. The result can be compared across branches, GPUs and models.

What it measures is the folding. Every model and every branch folds the same frozen inputs, with the same alignments,
so MSA search is held constant rather than benchmarked.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Inputs | `prepare.py` | `<data>/jobs/<pdb_id>.json`, one AlphaFold 3 job a target, and `<data>/manifest.csv` |
| 2. Subset | `subset.py` | `subset.txt` (150 targets) and `subset-smoke.txt` (30 of those 150), both checked in |
| 3. Alignments | `msa.py` | `<data>/inputs/<pdb_id>.json`, the jobs with their alignments inline, searched once |
| 4. Fold | `run.py` | `<run>/pred/<pdb_id>/`, `<run>/status.csv` and `<run>/run.json` |
| 5. Score | `score.py` | `<run>/summary.csv` and `<run>/coverage.csv` |

**1. Inputs: `prepare.py`.**
- Each target's job is built from its ground-truth mmCIF by AlphaFold 3's own `Input.from_mmcif`.
- It is normalised to the form of FoldBench's published inputs: JSON version 2, every copy of an entity in one entry,
  and FoldBench's five seeds (42, 66, 101, 2024, 8888).
- It reproduces FoldBench's four published example inputs exactly, and builds all 1,522 targets.
- AF3 requires chain ids made of capital letters. 131 targets have bioassembly copies named like `A-2`; their chains
  are renamed, and a check confirms the route that renames them gives the same input as the direct route (150 of 150).

**2. Subset: `subset.py`.**
- The default subset draws each task's targets evenly across its token-count quartiles, with a fixed seed: 30
  monomers, 30 protein–ligand, 25 protein–protein, 20 antibody–antigen, 20 protein–DNA, 15 protein–RNA and 10
  protein–peptide. It has 72 to 2,455 tokens, median 401.
- `--scale=0.2 --within=subset.txt` gives the smoke subset. Both checked-in subsets draw from the same seven tasks.
- `--scale=0` gives all 1,493 unique targets in those seven tasks, excluding the 14 DNA and 15 RNA monomers.
- A target drawn for one task is scored on every task that names it.

**3. Alignments: `msa.py`.**
- The ColabFold MMseqs2 server is searched once for each target (cpp's `msa-search`: unpaired for each distinct
  protein chain, paired across them).
- No templates: a search now would find the deposited targets themselves.
- Nucleic-acid chains get no alignment.
- FoldBench publishes no alignments of its own; its released inputs leave them empty, and the authors won't release
  theirs (BEAM-Labs/FoldBench#20).

**4. Fold: `run.py`.**
- Runs `./cf-af3 --model=<model> --defaults --job=<input>` for each target, for every seed (or `--seeds=`), with each
  model's own run settings.
- A run resumes: a target already folded is skipped.
- `run.json` records the binary's commit, whether its tree was dirty, and the GPU.

**5. Score: `score.py`.**
- Each sample first gets FoldBench's postprocessing, then `evaluate.py` and `task_score_summary.py` run on the subset's
  rows of FoldBench's target files.
- `coverage.csv` counts, for each task, the interfaces (or chains) asked for and those scored.
- FoldBench's summary drops an unscored interface from the denominator. A target a build fails to fold should count
  against it, so coverage is part of the result.
- An interface FoldBench can't score even with the crystal as the prediction is reported separately as unscorable; no
  model can be judged on it. The crystal stands in as an AF3-family model would write it: selenomethionine (MSE) as
  methionine (MET), which is what AlphaFold 3's and Protenix's featurisers produce. In the 150-target subset five
  interfaces are unscorable:
  - 7uyn's two protein–DNA interfaces: DockQ v2 fails on its modified DNA, even on the crystal against itself.
  - 8f60's two antibody–antigen interfaces: they fail on the crystal against itself too.
  - 8ork's protein–ligand interface: OpenStructure's ligand scorer crashes when the crystal's 12 MSE residues meet a
    model's MET. The crystal scores against itself, but not once written as a model would write it.

## Setup

These all live outside the repo. `<fb>` is any working directory.

```bash
# FoldBench itself (its evaluation code and target lists), at the commit this was checked against
git clone https://github.com/BEAM-Labs/FoldBench <fb>/src && git -C <fb>/src checkout 4273f68

# the ground truth: FoldBench's referenced CIFs (Google Drive, 1,522 files)
pip install gdown && gdown 17KdWDXKATaeHF6inPxhPHIRuIzeqiJxS -O <fb>/gt.zip && unzip -q <fb>/gt.zip -d <fb>/gt

# FoldBench's evaluation environment (OpenStructure 2.8, DockQ v2) from its environment.yml, with two pins its
# solve misses: ost fails to load without libboost 1.82 and libtiff 4.4
micromamba create -p <fb>/ost -f <fb>/src/environment.yml && micromamba install -p <fb>/ost libboost=1.82 libtiff=4.4

# AlphaFold 3's Python package (for from_mmcif in prepare.py only - no weights) and biotite (for score.py)
python3 -m venv <fb>/af3 && <fb>/af3/bin/pip install <alphafold3 checkout> && <fb>/af3/bin/build_data
python3 -m venv <fb>/py && <fb>/py/bin/pip install biotite
```

The scorer was checked against FoldBench's own example run. Of 196 per-sample values, 195 were identical and one
differed by 1.3e-6; the summary table was identical.

## Running

```bash
<fb>/af3/bin/python bench/foldbench/prepare.py --foldbench=<fb>/src --truth=<fb>/gt/ground_truth_20250520 --out=<fb>/data
python3 bench/foldbench/msa.py --data=<fb>/data --subset=bench/foldbench/subset.txt --msa-search=cpp/featurise/msa-search
python3 bench/foldbench/run.py --data=<fb>/data --subset=bench/foldbench/subset-smoke.txt --model=protenix2 \
        --run=<fb>/runs/protenix2-smoke --seeds=42
<fb>/py/bin/python bench/foldbench/score.py --run=<fb>/runs/protenix2-smoke --foldbench=<fb>/src \
        --truth=<fb>/gt/ground_truth_20250520 --ost=<fb>/ost/bin
```

`msa.py` sends the subset's protein sequences, all of them public PDB entries, to api.colabfold.com, one target at a
time. The 150 targets take a few minutes. The searched inputs come to 656 MB, so they aren't checked in.

## Baseline

The default 150-target subset, with Protenix-2 at its own settings (10 recycles, 5 samples, 200 steps) and seed 42, on
an A100 40 GB with colabfold-cuda#68. All 150 targets folded in 55.5 minutes; the largest, 8oqr at 2,455 tokens, took
6.4 minutes.

| Task | Score | Scored |
|---|---|---|
| protein–protein | 69.4% success (DockQ ≥ 0.23) | 36 of 36 |
| antibody–antigen | 56.0% | 25 of 27 (8f60's 2 unscorable) |
| protein–ligand | 71.0% success (LRMSD < 2 Å and lDDT-PLI > 0.8) | 31 of 32 (8ork's 1 unscorable) |
| protein–peptide | 81.8% | 11 of 11 |
| protein–DNA | 56.5% | 46 of 48 (7uyn's 2 unscorable) |
| protein–RNA | 65.0% | 20 of 20 |
| monomer protein | lDDT 0.90 | 31 of 31 |

It is one seed, where FoldBench's leaderboard uses five, and its MSAs are this harness's own ColabFold search, not
the ones FoldBench's AF3 run made on DeepMind's databases. So compare it with other runs of this harness, not with the
leaderboard.

## First result

Smoke subset, 30 targets, with Protenix-2 at its own settings (10 recycles, 5 samples, 200 steps) and seed 42. Run on
an A100 40 GB with colabfold-cuda#68 (cpp#44); the 30 targets took 6.8 minutes to fold.

| Task | Score | Scored |
|---|---|---|
| protein–ligand | 83.3% success (LRMSD < 2 Å and lDDT-PLI > 0.8) | 6 of 6 |
| protein–protein | 87.5% success (DockQ ≥ 0.23) | 8 of 8 |
| antibody–antigen | 71.4% | 7 of 7 |
| protein–peptide | 100% | 2 of 2 |
| protein–DNA | 10% | 10 of 12 (7uyn's 2 unscorable) |
| protein–RNA | 75% | 4 of 4 |
| monomer protein | lDDT 0.90 | 6 of 6 |

Each task has only 2 to 10 interfaces here, so these numbers check the plumbing; they don't measure the model. The
protein–DNA misses are the model's own. For 8g86 it builds a proper nucleosome, ipTM 0.76, but about 26 bp further
along the DNA than in the crystal, so no native contact is recovered.
