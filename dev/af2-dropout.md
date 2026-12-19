# Testing monomer inference dropout

The reference is [ColabFold 1.5.5](https://github.com/sokrypton/ColabFold/blob/675f93a44eee6589a003164b047e7d4183073d1e/colabfold/alphafold/models.py#L106-L123)
with [alphafold-colabfold 2.3.6](https://pypi.org/project/alphafold-colabfold/2.3.6/).
Its `modules.dropout_wrapper` applies dropout to the residual update, including any
output bias and gate, before adding it. A kept update is divided by the keep
probability. The prediction still runs with `is_training=False`. In particular,
structure-module dropout stays off.

| Update | Stacks | Drop probability | Mask shape |
|---|---|---:|---|
| MSA row attention with pair bias | extra MSA, Evoformer | 0.15 | 1 × L × C |
| Triangle multiplication, outgoing and incoming | both, plus each template pair stack | 0.25 | 1 × L × C |
| Triangle attention, starting node | same three stacks | 0.25 | 1 × L × C |
| Triangle attention, ending node | same three stacks | 0.25 | L × 1 × C |

L is the residue count. C is 64 or 256 for the extra or main MSA, 128 for the
pair and 64 for the template pair. Column and column-global attention, outer
product mean and transitions have rate zero. Every extra and main block uses
five masks. Each of the two blocks per template uses four, in the monomer's
attention-before-multiplication order.

The original [DeepMind monomer wrapper](https://github.com/google-deepmind/alphafold/blob/3f31725591b0c6b0b6d63214235d3abe6b81742c/alphafold/model/modules.py#L53-L102)
uses the same rules. Both the [archived ColabFold 1.5.5 image](https://doi.org/10.5281/zenodo.20842530)
(JAX 0.4.20, jaxlib 0.4.14) and the [release lockfile](https://github.com/sokrypton/ColabFold/blob/675f93a44eee6589a003164b047e7d4183073d1e/poetry.lock#L1290-L1326)
(JAX and jaxlib 0.4.23) gave the same GPU scaling. XLA rounds the keep
probability and its reciprocal to the update dtype. A BF16
MSA update therefore uses 1.171875 and a BF16 pair update uses 1.3359375.
The Bernoulli probabilities stay at 0.85 and 0.75. The native implementation
uses the dtype of each residual stream. Float32 multiplies before the add in
`--exact`. The fast path retains fused accumulation where applicable.

The Philox4x32-10 key is the effective seed and a stack identifier. Its counter
contains the offset in groups of four, the update ID, the block index (including
the template slot), and the pass starting at zero. Each request starts at pass
zero. A pass refills the masks on its own CUDA stream **outside** graph capture.
The graph reads the same addresses with fresh contents on replay. A fold with
dropout off allocates no masks. With dropout on, the masks cost
`L * (39168 + 512 * templates)` bytes for the standard monomers. The non-fused
residual path also needs a reusable buffer as large as its largest update.

## Reproduce a templated comparison

Run from the CUDA repository root with its pinned `cpp/`. The usual binary
requires no Python. This test needs a CUDA GPU and an isolated Python 3.11
environment. Set `PARAMS` to a directory containing DeepMind's original
`params_model_1_ptm.npz` from the [monomer archive](https://storage.googleapis.com/alphafold/alphafold_params_2021-07-14.tar).
The CUDA weight converter uses [this revision](https://github.com/sokrypton/alphafold3/tree/ec2b883a3922b4ee785606347142da7d13fa8fbd)
of the AF2 conversion code. Use the same NPZ on both sides. The downloadable
int8 checkpoints are different parameter artifacts.

```bash
p=$(mktemp -d)
python3.11 -m venv "$p/venv"
source "$p/venv/bin/activate"
python -m pip install numpy==1.24.3 scipy==1.11.4 jax==0.4.23 jaxlib==0.4.23 \
  ml-dtypes==0.3.1 dm-haiku==0.0.10 dm-tree==0.1.8 ml-collections==0.1.1 \
  biopython==1.82 immutabledict==4.1.0 absl-py==1.4.0 typing-extensions==4.5.0
python -m pip install --no-deps alphafold-colabfold==2.3.6
git clone https://github.com/sokrypton/alphafold3.git "$p/converter"
git -C "$p/converter" checkout ec2b883a3922b4ee785606347142da7d13fa8fbd
PYTHONPATH="$p/converter/src" python dev/tools/af2/export_weights.py \
  --params="$PARAMS" --reference="$p/converter" --model=model_1_ptm --out="$p/weights"

bash build.sh af2 --define=AF2_DROPOUT_TEST
python cpp/featurise/af2_template_gate.py
seq=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE
cpp/featurise/af2-featurise "$p/prepared" --weights="$p/weights" --sequence="$seq" \
  --template=fixtures/6mrr-crystal.pdb:A@0 --seed=71 --max-msa=12 --max-extra=24 --recycles=3
python af2/dropout_oracle.py --params="$PARAMS" --weights="$p/weights" \
  --input="$p/prepared" --common-frame --out="$p/oracle"
python af2/dropout_test.py --weights="$p/weights" --input="$p/oracle/input" \
  --oracle="$p/oracle" --out="$p/test"
bash build.sh af2
```

The test build adds `--test-dropout`, mask export and injection, and a switch
to disable graph capture. The last build restores the normal binary.
For graph and resident checks alone, omit `--oracle` and use the original
prepared directory. Give the oracle `--passes=4` to compare a replayed pass too.
Use `--model=model_2_ptm` on both Python exports for model 2. To exercise
four templates, provide four comma-separated entries to the featuriser.

## Five seeds on the normal CLI

For a single-chain A3M with the query on one line and four structures mapped to
that chain, the same test script exercises every prefix of the list, including
the empty list. It runs models 1 and 2, seeds 7 through 11, and then 7 again.
It checks finite coordinates, pLDDT, pTM, PAE and contacts, the ordinary output
files, and reproduction of the first prediction. Use the normal production
build and the standard checkpoint cache directory.

```bash
python af2/dropout_test.py --weights-dir="$WEIGHTS_DIR" --a3m=query.a3m \
  --template=a.pdb:A@0,b.pdb:A@0,c.pdb:A@0,d.pdb:A@0 --out="$p/samples"
```

## What the tests measure

`af2/dropout_oracle.py` runs the monomer `AlphaFold_noE` module used with one
ensemble, using float32 arithmetic and recycled state for the differential
test. It checks the reference's actual Bernoulli calls and saves the masks.
This avoids assuming that the same integer seed produces JAX draws in Philox.
The normal ColabFold batch runner can use bfloat16 and converts outputs and
recycled state to float16 on the host.

`--common-frame` writes a separate input, translating each template's first N
to (1, 0, 0) for **both** implementations. The first pre-omega uses two padded
points. Even with the angle masked, the template projection reads its
sine and cosine. Normalising this degenerate frame can amplify roundoff.
For masked monomer torsions with two zero leading points, including starts
after gaps, `--exact` follows the float32 order observed in JAX on NVIDIA GPUs.
The default fast path keeps its original arithmetic and sets the first pre-omega to zero.
CPU JAX can give a different angle. The control preserves internal geometry
within float32 rounding. It needs the first N in every template and does not
resolve undefined torsions at internal gaps.

To test the original coordinates, repeat the two Python commands before the
final rebuild, using a CUDA build of jaxlib (tested with `0.4.23+cuda12.cudnn89`).
Set `JAX_PLATFORMS=cuda` for the export, omit `--common-frame` and pass
`--input="$p/prepared"` to both scripts. Use `--out="$p/raw-oracle"` for the
export and `--oracle="$p/raw-oracle" --out="$p/raw-test"` for the test.
In exact mode the test checks the template feature relative RMS error against
1e-4 and logs it in `exact/oracle.log`. The subsequent fast check can still
fail on the original coordinates. Keep the common-frame control for both modes.

`af2/dropout_test.py` checks the one-pass atom37, final pair and first-block
pair relative RMS errors against the existing gate bounds. It also reruns the
same masks with normal storage and fusion, since `--oracle` keeps the pair
and MSA in float32 for inspection. The following absolute limits are for this
controlled templated regression.

| Mode | Superposed Cα RMSD (Å) | pLDDT MAE | Absolute pTM difference | PAE MAE (Å) |
|---|---:|---:|---:|---:|
| Exact | 0.005 | 0.01 | 0.0001 | 0.005 |
| Fast | 0.3 | 0.5 | 0.01 | 0.3 |

Exact limits allow for PDB rounding to 0.001 Å and accumulated float32 error.
Fast limits allow for mixed precision while requiring sub-Å agreement and small
confidence errors on the fixture. Weak conditioning, missing atoms and recycled
distance bins can amplify small differences on other inputs. Later-pass errors
are reported separately. Native seed checks hold the prepared MSA fixed and
compare cold, direct, graph and resident A–B–A–off–A runs in both modes.
