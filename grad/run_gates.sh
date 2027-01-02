#!/bin/bash
# Every grad gate, built and run. Float32: the training forward against each port; float64 (-DGRAD_F64): the
# backward against central differences of the same forward. Reads family bundles from the repository or the local cache and needs the AF2
# oracle dumps (grad/README.md); a missing bundle is reported, not skipped silently.
#   bash grad/run_gates.sh [--sm=80] [--jobs=16] [--perf-parity] [--define=NAME[=VAL]]...  (from the repository root)
#     --sm=<cc>            the card the tests are compiled for (sm_80 by default: an A100)
#     --jobs=<n>           builds at a time (below)
#     --perf-parity        also run the longer host parity suites, including their large cases
#     --define=NAME[=VAL]  extra -D macro passed to nvcc (repeatable)
set -u
SM=80; J=16; DEFS=(); perf_parity=0
# With --define=LF_GRAD_*_HOST=1 only drivers that call that host code
# get its declarations and its C++ file. Keep both in one nvcc invocation.
# Build the B-factor CPU linear pass as C++ by default, and enable both crop
# host TUs when LF_GRAD_CROP_HOST=1; explicit --define= flags override both.
declare -A grad_host=(
  [LF_GRAD_B2_BFACTOR_HOST]=1
)
if [[ ${LF_GRAD_CROP_HOST:-0} == 1 ]]; then
  grad_host[LF_GRAD_B2_CROP_HOST]=1
  grad_host[LF_GRAD_PX_CROP_HOST]=1
fi
for a in "$@"; do
  case "$a" in
    --sm=[0-9]*) SM="${a#--sm=}" ;;
    --jobs=[1-9]*) J="${a#--jobs=}" ;;
    --perf-parity) perf_parity=1 ;;
    --define=*)
      d="${a#--define=}"
      case "$d" in
        ''|*[!A-Za-z0-9_=.-]*) echo "invalid --define= value: $d" >&2; exit 1 ;;
      esac
      case "${d%%=*}" in
        LF_GRAD_PX_PERM_HOST|LF_GRAD_RF3_PLDDT_HOST|\
        LF_GRAD_B2_DIFF_HOST|LF_GRAD_AF2_LOSS_HOST|\
        LF_GRAD_PX_LOSS_HOST|LF_GRAD_B2_SYM_HOST|\
        LF_GRAD_B2_CONTACT_HOST|LF_GRAD_OF3_PERM_HOST|\
        LF_GRAD_OF3_LOSS_HOST|LF_GRAD_B2_CROP_HOST|\
        LF_GRAD_PX_CROP_HOST|LF_GRAD_B2_BFACTOR_HOST)
          v=1
          if [[ $d == *=* ]]; then v=${d#*=}; fi
          case "$v" in
            0|1) grad_host[${d%%=*}]=$v ;;
            *) echo "expected 0 or 1 for $d" >&2; exit 1 ;;
          esac ;;
        *) DEFS+=("-D$d") ;;
      esac ;;
    *) echo "unknown argument $a (--sm=<compute capability>, --jobs=<n>, --perf-parity, --define=NAME[=VAL])" >&2; exit 1 ;;
  esac
done
case "$SM/$J" in *[!0-9a]*/*|*/*[!0-9]*) echo "--sm= takes a compute capability (80, 90a) and --jobs= a count" >&2; exit 1 ;; esac
cd "$(dirname "$0")/.."   # (this repository's root)
NV=(nvcc -std=c++17 "-arch=sm_$SM" ${DEFS[@]+"${DEFS[@]}"})
fail=0
run() {
  echo "== $*"
  "$@" 2>&1 | grep -E "PASS|FAIL|SKIP|ABOVE|against|gradcheck:|worst|HELD|DIFFER"
  # A successful gate may print no matching lines. Check the gate's status directly.
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
}
# the builds run --jobs=<n> at a time (16 by default): each is one nvcc of the whole header set, ~2 min, and
# one after another the 55 of them were most of the suite's two hours with the box's other cores idle
BL=$(mktemp -d) || exit 1
build_logs=()
wait_for_build_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
}
# Append to the current build's objects. Never pass a declaration-only
# macro to a driver without the matching definition.
add_grad_host() {
  local key=LF_GRAD_${1}_HOST
  if [[ ${grad_host[$key]:-0} == 1 ]]; then
    objects+=("-D$key=1" "grad/${2}_host.cpp")
  fi
}
build() {
  local out=$1; shift
  local objects=()
  # A driver can call more than one of these routines. Continue matching.
  case "${out#grad/}" in
    train-of3|train-of3-gemm80|train-of3-f64)
      add_grad_host OF3_PERM of3perm ;;&
    train-protenix|train-protenix-f64|train-mol1|test-protenixperm)
      add_grad_host PX_PERM protenixperm ;;&
    train-rf3|train-rf3-f64|test-of3loss)
      add_grad_host RF3_PLDDT rf3loss ;;&
    train-boltz2|train-boltz2-f64|test-boltz2loss)
      add_grad_host B2_DIFF boltz2loss ;;&
    test-af2loss)
      add_grad_host AF2_LOSS af2loss ;;&
    train-protenix|train-protenix-f64|train-mol1|test-of3loss)
      add_grad_host PX_LOSS pxloss ;;&
    train-boltz2|train-boltz2-f64|test-boltz2sym)
      add_grad_host B2_SYM boltz2sym ;;&
    train-boltz2|train-boltz2-f64|test-boltz2contact|test-boltz2contact-f64)
      add_grad_host B2_CONTACT boltz2contact ;;&
    train-boltz2|train-boltz2-f64)
      add_grad_host B2_BFACTOR boltz2_bfactor ;;&
    train-boltz2|train-boltz2-f64|test-boltz2crop)
      add_grad_host B2_CROP boltz2crop ;;&
    train-protenix|train-protenix-f64|train-mol1|test-protenixcrop)
      add_grad_host PX_CROP protenixcrop ;;&
    train-of3|train-of3-gemm80|train-of3-f64|train-protenix|train-protenix-f64|train-mol1|\
    train-rf3|train-rf3-f64|train-boltz2|train-boltz2-f64|test-of3loss|test-boltz2loss)
      add_grad_host OF3_LOSS of3loss ;;
  esac
  local log="$BL/${out##*/}.log"
  build_logs+=("$log")
  wait_for_build_slot
  rm -f "$out"   # (a failed build must not leave a stale binary for the runs)
  # wait -n may reap this job before built(). Only a successful compiler writes the marker.
  ( "${NV[@]}" "$@" ${objects[@]+"${objects[@]}"} -o "$out" -lcublas -lcublasLt -ldl -lcurand > "$log" 2>&1 && : > "$log.ok" ) &
}
built() {   # every build finished, its errors printed
  wait
  local f
  for f in "${build_logs[@]}"; do
    [ -f "$f.ok" ] && continue
    echo "FAILED to build $(basename "$f" .log)" >&2
    cat "$f" >&2
    fail=1
  done
  rm -rf "$BL"
}
# The float32 reference forwards call launchers from other source files.
# Compile them once per port with the same flags as their callers. Link only
# the members a gate references. Float64 checks keep their existing inputs.
for port in af2 af3; do
  if ! bash grad/port_archive.sh "$port" "$BL/$port.a" "$SM" "$J" ${DEFS[@]+"${DEFS[@]}"}; then
    echo "FAILED to build $port gradient library" >&2
    rm -rf "$BL"
    exit 1
  fi
done
build grad/test-flash -O1 grad/test_flash.cu
build grad/test-flash80 -O2 -ULF_GRAD_FLASH80 -DLF_GRAD_FLASH80=1 grad/test_flash80.cu
build grad/test-fuse80 -O2 -ULF_GRAD_FUSE80 -DLF_GRAD_FUSE80=1 grad/test_fuse80.cu
build grad/test-bf16 -O1 grad/test_bf16.cu
build grad/test-bf16-gemm80 -O1 -ULF_GRAD_GEMM80 -DLF_GRAD_GEMM80=1 grad/test_bf16.cu
build grad/test-gemm80 -O2 -ULF_GRAD_GEMM80 -DLF_GRAD_GEMM80=1 --default-stream per-thread grad/test_gemm80.cu
build grad/test-af2-frozen -O2 grad/test_af2_frozen.cu
build grad/test-dropout-f64 -O2 -DGRAD_F64 grad/test_dropout.cu
build grad/test-af2-block -O2 grad/test_af2_block.cu
build grad/test-af2-block-f64 -O2 -DGRAD_F64 grad/test_af2_block.cu
build grad/test-af2sm -O1 grad/test_af2sm.cu "$BL/af2.a"
build grad/test-af2io -O1 grad/test_af2io.cu
build grad/test-af2io-f64 -O2 -DGRAD_F64 grad/test_af2io.cu
build grad/test-af2sm-f64 -O2 -DGRAD_F64 grad/test_af2sm.cu
build grad/test-af2loss -O2 grad/test_af2loss.cu
build grad/test-af2tmpl -O1 grad/test_af2tmpl.cu "$BL/af2.a"
build grad/test-af2model -O1 grad/test_af2model.cu
build grad/test-af2model-f64 -O2 -DGRAD_F64 grad/test_af2model.cu
build grad/train-af2-smoke -O2 grad/train_af2_smoke.cu
build grad/train-of3 -O2 --default-stream per-thread grad/train_of3.cu -lnccl
build grad/train-of3-gemm80 -O2 -ULF_GRAD_GEMM80 -DLF_GRAD_GEMM80=1 --default-stream per-thread grad/train_of3.cu -lnccl
# Build the CPU linear passes as C++ via add_grad_host (B2_BFACTOR defaults to 1;
# LF_GRAD_CROP_HOST=1 or --define=LF_GRAD_{B2,PX}_CROP_HOST=1 wires the crop host TUs).
build grad/train-boltz2 -O2 --default-stream per-thread grad/train_boltz2.cu -lnccl
build grad/train-protenix -O2 --default-stream per-thread grad/train_protenix.cu -lnccl
build grad/train-mol1 -O2 --default-stream per-thread grad/train_mol1.cu -lnccl
build grad/train-rf3 -O2 --default-stream per-thread grad/train_rf3.cu -lnccl
build grad/train-rf3-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/train_rf3.cu -lnccl
build grad/train-of3-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/train_of3.cu -lnccl
build grad/train-boltz2-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/train_boltz2.cu -lnccl
build grad/train-protenix-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/train_protenix.cu -lnccl
build grad/test-of3loss -O2 grad/test_of3loss.cu
build grad/test-boltz2loss -O2 grad/test_boltz2loss.cu
build grad/test-boltz2sym -O2 grad/test_boltz2sym.cu
build grad/test-boltz2crop -O2 grad/test_boltz2crop.cu
build grad/test-boltz2contact -O2 grad/test_boltz2contact.cu
build grad/test-boltz2contact-f64 -O2 -DGRAD_F64 grad/test_boltz2contact.cu
build grad/test-protenixcrop -O2 grad/test_protenixcrop.cu
build grad/test-protenixperm -O2 grad/test_protenixperm.cu
build grad/test-droplines -O2 grad/test_droplines.cu
build grad/test-af2tmpl-f64 -O2 -DGRAD_F64 grad/test_af2tmpl.cu af2/src/fp8pair.cu
build grad/train-plm -O2 grad/train_plm.cu
build grad/test-plm -O2 grad/test_plm.cu
build grad/test-plm-f64 -O2 -DGRAD_F64 grad/test_plm.cu
build grad/test-af3 -O1 --default-stream per-thread grad/test_af3.cu
build grad/test-af3-f64 -O2 -DGRAD_F64 grad/test_af3.cu
build grad/test-af3diff -O1 --default-stream per-thread grad/test_af3diff.cu
build grad/test-af3diff-f64 -O2 -DGRAD_F64 grad/test_af3diff.cu
# (ESMFold2's trunk calls its e4m3 triangle kernels, a translation unit of their own - fp8tri.cu - linked in as
# build.sh links it into ef2, msap and bioemu2)
build grad/test-ef2 -O1 grad/test_ef2.cu ef2/src/fp8tri.cu
build grad/test-ef2atom -O1 grad/test_ef2atom.cu
build grad/test-ef2atom-f64 -O2 -DGRAD_F64 grad/test_ef2atom.cu
build grad/test-ef2diff -O1 grad/test_ef2diff.cu ef2/src/fp8tri.cu
build grad/test-ef2diff-f64 -O2 -DGRAD_F64 grad/test_ef2diff.cu ef2/src/fp8tri.cu
build grad/test-ef2trunk -O1 grad/test_ef2trunk.cu ef2/src/fp8tri.cu
build grad/test-ef2trunk-f64 -O2 -DGRAD_F64 grad/test_ef2trunk.cu ef2/src/fp8tri.cu
build grad/test-msap -O1 grad/test_msap.cu ef2/src/fp8tri.cu
build grad/test-msap-f64 -O2 -DGRAD_F64 grad/test_msap.cu ef2/src/fp8tri.cu
build grad/test-msapmodel -O1 grad/test_msapmodel.cu ef2/src/fp8tri.cu
build grad/test-msapmodel-f64 -O2 -DGRAD_F64 grad/test_msapmodel.cu ef2/src/fp8tri.cu
build grad/test-bioemu2 -O1 grad/test_bioemu2.cu
build grad/test-bioemu2-f64 -O2 -DGRAD_F64 grad/test_bioemu2.cu
build grad/test-bioemu2den -O1 grad/test_bioemu2den.cu ef2/src/fp8tri.cu
build grad/test-bioemu2den-f64 -O2 -DGRAD_F64 grad/test_bioemu2den.cu ef2/src/fp8tri.cu
build grad/test-bioemu2trunk -O1 grad/test_bioemu2trunk.cu
build grad/test-bioemu2trunk-f64 -O2 -DGRAD_F64 grad/test_bioemu2trunk.cu
build grad/test-atom -O1 --default-stream per-thread grad/test_atom.cu
build grad/test-atom-f64 -O2 -DGRAD_F64 grad/test_atom.cu
build grad/test-af3denoise -O1 --default-stream per-thread grad/test_af3denoise.cu
build grad/test-af3denoise-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/test_af3denoise.cu
build grad/test-af3embed -O1 --default-stream per-thread grad/test_af3embed.cu
build grad/test-af3embed-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/test_af3embed.cu
build grad/test-af3conf -O1 --default-stream per-thread grad/test_af3conf.cu "$BL/af3.a"
build grad/test-af3tmpl -O1 --default-stream per-thread grad/test_af3tmpl.cu
build grad/test-af3tmpl-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/test_af3tmpl.cu
build grad/test-af3conf-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/test_af3conf.cu
build grad/test-opendde -O1 --default-stream per-thread grad/test_opendde.cu "$BL/af3.a"
build grad/test-opendde-f64 -O2 -DGRAD_F64 --default-stream per-thread grad/test_opendde.cu af3/src/fp8pair.cu
build grad/test-rfd4p -O1 grad/test_rfd4p.cu
build grad/test-rfd4p-f64 -O2 -DGRAD_F64 grad/test_rfd4p.cu
build grad/test-rfd4trunk -O1 grad/test_rfd4trunk.cu rfd4p/src/tri90.cu
build grad/test-rfd4trunk-f64 -O2 -DGRAD_F64 grad/test_rfd4trunk.cu
build grad/test-rfd4ae -O1 grad/test_rfd4ae.cu
build grad/test-rfd4ae-f64 -O2 -DGRAD_F64 grad/test_rfd4ae.cu
built
run_producer() {
  if "$@" > /dev/null; then
    return 0
  else
    local rc=$?
    echo "FAILED $* (exit $rc)" >&2
    fail=1
    return 1
  fi
}
ensure_dir_cmd() {
  local dir=$1; shift
  [ -d "$dir" ] && return 0
  if "$@" > /dev/null; then
    if [ -d "$dir" ]; then return 0; fi
    echo "FAILED $1: exited 0 without creating $dir" >&2
  else
    local rc=$?
    echo "FAILED $* (exit $rc)" >&2
  fi
  rm -rf "$dir"
  fail=1
  return 1
}
write_6mrr_example() {
  local dir=$1 in_dir=$2
  if mkdir -p "$dir" &&
     awk '/^ATOM/ && substr($0,22,1)=="A" && (substr($0,17,1)==" " || substr($0,17,1)=="A") {
            n=substr($0,13,4); gsub(/ /,"",n); printf "1 %d %s %s %s %s %s\n", substr($0,23,4), n, substr($0,31,8), substr($0,39,8), substr($0,47,8), substr($0,61,6) }' \
       fixtures/6mrr-crystal.pdb > "$dir/truth.txt" &&
     printf '%s %s/truth.txt resolution=1.18\n' "$in_dir" "$dir" > "$dir/example.txt"; then
    return 0
  fi
  echo "FAILED writing 6MRR example in $dir" >&2
  fail=1
  return 1
}
rf3_mirror_example_ready() {
  [ -f "$1/example.txt" ] && grep -q 'chirals=' "$1/example.txt" &&
  [ -f "$1/chirals.txt" ] &&
  [ -f "$1/mirror/example.txt" ] && grep -q 'chirals=' "$1/mirror/example.txt" &&
  [ -f "$1/mirror/chirals.txt" ]
}
# AF2 against af3-any-model's jax.vjp: the float64 build on every dump (both sides float64 - no ReLU input can sit
# within rounding of its kink on one side only), with the reference-free check beside it; the float32 build on the
# single blocks. (The three-block stack in float32 holds ~2.7M ReLU inputs, and a tie among them is a coin toss on
# the arithmetic's last bit, not a defect: it moved with an unrelated change of rounding, see README.)
run grad/test-flash                                     # the flash attention against the bmm path it replaces
run grad/test-flash80                                   # sm_80 BF16 FlashAttention-2 gate, built with LF_GRAD_FLASH80=1
run grad/test-fuse80                                    # sm_80 BF16 Pairformer/TriMul fused kernels gate, built with LF_GRAD_FUSE80=1
run grad/test-bf16                                      # BF16 mode (bf16 storage, bf16 tensor cores) against float32, whole blocks
run grad/test-bf16-gemm80                               # BF16 mode with LF_GRAD_GEMM80=1 against float32, whole blocks
run grad/test-gemm80                                    # sm_80 fused epilogue GEMM, autotuner capture, lnBwdVec128_80K, dropout/gridBiases gate
run grad/test-af2-frozen --L=128 --S=64 --blocks=4      # frozen weights, DETERMINISTIC, forwardOnly
run grad/test-dropout-f64                               # AF2 training dropout: the backward regenerates the forward's masks
run grad/test-droplines   # (the AF3 lineage's dropout masks: OpenFold's and Boltz-2's shapes)
for d in grad/data/af2-*/; do run grad/test-af2-block-f64 "$d" --gradcheck; done
for d in grad/data/af2-block*/ grad/data/af2-extra-block/; do run grad/test-af2-block "$d"; done
run grad/test-af2sm
run grad/test-af2sm --input=af2/data-1brs --weights=af2/weights-model_1_multimer_v3   # (199 residues: past a 128-thread block)
run grad/test-af2sm-f64
# AF2's training losses (af2loss.h), and the structure module as AF2 trains it, against DeepMind's own code under
# jax.grad and jax.vjp: an alphafold checkout (steineggerlab/alphafold main, `git archive` to ~/af2-loss-ref), JAX at
# ~/.venv-lfjax and model_1_ptm's npz
AFREF=$HOME/af2-loss-ref; AFNPZ=$HOME/lfjax/af2_params/params_model_1_ptm.npz; AFPY=$HOME/.venv-lfjax/bin/python
if [ -d $AFREF/alphafold ] && [ -x $AFPY ] && [ -f $AFNPZ ]; then
  al=$(mktemp -d) || exit 1
  run grad/test-af2loss --pdb=fixtures/1brs-crystal.pdb --out=$al/1brs --max-res=200 --clamped=0.7
  run env PYTHONPATH=$AFREF $AFPY -W ignore grad/af2_loss_oracle.py $al/1brs
  run grad/test-af2loss --pdb=fixtures/5caj-crystal.pdb --out=$al/5caj --clamped=0 --seed=3
  run env PYTHONPATH=$AFREF $AFPY -W ignore grad/af2_loss_oracle.py $al/5caj
  run grad/test-af2sm --dump=$al/sm
  run env PYTHONPATH=$AFREF $AFPY -W ignore grad/af2sm_oracle.py $al/sm $AFNPZ
  rm -rf "${al:?}"
else echo "== af2_loss_oracle.py, af2sm_oracle.py: no alphafold checkout at $AFREF, JAX at $AFPY or $AFNPZ here"; fail=1; fi
run grad/test-af2io --require-oracle
run grad/test-af2io-f64
run grad/test-af2model                                  # the whole model, pass 0, against JAX
run grad/test-af2model-f64                              # ...and its backward, each stack a block, 1,024 extra rows
run grad/train-af2-smoke grad/data/af2-stack3      # (a training loop: the loss must come down)
run grad/test-af2tmpl                                   # the multimer's, 1BRS with a template
run grad/test-af2tmpl-f64
run grad/test-af2tmpl --weights=af2/weights-model_1_ptm --input=af2/data-5caj-t     # the monomer's
run grad/test-af2tmpl-f64 --weights=af2/weights-model_1_ptm --input=af2/data-5caj-t
run grad/test-plm
run grad/test-plm --bf16
run grad/test-plm-f64
run python3 grad/test_train_plm.py
run grad/test-af3-f64
run grad/test-af3diff-f64
# Match the blob reader. A directory with only a legacy manifest cannot serve these gates.
has_family_blob() {
  local blob
  for blob in "$1"/*.bin.zst; do
    if [ -f "$blob" ]; then return 0; fi
  done
  return 1
}
mol1_bundle=""
openbind0_bundle=""
families_run=0; families_skipped=0; skipped_families=""
for fb in "model-af3-full-f32 af3" "model-boltz2-f32 boltz2" "model-protenix2-f32 protenix2" "model-intellifold2-int5 intellifold2" \
          "model-rosettafold3-int5 rosettafold3" "model-opendde-full-f32 opendde" "model-openbind0-f32 openbind0" \
          "model-mol1-f32 mol1" "model-chai1-f32 chai1"; do
  set -- $fb
  bundle=""
  for alt in "$1" "af3am-$2" "$HOME/.cache/localfold/af3am-$2"; do
    if has_family_blob "$alt"; then bundle=$alt; break; fi
  done
  if [ -z "$bundle" ]; then
    echo "== $2: no .bin.zst in $1, af3am-$2 or its cache directory"
    families_skipped=$((families_skipped + 1)); skipped_families="${skipped_families:+$skipped_families }$2"
    continue
  fi
  families_run=$((families_run + 1))
  [ "$bundle" = "$1" ] || echo "== $2: using $bundle"
  case $2 in
    mol1) mol1_bundle=$bundle ;;
    openbind0) openbind0_bundle=$bundle ;;
  esac
  run grad/test-af3 "--bundle=$bundle" --family=$2
  run grad/test-af3 --msa "--bundle=$bundle" --family=$2
  run grad/test-af3diff "--bundle=$bundle" --family=$2
  in=grad/data/af3-in-$2
  ensure_dir_cmd "$in" cpp/featurise/af3-featurise "$in" --no-weights "--family=$2" --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE || true
  run grad/test-af3denoise "--bundle=$bundle" --family=$2 --input=$in          # (OpenDDE's on its structural tokens)
  run grad/test-af3denoise "--bundle=$bundle" --family=$2 --input=$in --deterministic   # (DETERMINISTIC and frozen: to the bit)
  run grad/test-af3denoise-f64 "--bundle=$bundle" --family=$2 --input=$in
  # the template embedder: 6MRR with its own crystal in two slots (every family; chai-1 through templateEmbedding alone)
  tin=grad/data/af3-tmpl-$2
  if ensure_dir_cmd "$tin" cpp/featurise/af3-featurise "$tin" --no-weights "--family=$2" --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
       --template=fixtures/6mrr-crystal.pdb:A,fixtures/6mrr-crystal.pdb:A; then
    run grad/test-af3tmpl "--bundle=$bundle" --family=$2 --input=$tin
    case $2 in af3|boltz2|chai1|rosettafold3|protenix2) run grad/test-af3tmpl-f64 "--bundle=$bundle" --family=$2 --input=$tin;; esac
  fi
  # the input embedder (every family's form; chai-1's reads ESM2 3B from af3am-esm2); the confidence head (every form
  # but OpenDDE's own head, which test-opendde holds)
  run grad/test-af3embed "--bundle=$bundle" --family=$2 --input=$in
  run grad/test-af3embed-f64 "--bundle=$bundle" --family=$2 --input=$in
  case $2 in opendde) run grad/test-opendde "--bundle=$bundle" --input=$in        # (its structural tokens and own head)
                      run grad/test-opendde-f64 "--bundle=$bundle" --input=$in ;;
             *) run grad/test-af3conf "--bundle=$bundle" --family=$2 --input=$in
                run grad/test-af3conf-f64 "--bundle=$bundle" --family=$2 --input=$in ;; esac
  for E in diffusion.encoder diffusion.decoder targetFeat.encoder; do run grad/test-atom "--bundle=$bundle" --family=$2 --stack=$E; done
  # OpenFold3's training (OpenBind-0 is OpenFold3 v0.5.0): its losses held to a transcription of openfold3/core/loss on
  # the kitchen sink (every branch: modified residues, DNA, RNA, ligands, a ligand-polymer bond), then train-of3 - the
  # trunk composed against runTrunk, activation checkpointing against kept saves, 6MRR against its crystal (the loss
  # above its floor must halve)
  if [ $2 = openbind0 ]; then
    ks=grad/data/of3-kitchen-sink
    if ensure_dir_cmd "$ks/input" cpp/featurise/af3-featurise "$ks/input" --no-weights "--family=$2" --job=fixtures/kitchen-sink-relabelled.json &&
       run_producer mkdir -p "$ks/case"; then
      run grad/test-of3loss --input=$ks/input --out=$ks/case
      if [ -x "$HOME/venv_ef2/bin/python" ]; then run "$HOME/venv_ef2/bin/python" grad/of3_loss_oracle.py $ks/case
      else echo "== of3_loss_oracle.py: no torch at ~/venv_ef2 here"; fi
      # ...and against OpenFold3 itself: its loss functions imported from a checkout and called (~/beta/of3-src, run in
      # ~/venv_protenix, which has torch, gemmi and biotite)
      if [ -d "$HOME/beta/of3-src/openfold3" ] && [ -x "$HOME/venv_protenix/bin/python" ]; then
        run env PYTHONPATH=$HOME/beta/of3-src "$HOME/venv_protenix/bin/python" -W ignore grad/of3_loss_reference.py $ks/case
      else echo "== of3_loss_reference.py: no OpenFold3 checkout (~/beta/of3-src) or ~/venv_protenix here"; fi
    fi
    ex=grad/data/of3-6mrr
    write_6mrr_example "$ex" "$in" || true
    run grad/train-of3 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --batch=1 --check-ckpt=0 --smoke
    # ...and the same step with the sm_80 fused-epilogue GEMM (LF_GRAD_GEMM80=1), the arm grad/train-of3-gemm80 was
    # built for and never run (test-bf16-gemm80 beside test-bf16 is the same pairing)
    run grad/train-of3-gemm80 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --batch=1 --check-ckpt=0 --smoke
    # the batched diffusion samples against one at a time: the same function to 1e-14 in float64, a reordering in float32
    run grad/train-of3-f64 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --check-batch=0 --sample-batch=8
    run grad/train-of3 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --check-batch=0 --sample-batch=8
    # the bf16 trunk's gradients against float32's, held to a TF32 control on the same example
    run grad/train-of3 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --batch=1 --check-bf16=0
    # the chunked transitions against whole ones. --transition-chunk defaults to 64 M hidden elements
    # (train_core.cuh:955), which never splits this example, so every run above takes the whole form's
    # path; --check-chunk forces 1000-element chunks and holds every gradient to the whole form's.
    run grad/train-of3-f64 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --batch=1 --check-chunk=0
    # the whole training step against central differences, in float64: the recipe's draws (both conditioning drops:
    # the default draws drop them, probability 1 keeps them), the structure losses and the confidence losses
    run grad/train-of3-f64 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --batch=1 --check-step=0
    run grad/train-of3-f64 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=0 --batch=1 --check-step=0 --conditioning-prob=1 --confidence-emb-prob=1
    # the truth's permutation (AF3 SI 4.2) on 1BRS - three barnase/barstar pairs - disguised and recovered; the example
    # builder wants gemmi and RDKit (~/venv)
    if [ -x "$HOME/venv/bin/python" ]; then
      b=grad/data/of3-1brs
      b_ready=1
      if [ ! -f "$b/example.txt" ]; then
        if mkdir -p "$b" && zstd -dqf fixtures/rcsb/1brs.cif.zst -o "$b/1brs.cif" &&
           "$HOME/venv/bin/python" grad/make_of3_example.py "$b/1brs.cif" "$b" "--family=$2" > /dev/null &&
           [ -f "$b/example.txt" ]; then
          :
        else
          echo "FAILED building $b (1brs example)" >&2
          rm -rf "$b"
          fail=1
          b_ready=0
        fi
      fi
      [ "$b_ready" = 0 ] || run grad/train-of3 "--bundle=$bundle" --family=$2 --examples=$b/example.txt --steps=0 --check-perm=0 --check-conformers=0
    else echo "== the truth's permutation: no ~/venv (gemmi, RDKit) here"; fi
    # data parallel (of3dist.cuh), two ranks sharing this GPU through the file transport: their weights must stay one set
    rdv=$(mktemp -d /dev/shm/of3-rdv-XXXX) || exit 1
    for r in 0 1; do
      grad/train-of3 "--bundle=$bundle" --family=$2 --examples=$ex/example.txt --steps=2 --samples=2 --lr=1e-4 --warmup=1 --batch=1 \
        --world=2 --rank=$r --dp=files --rendezvous=$rdv > /dev/null 2> "$rdv.r$r" &
      pids[$r]=$!
    done
    for r in 0 1; do
      status=0
      wait "${pids[$r]}" || status=$?
      log="$rdv.r$r"
      if [ "$status" -ne 0 ] || grep -q "OUT OF SYNC" "$log" || ! grep "^rank $r: weights checksum .* in sync$" "$log"; then
        echo "FAILED two-rank gate at rank $r (exit $status)" >&2
        tail -n 5 "$log" >&2
        fail=1
      fi
    done
    rm -rf "$rdv" "$rdv.r0" "$rdv.r1"
  fi
  # the same training on AlphaFold 3's own parameters (the bundle is af3.bin's, nothing derived), and on Boltz-2's:
  # its bundle is af3-any-model's converter's work, so the parameters stepped are Boltz-2's own behind it (--source,
  # make_boltz2_map.py; the map needs the Boltz-2 checkpoint, a sokrypton/alphafold3 checkout and ~/.venv-lfjax)
  # Boltz-2's own losses (boltz2loss.h) on the kitchen sink featurised for it, against boltz 2.2.1's own loss functions
  # imported and called (~/venv_boltz: pip install boltz)
  if [ $2 = boltz2 ]; then
    ks=grad/data/boltz2-kitchen-sink
    if ensure_dir_cmd "$ks/input" cpp/featurise/af3-featurise "$ks/input" --no-weights "--family=$2" --job=fixtures/kitchen-sink-relabelled.json; then
      if run_producer mkdir -p "$ks/case"; then
        run grad/test-boltz2loss --input=$ks/input --out=$ks/case
        if [ -x "$HOME/venv_boltz/bin/python" ]; then run "$HOME/venv_boltz/bin/python" -W ignore grad/boltz2_loss_oracle.py $ks/case
        else echo "== boltz2_loss_oracle.py: no boltz at ~/venv_boltz here"; fi
      fi
    fi
    # ...and its symmetry correction for the confidence losses, against boltz's minimum_lddt_symmetry_coords
    sy=grad/data/boltz2-symmetry
    if ensure_dir_cmd "$sy/input" cpp/featurise/af3-featurise "$sy/input" --no-weights "--family=$2" --job=fixtures/boltz2sym/job.json &&
       run_producer mkdir -p "$sy/case"; then
      run grad/test-boltz2sym --input=$sy/input --out=$sy/case
      if [ -x "$HOME/venv_boltz/bin/python" ]; then run "$HOME/venv_boltz/bin/python" -W ignore grad/boltz2_sym_oracle.py $sy/case; fi
    fi
    # ...and its training crop (BoltzCropper, boltz2crop.h), against the cp branch's own under its recorded draws (a
    # jwohlwend/boltz checkout of branch cp at ~/beta/boltz-cp: pip's boltz has no training crop)
    if [ -d "$ks/input" ]; then
      cr=grad/data/boltz2-crop
      if run_producer mkdir -p "$cr"; then
        run grad/test-boltz2crop --input=$ks/input --out=$cr
        if [ -d "$HOME/beta/boltz-cp/src/boltz/data/crop" ] && [ -x "$HOME/venv_boltz/bin/python" ]; then
          run env PYTHONPATH=$HOME/beta/boltz-cp/src "$HOME/venv_boltz/bin/python" -W ignore grad/boltz2_crop_oracle.py $cr $HOME/beta/boltz-cp
          run grad/test-boltz2crop --replay=$cr
          # ...and its pocket / contact conditioning: the sampler against featurizerv2_train.py's under replayed draws, the
          # ContactConditioning module against Boltz's own on the checkpoint, its gradient in float64
          cc=grad/data/boltz2-contact
          if run_producer mkdir -p "$cc"; then
            run grad/test-boltz2contact --input=$ks/input --out=$cc
            run env PYTHONPATH=$HOME/beta/boltz-cp/src "$HOME/venv_boltz/bin/python" -W ignore grad/boltz2_contact_oracle.py $cc
            run grad/test-boltz2contact --replay=$cc
            run grad/test-boltz2contact-f64 --input=$ks/input --out=$cc-f64 --gradcheck
          fi
        else echo "== boltz2_crop_oracle.py: no jwohlwend/boltz cp checkout (~/beta/boltz-cp) or ~/venv_boltz here"; fi
      fi
    fi
  fi
  if [ $2 = af3 ] || [ $2 = boltz2 ]; then
    ex=grad/data/train-6mrr-$2
    write_6mrr_example "$ex" "$in" || true
    src=""
    if [ $2 = boltz2 ]; then
      map=grad/data/boltz2-map
      # This optional converter needs a manifest and its original float32 tensor files.
      if [ -f "$map/model.idx" ]; then
        src=--source=$map
      elif [ -f "$bundle/manifest.json" ] && [ -f "$HOME/.boltz/boltz2_conf.ckpt" ] &&
           [ -d "$HOME/beta/af3am-src/converters" ] && [ -x "$HOME/.venv-lfjax/bin/python" ]; then
        if "$HOME/.venv-lfjax/bin/python" grad/make_boltz2_map.py --ckpt "$HOME/.boltz/boltz2_conf.ckpt" --af3am "$HOME/beta/af3am-src" \
          --bundle "$bundle" --out "$map" > /dev/null; then
          if [ -f "$map/model.idx" ]; then
            src=--source=$map
          else
            echo "FAILED make_boltz2_map.py: exited 0 without writing $map/model.idx" >&2
            fail=1
          fi
        else
          rc=$?
          echo "FAILED make_boltz2_map.py (exit $rc)" >&2
          rm -f "$map/model.idx"
          fail=1
        fi
      else
        echo "== boltz2 --source: no map (requires $bundle/manifest.json, the checkpoint, converters and ~/.venv-lfjax)"
      fi
    fi
    # (OpenFold3's recipe on the family's parameters - Boltz-2's own behind its bundle with --source)
    run grad/train-of3 "--bundle=$bundle" --family=$2 $src --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --batch=1 --smoke
    # ...and Boltz-2's recipe (train-boltz2): its structure stage, then its confidence stage - the head alone trained,
    # every other tensor's bytes unchanged
    if [ -n "$src" ]; then
      run grad/train-boltz2 "--bundle=$bundle" $src --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --smoke
      run grad/train-boltz2 "--bundle=$bundle" $src --stage=confidence --examples=$ex/example.txt --steps=20 --lr=1e-4 --warmup=1 --smoke
      # ...each stage's whole step against central differences (float64; the structure stage with pocket and contact
      # conditioning drawn, its module's gradients through the map)
      run grad/train-boltz2-f64 "--bundle=$bundle" $src --examples=$ex/example.txt --steps=0 --check-step=0 --pocket-prop=0.9 --contact-prop=0.9
      run grad/train-boltz2-f64 "--bundle=$bundle" $src --stage=confidence --examples=$ex/example.txt --steps=0 --check-step=0
      # ...the confidence stage with the conditioning drawn (its proportions 0 by default): into the trunk and the
      # head's own contact_conditioning, the head's gradients through the map
      run grad/train-boltz2-f64 "--bundle=$bundle" $src --stage=confidence --examples=$ex/example.txt --steps=0 --check-step=0 --pocket-prop=0.9 --contact-prop=0.9
      # ...and its bf16 trunk (the default) against float32, held to a TF32 control
      run grad/train-boltz2 "--bundle=$bundle" $src --examples=$ex/example.txt --steps=0 --check-bf16=0
    fi
  fi
  # RoseTTAFold3's recipe (train-rf3, recipe_rf3.h): its losses against RF3's own (foundry's af3_losses.py, imported and
  # called, in ~/venv_rf3 with foundry and atomworks installed) on the kitchen sink featurised for it - the diffusion
  # loss with its smooth LDDT pairs, the 65-class distogram, the noise start against atomworks' placement functions,
  # the crop cap against resize_crop_info_if_too_many_atoms, the denoiser's chirality term against
  # calc_chiral_grads_flat_impl, the atomised tokens' frames (rf3::atomFrames) against atomworks' get_rf2aa_atom_frames,
  # the confidence losses against ConfidenceLoss, the symmetry resolution against its two modules - and the frames and
  # PAE again on 6OIM trimmed with every residue atomised (as random atomisation and a mirror image make them: 64 of
  # its 400 frames turn on the Python set's order). Then 6MRR's structure stage and 6OIM's confidence stage, each built
  # with its mirror image and RF3's chirality centres (make_of3_example.py --mirror, rf3_chirals.py)
  if [ $2 = rosettafold3 ]; then
    if [ -x "$HOME/venv_rf3/bin/python" ]; then
      P3=("$HOME/venv_rf3/bin/python" -W ignore)
      ks=grad/data/rf3-kitchen-sink
      if ensure_dir_cmd "$ks/input" cpp/featurise/af3-featurise "$ks/input" --no-weights "--family=$2" --job=fixtures/kitchen-sink-relabelled.json &&
         run_producer "${P3[@]}" grad/rf3_frames.py "$ks"; then
        if [ -f "$ks/frames.txt" ]; then
          if run_producer mkdir -p "$ks/case"; then
            run grad/test-of3loss "--input=$ks/input" "--out=$ks/case" "--frames=$ks/frames.txt"
            run "${P3[@]}" grad/rf3_loss_reference.py "$ks/case"
          fi
        else
          echo "FAILED rf3_frames.py $ks: exited 0 without writing $ks/frames.txt" >&2
          fail=1
        fi
      fi
      # (the two training examples: 6MRR from its crystal, 6OIM trimmed from its mmCIF)
      ex=grad/data/rf3-6mrr ko=grad/data/rf3-6oim
      ex_ready=0
      if rf3_mirror_example_ready "$ex"; then
        ex_ready=1
      elif [ -x "$HOME/venv/bin/python" ]; then
        if rm -rf "$ex" &&
           "$HOME/venv/bin/python" grad/make_of3_example.py fixtures/6mrr-crystal.pdb "$ex" "--family=$2" --whole --mirror > /dev/null &&
           "${P3[@]}" grad/rf3_chirals.py "$ex" > /dev/null &&
           "${P3[@]}" grad/rf3_chirals.py "$ex/mirror" > /dev/null &&
           rf3_mirror_example_ready "$ex"; then
          ex_ready=1
        else
          echo "FAILED building $ex (RF3 6MRR example and mirror chirals)" >&2
          rm -rf "$ex"
          fail=1
        fi
      else
        echo "== train-rf3 ($ex): no ~/venv (gemmi, RDKit) here"
      fi
      ko_ready=0
      if rf3_mirror_example_ready "$ko" && [ -f "$ko/job.json" ]; then
        ko_ready=1
      elif [ -x "$HOME/venv/bin/python" ]; then
        if rm -rf "$ko" && mkdir -p "$ko" &&
           zstd -dqf grad/fixtures/6oim-trim.cif.zst -o "$ko/6oim-trim.cif" &&
           "$HOME/venv/bin/python" grad/make_of3_example.py "$ko/6oim-trim.cif" "$ko" "--family=$2" --whole --mirror > /dev/null &&
           "${P3[@]}" grad/rf3_chirals.py "$ko" > /dev/null &&
           "${P3[@]}" grad/rf3_chirals.py "$ko/mirror" > /dev/null &&
           rf3_mirror_example_ready "$ko" && [ -f "$ko/job.json" ]; then
          ko_ready=1
        else
          echo "FAILED building $ko (RF3 6OIM example and mirror chirals)" >&2
          rm -rf "$ko"
          fail=1
        fi
      else
        echo "== train-rf3 ($ko): no ~/venv (gemmi, RDKit) here"
      fi
      ka=grad/data/rf3-6oim-atomised
      if [ -d "$ka/input" ] || [ "$ko_ready" = 1 ]; then
        if ensure_dir_cmd "$ka/input" cpp/featurise/af3-featurise "$ka/input" --no-weights "--family=$2" "--job=$ko/job.json" --ccd=ccd/components.cif \
             "--atomize=$(seq -s, 1 45 | sed 's/,/@0,/g')@0" &&
           run_producer "${P3[@]}" grad/rf3_frames.py "$ka"; then
          if [ -f "$ka/frames.txt" ]; then
            if run_producer mkdir -p "$ka/case"; then
              run grad/test-of3loss "--input=$ka/input" "--out=$ka/case" "--frames=$ka/frames.txt"
              run "${P3[@]}" grad/rf3_loss_reference.py "$ka/case"
            fi
          else
            echo "FAILED rf3_frames.py $ka: exited 0 without writing $ka/frames.txt" >&2
            fail=1
          fi
        fi
      fi
      # 6MRR's structure stage: the smoke (60 steps: 20 do not halve it on the int5 bundle), the whole step against
      # central differences in float64 (the denoiser's chirality term over its 213 centres among it), the bf16 trunk
      # against a TF32 control, and eight steps with the mirror image and random atomisation drawn far more often than
      # RF3's 2% (re-featurised each draw), so both paths run. (Not the mirror image's float64 step: every residue but
      # a glycine atomised, it is ~500 tokens, past a float64 whole step on 40 GB.)
      if [ "$ex_ready" = 1 ]; then
        run grad/train-rf3 "--bundle=$bundle" "--examples=$ex/example.txt" --steps=60 --samples=4 --lr=1e-4 --warmup=1 --smoke
        run grad/train-rf3-f64 "--bundle=$bundle" "--examples=$ex/example.txt" --steps=0 --check-step=0
        run grad/train-rf3 "--bundle=$bundle" "--examples=$ex/example.txt" --steps=0 --check-bf16=0
        run grad/train-rf3 "--bundle=$bundle" "--examples=$ex/example.txt" --steps=8 --samples=4 --lr=1e-4 --warmup=1 --mirror-prob=0.5 --atomize-prob=0.2
      fi
      # its confidence stage on 6OIM trimmed (a covalent ligand; its atomised tokens framed on each crop): the smoke (on
      # the training losses - its targets are its own 1-4-cycle rollouts, where the fixed measurement runs 4 - and the
      # held tensors byte for byte) and the whole step against central differences, two rollout samples
      if [ "$ko_ready" = 1 ]; then
        run grad/train-rf3 "--bundle=$bundle" "--examples=$ko/example.txt" --stage=confidence --steps=20 --samples=4 --lr=1e-4 --warmup=1 --smoke
        run grad/train-rf3-f64 "--bundle=$bundle" "--examples=$ko/example.txt" --stage=confidence --samples=2 --steps=0 --check-step=0
      fi
    else echo "== train-rf3: no ~/venv_rf3 (foundry and atomworks) here - its oracles and its chirality centres"; fi
  fi
  # Mol-1's recipe (train-mol1, recipe_mol1.h: Protenix's, Mol-1 being its fork), its PairMixer trunk composed by the
  # core: the composition check against cuda/af3's runTrunk, the smoke and the bf16 trunk against a TF32 control on 6MRR
  # (its float64 step check is not gated: one entry - a narrow pairformer block's gate, 8.7e-8 - reads 1% off while
  # every other entry holds to 1e-7 and a second Richardson level moves it further; open, in README.md)
  if [ $2 = mol1 ]; then
    ex=grad/data/train-6mrr-$2
    write_6mrr_example "$ex" "$in" || true
    run grad/train-mol1 "--bundle=$bundle" --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --smoke
    run grad/train-mol1 "--bundle=$bundle" --examples=$ex/example.txt --steps=0 --check-bf16=0
  fi
  # Protenix's recipe (train-protenix, recipe_protenix.h): OpenFold3's losses against Protenix's own (protenix/model/loss.py,
  # imported and called: a bytedance/Protenix checkout at ~/beta/protenix-src, run in ~/venv_protenix) on the kitchen sink
  # featurised for protenix2; its crop against Protenix's own CropData under replayed draws; and 6MRR's smoke
  if [ $2 = protenix2 ]; then
    ks=grad/data/protenix2-kitchen-sink
    if ensure_dir_cmd "$ks/input" cpp/featurise/af3-featurise "$ks/input" --no-weights "--family=$2" --job=fixtures/kitchen-sink-relabelled.json; then
      # (its one covalent ligand-polymer bond, the job's A1 CA - G1 CHA: the heme's chain G is asymId 7 - for Protenix's
      # own bond loss)
      if printf '1 1 CA 7 1 CHA\n' > "$ks/bonds.txt" && run_producer mkdir -p "$ks/case"; then
        run grad/test-of3loss --input=$ks/input --out=$ks/case --bonds=$ks/bonds.txt
      else
        fail=1
      fi
      cr=grad/data/protenix2-crop
      if run_producer mkdir -p "$cr"; then
        run grad/test-protenixcrop --input=$ks/input --out=$cr
      fi
      if [ -d "$HOME/beta/protenix-src/protenix" ] && [ -x "$HOME/venv_protenix/bin/python" ]; then
        run env PYTHONPATH=$HOME/beta/protenix-src "$HOME/venv_protenix/bin/python" -W ignore grad/protenix_loss_reference.py $ks/case
        run env PYTHONPATH=$HOME/beta/protenix-src "$HOME/venv_protenix/bin/python" -W ignore grad/protenix_crop_oracle.py $cr
        run grad/test-protenixcrop --replay=$cr
        # ...and its truth permutation (chain then atom, against the mini-rollout), against permutation.py's own
        pp=grad/data/protenix2-perm
        if ensure_dir_cmd "$pp/input" cpp/featurise/af3-featurise "$pp/input" --no-weights "--family=$2" --job=fixtures/protenixperm/job.json &&
           run_producer mkdir -p "$pp/case"; then
          run grad/test-protenixperm --input=$pp/input --out=$pp/case
          run env PYTHONPATH=$HOME/beta/protenix-src "$HOME/venv_protenix/bin/python" -W ignore grad/protenix_perm_oracle.py $pp/case
        fi
      else echo "== protenix_loss_reference.py, protenix_crop_oracle.py: no Protenix checkout (~/beta/protenix-src) or ~/venv_protenix here"; fi
    fi
    ex=grad/data/train-6mrr-$2
    write_6mrr_example "$ex" "$in" || true
    run grad/train-protenix "--bundle=$bundle" --examples=$ex/example.txt --steps=20 --samples=4 --lr=1e-4 --warmup=1 --smoke
    run grad/train-protenix-f64 "--bundle=$bundle" --examples=$ex/example.txt --steps=0 --check-step=0
    # ...and its fine-tuning stages on 6OIM trimmed (grad/fixtures/6oim-trim.cif.zst: KRAS G12C's residues 1-45 and
    # sotorasib, covalent on Cys12 - 86 tokens, so the float64 step fits; make_of3_example.py's bonds, the one into the
    # job and the bond loss's file): each stage's smoke - the bond stages 60 steps, since one bond's gradient, weighted
    # (sigma^2 + 16^2) / (16 sigma)^2, spikes past the clip at a small noise level (Protenix's own, its loss to 1e-14)
    # and 20 steps do not halve it - and the bond stage's and the confidence-only stage's whole step against central
    # differences
    ko=grad/data/protenix2-6oim
    ko_ready=0
    if [ -f "$ko/example.txt" ]; then
      ko_ready=1
    elif [ -x "$HOME/venv/bin/python" ]; then
      if rm -rf "$ko" && mkdir -p "$ko" &&
         zstd -dqf grad/fixtures/6oim-trim.cif.zst -o "$ko/6oim-trim.cif" &&
         "$HOME/venv/bin/python" grad/make_of3_example.py "$ko/6oim-trim.cif" "$ko" "--family=$2" --whole > /dev/null &&
         [ -f "$ko/example.txt" ]; then
        ko_ready=1
      else
        echo "FAILED building $ko (Protenix 6OIM example)" >&2
        rm -rf "$ko"
        fail=1
      fi
    else
      echo "== train-protenix ($ko): no ~/venv (gemmi, RDKit) here"
    fi
    if [ "$ko_ready" = 1 ]; then
      for st in finetune1 finetune2; do
        run grad/train-protenix "--bundle=$bundle" --examples=$ko/example.txt --stage=$st --steps=60 --samples=4 --lr=1e-4 --warmup=1 --smoke
      done
      run grad/train-protenix "--bundle=$bundle" --examples=$ko/example.txt --stage=finetune3 --steps=20 --lr=1e-4 --warmup=1 --smoke
      run grad/train-protenix-f64 "--bundle=$bundle" --examples=$ko/example.txt --stage=finetune1 --steps=0 --check-step=0
      run grad/train-protenix-f64 "--bundle=$bundle" --examples=$ko/example.txt --stage=finetune3 --steps=0 --check-step=0
    fi
    run grad/train-protenix "--bundle=$bundle" --examples=$ex/example.txt --steps=0 --check-bf16=0
  fi
done
# the training data pipeline: make_of3_example.py's distillation lines (a predicted model - a PDB file and an mmCIF -
# one whole line, no resolution, the model's B-factor column kept; a complex refused; RF3's featuriser= and mirror image) and its alignments (1BRS paired by species from each
# chain's .uniprot.a3m, and not without them), and train-of3's in-order draw of the monomer distillation set with its
# position kept beside the checkpoint
if [ -x "$HOME/venv/bin/python" ] && [ -n "$openbind0_bundle" ]; then
  run "$HOME/venv/bin/python" grad/test_data_pipeline.py grad/data/pipeline "--bundle=$openbind0_bundle"
else echo "== test_data_pipeline.py: no ~/venv (gemmi, RDKit) or OpenBind-0 bundle here"; fi
run grad/test-atom-f64
if [ -n "$mol1_bundle" ]; then
  run grad/test-af3 "--bundle=$mol1_bundle" --family=mol1 --prefix=trunk.pairMixerBlocks.
else echo "== test-af3 pairMixerBlocks: no Mol-1 bundle here"; fi
run grad/test-ef2
run grad/test-ef2atom
run grad/test-ef2atom-f64
run grad/test-ef2diff
run grad/test-ef2diff-f64
run grad/test-ef2trunk
run grad/test-ef2trunk-f64
run grad/test-ef2trunk-f64 --inputs
run grad/test-ef2trunk --confidence            # (Synthyra's head, on the vendor's 6MRR tensors)
run grad/test-ef2trunk-f64 --confidence
for b in model-esmfold2-fast-f32 model-esmfold2-f32; do
  if [ ! -d $b ]; then echo "== ef2trunk --parcae: no $b here"; continue; fi
  run grad/test-ef2trunk --parcae=$b
  run grad/test-ef2trunk-f64 --parcae=$b
done
# the full ESMFold2's MSA encoder, on a real alignment (fixtures/test.a3m, 59 residues, 8,076 rows)
if [ -d model-esmfold2-f32 ]; then
  in=grad/data/ef2-msa59
  if ensure_dir_cmd "$in" cpp/featurise/ef2-featurise "$in" "--sequence=$(sed -n 3p fixtures/test.a3m)" --a3m=fixtures/test.a3m; then
    run grad/test-ef2trunk --parcae=model-esmfold2-f32 --msa --input=$in
    run grad/test-ef2trunk-f64 --parcae=model-esmfold2-f32 --msa --input=$in
  fi
fi
run grad/test-msap --layer=0
run grad/test-msap-f64
run grad/test-msapmodel
run grad/test-msapmodel-f64
run grad/test-bioemu2
run grad/test-bioemu2 --layer=3
run grad/test-bioemu2-f64
if ensure_dir_cmd grad/data/be2-6mrr cpp/featurise/bioemu2-featurise grad/data/be2-6mrr --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE; then
  run grad/test-bioemu2den
  run grad/test-bioemu2den --sigma=40
  run grad/test-bioemu2den-f64
  run grad/test-bioemu2trunk
  run grad/test-bioemu2trunk --deterministic            # (DETERMINISTIC and frozen: to the bit; test-bioemu2den always checks it)
  run grad/test-bioemu2trunk-f64
fi
run grad/test-rfd4p
run grad/test-rfd4p --layer=12      # (pair updates on even layers only)
run grad/test-rfd4p-f64
run grad/test-rfd4trunk
run grad/test-rfd4trunk-f64
run grad/test-rfd4ae
run grad/test-rfd4ae --encoder
run grad/test-rfd4ae-f64
# Host unit tests (grad/*_test.cpp and grad/test_*.cpp): CLI parsing, loss edge cases, symmetry/permutation bounds.
# Both spellings: grad/test_of3_msa_step.cpp is a host test too and the *_test.cpp glob alone never saw it.
HT=$(mktemp -d) || exit 1
host_tests=()
declare -A split_test=()
seen_host=" "
for f in grad/*_test.cpp grad/test_*.cpp; do
  [[ -f $f ]] || continue
  host_flags=(-O2)
  if [[ $f == *_perf_parity_test.cpp ]]; then
    (( perf_parity )) || continue
    # Run the full parity cases, including the parallel path in rf3sym.
    # Match the reference arithmetic and leave asserts enabled.
    host_flags+=(-ffp-contract=off)
  fi
  b=$(basename "$f" .cpp)
  case "$seen_host" in *" $b "*) continue ;; esac   # (a name both globs match is built once)
  seen_host="$seen_host$b "
  host_tests+=("$b")
  wait_for_build_slot
  ( g++ -std=c++17 -pthread "${host_flags[@]}" -I. -Igrad "$f" -o "$HT/$b" > "$HT/$b.log" 2>&1 && : > "$HT/$b.ok" ) &
  # The ordinary host test includes the entire header. When the driver uses
  # a host object, build the same check with just its declarations as well.
  objects=()
  case "$b" in
    of3perm_simd_perf_parity_test) add_grad_host OF3_PERM of3perm ;;
    of3loss_host_tu_parity_test) add_grad_host OF3_LOSS of3loss ;;
    pxloss_host_tu_parity_test) add_grad_host PX_LOSS pxloss ;;
    boltz2sym_host_tu_parity_test) add_grad_host B2_SYM boltz2sym ;;
    boltz2contact_host_tu_parity_test) add_grad_host B2_CONTACT boltz2contact ;;
  esac
  if [[ ${objects[0]+x} ]]; then
    split_test[$b]=1
    wait_for_build_slot
    ( g++ -std=c++17 -pthread "${host_flags[@]}" -I. -Igrad "$f" "${objects[@]}" -o "$HT/$b.split" \
        > "$HT/$b.split.log" 2>&1 && : > "$HT/$b.split.ok" ) &
  fi
done
wait
# Report in source order and run each gate on its own, as before.
for b in "${host_tests[@]}"; do
  if [[ ${split_test[$b]+x} && -f "$HT/$b.ok" ]]; then
    run "$HT/$b" --dump-out "$HT/$b.words"
    if [[ ! -f "$HT/$b.split.ok" ]]; then
      cat "$HT/$b.split.log" >&2
      echo "  (in $b.split)" >&2
      fail=1
    elif [[ ! -s "$HT/$b.words" ]]; then
      echo "  (no reference words from $b)" >&2
      fail=1
    else
      run "$HT/$b.split" --compare-out "$HT/$b.words"
    fi
  elif [ -f "$HT/$b.ok" ]; then
    run "$HT/$b"
  else
    cat "$HT/$b.log" >&2
    echo "  (in $b)" >&2
    fail=1
  fi
done
rm -rf "$HT"
echo "families: $families_run run, $families_skipped skipped${skipped_families:+ ($skipped_families)}"
if [ "$families_run" = 0 ]; then
  echo "NO FAMILY BUNDLE FOUND: the whole AF3-lineage sweep was skipped, and the result below covers only the gates above it" >&2
  fail=1
fi
[ $fail = 0 ] && echo "ALL GATES PASS" || echo "SOME GATE FAILED"
exit $fail
