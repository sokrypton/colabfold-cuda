#!/usr/bin/env bash
# Exercise the harness with stub runners and an isolated output directory.
set -eu
harness=$(realpath "$(dirname "$0")/e2e_all.sh")
tmp=$(mktemp -d)
export HOME="$tmp"
trap 'rm -rf "$tmp"' EXIT
cd "$HOME"
export CFG=a100
mkdir -p h2h/bucket uplift/{odde-venv/bin,repo/opendde,of3-venv/bin,repo/openfold3_ob0/configs}
touch uplift/{odde-venv/bin/activate,of3-venv/bin/activate,repo/openfold3_ob0/configs/a100.env}
cat > uplift/repo/opendde/run.sh <<'RUN'
out=$HOME/uplift/oddeout/e2e/sub
mkdir -p "$out"
case "$KIT" in
  saved) echo structure > "$out/model.CIF.gz" ;;
  empty) touch "$out/model.pdb" ;;
  missing) echo metadata > "$out/result.json" ;;
  late) echo structure > "$out/model.cif"; exit 3 ;;
esac
RUN
for model in if2_fast mol1_fast rf3_kit of3_fast; do
  cat > "h2h/bucket/$model.py" <<'PY'
import os, sys
if sys.argv[0] == "of3_fast.py":
    print("e2e 1: 123 ms")
elif sys.argv[0] == "rf3_kit.py":
    print(os.environ["ROW"])
    sys.exit(int(os.environ["RC"]))
else:
    print("e2e b512 {'process_s': 1.2}")
PY
done
export ROW="e2e rf3 kit fast b512 {'process_s': 9.9}" RC=0 KIT=saved
check() {
  status=0
  bash "$harness" >log || status=$?
  if [[ $status != "$1" || $(grep -c FAILED log) != "$2" || $(grep -c 'e2e rc=0' log) != "$3" ||
        $(grep -c '123 ms' log) != 4 || $(grep -Fc '9.9' log) != "$4" ]]; then
    cat log
    exit 1
  fi
}
check 0 0 4 4
KIT=missing check 1 4 0 4  # stale structure from the previous run
KIT=empty check 1 4 0 4
KIT=late check 1 4 0 4
RC=3 check 1 4 4 0
ROW='b512 FAILED missing e2e output' check 1 4 4 0
ROW="e2e b512 {'process_s': None}" check 1 4 4 0
rm h2h/bucket/of3_fast.py
bash "$harness" >log
grep -q '^SKIP of3' log
