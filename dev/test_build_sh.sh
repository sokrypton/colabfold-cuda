#!/usr/bin/env bash
# Offline pure-CPU test for build.sh argument handling, CPU-only featurise mode, and rfd4p probe failure handling.
# Runs in an isolated temp directory with stubbed g++/nvcc (no GPU or CUDA toolkit required).
set -euo pipefail

BUILD_SH="${1:-$(cd "$(dirname "$0")/.." && pwd)/build.sh}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tr -d '\r' < "$BUILD_SH" > "$TMP/clean_build.sh"
bash -n "$TMP/clean_build.sh"

make_sandbox() {
  local root="$1"
  mkdir -p "$root/cpp/featurise" "$root/cpp/rfd4p/featurise" "$root/cpp/rfd4p/src" "$root/bin"
  # Keep every sandbox offline.
  printf '%s\n' '#!/bin/sh' 'exit 1' > "$root/bin/nvidia-smi"
  chmod +x "$root/bin/nvidia-smi"
  touch "$root/cpp/featurise/featurise.cpp" "$root/cpp/featurise/standalone.cpp" \
        "$root/cpp/featurise/a.h" "$root/cpp/featurise/a.inc" \
        "$root/cpp/rfd4p/featurise/featurise.cpp" "$root/cpp/rfd4p/featurise/a.h" \
        "$root/cpp/rfd4p/featurise/a.inc" "$root/cpp/rfd4p/featurise/assign-probe.cpp" \
        "$root/cpp/rfd4p/featurise/superpose-probe.cpp" \
        "$root/cpp/rfd4p/src/assign.h" "$root/cpp/rfd4p/src/superpose.h" \
        "$root/cpp/rfd4p/src/schedule.h" "$root/cpp/rfd4p/src/metrics_tags.h"
  # Redirect the old marker to the temp sandbox so we never touch /tmp/localfold-cuda-build.
  sed "s|/tmp/localfold-cuda-build|$root/build-marker|g" "$TMP/clean_build.sh" > "$root/build.sh"
  chmod +x "$root/build.sh"
}

# 1. CPU-only `build.sh featurise` with no nvcc on PATH must succeed with zero nvcc errors on stderr.
SB1="$TMP/sb1"
make_sandbox "$SB1"
cat > "$SB1/bin/g++" <<'EOF'
#!/usr/bin/env bash
bindir="$(dirname "$0")"
for arg in "$@"; do
  case "$arg" in
    */standalone_tools.cpp)
      echo compile >> "$bindir/host.calls"
      [ ! -f "$bindir/host.fail" ] || exit 1 ;;
    */standalone.o.standalone_part9.o)
      echo "FAIL: partial link included a stale part" >&2; exit 1 ;;
    */standalone_part1.cpp)
      [[ " $* " == *" -c "* && " $* " != *" -DLF_FEAT_PART"* ]] || exit 1
      [ ! -f "$bindir/part.fail" ] || exit 1
      echo part >> "$bindir/host.calls" ;;
    */tool_main.cpp)
      dir="$(dirname "$arg")"
      [ -f "$dir/standalone.o" ] && [ -s "$dir/standalone.o.stamp" ] || exit 1
      [[ " $* " == *" $dir/standalone.o "* ]] || exit 1
      echo link >> "$bindir/host.calls" ;;
  esac
done
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB1/bin/g++"
# Neither header is in the featuriser glob. The compiler skips the UTF-8 BOM.
printf '\357\273\277#include "../first.h"\r\n#include "../tail.h"' > "$SB1/cpp/featurise/featurise.cpp"
touch "$SB1/cpp/first.h" "$SB1/cpp/tail.h"
err1="$SB1/stderr.txt"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise 2>"$err1"
if grep -q "nvcc" "$err1"; then
  echo "FAIL: CPU-only build.sh featurise emitted nvcc error: $(cat "$err1")" >&2
  exit 1
fi

stamp="$SB1/cpp/featurise/featurise.stamp"
before="$(cat "$stamp")"
echo '// edited' > "$SB1/cpp/tail.h"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
[ "$(cat "$stamp")" != "$before" ] || { echo "FAIL: missed final include without a newline" >&2; exit 1; }

before="$(cat "$stamp")"
echo '// edited' > "$SB1/cpp/first.h"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
[ "$(cat "$stamp")" != "$before" ] || { echo "FAIL: missed first include after a UTF-8 BOM" >&2; exit 1; }

# A valid featuriser stamp can outlive either probe.
for probe in assign-probe superpose-probe; do
  exe="$SB1/cpp/rfd4p/featurise/$probe"
  rm "$exe"
  PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
  [ -x "$exe" ] || { echo "FAIL: did not restore $probe" >&2; exit 1; }
done

# When cpp supplies the shared implementation, build it once and link the small tool entry against it.
host="$SB1/cpp/featurise"
echo '// the shared implementation' > "$host/standalone_tools.cpp"   # (not empty: the stamp is of the contents)
echo '// the tools' > "$host/tool_main.cpp"
host_build() { PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise; }
trace="$SB1/bin/host.calls"
host_build
[ "$(cat "$trace")" = $'compile\nlink' ] || { echo "FAIL: shared object and tool build order" >&2; exit 1; }
: > "$trace"
host_build
[ ! -s "$trace" ] || { echo "FAIL: cold work on an unchanged shared build" >&2; exit 1; }
rm "$host/featurise"
host_build
[ "$(cat "$trace")" = link ] || { echo "FAIL: unnecessarily rebuilt the tool's object" >&2; exit 1; }
: > "$trace"
echo '// edited' >> "$host/standalone_tools.cpp"
touch "$SB1/bin/host.fail"
if host_build; then echo "FAIL: ignored a failed shared object" >&2; exit 1; fi
[ "$(cat "$trace")" = compile ] || { echo "FAIL: linked a stale object" >&2; exit 1; }
rm "$SB1/bin/host.fail"
: > "$trace"
host_build
[ "$(cat "$trace")" = $'compile\nlink' ] || { echo "FAIL: failed shared build did not recover" >&2; exit 1; }
# With further parts (cpp/featurise/feat_parts.h) every one is compiled, then all are joined; a failed one fails the build.
: > "$trace"
echo '// one part' > "$host/standalone_part1.cpp"
# A killed build of an older checkout left an object for a source that no longer exists.
stale="$host/standalone.o.standalone_part9.o"
echo stale > "$stale"
touch "$SB1/bin/part.fail"
if host_build; then echo "FAIL: ignored a failed part" >&2; exit 1; fi
rm "$SB1/bin/part.fail"
: > "$trace"
host_build
[ "$(sort "$trace")" = $'compile\nlink\npart' ] || { echo "FAIL: parts of the shared object" >&2; exit 1; }
[ "$(cat "$stale")" = stale ] || { echo "FAIL: removed an unrelated part" >&2; exit 1; }
rm "$stale"
if compgen -G "$host/standalone.o.*.o" > /dev/null; then echo "FAIL: left the parts' objects" >&2; exit 1; fi

# 2. Failure compiling assign-probe.cpp must fail `build.sh featurise` rather than being swallowed.
SB2="$TMP/sb2"
make_sandbox "$SB2"
cat > "$SB2/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
for arg in "$@"; do
  case "$arg" in *assign-probe.cpp) echo "simulated probe error" >&2; exit 1 ;; esac
done
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB2/bin/g++"
if PATH="$SB2/bin:/usr/bin:/bin" bash "$SB2/build.sh" featurise >/dev/null 2>&1; then
  echo "FAIL: assign-probe compile failure was silently swallowed" >&2
  exit 1
fi

# 3. `--archs="75 80 "` (trailing space) and `--archs="75 90a"` must emit valid portable PTX targets.
SB3="$TMP/sb3"
make_sandbox "$SB3"
mkdir -p "$SB3/af3/src" "$SB3/ef2/src" "$SB3/cpp/af3/src" "$SB3/cpp/bioemu2/src" "$SB3/plm"
touch "$SB3/af3/src/af3.cu" "$SB3/af3/src/a.cuh" "$SB3/af3/src/a.h" \
      "$SB3/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB3/ef2/src/a.inc" "$SB3/ef2/src/triin90.cuh" "$SB3/ef2/src/pair90.cuh" "$SB3/ef2/src/atomffn90.cuh" \
      "$SB3/cpp/a.h" "$SB3/cpp/af3/src/a.cuh" "$SB3/cpp/bioemu2/src/a.h" "$SB3/plm/a.cuh"
cp "$SB1/bin/g++" "$SB3/bin/g++"
cat > "$SB3/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "--version" ]; then
  echo "Cuda compilation tools, release 12.8, V12.8.0"
  exit 0
fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
[ ! -e "$(dirname "$0")/slow" ] || sleep 1
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB3/bin/nvcc"

# All ports and the host compiler share a single budget. Trace the actual overlap at the compiler boundary.
SB5="$TMP/sb5"
cp -R "$SB3" "$SB5"; make_sandbox "$SB5"
touch "$SB5"/{af3,ef2}/src/{kshard1_tu,kshard2_tu,flash90_4x4_8_tu,light}.cu \
      "$SB5"/ef2/src/ef2.cu "$SB5"/af3/src/glu256_80_tu.cu
mkdir -p "$SB5/proc/self" "$SB5/mem/team/job"
sed -i "s|build_memory_mib /proc|build_memory_mib \"$SB5/proc\"|" "$SB5/build.sh"
echo 'MemAvailable: 67108864 kB' > "$SB5/proc/meminfo"
echo '0::/team/job' > "$SB5/proc/self/cgroup"
echo "1 1 0:1 / $SB5/mem rw - cgroup2 cgroup rw" > "$SB5/proc/self/mountinfo"
echo max > "$SB5/mem/team/job/memory.max"
echo 0 > "$SB5/mem/team/job/memory.current"
echo 8589934592 > "$SB5/mem/team/memory.max"
echo 2147483648 > "$SB5/mem/team/memory.current"
printf '#!/bin/sh\necho 8\n' > "$SB5/bin/nproc"
cat > "$SB5/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = --version ]; then echo 'release 12.8, V12.8.0'; exit 0; fi
d="$(dirname "$0")"
src=link; out=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift ;;
    *.cu|*.cpp) src="${1##*/}"; [[ $1 != */rfd4p/featurise/featurise.cpp ]] || src=rfd4p.cpp ;;
  esac
  shift
done
[ -n "$out" ] || exit 1
case "$src" in
  rfd4p.cpp) mib=1536 ;;
  kshard*.cu|standalone.cpp|featurise.cpp) mib=4608 ;;
  af3.cu|ef2.cu) mib=2560 ;;             # (their kernels stand in kshard files)
  flash90_4x4*) mib=2560 ;;
  *) mib=1024 ;;
esac
# Keep each trace event a single append, including g++ and the final links.
echo "+ $mib $src" >> "$d/events"
sleep 0.12
echo "- $mib $src" >> "$d/events"
if [ -f "$d/fail" ] && [ "$src" = kshard1_tu.cu ]; then exit 1; fi
: > "$out"; chmod +x "$out"
EOF
cp "$SB5/bin/nvcc" "$SB5/bin/g++"
chmod +x "$SB5"/bin/{g++,nvcc,nproc}
budget_build() {
  rm -f "$SB5"/cf-* "$SB5"/cpp/featurise/{featurise,standalone.o}
  : > "$SB5/bin/events"
  PATH="$SB5/bin:/usr/bin:/bin" timeout 30 bash "$SB5/build.sh" --archs=89 af3 ef2 "$@" > "$SB5/out" 2>&1
}
check_budget() {
  awk -v cap="$1" -v mem="$2" -v least="$3" '
    { delta=($1=="+" ? 1 : -1); running+=delta; used+=delta*$2; seen[$3]=1
      if (running>peak) peak=running
      if (running>cap || (running>1 && used>mem) || running<0 || used<0) bad=1 }
    END { if (bad || running || used || peak<least || !seen["af3.cu"] || !seen["ef2.cu"] || !seen["standalone.cpp"]) exit 1 }
  ' "$SB5/bin/events" || { echo "FAIL: global build budget ($*)" >&2; cat "$SB5/bin/events" >&2; exit 1; }
  if compgen -G "$SB5/.jobs.*" >/dev/null; then echo "FAIL: leaked job pool" >&2; exit 1; fi
}
budget_build; check_budget 8 6144 1
budget_build --jobs=2; check_budget 2 99999 2
# A v1 controller mounted below its hierarchy root. No headroom still permits one job.
echo '2:memory:/tenant/team/job' > "$SB5/proc/self/cgroup"
echo "1 1 0:1 /tenant $SB5/mem rw - cgroup cgroup rw,memory" > "$SB5/proc/self/mountinfo"
echo 1073741824 > "$SB5/mem/team/job/memory.limit_in_bytes"
echo 1073741824 > "$SB5/mem/team/job/memory.usage_in_bytes"
budget_build; check_budget 1 0 1
touch "$SB5/bin/fail"
rc=0; budget_build --jobs=1 || rc=$?
[ "$rc" = 1 ] || { echo "FAIL: compiler failure returned $rc or blocked the queue" >&2; exit 1; }
check_budget 1 0 1
rm "$SB5/bin/fail"
for bad in 0 -1 '' 1.5 3x; do
  if budget_build "--jobs=$bad" || [ -s "$SB5/bin/events" ]; then echo "FAIL: accepted --jobs=$bad" >&2; exit 1; fi
done

PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1
if grep -q "compute_," "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_80,code=compute_80" "$SB3/bin/nvcc.log"; then
  echo "FAIL: trailing space in --archs broke gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# A named AF3 build needs the shared host object, with no RFD4-Proteina tool or probes.
rf="$SB3/cpp/rfd4p/featurise"
for out in rfd4p-featurise rfd4p-featurise.stamp featurise.o assign-probe superpose-probe; do
  [ ! -e "$rf/$out" ] || { echo "FAIL: af3 built $out" >&2; exit 1; }
done
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 featurise >/dev/null 2>&1
[ -x "$rf/rfd4p-featurise" ] && [ -f "$rf/featurise.o" ] && [ -x "$rf/superpose-probe" ] ||
  { echo "FAIL: af3 featurise skipped RFD4-Proteina tools" >&2; exit 1; }

# A searchable directory can pass -x with a matching stamp. Neither mv nor ln
# should install anything inside a directory occupying an output name.
for dest in "$SB3"/{cf-af3,cpp/featurise/{featurise,fetch-weights,standalone.o},cpp/rfd4p/featurise/assign-probe}; do
  mv "$dest" "$dest.saved"
  mkdir "$dest"
  echo keep > "$dest/featurise"
  if [ "$dest" = "$rf/assign-probe" ]; then
    PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1
  fi
  if PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 featurise >/dev/null 2>&1; then
    echo "FAIL: accepted a directory at $dest" >&2; exit 1
  fi
  grep -qx keep "$dest/featurise"
  rm "$dest/featurise"
  rmdir "$dest"
  mv "$dest.saved" "$dest"
done

: > "$SB3/bin/nvcc.log"
rm -f "$SB3/cf-af3" "$SB3/cf-af3.arch"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 90a" af3 >/dev/null 2>&1
if grep -q "code=compute_90a" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90,code=compute_90" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=75 90a emitted non-portable PTX: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# The log should name the SASS targets, even when the requested capabilities omit the suffix.
targets=sm_89,sm_90a,sm_100a,sm_120a,sm_121a
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="89 90 100 120 121" af3 > "$SB3/status" 2>&1
if ! grep -Fq "compiling ./cf-af3 for $targets " "$SB3/status" || ! grep -Fxq "built af3 for $targets" "$SB3/build.log"; then
  echo "FAIL: expected $targets in build messages" >&2
  grep -h 'af3 for ' "$SB3/status" "$SB3/build.log" >&2
  exit 1
fi

# --no-ptx requires --archs= and omits the portable PTX fallback while keeping exact SASS gencodes.
if PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --no-ptx af3 >/dev/null 2>&1; then
  echo "FAIL: accepted --no-ptx without --archs=" >&2
  exit 1
fi
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="90a" --no-ptx af3 >/dev/null 2>&1
if grep -q "code=compute_" "$SB3/bin/nvcc.log" || grep -q -- "-arch=sm_" "$SB3/bin/nvcc.log" ||
   grep -q -- "--threads 0" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90a,code=sm_90a" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=90a --no-ptx emitted unexpected gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="80 90a" --no-ptx af3 >/dev/null 2>&1
if grep -q "code=compute_" "$SB3/bin/nvcc.log" || ! grep -q -- "--threads 0" "$SB3/bin/nvcc.log" ||
   ! grep -q "arch=compute_80,code=sm_80" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90a,code=sm_90a" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=80 90a --no-ptx emitted unexpected gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi
# Switching --no-ptx off -> on -> off must invalidate the ready stamp and recompile.
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="90a" af3 >/dev/null 2>&1
grep -q "arch=compute_90,code=compute_90" "$SB3/bin/nvcc.log" || { echo "FAIL: toggling --no-ptx off reused stale binary" >&2; exit 1; }
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="90a" --no-ptx af3 >/dev/null 2>&1
grep -q "arch=compute_90a,code=sm_90a" "$SB3/bin/nvcc.log" || { echo "FAIL: toggling --no-ptx on reused stale binary" >&2; exit 1; }

# A newline separates targets just like a space. Later lines must also be validated.
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs=$'75\n80' af3 >/dev/null 2>&1
if ! grep -q 'code=sm_75' "$SB3/bin/nvcc.log" || ! grep -q 'code=sm_80' "$SB3/bin/nvcc.log" ||
   ! grep -q 'code=compute_80' "$SB3/bin/nvcc.log"; then
  echo "FAIL: multiline --archs dropped a target" >&2
  exit 1
fi
if PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs=$'75\nbad' af3 >/dev/null 2>&1; then
  echo "FAIL: accepted an invalid target on the second line" >&2
  exit 1
fi

# 4. A card's own build and `--archs=90a` share the name sm_90a but not the flags: asking for the second after the first
# must compile again, and asking twice must not.
cat > "$SB3/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
echo 9.0
EOF
chmod +x "$SB3/bin/nvidia-smi"
build3() { : > "$SB3/bin/nvcc.log"; PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" "$@" af3 >/dev/null 2>&1; }
# CUDA 13 passes nvcc's --split-compile 1 on to ptxas after -Xptxas, making the assembler serial.
# Test both compilation commands and the link, with and without assembler support.
touch "$SB3/af3/src/side.cu"
build3
if grep -q -- 'split-compile' "$SB3/bin/nvcc.log"; then echo "FAIL: split option without ptxas support" >&2; exit 1; fi
printf '%s\n' '#!/usr/bin/env bash' 'echo "--split-compile"' > "$SB3/bin/ptxas"
chmod +x "$SB3/bin/ptxas"
build3
awk '
  / -c / {
    n++
    if (!sub(/ -Xptxas --split-compile=0 /, " ")) bad=1
  }
  /split-compile/ { bad=1 }
  END { exit (n != 2 || bad) }
' "$SB3/bin/nvcc.log" || { echo "FAIL: expected only the ptxas split option on both compiles" >&2; exit 1; }
rm -f "$SB3/bin/ptxas" "$SB3/af3/src/side.cu"
build3
build3 --archs=90a
grep -q "code=compute_90" "$SB3/bin/nvcc.log" || { echo "FAIL: --archs=90a after a native sm_90a build kept the native binary" >&2; exit 1; }
build3 --archs=90a
if grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log"; then echo "FAIL: the same build twice compiled twice" >&2; exit 1; fi

# A toolkit upgrade in place can leave every path and ptxas option unchanged.
sed -i 's/V12.8.0/V12.8.1/' "$SB3/bin/nvcc"
build3 --archs=90a
grep -q -- '-c src/af3.cu' "$SB3/bin/nvcc.log" || { echo "FAIL: old executable after nvcc upgrade" >&2; exit 1; }
build3 --archs=90a
[ ! -s "$SB3/bin/nvcc.log" ] || { echo "FAIL: rebuilt again with the same nvcc" >&2; exit 1; }

# Hide even a system nvcc. A stamped binary still works, but adding a fresh port must
# report the missing compiler before g++ rebuilds the missing standalone object.
(
  mkdir "$SB3/no-cuda"
  for tool in bash dirname head tr readlink sed sort cat sha256sum cut ln rm mv chmod uname mktemp flock sleep; do
    ln -s "$(command -v "$tool")" "$SB3/no-cuda/$tool"
  done
  ln -s "$SB3/bin/g++" "$SB3/no-cuda/g++"
  export PATH="$SB3/no-cuda"
  bash "$SB3/build.sh" --archs=90a af3 >/dev/null
  rm "$SB3/cpp/featurise/standalone.o"
  if bash "$SB3/build.sh" --archs=90a af3 plm 2>"$SB3/err"; then
    echo "FAIL: a fresh port built without nvcc" >&2; exit 1
  fi
  if [[ $(cat "$SB3/err") != *"nvcc not found"* || -e "$SB3/cpp/featurise/standalone.o" ]]; then
    echo "FAIL: expected missing nvcc before host compilation" >&2; exit 1
  fi
)

# Without nvcc we cannot probe ptxas. Reuse its split build, but still check the source hash.
printf '%s\n' '#!/bin/sh' 'echo "--split-compile"' > "$SB3/bin/ptxas"
chmod +x "$SB3/bin/ptxas"
build3 --archs=90a
rm "$SB3/bin/ptxas"
PATH="$SB3/no-cuda" bash "$SB3/build.sh" --archs=90a af3 >/dev/null ||
  { echo "FAIL: lost a stamped ptxas split build without nvcc" >&2; exit 1; }
echo '// edit' >> "$SB3/af3/src/af3.cu"
if PATH="$SB3/no-cuda" bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1; then
  echo "FAIL: reused a stale split build without nvcc" >&2; exit 1
fi

# On a mixed host CUDA device zero can be the second card. Stub the host
# compiler's probe output here so no real driver is consulted.
mv "$SB3/bin/g++" "$SB3/bin/g++-stub"
mv "$SB3/bin/nvidia-smi" "$SB3/bin/nvidia-smi-stub"
cat > "$SB3/bin/g++" <<'EOF'
#!/usr/bin/env bash
case " $* " in
  *"/dev/cuda_device0.cpp "*)
    if [ -n "${WANT_INCLUDE:-}" ]; then
      [[ " $* " == *" -I$WANT_INCLUDE "* ]] || exit 1
    fi
    printf '%s\n' '#!/bin/sh' '[ "$CUDA_VISIBLE_DEVICES" = 1 ] || exit 1' 'echo 89' > "${!#}"
    chmod +x "${!#}" ;;
  *) exec "$(dirname "$0")/g++-stub" "$@" ;;
esac
EOF
printf '%s\n' '#!/bin/sh' 'echo 9.0' 'echo 8.9' > "$SB3/bin/nvidia-smi"
chmod +x "$SB3/bin/g++" "$SB3/bin/nvidia-smi"
CUDA_VISIBLE_DEVICES=1 build3
grep -q -- '-arch=sm_89' "$SB3/bin/nvcc.log" || { echo "FAIL: native build chose the wrong GPU" >&2; exit 1; }
if CUDA_VISIBLE_DEVICES=-1 build3; then echo "FAIL: guessed after a failed probe" >&2; exit 1; fi
CUDA_VISIBLE_DEVICES=-1 build3 --archs=90a
# A toolkit may only install headers under targets. Prefer the explicit toolkit.
inc="$SB3/CUDA Toolkit/targets/$(uname -m)-linux/include"
mkdir -p "$inc" "$SB3/include"
touch "$inc/cuda.h" "$SB3/include/cuda.h"
CUDA_VISIBLE_DEVICES=1 WANT_INCLUDE="$inc" build3 "--cuda-home=$SB3/CUDA Toolkit" ||
  { echo "FAIL: mixed GPU probe missed target cuda.h" >&2; exit 1; }
mv "$SB3/bin/g++-stub" "$SB3/bin/g++"
mv "$SB3/bin/nvidia-smi-stub" "$SB3/bin/nvidia-smi"

# 5. A stamp that cannot be written must not leave the old stamp beside the new binary (native, then 90a without its
# stamp, then native again: the last must compile).
build3
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$*" in *cf-af3.building*) exit 1 ;; esac     # (stopped between the rename and the stamp)
EOF
chmod +x "$SB3/bin/mv"
build3 --archs=90a && { echo "FAIL: an interrupted build reported success" >&2; exit 1; }
rm -f "$SB3/bin/mv"
build3
grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log" || { echo "FAIL: an old stamp survived beside a newer binary" >&2; exit 1; }

# 6. A header the featuriser reaches outside its own folder rebuilds the object the ports link; nothing changed rebuilds nothing.
echo '#include "../structure.h"' > "$SB3/cpp/featurise/reach.h"
echo '#include "reach.h"' > "$SB3/cpp/featurise/standalone.cpp"; echo "// one" > "$SB3/cpp/structure.h"
build3; before="$(cat "$SB3/cpp/featurise/standalone.o.stamp")"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" = "$before" ] || { echo "FAIL: an unchanged featuriser was rebuilt" >&2; exit 1; }
echo "// two" > "$SB3/cpp/structure.h"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" != "$before" ] || { echo "FAIL: editing cpp/structure.h left the featuriser's object stale" >&2; exit 1; }

# Standalone tests are not linked into either featuriser or the CUDA ports.
mkdir -p "$SB3/rfd4p/src"
touch "$SB3/rfd4p/src/rfd4p.cu"
build3 rfd4p
rf="$SB3/cpp/rfd4p/featurise"
stamps=("$SB3/cpp/featurise/standalone.o.stamp" "$rf/rfd4p-featurise.stamp")
before="$(cat "${stamps[@]}")"
echo '// test only' > "$SB3/cpp/featurise/input_test.cpp"
echo '// test only' > "$rf/assign_test.cpp"
build3 rfd4p
[ ! -s "$SB3/bin/nvcc.log" ] && [ "$(cat "${stamps[@]}")" = "$before" ] ||
  { echo "FAIL: unrelated tests invalidated a build" >&2; exit 1; }
before="$(cat "$rf/rfd4p-featurise.stamp")"
echo '// changed' >> "$rf/superpose-probe.cpp"
build3 rfd4p
[ "$(cat "$rf/rfd4p-featurise.stamp")" != "$before" ] || { echo "FAIL: missed probe edit" >&2; exit 1; }

# 7. A port named twice is built once (the compiler held for a second, so a second build would start before the first is done).
touch "$SB3/bin/slow"
echo "// changed" > "$SB3/af3/src/af3.cu"
build3 --archs=80 af3
[ "$(grep -c -- "-c src/af3.cu" "$SB3/bin/nvcc.log")" = 1 ] || { echo "FAIL: a port named twice was not built once" >&2; exit 1; }

# 8. Lose both the standalone stamp and its failure marker after the object
# rename. The port must report failure without linking or waiting indefinitely.
rm -f "$SB3/bin/slow" "$SB3/cpp/featurise/standalone.o.stamp"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$2" in */standalone.o) mkdir "$2.stamp" ;; esac
EOF
chmod +x "$SB3/bin/mv"
: > "$SB3/bin/nvcc.log"
rc=0
PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 || rc=$?
if [ "$rc" != 1 ] || ! grep -q 'FAILED af3: no featuriser object' "$SB3/build.log" ||
   grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: expected a prompt link failure on a missing host stamp (exit $rc)" >&2
  exit 1
fi

# 9. Make publication race the first link check. Hold the rename until the
# reader sees no stamp, then return that miss only once the producer has exited.
host="$SB3/cpp/featurise/standalone.o"
rmdir "$host.stamp"
rm -f "$host"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
if [[ $2 == */standalone.o ]]; then
  echo "$PPID" > "$2.stamp.pid"
  until [ -f "$2.stamp.read" ]; do sleep 0.01; done
fi
exec /usr/bin/mv "$@"
EOF
cat > "$SB3/bin/cat" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == */standalone.o.stamp && ! -e $1 ]]; then
  touch "$1.read"
  until [ -s "$1.pid" ]; do sleep 0.01; done
  read -r writer < "$1.pid"
  while kill -0 "$writer" 2>/dev/null; do sleep 0.01; done
  exit 1
fi
exec /usr/bin/cat "$@"
EOF
chmod +x "$SB3/bin/cat"
: > "$SB3/bin/nvcc.log"
if ! PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 ||
   [ ! -f "$host.stamp.read" ] || ! grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: missed the stamp published during the first link check" >&2
  exit 1
fi

# 10. --incremental: per-object stamps must rebuild exactly the units an edit reaches, and nothing else.
#    The stub nvcc honours -MD, so the dependency list under test is the compiler's own, not a guess.
SB4="$TMP/sb4"
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
make_sandbox "$SB4"
REPO_DIR_B="$(cd "$(dirname "$BUILD_SH")" && pwd)"
if [ -f "$REPO_DIR_B/dev/fastcc/dep_cache.py" ]; then
  mkdir -p "$SB4/dev/fastcc"
  cp "$REPO_DIR_B/dev/fastcc/dep_cache.py" "$SB4/dev/fastcc/dep_cache.py"
fi
mkdir -p "$SB4/af3/src" "$SB4/ef2/src" "$SB4/cpp/af3/src" "$SB4/cpp/bioemu2/src" "$SB4/plm"
printf '// shared\n'                                 > "$SB4/af3/src/shared.cuh"
printf '// only one\n'                               > "$SB4/af3/src/only_one.cuh"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/af3.cu"
printf '#include "shared.cuh"\n#include "only_one.cuh"\n' > "$SB4/af3/src/tu_one.cu"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/tu_two.cu"
touch "$SB4/af3/src/a.h" \
      "$SB4/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB4/ef2/src/a.inc" "$SB4/ef2/src/triin90.cuh" "$SB4/ef2/src/pair90.cuh" "$SB4/ef2/src/atomffn90.cuh" \
      "$SB4/cpp/a.h" "$SB4/cpp/af3/src/a.cuh" "$SB4/cpp/bioemu2/src/a.h" "$SB4/plm/a.cuh"
cp "$SB1/bin/g++" "$SB4/bin/g++"
cat > "$SB4/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
set -eu
if [ "${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
out="" src="" mf="" mt="" dep="" link="" hdr="" inc="" has_b=""
if [ "${NVCC_PREPEND_FLAGS-}" = -DB=2 ] || [ "${NVCC_APPEND_FLAGS-}" = -DB=2 ]; then has_b=1; fi
while [ $# -gt 0 ]; do
  case "$1" in
    -DB=2) has_b=1 ;;
    -I*) inc="${1#-I}" ;;
    -o) out="$2"; shift ;;
    -c) src="$2"; shift ;;
    -M) dep=1; src="$2"; shift ;;
    -MF) mf="$2"; shift ;;
    -MT) mt="$2"; shift ;;
    *cf-af3.tu_one.o) link="$1" ;;
  esac
  shift
done
if [ -z "$dep" ] && [ "${src##*/}" = tu_one.cu ] && [ -n "${STUB_EDIT_OPTIONS:-}" ]; then
  echo -DB=2 > options
fi
if [ -n "$link" ]; then cat "$link" > "$out"; chmod +x "$out"; exit 0; fi
if [ -z "$dep" ] && [ "${src##*/}" = "${NVCC_STUB_FAIL:-none}" ]; then
  printf 'partial\n' > "$out"; exit 1
fi
if grep -q '^#include <overlay.cuh>' "$src"; then
  hdr="${CPATH%%:*}/overlay.cuh"
  if [ "${src##*/}" = af3.cu ]; then hdr="${CPATH%%:*}/./overlay.cuh"; fi
  if [ "${STUB_SAVE:-}" = between ] && [ "${src##*/}" = tu_one.cu ] && [ -n "$dep" ]; then echo after_ > "$hdr"; fi
  [ -f "$hdr" ] || hdr="${CPATH#*:}/overlay.cuh"
  if [ -n "$inc" ] && [ -f "$inc/overlay.cuh" ]; then hdr="$inc/overlay.cuh"; fi
fi
if [ -n "$dep" ] && [ "${src##*/}" = "${STUB_PROBE_FAIL:-none}" ]; then exit 1; fi
if [ -n "$mf" ] && { [ -n "$dep" ] || [ "${src##*/}" != "${STUB_NO_MD:-none}" ]; }; then
  { printf '%s : %s' "${mt:-$out}" "$src"
    d="$(dirname "$src")"
    sed -n 's/^#include "\([^"]*\)".*/\1/p' "$src" | while IFS= read -r h; do
      [ -f "$d/$h" ] && printf ' \\\n  %s' "$d/$h"
    done
    if [ -n "$hdr" ]; then printf ' \\\n  %s' "$hdr"; fi
    printf '\n'
  } > "$mf"
fi
if [ -z "$dep" ]; then
  if [ -n "$has_b" ]; then echo has-b > "$out"
  elif [ -n "$hdr" ]; then cat "$hdr" > "$out"; else printf 'obj %s\n' "$src" > "$out"; fi
  if [ "${STUB_SAVE:-}" = during ] && [ "${src##*/}" = af3.cu ]; then echo after_ > "$hdr"; fi
fi
EOF
chmod +x "$SB4/bin/nvcc"

run4() { : > "$SB4/bin/nvcc.log"; PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" --archs=80 "$@" af3 >/dev/null 2>&1; }
ncomp() { grep -oE -- "-c [^ ]*$1 " "$SB4/bin/nvcc.log" | wc -l | tr -d ' '; }
want4() { # want4 <label> <af3.cu> <tu_one.cu> <tu_two.cu>
  local got="$(ncomp af3.cu)/$(ncomp tu_one.cu)/$(ncomp tu_two.cu)"
  [ "$got" = "$2/$3/$4" ] || { echo "FAIL: $1: compiled af3/tu_one/tu_two = $got, wanted $2/$3/$4" >&2; exit 1; }
}

run4 --incremental                      || { echo "FAIL: --incremental clean build failed" >&2; exit 1; }
want4 "clean --incremental build" 1 1 1
[ -f "$SB4/cf-af3.o" ] || { echo "FAIL: --incremental deleted the objects it must reuse" >&2; exit 1; }
# every object must carry a stamp, or nothing can ever be reused and the whole feature is inert.
# (this is what a depfile-target bug looks like from the outside: objects and depfiles, no stamps)
for o in "$SB4"/cf-af3*.o; do
  [ -f "$o.stamp" ] || { echo "FAIL: --incremental built $o with no $o.stamp, so nothing can be reused" >&2; exit 1; }
done

# A packaging change must invalidate both the driver and all the other CUDA objects.
check_packing() {
  awk -v want="$1" -v skip="$2" '
    / -c / {
      found = 0
      for (i = 1; i <= NF; i++) {
        if ($i == want) found++
        if ($i == skip) bad = 1
      }
      if (found != 1) bad = 1
      count++
    }
    END { exit (bad || !count) }
  ' "$SB4/bin/nvcc.log" || { echo "FAIL: expected only $1 on every compile" >&2; exit 1; }
}
check_packing -Xfatbin=-compress-all --compress-mode=none
run4 --incremental --uncompressed || { echo "FAIL: uncompressed build failed" >&2; exit 1; }
want4 "disable compression" 1 1 1
check_packing --compress-mode=none -Xfatbin=-compress-all
run4 --incremental --uncompressed || { echo "FAIL: uncompressed reuse failed" >&2; exit 1; }
want4 "repeat uncompressed" 0 0 0
run4 --incremental || { echo "FAIL: compressed rebuild failed" >&2; exit 1; }
want4 "restore compression" 1 1 1
check_packing -Xfatbin=-compress-all --compress-mode=none

# Absolute and relative invocations of the same script must share object stamps.
for script in ./build.sh build.sh "$SB4/build.sh"; do
  : > "$SB4/bin/nvcc.log"
  ( cd "$SB4" && PATH="$SB4/bin:/usr/bin:/bin" bash "$script" --archs=80 --incremental af3 >/dev/null )
  want4 "same script invoked as $script" 0 0 0
  if [ -f "$SB4/dev/fastcc/dep_cache.py" ] && command -v python3 >/dev/null 2>&1; then
    [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 0 ] || { echo "FAIL: unchanged depcache ran -M" >&2; exit 1; }
  else
    [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 3 ] || { echo "FAIL: skipped dependency checks" >&2; exit 1; }
  fi
done
printf '\n# edited\n' >> "$SB4/build.sh"
run4 --incremental
want4 "edited build script" 1 1 1

printf '// only one, edited\n' > "$SB4/af3/src/only_one.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header only tu_one includes" 0 1 0

printf '// shared, edited\n' > "$SB4/af3/src/shared.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header every unit includes" 1 1 1

run4 --incremental --define=LF_X=1      || { echo "FAIL: incremental build with a define failed" >&2; exit 1; }
want4 "a --define the sources did not change" 1 1 1

# An unrelated file is absent from the compiler's dependency list.
printf '// new neighbour\n' > "$SB4/af3/src/zz_new.cuh"
run4 --incremental --define=LF_X=1
want4 "an unused header added beside the sources" 0 0 0

# an interrupted or failed compile must leave no stamp that would validate its half-written object
printf '// shared, edited twice\n' > "$SB4/af3/src/shared.cuh"
: > "$SB4/bin/nvcc.log"
if NVCC_STUB_FAIL=tu_two.cu PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" --archs=80 --incremental af3 >/dev/null 2>&1; then
  echo "FAIL: a failed compile did not fail the build" >&2; exit 1
fi
[ -f "$SB4/cf-af3.tu_two.o.stamp" ] && { echo "FAIL: a failed compile left a stamp behind" >&2; exit 1; }
[ -f "$SB4/cf-af3.tu_two.o.building" ] && { echo "FAIL: a failed compile left a partial object in place" >&2; exit 1; }
run4 --incremental                      || { echo "FAIL: rebuild after a failed compile failed" >&2; exit 1; }
want4 "retry after one unit failed" 0 0 1

# and the default is unchanged: clean object builds, objects removed once they are linked
rm -f "$SB4/cf-af3.tu_two.o.depcache"
STUB_PROBE_FAIL=tu_two.cu run4 --incremental
want4 "failed dependency probe" 0 0 1
rm -f "$SB4/cf-af3.tu_two.o.depcache"
STUB_PROBE_FAIL=tu_two.cu STUB_NO_MD=tu_two.cu run4 --incremental
want4 "compiler omitted its dependency file" 0 0 1
[ ! -e "$SB4/cf-af3.tu_two.o.stamp" ] || { echo "FAIL: stamp without dependencies" >&2; exit 1; }
run4 --incremental
want4 "retry after missing dependency file" 0 0 1

# Switch modes with a ready executable and all stamps still present.
run4                                    || { echo "FAIL: default build failed" >&2; exit 1; }
want4 "default build" 1 1 1
for f in "$SB4"/cf-af3*.o.stamp "$SB4"/cf-af3*.o.depcache; do
  [ ! -e "$f" ] || { echo "FAIL: default build left $f" >&2; exit 1; }
done
[ -f "$SB4/cf-af3.o" ] && { echo "FAIL: the default build kept its objects" >&2; exit 1; }
printf '// shared, edited three times\n' > "$SB4/af3/src/shared.cuh"
run4                                    || { echo "FAIL: default rebuild failed" >&2; exit 1; }
want4 "default rebuild after an edit" 1 1 1

if grep -Eq ' -M(D)? ' "$SB4/bin/nvcc.log"; then echo "FAIL: default dependency pass" >&2; exit 1; fi
run4
[ ! -s "$SB4/bin/nvcc.log" ] || { echo "FAIL: unchanged default build ran nvcc" >&2; exit 1; }

# 11. A new header earlier on CPATH changes just one object even with a ready binary.
(
  mkdir "$TMP/first" "$TMP/second"
  cp "$SB4/af3/src/tu_one.cu" "$TMP/unshadowed.cu"
  export CPATH="$TMP/first:$TMP/second"
  printf '#include <overlay.cuh>\n' >> "$SB4/af3/src/tu_one.cu"
  printf 'second\n' > "$TMP/second/overlay.cuh"
  run4 --incremental
  want4 "external include" 1 1 1
  [ -x "$SB4/cf-af3" ] && [ -s "$SB4/cf-af3.arch" ] && grep -qx second "$SB4/cf-af3" ||
    { echo "FAIL: expected a stamped executable using second" >&2; exit 1; }
  # Keep the executable, its .arch, the source, CPATH and every prior dependency intact.
  printf 'first\n' > "$TMP/first/overlay.cuh"
  run4 --incremental
  want4 "earlier CPATH header appeared" 0 1 0
  grep -qx first "$SB4/cf-af3" || { echo "FAIL: stale executable after CPATH shadow" >&2; exit 1; }
  run4 --incremental
  want4 "unchanged CPATH overlay" 0 0 0
  printf 'other\n' > "$TMP/first/overlay.cuh"
  run4 --incremental
  want4 "same-size external header edit" 0 1 0
  grep -qx other "$SB4/cf-af3" || { echo "FAIL: stale external literal" >&2; exit 1; }
  rm "$TMP/first/overlay.cuh"
  if NVCC_STUB_FAIL=tu_one.cu run4 --incremental; then
    echo "FAIL: shadow removal hid a failed recompilation" >&2; exit 1
  fi
  grep -qx other "$SB4/cf-af3" || { echo "FAIL: replaced executable on failed build" >&2; exit 1; }
  run4 --incremental
  want4 "retry after shadow removal" 0 1 0
  grep -qx second "$SB4/cf-af3" || { echo "FAIL: stale executable after retry" >&2; exit 1; }
  # The same -I can start shadowing CPATH without a change to any old dependency.
  kit="$TMP/kit"
  mkdir -p "$kit/extras/CUPTI/include"
  touch "$kit/extras/CUPTI/include/cupti.h"
  run4 --incremental --cuda-home="$kit"
  want4 "added toolkit include path" 1 1 1
  printf 'toolkit\n' > "$kit/extras/CUPTI/include/overlay.cuh"
  run4 --incremental --cuda-home="$kit"
  want4 "earlier -I header appeared" 0 1 0
  grep -qx toolkit "$SB4/cf-af3" || { echo "FAIL: stale executable after -I shadow" >&2; exit 1; }
  mv "$TMP/unshadowed.cu" "$SB4/af3/src/tu_one.cu"
)

# 12. Joined command strings collide across different --define boundaries.
for mode in --incremental ""; do
  run4 ${mode:+"$mode"} '--define=A=1 -DB=2'
  want4 "one definition" 1 1 1
  if grep -qx has-b "$SB4/cf-af3"; then echo "FAIL: B present after one definition" >&2; exit 1; fi
  run4 ${mode:+"$mode"} --define=A=1 --define=B=2
  want4 "two definitions" 1 1 1
  grep -qx has-b "$SB4/cf-af3" || { echo "FAIL: stale output after changing arguments" >&2; exit 1; }
done

# 13. The same arguments and dependency list can hide a changed implicit define.
for flags in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
  export "$flags=-DB=1"
  run4 --incremental
  want4 "set $flags" 1 1 1
  export "$flags=-DB=2"
  run4 --incremental
  want4 "changed $flags" 1 1 1
  grep -qx has-b "$SB4/cf-af3" || { echo "FAIL: stale output after changing $flags" >&2; exit 1; }
  run4 --incremental
  want4 "unchanged $flags" 0 0 0
  unset "$flags"
  run4 --incremental
  want4 "removed $flags" 1 1 1
  if grep -qx has-b "$SB4/cf-af3"; then echo "FAIL: stale output after removing $flags" >&2; exit 1; fi
done
# Editing an options file need not change the command line or the header list.
echo -DA=1 > "$SB4/af3/first"
for mode in "" --incremental; do
  for flags in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
    if [ "$flags" = NVCC_PREPEND_FLAGS ]; then export "$flags=-optf options"
    else export "$flags=--options-file=$SB4/af3/first,$SB4/af3/options"; fi
    echo -DB=1 > "$SB4/af3/options"
    run4 ${mode:+"$mode"}
    want4 "initial options file in $flags $mode" 1 1 1
    run4 ${mode:+"$mode"}
    want4 "unchanged options file in $flags $mode" 0 0 0
    echo -DB=2 > "$SB4/af3/options"
    run4 ${mode:+"$mode"}
    want4 "changed options file in $flags $mode" 1 1 1
    unset "$flags"
  done
done
# Saving options during a compile must not poison the cache after a revert.
export NVCC_PREPEND_FLAGS="-optf options"
for mode in "" --incremental; do
  echo -DB=1 > "$SB4/af3/options"
  rm -f "$SB4"/cf-af3*
  if STUB_EDIT_OPTIONS=1 run4 ${mode:+"$mode"}; then
    echo "FAIL: published despite an options edit $mode" >&2; exit 1
  fi
  [ ! -e "$SB4/cf-af3" ] && [ ! -e "$SB4/cf-af3.tu_one.o.stamp" ] || exit 1
  echo -DB=1 > "$SB4/af3/options"
  run4 ${mode:+"$mode"}
  [ "$(ncomp tu_one.cu)" = 1 ] || { echo "FAIL: reused a stale options stamp" >&2; exit 1; }
  run4 ${mode:+"$mode"}
  want4 "unchanged after options retry $mode" 0 0 0
done
# A nested file can change without touching its parent.
export NVCC_PREPEND_FLAGS="--options-file options"
echo "-optf child" > "$SB4/af3/options"
echo -DB=1 > "$SB4/af3/child"
run4 --incremental
echo -DB=2 > "$SB4/af3/child"
run4 --incremental
want4 "changed nested options file" 1 1 1
unset NVCC_PREPEND_FLAGS
export NVCC_CCBIN=cc-a
run4 --incremental
want4 "set NVCC_CCBIN=cc-a" 1 1 1
export NVCC_CCBIN=cc-b
run4 --incremental
want4 "changed NVCC_CCBIN=cc-b" 1 1 1
run4 --incremental
want4 "unchanged NVCC_CCBIN=cc-b" 0 0 0
unset NVCC_CCBIN
run4 --incremental
want4 "removed NVCC_CCBIN" 1 1 1
run4 --incremental --archs=90a
want4 "changed incremental architecture" 1 1 1
run4 --incremental --archs=90a
want4 "unchanged incremental architecture" 0 0 0
run4 --incremental --archs=80
want4 "restored incremental architecture" 1 1 1

# 14. Direct g++ link (including spaces and relative --cuda-home) and NVCC fallback on overrides.
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
SB5="$TMP/sb5"
CUDA_SPACE="$TMP/CUDA Toolkit"
mkdir -p "$CUDA_SPACE/lib64"
: > "$CUDA_SPACE/lib64/libcudart_static.a"
CUDA_ABS="$(cd "$CUDA_SPACE/lib64" && pwd -P)"
make_sandbox "$SB5"
mkdir -p "$SB5/af3/src" "$SB5/ef2/src" "$SB5/cpp/af3/src" "$SB5/cpp/bioemu2/src" "$SB5/plm"
touch "$SB5/af3/src/af3.cu" "$SB5/af3/src/a.h" "$SB5/af3/src/a.cuh" \
      "$SB5/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB5/ef2/src/a.inc" "$SB5/ef2/src/triin90.cuh" "$SB5/ef2/src/pair90.cuh" "$SB5/ef2/src/atomffn90.cuh" \
      "$SB5/cpp/a.h" "$SB5/cpp/af3/src/a.cuh" "$SB5/cpp/bioemu2/src/a.h" "$SB5/plm/a.cuh"
cat > "$SB5/bin/g++" <<'EOF'
#!/usr/bin/env bash
set -eu
out=""
{ printf 'GXX_ARGS:'; for a in "$@"; do printf ' [%s]' "$a"; done; printf '\n'; } >> "$(dirname "$0")/gxx.log"
while [ $# -gt 0 ]; do
  [ "$1" = -o ] && { out="$2"; shift; }
  shift
done
[ -n "$out" ] && { printf '#!/usr/bin/env bash\n' > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB5/bin/g++"
cp "$SB3/bin/nvcc" "$SB5/bin/nvcc"
: > "$SB5/bin/gxx.log"
: > "$SB5/bin/nvcc.log"
( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
  { echo "FAIL: direct g++ link with relative spaced --cuda-home failed" >&2; exit 1; }
grep -Fq "[-L$CUDA_ABS]" "$SB5/bin/gxx.log" ||
  { echo "FAIL: direct g++ link did not resolve relative spaced -L path" >&2; exit 1; }
if grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
  echo "FAIL: expected direct g++ link, but nvcc linked cf-af3" >&2; exit 1
fi
# Unchanged repeat must satisfy the ordinary ready check without relinking.
: > "$SB5/bin/gxx.log"
: > "$SB5/bin/nvcc.log"
( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
  { echo "FAIL: unchanged direct-link repeat failed" >&2; exit 1; }
if grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log" || grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
  echo "FAIL: unchanged repeat should skip linking" >&2; exit 1
fi
# The explicit toolkit still identifies the direct link when nvcc leaves PATH.
( cd "$TMP" && PATH="$SB3/no-cuda" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null ) ||
  { echo "FAIL: lost a stamped direct link without nvcc" >&2; exit 1; }
if PATH="$SB3/no-cuda" bash "$SB5/build.sh" --archs=90a af3 >/dev/null 2>&1; then
  echo "FAIL: reused a direct link without its toolkit path" >&2; exit 1
fi
# Static -> override (nvcc fallback) -> static transitions must invalidate the ordinary stamp without deleting cf-af3/.arch.
for env_case in "NVCC_PREPEND_FLAGS=--cudart=shared" "NVCC_APPEND_FLAGS=-L/alt/lib" "NVCC_CCBIN=g++"; do
  : > "$SB5/bin/gxx.log"
  : > "$SB5/bin/nvcc.log"
  ( cd "$TMP" && env "$env_case" PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
    { echo "FAIL: nvcc fallback failed for $env_case" >&2; exit 1; }
  grep -q 'cf-af3.building' "$SB5/bin/nvcc.log" ||
    { echo "FAIL: expected nvcc fallback for $env_case without deleting cf-af3" >&2; exit 1; }
  if grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log"; then
    echo "FAIL: direct g++ link ran despite $env_case" >&2; exit 1
  fi
  : > "$SB5/bin/gxx.log"
  : > "$SB5/bin/nvcc.log"
  ( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
    { echo "FAIL: return to direct g++ link failed after $env_case" >&2; exit 1; }
  grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log" ||
    { echo "FAIL: expected direct g++ relink after clearing $env_case" >&2; exit 1; }
  if grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
    echo "FAIL: nvcc linked after clearing $env_case" >&2; exit 1
  fi
done

# 15. Only the quoted-include walk can see these files outside the stamp globs.
# Cross a batch boundary, a directory symlink, a file symlink and a cycle.
mkdir -p "$SB4/left" "$SB4/right side"
ln -s left "$SB4/alias"
ln -s "../right side/start.h" "$SB4/left/link.h"
printf '#include "../../alias/first.h"\n' >> "$SB4/af3/src/af3.cu"
for i in {1..70}; do
  printf '#include "sibling%s.h"\n' "$i" >> "$SB4/left/first.h"
  touch "$SB4/left/sibling$i.h"
done
printf '#include "../right side/leaf.h"\n#include "link.h"\n' > "$SB4/left/sibling1.h"
# The compiler looks up leaf.h beside left/link.h, not beside its target.
printf '#include "leaf.h"\n#include "../left/first.h"\n' > "$SB4/right side/start.h"
touch "$SB4/left/leaf.h" "$SB4/right side/leaf.h" "$SB4/left/unused.h"
# Count just the sibling scans. With python3 on PATH, includes() walks in one process (zero sed forks);
# also test the bash/sed fallback without python3 to keep its 64-file batch bound covered.
cat > "$SB4/bin/sed" <<'EOF'
#!/usr/bin/env bash
case "$*" in */left/sibling*.h*) echo "$(( $# - 2 ))" >> "$SCANS" ;; esac
exec "$REAL_SED" "$@"
EOF
chmod +x "$SB4/bin/sed"
REAL_SED="$(command -v sed)" SCANS="$SB4/scans" run4
want4 "new include graph" 1 1 1
if command -v python3 >/dev/null 2>&1; then
  [ ! -s "$SB4/scans" ] || { echo "FAIL: python3 includes() unexpectedly forked sed" >&2; exit 1; }
  cat > "$SB4/bin/python3" <<'EOF'
#!/usr/bin/env bash
exit 127
EOF
  chmod +x "$SB4/bin/python3"
  # Temporarily shadow python3 so includes() exercises the bash/sed fallback directly.
  rm -f "$SB4/cf-af3" "$SB4/cf-af3.arch" "$SB4/scans"
  REAL_SED="$(command -v sed)" SCANS="$SB4/scans" run4
  rm "$SB4/bin/python3"
fi
rm "$SB4/bin/sed"
awk '$1 > 64 { bad=1 } { n+=$1 } END { exit (bad || n != 70 || NR != 2) }' "$SB4/scans" ||
  { echo "FAIL: expected two bounded scans of 70 siblings, got $(wc -l < "$SB4/scans" 2>/dev/null || echo 0)" >&2; exit 1; }
echo change > "$SB4/left/unused.h"
run4
want4 "unreferenced sibling" 0 0 0
for leaf in "right side/leaf.h" left/leaf.h left/sibling70.h; do
  echo change > "$SB4/$leaf"
  run4
  want4 "edit to $leaf" 1 1 1
  run4
  want4 "unchanged after $leaf" 0 0 0
done

# 16. The second host tool reaches top-level headers through cpp/rfd4p/src.
rf="$SB4/cpp/rfd4p/featurise"
mkdir -p "$SB4/rfd4p/src"
echo '#include "../src/generate.cuh"' > "$rf/featurise.cpp"
printf '#include "../../../rfd4p/src/decoder.cuh"\n#include "../../../rfd4p/src/sampler.cuh"\n' \
  > "$SB4/cpp/rfd4p/src/generate.cuh"
touch "$SB4/rfd4p/src/"{decoder,sampler}.cuh
run4 featurise
for name in decoder sampler; do
  before="$(cat "$rf/rfd4p-featurise.stamp")"
  echo change > "$SB4/rfd4p/src/$name.cuh"
  run4
  [ "$(cat "$rf/rfd4p-featurise.stamp")" = "$before" ] ||
    { echo "FAIL: af3 alone refreshed the RFD4-Proteina tool" >&2; exit 1; }
  run4 featurise
  [ "$(cat "$rf/rfd4p-featurise.stamp")" != "$before" ] ||
    { echo "FAIL: missed transitive rfd4p header $name.cuh" >&2; exit 1; }
  want4 "host-only edit to $name.cuh" 0 0 0
done

# 17. Save a shared external header after the driver reads it or between
# units (including a driver hit). Serialise only this fixture.
printf '#!/bin/sh\necho 1\n' > "$SB4/bin/nproc"
chmod +x "$SB4/bin/nproc"
export CPATH="$TMP/first:$TMP/second"
for unit in af3 tu_one; do echo '#include <overlay.cuh>' >> "$SB4/af3/src/$unit.cu"; done
for save in during between; do
  for start in cold warm; do
    rm -f "$SB4"/cf-af3*
    echo before > "$TMP/first/overlay.cuh"
    if [ "$start" = warm ]; then
      run4 --incremental
      unit=tu_one
      [ "$save" != during ] || unit=af3
      echo '// force one miss' >> "$SB4/af3/src/$unit.cu"
    fi
    if STUB_SAVE="$save" run4 --incremental; then
      echo "FAIL: linked despite a save $save ($start)" >&2; exit 1
    fi
    if [ "$save" = during ]; then [ ! -e "$SB4/cf-af3.o.stamp" ]; fi
    if [ "$start" = cold ]; then [ ! -e "$SB4/cf-af3" ]; else grep -qx before "$SB4/cf-af3"; fi
    if [ "$start/$save" = warm/between ]; then want4 "earlier hit" 0 1 0; fi
    if [ -f "$SB4/dev/fastcc/dep_cache.py" ] && command -v python3 >/dev/null 2>&1; then
      case "$start/$save" in
        cold/*) [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 3 ] ;;
        warm/between) [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 1 ] ;;
        warm/during) [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 2 ] ;;
      esac
    else
      [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 3 ]
    fi
    run4 --incremental
    grep -qx after_ "$SB4/cf-af3.o"
    grep -qx after_ "$SB4/cf-af3"
    run4 --incremental
    want4 "unchanged after $save ($start)" 0 0 0
  done
done

# 17b. Switching between cold and --incremental builds in one folder with heads_driver_tu.cu:
#     --incremental enables heads_driver_tu (-DLF_AF3_HEADS_SPLIT=1) even on non-wide/sm_90a builds,
#     cold builds omit heads_driver_tu and never link a stale heads_driver_tu.o left by --incremental,
#     and a failed cold build in between must not leave mismatched objects for the next --incremental.
SB8="$TMP/sb8"
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH
make_sandbox "$SB8"
mkdir -p "$SB8/af3/src" "$SB8/ef2/src" "$SB8/cpp/af3/src" "$SB8/cpp/bioemu2/src" "$SB8/plm"
printf '// v1\n' > "$SB8/af3/src/af3.cu"
printf '// heads v1\n' > "$SB8/af3/src/heads_driver_tu.cu"
printf '// side v1\n' > "$SB8/af3/src/side_tu.cu"
touch "$SB8/af3/src/a.h" \
      "$SB8/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB8/ef2/src/a.inc" "$SB8/ef2/src/triin90.cuh" "$SB8/ef2/src/pair90.cuh" "$SB8/ef2/src/atomffn90.cuh" \
      "$SB8/cpp/a.h" "$SB8/cpp/af3/src/a.cuh" "$SB8/cpp/bioemu2/src/a.h" "$SB8/plm/a.cuh"
cp "$SB1/bin/g++" "$SB8/bin/g++"
cat > "$SB8/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
set -eu
if [ "${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
d="$(dirname "$0")"
echo "NVCC_ARGS: $*" >> "$d/nvcc.log"
out="" src="" mf="" mt="" dep="" split=0 objs=()
while [ $# -gt 0 ]; do
  case "$1" in
    -DLF_AF3_HEADS_SPLIT=1) split=1 ;;
    -o) out="$2"; shift ;;
    -c) src="$2"; shift ;;
    -M) dep=1; src="$2"; shift ;;
    -MF) mf="$2"; shift ;;
    -MT) mt="$2"; shift ;;
    *.o) objs+=("$1") ;;
  esac
  shift
done
if [ -n "$mf" ]; then
  printf '%s : %s\n' "${mt:-$out}" "$src" > "$mf"
fi
if [ -n "$dep" ]; then exit 0; fi
if [ -n "$src" ]; then
  if [ "${src##*/}" = "${STUB_FAIL:-none}" ]; then exit 1; fi
  # Record source tag + split mode inside each object so link-time consistency can be checked!
  printf 'obj=%s split=%s body=%s\n' "${src##*/}" "$split" "$(cat "$src")" > "$out"
  exit 0
fi
# Link step: record linked objects and fail loud if af3.o's split mode mismatches heads_driver_tu.o!
has_heads=0; af3_split=""
for o in "${objs[@]}"; do
  case "${o##*/}" in
    cf-af3.o) af3_split="$(sed -n 's/^obj=af3\.cu split=\([01]\).*/\1/p' "$o")" ;;
    cf-af3.heads_driver_tu.o) has_heads=1 ;;
  esac
done
if [ "$af3_split" != "$has_heads" ]; then
  echo "LINK MISMATCH: af3_split=$af3_split has_heads=$has_heads" >&2
  exit 1
fi
{ for o in "${objs[@]}"; do cat "$o"; done; } > "$out"
chmod +x "$out"
EOF
chmod +x "$SB8/bin/nvcc"
run8() { : > "$SB8/bin/nvcc.log"; PATH="$SB8/bin:/usr/bin:/bin" bash "$SB8/build.sh" --archs=90a --jobs=8 "$@" af3 >/dev/null 2>&1; }

# Step 1: Cold build (no heads_driver_tu, no -DLF_AF3_HEADS_SPLIT=1, no leftover .o)
run8 || { echo "FAIL (Test 17b): initial cold build failed" >&2; exit 1; }
grep -q 'obj=af3.cu split=0 body=// v1' "$SB8/cf-af3" || { echo "FAIL (Test 17b): cold binary wrong" >&2; exit 1; }
if grep -q 'heads_driver_tu' "$SB8/cf-af3" || [ -e "$SB8/cf-af3.heads_driver_tu.o" ]; then
  echo "FAIL (Test 17b): cold build unexpectedly compiled/linked heads_driver_tu" >&2; exit 1
fi

# Step 2: Edit, then --incremental build (enables heads_driver_tu on sm_90a / 8 jobs)
printf '// v2\n' > "$SB8/af3/src/af3.cu"
run8 --incremental || { echo "FAIL (Test 17b): cold -> incremental failed" >&2; exit 1; }
grep -q 'obj=af3.cu split=1 body=// v2' "$SB8/cf-af3" || { echo "FAIL (Test 17b): incremental af3.o missing split=1" >&2; exit 1; }
grep -q 'obj=heads_driver_tu.cu split=0 body=// heads v1' "$SB8/cf-af3" || { echo "FAIL (Test 17b): incremental missing heads_driver_tu.o" >&2; exit 1; }
[ -f "$SB8/cf-af3.heads_driver_tu.o" ] && [ -f "$SB8/cf-af3.heads_driver_tu.o.stamp" ] || { echo "FAIL (Test 17b): incremental did not keep heads object/stamp" >&2; exit 1; }

# Step 3: Repeat --incremental (0 compiles)
run8 --incremental || { echo "FAIL (Test 17b): incremental repeat failed" >&2; exit 1; }
[ "$(grep -c ' -c ' "$SB8/bin/nvcc.log" || true)" = 0 ] || { echo "FAIL (Test 17b): incremental repeat recompiled" >&2; exit 1; }

# Step 4: Edit, then Cold build while cf-af3.heads_driver_tu.o is still on disk
printf '// v3\n' > "$SB8/af3/src/af3.cu"
run8 || { echo "FAIL (Test 17b): incremental -> cold failed" >&2; exit 1; }
grep -q 'obj=af3.cu split=0 body=// v3' "$SB8/cf-af3" || { echo "FAIL (Test 17b): cold after incremental used stale af3.o" >&2; exit 1; }
if grep -q 'heads_driver_tu' "$SB8/cf-af3" || [ -e "$SB8/cf-af3.heads_driver_tu.o" ] || [ -e "$SB8/cf-af3.heads_driver_tu.o.stamp" ]; then
  echo "FAIL (Test 17b): cold after incremental linked or left stale heads_driver_tu" >&2; exit 1
fi

# Step 5: Cold -> incremental -> failed cold (leaves split=0 af3.o beside heads_driver_tu.o) -> incremental recovers cleanly!
run8 --incremental || { echo "FAIL (Test 17b): cold -> incremental 2 failed" >&2; exit 1; }
if STUB_FAIL=side_tu.cu run8; then
  echo "FAIL (Test 17b): expected simulated cold failure" >&2; exit 1
fi
run8 --incremental || { echo "FAIL (Test 17b): incremental recovery after failed cold build failed" >&2; exit 1; }
grep -q 'obj=af3.cu split=1 body=// v3' "$SB8/cf-af3" || { echo "FAIL (Test 17b): recovery did not rebuild af3.o with split=1" >&2; exit 1; }
grep -q 'obj=heads_driver_tu.cu' "$SB8/cf-af3" || { echo "FAIL (Test 17b): recovery missing heads_driver_tu.o" >&2; exit 1; }


# 18. --incremental preprocessed-text second key (dev/fastcc/preproc_key.py):
#     unrelated edits reuse the object and refresh the stamp (including newly added #includes),
#     while real device/host changes, object tampering, --define, toolkit changes, debug/lineinfo,
#     and before/after dependency races never produce a stale hit.
GXX_REAL="$(command -v g++ || true)"
REPO_DIR="$(cd "$(dirname "$BUILD_SH")" && pwd)"
if [ -n "$GXX_REAL" ] && [ -f "$REPO_DIR/dev/fastcc/preproc_key.py" ]; then
  SB6="$TMP/sb6"
  unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
  make_sandbox "$SB6"
  mkdir -p "$SB6/dev/fastcc" "$SB6/af3/src" "$SB6/ef2/src" "$SB6/cpp/af3/src" "$SB6/cpp/bioemu2/src" "$SB6/plm"
  cp "$REPO_DIR/dev/fastcc/preproc_key.py" "$SB6/dev/fastcc/preproc_key.py"
  cat > "$SB6/af3/src/shared.cuh" <<'EOF'
#ifdef __CUDA_ARCH__
#if LF_PART == 1
int dev_one() { return 11; }
#endif
#if LF_PART == 2
int dev_two() { return 22; }
#endif
#endif
int host_shared() { return 7; }
EOF
  printf '#define LF_PART 1\n#include "shared.cuh"\n' > "$SB6/af3/src/af3.cu"
  printf '#define LF_PART 2\n#include "shared.cuh"\n' > "$SB6/af3/src/tu_two.cu"
  touch "$SB6/af3/src/a.h" \
        "$SB6/ef2/src"/trioutin16{.h,_tu.cu} \
        "$SB6/ef2/src/a.inc" "$SB6/ef2/src/triin90.cuh" "$SB6/ef2/src/pair90.cuh" "$SB6/ef2/src/atomffn90.cuh" \
        "$SB6/cpp/a.h" "$SB6/cpp/af3/src/a.cuh" "$SB6/cpp/bioemu2/src/a.h" "$SB6/plm/a.cuh"
  cp "$SB1/bin/g++" "$SB6/bin/g++"
  cat > "$SB6/bin/nvcc" <<EOF
#!/usr/bin/env bash
set -eu
GXX="$GXX_REAL"
if [ "\${1:-}" = "--version" ]; then echo "Cuda compilation tools, release \${STUB_NVCC_VER:-12.8}, V\${STUB_NVCC_VER:-12.8}.0"; exit 0; fi
out="" src="" mf="" mt="" dep="" dry="" link="" defs=() dbg=""
for a in "\$@" \${NVCC_PREPEND_FLAGS-} \${NVCC_APPEND_FLAGS-}; do
  case "\$a" in
    --dryrun|-dryrun) dry=1 ;;
    -g|-G|-lineinfo|--generate-line-info|--debug|--device-debug) dbg=" -g" ;;
  esac
done
if [ -n "\$dry" ]; then
  while [ \$# -gt 0 ]; do
    case "\$1" in
      -D*) defs+=("\$1") ;;
      --compile|-c) src="\$2"; shift ;;
      -o) out="\$2"; shift ;;
    esac
    shift
  done
  def_s=""
  for d in \${defs[@]+" "\${defs[@]}" "}; do :; done
  for d in \${defs[@]+"\${defs[@]}"}; do def_s+=" \"\$d\""; done
  if [ -n "\${STUB_RACE_ON_DRYRUN:-}" ] && [ "\${src##*/}" = af3.cu ]; then
    echo "// race edit" >> "\$(dirname "\$src")/shared.cuh"
  fi
  echo "#\\\$ TOP=/fake/cuda"
  echo "#\\\$ CICC_PATH=/fake/cuda/nvvm/bin"
  echo "#\\\$ \$GXX -std=c++17 -E -x c++\$def_s\$dbg \"\$src\" -o \"/tmp/tmpxft_00000001_00000000-5_u.cpp4.ii\""
  echo "#\\\$ cudafe++ --orig_src_file_name \"\$src\" \"/tmp/tmpxft_00000001_00000000-5_u.cpp4.ii\""
  echo "#\\\$ \$GXX -std=c++17 -D__CUDA_ARCH__=800 -E -x c++\$def_s\$dbg \"\$src\" -o \"/tmp/tmpxft_00000001_00000000-7_u.cpp1.ii\""
  echo "#\\\$ \"\\\$CICC_PATH/cicc\" -arch compute_80 \"/tmp/tmpxft_00000001_00000000-7_u.cpp1.ii\" -o \"/tmp/tmpxft_00000001_00000000-6_u.ptx\""
  echo "#\\\$ ptxas -arch=sm_80 \"/tmp/tmpxft_00000001_00000000-6_u.ptx\" -o \"/tmp/tmpxft_00000001_00000000-8_u.cubin\""
  echo "#\\\$ \$GXX -std=c++17 -c -x c++\$dbg \"/tmp/tmpxft_00000001_00000000-6_u.cudafe1.cpp\" -o \"\$out\""
  exit 0
fi
echo "NVCC_ARGS: \$*" >> "\$(dirname "\$0")/nvcc.log"
while [ \$# -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift ;;
    -c) src="\$2"; shift ;;
    -M) dep=1; src="\$2"; shift ;;
    -MF) mf="\$2"; shift ;;
    -MT) mt="\$2"; shift ;;
    *cf-af3.o) link="\$1" ;;
  esac
  shift
done
if [ -n "\$link" ]; then printf '#!/bin/sh\n' > "\$out"; chmod +x "\$out"; exit 0; fi
if [ -n "\$mf" ]; then
  # Use real g++ -MM so nested #includes (including newly added ones) are tracked accurately.
  "\$GXX" -std=c++17 -MM -x c++ -MT "\${mt:-\$out}" "\$src" > "\$mf"
fi
if [ -z "\$dep" ]; then
  printf 'obj %s %s\n' "\$src" "\${STUB_NVCC_VER:-12.8}" > "\$out"
fi
EOF
  chmod +x "$SB6/bin/nvcc"
  run6() { : > "$SB6/bin/nvcc.log"; PATH="$SB6/bin:/usr/bin:/bin" bash "$SB6/build.sh" --archs=80 --incremental "$@" af3 >/dev/null 2>&1; }
  ncomp6() { grep -oE -- "-c [^ ]*$1 " "$SB6/bin/nvcc.log" | wc -l | tr -d ' '; }
  want6() {
    local got="$(ncomp6 af3.cu)/$(ncomp6 tu_two.cu)"
    [ "$got" = "$2/$3" ] || { echo "FAIL (Test 18): $1: compiled af3/tu_two = $got, wanted $2/$3" >&2; exit 1; }
  }

  # 18a. Cold incremental build populates dual-line stamps (raw + pp:).
  run6 || { echo "FAIL (Test 18): cold incremental build failed" >&2; exit 1; }
  want6 "cold build" 1 1
  grep -q '^pp:' "$SB6/cf-af3.o.stamp" || { echo "FAIL (Test 18): missing pp: line in stamp" >&2; exit 1; }
  grep -q '^pp:' "$SB6/cf-af3.tu_two.o.stamp" || { echo "FAIL (Test 18): missing pp: line in tu_two stamp" >&2; exit 1; }

  # 18b. No-change rebuild hits raw fast path without compiling.
  run6 || exit 1
  want6 "no-change rebuild" 0 0

  # 18c. Edit ONLY LF_PART==2 device kernel: af3.cu reuses via pp:, ONLY tu_two.cu recompiles!
  sed -i 's/return 22;/return 222;/' "$SB6/af3/src/shared.cuh"
  run6 || exit 1
  want6 "edit only tu_two device kernel" 0 1
  run6 || exit 1
  want6 "repeat after refreshed stamp" 0 0

  # 18d. Edit existing header to #include a brand-new header (initially comment-only):
  #      preprocessed hit refreshes stamp to track the new header; then editing the new header
  #      with real code MUST trigger recompilation!
  printf '// brand new empty header\n' > "$SB6/af3/src/added.cuh"
  printf '#include "added.cuh"\n' >> "$SB6/af3/src/shared.cuh"
  run6 || exit 1
  want6 "add comment-only #include to shared header" 0 0
  printf 'int from_added() { return 55; }\n' > "$SB6/af3/src/added.cuh"
  run6 || exit 1
  want6 "edit newly included header with real code" 1 1

  # 18e. Object tampering on disk must miss pp: stamp (object identity check).
  printf 'tampered\n' > "$SB6/cf-af3.o"
  printf '// force raw miss\n' >> "$SB6/af3/src/shared.cuh"
  run6 || exit 1
  want6 "tampered object must not reuse pp:" 1 0

  # 18f. Changed --define and changed toolkit must miss even if preprocessed text is unchanged.
  run6 --define=LF_EXTRA=1 || exit 1
  want6 "changed --define" 1 1
  STUB_NVCC_VER=13.2 run6 --define=LF_EXTRA=1 || exit 1
  want6 "changed toolkit version" 1 1
  run6 || exit 1
  want6 "restored baseline" 1 1

  # 18g. Debug/lineinfo flag skips preprocessed fallback even on comment-only edit.
  NVCC_PREPEND_FLAGS=-lineinfo run6 || exit 1
  want6 "cold with -lineinfo" 1 1
  if grep -q '^pp:' "$SB6/cf-af3.o.stamp"; then
    echo "FAIL (Test 18): -lineinfo must not publish pp: stamp" >&2; exit 1
  fi
  printf '// comment under lineinfo\n' >> "$SB6/af3/src/shared.cuh"
  NVCC_PREPEND_FLAGS=-lineinfo run6 || exit 1
  want6 "comment edit under -lineinfo must recompile" 1 1

  # 18h. Before/after race during preprocessed check aborts build and does not publish refreshed stamp.
  run6 || exit 1
  want6 "warm before race" 1 1
  old_stamp="$(cat "$SB6/cf-af3.o.stamp")"
  printf '// trigger pp probe\n' >> "$SB6/af3/src/shared.cuh"
  if STUB_RACE_ON_DRYRUN=1 run6; then
    echo "FAIL (Test 18): build succeeded despite mid-check dependency race" >&2; exit 1
  fi
  [ "$(cat "$SB6/cf-af3.o.stamp")" = "$old_stamp" ] || { echo "FAIL (Test 18): published refreshed stamp after race" >&2; exit 1; }
fi

# 19. --incremental safe dependency-list cache (dev/fastcc/dep_cache.py):
#     reuses recorded dependency lists without invoking nvcc -M on unchanged or touched-but-equal
#     files, while noticing a shadowing header in a quoted-include folder and a deleted header.
if [ -n "$GXX_REAL" ] && [ -f "$REPO_DIR/dev/fastcc/dep_cache.py" ] && command -v python3 >/dev/null 2>&1; then
  SB7="$TMP/sb7"
  unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH
  make_sandbox "$SB7"
  mkdir -p "$SB7/dev/fastcc" "$SB7/af3/src" "$SB7/ef2/src" "$SB7/cpp/af3/src" "$SB7/cpp/bioemu2/src" "$SB7/plm" "$SB7/fallback_inc"
  cp "$REPO_DIR/dev/fastcc/dep_cache.py" "$SB7/dev/fastcc/dep_cache.py"
  printf '#define SHADOW_VAL 1\n' > "$SB7/fallback_inc/shadow.h"
  printf '#define DEL_VAL 10\n' > "$SB7/af3/src/removable.h"
  printf '#include "shadow.h"\n#include "removable.h"\nint af3_v() { return SHADOW_VAL + DEL_VAL; }\n' > "$SB7/af3/src/af3.cu"
  printf '#include "shadow.h"\nint tu_v() { return SHADOW_VAL; }\n' > "$SB7/af3/src/tu_two.cu"
  touch "$SB7/af3/src/a.h" \
        "$SB7/ef2/src"/trioutin16{.h,_tu.cu} \
        "$SB7/ef2/src/a.inc" "$SB7/ef2/src/triin90.cuh" "$SB7/ef2/src/pair90.cuh" "$SB7/ef2/src/atomffn90.cuh" \
        "$SB7/cpp/a.h" "$SB7/cpp/af3/src/a.cuh" "$SB7/cpp/bioemu2/src/a.h" "$SB7/plm/a.cuh"
  cp "$SB1/bin/g++" "$SB7/bin/g++"
  cat > "$SB7/bin/nvcc" <<EOF
#!/usr/bin/env bash
set -eu
GXX="$GXX_REAL"
FALLBACK="$SB7/fallback_inc"
if [ "\${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
echo "NVCC_ARGS: \$*" >> "\$(dirname "\$0")/nvcc.log"
out="" src="" mf="" mt="" dep="" link=""
while [ \$# -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift ;;
    -c) src="\$2"; shift ;;
    -M) dep=1; src="\$2"; shift ;;
    -MF) mf="\$2"; shift ;;
    -MT) mt="\$2"; shift ;;
    *cf-af3.o) link="\$1" ;;
  esac
  shift
done
if [ -n "\$link" ]; then printf '#!/bin/sh\n' > "\$out"; chmod +x "\$out"; exit 0; fi
if [ -n "\$mf" ]; then
  "\$GXX" -std=c++17 -I"\$FALLBACK" -MM -x c++ -MT "\${mt:-\$out}" "\$src" > "\$mf"
fi
if [ -z "\$dep" ]; then
  "\$GXX" -std=c++17 -I"\$FALLBACK" -E -x c++ "\$src" > "\$out"
fi
EOF
  chmod +x "$SB7/bin/nvcc"
  run7() { : > "$SB7/bin/nvcc.log"; PATH="$SB7/bin:/usr/bin:/bin" bash "$SB7/build.sh" --archs=80 --incremental "$@" af3 >/dev/null 2>&1; }
  ncomp7() { grep -oE -- "-c [^ ]*$1 " "$SB7/bin/nvcc.log" | wc -l | tr -d ' '; }
  ndep7()  { grep -c ' -M ' "$SB7/bin/nvcc.log" || true; }
  want7() {
    local got="$(ncomp7 af3.cu)/$(ncomp7 tu_two.cu)/$(ndep7)"
    [ "$got" = "$2/$3/$4" ] || { echo "FAIL (Test 19): $1: af3/tu_two/-M = $got, wanted $2/$3/$4" >&2; exit 1; }
  }

  # Use an archived timestamp outside the recent-edit window.
  touch -t 202001010000 "$SB7/af3/src/removable.h"
  # 19a. Cold incremental build populates depcache.
  run7 || { echo "FAIL (Test 19): cold build failed" >&2; exit 1; }
  want7 "cold build" 1 1 2
  grep -q 'return 1 + 10;' "$SB7/cf-af3.o" || { echo "FAIL (Test 19): unexpected initial output" >&2; exit 1; }

  # 19b. Unchanged rebuild skips both -M and -c.
  run7 || exit 1
  want7 "unchanged no-op" 0 0 0

  # Restore a same-size header with changed contents and the original mtime.
  printf '#define DEL_VAL 11\n' > "$SB7/af3/src/removable.h"
  touch -t 202001010000 "$SB7/af3/src/removable.h"
  run7 || { echo "FAIL (Test 19): restored mtime blocked rebuild" >&2; exit 1; }
  want7 "changed bytes with restored mtime" 1 0 1
  grep -q 'return 1 + 11;' "$SB7/cf-af3.o" || exit 1
  printf '#define DEL_VAL 10\n' > "$SB7/af3/src/removable.h"
  run7 || exit 1

  # 19c. Touched-but-equal header (mtime bumped, identical bytes) skips both -M and -c.
  touch -d "+5 seconds" "$SB7/af3/src/removable.h"
  run7 || exit 1
  want7 "touched-but-equal mtime bump" 0 0 0
  printf '#define DEL_VAL 10\n' > "$SB7/af3/src/removable.h"
  run7 || exit 1
  want7 "rewritten identical bytes" 0 0 0

  # 19d. New header in quoted-include folder shadows fallback_inc/shadow.h -> must run -M and recompile!
  printf '#define SHADOW_VAL 2\n' > "$SB7/af3/src/shadow.h"
  run7 || exit 1
  want7 "new shadowing header in quoted-include folder" 1 1 2
  grep -q 'return 2 + 10;' "$SB7/cf-af3.o" || { echo "FAIL (Test 19): missed shadowed header value" >&2; exit 1; }
  run7 || exit 1
  want7 "unchanged after shadow" 0 0 0

  # 19e. Deleting the shadowing header reveals fallback_inc/shadow.h -> must run -M and recompile!
  rm "$SB7/af3/src/shadow.h"
  run7 || exit 1
  want7 "deleted shadowing header" 1 1 2
  grep -q 'return 1 + 10;' "$SB7/cf-af3.o" || { echo "FAIL (Test 19): missed fallback after deleting shadow" >&2; exit 1; }
  run7 || exit 1
  want7 "unchanged after delete fallback" 0 0 0

  # A quoted subpath can shadow a CPATH header inside an existing directory.
  mkdir -p "$SB7/af3/src/sub" "$SB7/inc/sub"
  export CPATH="$SB7/inc"
  printf '#define SHADOW_VAL 3\n' > "$SB7/inc/sub/value.h"
  printf '#include "sub/value.h"\nint tu_v() { return SHADOW_VAL; }\n' > "$SB7/af3/src/tu_two.cu"
  run7 || exit 1
  grep -q 'return 3;' "$SB7/cf-af3.tu_two.o" || exit 1
  run7 || exit 1
  want7 "unchanged nested include" 0 0 0
  printf '#define SHADOW_VAL 4\n' > "$SB7/af3/src/sub/value.h"
  run7 || exit 1
  want7 "nested quoted shadow" 0 1 1
  grep -q 'return 4;' "$SB7/cf-af3.tu_two.o" || exit 1
  run7 || exit 1
  want7 "unchanged after nested shadow" 0 0 0

  # Keep the same include spelling but resolve sub/ outside the CPATH root.
  rm "$SB7/af3/src/sub/value.h"
  mv "$SB7/inc/sub" "$SB7/generated"
  ln -s ../generated "$SB7/inc/sub"
  run7 || exit 1
  grep -q 'return 3;' "$SB7/cf-af3.tu_two.o" || exit 1
  run7 || exit 1
  want7 "unchanged symlinked fallback" 0 0 0
  printf '#define SHADOW_VAL 5\n' > "$SB7/af3/src/sub/value.h"
  run7 || exit 1
  want7 "nested quoted shadow of symlinked fallback" 0 1 1
  grep -q 'return 5;' "$SB7/cf-af3.tu_two.o" || exit 1
  run7 || exit 1
  want7 "unchanged after symlinked fallback shadow" 0 0 0

  # 19f. Deleting a required header (no fallback) must run -M and fail the build instead of reusing stale .o!
  rm "$SB7/af3/src/removable.h"
  if run7; then
    echo "FAIL (Test 19): reused stale object after deleting required header" >&2; exit 1
  fi
  [ "$(ndep7)" -ge 1 ] || { echo "FAIL (Test 19): did not fall back to -M on deleted header" >&2; exit 1; }
  unset CPATH
fi

# 20. build.sh --incremental: a short compile of a kernel part that fails twice, with the same inputs, is remembered
#     (listed_shard: <object>.shortfail.once after the first failure, <object>.shortfail after the second). With a record,
#     unchanged inputs of the short form (a fresh nvcc -M) and a full-way object whose stamp holds, the short compile is
#     not tried, nothing is compiled, and the line of a full compile is printed with a second one. Anything else tries
#     the short compile.
if [ -n "$GXX_REAL" ] && [ -f "$REPO_DIR/dev/fastcc/dep_cache.py" ] && command -v python3 >/dev/null 2>&1; then
  SB9="$TMP/sb9"
  unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH
  make_sandbox "$SB9"
  mkdir -p "$SB9/dev/fastcc" "$SB9/af3/src/kshard_forms" "$SB9/ef2/src" "$SB9/cpp/af3/src" "$SB9/cpp/bioemu2/src" "$SB9/plm"
  cp "$REPO_DIR/dev/fastcc/dep_cache.py" "$SB9/dev/fastcc/dep_cache.py"
  # (a host_cut.py that copies: the short form's sources are the copy's, as in the repository)
  cat > "$SB9/dev/host_cut.py" <<'PY9'
import filecmp, os, shutil, sys
a = [x for x in sys.argv[1:] if not x.startswith('--')]
src, dst = a[0], a[1]
for d, _, fs in os.walk(os.path.join(src, 'af3', 'src')):
    out = os.path.join(dst, os.path.relpath(d, src)); os.makedirs(out, exist_ok=True)
    for f in fs:
        s, t = os.path.join(d, f), os.path.join(out, f)
        if not (os.path.exists(t) and filecmp.cmp(s, t, shallow=False)):
            shutil.copyfile(s, t)
PY9
  printf 'int af3_v() { return 1; }\n' > "$SB9/af3/src/af3.cu"
  printf '#define PART 7\n' > "$SB9/af3/src/part.h"
  printf '#include "part.h"\n#if LF_KSHARD_EXPLICIT\n#include "kshard_forms/7.inc"\n#endif\nint part7() { return PART; }\n' > "$SB9/af3/src/kshard7_tu.cu"
  printf '#include "part.h"\n#if LF_KSHARD_EXPLICIT\n#include "kshard_forms/2.inc"\n#endif\nint part2() { return PART; }\n' > "$SB9/af3/src/kshard2_tu.cu"
  bad7()  { printf 'int form7_a;\n%s\nBADFORM\n' "${1:-// the list of part 7}" > "$SB9/af3/src/kshard_forms/7.inc"; }
  good7() { printf 'int form7_a;\n// the list of part 7\n' > "$SB9/af3/src/kshard_forms/7.inc"; }
  # (the wide layout compiles parts 1 to 6 in halves: a bad entry in half 1 alone)
  bad2()  { printf '#if LF_KSHARD_HALF == 1\nint form2_a;\nBADFORM\n#else\nint form2_b;\n#endif\n' > "$SB9/af3/src/kshard_forms/2.inc"; }
  good2() { printf '#if LF_KSHARD_HALF == 1\nint form2_a;\n#else\nint form2_b;\n#endif\n' > "$SB9/af3/src/kshard_forms/2.inc"; }
  bad7; good2
  touch "$SB9/af3/src/a.h" "$SB9/af3/src/a.cuh" \
        "$SB9/ef2/src"/trioutin16{.h,_tu.cu} \
        "$SB9/ef2/src/a.inc" "$SB9/ef2/src/triin90.cuh" "$SB9/ef2/src/pair90.cuh" "$SB9/ef2/src/atomffn90.cuh" \
        "$SB9/cpp/a.h" "$SB9/cpp/af3/src/a.cuh" "$SB9/cpp/bioemu2/src/a.h" "$SB9/plm/a.cuh"
  cp "$SB1/bin/g++" "$SB9/bin/g++"
  # (nvcc: g++ -E with the definitions; a unit whose text holds BADFORM does not compile; NVCC9_FAIL_FULL fails the full form;
  #  a file bin/fail.short.once fails one compile of a short form and is gone)
  cat > "$SB9/bin/nvcc" <<NVCC9
#!/usr/bin/env bash
set -eu
GXX="$GXX_REAL"
if [ "\${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
echo "NVCC_ARGS: \$*" >> "\$(dirname "\$0")/nvcc.log"
out="" src="" mf="" mt="" dep="" link="" defs=()
while [ \$# -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift ;;
    -c) src="\$2"; shift ;;
    -M) dep=1; src="\$2"; shift ;;
    -MF) mf="\$2"; shift ;;
    -MT) mt="\$2"; shift ;;
    -D*) defs+=("\$1") ;;
    *cf-af3.o) link="\$1" ;;
  esac
  shift
done
if [ -n "\$link" ]; then printf '#!/bin/sh\n' > "\$out"; chmod +x "\$out"; exit 0; fi
if [ -n "\$mf" ]; then
  "\$GXX" -std=c++17 \${defs[@]+"\${defs[@]}"} -MM -x c++ -MT "\${mt:-\$out}" "\$src" > "\$mf"
fi
if [ -z "\$dep" ]; then
  case " \${defs[*]-} " in
    *" -DLF_KSHARD_EXPLICIT=0 "*) [ -z "\${NVCC9_FAIL_FULL:-}" ] || exit 1 ;;
    *" -DLF_KSHARD_EXPLICIT=1 "*) once="\$(dirname "\$0")/fail.short.once"; if [ -f "\$once" ]; then rm -f "\$once"; exit 1; fi ;;
  esac
  "\$GXX" -std=c++17 \${defs[@]+"\${defs[@]}"} -E -P -x c++ "\$src" > "\$out"
  if grep -q BADFORM "\$out"; then rm -f "\$out"; exit 1; fi
fi
NVCC9
  chmod +x "$SB9/bin/nvcc"
  LINE9='af3 kshard7: short compile failed, compiled the full way (dev/gen_kshard_forms.py updates the list)'
  run9() { : > "$SB9/bin/nvcc.log"; PATH="$SB9/bin:/usr/bin:/bin" LF_BUILD_WIDE="${WIDE9:-0}" bash "$SB9/build.sh" --archs=80 --incremental "$@" af3 > "$SB9/out" 2>&1; }
  # (compiles of a part: the short form, the full form; and its nvcc -M runs)
  nshort9() { grep -E -- "-c [^ ]*/kshard$1_tu.cu " "$SB9/bin/nvcc.log" | grep -c -- '-DLF_KSHARD_EXPLICIT=1' || true; }
  nfull9()  { grep -E -- "-c [^ ]*/kshard$1_tu.cu " "$SB9/bin/nvcc.log" | grep -c -- '-DLF_KSHARD_EXPLICIT=0' || true; }
  ndep9()   { grep -cE -- " -M [^ ]*/kshard$1_tu.cu " "$SB9/bin/nvcc.log" || true; }
  fail9() { echo "FAIL (Test 20): $1" >&2; cat "$SB9/out" >&2; exit 1; }
  # (the line of a full compile, whole and unchanged; and the line that follows it when the earlier object is kept)
  said9() { grep -c "^$LINE9\$" "$SB9/out" || true; }
  kept9() { grep -c "^${LINE9%%: *}: the earlier full-way object is kept, the short inputs are unchanged\$" "$SB9/out" || true; }
  REC9="$SB9/cf-af3.kshard7_tu.o.shortfail"
  # want9 WHAT SHORT FULL STATE: compiles of the part, and what is left beside the object (none, note, record).
  # A short compile that failed and a full way: the line once. Kept: nothing compiled, the line and the second line.
  want9() {
    local p="${PART9:-7}" got st=none
    got="$(nshort9 "$p")/$(nfull9 "$p")"
    [ "$got" = "$2/$3" ] || fail9 "$1: part $p compiled short/full = $got, wanted $2/$3"
    [ ! -e "$REC9.once" ] || st=note
    [ ! -e "$REC9" ] || { [ "$st" = none ] && st=record || st=both; }
    [ "$st" = "$4" ] || fail9 "$1: beside the object: $st, wanted $4"
    [ ! -e "$REC9.depcache" ] || fail9 "$1: a dependency cache of the short form"
  }
  kept() {
    want9 "$1" 0 0 record
    [ "$(said9)" = 1 ] && [ "$(kept9)" = 1 ] || fail9 "$1: the two lines of a kept object: $(said9), $(kept9)"
    [ "$(ndep9 "${PART9:-7}")" -ge 1 ] || fail9 "$1: no fresh nvcc -M of the short form"
  }
  tried() {
    want9 "$1" "${3:-1}" "${4:-1}" "$2"
    [ "$(said9)" = 1 ] && [ "$(kept9)" = 0 ] || fail9 "$1: the line of a full compile: $(said9), second line $(kept9)"
  }

  # 20a. A bad list. The first failure is a note; the same failure in the next invocation is the record.
  run9 || fail9 "build with a bad list failed"
  tried "bad list, invocation 1" note
  run9 || fail9 "invocation 2 with a bad list failed"
  tried "bad list, invocation 2" record
  # 20b. From the third on: nothing compiled, both lines (in build.log too), the same object.
  for n in 3 4; do
    sum9="$(sha256sum < "$SB9/cf-af3.kshard7_tu.o")"
    run9 || fail9 "invocation $n with a bad list failed"
    kept "bad list, invocation $n"
    grep -q "^$LINE9\$" "$SB9/build.log" && grep -q "^af3 kshard7: the earlier full-way object is kept" "$SB9/build.log" ||
      fail9 "invocation $n: the two lines are not in build.log"
    [ "$(sha256sum < "$SB9/cf-af3.kshard7_tu.o")" = "$sum9" ] || fail9 "invocation $n rewrote the object"
  done
  # 20c. The list repaired: the short compile returns, once, without a line; no record, no note. Then a plain no-op.
  good7
  run9 || exit 1
  want9 "list repaired" 1 0 none
  [ "$(said9)" = 0 ] || fail9 "list repaired: a line"
  run9 || exit 1
  want9 "no-op after the repair" 0 0 none
  [ "$(said9)" = 0 ] || fail9 "no-op after the repair: a line"
  # 20d. A failure that is gone at the next invocation (good lists): a note, then the short way again and nothing left.
  rm "$SB9/cf-af3.kshard7_tu.o.stamp"; : > "$SB9/bin/fail.short.once"
  run9 || exit 1
  tried "one failure of the compiler" note
  run9 || exit 1
  want9 "after one failure of the compiler" 1 0 none
  [ "$(said9)" = 0 ] || fail9 "after one failure of the compiler: a line"
  run9 || exit 1
  want9 "no-op after one failure of the compiler" 0 0 none

  # 20e. From a record in use, each of these tries the short compile again.
  rec9() { bad7; run9 || exit 1; run9 || exit 1; run9 || exit 1; kept "a record to start from ($1)"; }
  rec9 define
  run9 --define=LF_T20=1 || exit 1
  tried "a definition added" note
  rec9 "list comment"                      # (the definition is gone again: other inputs, a first failure once more)
  bad7 '// the list of part 7, still bad'
  run9 || exit 1
  tried "a comment in the bad list" note
  run9 || exit 1
  tried "the edited bad list, again" record
  run9 || exit 1
  kept "the edited bad list, a third time"
  rec9 source
  printf '#define PART 8\n' > "$SB9/af3/src/part.h"
  run9 || exit 1
  tried "an included source edited" note
  grep -q 'return 8;' "$SB9/cf-af3.kshard7_tu.o" || fail9 "stale object after a source edit"
  rec9 garbage
  echo 'not a record' > "$REC9"
  run9 || exit 1
  tried "a record of garbage" note
  echo 'not a note' > "$REC9.once"         # (and a note of garbage: the first failure once more)
  run9 || exit 1
  tried "a note of garbage" note
  rec9 truncated
  : > "$REC9"
  run9 || exit 1
  tried "an empty record" note
  rec9 "stray note"
  echo 'not a note' > "$REC9.once"         # (beside a record in use a note says nothing)
  run9 || exit 1
  [ "$(nshort9 7)/$(nfull9 7)" = 0/0 ] && [ "$(kept9)" = 1 ] || fail9 "a stray note beside a record"
  rm "$REC9.once"
  rec9 stamp                               # (the same inputs fail again: the record stays)
  rm "$SB9/cf-af3.kshard7_tu.o.stamp"
  run9 || exit 1
  tried "the full-way stamp deleted" record
  run9 || exit 1
  kept "after the full-way stamp was deleted"
  rm "$SB9/cf-af3.kshard7_tu.o"
  run9 || exit 1
  tried "the full-way object deleted" record
  run9 || exit 1
  kept "after the full-way object was deleted"
  echo '// other bytes' >> "$SB9/cf-af3.kshard7_tu.o"
  run9 || exit 1
  tried "the full-way object changed" record
  # 20f. A full compile that fails leaves no note and no record, and the next build tries the short compile.
  rec9 "failed full"
  printf '#define PART 9\n' > "$SB9/af3/src/part.h"
  if NVCC9_FAIL_FULL=1 run9; then fail9 "a failed full compile passed"; fi
  want9 "the full compile fails" 1 1 none
  run9 || exit 1
  tried "after the failed full compile" note
  grep -q 'return 9;' "$SB9/cf-af3.kshard7_tu.o" || fail9 "stale object after a failed full compile"
  # 20g. Without --incremental the record is neither read nor written: the short compile is tried.
  rec9 "default build"
  : > "$SB9/bin/nvcc.log"
  PATH="$SB9/bin:/usr/bin:/bin" LF_BUILD_WIDE=0 bash "$SB9/build.sh" --archs=80 af3 > "$SB9/out" 2>&1 || fail9 "default build failed"
  tried "a default build beside a record" record
  run9 || exit 1
  tried "incremental after a default build" record
  # 20h. One failure is enough with shortfail_strikes=1.
  sed 's/^  shortfail_strikes=2 /  shortfail_strikes=1 /' "$TMP/clean_build.sh" > "$SB9/build.sh"
  grep -q '^  shortfail_strikes=1 ' "$SB9/build.sh" || fail9 "shortfail_strikes is not where the test expects it"
  bad7 '// the list of part 7, bad, for one failure'
  run9 || exit 1
  tried "one failure, shortfail_strikes=1" record
  run9 || exit 1
  kept "the invocation after it, shortfail_strikes=1"
  cp "$TMP/clean_build.sh" "$SB9/build.sh"

  # 20i. The wide layout's halves: a bad entry in half 1 of part 2. The part is compiled the full way once; the second
  #      failure of the half finds that object up to date; afterwards neither the half nor the part is compiled.
  good7; bad2
  WIDE9=1; PART9=2
  LINE9='af3 kshard2: short compile failed, compiled the full way (dev/gen_kshard_forms.py updates the list)'
  REC9="$SB9/cf-af3.kshard2_tu.h1.o.shortfail"
  H2REC9="$SB9/cf-af3.kshard2_tu.h2.o.shortfail"
  run9 || fail9 "wide build with a bad list failed"
  tried "halves, invocation 1" note 2 1
  run9 || exit 1
  tried "halves, invocation 2" record 1 0
  for n in 3 4; do run9 || exit 1; kept "halves, invocation $n"; done
  [ ! -e "$H2REC9" ] && [ ! -e "$H2REC9.once" ] || fail9 "halves: a note or record of the half that compiles"
  # (both halves bad: a note, then a record, for each; the two lines once a part; the full way once more when its stamp goes)
  badboth2() { printf '#if LF_KSHARD_HALF == 1\nint form2_a;\nBADFORM\n#else\nint form2_b;\nBADFORM\n#endif\n' > "$SB9/af3/src/kshard_forms/2.inc"; }
  badboth2
  run9 || exit 1
  tried "both halves, invocation 1" note 2 0
  [ -s "$H2REC9.once" ] && [ ! -e "$H2REC9" ] || fail9 "both halves, invocation 1: the second half's note"
  run9 || exit 1
  tried "both halves, invocation 2" record 2 0
  [ -s "$H2REC9" ] && [ ! -e "$H2REC9.once" ] || fail9 "both halves, invocation 2: the second half's record"
  run9 || exit 1
  kept "both halves, invocation 3"
  rm "$SB9/cf-af3.kshard2_tu.o.stamp"
  run9 || exit 1
  tried "both halves, the full-way stamp deleted" record 2 1
  [ -s "$H2REC9" ] || fail9 "both halves, the full-way stamp deleted: the second half's record"
  run9 || exit 1
  kept "both halves, after the full-way stamp was deleted"
  echo 'not a record' > "$H2REC9"          # (one half starts again; the other keeps its record, and the part one line)
  run9 || exit 1
  want9 "both halves, one record of garbage" 1 0 record
  [ "$(said9)" = 1 ] && [ -s "$H2REC9.once" ] && [ ! -e "$H2REC9" ] || fail9 "both halves, one record of garbage: the line, or the second half's note"
  run9 || exit 1
  [ "$(nshort9 2)/$(nfull9 2)" = 1/0 ] && [ "$(said9)" = 1 ] && [ -s "$H2REC9" ] || fail9 "both halves, the second half's second failure"
  run9 || exit 1
  kept "both halves, both records again"
  good2                                    # (both halves include the list: both are compiled the short way again)
  run9 || exit 1
  want9 "halves, list repaired" 2 0 none
  [ "$(said9)" = 0 ] && [ ! -e "$H2REC9" ] && [ ! -e "$H2REC9.once" ] || fail9 "halves, list repaired: a line, note or record"
  run9 || exit 1
  want9 "halves, no-op after the repair" 0 0 none
  unset WIDE9 PART9
fi

echo "PASS test_build_sh"
