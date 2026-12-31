#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [plm] [af2] [ef2] [bioemu2] [rfd4p] [msap] [mfold]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# The featurisers (cpp/featurise: host C++, a job JSON in and each port's input out, and the weight fetcher) are
# built first and always. Each port is compiled for CUDA device zero (sm_75 a T4, sm_89 an L4, sm_80 an
# A100), in parallel, each to a temporary file moved into place only when whole, so cf-<port> is either absent or a
# finished binary. A port already built for this card from these sources is left alone. While a build runs,
# build.pid beside this script holds its pid (and /tmp/localfold-cuda-build, for LocalFold's Colab worker, which waits
# on it); the log is build.log there.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where to look for CUPTI headers and the static runtime (default: nvcc on PATH)
# A TEST build only: --define=NAME[=VALUE] (repeatable) compiles the ports with -DNAME[=VALUE] - the shared-scratch
# proof (af3/src/common.cuh, LF_SCRATCH_PROOF; dev/scratch_proof.py), never a shipped binary's.
# --jobs=N replaces the automatic CPU and memory budget with a fixed limit for the whole build.
# --incremental keeps CUDA objects for local edits. Recheck includes and relink on every invocation.
# --uncompressed stores each unit's device code uncompressed (nvcc --compress-mode=none, CUDA 12.8 or newer): a binary
# about 2.4 times the size (af3 for one H100: 126 -> 296 MB), but no fatbin to unpack at each unit's first launch -
# 0.06-0.15 s a process on an H100 at 200-1,000 tokens, same kernels and bytes. For a server with a local disk; off by default.
# Keep the toolchain and build environment fixed. Use a fresh build after changing system headers,
# conditional header availability or compilers. Do not edit sources or run two builds concurrently.
# Rebuilding after an edit takes much less than the first build (dev/README.md, "Building quickly"):
#   one checkout:                bash build.sh af3 --incremental       every time, from the first build on
#   copied trees, flag sweeps:   source dev/fastcc/setup.sh <cache>    once in a clean shell, then bash build.sh af3
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# cpp/ is the submodule sokrypton/colabfold-cpp: a clone without --recursive (or a tarball made without
# git ls-files --recurse-submodules) has it empty
[ -f "$here/cpp/featurise/featurise.cpp" ] || { echo "cpp/ is empty: run  git submodule update --init  (it is sokrypton/colabfold-cpp)" >&2; exit 1; }
archs=""; rpath_dir=""; cuda_home=""; ports=(); defines=(); incremental=""; uncompressed=""; jobs_override=""
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --rpath=?*) rpath_dir="${a#--rpath=}" ;;
    --cuda-home=?*) cuda_home="${a#--cuda-home=}" ;;
    --define=?*) defines+=("-D${a#--define=}") ;;
    --jobs=*)
      jobs_override="${a#--jobs=}"
      [[ $jobs_override =~ ^[1-9][0-9]{0,8}$ ]] || { echo "--jobs=N needs a positive integer" >&2; exit 1; } ;;
    --incremental) incremental=1 ;;
    --uncompressed) uncompressed=1 ;;
    --*) echo "unknown flag $a (--archs=\"<cc> ...\", --rpath=<dir>, --cuda-home=<dir>, --define=NAME[=VALUE], --incremental, --uncompressed, --jobs=N)" >&2; exit 1 ;;
    *) ports+=("$a") ;;
  esac
done
# (a port named twice is built once: two builds of one port at a time would share their objects)
named=(${ports[@]+"${ports[@]}"}); ports=()
for a in ${named[@]+"${named[@]}"}; do case " ${ports[*]-} " in *" $a "*) ;; *) ports+=("$a") ;; esac; done
arch_list=()
if [ -n "$archs" ]; then
  read -r -a arch_list <<< "${archs//$'\n'/ }"
  [ ${#arch_list[@]} -gt 0 ] || { echo "--archs= takes compute capabilities like \"75 80 90\", not '$archs'" >&2; exit 1; }
  for a in "${arch_list[@]}"; do
    case "${a%a}" in *[!0-9]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
  done
fi
[ ${#ports[@]} -gt 0 ] || ports=(af3 af2 ef2)
outputs=("$here"/cpp/featurise/{featurise,standalone.o} "$here"/cpp/rfd4p/featurise/{rfd4p-featurise,featurise.o,assign-probe,superpose-probe})
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|plm|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, plm, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
  [ "$port" = featurise ] || outputs+=("$here/cf-$port")
done
# A directory passes -x on a warm build and takes the .building file inside it on a cold one.
for dest in "${outputs[@]}"; do
  [ ! -d "$dest" ] || { echo "build output is a directory: $dest" >&2; exit 1; }
done
nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
nvcc_real="${nvcc_bin:+$(readlink -f "$nvcc_bin")}"
roots=("$cuda_home" "${nvcc_real:+$(dirname "$(dirname "$nvcc_real")")}" "${nvcc_bin:+$(dirname "$(dirname "$nvcc_bin")")}")
# nvidia-smi can list an entirely different card first. Only on machines with
# several compute capabilities ask the CUDA driver, which knows the visibility
# mask, UUIDs, MIG instances and device order. Never initialise CUDA for --archs.
device_zero_cc() (
  d="$(mktemp -d "$here/.cuda-device.XXXXXXXX")" || exit 1
  trap 'rm -f -- "$d/probe"; rmdir -- "$d"' EXIT
  inc=()
  machine="$(uname -m)"
  subs=(include "targets/$machine-linux/include")
  [ "$machine" != aarch64 ] || subs+=("targets/sbsa-linux/include")
  for root in "${roots[@]}"; do
    [ -n "$root" ] || continue
    for sub in "${subs[@]}"; do
      if [ -f "$root/$sub/cuda.h" ]; then inc=(-I"$root/$sub"); break 2; fi
    done
  done
  g++ -std=c++17 ${inc[@]+"${inc[@]}"} "$here/dev/cuda_device0.cpp" -ldl -o "$d/probe" && "$d/probe"
)
cc=""
if [ ${#arch_list[@]} -eq 0 ] && [ "${ports[*]}" != featurise ]; then
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '[:blank:]\r' | sort -u)" || caps=""
  if [[ "$caps" =~ ^([0-9]+)\.([0-9])$ ]]; then
    cc="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
  elif [ -n "$caps" ]; then
    if ! cc="$(device_zero_cc)" || ! [[ "$cc" =~ ^[0-9]{2,}$ ]]; then
      echo 'cannot determine CUDA device zero on a mixed host. Choose targets with --archs="89 90", for example.' >&2
      exit 1
    fi
  fi
fi
arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a   # (a B200: the arch-specific target, which carries the tcgen05 kernels)
[ "$cc" = 120 ] && arch=sm_120a   # (an RTX 50 or RTX PRO Blackwell: the MXFP8 kernels, af3/src/mx8diff12_tu.cu)
[ "$cc" = 121 ] && arch=sm_121a   # (DGX Spark GB10 Blackwell: MXFP8 / sm_121a kernels)
[ "$cc" = 90 ] && arch=sm_90a     # (an H100/H200: the arch-specific target, which carries the wgmma kernels - ef2/src/triin90.cuh)
archflags="-arch=$arch"
# (an arch-specific target alone: -arch=sm_90a / sm_100a also runs the device front end a second time for plain compute_90 /
# compute_100 PTX - a newer card's JIT fallback, with every wgmma / tcgen05 kernel compiled out, which a build for this card
# never runs. On the Hopper merge of WARP that second pass was 720 s of the build's hour; nvcc --time, CUDA 12.8)
case "$arch" in *a) archflags="-gencode arch=compute_${arch#sm_},code=$arch" ;; esac
if [ ${#arch_list[@]} -gt 0 ]; then           # every listed card's SASS, and the newest's PTX for a card newer still
  # (90 as sm_90a: the wgmma kernels, and 100 as sm_100a: the B200's tcgen05 kernels, as a build on the card itself
  # takes them - a plain sm_100 compiled every __CUDA_ARCH_FEAT_SM100_ALL body out, and flash_tc5's probe sent a B200 to
  # the generic kernels; the PTX for newer cards below stays plain compute_<last>, which an arch-specific kernel is
  # never launched from)
  # (--threads 0 compiles the architectures in parallel; the LINK goes without it, because CUDA 13.0's parallel device
  # link of more than one object loses its own temp file: "nvlink fatal: Could not read file ..._dlink.reg.c")
  archflags="--threads 0"; arch_names=()
  for a in "${arch_list[@]}"; do
    t=$a; [ "$a" = 90 ] && t=90a; [ "$a" = 100 ] && t=100a; [ "$a" = 120 ] && t=120a; [ "$a" = 121 ] && t=121a
    archflags+=" -gencode arch=compute_$t,code=sm_$t"
    arch_names+=("sm_$a")
  done
  last_ptx="${arch_list[${#arch_list[@]}-1]%a}"
  archflags+=" -gencode arch=compute_${last_ptx},code=compute_${last_ptx}"
  arch="$(IFS=,; echo "${arch_names[*]}")"; cc="multi"
fi
# Native sm_90a emits only sm_90a SASS (skipping duplicate compute_90 PTX pass; use --archs=... for portable PTX).
if [ "$arch" = sm_90a ] && [ ${#arch_list[@]} -eq 0 ]; then
  archflags="-gencode arch=compute_90a,code=sm_90a"
fi
# Omit a family only when none of the requested images can use it. Extra
# nvcc options can add targets beyond archflags, so keep all units then.
omit_h90_attn=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_90* && "$archflags" != *compute_90* ]]; then
  omit_h90_attn=1
fi
# Splitting a large driver produces small device images that fatbinary can leave uncompressed.
# Keep the toolkit's native format. archflags also enters the executable and object stamps.
if [ -n "$uncompressed" ]; then
  archflags+=" --compress-mode=none"
else
  archflags+=" -Xfatbin=-compress-all"
fi
rpath=(); [ -z "$rpath_dir" ] || rpath=(-Xlinker -rpath -Xlinker "$rpath_dir")
# CUPTI's header (af3/src/profile.cuh; the library itself is loaded only for --profile): NVIDIA's runfile and .deb
# toolkits put it in <cuda>/extras/CUPTI/include, which nvcc does not search; a conda toolkit has it in include/.
cupti=()
# Keep nvcc's optimiser in one piece by using its default. Driver --split-compile 0 can give
# different code on different machines. Explicit --split-compile 1 also reaches ptxas in CUDA 13.0
# and overrides the assembler's own --split-compile=0 below.
# ptxas on its own threads: the same SASS, kernel for kernel - 332 MB
# of sm_90a PTX in 2,847 kernels took 560 s on one thread and 112 s on 30 (CUDA 12.8). ptxas is asked, since 12.6's lacks it
# (its help read whole: `| grep -q` closes the pipe on it, which pipefail reads as no)
ptx_threads=(-Xptxas --split-compile=0)
gstub=()
ptxsplit=(); [ -n "$nvcc_bin" ] && [[ "$("$(dirname "$nvcc_bin")/ptxas" --help 2>&1)" == *--split-compile* ]] && ptxsplit=("${ptx_threads[@]}")
for root in "${roots[@]}"; do
  [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ] && { cupti=(-I"$(cd "$root/extras/CUPTI/include" && pwd -P)"); break; }
done
# Direct host linking for non-RDC builds: every TU in build.sh is compiled with plain -c (not -dc / -rdc=true),
# so each .o already carries its own final .nv_fatbin. Calling nvcc as the final linker still runs nvlink over all
# objects only to emit an empty _dlink.cubin (taking minutes on multi-TU builds like cf-af3). When libcudart_static.a
# is located under the selected CUDA toolkit and no NVCC compiler/flag override is active, link directly with g++;
# otherwise fall back to nvcc.
cuda_link_libs=()
# An explicit --cuda-home still identifies the linked runtime without nvcc on PATH.
if [ -n "$nvcc_bin$cuda_home" ] && [ -z "${NVCC_CCBIN+x}" ] \
   && [ -z "${NVCC_PREPEND_FLAGS-}" ] && [ -z "${NVCC_APPEND_FLAGS-}" ]; then
  arch_dir="$(uname -m)-linux"
  for root in "${roots[@]}"; do
    [ -n "$root" ] || continue
    subs=("lib64" "targets/$arch_dir/lib"); [ "$(uname -m)" != aarch64 ] || subs+=("targets/sbsa-linux/lib")
    for sub in "${subs[@]}" "lib"; do
      if [ -f "$root/$sub/libcudart_static.a" ]; then
        cuda_link_libs=(-L"$(cd "$root/$sub" && pwd -P)")
        break 2
      fi
    done
  done
  if [ ${#cuda_link_libs[@]} -eq 0 ] && [[ "$nvcc_real" == /usr/bin/* ]] \
     && [ -f "/usr/lib/$(uname -m)-linux-gnu/libcudart_static.a" ]; then
    cuda_link_libs=(-L"/usr/lib/$(uname -m)-linux-gnu")
  fi
fi
command -v g++ >/dev/null || { echo "g++ not found: install a C++17 compiler (g++ 9 or newer)" >&2; exit 1; }
missing_nvcc() {
  echo "nvcc not found: install the CUDA toolkit (12.x or 13.x, with cuBLAS) and put its bin/ on PATH" >&2
  exit 1
}
# Fail before starting the host compilers when a port must be built. A stamped
# executable may still be usable without nvcc: check its full stamp below.
if [ -n "$cc" ] && [ -z "$nvcc_bin" ]; then
  for port in "${ports[@]}"; do
    [ "$port" = featurise ] && continue
    [ -z "$incremental" ] && [ -x "$here/cf-$port" ] && [ -s "$here/cf-$port.arch" ] || missing_nvcc
  done
fi
# (beside the script, not in /tmp: under fixed names there, a log left by one user of a shared machine could not be
# written by the next, and two checkouts building at once shared one log)
marker="$here/build.pid" log="$here/build.log"
job_dir="$(mktemp -d "$here/.jobs.XXXXXXXX")" || exit 1
kcut="" kcut_done=""      # (the copy of the sources the kernel parts are compiled from)
echo $$ > "$marker"
# (LocalFold's Colab worker still waits on the old name; best effort, and another user's file there is left alone)
oldmarker=/tmp/localfold-cuda-build
[ -L "$oldmarker" ] || { echo $$ > "$oldmarker"; } 2>/dev/null || true
# CPU and RAM budget shared by every port in this invocation. Read memory once, before starting any
# compilers. Keep the smallest headroom of the host and all visible memory cgroups, in MiB.
build_memory_mib() {
  local proc="$1" key value unit subs path root mount rest dir upper current limit used left
  local available=1073741824  # No readable memory limit: use the CPU bound alone.
  if [ -r "$proc/meminfo" ]; then
    while read -r key value unit; do
      if [ "$key" = MemAvailable: ] && [[ $value =~ ^[0-9]+$ ]]; then available=$((value / 1024)); break; fi
    done < "$proc/meminfo"
  fi
  if [ -r "$proc/self/cgroup" ] && [ -r "$proc/self/mountinfo" ]; then
    while IFS=: read -r _ subs path; do
      case ",$subs," in
        ,,) upper=memory.max; current=memory.current ;;
        *,memory,*) upper=memory.limit_in_bytes; current=memory.usage_in_bytes ;;
        *) continue ;;
      esac
      while read -r _ _ _ root mount rest; do
        if [ -z "$subs" ]; then
          [[ $rest == *" - cgroup2 "* ]] || continue
        else
          [[ $rest == *" - cgroup "* && ,${rest##* }, == *,memory,* ]] || continue
        fi
        printf -v mount '%b' "$mount"
        printf -v root '%b' "$root"
        # The mount can expose just one subtree. A cgroup namespace can also report "/" here.
        dir="$mount"
        if [[ $path == "${root%/}/"* && $path != *"/../"* ]]; then dir="$mount/${path#"${root%/}/"}"; fi
        dir="${dir%/}"
        while :; do
          if [ -r "$dir/$upper" ] && [ -r "$dir/$current" ] &&
              read -r limit < "$dir/$upper" && read -r used < "$dir/$current" &&
              [[ $limit =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]]; then
            left=$((limit > used ? (limit - used) / 1048576 : 0))
            if ((left < available)); then available=$left; fi
          fi
          [ "$dir" != "$mount" ] || break
          dir="${dir%/*}"
        done
      done < "$proc/self/mountinfo"
    done < "$proc/self/cgroup"
  fi
  printf '%s\n' "$available"
}

# One launcher per port waits here, before forking the next compiler. Only admission needs a lock.
# Completions never wait on it. A killed worker's ticket is reclaimed by its PID on the next pass.
start_build_job() {
  local mib="$1" ticket pid used count
  shift
  {
    flock -x 9 || return 1
    while [ -d "$job_dir" ]; do
      used=0; count=0
      for ticket in "$job_dir"/*.*; do
        [ -f "$ticket" ] || continue
        pid="${ticket##*/}"; pid="${pid%%.*}"
        if ! kill -0 "$pid" 2>/dev/null; then rm -f -- "$ticket"; continue; fi
        used=$((used + ${ticket##*.})); count=$((count + 1))
      done
      # One oversized job must still be able to make progress.
      if ((count == 0 || (count < job_limit && used + mib <= job_mib))); then
        ( exec 9>&-
          worker_ticket="$job_dir/$BASHPID.$mib"
          trap 'rm -f -- "$worker_ticket"' EXIT
          "$@" ) &
        build_pid=$!
        : > "$job_dir/$build_pid.$mib" || { wait "$build_pid"; return 1; }
        return 0
      fi
      sleep 0.1 || return 1
    done
    return 1
  } 9>"$job_dir/start"
}
run_build_job() {
  start_build_job "$@" && wait "$build_pid"
}

trap 'rm -rf -- "$job_dir"; rm -f "$marker"; [ "$(cat "$oldmarker" 2>/dev/null)" != $$ ] || rm -f "$oldmarker" 2>/dev/null || true' EXIT
if [ -n "$jobs_override" ]; then
  job_limit="$jobs_override"; job_mib=1073741824
else
  job_limit="$(nproc 2>/dev/null || echo 2)"
  [[ $job_limit =~ ^[1-9][0-9]*$ ]] || job_limit=1
  job_mib="$(build_memory_mib /proc)" || exit 1
fi
: > "$log"
pids=()
# every file a port's sources reach through #include "...", followed header by header (a quoted include is resolved
# beside the file that names it; one that resolves nowhere is a toolkit header and left out), one sorted path a line:
# the stamps below hash these too, so a header another port's kernel pulls in (af3 including one of ef2/src's, say)
# rebuilds that port without being named in the lists below by hand
includes() {
  local -A seen=(); local todo=() batch=() dir base f inc p
  for f in "$@"; do [ -f "$f" ] && todo+=("$f"); done
  while [ ${#todo[@]} -gt 0 ]; do
    # Quoted includes from the same directory resolve against the same base.
    # Resolve that directory once and give sed a bounded batch of siblings.
    dir="${todo[-1]%/*}"; batch=()
    base="$(readlink -f "${dir:-/}")" || base="$dir"
    while [ ${#todo[@]} -gt 0 ] && [ "${todo[-1]%/*}" = "$dir" ] && [ ${#batch[@]} -lt 64 ]; do
      f="${todo[-1]}"; unset 'todo[-1]'
      f="${base%/}/${f##*/}"
      [ -z "${seen[$f]+x}" ] || continue
      seen[$f]=1; batch+=("$f")
    done
    [ ${#batch[@]} -gt 0 ] || continue
    while IFS= read -r inc || [ -n "$inc" ]; do
      p="$base/$inc"; [ -f "$p" ] && todo+=("$p")
    done < <(sed -n 's/^\xef\xbb\xbf//; s/^[[:space:]]*#[[:space:]]*include[[:space:]]*"\([^"]*\)".*/\1/p' "${batch[@]}")
  done
  printf '%s\n' "${!seen[@]}" | sort
}
# the featurisers: ONE binary (cpp/featurise/featurise.cpp) linked as each tool's name (-ldl: zstd.h dlopens the
# decompressor, and before glibc 2.34 - the wheel's manylinux_2_28 - dlopen is libdl's, not libc's), rebuilt when any of its
# sources changed - g++, the host's only compiler need
# (and every header those reach outside that folder: cpp/structure.h, rfd4p's cif.h)
# Walk from the translation units we compile. The same directories also hold standalone tests.
# The tools and the CUDA ports share standalone.o. Older cpp checkouts still build two independent programs.
feat_dir="$here/cpp/featurise"
standalone_src="$feat_dir/standalone.cpp"
feat_src=("$feat_dir/featurise.cpp" "$standalone_src")
tool_main="$feat_dir/tool_main.cpp"
shared_tools="" feat_parts=()
if [ -f "$feat_dir/standalone_tools.cpp" ] && [ -f "$tool_main" ]; then
  standalone_src="$feat_dir/standalone_tools.cpp"
  feat_src+=("$standalone_src" "$tool_main")
  shared_tools=1
  # (its large functions stand in further files, compiled beside it and joined into the one object: feat_parts.h)
  for x in "$feat_dir"/standalone_part[0-9].cpp; do [ ! -f "$x" ] || feat_parts+=("$x"); done
  feat_src+=(${feat_parts[@]+"${feat_parts[@]}"})
fi
mapfile -t host_files < <(includes "${feat_src[@]}")
# (--define reaches the featurisers too - a host switch such as LF_BOLTZ2_FORCE is read in cpp/featurise - so the
#  stamp carries the defines as the ports' does through $define_key, or a second build with other defines would keep
#  the first one's binary)
fstamp="$( { cat "$feat_dir"/*.h "$feat_dir"/*.inc "${feat_src[@]}" ${host_files[@]+"${host_files[@]}"}; printf '%s\0' ${defines[@]+"${defines[@]}"}; } | sha256sum | cut -c1-16)"
fbin="$feat_dir/featurise"
sobj="$feat_dir/standalone.o"
build_featurise_tool() {
  local tool_mib=4608
  [ "$1" != "$tool_main" ] || tool_mib=1024
  run_build_job "$tool_mib" g++ -std=c++17 -O2 -ffp-contract=off -pthread ${defines[@]+"${defines[@]}"} "$@" -ldl -o "$fbin.building" >> "$log" 2>&1 \
    && : > "$fbin.stamp" && mv "$fbin.building" "$fbin" && echo "$fstamp" > "$fbin.stamp" && echo "built the featurisers" >> "$log" \
    || { echo "FAILED the featurisers" >> "$log"; return 1; }
}
build_standalone() {
  local cc=(g++ -std=c++17 -O2 -ffp-contract=off -pthread ${defines[@]+"${defines[@]}"}) x part_mib part_pids=() ok=0
  if [ ${#feat_parts[@]} = 0 ]; then run_build_job 4608 "${cc[@]}" -c "$standalone_src" -o "$sobj.building"; return; fi
  # Keep the partial link independent of any objects left by an interrupted build on another revision.
  local part_dir="$job_dir/featurise"
  mkdir "$part_dir" || return 1
  for x in "$standalone_src" "${feat_parts[@]}"; do
    [ "$x" != "$standalone_src" ] || cc+=(-DLF_FEAT_PART=0)
    # (parts 5 to 8 need 0.5 to 1.2 GB, the others 2.0 to 2.6)
    case "$x" in *_part[5-8].cpp) part_mib=1280 ;; *) part_mib=2816 ;; esac
    start_build_job $part_mib "${cc[@]}" -c "$x" -o "$part_dir/$(basename "$x" .cpp).o" || { ok=1; break; }
    [ "$x" != "$standalone_src" ] || unset 'cc[-1]'
    part_pids+=("$build_pid")
  done
  for x in ${part_pids[@]+"${part_pids[@]}"}; do wait "$x" || ok=1; done
  [ $ok = 0 ] && run_build_job 1024 g++ -r -nostdlib "$part_dir"/*.o -o "$sobj.building" || ok=1
  return $ok
}
link_tool=""
if [ ! -x "$fbin" ] || [ "$(cat "$fbin.stamp" 2>/dev/null)" != "$fstamp" ]; then
  if [ -n "$shared_tools" ]; then
    link_tool=1
  else
    build_featurise_tool "$feat_dir/featurise.cpp" &
    pids+=($!)
  fi
fi
spid=""
if [ ! -f "$sobj" ] || [ "$(cat "$sobj.stamp" 2>/dev/null)" != "$fstamp" ]; then
  rm -f "$sobj.stamp" || { wait; exit 1; }
  # Publish the object stamp as soon as the ports can link. The tool links in this same job, after the rename.
  ( build_standalone >> "$log" 2>&1 \
      && mv "$sobj.building" "$sobj" && echo "$fstamp" > "$sobj.stamp" \
      || { echo "FAILED the standalone object" >> "$log"; echo failed > "$sobj.stamp"; exit 1; }
    if [ -n "$link_tool" ]; then build_featurise_tool "$tool_main" "$sobj"; fi ) &
  spid=$!; pids+=("$spid")
elif [ -n "$link_tool" ]; then
  build_featurise_tool "$tool_main" "$sobj" &
  pids+=($!)
fi
for name in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do
  dest="$here/cpp/featurise/$name"
  [ "$(readlink "$dest")" = featurise ] || ln -sfT featurise "$dest" || { wait; exit 1; }
done
# RFD4-Proteina's featuriser is its OWN binary, not a link to the one above: its pipeline shares
# nothing with AF3's - a contig and a selection language rather than a job of chains - and the only
# code the two have in common is jsmath and the JSON reader, which it includes.
rfbin="$here/cpp/rfd4p/featurise/rfd4p-featurise"
# The stamp covers the featuriser, both probes and their headers. After compiling by hand, rm <binary>.stamp.
rf_src=("$here"/cpp/rfd4p/featurise/{featurise,assign-probe,superpose-probe}.cpp)
rf_main="$here/cpp/rfd4p/featurise/tool_main.cpp"       # (older cpp checkouts have none: there the tool compiles from featurise.cpp itself)
[ ! -f "$rf_main" ] || rf_src+=("$rf_main")
mapfile -t host_files < <(includes "${rf_src[@]}")
rfstamp="$(cat ${host_files[@]+"${host_files[@]}"} "${rf_src[@]}" "$here"/cpp/rfd4p/featurise/*.h \
  "$here"/cpp/rfd4p/featurise/*.inc \
  "$here"/cpp/rfd4p/src/assign.h "$here"/cpp/rfd4p/src/superpose.h "$here"/cpp/rfd4p/src/schedule.h \
  "$here"/cpp/rfd4p/src/metrics_tags.h \
  "$here"/cpp/featurise/*.h \
  | sha256sum | cut -c1-16)"
rfobj="$here/cpp/rfd4p/featurise/featurise.o"
rfpid=""
if [ ! -x "$rfbin" ] || [ ! -f "$rfobj" ] ||
   [ ! -x "$here/cpp/rfd4p/featurise/assign-probe" ] || [ ! -x "$here/cpp/rfd4p/featurise/superpose-probe" ] ||
   [ "$(cat "$rfbin.stamp" 2>/dev/null)" != "$rfstamp" ]; then
  # ...and the same code as an object the fold links, by the same g++ with the same flags, so a
  # `--job` fold reads the featuriser's own bytes.
  # (and the assignment probe beside it, which the gate diffs against output.js's own solver)
  rm -f "$rfbin.stamp" || { wait; exit 1; }
  ( run_build_job 1024 g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/assign-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/assign-probe" >> "$log" 2>&1 \
    && run_build_job 1024 g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/superpose-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/superpose-probe" >> "$log" 2>&1 \
    && run_build_job 1536 g++ -std=c++17 -O2 -ffp-contract=off -pthread -DRFD4P_FEATURISE_NO_MAIN \
         -c "$here/cpp/rfd4p/featurise/featurise.cpp" -o "$rfobj.building" \
         >> "$log" 2>&1 \
    && { if [ -f "$rf_main" ]; then tool=(-x c++ "$rf_main" -x none "$rfobj.building"); else tool=("$here/cpp/rfd4p/featurise/featurise.cpp"); fi
         run_build_job 2048 g++ -std=c++17 -O2 -ffp-contract=off -pthread "${tool[@]}" -ldl -o "$rfbin.building" >> "$log" 2>&1; } \
    && mv "$rfbin.building" "$rfbin" && mv "$rfobj.building" "$rfobj" && echo "$rfstamp" > "$rfbin.stamp" \
    && echo "built rfd4p-featurise" >> "$log" \
    || { echo "FAILED rfd4p-featurise" >> "$log"; echo failed > "$rfbin.stamp"; exit 1; } ) &
  rfpid=$!; pids+=("$rfpid")
fi
# (no GPU: the featurisers still build, the ports cannot)
if [ "${ports[*]}" = featurise ]; then
  status=0; for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
  [ $status = 0 ] || { echo "featuriser build failed - $log:" >&2; tail -20 "$log" >&2; }
  exit $status
fi
if [ -z "$cc" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  echo "no NVIDIA GPU (nvidia-smi says nothing) - to build for a card that is not here, name it: --archs=\"80\"" >&2; exit 1; fi


# A toolkit can change in place without changing the runtime path or target flags.
if [ -n "$nvcc_bin" ]; then
  nvcc_id="$("$nvcc_bin" --version)" || { wait; exit 1; }
  # The drivers launch kernels whose bodies are in their shards (af3/src/kshard.h). CUDA 13 makes template launch
  # functions local to a file unless told not to.
  if [[ "$nvcc_id" =~ release\ ([0-9]+) ]] && [ "${BASH_REMATCH[1]}" -ge 13 ]; then gstub=(--static-global-template-stub=false); fi
  nvcc_key="$(printf '%s' "$nvcc_id" | sha256sum | cut -d' ' -f1)" || { wait; exit 1; }
fi

# Opt-in developer builds keep objects. The list of dependencies is an output of
# the current compiler, not a cache. In particular, adding a header earlier on
# CPATH can change the result while every file in the old list still matches.
preproc_helper="" preproc_helper_id=""
if [ -n "$incremental" ] && [ -n "$nvcc_bin" ]; then
  # Hash the script contents without including the spelling of its invocation path.
  self_id="$(sha256sum < "$0")" || { wait; exit 1; }
  if [ -f "$here/dev/fastcc/preproc_key.py" ] && command -v python3 >/dev/null 2>&1; then
    preproc_helper="$here/dev/fastcc/preproc_key.py"
    preproc_helper_id="$(sha256sum < "$preproc_helper")" || { wait; exit 1; }
  fi
fi

# nvcc omits options files from -M. Hash plain file lists from the port's
# working directory. Leave quoted, escaped and nested options to nvcc.
nvcc_option_hashes() {
  local flags word path
  local -a words paths
  for flags in "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}"; do
    [[ "$flags" == *-optf* || "$flags" == *--options-file* ]] || continue
    case "$flags" in *\"*|*\'*|*\\*|*$'\n'*|*$'\r'*) return 1 ;; esac
    read -r -a words <<< "$flags"
    set -- "${words[@]}"
    while [ "$#" -gt 0 ]; do
      word=$1; shift
      case "$word" in
        -optf|--options-file) [ "$#" -gt 0 ] || return 1; word=$1; shift ;;
        -optf=*|--options-file=*) word=${word#*=} ;;
        *) continue ;;
      esac
      [ -n "$word" ] || return 1
      IFS=, read -r -a paths <<< "$word"
      for path in "${paths[@]}"; do
        [ -f "$path" ] || return 1
        grep -qE -- '-optf|--options-file' < "$path"
        [ "$?" = 1 ] || return 1
        sha256sum < "$path" || return 1
      done
    done
  done
}

dep_hashes() {
  local src="$1" dep="$2" text f found=""
  [ -s "$dep" ] || return 1
  # nvcc writes "target : src ...", including a space before the colon.
  # Fall back to compiling on an unknown format (including escaped paths).
  text="$(cat "$dep")" || return 1
  text=${text//$'\\\n'/ }
  [[ "$text" =~ ^qb-unit[[:space:]]*: && "$text" != *$'\n'* && "$text" != *\\* ]] || return 1
  local -a files
  read -r -a files <<< "${text#*:}" || return 1
  for f in "${files[@]}"; do
    [ -f "$f" ] || return 1
    [ "$src" -ef "$f" ] && found=1
  done
  [ -n "$found" ] || return 1
  sha256sum -- "${files[@]}"
}

objstamp() {
  local obj="$1" src="$2" hashes="$3"
  shift 3
  {
    # nvcc can also get defines or host-compiler overrides from the environment without changing its dependency list.
    printf '%s\0' "$self_id" "$nvcc_bin" "$nvcc_id" "$nvcc_env_key" "$src" "$@" &&
    sha256sum -- "$obj" && cat "$hashes"
  } | sha256sum | cut -d' ' -f1
}

objppstamp() {
  local obj="$1" src="$2" ppkey="$3"
  shift 3
  {
    printf '%s\0' "$self_id" "$preproc_helper_id" "$nvcc_bin" "$nvcc_id" "$nvcc_env_key" "$src" "$@" "$ppkey" &&
    sha256sum -- "$obj"
  } | sha256sum | cut -d' ' -f1
}

preproc_key() {
  local src="$1"
  shift
  [ -n "$preproc_helper" ] || return 1
  python3 "$preproc_helper" --src "$src" -- "$@" 2>/dev/null
}

# An options file can change after the port key was computed. Don't publish
# a new object stamp or executable under the old key.
check_nvcc_options() {
  [ "$nvcc_env_key" = "$nvcc_env_base" ] || [ "$nvcc_env_key" = uncached ] || {
    local current
    current="$(nvcc_option_hashes | sha256sum | cut -d' ' -f1)" &&
      [ "$nvcc_env_key" = "$nvcc_env_base$current" ] && return 0
    echo "nvcc options changed while building $port, please rebuild" >&2
    return 1
  }
}

# Retry a compiler failure only. A dependency race or failed object publication must still stop the build.
compile_source() { "$@" || { compiler_failed=1; return 1; }; }
compile_obj() {
  local obj="$1" src="$2" dep="$1.d.building" sig old_sig old_pp ppkey ppsig pp_tried
  shift 2
  if [ -z "$incremental" ]; then
    # Never validate a default build's output with an old incremental stamp.
    rm -f "$obj.stamp" && compile_source "$@" -c "$src" -o "$obj"
    return
  fi
  local before="$snapshots/${obj##*/}.sha" cache=""
  ppkey="" pp_tried=""
  rm -f "$dep" "$obj.building" "$obj.stamp.building" || return 1
  # Reuse the hit probe on a miss. A cold object needs the same baseline.
  if [ "$nvcc_env_key" != uncached ] && "$@" -M "$src" -MT qb-unit -MF "$dep" &&
     dep_hashes "$src" "$dep" > "$before"; then
    cache=1
    if [ -s "$obj.stamp" ] && [ -s "$obj" ]; then
      old_sig="" old_pp=""
      { IFS= read -r old_sig || true; IFS= read -r old_pp || true; } < "$obj.stamp"
      if sig="$(objstamp "$obj" "$src" "$before" "$@")" && [ "$sig" = "$old_sig" ]; then
        rm -f "$dep" || return 1
        echo "up to date: $obj"
        return 0
      fi
      # Second key: compiler, arguments, and host+device preprocessed text from nvcc --dryrun.
      if [[ "$old_pp" == pp:* ]]; then
        pp_tried=1
        ppkey="$(preproc_key "$src" "$@")" || ppkey=""
      fi
      if [ -n "$ppkey" ]; then
        if ppsig="$(objppstamp "$obj" "$src" "$ppkey" "$@")" && [ "pp:$ppsig" = "$old_pp" ]; then
          if ! check_nvcc_options; then
            rm -f "$dep"
            return 1
          fi
          if "$@" -M "$src" -MT qb-unit -MF "$dep" && dep_hashes "$src" "$dep" > "$before.after" &&
             cmp -s "$before" "$before.after"; then
            if sig="$(objstamp "$obj" "$src" "$before" "$@")"; then
              printf '%s\npp:%s\n' "$sig" "$ppsig" > "$obj.stamp.building" &&
                mv -f "$obj.stamp.building" "$obj.stamp" || return 1
              rm -f "$dep" "$before.after" || return 1
              echo "up to date (preprocessed): $obj"
              return 0
            fi
          else
            echo "Dependencies changed while checking $src, please rebuild" >&2
            rm -f "$dep" "$before.after"
            return 1
          fi
        fi
      fi
    fi
  else
    rm -f "$before" || return 1
  fi
  rm -f "$obj.stamp" "$dep" || return 1
  if ! compile_source "$@" -MD -MT qb-unit -MF "$dep" -c "$src" -o "$obj.building" || ! check_nvcc_options; then
    rm -f "$obj.building" "$dep"
    return 1
  fi
  if [ -n "$cache" ] && [ -z "$pp_tried" ]; then
    ppkey="$(preproc_key "$src" "$@")" || ppkey=""
  fi
  if [ -n "$cache" ] && dep_hashes "$src" "$dep" > "$before.after"; then
    if ! cmp -s "$before" "$before.after"; then
      echo "Dependencies changed while compiling $src, please rebuild" >&2
      rm -f "$obj.building" "$dep"
      return 1
    fi
  else
    cache=""
  fi
  mv -f "$obj.building" "$obj" || return 1
  if [ -n "$cache" ] && sig="$(objstamp "$obj" "$src" "$before" "$@")"; then
    if [ -n "$ppkey" ] && ppsig="$(objppstamp "$obj" "$src" "$ppkey" "$@")"; then
      printf '%s\npp:%s\n' "$sig" "$ppsig" > "$obj.stamp.building" && mv -f "$obj.stamp.building" "$obj.stamp" || return 1
    else
      printf '%s\n' "$sig" > "$obj.stamp.building" && mv -f "$obj.stamp.building" "$obj.stamp" || return 1
    fi
  else
    echo "Not caching $obj (no usable dependencies)"
  fi
  rm -f "$dep"
}


# A generated list can miss a new template argument or a helper hidden by a guard.
# Save only successful short commands, with their argument boundaries, per port and invocation.
# Retry with the original headers in the same slot on compile failure, or a new slot after linking.
full_shard() {
  local why="$1" name="${3##*/}" arg
  shift
  local -a args=()
  for arg in "$@"; do
    case "$arg" in -DLF_KSHARD_EXPLICIT|-DLF_KSHARD_EXPLICIT=*) ;; *) args+=("$arg") ;; esac
  done
  compile_obj "${args[@]}" -DLF_KSHARD_EXPLICIT=0 || return 1
  echo "$port ${name%_tu.cu}: $why, compiled the full way (dev/gen_kshard_forms.py updates the list)" | tee -a "$log" >&8
}
# (the short form is compiled from the copy without host bodies, dev/host_cut.py; the full form from the sources themselves)
listed_shard() {
  local compiler_failed="" part="${2##*/kshard}"
  if compile_obj "$1" "$kcut/${2#"$here"/}" "${@:3}" -DLF_KSHARD_EXPLICIT=1; then
    printf '%s\0' "$full_mib" "$@" > "$retry_dir/${part%_tu.cu}"
  elif [ -n "$compiler_failed" ]; then
    # (the full form needs more memory: tell the queue)
    mv -f -- "$worker_ticket" "$job_dir/$BASHPID.$full_mib" 2>/dev/null && worker_ticket="$job_dir/$BASHPID.$full_mib"
    full_shard "short compile failed" "$@"
  else
    return 1
  fi
}

# GNU ld, gold and lld print the demangled kernel or its mangled symbol. Match the
# unqualified template name, counting distinct signatures. For a new family that
# appears in no list, allow one full pass over the remaining short shards.
retry_shards() {
  local f symbol name found part why arg unknown="" sp bad=0
  local -a args pids=()
  local -A count=()
  { if command -v c++filt >/dev/null; then c++filt; else cat; fi; } < "$retry_dir/link" |
    sed -nE 's/^.*(undefined reference to |undefined symbol: *)//p' | LC_ALL=C sort -u > "$retry_dir/missing" || return 1
  while IFS= read -r symbol; do
    if [[ "$symbol" =~ ([a-zA-Z_][a-zA-Z_0-9]*)[[:space:]]*"<" ]]; then
      name="${BASH_REMATCH[1]}"; found=""
      for f in "${saved[@]}"; do
        part="${f##*/}"
        if grep -Eq "(^|[^[:alnum:]_])$name[[:space:]]*<" "src/kshard_forms/$part.inc" 2>/dev/null; then
          count[$part]=$((${count[$part]:-0} + 1)); found=1
        fi
      done
      [ -n "$found" ] || unknown=1
    else
      unknown=1      # (a host function that only a part defines)
    fi
  done < "$retry_dir/missing"
  for f in "${saved[@]}"; do
    part="${f##*/}"
    if [ -n "$unknown" ]; then
      why="a symbol no list names"
    elif [ -n "${count[$part]-}" ]; then
      why="1 missing form"
      [ "${count[$part]}" = 1 ] || why="${count[$part]} missing forms"
    else
      continue
    fi
    args=()
    while IFS= read -r -d '' arg; do args+=("$arg"); done < "$f"
    [ ${#args[@]} -ge 4 ] || { bad=1; break; }
    start_build_job "${args[0]}" full_shard "$why" "${args[@]:1}" || { bad=1; break; }
    pids+=("$build_pid")
  done
  [ ${#pids[@]} -gt 0 ] || return 1
  for sp in "${pids[@]}"; do wait "$sp" || bad=1; done
  [ "$bad" = 0 ]
}

link_once() {
  local -a checks
  if [ -n "$incremental" ]; then
    # A shared header can change between units, even after a hit. Recheck
    # each distinct checksum/path pair against disk before each link.
    checks=("$snapshots"/*.sha)
    if [ -f "${checks[0]-}" ]; then
      LC_ALL=C sort -u "${checks[@]}" | sha256sum --quiet --check >> "$log" 2>&1 ||
        { echo "Dependencies changed before linking $port, please rebuild" >> "$log"; return 1; }
    fi
  fi
  if [ ${#cuda_link_libs[@]} -gt 0 ]; then
    run_build_job 1024 g++ -Wl,--start-group "$out.o" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} \
      "${cuda_link_libs[@]}" -lcublas -lcublasLt -lcudart_static -lrt -lpthread -ldl -Wl,--end-group \
      ${rpath[@]+"${rpath[@]}"} -o "$out.building"
  else
    run_build_job 1024 nvcc ${archflags/--threads 0/} "$out.o" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building"
  fi
}
link_port() {
  # Every port has its own diagnostics. Keep both attempts in the build log.
  local -a saved=("$retry_dir"/[0-9]*)
  if [ ! -f "${saved[0]-}" ]; then link_once; return; fi
  if LC_ALL=C link_once > "$retry_dir/link" 2>&1; then cat "$retry_dir/link"; return; fi
  cat "$retry_dir/link"
  retry_shards && link_once
}

# Preserve argument boundaries. One quoted definition can contain spaces and -D.
define_key=""
if [ ${#defines[@]} -gt 0 ]; then
  define_key="$(printf '%s\0' "${defines[@]}" | sha256sum | cut -d' ' -f1)" || { wait; exit 1; }
fi
nvcc_env_base=""
if [ -n "${NVCC_CCBIN+x}" ] || [ -n "${NVCC_PREPEND_FLAGS-}" ] || [ -n "${NVCC_APPEND_FLAGS-}" ]; then
  nvcc_env_base="$(printf '%s\0' "${NVCC_CCBIN+1}" "${NVCC_CCBIN-}" "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}" | sha256sum | cut -d' ' -f1)" || { wait; exit 1; }
fi
# One build of af3 and af2 compiles an attention unit both link (af3/src/flash90*.cu) once, where its text is the same
# under both programs' flags: af3 goes first and keeps the object, af2 takes it, and compiles its own if none comes.
# Each port builds in its own directory. An override can resolve to a different compiler,
# options file or include path there, and preprocessing in af2 cannot compare codegen flags.
share_pair="" share_key="" share_pid="" share_dir="$job_dir/shared"
if [ -z "$incremental" ] && [ -z "$nvcc_env_base" ] && [[ " ${ports[*]} " == *" af3 "* && " ${ports[*]} " == *" af2 "* ]]; then
  share_pair=1
  first=(af3); for port in "${ports[@]}"; do [ "$port" = af3 ] || first+=("$port"); done; ports=("${first[@]}")
fi
hold_object() { ln -f "$1" "$2" 2>/dev/null || { cp "$1" "$2.building" && mv -f "$2.building" "$2"; }; }
# (as compile_obj: the object, the source, the command)
compile_kept() {
  compile_obj "$@" || return 1
  hold_object "$1" "$share_dir/${2##*/}.o" || echo "not shared: $2"      # (af2 then compiles it)
}
same_text() {     # <source> <af2's own flags> -- <command>
  local src="$1" own=() a b; shift
  while [ "$1" != -- ]; do own+=("$1"); shift; done
  shift
  a="$(set -o pipefail; "$@" -E "$src" | sha256sum)" && b="$(set -o pipefail; "$@" "${own[@]}" -E "$src" | sha256sum)" && [ "$a" = "$b" ]
}
take_or_compile() {     # <MiB> <object> <source> <af2's own flags> -- <command>
  local mib="$1" obj="$2" src="$3" own=() kept="$share_dir/${3##*/}.o"; shift 3
  while [ "$1" != -- ]; do own+=("$1"); shift; done
  shift
  if run_build_job 256 same_text "$src" "${own[@]}" -- "$@" 2>/dev/null; then
    until [ -f "$kept" ] || ! kill -0 "$share_pid" 2>/dev/null; do sleep 0.5; done
    if [ -f "$kept" ] && hold_object "$kept" "$obj"; then echo "af3's object: $obj"; return 0; fi
  fi
  run_build_job "$mib" compile_obj "$obj" "$src" "$@" "${own[@]}"
}
building=(); ready=()
for port in "${ports[@]}"; do
  case "$port" in featurise) continue ;; af3|af2) fast=--use_fast_math ;; plm|ef2|msap|mfold|bioemu2|rfd4p) fast="" ;; *) echo "unknown port $port" >&2; exit 1 ;; esac
  # AF3 - the page's default model, so usually the first fold - at full priority and the others niced: a
  # Colab VM has two cores and three compiles, and the first fold waits only on its own port's binary
  prio=""; [ "$port" = af3 ] || prio="nice -n 10"
  out="$here/cf-$port"
  nvcc_env_key="$nvcc_env_base"
  case "${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-}" in
    *-optf*|*--options-file*)
      nvcc_env_key+="$(cd "$here/$port" && nvcc_option_hashes | sha256sum | cut -d' ' -f1)" || nvcc_env_key=uncached ;;
  esac
  # (the stamp is the card AND the sources - every port includes af3/src's shared headers - so a
  # checkout that changed a kernel rebuilds rather than keep the last binary)
  # (and the weight walks in cpp/featurise, which af3 and af2 include)
  # (msap is built on ef2's kernels, so their headers are its sources too; it links no featuriser)
  # (bioemu2 is built on them too, and links the featuriser: `cf-bioemu2 --job=...`)
  # (the object a port links, and the stamp file that says it is the current one: the link waits
  # for that stamp, so a featuriser compiling beside it is never linked half-built or stale)
  extra=(); link=("$sobj"); linkstamp="$sobj.stamp"; linkwant="$fstamp"; linkpid="$spid"
  [ "$port" != plm ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  # AF3 includes ESMFold2's Hopper pair kernels via pairtrack.cuh and its atom FFN via atomffn90ln.cuh.
  [ "$port" != af3 ] || extra=("$here"/ef2/src/{triin90,pair90,atomffn90}.cuh "$here"/ef2/src/trioutin16{.h,_tu.cu})
  # EF2 links AF3's non-Hopper single-kernel C=256 SwiGLU pair transition (glu256_80_tu.cu).
  [ "$port" != ef2 ] || extra=("$here"/af3/src/glu256_80_tu.cu)
  [ "$port" != msap ] || { extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu); link=(); }
  # (mfold is Qwen3 on ef2's gemm and swiglu, so their headers are its sources too; it links no featuriser)
  [ "$port" != mfold ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  [ "$port" != bioemu2 ] || extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu)
  if [ "$port" = af2 ]; then
    # The grid and triangle dispatchers reference explicit instantiations in the two hot units.
    # Keep the sources hashed for the ready check and the sources linked into cf-af2 in sync.
    af2_hopper=("$here"/af3/src/flash90*.cu "$here"/af3/src/opmfused90_tu.cu "$here"/af3/src/tout90{,_hot}_tu.cu "$here"/af3/src/gout90*_tu.cu)
    extra=("${af2_hopper[@]}" "$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/relax_lib.cu "$here"/cpp/relax/*.h "$here"/cpp/relax/*.inc "$here"/cpp/relax/lbfgs/*)
  fi
  # Standalone cf-af2 prunes Hopper forms AF2 cannot reach (LF_AF2_ONLY=1); joint af3+af2 builds
  # omit it so both ports share the same Hopper attention objects via share_pair.
  target_defs=()
  case "$port" in
    af3|af2)
      [ -z "$omit_h90_attn" ] || target_defs+=(-DLF_BUILD_NO_H90_ATTN=1)
      ;;
  esac
  af2_only=""; af2_only_flag=()
  if [ "$port" = af2 ] && [ -z "$share_pair" ]; then
    af2_only=1; has_af2_only=""
    for d in ${defines[@]+"${defines[@]}"}; do
      case "$d" in -DLF_AF2_ONLY=0|-ULF_AF2_ONLY) af2_only="" ;; -DLF_AF2_ONLY|-DLF_AF2_ONLY=*) has_af2_only=1 ;; esac
    done
    [ -z "$af2_only" ] || [ -n "$has_af2_only" ] || af2_only_flag=(-DLF_AF2_ONLY=1)
  fi
  # (rfd4p is built on ef2's ops and af3's flash, and links its OWN featuriser object -
  # cpp/rfd4p/featurise, whose pipeline shares nothing with AF3's - so `--job=<spec>` featurises
  # and folds in one process)
  # (its own featuriser's sources are in the stamp too, since cf-rfd4p links that object)
  # (and its .h headers in cpp/rfd4p - metrics.h, oracle.h, symmetry.h - which `src/*.cu*` does not match)
  [ "$port" != rfd4p ] || { extra=("$here"/ef2/src/*.cuh "$here"/cpp/rfd4p/src/*.h "${rf_src[@]}" \
    "$here"/cpp/rfd4p/featurise/*.h "$here"/cpp/rfd4p/featurise/*.inc); \
    link=("$here/cpp/rfd4p/featurise/featurise.o"); linkstamp="$rfbin.stamp"; linkwant="$rfstamp"; linkpid="$rfpid"; }
  mapfile -t inc_files < <(includes "$here/$port"/src/*.cu ${extra[@]+"${extra[@]}"})
  # The include walk already records the literal kshard_forms/N.inc
  # includes. Only ports with lists depend on the host-copy generator.
  use_cut=""
  if [ -d "$here/$port/src/kshard_forms" ] && [ -f "$here/dev/host_cut.py" ]; then
    inc_files+=("$here/dev/host_cut.py")
    use_cut=1
  fi
  optin_filter=""
  if [ "$port" = af3 ] && [ -f "$here/dev/optin_units.py" ]; then
    optin_filter="$here/dev/optin_units.py"
    inc_files+=("$optin_filter")
  fi
  # (and the featuriser object the port links, by its stamp)
  objstamp=""; [ ${#link[@]} = 0 ] || objstamp="$linkwant"
  saved=""
  if [ -z "$incremental" ] && [ -x "$out" ]; then saved="$(cat "$out.arch" 2>/dev/null)" || saved=""; fi
  # Without nvcc we cannot ask its ptxas about threading. Allow the known split option
  # in this port's stamp only. The full comparison below still checks every other field.
  if [ -z "$nvcc_bin" ]; then
    ptxsplit=()
    if [[ "$saved" == "$arch $archflags ${ptx_threads[*]} "* ]]; then ptxsplit=("${ptx_threads[@]}"); fi
  fi
  # (the compiler's own target flags too: an H100's own build and --archs=90a share a name, sm_90a, and only the second
  # carries PTX for a newer card; and the toolkit whose runtime is linked in, or another --cuda-home would find the old program ready)
  stamp="$arch $archflags ${ptxsplit[*]+${ptxsplit[*]}} $objstamp splitdefault $rpath_dir ${cupti[*]+${cupti[*]}} ${cuda_link_libs[*]+${cuda_link_libs[*]}} $define_key $nvcc_env_key $(cat "$here/$port"/src/*.cu* ${extra[@]+"${extra[@]}"} "$here"/ef2/src/*.inc "$here"/af3/src/*.cuh "$here"/af3/src/*.h "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h "$here"/plm/*.cuh "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "${feat_src[@]}" \
    ${inc_files[@]+"${inc_files[@]}"} | sha256sum | cut -c1-16)"
  if [ "${CFW_KERNELS:-0}" = 1 ] && [ -n "${CFW_KEYBASE:-}" ]; then stamp+=" cfw-kernels"; fi
  # Keep standalone LF_AF2_ONLY binaries distinct from joint af3+af2 binaries in the ready check.
  [ -z "$af2_only" ] || stamp+=" af2only-shards"
  [ ${#target_defs[@]} -eq 0 ] || stamp+=" ${target_defs[*]}"
  # A header found via -I or CPATH can change outside the quoted-include walk above.
  # An incremental binary must not satisfy a subsequent ordinary build's ready check.
  [ -z "$incremental" ] || stamp="incremental $stamp"
  if [ -n "$nvcc_bin" ]; then
    stamp+=" nvcc=$nvcc_key"
  elif [[ "$saved" =~ ^(.*)" nvcc="[0-9a-f]{64}$ ]]; then
    # A runtime-only host can still compare every other field, including legacy stamps.
    saved="${BASH_REMATCH[1]}"
  fi
  if [ "$nvcc_env_key" != uncached ] && [ "$saved" = "$stamp" ]; then ready+=("./cf-$port"); continue; fi
  if [ -z "$nvcc_bin" ]; then wait; missing_nvcc; fi
  building+=("./cf-$port")
  # (-O1: nvcc's -O is the HOST code's level - the device code is optimised either way, its SASS byte-identical
  # - and host -O3 was 40% of AF3's compile for no measurable run time; -O0 costs a fold 7%)
  # (compiled to an object while standalone.o builds, then linked once it has)
  # (a port's other src/*.cu - af2's fp8pair.cu - compiled as units of their own and linked: a kernel's code depends on the
  # size of the unit it is compiled in, af2/src/fp8pair.cuh)
  others=(); for x in "$here/$port"/src/*.cu; do [ "$(basename "$x")" = "$port.cu" ] || others+=("$x"); done
  # (msap and bioemu2 run ef2's trunk, whose e4m3 triangle kernels are a unit of ef2's own - fp8tri.cu - linked in too)
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  [ "$port" != ef2 ] || others+=("$here/af3/src/glu256_80_tu.cu")
  # (af2 links omm's relax - AlphaFold2's amber relax, cf-af2 --relax - as a unit of its own: the CUDA backend in
  # omm/relax, the shared code in cpp/relax, both on its include path)
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu" "${af2_hopper[@]}")
  # Start a driver's shards first, then OFold and the heavy Hopper units, so they overlap with the driver.
  if [ ${#others[@]} -gt 1 ]; then
    # Some opt-in units contain neither device code nor a host fallback until
    # their flag is set. Compile as usual for extra nvcc options or unknown layouts.
    dormant=""
    if [ -n "$optin_filter" ] && [ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" ] && command -v python3 >/dev/null; then
      dormant="$(python3 "$optin_filter" "$here/$port/src" ${defines[@]+"${defines[@]}"} 2>>"$log")" || dormant=""
    fi
    heavy=(); med=(); rest=(); shards=()
    for x in "${others[@]}"; do
      case " $dormant " in *" ${x##*/} "*) continue ;; esac
      # The optional D16 unit is empty by default. Keep it with the other
      # shared Hopper objects only in builds requesting the switch.
      if [ "${x##*/}" = flash90_4x4_16_qk16_tu.cu ]; then
        [ -z "$omit_h90_attn" ] || continue
        case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
          *LF_BILINEAR_QK_D16*) ;;
          *) continue ;;
        esac
      fi
      # Keep the 8-bit dispatcher and the hot unit with Blackwell selectors,
      # and all three ada384 units (real sm_89 kernels, optionally sm_12x).
      # Match individual filenames. A new split must first cover any extra
      # host references in the driver, as in af3/src/h90_api.h.
      case "$port:${x##*/}" in
        af[23]:flash90_4x4_8_tu.cu|af[23]:flash90_4x4_8_hot_tu.cu) ;;      # (the hot unit holds the Blackwell selector itself)
        af[23]:flash90_4x4_8_l[0-9]*_tu.cu|af[23]:flash90_4x4_8_e0_tu.cu|\
        af[23]:flash90_4x4_16_tu.cu|af[23]:flash90_4x4_16_hot_tu.cu|\
        af[23]:flash90_4x4_16_l[0-9]*_tu.cu|af[23]:flash90_4x2_16_tu.cu|af[23]:flash90_keepkv_tu.cu|\
        af[23]:flash90_d32_tu.cu|af[23]:flash90_d1664_tu.cu|af[23]:flash90_d64_2x2_tu.cu|af[23]:flash90_d64v8_tu.cu|\
        af[23]:flash90_long.cu|af[23]:flash90_long_4x2_16_tu.cu|af[23]:flash90_long_4x2_8_tu.cu|af[23]:flash90_long_4x3_tu.cu|\
        af[23]:flash90_med_gated_tu.cu|af[23]:flash90_med_gated_hacc_tu.cu|af[23]:flash90_med_nogate_tu.cu|\
        af[23]:flash90_short_gated_tu.cu|af[23]:flash90_short_gated_hacc_tu.cu|af[23]:flash90_short_nogate_tu.cu|\
        af[23]:gout90_tu.cu|af[23]:gout90_hot_tu.cu|af[23]:gout90_bias_tu.cu|af[23]:gout90_gin_tu.cu|af[23]:gout90_gin_bias_tu.cu|\
        af[23]:tout90_tu.cu|af[23]:tout90_hot_tu.cu|\
        af3:ginw90_tu.cu|af3:tinw90_tu.cu|af3:toutw90_tu.cu|af3:atom90_tu.cu|af3:upswiglu90_tu.cu|\
        af3:tok90_tu.cu|af3:tok90_e8_tu.cu|af3:tok90_vt8_tu.cu|af3:tok90_hot_tu.cu|af3:tok90_hot_vt8_tu.cu)
          [ -z "$omit_h90_attn" ] || continue ;;
      esac
      case "$port:$(basename "$x")" in
        af3:kshard[789]_tu.cu) heavy+=("$x") ;;
        *:kshard*_tu.cu) shards+=("$x") ;;
        *:trunk_driver_tu.cu) heavy=("$x" ${heavy[@]+"${heavy[@]}"}) ;;
        *:ofold_driver_tu.cu|*:diffusion_driver_tu.cu) heavy+=("$x") ;;
        *:flash90_4x4_8_hot_tu.cu|*:flash90_4x4_16_hot_tu.cu) med+=("$x") ;;
        *:flash90_4x4_8*_tu.cu|*:flash90_4x4_16*_tu.cu|*:flash90_long.cu|*:flash90_long_*_tu.cu) heavy+=("$x") ;;
        *:mx8grid12_tu.cu|*:mx8triin12_tu.cu) heavy+=("$x") ;;      # (the longest of an RTX 50 build after the drivers)
        *:denoisegemm90_tu.cu|*:denoisegemm90_zy8_tu.cu|*:denoisegemm90_f16zy_tu.cu|*:denoisegemm90_f16zyout_tu.cu|*:denoisegemm90_f16_tu.cu|*:tok90_tu.cu|*:tok90_e8_tu.cu|*:tok90_hot_tu.cu|*:tok90_vt8_tu.cu|*:tok90_hot_vt8_tu.cu|*:gout90_tu.cu|*:gout90_bias_tu.cu|*:gout90_gin_tu.cu|*:gout90_gin_bias_tu.cu|*:tout90_tu.cu|*:flash90_keepkv_tu.cu|*:flash90_4x2_16_tu.cu|*:opmfused90_tu.cu|*:ofold_flash80_tu.cu)
          med+=("$x") ;;
        *) rest+=("$x") ;;
      esac
    done
    others=(${shards[@]+"${shards[@]}"} ${heavy[@]+"${heavy[@]}"} ${med[@]+"${med[@]}"} ${rest[@]+"${rest[@]}"})
  fi
  # The parts of a driver (af3/src/kshard.h) name their kernels in src/kshard_forms, so they need none of the host code of their headers:
  # one copy of the sources without it for all ports. Without python3, and before sm_80 (whose device pass skips launches the host pass
  # compiles), a part is compiled the full way.
  if [ -n "$use_cut" ] && [ -z "$kcut_done" ]; then
    kcut_done=1
    case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in *sm_7[0-9]*|*"LF_KSHARD_EXPLICIT=0 "*) ;; *)
      kcut="$job_dir/cut"; [ -z "$incremental" ] || kcut="$here/.kcut/v1"      # (its paths stand in the kept objects' lists of dependencies)
      python3 "$here/dev/host_cut.py" "$here" "$kcut" >> "$log" 2>&1 || { echo "no short kernel parts (dev/host_cut.py)" >> "$log"; kcut=""; } ;;
    esac
  fi
  # Queue each port independently but account for all compilers, including the C++ jobs, together.
  # (MiB: the peaks of sm_89 and sm_90 builds with CUDA 12.8, rounded up)
  objs=(); shard_objs=(); for x in ${others[@]+"${others[@]}"}; do
    # The driver's shards (af3/src/kshard.h) link last: what they repeat of its host code is the driver's to give. (At -O1 like the rest: g++
    # then drops the host functions nothing in a shard calls. At -O0 it compiled them all, 56 s for 21 and 48 MB for 10.
    # Cards before sm_80 stay at -O0: their device pass skips launches the host pass compiles, LF_REG_STAGES in af3/src/flash.cuh, and the driver
    # then asks for launchers of kernels that have no code there, which -O1 drops.)
    case "$x" in */kshard*_tu.cu) shard_objs+=("$out.$(basename "$x" .cu).o") ;; *) objs+=("$out.$(basename "$x" .cu).o") ;; esac
  done
  objs+=(${shard_objs[@]+"${shard_objs[@]}"})
  # Keep the link order above. On Hopper these long compiles were starting
  # after most of the other heavy objects, leaving a mostly idle last wave.
  if [ -z "$omit_h90_attn" ] && { [ "$port" = af3 ] || [ "$port" = af2 ]; }; then
    first=(); long_h90=(); remaining=()
    for x in "${others[@]}"; do
      case "$port:${x##*/}" in
        *:kshard*_tu.cu|*:ofold_driver_tu.cu|*:diffusion_driver_tu.cu|*:trunk_driver_tu.cu) first+=("$x") ;;
        af3:ginw90_tu.cu|af3:flash90_d1664_tu.cu|af2:flash90_d32_tu.cu) long_h90+=("$x") ;;
        *) remaining+=("$x") ;;
      esac
    done
    others=(${first[@]+"${first[@]}"} ${long_h90[@]+"${long_h90[@]}"} ${remaining[@]+"${remaining[@]}"})
  fi
  unit_key="$archflags ${ptxsplit[*]+${ptxsplit[*]}} $fast"
  if [ "$port" = af3 ] && [ -n "$share_pair" ] && mkdir "$share_dir"; then share_key="$unit_key"; fi
  ( cd "$here/$port" && {
      if [ -n "$incremental" ]; then
        snapshots="$(mktemp -d "$here/.deps.XXXXXXXX")" || exit 1
        trap 'rm -rf -- "$snapshots"' EXIT
      fi
      exec 8>&2
      retry_dir="$job_dir/$port"
      mkdir -p "$retry_dir" || exit 1
      subpids=()
      driver_mib=4608
      # (a driver with parts has an empty device pass)
      [ ! -f "src/kshard1_tu.cu" ] || driver_mib=2560
      stub=(); case "$port" in af3|af2|ef2|bioemu2|rfd4p|plm|msap) stub=(${gstub[@]+"${gstub[@]}"}) ;; esac
      start_build_job "$driver_mib" compile_obj "$out.o" "src/$port.cu" $prio nvcc -O1 -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} ${stub[@]+"${stub[@]}"} \
        --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
        ${target_defs[@]+"${target_defs[@]}"} ${af2_only_flag[@]+"${af2_only_flag[@]}"} ${defines[@]+"${defines[@]}"} >> "$log" 2>&1 || { wait; exit 1; }
      subpids+=("$build_pid")
      for x in ${others[@]+"${others[@]}"}; do
        case "${x##*/}" in
          diffusion_driver_tu.cu|trunk_driver_tu.cu) unit_mib=2048 ;;
          ofold_driver_tu.cu) unit_mib=1536 ;;
          kshard*_tu.cu)
            unit_mib=4608; case "$port" in ef2|msap) unit_mib=7168 ;; rfd4p) unit_mib=5632 ;; esac ;;
          denoisegemm90*_tu.cu|ef2gemm90_tu.cu|ginw90_tu.cu) unit_mib=3072 ;;
          flash90_4x4*|flash90_long*) unit_mib=2560 ;;
          *) unit_mib=1024 ;;
        esac
        inc=(); [ "$(basename "$x")" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax")
        # (their shared state a thread's own, as cf-af2 has it for --multi: af2.cu's LF_TLS)
        opt=-O1; case "$port:$x" in af2:*/af3/src/*) inc=(-DLF_TLS=thread_local ${af2_only_flag[@]+"${af2_only_flag[@]}"}) ;; *:*/kshard*_tu.cu) inc=(${gstub[@]+"${gstub[@]}"} ${af2_only_flag[@]+"${af2_only_flag[@]}"}); case "$archflags" in *sm_7[0-9]*) opt=-O0 ;; esac ;; af3:*/diffusion_driver_tu.cu|af3:*/trunk_driver_tu.cu|af3:*/ofold_driver_tu.cu) inc=(${gstub[@]+"${gstub[@]}"}) ;; esac
        cmd=($prio nvcc $opt -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} --default-stream per-thread $fast
          ${cupti[@]+"${cupti[@]}"} ${target_defs[@]+"${target_defs[@]}"} ${defines[@]+"${defines[@]}"})
        if [ -n "$omit_h90_attn" ] && [ "${x##*/}" = flash90_4x4_8_tu.cu ]; then
          cmd+=(-DLF_BUILD_NO_FL90_TAILS=1)
        fi
        obj="$out.$(basename "$x" .cu).o"; how=compile_obj
        if [ -n "$use_cut" ] && [ -n "$kcut" ] && [[ "$x" == */kshard[0-9]*_tu.cu ]] && grep -q LF_KSHARD_EXPLICIT "$x"; then
          how=listed_shard full_mib=$unit_mib unit_mib=2816
        fi
        if [ -n "$share_key" ] && [ "$share_key" = "$unit_key" ] && [[ $x == "$here"/af3/src/flash90*.cu ]]; then
          case "$port" in
            af3) how=compile_kept ;;
            af2) take_or_compile "$unit_mib" "$obj" "$x" "${inc[@]}" -- "${cmd[@]}" >> "$log" 2>&1 &
                 subpids+=("$!"); continue ;;
          esac
        fi
        start_build_job "$unit_mib" "$how" "$obj" "$x" "${cmd[@]}" ${inc[@]+"${inc[@]}"} >> "$log" 2>&1 || { wait; exit 1; }
        subpids+=("$build_pid")
      done
      subok=0; for sp in "${subpids[@]}"; do wait "$sp" || subok=1; done; [ $subok = 0 ]
    } \
    && until [ ${#link[@]} = 0 ] || [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ]; do
         # A failed stamp write can also lose the failure marker. Check once more
         # after the producer exits in case it finished just after the first read.
         if [ -z "$linkpid" ] || ! kill -0 "$linkpid" 2>/dev/null; then
           [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ] && break
           echo "FAILED $port: no featuriser object" >> "$log"; exit 1
         fi
         sleep 1; done \
    && link_port >> "$log" 2>&1 \
    && { check_nvcc_options 2>> "$log" || { rm -f "$out.building"; exit 1; }; } \
    && { [ -n "$incremental" ] || rm -f "$out.o" "$out".*.o "$out.o.stamp" "$out".*.o.stamp; } \
    && rm -f "$out.arch" && mv "$out.building" "$out" && echo "$stamp" > "$out.arch" && echo "built $port for $arch" >> "$log" \
    || { echo "FAILED $port for $arch" >> "$log"; exit 1; } ) &
  pids+=($!)
  [ "$port" != af3 ] || share_pid="$!"
done
[ ${#building[@]} = 0 ] || echo "compiling ${building[*]} for $arch - a few minutes (log: $log)"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
[ $status = 0 ] || { echo "native build failed - $log:" >&2; tail -20 "$log" >&2; exit 1; }
[ ${#building[@]} = 0 ] || echo "built ${building[*]}"
[ ${#ready[@]} = 0 ] || echo "up to date: ${ready[*]}"
exit 0
