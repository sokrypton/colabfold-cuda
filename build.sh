#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [plm] [af2] [ef2] [bioemu2] [rfd4p] [msap] [mfold]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# Every build gets the shared host tools in cpp/featurise. The separate RFD4-Proteina tool
# and probes are built for rfd4p, featurise and the default build with no named port.
# Each port is compiled for CUDA device zero (sm_75 a T4, sm_89 an L4, sm_80 an
# A100), in parallel, each to a temporary file moved into place only when whole, so cf-<port> is either absent or a
# finished binary. A port already built for this card from these sources is left alone. While a build runs,
# build.pid beside this script holds its pid (and /tmp/localfold-cuda-build, for LocalFold's Colab worker, which waits
# on it); the log is build.log there.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --no-ptx                                   with --archs=: emit only SASS for the named cards (no PTX fallback)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where to look for CUPTI headers and the static runtime (default: nvcc on PATH)
# A TEST build only: --define=NAME[=VALUE] (repeatable) compiles the ports with -DNAME[=VALUE] - the shared-scratch
# proof (af3/src/common.cuh, LF_SCRATCH_PROOF; dev/scratch_proof.py), never a shipped binary's.
# --models="boltz2 openbind0" builds a cf-af3 for these models alone: it leaves out the GPU kernels none of them can reach
# (dev/model_build.py) and stops with a message when asked for another model. Same kernels, same bytes, for the models named.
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
archs=""; no_ptx=""; rpath_dir=""; cuda_home=""; ports=(); defines=(); incremental=""; uncompressed=""; jobs_override=""; models=""
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --no-ptx) no_ptx=1 ;;
    --rpath=?*) rpath_dir="${a#--rpath=}" ;;
    --cuda-home=?*) cuda_home="${a#--cuda-home=}" ;;
    --define=?*) defines+=("-D${a#--define=}") ;;
    --jobs=*)
      jobs_override="${a#--jobs=}"
      [[ $jobs_override =~ ^[1-9][0-9]{0,8}$ ]] || { echo "--jobs=N needs a positive integer" >&2; exit 1; } ;;
    --incremental) incremental=1 ;;
    --models=?*) models="${a#--models=}" ;;
    --uncompressed) uncompressed=1 ;;
    --*) echo "unknown flag $a (--archs=\"<cc> ...\", --no-ptx, --rpath=<dir>, --cuda-home=<dir>, --define=NAME[=VALUE], --incremental, --uncompressed, --jobs=N, --models=\"<model> ...\")" >&2; exit 1 ;;
    *) ports+=("$a") ;;
  esac
done
# (a port named twice is built once: two builds of one port at a time would share their objects)
named=(${ports[@]+"${ports[@]}"}); ports=()
for a in ${named[@]+"${named[@]}"}; do case " ${ports[*]-} " in *" $a "*) ;; *) ports+=("$a") ;; esac; done
# --models="boltz2 openbind0": a cf-af3 with the kernels those models can reach and no others (dev/model_build.py). It stops with a
# message when asked to fold another model. The other programs of the same call are built whole.
models_omit=""; models_widths=""; models_formkey=""; models_defs=()
if [ -n "$models" ]; then
  case " ${ports[*]-af3} " in *" af3 "*) ;; *) echo "--models= is for cf-af3: name af3 too" >&2; exit 1 ;; esac
  command -v python3 >/dev/null || { echo "--models= needs python3" >&2; exit 1; }
  models="$(tr -s ',[:space:]' ' ' <<< "$models")"; models="${models# }"; models="${models% }"
  models_widths="$(python3 "$here/dev/model_build.py" widths "$models")" || exit 1
  models_formkey="$(python3 "$here/dev/model_build.py" formkey "$models")" || exit 1
  models_omit="$(python3 "$here/dev/model_build.py" units "$models")" || exit 1
  models_defs_str="$(python3 "$here/dev/model_build.py" defines "$models")" || exit 1
  read -r -a models_defs <<< "$models_defs_str"
fi
arch_list=()
if [ -n "$archs" ]; then
  read -r -a arch_list <<< "${archs//$'\n'/ }"
  [ ${#arch_list[@]} -gt 0 ] || { echo "--archs= takes compute capabilities like \"75 80 90\", not '$archs'" >&2; exit 1; }
  for a in "${arch_list[@]}"; do
    case "${a%a}" in *[!0-9]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
  done
elif [ -n "$no_ptx" ]; then
  echo "--no-ptx requires --archs=\"<cc> ...\"" >&2; exit 1
fi
want_rf=""
[ ${#ports[@]} -gt 0 ] || { ports=(af3 af2 ef2); want_rf=1; }
outputs=("$here"/cpp/featurise/{featurise,standalone.o})
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|plm|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, plm, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
  case "$port" in rfd4p|featurise) want_rf=1 ;; esac
  [ "$port" = featurise ] || outputs+=("$here/cf-$port")
done
[ -z "$want_rf" ] || outputs+=("$here"/cpp/rfd4p/featurise/{rfd4p-featurise,featurise.o,assign-probe,superpose-probe})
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
arch_label="$arch"
if [ ${#arch_list[@]} -gt 0 ]; then           # every listed card's SASS, and the newest's PTX for a card newer still
  # (90 as sm_90a: the wgmma kernels, and 100 as sm_100a: the B200's tcgen05 kernels, as a build on the card itself
  # takes them - a plain sm_100 compiled every __CUDA_ARCH_FEAT_SM100_ALL body out, and flash_tc5's probe sent a B200 to
  # the generic kernels; the PTX for newer cards below stays plain compute_<last>, which an arch-specific kernel is
  # never launched from)
  # (--threads 0 compiles the architectures in parallel; the LINK goes without it, because CUDA 13.0's parallel device
  # link of more than one object loses its own temp file: "nvlink fatal: Could not read file ..._dlink.reg.c")
  archflags=""; [ ${#arch_list[@]} -eq 1 ] && [ -n "$no_ptx" ] || archflags="--threads 0"
  # Keep the requested names in the build stamp, but report the SASS targets passed to nvcc.
  arch_names=() sass_names=()
  for a in "${arch_list[@]}"; do
    t=$a; [ "$a" = 90 ] && t=90a; [ "$a" = 100 ] && t=100a; [ "$a" = 120 ] && t=120a; [ "$a" = 121 ] && t=121a
    archflags+="${archflags:+ }-gencode arch=compute_$t,code=sm_$t"
    arch_names+=("sm_$a")
    sass_names+=("sm_$t")
  done
  if [ -z "$no_ptx" ]; then
    last_ptx="${arch_list[${#arch_list[@]}-1]%a}"
    archflags+=" -gencode arch=compute_${last_ptx},code=compute_${last_ptx}"
  fi
  arch_label="$(IFS=,; echo "${sass_names[*]}")"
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
omit_sm120=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_1[2-9]* && "$archflags" != *compute_1[2-9]* && "$archflags" != *sm_[2-9][0-9][0-9]* && "$archflags" != *compute_[2-9][0-9][0-9]* ]]; then
  omit_sm120=1
fi
omit_sm100=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_10* && "$archflags" != *compute_10* ]]; then
  omit_sm100=1
fi
omit_sm89_120=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_89* && "$archflags" != *compute_89* && "$archflags" != *sm_1[2-9]* && "$archflags" != *compute_1[2-9]* && "$archflags" != *sm_[2-9][0-9][0-9]* && "$archflags" != *compute_[2-9][0-9][0-9]* ]]; then
  omit_sm89_120=1
fi
omit_sm90plus=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_9* && "$archflags" != *compute_9* && "$archflags" != *sm_1* && "$archflags" != *compute_1* ]]; then
  omit_sm90plus=1
fi
omit_sm89=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_89* && "$archflags" != *compute_89* ]]; then
  omit_sm89=1
fi
omit_fg2r64_ada="$omit_sm89"
for d in ${defines[@]+"${defines[@]}"}; do
  case "$d" in -DLF_FG2R64_ADA_SM8X|-DLF_FG2R64_ADA_SM8X=*) omit_fg2r64_ada="" ;; esac
done
omit_ada384="$omit_sm89"
for d in ${defines[@]+"${defines[@]}"}; do
  case "$d" in -DLF_ADA384_SM12=0) omit_ada384="$omit_sm89" ;; -DLF_ADA384_SM12|-DLF_ADA384_SM12=*) omit_ada384="$omit_sm89_120" ;; esac
done
omit_sm86=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_86* && "$archflags" != *compute_86* ]]; then
  omit_sm86=1
fi
omit_sm70=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_70* && "$archflags" != *compute_70* ]]; then
  omit_sm70=1
fi
omit_sm8x=""
if [[ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" && "$archflags" != *sm_8[0-9]* && "$archflags" != *compute_8[0-9]* ]]; then
  omit_sm8x=1
fi
omit_sparsegrid80="$omit_sm8x"
for d in ${defines[@]+"${defines[@]}"}; do
  case "$d" in -DLF_SPARSE_GRID80_ALL_SM80=0) omit_sparsegrid80="$omit_sm8x" ;; -DLF_SPARSE_GRID80_ALL_SM80|-DLF_SPARSE_GRID80_ALL_SM80=*) omit_sparsegrid80="" ;; esac
done
omit_sm8x_120=""
if [ -n "$omit_sm8x" ] && [ -n "$omit_sm120" ]; then
  omit_sm8x_120=1
fi
# Closed-list omission for flash_d16_sp_tu.cu (archSupported: cc >= 80 && cc != 90 && cc != 100):
# omit only when no extra nvcc flags, no forward PTX (compute_* / -arch=), and every cubin is in {70, 75, 90a, 100a}.
omit_flash_d16_sp=""
if [ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" ] && [[ "$archflags" != *-arch=* && "$archflags" != *code=compute_* && "$archflags" == *code=sm_* ]]; then
  omit_flash_d16_sp=1
  for tok in $archflags; do
    case "$tok" in
      *code=sm_70|*code=sm_75|*code=sm_90a|*code=sm_100a) ;;
      *code=sm_*) omit_flash_d16_sp="" ;;
    esac
  done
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
kcut="" kcut_done="" kcut_w="" kcut_w_done="" dcut="" dcut_done=""      # (host-cut copies for kernel parts; device-cut copy for empty-device drivers)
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
# Every regular file named *.* directly in $job_dir is taken for a ticket.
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
wide_override="${LF_BUILD_WIDE-}"
case "$wide_override" in
  ""|0|1) ;;
  *) echo "LF_BUILD_WIDE must be 0 or 1" >&2; exit 1 ;;
esac
# (LF_BUILD_SHORT_SM7X=0: a list with an sm_7x card compiles every kernel part the full way, dev/compile-split.md. Default 1,
#  and empty is 1: such a list takes the short parts like any other.)
short_sm7x="${LF_BUILD_SHORT_SM7X-}"; sm7x_list=""; short_on=""
case "$short_sm7x" in
  0) short_sm7x="" ;;
  ""|1) short_sm7x=1 ;;
  *) echo "LF_BUILD_SHORT_SM7X must be 0 or 1" >&2; exit 1 ;;
esac
# The port stamp records a key for the defines. Keep the arguments in
# the log as well, before parallel workers start writing diagnostics.
{
  printf 'requested ports'
  printf ' %q' "${ports[@]}"
  printf '\ncommand-line defines (%d)' "${#defines[@]}"
  if [ ${#defines[@]} -gt 0 ]; then printf ' %q' "${defines[@]}"; fi
  if [ -n "${NVCC_PREPEND_FLAGS-}" ]; then printf ' [NVCC_PREPEND_FLAGS set]'; fi
  if [ -n "${NVCC_APPEND_FLAGS-}" ]; then printf ' [NVCC_APPEND_FLAGS set]'; fi
  printf '\n'
} > "$log"
pids=()
# every file a port's sources reach through #include "...", followed header by header (a quoted include is resolved
# beside the file that names it; one that resolves nowhere is a toolkit header and left out), one sorted path a line:
# the stamps below hash these too, so a header another port's kernel pulls in (af3 including one of ef2/src's, say)
# rebuilds that port without being named in the lists below by hand
includes() {
  if command -v python3 >/dev/null 2>&1 && python3 - "$@" <<'PY'
import os, re, sys
inc_re = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]*)"', re.M)
seen, todo, real_dirs = set(), [], {}
for f in sys.argv[1:]:
    if os.path.isfile(f):
        todo.append(f)
while todo:
    f = todo.pop()
    d, bn = os.path.split(f)
    base = real_dirs.get(d)
    if base is None:
        base = os.path.realpath(d or '.')
        real_dirs[d] = base
    p = os.path.join(base, bn)
    if p in seen:
        continue
    seen.add(p)
    try:
        with open(p, 'rb') as h:
            raw = h.read()
    except OSError:
        continue
    if raw.startswith(b'\xef\xbb\xbf'):
        raw = raw[3:]
    text = raw.decode('utf-8', errors='surrogateescape')
    for m in inc_re.finditer(text):
        np = os.path.join(base, m.group(1))
        if os.path.isfile(np):
            todo.append(np)
if seen:
    sys.stdout.write('\n'.join(sorted(seen)) + '\n')
PY
  then
    return
  fi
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
    x_base="${x##*/}"
    start_build_job $part_mib "${cc[@]}" -c "$x" -o "$part_dir/${x_base%.cpp}.o" || { ok=1; break; }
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
if [ -n "$want_rf" ]; then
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
dep_cache_helper="" dep_cache_helper_id=""
if [ -n "$incremental" ] && [ -n "$nvcc_bin" ]; then
  stamp_only=""                                # (shortfail_kept sets it for one test; never taken from the environment)
  shortfail_strikes=2                          # (failed short compiles of the same inputs, one an invocation, before a full-way object is kept; 1: the first is enough)
  # Hash the script contents without including the spelling of its invocation path.
  self_id="$(sha256sum < "$0")" || { wait; exit 1; }
  if [ -f "$here/dev/fastcc/preproc_key.py" ] && command -v python3 >/dev/null 2>&1; then
    preproc_helper="$here/dev/fastcc/preproc_key.py"
    preproc_helper_id="$(sha256sum < "$preproc_helper")" || { wait; exit 1; }
  fi
  if [ -f "$here/dev/fastcc/dep_cache.py" ] && command -v python3 >/dev/null 2>&1; then
    dep_cache_helper="$here/dev/fastcc/dep_cache.py"
    dep_cache_helper_id="$(sha256sum < "$dep_cache_helper")" || { wait; exit 1; }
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

dep_cache_check() {
  local cache_file="$1" src="$2" out_hashes="$3"
  shift 3
  [ -n "$dep_cache_helper" ] || return 1
  python3 "$dep_cache_helper" check \
    --cache "$cache_file" --src "$src" --out "$out_hashes" \
    --self-id "$self_id" --helper-id "$dep_cache_helper_id" \
    --nvcc-bin "$nvcc_bin" --nvcc-id "$nvcc_id" --nvcc-env-key "$nvcc_env_key" \
    -- "$@" 2>/dev/null
}

dep_cache_save() {
  local cache_file="$1" src="$2" in_hashes="$3"
  shift 3
  [ -n "$dep_cache_helper" ] || return 0
  python3 "$dep_cache_helper" save \
    --cache "$cache_file" --src "$src" --hashes "$in_hashes" \
    --self-id "$self_id" --helper-id "$dep_cache_helper_id" \
    --nvcc-bin "$nvcc_bin" --nvcc-id "$nvcc_id" --nvcc-env-key "$nvcc_env_key" \
    -- "$@" 2>/dev/null || rm -f "$cache_file"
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
  local obj="$1" src="$2" dep="$1.d.building" sig old_sig old_pp ppkey ppsig pp_tried dep_hit
  shift 2
  if [ -z "$incremental" ]; then
    # Never validate a default build's output with an old incremental stamp.
    rm -f "$obj.stamp" "$obj.depcache" && compile_source "$@" -c "$src" -o "$obj"
    return
  fi
  local before="$snapshots/${obj##*/}.sha" cache=""
  ppkey="" pp_tried="" dep_hit=""
  rm -f "$dep" "$obj.building" "$obj.stamp.building" || return 1
  # Reuse a recorded dependency list only when compiler, command line, include folders, and every file match;
  # otherwise run nvcc -M as before.
  if [ "$nvcc_env_key" != uncached ] && {
       { [ -n "$dep_cache_helper" ] && [ -s "$obj.stamp" ] && [ -s "$obj" ] && [ -s "$obj.depcache" ] &&
         dep_cache_check "$obj.depcache" "$src" "$before" "$@" && dep_hit=1; } ||
       { "$@" -M "$src" -MT qb-unit -MF "$dep" && dep_hashes "$src" "$dep" > "$before"; };
     }; then
    cache=1
    if [ -s "$obj.stamp" ] && [ -s "$obj" ]; then
      old_sig="" old_pp=""
      { IFS= read -r old_sig || true; IFS= read -r old_pp || true; } < "$obj.stamp"
      if sig="$(objstamp "$obj" "$src" "$before" "$@")" && [ "$sig" = "$old_sig" ]; then
        if [ -z "$dep_hit" ] && check_nvcc_options; then
          dep_cache_save "$obj.depcache" "$src" "$before" "$@"
        fi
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
              dep_cache_save "$obj.depcache" "$src" "$before" "$@"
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
  # (shortfail_kept asks for the test above alone: nothing is compiled, no object or stamp is removed; a stamp can be
  #  refreshed above, as for any unit found up to date by its preprocessed text. Not up to date: 1 here, never 0.)
  if [ -n "${stamp_only-}" ]; then rm -f "$dep"; return 1; fi
  rm -f "$obj.stamp" "$obj.depcache" "$dep" || return 1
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
    dep_cache_save "$obj.depcache" "$src" "$before" "$@"
  else
    echo "Not caching $obj (no usable dependencies)"
  fi
  rm -f "$dep"
}


# A generated list can miss a new template argument or a helper hidden by a guard.
# Save only successful short commands, with their argument boundaries, per port and invocation.
# Retry with the original headers in the same slot on compile failure, or a new slot after linking.
full_shard() {
  local why="$1" name="${3##*/}" part="${3##*/kshard}" arg
  part="${part%_tu.cu}"
  shift
  local -a args=()
  for arg in "$@"; do
    case "$arg" in
      -DLF_KSHARD_EXPLICIT|-DLF_KSHARD_EXPLICIT=*|-DLF_KSHARD_HALF|-DLF_KSHARD_HALF=*) ;;
      # (a full part of a list with an sm_7x card is compiled at -O0, as below; LF_BUILD_SHORT_SM7X=0 never comes here with one)
      -O1) if [ -n "$sm7x_list" ]; then args+=(-O0); else args+=("$arg"); fi ;;
      *) args+=("$arg") ;;
    esac
  done
  compile_obj "${args[@]}" -DLF_KSHARD_EXPLICIT=0 || return 1
  [ ! -d "${retry_dir-}/full" ] || : > "$retry_dir/full/$part"
  echo "$port ${name%_tu.cu}: $why, compiled the full way (dev/gen_kshard_forms.py updates the list)" | tee -a "$log" >&8
}
# Empty-device host drivers compile from the device-cut copy (dev/device_cut.py) in incremental/fastcc builds.
# Fall back to the original file if an unexpected syntax fails to compile from the cut copy.
cut_driver() {
  local compiler_failed="" orig="$2" cut_src="$dcut/${2#"$here"/}"
  if compile_obj "$1" "$cut_src" "${@:3}" -DLF_DEVICE_CUT=1; then
    return 0
  elif [ -n "$compiler_failed" ]; then
    compile_obj "$1" "$orig" "${@:3}" || return 1
    echo "$port ${orig##*/}: device-cut compile failed, compiled the full way" | tee -a "$log" >&8
  else
    return 1
  fi
}

# --incremental only, down to listed_shard_half: a short compile that fails again is remembered, so that a list with a
# bad entry stops costing a full compile on every invocation. Beside the short form's object:
#   <object>.shortfail.once   the first failure (one failure can be the machine: memory, a full disk)
#   <object>.shortfail        the record: the same inputs failed again in a later invocation ($shortfail_strikes above)
# Each holds objstamp of the SHORT form, over its source in place of the object it did not give: this script, the compiler
# and its environment key, the source, every argument, every file of the dependency list (the generated list among them).
# It is written by rename, only after the full way succeeded with its object and stamp in place, from a fresh nvcc -M.
# With a record equal to the short form's stamp now (a fresh nvcc -M again) and the full form's own test saying up to date,
# the short compile is not tried: the full-way object is kept, with the line of a full compile and one more. Anything else:
# note and record leave the disk and the short compile is tried; only a failure and a full way that succeeds write one back.
# The callers name the short form: sf_rec (the record), sf_full (the full-way object), sf_src, sf_args (its command), and
# sf_old (what note and record held).
#
# The short form's stamp now, on stdout, and the list of hashes it is taken from in $1.
shortfail_sig() {
  local sig
  sig="$("${sf_args[@]}" -M "$sf_src" -MT qb-unit -MF "$1.d" >&2 && dep_hashes "$sf_src" "$1.d" > "$1" &&
         objstamp "$sf_src" "$sf_src" "$1" "${sf_args[@]}")" || sig=""
  rm -f "$1.d"
  [[ "$sig" =~ ^[0-9a-f]{64}$ ]] && printf '%s\n' "$sig" || { rm -f "$1"; return 1; }
}
shortfail_reuse() {
  local old
  [ -s "$sf_rec" ] && [ -s "$sf_full" ] && [ -s "$sf_full.stamp" ] || return 1
  old="$(cat -- "$sf_rec" 2>/dev/null)"
  [[ "$old" =~ ^[0-9a-f]{64}$ ]] && [ "$(shortfail_sig "$snapshots/${sf_rec##*/}.sha")" = "$old" ]
}
# The full form's own test and nothing else: full_shard with compile_obj told to compile nothing. So the full form's
# arguments and the line of a full compile are full_shard's own; a second line says that the object is the earlier one.
shortfail_kept() {
  local name="${2##*/}" stamp_only=1
  full_shard "short compile failed" "$@" || return 1
  echo "$port ${name%_tu.cu}: the earlier full-way object is kept, the short inputs are unchanged" | tee -a "$log" >&8
}
shortfail_forget() {
  [ -e "$sf_rec" ] || [ -e "$sf_rec.once" ] || return 0
  sf_old="$(cat -- "$sf_rec" "$sf_rec.once" 2>/dev/null)"
  rm -f "$sf_rec" "$sf_rec.once"
}
# The list the failed short compile started from (compile_obj leaves it), out of the full form's way.
shortfail_before() {
  local sha="$snapshots/${sf_rec##*/}.sha"
  mv -f -- "$snapshots/${1##*/}.sha" "$sha" 2>/dev/null || rm -f "$sha"
}
# The full way succeeded: the note, or the record when sf_old holds this stamp already. Nothing unless the short form's
# list is still the one the failed compile started from. (An nvcc options file in the environment key: nothing.)
shortfail_note() {
  local sha="$snapshots/${sf_rec##*/}.sha" sig to="$sf_rec.once"
  if [ -s "$sha" ] && [ -s "$sf_full.stamp" ] && [ "$nvcc_env_key" = "$nvcc_env_base" ] &&
     sig="$(shortfail_sig "$sha.now")" && cmp -s "$sha" "$sha.now"; then
    if [ "$shortfail_strikes" -le 1 ] || [[ $'\n'"$sf_old"$'\n' == *$'\n'"$sig"$'\n'* ]]; then to="$sf_rec"; fi
    printf '%s\n' "$sig" > "$to.building" && mv -f -- "$to.building" "$to" || rm -f "$to.building" "$to"
  fi
  rm -f "$sha.now"
  return 0
}

# (the short form is compiled from the copy without host bodies, dev/host_cut.py; the full form from the sources themselves)
listed_shard() {
  local compiler_failed="" part="${2##*/kshard}"
  if [ -n "$incremental" ]; then
    local sf_rec="$1.shortfail" sf_full="$1" sf_src="$port_kcut/${2#"$here"/}" sf_old=""
    local -a sf_args=("${@:3}" -DLF_KSHARD_EXPLICIT=1)
    if shortfail_reuse && shortfail_kept "$@"; then return 0; fi
    shortfail_forget
  fi
  if compile_obj "$1" "$port_kcut/${2#"$here"/}" "${@:3}" -DLF_KSHARD_EXPLICIT=1; then
    printf '%s\0' "$full_mib" "$@" > "$retry_dir/${part%_tu.cu}"
  elif [ -n "$compiler_failed" ]; then
    # (the full form needs more memory: tell the queue)
    mv -f -- "$worker_ticket" "$job_dir/$BASHPID.$full_mib" 2>/dev/null && worker_ticket="$job_dir/$BASHPID.$full_mib"
    [ -z "$incremental" ] || shortfail_before "$1"
    full_shard "short compile failed" "$@" || return 1
    [ -z "$incremental" ] || shortfail_note
  else
    return 1
  fi
}
listed_shard_half() {
  local compiler_failed="" full_obj="$1" obj="$2" src="$3" part="${3##*/kshard}" arg
  shift 3
  part="${part%_tu.cu}"
  local -a full_args=()
  for arg in "$@"; do
    case "$arg" in -DLF_KSHARD_HALF|-DLF_KSHARD_HALF=*) ;; *) full_args+=("$arg") ;; esac
  done
  if [ -n "$incremental" ]; then
    local sf_rec="$obj.shortfail" sf_full="$full_obj" sf_src="$port_kcut/${src#"$here"/}" sf_old=""
    local -a sf_args=("$@" -DLF_KSHARD_EXPLICIT=1)
    # (one test of the full-way object a part: the other half may hold a record too. No lock: no reuse.)
    if shortfail_reuse && { flock -x 7 && { [ -f "$retry_dir/full/$part" ] || shortfail_kept "$full_obj" "$src" "${full_args[@]}"; }; } 7>"$retry_dir/lock/$part"; then
      return 0
    fi
    shortfail_forget
  fi
  if compile_obj "$obj" "$port_kcut/${src#"$here"/}" "$@" -DLF_KSHARD_EXPLICIT=1; then
    printf '%s\0' "$full_mib" "$full_obj" "$src" "${full_args[@]}" > "$retry_dir/lock/$part.tmp.$BASHPID" &&
      mv -f -- "$retry_dir/lock/$part.tmp.$BASHPID" "$retry_dir/$part"
  elif [ -n "$compiler_failed" ]; then
    [ -z "$incremental" ] || shortfail_before "$obj"
    {
      flock -x 7 || return 1
      # (the other half compiled the part: this half still takes its note)
      [ ! -f "$retry_dir/full/$part" ] || { [ -z "$incremental" ] || shortfail_note; return 0; }
      mv -f -- "$worker_ticket" "$job_dir/$BASHPID.$full_mib" 2>/dev/null && worker_ticket="$job_dir/$BASHPID.$full_mib"
      full_shard "short compile failed" "$full_obj" "$src" "${full_args[@]}" || return 1
      [ -z "$incremental" ] || shortfail_note
    } 7>"$retry_dir/lock/$part"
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
    [ ! -f "$retry_dir/full/$part" ] || continue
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
  local -a link_objs=()
  local o pnum
  for o in ${objs[@]+"${objs[@]}"}; do
    case "$o" in
      *.kshard[0-9]*_tu.h1.o)
        pnum="${o##*.kshard}"; pnum="${pnum%_tu.h1.o}"
        if [ -f "$retry_dir/full/$pnum" ]; then link_objs+=("${o%.h1.o}.o"); else link_objs+=("$o"); fi ;;
      *.kshard[0-9]*_tu.h2.o)
        pnum="${o##*.kshard}"; pnum="${pnum%_tu.h2.o}"
        [ -f "$retry_dir/full/$pnum" ] || link_objs+=("$o") ;;
      *) link_objs+=("$o") ;;
    esac
  done
  if [ ${#cuda_link_libs[@]} -gt 0 ]; then
    run_build_job 1024 g++ ${no_demangle[@]+"${no_demangle[@]}"} -Wl,--start-group "$out.o" ${link_objs[@]+"${link_objs[@]}"} ${link[@]+"${link[@]}"} \
      "${cuda_link_libs[@]}" -lcublas -lcublasLt -lcudart_static -lrt -lpthread -ldl -Wl,--end-group \
      ${rpath[@]+"${rpath[@]}"} -o "$out.building"
  else
    run_build_job 1024 nvcc ${no_demangle[@]+"${no_demangle[@]}"} ${archflags/--threads 0/} "$out.o" ${link_objs[@]+"${link_objs[@]}"} ${link[@]+"${link[@]}"} -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building"
  fi
}
# A build for chosen models: the kernels and launchers left out become stops that say so (dev/model_build.py).
link_models() {
  local stub="$out.without.o"
  no_demangle=(-Xlinker --no-demangle)      # (nvcc and g++ both take -Xlinker)
  if LC_ALL=C link_once > "$retry_dir/link" 2>&1; then return 0; fi
  no_demangle=()
  local -a saved=("$retry_dir"/[0-9]*)
  if ! python3 "$here/dev/model_build.py" stubs "$models" "$retry_dir/link" "$retry_dir/without.cpp" "$here"; then
    # (a kernel form that an opt-in switch asks for and no list names: its part in full, as in a build for every model)
    [ -s "$retry_dir/without.cpp.missing" ] && [ -f "${saved[0]-}" ] || { tail -n 30 "$retry_dir/link"; return 1; }
    mv -f -- "$retry_dir/without.cpp.missing" "$retry_dir/link"
    retry_shards || { tail -n 30 "$retry_dir/link"; return 1; }
    no_demangle=(-Xlinker --no-demangle)
    if LC_ALL=C link_once > "$retry_dir/link" 2>&1; then return 0; fi
    no_demangle=()
    python3 "$here/dev/model_build.py" stubs "$models" "$retry_dir/link" "$retry_dir/without.cpp" "$here" || { tail -n 30 "$retry_dir/link"; return 1; }
  fi
  g++ -O1 -c "$retry_dir/without.cpp" -o "$stub" || return 1
  objs+=("$stub")
  link_once
}
link_port() {
  if [ -n "$models" ] && [ "$port" = af3 ]; then link_models; return; fi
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
if [ -z "$incremental" ] && [ -z "$nvcc_env_base" ] && [ ${#models_defs[@]} -eq 0 ] && [[ " ${ports[*]} " == *" af3 "* && " ${ports[*]} " == *" af2 "* ]]; then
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
    case " ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
      *"-DLF_AF2_FLASH8H_BFW_SM12=1 "*|*"-DLF_AF2_FLASH8H_BFW_SM12 "*) af2_hopper+=("$here/af3/src/flash8_ada_tu.cu") ;;
    esac
    extra=("${af2_hopper[@]}" "$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/relax_lib.cu "$here"/cpp/relax/*.h "$here"/cpp/relax/*.inc "$here"/cpp/relax/lbfgs/*)
  fi
  # Standalone cf-af2 prunes Hopper forms AF2 cannot reach (LF_AF2_ONLY=1); joint af3+af2 builds
  # omit it so both ports share the same Hopper attention objects via share_pair.
  target_defs=()
  case "$port" in
    bioemu2)
      [ -z "$omit_sm70" ] || target_defs+=(-DLF_BUILD_NO_SM70=1)
      [ -z "$omit_h90_attn" ] || target_defs+=(-DLF_BUILD_NO_H90_ATTN=1) ;;
    af3|af2|ef2|rfd4p)
      [ -z "$omit_h90_attn" ] || target_defs+=(-DLF_BUILD_NO_H90_ATTN=1)
      [ -z "$omit_sm120" ] || target_defs+=(-DLF_BUILD_NO_SM120=1)
      [ -z "$omit_sm100" ] || target_defs+=(-DLF_BUILD_NO_SM100=1)
      [ -z "$omit_sm89_120" ] || target_defs+=(-DLF_BUILD_NO_SM89_120=1)
      [ -z "$omit_sm90plus" ] || target_defs+=(-DLF_BUILD_NO_SM90PLUS=1)
      [ -z "$omit_sm89" ] || target_defs+=(-DLF_BUILD_NO_SM89=1)
      ;;
  esac
  case "$port" in
    af3|af2|ef2)
      [ -z "$omit_sm8x_120" ] || target_defs+=(-DLF_BUILD_NO_SM8X_120=1) ;;
  esac
  case "$port" in
    af3|af2)
      [ -z "$omit_sm8x" ] || target_defs+=(-DLF_BUILD_NO_SM8X=1)
      [ -z "$omit_fg2r64_ada" ] || target_defs+=(-DLF_BUILD_NO_FG2R64_ADA=1)
      [ -z "$omit_sm86" ] || target_defs+=(-DLF_BUILD_NO_SM86=1)
      case "$archflags ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-}" in
        *sm_70*|*compute_70*) target_defs+=(-DLF_BUILD_SM70=1) ;;
      esac
      ;;
  esac
  if [ "$port" = af3 ]; then
    [ -z "$omit_sm70" ] || target_defs+=(-DLF_BUILD_NO_SM70=1)
    [ -z "$omit_sparsegrid80" ] || target_defs+=(-DLF_BUILD_NO_SPARSEGRID80=1)
    [ -z "$omit_ada384" ] || target_defs+=(-DLF_BUILD_NO_ADA384=1)
    [ -z "$omit_flash_d16_sp" ] || target_defs+=(-DLF_BUILD_NO_FLASH_D16_SP=1)
    [ ${#models_defs[@]} -eq 0 ] || target_defs+=("${models_defs[@]}")
  fi
  wide_af3=""
  if [ "$port" = af3 ]; then
    if [ "$wide_override" = 1 ]; then
      wide_af3=1
    elif [ -z "$wide_override" ] && [ -n "$omit_h90_attn" ] && (( job_limit >= 20 && job_mib >= 28672 )); then
      wide_af3=1
    fi
  fi
  heads_split=""
  if [ "$port" = af3 ] && [ -f "$here/af3/src/heads_driver_tu.cu" ] && { [ -n "$wide_af3" ] || [ -n "$incremental" ]; }; then
    heads_split=1
  fi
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
  # A model-specific binary depends on the width table, unit omissions and link stubs.
  if [ "$port" = af3 ] && [ -n "$models" ]; then inc_files+=("$here/dev/model_build.py"); fi
  # The include walk already records the literal kshard_forms/N.inc
  # includes. Only ports with lists depend on the host-copy generator.
  use_cut=""
  if [ -d "$here/$port/src/kshard_forms" ] && [ -f "$here/dev/host_cut.py" ]; then
    inc_files+=("$here/dev/host_cut.py")
    use_cut=1
  fi
  use_dcut=""
  if [ -n "$use_cut" ] && [ -f "$here/dev/device_cut.py" ] && { [ -n "$incremental" ] || [ -n "${FASTCC_DIR-}" ]; }; then
    case "$port" in af3|af2|ef2|bioemu2|msap|rfd4p)
      inc_files+=("$here/dev/device_cut.py")
      use_dcut=1 ;;
    esac
  fi
  optin_filter=""
  if { [ "$port" = af3 ] || [ "$port" = af2 ] || [ "$port" = bioemu2 ]; } && [ -f "$here/dev/optin_units.py" ]; then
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
  [ -z "$wide_af3" ] || stamp+=" wide-af3"
  [ -z "$models" ] || [ "$port" != af3 ] || stamp+=" models=${models// /,}"
  # (a list with an sm_7x card, seen the way the short-part gate below sees it. LF_BUILD_SHORT_SM7X=0 compiles them the full way
  # there; the ready check must tell that build from the full one)
  sm7x_list=""; case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in *sm_7[0-9]*) sm7x_list=1 ;; esac
  short_on=""; [ -z "$sm7x_list" ] || [ -z "$short_sm7x" ] || [ -z "$use_cut" ] || short_on=1
  [ -z "$short_on" ] || stamp+=" short-sm7x"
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
  others=(); for x in "$here/$port"/src/*.cu; do [ "${x##*/}" = "$port.cu" ] || others+=("$x"); done
  # (msap and bioemu2 run ef2's trunk, whose e4m3 triangle kernels are a unit of ef2's own - fp8tri.cu - linked in too)
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  [ "$port" != ef2 ] || others+=("$here/af3/src/glu256_80_tu.cu")
  # (af2 links omm's relax - AlphaFold2's amber relax, cf-af2 --relax - as a unit of its own: the CUDA backend in
  # omm/relax, the shared code in cpp/relax, both on its include path)
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu" "${af2_hopper[@]}")
  # Overlap source-tree preparation (host_cut, device_cut, optin_units) before launching compiles.
  port_kcut=""; kcut_pid=""; dcut_pid=""; optin_pid=""; optin_out="$job_dir/dormant-$port"      # (no dot in the name: start_build_job takes a *.* file here for a ticket)
  if [ -n "$use_cut" ]; then
    kcut_off=""; [ -z "$sm7x_list" ] || [ -n "$short_on" ] || kcut_off=1
    case "$kcut_off: $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in 1:*|*"LF_KSHARD_EXPLICIT=0 "*) port_kcut="" ;; *)
      if [ -n "$wide_af3" ]; then
        if [ -z "$kcut_w_done" ]; then
          kcut_w_done=1
          kcut_w="$job_dir/cut_w"; [ -z "$incremental" ] || kcut_w="$here/.kcut/v1w${models:+-${models_formkey}}"
          python3 "$here/dev/host_cut.py" ${models:+--models="$models"} --half-forms "$here" "$kcut_w" >> "$log" 2>&1 &
          kcut_pid=$!
        fi
        port_kcut="$kcut_w"
      else
        if [ -z "$kcut_done" ]; then
          kcut_done=1
          kcut="$job_dir/cut"; [ -z "$incremental" ] || kcut="$here/.kcut/v1${models:+-${models_formkey}}"      # (its paths stand in the kept objects' lists of dependencies)
          python3 "$here/dev/host_cut.py" ${models:+--models="$models"} "$here" "$kcut" >> "$log" 2>&1 &
          kcut_pid=$!
        fi
        port_kcut="$kcut"
      fi ;;
    esac
  fi
  if [ -n "$use_dcut" ] && [ -z "$dcut_done" ]; then
    dcut_done=1
    case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
      *sm_7[0-9]*|*"LF_DEVICE_CUT=0 "*|*" -g "*|*" -G "*|*" -lineinfo "*|*" --generate-line-info "*|*" --debug "*|*" --device-debug "*) ;;
      *)
        dcut="$job_dir/dcut"; [ -z "$incremental" ] || dcut="$here/.dcut/v1"
        python3 "$here/dev/device_cut.py" "$here" "$dcut" >> "$log" 2>&1 &
        dcut_pid=$! ;;
    esac
  fi
  if [ ${#others[@]} -gt 1 ] && [ -n "$optin_filter" ] && [ -z "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}" ] && command -v python3 >/dev/null; then
    python3 "$optin_filter" "$here/$port/src" ${defines[@]+"${defines[@]}"} > "$optin_out" 2>>"$log" &
    optin_pid=$!
  fi
  # Start a driver's shards first, then OFold and the heavy Hopper units, so they overlap with the driver.
  if [ ${#others[@]} -gt 1 ]; then
    # Some opt-in units contain neither device code nor a host fallback until
    # their flag is set. Compile as usual for extra nvcc options or unknown layouts.
    dormant=""
    if [ -n "$optin_pid" ]; then
      if wait "$optin_pid"; then dormant="$(cat "$optin_out" 2>/dev/null || true)"; fi
    fi
    heavy=(); med=(); rest=(); shards=()
    for x in "${others[@]}"; do
      case " $dormant " in *" ${x##*/} "*) continue ;; esac
      # (a file that serves only models this build was not asked for: dev/model_build.py)
      if [ "$port" = af3 ]; then case " $models_omit " in *" ${x##*/} "*) continue ;; esac; fi
      # The optional D16 and 128-tile units are empty by default. Keep them with
      # the other shared Hopper objects only in builds requesting their switch.
      if [ "${x##*/}" = flash90_4x4_16_qk16_tu.cu ]; then
        [ -z "$omit_h90_attn" ] || continue
        case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
          *LF_BILINEAR_QK_D16*) ;;
          *) continue ;;
        esac
      fi
      if [ "${x##*/}" = flash90_sp_128_tu.cu ]; then
        [ -z "$omit_h90_attn" ] || continue
        case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
          *LF_FL_SP_128TILE*) ;;
          *) continue ;;
        esac
      fi
      # Standalone cf-af2 (LF_AF2_ONLY=1) stubs or empties AF3-only Hopper units;
      # skip compiling them while leaving joint af3+af2 share_pair untouched.
      if [ "$port" = af2 ] && [ -n "$af2_only" ]; then
        case "${x##*/}" in
          flash90_d64_tu.cu|flash90_d64_2x2_tu.cu|flash90_d64v8_tu.cu|flash90_seer_d64_tu.cu|gout90_gin_tu.cu)
            continue ;;
          flash90_4x4_8_l32_e1_tu.cu)
            case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
              *LF_FL8_PV8_E5*|*LF_FL8_4X4_UNIFIED*) ;;
              *) continue ;;
            esac ;;
          flash90_seer_wide_tu.cu)
            case " $archflags ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
              *LF_AF2_MSA8_SP*|*LF_AF2_MSA16_SP*|*LF_FL8_SEER_WIDE*|*LF_FL16_SEER_WIDE*) ;;
              *) continue ;;
            esac ;;
        esac
      fi
      # Keep the 8-bit dispatcher and the hot unit with Blackwell selectors,
      # and all three ada384 units (real sm_89 kernels, optionally sm_12x).
      # Match individual filenames. A new split must first cover any extra
      # host references in the driver, as in af3/src/h90_api.h.
      case "$port:${x##*/}" in
        af3:heads_driver_tu.cu)
          [ -n "$heads_split" ] || continue ;;
        af[23]:flash90_4x4_8_tu.cu|af[23]:flash90_4x4_8_hot_tu.cu) ;;      # (the hot unit holds the Blackwell selector itself)
        af[23]:flash90_4x4_8_l[0-9]*_tu.cu|af[23]:flash90_4x4_8_e0_tu.cu|af[23]:flash90_4x4_8_gated*_tu.cu|\
        af[23]:flash90_4x4_16_tu.cu|af[23]:flash90_4x4_16_hot_tu.cu|\
        af[23]:flash90_4x4_16_l[0-9]*_tu.cu|af[23]:flash90_4x4_16_gated*_tu.cu|af[23]:flash90_4x2_16_tu.cu|af[23]:flash90_keepkv_tu.cu|\
        af[23]:flash90_d32_tu.cu|af[23]:flash90_d32_gated_tu.cu|af[23]:flash90_d1664_tu.cu|af[23]:flash90_d64_tu.cu|\
        af[23]:flash90_d64_2x2_tu.cu|af[23]:flash90_d64v8_tu.cu|\
        af[23]:flash90_seer_wide_tu.cu|af[23]:flash90_seer_d64_tu.cu|\
        af[23]:flash90_long.cu|af[23]:flash90_long_4x2_16_tu.cu|af[23]:flash90_long_4x2_8_tu.cu|af[23]:flash90_long_4x3_tu.cu|\
        af[23]:flash90_med_gated_tu.cu|af[23]:flash90_med_gated_hacc_tu.cu|af[23]:flash90_med_nogate_tu.cu|\
        af[23]:flash90_short_gated_tu.cu|af[23]:flash90_short_gated_hacc_tu.cu|af[23]:flash90_short_nogate_tu.cu|\
        af[23]:gout90_tu.cu|af[23]:gout90_hot_tu.cu|af[23]:gout90_bias_tu.cu|af[23]:gout90_gin_tu.cu|af[23]:gout90_gin_bias_tu.cu|\
        af[23]:tout90_tu.cu|af[23]:tout90_hot_tu.cu|\
        af3:ginw90_tu.cu|af3:ginw90_many_tu.cu|af3:tinw90_tu.cu|af3:toutw90_tu.cu|af3:atom90_tu.cu|af3:upswiglu90_tu.cu|\
        af3:tok90_tu.cu|af3:tok90_e8_tu.cu|af3:tok90_vt8_tu.cu|af3:tok90_hot_tu.cu|af3:tok90_hot_vt8_tu.cu|af3:tokw8_tu.cu|\
        af[23]:opmfused90_tu.cu|af3:chai_triout90_tu.cu|af3:denoisegemm90_tu.cu|af3:denoisegemm90_b_tu.cu|af3:denoisegemm90_c_tu.cu|\
        af3:glu90_tu.cu|af3:glu90_wide_tu.cu|af3:goutw90_tu.cu|af3:msapwa90_tu.cu|af3:st90_tu.cu|af3:tin90_tu.cu|\
        af2:colattn90_tu.cu|af2:colfp8_90_tu.cu|af2:coltr90_e8_tu.cu|af2:msa_attn90_tu.cu|af2:msa_colpack90_tu.cu|\
        af2:msa_rowqkvg90_tu.cu|af2:msatr90_3wg_tu.cu|af2:opm90_af2_tu.cu|af2:qkvg90_tu.cu|af2:rowfp8_90_tu.cu|\
        af3:trioutin16_tu.cu|af3:glu90_wide.cu|af3:ofold_moe90_tu.cu|bioemu2:tokattn90_tu.cu|bioemu2:s2q90_tu.cu|bioemu2:glu90_tu.cu|\
        ef2:ef2gemm90_tu.cu|ef2:ef2gemm90_b_tu.cu|ef2:pass90_tu.cu|ef2:trioutin16_tu.cu)
          [ -z "$omit_h90_attn" ] || continue ;;
        af3:mpfa12_tu.cu|af3:mx8diff12_tu.cu|af3:mx8diff2_12_tu.cu|af3:mx8glu3_12_tu.cu|\
        af3:mx8gout12_tu.cu|af3:mx8grid12_tu.cu|af3:mx8grid12_1pbig_tu.cu|af3:mx8grid12_mpfa_tu.cu|af3:mx8hyb12_tu.cu|af3:mx8touttin12_tu.cu|\
        af3:mx8trans12_tu.cu|af3:mx8tri12_tu.cu|af3:mx8triin12_tu.cu|af3:mx8triout12_tu.cu|\
        af3:mx8wide12_tu.cu|\
        af3:dtf16_12_tu.cu|af3:dtf8_12_tu.cu|af3:f8l2_tu.cu|af3:f8wide12_sm12_tu.cu|af3:fg2r64_sm12_tu.cu|af3:fg2r64l2_tu.cu|af3:goutgin12_tu.cu|af3:goutgin8h12_tu.cu|\
        af3:gridin16_sm12_tu.cu|af3:chai_triout12_tu.cu|af3:opmfused12_tu.cu|af3:toutgin8h12_tu.cu|af3:triprod8w12_tu.cu|af3:triprod16_sm12_tu.cu|\
        af2:af2_msa8_12_tu.cu|af2:af2fp8gemm12_tu.cu|af2:af2msatr12_tu.cu|af2:af2opm12_tu.cu|af2:af2pairtr12_tu.cu|af2:af2gouttr12_tu.cu|af2:af2qkvg12_tu.cu|\
        ef2:ef2mx8_tu.cu|ef2:ef2trans12_bm128_tu.cu|rfd4p:triin8_12_tu.cu)
          [ -z "$omit_sm120" ] || continue ;;
        af3:f8l128_tu.cu|af3:gin8h12_tu.cu|af[23]:flash8_ada_tu.cu|af3:gout_trans8h_ada_tu.cu|\
        af2:af2_msa_ada_tu.cu|af2:af2_opm_ada_tu.cu|af2:af2flash8_12_tu.cu|af2:af2grid12_tu.cu|\
        ef2:ef2trans12_tu.cu)
          [ -z "$omit_sm89_120" ] || continue ;;
        af3:difflse16_tu.cu|af3:diffnative48_tu.cu|af3:tribg16_tu.cu|af3:trilse16_tu.cu|af3:trinative32_tu.cu|af3:v100_occ_tu.cu|\
        af3:v100_triin_tu.cu|af3:v100_ftrans_tu.cu|bioemu2:s2q70_tu.cu)
          [ -z "$omit_sm70" ] || continue ;;
        af3:diff_qkv_mc_i8_tu.cu|af3:diffattn80_pvi8_tu.cu|af3:th16_sm86_tu.cu|af3:trimul_chroute_q4_tu.cu|\
        af3:triattn_ada_tu.cu|af3:sparsegrid80_long_tu.cu|af3:sparsegrid80_s32_tu.cu|\
        af2:af2_sp80_tu.cu)
          [ -z "$omit_sm8x" ] || continue ;;
        af3:sparsegrid80_tu.cu)
          [ -z "$omit_sparsegrid80" ] || continue ;;
        af3:chernoff32_seer_tu.cu|af3:fg2r48l2_tu.cu|af3:fg2rl2_tu.cu|af3:pairh16_sm86_tu.cu|af3:pair_mla_tu.cu|\
        af3:glu256_80_tu.cu|ef2:glu256_80_tu.cu|\
        af2:af2_pairfuse80_tu.cu|af2:af2flash16_12_tu.cu|af2:af2triout12_tu.cu|af2:af2_flash80_tu.cu|af2:af2_msa_sm8x_tu.cu)
          [ -z "$omit_sm8x_120" ] || continue ;;
        af3:flash_d16_sp_tu.cu)
          [ -z "$omit_flash_d16_sp" ] || continue ;;
        af3:diff_ada_fp8_tu.cu|af3:gridin_wide_ada_tu.cu|af3:seer_sm89_tu.cu|af3:trans_wide_ada_tu.cu|\
        af2:af2_attn89_tu.cu|af2:af2_pair_ada_tu.cu|\
        ef2:ef2trans89pc_tu.cu|ef2:ef2triout89_tu.cu|ef2:ef2triprod8h_tu.cu)
          [ -z "$omit_sm89" ] || continue ;;
        af3:ada384_attn_tu.cu|af3:ada384_pair_tu.cu|af3:ada384_trans_tu.cu)
          [ -z "$omit_ada384" ] || continue ;;
        af3:fg2r64_ada_tu.cu)
          [ -z "$omit_fg2r64_ada" ] || continue ;;
        af3:fg2r86_tu.cu|af3:fg2r86_qk16_tu.cu)
          [ -z "$omit_sm86" ] || continue ;;
        af3:tc5atom_tu.cu|af3:tc5attn2_tu.cu|af3:tc5diff16_tu.cu|af3:tc5diffup_tu.cu|\
        af3:tc5f16_tu.cu|af3:tc5fp8_tu.cu|af3:tc5glu_tu.cu|af3:tc5grid128_tu.cu|\
        af3:tc5gridwide_tu.cu|af3:tc5msa_tu.cu|af3:tc5wide_tu.cu|\
        af2:tc5af2attn_tu.cu|af2:tc5af2grid_tu.cu|af2:tc5af2opm_tu.cu|af2:tc5af2tr_tu.cu|af2:tc5af2tri_tu.cu|\
        ef2:tc5ef2tr_tu.cu|ef2:tc5ef2tri_tu.cu|\
        rfd4p:tc5pairtr_tu.cu|rfd4p:tc5triin_tu.cu|rfd4p:tc5triout_tu.cu)
          [ -z "$omit_sm100" ] || continue ;;
      esac
      case "$port:${x##*/}" in
        af3:kshard[89]_tu.cu) heavy+=("$x") ;;
        *:mx8grid12_1pbig_tu.cu|*:mx8grid12_tu.cu) shards=("$x" ${shards[@]+"${shards[@]}"}) ;;      # (heavy RTX 50 units; start beside the driver)
        *:mx8grid12_mpfa_tu.cu) heavy+=("$x") ;;
        *:kshard*_tu.cu) shards+=("$x") ;;
        *:trunk_driver_tu.cu|*:pair_driver_tu.cu|*:heads_driver_tu.cu|*:ofold_driver_tu.cu|*:evoformer_driver_tu.cu|*:mx8triin12_tu.cu) heavy=("$x" ${heavy[@]+"${heavy[@]}"}) ;;
        *:diffusion_driver_tu.cu) heavy+=("$x") ;;
        *:flash90_4x4_8_hot_tu.cu|*:flash90_4x4_8_gated_hot_tu.cu|*:flash90_4x4_16_hot_tu.cu) med+=("$x") ;;
        *:flash90_4x4_8*_tu.cu|*:flash90_4x4_16*_tu.cu|*:flash90_long.cu|*:flash90_long_*_tu.cu) heavy+=("$x") ;;
        *:denoisegemm90_tu.cu|*:denoisegemm90_b_tu.cu|*:denoisegemm90_c_tu.cu|*:tok90_tu.cu|*:tok90_e8_tu.cu|*:tok90_hot_tu.cu|*:tok90_vt8_tu.cu|*:tok90_hot_vt8_tu.cu|*:gout90_tu.cu|*:gout90_bias_tu.cu|*:gout90_gin_tu.cu|*:gout90_gin_bias_tu.cu|*:tout90_tu.cu|*:flash90_keepkv_tu.cu|*:flash90_4x2_16_tu.cu|*:opmfused90_tu.cu|*:ofold_flash80_tu.cu|af2:relax_lib.cu)
          med+=("$x") ;;
        *) rest+=("$x") ;;
      esac
    done
    others=(${shards[@]+"${shards[@]}"} ${heavy[@]+"${heavy[@]}"} ${med[@]+"${med[@]}"} ${rest[@]+"${rest[@]}"})
  fi
  if [ -n "$kcut_pid" ]; then
    if ! wait "$kcut_pid"; then
      echo "no short kernel parts (dev/host_cut.py)" >> "$log"
      if [ -n "$wide_af3" ]; then kcut_w=""; else kcut=""; fi
      port_kcut=""
    fi
  fi
  if [ -n "$dcut_pid" ]; then
    if ! wait "$dcut_pid"; then
      echo "no device-cut drivers (dev/device_cut.py)" >> "$log"
      dcut=""
    fi
  fi
  # Queue each port independently but account for all compilers, including the C++ jobs, together.
  # (MiB: the peaks of sm_89 and sm_90 builds with CUDA 12.8, rounded up)
  objs=(); shard_objs=(); for x in ${others[@]+"${others[@]}"}; do
    # The driver's shards (af3/src/kshard.h) link last: what they repeat of its host code is the driver's to give. (At -O1 like the rest: g++
    # then drops the host functions nothing in a shard calls. At -O0 it compiled them all, 56 s for 21 and 48 MB for 10.
    # Cards before sm_80 stay at -O0: their device pass skips launches the host pass compiles, LF_REG_STAGES in af3/src/flash.cuh, and the driver
    # then asks for launchers of kernels that have no code there, which -O1 drops. A part that takes the short compile names its kernels
    # one by one and is at -O1 on such a list too.)
    # (Parts 1-6 go in halves on a wide machine. Part 7 stays whole: its kernels read and write LF_DT_OFF, and each half would have its own copy.)
    pnum="${x##*/kshard}"; pnum="${pnum%_tu.cu}"
    x_stem="${x##*/}"; x_stem="${x_stem%.cu}"
    if [ -n "$wide_af3" ] && [ -n "$use_cut" ] && [ -n "$port_kcut" ] && [[ "$x" == */kshard[1-6]_tu.cu ]] && grep -q LF_KSHARD_EXPLICIT "$x" && grep -q LF_KSHARD_HALF "$port_kcut/$port/src/kshard_forms/$pnum.inc" 2>/dev/null; then
      shard_objs+=("$out.$x_stem.h1.o" "$out.$x_stem.h2.o")
    else
      case "$x" in */kshard*_tu.cu) shard_objs+=("$out.$x_stem.o") ;; *) objs+=("$out.$x_stem.o") ;; esac
    fi
  done
  objs+=(${shard_objs[@]+"${shard_objs[@]}"})
  # Keep the link order above. Start the long compiles first, so that none of them is left alone at the end.
  # (seconds of each file in an sm_90a build of cf-af3, the other files keep their order after these)
  if [ -z "$omit_h90_attn" ] && { [ "$port" = af3 ] || [ "$port" = af2 ]; }; then
    ordered=(${others[@]+"${others[@]}"}); others=()
    while read -r _ x; do others+=("$x"); done < <(
      for x in ${ordered[@]+"${ordered[@]}"}; do
        s=0
        case "${x##*/}" in
          kshard5_tu.cu) s=60 ;;
          kshard1_tu.cu|kshard2_tu.cu|kshard3_tu.cu|kshard4_tu.cu|kshard6_tu.cu|kshard12_tu.cu|tok90_hot_tu.cu) s=55 ;;
          denoisegemm90_tu.cu|denoisegemm90_b_tu.cu|denoisegemm90_c_tu.cu|evoformer_driver_tu.cu|ginw90_many_tu.cu|heads_driver_tu.cu|kshard7_tu.cu|kshard10_tu.cu|kshard11_tu.cu|ofold_driver_tu.cu|pair_driver_tu.cu) s=45 ;;
          atom90_tu.cu|diffusion_driver_tu.cu|flash90_4x4_16_gated_exact_tu.cu|flash90_4x4_8_hot_tu.cu|flash90_d32_tu.cu|tok90_tu.cu) s=40 ;;
          flash90_4x4_16_l64_tu.cu|flash90_d64_tu.cu|ginw90_tu.cu|gout90_bias_tu.cu|gout90_gin_bias_tu.cu|tinw90_tu.cu|tout90_tu.cu|toutw90_tu.cu) s=35 ;;
          flash90_4x4_16_gated_tu.cu|flash90_4x4_16_l32_b_tu.cu|\
          flash90_4x4_8_gated_e0_tu.cu|flash90_4x4_8_l32_e1_tu.cu|gout90_tu.cu|kshard8_tu.cu|trunk_driver_tu.cu) s=30 ;;
          flash90_4x2_16_tu.cu|flash90_4x4_8_tu.cu|flash90_d1664_tu.cu|flash90_long_4x2_16_tu.cu|flash90_med_nogate_tu.cu|gout90_gin_tu.cu|upswiglu90_tu.cu) s=27 ;;
          flash90_4x4_16_hot_tu.cu|flash90_4x4_16_l32_tu.cu|flash90_4x4_8_gated_hot_tu.cu|flash90_4x4_8_gated_tu.cu|\
          flash90_4x4_8_l32_tu.cu|flash90_4x4_8_l48_e1_tu.cu|\
          flash90_4x4_8_l48_tu.cu|flash90_4x4_8_l64_e1_tu.cu|flash90_d32_gated_tu.cu|flash90_d64_2x2_tu.cu|flash90_med_gated_tu.cu|\
          kshard9_tu.cu|tin90_tu.cu|tokw8_tu.cu|tout90_hot_tu.cu) s=25 ;;
          flash90_4x4_16_l48_tu.cu|flash90_4x4_16_tu.cu|flash90_4x4_8_e0_tu.cu|flash90_4x4_8_l64_tu.cu|\
          flash90_seer_wide_tu.cu|flash90_short_gated_tu.cu|glu90_wide.cu|glu90_wide_tu.cu|gout90_hot_tu.cu|\
          ofold_flash80_tu.cu|opmfused90_tu.cu|tok90_e8_tu.cu) s=20 ;;
          flash90_d64v8_tu.cu|flash90_seer_d64_tu.cu|flash90_short_nogate_tu.cu|trioutin16_tu.cu) s=15 ;;
          flash90_keepkv_tu.cu|glu90_tu.cu|msapwa90_tu.cu) s=10 ;;
        esac
        printf '%s %s\n' "$s" "$x"
      done | sort -s -k1,1nr)
  elif [ "$port" = af3 ]; then
    ordered=(${others[@]+"${others[@]}"}); others=()
    while read -r _ x; do others+=("$x"); done < <(
      for x in ${ordered[@]+"${ordered[@]}"}; do
        s=0
        case "${x##*/}" in
          mx8grid12_1pbig_tu.cu) s=52 ;;
          mx8grid12_tu.cu) s=25 ;;
          mx8grid12_mpfa_tu.cu) s=10 ;;
          kshard2_tu.cu) s=60 ;;
          kshard1_tu.cu|kshard3_tu.cu) s=58 ;;
          kshard6_tu.cu) s=55 ;;
          kshard7_tu.cu|kshard10_tu.cu|kshard11_tu.cu|kshard12_tu.cu) s=50 ;;
          heads_driver_tu.cu) s=45 ;;
          kshard5_tu.cu|pair_driver_tu.cu) s=42 ;;
          kshard4_tu.cu|diffusion_driver_tu.cu) s=40 ;;
          trunk_driver_tu.cu|ofold_driver_tu.cu) s=35 ;;
          mx8triin12_tu.cu) s=30 ;;
          kshard8_tu.cu|kshard9_tu.cu) s=20 ;;
        esac
        printf '%s %s\n' "$s" "$x"
      done | sort -s -k1,1nr)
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
      mkdir -p "$retry_dir/full" "$retry_dir/lock" || exit 1
      subpids=()
      driver_mib=4608
      # (a driver with parts has an empty device pass)
      [ ! -f "src/kshard1_tu.cu" ] || driver_mib=2560
      stub=(); case "$port" in af3|af2|ef2|bioemu2|rfd4p|plm|msap) stub=(${gstub[@]+"${gstub[@]}"}) ;; esac
      driver_how=compile_obj; driver_src="src/$port.cu"
      case "$port" in
        af3|af2|ef2|bioemu2|msap|rfd4p)
          if [ -n "$use_dcut" ] && [ -n "$dcut" ]; then
            driver_how=cut_driver; driver_src="$here/$port/src/$port.cu"
          fi ;;
      esac
      wide_driver_def=(); [ -z "$heads_split" ] || wide_driver_def=(-DLF_AF3_HEADS_SPLIT=1)
      [ -z "$models" ] || [ "$port" != af3 ] || wide_driver_def+=("-DLF_BUILD_MODELS=${models// /:}")
      start_build_job "$driver_mib" "$driver_how" "$out.o" "$driver_src" $prio nvcc -O1 -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} ${stub[@]+"${stub[@]}"} \
        --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
        ${target_defs[@]+"${target_defs[@]}"} ${af2_only_flag[@]+"${af2_only_flag[@]}"} ${wide_driver_def[@]+"${wide_driver_def[@]}"} ${defines[@]+"${defines[@]}"} >> "$log" 2>&1 || { wait; exit 1; }
      subpids+=("$build_pid")
      for x in ${others[@]+"${others[@]}"}; do
        case "${x##*/}" in
          diffusion_driver_tu.cu|trunk_driver_tu.cu|pair_driver_tu.cu|heads_driver_tu.cu|evoformer_driver_tu.cu) unit_mib=2048 ;;
          ofold_driver_tu.cu) unit_mib=1536 ;;
          kshard*_tu.cu)
            unit_mib=4608; case "$port" in ef2|msap) unit_mib=7168 ;; rfd4p) unit_mib=5632 ;; esac ;;
          denoisegemm90_tu.cu|denoisegemm90_b_tu.cu|denoisegemm90_c_tu.cu|ef2gemm90_tu.cu|ef2gemm90_b_tu.cu|ginw90_tu.cu|ginw90_many_tu.cu) unit_mib=3072 ;;
          flash90_4x4*|flash90_long*) unit_mib=2560 ;;
          *) unit_mib=1024 ;;
        esac
        inc=(); [ "${x##*/}" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax")
        # (their shared state a thread's own, as cf-af2 has it for --multi: af2.cu's LF_TLS)
        opt=-O1; case "$port:$x" in af2:*/af3/src/*) inc=(-DLF_TLS=thread_local ${af2_only_flag[@]+"${af2_only_flag[@]}"}) ;; *:*/kshard*_tu.cu) inc=(${gstub[@]+"${gstub[@]}"} ${af2_only_flag[@]+"${af2_only_flag[@]}"}); case "$archflags" in *sm_7[0-9]*) [ -n "$port_kcut" ] && [[ "$x" == */kshard[0-9]*_tu.cu ]] && grep -q LF_KSHARD_EXPLICIT "$x" || opt=-O0 ;; esac ;; af3:*/diffusion_driver_tu.cu|af3:*/trunk_driver_tu.cu|af3:*/pair_driver_tu.cu|af3:*/heads_driver_tu.cu|af3:*/ofold_driver_tu.cu|ef2:*/trunk_driver_tu.cu|ef2:*/heads_driver_tu.cu) inc=(${gstub[@]+"${gstub[@]}"}) ;; af2:*/evoformer_driver_tu.cu) inc=(${gstub[@]+"${gstub[@]}"} ${af2_only_flag[@]+"${af2_only_flag[@]}"}) ;; esac
        # The same sources have separate objects in the two ports. LF_AF2_ONLY is unset in joint builds.
        case "$port:${x##*/}" in
          af2:tout90_tu.cu|af2:tout90_hot_tu.cu) inc+=(-DLF_TOUT90_AF2=1) ;;
        esac
        cmd=($prio nvcc $opt -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} --default-stream per-thread $fast
          ${cupti[@]+"${cupti[@]}"} ${target_defs[@]+"${target_defs[@]}"} ${defines[@]+"${defines[@]}"})
        if [ "${x##*/}" = ofold_driver_tu.cu ]; then case " $models_omit " in *" kshard9_tu.cu "*) cmd+=(-DLF_BUILD_NO_OFOLD=1) ;; esac; fi
        if [ -n "$omit_h90_attn" ] && [ "${x##*/}" = flash90_4x4_8_tu.cu ]; then
          cmd+=(-DLF_BUILD_NO_FL90_TAILS=1)
        fi
        x_stem="${x##*/}"; obj="$out.${x_stem%.cu}.o"; how=compile_obj
        pnum="${x##*/kshard}"; pnum="${pnum%_tu.cu}"
        if [ -n "$wide_af3" ] && [ -n "$use_cut" ] && [ -n "$port_kcut" ] && [[ "$x" == */kshard[1-6]_tu.cu ]] && grep -q LF_KSHARD_EXPLICIT "$x" && grep -q LF_KSHARD_HALF "$port_kcut/$port/src/kshard_forms/$pnum.inc" 2>/dev/null; then
          full_mib=$unit_mib
          start_build_job 2048 listed_shard_half "$obj" "${obj%.o}.h1.o" "$x" "${cmd[@]}" ${inc[@]+"${inc[@]}"} -DLF_KSHARD_HALF=1 >> "$log" 2>&1 || { wait; exit 1; }
          subpids+=("$build_pid")
          start_build_job 2048 listed_shard_half "$obj" "${obj%.o}.h2.o" "$x" "${cmd[@]}" ${inc[@]+"${inc[@]}"} -DLF_KSHARD_HALF=2 >> "$log" 2>&1 || { wait; exit 1; }
          subpids+=("$build_pid")
          continue
        elif [ -n "$use_cut" ] && [ -n "$port_kcut" ] && [[ "$x" == */kshard[0-9]*_tu.cu ]] && grep -q LF_KSHARD_EXPLICIT "$x"; then
          # AF2's Blackwell selector changes flash8hSm12K's signature.
          # Skip its incompatible default list, keeping the full source and memory ticket.
          case "$port:${x##*/} ${defines[*]-} ${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-} " in
            af2:kshard5_tu.cu\ *-DLF_AF2_SEER_SM12=1\ *|af2:kshard5_tu.cu\ *-DLF_AF2_SEER_SM12\ *) ;;
            *) how=listed_shard full_mib=$unit_mib unit_mib=2816 ;;
          esac
        elif [ -n "$use_dcut" ] && [ -n "$dcut" ] && [[ "$port:${x##*/}" == af3:trunk_driver_tu.cu || "$port:${x##*/}" == af3:pair_driver_tu.cu || "$port:${x##*/}" == af3:heads_driver_tu.cu || "$port:${x##*/}" == af3:diffusion_driver_tu.cu || "$port:${x##*/}" == af3:ofold_driver_tu.cu || "$port:${x##*/}" == af2:evoformer_driver_tu.cu || "$port:${x##*/}" == ef2:trunk_driver_tu.cu || "$port:${x##*/}" == ef2:heads_driver_tu.cu ]]; then
          how=cut_driver
        fi
        # AF2 needs its own object if --models left that source out of AF3.
        # There is no shared object to poll for, even when both preprocess the same.
        if [ -n "$share_key" ] && [ "$share_key" = "$unit_key" ] &&
           [[ $x == "$here"/af3/src/flash90*.cu && " $models_omit " != *" ${x##*/} "* ]]; then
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
    && { [ -n "$incremental" ] || rm -f "$out.o" "$out".*.o "$out.o.stamp" "$out".*.o.stamp "$out.o.depcache" "$out".*.o.depcache; } \
    && rm -f "$out.arch" && mv "$out.building" "$out" && echo "$stamp" > "$out.arch" && echo "built $port for $arch_label" >> "$log" \
    || { echo "FAILED $port for $arch_label" >> "$log"; exit 1; } ) &
  pids+=($!)
  [ "$port" != af3 ] || share_pid="$!"
done
[ ${#building[@]} = 0 ] || echo "compiling ${building[*]} for $arch_label - a few minutes (log: $log)"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
[ $status = 0 ] || { echo "native build failed - $log:" >&2; tail -20 "$log" >&2; exit 1; }
[ ${#building[@]} = 0 ] || echo "built ${building[*]}"
[ ${#ready[@]} = 0 ] || echo "up to date: ${ready[*]}"
exit 0
