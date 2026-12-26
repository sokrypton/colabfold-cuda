#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [plm] [af2] [ef2] [bioemu2] [rfd4p] [msap]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# The featurisers (cpp/featurise: host C++, a job JSON in and each port's input out, and the weight fetcher) are
# built first and always. Each port is compiled for the card nvidia-smi reports (sm_75 a T4, sm_89 an L4, sm_80 an
# A100), in parallel, each to a temporary file moved into place only when whole, so cf-<port> is either absent or a
# finished binary. A port already built for this card from these sources is left alone. While a build runs,
# /tmp/localfold-cuda-build holds this script's pid (LocalFold's Colab worker waits on it); the log is
# /tmp/localfold-cuda-build.log.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where CUPTI's header is looked for (default: the nvcc on the PATH's)
# A TEST build only: --define=NAME[=VALUE] (repeatable) compiles the ports with -DNAME[=VALUE] - the shared-scratch
# proof (af3/src/common.cuh, LF_SCRATCH_PROOF; dev/scratch_proof.py), never a shipped binary's.
# No environment variable is read: every setting is one of these flags.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# cpp/ is the submodule sokrypton/colabfold-cpp: a clone without --recursive (or a tarball made without
# git ls-files --recurse-submodules) has it empty
[ -f "$here/cpp/featurise/featurise.cpp" ] || { echo "cpp/ is empty: run  git submodule update --init  (it is sokrypton/colabfold-cpp)" >&2; exit 1; }
archs=""; rpath_dir=""; cuda_home=""; ports=(); defines=()
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --rpath=?*) rpath_dir="${a#--rpath=}" ;;
    --cuda-home=?*) cuda_home="${a#--cuda-home=}" ;;
    --define=?*) defines+=("-D${a#--define=}") ;;
    --*) echo "unknown flag $a (--archs=\"<cc> ...\", --rpath=<dir>, --cuda-home=<dir>, --define=NAME[=VALUE], each with a value)" >&2; exit 1 ;;
    *) ports+=("$a") ;;
  esac
done
for a in $archs; do
  case "$a" in *[!0-9a]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
done
[ ${#ports[@]} -gt 0 ] || ports=(af3 af2 ef2)
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|plm|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, plm, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
done
cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a   # (a B200: the arch-specific target, which carries the tcgen05 kernels)
[ "$cc" = 90 ] && arch=sm_90a     # (an H100/H200: the arch-specific target, which carries the wgmma kernels - ef2/src/triin90.cuh)
archflags="-arch=$arch"
if [ -n "$archs" ]; then           # every listed card's SASS, and the newest's PTX for a card newer still
  # (90 as sm_90a: the wgmma kernels; the PTX for newer cards below stays plain compute_<last>, which a 9.0-only kernel is never launched from)
  # (--threads 0 compiles the architectures in parallel; the LINK goes without it, because CUDA 13.0's parallel device
  # link of more than one object loses its own temp file: "nvlink fatal: Could not read file ..._dlink.reg.c")
  archflags="--threads 0"; for a in $archs; do t=$a; [ "$a" = 90 ] && t=90a; archflags+=" -gencode arch=compute_$t,code=sm_$t"; done
  archflags+=" -gencode arch=compute_${archs##* },code=compute_${archs##* }"
  arch="sm_${archs// /,sm_}"; cc="multi"
fi
rpath=(); [ -z "$rpath_dir" ] || rpath=(-Xlinker -rpath -Xlinker "$rpath_dir")
# CUPTI's header (af3/src/profile.cuh; the library itself is loaded only for --profile): NVIDIA's runfile and .deb
# toolkits put it in <cuda>/extras/CUPTI/include, which nvcc does not search; a conda toolkit has it in include/.
cupti=(); nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
for root in "$cuda_home" "${nvcc_bin:+$(dirname "$(dirname "$nvcc_bin")")}"; do
  [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ] && { cupti=(-I"$root/extras/CUPTI/include"); break; }
done
# nvcc's own optimiser in one piece: with --split-compile 0 the module is cut in as many pieces as the machine has cores, so
# the same source gives other machine code on another machine, and the count is part of a port's stamp (upstream 12b69d66).
# The count asked for is fixed at 1 rather than left to the machine.
nvccsplit=1
command -v g++ >/dev/null || { echo "g++ not found: install a C++17 compiler (g++ 9 or newer)" >&2; exit 1; }
marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log
# That flag reaches the device backend as -split-compile=<N>, which some toolkits' llc refuses: CUDA 12.4's prints "Unknown
# command line argument" and then compiles anyway, so no exit code separates an accepted flag from a refused one. Ask the
# toolkit with a three-line translation unit - the flag goes on only where it compiles AND the backend stays quiet -
# instead of keeping a table of versions. A refusing toolkit never sees the flag, so its stamp says splitnone: a tree built
# there is built again on a machine that would honour it, rather than keeping machine code nobody asked for.
# The probe compiles for the architectures this build targets ($archflags, decided above), NOT a hard-coded sm_70: a
# toolkit that no longer compiles Volta (CUDA 13) would then fail the probe and every T4+ build would silently lose the
# flag, which is the opposite of what the probe is for.
splitc=() splitstamp=splitnone
if [ -n "$nvcc_bin" ]; then
  printf '__global__ void scProbe() {}\n' > "$marker.sc.cu"
  if [ -z "$("$nvcc_bin" $archflags --split-compile "$nvccsplit" -c "$marker.sc.cu" -o "$marker.sc.o" 2>&1 | grep -i split-compile)" ] &&
     [ -f "$marker.sc.o" ]; then
    splitc=(--split-compile "$nvccsplit") splitstamp="split$nvccsplit"
  fi
  rm -f "$marker.sc.cu" "$marker.sc.o"
fi
echo $$ > "$marker"; trap 'rm -f "$marker"' EXIT
: > "$log"
pids=()
# the featurisers: ONE binary (cpp/featurise/featurise.cpp) linked as each tool's name (-ldl: zstd.h dlopens the
# decompressor, and before glibc 2.34 - the wheel's manylinux_2_28 - dlopen is libdl's, not libc's), rebuilt when any of its
# sources changed - g++, the host's only compiler need
fstamp="$(cat "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp | sha256sum | cut -c1-16)"
fbin="$here/cpp/featurise/featurise"
if [ ! -x "$fbin" ] || [ "$(cat "$fbin.stamp" 2>/dev/null)" != "$fstamp" ]; then
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread "$here/cpp/featurise/featurise.cpp" -ldl -o "$fbin.building" >> "$log" 2>&1 \
    && mv "$fbin.building" "$fbin" && echo "$fstamp" > "$fbin.stamp" && echo "built the featurisers" >> "$log" \
    || { echo "FAILED the featurisers" >> "$log"; exit 1; } ) &
  pids+=($!)
fi
# ...and the same code as an object each port links (cpp/featurise/standalone.cpp: `af3 --job=...` featurises in
# its own process), by the same g++ with the same flags - so a standalone fold reads the featuriser's own bytes
sobj="$here/cpp/featurise/standalone.o"
if [ ! -f "$sobj" ] || [ "$(cat "$sobj.stamp" 2>/dev/null)" != "$fstamp" ]; then
  rm -f "$sobj.stamp"
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread -c "$here/cpp/featurise/standalone.cpp" -o "$sobj.building" >> "$log" 2>&1 \
    && mv "$sobj.building" "$sobj" && echo "$fstamp" > "$sobj.stamp" \
    || { echo "FAILED the standalone object" >> "$log"; echo failed > "$sobj.stamp"; exit 1; } ) &
  pids+=($!)
fi
for name in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do
  ln -sfn featurise "$here/cpp/featurise/$name"
done
# RFD4-Proteina's featuriser is its OWN binary, not a link to the one above: its pipeline shares
# nothing with AF3's - a contig and a selection language rather than a job of chains - and the only
# code the two have in common is jsmath and the JSON reader, which it includes.
rfbin="$here/cpp/rfd4p/featurise/rfd4p-featurise"
# The stamp hashes every source the featuriser is made of (globbed, so a new header cannot fall outside it). A stamp
# says the sources have not moved, not that this binary came from them: after compiling by hand, rm <binary>.stamp.
rfstamp="$(cat "$here"/cpp/rfd4p/featurise/*.cpp "$here"/cpp/rfd4p/featurise/*.h \
  "$here"/cpp/rfd4p/featurise/*.inc \
  "$here"/cpp/rfd4p/src/assign.h "$here"/cpp/rfd4p/src/superpose.h "$here"/cpp/rfd4p/src/schedule.h \
  "$here"/cpp/rfd4p/src/metrics_tags.h \
  "$here"/cpp/featurise/*.h \
  | sha256sum | cut -c1-16)"
if [ ! -x "$rfbin" ] || [ "$(cat "$rfbin.stamp" 2>/dev/null)" != "$rfstamp" ]; then
  # ...and the same code as an object the fold links, by the same g++ with the same flags, so a
  # `--job` fold reads the featuriser's own bytes.
  # (and the assignment probe beside it, which the gate diffs against output.js's own solver)
  ( g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/assign-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/assign-probe" >> "$log" 2>&1; \
    g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/superpose-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/superpose-probe" >> "$log" 2>&1; \
    g++ -std=c++17 -O2 -ffp-contract=off "$here/cpp/rfd4p/featurise/featurise.cpp" -ldl -o "$rfbin.building" \
      >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off -DRFD4P_FEATURISE_NO_MAIN \
         -c "$here/cpp/rfd4p/featurise/featurise.cpp" -o "$here/cpp/rfd4p/featurise/featurise.o" \
         >> "$log" 2>&1 \
    && mv "$rfbin.building" "$rfbin" && echo "$rfstamp" > "$rfbin.stamp" \
    && echo "built rfd4p-featurise" >> "$log" \
    || { echo "FAILED rfd4p-featurise" >> "$log"; exit 1; } ) &
  pids+=($!)
fi
# (no GPU: the featurisers still build, the ports cannot)
if [ "${ports[*]}" = featurise ]; then
  status=0; for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
  [ $status = 0 ] || { echo "featuriser build failed - $log:" >&2; tail -20 "$log" >&2; }
  exit $status
fi
if [ -z "$cc" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  echo "no NVIDIA GPU (nvidia-smi says nothing) - to build for a card that is not here, name it: --archs=\"80\"" >&2; exit 1; fi
building=(); ready=()
for port in "${ports[@]}"; do
  case "$port" in featurise) continue ;; af3|af2) fast=--use_fast_math ;; plm|ef2|msap|mfold|bioemu2|rfd4p) fast="" ;; *) echo "unknown port $port" >&2; exit 1 ;; esac
  # AF3 - the page's default model, so usually the first fold - at full priority and the others niced: a
  # Colab VM has two cores and three compiles, and the first fold waits only on its own port's binary
  prio=""; [ "$port" = af3 ] || prio="nice -n 10"
  out="$here/cf-$port"
  # (the stamp is the card AND the sources - every port includes af3/src's shared headers - so a
  # checkout that changed a kernel rebuilds rather than keep the last binary)
  # (and the weight walks in cpp/featurise, which af3 and af2 include)
  # (msap is built on ef2's kernels, so their headers are its sources too; it links no featuriser)
  # (bioemu2 is built on them too, and links the featuriser: `cf-bioemu2 --job=...`)
  # (the object a port links, and the stamp file that says it is the current one: the link waits
  # for that stamp, so a featuriser compiling beside it is never linked half-built or stale)
  extra=(); link=("$sobj"); linkstamp="$sobj.stamp"; linkwant="$fstamp"
  [ "$port" != plm ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  [ "$port" != msap ] || { extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu); link=(); }
  # (mfold is Qwen3 on ef2's gemm and swiglu, so their headers are its sources too; it links no featuriser)
  [ "$port" != mfold ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  [ "$port" != bioemu2 ] || extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu)
  [ "$port" != af2 ] || extra=("$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/relax_lib.cu "$here"/cpp/relax/*.h "$here"/cpp/relax/*.inc "$here"/cpp/relax/lbfgs/*)
  # (rfd4p is built on ef2's ops and af3's flash, and links its OWN featuriser object -
  # cpp/rfd4p/featurise, whose pipeline shares nothing with AF3's - so `--job=<spec>` featurises
  # and folds in one process)
  # (its own featuriser's sources are in the stamp too, since cf-rfd4p links that object)
  # (and its .h headers in cpp/rfd4p - metrics.h, oracle.h, symmetry.h - which `src/*.cu*` does not match)
  [ "$port" != rfd4p ] || { extra=("$here"/ef2/src/*.cuh "$here"/cpp/rfd4p/src/*.h "$here"/cpp/rfd4p/featurise/*.cpp \
    "$here"/cpp/rfd4p/featurise/*.h "$here"/cpp/rfd4p/featurise/*.inc); \
    link=("$here/cpp/rfd4p/featurise/featurise.o"); linkstamp="$rfbin.stamp"; linkwant="$rfstamp"; }
  stamp="$arch $splitstamp $rpath_dir ${cupti[*]} ${defines[*]+${defines[*]}} $(cat "$here/$port"/src/*.cu* ${extra[@]+"${extra[@]}"} "$here"/ef2/src/*.inc "$here"/af3/src/*.cuh "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h "$here"/plm/*.cuh "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp | sha256sum | cut -c1-16)"
  if [ -x "$out" ] && [ "$(cat "$out.arch" 2>/dev/null)" = "$stamp" ]; then ready+=("./cf-$port"); continue; fi
  if [ -z "$nvcc_bin" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
    echo "nvcc not found: install the CUDA toolkit (12.x or 13.x, with cuBLAS) and put its bin/ on PATH" >&2; exit 1; fi
  building+=("./cf-$port")
  # (-O1: nvcc's -O is the HOST code's level - the device code is optimised either way, its SASS byte-identical
  # - and host -O3 was 40% of AF3's compile for no measurable run time; -O0 costs a fold 7%)
  # (compiled to an object while standalone.o builds, then linked once it has)
  # (a port's other src/*.cu - af2's fp8pair.cu - compiled as units of their own and linked: a kernel's code depends on the
  # size of the unit it is compiled in, af2/src/fp8pair.cuh)
  others=(); for x in "$here/$port"/src/*.cu; do [ "$(basename "$x")" = "$port.cu" ] || others+=("$x"); done
  # (msap and bioemu2 run ef2's trunk, whose e4m3 triangle kernels are a unit of ef2's own - fp8tri.cu - linked in too)
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  # (af2 links omm's relax - AlphaFold2's amber relax, cf-af2 --relax - as a unit of its own: the CUDA backend in
  # omm/relax, the shared code in cpp/relax, both on its include path)
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu")
  ( cd "$here/$port" && $prio nvcc -O1 -std=c++17 $archflags ${splitc[@]+"${splitc[@]}"} --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} ${defines[@]+"${defines[@]}"} -c src/$port.cu \
      -o "$out.o" >> "$log" 2>&1 \
    && for x in ${others[@]+"${others[@]}"}; do inc=(); [ "$(basename "$x")" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax"); \
         $prio nvcc -O1 -std=c++17 $archflags ${splitc[@]+"${splitc[@]}"} --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
         ${defines[@]+"${defines[@]}"} ${inc[@]+"${inc[@]}"} -c "$x" -o "$out.$(basename "$x" .cu).o" >> "$log" 2>&1 || exit 1; done \
    && until [ ${#link[@]} = 0 ] || [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ]; do
         [ "$(cat "$linkstamp" 2>/dev/null)" != failed ] || { echo "FAILED $port: no featuriser object" >> "$log"; exit 1; }
         grep -q "FAILED rfd4p-featurise" "$log" 2>/dev/null && [ "$port" = rfd4p ] && { echo "FAILED $port: no featuriser object" >> "$log"; exit 1; }
         sleep 1; done \
    && nvcc ${archflags/--threads 0/} "$out.o" $(for x in ${others[@]+"${others[@]}"}; do printf '%s ' "$out.$(basename "$x" .cu).o"; done) ${link[@]+"${link[@]}"} -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1 \
    && rm -f "$out.o" "$out".*.o && mv "$out.building" "$out" && echo "$stamp" > "$out.arch" && echo "built $port for $arch" >> "$log" \
    || { echo "FAILED $port for $arch" >> "$log"; exit 1; } ) &
  pids+=($!)
done
[ ${#building[@]} = 0 ] || echo "compiling ${building[*]} for $arch - a few minutes (log: $log)"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
[ $status = 0 ] || { echo "native build failed - $log:" >&2; tail -20 "$log" >&2; exit 1; }
[ ${#building[@]} = 0 ] || echo "built ${building[*]}"
[ ${#ready[@]} = 0 ] || echo "up to date: ${ready[*]}"
exit 0
