#!/usr/bin/env bash
# build.sh compiles an attention unit that af3 and af2 both link once (hold_object, take_or_compile). Fake compilers, no GPU.
set -euo pipefail
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
here="$(cd "$(dirname "$0")/.." && pwd)"; TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
sandbox() {
  local r="$TMP/$1"
  mkdir -p "$r"/{af3,af2,ef2,rfd4p}/src "$r"/cpp/featurise "$r"/cpp/rfd4p/{featurise,src} "$r"/omm/relax "$r"/cpp/relax "$r"/bin
  sed "s|/tmp/localfold-cuda-build|$r/build-marker|g" "$here/build.sh" > "$r/build.sh"
  for f in cpp/featurise/{featurise.cpp,standalone.cpp,a.h,a.inc} cpp/rfd4p/featurise/{featurise.cpp,a.h,a.inc,assign-probe.cpp,superpose-probe.cpp} \
           cpp/rfd4p/src/{assign.h,superpose.h,schedule.h,metrics_tags.h} cpp/a.h ef2/src/{a.inc,a.cuh} af3/src/{a.cuh,a.h} omm/relax/relax_lib.cu \
           af3/src/{af3,flash90_one_tu,flash90_two_tu,gout90_tu,tout90_tu,tout90_hot_tu,opmfused90_tu}.cu af2/src/{af2,kshard1_tu}.cu ef2/src/ef2.cu rfd4p/src/rfd4p.cu af3/src/glu256_80_tu.cu; do echo "// $f" > "$r/$f"; done
  echo '#ifdef LF_TLS' >> "$r/af3/src/flash90_two_tu.cu"
  printf '%s\n' '#!/bin/sh' 'exit 1' > "$r/bin/nvidia-smi"
  cat > "$r/bin/g++" <<'E'
#!/usr/bin/env bash
out=""; while [ $# -gt 0 ]; do if [ "$1" = -o ]; then out="$2"; shift; fi; shift; done
[ -z "$out" ] || { echo object > "$out"; chmod +x "$out"; }
E
  cat > "$r/bin/nvcc" <<'E'
#!/usr/bin/env bash
dir="$(dirname "$0")"; argv=("$@"); all=" $* "; src=""; out=""; dep=""; quoted=""
for arg in "$@"; do [ "$arg" != "-DNAME=two words" ] || quoted=1; done
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift ;; -MF) dep="$2"; shift ;; *.cu) src="$1" ;; esac; shift; done
if [[ $all == *" -E "* ]]; then cat "$src"; ! grep -q LF_TLS "$src" || [[ $all != *LF_TLS* ]] || echo differs; exit 0; fi
if [ -n "$dep" ]; then
  echo "qb-unit : $src" > "$dep"; [[ $all != *" -M "* ]] || exit 0
fi
if [ -e "$dir/retry" ]; then
  scenario="$(cat "$dir/retry")"
  if [[ "$src" == */kshard*_tu.cu ]]; then
    part="${src##*/kshard}"; part="${part%_tu.cu}"
    mode=full; [[ "$all" != *" -DLF_KSHARD_EXPLICIT=1 "* ]] || mode=short     # (neither define: an ordinary unit, as in a list with an sm_7x card)
    echo "$part $mode" >> "$dir/shards"
    [[ "$all" != *" -O0 "* ]] || echo "$part $mode" >> "$dir/shards_O0"
    # (the short form comes from the copy without host bodies, the full form from the sources)
    case "$mode:$src" in short:*cut/af3/src/*|short:*/.kcut/v1/af3/src/*|short:*cut_w/af3/src/*|short:*/.kcut/v1w/af3/src/*|full:"${dir%/bin}"/af3/src/*) ;; *) echo "$mode part from $src" >&2; exit 1 ;; esac
    [ -n "$quoted" ] || exit 1
    if [ "$scenario" = wide_missing ]; then
      case "$mode:${out%.building}:$all" in
        short:*.h1.o:*" -DLF_KSHARD_HALF=1 "*|short:*.h2.o:*" -DLF_KSHARD_HALF=2 "*) ;;
        full:*.kshard2_tu.o:*) [[ $all == *" -DLF_KSHARD_EXPLICIT=0 "* && $all != *" -DLF_KSHARD_HALF"* && $all != *" -O1 "* ]] || exit 1 ;;
        *) exit 1 ;;
      esac
    fi
    if [[ "$part" == 1 && ( "$scenario" == broken || ( "$scenario" == compile && "$mode" == short ) ) ]]; then exit 1; fi
    echo "$mode" > "$out"; exit 0
  elif [[ "$out" == */cf-af3.building ]]; then
    echo link >> "$dir/links"
    if [[ "$scenario" == unrelated ]]; then echo 'no space left' >&2; exit 1; fi
    if [[ "$scenario" == wide_missing ]]; then
      # Validate the actual object list. A full object on disk alone proves little.
      parts=""
      for obj in "${argv[@]}"; do
        case "$obj" in *.kshard[12]_tu.*) parts+=" ${obj##*.kshard}" ;; esac
      done
      if [ "$(wc -l < "$dir/links")" = 1 ]; then
        [[ "$parts" == " 1_tu.h1.o 1_tu.h2.o 2_tu.h1.o 2_tu.h2.o" ]] || exit 1
        echo "undefined reference to 'void aa::two<3>(int)'" >&2
        exit 1
      fi
      [[ "$parts" == " 1_tu.h1.o 1_tu.h2.o 2_tu.o" ]] || exit 1
    fi
    if [[ "$scenario" == missing || "$scenario" == permanent ]]; then
      if [[ "$scenario" == permanent || "$(cat "${out%.building}.kshard2_tu.o")" != full ]]; then
        echo "undefined reference to 'void aa::two<2>(int)'" >&2
        echo "undefined reference to 'void aa::two<2>(int)'" >&2
        echo "undefined reference to 'void aa::two<3>(int)'" >&2
        exit 1
      fi
    elif [[ "$scenario" == new ]]; then
      for f in "${out%.building}".kshard*_tu.o; do
        [[ "$(cat "$f")" == full ]] || { echo 'ld.lld: error: undefined symbol: aa::brandNew<1>()' >&2; exit 1; }
      done
    fi
  fi
fi
if [ -n "$src" ]; then
  port=af3; [[ $all != *LF_TLS* && $out != *cf-af2* ]] || port=af2; [[ $out != *cf-ef2* ]] || port=ef2; [[ $out != *cf-rfd4p* ]] || port=rfd4p
  [[ $out != *cf-bioemu2* ]] || port=bioemu2
  echo "$port $(basename "$src" .cu)" >> "$dir/calls"
  if [[ $all == *" -DLF_BUILD_NO_H90_ATTN=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no90"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM120=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no120"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM100=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no100"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM89_120=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no89_120"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM90PLUS=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no90plus"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM89=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no89"; fi
  if [[ $all == *" -DLF_BUILD_NO_FG2R64_ADA=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/nofg64"; fi
  if [[ $all == *" -DLF_BUILD_NO_SM86=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no86"; fi
  if [[ $all == *" -DLF_AF2_ONLY=1 "* ]]; then echo "$(basename "$src" .cu)" >> "$dir/only"; fi
  if [[ $all == *" -DLF_TOUT90_AF2=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/tout_af2"; fi
  if [[ $all == *" -DLF_AF3_HEADS_SPLIT=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/heads_split"; fi
  if [[ $all == *" -DLF_KSHARD_HALF=1 "* ]]; then echo "$port $(basename "$src" .cu) h1" >> "$dir/halves"; fi
  if [[ $all == *" -DLF_KSHARD_HALF=2 "* ]]; then echo "$port $(basename "$src" .cu) h2" >> "$dir/halves"; fi
  if [ -f "$dir/fail" ] && [ "$port $(basename "$src" .cu)" = "$(cat "$dir/fail")" ]; then exit 1; fi
fi
[ -z "$out" ] || { echo "$port" > "$out"; chmod +x "$out"; }
E
  chmod +x "$r"/bin/*; echo "$r"
}
run() { local r="$1"; shift; : > "$r/bin/calls"; PATH="$r/bin:/usr/bin:/bin" timeout 60 bash "$r/build.sh" --archs="${test_archs:-90a}" "$@" > "$r/out" 2>&1; }
calls() { grep flash90 "$1/bin/calls" | sort | paste -sd';' || true; }
af2_tout_units() { sort "$1/bin/tout_af2" | paste -sd';'; }
want() { [ "$2" = "$3" ] || { echo "FAIL $1: $2, not $3" >&2; exit 1; }; }

both() {        # the unit of one text once, the other twice, whatever the order of the ports; both programs are there
  local r; r="$(sandbox both)"; run "$r" af2 af3 || { cat "$r/out" "$r/build.log"; exit 1; }
  if grep -Fq 'kshard_forms/*.inc' "$r/out"; then echo 'FAIL: unmatched kernel list glob' >&2; exit 1; fi
  [ ! -s "$r/bin/only" ] || { echo "FAIL: LF_AF2_ONLY in shared build" >&2; exit 1; }
  want "joint AF2 output units" "$(af2_tout_units "$r")" "af2 tout90_hot_tu;af2 tout90_tu"
  want both "$(calls "$r")" "af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af3" ] && [ -x "$r/cf-af2" ]; want "left over" "$(ls -d "$r"/.jobs.* "$r"/cf-*.o 2>/dev/null || true)" ""
  local rf="$r/cpp/rfd4p/featurise"
  [ ! -e "$rf/rfd4p-featurise" ] || { echo "FAIL: af2 af3 built the RFD4-Proteina tool" >&2; exit 1; }
  run "$r"
  [ -x "$rf/rfd4p-featurise" ] && [ -x "$rf/assign-probe" ] && [ -x "$rf/superpose-probe" ] ||
    { echo "FAIL: default build skipped the RFD4-Proteina tools" >&2; exit 1; }
}
alone() {       # af2 alone, and af2 beside an af3 that is up to date, compile their own
  local r; r="$(sandbox alone)"; run "$r" af2; want alone "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu"
  want "standalone AF2" "$(grep -E '^(af2|kshard1_tu|flash90_one_tu)$' "$r/bin/only" | sort | paste -sd';')" "af2;flash90_one_tu;kshard1_tu"
  want "standalone AF2 output units" "$(af2_tout_units "$r")" "af2 tout90_hot_tu;af2 tout90_tu"
  run "$r" af3; want "af3 alone" "$(calls "$r")" "af3 flash90_one_tu;af3 flash90_two_tu"
  echo '// edited' >> "$r/af2/src/af2.cu"; run "$r" af3 af2; want "af3 ready" "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu"
}
failing() {     # af3 fails on the unit: af2 compiles its own, and the build fails
  local r; r="$(sandbox failing)"; echo "af3 flash90_one_tu" > "$r/bin/fail"
  if run "$r" af3 af2; then echo "FAIL: a failed af3 passed" >&2; exit 1; fi
  want failing "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af2" ] && [ ! -e "$r/cf-af3" ]
}
options() {     # same preprocessed source, different code generation in each port
  local r; r="$(sandbox options)"
  echo "--maxrregcount=64" > "$r/af3/options"
  echo "--maxrregcount=80" > "$r/af2/options"
  NVCC_APPEND_FLAGS=--options-file=options run "$r" af3 af2
  want options "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af3" ] && [ -x "$r/cf-af2" ]
}
targets() {
  local r test_archs
  r="$(sandbox targets)"
  for f in flash90_4x4_8_tu flash90_4x4_8_hot_tu flash90_4x4_16_hot_tu flash90_long flash90_d32_tu tok90_tu tokw8_tu kshard1_tu diffusion_driver_tu \
           gout90_{hot,bias,gin,gin_bias}_tu {ginw90,ginw90_many,tinw90,toutw90,atom90,upswiglu90}_tu ada384_{attn,pair,trans}_tu \
           opmfused90_tu glu90_tu denoisegemm90_tu denoisegemm90_b_tu denoisegemm90_c_tu tin90_tu st90_tu msapwa90_tu goutw90_tu chai_triout90_tu \
           mpfa12_tu mx8grid12_tu mx8grid12_1pbig_tu mx8grid12_mpfa_tu mx8tri12_tu mx8wide12_tu tc5attn2_tu tc5f16_tu tc5grid128_tu tc5wide_tu dtf16_12_tu fg2r64_sm12_tu fg2r64l2_tu gin8h12_tu opmfused12_tu diff_ada_fp8_tu fg2r64_ada_tu fg2r86_tu flash8_ada_tu gout_trans8h_ada_tu; do
    echo "// $f" > "$r/af3/src/$f.cu"
  done
  local extra=' (gout90(_hot|_bias|_gin|_gin_bias)?|tout90(_hot)?|ginw90(_many)?|tinw90|toutw90|atom90|upswiglu90|opmfused90|glu90|denoisegemm90|denoisegemm90_b|denoisegemm90_c|tin90|st90|msapwa90|goutw90|chai_triout90)_tu$'
  test_archs="80 89 120"
  run "$r" af3 af2
  if grep -E "$extra" "$r/bin/calls"; then return 1; fi
  want "Ada still linked" "$(grep -Ec ' ada384_(attn|pair|trans)_tu$' "$r/bin/calls")" 3
  # The root holds the dispatcher. Blackwell's selector itself lives in the hot unit.
  want "8-bit dispatcher" "$(grep -c ' flash90_4x4_8_tu$' "$r/bin/calls")" 1
  want "Blackwell selector" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/calls")" 1
  want "selector target flags" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/no90")" 1
  if grep -Eq ' (flash90_4x4_16_hot_tu|flash90_long|flash90_d32_tu|tok90_tu|tokw8_tu)$' "$r/bin/calls"; then return 1; fi
  want stubs "$(grep -E ' (af[23]|kshard1_tu|diffusion_driver_tu)$' "$r/bin/no90" | sort | paste -sd';')" \
    "af2 af2;af2 kshard1_tu;af3 af3;af3 diffusion_driver_tu;af3 kshard1_tu"
  : > "$r/bin/no90"
  test_archs="80 90a 120"
  run "$r" af3 af2
  [ ! -s "$r/bin/no90" ]
  want "mixed Hopper units" "$(grep -E "$extra" "$r/bin/calls" | awk '{print $2}' | sort -u | wc -l)" 23
  want "mixed hot unit" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/calls")" 1
  want mixed "$(grep -Ec ' (flash90_4x4_16_hot_tu|flash90_long|flash90_d32_tu|tok90_tu|tokw8_tu)$' "$r/bin/calls")" 5
  test_archs=89
  NVCC_APPEND_FLAGS="-gencode arch=compute_90a,code=sm_90a" run "$r" af3
  [ ! -s "$r/bin/no90" ]
  want appended "$(grep -Ec ' (tok90_tu|tokw8_tu)$' "$r/bin/calls")" 2
  want "external Hopper target" "$(grep -Ec "$extra" "$r/bin/calls")" 23
  test_archs=80
  run "$r" af2
  if grep -E "$extra" "$r/bin/calls"; then return 1; fi
  want "standalone AF2 stubs" "$(grep -c '^af2 af2$' "$r/bin/no90")" 1
  : > "$r/bin/no120"
  test_archs="80"
  run "$r" af3
  if grep -Eq ' (mpfa12_tu|mx8grid12_tu|mx8grid12_1pbig_tu|mx8grid12_mpfa_tu|mx8tri12_tu|mx8wide12_tu|fg2r64l2_tu)$' "$r/bin/calls"; then return 1; fi
  want "sm80 no120 flag" "$(grep -c '^af3 af3$' "$r/bin/no120")" 1
  : > "$r/bin/no120"
  test_archs="80 120a"
  run "$r" af3
  [ ! -s "$r/bin/no120" ]
  want "sm120 kept" "$(grep -Ec ' (mpfa12_tu|mx8grid12_tu|mx8grid12_1pbig_tu|mx8grid12_mpfa_tu|mx8tri12_tu|mx8wide12_tu|fg2r64l2_tu)$' "$r/bin/calls")" 7
  test_archs=80
  NVCC_APPEND_FLAGS="-gencode arch=compute_120a,code=sm_120a" run "$r" af3
  [ ! -s "$r/bin/no120" ]
  want "sm120 appended" "$(grep -Ec ' (mpfa12_tu|mx8grid12_tu|mx8grid12_1pbig_tu|mx8grid12_mpfa_tu|mx8tri12_tu|mx8wide12_tu|fg2r64l2_tu)$' "$r/bin/calls")" 7
  : > "$r/bin/no100"
  test_archs="80"
  run "$r" af3
  if grep -Eq ' (tc5attn2_tu|tc5f16_tu|tc5grid128_tu|tc5wide_tu)$' "$r/bin/calls"; then return 1; fi
  want "sm80 no100 flag" "$(grep -c '^af3 af3$' "$r/bin/no100")" 1
  : > "$r/bin/no100"
  test_archs="80 100a"
  run "$r" af3
  [ ! -s "$r/bin/no100" ]
  want "sm100 kept" "$(grep -Ec ' (tc5attn2_tu|tc5f16_tu|tc5grid128_tu|tc5wide_tu)$' "$r/bin/calls")" 4
  test_archs=80
  NVCC_APPEND_FLAGS="-gencode arch=compute_100a,code=sm_100a" run "$r" af3
  [ ! -s "$r/bin/no100" ]
  want "sm100 appended" "$(grep -Ec ' (tc5attn2_tu|tc5f16_tu|tc5grid128_tu|tc5wide_tu)$' "$r/bin/calls")" 4
  : > "$r/bin/no89_120"; : > "$r/bin/no90plus"
  test_archs="80"
  run "$r" af3
  if grep -Eq ' (dtf16_12_tu|fg2r64_sm12_tu|gin8h12_tu|opmfused12_tu)$' "$r/bin/calls"; then return 1; fi
  want "sm80 no89_120" "$(grep -c '^af3 af3$' "$r/bin/no89_120")" 1
  want "sm80 no90plus" "$(grep -c '^af3 af3$' "$r/bin/no90plus")" 1
  : > "$r/bin/no89_120"; : > "$r/bin/no90plus"
  test_archs="89"
  run "$r" af3
  [ ! -s "$r/bin/no89_120" ]
  want "sm89 keeps gin8h12" "$(grep -Ec ' gin8h12_tu$' "$r/bin/calls")" 1
  want "sm89 omits opm12" "$(grep -Ec ' opmfused12_tu$' "$r/bin/calls")" 0
  : > "$r/bin/no89_120"; : > "$r/bin/no90plus"
  test_archs="90"
  run "$r" af3
  [ ! -s "$r/bin/no90plus" ]
  want "sm90 omits opm12" "$(grep -Ec ' opmfused12_tu$' "$r/bin/calls")" 0
  want "sm90 omits gin8h12" "$(grep -Ec ' gin8h12_tu$' "$r/bin/calls")" 0
  test_archs="120a"
  run "$r" af3
  want "sm120a keeps opm12" "$(grep -Ec ' opmfused12_tu$' "$r/bin/calls")" 1
  : > "$r/bin/no89"; : > "$r/bin/nofg64"; : > "$r/bin/no86"
  test_archs="80"
  run "$r" af3
  if grep -Eq ' (diff_ada_fp8_tu|fg2r64_ada_tu|fg2r86_tu|flash8_ada_tu|gout_trans8h_ada_tu)$' "$r/bin/calls"; then return 1; fi
  want "sm80 no89" "$(grep -c '^af3 af3$' "$r/bin/no89")" 1
  want "sm80 no86" "$(grep -c '^af3 af3$' "$r/bin/no86")" 1
  : > "$r/bin/nofg64"
  test_archs="80"
  run "$r" --define=LF_FG2R64_ADA_SM8X=2 af3
  [ ! -s "$r/bin/nofg64" ]
  want "sm80 fg2r64_ada override" "$(grep -Ec ' fg2r64_ada_tu$' "$r/bin/calls")" 1
  : > "$r/bin/no86"
  test_archs="86"
  run "$r" af3
  [ ! -s "$r/bin/no86" ]
  want "sm86 keeps fg2r86" "$(grep -Ec ' fg2r86_tu$' "$r/bin/calls")" 1
  : > "$r/bin/no89"
  test_archs="89"
  run "$r" af3
  [ ! -s "$r/bin/no89" ]
  want "sm89 keeps ada" "$(grep -Ec ' (diff_ada_fp8_tu|fg2r64_ada_tu|flash8_ada_tu|gout_trans8h_ada_tu)$' "$r/bin/calls")" 4
  test_archs="120a"
  run "$r" af3
  want "sm120a keeps flash8+gout_trans8h" "$(grep -Ec ' (flash8_ada_tu|gout_trans8h_ada_tu)$' "$r/bin/calls")" 2
  # AF2 port arch-specific TUs (24 units)
  for f in colattn90_tu colfp8_90_tu msa_attn90_tu msa_colpack90_tu msa_rowqkvg90_tu msatr90_3wg_tu opm90_af2_tu qkvg90_tu rowfp8_90_tu            tc5af2attn_tu tc5af2grid_tu tc5af2opm_tu tc5af2tr_tu tc5af2tri_tu            af2_msa8_12_tu af2fp8gemm12_tu af2msatr12_tu af2opm12_tu af2pairtr12_tu af2gouttr12_tu            af2_msa_ada_tu af2_opm_ada_tu af2flash8_12_tu af2grid12_tu            af2_attn89_tu af2_pair_ada_tu; do
    echo "// $f" > "$r/af2/src/$f.cu"
  done
  test_archs="80"
  run "$r" af2
  if grep -Eq ' (colattn90|colfp8_90|msa_attn90|msa_colpack90|msa_rowqkvg90|msatr90_3wg|opm90_af2|qkvg90|rowfp8_90|tc5af2attn|tc5af2grid|tc5af2opm|tc5af2tr|tc5af2tri|af2_msa8_12|af2fp8gemm12|af2msatr12|af2opm12|af2pairtr12|af2gouttr12|af2_msa_ada|af2_opm_ada|af2flash8_12|af2grid12|af2_attn89|af2_pair_ada)_tu$' "$r/bin/calls"; then return 1; fi
  test_archs="90a"
  run "$r" af2
  want "af2 sm90a keeps Hopper" "$(grep -Ec ' (colattn90|colfp8_90|msa_attn90|msa_colpack90|msa_rowqkvg90|msatr90_3wg|opm90_af2|qkvg90|rowfp8_90)_tu$' "$r/bin/calls")" 9
  test_archs="100a"
  run "$r" af2
  want "af2 sm100a keeps tc5" "$(grep -Ec ' (tc5af2attn|tc5af2grid|tc5af2opm|tc5af2tr|tc5af2tri)_tu$' "$r/bin/calls")" 5
  test_archs="89"
  run "$r" af2
  want "af2 sm89 keeps ada+shared" "$(grep -Ec ' (af2_msa_ada|af2_opm_ada|af2flash8_12|af2grid12|af2_attn89|af2_pair_ada)_tu$' "$r/bin/calls")" 6
  test_archs="120a"
  run "$r" af2
  want "af2 sm120a keeps sm12+shared" "$(grep -Ec ' (af2_msa8_12|af2fp8gemm12|af2msatr12|af2opm12|af2pairtr12|af2gouttr12|af2_msa_ada|af2_opm_ada|af2flash8_12|af2grid12)_tu$' "$r/bin/calls")" 10
  want "af2 default skips BFW" "$(grep -c ' flash8_ada_tu$' "$r/bin/calls")" 0
  run "$r" --define=LF_AF2_FLASH8H_BFW_SM12=1 af2
  want "af2 opt-in BFW" "$(grep -c ' flash8_ada_tu$' "$r/bin/calls")" 1
  run "$r" --define=LF_AF2_FLASH8H_BFW_SM12=1 af2
  want "af2 BFW ready" "$(grep -c ' flash8_ada_tu$' "$r/bin/calls")" 0
  echo '// edited' >> "$r/af3/src/flash8_ada_tu.cu"
  run "$r" --define=LF_AF2_FLASH8H_BFW_SM12=1 af2
  want "af2 rebuilds after BFW edit" "$(grep -c ' flash8_ada_tu$' "$r/bin/calls")" 1
  test_archs="130"
  run "$r" af2
  want "af2 sm130 keeps >=120" "$(grep -Ec ' (af2_msa8_12|af2fp8gemm12|af2msatr12|af2opm12|af2pairtr12|af2gouttr12|af2_msa_ada|af2_opm_ada|af2flash8_12|af2grid12)_tu$' "$r/bin/calls")" 10
  # Non-AF3 ports (ef2, rfd4p) + shared af3:trioutin16_tu + future >=120 target
  echo "// trioutin16_tu" > "$r/af3/src/trioutin16_tu.cu"
  for f in ef2gemm90_tu pass90_tu trioutin16_tu tc5ef2tr_tu tc5ef2tri_tu ef2mx8_tu ef2trans12_tu ef2trans89pc_tu ef2triout89_tu ef2triprod8h_tu; do
    echo "// $f" > "$r/ef2/src/$f.cu"
  done
  for f in tc5pairtr_tu tc5triin_tu tc5triout_tu triin8_12_tu; do
    echo "// $f" > "$r/rfd4p/src/$f.cu"
  done
  test_archs="80"
  run "$r" ef2
  if grep -Eq ' (ef2gemm90|pass90|trioutin16|tc5ef2tr|tc5ef2tri|ef2mx8|ef2trans12|ef2trans89pc|ef2triout89|ef2triprod8h)_tu$' "$r/bin/calls"; then return 1; fi
  run "$r" rfd4p
  if grep -Eq ' (tc5pairtr|tc5triin|tc5triout|triin8_12)_tu$' "$r/bin/calls"; then return 1; fi
  run "$r" af3
  if grep -Eq ' trioutin16_tu$' "$r/bin/calls"; then return 1; fi
  test_archs="90a"
  run "$r" ef2
  want "ef2 sm90a keeps Hopper" "$(grep -Ec ' (ef2gemm90|pass90|trioutin16)_tu$' "$r/bin/calls")" 3
  if grep -Eq ' (tc5ef2tr|tc5ef2tri|ef2mx8|ef2trans12|ef2trans89pc|ef2triout89|ef2triprod8h)_tu$' "$r/bin/calls"; then return 1; fi
  test_archs="100a"
  run "$r" ef2
  want "ef2 sm100a keeps tc5" "$(grep -Ec ' (tc5ef2tr|tc5ef2tri)_tu$' "$r/bin/calls")" 2
  run "$r" rfd4p
  want "rfd4p sm100a keeps tc5" "$(grep -Ec ' (tc5pairtr|tc5triin|tc5triout)_tu$' "$r/bin/calls")" 3
  test_archs="89"
  run "$r" ef2
  want "ef2 sm89 keeps ada+trans12" "$(grep -Ec ' (ef2trans12|ef2trans89pc|ef2triout89|ef2triprod8h)_tu$' "$r/bin/calls")" 4
  test_archs="130"
  run "$r" ef2
  want "ef2 sm130 keeps >=120" "$(grep -Ec ' (ef2mx8|ef2trans12)_tu$' "$r/bin/calls")" 2
  run "$r" rfd4p
  want "rfd4p sm130 keeps triin8_12" "$(grep -Ec ' triin8_12_tu$' "$r/bin/calls")" 1
  # Family 6 AF3 target exceptions (sm_70, glu90_wide, f8l2, f8l128, sm_8x, sm_8x_120, sparsegrid80, ada384, flash_d16_sp)
  for f in difflse16_tu diffnative48_tu tribg16_tu trilse16_tu trinative32_tu \
           glu90_wide f8l2_tu f8l128_tu sparsegrid80_tu flash_d16_sp_tu \
           diff_qkv_mc_i8_tu diffattn80_pvi8_tu th16_sm86_tu trimul_chroute_q4_tu triattn_ada_tu sparsegrid80_long_tu sparsegrid80_s32_tu \
           fg2r48l2_tu fg2rl2_tu pairh16_sm86_tu pair_mla_tu; do
    echo "// $f" > "$r/af3/src/$f.cu"
  done
  test_archs="90a"
  run "$r" af3
  want "af3 sm90a keeps glu90_wide" "$(grep -Ec ' glu90_wide$' "$r/bin/calls")" 1
  want "af3 sm90a w/PTX keeps flash_d16_sp" "$(grep -Ec ' flash_d16_sp_tu$' "$r/bin/calls")" 1
  if grep -Eq ' (difflse16|diffnative48|tribg16|trilse16|trinative32|f8l2|f8l128|diff_qkv_mc_i8|diffattn80_pvi8|th16_sm86|trimul_chroute_q4|triattn_ada|sparsegrid80|sparsegrid80_long|sparsegrid80_s32|ada384_attn|ada384_pair|ada384_trans|fg2r48l2|fg2rl2|pairh16_sm86|pair_mla)_tu$' "$r/bin/calls"; then return 1; fi
  run "$r" --no-ptx af3
  want "af3 sm90a --no-ptx omits flash_d16_sp" "$(grep -Ec ' flash_d16_sp_tu$' "$r/bin/calls")" 0
  run "$r" --no-ptx --define=LF_SPARSE_GRID80_ALL_SM80=1 af3
  want "af3 sm90a ALL_SM80 keeps sparsegrid80" "$(grep -Ec ' sparsegrid80_tu$' "$r/bin/calls")" 1
  test_archs="103"
  run "$r" --no-ptx af3
  want "af3 sm103 --no-ptx keeps flash_d16_sp" "$(grep -Ec ' flash_d16_sp_tu$' "$r/bin/calls")" 1
  test_archs="80"
  run "$r" af3
  want "af3 sm80 keeps sm8x+sm8x120+sg80+d16sp" "$(grep -Ec ' (diff_qkv_mc_i8|diffattn80_pvi8|th16_sm86|trimul_chroute_q4|triattn_ada|sparsegrid80|sparsegrid80_long|sparsegrid80_s32|flash_d16_sp|fg2r48l2|fg2rl2|pairh16_sm86|pair_mla)_tu$' "$r/bin/calls")" 13
  if grep -Eq ' (difflse16_tu|diffnative48_tu|tribg16_tu|trilse16_tu|trinative32_tu|glu90_wide|f8l2_tu|f8l128_tu|ada384_attn_tu|ada384_pair_tu|ada384_trans_tu)$' "$r/bin/calls"; then return 1; fi
  test_archs="70 80"
  run "$r" af3
  want "af3 mixed 70+80 keeps sm70" "$(grep -Ec ' (difflse16|diffnative48|tribg16|trilse16|trinative32)_tu$' "$r/bin/calls")" 5
  test_archs="89 120"
  run "$r" af3
  want "af3 mixed 89+120 keeps f8+sm8x+sm8x120+ada384+sg80" "$(grep -Ec ' (f8l2|f8l128|diff_qkv_mc_i8|sparsegrid80|ada384_attn|ada384_pair|ada384_trans|flash_d16_sp|fg2r48l2|fg2rl2|pairh16_sm86|pair_mla)_tu$' "$r/bin/calls")" 12
  test_archs="100a"
  run "$r" --no-ptx af3
  if grep -Eq ' (difflse16_tu|diffnative48_tu|tribg16_tu|trilse16_tu|trinative32_tu|glu90_wide|f8l2_tu|f8l128_tu|diff_qkv_mc_i8_tu|diffattn80_pvi8_tu|th16_sm86_tu|trimul_chroute_q4_tu|triattn_ada_tu|sparsegrid80_tu|sparsegrid80_long_tu|sparsegrid80_s32_tu|ada384_attn_tu|ada384_pair_tu|ada384_trans_tu|flash_d16_sp_tu|fg2r48l2_tu|fg2rl2_tu|pairh16_sm86_tu|pair_mla_tu)$' "$r/bin/calls"; then return 1; fi
  test_archs="120a"
  run "$r" af3
  want "af3 sm120a keeps f8+sm8x120+d16sp" "$(grep -Ec ' (f8l2|f8l128|flash_d16_sp|fg2r48l2|fg2rl2|pairh16_sm86|pair_mla)_tu$' "$r/bin/calls")" 7
  if grep -Eq ' (difflse16_tu|diffnative48_tu|tribg16_tu|trilse16_tu|trinative32_tu|glu90_wide|diff_qkv_mc_i8_tu|diffattn80_pvi8_tu|th16_sm86_tu|trimul_chroute_q4_tu|triattn_ada_tu|sparsegrid80_tu|sparsegrid80_long_tu|sparsegrid80_s32_tu|ada384_attn_tu|ada384_pair_tu|ada384_trans_tu)$' "$r/bin/calls"; then return 1; fi
  run "$r" --define=LF_ADA384_SM12=1 af3
  want "af3 sm120a LF_ADA384_SM12 keeps ada384" "$(grep -Ec ' ada384_(attn|pair|trans)_tu$' "$r/bin/calls")" 3
}
shard_retry() {
  local r scenario expected links status test_archs short7x at_O0
  # (sm7x*: a list with an sm_7x card takes the short parts. LF_BUILD_SHORT_SM7X=0 compiles every part the full way at -O0;
  #  a part that falls back is then compiled at -O0 too, and the ready check knows the switch.)
  for scenario in compile missing new broken permanent unrelated disabled sm7x sm7x_on sm7x_missing sm7x_wide_missing; do
    r="$(sandbox "$scenario")"; echo "${scenario#sm7x_}" > "$r/bin/retry"; test_archs=""; short7x=""; at_O0=""
    mkdir "$r/dev"; cp "$here/dev/host_cut.py" "$r/dev/"
    mkdir "$r/af3/src/kshard_forms"
    for n in 1 2; do
      printf '#if LF_KSHARD_EXPLICIT\n#include "kshard_forms/%s.inc"\n#endif\n' "$n" > "$r/af3/src/kshard${n}_tu.cu"
    done
    echo 'template __global__ void aa::one<1>();' > "$r/af3/src/kshard_forms/1.inc"
    echo 'template __global__ void two<1>(int);' > "$r/af3/src/kshard_forms/2.inc"
    args=(af3 "--define=NAME=two words"); status=0; links=1
    case "$scenario" in
      compile) expected="1 full;1 short;2 short" ;;
      missing) expected="1 short;2 full;2 short"; links=2; args+=(--incremental) ;;
      new) expected="1 full;1 short;2 full;2 short"; links=2 ;;
      broken) expected="1 full;1 short;2 short"; status=1; links=0 ;;
      permanent) expected="1 short;2 full;2 short"; status=1; links=2 ;;
      unrelated) expected="1 short;2 short"; status=1 ;;
      disabled) args+=(--define=LF_KSHARD_EXPLICIT=0); expected="1 full;2 full" ;;
      sm7x) test_archs=75; short7x=0; expected="1 full;2 full"; at_O0="1 full;2 full" ;;
      sm7x_on) test_archs=75; expected="1 short;2 short" ;;
      sm7x_missing) test_archs=75; expected="1 short;2 full;2 short"; at_O0="2 full"; links=2 ;;
      sm7x_wide_missing)
        test_archs=75; links=2; args+=(--incremental --jobs=20)
        echo '// stub' > "$r/af3/src/heads_driver_tu.cu"
        echo 'template __global__ void aa::one<2>();' >> "$r/af3/src/kshard_forms/1.inc"
        echo 'template __global__ void two<4>(int);' >> "$r/af3/src/kshard_forms/2.inc"
        expected="1 short;1 short;2 full;2 short;2 short"; at_O0="2 full" ;;
    esac
    case "$scenario" in sm7x_wide_missing) ;; sm7x*) args+=(--jobs=16) ;; esac     # (the narrow layout: 20 jobs would halve the parts, wide_mode below)
    : > "$r/bin/links"; : > "$r/bin/shards_O0"
    actual=0; LF_BUILD_SHORT_SM7X="$short7x" NVCC_CCBIN=g++ run "$r" "${args[@]}" || actual=$?
    want "$scenario status" "$actual" "$status"
    want "$scenario compiles" "$(sort "$r/bin/shards" | paste -sd';')" "$expected"
    want "$scenario links" "$(wc -l < "$r/bin/links")" "$links"
    if [ "$status" = 0 ]; then [ -x "$r/cf-af3" ]; else [ ! -e "$r/cf-af3" ] && [ ! -e "$r/cf-af3.arch" ]; fi
    if [ "$scenario" = missing ]; then grep -q 'kshard2: 2 missing forms' "$r/out"; fi
    case "$scenario" in sm7x*) want "$scenario parts at -O0" "$(sort "$r/bin/shards_O0" | paste -sd';')" "$at_O0" ;; esac
    if [ "$scenario" = sm7x_on ]; then
      : > "$r/bin/shards"; LF_BUILD_SHORT_SM7X=1 NVCC_CCBIN=g++ run "$r" "${args[@]}"
      grep -q 'up to date' "$r/out"; want "sm7x_on again compiles" "$(cat "$r/bin/shards")" ""
      LF_BUILD_SHORT_SM7X=0 NVCC_CCBIN=g++ run "$r" "${args[@]}"
      want "sm7x_on then off compiles" "$(sort "$r/bin/shards" | paste -sd';')" "1 full;2 full"
    fi
  done
}
wide_mode() {
  local r test_archs
  r="$(sandbox wide)"
  mkdir -p "$r/dev" "$r/af3/src/kshard_forms"
  cp "$here/dev/host_cut.py" "$r/dev/"
  echo '// heads_driver_tu' > "$r/af3/src/heads_driver_tu.cu"
  for n in 1 2; do
    printf '#if LF_KSHARD_EXPLICIT\n#include "kshard_forms/%s.inc"\n#endif\n' "$n" > "$r/af3/src/kshard${n}_tu.cu"
    printf 'template __global__ void k%s<1>();\ntemplate __global__ void k%s<2>();\n' "$n" "$n" > "$r/af3/src/kshard_forms/$n.inc"
  done
  # 16 jobs on sm_80: auto-wide stays OFF
  : > "$r/bin/heads_split"; : > "$r/bin/halves"
  test_archs="80"
  run "$r" --jobs=16 af3
  [ ! -s "$r/bin/heads_split" ] || { echo "FAIL: wide enabled at 16 jobs" >&2; exit 1; }
  [ ! -s "$r/bin/halves" ] || { echo "FAIL: halves enabled at 16 jobs" >&2; exit 1; }
  want "16 jobs omits heads" "$(grep -c ' heads_driver_tu$' "$r/bin/calls" || true)" 0
  # 20 jobs on sm_80: auto-wide turns ON (heads_driver_tu + kshard1..6 halved)
  : > "$r/bin/heads_split"; : > "$r/bin/halves"
  run "$r" --jobs=20 af3
  want "20 jobs heads_split" "$(cat "$r/bin/heads_split")" "af3 af3"
  want "20 jobs compiles heads" "$(grep -c ' heads_driver_tu$' "$r/bin/calls")" 1
  want "20 jobs halves" "$(sort "$r/bin/halves" | paste -sd';')" "af3 kshard1_tu h1;af3 kshard1_tu h2;af3 kshard2_tu h1;af3 kshard2_tu h2"
  # 24 jobs on sm_90a: auto-wide stays OFF (Hopper target)
  : > "$r/bin/heads_split"; : > "$r/bin/halves"
  test_archs="90a"
  run "$r" --jobs=24 af3
  [ ! -s "$r/bin/heads_split" ] || { echo "FAIL: wide enabled on sm_90a" >&2; exit 1; }
  [ ! -s "$r/bin/halves" ] || { echo "FAIL: halves enabled on sm_90a" >&2; exit 1; }
  # LF_BUILD_WIDE=1 override at 8 jobs; LF_BUILD_WIDE=0 override at 24 jobs on sm_80
  : > "$r/bin/heads_split"; : > "$r/bin/halves"
  test_archs="80"
  LF_BUILD_WIDE=1 run "$r" --jobs=8 af3
  want "override=1 halves" "$(sort "$r/bin/halves" | paste -sd';')" "af3 kshard1_tu h1;af3 kshard1_tu h2;af3 kshard2_tu h1;af3 kshard2_tu h2"
  : > "$r/bin/heads_split"; : > "$r/bin/halves"
  LF_BUILD_WIDE=0 run "$r" --jobs=24 af3
  [ ! -s "$r/bin/heads_split" ] && [ ! -s "$r/bin/halves" ]
}
bioemu2_optin() {
  local r
  r="$(sandbox bioemu2_optin)"
  mkdir -p "$r/dev" "$r/bioemu2/src"
  cp "$here/dev/optin_units.py" "$r/dev/"
  : > "$r/ef2/src/fp8tri.cu"
  : > "$r/bioemu2/src/bioemu2.cu"
  : > "$r/bioemu2/src/always_tu.cu"
  printf '%s\n' '#pragma once' '#ifndef LF_EXAMPLE' '#define LF_EXAMPLE 0' '#endif' \
                '#if LF_EXAMPLE' 'void example();' '#endif' > "$r/bioemu2/src/example.h"
  printf '%s\n' '#include "example.h"' '#if LF_EXAMPLE' 'void example() {}' '#endif' > "$r/bioemu2/src/example_tu.cu"
  run "$r" bioemu2 || { cat "$r/out" "$r/build.log"; exit 1; }
  want "BioEmu-2 dormant" "$(grep -c '^bioemu2 example_tu$' "$r/bin/calls")" 0
  want "BioEmu-2 ordinary" "$(grep -c '^bioemu2 always_tu$' "$r/bin/calls")" 1
  run "$r" bioemu2 --define=LF_EXAMPLE=1 || { cat "$r/out" "$r/build.log"; exit 1; }
  want "BioEmu-2 explicitly enabled" "$(grep -c '^bioemu2 example_tu$' "$r/bin/calls")" 1
}
ef2_optin() {
  local r test_archs=80; r="$(sandbox ef2_optin)"
  mkdir -p "$r/dev"
  cp "$here/dev/optin_units.py" "$r/dev/"
  cp "$here/ef2/src/ef2rhad8.h" "$here/ef2/src/ef2rhad8_tu.cu" "$r/ef2/src/"
  run "$r" ef2 || { cat "$r/out" "$r/build.log"; exit 1; }
  want "EF2 dormant" "$(grep -c '^ef2 ef2rhad8_tu$' "$r/bin/calls")" 0
  want "EF2 shared projection" "$(grep -c '^ef2 glu256_80_tu$' "$r/bin/calls")" 1
  run "$r" ef2 --define=LF_EF2_DN8=1 || { cat "$r/out" "$r/build.log"; exit 1; }
  want "EF2 explicitly enabled" "$(grep -c '^ef2 ef2rhad8_tu$' "$r/bin/calls")" 1
}
dormant_list() {        # every job admission scans the job folder for tickets: the list of dormant units is not one
  local r; r="$(sandbox dormant)"
  mkdir -p "$r/dev"; mkfifo "$r/bin/listed" "$r/bin/scanned"; : > "$r/bin/first"; : > "$r/bin/second"
  # One slot. The first host compile keeps it until the filter has its list open. The filter then waits for the second
  # host compile, whose admission scans the folder, and only after that does the build read the list.
  printf '%s\n' 'import sys' 'b = sys.argv[0].rsplit("/", 2)[0] + "/bin/"' 'open(b + "listed", "w").close()' 'open(b + "scanned").close()' \
                'print("flash90_two_tu.cu")' > "$r/dev/optin_units.py"
  sed -i '2i dir="$(dirname "$0")"; if rm "$dir/first" 2>/dev/null; then : < "$dir/listed"; elif rm "$dir/second" 2>/dev/null; then : > "$dir/scanned"; fi' "$r/bin/g++"
  run "$r" --jobs=1 af3 || { echo "FAIL dormant list: build status $? (124 is the 60 s limit: a FIFO was never opened)" >&2; cat "$r/out" "$r/build.log"; exit 1; }
  want "dormant unit compiles" "$(grep -c ' flash90_two_tu$' "$r/bin/calls")" 0
  want "other units compile" "$(grep -c ' flash90_one_tu$' "$r/bin/calls")" 1
}
pids=(); for t in both alone failing options targets shard_retry wide_mode dormant_list bioemu2_optin ef2_optin; do $t & pids+=($!); done
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; [ $ok = 0 ] && echo "PASS test_build_share"
