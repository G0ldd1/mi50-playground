#!/bin/bash
# Prefill and decode speed with the gfx906 kernels off and on: same llama-bench binary, model and settings, alternating runs.
#
#   ./bench.sh LLAMA_BENCH MODEL.gguf
#
# LLAMA_BENCH = llama-bench from llama.cpp built with gfx906-kernels.patch. "off" is this binary with every gfx906
# kernel switched off (GGML_G906_MMVQ=0 GGML_G906_MX=0, and on the ec3dac2 patch also GGML_G906_MOE=0
# GGML_G906_DMIX=0 GGML_G906_QCACHE=0 GGML_G906_NORMQ=0): the stock HIP code path, identical to upstream.
# Options (env): REPS=3  PP=512  TG=128  COOL=60 (wait until the GPU junction is below this many C before each run; 0 = don't)
#                (in a ROCm container, pass a wrapper script as LLAMA_BENCH that forwards the GGML_G906_* env)
set -u
BIN=$1; MODEL=$2
REPS=${REPS:-3}; PP=${PP:-512}; TG=${TG:-128}; COOL=${COOL:-60}
junction() { for f in /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input; do [ -r "$f" ] && { echo $(( $(cat "$f") / 1000 )); return; }; done; echo 0; }
cool() { [ "$COOL" = 0 ] && return; while [ "$(junction)" -gt "$COOL" ]; do sleep 5; done; }
one() {   # off|on pp|tg -> tok/s
  cool
  local e=(); [ "$1" = off ] && e=(GGML_G906_MMVQ=0 GGML_G906_MX=0 GGML_G906_MOE=0 GGML_G906_DMIX=0 GGML_G906_QCACHE=0 GGML_G906_NORMQ=0)
  local a=(-p "$PP" -n 0); [ "$2" = tg ] && a=(-p 0 -n "$TG")
  env "${e[@]}" "$BIN" -m "$MODEL" -ngl 99 -fa 1 "${a[@]}" -r 1 2>&1 | awk -F'|' '/ (pp|tg)[0-9]+ /{print $(NF-1)}' | awk '{print $1}' | tail -1
}
median() { sort -n | awk '{a[NR]=$1} END {print (NR % 2) ? a[(NR+1)/2] : (a[NR/2] + a[NR/2+1]) / 2}'; }
echo "model $(basename "$MODEL"), pp$PP and tg$TG, $REPS runs each, flash attention on, all layers on the GPU"
for t in pp tg; do
  s=(); p=()
  for r in $(seq "$REPS"); do
    if [ $((r % 2)) = 1 ]; then a=$(one off $t); b=$(one on $t); else b=$(one on $t); a=$(one off $t); fi
    echo "$t run $r: kernels off ${a:-FAILED} tok/s, on ${b:-FAILED} tok/s"
    s+=("$a"); p+=("$b")
  done
  ms=$(printf '%s\n' "${s[@]}" | median); mp=$(printf '%s\n' "${p[@]}" | median)
  awk -v t="$t" -v s="$ms" -v p="$mp" 'BEGIN { printf "median %s: kernels off %.1f tok/s, on %.1f tok/s, %.2fx\n", t, s, p, p / s }'
done
