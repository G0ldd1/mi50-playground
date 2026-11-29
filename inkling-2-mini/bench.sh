#!/bin/bash
# Decode speed with the gfx906 kernels off and on: same binary, model and prompt, greedy, alternating runs.
#
#   ./bench.sh MAYA_IK2_BIN MODEL.gguf
#
# MAYA_IK2_BIN = maya-ik2 built with gfx906-kernels.patch. Upstream does not compile for HIP on its own (the patch
# carries those fixes too), so "off" is this binary with every gfx906 kernel switched off: the stock HIP code path.
# Options (env): REPS=3  GEN=256  PROMPT=prompt.ids (token ids, comma-separated)
#                (in a ROCm container, pass a wrapper script as MAYA_IK2_BIN that forwards the IK2_* env)
#                COOL=60  (wait until the GPU junction is below this many C before each run; 0 = don't wait)
set -u
BIN=$1; MODEL=$2
OFF="IK2_G906=0 IK2_G906_DENSE=0 IK2_G906_LG=0 IK2_G906_LGB=0 IK2_G906_PF=0 IK2_G906_FA=0 IK2_G906_DA=0 IK2_G906_DE=0
IK2_G906_DES=0 IK2_G906_B=0 IK2_G906_HR=0 IK2_G906_GROUP=0 IK2_G906_BF=0 IK2_SLOTS_G906=0 IK2_FUSE=0 IK2_G906_AR=0
IK2_G906Q=0 IK2_REQ8=0"
HERE=$(cd "$(dirname "$0")" && pwd)
REPS=${REPS:-3}; GEN=${GEN:-256}; PROMPT=${PROMPT:-$HERE/prompt.ids}; COOL=${COOL:-60}
export IK2_KV=fp8 IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0 IK2_HOST=pinned IK2_ALLOC=hostalloc

junction() { for f in /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input; do [ -r "$f" ] && { echo $(( $(cat "$f") / 1000 )); return; }; done; echo 0; }
cool() { [ "$COOL" = 0 ] && return; while [ "$(junction)" -gt "$COOL" ]; do sleep 5; done; }
one() {   # off|on -> tok/s
  cool
  local e=(); [ "$1" = off ] && e=($OFF)
  env "${e[@]}" "$BIN" --model "$MODEL" --ctx 8192 --tokens @"$PROMPT" --gen "$GEN" 2>&1 |
    sed -n 's/.*generation: \([0-9]*\) tokens in .* (\([0-9.]*\) tok\/s).*/\2/p' | tail -1
}
median() { sort -n | awk '{a[NR]=$1} END {print (NR % 2) ? a[(NR+1)/2] : (a[NR/2] + a[NR/2+1]) / 2}'; }

echo "model $(basename "$MODEL"), prompt $(tr ',' '\n' < "$PROMPT" | wc -l) tokens, $GEN generated, $REPS runs each"
s=(); p=()
for r in $(seq "$REPS"); do
  a=$(one off); b=$(one on)
  echo "run $r: kernels off ${a:-FAILED} tok/s, on ${b:-FAILED} tok/s"
  s+=("$a"); p+=("$b")
done
ms=$(printf '%s\n' "${s[@]}" | median); mp=$(printf '%s\n' "${p[@]}" | median)
awk -v s="$ms" -v p="$mp" 'BEGIN { printf "median: kernels off %.1f tok/s, on %.1f tok/s, %.2fx\n", s, p, p / s }'
