#!/bin/bash
# Quality check of the gfx906 GSQ path: KL divergence of the fast decode path against maya's slow reference path,
# both fed the same tokens (32 prompt tokens, then 1,536 forced decode tokens of kld-text.txt, the first 14,000 bytes
# of the GPL-3 text: kld-prompt.ids / kld-force.ids, Inkling 2 tokenizer).
#
#   ./kld.sh MAYA_IK2_BIN MODEL.gguf [OUT_DIR]
#
# reference = IK2_G906Q=0 IK2_REQ8=0 (generic f32 sub-block dots for the expert types, dense weights as stored)
# fast      = the defaults. Each run writes every decode step's logits (n_vocab f32, ~1.2 GB a run) to OUT_DIR.
# Needs python3 + numpy for kld.py. (In a ROCm container, pass a wrapper script that forwards the IK2_* env.)
set -eu
BIN=$1; MODEL=$2; OUT=${3:-.}
HERE=$(cd "$(dirname "$0")" && pwd)
export IK2_KV=fp8 IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0 IK2_HOST=pinned IK2_ALLOC=hostalloc IK2_FORCE=$HERE/kld-force.ids
run() { local name=$1; shift
  env "$@" IK2_LOGITS_OUT="$OUT/kld-$name.f32" "$BIN" --model "$MODEL" --ctx 8192 --tokens @"$HERE/kld-prompt.ids" --gen 1536 2>&1 |
    grep -E "generation:" | sed "s/^/$name: /"
}
run ref IK2_G906Q=0 IK2_REQ8=0
run fast
run fast-again
V=$(( $(stat -c %s "$OUT/kld-ref.f32") / 4 / 1535 ))
echo "fast vs reference:";      python3 "$HERE/kld.py" "$OUT/kld-ref.f32" "$OUT/kld-fast.f32" "$V" "$HERE/kld-force.ids"
echo "fast vs fast (same build, must be 0):"; python3 "$HERE/kld.py" "$OUT/kld-fast.f32" "$OUT/kld-fast-again.f32" "$V"
