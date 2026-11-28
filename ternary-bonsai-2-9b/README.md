# Ternary-Bonsai-2-9B on gfx906

## Upstream llama.cpp
The Q1_0 / Q2_0 kernels are submitted upstream as [ggml-org/llama.cpp#33258](https://github.com/ggml-org/llama.cpp/pull/33258) (`../llama.cpp/upstream-pr-q1q2.patch`, applies to master `ec3dac2`). On current master:

| Model | Quant | Decode, llama.cpp master | With the PR | Prefill (pp512) |
|---|---|---|---|---|
| Ternary-Bonsai-2-9B | Q2_0 (ternary) | 85.5 tok/s | **104.1 tok/s (1.22x)** | 853 -> 845 (same) |

## With the full patch (`b54752d`)
[prism-ml/Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf), file
`Ternary-Bonsai-2-9B-Q2_0.gguf` (2.37 GiB, Q2_0: weights -1 / 0 / +1 as 2-bit codes plus one FP16 scale per 64). This
is the Q2_0 file that runs on upstream llama.cpp, not the PQ2_0 file, which needs PrismML's fork. Text only (the vision
projector wasn't tested).

| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 75.9 tok/s | 88.4 tok/s (1.17x) |
| Prefill (pp512) | 841 tok/s | 832 tok/s (unchanged, same code) |

`bench.sh` agrees: 75.0 vs 88.4 tok/s (`bench-mi50.txt`). The gain is smaller than Bonsai-8B's because
less of this model's decode time is matrix-vector work: with the patch, the matrix-vector kernel is 46% of the GPU time
per token (61% in Bonsai-8B). Most of the rest is the Qwen3.5 hybrid layers (gated delta net, Hadamard transforms, row
gathers), which the patch doesn't touch. The model is about 2.4 GB, so it fits any gfx906 card. Not tested on 16 GB cards.

The Q2_0 kernel matches llama.cpp's stock kernel on every shape of the model (`GGML_G906_MMVQ_CHECK=1`):
```
type 42 rows 1024 K 4096 cols 1: n 8 worst rel 1.1e-07 BAD 0
type 42 rows 4096 K 4096 cols 1: n 34 worst rel 1.3e-07 BAD 0
type 42 rows 4096 K 12288 cols 1: n 19 worst rel 7.3e-08 BAD 0
type 42 rows 8192 K 4096 cols 1: n 20 worst rel 1.3e-07 BAD 0
type 42 rows 12288 K 4096 cols 1: n 19 worst rel 2.3e-07 BAD 0
```

How: Q2_0 stores 64 two-bit codes (value = code - 1) and one scale. Each lane reads 8 bytes of codes for its 32 weights
(the block's scale comes from the lane that owns the block's first chunk, by `__shfl`). Each byte becomes 4 bytes of
codes with shifts and a mask, the dot with the int8 activations runs on `v_dot4`, and the `-1` comes off as the
activations' exact sum. The activations stay in registers across the rows of a block.

## Build and run
The kernels are in the llama.cpp patch: see [../llama.cpp](../llama.cpp) for building, the env switches and
`bench.sh` (stock vs patched, same binary). Test system: one MI50 32 GB, see [../llama.cpp](../llama.cpp#test-system).
