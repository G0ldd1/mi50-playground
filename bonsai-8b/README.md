# Bonsai-8B (1-bit) on gfx906

[prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf), file `Bonsai-8B-Q1_0.gguf` (1.07 GiB, Q1_0:
1 bit a weight plus one FP16 scale per 128). Runs on upstream llama.cpp; the patch is
[../llama.cpp/gfx906-kernels.patch](../llama.cpp).

## Results (one MI50 32 GB)
| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 105.7 tok/s | 156.5 tok/s (1.48x) |
| Prefill (pp512) | 917 tok/s | 901 tok/s (unchanged, same code) |

Flash attention on, all layers on the GPU. The stock column is an unpatched build of the same commit; `bench.sh` (same
binary, kernels off vs on) agrees: 103.4 vs 156.5 tok/s.

The whole model is about 1.1 GB, so it fits any gfx906 card (MI50 16 GB, Radeon VII too). Not tested on those.

## Correctness
The Q1_0 kernel matches llama.cpp's stock kernel on every shape of the model (`GGML_G906_MMVQ_CHECK=1`):
```
type 41 rows 1024 K 4096 cols 1: n 34 worst rel 1.7e-07 BAD 0
type 41 rows 4096 K 4096 cols 1: n 34 worst rel 1.8e-07 BAD 0
type 41 rows 4096 K 12288 cols 1: n 16 worst rel 6.4e-08 BAD 0
type 41 rows 12288 K 4096 cols 1: n 16 worst rel 2.2e-07 BAD 0
```

## How
Q1_0 stores 128 sign bits and one scale. In the patch, each lane reads 4 bytes of signs for its 32 weights and nothing
else (the block's scale comes from the lane that owns the block's first chunk, by `__shfl`). Each 4 bits become 4 bytes
of 0/1 with one multiply and a mask, and the dot is `2 x (sum of the activations where the bit is set) - (sum of all
32)`, exact in integers with `v_dot4`. The activations stay in registers across the rows of a block.

## Reproduce
See [../llama.cpp](../llama.cpp) for the build. Then:
```bash
../llama.cpp/bench.sh build-906/bin/llama-bench Bonsai-8B-Q1_0.gguf
```
Output on one MI50 32 GB: `bench-mi50.txt`.
