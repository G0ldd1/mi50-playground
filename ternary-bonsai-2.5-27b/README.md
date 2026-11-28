# Ternary-Bonsai-2.5-27B on gfx906

## Results (full patch, `b54752d`)
[prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), file
`Ternary-Bonsai-2.5-27B-Q2_0.gguf` (7.14 GiB, Q2_0: weights -1 / 0 / +1 as 2-bit codes plus one FP16 scale per 64). A dense
27B that fits one MI50 with room for long context. Text only.

| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 27.0 tok/s | **33.5 tok/s (1.24x)** |
| Prefill (pp512) | 235 tok/s | 235 tok/s (same) |

`bench.sh`, one MI50 32 GB at a 190 W power cap, `-ngl 99 -fa 1`, 3 runs (`bench-mi50.txt`).
`test-backend-ops -o MUL_MAT` passes.

Against [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906) v0.7.1 (its Docker image
`b12230-v0.7.1`), a gfx906 fork tuned for Qwen3.8 27B, on the same card, file and power cap, run in the order ours /
theirs / theirs / ours (`bench-vs-rayakame.txt`): decode **33.3 tok/s** here vs 27.7 tok/s (+20%). Prefill is
rayakame's: 254 vs 249 tok/s (pp512).

## How
The same Q2_0 kernel as [Ternary-Bonsai-2-9B](../ternary-bonsai-2-9b#with-the-full-patch-b54752d) (the "How" there):
each lane reads 8 bytes of 2-bit codes for its 32 weights, unpacks them with shifts and a mask, and runs the dot on
`v_dot4` with the int8 activations, which stay in registers across the rows of a block. The gain is smaller than the
8B's because more of this model's decode time is outside the matrix-vector work (the Qwen3.5 hybrid layers).

The Q2_0 kernel matches llama.cpp's stock kernel to float rounding (about 1e-7 relative, `GGML_G906_MMVQ_CHECK=1`).

## Several chats at once
`llama-batched-bench`: each chat has a 128-token prompt and generates 128 tokens. Total decode speed of all chats
(per chat in brackets), kernels off vs on in the same build (`bench-chats.txt`).

| Chats | Stock | With the patch |
|---|---|---|
| 1 | 28.1 | 34.6, 1.23x |
| 2 | 46.4 (23.2 each) | 46.6 (23.3 each), same |
| 4 | 61.3 (15.3 each) | 59.2 (14.8 each), same |
| 6 | 70.4 (11.7 each) | 66.7 (11.1 each), same (0.95x) |
| 8 | 70.7 (8.8 each) | 67.2 (8.4 each), same |

The gain is in single-chat decode. With 2 or more chats at once the step is wide enough that the
stock kernel is as fast, so the patch adds nothing there (differences within about 5% are the card warming up:
prefill, which the patch doesn't touch, moves by the same amount).

## Decode at context depth
`llama-bench -d`: decode speed (tg128) after the context already holds this many tokens (`bench-depth.txt`).

| Context | Stock | With the patch |
|---|---|---|
| empty | 26.6 tok/s | 32.9 tok/s (1.24x) |
| 4K | 22.3 tok/s | 26.5 tok/s (1.19x) |
| 16K | 18.8 tok/s | 22.1 tok/s (1.18x) |
| 32K | 16.9 tok/s | 19.5 tok/s (1.16x) |

The gain shrinks as the context grows, because attention over the cache (which the patch doesn't change) takes
a bigger share of each token.

**Temperature:** these are cool-card numbers (`bench.sh` waits for the card to cool below 60 C before each run). On a poorly cooled MI50 like mine, long sustained work runs slower once the card heats up and throttles; see [Sustained use and temperatures](../inkling-2-mini#sustained-use-and-temperatures). Sustained runs weren't measured for this model.

## Build and run
The kernels are in the llama.cpp patch: see [../llama.cpp](../llama.cpp) for building, the env switches and
`bench.sh` (stock vs patched, same binary). Test system: one MI50 32 GB, see [../llama.cpp](../llama.cpp#test-system).
