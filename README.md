# MI50 Playground

![gfx906](https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d9381e)
![ROCm](https://img.shields.io/badge/ROCm-7.14-informational)
![tested](https://img.shields.io/badge/tested%20on-MI50%2032%20GB-success)

Hand-written HIP kernels for the AMD Instinct MI50 / MI60 / Radeon VII (gfx906). This card has no matrix cores, so
the kernels use int8 `v_dot4` and packed FP16 instead.

<img alt="Decode speed on one MI50 32 GB: Inkling 2 Mini 42 to 83 tok/s (1.98x), Bonsai-8B 111.3 to 167.3 (1.50x), Ternary-Bonsai-2-9B 85.5 to 104.1 (1.22x), Qwen3.8-27B IQ2_S 18.7 to 28.3 (1.51x), IQ3_XXS 17.8 to 27.3 (1.53x), Ternary-Bonsai-2.5-27B 27.0 to 33.5 (1.24x)" src="assets/hero.png">

| Folder | Engine | Result on one MI50 32 GB |
|---|---|---|
| [inkling-2-mini](inkling-2-mini) | [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | decode 42 -> 83 tok/s (bench.sh), ~200 tok/s with 8 chats, prefill ~800 tok/s |
| [llama.cpp](llama.cpp) | [llama.cpp](https://github.com/ggml-org/llama.cpp) | Bonsai-8B Q1_0 decode 111 -> 167 tok/s, Ternary-Bonsai-2-9B Q2_0 86 -> 104 tok/s (current master; upstream PR [#33258](https://github.com/ggml-org/llama.cpp/pull/33258)); Qwen3.8-27B IQ2_S 18.7 -> 28.3, IQ3_XXS 17.8 -> 27.3, Ternary-Bonsai-2.5-27B 27.0 -> 33.5 tok/s |

Each folder is a patch against a pinned upstream commit, with its own README (a section per model).
The Q1_0 / Q2_0 kernels are submitted to llama.cpp as [#33258](https://github.com/ggml-org/llama.cpp/pull/33258).

## Quick start (llama.cpp)
```bash
git clone https://github.com/G0ldd1/mi50-playground
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout b54752d
git apply ../mi50-playground/llama.cpp/gfx906-kernels.patch
./build-gfx906.sh                     # builds in the mixa3607/rocm-gfx906 Docker image -> build-906/bin
../mi50-playground/llama.cpp/bench.sh build-906/bin/llama-bench Bonsai-8B-Q1_0.gguf   # stock vs patched, same binary
```
Outputs match the stock kernels to float rounding, and every kernel has an env switch to turn it off.
