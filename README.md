# MI50 Playground

Hand-written HIP kernels for the AMD Instinct MI50 / MI60 / Radeon VII (gfx906). This card has no matrix cores, so
the kernels use int8 `v_dot4` and packed FP16 instead.

| Folder | Engine | Result on one MI50 32 GB |
|---|---|---|
| [inkling-2-mini](inkling-2-mini) | [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | decode 42 -> 83 tok/s (bench.sh), ~200 tok/s with 8 chats, prefill ~800 tok/s |
| [llama.cpp](llama.cpp) | [llama.cpp](https://github.com/ggml-org/llama.cpp) | Bonsai-8B Q1_0 decode 106 -> 157 tok/s, Ternary-Bonsai-2-9B Q2_0 76 -> 88 tok/s |

Each folder is a patch against a pinned upstream commit, with its own README (a section per model).
