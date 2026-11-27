# MI50 Playground

Hand-written HIP kernels for the AMD Instinct MI50 / MI60 / Radeon VII (gfx906). This card has no matrix cores, so
the kernels use int8 `v_dot4` and packed FP16 instead.

| Folder | Engine | Result on one MI50 32 GB |
|---|---|---|
| [inkling-2-mini](inkling-2-mini) | [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | decode 39 -> 80 tok/s, ~200 tok/s with 8 chats, prefill ~800 tok/s |

Each folder is a patch against a pinned upstream commit, with its own README.
