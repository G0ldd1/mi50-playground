# Ternary-Bonsai-2.5-27B on gfx906

## Results (full patch, `b54752d`)
Ternary-Bonsai-2.5-27B, file `Q2_0` (7.1 GiB, weights -1 / 0 / +1), dense 27B on one MI50 with room for long context.

| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 27.0 tok/s | **33.5 tok/s (1.24x)** |
| Prefill (pp512) | 235 tok/s | 235 tok/s (same) |

`bench.sh`, one MI50 32 GB at a 190 W power cap, `-ngl 99 -fa 1`, 3 runs (`bench-mi50.txt`).
`test-backend-ops -o MUL_MAT` passes.

Against [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906) v0.7.1 (its Docker image
`b12230-v0.7.1`), the fastest gfx906 fork we know of, on the same card, file and power cap, run in the order ours /
theirs / theirs / ours (`bench-vs-rayakame.txt`): decode **33.3 tok/s** here vs 27.7 tok/s (+20%).

## Build and run
The kernels are in the llama.cpp patch: see [../llama.cpp](../llama.cpp) for building, the env switches and
`bench.sh` (stock vs patched, same binary). Test system: one MI50 32 GB, see [../llama.cpp](../llama.cpp#test-system).
