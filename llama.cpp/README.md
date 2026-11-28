# llama.cpp decode kernels for gfx906

`gfx906-kernels.patch` adds gfx906 decode kernels to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at
commit `b54752d` (2026-11-15). They replace llama.cpp's stock HIP matrix-vector kernels (`mmvq`) for single-token
decode and leave everything else alone, so prefill speed doesn't change. The code only runs on GCN cards (MI50 / MI60 /
Radeon VII); CUDA and other HIP builds don't change.

## Upstream: current llama.cpp master
The Q1_0 / Q2_0 kernels are submitted upstream as [ggml-org/llama.cpp#33258](https://github.com/ggml-org/llama.cpp/pull/33258).
That version is `upstream-pr-q1q2.patch` here: it applies to current master (`ec3dac2`, 2026-11-28), has no env
switches, and only runs on gfx906. `test-backend-ops` passes (MUL_MAT, MUL_MAT_FUSION, MUL_MAT_ADD, MUL_MAT_ID).

| Model | Quant | Decode, llama.cpp master | With the PR | Prefill (pp512) |
|---|---|---|---|---|
| [Bonsai-8B](#bonsai-8b) | Q1_0 (1-bit) | 111.3 tok/s | **167.3 tok/s (1.50x)** | 958 -> 955 (same) |
| [Ternary-Bonsai-2-9B](#ternary-bonsai-2-9b) | Q2_0 (ternary) | 85.5 tok/s | **104.1 tok/s (1.22x)** | 853 -> 845 (same) |

One MI50 32 GB, `-ngl 99 -fa 1 -r 5`. Master got faster since `b54752d`, and so did the patched build.
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout ec3dac2
git apply /path/to/upstream-pr-q1q2.patch
```

## Qwen3.8-27B and Ternary-Bonsai-2.5-27B (full patch)
Three dense 27B files that fit one MI50 with room for long context. The patch adds kernels for IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS and Q2_K (the types these files are made of). It also sends dense Q2_K prefill to hipBLAS on gfx906, because
llama.cpp's Q2_K MMQ kernel spills registers there (a known upstream problem, see
[#29910](https://github.com/ggml-org/llama.cpp/pull/29910)).

| Model | File | Decode, stock | With the patch | Prefill (pp512), stock | With the patch |
|---|---|---|---|---|---|
| Qwen3.8-27B | [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) IQ2_S (8.6 GiB) | 18.7 tok/s | **28.3 tok/s (1.51x)** | 152 tok/s | **~222 tok/s (1.46x)** |
| Qwen3.8-27B | [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) IQ3_XXS (9.4 GiB) | 17.8 tok/s | **27.3 tok/s (1.54x)** | 161 tok/s | **~221 tok/s (1.37x)** |
| Ternary-Bonsai-2.5-27B | Q2_0 (7.1 GiB) | 27.0 tok/s | **33.5 tok/s (1.24x)** | 235 tok/s | 235 tok/s (same) |

`bench.sh`, one MI50 32 GB at a 190 W power cap, `-ngl 99 -fa 1`, tg128 and pp512, 3 runs (`bench-27b.txt`).
`test-backend-ops -o MUL_MAT` passes.

### Against other gfx906 forks
[rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906) v0.7.1 (its Docker image
`b12230-v0.7.1`) is the fastest Qwen3.8-27B fork for the MI50 that we know of. We ran it on the same card, same
files and same power cap, in the order ours / theirs / theirs / ours (`bench-27b-vs-rayakame.txt`):

| File | Decode, this patch | Decode, rayakame | Prefill, this patch | Prefill, rayakame |
|---|---|---|---|---|
| Qwen3.8-27B GSQ IQ2_S | **29.2 tok/s** | crashes (see below) | **231 tok/s** | 189 tok/s |
| Qwen3.8-27B GSQ IQ3_XXS | **27.7 tok/s** | crashes | **232 tok/s** | 213 tok/s |
| Ternary-Bonsai-2.5-27B Q2_0 | **33.3 tok/s** | 27.7 tok/s | 249 tok/s | **254 tok/s** |

rayakame's decode stops on both GSQ files with a memory fault in its `gated_delta_net_decode` kernel
(`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`), with our flags and with theirs (`-b 2048 -ub 2048`). It may be specific
to these files or to our setup. rayakame is faster on the files it is tuned for (its own table: UD-IQ3_XXS tg128
31.6 tok/s, pp512 308, and much more with MTP drafting, which this patch doesn't do); those weren't run here.

## The full patch (`b54752d`)
`gfx906-kernels.patch` has more kernels (the K-quants, IQ quants, MXFP4 / Q8_0, the 27B files above) and env switches for A/B testing. On
its own base commit:

| Model | Quant | Decode, stock llama.cpp | With the patch |
|---|---|---|---|
| [Bonsai-8B](#bonsai-8b) | Q1_0 (1-bit) | 105.7 tok/s | 156.5 tok/s (1.48x) |
| [Ternary-Bonsai-2-9B](#ternary-bonsai-2-9b) | Q2_0 (ternary) | 75.9 tok/s | 88.4 tok/s (1.17x) |

One MI50 32 GB, flash attention on, all layers on the GPU. "Stock" is an unpatched build of the same commit.

## Bonsai-8B
[prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf), file `Bonsai-8B-Q1_0.gguf` (1.07 GiB, Q1_0:
1 bit a weight plus one FP16 scale per 128).

| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 105.7 tok/s | 156.5 tok/s (1.48x) |
| Prefill (pp512) | 917 tok/s | 901 tok/s (unchanged, same code) |

`bench.sh` (same binary, kernels off vs on) agrees: 103.4 vs 156.5 tok/s (`bench-bonsai-8b.txt`). The model is about
1.1 GB, so it fits any gfx906 card (MI50 16 GB, Radeon VII too). Not tested on those.

The Q1_0 kernel matches llama.cpp's stock kernel on every shape of the model (`GGML_G906_MMVQ_CHECK=1`):
```
type 41 rows 1024 K 4096 cols 1: n 34 worst rel 1.7e-07 BAD 0
type 41 rows 4096 K 4096 cols 1: n 34 worst rel 1.8e-07 BAD 0
type 41 rows 4096 K 12288 cols 1: n 16 worst rel 6.4e-08 BAD 0
type 41 rows 12288 K 4096 cols 1: n 16 worst rel 2.2e-07 BAD 0
```

How: Q1_0 stores 128 sign bits and one scale. Each lane reads 4 bytes of signs for its 32 weights and nothing else (the
block's scale comes from the lane that owns the block's first chunk, by `__shfl`). Each 4 bits become 4 bytes of 0/1
with one multiply and a mask, and the dot is `2 x (sum of the activations where the bit is set) - (sum of all 32)`,
exact in integers with `v_dot4`. The activations stay in registers across the rows of a block.

## Ternary-Bonsai-2-9B
[prism-ml/Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf), file
`Ternary-Bonsai-2-9B-Q2_0.gguf` (2.37 GiB, Q2_0: weights -1 / 0 / +1 as 2-bit codes plus one FP16 scale per 64). This
is the Q2_0 file that runs on upstream llama.cpp, not the PQ2_0 file, which needs PrismML's fork. Text only (the vision
projector wasn't tested).

| | Stock llama.cpp `b54752d` | With the patch |
|---|---|---|
| Decode (tg128) | 75.9 tok/s | 88.4 tok/s (1.17x) |
| Prefill (pp512) | 841 tok/s | 832 tok/s (unchanged, same code) |

`bench.sh` agrees: 75.0 vs 88.4 tok/s (`bench-ternary-bonsai-2-9b.txt`). The gain is smaller than Bonsai-8B's because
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

## Kernels
- One matrix-vector kernel for the K-quants and IQ quants: lanes own fixed 32-weight chunks and keep their activations in
  registers across several rows, and a block's scales are loaded once and shared with `__shfl`. Covers Q1_0, Q2_0, Q2_K,
  Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and IQ4_NL. The IQ2 / IQ3 grids and sign masks
  are read from tables in LDS
- A second kernel for the 32-weight block types (MXFP4 and Q8_0): rows of any multiple of 32, MoE expert ids, and bias,
  gate bias and the GLU ops fused the same way the stock kernel does them
- Rows a block are picked per type and shape (measured on an MI50)

Every kernel matches the stock kernel to float rounding (about 1e-7 relative). `GGML_G906_MMVQ_CHECK=1` runs both and
prints the worst difference per shape.

## Switches
| Variable | Effect |
|---|---|
| `GGML_G906_MMVQ=0` | all of the K-quant / IQ / low-bit kernels off (stock llama.cpp) |
| `GGML_G906_MMVQ_LB=0` | only Q1_0 and Q2_0 back on the stock kernel |
| `GGML_G906_MMVQ_IQX=0` | only IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / Q2_K back on the stock kernel |
| `GGML_G906_Q2K_MMQ=1` | dense Q2_K prefill back on llama.cpp's MMQ kernel instead of hipBLAS |
| `GGML_G906_MX=0` | the MXFP4 / Q8_0 kernel off |
| `GGML_G906_MMVQ_CHECK=1` | run the stock kernel too and print the difference |

## Use
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b54752d
git apply /path/to/gfx906-kernels.patch
./build-gfx906.sh          # builds in the mixa3607/rocm-gfx906 Docker image -> build-906/bin
```
Or build with your own ROCm the usual way (`-DGGML_HIP=ON -DGPU_TARGETS=gfx906`).

## Proving the speed
`bench.sh` runs the same `llama-bench` binary, model and settings with the gfx906 kernels switched off and on,
alternating, for prefill (pp512) and decode (tg128), and waits for the card to cool below 60 C before each run:
```bash
./bench.sh build-906/bin/llama-bench Bonsai-8B-Q1_0.gguf
```
In a ROCm container, pass a wrapper script that forwards the `GGML_G906_*` environment variables.

## Test system
- **GPU:** one Radeon Instinct MI50 32 GB (gfx906, HBM2), passive, with a blower fan. Power cap up to 225 W
- **CPU / RAM:** Threadripper 2950X, 128 GB DDR4-2400 in quad channel
- **OS:** Ubuntu 26.04 LTS, kernel 7.0, stock amdgpu. No ROCm on the host: built and run in the
  `mixa3607/rocm-gfx906:7.14-complete` Docker image
