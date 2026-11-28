# llama.cpp decode kernels for gfx906

`gfx906-kernels.patch` adds gfx906 decode kernels to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at
commit `b54752d` (2026-11-15). They replace llama.cpp's stock HIP matrix-vector kernels (`mmvq`) for single-token
decode and leave everything else alone, so prefill speed doesn't change. The code only runs on GCN cards (MI50 / MI60 /
Radeon VII); CUDA and other HIP builds don't change.

Results per model are in their own folders:

| Model | Quant | Decode, stock llama.cpp | With the patch |
|---|---|---|---|
| [Bonsai-8B](../bonsai-8b) | Q1_0 (1-bit) | 105.7 tok/s | 156.5 tok/s (1.48x) |
| [Ternary-Bonsai-2-9B](../ternary-bonsai-2-9b) | Q2_0 (ternary) | 75.9 tok/s | 88.4 tok/s (1.17x) |

## Kernels
- One matrix-vector kernel for the K-quants and IQ quants: lanes own fixed 32-weight chunks and keep their activations in
  registers across several rows, and a block's scales are loaded once and shared with `__shfl`. Covers Q1_0, Q2_0, Q3_K,
  Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS and IQ4_NL
- Q1_0 (Bonsai): 4 sign bits become 4 bytes of 0/1 with one multiply, and the dot is `2 x (sum where the bit is set) -
  (sum of all 32)`, exact in integers
- Q2_0 (ternary): 4 crumbs become 4 bytes with shifts, and the `-1` offset comes off as the activations' exact sum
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
