# llama.cpp decode kernels for gfx906

`gfx906-kernels.patch` adds gfx906 decode kernels to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at
commit `b54752d` (2026-11-15). They replace llama.cpp's stock HIP matrix-vector kernels (`mmvq`) for single-token
decode. The one prefill change: on gfx906, dense Q2_K matrix multiplications go to hipBLAS instead of llama.cpp's MMQ
kernel, which spills registers there (`GGML_G906_Q2K_MMQ=1` undoes it). Other prefill code is untouched. The code only
runs on GCN cards (MI50 / MI60 / Radeon VII); CUDA and other HIP builds don't change.

## Models
| Model | Quant | Decode, stock | With the patch |
|---|---|---|---|
| [Bonsai-8B](../bonsai-8b) | Q1_0 (1-bit) | 111.3 tok/s | **167.3 tok/s (1.50x)**, upstream PR on master |
| [Ternary-Bonsai-2-9B](../ternary-bonsai-2-9b) | Q2_0 (ternary) | 85.5 tok/s | **104.1 tok/s (1.22x)**, upstream PR on master |
| [Ternary-Bonsai-2.5-27B](../ternary-bonsai-2.5-27b) | Q2_0 (ternary) | 27.0 tok/s | **33.5 tok/s (1.24x)**, full patch |
| [Inkling 2 Mini GSQ-RCO](../inkling-2-mini-gsq) | GSQ-RCO IQ3_S (IQ1_S-IQ4_NL) | 37.1 tok/s | **44.9 tok/s (1.21x)**, [`ec3dac2` patch](#inkling-2-mini-gsq-ec3dac2) |

## Upstream: current llama.cpp master
The Q1_0 / Q2_0 kernels are submitted upstream as [ggml-org/llama.cpp#33258](https://github.com/ggml-org/llama.cpp/pull/33258).
That version is `upstream-pr-q1q2.patch` here (the PR as revised for review: the kernel lives inside `mmvq.cu` behind a GCN check instead of its own file; same kernel code, re-checked on that commit: `test-backend-ops` MUL_MAT 2815/2815 and MUL_MAT_ID 1097/1097 pass, and the speeds match, see `bench-upstream-pr.txt`): it applies to current master (`ec3dac2`, 2026-11-28), has no env
switches, and only runs on gfx906. `test-backend-ops` passes (MUL_MAT, MUL_MAT_FUSION, MUL_MAT_ADD, MUL_MAT_ID).

| Model | Quant | Decode, llama.cpp master | With the PR | Prefill (pp512) |
|---|---|---|---|---|
| [Bonsai-8B](../bonsai-8b) | Q1_0 (1-bit) | 111.3 tok/s | **167.3 tok/s (1.50x)** | 958 -> 955 (same) |
| [Ternary-Bonsai-2-9B](../ternary-bonsai-2-9b) | Q2_0 (ternary) | 85.5 tok/s | **104.1 tok/s (1.22x)** | 853 -> 845 (same) |

One MI50 32 GB, `-ngl 99 -fa 1 -r 5`. Master got faster since `b54752d`, and so did the patched build.
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout ec3dac2
git apply /path/to/upstream-pr-q1q2.patch
```

## The full patch (`b54752d`)
`gfx906-kernels.patch` has more kernels (the K-quants, IQ quants, MXFP4 / Q8_0) and env switches for A/B testing. On
its own base commit:

| Model | Quant | Decode, stock llama.cpp | With the patch |
|---|---|---|---|
| [Bonsai-8B](../bonsai-8b) | Q1_0 (1-bit) | 105.7 tok/s | 156.5 tok/s (1.48x) |
| [Ternary-Bonsai-2-9B](../ternary-bonsai-2-9b) | Q2_0 (ternary) | 75.9 tok/s | 88.4 tok/s (1.17x) |
| [Ternary-Bonsai-2.5-27B](../ternary-bonsai-2.5-27b) | Q2_0 (ternary) | 27.0 tok/s | 33.5 tok/s (1.24x) |

One MI50 32 GB, flash attention on, all layers on the GPU. "Stock" is an unpatched build of the same commit (the 27B
row: `bench.sh`, kernels off vs on in the same binary, at a 190 W power cap).

## Inkling 2 Mini GSQ (`ec3dac2`)
`gfx906-kernels-ec3dac2.patch` is the full patch moved to `ec3dac2` (2026-11-28), the first llama.cpp that runs Inkling
2 Mini's looped layers, plus two kernels for that model. One handles the routed experts of one token (`MUL_MAT_ID`, new
file `g906-moe.cuh`, all of IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / Q2_0); the other is a wider
`depth_mix`. The patch also carries two decode additions that the `b54752d` patch doesn't have yet: the q8_1 copy of
an activation is reused by every matrix that reads it (`QCACHE`), and RMS-norm writes that copy directly (`NORMQ`).

| Model | Quant | Decode, kernels off (= `ec3dac2`) | With the patch | Prefill (pp512) |
|---|---|---|---|---|
| [Inkling 2 Mini GSQ-RCO](../inkling-2-mini-gsq) | GSQ-RCO IQ3_S | 37.1 tok/s | **44.9 tok/s (1.21x)** | 607 -> 607 (same) |

Decode KL divergence against unpatched `ec3dac2` is 0.0097. That is at stock llama.cpp's own prefill-vs-decode
difference (0.0102); see [../inkling-2-mini-gsq](../inkling-2-mini-gsq#quality-kl-divergence). Sustained on a poorly
cooled card: 40.5 tok/s.
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout ec3dac2
git apply /path/to/gfx906-kernels-ec3dac2.patch && ./build-gfx906.sh
```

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
| `GGML_G906_MMVQ_CHECK=1` | run the stock kernel too and print the difference (one check buffer per GPU). Calls made while a HIP graph is being captured run unchecked: `GGML_CUDA_DISABLE_GRAPHS=1` checks every call |
| `GGML_G906_MOE=0` | (`ec3dac2` patch) the one-token MoE expert kernel off |
| `GGML_G906_DMIX=0` | (`ec3dac2` patch) the wide `depth_mix` off |
| `GGML_G906_QCACHE=0` | (`ec3dac2` patch) no reuse of the q8_1 activation copy |
| `GGML_G906_NORMQ=0` | (`ec3dac2` patch) RMS-norm doesn't write the q8_1 copy |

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
alternating, for prefill (pp512) and decode (tg128), and waits for the card to cool below 60 C before each run, so off and on start from the same state. These are cool-card numbers; on a poorly cooled card sustained speed is lower (see [Sustained use and temperatures](../inkling-2-mini#sustained-use-and-temperatures)):
```bash
./bench.sh build-906/bin/llama-bench Bonsai-8B-Q1_0.gguf
```
In a ROCm container, pass a wrapper script that forwards the `GGML_G906_*` environment variables.

## Test system
- **GPU:** one Radeon Instinct MI50 32 GB (gfx906, HBM2), passive, with a blower fan. Power cap up to 225 W. These are cool-card numbers; with weak cooling, sustained work is slower (see
  [Sustained use and temperatures](../inkling-2-mini#sustained-use-and-temperatures))
- **CPU / RAM:** Threadripper 2950X, 128 GB DDR4-2400 in quad channel
- **OS:** Ubuntu 26.04 LTS, kernel 7.0, stock amdgpu. No ROCm on the host: built and run in the
  `mixa3607/rocm-gfx906:7.14-complete` Docker image
