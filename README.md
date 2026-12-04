<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" width="460" alt="mi50 playground">
  </picture>
</p>

<h3 align="center">Hand-written HIP kernels for the AMD MI50 / MI60 / Radeon VII.</h3>
<p align="center">Faster local LLMs on gfx906: no matrix cores, so int8 <code>v_dot4</code> and packed FP16 instead.</p>

<p align="center">
  <a href="#quick-start-llamacpp"><b>Quick start</b></a> · <a href="llama.cpp">llama.cpp patch</a> ·
  <a href="inkling-2-mini">maya patch</a> · <a href="https://github.com/ggml-org/llama.cpp/pull/33258">Upstream PR</a>
</p>

<p align="center">
  <img alt="gfx906" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d9381e">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="tested on MI50 32 GB" src="https://img.shields.io/badge/tested%20on-MI50%2032%20GB-success">
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20this%20work-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

> [!NOTE]
> **Ruby v1.0 is out: [G0ldd1/ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906), an inference engine written only for gfx906.**
> It loads the same GGUF files (repacked losslessly at load) and checks every kernel against llama.cpp with a KLD gate.
> On one MI50 32 GB, in the same session as llama.cpp on the same file: **Qwen3.8-27B** 38.9 tok/s decode (1.28x),
> 57.6 tok/s with MTP (1.90x); **Inkling 2 Mini** 84.1 tok/s decode (2.99x). Qwen4-35B-A3B already runs on it and
> is next ([progress](https://github.com/G0ldd1/ruby-gfx906/discussions/4)).
>
> This repo stays frozen: the patches and numbers below stay valid and I'll fix anything that breaks, but new kernel
> work goes into Ruby. [Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v1.0.0) ·
> [Quickstart](https://github.com/G0ldd1/ruby-gfx906/blob/main/docs/quickstart.md) ·
> [Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-dark.png">
    <img src="assets/chart-light.png" alt="Decode speed on one MI50 32 GB: Inkling 2 Mini 42 to 83 tok/s (1.98x), Inkling 2 Mini GSQ on maya 18.2 (kernels off) to 84.6 (4.64x), Inkling 2 Mini GSQ on llama.cpp 37.1 to 44.9 (1.21x), Bonsai-8B 111.3 to 167.3 (1.50x), Ternary-Bonsai-2-9B 85.5 to 104.1 (1.22x), Ternary-Bonsai-2.5-27B 27.0 to 33.5 (1.24x)">
  </picture>
</p>

<div align="center">

| Model | Engine | Decode, 1 chat | Many chats |
|---|---|---|---|
| [Inkling 2 Mini](inkling-2-mini) | [maya](https://github.com/alesha-pro/maya-inkling-mini) | 42 → 83 tok/s (1.98×) | 8 chats: 28 → ~200 tok/s |
| [Inkling 2 Mini GSQ](inkling-2-mini-gsq) | [maya](https://github.com/alesha-pro/maya-inkling-mini) | 18 → 85 tok/s (4.64×)\* | 8 chats: ~168 tok/s |
| [Inkling 2 Mini GSQ](inkling-2-mini-gsq) | [llama.cpp](llama.cpp) | 37.1 → 44.9 tok/s (1.21×) | 2 chats: 1.06× |
| [Bonsai-8B](bonsai-8b) | [llama.cpp](llama.cpp) | 111 → 167 tok/s (1.50×) | 2 chats: 1.16× |
| [Ternary-Bonsai-2-9B](ternary-bonsai-2-9b) | [llama.cpp](llama.cpp) | 86 → 104 tok/s (1.22×) | 2 chats: 1.07× |
| [Ternary-Bonsai-2.5-27B](ternary-bonsai-2.5-27b) | [llama.cpp](llama.cpp) | 27.0 → 33.5 tok/s (1.24×) | same as stock |

</div>

Stock → with the kernels, one MI50 32 GB. maya is [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini);
Inkling 2 Mini GSQ is the GSQ-RCO IQ3_S file, and on llama.cpp it uses `ec3dac2`. On llama.cpp, 4+ chats run at stock
speed. Ternary-Bonsai-2.5-27B is 20% faster than [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906)
v0.7.1.<br>
\* Stock maya can't load the GSQ file, so the baseline is the patched build with its kernels off.

Each model has its own folder with full results (prefill, long context, temperatures), how the kernels work and the bench logs. The engine patches (pinned to an upstream commit) are in [llama.cpp](llama.cpp) and [inkling-2-mini](inkling-2-mini).
Inkling 2 Mini GSQ was also checked for quality: its decode-path KL divergence against the stock path is at stock
llama.cpp's own prefill-vs-decode noise ([inkling-2-mini-gsq](inkling-2-mini-gsq#quality-kl-divergence)).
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
