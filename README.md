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
</p>

<img alt="Decode speed on one MI50 32 GB: Inkling 2 Mini 42 to 83 tok/s (1.98x), Inkling 2 Mini GSQ on maya 18.2 (kernels off) to 84.6 (4.64x), Inkling 2 Mini GSQ on llama.cpp 37.1 to 44.9 (1.21x), Bonsai-8B 111.3 to 167.3 (1.50x), Ternary-Bonsai-2-9B 85.5 to 104.1 (1.22x), Ternary-Bonsai-2.5-27B 27.0 to 33.5 (1.24x)" src="assets/hero-v2.png">

| Model | Engine | Decode, 1 chat (stock -> ours) | Several chats at once |
|---|---|---|---|
| [Inkling 2 Mini](inkling-2-mini) | [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | 42 -> 83 tok/s (1.98x) | 8 chats: 28 -> ~200 tok/s total |
| [Inkling 2 Mini GSQ-RCO IQ3_S](inkling-2-mini-gsq) | [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | stock maya can't load it; kernels off 18 -> 85 tok/s (4.64x) | 8 chats: ~168 tok/s total |
| [Inkling 2 Mini GSQ-RCO IQ3_S](inkling-2-mini-gsq) | [llama.cpp](llama.cpp) `ec3dac2` | 37.1 -> 44.9 tok/s (1.21x) | 2 chats: 1.06x; 4+: same as stock |
| [Bonsai-8B](bonsai-8b) | [llama.cpp](llama.cpp) | 111 -> 167 tok/s (1.50x) | 2 chats: 1.16x; 4+: same as stock |
| [Ternary-Bonsai-2-9B](ternary-bonsai-2-9b) | [llama.cpp](llama.cpp) | 86 -> 104 tok/s (1.22x) | 2 chats: 1.07x; 4+: same as stock |
| [Ternary-Bonsai-2.5-27B](ternary-bonsai-2.5-27b) | [llama.cpp](llama.cpp) | 27.0 -> 33.5 tok/s (1.24x); 20% faster than [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906) v0.7.1 | 2+: same as stock |

One MI50 32 GB. Each folder also has prefill and decode at long context.

Each model has its own folder with results, how the kernels work and the bench logs. The engine patches (pinned to an upstream commit) are in [llama.cpp](llama.cpp) and [inkling-2-mini](inkling-2-mini).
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
