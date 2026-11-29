# Inkling 2 Mini GSQ-RCO IQ3_S on gfx906

[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), file
`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.4 GB). The same Inkling 2 Mini as [../inkling-2-mini](../inkling-2-mini), quantized
with GSQ-RCO: experts in IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S (gate + up) and IQ4_NL / Q2_0 (down), the
rest in IQ4_XS, Q4_K-Q8_0 and BF16. It is 6 GB smaller than the UD-Q4_K_XL file and keeps the model's scores: the model
card gives 99.2% recovery (AIME25 98.33 vs 99.33, GPQA-Diamond 86.20 vs 86.87, LiveCodeBench v6 79.05 vs 79.62).

Two engines run it here, each with its own patch:
- [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) with [../inkling-2-mini/gfx906-kernels.patch](../inkling-2-mini)
  (one patch for both Inkling files). Stock maya does not load this file at all (newer tensor names, IQ expert types).
- llama.cpp `ec3dac2` with [../llama.cpp/gfx906-kernels-ec3dac2.patch](../llama.cpp#inkling-2-mini-gsq-ec3dac2). The repo's
  other llama.cpp models use `b54752d`, which is too old for this model's looped layers.

## Results (one MI50 32 GB)
| | maya, kernels off | **maya, with the patch** | llama.cpp `ec3dac2` | **llama.cpp + patch** |
|---|---|---|---|---|
| Decode, one chat | 18.2 tok/s | **84.6 tok/s (4.64x)** | 37.1 tok/s | **44.9 tok/s (1.21x)** |
| Prefill | 470 tok/s (4K) | **666 tok/s (4K)** | 607 tok/s (pp512) | 607 tok/s (pp512) |
| Prefill at 16K | | **658 tok/s** | | |
| Decode at 16K context | 16.1 tok/s | 70.3 tok/s | 31.2 tok/s | 38.2 tok/s |
| VRAM, 8K context | | 12.5 GiB | | 14.7 GiB |

- maya "off" is the patched binary with every gfx906 kernel switched off. Stock maya can't load the file, so this is
  the closest thing to a stock baseline. Against the UD-Q4_K_XL file on the same patched build (`bench.sh`, same card,
  same day): 83.7 tok/s decode, 770 tok/s prefill at 4K, 72.8 tok/s at 16K. So GSQ decodes as fast as UD (+1%), and
  prefill is 666 vs 770 (see below).
- llama.cpp "off" is the patched binary with every gfx906 kernel switched off. It matches an unpatched `ec3dac2` build
  (37.0 tok/s decode, 614 tok/s prefill; `bench-llama.txt`).
- **Prefill (2026-11-29):** maya's grouped expert GEMM for prefill (see [../inkling-2-mini](../inkling-2-mini#kernels))
  was written for the UD file's NVFP4 and Q8_0 experts, so GSQ's IQ1_S-IQ3_S / IQ4_NL / Q2_0 experts used to go
  through the generic path (decode each expert to FP16, then one GEMM per expert): 488 tok/s at 4K, 447 at 16K. The
  GEMM now also takes those 8 types (it decodes each 64-weight step into LDS as FP16, then the same `v_dot2` tiles):
  666 tok/s at 4K (1.36x), 658 at 16K (1.47x). Decode doesn't change. `IK2_G906_PFX=0` turns it off. It is still
  below UD's 770 because the IQ decoders cost more per weight than NVFP4 / Q8_0 (`prefill-maya.txt`).
- Prefill quality: the first reply token after a 4K prompt, and the 255 after it, against a reference that reads the
  whole prompt one token at a time (no prefill kernels at all): mean KL 0.00033 with the new GEMM, 0.00031 with the
  old path; top-1 agreement 99.6% vs 100%. (UD's NVFP4 GEMM on the same test: 0.00019.)
- llama.cpp's prefill is not touched by its patch (607 tok/s either way).

These are cool-card numbers (`bench.sh` waits for the card to cool below 60 C before each run). On my weakly cooled
card, sustained work runs at about 69 tok/s on maya and 40.5 on llama.cpp: see
[Sustained use and temperatures](#sustained-use-and-temperatures).

`bench.sh` (both engines: off and on alternating, same binary, model and prompt; `bench-mi50.txt`, `bench-llama.txt`):
```
maya:      run 1: kernels off 18.23 tok/s, on 84.52 tok/s
           run 2: kernels off 18.21 tok/s, on 84.58 tok/s
           run 3: kernels off 18.22 tok/s, on 84.57 tok/s
           median: kernels off 18.2 tok/s, on 84.6 tok/s, 4.64x
llama.cpp: median tg: kernels off 37.1 tok/s, on 44.9 tok/s, 1.21x
           median pp: kernels off 606.8 tok/s, on 607.0 tok/s, 1.00x
```

## Quality: KL divergence
Low-bit kernels can be fast and wrong, so both engines were checked on the decode path. For each position of a text,
the model gives a probability for every token in its vocabulary. The KL divergence (KLD) measures how far the fast
path's probabilities are from a reference's: 0 means identical. For scale, a good 4-5-bit quant is around 0.01-0.05
against the full model.

Both runs are fed the same tokens: 32 prompt tokens, then the next tokens of `kld-text.txt` (the first 14,000 bytes of
the GPL-3 text) forced one at a time, so every step is a real decode step.

| | Reference | Mean KLD | p99 | Same top token | PPL ratio |
|---|---|---|---|---|---|
| maya, with the patch (1,535 steps) | maya's slow path (`IK2_G906Q=0 IK2_REQ8=0`) | 0.0135 | 0.18 | 97.2% | 0.993 |
| llama.cpp + patch, decode (`-ub 1`, 3,072 tokens) | unpatched `ec3dac2`, decode | 0.0097 | 0.12 | 96.8% | 0.995 |
| *unpatched llama.cpp, prefill path (`-ub 512`)* | *unpatched `ec3dac2`, decode* | *0.0102* | *0.13* | *97.1%* | *0.994* |

The last row is the yardstick. Stock llama.cpp, run through its own prefill kernels instead of its decode kernels,
differs from itself by 0.0102. Both patches land at that level: the gain doesn't cost accuracy beyond the rounding
differences stock code already has between its own paths. (This text is the GPL, which models know nearly by heart,
so its probabilities are sharp and KLD reads higher than on ordinary text. On a private 5,000-token text, maya's
patch gave 0.0063 and llama.cpp's 0.0054, against a stock floor of 0.0056.)

Both engines are deterministic. The same build run twice gives bit-identical logits on maya (KLD exactly 0) and the
same digits on every llama.cpp line, so these numbers are exact, not noisy. Logs: `kld-maya.txt`, `kld-llama.txt`.
To repeat on maya: `./kld.sh MAYA_IK2_BIN Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (~4 GB of logits written to the current folder).
On llama.cpp: `llama-perplexity -f kld-text.txt -c 512 --chunks 6 -ub 1 --kl-divergence-base ref.kld` on stock,
then the same with `--kl-divergence` on the patched build.

## VRAM
Peak VRAM while generating, 8K context, one chat (read from amdgpu): maya **12.5 GiB** (the UD file: 18.0 GiB), llama.cpp
14.7 GiB. On maya the model should fit a 16 GB MI50 with room for context, where the UD file doesn't: on 16 GB, UD's
experts live in system RAM and decode drops to about 22 tok/s. Not tested on a 16 GB card.

## Several chats at once
**maya**: the server with `--parallel 8` and 8 chats at once (`loadtest.py 8 600`, replies of 200-600 tokens):
**~168 tok/s total** (15-33 tok/s each, by the server's own timings). With the kernels off: about 7 tok/s total.
One chat alone on the same 8-slot server runs at 79.8 tok/s (84.6 from the command line), so keeping 8 slots
open costs a lone user about 6%. UD on the same setup: ~200 tok/s total ([../inkling-2-mini](../inkling-2-mini)).

**llama.cpp**: `llama-batched-bench`, each chat a 128-token prompt and 128 tokens generated, total decode speed of
all chats (`bench-chats.txt`):

| Chats | Kernels off | With the patch |
|---|---|---|
| 1 | 36.7 | 43.9, 1.20x |
| 2 | 55.5 | 58.6, 1.06x |
| 4 | 72.7 | 72.5, same |
| 6 | 88.0 | 89.0, same |
| 8 | 101.5 | 100.8, same |

As with the other llama.cpp models here, the gain is in single-chat decode. From 4 chats on, the stock kernels are
as fast.

## Decode at context depth
Decode speed after the context already holds this many tokens (`bench-depth.txt`; maya: a 16K-token prompt, then
128 tokens; llama.cpp: `llama-bench -d`, tg128):

| Context | maya, off | maya, patch | llama.cpp, off | llama.cpp, patch |
|---|---|---|---|---|
| empty | 18.2 | 84.6 | 37.1 | 44.7 (1.20x) |
| 4K | | | 35.3 | 42.3 (1.20x) |
| 16K | 16.1 | 70.3 (4.4x) | 31.2 | 38.2 (1.22x) |
| 32K | | | 29.0 | 34.6 (1.19x) |

## Sustained use and temperatures
The numbers above are from a cool card. Mine isn't cool in real use: it's passive with a blower that doesn't move
enough air, and a watchdog (my setup, see [../inkling-2-mini](../inkling-2-mini#sustained-use-and-temperatures))
lowers the power cap to keep the junction near 85 C. To see what that does here, each engine served one chat for
10 minutes, replies back to back (up to 1,000 tokens each, a few seconds' pause between them), with the card logged
after every reply (`sustained-maya.txt`, `sustained-llama.txt`).

| 10 minutes, one chat | First replies | Steady state | Junction | Power cap (watchdog) |
|---|---|---|---|---|
| maya + patch | 84 tok/s | **69 tok/s** after ~2 min | 70 C -> 84 C | 190 W -> 100 W within a minute |
| llama.cpp + patch | 43.6 tok/s | **40.5 tok/s** after ~1 min | 77 C -> 86 C | 190 W -> 100 W within a minute |

- The junction climbs to 84-86 C within a minute or two, the watchdog drops the cap to 100 W, and decode settles:
  maya loses about 18%, llama.cpp about 7%.
- Even throttled at 100 W, maya at 69 tok/s is still 1.7x llama.cpp's cool-card speed.
- The watchdog is a poor setup: it chases a temperature instead of using a sensible fixed cap. With good airflow the
  cool-card numbers hold for long jobs. I'd recommend a fixed cap around 150 W and real airflow (a sealed shroud and a
  stronger blower), and checking tok/s and junction in `amdgpu_top` on your own card.
- (The logs' clock and power columns are read between replies, so they show idle values; the junction and the cap are
  what matter there.)

## How
Decode on this model is mostly the routed experts: 8 of 128 per token, in six different low-bit types, through 24
layers. Layers 6-17 run three times, so there are 48 layer visits per token.

**maya** (`src/ik2/ik2_g906q.cuh` in the patch):
- Expert gate + up + SwiGLU in one kernel, and the down projection in another. A 64-lane wave works on 8 rows: an 8-lane
  group per row, each lane one 32-weight chunk of every 256-weight super-block, so no lane idles whatever the row
  length is. The down rows are 1,152 weights (4.5 super-blocks); the last, partial super-block masks its dead lanes.
- The activations are quantized to int8 (q8_1) once per token and the dots run on `v_dot4`. The IQ grids and sign masks
  are read from tables in LDS. The block decoders are the same as in the llama.cpp patch (`g906-mmvq.cuh`), plus IQ1_S.
- The IQ3_S and IQ1_S loops are not unrolled. Unrolled, the compiler hoists every load and runs out of registers (256 VGPRs
  and spills), which made those layers 3x slower.
- The dense weights (attention, router and shared parts: IQ4_XS / Q4_K-Q6_K / BF16 in this file) are re-quantized to
  Q8_0 when the model loads, so they take maya's existing resident Q8 path with its gfx906 kernels. `IK2_REQ8=0` keeps
  them as stored (slower: the generic path). On the UD file this changes nothing (83.8 vs 83.7 tok/s).
- The loader also reads this file's newer tensor names (`loop_msg_query`, `loop_*_ctrl`) and its BF16 tensors.

**llama.cpp** (`gfx906-kernels-ec3dac2.patch`):
- The full gfx906 patch moved to `ec3dac2`, the first llama.cpp with this model's looped layers.
- A new kernel for the routed experts of one token (`MUL_MAT_ID`, `g906-moe.cuh`): one block per expert and 32 rows,
  the same 8-lane-group layout and decoders, all 8 expert types of the file. llama.cpp's stock kernel for this case
  leaves most lanes idle at these row lengths.
- `depth_mix` (the looped layers' mixing step) runs one 1,024-thread block instead of upstream's few small blocks at decode.
- From the full patch: the q8_1 copy of an activation is reused by every matrix that reads it (`QCACHE`), and RMS-norm
  writes that copy directly (`NORMQ`).

What is left in llama.cpp is many small kernels (about 1,800 launches per token: adds, copies, norms, concats, 3-5 µs
each), which would need graph-level fusion. maya already fuses those, which is most of why it is about twice as fast
on the same expert kernels.

Switches: maya `IK2_G906Q=0` (expert kernels off), `IK2_REQ8=0` (no dense re-quantization), `IK2_G906_PFX=0` (GSQ
types out of the prefill GEMM); llama.cpp
`GGML_G906_MOE=0`, `GGML_G906_DMIX=0`, `GGML_G906_QCACHE=0`, `GGML_G906_NORMQ=0`, plus the full patch's switches
([../llama.cpp](../llama.cpp#switches)). `bench.sh` in both folders turns all of them off for its "off" runs.

## Build and run
**maya**: as in [../inkling-2-mini](../inkling-2-mini#use) (same commit, same patch, same build and run settings),
with this file as `--model`:
```bash
IK2_KV=fp8 IK2_BATCH_PREFILL=1 IK2_FLASH=1 IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0 \
  build-906/maya-ik2 --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --ctx 8192 --tokens @prompt.ids --gen 256
../mi50-playground/inkling-2-mini/bench.sh build-906/maya-ik2 Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf   # off vs on
../mi50-playground/inkling-2-mini-gsq/kld.sh build-906/maya-ik2 Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf  # quality
```
**llama.cpp**:
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout ec3dac2
git apply ../mi50-playground/llama.cpp/gfx906-kernels-ec3dac2.patch
./build-gfx906.sh                     # builds in the mixa3607/rocm-gfx906 Docker image -> build-906/bin
../mi50-playground/llama.cpp/bench.sh build-906/bin/llama-bench Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
```
In a ROCm container, pass a wrapper script as the binary that forwards the `IK2_*` / `GGML_G906_*` environment.

### Images

`maya-vision` opens the text model's vocabulary, and llama.cpp `b12590` (the version maya's guide builds it with)
doesn't know the GSQ layout (`inkling2_loop`): the server stops with `ERR cannot open the text model`. Build it against
a llama.cpp that does, e.g. `ec3dac2`, and use the GSQ file as the vision `"model"` too:
```bash
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp-ec3dac2
git -C third_party/llama.cpp-ec3dac2 checkout ec3dac2
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp-ec3dac2
cmake --build build-vision -j 24 --target maya-vision
```
Tested on the MI50 through `serve/server.py` with the IQ3_S file and `mmproj-BF16.gguf` from `unsloth/Inkling-2-Mini-GGUF`.
Or keep a `b12590` build and point only the vision `"model"` at the UD-Q4_K_XL file: only its tokenizer is read, which
is the same in both files (the image embeddings come out byte-identical).

## Test system
Same machine as [../inkling-2-mini](../inkling-2-mini#test-system): one Radeon Instinct MI50 32 GB (gfx906, HBM2,
passive with a weak blower, `pci=realloc`, watchdog-managed power cap up to 190 W), Threadripper 2950X, 128 GB
DDR4-2400 in quad channel, Ubuntu 26.04 LTS with kernel 7.0 and stock amdgpu, built and run in the
`mixa3607/rocm-gfx906:7.14-complete` Docker image. FP8 KV cache on maya, flash attention on llama.cpp.
