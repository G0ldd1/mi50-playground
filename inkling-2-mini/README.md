# Inkling 2 Mini on gfx906

`gfx906-kernels.patch` adds gfx906 kernels to [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini)
at commit `27daec5e608aa59dab45184e82a1f0611ea7c1aa`. All of the code is under `#if defined(STRATA_USE_HIP)`, so CUDA
builds don't change.

The patch also runs the smaller GSQ-RCO IQ3_S file (11.4 GB, 84.6 tok/s): see [../inkling-2-mini-gsq](../inkling-2-mini-gsq).
This file was re-checked with that patch (2026-11-29, `bench-mi50-recheck-2026-11-29.txt`): 83.7 tok/s decode, so
adding GSQ support didn't slow UD down.

## Results (one MI50 32 GB, UD-Q4_K_XL)
| | Stock HIP port | With the patch |
|---|---|---|
| Decode, one chat | 41.8 tok/s | 83 tok/s |
| Decode, 8 chats (`--parallel 8`) | 28 tok/s total | ~200 tok/s total (~25 each) |
| Prefill, 4K tokens | 486 tok/s | ~800 tok/s |
| Decode at 16K context | 57 tok/s | 76 tok/s |

These are cool-card numbers (`bench.sh` lets the card cool before each run). On my weakly cooled card, sustained agent
work runs at about 60 tok/s: see [Sustained use and temperatures](#sustained-use-and-temperatures).

Correctness against the stock path: greedy top-1 matched on 63 of 63 forced tokens, with logit error at the stock
path's own noise. Multi-chat KL against single-chat is at most 5.8e-4.

## Test system
All numbers here are from this machine:
- **GPU:** one Radeon Instinct MI50 32 GB (gfx906, HBM2), passive, with a blower fan that doesn't move enough air
  (see [Sustained use and temperatures](#sustained-use-and-temperatures)). It needs `pci=realloc` on the kernel
  command line. A watchdog script floats the power cap between 100 and 190 W to hold the junction at 85 C
- **CPU / RAM:** Threadripper 2950X, 128 GB DDR4-2400 in quad channel
- **OS:** Ubuntu 26.04 LTS, kernel 7.0, stock amdgpu. No ROCm on the host: built and run in the
  `mixa3607/rocm-gfx906:7.14-complete` Docker image
- **Model:** Inkling 2 Mini UD-Q4_K_XL (unsloth, old-layout GGUF), FP8 KV cache

## VRAM
The model's weights alone are about 17.6 GB, so the full model in VRAM needs a 32 GB card (MI50 32 GB / MI60). On a
16 GB card, the kernels still run (same gfx906 chip), but the engine keeps the experts in system RAM, and decode drops
to about 22 tok/s. A smaller context doesn't help, because the weights don't fit on their own. Not tested on a 16 GB card.

## Host RAM
Fixed on 2026-12-03 ([issue #4](https://github.com/G0ldd1/mi50-playground/issues/4)): while loading, ROCm locked the
whole mapped GGUF in host memory (15.8 GB for UD-Q4_K_XL). On a PC with 16 GB of RAM that is past amdgpu's limit:
dmesg shows `SVM mapping failed, exceeds resident system memory limit` and the first request hangs. The patch now
copies the weights to the GPU through two small pinned buffers, and the load locks about 0.3 GB. Generated tokens are
identical and decode speed is unchanged. Measured with the driver's own counter (`/sys/kernel/debug/kfd/mem_limit`) on
my 128 GB machine, not yet on a 16 GB PC.

- A 32 GB card in a 16 GB PC should now work. The first load reads the 17.6 GB file from disk, so it takes longer
  than the ones after it.
- If the experts don't fit in VRAM and are bigger than 3/4 of the host's RAM, they're read from the mapped file
  instead of pinned copies.
- `IK2_BOUNCE=0` brings back the old direct copies.

If you used the patch before 2026-12-03, re-download `gfx906-kernels.patch`, apply it to a fresh checkout of the
commit below and rebuild.

## Proving the decode speed
`bench.sh` runs the same binary, model and prompt with every gfx906 kernel switched off and then on, alternating,
and waits for the card to cool below 60 C before each run. Each run is one short reply (a 59-token prompt, 256
tokens generated). That is on purpose: off and on start from the same state, so one run doesn't inherit the last
one's heat, and it is close to an agentic workload, where the model rarely writes more than a couple of thousand
tokens before a tool runs. It measures the kernels on a cool card, not sustained speed on a poorly cooled one (see
below). (Upstream doesn't compile for HIP on its own, and the
patch carries those fixes too. So "off" means the stock HIP code path inside the patched build.)
```bash
./bench.sh build-906/maya-ik2 models/Inkling-2-Mini-UD-Q4_K_XL.gguf
```
In a ROCm container, pass a wrapper script that forwards the `IK2_*` environment variables. Result on one MI50 32 GB
(`bench-mi50.txt`):
```
run 1: kernels off 41.74 tok/s, on 83.11 tok/s
run 2: kernels off 41.82 tok/s, on 83.04 tok/s
run 3: kernels off 41.82 tok/s, on 83.10 tok/s
median: kernels off 41.8 tok/s, on 83.1 tok/s, 1.99x
```

## Sustained use and temperatures
The bench numbers need a card that stays cool. Mine doesn't: the cooling is the weak link in this build, not the
kernels. To check real use, I ran a ~3-minute coding task through my agent (pi: writing code, running tests, several
tool calls, one chat) and logged the card every 5 s. Tool calls take only a few seconds, so the card never really rests
between replies.

| Same task, same card | Decode, sustained | Junction |
|---|---|---|
| Watchdog holding 85 C (my setup) | 57-60 tok/s | steady ~85 C |
| Fixed 140 W cap | 67-71 tok/s | still climbing at the end, 98 C |
| Cool card (`bench.sh`) | 83 tok/s | below 60 C at the start of each run |

- The card is passive with a blower that doesn't push enough air. Under load it heats up evenly: edge 85 C, junction
  96 C, memory 90 C. The edge-to-junction gap is normal, so the paste is fine; the fins don't get enough airflow.
- From a cold start, the agent's first request read a 13.5K-token prompt and then wrote ~2,300 tokens straight, about
  45 s of the GPU at full load. By then the junction reached 85 C, and from then on the watchdog held the card at
  ~100 W and 1.1-1.3 GHz. It also silently overrides any manual power cap.
- The watchdog was an oversight: it chases a temperature target instead of a sensible fixed cap. More watts doesn't mean
  more tokens on these cards. I'd recommend a **fixed cap around 150 W** with good airflow rather than the 225 W
  default (140 W is what I measured above; 150 W is a recommendation, not a measurement). Builds cool differently, so test a few caps on yours: watch tok/s and the junction in `amdgpu_top`
  during real use, and pick how much speed to give up for better thermals.

With good airflow the ~80 tok/s numbers hold for long jobs. With cooling like mine, expect ~60 in sustained work until
the airflow is fixed (a sealed shroud and a stronger blower are next).

## Kernels
- NVFP4 and Q8_0 experts with int8 dot4 (codes turned into int8 by `v_perm` tables), plus grouped versions for many chats
- Dense Q8 matrix-vector (the input is quantized once), and batched versions for up to 8 chats
- Router, loop gate, and fused small kernels (fewer launches)
- Flash-attention prefill re-tiled for 64 KB LDS, and a grouped expert GEMM for prefill (NVFP4 / Q8_0, and since
  2026-11-29 the GSQ file's IQ / Q2_0 types)
- Decode attention (paged global KV and sliding rings, FP8 KV)
- Attention residual over the past block states (decode): one block per job with everything in registers and DPP
  wave sums. Its knobs (`src/ik2/g906_tuned.h`) were picked by a kernel search against the stock kernel; it is
  about 1.3x the stock kernel on its own and adds about 4% to decode (79 to 83 tok/s). Its outputs differ from the
  stock kernel only by float rounding (about 1e-7 relative)

Every kernel has an environment switch that turns it off: `IK2_G906=0` turns off all of them. The others are
`IK2_G906_DENSE`, `_LG`, `_PF`, `_FA`, `_DA`, `_DE`, `_DES`, `_B`, `_HR`, `_GROUP`, `_BF`, `_AR`, `IK2_SLOTS_G906` and `IK2_FUSE`.

## Use
```bash
git clone https://github.com/alesha-pro/maya-inkling-mini && cd maya-inkling-mini
git fetch origin 27daec5e608aa59dab45184e82a1f0611ea7c1aa   # upstream rewrote main: fetch the commit by its id
git checkout --detach 27daec5e608aa59dab45184e82a1f0611ea7c1aa
git apply /path/to/gfx906-kernels.patch
```
Build with ROCm (for example in the `mixa3607/rocm-gfx906` image):
```bash
cmake -S . -B build-906 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON \
  -DSTRATA_PREFILL_MMQ=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DAMDGPU_TARGETS=gfx906 -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build-906 maya-ik2
```
Run with `IK2_KV=fp8 IK2_BATCH_PREFILL=1 IK2_FLASH=1 IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0`. `IK2_ATTN_MMA=0` and `IK2_EXPERT_MMA=0` are required: without them most of the gfx906 kernels are skipped and decode is about half speed (41.7 vs 81.8 tok/s), so put them in your server config's `env` too. The MTP / DSpark drafter (`--draft models/mtp.safetensors`; the `dspark-*.gguf` file is for llama.cpp and won't load) is break-even on the MI50, so I leave it off. The model is the old-layout
GGUF (`unsloth/Inkling-2-Mini-GGUF`, folder `Old_Support/`). On 32 GB, `--max-context` up to 786432 fits with
`--parallel 8`; above that the experts move to host RAM and speed drops by about 4x.

**Images:** build `maya-vision` (CPU encoder) as in maya's guide against llama.cpp `b12590`, and use the
`mmproj-BF16.gguf` from `unsloth/Inkling-2-Mini-GGUF`. For the GSQ files see
[../inkling-2-mini-gsq](../inkling-2-mini-gsq#images): `b12590` can't open them.
