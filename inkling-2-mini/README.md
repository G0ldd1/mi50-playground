# Inkling 2 Mini on gfx906

`gfx906-kernels.patch` adds gfx906 kernels to [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini)
at commit `27daec5e608aa59dab45184e82a1f0611ea7c1aa`. All of the code is under `#if defined(STRATA_USE_HIP)`, so CUDA
builds don't change.

## Results (one MI50 32 GB, UD-Q4_K_XL)
| | Stock HIP port | With the patch |
|---|---|---|
| Decode, one chat | 39 tok/s | 83 tok/s |
| Decode, 8 chats (`--parallel 8`) | 28 tok/s total | ~200 tok/s total (~25 each) |
| Prefill, 4K tokens | 486 tok/s | ~800 tok/s |
| Decode at 16K context | 57 tok/s | 76 tok/s |

Correctness against the stock path: greedy top-1 matched on 63 of 63 forced tokens, with logit error at the stock
path's own noise. Multi-chat KL against single-chat is at most 5.8e-4.

## Test system
All numbers here are from this machine:
- **GPU:** one Radeon Instinct MI50 32 GB (gfx906, HBM2), passive, with a blower fan. It needs `pci=realloc` on the
  kernel command line. Power cap up to 225 W; a script drops it to 100 W at 96 C junction, so the benchmark waits for
  the card to cool before each run
- **CPU / RAM:** Threadripper 2950X, 128 GB DDR4-2400 in quad channel
- **OS:** Ubuntu 26.04 LTS, kernel 7.0, stock amdgpu. No ROCm on the host: built and run in the
  `mixa3607/rocm-gfx906:7.14-complete` Docker image
- **Model:** Inkling 2 Mini UD-Q4_K_XL (unsloth, old-layout GGUF), FP8 KV cache

## VRAM
The model's weights alone are about 17.6 GB, so the full model in VRAM needs a 32 GB card (MI50 32 GB / MI60). On a
16 GB card, the kernels still run (same gfx906 chip), but the engine keeps the experts in system RAM, and decode drops
to about 22 tok/s. A smaller context doesn't help, because the weights don't fit on their own. Not tested on a 16 GB card.

## Proving the decode speed
`bench.sh` runs the same binary, model and prompt with every gfx906 kernel switched off and then on, alternating,
and waits for the card to cool below 60 C before each run. (Upstream doesn't compile for HIP on its own, and the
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

## Kernels
- NVFP4 and Q8_0 experts with int8 dot4 (codes turned into int8 by `v_perm` tables), plus grouped versions for many chats
- Dense Q8 matrix-vector (the input is quantized once), and batched versions for up to 8 chats
- Router, loop gate, and fused small kernels (fewer launches)
- Flash-attention prefill re-tiled for 64 KB LDS, and a grouped expert GEMM for prefill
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
git checkout 27daec5e608aa59dab45184e82a1f0611ea7c1aa
git apply /path/to/gfx906-kernels.patch
```
Build with ROCm (for example in the `mixa3607/rocm-gfx906` image):
```bash
cmake -S . -B build-906 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON \
  -DSTRATA_PREFILL_MMQ=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DAMDGPU_TARGETS=gfx906 -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build-906 maya-ik2
```
Run with `IK2_KV=fp8 IK2_BATCH_PREFILL=1 IK2_FLASH=1 IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0`. The model is the old-layout
GGUF (`unsloth/Inkling-2-Mini-GGUF`, folder `Old_Support/`). On 32 GB, `--max-context` up to 786432 fits with
`--parallel 8`; above that the experts move to host RAM and speed drops by about 4x.
