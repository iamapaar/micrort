# How MicroRT works

MicroRT is a patch for llama.cpp's HIP backend: three kernels in their own files, plus a few lines in three llama.cpp
files that offer each operation to MicroRT first. This page explains the design of each kernel and walks through the
code. The kernel sources are in [src/ggml-cuda/](../src/ggml-cuda/); the hooks are in [patches/micrort-hooks.patch](../patches/micrort-hooks.patch).

Suggested reading order: the hooks, then kernel 3 (plain HIP), kernel 2, and kernel 1 (the densest).

## Hooks

| File | Lines added | What it does |
|---|---|---|
| `mm.cu`, in `ggml_cuda_mul_mat` | 5 | Before any stock matmul is chosen, offer the matmul to kernel 1. |
| `fusion.cu`, in `ggml_cuda_should_fuse_mul_mat_q` | 4 | Stock fuses the FFN gate and up matmuls into one launch that bypasses `ggml_cuda_mul_mat`. When kernel 1 wants them, fusion is declined so they reach `mm.cu` separately. |
| `fattn.cu`, in `ggml_cuda_flash_attn_ext` | 6 | Offer prompt batches to kernel 2, then single-token decode to kernel 3; otherwise stock flash attention. |

**Every kernel follows the same pattern:** a `*_wants()` function checks every condition the kernel relies on (GPU
architecture, tensor types, shapes, strides, mask type, buffer usage) and returns false on anything else, so the
caller runs stock code. MicroRT never sees a case it was not written for.

In `mm.cu` the hook returns `false` after kernel 1 runs. That return value tells the caller whether a weight scale
was folded into the matmul; kernel 1 declines matmuls with weight scales, so `false` is correct.

Code shared by the kernels (the RDNA2 build guard, environment switches, and the split-KV combine kernel) is in `micrort-common.cuh`. All `GGML_MICRORT*` variables are read once per process.

## Kernel 3: q8_0 KV-cache decode attention (`micrort-dec.cu`)

**Problem.** When generating, one new token attends to all L cached keys. This is purely memory-bound: every K/V byte
is used once. Stock's vector flash-attention kernel moves about 5× the KV bytes through the memory fabric
(about 180 MB per call for 36 MB of KV at 16k context, measured on llama.cpp `96585a5`). The goal is to read each byte once, at
full bandwidth; kernel 3 moves 37 MB.

**Data flow.** One workgroup handles one KV head `hk`, one head group `hg` and one key range `[jb, je)`.

1. **Q to int8** (start of `dec_main`): 32 threads per head quantize its 128 floats into four q8_0-style blocks of 32 int8
   values plus a scale. The scale also folds in `scale × log2(e)`, so the softmax can use `exp2`. K stays in its
   compact int8 form, and Q (which is tiny) is converted once.
2. **Thread layout:** `b = tid & 3` selects which of the four q8_0 blocks of a 128-dim row the thread owns;
   `kk = tid >> 2` is one of 64 key slots. A 128-key chunk takes two passes.
3. **QK** (`// ---- QK ----` in `dec_main`): `load_block` reads a 34-byte q8_0 block with aligned dword loads. Half of the blocks
   start 2 bytes past a dword boundary, which `alignbyte` (`realign`) fixes without byte loads. Eight `sdot4`
   instructions (4 int8 multiply-adds each) produce a partial dot product, and two `shfl_xor` steps sum the four
   blocks. Scores plus the mask go to LDS.
4. **Online softmax**: wave `h` owns head `h`. It finds the chunk maximum, rescales the running
   maximum `m` and sum `l`, and writes probabilities back to LDS. Masked keys carry −∞, so `exp2` gives them 0.
5. **PV**: the same block mapping; each lane accumulates 32 output dims per head.
6. **Reduce** (end of `dec_main`): across the 16 lanes that share a block (shuffles), then across the 8 waves (LDS).
   Each key range writes a partial output and its `(m, l)`.
7. **Combine** (`splitk_combine` in `micrort-common.cuh`): merges key ranges as `Σ acc_s·2^(m_s−M) / Σ l_s·2^(m_s−M)`, rescaling each range to a
   shared maximum `M`.

**GQA 1–8.** `G` is the number of query heads per KV head. A workgroup serves up to four (`GQ`, a template parameter);
larger groups are split into `NG = ceil(G/4)` head groups of `GQ = ceil(G/NG)`, so G = 7 runs as 4 + 3. `nh` is the number of real heads in a group; a short last group computes a duplicate head but never writes it. Serving
all seven heads from one workgroup would need more registers than a wave has; the two groups run side by side, so the
second read of K/V mostly hits the cache.

**Work split:** `sph = 80 / (Hkv·NG)` key ranges per head, aiming at ~80 workgroups (about three per compute unit on a
28-CU GPU), which hid memory latency best in measurements.

## Kernel 2: flash-attention prefill (`micrort-fa.cu`)

**Problem.** While a prompt is read, N tokens attend to L keys: about N·L·D multiply-adds per head, so this is
compute-bound. On RDNA2, stock's tile kernel spends much of its time staging K/V through LDS and shuffling.

**Key idea: lanes = queries.** Each lane holds one (token, head) query. All lanes need the same K/V element at the
same time, so K/V can arrive through **scalar loads** (one load for the whole wave, into SGPRs) and feed
`v_dot2_f32_f16` directly. Q and the output accumulator stay in each lane's VGPRs for the whole kernel.

**Data flow.**

1. **`kv_prep`** converts K and V (q8_0 or f16) into f16 planes of 128 dims. K: `[head][key][128]`.
   V: interleaved by key pairs, `[head][key/2][128][2]`, so one `v_dot2` multiplies two probabilities by two keys'
   values.
2. **`kv_max`**: for each group of tokens, the last key any of them can see under the causal mask. The main
   loop stops there, skipping the masked upper triangle.
3. **`fa_main`**:
   - **Lane mapping**: `i = grp·TPW + lane/G` is the token and `h = hk·G + lane%G` the head, with
     `TPW = 32/G` tokens per wave. G = 4 gives 8 tokens × 4 heads; G = 7 gives 4 × 7, and lanes 28–31 idle
     (`valid`).
   - **Q** is pre-scaled by `scale·log2(e)` and packed as f16 pairs.
   - **Per chunk of 16 keys:** `FA_QK_BLOCK` computes 16 scores; the mask is added; the online softmax
     rescales only when some lane's maximum grew, detected with a wave ballot; probabilities go to f16 and
     `FA_PV_FULL` accumulates the output.
   - Fully masked rows return 0, matching stock.
4. **`micrort-fa-blocks.h`** holds the two inner blocks as generated inline assembly
   ([tools/gen_fa_blocks.py](../tools/gen_fa_blocks.py); see below). Each is one pattern repeated: `s_load_dwordx16` of K or V
   into a double-buffered set of SGPRs, then `v_dot2` from SGPR × VGPR, so loads for the next stage overlap the math
   of the current one.
5. **Helper waves:** each workgroup has extra waves that do no math. They touch the next 4 KB of K/V so the scalar cache
   is warm when the compute waves arrive; progress counters keep them exactly one step ahead of the slowest compute
   wave.
6. **Head size 256** (Qwen3.5, Gemma 3): one wave cannot hold Q and the accumulator for 256 dims, so a pair of waves
   splits the dims and exchanges partial scores through LDS.
7. **Split-KV** (in `launch`): at long context, keys are split across workgroups for parallelism, and the shared
   `splitk_combine` merges the results, as in kernel 3.

## Generated code: `micrort-fa-blocks.h`

Kernel 2's two inner blocks are written in inline GCN assembly so that the K/V loads run exactly one stage ahead of the math (the compiler does not schedule scalar loads this way on its own). Each block is the same few instructions repeated for every dword of a 4 KB tile, about 1,100 lines each. Nobody writes or reviews that by hand: [tools/gen_fa_blocks.py](../tools/gen_fa_blocks.py) (about 100 lines) produces it, and it is the real source.

- **Change the blocks:** edit the generator, then run `python3 tools/gen_fa_blocks.py > src/ggml-cuda/micrort-fa-blocks.h`.
- **Check:** CI regenerates the file and fails if it differs from the committed one.

This follows the same practice as llama.cpp, which generates its CUDA template instances with `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` and commits the output.

## Kernel 1: K-quant prompt matmul (`micrort-kq.cu`)

**Problem.** Prompt matmuls compute Y[N tokens × M rows] = X·Wᵀ with Q4_K, Q5_K or Q6_K weights. They are
compute-bound from N ≈ 48. Stock's MMQ quantizes activations to q8_1 and uses int8 dot products; MicroRT uses the
same idea with two changes: activations reach the math as **scalar operands**, and the activation format is cheaper
to produce and more precise.

**Q4_K in brief.** A 256-value super-block holds 8 sub-blocks of 32. Each sub-block has a 6-bit scale `sc` and a 6-bit
minimum `mn`; the super-block has f16 `d` and `dmin`. A weight is `w = d·sc·q − dmin·mn`, with `q` in 0..15. Against
activations `a = da·qa`:

    Σ w·a = da · ( d·Σ_s sc_s·(q·qa)_s − dmin·Σ_s mn_s·(Σ qa)_s )

So the kernel needs integer dot products per sub-block and per-32 activation sums for the minimum term. Q6_K has no
minimum (`w = d·sc·(q − 32)`), so it skips the sums.

**Data flow.**

1. **`quant_i16`** quantizes activations: one scale per (token, super-block), `amax/127`, plus a
   power-of-two shift `e` of 0–3 per group of 32 when the group's values are small, for up to 3 extra bits
   of precision. Because the factor is a power of two, the integer dot product is shifted back exactly, with no float
   math in the inner loop. The output is interleaved by 16 tokens: the same k for 16 consecutive tokens sits in 16
   consecutive ints.
2. **`mm_sact16`**: a workgroup computes 64 weight rows × 128 tokens (8 waves × 16 tokens); a lane owns
   rows `lane` and `lane + 32`.
   - **Weights to LDS:** 4-, 5- or 6-bit values are unpacked to int8. The row stride of 68 dwords (not 64) offsets
     each row by 4 banks, so the 32 lanes reading the same column of 32 rows do not collide on LDS banks. For Q6_K,
     `sub32x4` subtracts 32 from four bytes at once.
   - **Inner loop** (step 2 in `mm_sact16`): thanks to the 16-token interleave, every lane needs the same activation word at
     each step, so it is loaded once into an SGPR, and `sdot4` multiplies four int8 weights (VGPR) by four int8
     activations (SGPR). At each sub-block end: `isc += (sc · dot) << shift`.
   - **Float math once per super-block** (step 3): `acc += da·(d·isc − dmin·imn)`.
3. **Grid:** M/64 × N/128 workgroups, 8 waves per SIMD (two workgroups per compute unit). Unroll depth and prefetch are
   chosen per format from measurements.

Kernel 1 declines weights in temporary compute buffers, mirroring stock's padding rule in `mm.cu`, so it only reads
real model weights.

## Testing

From a llama.cpp checkout with MicroRT added (see [CONTRIBUTING.md](../CONTRIBUTING.md#development)) and `test-backend-ops` built:

```bash
# every flash-attention case vs the CPU backend, MicroRT forced on for all sizes
GGML_MICRORT=1 GGML_MICRORT_FA_MIN_N=1 GGML_MICRORT_DEC_MIN_L=0 ./build/bin/test-backend-ops -o FLASH_ATTN_EXT -b ROCm0
# kernel 3 alone (kernel 2 would otherwise take decode cases whose length is a multiple of 16)
GGML_MICRORT=1 GGML_MICRORT_FA=0 GGML_MICRORT_DEC_MIN_L=0 ./build/bin/test-backend-ops -o FLASH_ATTN_EXT -b ROCm0
# matmuls vs the CPU backend, kernel 1 forced on for all batch sizes
GGML_MICRORT=1 GGML_MICRORT_MIN_N=1 ./build/bin/test-backend-ops -o MUL_MAT -b ROCm0
```

`GGML_MICRORT_LOG=1` prints every call routed to MicroRT, which confirms the tests exercise the kernels.
