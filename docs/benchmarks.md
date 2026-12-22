# Benchmarks

All results compare stock llama.cpp with llama.cpp + MicroRT **in the same binary** (`GGML_MICRORT=0` vs `1`), so
the only difference is the MicroRT kernels.

> **Which llama.cpp these numbers are for.** Unless stated otherwise, results are from llama.cpp `35af7e7`. Newer
> versions have faster stock prompt processing, which reduces the prompt speedup. See [Newer llama.cpp](#newer-llamacpp).

## Newer llama.cpp

Qwen3-8B Q4_K_M, both llama.cpp versions run back to back in mirrored order, 2 runs each (pp512, empty context):

| llama.cpp | Stock | MicroRT | Speedup |
|---|---|---|---|
| `35af7e7` | 477.9, 475.7 t/s | 869.6, 883.5 t/s | 1.84x |
| `e251ff1` | 576.0, 576.4 t/s | 884.3, 885.3 t/s | 1.54x |

`micrort bench` on `e251ff1`, in a separate session: prompts 1.52x at 0 and 1.67x at 16k tokens of context; replies
1.00x and 1.15x. The other models and the whole-task tests have not been re-measured on this version yet.

## Setup

| | |
|---|---|
| GPU | AMD Radeon RX 6600M (gfx1032, 28 CUs, 8 GB GDDR6), laptop on AC, performance power profile |
| CPU / RAM | Ryzen 7 5800H / 16 GB |
| Software | Ubuntu 24.04, ROCm 10.2, llama.cpp `35af7e7` + MicroRT v0.1 |
| Weights | Q4_K_M unless stated |
| KV cache | q8_0 when the model can use kernel 3, otherwise f16 |

## Method

- **Mirrored order:** every comparison runs stock, MicroRT, MicroRT, stock, after an unmeasured warm-up. A GPU that has
  been idle runs its first job slower, and mirroring cancels any drift within the session.
- **Health gate:** before each model, stock Qwen3-8B reply speed must be at least 36 t/s (normal: 39–40). This
  catches the laptop dropping into a reduced power state.
- **Ratios, not absolute speeds:** absolute tokens/s on this laptop drift by up to ~25% between sessions with
  temperature. Only ratios measured back to back are reported as results.
- **Accuracy:** KL divergence of MicroRT's next-token distribution against stock's, from `llama-perplexity`
  (4 × 2048 tokens of text).

## Raw speed, 8 models

`micrort bench`: llama-bench prompt processing (pp512) and generation (tg64) after 0, 16k and 30k tokens of context,
3 repetitions per run. Speedup = MicroRT ÷ stock.

| Model | Head size, GQA | Kernels used | Prompt @0 / 16k / 30k | Reply @0 | Reply @16k | Reply @30k | KLD (same top token) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 128, 4 | 3/3 | 1.80 / 1.80 / 1.82× | 1.00× | 1.15× | 1.27× | 0.0009 (98.6%) |
| Llama-3.1-8B | 128, 4 | 3/3 | 1.86 / 1.86 / 1.85× | 1.00× | 1.15× | 1.29× | 0.0007 (98.9%) |
| Qwen2.5-7B | 128, 7 | 3/3 | 1.84 / 1.92 / 1.97× | 1.01× | 1.10× | 1.14× | 0.0011 (98.3%) |
| Llama-3.2-3B | 128, 3 | 3/3 | 1.84 / 1.94 / 1.96× | 1.00× | 1.13× | 1.24× | 0.0007 (98.4%) |
| Qwen2.5-3B | 128, 8 | 3/3 | 1.82 / 1.85 / 1.90× | 1.00× | 1.07× | 1.24× | 0.0029 (97.2%) |
| Qwen3-1.7B | 128, 2 | 3/3 | 1.85 / 1.78 / 1.83× | 1.00× | 1.05× | 1.15× | 0.0045 (97.6%) |
| Qwen3.5-9B | 256, 4 | 1, 2 | 1.73 / 1.72 / 1.72× | 0.99× | 1.00× | 1.00× | 0.0011 (98.6%) |
| Gemma-3-4B | 256, 2 | 1, 2 | 1.80 / 1.79 / 1.75× | 1.00× | 1.00× | 1.00× | 0.0024 (98.2%) |

Absolute speeds for Qwen3-8B, stock → MicroRT (t/s): prompt 551 → 993 at 0, 260 → 467 at 16k, 177 → 321 at 30k;
reply 39.9 → 40.1 at 0, 26.5 → 30.4 at 16k, 20.1 → 25.5 at 30k.

**Reading the table:**
- Reply speed in a short chat is unchanged on every model: no MicroRT kernel runs there, and the ~1.00× results
  confirm the measurement adds no bias.
- Head-size-256 models get faster prompts only; kernel 3 supports head size 128. Their stock reply speed also drops
  much less with context (−16% for Qwen3.5-9B and −22% for Gemma-3-4B from 0 to 30k tokens, vs −50% for Qwen3-8B),
  so there is little for a decode kernel to win.

## Whole tasks

`llama-server`, MicroRT off vs on, mirrored, 2 runs each. The agent session replays a recorded 23-step coding-agent
transcript, growing to ~31k tokens (8B) or ~33k tokens (9B, different tokenizer).

| | Stock (2 runs) | MicroRT (2 runs) | Change |
|---|---|---|---|
| Qwen3-8B agent session: time waiting on prompts | 116.7, 120.1 s | 66.7, 68.7 s | −43% |
| Qwen3.5-9B agent session: time waiting on prompts | 90.6, 87.9 s | 55.7, 55.5 s | −38% |
| Qwen3-8B, 16k-token document: time to first token | 47.3, 46.2 s | 25.7, 25.7 s | −45% |
| Qwen3.5-9B, 16k-token document: time to first token | 36.4, 37.3 s | 21.7, 21.8 s | −41% |

Total session time is not compared, because greedy replies diverge (for example 3,828 vs 3,639 generated tokens for
the 8B), which mixes speed with different answers.

## Accuracy in context

| Comparison (Qwen3-8B Q4_K_M, 6 × 4096 tokens) | Mean KLD | Same top token |
|---|---|---|
| Stock with `-ub 256` vs stock with `-ub 512` | 0.00068 | 99.03% |
| MicroRT vs stock | 0.0013 | 98.75% |

MicroRT's deviation from stock is about twice the deviation caused by changing stock's own batch size, and far
smaller than the difference between quantization levels (below).

## Choosing a quantization on 8 GB

Qwen3-8B. Largest context that fits fully on the GPU (`llama-fit-params`, 512 MiB margin) and error vs Q8_0
(KLD, 8 × 2048 tokens):

| Weights | Context, f16 KV | Context, q8_0 KV | KLD vs Q8_0 |
|---|---|---|---|
| Q4_K_M | 18,944 | 35,584 | 0.0291 (stock), 0.0295 (MicroRT) |
| Q5_K_M | 14,080 | 26,112 | 0.0127 |
| Q6_K | 8,704 | 16,128 | 0.0064 |

Speed relative to **stock Q4_K_M with f16 KV** (llama.cpp's default), mirrored, 2 runs:

| | Prompt @0 / 8k | Reply @0 / 8k |
|---|---|---|
| MicroRT, Q4_K_M | 1.83 / 1.81× | 0.99 / 1.03× |
| MicroRT, Q5_K_M | 1.89 / 1.79× | 0.88 / 0.93× |
| MicroRT, Q6_K | 1.69 / 1.66× | 0.80 / 0.85× |

MicroRT with Q5_K_M reads prompts ~1.8× faster than stock Q4_K_M, with less than half the error and a larger
context (26k vs 19k), at the cost of 7–12% slower replies. Useful for document and agent workloads; for short chats
with long replies, Q4_K_M remains the better choice.

## Routing thresholds

Kernel 1 forced on for every batch size (`GGML_MICRORT_MIN_N=1`), divided by stock, mirrored:

| Batch (tokens) | 8 | 16 | 32 | 48 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.59× | 0.75× | 1.01× | 1.30× | 1.51× | 1.73× | 1.79× |
| Qwen3.5-9B | 0.59× | 0.73× | 0.92× | 1.24× | 1.41× | 1.60× | 1.66× |

Small batches cannot fill kernel 1's 64 × 128 tiles, and stock has kernels built for them. 48 is the smallest size
where MicroRT wins on both models, so it is the default `GGML_MICRORT_MIN_N`.

## Correctness tests

llama.cpp's `test-backend-ops` compares GPU results against the CPU backend. With MicroRT forced on for all sizes:

- `FLASH_ATTN_EXT`: all cases pass, including q8_0 decode cases for GQA 1–8.
- `MUL_MAT`: all cases pass (kernel 1 handled 248 of them).

## Reproducing

```bash
micrort check MODEL                        # kernels used + KLD vs stock
micrort bench MODEL --depths 0,16384,30720 # raw speed table row
micrort compare MODEL --prompt-file DOC    # whole-task style comparison on your own document
```

Results on other RDNA2 GPUs are especially welcome: see [CONTRIBUTING.md](../CONTRIBUTING.md).
