# Benchmarks

All results compare stock llama.cpp with llama.cpp + MicroRT **in the same binary** (`GGML_MICRORT=0` vs `1`), so
the only difference is the MicroRT kernels.

> **All results on this page are from one llama.cpp version,** `96585a5` (2026-12-27). Speedups can change when llama.cpp
> changes its own kernels.

## Setup

| | |
|---|---|
| GPU | AMD Radeon RX 6600M (gfx1032, 28 CUs, 8 GB GDDR6), laptop on AC, performance power profile |
| CPU / RAM | Ryzen 7 5800H / 16 GB |
| Software | Ubuntu 24.04, ROCm 10.2, llama.cpp `96585a5` + MicroRT v0.1.0 |
| Weights | Q4_K_M unless stated |
| KV cache | q8_0 when the model can use kernel 3, otherwise f16 |

## Method

- **Mirrored order:** every comparison runs stock, MicroRT, MicroRT, stock, which cancels drift within the session.
- **Full GPU power only:** after about 10 minutes of steady load this laptop lowers the GPU's power from about 65 W to
  53 W. That slows stock more than MicroRT, so it would inflate the reply speedups. The GPU therefore rests 2–5 minutes
  before every stretch of runs (about 6 minutes at most, after an unmeasured warm-up). Before and after each stretch, a
  fixed test run (Qwen3-8B replies, always the same build, not used as a result) must reach at least 38.5 t/s, where
  39–40 is normal. Otherwise the stretch is repeated.
- **Ratios, not absolute speeds:** absolute tokens/s on this laptop differed by up to 22% between two sessions of this
  run. Only ratios measured back to back are reported as results.
- **Accuracy:** KL divergence (KLD) of the next-token probabilities, from `llama-perplexity` (4 × 2048 tokens of text).
  The reference is the same model on llama.cpp's CPU backend, which is separate code from the GPU kernels.

## Raw speed, 8 models

Same commands as `micrort bench`: llama-bench prompt processing (pp512) and generation (tg64) after 0, 16k and 30k
tokens of context, 3 repetitions per run. Speedup = MicroRT ÷ stock.

| Model | Head size, GQA | Kernels used | Prompt @0 / 16k / 30k | Reply @0 | Reply @16k | Reply @30k |
|---|---|---|---|---|---|---|
| Qwen3-8B | 128, 4 | 3/3 | 1.54 / 1.64 / 1.72× | 1.00× | 1.15× | 1.26× |
| Llama-3.1-8B | 128, 4 | 3/3 | 1.50 / 1.65 / 1.72× | 1.00× | 1.14× | 1.24× |
| Qwen2.5-7B | 128, 7 | 3/3 | 1.52 / 1.70 / 1.80× | 1.02× | 1.04× | 1.11× |
| Llama-3.2-3B | 128, 3 | 3/3 | 1.54 / 1.78 / 1.83× | 1.00× | 1.09× | 1.20× |
| Qwen2.5-3B | 128, 8 | 3/3 | 1.51 / 1.70 / 1.78× | 1.00× | 1.03× | 1.17× |
| Qwen3-1.7B | 128, 2 | 3/3 | 1.56 / 1.63 / 1.71× | 1.00× | 1.01× | 1.14× |
| Qwen3.5-9B | 256, 4 | 1, 2 | 1.46 / 1.49 / 1.58× | 1.01× | 0.98× | 1.00× |
| Gemma-3-4B | 256, 2 | 1, 2 | 1.51 / 1.52 / 1.54× | 1.00× | 1.00× | 1.00× |

Absolute speeds for Qwen3-8B, stock → MicroRT (t/s): prompt 676 → 1040 at 0, 284 → 465 at 16k, 188 → 324 at 30k; reply 39.6 → 39.6 at 0, 25.4 → 29.3 at 16k, 19.3 → 24.3 at 30k.

**Reading the table:**
- Reply speed in a short chat is unchanged on every model: no MicroRT kernel runs there, and the ~1.00× results
  confirm the measurement adds no bias.
- Head-size-256 models get faster prompts only; kernel 3 supports head size 128. Their stock reply speed also drops
  much less with context (−13% for Qwen3.5-9B and −22% for Gemma-3-4B from 0 to 30k tokens, vs −51% for Qwen3-8B),
  so there is little for a decode kernel to win.

## Accuracy, 8 models

KLD against the same model on the CPU, and how often both pick the same top token (lower KLD and higher % are better):

| Model | Stock | MicroRT |
|---|---|---|
| Qwen3-8B | 0.0043 (97.3%) | 0.0037 (97.3%) |
| Llama-3.1-8B | 0.0019 (97.3%) | 0.0018 (97.2%) |
| Qwen2.5-7B | 0.0054 (95.8%) | 0.0053 (96.3%) |
| Llama-3.2-3B | 0.0017 (97.8%) | 0.0018 (97.6%) |
| Qwen2.5-3B | 0.0128 (93.9%) | 0.0126 (94.1%) |
| Qwen3-1.7B | 0.0082 (95.6%) | 0.0087 (95.6%) |
| Qwen3.5-9B | 0.0429 (95.7%) | 0.0351 (96.2%) |
| Gemma-3-4B | 0.1025 (89.0%) | 0.0067 (96.7%) |

- On seven models, stock and MicroRT are about equally close to the CPU (top token within 0.5 points).
- **Gemma-3-4B:** MicroRT is closer to the CPU (97%) than stock (89%). Stock's prompt kernel multiplies two scale factors in
  16-bit floats, which loses too much precision on this model. MicroRT's prompt kernel does not. Reported as
  [llama.cpp issue #36151](https://github.com/ggml-org/llama.cpp/issues/36151).

## Whole tasks

`llama-server`, MicroRT off vs on, mirrored, 2 runs each. The agent session replays a recorded 23-step coding-agent
transcript, growing to ~31k tokens (8B) or ~33k tokens (9B, different tokenizer).

| | Stock (2 runs) | MicroRT (2 runs) | Change |
|---|---|---|---|
| Qwen3-8B agent session: time waiting on prompts | 108.6, 108.4 s | 66.5, 66.4 s | −39% |
| Qwen3.5-9B agent session: time waiting on prompts | 72.0, 75.3 s | 50.6, 50.2 s | −32% |
| Qwen3-8B, 16k-token document: time to first token | 40.2, 40.8 s | 25.7, 24.8 s | −38% |
| Qwen3.5-9B, 16k-token document: time to first token | 30.6, 30.2 s | 20.8, 20.1 s | −33% |

The whole 8B session took 257 s with stock and 193 s with MicroRT (−25%), with nearly the same number of
generated tokens (3,632 and 3,638). Session times for the 9B are not compared, because its greedy replies diverge
(2,862 and 1,897 generated tokens), which mixes speed with different answers.

## Accuracy in context

| Comparison (Qwen3-8B Q4_K_M, 4 × 4096 tokens) | Mean KLD | Same top token |
|---|---|---|
| Stock with `-ub 256` vs stock with `-ub 512` | 0.00101 | 98.94% |
| MicroRT vs stock | 0.00171 | 98.52% |

MicroRT's deviation from stock is 1.7× the deviation caused by changing stock's own batch size, and far smaller
than the difference between quantization levels (below).

## Choosing a quantization on 8 GB

Qwen3-8B. Largest context that fits fully on the GPU (`llama-fit-params`, 512 MiB margin) and error vs Q8_0
(KLD, 8 × 2048 tokens):

| Weights | Context, f16 KV | Context, q8_0 KV | KLD vs Q8_0 |
|---|---|---|---|
| Q4_K_M | 18,944 | 35,584 | 0.0290 (stock), 0.0295 (MicroRT) |
| Q5_K_M | 14,080 | 26,368 | 0.0126 |
| Q6_K | 8,704 | 16,384 | 0.0065 |

Speed relative to **stock Q4_K_M with f16 KV** (llama.cpp's default), mirrored, 2 runs:

| | Prompt @0 / 8k | Reply @0 / 8k |
|---|---|---|
| MicroRT, Q4_K_M | 1.57 / 1.62× | 1.00 / 1.06× |
| MicroRT, Q5_K_M | 1.40 / 1.58× | 0.84 / 0.94× |
| MicroRT, Q6_K | 1.29 / 1.46× | 0.76 / 0.86× |

MicroRT with Q5_K_M reads prompts 1.4–1.6× as fast as stock Q4_K_M, with less than half the error and a larger
context (26k vs 19k), at the cost of 6–16% slower replies. Useful for document and agent workloads; for short chats
with long replies, Q4_K_M remains the better choice.

## Routing thresholds

Kernel 1 forced on for every batch size (`GGML_MICRORT_MIN_N=1`), divided by stock, mirrored:

| Batch (tokens) | 8 | 16 | 32 | 48 | 52 | 64 | 96 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.63× | 0.58× | 0.75× | 0.99× | 1.19× | 1.22× | 1.29× | 1.43× | 1.48× |
| Qwen3.5-9B | 0.65× | 0.59× | 0.66× | 0.93× | 1.12× | 1.12× | 1.18× | 1.28× | 1.38× |

Small batches cannot fill kernel 1's 64 × 128 tiles, and stock has kernels built for them. At the default of 48 tokens
(`GGML_MICRORT_MIN_N`), MicroRT is 1–7% slower; from 52 tokens on it is at least 12% faster.

Kernel 3 forced on for every context length (`GGML_MICRORT_DEC_MIN_L=0`), reply speed divided by stock:

| Context (tokens) | 4k | 6k | 8k | 16k | 30k |
|---|---|---|---|---|---|
| Qwen3-8B | 0.99× | 1.02× | 1.02× | 1.15× | 1.26× |
| Llama-3.2-3B | 1.00× | 1.02× | 1.03× | 1.09× | 1.20× |
| Qwen3-1.7B | 0.98× | 0.99× | 0.99× | 1.01× | 1.14× |
| Qwen2.5-3B | 0.96× | 0.96× | 0.96× | 1.03× | 1.17× |

At its default start of 6,144 tokens, kernel 3 gains 2% on Qwen3-8B and Llama-3.2-3B, and costs 1–4% on Qwen3-1.7B and Qwen2.5-3B, which
gain only in longer chats. Kernel 2 starts at batches of 64 tokens. With 8k tokens of context (Qwen3-8B), it reads prompts of
64 tokens 5% slower than stock's attention kernel, and prompts of 96 tokens 7% faster.

## Correctness tests

llama.cpp's `test-backend-ops` compares GPU results against the CPU backend. With MicroRT forced on for all sizes:

- `FLASH_ATTN_EXT`: all 4,808 cases pass, including q8_0 decode cases for GQA 1–8.
- `MUL_MAT`: all 4,014 cases pass (kernel 1 handled 420 of them).

## Reproducing

```bash
micrort check MODEL                        # kernels used + accuracy
micrort bench MODEL --depths 0,16384,30720 # raw speed table row
micrort compare MODEL --prompt-file DOC    # whole-task style comparison on your own document
```

Results on other RDNA2 GPUs are especially welcome: see [CONTRIBUTING.md](../CONTRIBUTING.md).
