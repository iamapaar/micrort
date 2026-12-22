# MicroRT

**Faster prompt processing for llama.cpp on AMD RDNA2 GPUs.**

MicroRT adds three hand-tuned GPU kernels to llama.cpp's HIP backend for RDNA2 cards (RX 6000 series, gfx1030–1036).
Prompts are read about **1.5-1.7x faster** (Qwen3-8B), and replies slow down less as a chat grows. Everything else runs stock
llama.cpp code, and the same binary can switch MicroRT off for a direct comparison.

Qwen3-8B Q4_K_M on an RX 6600M, llama.cpp `e251ff1` (2026-12-22):

| | Stock llama.cpp | With MicroRT |
|---|---|---|
| Prompt speed, empty context | 659 t/s | **1005 t/s** (1.52x) |
| Prompt speed at 16k tokens of context | 283 t/s | **472 t/s** (1.67x) |
| Reply speed at 16k tokens of context | 26.1 t/s | **30.1 t/s** (1.15x) |
| Reply speed, empty context | 39.6 t/s | 39.7 t/s (unchanged) |

The 8-model and whole-task results in [docs/benchmarks.md](docs/benchmarks.md) were measured on the slightly older
llama.cpp `35af7e7`, where prompts were 1.72-1.97x faster. Stock prompt processing has since become about 21% faster
on this GPU, so expect smaller prompt speedups than those tables show on current llama.cpp.

Full results and method: [docs/benchmarks.md](docs/benchmarks.md).

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/iamapaar/micrort/main/install.sh | bash   # one-time build, ~10 min

micrort check   ~/models/Qwen3-8B-Q4_K_M.gguf    # which kernels this model uses, and accuracy vs stock
micrort compare ~/models/Qwen3-8B-Q4_K_M.gguf    # stock vs MicroRT on the same chat, side by side
micrort chat    ~/models/Qwen3-8B-Q4_K_M.gguf    # chat in the terminal
micrort serve   ~/models/Qwen3-8B-Q4_K_M.gguf    # web UI + OpenAI-compatible API on http://localhost:8080
```

The installer finds ROCm and your GPU, downloads the newest llama.cpp, applies the MicroRT patch and builds it under
`~/.local/share/micrort`. No sudo is needed, and `micrort uninstall` removes everything. To read the code before
running it:

```bash
git clone https://github.com/iamapaar/micrort && cd micrort && ./micrort install
```

**Requirements:** Linux, ROCm (system install or the pip ROCm SDK), git, cmake, a C++ compiler and Python 3.

## What it changes

| Kernel | Speeds up | Used when |
|---|---|---|
| 1. K-quant prompt matmul | reading prompts | Q4_K / Q5_K / Q6_K weights, batches of ≥ 48 tokens |
| 2. Flash-attention prefill | reading prompts at long context | head size 128 or 256, GQA 1–8, batches of ≥ 64 tokens |
| 3. q8_0 KV-cache decode attention | replies in long chats | 8-bit KV cache, head size 128, GQA 1–8, ≥ 6,144 tokens of context |

- **Opt-in and reversible:** the kernels run only with `GGML_MICRORT=1`, which the `micrort` commands set. With
  `GGML_MICRORT=0` the same binary is stock llama.cpp.
- **Safe fallback:** each kernel checks every condition it depends on (GPU, tensor types, shapes, layout). Anything
  else goes to the stock code path.
- **Small footprint:** the kernels are separate source files ([src/ggml-cuda/](src/ggml-cuda/)); 18 lines in three llama.cpp files ([patches/micrort-hooks.patch](patches/micrort-hooks.patch)) route work to them.

How the kernels work: [docs/how-it-works.md](docs/how-it-works.md).

## Compatibility

| | Tested | Expected to work |
|---|---|---|
| GPU | RX 6600M (gfx1032) | other RDNA2 cards (gfx1030–1036); speedups unmeasured |
| ROCm | 10.2 | other versions that build llama.cpp's HIP backend |
| Models, all 3 kernels | Qwen3-8B, Llama-3.1-8B, Qwen2.5-7B, Llama-3.2-3B, Qwen2.5-3B, Qwen3-1.7B | head size 128, GQA 1–8 |
| Models, kernels 1–2 | Qwen3.5-9B, Gemma-3-4B | head size 256 |
| llama.cpp | `0e66cad` to `e251ff1` ([patches/known-good.txt](patches/known-good.txt)) | newer versions, via `micrort update` |

`micrort check MODEL` reports the model's shape, which kernels it uses, and why any are skipped.

## Staying up to date

```bash
micrort update      # updates MicroRT itself, then rebuilds on the newest llama.cpp
micrort rollback    # returns to the previous build
micrort version     # shows the active llama.cpp and whether it is a tested version
```

`update` builds next to your current install, runs `micrort check` on your model, and switches only if the build and
the check both pass. If the newest llama.cpp is incompatible, it falls back to the newest tested version. Details:
[docs/usage.md](docs/usage.md#updating).

## Limitations

- **One GPU measured.** Kernel tuning targets the 28 compute units of the RX 6600M. Reports from other RDNA2 cards
  are very welcome (see [CONTRIBUTING.md](CONTRIBUTING.md)).
- **Short turns are unchanged.** Messages under 48 new tokens and replies in chats under ~6k tokens run stock code.
- **Single user.** MicroRT targets one local session (`-np 1`). Parallel request slots use stock kernels.
- **Small numerical differences.** MicroRT sums in a different order than stock, so greedy outputs can diverge after
  a few tokens. The KL divergence against stock is comparable to changing stock's own batch size.
- **Patch-based.** If llama.cpp rewrites the code MicroRT hooks into, a new MicroRT release is needed. Until then,
  `micrort update` keeps your working build.

## Documentation

- [docs/usage.md](docs/usage.md): commands, default settings, memory fit checks, updating, environment variables
- [docs/benchmarks.md](docs/benchmarks.md): results, method and how to reproduce them
- [docs/how-it-works.md](docs/how-it-works.md): kernel design and code walkthrough
- [CHANGELOG.md](CHANGELOG.md)

## Acknowledgements

Claude Code assisted in building MicroRT.

## License

MIT, see [LICENSE](LICENSE). MicroRT is a patch for [llama.cpp](https://github.com/ggml-org/llama.cpp), which is
also MIT-licensed (see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)).
