# Usage

## Commands

| Command | What it does |
|---|---|
| `micrort install [options]` | Find ROCm and the GPU, download llama.cpp, apply MicroRT, build |
| `micrort check MODEL` | Show the model's shape, which kernels it uses, and accuracy vs stock (~1 min; see [Accuracy check](#accuracy-check)) |
| `micrort compare MODEL` | Run the same multi-turn chat on stock and on MicroRT, and compare timings (~3 min) |
| `micrort bench MODEL` | Prompt and reply speed at several context depths, stock vs MicroRT (llama-bench) |
| `micrort chat MODEL` | Terminal chat with good defaults |
| `micrort serve MODEL` | llama-server with good defaults: web UI and OpenAI-compatible API |
| `micrort server\|cli -- ARGS` | Plain llama-server / llama-cli with MicroRT on and no defaults added |
| `micrort update [MODEL]` | Update MicroRT and llama.cpp (see [Updating](#updating)) |
| `micrort rollback` | Switch back to the previous build |
| `micrort version` | Active llama.cpp version and whether it is on the tested list |
| `micrort env` | List the `GGML_MICRORT*` environment variables |
| `micrort uninstall` | Remove everything MicroRT installed (asks first) |

Add `--stock` to `chat`, `serve`, `server` or `cli` to run the same command with MicroRT off.

## Installing

`micrort install` (also run by the one-line installer):

1. **Finds ROCm**, in this order: `ROCM_PATH`, `hipcc` on `PATH`, `/opt/rocm`, then a pip-installed ROCm SDK in a
   virtual environment under your home folder. Override with `--rocm DIR` (the folder that contains `llvm/bin/clang`).
2. **Detects the GPU.** Override with `--arch`: `gfx1032` (RX 6600 class), `gfx1031` (RX 6700 XT), `gfx1030`
   (RX 6800/6900).
3. **Downloads the newest llama.cpp** (~40 MB, shallow fetch) and applies the patch. If the patch does not fit, it
   falls back to the newest version in [patches/known-good.txt](../patches/known-good.txt).
   - `--pinned`: start on the newest tested version instead.
   - `--src DIR`: copy a local llama.cpp checkout instead of downloading. The checkout is not modified.
4. **Builds** into `~/.local/share/micrort` (`MICRORT_PREFIX` to change), with `-j` defaulting to half the CPU
   threads, at most 8 (HIP compilation needs a lot of RAM per job).
5. **Links** `micrort` into `~/.local/bin` (`MICRORT_LINK_DIR` to change).

## Default settings

`chat`, `serve` and `compare` print the settings they choose:

- **GPU offload and flash attention:** all layers on the GPU (`-ngl 99`) and `-fa on`.
- **KV cache:** 8-bit (`q8_0`) when the model can use kernel 3, otherwise llama.cpp's default (f16). Override with
  `--kv f16` or `--kv q8_0`. The 8-bit cache also halves its memory.
- **Context:** `chat` and `serve` use the largest context that fits on the GPU (up to about 35k tokens for an 8B
  Q4_K_M model on 8 GB with the 8-bit cache). `compare` uses 32768. Override with `--ctx N`.
- **Other llama.cpp options** go after `--`, for example `micrort serve MODEL -- --temp 0.7`.

## Memory fit check

Before starting, `chat`, `serve`, `compare`, `check` and `bench` ask llama.cpp's memory planner (`llama-fit-params`)
whether the model and context fit in free GPU memory:

- **Fits:** starts normally.
- **Fits with less context:** lowers the context and says so. With an f16 cache it also suggests `--kv q8_0`, which
  fits about twice as much.
- **Model does not fit** (for example a 13B Q4_K_M model on 8 GB): stops and reports the model size, total and free
  GPU memory, and how many layers would fit. `--allow-cpu` runs it anyway with some layers on the CPU, which is much
  slower; MicroRT only accelerates the GPU part.

The planner leaves 512 MiB free for the desktop. Set `MICRORT_FIT_MARGIN` (MiB) to change that.

## Accuracy check

`micrort check` runs the same text (4 × 2048 tokens) through stock and MicroRT and compares the next-token
probabilities. It passes when the mean KL divergence is at most 0.02 and the top token agrees at least 97% of the time.

A larger difference does not show which side is off, because llama.cpp's own kernels change too. In that case `check`
also runs the model on the CPU, which is separate code, and measures how far stock and MicroRT each are from it.
MicroRT passes if it is close to the CPU and not clearly further away than stock. This takes a few more minutes and
needs enough free RAM for the model.

## Comparing with stock

`micrort compare MODEL` starts a stock llama-server, sends a document (~10k tokens of llama.cpp documentation, or
`--prompt-file FILE`) with a question, then follow-up questions in the same chat (`--turns N`, default 5;
`--max-tokens N`, default 200; greedy decoding). It repeats the chat with MicroRT on and reports, per turn, new
prompt tokens, time to first token and reply speed, then the totals.

Greedy replies can differ from stock, sometimes from the first word: MicroRT sums in a different order, so tokens
where the model is nearly undecided can flip, and the rest of the reply follows a different path. Changing stock's own
batch size (`-ub`) has the same effect. Use `--save DIR` to keep both conversations as `stock.md` and `micrort.md` and
judge the replies by reading them.

## Updating

```bash
micrort update [MODEL]          # MicroRT first, then llama.cpp
micrort update --micrort-only   # only MicroRT
micrort update --llama-only     # only llama.cpp
```

1. **MicroRT:** if MicroRT was installed as a git checkout (the one-line installer does this), pulls the newest
   release (CLI, patch, tested-version list) and continues with it.
2. **llama.cpp:** builds the newest llama.cpp with the current patch in a separate folder. The active build keeps
   working during the 7–10 minute build. A new patch on the same llama.cpp version also triggers a rebuild.
3. **Patch fitting:** exact apply; if llama.cpp edited lines next to a hook, a 3-way merge; then GNU `patch` with fuzz.
4. **Test:** runs `micrort check` on `MODEL` (default: the last model checked). The kernels must still be used and the
   accuracy check must pass.
5. **Switch** only if every step succeeds. If the newest llama.cpp fails, it tries the newest tested version.
   Otherwise the current build stays active.
6. **Cleanup:** keeps the active and the previous build for `micrort rollback` (each is ~400 MB).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `GGML_MICRORT` | `0` | `1` enables MicroRT (set by the `micrort` commands) |
| `GGML_MICRORT_FA` | `1` | `0` disables kernel 2 |
| `GGML_MICRORT_DEC` | `1` | `0` disables kernel 3 |
| `GGML_MICRORT_MIN_N` | `48` | smallest batch (tokens) for kernel 1 |
| `GGML_MICRORT_FA_MIN_N` | `64` | smallest batch (tokens) for kernel 2 |
| `GGML_MICRORT_DEC_MIN_L` | `6144` | smallest KV length for kernel 3 |
| `GGML_MICRORT_LOG` | `0` | `1` logs every call routed to MicroRT |
| `MICRORT_PREFIX` | `~/.local/share/micrort` | install location |
| `MICRORT_FIT_MARGIN` | `512` | GPU memory (MiB) the fit check leaves free |

The thresholds come from measurement: below them, stock llama.cpp is as fast or faster
(see [benchmarks.md](benchmarks.md#routing-thresholds)).
