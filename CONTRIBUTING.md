# Contributing

## Reporting results from other GPUs

MicroRT has been measured on one GPU (RX 6600M). Results from other RDNA2 cards (RX 6400 to RX 6950 XT) are the most
useful contribution right now. Please open an issue with the **GPU report** template and include:

- `micrort version`
- `micrort check MODEL` output
- `micrort bench MODEL` output
- GPU model, ROCm version, and whether it is a desktop or laptop

## Reporting bugs

Open an issue with the **bug report** template. Include `micrort version`, the command you ran and its full output.
If the problem is wrong or unexpected output, check whether it also happens with `--stock`.

## Development

1. Add MicroRT to a llama.cpp checkout: apply the hooks with `git apply /path/to/micrort/patches/micrort-hooks.patch`
   (if that fails, `patch -p1 -F3 < /path/to/micrort/patches/micrort-hooks.patch`), then copy the kernels:
   `cp /path/to/micrort/src/ggml-cuda/* ggml/src/ggml-cuda/`. llama.cpp's HIP build picks up the new files by itself.
2. Build with HIP and the tests:
   `cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1032 -DLLAMA_CURL=OFF && cmake --build build -j8 --target test-backend-ops llama-cli llama-server`
3. Run the correctness tests in [docs/how-it-works.md](docs/how-it-works.md#testing) and `micrort check` on at least one model.
4. Copy changed kernel files back to `src/ggml-cuda/`. If you changed a hook, regenerate the patch:
   `git diff -- ggml/src/ggml-cuda/mm.cu ggml/src/ggml-cuda/fattn.cu ggml/src/ggml-cuda/fusion.cu > /path/to/micrort/patches/micrort-hooks.patch`
5. `micrort-fa-blocks.h` is generated: edit [tools/gen_fa_blocks.py](tools/gen_fa_blocks.py) and run
   `python3 tools/gen_fa_blocks.py > src/ggml-cuda/micrort-fa-blocks.h`.

Performance changes should include before/after numbers from `micrort bench`, measured back to back on the same
machine. Code follows llama.cpp's style: ASCII only, 4-space indentation, short comments only where the code is not self-explanatory.

## Repository layout

| Path | Contents |
|---|---|
| `src/ggml-cuda/` | the kernels: `micrort-kq` (kernel 1), `micrort-fa` (kernel 2), `micrort-dec` (kernel 3), `micrort-common.cuh` (shared), each `.cuh` declares the entry point llama.cpp calls |
| `patches/micrort-hooks.patch` | the 18 lines added to llama.cpp's `mm.cu`, `fattn.cu` and `fusion.cu` |
| `patches/known-good.txt` | llama.cpp versions this release was tested on |
| `tools/gen_fa_blocks.py` | generator for `src/ggml-cuda/micrort-fa-blocks.h` |
| `micrort`, `install.sh` | the CLI and the one-line installer |
