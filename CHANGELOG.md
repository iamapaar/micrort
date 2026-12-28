# Changelog

## Unreleased

- **`micrort check`:** if MicroRT and stock differ more than usual, both are now compared with the CPU. Before, a mistake in
  stock llama.cpp counted as a MicroRT failure.
- **Benchmarks:** every result is now from one llama.cpp version, `96585a5` (2026-12-27): 8 models, accuracy against the
  CPU, whole tasks, quantization and routing thresholds.

## v0.1.0 (2026-12-22)

First release.

- **Kernel 1:** K-quant (Q4_K, Q5_K, Q6_K) prompt matmul for RDNA2.
- **Kernel 2:** flash-attention prefill for head sizes 128 and 256, GQA 1–8, q8_0 or f16 KV cache.
- **Kernel 3:** decode attention over a q8_0 KV cache, head size 128, GQA 1–8.
- **`micrort` CLI:** one-line install, `check`, `compare`, `bench`, `chat`, `serve`, memory fit check, and `update`
  (MicroRT and llama.cpp) with build-and-check gating and `rollback`.
- Tested on RX 6600M with ROCm 10.2 and llama.cpp `0e66cad` through `e251ff1`.
