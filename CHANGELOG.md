# Changelog

## v0.1.0 (2026-12-22)

First release.

- **Kernel 1:** K-quant (Q4_K, Q5_K, Q6_K) prompt matmul for RDNA2.
- **Kernel 2:** flash-attention prefill for head sizes 128 and 256, GQA 1–8, q8_0 or f16 KV cache.
- **Kernel 3:** decode attention over a q8_0 KV cache, head size 128, GQA 1–8.
- **`micrort` CLI:** one-line install, `check`, `compare`, `bench`, `chat`, `serve`, memory fit check, and `update`
  (MicroRT and llama.cpp) with build-and-check gating and `rollback`.
- Tested on RX 6600M with ROCm 10.2 and llama.cpp `0e66cad` through `e251ff1`.
