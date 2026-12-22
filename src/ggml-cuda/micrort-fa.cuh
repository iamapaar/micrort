// MicroRT kernel 2 hook. See micrort-fa.cu.
#pragma once
#include "ggml.h"
struct ggml_backend_cuda_context;
// Runs FLASH_ATTN_EXT with MicroRT kernel 2 and returns true, or returns false (nothing launched) so the caller takes the stock path. Taken only with GGML_MICRORT=1 (and GGML_MICRORT_FA != 0), on RDNA2, for prompt batches of >= GGML_MICRORT_FA_MIN_N tokens, head size 128 or 256, GQA 1-8, q8_0 or f16 K/V, causal F16 mask, no ALiBi/softcap/sinks.
bool ggml_cuda_micrort_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
