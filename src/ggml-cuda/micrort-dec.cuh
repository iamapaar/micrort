// MicroRT kernel 3 hook. See micrort-dec.cu.
#pragma once
#include "ggml.h"
struct ggml_backend_cuda_context;
// Runs FLASH_ATTN_EXT for one query token (decode) with MicroRT kernel 3 and returns true, or returns false (nothing launched) so the caller takes the stock path. Taken only with GGML_MICRORT=1 (and GGML_MICRORT_DEC != 0), on RDNA2, for q8_0 K/V, head size 128, GQA 1-8, KV length >= GGML_MICRORT_DEC_MIN_L (default 6144), F16 mask, no ALiBi/softcap/sinks.
bool ggml_cuda_micrort_flash_attn_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
