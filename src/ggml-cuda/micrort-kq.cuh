// MicroRT kernel 1 hook. See micrort-kq.cu.
#pragma once
#include "ggml.h"
struct ggml_backend_cuda_context;
// true if MicroRT would take this MUL_MAT (GGML_MICRORT=1, RDNA2, K-quant weights, >= GGML_MICRORT_MIN_N tokens, plain layout)
bool ggml_cuda_micrort_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
// runs it and returns true, or returns false (nothing launched) so the caller takes the stock path
bool ggml_cuda_micrort_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
