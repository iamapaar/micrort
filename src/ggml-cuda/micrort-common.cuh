// MicroRT: code shared by the three kernels (micrort-kq.cu, micrort-fa.cu, micrort-dec.cu).
#pragma once

#include "common.cuh"

#include <cstdlib>

// Device code is built for RDNA2 only (gfx1030-1036). Other targets get stub kernels that trap; the *_wants() checks never launch them there.
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__) || !defined(__HIP_DEVICE_COMPILE__)
#define MICRORT_ARCH_OK 1
#else
#define MICRORT_ARCH_OK 0
#endif

namespace micrort {

constexpr float LOG2E = 1.4426950408889634f;

// integer environment variable, or def if not set
static inline int env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// GGML_MICRORT=1: master switch
static inline bool enabled() {
    static const bool on = env_int("GGML_MICRORT", 0) != 0;
    return on;
}

// GGML_MICRORT_LOG=1: print every operation that MicroRT takes
static inline bool log_enabled() {
    static const bool on = env_int("GGML_MICRORT_LOG", 0) != 0;
    return on;
}

#if MICRORT_ARCH_OK
// merge S split-KV partial results; one thread per output value
// part: [S][NH][D] unnormalized outputs, ml: [S][NH] (running max in base 2, sum); out = sum_s part_s 2^(m_s-M) / sum_s l_s 2^(m_s-M)
template <int D>
__global__ void splitk_combine(const float * __restrict__ part, const float2 * __restrict__ ml, float * __restrict__ out, int NH, int S) {
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t) NH * D) {
        return;
    }
    const size_t r = t / D;
    const int d = t % D;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) {
        M = fmaxf(M, ml[(size_t) s * NH + r].x);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < S; ++s) {
        const float2 v = ml[(size_t) s * NH + r];
        if (v.x == -INFINITY) {
            continue;
        }
        const float w = exp2f(v.x - M);
        num += w * part[((size_t) s * NH + r) * D + d];
        den += w * v.y;
    }
    out[t] = den > 0.f ? num / den : 0.f; // all keys masked: 0, as stock
}
#else
template <int D> __global__ void splitk_combine(const float *, const float2 *, float *, int, int) { __builtin_trap(); }
#endif

// launch splitk_combine for NH rows of D values
template <int D>
static void launch_splitk_combine(const float * part, const float2 * ml, float * out, int NH, int S, cudaStream_t stream) {
    const unsigned blocks = (unsigned) (((size_t) NH * D + 255) / 256);
    splitk_combine<D><<<blocks, 256, 0, stream>>>(part, ml, out, NH, S);
}

} // namespace micrort
