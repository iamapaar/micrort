// MicroRT kernel 1: K-quant (Q4_K, Q5_K, Q6_K) matmul for prompt batches on RDNA2.
// Activations are quantized to int8 in a 16-token interleaved layout, so the matmul reads them as scalar (SGPR) operands. Weights are unpacked to int8 in LDS.
// Design and walkthrough: docs/how-it-works.md in the MicroRT repository.
#include "micrort-kq.cuh"
#include "micrort-common.cuh"
#include "common-context.cuh"

#include <cstdio>

namespace micrort::kq {
#if MICRORT_ARCH_OK
constexpr int MR_QK = 256, MR_QS = 32, MR_EMAX = 3;
enum { Q4K = 0, Q5K = 1, Q6K = 2 };
constexpr int BM = 64, NT = 256, TPW = 16, BN = 8 * TPW, LD = 68;   // 16 tokens per wave, 8 waves

typedef short short2_t __attribute__((ext_vector_type(2)));
__device__ inline int sdot2(int a, int b, int c) {
    return __builtin_amdgcn_sdot2(__builtin_bit_cast(short2_t, a), __builtin_bit_cast(short2_t, b), c, false);
}
__device__ inline int pack16(int lo, int hi) { return (lo & 0xFFFF) | (hi << 16); }
__device__ inline int4 ld16(const uint8_t * p) { int4 v; __builtin_memcpy(&v, p, 16); return v; }
__device__ inline void scale_min_k4_words(uint32_t w0, uint32_t w1, uint32_t w2, int * sc, int * mn) {
    const uint32_t s03 = w0 & 0x3F3F3F3F, m03 = w1 & 0x3F3F3F3F;
    const uint32_t s47 = (w2 & 0x0F0F0F0F) | ((w0 >> 2) & 0x30303030);
    const uint32_t m47 = ((w2 >> 4) & 0x0F0F0F0F) | ((w1 >> 2) & 0x30303030);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sc[i] = (s03 >> (8 * i)) & 0xFF; sc[i + 4] = (s47 >> (8 * i)) & 0xFF;
        mn[i] = (m03 >> (8 * i)) & 0xFF; mn[i + 4] = (m47 >> (8 * i)) & 0xFF;
    }
}
__device__ inline int dot4_0(int a_sgpr, int w) {            // d = dot(a, w) + 0: no tied accumulator, no zeroing move
    int d; asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "s"(a_sgpr), "v"(w)); return d;
}
__device__ inline int sub32x4(int v) { return (int) ((((uint32_t) v | 0x80808080u) - 0x20202020u) ^ 0x80808080u); }


// activation quantizer: f32 -> int8 with one scale per (token, super-block) and a power-of-2 shift (0-3) per group of 32
// block = (super-block b, group tg of 16 tokens); thread (tl = tid / 16, j = tid % 16) quantizes values 16j..16j+15 of token tg*16+tl
// output is 16-token interleaved; it goes through LDS so the global store is coalesced
__global__ __launch_bounds__(256) void quant_i16(const float * __restrict__ x, int * __restrict__ aqi, float * __restrict__ adi,
                                                 uint32_t * __restrict__ shi, int * __restrict__ asi, int N, int K, int sx) {
    const int b = blockIdx.x, tg = blockIdx.y, tid = threadIdx.x, tl = tid >> 4, j = tid & 15, n = tg * 16 + tl;
    const int nb = K / MR_QK, KW = K / 4;
    __shared__ int s_q[64 * 17];
    float v[16];
    if (n < N) {
        const float4 * xp = reinterpret_cast<const float4 *>(x + (size_t) n * sx + b * MR_QK + 16 * j);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float4 f = xp[i]; v[4*i] = f.x; v[4*i+1] = f.y; v[4*i+2] = f.z; v[4*i+3] = f.w; }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
    const float amax32 = fmaxf(m, __shfl_xor(m, 1, 16));
    float amax = amax32;
#pragma unroll
    for (int o = 2; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 16));
    int e = 0;
    while (e < MR_EMAX && amax32 * (float) (2 << e) <= amax) ++e;
    const float d = amax / 127.0f / (float) (1 << e);
    const int shift = MR_EMAX - e;
    int qs = 0, words[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        int pk = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = amax == 0.0f ? 0 : max(-127, min(127, (int) rintf(v[4*w+i] / d)));
            qs += q; pk |= (q & 0xFF) << (8 * i);
        }
        words[w] = pk;
    }
    const int asum32 = (qs + __shfl_xor(qs, 1, 16)) << shift;
    uint32_t shw = (j & 1) ? 0u : (uint32_t) shift << (4 * (j >> 1));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) shw |= __shfl_xor(shw, o, 16);
    const int asum_next = __shfl_down(asum32, 2, 16);                  // group 2p+1 lives 2 lanes up
#pragma unroll
    for (int w = 0; w < 4; ++w) s_q[(4 * j + w) * 17 + tl] = words[w];
    if (j == 0) {
        adi[((size_t) tg * nb + b) * 16 + tl] = amax / 127.0f / (float) (1 << MR_EMAX);
        shi[((size_t) tg * nb + b) * 16 + tl] = shw;
    }
    if ((j & 3) == 0) asi[(((size_t) tg * nb + b) * 4 + (j >> 2)) * 16 + tl] = pack16(asum32, asum_next);
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + 256 * r, w = idx >> 4, t2 = idx & 15;
        aqi[((size_t) tg * KW + (size_t) b * 64 + w) * 16 + t2] = s_q[w * 17 + t2];
    }
}

#define KQ_U(F) ((F) == Q6K ? 1 : 2) // unroll of the 16-value step loop (tuned on RX 6600M)
#define KQ_WPE 8                      // 8 waves per SIMD = 2 workgroups per CU (tuned on RX 6600M)

// Y[N][M] = X[N][K] * W[M][K]^T for one K-quant format F
// workgroup = 64 weight rows x 128 tokens (8 waves x 16 tokens); lane = rows lane and lane + 32
template <int F>
__global__ __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(KQ_WPE, KQ_WPE))) void mm_sact16(const uint8_t * __restrict__ W, const int * __restrict__ aqi,
                                              const float * __restrict__ adi, const uint32_t * __restrict__ shi,
                                              const int * __restrict__ asi, float * __restrict__ Y, int M, int N, int K) {
    constexpr int NS = (F == Q6K) ? 16 : 8, G = (F == Q6K) ? 1 : 2;     // sub-blocks; 16-value steps per sub-block
    constexpr bool MINS = F != Q6K;
    constexpr bool PF = F == Q6K;                                    // prefetch only where it measured faster
    constexpr int BS = (F == Q4K) ? 144 : (F == Q5K) ? 176 : 210;

    __shared__ int4   s_w[BM * LD / 4];
    __shared__ int    s_sc[NS * BM];
    __shared__ int    s_mn2[4 * BM];
    __shared__ float2 s_dm[BM];

    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);           // wave-uniform -> scalar register
    const int m0 = blockIdx.x * BM, nb = K / MR_QK, KW = K / 4;
    const int tg = blockIdx.y * 8 + wave, TG = (N + 15) / 16;          // this wave's token group
    const bool active = tg < TG;
    auto wrow = [&](int r) { return W + (size_t) min(m0 + r, M - 1) * nb * BS; };
    float acc[2][TPW] = {};

    int4 p0, p1, p2, p3, ph = {}; uint16_t phd = 0;
#define FETCH(bb) do {                                                                                          \
        if constexpr (F != Q6K) {                                                                               \
            const uint8_t * b0_ = wrow(tid >> 3) + (size_t) (bb) * BS, * b1_ = wrow(32 + (tid >> 3)) + (size_t) (bb) * BS; \
            constexpr int QO = (F == Q4K) ? 16 : 48;                                                            \
            p0 = *reinterpret_cast<const int4 *>(b0_ + QO + 16 * (tid & 7));                                    \
            p1 = *reinterpret_cast<const int4 *>(b1_ + QO + 16 * (tid & 7));                                    \
            if constexpr (F == Q5K) {                                                                           \
                p2 = *reinterpret_cast<const int4 *>(b0_ + 16 + 16 * (tid & 1));                                \
                p3 = *reinterpret_cast<const int4 *>(b1_ + 16 + 16 * (tid & 1));                                \
            }                                                                                                   \
            if (tid < BM) ph = *reinterpret_cast<const int4 *>(wrow(tid) + (size_t) (bb) * BS);                 \
        } else {                                                                                                \
            const uint8_t * b_ = wrow(tid >> 2) + (size_t) (bb) * BS;                                           \
            const int qq_ = tid & 3, h_ = qq_ >> 1, l0_ = 16 * (qq_ & 1);                                       \
            p0 = ld16(b_ + 64 * h_ + l0_); p1 = ld16(b_ + 64 * h_ + 32 + l0_); p2 = ld16(b_ + 128 + 32 * h_ + l0_); \
            if (tid < BM) { const uint8_t * bh_ = wrow(tid) + (size_t) (bb) * BS; ph = ld16(bh_ + 192);         \
                            __builtin_memcpy(&phd, bh_ + 208, 2); }                                             \
        }                                                                                                       \
    } while (0)
    if constexpr (PF) FETCH(0);

    for (int b = 0; b < nb; ++b) {
        if constexpr (!PF) FETCH(b);                                           // Q4_K/Q5_K: load at use (frees 20 VGPRs)
        // ---- 1. weights -> LDS (unpacked to int8) ----
        if constexpr (F != Q6K) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int row = (tid >> 3) + 32 * k, c = tid & 7, j = c >> 1, w0 = 4 * (c & 1);
                const int4 v = k == 0 ? p0 : p1;
                int4 lo, hi;
                lo.x = v.x & 0x0F0F0F0F; hi.x = (v.x >> 4) & 0x0F0F0F0F;
                lo.y = v.y & 0x0F0F0F0F; hi.y = (v.y >> 4) & 0x0F0F0F0F;
                lo.z = v.z & 0x0F0F0F0F; hi.z = (v.z >> 4) & 0x0F0F0F0F;
                lo.w = v.w & 0x0F0F0F0F; hi.w = (v.w >> 4) & 0x0F0F0F0F;
                if constexpr (F == Q5K) {
                    const int4 e = k == 0 ? p2 : p3;
                    lo.x |= ((e.x >> (2 * j)) & 0x01010101) << 4; hi.x |= ((e.x >> (2 * j + 1)) & 0x01010101) << 4;
                    lo.y |= ((e.y >> (2 * j)) & 0x01010101) << 4; hi.y |= ((e.y >> (2 * j + 1)) & 0x01010101) << 4;
                    lo.z |= ((e.z >> (2 * j)) & 0x01010101) << 4; hi.z |= ((e.z >> (2 * j + 1)) & 0x01010101) << 4;
                    lo.w |= ((e.w >> (2 * j)) & 0x01010101) << 4; hi.w |= ((e.w >> (2 * j + 1)) & 0x01010101) << 4;
                }
                s_w[(row * LD + (2 * j) * 8 + w0) / 4]     = lo;
                s_w[(row * LD + (2 * j + 1) * 8 + w0) / 4] = hi;
            }
            if (tid < BM) {
                s_dm[tid] = __half22float2(*reinterpret_cast<const __half2 *>(&ph.x));
                int sc[8], mn[8];
                scale_min_k4_words(ph.y, ph.z, ph.w, sc, mn);
#pragma unroll
                for (int s = 0; s < 8; ++s) s_sc[s * BM + tid] = sc[s];
#pragma unroll
                for (int p = 0; p < 4; ++p) s_mn2[p * BM + tid] = pack16(mn[2 * p], mn[2 * p + 1]);
            }
        } else {
            const int row = tid >> 2, qq = tid & 3, h = qq >> 1, sub = 8 * h + (qq & 1);
            const int A[4] = {p0.x, p0.y, p0.z, p0.w}, C[4] = {p1.x, p1.y, p1.z, p1.w}, E[4] = {p2.x, p2.y, p2.z, p2.w};
            int o0[4], o1[4], o2[4], o3[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                o0[w] = sub32x4((A[w] & 0x0F0F0F0F)        | ((E[w] & 0x03030303) << 4));
                o1[w] = sub32x4((C[w] & 0x0F0F0F0F)        | ((E[w] & 0x0C0C0C0C) << 2));
                o2[w] = sub32x4(((A[w] >> 4) & 0x0F0F0F0F) |  (E[w] & 0x30303030));
                o3[w] = sub32x4(((C[w] >> 4) & 0x0F0F0F0F) | ((E[w] >> 2) & 0x30303030));
            }
            s_w[(row * LD) / 4 + sub + 0] = make_int4(o0[0], o0[1], o0[2], o0[3]);
            s_w[(row * LD) / 4 + sub + 2] = make_int4(o1[0], o1[1], o1[2], o1[3]);
            s_w[(row * LD) / 4 + sub + 4] = make_int4(o2[0], o2[1], o2[2], o2[3]);
            s_w[(row * LD) / 4 + sub + 6] = make_int4(o3[0], o3[1], o3[2], o3[3]);
            if (tid < BM) {
                __half hd; __builtin_memcpy(&hd, &phd, 2);
                s_dm[tid] = make_float2(__half2float(hd), 0.0f);
                const int S[4] = {ph.x, ph.y, ph.z, ph.w};
#pragma unroll
                for (int s = 0; s < 16; ++s) s_sc[s * BM + tid] = (int) (int8_t) (S[s >> 2] >> (8 * (s & 3)));
            }
        }
        __syncthreads();
        if constexpr (PF) { if (b + 1 < nb) FETCH(b + 1); }               // Q6_K: register prefetch

        // ---- 2. integer dot products; activations are scalar operands ----
        if (active) {
            const int * A = aqi + ((size_t) tg * KW + (size_t) b * 64) * 16;           // uniform address
            const uint32_t * SH = shi + ((size_t) tg * nb + b) * 16;
            int isc[2][TPW] = {};
#pragma unroll KQ_U(F)
            for (int t = 0; t < 16; ++t) {                                             // 16-value steps
                const int4 w0 = s_w[(lane * LD) / 4 + t], w1 = s_w[((lane + 32) * LD) / 4 + t];
                int tmp[2][TPW];
                const bool first = (t % G) == 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int wk0 = k == 0 ? w0.x : k == 1 ? w0.y : k == 2 ? w0.z : w0.w;
                    const int wk1 = k == 0 ? w1.x : k == 1 ? w1.y : k == 2 ? w1.z : w1.w;
#pragma unroll
                    for (int tl = 0; tl < TPW; ++tl) {
                        const int a = A[(4 * t + k) * 16 + tl];                                 // scalar load (SGPR)
                        if (k == 0 && first) { tmp[0][tl] = dot4_0(a, wk0); tmp[1][tl] = dot4_0(a, wk1); }
                        else {
                            tmp[0][tl] = __builtin_amdgcn_sdot4(wk0, a, tmp[0][tl], false);
                            tmp[1][tl] = __builtin_amdgcn_sdot4(wk1, a, tmp[1][tl], false);
                        }
                    }
                }
                if ((t % G) == G - 1) {                                                // end of a sub-block
                    const int g = t / G, sg = t / 2;
                    const int sc0 = s_sc[g * BM + lane], sc1 = s_sc[g * BM + lane + 32];
#pragma unroll
                    for (int tl = 0; tl < TPW; ++tl) {
                        const int shf = (SH[tl] >> (4 * sg)) & 0xF;                            // scalar
                        isc[0][tl] += __mul24(sc0, tmp[0][tl]) << shf;
                        isc[1][tl] += __mul24(sc1, tmp[1][tl]) << shf;
                    }
                }
            }
            // ---- 3. min term and float math, once per super-block ----
            const float * AD = adi + ((size_t) tg * nb + b) * 16;
            const int * AS = asi + ((size_t) tg * nb + b) * 64;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = lane + 32 * r;
                const float2 dm = s_dm[row];
                int mn2[4] = {};
                if constexpr (MINS) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) mn2[p] = s_mn2[p * BM + row];
                }
#pragma unroll
                for (int tl = 0; tl < TPW; ++tl) {
                    if constexpr (MINS) {
                        int imn = sdot2(mn2[0], AS[0 * 16 + tl], 0);
                        imn = sdot2(mn2[1], AS[1 * 16 + tl], imn);
                        imn = sdot2(mn2[2], AS[2 * 16 + tl], imn);
                        imn = sdot2(mn2[3], AS[3 * 16 + tl], imn);
                        acc[r][tl] += AD[tl] * (dm.x * (float) isc[r][tl] - dm.y * (float) imn);
                    } else {
                        acc[r][tl] += AD[tl] * dm.x * (float) isc[r][tl];
                    }
                }
            }
        }
        __syncthreads();
    }
#undef FETCH
    if (active) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int tl = 0; tl < TPW; ++tl) {
                const int m = m0 + lane + 32 * r, n = tg * 16 + tl;
                if (m < M && n < N) Y[(size_t) n * M + m] = acc[r][tl];
            }
    }
}

#else
template <int F> __global__ void mm_sact16(const uint8_t *, const int *, const float *, const uint32_t *, const int *, float *, int, int, int) { __builtin_trap(); }
__global__ void quant_i16(const float *, int *, float *, uint32_t *, int *, int, int, int) { __builtin_trap(); }
enum { Q4K = 0, Q5K = 1, Q6K = 2 };
constexpr int BM = 64, NT = 256, BN = 128;
#endif
} // namespace micrort::kq

bool ggml_cuda_micrort_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const int min_n = micrort::env_int("GGML_MICRORT_MIN_N", 48);
    if (!micrort::enabled() || !GGML_CUDA_CC_IS_RDNA2(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[1] < min_n) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[0] % 256 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != dst->ne[0] * sizeof(float)) {
        return false;
    }
    return dst->op == GGML_OP_MUL_MAT && dst->src[2] == nullptr && dst->src[3] == nullptr; // plain MUL_MAT, no weight scales
}

bool ggml_cuda_micrort_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_micrort_wants(src0, src1, dst, cc)) {
        return false;
    }
    const int K = (int) src0->ne[0], M = (int) src0->ne[1], N = (int) src1->ne[1], nb = K / 256, TG = (N + 15) / 16;
    const int sx = (int) (src1->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();

    // activation buffers (token-interleaved): int8 values, per-(token, super-block) scale and shifts, per-32 group sums
    const size_t n_aq = (size_t) TG * 16 * K, n_ad = (size_t) TG * 16 * nb * 4, n_as = (size_t) TG * 64 * nb * 4;
    ggml_cuda_pool_alloc<char> buf(ctx.pool(), n_aq + 2 * n_ad + n_as);
    int      * aqi = (int *) buf.get();
    float    * adi = (float *) (buf.get() + n_aq);
    uint32_t * shi = (uint32_t *) (buf.get() + n_aq + n_ad);
    int      * asi = (int *) (buf.get() + n_aq + 2 * n_ad);

    if (micrort::log_enabled()) {
        fprintf(stderr, "micrort-kq: %s M=%d N=%d K=%d (%s)\n", ggml_type_name(src0->type), M, N, K, dst->name);
    }
    micrort::kq::quant_i16<<<dim3(nb, TG), dim3(256), 0, stream>>>((const float *) src1->data, aqi, adi, shi, asi, N, K, sx);
    const dim3 grid((M + micrort::kq::BM - 1) / micrort::kq::BM, (N + micrort::kq::BN - 1) / micrort::kq::BN);
    const uint8_t * w = (const uint8_t *) src0->data;
    float * y = (float *) dst->data;
    switch (src0->type) {
        case GGML_TYPE_Q4_K: micrort::kq::mm_sact16<micrort::kq::Q4K><<<grid, micrort::kq::NT, 0, stream>>>(w, aqi, adi, shi, asi, y, M, N, K); break;
        case GGML_TYPE_Q5_K: micrort::kq::mm_sact16<micrort::kq::Q5K><<<grid, micrort::kq::NT, 0, stream>>>(w, aqi, adi, shi, asi, y, M, N, K); break;
        default:             micrort::kq::mm_sact16<micrort::kq::Q6K><<<grid, micrort::kq::NT, 0, stream>>>(w, aqi, adi, shi, asi, y, M, N, K); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
