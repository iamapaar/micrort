// MicroRT kernel 3: flash attention for one query token (decode) over a q8_0 KV cache on RDNA2, head size 128, GQA 1-8.
// Decode is memory-bound, so the goal is to read every K/V byte once. Q is quantized to int8 and QK uses dp4a on the q8_0 blocks directly.
// Workgroup = (KV head, head group, key range): up to 4 query heads share each K/V read. GQA 5-8 uses two head groups that run side by side and share K/V through the cache.
// Each workgroup walks its key range in chunks of CH keys with an online softmax; splitk_combine merges the key ranges.
// Design and walkthrough: docs/how-it-works.md in the MicroRT repository.
#include "micrort-dec.cuh"
#include "micrort-common.cuh"
#include "common-context.cuh"
#include "ggml-impl.h"

#include <cstdio>

namespace micrort::dec {
constexpr int GQ_MAX = 4, G_MAX = 8, DH = 128, CH = 128, NT = 256;
constexpr int KS = NT / 4, NP = CH / KS;                        // key slots per pass, passes per chunk

#if MICRORT_ARCH_OK
__device__ inline int sdot4(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
__device__ inline uint32_t realign(uint32_t lo, uint32_t hi, int sh) { return __builtin_amdgcn_alignbyte(hi, lo, sh); }

// q8_0 block b of a 4-byte aligned row: 8 dwords of int8 quads + scale
__device__ inline void load_block(const uint8_t * row, int b, int (&qs)[8], float & d) {
    const int off = 34 * b;
    if (b & 1) {                                                // qs aligned; scale = upper half of the dword before
        const uint32_t * p = (const uint32_t *) (row + off - 2);
        const uint32_t w0 = p[0];
        const uint4 a = *(const uint4 *) (p + 1), c = *(const uint4 *) (p + 5);
        qs[0] = a.x; qs[1] = a.y; qs[2] = a.z; qs[3] = a.w; qs[4] = c.x; qs[5] = c.y; qs[6] = c.z; qs[7] = c.w;
        d = __half2float(__ushort_as_half((unsigned short) (w0 >> 16)));
    } else {                                                    // scale in the low half; qs 2 bytes past the boundary
        const uint32_t * p = (const uint32_t *) (row + off);
        const uint4 a = *(const uint4 *) p, c = *(const uint4 *) (p + 4);
        const uint32_t e = p[8];
        const uint32_t w[9] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w, e};
#pragma unroll
        for (int i = 0; i < 8; ++i) qs[i] = (int) realign(w[i], w[i + 1], 2);
        d = __half2float(__ushort_as_half((unsigned short) (a.x & 0xFFFF)));
    }
}

// GQ = query heads per workgroup; G = query heads per KV head; NG = head groups per KV head (G <= NG * GQ)
template <int GQ>
__global__ __launch_bounds__(NT) void dec_main(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
                                               const int * __restrict__ rows, const half * __restrict__ mask,
                                               float * __restrict__ part, float2 * __restrict__ ml, int Hkv, int G, int NG, int L, int kps,
                                               size_t k1, size_t k2, size_t v1, size_t v2, size_t sq2, float scale_log2) {
    const int hk = blockIdx.x % Hkv, hg = (blockIdx.x / Hkv) % NG, sp = blockIdx.x / (Hkv * NG), tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int h0 = hk * G + hg * GQ, nh = min(GQ, G - hg * GQ);   // first query head, heads in this group (last group may be short)
    const int jb = sp * kps, je = min(L, jb + kps);
    __shared__ int   s_qi[GQ][4][8];
    __shared__ float s_qd[GQ][4];
    __shared__ float s_s[GQ][CH];                               // scores, then probabilities
    __shared__ float s_m[GQ], s_l[GQ], s_a[GQ];
    __shared__ float s_acc[8][GQ][DH];

    if (tid < GQ * 32) {                                        // quantize Q: thread = (head, block, dword)
        const int h = tid / 32, b = (tid / 8) % 4, w = tid % 8;
        const float * qh = q + (size_t) (h0 + min(h, nh - 1)) * sq2 + 32 * b + 4 * w;
        const float x0 = qh[0], x1 = qh[1], x2 = qh[2], x3 = qh[3];
        float a = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor(a, o));
        const float id = a > 0.f ? 127.f / a : 0.f;
        const int v0 = __float2int_rn(x0 * id), v1_ = __float2int_rn(x1 * id), v2_ = __float2int_rn(x2 * id), v3 = __float2int_rn(x3 * id);
        s_qi[h][b][w] = (v0 & 0xFF) | ((v1_ & 0xFF) << 8) | ((v2_ & 0xFF) << 16) | ((v3 & 0xFF) << 24);
        if (w == 0) s_qd[h][b] = a / 127.f * scale_log2;
    }
    if (tid < GQ) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
    __syncthreads();
    const int b = tid & 3, kk = tid >> 2;                       // block of the row; key slot
    int qi[GQ][8]; float qd[GQ];
#pragma unroll
    for (int h = 0; h < GQ; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) qi[h][i] = s_qi[h][b][i];
        qd[h] = s_qd[h][b];
    }
    float acc[GQ][32];
#pragma unroll
    for (int h = 0; h < GQ; ++h)
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[h][i] = 0.f;

    for (int c0 = jb; c0 < je; c0 += CH) {
        const int nk = min(CH, je - c0);
        {                                                       // ---- QK ----
            int ks[NP][8]; float dk[NP];
#pragma unroll
            for (int ps = 0; ps < NP; ++ps) {
                const int j = c0 + min(ps * KS + kk, nk - 1);
                const size_t r = rows ? (size_t) rows[j] : (size_t) j;
                load_block(K + r * k1 + hk * k2, b, ks[ps], dk[ps]);
            }
#pragma unroll
            for (int ps = 0; ps < NP; ++ps) {
                const int k = ps * KS + kk;
                float sc[GQ];
#pragma unroll
                for (int h = 0; h < GQ; ++h) {
                    int a = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) a = sdot4(ks[ps][i], qi[h][i], a);
                    sc[h] = (float) a * dk[ps] * qd[h];
                }
#pragma unroll
                for (int h = 0; h < GQ; ++h) { sc[h] += __shfl_xor(sc[h], 1); sc[h] += __shfl_xor(sc[h], 2); }
                if (b == 0) {
                    const float mk = k < nk ? __half2float(mask[c0 + k]) * LOG2E : -INFINITY;
#pragma unroll
                    for (int h = 0; h < GQ; ++h) s_s[h][k] = sc[h] + mk;
                }
            }
        }
        __syncthreads();
        if (wv < GQ) {                                          // ---- online softmax: wave h owns query head h ----
            float mx = -INFINITY;
            for (int k = lane; k < CH; k += 32) mx = fmaxf(mx, s_s[wv][k]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
            const float mo = s_m[wv], mn = fmaxf(mo, mx), mr = mn == -INFINITY ? 0.f : mn;
            float ls = 0.f;
            for (int k = lane; k < CH; k += 32) { const float p = exp2f(s_s[wv][k] - mr); s_s[wv][k] = p; ls += p; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor(ls, o);
            if (lane == 0) { const float a = mo == -INFINITY ? 0.f : exp2f(mo - mr); s_a[wv] = a; s_l[wv] = s_l[wv] * a + ls; s_m[wv] = mn; }
        }
        __syncthreads();
        {                                                       // ---- PV: lane holds V block b of keys kk, kk+64 ----
#pragma unroll
            for (int h = 0; h < GQ; ++h) {
                const float a = s_a[h];
#pragma unroll
                for (int i = 0; i < 32; ++i) acc[h][i] *= a;
            }
            int vs[NP][8]; float dv[NP];
#pragma unroll
            for (int ps = 0; ps < NP; ++ps) {
                const int j = c0 + min(ps * KS + kk, nk - 1);
                const size_t r = rows ? (size_t) rows[j] : (size_t) j;
                load_block(V + r * v1 + hk * v2, b, vs[ps], dv[ps]);
            }
#pragma unroll
            for (int ps = 0; ps < NP; ++ps) {
                const int k = ps * KS + kk;
                float pr[GQ];
#pragma unroll
                for (int h = 0; h < GQ; ++h) pr[h] = s_s[h][k] * dv[ps];   // masked / padded keys have p = 0
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int x = vs[ps][i];
                    const float f0 = (float) (int8_t) (x & 0xFF), f1 = (float) (int8_t) ((x >> 8) & 0xFF), f2 = (float) (int8_t) ((x >> 16) & 0xFF), f3 = (float) (x >> 24);
#pragma unroll
                    for (int h = 0; h < GQ; ++h) {
                        acc[h][4 * i] += pr[h] * f0; acc[h][4 * i + 1] += pr[h] * f1; acc[h][4 * i + 2] += pr[h] * f2; acc[h][4 * i + 3] += pr[h] * f3;
                    }
                }
            }
        }
        __syncthreads();                                        // s_s is rewritten by the next chunk
    }
    // reduce over the 64 key slots: lanes with the same b differ in bits 2-4, then 8 waves through LDS
#pragma unroll
    for (int h = 0; h < GQ; ++h)
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = acc[h][i];
            v += __shfl_xor(v, 4); v += __shfl_xor(v, 8); v += __shfl_xor(v, 16);
            acc[h][i] = v;
        }
    if (lane < 4) {
#pragma unroll
        for (int h = 0; h < GQ; ++h)
#pragma unroll
            for (int i = 0; i < 32; ++i) s_acc[wv][h][32 * b + i] = acc[h][i];
    }
    __syncthreads();
    for (int t = tid; t < nh * DH; t += NT) {
        const int h = t / DH, d = t % DH;
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) s += s_acc[g][h][d];
        const size_t r = (size_t) sp * Hkv * G + h0 + h;
        part[r * DH + d] = s;
        if (d == 0) ml[r] = make_float2(s_m[h], s_l[h]);
    }
}

#else
template <int GQ> __global__ void dec_main(const float *, const uint8_t *, const uint8_t *, const int *, const half *, float *, float2 *, int, int, int, int, int,
                                           size_t, size_t, size_t, size_t, size_t, float) { __builtin_trap(); }
#endif
} // namespace micrort::dec

static bool micrort_dec_wants(const ggml_tensor * dst, int cc) {
    using namespace micrort::dec;
    static const bool enabled = micrort::enabled() && micrort::env_int("GGML_MICRORT_DEC", 1);
    static const int  min_l   = micrort::env_int("GGML_MICRORT_DEC_MIN_L", 6144);
    if (!enabled || !GGML_CUDA_CC_IS_RDNA2(cc)) return false;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    if (dst->src[4] || dst->src[6] || dst->src[7] || ggml_flash_attn_ext_has_bias(dst)) return false;
    float max_bias = 0.f, softcap = 0.f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.f || softcap != 0.f) return false;
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || Q->ne[0] != DH || K->ne[0] != DH || V->ne[0] != DH) return false;
    if (K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) return false;
    if (Q->ne[1] != 1 || K->ne[2] < 1 || Q->ne[2] % K->ne[2] || Q->ne[2] / K->ne[2] > G_MAX || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) return false;
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (Q->nb[0] != sizeof(float) || Q->nb[2] % sizeof(float) || !ggml_is_contiguous(dst)) return false;
    for (size_t nb : {K->nb[1], K->nb[2], V->nb[1], V->nb[2]}) if (nb % 4) return false;   // load_block needs 4-byte aligned rows
    if ((uintptr_t) K->data % 4 || (uintptr_t) V->data % 4) return false;
    const int64_t L = rows ? rows->ne[0] : K->ne[1];
    if (L < min_l) return false;
    if (rows && (rows->type != GGML_TYPE_I32 || rows->ne[1] != 1 || !ggml_is_contiguous(rows))) return false;
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != L || mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    return true;
}

bool ggml_cuda_micrort_flash_attn_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace micrort::dec;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!micrort_dec_wants(dst, cc)) return false;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    const int Hq = (int) Q->ne[2], Hkv = (int) K->ne[2], G = Hq / Hkv;
    const int NG = (G + GQ_MAX - 1) / GQ_MAX, GQ = (G + NG - 1) / NG;   // G = 7 -> 4 + 3, G = 6 -> 3 + 3
    const int L = (int) (rows ? rows->ne[0] : K->ne[1]);
    float scale = 1.f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int chunks = (L + CH - 1) / CH;
    const int sph = std::min(std::max(1, 80 / (Hkv * NG)), chunks);   // ~80 workgroups (measured best on a 28-CU RX 6600M)
    const int kps = (chunks + sph - 1) / sph * CH, S = (L + kps - 1) / kps;
    const size_t b_part = (size_t) S * Hq * DH * sizeof(float);
    ggml_cuda_pool_alloc<char> buf(ctx.pool(), b_part + (size_t) S * Hq * sizeof(float2));
    float  * part = (float *) buf.get();
    float2 * ml   = (float2 *) (buf.get() + b_part);

    if (micrort::log_enabled()) {
        fprintf(stderr, "micrort-dec: L=%d Hq=%d Hkv=%d G=%d GQ=%d S=%d%s (%s)\n", L, Hq, Hkv, G, GQ, S, rows ? " kv_rows" : "", dst->name);
    }
    cudaStream_t stream = ctx.stream();
#define MRD_LAUNCH(gq) dec_main<gq><<<S * Hkv * NG, NT, 0, stream>>>((const float *) Q->data, (const uint8_t *) K->data, (const uint8_t *) V->data, \
        rows ? (const int *) rows->data : nullptr, (const half *) mask->data, part, ml, Hkv, G, NG, L, kps, \
        K->nb[1], K->nb[2], V->nb[1], V->nb[2], Q->nb[2] / sizeof(float), scale * micrort::LOG2E)
    switch (GQ) {
        case 1:  MRD_LAUNCH(1); break;
        case 2:  MRD_LAUNCH(2); break;
        case 3:  MRD_LAUNCH(3); break;
        default: MRD_LAUNCH(4); break;
    }
#undef MRD_LAUNCH
    micrort::launch_splitk_combine<DH>(part, ml, (float *) dst->data, Hq, S, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
