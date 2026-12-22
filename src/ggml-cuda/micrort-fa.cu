// MicroRT kernel 2: flash attention for prompt batches on RDNA2, head size 128 or 256, GQA 1-8, f16 or q8_0 K/V.
// Lanes = queries: a wave holds 32/G tokens x the G query heads of one KV head. Every lane needs the same K/V element at the same time, so K/V arrive by scalar loads; Q and the output stay in VGPRs.
// Head size 256: two waves split the head dims (128 each) and exchange partial scores through LDS.
// Helper waves prefetch the next 4 KB of K/V into the scalar cache. Long contexts are split over workgroups and merged by splitk_combine.
// Design and walkthrough: docs/how-it-works.md in the MicroRT repository.
#include "micrort-fa.cuh"
#include "micrort-common.cuh"
#include "common-context.cuh"
#include "ggml-impl.h"

#include <cstdio>

namespace micrort::fa {
constexpr int C = 16, G_MAX = 8;                                    // keys per chunk, largest supported GQA ratio
template <int D> constexpr int ncw() { return D == 128 ? 7 : 14; } // compute waves per workgroup (measured best on a 28-CU RX 6600M)
template <int D> constexpr int nhl() { return D / 128; }           // helper waves: one per plane

#if MICRORT_ARCH_OK
#include "micrort-fa-blocks.h"
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

// one thread per (key column j, KV head hk, dim d); kv_rows (optional) maps column j to the cache row
template <int D, bool Q8>
__global__ void kv_prep(const char * __restrict__ k, const char * __restrict__ v, const int * __restrict__ rows,
                        half * __restrict__ kh, half * __restrict__ vp, int Hkv, int L,
                        size_t k1, size_t k2, size_t v1, size_t v2) {
    constexpr int HV = D / 128;
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t) L * Hkv * D) return;
    const int d = t % D, hk = (t / D) % Hkv, j = t / ((size_t) D * Hkv);
    const size_t r = rows ? (size_t) rows[j] : (size_t) j;
    const char * kr = k + r * k1 + hk * k2, * vr = v + r * v1 + hk * v2;
    float kx, vx;
    if constexpr (Q8) {
        const block_q8_0 * bk = (const block_q8_0 *) kr + d / 32, * bv = (const block_q8_0 *) vr + d / 32;
        kx = __half2float(bk->d) * bk->qs[d % 32]; vx = __half2float(bv->d) * bv->qs[d % 32];
    } else {
        kx = __half2float(((const half *) kr)[d]); vx = __half2float(((const half *) vr)[d]);
    }
    const size_t pl = (size_t) hk * HV + d / 128; const int dd = d % 128;
    kh[(pl * L + j) * 128 + dd] = __float2half(kx);
    vp[((pl * (L / 2) + j / 2) * 128 + dd) * 2 + (j & 1)] = __float2half(vx);
}

// per group of TPW tokens: 1 + index of the last key with a finite mask value in any of its rows, rounded up to C
__global__ void kv_max(const half * __restrict__ mask, int * __restrict__ jmax, int N, int L, int TPW, size_t sm1) {
    const int g = blockIdx.x; int last = -1;
    for (int r = 0; r < TPW; ++r) {
        const int i = g * TPW + r; if (i >= N) break;
        for (int j = L - 1 - (int) threadIdx.x; j >= 0; j -= blockDim.x)
            if (__half2float(mask[(size_t) i * sm1 + j]) != -INFINITY) { last = max(last, j); break; }
    }
    __shared__ int s; if (threadIdx.x == 0) s = -1; __syncthreads();
    atomicMax(&s, last); __syncthreads();
    if (threadIdx.x == 0) jmax[g] = min(L, (s + C) / C * C);
}

// touch all 64 cache lines of a 4 KB unit with scalar loads into dummy registers, then one wait
__device__ inline void prefetch4k(const int * B) {
    asm volatile(
        "s_load_dwordx16 s[36:51], %0, 0x0\n"   "s_load_dwordx16 s[52:67], %0, 0x40\n"  "s_load_dwordx16 s[68:83], %0, 0x80\n"  "s_load_dwordx16 s[84:99], %0, 0xc0\n"
        "s_load_dwordx16 s[36:51], %0, 0x100\n" "s_load_dwordx16 s[52:67], %0, 0x140\n" "s_load_dwordx16 s[68:83], %0, 0x180\n" "s_load_dwordx16 s[84:99], %0, 0x1c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x200\n" "s_load_dwordx16 s[52:67], %0, 0x240\n" "s_load_dwordx16 s[68:83], %0, 0x280\n" "s_load_dwordx16 s[84:99], %0, 0x2c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x300\n" "s_load_dwordx16 s[52:67], %0, 0x340\n" "s_load_dwordx16 s[68:83], %0, 0x380\n" "s_load_dwordx16 s[84:99], %0, 0x3c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x400\n" "s_load_dwordx16 s[52:67], %0, 0x440\n" "s_load_dwordx16 s[68:83], %0, 0x480\n" "s_load_dwordx16 s[84:99], %0, 0x4c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x500\n" "s_load_dwordx16 s[52:67], %0, 0x540\n" "s_load_dwordx16 s[68:83], %0, 0x580\n" "s_load_dwordx16 s[84:99], %0, 0x5c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x600\n" "s_load_dwordx16 s[52:67], %0, 0x640\n" "s_load_dwordx16 s[68:83], %0, 0x680\n" "s_load_dwordx16 s[84:99], %0, 0x6c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x700\n" "s_load_dwordx16 s[52:67], %0, 0x740\n" "s_load_dwordx16 s[68:83], %0, 0x780\n" "s_load_dwordx16 s[84:99], %0, 0x7c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x800\n" "s_load_dwordx16 s[52:67], %0, 0x840\n" "s_load_dwordx16 s[68:83], %0, 0x880\n" "s_load_dwordx16 s[84:99], %0, 0x8c0\n"
        "s_load_dwordx16 s[36:51], %0, 0x900\n" "s_load_dwordx16 s[52:67], %0, 0x940\n" "s_load_dwordx16 s[68:83], %0, 0x980\n" "s_load_dwordx16 s[84:99], %0, 0x9c0\n"
        "s_load_dwordx16 s[36:51], %0, 0xa00\n" "s_load_dwordx16 s[52:67], %0, 0xa40\n" "s_load_dwordx16 s[68:83], %0, 0xa80\n" "s_load_dwordx16 s[84:99], %0, 0xac0\n"
        "s_load_dwordx16 s[36:51], %0, 0xb00\n" "s_load_dwordx16 s[52:67], %0, 0xb40\n" "s_load_dwordx16 s[68:83], %0, 0xb80\n" "s_load_dwordx16 s[84:99], %0, 0xbc0\n"
        "s_load_dwordx16 s[36:51], %0, 0xc00\n" "s_load_dwordx16 s[52:67], %0, 0xc40\n" "s_load_dwordx16 s[68:83], %0, 0xc80\n" "s_load_dwordx16 s[84:99], %0, 0xcc0\n"
        "s_load_dwordx16 s[36:51], %0, 0xd00\n" "s_load_dwordx16 s[52:67], %0, 0xd40\n" "s_load_dwordx16 s[68:83], %0, 0xd80\n" "s_load_dwordx16 s[84:99], %0, 0xdc0\n"
        "s_load_dwordx16 s[36:51], %0, 0xe00\n" "s_load_dwordx16 s[52:67], %0, 0xe40\n" "s_load_dwordx16 s[68:83], %0, 0xe80\n" "s_load_dwordx16 s[84:99], %0, 0xec0\n"
        "s_load_dwordx16 s[36:51], %0, 0xf00\n" "s_load_dwordx16 s[52:67], %0, 0xf40\n" "s_load_dwordx16 s[68:83], %0, 0xf80\n" "s_load_dwordx16 s[84:99], %0, 0xfc0\n"
        "s_waitcnt lgkmcnt(0)\n"
        :: "s"(B) : "s36","s37","s38","s39","s40","s41","s42","s43","s44","s45","s46","s47","s48","s49","s50","s51","s52","s53","s54","s55","s56","s57","s58","s59","s60","s61","s62","s63","s64","s65","s66","s67","s68","s69","s70","s71","s72","s73","s74","s75","s76","s77","s78","s79","s80","s81","s82","s83","s84","s85","s86","s87","s88","s89","s90","s91","s92","s93","s94","s95","s96","s97","s98","s99");
}

template <int D>
__global__ __launch_bounds__((ncw<D>() + nhl<D>()) * 32) __attribute__((amdgpu_waves_per_eu(4, 4)))
void fa_main(const float * __restrict__ q, const half * __restrict__ kh, const half * __restrict__ vp,
             const half * __restrict__ mask, const int * __restrict__ jmax, float * __restrict__ out,
             float * __restrict__ part, float2 * __restrict__ ml, int Hq, int Hkv, int G, int N, int L, int S, int cps,
             float scale_log2, size_t sq1, size_t sq2, size_t sm1) {
    constexpr int HV = D / 128, NCW = ncw<D>(), NHL = nhl<D>(), GPW = NCW / HV;   // GPW = token groups per workgroup
    static_assert(NCW % HV == 0, "NCW must be a multiple of the number of D planes");
    const int lane = threadIdx.x & 31, TPW = 32 / G;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int half_ = wave % HV, gw = wave / HV;
    const int ngroups = (N + TPW - 1) / TPW;
    const int wgs_per = (ngroups + GPW - 1) / GPW;                       // workgroups per (kv head, split)
    const int wgi = blockIdx.x % wgs_per;
    const int hk  = (blockIdx.x / wgs_per) % Hkv;
    const int sp  = blockIdx.x / (wgs_per * Hkv);
    const bool helper = wave >= NCW;
    const int grp = __builtin_amdgcn_readfirstlane(min(wgi * GPW + gw, ngroups - 1));
    const bool active = !helper && wgi * GPW + gw < ngroups;
    __shared__ int prog[NCW];                                             // progress per compute wave, 4 KB units
    __shared__ int wg_jend;
    __shared__ int xflag[NCW];                                            // chunks whose partial scores wave w has published
    __shared__ float xs[HV > 1 ? NCW : 1][2][C][32];                      // partial scores, double-buffered
    if (threadIdx.x == 0) wg_jend = 0;
    if (threadIdx.x < NCW) { prog[threadIdx.x] = 0; xflag[threadIdx.x] = 0; }
    __syncthreads();
    if (lane == 0 && active) atomicMax(&wg_jend, jmax[grp]);
    if (threadIdx.x < NCW && !(wgi * GPW + (int) threadIdx.x / HV < ngroups)) prog[threadIdx.x] = 1 << 30;   // idle slots never hold a helper back
    __syncthreads();
    if (helper) {                                                         // ---- prefetch helper for plane hv: no math ----
        const int hv = wave - NCW;
        const int jb = sp * cps * C, je = min(wg_jend, (sp + 1) * cps * C);
        const size_t pl = (size_t) hk * HV + hv;
        const int * K = (const int *) (kh + pl * L * 128);
        const int * V = (const int *) (vp + pl * (L / 2) * 256);
        const int nch = je > jb ? (je - jb) / C : 0;
        for (int u = 0; u < 2 * nch; ++u) {                               // unit u: QK(u/2) or PV(u/2)
            for (;;) {                                                    // wait until the slowest wave of this plane reaches u
                int mn = lane < NCW && lane % HV == hv ? __atomic_load_n(&prog[lane], __ATOMIC_RELAXED) : (1 << 30);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor(mn, o));
                if (mn >= u) break;
                __builtin_amdgcn_s_sleep(1);
            }
            const int j0 = jb + (u / 2) * C;
            prefetch4k((u & 1) == 0 ? K + (size_t) j0 * 64 : V + (size_t) (j0 / 2) * 128);
        }
        return;
    }
    static_assert(NHL == HV, "one helper per plane");
    if (!active) return;
    const int i = grp * TPW + lane / G, h = hk * G + lane % G;
    const bool valid = lane < TPW * G && i < N;                         // lanes past TPW*G are idle
    const int ic = min(i, N - 1);
    const int partner = wave ^ 1;                                        // (HV == 2) the other plane of my group

    h2 qv[64];                                                            // q pre-scaled by scale*log2(e): softmax in base 2
    const float * qi = q + ic * sq1 + h * sq2 + half_ * 128;
#pragma unroll
    for (int d = 0; d < 64; ++d) { qv[d].x = (_Float16) (qi[2 * d] * scale_log2); qv[d].y = (_Float16) (qi[2 * d + 1] * scale_log2); }
    float acc[128];
#pragma unroll
    for (int d = 0; d < 128; ++d) acc[d] = 0.f;
    float m = -INFINITY, l = 0.f;

    const size_t pl = (size_t) hk * HV + half_;
    const int * K = (const int *) (kh + pl * L * 128);                   // [L][64] dwords, wave-uniform
    const int * V = (const int *) (vp + pl * (L / 2) * 256);             // [L/2][128] dwords, wave-uniform
    const half * mrow = mask + ic * sm1;
    const int jbeg = sp * cps * C, jend = min(jmax[grp], (sp + 1) * cps * C);
    for (int j0 = jbeg; j0 < jend; j0 += C) {
        const int c = (j0 - jbeg) / C;
        float S2[C][2];                                                   // two partial sums per key, written by the block
        const int * KB = K + (size_t) j0 * 64;
        FA_QK_BLOCK(KB, qv, S2);
        if (lane == 0) __atomic_store_n(&prog[wave], 2 * c + 1, __ATOMIC_RELAXED);
        float s[C], mx = m;
#pragma unroll
        for (int jj = 0; jj < C; ++jj) s[jj] = S2[jj][0] + S2[jj][1];
        if constexpr (HV > 1) {                                           // swap partial scores with the partner wave
#pragma unroll
            for (int jj = 0; jj < C; ++jj) xs[wave][c & 1][jj][lane] = s[jj];
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            if (lane == 0) __atomic_store_n(&xflag[wave], c + 1, __ATOMIC_RELAXED);
            while (__atomic_load_n(&xflag[partner], __ATOMIC_RELAXED) < c + 1) __builtin_amdgcn_s_sleep(0);
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#pragma unroll
            for (int jj = 0; jj < C; ++jj) s[jj] += xs[partner][c & 1][jj][lane];   // own + partner: same bits in both waves
        }
#pragma unroll
        for (int jj = 0; jj < C; ++jj) {
            s[jj] += __half2float(mrow[j0 + jj]) * LOG2E;
            mx = fmaxf(mx, s[jj]);
        }
        if (__builtin_amdgcn_ballot_w32(mx > m)) {                       // some lane's max grew: rescale (rare after warm-up)
            const float a = mx == -INFINITY || m == -INFINITY ? (m == -INFINITY ? 0.f : 1.f) : __builtin_amdgcn_exp2f(m - mx);
            l *= a;
#pragma unroll
            for (int d = 0; d < 128; ++d) acc[d] *= a;
            m = mx;
        }
        h2 p[C / 2];
        const float mref = m == -INFINITY ? 0.f : m;                     // all masked so far: p = 0, not NaN
#pragma unroll
        for (int jp = 0; jp < C / 2; ++jp) {
            const float p0 = __builtin_amdgcn_exp2f(s[2 * jp] - mref), p1 = __builtin_amdgcn_exp2f(s[2 * jp + 1] - mref);
            l += p0 + p1; p[jp].x = (_Float16) p0; p[jp].y = (_Float16) p1;
        }
        const int * VB = V + (size_t) (j0 / 2) * 128;
        FA_PV_FULL(VB, p, acc);
        if (lane == 0) __atomic_store_n(&prog[wave], 2 * c + 2, __ATOMIC_RELAXED);
    }
    if (lane == 0) __atomic_store_n(&prog[wave], 1 << 30, __ATOMIC_RELAXED);
    if (!valid) return;
    if (S == 1) {
        const float il = l > 0.f ? 1.f / l : 0.f; float * o = out + ((size_t) i * Hq + h) * D + half_ * 128;
#pragma unroll
        for (int d = 0; d < 128; ++d) o[d] = acc[d] * il;
    } else {
        const size_t r = ((size_t) sp * N + i) * Hq + h;
        float * o = part + r * D + half_ * 128;
#pragma unroll
        for (int d = 0; d < 128; ++d) o[d] = acc[d];
        if (half_ == 0) ml[r] = make_float2(m, l);
    }
}

#else
template <int D, bool Q8> __global__ void kv_prep(const char *, const char *, const int *, half *, half *, int, int, size_t, size_t, size_t, size_t) { __builtin_trap(); }
__global__ void kv_max(const half *, int *, int, int, int, size_t) { __builtin_trap(); }
template <int D> __global__ void fa_main(const float *, const half *, const half *, const half *, const int *, float *, float *, float2 *, int, int, int, int, int, int, int,
                                         float, size_t, size_t, size_t) { __builtin_trap(); }
#endif

template <int D>
static void launch(cudaStream_t stream, ggml_cuda_pool & pool, const ggml_tensor * dst) {
    constexpr int HV = D / 128, NCW = ncw<D>(), NHL = nhl<D>(), GPW = NCW / HV;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    const int N = (int) Q->ne[1], Hq = (int) Q->ne[2], Hkv = (int) K->ne[2], G = Hq / Hkv, TPW = 32 / G;
    const int L = (int) (rows ? rows->ne[0] : K->ne[1]);
    float scale = 1.f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int ng = (N + TPW - 1) / TPW, chunks = L / C, waves_per_split = ng * Hkv * HV;
    int S = std::max(1, std::min(L / 1024, (2048 + waves_per_split - 1) / waves_per_split));   // enough waves, >= 1024 keys per split
    const int cps = (chunks + S - 1) / S;
    S = (chunks + cps - 1) / cps;
    const size_t NH = (size_t) N * Hq, n_kv = (size_t) L * Hkv * D;
    const size_t b_kh = n_kv * sizeof(half), b_jm = ((size_t) ng * sizeof(int) + 255) / 256 * 256;
    const size_t b_part = S > 1 ? NH * D * S * sizeof(float) : 0, b_ml = S > 1 ? NH * S * sizeof(float2) : 0;
    ggml_cuda_pool_alloc<char> buf(pool, 2 * b_kh + b_jm + b_part + b_ml);
    half   * kh   = (half *) buf.get();
    half   * vp   = (half *) (buf.get() + b_kh);
    int    * jm   = (int *) (buf.get() + 2 * b_kh);
    float  * part = S > 1 ? (float *) (buf.get() + 2 * b_kh + b_jm) : nullptr;
    float2 * ml   = S > 1 ? (float2 *) (buf.get() + 2 * b_kh + b_jm + b_part) : nullptr;

    if (log_enabled()) {
        fprintf(stderr, "micrort-fa: %s D=%d N=%d L=%d Hq=%d Hkv=%d G=%d S=%d%s (%s)\n", ggml_type_name(K->type), D, N, L, Hq, Hkv, G, S, rows ? " kv_rows" : "", dst->name);
    }
    const int * r = rows ? (const int *) rows->data : nullptr;
    const unsigned pb = (unsigned) ((n_kv + 255) / 256);
    if (K->type == GGML_TYPE_Q8_0) kv_prep<D, true ><<<pb, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, r, kh, vp, Hkv, L, K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
    else                           kv_prep<D, false><<<pb, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, r, kh, vp, Hkv, L, K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
    kv_max<<<ng, 256, 0, stream>>>((const half *) mask->data, jm, N, L, TPW, mask->nb[1] / sizeof(half));
    fa_main<D><<<((ng + GPW - 1) / GPW) * Hkv * S, (NCW + NHL) * 32, 0, stream>>>(
        (const float *) Q->data, kh, vp, (const half *) mask->data, jm, (float *) dst->data, part, ml, Hq, Hkv, G, N, L, S, cps,
        scale * LOG2E, Q->nb[1] / sizeof(float), Q->nb[2] / sizeof(float), mask->nb[1] / sizeof(half));
    if (S > 1) {
        launch_splitk_combine<D>(part, ml, (float *) dst->data, (int) NH, S, stream);
    }
}
} // namespace micrort::fa

// every condition the kernel relies on; anything else -> stock
static bool micrort_fa_wants(const ggml_tensor * dst, int cc) {
    using namespace micrort::fa;
    static const bool enabled = micrort::enabled() && micrort::env_int("GGML_MICRORT_FA", 1);
    static const int  min_n   = micrort::env_int("GGML_MICRORT_FA_MIN_N", 64);
    if (!enabled || !GGML_CUDA_CC_IS_RDNA2(cc)) return false;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    if (dst->src[4] || dst->src[6] || dst->src[7] || ggml_flash_attn_ext_has_bias(dst)) return false;   // sinks, attention bias
    float max_bias = 0.f, softcap = 0.f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.f || softcap != 0.f) return false;
    const int64_t D = Q->ne[0];
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || (D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D) return false;
    if (!((K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) || (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16))) return false;
    if (K->ne[2] < 1 || Q->ne[2] % K->ne[2] || Q->ne[2] / K->ne[2] > G_MAX || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) return false;
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[1] < min_n) return false;
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % sizeof(float) || Q->nb[2] % sizeof(float)) return false;
    if (!ggml_is_contiguous(dst)) return false;
    const int64_t L = rows ? rows->ne[0] : K->ne[1];
    if (L % C != 0 || L < C) return false;
    if (rows && (rows->type != GGML_TYPE_I32 || rows->ne[1] != 1 || !ggml_is_contiguous(rows))) return false;
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != L || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    if (mask->nb[1] % sizeof(half)) return false;
    return true;
}

bool ggml_cuda_micrort_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!micrort_fa_wants(dst, cc)) return false;
    if (dst->src[0]->ne[0] == 128) micrort::fa::launch<128>(ctx.stream(), ctx.pool(), dst);
    else                           micrort::fa::launch<256>(ctx.stream(), ctx.pool(), dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
