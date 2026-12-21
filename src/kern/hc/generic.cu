// generic.cu - the hyper-connection reads for model geometries other than Qwen4's (src/model/geometry.h), built in
// place of hc.cu, window.cu, chunk.cu and e4m3.cu, which are cut for 48 CTAs, rank 256 and hidden 2048. Plain kernels
// around the engine's own products (src/kern/prod): a norm kernel per row (the fold or embedding stored back into R,
// the four stream scales, x = R scale gain as BF16 rows, the injection weights), the down product, lo = silu(z / 4),
// the up product, and a mix kernel per row. The arithmetic is the reference's (tools/ref, spec 01 4.4-4.5); the
// order of the sums is fixed per row and never depends on the number of rows, so read, read_window and read_chunk
// give a row the same bits. Stage 2 (WFmt::kI8, hc.h: int8 per 32 values with a power-of-two scale): windows (up to 32 rows) run their own
// kernels on the codes (fold with the int8 inject, a split-K down product, lo, up fused with the mix; every sum in a
// fixed order per row, so the bits of a row do not depend on the rows beside it); prompt chunks above 32 rows decode
// the three matrices into BF16 scratch first (exact) and run the stage-1 kernels, so their bits differ from the
// windows' in the last places. R16 and hc2 are refused.
#include "src/kern/hc/device.cuh"
#include "src/kern/hc/hc.h"
#include "src/kern/prod/prod.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>

namespace fp4::hc {
namespace {

using namespace fp4::kdev;
namespace pk = fp4::kern;

constexpr float kEps = 1e-6f;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t to_bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

constexpr size_t kE4Mat = static_cast<size_t>(kRank) * kWidth;   // elements of down and of up: the exponents follow
constexpr size_t kE4Inj = static_cast<size_t>(4) * kWidth;       // elements of inject
// WFmt::kI8: 2^(x - 127) for exponent byte x (1..254, exact, normal) and the value of an int8 code
__device__ __forceinline__ float e4_scale(uint32_t x) { return __int_as_float(static_cast<int>(x) << 23); }
__device__ __forceinline__ float e4_one(uint8_t c) { return static_cast<float>(static_cast<int8_t>(c)); }
// element e of a converted matrix of n elements (codes, then one exponent byte per 32)
__device__ __forceinline__ float e4_at(const void* m, size_t n, size_t e) {
    const uint8_t* p = static_cast<const uint8_t*>(m);
    return __fmul_rn(e4_one(__ldg(p + e)), e4_scale(__ldg(p + n + e / 32)));
}
// 32 codes (two uint4) times the scale: exact products
__device__ __forceinline__ void e4_decode16x2(const uint4& a, const uint4& b, float sc, float (&w)[32]) {
    const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) w[4 * i + k] = __fmul_rn(e4_one(static_cast<uint8_t>(u[i] >> (8 * k))), sc);
}

// Block sum of 4 values in a fixed order: xor tree in each warp, then the warps in order (thread 0's result, given
// to every thread).
__device__ __forceinline__ void block_sum4(float (&v)[4], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v[c] = __fadd_rn(v[c], __shfl_xor_sync(0xffffffffu, v[c], o));
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[warp * 4 + c] = v[c];
    __syncthreads();
    if (threadIdx.x == 0)
        for (int c = 0; c < 4; ++c) {
            float s = red[c];
            for (int w = 1; w < nw; ++w) s = __fadd_rn(s, red[w * 4 + c]);
            red[32 * 4 + c] = s;
        }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = red[32 * 4 + c];
    __syncthreads();
}

__device__ __forceinline__ int live_rows(const Read& a, int ncap) {
    return min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
}

// Row blockIdx.x: the streams after the fold / embedding (stored back into R), their scales rs, x = R rs gain as BF16
// rows (the down product's input) and the injection weights.
__global__ void __launch_bounds__(kThreads) norm_kernel(const Read a, int ncap, uint16_t* x16, float* rs) {
    __shared__ float red[33 * 4];
    pdl_trigger();
    pdl_wait();
    const int j = blockIdx.x;
    if (j >= live_rows(a, ncap)) return;
    float* R = a.R + static_cast<size_t>(j) * kWidth;
    const uint16_t* emb = nullptr;
    if (a.src == Source::kEmbed) {
        const int id = a.ids[static_cast<size_t>(j) * a.ids_stride];
        emb = id < kVocab ? a.emb + static_cast<size_t>(id) * kHidden : a.emb_x + static_cast<size_t>(id - kVocab) * kHidden;
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {
        const int c = i / kHidden, d = i - c * kHidden;
        float x;
        if (a.src == Source::kEmbed) x = bf16f(emb[d]), R[i] = x;
        else if (a.src == Source::kFold) x = __fmaf_rn(a.w_in[j * 4 + c], a.y[static_cast<size_t>(j) * kHidden + d], R[i]), R[i] = x;
        else x = R[i];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k == c) ss[k] = __fmaf_rn(x, x, ss[k]);
    }
    block_sum4(ss, red);
    float s[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) s[c] = __frsqrt_rn(__fadd_rn(__fmul_rn(ss[c], 1.0f / kHidden), kEps));
    float u[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {   // the same i as above: this thread's own stores
        const int c = i / kHidden;
        const float xn = __fmul_rn(__fmul_rn(R[i], s[c]), __fadd_rn(1.0f, bf16f(a.m.norm[i])));
        x16[static_cast<size_t>(j) * kWidth + i] = to_bf16(xn);
        if (a.m.inject) {
            if (a.m.fmt == WFmt::kI8)
#pragma unroll
                for (int k = 0; k < 4; ++k) u[k] = __fmaf_rn(e4_at(a.m.inject, kE4Inj, static_cast<size_t>(k) * kWidth + i), xn, u[k]);
            else
#pragma unroll
                for (int k = 0; k < 4; ++k) u[k] = __fmaf_rn(bf16f(a.m.inject[static_cast<size_t>(k) * kWidth + i]), xn, u[k]);
        }
    }
    if (a.m.inject) block_sum4(u, red);
    if (threadIdx.x < 4) {
        rs[j * 4 + threadIdx.x] = s[threadIdx.x];
        if (a.m.inject) a.w_out[j * 4 + threadIdx.x] = __fmul_rn(2.0f, sigm(__fmul_rn(u[threadIdx.x], 0.25f)));
    }
}

// lo = bf16(silu(z / 4)), the up product's input.
__global__ void __launch_bounds__(256) lo_kernel(const Read a, int ncap, const float* z, uint16_t* lo) {
    pdl_trigger();
    pdl_wait();
    const int n = live_rows(a, ncap);
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(n) * kRank;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float v = __fmul_rn(z[i], 0.25f);
        lo[i] = to_bf16(v / (1.0f + expf(-v)));
    }
}

// mixed[d] = (sum over streams c in order of sigmoid(a[c][d]) x[c][d]) / 4, x = R rs gain as in the norm kernel.
__global__ void __launch_bounds__(kThreads) mix_kernel(const Read a, int ncap, const float* av, const float* rs) {
    pdl_trigger();
    pdl_wait();
    const int j = blockIdx.x;
    if (j >= live_rows(a, ncap)) return;
    const float* R = a.R + static_cast<size_t>(j) * kWidth;
    const float* A = av + static_cast<size_t>(j) * kWidth;
    float s[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) s[c] = rs[j * 4 + c];
    for (int d = threadIdx.x; d < kHidden; d += blockDim.x) {
        float m = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i = c * kHidden + d;
            const float xn = __fmul_rn(__fmul_rn(R[i], s[c]), __fadd_rn(1.0f, bf16f(a.m.norm[i])));
            m = __fmaf_rn(sigm(A[i]), xn, m);
        }
        m = __fmul_rn(m, 0.25f);
        const size_t o = static_cast<size_t>(j) * kHidden + d;
        if (a.mixed) a.mixed[o] = m;
        if (a.mixed_bf16) a.mixed_bf16[o] = to_bf16(m);
        if (a.mixed_f16) a.mixed_f16[o] = __half_as_ushort(__float2half_rn(m));
    }
}


// ---- stage 2 (kI8) windows (up to kMaxWindow rows) ----
// Layout of a converted down / up matrix (M x K, M % 32 == 0, K % 32 == 0), chosen so that a warp whose lane l owns
// row 32 t + l reads 512 contiguous bytes per 16-byte load: codes [M/32][K/16][32][16], then the exponents
// [M/32][Gp/4][32][4] (Gp = K/32 rounded up to 4; the pad bytes are never read). The inject matrix keeps the shipped
// order (codes, then one exponent per 32). Everything fits in the BF16 buffer.
__host__ __device__ constexpr int gpad(int K) { return (K / 32 + 3) / 4 * 4; }
__host__ __device__ constexpr size_t t_code(int K, int o, int k) {
    return (static_cast<size_t>(o / 32) * (K / 16) + k / 16) * 512 + (o % 32) * 16 + k % 16;
}
__host__ __device__ constexpr size_t t_exp(int M, int K, int o, int g) {
    return static_cast<size_t>(M) * K + (static_cast<size_t>(o / 32) * (gpad(K) / 4) + g / 4) * 128 + (o % 32) * 4 + g % 4;
}
static_assert(kRank % 32 == 0 && kWidth % 128 == 0 && static_cast<size_t>(kRank) * gpad(kWidth) <= kE4Mat &&
              static_cast<size_t>(kWidth) * gpad(kRank) <= kE4Mat);

// fold: CTA (row j, slice sl of kFs values, inside one stream): the fold / embedding stored into R, and the slice's
// partial sums [ss, P0..P3] (ss = sum x^2, Pk = sum inject[k][i] x (1 + gain)) into p1[j][sl][5].
constexpr int kFs = 512, kFslices = kWidth / kFs, kFsPer = kHidden / kFs, kFt = kFs / 4;
static_assert(kHidden % kFs == 0 && kFt == 128);

__global__ void __launch_bounds__(kFt) fold_kernel(const Read a, int ncap, float* p1) {
    __shared__ float red[4][5];
    const int j = blockIdx.x / kFslices, sl = blockIdx.x % kFslices, t = threadIdx.x;
    const int i0 = sl * kFs + 4 * t, c = i0 / kHidden, d0 = i0 - c * kHidden;
    const uint2 gb = __ldg(reinterpret_cast<const uint2*>(a.m.norm + i0));
    float gain[4] = {bf16f(gb.x & 0xffffu), bf16f(gb.x >> 16), bf16f(gb.y & 0xffffu), bf16f(gb.y >> 16)};
    float inj[4][4];
    if (a.m.inject)
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) inj[k][e] = e4_at(a.m.inject, kE4Inj, static_cast<size_t>(k) * kWidth + i0 + e);
    pdl_trigger();
    pdl_wait();
    if (j >= live_rows(a, ncap)) return;
    float* R = a.R + static_cast<size_t>(j) * kWidth + i0;
    float x[4];
    if (a.src == Source::kEmbed) {
        const int id = a.ids[static_cast<size_t>(j) * a.ids_stride];
        const uint16_t* emb = id < kVocab ? a.emb + static_cast<size_t>(id) * kHidden : a.emb_x + static_cast<size_t>(id - kVocab) * kHidden;
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = bf16f(emb[d0 + e]);
        *reinterpret_cast<float4*>(R) = make_float4(x[0], x[1], x[2], x[3]);
    } else {
        const float4 r4 = *reinterpret_cast<const float4*>(R);
        x[0] = r4.x, x[1] = r4.y, x[2] = r4.z, x[3] = r4.w;
        if (a.src == Source::kFold) {
            const float w = a.w_in[j * 4 + c];
            const float4 y4 = *reinterpret_cast<const float4*>(a.y + static_cast<size_t>(j) * kHidden + d0);
            x[0] = __fmaf_rn(w, y4.x, x[0]), x[1] = __fmaf_rn(w, y4.y, x[1]);
            x[2] = __fmaf_rn(w, y4.z, x[2]), x[3] = __fmaf_rn(w, y4.w, x[3]);
            *reinterpret_cast<float4*>(R) = make_float4(x[0], x[1], x[2], x[3]);
        }
    }
    float v[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        v[0] = __fmaf_rn(x[e], x[e], v[0]);
        const float xg = __fmul_rn(x[e], __fadd_rn(1.0f, gain[e]));
        if (a.m.inject)
#pragma unroll
            for (int k = 0; k < 4; ++k) v[1 + k] = __fmaf_rn(inj[k][e], xg, v[1 + k]);
    }
#pragma unroll
    for (int q = 0; q < 5; ++q)
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v[q] = __fadd_rn(v[q], __shfl_xor_sync(0xffffffffu, v[q], o));
    if ((t & 31) == 0)
#pragma unroll
        for (int q = 0; q < 5; ++q) red[t >> 5][q] = v[q];
    __syncthreads();
    if (t < 5) p1[(static_cast<size_t>(j) * kFslices + sl) * 5 + t] = __fadd_rn(__fadd_rn(__fadd_rn(red[0][t], red[1][t]), red[2][t]), red[3][t]);
}
constexpr size_t kP1Floats = static_cast<size_t>(kMaxWindow) * kFslices * 5;

// stream scale of row j, stream c: 1 / sqrt(mean x^2 + eps), the slices added in order
__device__ __forceinline__ float row_scale(const float* p1, int j, int c) {
    const float* p = p1 + (static_cast<size_t>(j) * kFslices + c * kFsPer) * 5;
    float t = p[0];
    for (int s = 1; s < kFsPer; ++s) t = __fadd_rn(t, p[s * 5]);
    return __frsqrt_rn(__fadd_rn(__fmul_rn(t, 1.0f / kHidden), kEps));
}

// down: z[r][o] = sum over k of down[o][k] x[r][k], x = bf16(R s (1 + gain)) staged per CTA; split into kDnSlices
// runs of kDnKs columns (one CTA per run and block of kDnOb outputs); warp (h, q) takes outputs 32 (2 ob + h) + lane
// and the quarter q of the run. Partial sums per run go to `part`, the lo kernel adds the runs in order.
constexpr int kDnKs = kFs, kDnSlices = kWidth / kDnKs, kDnOb = 64, kDnBlocks = kRank / kDnOb, kDnQ = kDnKs / 4;
static_assert(kRank % kDnOb == 0 && kDnQ == 128);
constexpr size_t kPartSlice = static_cast<size_t>(kMaxWindow) * kRank;   // floats of one run's partials

template <int NC>
__global__ void __launch_bounds__(256) down_e4_kernel(const Read a, int ncap, const float* p1, float* part) {
    // x rows, then (after a barrier) the quarters' sums: NC KiB either way
    __shared__ __align__(16) uint8_t sm[NC * kDnKs * 2];
    __shared__ float sr[NC];
    static_assert(4 * kDnOb * 4 == kDnKs * 2);
    auto xs = reinterpret_cast<uint16_t(*)[kDnKs]>(sm);
    auto red = reinterpret_cast<float(*)[NC][kDnOb]>(sm);
    const int slice = blockIdx.x % kDnSlices, ob = blockIdx.x / kDnSlices, k0 = slice * kDnKs, cs = k0 / kHidden;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = warp & 1, q = warp >> 1;
    const int ot = ob * (kDnOb / 32) + h;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(a.m.down);
    const uint8_t* wp = W + t_code(kWidth, 32 * ot, k0 + q * kDnQ) + lane * 16;
    uint4 wv[8];   // the weights do not depend on the kernel before: loaded before the PDL wait
#pragma unroll
    for (int j = 0; j < 8; ++j) wv[j] = __ldg(reinterpret_cast<const uint4*>(wp + j * 512));
    const uint32_t ex = __ldg(reinterpret_cast<const uint32_t*>(W + t_exp(kRank, kWidth, 32 * ot, (k0 + q * kDnQ) / 32) + lane * 4));
    float gain[4];
    {
        const uint2 gb = __ldg(reinterpret_cast<const uint2*>(a.m.norm + k0) + (threadIdx.x & 127));
        gain[0] = bf16f(gb.x & 0xffffu), gain[1] = bf16f(gb.x >> 16), gain[2] = bf16f(gb.y & 0xffffu), gain[3] = bf16f(gb.y >> 16);
    }
    pdl_trigger();
    pdl_wait();
    const int n = live_rows(a, ncap);
    if (threadIdx.x < n) sr[threadIdx.x] = row_scale(p1, threadIdx.x, cs);
    __syncthreads();
    for (int i = threadIdx.x; i < n * (kDnKs / 4); i += blockDim.x) {   // i % 128 == threadIdx.x % 128: its gain
        const int r = i / (kDnKs / 4), c4 = i % (kDnKs / 4);
        const float4 x4 = *reinterpret_cast<const float4*>(a.R + static_cast<size_t>(r) * kWidth + k0 + 4 * c4);
        const float sc = sr[r];
        const float xv[4] = {x4.x, x4.y, x4.z, x4.w};
        uint16_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = to_bf16(__fmul_rn(__fmul_rn(xv[e], sc), __fadd_rn(1.0f, gain[e])));
        *reinterpret_cast<uint2*>(&xs[r][4 * c4]) = make_uint2(o[0] | (uint32_t(o[1]) << 16), o[2] | (uint32_t(o[3]) << 16));
    }
    __syncthreads();
    float acc[NC];
#pragma unroll
    for (int r = 0; r < NC; ++r) acc[r] = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float w[32];
        e4_decode16x2(wv[2 * g], wv[2 * g + 1], e4_scale((ex >> (8 * g)) & 0xffu), w);
#pragma unroll
        for (int r = 0; r < NC; ++r) {
            if (r >= n) break;
            const uint4* xr = reinterpret_cast<const uint4*>(&xs[r][q * kDnQ + g * 32]);
            float s = 0.f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 xx = xr[v];
                const uint32_t xu[4] = {xx.x, xx.y, xx.z, xx.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    s = __fmaf_rn(w[8 * v + 2 * t], __uint_as_float(xu[t] << 16), s);
                    s = __fmaf_rn(w[8 * v + 2 * t + 1], __uint_as_float(xu[t] & 0xffff0000u), s);
                }
            }
            acc[r] = __fadd_rn(acc[r], s);
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < NC; ++r)
        if (r < n) red[q][r][h * 32 + lane] = acc[r];
    __syncthreads();
    for (int i = threadIdx.x; i < n * kDnOb; i += blockDim.x) {
        const int r = i / kDnOb, oo = i % kDnOb;
        const float v = __fadd_rn(__fadd_rn(__fadd_rn(red[0][r][oo], red[1][r][oo]), red[2][r][oo]), red[3][r][oo]);
        part[slice * kPartSlice + static_cast<size_t>(r) * kRank + ob * kDnOb + oo] = v;
    }
}

// lo[r][o] = silu(z / 4), z = the runs' partials added in order (f32 rows, the up kernel's input); threads r < n also
// write the row's stream scales rs and the injection weights w_out.
__global__ void __launch_bounds__(256) lo_e4_kernel(const Read a, int ncap, const float* part, const float* p1, float* lo,
                                                    float* rs) {
    pdl_trigger();
    pdl_wait();
    const int n = live_rows(a, ncap);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sc[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) sc[c] = row_scale(p1, i, c), rs[i * 4 + c] = sc[c];
        if (a.m.inject)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float u = 0.f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float* p = p1 + (static_cast<size_t>(i) * kFslices + c * kFsPer) * 5 + 1 + k;
                    float t = p[0];
                    for (int s = 1; s < kFsPer; ++s) t = __fadd_rn(t, p[s * 5]);
                    u = __fmaf_rn(sc[c], t, u);
                }
                a.w_out[i * 4 + k] = __fmul_rn(2.0f, sigm(__fmul_rn(u, 0.25f)));
            }
    }
    if (i < n * kRank) {
        float z = part[i];
        for (int s = 1; s < kDnSlices; ++s) z = __fadd_rn(z, part[s * kPartSlice + i]);
        const float v = __fmul_rn(z, 0.25f);
        lo[i] = v / (1.0f + expf(-v));
    }
}

// up + mix: a CTA takes kUpD values d and the four streams (kUpT up rows c*N + d, one per thread, its codes in
// registers), then mixes them as mix_kernel does.
constexpr int kUpD = 32, kUpT = 4 * kUpD, kUpG = kRank / 32, kUpC = kRank / 16, kUpE = gpad(kRank) / 4;
static_assert(kHidden % kUpD == 0);

template <int NC>
__global__ void __launch_bounds__(kUpT) up_e4_kernel(const Read a, int ncap, const float* lo, const float* rs) {
    __shared__ __align__(16) float sm[NC * kRank];   // lo rows, then (after a barrier) the up values
    static_assert(4 * kUpD <= kRank);
    auto ls = reinterpret_cast<float(*)[kRank]>(sm);
    auto av = reinterpret_cast<float(*)[4][kUpD]>(sm);
    const int t = threadIdx.x, c = t / kUpD, dd = t % kUpD, d0 = blockIdx.x * kUpD;
    const int row = c * kHidden + d0 + dd, lane = row % 32;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(a.m.up);
    const uint8_t* wp = W + t_code(kRank, row, 0) - (row % 32) * 16 + lane * 16;
    uint4 wv[kUpC];
#pragma unroll
    for (int j = 0; j < kUpC; ++j) wv[j] = __ldg(reinterpret_cast<const uint4*>(wp + j * 512));
    uint32_t ew[kUpE];
#pragma unroll
    for (int j = 0; j < kUpE; ++j) ew[j] = __ldg(reinterpret_cast<const uint32_t*>(W + t_exp(kWidth, kRank, row, 4 * j)));
    pdl_trigger();
    pdl_wait();
    const int n = live_rows(a, ncap);
    for (int i = t; i < n * kRank; i += kUpT) ls[i / kRank][i % kRank] = lo[i];
    __syncthreads();
    float acc[NC];
#pragma unroll
    for (int r = 0; r < NC; ++r) acc[r] = 0.f;
#pragma unroll
    for (int g = 0; g < kUpG; ++g) {
        float w[32];
        e4_decode16x2(wv[2 * g], wv[2 * g + 1], e4_scale((ew[g / 4] >> (8 * (g % 4))) & 0xffu), w);
#pragma unroll
        for (int r = 0; r < NC; ++r) {
            if (r >= n) break;
            const float4* lr = reinterpret_cast<const float4*>(&ls[r][g * 32]);
            float s = 0.f;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float4 l4 = lr[v];
                s = __fmaf_rn(w[4 * v], l4.x, s);
                s = __fmaf_rn(w[4 * v + 1], l4.y, s);
                s = __fmaf_rn(w[4 * v + 2], l4.z, s);
                s = __fmaf_rn(w[4 * v + 3], l4.w, s);
            }
            acc[r] = __fadd_rn(acc[r], s);
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < NC; ++r)
        if (r < n) av[r][c][dd] = acc[r];
    __syncthreads();
    for (int p = t; p < n * kUpD; p += kUpT) {
        const int j = p / kUpD, e = p % kUpD, d = d0 + e;
        const float* R = a.R + static_cast<size_t>(j) * kWidth;
        float m = 0.f;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            const int i = cc * kHidden + d;
            const float xn = __fmul_rn(__fmul_rn(R[i], rs[j * 4 + cc]), __fadd_rn(1.0f, bf16f(a.m.norm[i])));
            m = __fmaf_rn(sigm(av[j][cc][e]), xn, m);
        }
        m = __fmul_rn(m, 0.25f);
        const size_t o = static_cast<size_t>(j) * kHidden + d;
        if (a.mixed) a.mixed[o] = m;
        if (a.mixed_bf16) a.mixed_bf16[o] = to_bf16(m);
        if (a.mixed_f16) a.mixed_f16[o] = __half_as_ushort(__float2half_rn(m));
    }
}

// kI8 -> BF16 (exact) for the chunk path: a tiled M x K matrix into row-major BF16
__global__ void dequant_kernel(const uint8_t* p, int M, int K, uint16_t* out) {
    pdl_trigger();
    pdl_wait();   // the scratch may still be read by the read before; and the chain of waits stays transitive
    const size_t n = static_cast<size_t>(M) * K;
    for (size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; e < n; e += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(e / K), k = static_cast<int>(e % K);
        out[e] = to_bf16(__fmul_rn(e4_one(__ldg(p + t_code(K, o, k))), e4_scale(__ldg(p + t_exp(M, K, o, k / 32)))));
    }
}
__global__ void dequant_flat_kernel(const uint8_t* p, size_t n, uint16_t* out) {
    pdl_trigger();
    pdl_wait();
    for (size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; e < n; e += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[e] = to_bf16(e4_at(p, n, e));
}

// load-time conversion to WFmt::kI8: one thread per block of 32 values of a row; M = 0: the flat layout (inject),
// else the tiled one of an M x K matrix. Exponent byte: the smallest x in [1, 254] with amax <= 127 2^(x - 127).
__host__ __device__ inline int block_exp(float amax) {
    int x = 1;
    while (x < 254 && amax > ldexpf(127.0f, x - 127)) ++x;
    return x;
}
__global__ void quantize_kernel(const uint16_t* src, uint8_t* dst, size_t n, int M, int K) {
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk * 32 >= n) return;
    float w[32], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) w[i] = bf16f(src[blk * 32 + i]), amax = fmaxf(amax, fabsf(w[i]));
    const int x = block_exp(amax);
    const float inv = ldexpf(1.0f, 127 - x);
    const int o = M ? static_cast<int>(blk * 32 / K) : 0, k0 = M ? static_cast<int>(blk * 32 % K) : 0;
    for (int i = 0; i < 32; ++i) {
        const int q = max(-127, min(127, __float2int_rn(__fmul_rn(w[i], inv))));
        const uint8_t c = static_cast<uint8_t>(static_cast<int8_t>(q));
        dst[M ? t_code(K, o, k0 + i) : blk * 32 + i] = c;
    }
    dst[M ? t_exp(M, K, o, k0 / 32) : n + blk] = static_cast<uint8_t>(x);
}

template <class K, class... A>
cudaError_t launch(K kernel, int grid, int threads, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid), cfg.blockDim = dim3(threads), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// Scratch of a read of up to n rows: x (bf16 [n][width]), rs ([n][4]), z ([n][rank]), lo (bf16 [n][rank]),
// a ([n][width]).
struct Work {
    uint16_t* x16;
    float* rs;
    float* z;
    uint16_t* lo;
    float* a;
    float* p1;     // kI8 windows: [kMaxWindow][kFslices][5] (fold_kernel)
    float* part;   // kI8 windows: [kDnSlices][kMaxWindow][rank]
    float* lof;    // kI8 windows: [kMaxWindow][rank]
    uint16_t* deq; // kI8 chunks: down, up and inject as BF16
};
constexpr size_t kPartBytes = kDnSlices * kPartSlice * 4, kLofBytes = static_cast<size_t>(kMaxWindow) * kRank * 4;
constexpr size_t kDeqBytes = (2 * kE4Mat + kE4Inj) * 2;
size_t al(size_t v) { return (v + 255) & ~static_cast<size_t>(255); }
size_t work_bytes(int n) {
    const size_t N = static_cast<size_t>(n);
    return al(N * kWidth * 2) + al(N * 16) + al(N * kRank * 4) + al(N * kRank * 2) + al(N * kWidth * 4) +
           al(kP1Floats * 4) + al(kPartBytes) + al(kLofBytes) + al(kDeqBytes);
}
Work work_of(void* base, int n) {
    const size_t N = static_cast<size_t>(n);
    uint8_t* b = static_cast<uint8_t*>(base);
    auto take = [&](size_t bytes) {
        uint8_t* p = b;
        b += al(bytes);
        return p;
    };
    Work w{};
    w.x16 = reinterpret_cast<uint16_t*>(take(N * kWidth * 2));
    w.rs = reinterpret_cast<float*>(take(N * 16));
    w.z = reinterpret_cast<float*>(take(N * kRank * 4));
    w.lo = reinterpret_cast<uint16_t*>(take(N * kRank * 2));
    w.a = reinterpret_cast<float*>(take(N * kWidth * 4));
    w.p1 = reinterpret_cast<float*>(take(kP1Floats * 4));
    w.part = reinterpret_cast<float*>(take(kPartBytes));
    w.lof = reinterpret_cast<float*>(take(kLofBytes));
    w.deq = reinterpret_cast<uint16_t*>(take(kDeqBytes));
    return w;
}

int chains_for(int M, int K) {
    const int c = pk::prod_chains(pk::WFmt::bf16, M, K);
    return (K / 64) % c == 0 ? c : 1;
}

template <int NC>
cudaError_t run_e4(const Read& r, int ncap, const Work& w, cudaStream_t st, bool pdl) {
    cudaError_t e = launch(fold_kernel, ncap * kFslices, kFt, st, pdl, r, ncap, w.p1);
    if (e != cudaSuccess) return e;
    if ((e = launch(down_e4_kernel<NC>, kDnSlices * kDnBlocks, 256, st, pdl, r, ncap, static_cast<const float*>(w.p1),
                    w.part)) != cudaSuccess)
        return e;
    const int lg = (ncap * kRank + 255) / 256;
    if ((e = launch(lo_e4_kernel, lg, 256, st, pdl, r, ncap, static_cast<const float*>(w.part),
                    static_cast<const float*>(w.p1), w.lof, w.rs)) != cudaSuccess)
        return e;
    return launch(up_e4_kernel<NC>, kHidden / kUpD, kUpT, st, pdl, r, ncap, static_cast<const float*>(w.lof),
                  static_cast<const float*>(w.rs));
}

cudaError_t run(const Read& r, int ncap, void* work, cudaStream_t st, bool pdl) {
    if (ncap < 1 || !r.R || !r.nrows || !work || r.R16 || r.hc2) return cudaErrorNotSupported;
    const Work w = work_of(work, ncap);
    if (r.m.fmt == WFmt::kI8 && ncap <= kMaxWindow) {
        if (ncap <= 1) return run_e4<1>(r, ncap, w, st, pdl);
        if (ncap <= 2) return run_e4<2>(r, ncap, w, st, pdl);
        if (ncap <= 4) return run_e4<4>(r, ncap, w, st, pdl);
        if (ncap <= 8) return run_e4<8>(r, ncap, w, st, pdl);
        if (ncap <= 16) return run_e4<16>(r, ncap, w, st, pdl);
        return run_e4<32>(r, ncap, w, st, pdl);
    }
    if (r.m.fmt == WFmt::kI8) {   // prompt chunks: BF16 copies of the three matrices, then the stage-1 kernels
        Read b = r;
        uint16_t* dn = w.deq;
        uint16_t* up = dn + kE4Mat;
        uint16_t* inj = up + kE4Mat;
        const int g = 48 * 8;
        cudaError_t e = launch(dequant_kernel, g, 256, st, pdl, reinterpret_cast<const uint8_t*>(r.m.down), kRank, kWidth, dn);
        if (e != cudaSuccess) return e;
        if ((e = launch(dequant_kernel, g, 256, st, pdl, reinterpret_cast<const uint8_t*>(r.m.up), kWidth, kRank, up)) != cudaSuccess)
            return e;
        if (r.m.inject && (e = launch(dequant_flat_kernel, g, 256, st, pdl, reinterpret_cast<const uint8_t*>(r.m.inject),
                                      kE4Inj, inj)) != cudaSuccess)
            return e;
        b.m.down = dn, b.m.up = up, b.m.inject = r.m.inject ? inj : nullptr, b.m.fmt = WFmt::kBf16;
        return run(b, ncap, work, st, pdl);
    }
    cudaError_t e = launch(norm_kernel, ncap, kThreads, st, pdl, r, ncap, w.x16, w.rs);
    if (e != cudaSuccess) return e;
    pk::ProdMatrix dn{};
    dn.fmt = pk::WFmt::bf16, dn.M = kRank, dn.K = kWidth, dn.chains = chains_for(kRank, kWidth), dn.w = r.m.down;
    if ((e = pk::prod_rows(dn, pk::XFmt::x16, w.x16, kWidth, w.z, kRank, ncap, r.nrows, st, pdl)) != cudaSuccess) return e;
    const int lg = std::min((ncap * kRank + 255) / 256, 48 * 8);
    if ((e = launch(lo_kernel, lg, 256, st, pdl, r, ncap, static_cast<const float*>(w.z), w.lo)) != cudaSuccess) return e;
    pk::ProdMatrix up{};
    up.fmt = pk::WFmt::bf16, up.M = kWidth, up.K = kRank, up.chains = chains_for(kWidth, kRank), up.w = r.m.up;
    if ((e = pk::prod_rows(up, pk::XFmt::x16, w.lo, kRank, w.a, kWidth, ncap, r.nrows, st, pdl)) != cudaSuccess) return e;
    return launch(mix_kernel, ncap, kThreads, st, pdl, r, ncap, static_cast<const float*>(w.a), static_cast<const float*>(w.rs));
}

}  // namespace

size_t e4m3_scratch_bytes() { return kE4Mat * 2; }
cudaError_t convert_e4m3(Module& m, void* scratch, cudaStream_t st) {
    if (m.fmt == WFmt::kI8) return cudaSuccess;
    if (!scratch) return cudaErrorInvalidValue;
    auto one = [&](const uint16_t* buf, size_t n, int M, int K) {
        cudaError_t e = cudaMemcpyAsync(scratch, buf, n * 2, cudaMemcpyDeviceToDevice, st);
        if (e != cudaSuccess) return e;
        quantize_kernel<<<static_cast<int>((n / 32 + 255) / 256), 256, 0, st>>>(
            static_cast<const uint16_t*>(scratch), reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(buf)), n, M, K);
        return cudaGetLastError();
    };
    cudaError_t e;
    if ((e = one(m.down, kE4Mat, kRank, kWidth)) != cudaSuccess) return e;
    if ((e = one(m.up, kE4Mat, kWidth, kRank)) != cudaSuccess) return e;
    if (m.inject && (e = one(m.inject, kE4Inj, 0, 0)) != cudaSuccess) return e;
    m.fmt = WFmt::kI8;
    return cudaSuccess;
}
size_t read_bytes(const Module& m) {
    if (m.fmt == WFmt::kI8)
        return static_cast<size_t>(kWidth) * 2 + kE4Mat + static_cast<size_t>(kRank) * gpad(kWidth) + kE4Mat +
               static_cast<size_t>(kWidth) * gpad(kRank) + (m.inject ? kE4Inj + kE4Inj / 32 : 0);
    return (2 * static_cast<size_t>(kRank) * kWidth + kWidth + (m.inject ? 4ull * kWidth : 0)) * 2;
}
size_t workspace_bytes() { return work_bytes(kMaxWindow); }
cudaError_t setup() { return cudaSuccess; }
cudaError_t read(const Read& r, cudaStream_t st, bool pdl) { return run(r, kMaxRows, r.work, st, pdl); }
cudaError_t read_window(const Read& r, int ncap, cudaStream_t st, bool pdl) {
    if (ncap > kMaxWindow) return cudaErrorInvalidValue;
    return run(r, ncap, r.work, st, pdl);
}
cudaError_t read_m1(const Read& r, cudaStream_t st, bool pdl) { return run(r, kMaxRows, r.work, st, pdl); }
cudaError_t window_kernel_launch(const Read& r, int ncap, cudaStream_t st, bool pdl) { return read_window(r, ncap, st, pdl); }
size_t chunk_workspace_bytes(int ncap) { return work_bytes(ncap); }
cudaError_t read_chunk(const Read& r, int ncap, cudaStream_t st, bool pdl) { return run(r, ncap, r.work, st, pdl); }

}  // namespace fp4::hc
