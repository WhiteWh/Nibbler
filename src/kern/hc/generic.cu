// generic.cu - the hyper-connection reads for model geometries other than Qwen4's (src/model/geometry.h), built in
// place of hc.cu, window.cu, chunk.cu and e4m3.cu, which are cut for 48 CTAs, rank 256 and hidden 2048. Plain kernels
// around the engine's own products (src/kern/prod): a norm kernel per row (the fold or embedding stored back into R,
// the four stream scales, x = R scale gain as BF16 rows, the injection weights), the down product, lo = silu(z / 4),
// the up product, and a mix kernel per row. The arithmetic is the reference's (tools/ref, spec 01 4.4-4.5); the
// order of the sums is fixed per row and never depends on the number of rows, so read, read_window and read_chunk
// give a row the same bits. Stage 1 (BF16 weights) only: convert_e4m3, R16 and hc2 are refused.
#include "src/kern/hc/device.cuh"
#include "src/kern/hc/hc.h"
#include "src/kern/prod/prod.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace fp4::hc {
namespace {

using namespace fp4::kdev;
namespace pk = fp4::kern;

constexpr float kEps = 1e-6f;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t to_bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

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
        if (a.m.inject)
#pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = __fmaf_rn(bf16f(a.m.inject[static_cast<size_t>(k) * kWidth + i]), xn, u[k]);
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
};
size_t al(size_t v) { return (v + 255) & ~static_cast<size_t>(255); }
size_t work_bytes(int n) {
    const size_t N = static_cast<size_t>(n);
    return al(N * kWidth * 2) + al(N * 16) + al(N * kRank * 4) + al(N * kRank * 2) + al(N * kWidth * 4);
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
    return w;
}

int chains_for(int M, int K) {
    const int c = pk::prod_chains(pk::WFmt::bf16, M, K);
    return (K / 64) % c == 0 ? c : 1;
}

cudaError_t run(const Read& r, int ncap, void* work, cudaStream_t st, bool pdl) {
    if (ncap < 1 || !r.R || !r.nrows || !work || r.R16 || r.hc2 || r.m.fmt != WFmt::kBf16) return cudaErrorNotSupported;
    const Work w = work_of(work, ncap);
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

size_t e4m3_scratch_bytes() { return 0; }
cudaError_t convert_e4m3(Module&, void*, cudaStream_t) { return cudaErrorNotSupported; }
size_t read_bytes(const Module& m) {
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
