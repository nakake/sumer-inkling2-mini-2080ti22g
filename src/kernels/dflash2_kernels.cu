#include "common.cuh"
#include "dflash2_kernels.cuh"
#include <climits>
#include <cmath>
#include <stdexcept>

namespace inkling {
namespace cuda {

// One CTA per row, one warp per Q8_1 block of the concatenated row (n_embd % 32 == 0: a block never straddles two
// features).
__global__ void k_concat4_q8_1(FeaturePtrs4 src, int n_embd, block_q8_1* __restrict__ out) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int nb = 4 * n_embd / 32;
    for (int b = warp; b < nb; b += nw) {
        const int c = b * 32 + lane;
        const int k = c / n_embd;
        const float v = src.p[k][static_cast<int64_t>(r) * n_embd + (c - k * n_embd)];
        quantize_q8_1_lane(v, out + static_cast<int64_t>(r) * nb + b, lane);
    }
}

void launch_concat4_q8_1(const FeaturePtrs4& src, int n_rows, int n_embd, block_q8_1* out, cudaStream_t stream) {
    if (n_rows <= 0) return;
    k_concat4_q8_1<<<n_rows, 256, 0, stream>>>(src, n_embd, out);
}

// Same order of operations as the reference (dflash2_eval.py conv): base tap 0, dynamic tap 0, base tap 1,
// dynamic tap 1. A warp covers 32 channels, one Q8_1 block of the output.
__global__ void k_dyn_conv(const float* __restrict__ in, const float* __restrict__ dyn, int dyn_stride,
                           const float* __restrict__ base, int n_embd, int group, float* __restrict__ out,
                           block_q8_1* __restrict__ out_q8) {
    const int r = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_embd) return; // n_embd % 32 == 0: whole warps return together
    const int G = n_embd / group, g = e / group;
    const float* d = dyn + static_cast<int64_t>(r) * dyn_stride;
    const float v0 = in[static_cast<int64_t>(r) * n_embd + e];
    const float v1 = r > 0 ? in[static_cast<int64_t>(r - 1) * n_embd + e] : 0.0f;
    float o = base[e] * v0;
    o = o + d[g] * v0;
    o = o + base[n_embd + e] * v1;
    o = o + d[G + g] * v1;
    out[static_cast<int64_t>(r) * n_embd + e] = o;
    if (out_q8) quantize_q8_1_lane(o, out_q8 + static_cast<int64_t>(r) * (n_embd / 32) + e / 32, threadIdx.x & 31);
}

void launch_dyn_conv(const float* in, const float* dyn, int dyn_stride, const float* base, int n_rows, int n_embd,
                     int group, float* out, block_q8_1* out_q8, cudaStream_t stream) {
    if (n_embd % 32 != 0 || group <= 0 || n_embd % group != 0) {
        throw std::runtime_error("launch_dyn_conv: n_embd must be a multiple of 32 and of the group size");
    }
    dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(n_rows));
    k_dyn_conv<<<grid, 256, 0, stream>>>(in, dyn, dyn_stride, base, n_embd, group, out, out_q8);
}

constexpr int kTop16 = 16;

__device__ __forceinline__ bool topk_before(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

// Stage 1, exact per segment: every thread keeps the top 16 of its strided elements sorted in registers (unrolled
// insertion, so the arrays stay in registers), each warp merges its 32 lists in 16 argmax rounds, and the 8 x 16
// warp candidates are ranked into the segment's top 16. Unlike launch_topk_rows (top 4 per slice), nothing that
// belongs to the row's top 16 can be dropped.
__global__ void __launch_bounds__(256) k_topk16_stage1(const float* __restrict__ logits, int64_t row_stride, int n,
                                                       float* __restrict__ cand_v, int32_t* __restrict__ cand_i) {
    const int row = blockIdx.y, seg = blockIdx.x;
    const int seg_len = (n + kTopk16Seg - 1) / kTopk16Seg;
    const int lo = seg * seg_len, hi = min(n, lo + seg_len);
    const float* x = logits + row * row_stride;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float tv[kTop16];
    int ti[kTop16];
#pragma unroll
    for (int k = 0; k < kTop16; ++k) { tv[k] = -INFINITY; ti[k] = INT_MAX; }
    for (int i = lo + tid; i < hi; i += blockDim.x) {
        float v = x[i];
        int vi = i;
        if (!(v > tv[kTop16 - 1])) continue; // indices ascend per thread, so an equal value stays behind
#pragma unroll
        for (int k = 0; k < kTop16; ++k) {
            if (v > tv[k]) {
                const float sv = tv[k];
                const int si = ti[k];
                tv[k] = v; ti[k] = vi;
                v = sv; vi = si;
            }
        }
    }
    __shared__ float s_v[8 * kTop16];
    __shared__ int s_i[8 * kTop16];
    for (int r = 0; r < kTop16; ++r) {
        float bv = tv[0];
        int bi = ti[0];
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (topk_before(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (ti[0] == bi && tv[0] == bv) { // ids are unique, so exactly one lane pops (none once all are empty)
#pragma unroll
            for (int k = 0; k + 1 < kTop16; ++k) { tv[k] = tv[k + 1]; ti[k] = ti[k + 1]; }
            tv[kTop16 - 1] = -INFINITY;
            ti[kTop16 - 1] = INT_MAX;
        }
        if (lane == 0) { s_v[warp * kTop16 + r] = bv; s_i[warp * kTop16 + r] = bi; }
    }
    // Empty entries (a segment shorter than 16) all rank alike, so the slots they would fill are cleared first.
    if (tid < kTop16) {
        cand_v[(row * kTopk16Seg + seg) * kTop16 + tid] = -INFINITY;
        cand_i[(row * kTopk16Seg + seg) * kTop16 + tid] = INT_MAX;
    }
    __syncthreads();
    const int nc = static_cast<int>(blockDim.x >> 5) * kTop16;
    if (tid < nc) {
        const float v = s_v[tid];
        const int vi = s_i[tid];
        int rank = 0;
        for (int j = 0; j < nc; ++j) rank += topk_before(s_v[j], s_i[j], v, vi);
        if (rank < kTop16 && vi != INT_MAX) {
            const int o = (row * kTopk16Seg + seg) * kTop16 + rank;
            cand_v[o] = v;
            cand_i[o] = vi;
        }
    }
}

__global__ void k_topk16_stage2(const float* __restrict__ cand_v, const int32_t* __restrict__ cand_i, int K,
                                int32_t* __restrict__ out_i, float* __restrict__ out_v) {
    constexpr int N = kTopk16Seg * kTop16;
    const int row = blockIdx.x;
    __shared__ float v[N];
    __shared__ int id[N];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        v[i] = cand_v[row * N + i];
        id[i] = cand_i[row * N + i];
    }
    __syncthreads();
    for (int t = threadIdx.x; t < N; t += blockDim.x) {
        const float x = v[t];
        const int xi = id[t];
        int r = 0;
        for (int j = 0; j < N && r < K; ++j) r += topk_before(v[j], id[j], x, xi);
        if (r < K) {
            out_i[row * K + r] = xi;
            out_v[row * K + r] = x;
        }
    }
}

void launch_topk16_rows(const float* logits, int64_t row_stride, int n_rows, int n, int K, float* cand_v,
                        int32_t* cand_i, int32_t* out_i, float* out_v, cudaStream_t stream) {
    if (K < 1 || K > kTop16 || n < K) throw std::runtime_error("launch_topk16_rows: need 1 <= K <= 16 and n >= K");
    if (n_rows <= 0) return;
    dim3 g1(kTopk16Seg, static_cast<unsigned int>(n_rows));
    k_topk16_stage1<<<g1, 256, 0, stream>>>(logits, row_stride, n, cand_v, cand_i);
    k_topk16_stage2<<<n_rows, 256, 0, stream>>>(cand_v, cand_i, K, out_i, out_v);
}

// One warp per candidate.
__global__ void k_selector_scores(const half* __restrict__ pred, const half* __restrict__ succ, const float* __restrict__ hp,
                                  int R, const int32_t* __restrict__ prev, const int32_t* __restrict__ cand_i,
                                  const float* __restrict__ cand_v, int K, float* __restrict__ scores) {
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (k >= K) return;
    const half* p = pred + static_cast<int64_t>(*prev) * R;
    const half* s = succ + static_cast<int64_t>(cand_i[k]) * R;
    float acc = 0.0f;
    for (int r = lane; r < R; r += 32) acc += __half2float(p[r]) * hp[r] * __half2float(s[r]);
    acc = warp_reduce_sum(acc);
    if (lane == 0) scores[k] = cand_v[k] + acc;
}

void launch_selector_scores(const half* pred, const half* succ, const float* hp, int R, const int32_t* prev,
                            const int32_t* cand_i, const float* cand_v, int K, float* scores, cudaStream_t stream) {
    if (K < 1 || K > 32 || R % 32 != 0) throw std::runtime_error("launch_selector_scores: need K <= 32 and R % 32 == 0");
    k_selector_scores<<<1, 32 * K, 0, stream>>>(pred, succ, hp, R, prev, cand_i, cand_v, K, scores);
}

} // namespace cuda
} // namespace inkling
