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

// E4M3 value of a positive scale code: the engine decodes weight = ue4m3_half_to_f32(code) * c_kvalues_fp4[nib], and
// c_kvalues_fp4 is 2 * E2M1, so the effective scale on E2M1 levels is twice the halved decode.
__device__ __forceinline__ float e4m3_scale(int code) { return 2.0f * ue4m3_half_to_f32(static_cast<uint32_t>(code)); }

// Round-to-nearest E2M1 magnitude index of a = |x| / scale (ties to the larger level, saturating at 6.0).
__device__ __forceinline__ int e2m1_index(float a) {
    return (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f);
}

static __constant__ float c_e2m1_levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// One thread per 16-weight sub-block s of a row. A sub-block lies inside one Q8_0 block, so its 16 weights are
// int8 * one F16 scale. SoA_NVFP4 (weights.cpp / repack.cu k_repack_nvfp4_to_soa, read by k_gemv_soa_nvfp4): scale byte
// s of the row's d_row_bytes, and qs bytes [8 s, 8 s + 8) where byte j holds weight j (low nibble) and j + 8 (high).
__global__ void k_quantize_soa_q8_0_to_nvfp4(const int8_t* __restrict__ src_qs, const half* __restrict__ src_d,
                                             int64_t src_qs_row_bytes, int64_t src_d_row_elems, uint8_t* __restrict__ dst_qs,
                                             uint8_t* __restrict__ dst_d, int64_t dst_qs_row_bytes, int64_t dst_d_row_bytes,
                                             int64_t n_rows, int n_sub) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_rows * n_sub) return;
    const int64_t row = t / n_sub;
    const int s = static_cast<int>(t - row * n_sub);
    const int4 q4 = __ldg(reinterpret_cast<const int4*>(src_qs + row * src_qs_row_bytes + s * 16));
    const int8_t* q = reinterpret_cast<const int8_t*>(&q4);
    const float d = __half2float(src_d[row * src_d_row_elems + (s >> 1)]);
    float x[16];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        x[j] = static_cast<float>(q[j]) * d;
        amax = fmaxf(amax, fabsf(x[j]));
    }
    int best = 0;
    if (amax > 0.0f) {
        // Nearest code in 0..0x7E to amax / 6 (values increase with the code): lower bound, then the closer neighbour.
        const float v = amax / 6.0f;
        int lo = 0, hi = 0x7F;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (e4m3_scale(mid) < v) lo = mid + 1;
            else hi = mid;
        }
        const int i = min(max(lo, 1), 0x7E);
        const int c0 = (v - e4m3_scale(i - 1) <= e4m3_scale(i) - v) ? i - 1 : i;
        float best_err = INFINITY;
        const int deltas[5] = {0, -1, 1, -2, 2};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int code = min(max(c0 + deltas[k], 1), 0x7E);
            const float sc = e4m3_scale(code);
            float err = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float a = fabsf(x[j]);
                const float e = c_e2m1_levels[e2m1_index(a / sc)] * sc - a;
                err += e * e;
            }
            if (err < best_err) { best_err = err; best = code; }
        }
    }
    uint32_t lo_w = 0, hi_w = 0;
    if (best != 0) {
        const float sc = e4m3_scale(best);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = e2m1_index(fabsf(x[j]) / sc);
            const uint32_t nib = static_cast<uint32_t>(idx) | ((x[j] < 0.0f && idx > 0) ? 8u : 0u);
            const int byte = j & 7;
            const uint32_t sh = static_cast<uint32_t>((byte & 3) * 8 + (j >= 8 ? 4 : 0));
            if (byte < 4) lo_w |= nib << sh;
            else hi_w |= nib << sh;
        }
    }
    *reinterpret_cast<uint2*>(dst_qs + row * dst_qs_row_bytes + s * 8) = make_uint2(lo_w, hi_w);
    dst_d[row * dst_d_row_bytes + s] = static_cast<uint8_t>(best);
}

void launch_quantize_soa_q8_0_to_nvfp4(const PackedWeight& src, const PackedWeight& dst, cudaStream_t stream) {
    if (src.type != QuantType::SOA_Q8_0 || dst.type != QuantType::SOA_NVFP4 || src.K != dst.K || src.K % 64 != 0 ||
        dst.M > src.M || src.E != 1 || dst.E != 1) {
        throw std::runtime_error("launch_quantize_soa_q8_0_to_nvfp4: need SoA_Q8_0 -> SoA_NVFP4, same K % 64 == 0, dst.M <= src.M");
    }
    if (dst.M <= 0) return;
    // Row padding of both strides stays zero (never read, but deterministic).
    CUDA_CHECK(cudaMemsetAsync(dst.qs, 0, static_cast<size_t>(dst.qs_row_bytes) * dst.M, stream));
    CUDA_CHECK(cudaMemsetAsync(dst.scales, 0, static_cast<size_t>(dst.d_row_bytes) * dst.M, stream));
    const int n_sub = static_cast<int>(src.K / 16);
    const int64_t n = dst.M * n_sub;
    const int threads = 256;
    k_quantize_soa_q8_0_to_nvfp4<<<static_cast<unsigned int>((n + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const int8_t*>(src.qs), reinterpret_cast<const half*>(src.scales), src.qs_row_bytes,
        src.d_row_bytes / 2, reinterpret_cast<uint8_t*>(dst.qs), reinterpret_cast<uint8_t*>(dst.scales), dst.qs_row_bytes,
        dst.d_row_bytes, dst.M, n_sub);
    CUDA_CHECK(cudaGetLastError());
}

// One CTA per slot, one half-warp per candidate. Each half-warp walks the 16-byte chunks c = lane, lane + 16, ... with
// k_gemv_soa_q8_0's expression (TPR = 16) and reduces with subwarp_reduce_sum<16>, so a rescored value equals that
// row's value in the full Q8_0 head pass.
constexpr int kRescoreThreads = 16 * kTop16;

__global__ void __launch_bounds__(kRescoreThreads) k_rescore_soa_q8_0_topk(
        const int8_t* __restrict__ lm_qs, const half* __restrict__ lm_d, int64_t qs_row_bytes, int64_t d_row_elems,
        int64_t M, int n_embd, const block_q8_1* __restrict__ x, int32_t* __restrict__ top_i, float* __restrict__ top_v,
        int K) {
    __shared__ float s_v[kTop16];
    __shared__ int s_i[kTop16];
    const int slot = blockIdx.x;
    const int k = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int nb = n_embd >> 5;
    const block_q8_1* xs = x + static_cast<int64_t>(slot) * nb;
    const int id = k < K ? top_i[slot * K + k] : -1;
    const bool valid = id >= 0 && id < M;
    float acc = 0.0f;
    if (valid) {
        const int4* rq = reinterpret_cast<const int4*>(lm_qs + static_cast<int64_t>(id) * qs_row_bytes);
        const half* rd = lm_d + static_cast<int64_t>(id) * d_row_elems;
        for (int c = lane; c < (n_embd >> 4); c += 16) {
            const int4 w = __ldg(rq + c);
            const float dw = __half2float(rd[c >> 1]);
            const int* xp = reinterpret_cast<const int*>(xs[c >> 1].qs + (c & 1) * 16);
            int sm = dp4a(w.x, xp[0], 0);
            sm = dp4a(w.y, xp[1], sm);
            sm = dp4a(w.z, xp[2], sm);
            sm = dp4a(w.w, xp[3], sm);
            acc += dw * __low2float(xs[c >> 1].ds) * static_cast<float>(sm);
        }
    }
    const float v = subwarp_reduce_sum<16>(acc); // every lane of the CTA takes part (full-mask shuffles)
    if (lane == 0 && k < K) {
        s_v[k] = valid ? v : -INFINITY;
        s_i[k] = id;
    }
    __syncthreads();
    if (threadIdx.x < K) {
        const int t = threadIdx.x;
        const float tv = s_v[t];
        const int ti = s_i[t];
        int r = 0;
        // (duplicate ids only for out-of-range ones: those keep their slot order)
        for (int j = 0; j < K; ++j) r += topk_before(s_v[j], s_i[j], tv, ti) || (j < t && s_v[j] == tv && s_i[j] == ti);
        top_v[slot * K + r] = tv;
        top_i[slot * K + r] = ti;
    }
}

void launch_rescore_soa_q8_0_topk(const PackedWeight& lm, const block_q8_1* x, int32_t* top_i, float* top_v, int n_rows,
                                  int K, cudaStream_t stream) {
    if (lm.type != QuantType::SOA_Q8_0 || lm.K % 32 != 0 || K < 1 || K > kTop16) {
        throw std::runtime_error("launch_rescore_soa_q8_0_topk: need an SoA_Q8_0 head with K % 32 == 0 and 1 <= K <= 16");
    }
    if (n_rows <= 0) return;
    k_rescore_soa_q8_0_topk<<<n_rows, kRescoreThreads, 0, stream>>>(
        reinterpret_cast<const int8_t*>(lm.qs), reinterpret_cast<const half*>(lm.scales), lm.qs_row_bytes,
        lm.d_row_bytes / 2, lm.M, static_cast<int>(lm.K), x, top_i, top_v, K);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cuda
} // namespace inkling
