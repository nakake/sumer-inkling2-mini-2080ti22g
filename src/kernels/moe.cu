#include "common.cuh"
#include "kernels.cuh"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace inkling {
namespace cuda {

// ============================================================================
// 1. Fused MoE Router + Sigmoid + Bias + Top-K + Unbiased Renorm + Scale
//    In Inkling 2: n_expert = 128, n_embd = 2304, top_k = 8 (or arbitrary!)
//    1 block (256 threads = 8 warps) per token handles all n_expert logits
//    using 16 experts per warp (or loop), then warp/block Top-K!
// ============================================================================
template <typename W_T>
__global__ void k_moe_router_topk(
        const W_T* __restrict__ gate_inp, // [n_expert, n_embd]
        const float* __restrict__ exp_probs_b,
        const float* __restrict__ x_f32,    // [B, n_embd]
        int32_t* __restrict__ topk_ids,     // [B, top_k]
        float* __restrict__ topk_weights,   // [B, top_k]
        int n_embd, int n_expert, int top_k, float weights_scale) {
    const int64_t b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const float* xr = x_f32 + b * n_embd;

    extern __shared__ float smem[];
    float* s_probs = smem;               // [n_expert]
    float* s_scores = smem + n_expert;   // [n_expert]

    // Each warp computes 1 expert per step across n_expert!
    // Wait: with 8 warps and 128 experts, 16 iterations/warp -> 16 * 8 = 128 experts!
    // Let's make sure x stays in L1 across iterations!
    for (int e = warp; e < n_expert; e += nwarps) {
        const W_T* wr = gate_inp + static_cast<int64_t>(e) * n_embd;
        float dot = 0.0f;
        for (int k = lane; k < n_embd; k += 32) {
            float wv;
            if constexpr (std::is_same_v<W_T, float>) wv = wr[k];
            else wv = __half2float(wr[k]);
            dot += wv * xr[k];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-dot));
            s_probs[e] = p;
            s_scores[e] = exp_probs_b ? (p + exp_probs_b[e]) : p;
        }
    }
    __syncthreads();

    // Warp 0 performs exact iterative Top-K (handles arbitrary n_expert and top_k <= 32 cleanly!)
    if (warp == 0) {
        float picked_probs[32];
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_s = -1e38f;
            int best_e = 0;
            for (int e = lane; e < n_expert; e += 32) {
                float sc = s_scores[e];
                if (sc > best_s || (sc == best_s && e < best_e)) {
                    best_s = sc;
                    best_e = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xffffffff, best_s, off);
                int oe = __shfl_xor_sync(0xffffffff, best_e, off);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            if (lane == 0) {
                s_scores[best_e] = -1e38f; // mask out
                topk_ids[b * top_k + k] = best_e;
                float p = s_probs[best_e];
                picked_probs[k] = p;
                w_sum += p;
            }
        }
        if (lane == 0) {
            const float inv = weights_scale / (w_sum + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                topk_weights[b * top_k + k] = picked_probs[k] * inv;
            }
        }
    }
}

template <typename W_T>
__global__ void k_moe_router_logits_f4(
        const W_T* __restrict__ gate_inp, // [n_expert, n_embd]
        const float* __restrict__ exp_probs_b,
        const float* __restrict__ x_f32,    // [B, n_embd]
        float* __restrict__ out_probs,      // [B, n_expert]
        float* __restrict__ out_scores,     // [B, n_expert]
        int n_embd, int n_expert) {
    const int e = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int K4 = n_embd >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + b * n_embd);
    float dot = 0.0f;
    if constexpr (std::is_same_v<W_T, float>) {
        const float4* w4 = reinterpret_cast<const float4*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const float4 wv = w4[c];
            const float4 xv = x4[c];
            dot += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        const uint2* w2 = reinterpret_cast<const uint2*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const uint2 wr = w2[c];
            const float2 wlo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
            const float2 whi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
            const float4 xv = x4[c];
            dot += wlo.x * xv.x + wlo.y * xv.y + whi.x * xv.z + whi.y * xv.w;
        }
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_part[8];
    if (lane == 0) s_part[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? s_part[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-tot));
            int64_t idx = b * n_expert + e;
            out_probs[idx] = p;
            out_scores[idx] = exp_probs_b ? (p + exp_probs_b[e]) : p;
        }
    }
}

// Router logits + top-k in one launch: one CTA per (expert, token) as in k_moe_router_logits_f4, and the
// last CTA of each token (atomic ticket) runs the exact iterative top-k of k_moe_topk_select.
template <typename W_T>
__global__ void __launch_bounds__(128) k_moe_router_topk_fused(
        const W_T* __restrict__ gate_inp,
        const float* __restrict__ exp_probs_b,
        const float* __restrict__ x_f32,
        float* __restrict__ probs,      // [B, n_expert]
        float* __restrict__ scores,     // [B, n_expert]
        unsigned int* __restrict__ counters, // [B]
        int32_t* __restrict__ topk_ids,
        float* __restrict__ topk_weights,
        int n_embd, int n_expert, int top_k, float weights_scale) {
    const int e = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = n_embd >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + b * n_embd);
    float dot = 0.0f;
    if constexpr (std::is_same_v<W_T, float>) {
        const float4* w4 = reinterpret_cast<const float4*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const float4 wv = w4[c];
            const float4 xv = x4[c];
            dot += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        const uint2* w2 = reinterpret_cast<const uint2*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const uint2 wr = w2[c];
            const float2 wlo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
            const float2 whi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
            const float4 xv = x4[c];
            dot += wlo.x * xv.x + wlo.y * xv.y + whi.x * xv.z + whi.y * xv.w;
        }
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_part[4];
    __shared__ bool s_last;
    if (lane == 0) s_part[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        const float p = 1.0f / (1.0f + expf(-tot));
        probs[b * n_expert + e] = p;
        scores[b * n_expert + e] = exp_probs_b ? (p + exp_probs_b[e]) : p;
        __threadfence();
        const unsigned int ticket = atomicAdd(&counters[b], 1u);
        s_last = (ticket == static_cast<unsigned int>(n_expert - 1));
        if (s_last) counters[b] = 0u;
    }
    __syncthreads();
    if (!s_last || warp != 0) return;
    __threadfence();

    const float* pb = probs + b * n_expert;
    const float* sb = scores + b * n_expert;
    // Scores live in registers (n_expert <= 32 * 8): lane owns experts lane, lane+32, ...
    constexpr int MAXE = 8;
    float sc[MAXE];
#pragma unroll
    for (int i = 0; i < MAXE; ++i) {
        const int ee = lane + 32 * i;
        sc[i] = (ee < n_expert) ? __ldcg(sb + ee) : -1e38f;
    }
    float picked = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_s = -1e38f;
        int best_e = 0;
#pragma unroll
        for (int i = 0; i < MAXE; ++i) {
            const int ee = lane + 32 * i;
            if (ee < n_expert && (sc[i] > best_s || (sc[i] == best_s && ee < best_e))) { best_s = sc[i]; best_e = ee; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffff, best_s, off);
            const int oe = __shfl_xor_sync(0xffffffff, best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) { best_s = os; best_e = oe; }
        }
#pragma unroll
        for (int i = 0; i < MAXE; ++i) {
            if (lane + 32 * i == best_e) sc[i] = -1e38f;
        }
        const float p = __ldcg(pb + best_e);
        if (lane == k) picked = p;
        if (lane == 0) topk_ids[b * top_k + k] = best_e;
        w_sum += p;
    }
    const float inv = weights_scale / (w_sum + 1e-20f);
    if (lane < top_k) topk_weights[b * top_k + lane] = picked * inv;
}

// k_moe_router_topk_fused for 2 <= B <= BM tokens with one CTA per expert: each gate_inp chunk is loaded once
// and dotted with every token, token b keeping its own accumulator in the one-token order. One ticket per CTA
// on counters[0]; the last CTA runs the same warp top-k per token, its 4 warps taking tokens warp, warp + 4, ...
template <typename W_T, int BM>
__global__ void __launch_bounds__(128) k_moe_router_topk_fused_multi(
        const W_T* __restrict__ gate_inp,
        const float* __restrict__ exp_probs_b,
        const float* __restrict__ x_f32,
        float* __restrict__ probs,      // [B, n_expert]
        float* __restrict__ scores,     // [B, n_expert]
        unsigned int* __restrict__ counters, // [1] used
        int32_t* __restrict__ topk_ids,
        float* __restrict__ topk_weights,
        int n_embd, int n_expert, int top_k, float weights_scale, int B) {
    const int e = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = n_embd >> 2;

    float dot[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) dot[b] = 0.0f;
    if constexpr (std::is_same_v<W_T, float>) {
        const float4* w4 = reinterpret_cast<const float4*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const float4 wv = w4[c];
#pragma unroll
            for (int b = 0; b < BM; ++b) {
                if (b < B) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(b) * n_embd)[c];
                    dot[b] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        const uint2* w2 = reinterpret_cast<const uint2*>(gate_inp + static_cast<int64_t>(e) * n_embd);
        for (int c = tid; c < K4; c += blockDim.x) {
            const uint2 wr = w2[c];
            const float2 wlo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
            const float2 whi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
#pragma unroll
            for (int b = 0; b < BM; ++b) {
                if (b < B) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(b) * n_embd)[c];
                    dot[b] += wlo.x * xv.x + wlo.y * xv.y + whi.x * xv.z + whi.y * xv.w;
                }
            }
        }
    }
    __shared__ float s_part[BM][4];
    __shared__ bool s_last;
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b < B) {
            const float d = warp_reduce_sum(dot[b]);
            if (lane == 0) s_part[b][warp] = d;
        }
    }
    __syncthreads();
    if (tid < B) {
        const int64_t b = tid;
        const float tot = s_part[b][0] + s_part[b][1] + s_part[b][2] + s_part[b][3];
        const float p = 1.0f / (1.0f + expf(-tot));
        probs[b * n_expert + e] = p;
        scores[b * n_expert + e] = exp_probs_b ? (p + exp_probs_b[e]) : p;
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned int ticket = atomicAdd(&counters[0], 1u);
        s_last = (ticket == static_cast<unsigned int>(n_expert - 1));
        if (s_last) counters[0] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    for (int64_t b = warp; b < B; b += 4) {
        const float* pb = probs + b * n_expert;
        const float* sb = scores + b * n_expert;
        constexpr int MAXE = 8;
        float sc[MAXE];
#pragma unroll
        for (int i = 0; i < MAXE; ++i) {
            const int ee = lane + 32 * i;
            sc[i] = (ee < n_expert) ? __ldcg(sb + ee) : -1e38f;
        }
        float picked = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_s = -1e38f;
            int best_e = 0;
#pragma unroll
            for (int i = 0; i < MAXE; ++i) {
                const int ee = lane + 32 * i;
                if (ee < n_expert && (sc[i] > best_s || (sc[i] == best_s && ee < best_e))) { best_s = sc[i]; best_e = ee; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffff, best_s, off);
                const int oe = __shfl_xor_sync(0xffffffff, best_e, off);
                if (os > best_s || (os == best_s && oe < best_e)) { best_s = os; best_e = oe; }
            }
#pragma unroll
            for (int i = 0; i < MAXE; ++i) {
                if (lane + 32 * i == best_e) sc[i] = -1e38f;
            }
            const float p = __ldcg(pb + best_e);
            if (lane == k) picked = p;
            if (lane == 0) topk_ids[b * top_k + k] = best_e;
            w_sum += p;
        }
        const float inv = weights_scale / (w_sum + 1e-20f);
        if (lane < top_k) topk_weights[b * top_k + lane] = picked * inv;
    }
}

__global__ void k_moe_topk_select(
        const float* __restrict__ probs,
        const float* __restrict__ scores_in,
        int32_t* __restrict__ topk_ids,
        float* __restrict__ topk_weights,
        int n_expert, int top_k, float weights_scale) {
    const int64_t b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float s_scores[];
    const float* pb = probs + b * n_expert;
    const float* sb = scores_in + b * n_expert;
    for (int e = tid; e < n_expert; e += blockDim.x) s_scores[e] = sb[e];
    __syncthreads();

    if (warp == 0) {
        float picked_probs[32];
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_s = -1e38f;
            int best_e = 0;
            for (int e = lane; e < n_expert; e += 32) {
                float sc = s_scores[e];
                if (sc > best_s || (sc == best_s && e < best_e)) {
                    best_s = sc;
                    best_e = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xffffffff, best_s, off);
                int oe = __shfl_xor_sync(0xffffffff, best_e, off);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            if (lane == 0) {
                s_scores[best_e] = -1e38f;
                topk_ids[b * top_k + k] = best_e;
                float p = pb[best_e];
                picked_probs[k] = p;
                w_sum += p;
            }
        }
        if (lane == 0) {
            const float inv = weights_scale / (w_sum + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                topk_weights[b * top_k + k] = picked_probs[k] * inv;
            }
        }
    }
}

// logits -> probs = sigmoid(logits) in place, scores = probs + bias (same expressions as the fused router).
__global__ void k_router_sigmoid_bias(float* __restrict__ probs, float* __restrict__ scores,
                                      const float* __restrict__ exp_probs_b, int n_expert, int64_t n) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const float p = 1.0f / (1.0f + expf(-probs[i]));
    probs[i] = p;
    scores[i] = exp_probs_b ? (p + exp_probs_b[i % n_expert]) : p;
}

void launch_moe_router_topk(
        const PackedWeight& gate_inp,
        const float* exp_probs_b,
        const float* x_f32,
        int32_t* topk_ids,
        float* topk_weights,
        int n_embd, int n_expert, int top_k, int64_t B,
        float weights_scale, cudaStream_t stream,
        float* scratch_router, unsigned int* counters, const PrefillGemm& gemm) {
    if (gemm.usable(B) && scratch_router != nullptr && n_expert <= 1024 && top_k <= 32 &&
        gemm.scratch_bytes >= static_cast<size_t>(n_expert) * n_embd * sizeof(float) &&
        (gate_inp.type == QuantType::F32 || gate_inp.type == QuantType::F16)) {
        // Prefill: router logits for all tokens as one SGEMM, then sigmoid + bias and the exact top-k select.
        float* probs = scratch_router;
        float* scores = scratch_router + B * n_expert;
        const float* W = widen_weight_f32(gate_inp.data, gate_inp.type == QuantType::F16,
                                          static_cast<int64_t>(n_expert) * n_embd, reinterpret_cast<float*>(gemm.scratch), stream);
        const float one = 1.0f, zero = 0.0f;
        cublasSgemm(gemm.handle, CUBLAS_OP_T, CUBLAS_OP_N, n_expert, static_cast<int>(B), n_embd,
                    &one, W, n_embd, x_f32, n_embd, &zero, probs, n_expert);
        const int64_t n = B * n_expert;
        k_router_sigmoid_bias<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(probs, scores, exp_probs_b, n_expert, n);
        k_moe_topk_select<<<static_cast<unsigned int>(B), 128, static_cast<size_t>(n_expert) * sizeof(float), stream>>>(
            probs, scores, topk_ids, topk_weights, n_expert, top_k, weights_scale);
        return;
    }
    if (scratch_router != nullptr && counters != nullptr && (n_embd % 4 == 0) && n_expert <= 256 && top_k <= 32 &&
        (gate_inp.type == QuantType::F32 || gate_inp.type == QuantType::F16)) {
        float* probs = scratch_router;
        float* scores = scratch_router + B * n_expert;
        if (B >= 2 && B <= 16) {
            const int nb = static_cast<int>(B);
            const unsigned int ge = static_cast<unsigned int>(n_expert);
#define INK_ROUTER_MULTI(WT, BM) k_moe_router_topk_fused_multi<WT, BM><<<ge, 128, 0, stream>>>( \
                reinterpret_cast<const WT*>(gate_inp.data), exp_probs_b, x_f32, probs, scores, counters, \
                topk_ids, topk_weights, n_embd, n_expert, top_k, weights_scale, nb)
            if (gate_inp.type == QuantType::F32) {
                if (nb <= 4) INK_ROUTER_MULTI(float, 4);
                else if (nb <= 8) INK_ROUTER_MULTI(float, 8);
                else INK_ROUTER_MULTI(float, 16);
            } else {
                if (nb <= 4) INK_ROUTER_MULTI(half, 4);
                else if (nb <= 8) INK_ROUTER_MULTI(half, 8);
                else INK_ROUTER_MULTI(half, 16);
            }
#undef INK_ROUTER_MULTI
            return;
        }
        dim3 grid(static_cast<unsigned int>(n_expert), static_cast<unsigned int>(B));
        if (gate_inp.type == QuantType::F32) {
            k_moe_router_topk_fused<float><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const float*>(gate_inp.data), exp_probs_b, x_f32, probs, scores, counters,
                topk_ids, topk_weights, n_embd, n_expert, top_k, weights_scale);
        } else {
            k_moe_router_topk_fused<half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const half*>(gate_inp.data), exp_probs_b, x_f32, probs, scores, counters,
                topk_ids, topk_weights, n_embd, n_expert, top_k, weights_scale);
        }
        return;
    }
    if (scratch_router != nullptr && (n_embd % 4 == 0)) {
        float* probs = scratch_router;
        float* scores = scratch_router + B * n_expert;
        dim3 grid(static_cast<unsigned int>(n_expert), static_cast<unsigned int>(B));
        if (gate_inp.type == QuantType::F32) {
            k_moe_router_logits_f4<float><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const float*>(gate_inp.data), exp_probs_b, x_f32, probs, scores, n_embd, n_expert);
        } else if (gate_inp.type == QuantType::F16) {
            k_moe_router_logits_f4<half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const half*>(gate_inp.data), exp_probs_b, x_f32, probs, scores, n_embd, n_expert);
        } else {
            throw std::runtime_error("MoE router gate_inp must be F32 or F16");
        }
        k_moe_topk_select<<<static_cast<unsigned int>(B), 128, static_cast<size_t>(n_expert) * sizeof(float), stream>>>(
            probs, scores, topk_ids, topk_weights, n_expert, top_k, weights_scale);
        return;
    }

    const size_t smem = static_cast<size_t>(2 * n_expert) * sizeof(float);
    if (gate_inp.type == QuantType::F32) {
        k_moe_router_topk<float><<<static_cast<unsigned int>(B), 512, smem, stream>>>(
            reinterpret_cast<const float*>(gate_inp.data), exp_probs_b, x_f32,
            topk_ids, topk_weights, n_embd, n_expert, top_k, weights_scale);
    } else if (gate_inp.type == QuantType::F16) {
        k_moe_router_topk<half><<<static_cast<unsigned int>(B), 512, smem, stream>>>(
            reinterpret_cast<const half*>(gate_inp.data), exp_probs_b, x_f32,
            topk_ids, topk_weights, n_embd, n_expert, top_k, weights_scale);
    } else {
        throw std::runtime_error("MoE router gate_inp must be F32 or F16");
    }
}

// ============================================================================
// 2. Ultra-Fused B=1 MoE Gate+Up+SITU -> Q8_1
//    For each active expert slot e_slot (blockIdx.y) and 32 output rows (blockIdx.x):
//    256 threads (8 warps) compute 32 paired (gate, up) outputs using 8 threads/row-pair!
//    Shared memory holds x_q8_1 (only ~2.6 KB for K=2304) AND the 32 SITU float outputs,
//    then warp 0 immediately quantizes those 32 outputs directly to block_q8_1!
//    Zero F32 global memory intermediate!
// ============================================================================
__device__ __forceinline__ float eval_situ(float gate, float up, float beta, float linear_beta) {
    const float act = tanhf(gate * (1.0f / beta)) * beta * (1.0f / (1.0f + expf(-gate)));
    const float lin = (linear_beta > 0.0f) ? (tanhf(up * (1.0f / linear_beta)) * linear_beta) : up;
    return act * lin;
}

// NVFP4 / Q8_0 per-chunk dot products shared by the B=1 and dedup kernels so both evaluate the exact same
// expression per (row, block) in the same order (verify batches must stay bitwise equal to B=1 decode).
struct Fp4Blk { int2 v0, v1, v2, v3; float s_lo, s_hi; };
__device__ __forceinline__ Fp4Blk fp4_decode(const int4 w, const uint16_t d2) {
    Fp4Blk r;
    r.v0 = get_int_from_table_16(w.x, c_kvalues_fp4);
    r.v1 = get_int_from_table_16(w.y, c_kvalues_fp4);
    r.v2 = get_int_from_table_16(w.z, c_kvalues_fp4);
    r.v3 = get_int_from_table_16(w.w, c_kvalues_fp4);
    r.s_lo = ue4m3_half_to_f32(d2 & 0xFFu);
    r.s_hi = ue4m3_half_to_f32(d2 >> 8);
    return r;
}
__device__ __forceinline__ float fp4_dot(const Fp4Blk& w, const int4 x0, const int4 x1) {
    int s0 = dp4a(w.v0.x, x0.x, 0); s0 = dp4a(w.v1.x, x0.y, s0); s0 = dp4a(w.v0.y, x0.z, s0); s0 = dp4a(w.v1.y, x0.w, s0);
    int s1 = dp4a(w.v2.x, x1.x, 0); s1 = dp4a(w.v3.x, x1.y, s1); s1 = dp4a(w.v2.y, x1.z, s1); s1 = dp4a(w.v3.y, x1.w, s1);
    return w.s_lo * static_cast<float>(s0) + w.s_hi * static_cast<float>(s1);
}
__device__ __forceinline__ int q8_dot16(const int4 w, const int4 x) {
    return dp4a(w.x, x.x, dp4a(w.y, x.y, dp4a(w.z, x.z, dp4a(w.w, x.w, 0))));
}

// Activations restaged as SoA (int8 qs[K] + float d[K/32]) so each lane's 16-byte chunk is one conflict-free
// LDS.128; the 36-byte block_q8_1 stride made lanes of a quarter-warp collide on banks.
__device__ __forceinline__ void stage_q8_1_soa(const block_q8_1* __restrict__ x, int8_t* s_qs, float* s_d, int nb) {
    for (int i = threadIdx.x; i < nb * 8; i += blockDim.x) {
        reinterpret_cast<int*>(s_qs)[i] = reinterpret_cast<const int*>(x[i >> 3].qs)[i & 7];
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) s_d[i] = __low2float(x[i].ds);
}

__host__ __device__ inline size_t gu_stage_bytes(int n_embd) {
    return static_cast<size_t>(n_embd) + align_up(static_cast<size_t>(n_embd / 32) * sizeof(float), 16);
}

__host__ __device__ inline size_t down_dedup_stage_bytes(int n_ff) {
    return align_up(static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * sizeof(float), 16);
}

// TPR threads per (gate, up) row pair, NT / TPR row pairs per CTA (a multiple of 32: one Q8_1 output block
// per 32 rows). TPR=8 / NT=256: 72 NVFP4 blocks = 9 exact iterations per lane and <= 64 registers, so four
// CTAs (32 warps) stay resident per SM instead of one 512-thread CTA.
template <int QUANT_MODE, int TPR, int NT> // QUANT_MODE 0 = SOA_NVFP4, 1 = SOA_Q8_0
__global__ void __launch_bounds__(NT) k_moe_gate_up_situ_q8_1_decode(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const float* __restrict__ exp_scales,
        const block_q8_1* __restrict__ x_q8,
        const int32_t* __restrict__ topk_ids,
        block_q8_1* __restrict__ out_q8, // [top_k, n_ff / 32]
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff,
        float beta, float linear_beta,
        float* __restrict__ situ_f32,        // [n_tokens, top_k, n_ff], only when RPC < 32
        unsigned int* __restrict__ counters) { // [n_tokens, top_k, n_ff/32], only when RPC < 32
    constexpr int RPC = NT / TPR;
    static_assert(RPC % 32 == 0 || 32 % RPC == 0, "row pairs per CTA must tile Q8_1 blocks");
    const int e_slot = blockIdx.y;
    const int tid = threadIdx.x;
    // blockIdx.z = token (verify batches); every token runs exactly the B=1 math (batch-invariant).
    const int top_k_n = gridDim.y;
    topk_ids += blockIdx.z * top_k_n;
    x_q8 += static_cast<int64_t>(blockIdx.z) * (n_embd / 32);
    out_q8 += static_cast<int64_t>(blockIdx.z) * top_k_n * ((n_ff + 31) / 32);

    const int e_id = topk_ids[e_slot];
    const float exp_s = exp_scales ? exp_scales[e_id] : 1.0f;

    const int nb_in = n_embd / 32;
    extern __shared__ int4 smem_gu[];
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_gu);
    float* s_dx = reinterpret_cast<float*>(s_qs + n_embd);
    float* s_y = reinterpret_cast<float*>(reinterpret_cast<char*>(smem_gu) + gu_stage_bytes(n_embd));
    const int row_local = tid / TPR;
    const int k_lane = tid % TPR;
    const int row_g = blockIdx.x * RPC + row_local;
    const int row_u = row_g + n_ff;
    const bool active = row_g < n_ff;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if constexpr (QUANT_MODE == 0) {
        const uint8_t* qs_base = reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
        const uint8_t* d_base  = reinterpret_cast<const uint8_t*>(w_d)  + static_cast<int64_t>(e_id) * d_slice_bytes;
        const int4* g_qs = reinterpret_cast<const int4*>(qs_base + row_g * qs_row_bytes);
        const int4* u_qs = reinterpret_cast<const int4*>(qs_base + row_u * qs_row_bytes);
        const uint16_t* g_d2 = reinterpret_cast<const uint16_t*>(d_base + row_g * d_row_bytes);
        const uint16_t* u_d2 = reinterpret_cast<const uint16_t*>(d_base + row_u * d_row_bytes);
        // Software-pipelined: the first weight chunk is requested before the x staging barrier and every
        // iteration requests the next chunk before computing, so two chunks per lane are in flight.
        int blk = k_lane;
        int4 wg = make_int4(0, 0, 0, 0), wu = wg;
        uint16_t dg2 = 0, du2 = 0;
        if (active && blk < nb_in) {
            wg = __ldg(g_qs + blk); wu = __ldg(u_qs + blk); dg2 = __ldg(g_d2 + blk); du2 = __ldg(u_d2 + blk);
        }
        stage_q8_1_soa(x_q8, s_qs, s_dx, nb_in);
        __syncthreads();
        if (active) {
            for (; blk < nb_in; blk += TPR) {
                const int nxt = blk + TPR;
                int4 wg_n = wg, wu_n = wu;
                uint16_t dg_n = 0, du_n = 0;
                if (nxt < nb_in) {
                    wg_n = __ldg(g_qs + nxt); wu_n = __ldg(u_qs + nxt); dg_n = __ldg(g_d2 + nxt); du_n = __ldg(u_d2 + nxt);
                }
                const int4 x0 = *reinterpret_cast<const int4*>(s_qs + blk * 32);
                const int4 x1 = *reinterpret_cast<const int4*>(s_qs + blk * 32 + 16);
                const float dx = s_dx[blk];
                acc_g += dx * fp4_dot(fp4_decode(wg, dg2), x0, x1);
                acc_u += dx * fp4_dot(fp4_decode(wu, du2), x0, x1);
                wg = wg_n; wu = wu_n; dg2 = dg_n; du2 = du_n;
            }
        }
    } else {
        stage_q8_1_soa(x_q8, s_qs, s_dx, nb_in);
        __syncthreads();
        if (active) {
            const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
            const half* d_base    = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes);
            const int d_row_elems = static_cast<int>(d_row_bytes / 2);
            const int4* g_qs = reinterpret_cast<const int4*>(qs_base + row_g * qs_row_bytes);
            const int4* u_qs = reinterpret_cast<const int4*>(qs_base + row_u * qs_row_bytes);
            const half* g_d  = d_base + row_g * d_row_elems;
            const half* u_d  = d_base + row_u * d_row_elems;
            const int n_chunks = n_embd / 16;
            for (int ch = k_lane; ch < n_chunks; ch += TPR) {
                const int blk = ch >> 1;
                const int4 wg = __ldg(g_qs + ch);
                const int4 wu = __ldg(u_qs + ch);
                const int4 xv = *reinterpret_cast<const int4*>(s_qs + ch * 16);
                const float dx = s_dx[blk];
                acc_g += (__half2float(g_d[blk]) * dx) * static_cast<float>(q8_dot16(wg, xv));
                acc_u += (__half2float(u_d[blk]) * dx) * static_cast<float>(q8_dot16(wu, xv));
            }
        }
    }
    acc_g = subwarp_reduce_sum<TPR>(acc_g) * exp_s;
    acc_u = subwarp_reduce_sum<TPR>(acc_u) * exp_s;
    const float yv = (row_g < n_ff) ? eval_situ(acc_g, acc_u, beta, linear_beta) : 0.0f;
    const int nb_out = (n_ff + 31) / 32;
    if constexpr (RPC >= 32) {
        if (k_lane == 0) s_y[row_local] = yv;
        __syncthreads();
        const int warp = tid >> 5;
        if (warp < RPC / 32) {
            const int bo = blockIdx.x * (RPC / 32) + warp;
            if (bo < nb_out) quantize_q8_1_lane(s_y[tid], out_q8 + e_slot * nb_out + bo, tid & 31);
        }
    } else {
        // Sub-block CTAs (finer work units balance the 68 SMs): publish the SITU values, and the last of the
        // 32 / RPC CTAs sharing a Q8_1 block (atomic ticket) quantizes the 32 values exactly as above.
        const int64_t srow = static_cast<int64_t>(blockIdx.z) * top_k_n + e_slot;
        if (k_lane == 0 && row_g < n_ff) situ_f32[srow * n_ff + row_g] = yv;
        __threadfence();
        __syncthreads();
        __shared__ bool s_last;
        const int bo = (blockIdx.x * RPC) / 32;
        if (tid == 0) {
            unsigned int* c = counters + srow * nb_out + bo;
            const unsigned int ticket = atomicAdd(c, 1u);
            s_last = (ticket == static_cast<unsigned int>(32 / RPC - 1));
            if (s_last) *c = 0u;
        }
        __syncthreads();
        if (s_last && tid < 32) {
            __threadfence();
            const int r = bo * 32 + tid;
            const float v = (r < n_ff) ? __ldcg(situ_f32 + srow * n_ff + r) : 0.0f;
            quantize_q8_1_lane(v, out_q8 + e_slot * nb_out + bo, tid);
        }
    }
}

// ============================================================================
// 3. Ultra-Fused B=1 MoE Down + Weighted Reduction + Post-Conv + Residual Add
//    For TOP_K <= 8: 1 warp (32 threads) computes 1 output row across ALL active experts simultaneously!
//    (expert_slot = lane / 4, k_lane = lane % 4; 4 threads/expert = 64-byte coalesced reads!)
//    Then warp-wide reduction -> ffn_post_conv (update state) -> + ffn_inp -> dst_out!
// ============================================================================
template <int QUANT_MODE, int CTA_WARPS>
__global__ void k_moe_down_reduce_conv_add_decode(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const float* __restrict__ exp_scales,
        const block_q8_1* __restrict__ moe_q8, // [top_k, nb_in]
        const int32_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        const float* __restrict__ post_conv_w,
        float* __restrict__ post_conv_state,
        const float* __restrict__ ffn_inp,
        float* __restrict__ dst_out,
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff, int top_k, int n_conv, float conv_scale) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * CTA_WARPS + warp;

    const int nb_in = (n_ff + 31) / 32;
    extern __shared__ char smem_dn[];
    block_q8_1* s_x = reinterpret_cast<block_q8_1*>(smem_dn);

    // Load all top_k * nb_in blocks into shared memory (~8 * 36 * 36 = 10.4 KB!)
    const int total_ints = (top_k * nb_in * sizeof(block_q8_1)) / 4;
    const int32_t* xs32 = reinterpret_cast<const int32_t*>(moe_q8);
    int32_t* xd32 = reinterpret_cast<int32_t*>(s_x);
    for (int i = tid; i < total_ints; i += blockDim.x) xd32[i] = xs32[i];
    __syncthreads();

    if (row >= n_embd) return;

    float sum_all_experts = 0.0f;

    // Handle top_k in chunks of 8 (or exact 1 iteration when top_k <= 8!)
    for (int k_base = 0; k_base < top_k; k_base += 8) {
        const int e_slot = k_base + (lane >> 2);
        const int k_lane = lane & 3;
        float acc = 0.0f;

        if (e_slot < top_k) {
            const int e_id = topk_ids[e_slot];
            const float ew = topk_weights[e_slot] * (exp_scales ? exp_scales[e_id] : 1.0f);
            const block_q8_1* bx_base = s_x + e_slot * nb_in;

            if constexpr (QUANT_MODE == 0) {
                // SOA_NVFP4
                const uint8_t* qs_base = reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
                const uint8_t* d_base  = reinterpret_cast<const uint8_t*>(w_d)  + static_cast<int64_t>(e_id) * d_slice_bytes;
                const int4* r_qs = reinterpret_cast<const int4*>(qs_base + row * qs_row_bytes);
                const uint16_t* r_d2 = reinterpret_cast<const uint16_t*>(d_base + row * d_row_bytes);

                for (int blk = k_lane; blk < nb_in; blk += 4) {
                    const int4 w = r_qs[blk];
                    const uint16_t d2 = r_d2[blk];
                    const block_q8_1& bx = bx_base[blk];
                    const int* u = reinterpret_cast<const int*>(bx.qs);
                    const int2 v0 = get_int_from_table_16(w.x, c_kvalues_fp4);
                    const int2 v1 = get_int_from_table_16(w.y, c_kvalues_fp4);
                    const int2 v2 = get_int_from_table_16(w.z, c_kvalues_fp4);
                    const int2 v3 = get_int_from_table_16(w.w, c_kvalues_fp4);
                    int s0 = dp4a(v0.x, u[0], 0); s0 = dp4a(v1.x, u[1], s0); s0 = dp4a(v0.y, u[2], s0); s0 = dp4a(v1.y, u[3], s0);
                    int s1 = dp4a(v2.x, u[4], 0); s1 = dp4a(v3.x, u[5], s1); s1 = dp4a(v2.y, u[6], s1); s1 = dp4a(v3.y, u[7], s1);
                    acc += __low2float(bx.ds) * (ue4m3_half_to_f32(d2 & 0xFFu) * static_cast<float>(s0) +
                                                 ue4m3_half_to_f32(d2 >> 8)     * static_cast<float>(s1));
                }
            } else {
                // SOA_Q8_0
                const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
                const half* d_base    = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes);
                const int d_row_elems = static_cast<int>(d_row_bytes / 2);
                const int4* r_qs = reinterpret_cast<const int4*>(qs_base + row * qs_row_bytes);
                const half* r_d  = d_base + row * d_row_elems;
                const int n_chunks = n_ff / 16;

                for (int ch = k_lane; ch < n_chunks; ch += 4) {
                    const int blk = ch >> 1;
                    const int hb = ch & 1;
                    const int4 w = r_qs[ch];
                    const block_q8_1& bx = bx_base[blk];
                    const int* xv = reinterpret_cast<const int*>(bx.qs) + hb * 4;
                    int sumi = dp4a(w.x, xv[0], dp4a(w.y, xv[1], dp4a(w.z, xv[2], dp4a(w.w, xv[3], 0))));
                    acc += (__half2float(r_d[blk]) * __low2float(bx.ds)) * static_cast<float>(sumi);
                }
            }
            acc *= ew;
        }
        sum_all_experts += warp_reduce_sum(acc);
    }

    if (lane == 0) {
        // Inline ffn_post_conv + residual add!
        const int n_past = n_conv - 1;
        const float* cw = post_conv_w + row * n_conv;
        float* st = post_conv_state + row * n_past;
        float conv_sum = 0.0f;
        for (int j = 0; j < n_past; ++j) {
            conv_sum += st[j] * cw[j];
        }
        conv_sum += sum_all_experts * cw[n_past];
        for (int j = 0; j < n_past - 1; ++j) st[j] = st[j + 1];
        if (n_past > 0) st[n_past - 1] = sum_all_experts;

        const float ffn_out = (sum_all_experts + conv_sum) * conv_scale;
        dst_out[row] = ffn_inp[row] + ffn_out;
    }
}

// 2-stage L2-resident MoE Down:
//   Stage A: k_moe_down_per_expert (1 expert per CTA.y, 16 threads/row, 1.3KB smem -> max occupancy & 256B coalesced)
//   Stage B: k_moe_weighted_reduce_conv_add (reads 72KB from L2, sums weighted experts + post_conv + residual add)
template <int QUANT_MODE, int ROWS_PER_CTA>
__global__ void k_moe_down_per_expert(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const block_q8_1* __restrict__ moe_q8, // [top_k, nb_in]
        const int32_t* __restrict__ topk_ids,
        float* __restrict__ exp_out,           // [top_k, n_embd]
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff) {
    const int e_slot = blockIdx.y;
    const int e_id = topk_ids[e_slot];
    const int tid = threadIdx.x;
    const int nb_in = (n_ff + 31) / 32;

    extern __shared__ char smem_exp[];
    block_q8_1* s_x = reinterpret_cast<block_q8_1*>(smem_exp);
    const int32_t* xs32 = reinterpret_cast<const int32_t*>(moe_q8 + e_slot * nb_in);
    int32_t* xd32 = reinterpret_cast<int32_t*>(s_x);
    const int n_ints = (nb_in * sizeof(block_q8_1)) / 4;
    for (int i = tid; i < n_ints; i += blockDim.x) xd32[i] = xs32[i];
    __syncthreads();

    const int row_local = tid >> 4; // 0..ROWS_PER_CTA-1
    const int k_lane = tid & 15;    // 0..15
    const int row = blockIdx.x * ROWS_PER_CTA + row_local;
    if (row >= n_embd) return;

    float acc = 0.0f;
    if constexpr (QUANT_MODE == 0) {
        const uint8_t* qs_base = reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
        const uint8_t* d_base  = reinterpret_cast<const uint8_t*>(w_d)  + static_cast<int64_t>(e_id) * d_slice_bytes;
        const int4* r_qs = reinterpret_cast<const int4*>(qs_base + row * qs_row_bytes);
        const uint16_t* r_d2 = reinterpret_cast<const uint16_t*>(d_base + row * d_row_bytes);

        for (int blk = k_lane; blk < nb_in; blk += 16) {
            const int4 w = r_qs[blk];
            const uint16_t d2 = r_d2[blk];
            const block_q8_1& bx = s_x[blk];
            const int* u = reinterpret_cast<const int*>(bx.qs);
            const int2 v0 = get_int_from_table_16(w.x, c_kvalues_fp4);
            const int2 v1 = get_int_from_table_16(w.y, c_kvalues_fp4);
            const int2 v2 = get_int_from_table_16(w.z, c_kvalues_fp4);
            const int2 v3 = get_int_from_table_16(w.w, c_kvalues_fp4);
            int s0 = dp4a(v0.x, u[0], 0); s0 = dp4a(v1.x, u[1], s0); s0 = dp4a(v0.y, u[2], s0); s0 = dp4a(v1.y, u[3], s0);
            int s1 = dp4a(v2.x, u[4], 0); s1 = dp4a(v3.x, u[5], s1); s1 = dp4a(v2.y, u[6], s1); s1 = dp4a(v3.y, u[7], s1);
            acc += __low2float(bx.ds) * (ue4m3_half_to_f32(d2 & 0xFFu) * static_cast<float>(s0) +
                                         ue4m3_half_to_f32(d2 >> 8)     * static_cast<float>(s1));
        }
    } else {
        const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
        const half* d_base    = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes);
        const int d_row_elems = static_cast<int>(d_row_bytes / 2);
        const int4* r_qs = reinterpret_cast<const int4*>(qs_base + row * qs_row_bytes);
        const half* r_d  = d_base + row * d_row_elems;
        const int n_chunks = n_ff / 16;

        for (int ch = k_lane; ch < n_chunks; ch += 16) {
            const int blk = ch >> 1;
            const int hb = ch & 1;
            const int4 w = r_qs[ch];
            const block_q8_1& bx = s_x[blk];
            const int* xv = reinterpret_cast<const int*>(bx.qs) + hb * 4;
            int sumi = dp4a(w.x, xv[0], dp4a(w.y, xv[1], dp4a(w.z, xv[2], dp4a(w.w, xv[3], 0))));
            acc += (__half2float(r_d[blk]) * __low2float(bx.ds)) * static_cast<float>(sumi);
        }
    }
    acc = subwarp_reduce_sum<16>(acc);
    if (k_lane == 0) {
        exp_out[static_cast<int64_t>(e_slot) * n_embd + row] = acc;
    }
}

// Multi-sequence form of the down epilogue: token tt steps the post-conv state of its own sequence once, with the
// arithmetic of the single-token epilogue (so each token is bitwise equal to a one-sequence decode). Tokens are
// independent here (distinct slots, distinct dst rows), so the caller spreads them over its idle threads: this
// thread handles tt = tt0, tt0 + tt_step, ...
__device__ __forceinline__ void moe_conv_epilogue_slots(
        int r, int tt0, int tt_step, int n_tokens, int top_k, int n_embd, int n_conv, float conv_scale,
        const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights, const float* __restrict__ exp_scales,
        const float* exp_out, const float* __restrict__ post_conv_w, float* __restrict__ post_conv_state,
        const float* __restrict__ ffn_inp, float* __restrict__ dst_out, const int32_t* __restrict__ seq_slots,
        int64_t seq_stride) {
    const int n_past = n_conv - 1;
    const float* cw = post_conv_w + r * n_conv;
    for (int tt = tt0; tt < n_tokens; tt += tt_step) {
        float sum_all = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int sl = tt * top_k + k;
            const int eid = topk_ids[sl];
            const float ew = topk_weights[sl] * (exp_scales ? exp_scales[eid] : 1.0f);
            sum_all += ew * __ldcg(exp_out + static_cast<int64_t>(sl) * n_embd + r);
        }
        float* st = post_conv_state + seq_slots[tt] * seq_stride + r * n_past;
        float conv_sum = 0.0f;
        for (int j = 0; j < n_past; ++j) conv_sum += st[j] * cw[j];
        conv_sum += sum_all * cw[n_past];
        for (int j = 0; j < n_past - 1; ++j) st[j] = st[j + 1];
        if (n_past > 0) st[n_past - 1] = sum_all;
        dst_out[static_cast<int64_t>(tt) * n_embd + r] = ffn_inp[static_cast<int64_t>(tt) * n_embd + r] + (sum_all + conv_sum) * conv_scale;
    }
}

// Down projection per (row tile, expert slot, token) + ticketed epilogue: the last CTA of a row tile
// (after all top_k * n_tokens contributions landed) does the weighted expert sum, the ffn post-conv over
// tokens in order and the residual add for its rows. Replaces the separate k_moe_weighted_reduce_conv_add.
template <int QUANT_MODE, int TPR, int RW, bool SLOTS = false>
__global__ void __launch_bounds__(TPR * RW) k_moe_down_fused_tok(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const float* __restrict__ exp_scales,
        const block_q8_1* __restrict__ moe_q8,   // [n_tokens, top_k, nb_in]
        const int32_t* __restrict__ topk_ids,    // [n_tokens, top_k]
        const float* __restrict__ topk_weights,  // [n_tokens, top_k]
        float* __restrict__ exp_out,             // [n_tokens, top_k, n_embd]
        unsigned int* __restrict__ counters,     // [gridDim.x]
        const float* __restrict__ post_conv_w,
        float* __restrict__ post_conv_state,
        const float* __restrict__ ffn_inp,       // [n_tokens, n_embd]
        float* __restrict__ dst_out,             // [n_tokens, n_embd]
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff, int n_conv, float conv_scale,
        float* __restrict__ hist_rec,             // [n_tokens, n_embd] recorded conv inputs, optional
        const int32_t* __restrict__ seq_slots, int64_t seq_stride) {
    const int e_slot = blockIdx.y;
    const int t = blockIdx.z;
    const int top_k = gridDim.y;
    const int n_tokens = gridDim.z;
    const int tid = threadIdx.x;
    const int nb_in = n_ff / 32;
    const int slot = t * top_k + e_slot;
    const int e_id = topk_ids[slot];

    __shared__ __align__(16) int8_t s_qs[2048];
    __shared__ float s_dx[64];
    __shared__ bool s_last;
    const block_q8_1* x = moe_q8 + static_cast<int64_t>(slot) * nb_in;

    const int rl = tid / TPR;
    const int kl = tid % TPR;
    const int row = blockIdx.x * RW + rl;
    const bool active = row < n_embd;
    float acc = 0.0f;
    if constexpr (QUANT_MODE == 0) {
        const int4* rq = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes + row * qs_row_bytes);
        const uint16_t* rd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes + row * d_row_bytes);
        // First weight chunk requested before the staging barrier, then one chunk ahead (see gate_up).
        int blk = kl;
        int4 w = make_int4(0, 0, 0, 0);
        uint16_t d2 = 0;
        if (active && blk < nb_in) { w = __ldg(rq + blk); d2 = __ldg(rd + blk); }
        stage_q8_1_soa(x, s_qs, s_dx, nb_in);
        __syncthreads();
        if (active) {
            for (; blk < nb_in; blk += TPR) {
                const int nxt = blk + TPR;
                int4 w_n = w;
                uint16_t d_n = 0;
                if (nxt < nb_in) { w_n = __ldg(rq + nxt); d_n = __ldg(rd + nxt); }
                const int4 x0 = *reinterpret_cast<const int4*>(s_qs + blk * 32);
                const int4 x1 = *reinterpret_cast<const int4*>(s_qs + blk * 32 + 16);
                acc += s_dx[blk] * fp4_dot(fp4_decode(w, d2), x0, x1);
                w = w_n; d2 = d_n;
            }
        }
    } else {
        stage_q8_1_soa(x, s_qs, s_dx, nb_in);
        __syncthreads();
        if (active) {
            const int4* rq = reinterpret_cast<const int4*>(reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes + row * qs_row_bytes);
            const half* rd = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes + row * d_row_bytes);
            for (int ch = kl; ch < nb_in * 2; ch += TPR) {
                const int4 w = __ldg(rq + ch);
                const int4 xv = *reinterpret_cast<const int4*>(s_qs + ch * 16);
                acc += (__half2float(rd[ch >> 1]) * s_dx[ch >> 1]) * static_cast<float>(q8_dot16(w, xv));
            }
        }
    }
    acc = subwarp_reduce_sum<TPR>(acc);
    if (kl == 0 && row < n_embd) exp_out[static_cast<int64_t>(slot) * n_embd + row] = acc;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int ticket = atomicAdd(&counters[blockIdx.x], 1u);
        s_last = (ticket == static_cast<unsigned int>(top_k * n_tokens - 1));
        if (s_last) counters[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if constexpr (SLOTS) {
        const int r = blockIdx.x * RW + tid % RW;
        if (r < n_embd) {
            moe_conv_epilogue_slots(r, tid / RW, TPR, n_tokens, top_k, n_embd, n_conv, conv_scale, topk_ids, topk_weights,
                                    exp_scales, exp_out, post_conv_w, post_conv_state, ffn_inp, dst_out, seq_slots, seq_stride);
        }
    } else if (tid < RW) {
        const int r = blockIdx.x * RW + tid;
        if (r < n_embd) {
            // Without a conv state (packed prefill) only the reduced rows go to hist_rec; the caller runs the
            // post-conv of each sequence.
            const bool conv = post_conv_state != nullptr;
            const int n_past = conv ? n_conv - 1 : 0;
            float hist[7];
            for (int j = 0; j < n_past; ++j) hist[j] = post_conv_state[r * n_past + j];
            const float* cw = post_conv_w + r * n_conv;
            for (int tt = 0; tt < n_tokens; ++tt) {
                float sum_all = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int sl = tt * top_k + k;
                    const int eid = topk_ids[sl];
                    const float ew = topk_weights[sl] * (exp_scales ? exp_scales[eid] : 1.0f);
                    sum_all += ew * __ldcg(exp_out + static_cast<int64_t>(sl) * n_embd + r);
                }
                if (hist_rec) hist_rec[static_cast<int64_t>(tt) * n_embd + r] = sum_all;
                if (!conv) continue;
                float conv_sum = 0.0f;
                for (int j = 0; j < n_past; ++j) conv_sum += hist[j] * cw[j];
                conv_sum += sum_all * cw[n_past];
                for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
                if (n_past > 0) hist[n_past - 1] = sum_all;
                dst_out[static_cast<int64_t>(tt) * n_embd + r] = ffn_inp[static_cast<int64_t>(tt) * n_embd + r] + (sum_all + conv_sum) * conv_scale;
            }
            for (int j = 0; j < n_past; ++j) post_conv_state[r * n_past + j] = hist[j];
        }
    }
}

__global__ void k_moe_weighted_reduce_conv_add(
        const float* __restrict__ exp_out,
        const float* __restrict__ exp_scales,
        const int32_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        const float* __restrict__ post_conv_w,
        float* __restrict__ post_conv_state,
        const float* __restrict__ ffn_inp,
        float* __restrict__ dst_out,
        int n_embd, int top_k, int n_conv, float conv_scale) {
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;

    float sum_all = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e_id = topk_ids[k];
        const float ew = topk_weights[k] * (exp_scales ? exp_scales[e_id] : 1.0f);
        sum_all += ew * exp_out[static_cast<int64_t>(k) * n_embd + col];
    }

    const int n_past = n_conv - 1;
    const float* cw = post_conv_w + col * n_conv;
    float* st = post_conv_state + col * n_past;
    float conv_sum = 0.0f;
    for (int j = 0; j < n_past; ++j) conv_sum += st[j] * cw[j];
    conv_sum += sum_all * cw[n_past];
    for (int j = 0; j < n_past - 1; ++j) st[j] = st[j + 1];
    if (n_past > 0) st[n_past - 1] = sum_all;

    dst_out[col] = ffn_inp[col] + (sum_all + conv_sum) * conv_scale;
}

static void launch_gate_up_b1(const PackedWeight& gu, const block_q8_1* x_q8_1, const int32_t* topk_ids,
                              block_q8_1* out_q8, int n_embd, int n_ff, int top_k, int64_t n_tokens,
                              float situ_beta, float situ_linear_beta, cudaStream_t stream,
                              float* situ_f32, unsigned int* counters);

void launch_moe_ffn_fused_decode(
        const PackedWeight& gate_up_exps,
        const PackedWeight& down_exps,
        const PackedWeight& gate_exps_sep,
        const PackedWeight& up_exps_sep,
        const block_q8_1* x_q8_1,
        const int32_t* topk_ids,
        const float* topk_weights,
        const float* post_conv_w,
        float* post_conv_state,
        const float* ffn_inp,
        float* dst_out,
        block_q8_1* scratch_moe_q8_1,
        float* scratch_moe_f32,
        int n_embd, int n_ff, int top_k, int n_conv,
        float situ_beta, float situ_linear_beta,
        cudaStream_t stream) {
    const int nb_ff = (n_ff + 31) / 32;
    const bool gu_fast = (gate_up_exps.type == QuantType::SOA_NVFP4 || gate_up_exps.type == QuantType::SOA_Q8_0) &&
                         ((n_embd % 32) == 0) && ((n_ff % 32) == 0);
    const bool dn_fast = (down_exps.type == QuantType::SOA_NVFP4 || down_exps.type == QuantType::SOA_Q8_0) &&
                         ((n_ff % 32) == 0);

    if (gu_fast && dn_fast) {
        if (gu_stage_bytes(n_embd) + 64 * sizeof(float) <= 44000) {
            launch_gate_up_b1(gate_up_exps, x_q8_1, topk_ids, scratch_moe_q8_1, n_embd, n_ff, top_k, 1,
                              situ_beta, situ_linear_beta, stream, nullptr, nullptr);

            const float conv_scale = rsqrtf(static_cast<float>(n_conv + 1));
            const size_t smem_exp = static_cast<size_t>(nb_ff) * sizeof(block_q8_1);
            if (scratch_moe_f32 != nullptr && smem_exp <= 44000) {
                constexpr int ROWS_PER_CTA = 8;
                dim3 grid_dn(static_cast<unsigned int>((n_embd + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                             static_cast<unsigned int>(top_k));
                if (down_exps.type == QuantType::SOA_NVFP4) {
                    k_moe_down_per_expert<0, ROWS_PER_CTA><<<grid_dn, ROWS_PER_CTA * 16, smem_exp, stream>>>(
                        down_exps.qs, down_exps.scales, scratch_moe_q8_1, topk_ids, scratch_moe_f32,
                        down_exps.qs_slice_bytes, down_exps.d_slice_bytes,
                        down_exps.qs_row_bytes, down_exps.d_row_bytes,
                        n_embd, n_ff);
                } else {
                    k_moe_down_per_expert<1, ROWS_PER_CTA><<<grid_dn, ROWS_PER_CTA * 16, smem_exp, stream>>>(
                        down_exps.qs, down_exps.scales, scratch_moe_q8_1, topk_ids, scratch_moe_f32,
                        down_exps.qs_slice_bytes, down_exps.d_slice_bytes,
                        down_exps.qs_row_bytes, down_exps.d_row_bytes,
                        n_embd, n_ff);
                }
                int grid_red = (n_embd + 255) / 256;
                k_moe_weighted_reduce_conv_add<<<grid_red, 256, 0, stream>>>(
                    scratch_moe_f32, down_exps.expert_scales, topk_ids, topk_weights,
                    post_conv_w, post_conv_state, ffn_inp, dst_out,
                    n_embd, top_k, n_conv, conv_scale);
                return;
            }

            const size_t smem_dn = static_cast<size_t>(top_k * nb_ff) * sizeof(block_q8_1);
            if (smem_dn <= 44000) {
                constexpr int CTA_WARPS = 4;
                int grid_dn = (n_embd + CTA_WARPS - 1) / CTA_WARPS;
                if (down_exps.type == QuantType::SOA_NVFP4) {
                    k_moe_down_reduce_conv_add_decode<0, CTA_WARPS><<<grid_dn, CTA_WARPS * 32, smem_dn, stream>>>(
                        down_exps.qs, down_exps.scales, down_exps.expert_scales,
                        scratch_moe_q8_1, topk_ids, topk_weights,
                        post_conv_w, post_conv_state, ffn_inp, dst_out,
                        down_exps.qs_slice_bytes, down_exps.d_slice_bytes,
                        down_exps.qs_row_bytes, down_exps.d_row_bytes,
                        n_embd, n_ff, top_k, n_conv, conv_scale);
                } else {
                    k_moe_down_reduce_conv_add_decode<1, CTA_WARPS><<<grid_dn, CTA_WARPS * 32, smem_dn, stream>>>(
                        down_exps.qs, down_exps.scales, down_exps.expert_scales,
                        scratch_moe_q8_1, topk_ids, topk_weights,
                        post_conv_w, post_conv_state, ffn_inp, dst_out,
                        down_exps.qs_slice_bytes, down_exps.d_slice_bytes,
                        down_exps.qs_row_bytes, down_exps.d_row_bytes,
                        n_embd, n_ff, top_k, n_conv, conv_scale);
                }
                return;
            }
        }
    }

    // Fallback to generic batch path for arbitrary quants / modified sizes
    launch_moe_ffn_batch(gate_up_exps, down_exps, gate_exps_sep, up_exps_sep,
                         nullptr, x_q8_1, topk_ids, topk_weights,
                         post_conv_w, post_conv_state, ffn_inp, dst_out,
                         scratch_moe_f32, scratch_moe_q8_1,
                         n_embd, n_ff, top_k, 1, n_conv, situ_beta, situ_linear_beta, stream);
}

// ---------------------------------------------------------------------------------------------------
// Expert-deduplicated variant for 2..32 tokens (verify, packed prefill, multi-sequence decode): one CTA per
// (row tile, route entry) loads each weight chunk once and applies it to every token of that entry. The per-token
// arithmetic is copied verbatim from k_moe_gate_up_situ_q8_1_decode / k_moe_down_fused_tok, so results stay
// bit-identical to B=1 decode while the expert bytes drop to the union of the batch's experts.
// Route table layout (int32): [0] = n_entries, then for u < n_entries: expert id at 1+u, token count at
// 1+TBL_U+u, and slot list (t*top_k+k) at 1+2*TBL_U+u*TBL_T.
//
// A token list per expert would need up to 32 staged activations per CTA, which starves occupancy (one sequence's
// 5..8 tokens staged together measured a 1.1 ms step at B = 4 -> 5). Instead every expert's tokens are cut into
// entries of at most G (TBL_U = kGroupMaxE, TBL_T = G), so the dedup kernels stage G activations; an expert with
// more than G tokens is simply read once per entry. Entries are ordered by expert id and token order
// (deterministic, no atomics in the table itself), and the per-token arithmetic is the dedup kernels' unchanged.
constexpr int kGroupMaxE = 256;

template <int G>
__global__ void __launch_bounds__(256) k_moe_route_groups(const int32_t* __restrict__ topk_ids, int n_slots, int n_expert,
                                                          int32_t* __restrict__ table) {
    __shared__ int s_ids[kGroupMaxE];
    __shared__ int s_cnt[kGroupMaxE];
    __shared__ int s_base[kGroupMaxE];
    const int tid = threadIdx.x;
    if (tid < n_slots) s_ids[tid] = topk_ids[tid];
    for (int e = tid; e < n_expert; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    if (tid < n_slots) atomicAdd(&s_cnt[s_ids[tid]], 1);
    __syncthreads();
    if (tid < 32) {
        // warp prefix sum of per-expert entry counts
        int carry = 0;
        for (int e0 = 0; e0 < n_expert; e0 += 32) {
            const int e = e0 + tid;
            const int c = e < n_expert ? (s_cnt[e] + G - 1) / G : 0;
            int incl = c;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffff, incl, o);
                if (tid >= o) incl += v;
            }
            if (e < n_expert) s_base[e] = carry + incl - c;
            carry += __shfl_sync(0xffffffff, incl, 31);
        }
        if (tid == 0) table[0] = carry;
    }
    __syncthreads();
    if (tid < n_slots) {
        const int e = s_ids[tid];
        int rank = 0;
        for (int s = 0; s < tid; ++s) rank += s_ids[s] == e;
        const int u = s_base[e] + rank / G;
        const int j = rank % G;
        if (j == 0) {
            table[1 + u] = e;
            table[1 + kGroupMaxE + u] = min(G, s_cnt[e] - (rank / G) * G);
        }
        table[1 + 2 * kGroupMaxE + u * G + j] = tid;
    }
}

template <int QUANT_MODE, int MAXT, int TPR, int NT, int TBL_U, int TBL_T>
__global__ void __launch_bounds__(NT) k_moe_gate_up_dedup(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const float* __restrict__ exp_scales,
        const block_q8_1* __restrict__ x_q8,    // [n_tokens, n_embd/32]
        const int32_t* __restrict__ table,
        block_q8_1* __restrict__ out_q8,        // [n_tokens*top_k, n_ff/32]
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff, int top_k,
        float beta, float linear_beta) {
    constexpr int RPC = NT / TPR;
    static_assert(RPC % 32 == 0, "row pairs per CTA must fill whole Q8_1 blocks");
    const int u = blockIdx.y;
    if (u >= table[0]) return;
    const int e_id = table[1 + u];
    const int n_t = table[1 + TBL_U + u];
    const int32_t* slots = table + 1 + 2 * TBL_U + u * TBL_T;
    const int tid = threadIdx.x;
    const float exp_s = exp_scales ? exp_scales[e_id] : 1.0f;
    const int nb_in = n_embd / 32;

    extern __shared__ int4 smem_dd[];
    const size_t stage = gu_stage_bytes(n_embd);
    char* sbase = reinterpret_cast<char*>(smem_dd);
    for (int j = 0; j < n_t; ++j) {
        const int t = slots[j] / top_k;
        int8_t* sq = reinterpret_cast<int8_t*>(sbase + j * stage);
        stage_q8_1_soa(x_q8 + static_cast<int64_t>(t) * nb_in, sq, reinterpret_cast<float*>(sq + n_embd), nb_in);
    }
    float* s_y = reinterpret_cast<float*>(sbase + MAXT * stage);
    __syncthreads();

    const int row_local = tid / TPR;
    const int k_lane = tid % TPR;
    const int row_g = blockIdx.x * RPC + row_local;
    const int row_u = row_g + n_ff;
    float acc_g[MAXT], acc_u[MAXT];
#pragma unroll
    for (int j = 0; j < MAXT; ++j) { acc_g[j] = 0.0f; acc_u[j] = 0.0f; }

    if (row_g < n_ff) {
        if constexpr (QUANT_MODE == 0) {
            const uint8_t* qs_base = reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
            const uint8_t* d_base  = reinterpret_cast<const uint8_t*>(w_d)  + static_cast<int64_t>(e_id) * d_slice_bytes;
            const int4* g_qs = reinterpret_cast<const int4*>(qs_base + row_g * qs_row_bytes);
            const int4* u_qs = reinterpret_cast<const int4*>(qs_base + row_u * qs_row_bytes);
            const uint16_t* g_d2 = reinterpret_cast<const uint16_t*>(d_base + row_g * d_row_bytes);
            const uint16_t* u_d2 = reinterpret_cast<const uint16_t*>(d_base + row_u * d_row_bytes);
            for (int blk = k_lane; blk < nb_in; blk += TPR) {
                const Fp4Blk g = fp4_decode(__ldg(g_qs + blk), __ldg(g_d2 + blk));
                const Fp4Blk uw = fp4_decode(__ldg(u_qs + blk), __ldg(u_d2 + blk));
#pragma unroll
                for (int j = 0; j < MAXT; ++j) {
                    if (j < n_t) {
                        const int8_t* sq = reinterpret_cast<const int8_t*>(sbase + j * stage);
                        const int4 x0 = *reinterpret_cast<const int4*>(sq + blk * 32);
                        const int4 x1 = *reinterpret_cast<const int4*>(sq + blk * 32 + 16);
                        const float dx = reinterpret_cast<const float*>(sq + n_embd)[blk];
                        acc_g[j] += dx * fp4_dot(g, x0, x1);
                        acc_u[j] += dx * fp4_dot(uw, x0, x1);
                    }
                }
            }
        } else {
            const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes;
            const half* d_base    = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes);
            const int d_row_elems = static_cast<int>(d_row_bytes / 2);
            const int4* g_qs = reinterpret_cast<const int4*>(qs_base + row_g * qs_row_bytes);
            const int4* u_qs = reinterpret_cast<const int4*>(qs_base + row_u * qs_row_bytes);
            const half* g_d  = d_base + row_g * d_row_elems;
            const half* u_d  = d_base + row_u * d_row_elems;
            const int n_chunks = n_embd / 16;
            for (int ch = k_lane; ch < n_chunks; ch += TPR) {
                const int blk = ch >> 1;
                const int4 wg = __ldg(g_qs + ch);
                const int4 wu = __ldg(u_qs + ch);
                const float gdw = __half2float(g_d[blk]);
                const float udw = __half2float(u_d[blk]);
#pragma unroll
                for (int j = 0; j < MAXT; ++j) {
                    if (j < n_t) {
                        const int8_t* sq = reinterpret_cast<const int8_t*>(sbase + j * stage);
                        const int4 xv = *reinterpret_cast<const int4*>(sq + ch * 16);
                        const float dx = reinterpret_cast<const float*>(sq + n_embd)[blk];
                        acc_g[j] += (gdw * dx) * static_cast<float>(q8_dot16(wg, xv));
                        acc_u[j] += (udw * dx) * static_cast<float>(q8_dot16(wu, xv));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j < n_t) {
            const float g = subwarp_reduce_sum<TPR>(acc_g[j]) * exp_s;
            const float uu = subwarp_reduce_sum<TPR>(acc_u[j]) * exp_s;
            if (k_lane == 0) s_y[j * RPC + row_local] = (row_g < n_ff) ? eval_situ(g, uu, beta, linear_beta) : 0.0f;
        }
    }
    __syncthreads();
    const int nb_out = (n_ff + 31) / 32;
    const int warp = tid >> 5;
    constexpr int NBO = RPC / 32;
    for (int w = warp; w < n_t * NBO; w += NT / 32) {
        const int j = w / NBO;
        const int bo = blockIdx.x * NBO + (w % NBO);
        if (bo < nb_out) {
            quantize_q8_1_lane(s_y[j * RPC + (w % NBO) * 32 + (tid & 31)],
                               out_q8 + static_cast<int64_t>(slots[j]) * nb_out + bo, tid & 31);
        }
    }
}

template <int QUANT_MODE, int TPR, int RW, int MAXT, int TBL_U, int TBL_T>
__global__ void __launch_bounds__(TPR * RW) k_moe_down_dedup(
        const void* __restrict__ w_qs,
        const void* __restrict__ w_d,
        const float* __restrict__ exp_scales,
        const block_q8_1* __restrict__ moe_q8,   // [n_tokens*top_k, nb_in]
        const int32_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        const int32_t* __restrict__ table,
        float* __restrict__ exp_out,             // [n_tokens*top_k, n_embd]
        unsigned int* __restrict__ counters,
        const float* __restrict__ post_conv_w,
        float* __restrict__ post_conv_state,
        const float* __restrict__ ffn_inp,
        float* __restrict__ dst_out,
        int64_t qs_slice_bytes, int64_t d_slice_bytes,
        int64_t qs_row_bytes, int64_t d_row_bytes,
        int n_embd, int n_ff, int top_k, int n_tokens, int n_conv, float conv_scale,
        float* __restrict__ hist_rec, const int32_t* __restrict__ seq_slots, int64_t seq_stride) {
    const int u = blockIdx.y;
    const int n_u = table[0];
    if (u >= n_u) return;
    const int e_id = table[1 + u];
    const int n_t = table[1 + TBL_U + u];
    const int32_t* slots = table + 1 + 2 * TBL_U + u * TBL_T;
    const int tid = threadIdx.x;
    const int nb_in = n_ff / 32;

    // Token j's activations at smem_ddn + j * stage: n_ff int8 then nb_in floats (down_dedup_stage_bytes). Sized to
    // the real n_ff rather than the 2048 maximum, so n_ff = 1152 stages 44% fewer bytes per token.
    extern __shared__ int4 smem_ddn[];
    __shared__ bool s_last;
    const int stage = static_cast<int>(down_dedup_stage_bytes(n_ff));
    const int8_t* s_qs[MAXT];
    const float* s_dx[MAXT];
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        s_qs[j] = reinterpret_cast<const int8_t*>(smem_ddn) + j * stage;
        s_dx[j] = reinterpret_cast<const float*>(s_qs[j] + n_ff);
    }
    for (int j = 0; j < n_t; ++j) {
        int8_t* sq = reinterpret_cast<int8_t*>(smem_ddn) + j * stage;
        stage_q8_1_soa(moe_q8 + static_cast<int64_t>(slots[j]) * nb_in, sq, reinterpret_cast<float*>(sq + n_ff), nb_in);
    }
    __syncthreads();

    const int rl = tid / TPR;
    const int kl = tid % TPR;
    const int row = blockIdx.x * RW + rl;
    float acc[MAXT];
#pragma unroll
    for (int j = 0; j < MAXT; ++j) acc[j] = 0.0f;
    if (row < n_embd) {
        if constexpr (QUANT_MODE == 0) {
            const int4* rq = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes + row * qs_row_bytes);
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes + row * d_row_bytes);
            for (int blk = kl; blk < nb_in; blk += TPR) {
                const Fp4Blk w = fp4_decode(__ldg(rq + blk), __ldg(rd + blk));
#pragma unroll
                for (int j = 0; j < MAXT; ++j) {
                    if (j < n_t) {
                        const int4 x0 = *reinterpret_cast<const int4*>(s_qs[j] + blk * 32);
                        const int4 x1 = *reinterpret_cast<const int4*>(s_qs[j] + blk * 32 + 16);
                        acc[j] += s_dx[j][blk] * fp4_dot(w, x0, x1);
                    }
                }
            }
        } else {
            const int4* rq = reinterpret_cast<const int4*>(reinterpret_cast<const int8_t*>(w_qs) + static_cast<int64_t>(e_id) * qs_slice_bytes + row * qs_row_bytes);
            const half* rd = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(w_d) + static_cast<int64_t>(e_id) * d_slice_bytes + row * d_row_bytes);
            for (int ch = kl; ch < nb_in * 2; ch += TPR) {
                const int4 w = __ldg(rq + ch);
                const float dw = __half2float(rd[ch >> 1]);
#pragma unroll
                for (int j = 0; j < MAXT; ++j) {
                    if (j < n_t) {
                        const int4 xv = *reinterpret_cast<const int4*>(s_qs[j] + ch * 16);
                        acc[j] += (dw * s_dx[j][ch >> 1]) * static_cast<float>(q8_dot16(w, xv));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j < n_t) {
            const float v = subwarp_reduce_sum<TPR>(acc[j]);
            if (kl == 0 && row < n_embd) exp_out[static_cast<int64_t>(slots[j]) * n_embd + row] = v;
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int ticket = atomicAdd(&counters[blockIdx.x], 1u);
        s_last = (ticket == static_cast<unsigned int>(n_u - 1));
        if (s_last) counters[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // identical to the k_moe_down_fused_tok epilogue
    if (seq_slots != nullptr) {
        const int r = blockIdx.x * RW + tid % RW;
        if (r < n_embd) {
            moe_conv_epilogue_slots(r, tid / RW, TPR, n_tokens, top_k, n_embd, n_conv, conv_scale, topk_ids, topk_weights,
                                    exp_scales, exp_out, post_conv_w, post_conv_state, ffn_inp, dst_out, seq_slots, seq_stride);
        }
    } else if (tid < RW) {
        const int r = blockIdx.x * RW + tid;
        if (r < n_embd) {
            // Without a conv state (packed prefill) only the reduced rows go to hist_rec; the caller runs the
            // post-conv of each sequence.
            const bool conv = post_conv_state != nullptr;
            const int n_past = conv ? n_conv - 1 : 0;
            float hist[7];
            for (int j = 0; j < n_past; ++j) hist[j] = post_conv_state[r * n_past + j];
            const float* cw = post_conv_w + r * n_conv;
            for (int tt = 0; tt < n_tokens; ++tt) {
                float sum_all = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int sl = tt * top_k + k;
                    const int eid = topk_ids[sl];
                    const float ew = topk_weights[sl] * (exp_scales ? exp_scales[eid] : 1.0f);
                    sum_all += ew * __ldcg(exp_out + static_cast<int64_t>(sl) * n_embd + r);
                }
                if (hist_rec) hist_rec[static_cast<int64_t>(tt) * n_embd + r] = sum_all;
                if (!conv) continue;
                float conv_sum = 0.0f;
                for (int j = 0; j < n_past; ++j) conv_sum += hist[j] * cw[j];
                conv_sum += sum_all * cw[n_past];
                for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
                if (n_past > 0) hist[n_past - 1] = sum_all;
                dst_out[static_cast<int64_t>(tt) * n_embd + r] = ffn_inp[static_cast<int64_t>(tt) * n_embd + r] + (sum_all + conv_sum) * conv_scale;
            }
            for (int j = 0; j < n_past; ++j) post_conv_state[r * n_past + j] = hist[j];
        }
    }
}

bool moe_decode_tokens_supported(const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
                                 int n_embd, int n_ff, int top_k, int64_t n_tokens) {
    const auto soa = [](const PackedWeight& w) {
        return w.is_valid() && (w.type == QuantType::SOA_NVFP4 || w.type == QuantType::SOA_Q8_0);
    };
    return soa(gate_up_exps) && soa(down_exps) && (n_embd % 32) == 0 && (n_ff % 32) == 0 &&
           n_ff <= 2048 && top_k <= 32 && n_tokens >= 1 && n_tokens <= 16 &&
           align_up(static_cast<size_t>(n_embd / 32) * sizeof(block_q8_1), 16) + 32 * sizeof(float) <= 44000;
}

// B=1 gate+up: 16 lanes per row pair (72 NVFP4 blocks -> 4.5 iterations) and 8 row pairs per CTA, so the
// 288 (expert, Q8_1 block) tiles become 1152 small CTAs that spread evenly over the SMs; the four CTAs of a
// block meet through a ticket for the quantization. Verify batches (dedup kernel) keep TPR = 16, i.e. the
// same per-row reduction, with whole 32-row blocks per CTA.
constexpr int kGuTpr = 16;
constexpr int kGuRows = 8;
// Down: 8 lanes per row, 16 rows per CTA (measured best among TPR 1..8 x RW 16..128 on the 2080 Ti).
constexpr int kDnTpr = 8;
constexpr int kDnRows = 16;

// Dynamic shared memory sized to cap residency at 6 gate+up CTAs per SM: with all 8 resident, the 1152
// CTAs over 68 SMs end in a thin third wave (2.12 waves); 6 per SM measured 56.7 -> 51.9 us per call.
static size_t gate_up_b1_smem(size_t need) {
    static int smem_sm = -1;
    if (smem_sm < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) smem_sm = 0;
    }
    const size_t padded = smem_sm > 0 ? static_cast<size_t>(smem_sm) / 6 - 512 : 0;
    return std::max(need, padded);
}

static void launch_gate_up_b1(const PackedWeight& gu, const block_q8_1* x_q8_1, const int32_t* topk_ids,
                              block_q8_1* out_q8, int n_embd, int n_ff, int top_k, int64_t n_tokens,
                              float situ_beta, float situ_linear_beta, cudaStream_t stream,
                              float* situ_f32, unsigned int* counters) {
    if (counters != nullptr && situ_f32 != nullptr) {
        constexpr int NT = kGuTpr * kGuRows;
        const size_t smem = gate_up_b1_smem(gu_stage_bytes(n_embd) + kGuRows * sizeof(float));
        dim3 grid(static_cast<unsigned int>((n_ff + kGuRows - 1) / kGuRows), static_cast<unsigned int>(top_k),
                  static_cast<unsigned int>(n_tokens));
        auto k = (gu.type == QuantType::SOA_NVFP4) ? k_moe_gate_up_situ_q8_1_decode<0, kGuTpr, NT>
                                                   : k_moe_gate_up_situ_q8_1_decode<1, kGuTpr, NT>;
        k<<<grid, NT, smem, stream>>>(gu.qs, gu.scales, gu.expert_scales, x_q8_1, topk_ids, out_q8,
                                      gu.qs_slice_bytes, gu.d_slice_bytes, gu.qs_row_bytes, gu.d_row_bytes,
                                      n_embd, n_ff, situ_beta, situ_linear_beta, situ_f32, counters);
        return;
    }
    constexpr int NT = kGuTpr * 32;
    const size_t smem = gu_stage_bytes(n_embd) + 32 * sizeof(float);
    dim3 grid(static_cast<unsigned int>((n_ff + 31) / 32), static_cast<unsigned int>(top_k), static_cast<unsigned int>(n_tokens));
    auto k = (gu.type == QuantType::SOA_NVFP4) ? k_moe_gate_up_situ_q8_1_decode<0, kGuTpr, NT>
                                               : k_moe_gate_up_situ_q8_1_decode<1, kGuTpr, NT>;
    k<<<grid, NT, smem, stream>>>(gu.qs, gu.scales, gu.expert_scales, x_q8_1, topk_ids, out_q8,
                                  gu.qs_slice_bytes, gu.d_slice_bytes, gu.qs_row_bytes, gu.d_row_bytes,
                                  n_embd, n_ff, situ_beta, situ_linear_beta, nullptr, nullptr);
}

static void moe_ffn_decode_tokens_impl(
        const PackedWeight& gate_up_exps,
        const PackedWeight& down_exps,
        const block_q8_1* x_q8_1,      // [n_tokens, n_embd/32]
        const int32_t* topk_ids,       // [n_tokens, top_k]
        const float* topk_weights,     // [n_tokens, top_k]
        const float* post_conv_w,
        float* post_conv_state,
        const float* ffn_inp,
        float* dst_out,
        block_q8_1* scratch_moe_q8_1,  // [n_tokens, top_k, n_ff/32]
        float* scratch_exp_out,        // [n_tokens, top_k, n_embd]
        unsigned int* counters,        // moe_decode_counter_count(n_embd, n_ff, top_k, >= n_tokens) zero-initialized
        int n_embd, int n_ff, int top_k, int64_t n_tokens, int n_conv,
        float situ_beta, float situ_linear_beta,
        cudaStream_t stream, float* hist, int32_t* route_table, const int32_t* slot_ids, int64_t slot_stride,
        int n_expert_hint, int slot_group) {
    const int nb_ff = n_ff / 32;
    const float conv_scale = 1.0f / sqrtf(static_cast<float>(n_conv + 1));
    const auto& gu = gate_up_exps;
    const auto& dn = down_exps;
    const bool multi_seq = slot_ids != nullptr;
    if (route_table != nullptr && n_tokens >= 2 && n_tokens * top_k <= kGroupMaxE &&
        n_expert_hint <= kGroupMaxE && nb_ff * 32 <= 2048 && nb_ff <= 64) {
        auto run = [&](auto g_tag) {
            constexpr int G = decltype(g_tag)::value;
            constexpr int TPR = kGuTpr, NT = 32 * kGuTpr, RPC = 32;
            const size_t smem_dd = G * gu_stage_bytes(n_embd) + G * RPC * sizeof(float);
            const size_t smem_dn = G * down_dedup_stage_bytes(n_ff);
            if (smem_dd > 48 * 1024 || smem_dn > 48 * 1024) return false;
            const int n_slots = static_cast<int>(n_tokens * top_k);
            k_moe_route_groups<G><<<1, 256, 0, stream>>>(topk_ids, n_slots, n_expert_hint, route_table);
            dim3 grid_gu(static_cast<unsigned int>((n_ff + RPC - 1) / RPC), static_cast<unsigned int>(n_slots));
            auto kg = (gu.type == QuantType::SOA_NVFP4) ? k_moe_gate_up_dedup<0, G, TPR, NT, kGroupMaxE, G>
                                                        : k_moe_gate_up_dedup<1, G, TPR, NT, kGroupMaxE, G>;
            kg<<<grid_gu, NT, smem_dd, stream>>>(
                gu.qs, gu.scales, gu.expert_scales, x_q8_1, route_table, scratch_moe_q8_1,
                gu.qs_slice_bytes, gu.d_slice_bytes, gu.qs_row_bytes, gu.d_row_bytes,
                n_embd, n_ff, top_k, situ_beta, situ_linear_beta);
            // 64 rows per CTA: the staged token activations are shared by 4x the rows of the B=1 tiling (measured
            // 2-3% faster per decode step than 16 / 32 at B = 8 and 16; for one sequence 0.1-0.2 ms per verify
            // step faster than 16 at B = 2..8).
            {
                constexpr int DTPR = kDnTpr, RW = 64;
                dim3 grid_dn(static_cast<unsigned int>((n_embd + RW - 1) / RW), static_cast<unsigned int>(n_slots));
                auto kd = (dn.type == QuantType::SOA_NVFP4) ? k_moe_down_dedup<0, DTPR, RW, G, kGroupMaxE, G>
                                                            : k_moe_down_dedup<1, DTPR, RW, G, kGroupMaxE, G>;
                kd<<<grid_dn, DTPR * RW, smem_dn, stream>>>(
                    dn.qs, dn.scales, dn.expert_scales, scratch_moe_q8_1, topk_ids, topk_weights, route_table,
                    scratch_exp_out, counters, post_conv_w, post_conv_state, ffn_inp, dst_out,
                    dn.qs_slice_bytes, dn.d_slice_bytes, dn.qs_row_bytes, dn.d_row_bytes,
                    n_embd, n_ff, top_k, static_cast<int>(n_tokens), n_conv, conv_scale, hist, slot_ids, slot_stride);
            }
            return true;
        };
        bool done = false;
        // One sequence (verify, packed prefill): G = 8 would stage 8 tokens per CTA and halve the residency that
        // made MAXT = 8 slow; 4 splits an expert's 5..16 tokens into entries of <= 4 instead.
        if (!multi_seq && n_tokens == 2) done = run(std::integral_constant<int, 2>{});
        else if (!multi_seq) done = run(std::integral_constant<int, 4>{});
        else if (slot_group <= 1) done = run(std::integral_constant<int, 1>{});
        else if (slot_group == 2) done = run(std::integral_constant<int, 2>{});
        else if (slot_group <= 4) done = run(std::integral_constant<int, 4>{});
        else done = run(std::integral_constant<int, 8>{});
        if (done) return;
    }
    launch_gate_up_b1(gu, x_q8_1, topk_ids, scratch_moe_q8_1, n_embd, n_ff, top_k, n_tokens,
                      situ_beta, situ_linear_beta, stream,
                      scratch_exp_out + n_tokens * top_k * n_embd, counters + moe_down_counter_count(n_embd));
    {
        constexpr int TPR = kDnTpr, RW = kDnRows;
        dim3 grid_dn(static_cast<unsigned int>((n_embd + RW - 1) / RW), static_cast<unsigned int>(top_k),
                     static_cast<unsigned int>(n_tokens));
        auto k = slot_ids ? ((dn.type == QuantType::SOA_NVFP4) ? k_moe_down_fused_tok<0, TPR, RW, true> : k_moe_down_fused_tok<1, TPR, RW, true>)
                          : ((dn.type == QuantType::SOA_NVFP4) ? k_moe_down_fused_tok<0, TPR, RW> : k_moe_down_fused_tok<1, TPR, RW>);
        k<<<grid_dn, TPR * RW, 0, stream>>>(
            dn.qs, dn.scales, dn.expert_scales, scratch_moe_q8_1, topk_ids, topk_weights,
            scratch_exp_out, counters, post_conv_w, post_conv_state, ffn_inp, dst_out,
            dn.qs_slice_bytes, dn.d_slice_bytes, dn.qs_row_bytes, dn.d_row_bytes,
            n_embd, n_ff, n_conv, conv_scale, hist, slot_ids, slot_stride);
    }
}

void launch_moe_ffn_decode_tokens(
        const PackedWeight& gate_up_exps, const PackedWeight& down_exps, const block_q8_1* x_q8_1,
        const int32_t* topk_ids, const float* topk_weights, const float* post_conv_w, float* post_conv_state,
        const float* ffn_inp, float* dst_out, block_q8_1* scratch_moe_q8_1, float* scratch_exp_out,
        unsigned int* counters, int n_embd, int n_ff, int top_k, int64_t n_tokens, int n_conv,
        float situ_beta, float situ_linear_beta, cudaStream_t stream, float* hist, int32_t* route_table,
        const int32_t* slot_ids, int64_t slot_stride, int n_expert_hint, int slot_group,
        const PackedConvSeg* packed_segs, int n_packed_segs) {
    if (packed_segs == nullptr) {
        moe_ffn_decode_tokens_impl(gate_up_exps, down_exps, x_q8_1, topk_ids, topk_weights, post_conv_w, post_conv_state,
                                   ffn_inp, dst_out, scratch_moe_q8_1, scratch_exp_out, counters, n_embd, n_ff, top_k,
                                   n_tokens, n_conv, situ_beta, situ_linear_beta, stream, hist, route_table, slot_ids,
                                   slot_stride, n_expert_hint, slot_group);
        return;
    }
    if (slot_ids != nullptr || hist != nullptr) {
        throw std::runtime_error("launch_moe_ffn_decode_tokens: packed segments exclude slot_ids / hist");
    }
    // The fused epilogue runs the post-conv over all n_tokens as one sequence, so it only records the reduced
    // rows here and each segment's post-conv runs against its own state.
    float* red = scratch_exp_out + n_tokens * top_k * (n_embd + n_ff);
    moe_ffn_decode_tokens_impl(gate_up_exps, down_exps, x_q8_1, topk_ids, topk_weights, post_conv_w, nullptr, ffn_inp,
                               dst_out, scratch_moe_q8_1, scratch_exp_out, counters, n_embd, n_ff, top_k, n_tokens, n_conv,
                               situ_beta, situ_linear_beta, stream, red, route_table, nullptr, 0, n_expert_hint,
                               slot_group);
    launch_conv_residual_add_packed(red, post_conv_w, post_conv_state, slot_stride, ffn_inp, dst_out, n_embd, n_conv,
                                    packed_segs, n_packed_segs, stream);
}

// ============================================================================
// 4. Generic / Batch MoE FFN (for B > 1 prefill / DSpark verify, or fallback quants)
// ============================================================================
__global__ void k_situ_f32(const float* __restrict__ gate_up, const float* __restrict__ gate_sep,
                           const float* __restrict__ up_sep, const float* __restrict__ exp_scales,
                           const int32_t* __restrict__ topk_ids,
                           float* __restrict__ dst, int n_ff, int top_k, float beta, float linear_beta) {
    const int k_idx = blockIdx.y; // 0 .. B*top_k - 1
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_ff) return;

    const int e_id = topk_ids[k_idx];
    const float es = exp_scales ? exp_scales[e_id] : 1.0f;
    float g, u;
    if (gate_up) {
        const float* base = gate_up + static_cast<int64_t>(k_idx) * (2 * n_ff);
        g = base[col] * es;
        u = base[n_ff + col] * es;
    } else {
        g = gate_sep[static_cast<int64_t>(k_idx) * n_ff + col] * es;
        u = up_sep[static_cast<int64_t>(k_idx) * n_ff + col] * es;
    }
    dst[static_cast<int64_t>(k_idx) * n_ff + col] = eval_situ(g, u, beta, linear_beta);
}

__global__ void k_moe_weighted_sum(
        const float* __restrict__ exp_outs, // [B, top_k, n_embd]
        const float* __restrict__ exp_scales,
        const int32_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        float* __restrict__ dst, // [B, n_embd]
        int n_embd, int top_k) {
    const int64_t b = blockIdx.y;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int64_t slot = b * top_k + k;
        const int e_id = topk_ids[slot];
        const float w = topk_weights[slot] * (exp_scales ? exp_scales[e_id] : 1.0f);
        sum += w * exp_outs[slot * n_embd + col];
    }
    dst[b * n_embd + col] = sum;
}

static PackedWeight slice_expert_weight(const PackedWeight& W, int e) {
    PackedWeight s = W;
    s.E = 1;
    s.expert_scales = nullptr;
    if (W.type == QuantType::SOA_Q8_0 || W.type == QuantType::SOA_NVFP4) {
        s.qs = reinterpret_cast<uint8_t*>(W.qs) + static_cast<int64_t>(e) * W.qs_slice_bytes;
        s.scales = reinterpret_cast<uint8_t*>(W.scales) + static_cast<int64_t>(e) * W.d_slice_bytes;
    } else {
        s.data = reinterpret_cast<uint8_t*>(W.data) + static_cast<int64_t>(e) * W.slice_bytes;
    }
    return s;
}

struct MoeBucketDeviceBuf {
    int32_t* ptr = nullptr;
    size_t cap_ints = 0;
    ~MoeBucketDeviceBuf() {
        if (ptr) cudaFree(ptr);
    }
    int32_t* ensure(size_t need) {
        if (need > cap_ints) {
            if (ptr) cudaFree(ptr);
            cap_ints = std::max<size_t>(need, 4096);
            CUDA_CHECK(cudaMalloc(&ptr, cap_ints * sizeof(int32_t)));
        }
        return ptr;
    }
};

__global__ void k_moe_gather_tok_inputs(
        const block_q8_1* __restrict__ src_q8,
        block_q8_1* __restrict__ dst_q8,
        const float* __restrict__ src_f32,
        float* __restrict__ dst_f32,
        const int32_t* __restrict__ p_to_tok,
        int nb_embd, int n_embd) {
    const int p = blockIdx.x;
    const int tok = p_to_tok[p];
    const int tid = threadIdx.x;

    if (src_q8 && dst_q8) {
        const int n_ints = (nb_embd * sizeof(block_q8_1)) / 4;
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src_q8 + static_cast<int64_t>(tok) * nb_embd);
        int32_t* d32 = reinterpret_cast<int32_t*>(dst_q8 + static_cast<int64_t>(p) * nb_embd);
        for (int i = tid; i < n_ints; i += blockDim.x) d32[i] = s32[i];
    }
    if (src_f32 && dst_f32) {
        const float* sf = src_f32 + static_cast<int64_t>(tok) * n_embd;
        float* df = dst_f32 + static_cast<int64_t>(p) * n_embd;
        for (int i = tid; i < n_embd; i += blockDim.x) df[i] = sf[i];
    }
}

__global__ void k_moe_weighted_scatter_sum(
        const float* __restrict__ packed_down, // [total_slots, n_embd]
        const float* __restrict__ exp_scales,
        const int32_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        const int32_t* __restrict__ slot_to_p,
        float* __restrict__ dst,
        int n_embd, int top_k) {
    const int64_t b = blockIdx.y;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int64_t orig_slot = b * top_k + k;
        const int e_id = topk_ids[orig_slot];
        const int p = slot_to_p[orig_slot];
        const float w = topk_weights[orig_slot] * (exp_scales ? exp_scales[e_id] : 1.0f);
        sum += w * packed_down[static_cast<int64_t>(p) * n_embd + col];
    }
    dst[b * n_embd + col] = sum;
}

void launch_moe_ffn_batch(
        const PackedWeight& gate_up_exps,
        const PackedWeight& down_exps,
        const PackedWeight& gate_exps_sep,
        const PackedWeight& up_exps_sep,
        const float* x_f32,
        const block_q8_1* x_q8_1,
        const int32_t* topk_ids,
        const float* topk_weights,
        const float* post_conv_w,
        float* post_conv_state,
        const float* ffn_inp,
        float* dst_out,
        float* scratch_buf,
        block_q8_1* scratch_q8_1,
        int n_embd, int n_ff, int top_k, int64_t B, int n_conv,
        float situ_beta, float situ_linear_beta,
        cudaStream_t stream, int64_t slot_stride, const PackedConvSeg* packed_segs, int n_packed_segs) {
    const int64_t total_slots = B * top_k;
    const auto post_conv = [&](const float* reduced) {
        if (packed_segs != nullptr) {
            launch_conv_residual_add_packed(reduced, post_conv_w, post_conv_state, slot_stride, ffn_inp, dst_out, n_embd,
                                            n_conv, packed_segs, n_packed_segs, stream);
        } else {
            launch_conv_residual_add(reduced, post_conv_w, post_conv_state, ffn_inp, dst_out, n_embd, B, n_conv, stream);
        }
    };
    std::vector<int32_t> h_ids(total_slots);
    CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), topk_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int64_t nb_embd = (n_embd + 31) / 32;
    const int64_t nb_ff = (n_ff + 31) / 32;

    float* buf_gu = scratch_buf;                                         // [total_slots, 2*n_ff]
    float* buf_act = buf_gu + total_slots * (2 * n_ff);                  // [total_slots, n_ff]
    float* buf_down = buf_act + total_slots * n_ff;                      // [total_slots, n_embd]
    float* buf_reduced = buf_down + total_slots * n_embd;                // [B, n_embd]

    if (B > 1) {
        int max_e = 0;
        for (int32_t e : h_ids) max_e = std::max(max_e, e);
        std::vector<std::vector<int32_t>> buckets(max_e + 1);
        for (int64_t s = 0; s < total_slots; ++s) {
            buckets[h_ids[s]].push_back(static_cast<int32_t>(s));
        }

        std::vector<int32_t> h_meta(3 * total_slots); // [p_to_tok | p_to_eid | slot_to_p]
        int32_t* p_to_tok = h_meta.data();
        int32_t* p_to_eid = p_to_tok + total_slots;
        int32_t* slot_to_p = p_to_eid + total_slots;
        struct Span { int e; int start; int count; };
        std::vector<Span> spans;

        int p = 0;
        for (int e = 0; e <= max_e; ++e) {
            if (buckets[e].empty()) continue;
            int st = p;
            for (int32_t s : buckets[e]) {
                p_to_tok[p] = s / top_k;
                p_to_eid[p] = e;
                slot_to_p[s] = p;
                ++p;
            }
            spans.push_back({e, st, p - st});
        }

        static thread_local MoeBucketDeviceBuf idx_buf;
        int32_t* d_meta = idx_buf.ensure(h_meta.size());
        CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        int32_t* d_p_to_tok = d_meta;
        int32_t* d_p_to_eid = d_p_to_tok + total_slots;
        int32_t* d_slot_to_p = d_p_to_eid + total_slots;

        // Reuse buf_down (idle during gate_up) for packed_x_f32 and scratch_q8_1 for packed_x_q8!
        float* packed_f32 = x_f32 ? buf_down : nullptr;
        block_q8_1* packed_q8 = scratch_q8_1;
        k_moe_gather_tok_inputs<<<static_cast<unsigned int>(total_slots), 256, 0, stream>>>(
            x_q8_1, packed_q8, x_f32, packed_f32, d_p_to_tok, static_cast<int>(nb_embd), n_embd);

        for (const auto& sp : spans) {
            if (gate_up_exps.is_valid()) {
                PackedWeight sw = slice_expert_weight(gate_up_exps, sp.e);
                launch_linear(sw,
                              packed_f32 ? packed_f32 + static_cast<int64_t>(sp.start) * n_embd : nullptr,
                              packed_q8 + static_cast<int64_t>(sp.start) * nb_embd,
                              buf_gu + static_cast<int64_t>(sp.start) * (2 * n_ff),
                              sp.count, nullptr, nullptr, stream);
            } else {
                PackedWeight sg = slice_expert_weight(gate_exps_sep, sp.e);
                PackedWeight su = slice_expert_weight(up_exps_sep, sp.e);
                const float* xf = packed_f32 ? packed_f32 + static_cast<int64_t>(sp.start) * n_embd : nullptr;
                const block_q8_1* xq = packed_q8 + static_cast<int64_t>(sp.start) * nb_embd;
                launch_linear(sg, xf, xq, buf_gu + static_cast<int64_t>(sp.start) * n_ff, sp.count, nullptr, nullptr, stream);
                launch_linear(su, xf, xq, buf_gu + total_slots * n_ff + static_cast<int64_t>(sp.start) * n_ff, sp.count, nullptr, nullptr, stream);
            }
        }

        {
            dim3 grid(static_cast<unsigned int>((n_ff + 255) / 256), static_cast<unsigned int>(total_slots));
            const float* esc = gate_up_exps.is_valid() ? gate_up_exps.expert_scales : gate_exps_sep.expert_scales;
            if (gate_up_exps.is_valid()) {
                k_situ_f32<<<grid, 256, 0, stream>>>(
                    buf_gu, nullptr, nullptr, esc, d_p_to_eid, buf_act, n_ff, top_k, situ_beta, situ_linear_beta);
            } else {
                k_situ_f32<<<grid, 256, 0, stream>>>(
                    nullptr, buf_gu, buf_gu + total_slots * n_ff, esc, d_p_to_eid, buf_act, n_ff, top_k, situ_beta, situ_linear_beta);
            }
        }

        launch_quantize_q8_1(buf_act, scratch_q8_1, n_ff, total_slots, stream);

        for (const auto& sp : spans) {
            PackedWeight sd = slice_expert_weight(down_exps, sp.e);
            launch_linear(sd,
                          buf_act + static_cast<int64_t>(sp.start) * n_ff,
                          scratch_q8_1 + static_cast<int64_t>(sp.start) * nb_ff,
                          buf_down + static_cast<int64_t>(sp.start) * n_embd,
                          sp.count, nullptr, nullptr, stream);
        }

        {
            dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(B));
            k_moe_weighted_scatter_sum<<<grid, 256, 0, stream>>>(
                buf_down, down_exps.expert_scales, topk_ids, topk_weights, d_slot_to_p, buf_reduced, n_embd, top_k);
        }

        post_conv(buf_reduced);
        return;
    }

    for (int64_t b = 0; b < B; ++b) {
        const float* xb_f32 = x_f32 ? (x_f32 + b * n_embd) : nullptr;
        const block_q8_1* xb_q8 = x_q8_1 ? (x_q8_1 + b * nb_embd) : nullptr;
        for (int k = 0; k < top_k; ++k) {
            int64_t slot = b * top_k + k;
            int e = h_ids[slot];
            if (gate_up_exps.is_valid()) {
                PackedWeight sw = slice_expert_weight(gate_up_exps, e);
                launch_linear(sw, xb_f32, xb_q8, buf_gu + slot * (2 * n_ff), 1, nullptr, nullptr, stream);
            } else {
                PackedWeight sg = slice_expert_weight(gate_exps_sep, e);
                PackedWeight su = slice_expert_weight(up_exps_sep, e);
                launch_linear(sg, xb_f32, xb_q8, buf_gu + slot * n_ff, 1, nullptr, nullptr, stream);
                launch_linear(su, xb_f32, xb_q8, buf_gu + total_slots * n_ff + slot * n_ff, 1, nullptr, nullptr, stream);
            }
        }
    }

    {
        dim3 grid(static_cast<unsigned int>((n_ff + 255) / 256), static_cast<unsigned int>(total_slots));
        const float* esc = gate_up_exps.is_valid() ? gate_up_exps.expert_scales : gate_exps_sep.expert_scales;
        if (gate_up_exps.is_valid()) {
            k_situ_f32<<<grid, 256, 0, stream>>>(
                buf_gu, nullptr, nullptr, esc, topk_ids, buf_act, n_ff, top_k, situ_beta, situ_linear_beta);
        } else {
            k_situ_f32<<<grid, 256, 0, stream>>>(
                nullptr, buf_gu, buf_gu + total_slots * n_ff, esc, topk_ids, buf_act, n_ff, top_k, situ_beta, situ_linear_beta);
        }
    }

    launch_quantize_q8_1(buf_act, scratch_q8_1, n_ff, total_slots, stream);

    for (int64_t b = 0; b < B; ++b) {
        for (int k = 0; k < top_k; ++k) {
            int64_t slot = b * top_k + k;
            int e = h_ids[slot];
            PackedWeight sd = slice_expert_weight(down_exps, e);
            launch_linear(sd, buf_act + slot * n_ff, scratch_q8_1 + slot * nb_ff,
                          buf_down + slot * n_embd, 1, nullptr, nullptr, stream);
        }
    }

    {
        dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(B));
        k_moe_weighted_sum<<<grid, 256, 0, stream>>>(
            buf_down, down_exps.expert_scales, topk_ids, topk_weights, buf_reduced, n_embd, top_k);
    }

    post_conv(buf_reduced);
}

} // namespace cuda
} // namespace inkling
