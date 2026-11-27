#include "common.cuh"
#include "kernels.cuh"
#include "kv_quant.cuh"
#include <algorithm>
#include <cmath>

namespace inkling {
namespace cuda {

// ============================================================================
// RMSNorm & RMSNorm + Q8_1
// ============================================================================
template <bool WRITE_Q8>
__global__ void k_rms_norm(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ y_f32,
        block_q8_1* __restrict__ y_q8,
        int64_t ncols, float eps) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + row * ncols;
    float* yr = y_f32 ? (y_f32 + row * ncols) : nullptr;

    float ss = 0.0f;
    for (int64_t c = tid; c < ncols; c += blockDim.x) {
        float v = xr[c];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_part[32];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? s_part[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / static_cast<float>(ncols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_part[0];

    if constexpr (!WRITE_Q8) {
        for (int64_t c = tid; c < ncols; c += blockDim.x) {
            float v = xr[c] * inv_rms * (w ? w[c] : 1.0f);
            if (yr) yr[c] = v;
        }
    } else {
        const int64_t nb = (ncols + 31) / 32;
        const int nwarps = blockDim.x >> 5;
        block_q8_1* qb = y_q8 + row * nb;
        for (int64_t blk = warp; blk < nb; blk += nwarps) {
            const int64_t c = blk * 32 + lane;
            float v = 0.0f;
            if (c < ncols) {
                v = xr[c] * inv_rms * (w ? w[c] : 1.0f);
                if (yr) yr[c] = v;
            }
            quantize_q8_1_lane(v, qb + blk, lane);
        }
    }
}

void launch_rms_norm(const float* x, const float* w, float* y,
                     int64_t ncols, int64_t nrows, float eps, cudaStream_t stream) {
    k_rms_norm<false><<<static_cast<unsigned int>(nrows), 256, 0, stream>>>(x, w, y, nullptr, ncols, eps);
}

void launch_rms_norm_q8_1(const float* x, const float* w, float* y_f32, block_q8_1* y_q8_1,
                          int64_t ncols, int64_t nrows, float eps, cudaStream_t stream) {
    k_rms_norm<true><<<static_cast<unsigned int>(nrows), 256, 0, stream>>>(x, w, y_f32, y_q8_1, ncols, eps);
}

// ============================================================================
// Depth Attention (+ optional fused RMSNorm + Q8_1 when n_q == 1)
// ============================================================================
template <int MAX_STATES>
struct StatePtrs {
    const float* ptr[MAX_STATES];
};

template <int MAX_STATES, bool FUSE_NORM_Q8>
__global__ void k_depth_attn(
        StatePtrs<MAX_STATES> states, int n_states,
        const float* __restrict__ query,
        float* __restrict__ dst_f32,
        const float* __restrict__ norm_w,
        block_q8_1* __restrict__ dst_q8,
        int n_embd, int n_q, float eps, float scale) {
    const int64_t t = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const float* qr = query + q_idx * n_embd;

    float ss[MAX_STATES];
    float dots[MAX_STATES];
#pragma unroll
    for (int b = 0; b < MAX_STATES; ++b) {
        ss[b] = 0.0f;
        dots[b] = 0.0f;
    }

    for (int col = tid; col < n_embd; col += blockDim.x) {
        const float qv = qr[col];
        for (int b = 0; b < n_states; ++b) {
            const float xv = states.ptr[b][t * n_embd + col];
            ss[b] += xv * xv;
            dots[b] += xv * qv;
        }
    }

    __shared__ float s_part[16][2 * MAX_STATES];
    for (int b = 0; b < n_states; ++b) {
        ss[b] = warp_reduce_sum(ss[b]);
        dots[b] = warp_reduce_sum(dots[b]);
    }
    if (lane == 0) {
        for (int b = 0; b < n_states; ++b) {
            s_part[warp][b] = ss[b];
            s_part[warp][MAX_STATES + b] = dots[b];
        }
    }
    __syncthreads();

    __shared__ float s_weight[MAX_STATES];
    if (tid == 0) {
        float inv_rms[MAX_STATES];
        float w[MAX_STATES];
        float w_max = -1e30f;
        for (int b = 0; b < n_states; ++b) {
            float sum_sq = 0.0f, sum_dot = 0.0f;
            for (int wp = 0; wp < nwarps; ++wp) {
                sum_sq += s_part[wp][b];
                sum_dot += s_part[wp][MAX_STATES + b];
            }
            inv_rms[b] = rsqrtf(sum_sq / static_cast<float>(n_embd) + eps);
            w[b] = scale * inv_rms[b] * sum_dot;
            w_max = fmaxf(w_max, w[b]);
        }
        float w_sum = 0.0f;
        for (int b = 0; b < n_states; ++b) {
            w[b] = expf(w[b] - w_max);
            w_sum += w[b];
        }
        for (int b = 0; b < n_states; ++b) {
            s_weight[b] = (w[b] / w_sum) * inv_rms[b];
        }
    }
    __syncthreads();

    float* out_row = dst_f32 ? (dst_f32 + (q_idx * static_cast<int64_t>(gridDim.x) + t) * n_embd) : nullptr;
    if constexpr (!FUSE_NORM_Q8) {
        for (int col = tid; col < n_embd; col += blockDim.x) {
            float y = 0.0f;
            for (int b = 0; b < n_states; ++b) {
                y += s_weight[b] * states.ptr[b][t * n_embd + col];
            }
            out_row[col] = y;
        }
    } else {
        extern __shared__ float s_mixed[];
        float sum_sq = 0.0f;
        for (int col = tid; col < n_embd; col += blockDim.x) {
            float y = 0.0f;
            for (int b = 0; b < n_states; ++b) {
                y += s_weight[b] * states.ptr[b][t * n_embd + col];
            }
            s_mixed[col] = y;
            sum_sq += y * y;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_part[warp][0] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int wp = 0; wp < nwarps; ++wp) tot += s_part[wp][0];
            s_part[0][1] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
        }
        __syncthreads();
        const float inv_rms = s_part[0][1];
        const int64_t nb = (n_embd + 31) / 32;
        block_q8_1* qb = dst_q8 + t * nb;
        for (int64_t blk = warp; blk < nb; blk += nwarps) {
            const int col = static_cast<int>(blk * 32 + lane);
            float v = 0.0f;
            if (col < n_embd) {
                v = s_mixed[col] * inv_rms * (norm_w ? norm_w[col] : 1.0f);
                if (out_row) out_row[col] = v;
            }
            quantize_q8_1_lane(v, qb + blk, lane);
        }
    }
}

template <int MAX_S, bool FUSE_NORM_Q8>
__global__ void k_depth_attn_fast_b1(
        StatePtrs<MAX_S> states, int n_states,
        const float* __restrict__ query,
        float* __restrict__ dst_f32,
        const float* __restrict__ norm_w,
        block_q8_1* __restrict__ dst_q8,
        int n_embd, float eps, float scale) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int n_embd4 = n_embd >> 2;

    const float4* qr = reinterpret_cast<const float4*>(query);
    float ss[MAX_S];
    float dots[MAX_S];
#pragma unroll
    for (int b = 0; b < MAX_S; ++b) { ss[b] = 0.0f; dots[b] = 0.0f; }

    for (int c4 = tid; c4 < n_embd4; c4 += blockDim.x) {
        const float4 qv = qr[c4];
        for (int b = 0; b < n_states; ++b) {
            const float4 xv = reinterpret_cast<const float4*>(states.ptr[b])[c4];
            ss[b] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            dots[b] += xv.x * qv.x + xv.y * qv.y + xv.z * qv.z + xv.w * qv.w;
        }
    }

    __shared__ float s_part[16][2 * MAX_S];
    for (int b = 0; b < n_states; ++b) {
        ss[b] = warp_reduce_sum(ss[b]);
        dots[b] = warp_reduce_sum(dots[b]);
    }
    if (lane == 0) {
        for (int b = 0; b < n_states; ++b) {
            s_part[warp][b] = ss[b];
            s_part[warp][MAX_S + b] = dots[b];
        }
    }
    __syncthreads();

    __shared__ float s_weight[MAX_S];
    if (tid == 0) {
        float inv_rms[MAX_S];
        float w[MAX_S];
        float w_max = -1e30f;
        for (int b = 0; b < n_states; ++b) {
            float sum_sq = 0.0f, sum_dot = 0.0f;
            for (int wp = 0; wp < nwarps; ++wp) {
                sum_sq += s_part[wp][b];
                sum_dot += s_part[wp][MAX_S + b];
            }
            inv_rms[b] = rsqrtf(sum_sq / static_cast<float>(n_embd) + eps);
            w[b] = scale * inv_rms[b] * sum_dot;
            w_max = fmaxf(w_max, w[b]);
        }
        float w_sum = 0.0f;
        for (int b = 0; b < n_states; ++b) {
            w[b] = expf(w[b] - w_max);
            w_sum += w[b];
        }
        for (int b = 0; b < n_states; ++b) {
            s_weight[b] = (w[b] / w_sum) * inv_rms[b];
        }
    }
    __syncthreads();

    if constexpr (!FUSE_NORM_Q8) {
        float4* out4 = reinterpret_cast<float4*>(dst_f32);
        for (int c4 = tid; c4 < n_embd4; c4 += blockDim.x) {
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int b = 0; b < n_states; ++b) {
                const float sw = s_weight[b];
                const float4 xv = reinterpret_cast<const float4*>(states.ptr[b])[c4];
                y.x += sw * xv.x;
                y.y += sw * xv.y;
                y.z += sw * xv.z;
                y.w += sw * xv.w;
            }
            out4[c4] = y;
        }
    } else {
        extern __shared__ float s_mixed[];
        float4* s_mixed4 = reinterpret_cast<float4*>(s_mixed);
        float sum_sq = 0.0f;
        for (int c4 = tid; c4 < n_embd4; c4 += blockDim.x) {
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int b = 0; b < n_states; ++b) {
                const float sw = s_weight[b];
                const float4 xv = reinterpret_cast<const float4*>(states.ptr[b])[c4];
                y.x += sw * xv.x;
                y.y += sw * xv.y;
                y.z += sw * xv.z;
                y.w += sw * xv.w;
            }
            s_mixed4[c4] = y;
            sum_sq += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_part[warp][0] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < nwarps) ? s_part[lane][0] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_part[0][1] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
        }
        __syncthreads();
        const float inv_rms = s_part[0][1];
        const int64_t nb = (n_embd + 31) / 32;
        for (int64_t blk = warp; blk < nb; blk += nwarps) {
            const int col = static_cast<int>(blk * 32 + lane);
            float v = 0.0f;
            if (col < n_embd) {
                v = s_mixed[col] * inv_rms * (norm_w ? norm_w[col] : 1.0f);
                if (dst_f32) dst_f32[col] = v;
            }
            quantize_q8_1_lane(v, dst_q8 + blk, lane);
        }
    }
}

// One thread per float4 column chunk keeps every state's slice in registers across the three phases
// (dots -> softmax -> mix -> optional RMSNorm + Q8_1), so the states are read from memory exactly once.
// The old single-CTA kernel spent most of its ~10 us in a serial tid==0 reduction over 16 warps x states
// and re-read all states for the mix. 8 consecutive threads own one 32-wide Q8_1 block.
template <int MAX_S, int NQ>
__global__ void __launch_bounds__(1024) k_depth_attn_v2(
        StatePtrs<MAX_S> states, int n_states,
        const float* __restrict__ query,    // [NQ, n_embd]
        float* __restrict__ dst_f32,        // [NQ, n_tokens, n_embd] (nullable when dst_q8 is set)
        const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
        block_q8_1* __restrict__ dst_q8,    // [NQ, n_tokens, n_embd/32] (nullable)
        int n_embd, float eps, float scale, bool do_norm) {
    const int t = blockIdx.x;
    const int n_tokens = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n4 = n_embd >> 2;
    const bool valid = tid < n4;
    // blockIdx.y selects a group of NQ queries: query rows and output rows are global (q0 + j). Different NQ
    // instantiations may contract FMAs differently (measured: 1-ulp diffs with do_norm), so a given call site
    // must keep one NQ; decode and verify both use the one-query-per-CTA message launch.
    const int q0 = blockIdx.y * NQ;
    query += static_cast<int64_t>(q0) * n_embd;

    float4 x[MAX_S];
    float4 q[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        q[j] = valid ? reinterpret_cast<const float4*>(query + static_cast<int64_t>(j) * n_embd)[tid] : make_float4(0, 0, 0, 0);
    }
#pragma unroll
    for (int b = 0; b < MAX_S; ++b) {
        x[b] = (b < n_states && valid) ? reinterpret_cast<const float4*>(states.ptr[b] + static_cast<int64_t>(t) * n_embd)[tid]
                                       : make_float4(0, 0, 0, 0);
    }

    constexpr int NV = MAX_S * (1 + NQ);
    __shared__ float s_part[32][NV];
    __shared__ float s_tot[NV];
    __shared__ float s_w[NQ][MAX_S];
    __shared__ float s_inv[NQ];
#pragma unroll
    for (int b = 0; b < MAX_S; ++b) {
        if (b < n_states) {
            float ss = x[b].x * x[b].x + x[b].y * x[b].y + x[b].z * x[b].z + x[b].w * x[b].w;
            ss = warp_reduce_sum(ss);
            if (lane == 0) s_part[warp][b] = ss;
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                float d = x[b].x * q[j].x + x[b].y * q[j].y + x[b].z * q[j].z + x[b].w * q[j].w;
                d = warp_reduce_sum(d);
                if (lane == 0) s_part[warp][MAX_S * (1 + j) + b] = d;
            }
        }
    }
    __syncthreads();
    if (tid < NV) {
        const int b = tid % MAX_S;
        float v = 0.0f;
        if (b < n_states) {
            for (int w = 0; w < nwarps; ++w) v += s_part[w][tid];
        }
        s_tot[tid] = v;
    }
    __syncthreads();
    if (tid < NQ) {
        float logit[MAX_S];
        float mx = -1e30f;
#pragma unroll
        for (int b = 0; b < MAX_S; ++b) {
            if (b < n_states) {
                const float inv = rsqrtf(s_tot[b] / static_cast<float>(n_embd) + eps);
                logit[b] = scale * inv * s_tot[MAX_S * (1 + tid) + b];
                mx = fmaxf(mx, logit[b]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_S; ++b) {
            if (b < n_states) { logit[b] = expf(logit[b] - mx); sum += logit[b]; }
        }
#pragma unroll
        for (int b = 0; b < MAX_S; ++b) {
            if (b < n_states) s_w[tid][b] = (logit[b] / sum) * rsqrtf(s_tot[b] / static_cast<float>(n_embd) + eps);
        }
    }
    __syncthreads();

    float4 y[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        y[j] = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int b = 0; b < MAX_S; ++b) {
            if (b < n_states) {
                const float w = s_w[j][b];
                y[j].x += w * x[b].x; y[j].y += w * x[b].y; y[j].z += w * x[b].z; y[j].w += w * x[b].w;
            }
        }
    }

    if (do_norm) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            float ss = y[j].x * y[j].x + y[j].y * y[j].y + y[j].z * y[j].z + y[j].w * y[j].w;
            ss = warp_reduce_sum(ss);
            if (lane == 0) s_part[warp][j] = ss;
        }
        __syncthreads();
        if (tid < NQ) {
            float v = 0.0f;
            for (int w = 0; w < nwarps; ++w) v += s_part[w][tid];
            s_inv[tid] = rsqrtf(v / static_cast<float>(n_embd) + eps);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int jg = q0 + j;
            const float* nw = (jg == 0) ? nw0 : (jg == 1 ? nw1 : (jg == 2 ? nw2 : nullptr));
            const float inv = s_inv[j];
            float4 wv = make_float4(1, 1, 1, 1);
            if (nw && valid) wv = reinterpret_cast<const float4*>(nw)[tid];
            y[j].x *= inv * wv.x; y[j].y *= inv * wv.y; y[j].z *= inv * wv.z; y[j].w *= inv * wv.w;
        }
    }

#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int64_t row = static_cast<int64_t>(q0 + j) * n_tokens + t;
        if (dst_f32 && valid) reinterpret_cast<float4*>(dst_f32 + row * n_embd)[tid] = y[j];
        if (dst_q8) {
            // 8-lane groups == one Q8_1 block; same rounding/scale as quantize_q8_1_lane
            float amax = fmaxf(fmaxf(fabsf(y[j].x), fabsf(y[j].y)), fmaxf(fabsf(y[j].z), fabsf(y[j].w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            const float d = amax / 127.0f;
            int8_t qv[4];
            qv[0] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(y[j].x / d));
            qv[1] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(y[j].y / d));
            qv[2] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(y[j].z / d));
            qv[3] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(y[j].w / d));
            int sum = qv[0] + qv[1] + qv[2] + qv[3];
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            if (valid) {
                block_q8_1* blk = dst_q8 + row * (n_embd / 32) + (tid >> 3);
                *reinterpret_cast<int*>(blk->qs + (tid & 7) * 4) = *reinterpret_cast<const int*>(qv);
                if ((tid & 7) == 0) blk->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(sum)));
            }
        }
    }
}

bool launch_depth_attn_v2(const float* const* state_ptrs_host, int n_states,
                          const float* query, int n_q,
                          const float* nw0, const float* nw1, const float* nw2, bool do_norm,
                          float* dst_f32, block_q8_1* dst_q8,
                          int n_embd, int64_t n_tokens, float eps, cudaStream_t stream, bool one_query_per_cta) {
    constexpr int MAX_S = 16;
    if (n_states > MAX_S || n_states < 1 || n_q < 1 || (n_q > 4 && !one_query_per_cta) || (do_norm && n_q > 3) ||
        (n_embd % 32) != 0 || n_embd / 4 > 1024 || n_q > 65535) return false;
    StatePtrs<MAX_S> sp{};
    for (int i = 0; i < n_states; ++i) sp.ptr[i] = state_ptrs_host[i];
    const float scale = 1.0f / sqrtf(static_cast<float>(n_embd));
    const int threads = ((n_embd / 4) + 31) / 32 * 32;
    if (one_query_per_cta) {
        const dim3 grid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_q));
        if (n_states <= 8) {
            StatePtrs<8> sp8{};
            for (int i = 0; i < n_states; ++i) sp8.ptr[i] = state_ptrs_host[i];
            k_depth_attn_v2<8, 1><<<grid, threads, 0, stream>>>(sp8, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        } else {
            k_depth_attn_v2<16, 1><<<grid, threads, 0, stream>>>(sp, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        }
        return true;
    }
    const unsigned int grid = static_cast<unsigned int>(n_tokens);
    if (n_states <= 8) {
        StatePtrs<8> sp8{};
        for (int i = 0; i < n_states; ++i) sp8.ptr[i] = state_ptrs_host[i];
        if (n_q == 1) k_depth_attn_v2<8, 1><<<grid, threads, 0, stream>>>(sp8, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else if (n_q == 2) k_depth_attn_v2<8, 2><<<grid, threads, 0, stream>>>(sp8, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else if (n_q == 3) k_depth_attn_v2<8, 3><<<grid, threads, 0, stream>>>(sp8, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else k_depth_attn_v2<8, 4><<<grid, threads, 0, stream>>>(sp8, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
    } else {
        if (n_q == 1) k_depth_attn_v2<16, 1><<<grid, threads, 0, stream>>>(sp, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else if (n_q == 2) k_depth_attn_v2<16, 2><<<grid, threads, 0, stream>>>(sp, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else if (n_q == 3) k_depth_attn_v2<16, 3><<<grid, threads, 0, stream>>>(sp, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
        else k_depth_attn_v2<16, 4><<<grid, threads, 0, stream>>>(sp, n_states, query, dst_f32, nw0, nw1, nw2, dst_q8, n_embd, eps, scale, do_norm);
    }
    return true;
}

void launch_depth_attn(const float* const* state_ptrs_host, int n_states,
                       const float* query, float* dst_f32,
                       const float* norm_w, block_q8_1* dst_q8_1,
                       int n_embd, int n_q, int64_t n_tokens, float eps, cudaStream_t stream) {
    {
        const bool fuse = (dst_q8_1 != nullptr && n_q == 1);
        if (launch_depth_attn_v2(state_ptrs_host, n_states, query, n_q, norm_w, nullptr, nullptr, fuse,
                                 (fuse || dst_f32) ? dst_f32 : nullptr, fuse ? dst_q8_1 : nullptr,
                                 n_embd, n_tokens, eps, stream)) {
            return;
        }
    }
    const float scale = 1.0f / sqrtf(static_cast<float>(n_embd));
    if (n_tokens == 1 && n_q == 1 && n_states <= 8 && (n_embd % 4 == 0)) {
        StatePtrs<8> sp8{};
        for (int i = 0; i < n_states; ++i) sp8.ptr[i] = state_ptrs_host[i];
        if (dst_q8_1 != nullptr) {
            size_t smem = static_cast<size_t>(n_embd) * sizeof(float);
            k_depth_attn_fast_b1<8, true><<<1, 512, smem, stream>>>(
                sp8, n_states, query, dst_f32, norm_w, dst_q8_1, n_embd, eps, scale);
        } else {
            k_depth_attn_fast_b1<8, false><<<1, 512, 0, stream>>>(
                sp8, n_states, query, dst_f32, nullptr, nullptr, n_embd, eps, scale);
        }
        return;
    }

    constexpr int MAX_S = 32;
    if (n_states > MAX_S) {
        throw std::runtime_error("depth_attn n_states > 32 not supported");
    }
    StatePtrs<MAX_S> sp{};
    for (int i = 0; i < n_states; ++i) sp.ptr[i] = state_ptrs_host[i];

    const int threads = 256;
    dim3 grid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_q));
    if (dst_q8_1 != nullptr && n_q == 1) {
        size_t smem = static_cast<size_t>(n_embd) * sizeof(float);
        k_depth_attn<MAX_S, true><<<grid, threads, smem, stream>>>(
            sp, n_states, query, dst_f32, norm_w, dst_q8_1, n_embd, n_q, eps, scale);
    } else {
        k_depth_attn<MAX_S, false><<<grid, threads, 0, stream>>>(
            sp, n_states, query, dst_f32, nullptr, nullptr, n_embd, n_q, eps, scale);
    }
}

// ============================================================================
// Loop Control Stage 1:
//   - Also runs depth_attn on bank -> msg_out[c] when bank_ptrs != nullptr
//   - Wait: separating msg depth_attn into launch_depth_attn (when n_bank >= 2)
//     and fusing concat + rms_norm + ctrl_down across all n_ctrl in 1 launch!
// ============================================================================
template <typename T>
__global__ void k_loop_ctrl_down(
        const float* __restrict__ inp0,
        const float* __restrict__ inp1,
        const float* __restrict__ inp2,
        const float* __restrict__ msg_out, // [n_ctrl, n_tokens, n_embd]
        const T* __restrict__ down0,
        const T* __restrict__ down1,
        const T* __restrict__ down2,
        float* __restrict__ down_out, // [n_ctrl, n_tokens, gate_rank]
        int n_embd, int gate_rank, int64_t n_tokens, float eps) {
    const int row = blockIdx.x;  // 0..gate_rank-1
    const int c = blockIdx.y;    // 0..n_ctrl-1
    const int64_t t = blockIdx.z;

    const float* x = (c == 0 ? inp0 : (c == 1 ? inp1 : inp2)) + t * n_embd;
    const float* m = msg_out + (c * n_tokens + t) * n_embd;
    const T* w = (c == 0 ? down0 : (c == 1 ? down1 : down2)) + static_cast<int64_t>(row) * (2 * n_embd);

    float dot_x = 0.0f, dot_m = 0.0f, ss_x = 0.0f, ss_m = 0.0f;
    for (int k = threadIdx.x; k < n_embd; k += blockDim.x) {
        const float xk = x[k];
        const float mk = m[k];
        float wx, wm;
        if constexpr (std::is_same_v<T, float>) {
            wx = w[k];
            wm = w[n_embd + k];
        } else {
            wx = __half2float(w[k]);
            wm = __half2float(w[n_embd + k]);
        }
        dot_x += wx * xk;
        dot_m += wm * mk;
        ss_x += xk * xk;
        ss_m += mk * mk;
    }

    dot_x = warp_reduce_sum(dot_x);
    dot_m = warp_reduce_sum(dot_m);
    ss_x = warp_reduce_sum(ss_x);
    ss_m = warp_reduce_sum(ss_m);

    __shared__ float4 s_part[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_part[warp] = make_float4(dot_x, dot_m, ss_x, ss_m);
    __syncthreads();

    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        float4 s = (lane < nwarps) ? s_part[lane] : make_float4(0, 0, 0, 0);
        s.x = warp_reduce_sum(s.x);
        s.y = warp_reduce_sum(s.y);
        s.z = warp_reduce_sum(s.z);
        s.w = warp_reduce_sum(s.w);
        if (lane == 0) {
            const float outv = s.x * rsqrtf(s.z / static_cast<float>(n_embd) + eps) +
                               s.y * rsqrtf(s.w / static_cast<float>(n_embd) + eps);
            down_out[(c * n_tokens + t) * gate_rank + row] = outv;
        }
    }
}

template <typename T>
__device__ __forceinline__ float4 ld_f4(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
}
template <typename T>
__device__ __forceinline__ float2 ld_f2(const T* p) {
    if constexpr (std::is_same_v<T, float>) return *reinterpret_cast<const float2*>(p);
    else return __half22float2(*reinterpret_cast<const half2*>(p));
}

// Small-batch (decode / verify) ctrl_down: one warp per (row, half) of the [gate_rank, 2*n_embd] matrix, so a
// CTA of 2*RPC warps covers RPC rows with float4 / 4-half loads; the RMS of x (resp. msg) falls out of the
// same loads instead of being recomputed by every one of the gate_rank CTAs of the old kernel.
template <typename T, int RPC>
__global__ void __launch_bounds__(64 * RPC) k_loop_ctrl_down_small(
        const float* __restrict__ inp0, const float* __restrict__ inp1, const float* __restrict__ inp2,
        const float* __restrict__ msg_out,  // [n_ctrl, n_tokens, n_embd]
        const T* __restrict__ down0, const T* __restrict__ down1, const T* __restrict__ down2,
        float* __restrict__ down_out,       // [n_ctrl, n_tokens, gate_rank]
        int n_embd, int gate_rank, int64_t n_tokens, float eps) {
    const int c = blockIdx.y;
    const int64_t t = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPC + (warp >> 1);
    const int part = warp & 1;
    const float* src = part == 0 ? (c == 0 ? inp0 : (c == 1 ? inp1 : inp2)) + t * n_embd
                                 : msg_out + (c * n_tokens + t) * n_embd;
    const T* w = (c == 0 ? down0 : (c == 1 ? down1 : down2)) + static_cast<int64_t>(row) * (2 * n_embd) + part * n_embd;
    float dot = 0.0f, ss = 0.0f;
    if (row < gate_rank) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
#pragma unroll 6
        for (int i = lane; i < n_embd / 4; i += 32) {
            const float4 v = s4[i];
            const float4 wv = ld_f4(w + 4 * i);
            dot += wv.x * v.x + wv.y * v.y + wv.z * v.z + wv.w * v.w;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    dot = warp_reduce_sum(dot);
    ss = warp_reduce_sum(ss);
    __shared__ float2 s_part[2 * RPC];
    if (lane == 0) s_part[warp] = make_float2(dot, ss);
    __syncthreads();
    if (part == 0 && lane == 0 && row < gate_rank) {
        const float2 px = s_part[warp], pm = s_part[warp + 1];
        down_out[(c * n_tokens + t) * gate_rank + row] =
            px.x * rsqrtf(px.y / static_cast<float>(n_embd) + eps) + pm.x * rsqrtf(pm.y / static_cast<float>(n_embd) + eps);
    }
}

// k_loop_ctrl_down_small for 2 <= n_tokens <= BM without the token grid dimension: each weight chunk is loaded
// once and applied to all tokens. Token b keeps its own dot / ss accumulators, updated in the same order with the
// same expressions as the one-token kernel, so every down_out row is bitwise equal to a B = 1 launch.
template <typename T, int RPC, int BM>
__global__ void __launch_bounds__(64 * RPC) k_loop_ctrl_down_small_multi(
        const float* __restrict__ inp0, const float* __restrict__ inp1, const float* __restrict__ inp2,
        const float* __restrict__ msg_out,  // [n_ctrl, n_tokens, n_embd]
        const T* __restrict__ down0, const T* __restrict__ down1, const T* __restrict__ down2,
        float* __restrict__ down_out,       // [n_ctrl, n_tokens, gate_rank]
        int n_embd, int gate_rank, int n_tokens, float eps) {
    const int c = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPC + (warp >> 1);
    const int part = warp & 1;
    const float* src = part == 0 ? (c == 0 ? inp0 : (c == 1 ? inp1 : inp2))
                                 : msg_out + static_cast<int64_t>(c) * n_tokens * n_embd;
    const T* w = (c == 0 ? down0 : (c == 1 ? down1 : down2)) + static_cast<int64_t>(row) * (2 * n_embd) + part * n_embd;
    float dot[BM], ss[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) { dot[b] = 0.0f; ss[b] = 0.0f; }
    if (row < gate_rank) {
        for (int i = lane; i < n_embd / 4; i += 32) {
            const float4 wv = ld_f4(w + 4 * i);
#pragma unroll
            for (int b = 0; b < BM; ++b) {
                if (b < n_tokens) {
                    const float4 v = reinterpret_cast<const float4*>(src + static_cast<int64_t>(b) * n_embd)[i];
                    dot[b] += wv.x * v.x + wv.y * v.y + wv.z * v.z + wv.w * v.w;
                    ss[b] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
        }
    }
    __shared__ float2 s_part[2 * RPC][BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b < n_tokens) {
            const float d = warp_reduce_sum(dot[b]);
            const float s = warp_reduce_sum(ss[b]);
            if (lane == 0) s_part[warp][b] = make_float2(d, s);
        }
    }
    __syncthreads();
    if (part == 0 && lane < n_tokens && row < gate_rank) {
        const float2 px = s_part[warp][lane], pm = s_part[warp + 1][lane];
        down_out[(static_cast<int64_t>(c) * n_tokens + lane) * gate_rank + row] =
            px.x * rsqrtf(px.y / static_cast<float>(n_embd) + eps) + pm.x * rsqrtf(pm.y / static_cast<float>(n_embd) + eps);
    }
}

__device__ __forceinline__ void norm_q8_1_row_f4(float* __restrict__ rowp, const float* __restrict__ nw,
                                                 block_q8_1* __restrict__ qrow, float inv, int n_embd);

__global__ void k_half_to_float(const half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = __half2float(src[i]);
    }
}

// F32 view of a controller / router weight: F32 weights are used in place, F16 weights are widened into dst.
const float* widen_weight_f32(const void* w, bool is_f16, int64_t n, float* dst, cudaStream_t stream) {
    if (!is_f16) return reinterpret_cast<const float*>(w);
    const int grid = static_cast<int>(std::min<int64_t>((n + 255) / 256, 4096));
    k_half_to_float<<<grid, 256, 0, stream>>>(reinterpret_cast<const half*>(w), dst, n);
    return dst;
}

// Block-wide sum of one float per thread (blockDim multiple of 32, <= 1024); result valid in all threads.
__device__ __forceinline__ float block_sum(float v, float* s_red /* [32] */) {
    v = warp_reduce_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float t = (lane < nw) ? s_red[lane] : 0.0f;
    return warp_reduce_sum(t);
}

// A[t] = [x[t] * rms_inv(x[t]), m[t] * rms_inv(m[t])] for the controller-down SGEMM (one CTA per token).
__global__ void k_ctrl_rms_concat(const float* __restrict__ x, const float* __restrict__ m, float* __restrict__ A,
                                  int n_embd, float eps) {
    __shared__ float s_red[32];
    const int64_t t = blockIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + t * n_embd);
    const float4* m4 = reinterpret_cast<const float4*>(m + t * n_embd);
    float sx = 0.0f, sm = 0.0f;
    for (int i = threadIdx.x; i < n_embd / 4; i += blockDim.x) {
        const float4 a = x4[i], b = m4[i];
        sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        sm += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    const float ix = rsqrtf(block_sum(sx, s_red) / static_cast<float>(n_embd) + eps);
    const float im = rsqrtf(block_sum(sm, s_red) / static_cast<float>(n_embd) + eps);
    float4* a4 = reinterpret_cast<float4*>(A + t * 2 * n_embd);
    for (int i = threadIdx.x; i < n_embd / 4; i += blockDim.x) {
        const float4 a = x4[i], b = m4[i];
        a4[i] = make_float4(a.x * ix, a.y * ix, a.z * ix, a.w * ix);
        a4[n_embd / 4 + i] = make_float4(b.x * im, b.y * im, b.z * im, b.w * im);
    }
}

// Prefill gain/forget epilogue: y = (x - tanh(f) x) + tanh(g) m, then RMSNorm * w and Q8_1 (one CTA per row).
__global__ void k_ctrl_gf_apply_norm(const float* __restrict__ G, const float* __restrict__ F,
                                     const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ nw, float* __restrict__ out_f32,
                                     block_q8_1* __restrict__ out_q8, int n_embd, float eps) {
    __shared__ float s_red[32];
    const int64_t t = blockIdx.x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float xi = x[t * n_embd + i], mi = m[t * n_embd + i];
        const float y = (xi - __fmul_rn(tanhf(F[t * n_embd + i]), xi)) + __fmul_rn(tanhf(G[t * n_embd + i]), mi);
        out_f32[t * n_embd + i] = y;
        ss += y * y;
    }
    const float inv = rsqrtf(block_sum(ss, s_red) / static_cast<float>(n_embd) + eps);
    __syncthreads();
    norm_q8_1_row_f4(out_f32 + t * n_embd, nw, out_q8 + t * (n_embd / 32), inv, n_embd);
}

void launch_loop_ctrl_stage1(const float* const* bank_ptrs_host, int n_bank,
                             const float* msg_query,
                             const float* inp0, const float* inp1, const float* inp2,
                             const void* const* ctrl_down,
                             ScalarDType ctrl_dtype,
                             float* msg_out,
                             float* down_out,
                             int n_msg_q, int n_ctrl, int n_embd, int gate_rank, int64_t n_tokens, float eps,
                             cudaStream_t stream, const PrefillGemm& gemm, bool small_any_batch) {
    if (bank_ptrs_host != nullptr && n_bank > 0 && n_msg_q > 0) {
        launch_depth_attn(bank_ptrs_host, n_bank, msg_query, msg_out, nullptr, nullptr,
                          n_embd, n_msg_q, n_tokens, eps, stream);
    }
    const size_t need1 = (static_cast<size_t>(n_tokens) + gate_rank) * 2 * n_embd * sizeof(float);
    if (gemm.usable(n_tokens) && gemm.scratch_bytes >= need1 && (n_embd % 4) == 0) {
        // down_out[c] = [x*inv_x, m*inv_m] (n_tokens x 2E) . ctrl_down[c]^T (2E x rank) as one SGEMM per controller.
        float* A = reinterpret_cast<float*>(gemm.scratch);
        float* Wf = A + static_cast<size_t>(n_tokens) * 2 * n_embd;
        const float* inps[3] = {inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0};
        const float one = 1.0f, zero = 0.0f;
        for (int c = 0; c < n_ctrl; ++c) {
            k_ctrl_rms_concat<<<static_cast<unsigned int>(n_tokens), 256, 0, stream>>>(
                inps[c], msg_out + c * n_tokens * n_embd, A, n_embd, eps);
            const float* W = widen_weight_f32(ctrl_down[c], ctrl_dtype != ScalarDType::F32,
                                              static_cast<int64_t>(gate_rank) * 2 * n_embd, Wf, stream);
            cublasSgemm(gemm.handle, CUBLAS_OP_T, CUBLAS_OP_N, gate_rank, static_cast<int>(n_tokens), 2 * n_embd,
                        &one, W, 2 * n_embd, A, 2 * n_embd, &zero, down_out + c * n_tokens * gate_rank, gate_rank);
        }
        return;
    }
    dim3 grid(static_cast<unsigned int>(gate_rank), static_cast<unsigned int>(n_ctrl), static_cast<unsigned int>(n_tokens));
    const void* d0 = ctrl_down[0];
    const void* d1 = n_ctrl > 1 ? ctrl_down[1] : d0;
    const void* d2 = n_ctrl > 2 ? ctrl_down[2] : d0;
    // The small-batch kernels re-associate the reductions, so F32 controllers (the exact-parity mode) keep the
    // original kernels and only F16 controllers (the speed mode) take them.
    if (ctrl_dtype != ScalarDType::F32 && (n_tokens <= 16 || small_any_batch) && (n_embd % 4) == 0) {
        constexpr int RPC = 4;
        const float* i1 = inp1 ? inp1 : inp0;
        const float* i2 = inp2 ? inp2 : inp0;
        if (n_tokens >= 2 && n_tokens <= 16) {
            const dim3 gm(static_cast<unsigned int>((gate_rank + RPC - 1) / RPC), static_cast<unsigned int>(n_ctrl));
            const half* h0 = reinterpret_cast<const half*>(d0);
            const half* h1 = reinterpret_cast<const half*>(d1);
            const half* h2 = reinterpret_cast<const half*>(d2);
            const int nt = static_cast<int>(n_tokens);
            if (nt <= 4) {
                k_loop_ctrl_down_small_multi<half, RPC, 4><<<gm, 64 * RPC, 0, stream>>>(
                    inp0, i1, i2, msg_out, h0, h1, h2, down_out, n_embd, gate_rank, nt, eps);
            } else if (nt <= 8) {
                k_loop_ctrl_down_small_multi<half, RPC, 8><<<gm, 64 * RPC, 0, stream>>>(
                    inp0, i1, i2, msg_out, h0, h1, h2, down_out, n_embd, gate_rank, nt, eps);
            } else {
                k_loop_ctrl_down_small_multi<half, RPC, 16><<<gm, 64 * RPC, 0, stream>>>(
                    inp0, i1, i2, msg_out, h0, h1, h2, down_out, n_embd, gate_rank, nt, eps);
            }
            return;
        }
        dim3 g(static_cast<unsigned int>((gate_rank + RPC - 1) / RPC), static_cast<unsigned int>(n_ctrl), static_cast<unsigned int>(n_tokens));
        k_loop_ctrl_down_small<half, RPC><<<g, 64 * RPC, 0, stream>>>(inp0, i1, i2, msg_out,
            reinterpret_cast<const half*>(d0), reinterpret_cast<const half*>(d1), reinterpret_cast<const half*>(d2),
            down_out, n_embd, gate_rank, n_tokens, eps);
        return;
    }
    if (ctrl_dtype == ScalarDType::F32) {
        k_loop_ctrl_down<float><<<grid, 256, 0, stream>>>(
            inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0,
            msg_out,
            reinterpret_cast<const float*>(d0),
            reinterpret_cast<const float*>(d1),
            reinterpret_cast<const float*>(d2),
            down_out, n_embd, gate_rank, n_tokens, eps);
    } else {
        k_loop_ctrl_down<half><<<grid, 256, 0, stream>>>(
            inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0,
            msg_out,
            reinterpret_cast<const half*>(d0),
            reinterpret_cast<const half*>(d1),
            reinterpret_cast<const half*>(d2),
            down_out, n_embd, gate_rank, n_tokens, eps);
    }
}

// ============================================================================
// Loop Control Stage 2:
//   Weights ctrl_gf are stored transposed as [2 * gate_rank, n_embd] (gain rows 0..rank-1, forget rows rank..2*rank-1)
//   so n_embd is the contiguous inner dimension -> 100% coalesced across threads!
// ============================================================================
template <typename T>
__global__ void k_loop_ctrl_gf(
        const float* __restrict__ inp0,
        const float* __restrict__ inp1,
        const float* __restrict__ inp2,
        const float* __restrict__ msg_out,
        const float* __restrict__ down_out,
        const T* __restrict__ gf0,
        const T* __restrict__ gf1,
        const T* __restrict__ gf2,
        float* __restrict__ out_f32,
        int n_embd, int gate_rank, int64_t n_tokens) {
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    const int64_t t = blockIdx.z;

    extern __shared__ float s_down[];
    const float* d_src = down_out + (c * n_tokens + t) * gate_rank;
    for (int k = threadIdx.x; k < gate_rank; k += blockDim.x) {
        s_down[k] = d_src[k];
    }
    __syncthreads();

    if (col >= n_embd) return;

    const T* wg = (c == 0 ? gf0 : (c == 1 ? gf1 : gf2));
    const T* wf = wg + static_cast<int64_t>(gate_rank) * n_embd;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = 0; k < gate_rank; ++k) {
        const float dv = s_down[k];
        float gwk, fwk;
        if constexpr (std::is_same_v<T, float>) {
            gwk = wg[static_cast<int64_t>(k) * n_embd + col];
            fwk = wf[static_cast<int64_t>(k) * n_embd + col];
        } else {
            gwk = __half2float(wg[static_cast<int64_t>(k) * n_embd + col]);
            fwk = __half2float(wf[static_cast<int64_t>(k) * n_embd + col]);
        }
        g += gwk * dv;
        f += fwk * dv;
    }

    const float xi = (c == 0 ? inp0 : (c == 1 ? inp1 : inp2))[t * n_embd + col];
    const float mi = msg_out[(c * n_tokens + t) * n_embd + col];
    out_f32[(c * n_tokens + t) * n_embd + col] = (xi - __fmul_rn(tanhf(f), xi)) + __fmul_rn(tanhf(g), mi);
}

// k_loop_ctrl_gf + RMSNorm + Q8_1 in one launch. The norm needs the whole row's sum of squares, so each
// CTA publishes its partial and the last CTA of a (ctrl, token) row (atomic ticket) sums them in a fixed
// order (deterministic, unlike float atomics) and normalizes/quantizes the row in place.
template <typename T>
__global__ void __launch_bounds__(128) k_loop_ctrl_gf_norm(
        const float* __restrict__ inp0,
        const float* __restrict__ inp1,
        const float* __restrict__ inp2,
        const float* __restrict__ msg_out,
        const float* __restrict__ down_out,
        const T* __restrict__ gf0,
        const T* __restrict__ gf1,
        const T* __restrict__ gf2,
        const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
        float* __restrict__ out_f32,     // [n_ctrl, n_tokens, n_embd]
        block_q8_1* __restrict__ out_q8, // [n_ctrl, n_tokens, n_embd/32]
        float* __restrict__ partial_ss,  // [n_ctrl * n_tokens, gridDim.x]
        unsigned int* __restrict__ counters, // [n_ctrl * n_tokens]
        int n_embd, int gate_rank, int64_t n_tokens, float eps) {
    const int tid = threadIdx.x;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + tid;
    const int c = blockIdx.y;
    const int64_t t = blockIdx.z;
    const int64_t row = c * n_tokens + t;

    extern __shared__ float s_down[];
    const float* d_src = down_out + row * gate_rank;
    for (int k = tid; k < gate_rank; k += blockDim.x) s_down[k] = d_src[k];
    __syncthreads();

    float outv = 0.0f;
    if (col < n_embd) {
        const T* wg = (c == 0 ? gf0 : (c == 1 ? gf1 : gf2));
        const T* wf = wg + static_cast<int64_t>(gate_rank) * n_embd;
        float g = 0.0f, f = 0.0f;
        for (int k = 0; k < gate_rank; ++k) {
            const float dv = s_down[k];
            float gwk, fwk;
            if constexpr (std::is_same_v<T, float>) {
                gwk = wg[static_cast<int64_t>(k) * n_embd + col];
                fwk = wf[static_cast<int64_t>(k) * n_embd + col];
            } else {
                gwk = __half2float(wg[static_cast<int64_t>(k) * n_embd + col]);
                fwk = __half2float(wf[static_cast<int64_t>(k) * n_embd + col]);
            }
            g += gwk * dv;
            f += fwk * dv;
        }
        const float xi = (c == 0 ? inp0 : (c == 1 ? inp1 : inp2))[t * n_embd + col];
        const float mi = msg_out[row * n_embd + col];
        outv = (xi - __fmul_rn(tanhf(f), xi)) + __fmul_rn(tanhf(g), mi);
        out_f32[row * n_embd + col] = outv;
    }

    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ bool s_last;
    float ss = warp_reduce_sum(outv * outv);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        partial_ss[row * gridDim.x + blockIdx.x] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __threadfence();
        const unsigned int ticket = atomicAdd(&counters[row], 1u);
        s_last = (ticket == gridDim.x - 1);
        if (s_last) {
            counters[row] = 0u;
            __threadfence();
            float tot = 0.0f;
            for (unsigned int i = 0; i < gridDim.x; ++i) tot += __ldcg(partial_ss + row * gridDim.x + i);
            s_inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);
        }
    }
    __syncthreads();
    if (!s_last) return;

    const float* nw = (c == 0 ? nw0 : (c == 1 ? nw1 : nw2));
    norm_q8_1_row_f4(out_f32 + row * n_embd, nw, out_q8 + row * (n_embd / 32), s_inv, n_embd);
}

// row *= inv * nw (in place, nw nullable) then Q8_1 per 32 columns; 8 lanes per block (float4 each). Called by a
// whole CTA (blockDim multiple of 32).
__device__ __forceinline__ void norm_q8_1_row_f4(float* __restrict__ rowp, const float* __restrict__ nw,
                                                 block_q8_1* __restrict__ qrow, float inv, int n_embd) {
    const int n4 = n_embd >> 2;
    float4* row4 = reinterpret_cast<float4*>(rowp);
    const int iters = (n4 + blockDim.x - 1) / blockDim.x;
    for (int it = 0; it < iters; ++it) {
        const int f4 = it * blockDim.x + threadIdx.x;
        const bool valid = f4 < n4;
        float4 v = valid ? __ldcg(row4 + f4) : make_float4(0, 0, 0, 0);
        const float4 w = (valid && nw) ? reinterpret_cast<const float4*>(nw)[f4] : make_float4(1, 1, 1, 1);
        v.x *= inv * w.x; v.y *= inv * w.y; v.z *= inv * w.z; v.w *= inv * w.w;
        if (valid) row4[f4] = v;
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        const float d = amax / 127.0f;
        int8_t qv[4];
        qv[0] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.x / d));
        qv[1] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.y / d));
        qv[2] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.z / d));
        qv[3] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.w / d));
        int sum = qv[0] + qv[1] + qv[2] + qv[3];
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (valid) {
            block_q8_1* blk = qrow + (f4 >> 3);
            *reinterpret_cast<int*>(blk->qs + (f4 & 7) * 4) = *reinterpret_cast<const int*>(qv);
            if ((f4 & 7) == 0) blk->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(sum)));
        }
    }
}

// Small-batch (decode / verify) gain/forget + RMSNorm + Q8_1: 64 columns per CTA, the gate_rank reduction split
// over 8 warps (k = warp, warp + 8, ...) with 2 columns per lane (half2 / float2 loads), combined in shared memory
// in warp order. 36 CTAs per (ctrl, token) row instead of 18 CTAs of 64 serial iterations; same ticketed norm.
template <typename T>
__global__ void __launch_bounds__(256) k_loop_ctrl_gf_norm_small(
        const float* __restrict__ inp0, const float* __restrict__ inp1, const float* __restrict__ inp2,
        const float* __restrict__ msg_out, const float* __restrict__ down_out,
        const T* __restrict__ gf0, const T* __restrict__ gf1, const T* __restrict__ gf2,
        const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
        float* __restrict__ out_f32, block_q8_1* __restrict__ out_q8,
        float* __restrict__ partial_ss, unsigned int* __restrict__ counters,
        int n_embd, int gate_rank, int64_t n_tokens, float eps) {
    constexpr int NW = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.y;
    const int64_t t = blockIdx.z;
    const int64_t row = c * n_tokens + t;
    const int col0 = blockIdx.x * 64;

    __shared__ float s_down[256];
    __shared__ float2 s_g[NW][32];
    __shared__ float2 s_f[NW][32];
    for (int k = tid; k < gate_rank; k += blockDim.x) s_down[k] = down_out[row * gate_rank + k];
    __syncthreads();

    const T* wg = (c == 0 ? gf0 : (c == 1 ? gf1 : gf2)) + col0 + 2 * lane;
    const T* wf = wg + static_cast<int64_t>(gate_rank) * n_embd;
    float2 g = make_float2(0.0f, 0.0f), f = make_float2(0.0f, 0.0f);
#pragma unroll 4
    for (int k = warp; k < gate_rank; k += NW) {
        const float dv = s_down[k];
        const float2 a = ld_f2(wg + static_cast<int64_t>(k) * n_embd);
        const float2 b = ld_f2(wf + static_cast<int64_t>(k) * n_embd);
        g.x += a.x * dv; g.y += a.y * dv;
        f.x += b.x * dv; f.y += b.y * dv;
    }
    s_g[warp][lane] = g;
    s_f[warp][lane] = f;
    __syncthreads();

    __shared__ float s_red[2];
    __shared__ float s_inv;
    __shared__ bool s_last;
    float outv = 0.0f;
    if (tid < 64) {
        float gg = 0.0f, ff = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float2 a = s_g[w][tid >> 1];
            const float2 b = s_f[w][tid >> 1];
            gg += (tid & 1) ? a.y : a.x;
            ff += (tid & 1) ? b.y : b.x;
        }
        const int col = col0 + tid;
        const float xi = (c == 0 ? inp0 : (c == 1 ? inp1 : inp2))[t * n_embd + col];
        const float mi = msg_out[row * n_embd + col];
        outv = (xi - __fmul_rn(tanhf(ff), xi)) + __fmul_rn(tanhf(gg), mi);
        out_f32[row * n_embd + col] = outv;
        const float ss = warp_reduce_sum(outv * outv);
        if (lane == 0) s_red[warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        partial_ss[row * gridDim.x + blockIdx.x] = s_red[0] + s_red[1];
        __threadfence();
        const unsigned int ticket = atomicAdd(&counters[row], 1u);
        s_last = (ticket == gridDim.x - 1);
        if (s_last) {
            counters[row] = 0u;
            __threadfence();
            float tot = 0.0f;
            for (unsigned int i = 0; i < gridDim.x; ++i) tot += __ldcg(partial_ss + row * gridDim.x + i);
            s_inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);
        }
    }
    __syncthreads();
    if (!s_last) return;
    norm_q8_1_row_f4(out_f32 + row * n_embd, (c == 0 ? nw0 : (c == 1 ? nw1 : nw2)), out_q8 + row * (n_embd / 32), s_inv, n_embd);
}

// norm_q8_1_row_f4 over n_rows contiguous rows (row r scaled by inv[r]) with the float4 slots of all rows dealt
// to the CTA as one flat range, so a multi-token tail does not pay one pass per row. Needs n_embd % 32 == 0: an
// aligned group of 8 lanes then always holds one whole Q8_1 block of one row, and every element goes through
// the same expressions as in norm_q8_1_row_f4.
__device__ __forceinline__ void norm_q8_1_rows_f4(float* __restrict__ rowp, const float* __restrict__ nw,
                                                  block_q8_1* __restrict__ qrow, const float* inv, int n_rows, int n_embd) {
    const int n4 = n_embd >> 2;
    const int total = n_rows * n4;
    float4* row4 = reinterpret_cast<float4*>(rowp);
    const int iters = (total + blockDim.x - 1) / blockDim.x;
    for (int it = 0; it < iters; ++it) {
        const int idx = it * blockDim.x + threadIdx.x;
        const bool valid = idx < total;
        const int r = valid ? idx / n4 : 0;
        const int f4 = idx - r * n4;
        const float rinv = inv[r];
        float4 v = valid ? __ldcg(row4 + idx) : make_float4(0, 0, 0, 0);
        const float4 w = (valid && nw) ? reinterpret_cast<const float4*>(nw)[f4] : make_float4(1, 1, 1, 1);
        v.x *= rinv * w.x; v.y *= rinv * w.y; v.z *= rinv * w.z; v.w *= rinv * w.w;
        if (valid) row4[idx] = v;
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        const float d = amax / 127.0f;
        int8_t qv[4];
        qv[0] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.x / d));
        qv[1] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.y / d));
        qv[2] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.z / d));
        qv[3] = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(v.w / d));
        int sum = qv[0] + qv[1] + qv[2] + qv[3];
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (valid) {
            block_q8_1* blk = qrow + (idx >> 3);
            *reinterpret_cast<int*>(blk->qs + (idx & 7) * 4) = *reinterpret_cast<const int*>(qv);
            if ((idx & 7) == 0) blk->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(sum)));
        }
    }
}

// k_loop_ctrl_gf_norm_small for 2 <= n_tokens <= BM without the token grid dimension: each gain/forget weight
// pair is loaded once per k and applied to every token's down vector, with per-token float2 accumulators in
// registers. The cross-warp combine then runs token by token through the one-token kernel's shared buffers, so
// all sums keep their B = 1 order. Every CTA posts the partial sums of all its rows before its single ticket on
// counters[c * n_tokens] (the other counters of the row block stay 0), and the last CTA normalizes all rows.
template <typename T, int BM>
__global__ void __launch_bounds__(256) k_loop_ctrl_gf_norm_small_multi(
        const float* __restrict__ inp0, const float* __restrict__ inp1, const float* __restrict__ inp2,
        const float* __restrict__ msg_out, const float* __restrict__ down_out,
        const T* __restrict__ gf0, const T* __restrict__ gf1, const T* __restrict__ gf2,
        const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
        float* __restrict__ out_f32, block_q8_1* __restrict__ out_q8,
        float* __restrict__ partial_ss, unsigned int* __restrict__ counters,
        int n_embd, int gate_rank, int n_tokens, float eps) {
    constexpr int NW = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.y;
    const int64_t row0 = static_cast<int64_t>(c) * n_tokens;
    const int col0 = blockIdx.x * 64;

    __shared__ float s_down[BM][256];
    __shared__ float2 s_g[NW][32];
    __shared__ float2 s_f[NW][32];
    for (int i = tid; i < n_tokens * gate_rank; i += blockDim.x) {
        const int b = i / gate_rank;
        s_down[b][i - b * gate_rank] = down_out[row0 * gate_rank + i];
    }
    __syncthreads();

    const T* wg = (c == 0 ? gf0 : (c == 1 ? gf1 : gf2)) + col0 + 2 * lane;
    const T* wf = wg + static_cast<int64_t>(gate_rank) * n_embd;
    float2 g[BM], f[BM];
#pragma unroll
    for (int b = 0; b < BM; ++b) { g[b] = make_float2(0.0f, 0.0f); f[b] = make_float2(0.0f, 0.0f); }
    for (int k = warp; k < gate_rank; k += NW) {
        const float2 a = ld_f2(wg + static_cast<int64_t>(k) * n_embd);
        const float2 bw = ld_f2(wf + static_cast<int64_t>(k) * n_embd);
#pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (b < n_tokens) {
                const float dv = s_down[b][k];
                g[b].x += a.x * dv; g[b].y += a.y * dv;
                f[b].x += bw.x * dv; f[b].y += bw.y * dv;
            }
        }
    }

    __shared__ float s_red[BM][2];
    const float* xin = (c == 0 ? inp0 : (c == 1 ? inp1 : inp2));
#pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b < n_tokens) {
            s_g[warp][lane] = g[b];
            s_f[warp][lane] = f[b];
            __syncthreads();
            if (tid < 64) {
                float gg = 0.0f, ff = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    const float2 a = s_g[w][tid >> 1];
                    const float2 bw = s_f[w][tid >> 1];
                    gg += (tid & 1) ? a.y : a.x;
                    ff += (tid & 1) ? bw.y : bw.x;
                }
                const int64_t row = row0 + b;
                const int col = col0 + tid;
                const float xi = xin[static_cast<int64_t>(b) * n_embd + col];
                const float mi = msg_out[row * n_embd + col];
                const float outv = (xi - __fmul_rn(tanhf(ff), xi)) + __fmul_rn(tanhf(gg), mi);
                out_f32[row * n_embd + col] = outv;
                const float ss = warp_reduce_sum(outv * outv);
                if (lane == 0) s_red[b][warp] = ss;
            }
            __syncthreads();
        }
    }

    __shared__ float s_inv[BM];
    __shared__ bool s_last;
    if (tid == 0) {
        for (int b = 0; b < n_tokens; ++b) partial_ss[(row0 + b) * gridDim.x + blockIdx.x] = s_red[b][0] + s_red[b][1];
        __threadfence();
        const unsigned int ticket = atomicAdd(&counters[row0], 1u);
        s_last = (ticket == gridDim.x - 1);
        if (s_last) counters[row0] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < n_tokens) {
        const int64_t row = row0 + tid;
        float tot = 0.0f;
        for (unsigned int i = 0; i < gridDim.x; ++i) tot += __ldcg(partial_ss + row * gridDim.x + i);
        s_inv[tid] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    norm_q8_1_rows_f4(out_f32 + row0 * n_embd, (c == 0 ? nw0 : (c == 1 ? nw1 : nw2)), out_q8 + row0 * (n_embd / 32),
                      s_inv, n_tokens, n_embd);
}

// Batched norm + q8_1 for n_ctrl vectors with potentially distinct norm weights
__global__ void k_norm_q8_1_multi(
        const float* __restrict__ x_multi, // [n_ctrl, n_tokens, n_embd]
        const float* __restrict__ w0,
        const float* __restrict__ w1,
        const float* __restrict__ w2,
        float* __restrict__ y_f32,
        block_q8_1* __restrict__ y_q8,
        int n_embd, int64_t n_tokens, float eps) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const float* xr = x_multi + (c * n_tokens + t) * n_embd;
    const float* w = (c == 0 ? w0 : (c == 1 ? w1 : w2));
    float* yr = y_f32 ? (y_f32 + (c * n_tokens + t) * n_embd) : nullptr;

    float ss = 0.0f;
    for (int col = tid; col < n_embd; col += blockDim.x) {
        float v = xr[col];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_part[32];
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_part[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_part[0];

    const int64_t nb = (n_embd + 31) / 32;
    block_q8_1* qb = y_q8 + (c * n_tokens + t) * nb;
    for (int64_t blk = warp; blk < nb; blk += nwarps) {
        const int col = static_cast<int>(blk * 32 + lane);
        float v = 0.0f;
        if (col < n_embd) {
            v = xr[col] * inv_rms * (w ? w[col] : 1.0f);
            if (yr) yr[col] = v;
        }
        quantize_q8_1_lane(v, qb + blk, lane);
    }
}

void launch_norm_q8_1_multi(
        const float* x_multi,
        const float* w0, const float* w1, const float* w2,
        float* y_f32, block_q8_1* y_q8_1,
        int n_ctrl, int n_embd, int64_t n_tokens, float eps, cudaStream_t stream) {
    dim3 ngrid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_ctrl));
    k_norm_q8_1_multi<<<ngrid, 256, 0, stream>>>(
        x_multi, w0, w1 ? w1 : w0, w2 ? w2 : w0,
        y_f32, y_q8_1, n_embd, n_tokens, eps);
}

void launch_loop_ctrl_stage2_norm_q8_1(
        const float* inp0, const float* inp1, const float* inp2,
        const float* msg_out,
        const float* down_out,
        const void* const* ctrl_gf,
        ScalarDType ctrl_dtype,
        const float* norm_w0, const float* norm_w1, const float* norm_w2,
        float* out_f32,
        block_q8_1* out_q8_1,
        int n_ctrl, int n_embd, int gate_rank, int64_t n_tokens, float eps,
        cudaStream_t stream, float* partial_ss, unsigned int* counters, const PrefillGemm& gemm,
        bool small_any_batch) {
    const size_t need2 = (2 * static_cast<size_t>(n_tokens) + 2 * gate_rank) * n_embd * sizeof(float);
    if (gemm.usable(n_tokens) && gemm.scratch_bytes >= need2 && (n_embd % 32) == 0) {
        // [gain | forget] = down[c] (n_tokens x rank) . Wgf[c] (rank x E, two stacked halves) as a 2-batch SGEMM,
        // then the gated mix + RMSNorm + Q8_1 per row.
        float* GF = reinterpret_cast<float*>(gemm.scratch);
        float* Wf = GF + 2 * static_cast<size_t>(n_tokens) * n_embd;
        const float* inps[3] = {inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0};
        const float* nws[3] = {norm_w0, norm_w1 ? norm_w1 : norm_w0, norm_w2 ? norm_w2 : norm_w0};
        const float one = 1.0f, zero = 0.0f;
        for (int c = 0; c < n_ctrl; ++c) {
            const float* W = widen_weight_f32(ctrl_gf[c], ctrl_dtype != ScalarDType::F32,
                                              2 * static_cast<int64_t>(gate_rank) * n_embd, Wf, stream);
            cublasSgemmStridedBatched(gemm.handle, CUBLAS_OP_N, CUBLAS_OP_N, n_embd, static_cast<int>(n_tokens), gate_rank,
                                      &one, W, n_embd, static_cast<long long>(gate_rank) * n_embd,
                                      down_out + c * n_tokens * gate_rank, gate_rank, 0,
                                      &zero, GF, n_embd, static_cast<long long>(n_tokens) * n_embd, 2);
            k_ctrl_gf_apply_norm<<<static_cast<unsigned int>(n_tokens), 256, 0, stream>>>(
                GF, GF + static_cast<size_t>(n_tokens) * n_embd, inps[c], msg_out + c * n_tokens * n_embd, nws[c],
                out_f32 + c * n_tokens * n_embd, out_q8_1 + c * n_tokens * (n_embd / 32), n_embd, eps);
        }
        return;
    }
    dim3 grid(static_cast<unsigned int>((n_embd + 127) / 128),
              static_cast<unsigned int>(n_ctrl),
              static_cast<unsigned int>(n_tokens));
    const size_t smem = static_cast<size_t>(gate_rank) * sizeof(float);
    const void* g0 = ctrl_gf[0];
    const void* g1 = n_ctrl > 1 ? ctrl_gf[1] : g0;
    const void* g2 = n_ctrl > 2 ? ctrl_gf[2] : g0;
    if (ctrl_dtype != ScalarDType::F32 && partial_ss != nullptr && counters != nullptr && (n_embd % 64) == 0 &&
        (n_tokens <= 16 || small_any_batch) && gate_rank <= 256) {
        const float* w1n = norm_w1 ? norm_w1 : norm_w0;
        const float* w2n = norm_w2 ? norm_w2 : norm_w0;
        const float* i1 = inp1 ? inp1 : inp0;
        const float* i2 = inp2 ? inp2 : inp0;
        if (n_tokens >= 2 && n_tokens <= 16) {
            const dim3 gm(static_cast<unsigned int>(n_embd / 64), static_cast<unsigned int>(n_ctrl));
            const half* h0 = reinterpret_cast<const half*>(g0);
            const half* h1 = reinterpret_cast<const half*>(g1);
            const half* h2 = reinterpret_cast<const half*>(g2);
            const int nt = static_cast<int>(n_tokens);
#define INK_GF_MULTI(BM) k_loop_ctrl_gf_norm_small_multi<half, BM><<<gm, 256, 0, stream>>>(inp0, i1, i2, msg_out, down_out, \
                h0, h1, h2, norm_w0, w1n, w2n, out_f32, out_q8_1, partial_ss, counters, n_embd, gate_rank, nt, eps)
            if (nt <= 4) INK_GF_MULTI(4);
            else if (nt <= 8) INK_GF_MULTI(8);
            else INK_GF_MULTI(16);
#undef INK_GF_MULTI
            return;
        }
        dim3 g(static_cast<unsigned int>(n_embd / 64), static_cast<unsigned int>(n_ctrl), static_cast<unsigned int>(n_tokens));
        k_loop_ctrl_gf_norm_small<half><<<g, 256, 0, stream>>>(inp0, i1, i2, msg_out, down_out,
            reinterpret_cast<const half*>(g0), reinterpret_cast<const half*>(g1), reinterpret_cast<const half*>(g2),
            norm_w0, w1n, w2n, out_f32, out_q8_1, partial_ss, counters, n_embd, gate_rank, n_tokens, eps);
        return;
    }
    if (partial_ss != nullptr && counters != nullptr && (n_embd % 32) == 0) {
        const float* w0n = norm_w0;
        const float* w1n = norm_w1 ? norm_w1 : norm_w0;
        const float* w2n = norm_w2 ? norm_w2 : norm_w0;
        if (ctrl_dtype == ScalarDType::F32) {
            k_loop_ctrl_gf_norm<float><<<grid, 128, smem, stream>>>(
                inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0, msg_out, down_out,
                reinterpret_cast<const float*>(g0), reinterpret_cast<const float*>(g1), reinterpret_cast<const float*>(g2),
                w0n, w1n, w2n, out_f32, out_q8_1, partial_ss, counters, n_embd, gate_rank, n_tokens, eps);
        } else {
            k_loop_ctrl_gf_norm<half><<<grid, 128, smem, stream>>>(
                inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0, msg_out, down_out,
                reinterpret_cast<const half*>(g0), reinterpret_cast<const half*>(g1), reinterpret_cast<const half*>(g2),
                w0n, w1n, w2n, out_f32, out_q8_1, partial_ss, counters, n_embd, gate_rank, n_tokens, eps);
        }
        return;
    }
    if (ctrl_dtype == ScalarDType::F32) {
        k_loop_ctrl_gf<float><<<grid, 128, smem, stream>>>(
            inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0,
            msg_out, down_out,
            reinterpret_cast<const float*>(g0),
            reinterpret_cast<const float*>(g1),
            reinterpret_cast<const float*>(g2),
            out_f32, n_embd, gate_rank, n_tokens);
    } else {
        k_loop_ctrl_gf<half><<<grid, 128, smem, stream>>>(
            inp0, inp1 ? inp1 : inp0, inp2 ? inp2 : inp0,
            msg_out, down_out,
            reinterpret_cast<const half*>(g0),
            reinterpret_cast<const half*>(g1),
            reinterpret_cast<const half*>(g2),
            out_f32, n_embd, gate_rank, n_tokens);
    }

    dim3 ngrid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_ctrl));
    k_norm_q8_1_multi<<<ngrid, 256, 0, stream>>>(
        out_f32, norm_w0, norm_w1 ? norm_w1 : norm_w0, norm_w2 ? norm_w2 : norm_w0,
        out_f32, out_q8_1, n_embd, n_tokens, eps);
}

// ============================================================================
// Fused QKV Post-Projection:
//   Block layout: blockIdx.x in [0 .. 2*n_head + 2*n_head_kv - 1]
//     [0 .. n_head - 1]:                         Q head clip (+ tau)
//     [n_head .. 2*n_head - 1]:                  R head clip (+ tau)
//     [2*n_head .. 2*n_head + n_head_kv - 1]:    K conv + state + clip + KV_write
//     [2*n_head + n_head_kv .. end]:             V conv + state + rms_norm + KV_write
//   Handles any n_tokens >= 1 sequentially per KV head across tokens so conv state is exact!
// ============================================================================
// The quantized writers give each warp iteration (32 channels of one head) one group, and keep 32 lanes active.
static void check_kv_write_shape(KVCacheType kv_type, int head_dim) {
    if (kv_type != KVCacheType::F16 && head_dim % kKVQuantGroup != 0) {
        throw std::runtime_error("--kv-dtype " + std::string(kv_cache_type_name(kv_type)) + " needs head_dim % 32 == 0 (head_dim=" +
                                 std::to_string(head_dim) + ")");
    }
}

// The conv kernels keep the n_conv - 1 past taps in float[7] register arrays, and the K/V post-proj kernels
// give each of 32 lanes up to 4 channels of a head (hist[4][7]); larger shapes would index past them.
static void check_conv_taps(const char* fn, int n_conv) {
    if (n_conv < 1 || n_conv > 8) {
        throw std::runtime_error(std::string(fn) + ": n_conv must be in [1, 8] (n_conv=" + std::to_string(n_conv) + ")");
    }
}

static void check_qkv_post_proj_shape(const char* fn, int head_dim, int n_conv) {
    check_conv_taps(fn, n_conv);
    if (head_dim < 1 || head_dim > 128) {
        throw std::runtime_error(std::string(fn) + ": head_dim must be in [1, 128] (head_dim=" + std::to_string(head_dim) + ")");
    }
}

struct QkvProjFuse {
    const void* w_sink = nullptr; // [n_head, n_embd]
    const void* w_kc = nullptr;   // [n_conv * n_head_kv, n_embd]
    const void* w_vc = nullptr;
    bool w_f16 = true;
    const float* x0 = nullptr;    // [n_tokens, n_embd] inputs for sink / k taps / v taps
    const float* x1 = nullptr;
    const float* x2 = nullptr;
    int n_embd = 0;
};

template <KVCacheType KV_T>
__global__ void k_qkv_post_proj(
        const float* Q_in,
        const float* R_in,
        float* Q_out,
        float* R_out,
        const float* __restrict__ Kproj,
        const float* __restrict__ Vproj,
        int64_t q_in_stride,
        int64_t r_in_stride,
        int64_t k_in_stride,
        int64_t v_in_stride,
        const float* __restrict__ q_clip,
        const float* __restrict__ rel_clip,
        const float* __restrict__ k_conv_w,
        const float* __restrict__ v_conv_w,
        const float* k_taps, // no __restrict__: written by the fused prologue, then read (must not use the nc path)
        const float* v_taps,
        float* __restrict__ k_conv_state,
        float* __restrict__ v_conv_state,
        uint8_t* __restrict__ k_cache,
        uint8_t* __restrict__ v_cache,
        const int32_t* __restrict__ d_pos,
        int64_t n_tokens, int cache_len, bool is_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip_val, float rel_clip_val, float rms_eps,
        int log_floor, float log_alpha,
        QkvProjFuse fz, float* __restrict__ sinks_out,
        float* __restrict__ k_hist, float* __restrict__ v_hist,
        const int32_t* __restrict__ block_table, int max_blocks) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    // Optional prologue (all threads of the block): the per-head sink logit for Q blocks and the n_conv
    // dynamic conv taps for K/V blocks, which used to be three tiny dense GEMV launches per layer.
    if (fz.w_sink != nullptr) {
        const bool is_qb = bid < n_head;
        const bool is_kb = bid >= 2 * n_head && bid < 2 * n_head + n_head_kv;
        const bool is_vb = bid >= 2 * n_head + n_head_kv;
        const void* W = nullptr;
        const float* xin = nullptr;
        float* out = nullptr;
        int rows = 0, row0 = 0, out_stride = 0;
        if (is_qb) { W = fz.w_sink; xin = fz.x0; out = sinks_out; rows = 1; row0 = bid; out_stride = n_head; }
        else if (is_kb && k_taps) { W = fz.w_kc; xin = fz.x1; out = const_cast<float*>(k_taps); rows = n_conv; row0 = (bid - 2 * n_head) * n_conv; out_stride = n_head_kv * n_conv; }
        else if (is_vb && v_taps) { W = fz.w_vc; xin = fz.x2; out = const_cast<float*>(v_taps); rows = n_conv; row0 = (bid - 2 * n_head - n_head_kv) * n_conv; out_stride = n_head_kv * n_conv; }
        __shared__ float s_dot[4][8];
        const int n4 = fz.n_embd >> 2;
        for (int64_t t = 0; t < n_tokens && W; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + t * fz.n_embd);
            // All rows advance together (x loaded once per chunk, up to 8 independent weight loads in flight);
            // each row's own accumulation order is the same as one row at a time.
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int c = tid; c < n4; c += blockDim.x) {
                const float4 xv = x4[c];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        if (fz.w_f16) {
                            const uint2 wr = reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
                            const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
                            acc[r] += lo.x * xv.x + lo.y * xv.y + hi.x * xv.z + hi.y * xv.w;
                        } else {
                            const float4 wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < rows) {
                    const float a = warp_reduce_sum(acc[r]);
                    if ((tid & 31) == 0) s_dot[tid >> 5][r] = a;
                }
            }
            __syncthreads();
            if (tid < rows) out[t * out_stride + row0 + tid] = s_dot[0][tid] + s_dot[1][tid] + s_dot[2][tid] + s_dot[3][tid];
            __syncthreads();
        }
        if (tid >= 32) return;
    }

    auto get_tau = [&](int32_t pos) -> float {
        if (is_swa) return 1.0f;
        float r = static_cast<float>(pos + 1) / static_cast<float>(log_floor);
        return 1.0f + log_alpha * logf(fmaxf(1.0f, r));
    };

    if (bid < n_head) {
        // Q head clip (+ tau)
        const int h = bid;
        const int q_dim = n_head * head_dim;
        const float* sc = q_clip + h * head_dim;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float tau = get_tau(d_pos[t]);
            const float* qr_in = Q_in + t * q_in_stride + h * head_dim;
            float* qr_out = Q_out + t * q_dim + h * head_dim;
            float ss = 0.0f;
            float vals[4]; // supports head_dim up to 128 with 32 threads
            int vi = 0;
            for (int c = tid; c < head_dim; c += 32) {
                float y = qr_in[c] * sc[c];
                vals[vi++] = y;
                ss += __fmul_rn(y, y);
            }
            ss = warp_reduce_sum(ss);
            const float factor = fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
            vi = 0;
            for (int c = tid; c < head_dim; c += 32) {
                qr_out[c] = vals[vi++] * factor;
            }
        }
        return;
    }

    if (bid < 2 * n_head) {
        // R head clip (+ tau)
        const int h = bid - n_head;
        const int r_dim = n_head * n_rel;
        const float* sc = rel_clip + h * n_rel;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float tau = get_tau(d_pos[t]);
            const float* rr_in = R_in + t * r_in_stride + h * n_rel;
            float* rr_out = R_out + t * r_dim + h * n_rel;
            float ss = 0.0f;
            float val = 0.0f;
            if (tid < n_rel) {
                val = rr_in[tid] * sc[tid];
                ss = __fmul_rn(val, val);
            }
            ss = warp_reduce_sum(ss);
            const float factor = fminf(1.0f, rel_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
            if (tid < n_rel) {
                rr_out[tid] = val * factor;
            }
        }
        return;
    }

    const bool is_k = (bid < 2 * n_head + n_head_kv);
    const int hk = is_k ? (bid - 2 * n_head) : (bid - 2 * n_head - n_head_kv);
    const float* proj = is_k ? Kproj : Vproj;
    const int64_t proj_stride = is_k ? k_in_stride : v_in_stride;
    const float* cw = is_k ? k_conv_w : v_conv_w;
    const float* taps = is_k ? k_taps : v_taps;
    float* cstate = is_k ? k_conv_state : v_conv_state;
    uint8_t* kv_cache = is_k ? k_cache : v_cache;
    const int64_t kv_row = kv_row_bytes(KV_T, static_cast<int64_t>(n_head_kv) * head_dim);
    const int64_t kv_data = kv_data_bytes_per_row(KV_T, static_cast<int64_t>(n_head_kv) * head_dim);
    const float scale = rsqrtf(static_cast<float>((taps ? 2 : 1) * n_conv + 1));

    // Each thread handles channels c = tid, tid + 32, ... within head hk (up to 4 channels for head_dim=128)
    // Maintain ring history of (n_conv - 1) <= 7 per channel in registers
    float hist[4][7];
    const int n_past = n_conv - 1;
    int ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        const int ch = hk * head_dim + c;
        for (int j = 0; j < n_past; ++j) {
            hist[ch_idx][j] = cstate[ch * n_past + j];
        }
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int32_t pos = d_pos[t];
        const int32_t slot = kv_phys_row(pos, cache_len, is_swa, block_table, max_blocks);

        float out_vals[4];
        float ss = 0.0f;
        ch_idx = 0;
        for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
            const int ch = hk * head_dim + c;
            const float x_cur = proj[t * proj_stride + ch];
            float* hist_out = is_k ? k_hist : v_hist;
            if (hist_out) hist_out[t * (n_head_kv * head_dim) + ch] = x_cur;
            float sumf = 0.0f;
            for (int j = 0; j < n_past; ++j) {
                sumf += hist[ch_idx][j] * cw[ch * n_conv + j];
            }
            sumf += x_cur * cw[ch * n_conv + n_past];

            if (taps) {
                const float* tp = taps + (t * n_head_kv + hk) * n_conv;
                sumf += __fmul_rn(x_cur, tp[0]);
                for (int lag = 1; lag < n_conv; ++lag) {
                    sumf += __fmul_rn(hist[ch_idx][n_past - lag], tp[lag]);
                }
            }

            const float conv_y = (x_cur + sumf) * scale;
            out_vals[ch_idx] = conv_y;
            ss += __fmul_rn(conv_y, conv_y);

            // Shift history
            for (int j = 0; j < n_past - 1; ++j) {
                hist[ch_idx][j] = hist[ch_idx][j + 1];
            }
            if (n_past > 0) hist[ch_idx][n_past - 1] = x_cur;
        }

        ss = warp_reduce_sum(ss);
        const float factor = is_k ? fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f))
                                  : rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);

        uint8_t* dst_row = kv_cache + static_cast<int64_t>(slot) * kv_row;
        ch_idx = 0;
        for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
            kv_write_warp_group<KV_T>(dst_row, kv_data, hk * head_dim + c, out_vals[ch_idx] * factor);
        }
    }

    // Store updated conv state
    ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        const int ch = hk * head_dim + c;
        for (int j = 0; j < n_past; ++j) {
            cstate[ch * n_past + j] = hist[ch_idx][j];
        }
    }
}

__device__ __forceinline__ float conv_tap_input(const float* __restrict__ x, int64_t x_stride, const float* state,
                                                int ch, int n_past, int64_t tau);
void launch_conv_state_tail_kv(const float* k_x, int64_t k_stride, const float* v_x, int64_t v_stride,
                               float* k_state, float* v_state, int n_ch, int64_t n_tokens, int n_conv, cudaStream_t stream);

// Token-parallel form of k_qkv_post_proj for n_tokens >= 2 (verify, prefill): grid (blocks, n_tokens). Q/R clips
// are per token anyway; the K/V short conv reads its taps from the batch rows (tau >= 0) or the read-only conv
// state (tau < 0), so no CTA writes state another CTA reads, and the conv states are advanced by
// k_conv_state_tail_kv afterwards. The fused prologue (sinks, dynamic taps) only ever produces token t's values
// for token t, so each (block, t) CTA computes its own with the 128-thread reduction of k_qkv_post_proj. Every
// per-token statement mirrors the sequential kernel, which keeps verify rows bitwise equal to B = 1 decode.
template <KVCacheType KV_T>
__global__ void k_qkv_post_proj_tp(
        const float* Q_in, const float* R_in, float* Q_out, float* R_out,
        const float* __restrict__ Kproj, const float* __restrict__ Vproj,
        int64_t q_in_stride, int64_t r_in_stride, int64_t k_in_stride, int64_t v_in_stride,
        const float* __restrict__ q_clip, const float* __restrict__ rel_clip,
        const float* __restrict__ k_conv_w, const float* __restrict__ v_conv_w,
        const float* k_taps, const float* v_taps, // written by the fused prologue, then read (no nc path)
        const float* __restrict__ k_conv_state, const float* __restrict__ v_conv_state,
        uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
        const int32_t* __restrict__ d_pos,
        int cache_len, bool is_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip_val, float rel_clip_val, float rms_eps,
        int log_floor, float log_alpha, QkvProjFuse fz, float* __restrict__ sinks_out,
        float* __restrict__ k_hist, float* __restrict__ v_hist,
        const int32_t* __restrict__ block_table, int max_blocks) {
    const int bid = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x;

    if (fz.w_sink != nullptr) {
        const bool is_qb = bid < n_head;
        const bool is_kb = bid >= 2 * n_head && bid < 2 * n_head + n_head_kv;
        const bool is_vb = bid >= 2 * n_head + n_head_kv;
        const void* W = nullptr;
        const float* xin = nullptr;
        float* out = nullptr;
        int rows = 0, row0 = 0, out_stride = 0;
        if (is_qb) { W = fz.w_sink; xin = fz.x0; out = sinks_out; rows = 1; row0 = bid; out_stride = n_head; }
        else if (is_kb && k_taps) { W = fz.w_kc; xin = fz.x1; out = const_cast<float*>(k_taps); rows = n_conv; row0 = (bid - 2 * n_head) * n_conv; out_stride = n_head_kv * n_conv; }
        else if (is_vb && v_taps) { W = fz.w_vc; xin = fz.x2; out = const_cast<float*>(v_taps); rows = n_conv; row0 = (bid - 2 * n_head - n_head_kv) * n_conv; out_stride = n_head_kv * n_conv; }
        __shared__ float s_dot[4][8];
        const int n4 = fz.n_embd >> 2;
        if (W) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + t * fz.n_embd);
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int c = tid; c < n4; c += blockDim.x) {
                const float4 xv = x4[c];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        if (fz.w_f16) {
                            const uint2 wr = reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
                            const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
                            acc[r] += lo.x * xv.x + lo.y * xv.y + hi.x * xv.z + hi.y * xv.w;
                        } else {
                            const float4 wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < rows) {
                    const float a = warp_reduce_sum(acc[r]);
                    if ((tid & 31) == 0) s_dot[tid >> 5][r] = a;
                }
            }
            __syncthreads();
            if (tid < rows) out[t * out_stride + row0 + tid] = s_dot[0][tid] + s_dot[1][tid] + s_dot[2][tid] + s_dot[3][tid];
            __syncthreads();
        }
        if (tid >= 32) return;
    }

    auto get_tau = [&](int32_t pos) -> float {
        if (is_swa) return 1.0f;
        float r = static_cast<float>(pos + 1) / static_cast<float>(log_floor);
        return 1.0f + log_alpha * logf(fmaxf(1.0f, r));
    };

    if (bid < n_head) {
        const int h = bid;
        const int q_dim = n_head * head_dim;
        const float* sc = q_clip + h * head_dim;
        const float tau = get_tau(d_pos[t]);
        const float* qr_in = Q_in + t * q_in_stride + h * head_dim;
        float* qr_out = Q_out + t * q_dim + h * head_dim;
        float ss = 0.0f;
        float vals[4];
        int vi = 0;
        for (int c = tid; c < head_dim; c += 32) {
            float y = qr_in[c] * sc[c];
            vals[vi++] = y;
            ss += __fmul_rn(y, y);
        }
        ss = warp_reduce_sum(ss);
        const float factor = fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
        vi = 0;
        for (int c = tid; c < head_dim; c += 32) qr_out[c] = vals[vi++] * factor;
        return;
    }
    if (bid < 2 * n_head) {
        const int h = bid - n_head;
        const int r_dim = n_head * n_rel;
        const float* sc = rel_clip + h * n_rel;
        const float tau = get_tau(d_pos[t]);
        const float* rr_in = R_in + t * r_in_stride + h * n_rel;
        float* rr_out = R_out + t * r_dim + h * n_rel;
        float ss = 0.0f;
        float val = 0.0f;
        if (tid < n_rel) {
            val = rr_in[tid] * sc[tid];
            ss = __fmul_rn(val, val);
        }
        ss = warp_reduce_sum(ss);
        const float factor = fminf(1.0f, rel_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
        if (tid < n_rel) rr_out[tid] = val * factor;
        return;
    }

    const bool is_k = (bid < 2 * n_head + n_head_kv);
    const int hk = is_k ? (bid - 2 * n_head) : (bid - 2 * n_head - n_head_kv);
    const float* proj = is_k ? Kproj : Vproj;
    const int64_t proj_stride = is_k ? k_in_stride : v_in_stride;
    const float* cw = is_k ? k_conv_w : v_conv_w;
    const float* taps = is_k ? k_taps : v_taps;
    const float* cstate = is_k ? k_conv_state : v_conv_state;
    float* hist_out = is_k ? k_hist : v_hist;
    uint8_t* kv_cache = is_k ? k_cache : v_cache;
    const float scale = rsqrtf(static_cast<float>((taps ? 2 : 1) * n_conv + 1));
    const int n_past = n_conv - 1;
    const int32_t pos = d_pos[t];
    const int32_t slot = kv_phys_row(pos, cache_len, is_swa, block_table, max_blocks);
    const int64_t kv_dim = static_cast<int64_t>(n_head_kv) * head_dim;

    float out_vals[4];
    float ss = 0.0f;
    int ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        const int ch = hk * head_dim + c;
        float hist[7];
        for (int j = 0; j < n_past; ++j) hist[j] = conv_tap_input(proj, proj_stride, cstate, ch, n_past, t - n_past + j);
        const float x_cur = proj[t * proj_stride + ch];
        if (hist_out) hist_out[t * kv_dim + ch] = x_cur;
        float sumf = 0.0f;
        for (int j = 0; j < n_past; ++j) sumf += hist[j] * cw[ch * n_conv + j];
        sumf += x_cur * cw[ch * n_conv + n_past];
        if (taps) {
            const float* tp = taps + (t * n_head_kv + hk) * n_conv;
            sumf += __fmul_rn(x_cur, tp[0]);
            for (int lag = 1; lag < n_conv; ++lag) sumf += __fmul_rn(hist[n_past - lag], tp[lag]);
        }
        const float conv_y = (x_cur + sumf) * scale;
        out_vals[ch_idx] = conv_y;
        ss += __fmul_rn(conv_y, conv_y);
    }
    ss = warp_reduce_sum(ss);
    const float factor = is_k ? fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f))
                              : rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);
    uint8_t* dst_row = kv_cache + static_cast<int64_t>(slot) * kv_row_bytes(KV_T, kv_dim);
    ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        kv_write_warp_group<KV_T>(dst_row, kv_data_bytes_per_row(KV_T, kv_dim), hk * head_dim + c, out_vals[ch_idx] * factor);
    }
}

bool launch_qkv_post_proj(
        const float* Q_in, const float* R_in,
        float* Q_out, float* R_out,
        const float* Kproj, const float* Vproj,
        int64_t q_in_stride, int64_t r_in_stride,
        int64_t k_in_stride, int64_t v_in_stride,
        const float* q_clip, const float* rel_clip,
        const float* k_conv_w, const float* v_conv_w,
        const float* k_taps, const float* v_taps,
        float* k_conv_state, float* v_conv_state,
        void* k_cache, void* v_cache,
        const int32_t* d_pos, int64_t n_tokens,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip, float rel_clip_val, float rms_eps,
        int log_floor, float log_alpha,
        cudaStream_t stream,
        const PackedWeight* w_sink, const PackedWeight* w_kc, const PackedWeight* w_vc,
        const float* x0, const float* x1, const float* x2, float* sinks_out,
        float* k_hist, float* v_hist, KVCacheType kv_type, const int32_t* block_table, int max_blocks) {
    (void)n_swa;
    check_qkv_post_proj_shape("launch_qkv_post_proj", head_dim, n_conv);
    check_kv_write_shape(kv_type, head_dim);
    uint8_t* kc = static_cast<uint8_t*>(k_cache);
    uint8_t* vc = static_cast<uint8_t*>(v_cache);
    int grid = 2 * n_head + 2 * n_head_kv;
    QkvProjFuse fz;
    int threads = 32;
    if (w_sink != nullptr && sinks_out != nullptr) {
        const auto dense_ok = [&](const PackedWeight* w, int rows) {
            return w && w->is_valid() && (w->type == QuantType::F16 || w->type == QuantType::F32) &&
                   w->M == rows && (w->K % 4) == 0 && w->type == w_sink->type;
        };
        const int n_embd = static_cast<int>(w_sink->K);
        const bool taps_ok = (k_taps == nullptr) ||
                             (dense_ok(w_kc, n_conv * n_head_kv) && dense_ok(w_vc, n_conv * n_head_kv) && w_kc->K == n_embd && w_vc->K == n_embd);
        if (dense_ok(w_sink, n_head) && taps_ok) {
            fz.w_sink = w_sink->data;
            fz.w_kc = k_taps ? w_kc->data : nullptr;
            fz.w_vc = v_taps ? w_vc->data : nullptr;
            fz.w_f16 = (w_sink->type == QuantType::F16);
            fz.x0 = x0; fz.x1 = x1; fz.x2 = x2;
            fz.n_embd = n_embd;
            threads = 128;
        } else {
            return false;
        }
    }
    if (n_tokens >= 2 && n_tokens <= 65535) {
        const dim3 tgrid(grid, static_cast<unsigned int>(n_tokens));
#define INK_QKV_TP(T) k_qkv_post_proj_tp<T><<<tgrid, threads, 0, stream>>>( \
            Q_in, R_in, Q_out, R_out, Kproj, Vproj, q_in_stride, r_in_stride, k_in_stride, v_in_stride, \
            q_clip, rel_clip, k_conv_w, v_conv_w, k_taps, v_taps, k_conv_state, v_conv_state, kc, vc, \
            d_pos, cache_len, is_swa, n_head, n_head_kv, head_dim, n_rel, n_conv, \
            qk_clip, rel_clip_val, rms_eps, log_floor, log_alpha, fz, sinks_out, k_hist, v_hist, block_table, max_blocks)
        switch (kv_type) {
            case KVCacheType::F16: INK_QKV_TP(KVCacheType::F16); break;
            case KVCacheType::INT8: INK_QKV_TP(KVCacheType::INT8); break;
            case KVCacheType::INT4: INK_QKV_TP(KVCacheType::INT4); break;
        }
#undef INK_QKV_TP
        launch_conv_state_tail_kv(Kproj, k_in_stride, Vproj, v_in_stride, k_conv_state, v_conv_state,
                                  n_head_kv * head_dim, n_tokens, n_conv, stream);
        return true;
    }
#define INK_QKV_SEQ(T) k_qkv_post_proj<T><<<grid, threads, 0, stream>>>( \
        Q_in, R_in, Q_out, R_out, Kproj, Vproj, q_in_stride, r_in_stride, k_in_stride, v_in_stride, \
        q_clip, rel_clip, k_conv_w, v_conv_w, k_taps, v_taps, k_conv_state, v_conv_state, kc, vc, \
        d_pos, n_tokens, cache_len, is_swa, n_head, n_head_kv, head_dim, n_rel, n_conv, \
        qk_clip, rel_clip_val, rms_eps, log_floor, log_alpha, fz, sinks_out, k_hist, v_hist, block_table, max_blocks)
    switch (kv_type) {
        case KVCacheType::F16: INK_QKV_SEQ(KVCacheType::F16); break;
        case KVCacheType::INT8: INK_QKV_SEQ(KVCacheType::INT8); break;
        case KVCacheType::INT4: INK_QKV_SEQ(KVCacheType::INT4); break;
    }
#undef INK_QKV_SEQ
    return true;
}

// Multi-sequence decode: grid (blocks, n_tokens), token t = blockIdx.y owns sequence slot_ids[t] (distinct), so no
// CTA reads state another CTA writes. Every statement mirrors k_qkv_post_proj at n_tokens == 1 (fused prologue
// included), which makes each token bitwise equal to a single-sequence decode step.
template <KVCacheType KV_T>
__global__ void k_qkv_post_proj_slots(
        const float* Q_in, const float* R_in, float* Q_out, float* R_out,
        const float* __restrict__ Kproj, const float* __restrict__ Vproj,
        int64_t q_in_stride, int64_t r_in_stride, int64_t k_in_stride, int64_t v_in_stride,
        const float* __restrict__ q_clip, const float* __restrict__ rel_clip,
        const float* __restrict__ k_conv_w, const float* __restrict__ v_conv_w,
        const float* k_taps, const float* v_taps, // written by the fused prologue, then read
        float* __restrict__ k_conv_state, float* __restrict__ v_conv_state,
        uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
        const int32_t* __restrict__ d_pos, const int32_t* __restrict__ slot_ids,
        int64_t slot_conv_floats, int64_t slot_kv_bytes,
        int cache_len, bool is_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip_val, float rel_clip_val, float rms_eps,
        int log_floor, float log_alpha, QkvProjFuse fz, float* __restrict__ sinks_out,
        const int32_t* __restrict__ block_table, int max_blocks) {
    const int bid = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x;

    if (fz.w_sink != nullptr) {
        const bool is_qb = bid < n_head;
        const bool is_kb = bid >= 2 * n_head && bid < 2 * n_head + n_head_kv;
        const bool is_vb = bid >= 2 * n_head + n_head_kv;
        const void* W = nullptr;
        const float* xin = nullptr;
        float* out = nullptr;
        int rows = 0, row0 = 0, out_stride = 0;
        if (is_qb) { W = fz.w_sink; xin = fz.x0; out = sinks_out; rows = 1; row0 = bid; out_stride = n_head; }
        else if (is_kb && k_taps) { W = fz.w_kc; xin = fz.x1; out = const_cast<float*>(k_taps); rows = n_conv; row0 = (bid - 2 * n_head) * n_conv; out_stride = n_head_kv * n_conv; }
        else if (is_vb && v_taps) { W = fz.w_vc; xin = fz.x2; out = const_cast<float*>(v_taps); rows = n_conv; row0 = (bid - 2 * n_head - n_head_kv) * n_conv; out_stride = n_head_kv * n_conv; }
        __shared__ float s_dot[4][8];
        const int n4 = fz.n_embd >> 2;
        if (W) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + t * fz.n_embd);
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int c = tid; c < n4; c += blockDim.x) {
                const float4 xv = x4[c];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        if (fz.w_f16) {
                            const uint2 wr = reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
                            const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
                            acc[r] += lo.x * xv.x + lo.y * xv.y + hi.x * xv.z + hi.y * xv.w;
                        } else {
                            const float4 wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + static_cast<int64_t>(row0 + r) * fz.n_embd)[c];
                            acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < rows) {
                    const float a = warp_reduce_sum(acc[r]);
                    if ((tid & 31) == 0) s_dot[tid >> 5][r] = a;
                }
            }
            __syncthreads();
            if (tid < rows) out[t * out_stride + row0 + tid] = s_dot[0][tid] + s_dot[1][tid] + s_dot[2][tid] + s_dot[3][tid];
            __syncthreads();
        }
        if (tid >= 32) return;
    }

    const int32_t pos = d_pos[t];
    const float tau = is_swa ? 1.0f
                             : 1.0f + log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + 1) / static_cast<float>(log_floor)));
    if (bid < n_head) {
        const int h = bid;
        const int q_dim = n_head * head_dim;
        const float* sc = q_clip + h * head_dim;
        const float* qr_in = Q_in + t * q_in_stride + h * head_dim;
        float* qr_out = Q_out + t * q_dim + h * head_dim;
        float ss = 0.0f;
        float vals[4];
        int vi = 0;
        for (int c = tid; c < head_dim; c += 32) {
            float y = qr_in[c] * sc[c];
            vals[vi++] = y;
            ss += __fmul_rn(y, y);
        }
        ss = warp_reduce_sum(ss);
        const float factor = fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
        vi = 0;
        for (int c = tid; c < head_dim; c += 32) qr_out[c] = vals[vi++] * factor;
        return;
    }
    if (bid < 2 * n_head) {
        const int h = bid - n_head;
        const int r_dim = n_head * n_rel;
        const float* sc = rel_clip + h * n_rel;
        const float* rr_in = R_in + t * r_in_stride + h * n_rel;
        float* rr_out = R_out + t * r_dim + h * n_rel;
        float ss = 0.0f;
        float val = 0.0f;
        if (tid < n_rel) {
            val = rr_in[tid] * sc[tid];
            ss = __fmul_rn(val, val);
        }
        ss = warp_reduce_sum(ss);
        const float factor = fminf(1.0f, rel_clip_val / (sqrtf(ss) + 1e-6f)) * tau;
        if (tid < n_rel) rr_out[tid] = val * factor;
        return;
    }

    const int64_t sid = slot_ids[t];
    const bool is_k = (bid < 2 * n_head + n_head_kv);
    const int hk = is_k ? (bid - 2 * n_head) : (bid - 2 * n_head - n_head_kv);
    const float* proj = is_k ? Kproj : Vproj;
    const int64_t proj_stride = is_k ? k_in_stride : v_in_stride;
    const float* cw = is_k ? k_conv_w : v_conv_w;
    const float* taps = is_k ? k_taps : v_taps;
    float* cstate = (is_k ? k_conv_state : v_conv_state) + sid * slot_conv_floats;
    // Paged: the caches are pool bases (slot_kv_bytes 0) and the sequence's block table row picks the rows.
    uint8_t* kv_cache = (is_k ? k_cache : v_cache) + sid * slot_kv_bytes;
    const float scale = rsqrtf(static_cast<float>((taps ? 2 : 1) * n_conv + 1));
    const int n_past = n_conv - 1;
    const int32_t kv_slot = kv_phys_row(pos, cache_len, is_swa, block_table ? block_table + sid * max_blocks : nullptr, max_blocks);

    float out_vals[4];
    float ss = 0.0f;
    int ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        const int ch = hk * head_dim + c;
        float hist[7];
        for (int j = 0; j < n_past; ++j) hist[j] = cstate[ch * n_past + j];
        const float x_cur = proj[t * proj_stride + ch];
        float sumf = 0.0f;
        for (int j = 0; j < n_past; ++j) sumf += hist[j] * cw[ch * n_conv + j];
        sumf += x_cur * cw[ch * n_conv + n_past];
        if (taps) {
            const float* tp = taps + (t * n_head_kv + hk) * n_conv;
            sumf += __fmul_rn(x_cur, tp[0]);
            for (int lag = 1; lag < n_conv; ++lag) sumf += __fmul_rn(hist[n_past - lag], tp[lag]);
        }
        const float conv_y = (x_cur + sumf) * scale;
        out_vals[ch_idx] = conv_y;
        ss += __fmul_rn(conv_y, conv_y);
        for (int j = 0; j < n_past - 1; ++j) cstate[ch * n_past + j] = hist[j + 1];
        if (n_past > 0) cstate[ch * n_past + n_past - 1] = x_cur;
    }
    ss = warp_reduce_sum(ss);
    const float factor = is_k ? fminf(1.0f, qk_clip_val / (sqrtf(ss) + 1e-6f))
                              : rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);
    const int64_t kv_dim = static_cast<int64_t>(n_head_kv) * head_dim;
    uint8_t* dst_row = kv_cache + static_cast<int64_t>(kv_slot) * kv_row_bytes(KV_T, kv_dim);
    ch_idx = 0;
    for (int c = tid; c < head_dim; c += 32, ++ch_idx) {
        kv_write_warp_group<KV_T>(dst_row, kv_data_bytes_per_row(KV_T, kv_dim), hk * head_dim + c, out_vals[ch_idx] * factor);
    }
}

bool launch_qkv_post_proj_slots(
        const float* Q_in, const float* R_in, float* Q_out, float* R_out,
        const float* Kproj, const float* Vproj,
        int64_t q_in_stride, int64_t r_in_stride, int64_t k_in_stride, int64_t v_in_stride,
        const float* q_clip, const float* rel_clip, const float* k_conv_w, const float* v_conv_w,
        const float* k_taps, const float* v_taps, float* k_conv_state, float* v_conv_state,
        void* k_cache, void* v_cache, const int32_t* d_pos, const int32_t* slot_ids,
        int64_t slot_conv_floats, int64_t slot_kv_bytes, int64_t n_tokens,
        int cache_len, bool is_swa, int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip, float rel_clip_val, float rms_eps, int log_floor, float log_alpha, cudaStream_t stream,
        const PackedWeight* w_sink, const PackedWeight* w_kc, const PackedWeight* w_vc,
        const float* x0, const float* x1, const float* x2, float* sinks_out, KVCacheType kv_type,
        const int32_t* block_table, int max_blocks) {
    check_qkv_post_proj_shape("launch_qkv_post_proj_slots", head_dim, n_conv);
    if (n_tokens < 1 || n_tokens > 65535) return false;
    check_kv_write_shape(kv_type, head_dim);
    QkvProjFuse fz;
    int threads = 32;
    if (w_sink != nullptr && sinks_out != nullptr) {
        const auto dense_ok = [&](const PackedWeight* w, int rows) {
            return w && w->is_valid() && (w->type == QuantType::F16 || w->type == QuantType::F32) &&
                   w->M == rows && (w->K % 4) == 0 && w->type == w_sink->type;
        };
        const int n_embd = static_cast<int>(w_sink->K);
        const bool taps_ok = (k_taps == nullptr) ||
                             (dense_ok(w_kc, n_conv * n_head_kv) && dense_ok(w_vc, n_conv * n_head_kv) && w_kc->K == n_embd && w_vc->K == n_embd);
        if (!dense_ok(w_sink, n_head) || !taps_ok) return false;
        fz.w_sink = w_sink->data;
        fz.w_kc = k_taps ? w_kc->data : nullptr;
        fz.w_vc = v_taps ? w_vc->data : nullptr;
        fz.w_f16 = (w_sink->type == QuantType::F16);
        fz.x0 = x0; fz.x1 = x1; fz.x2 = x2;
        fz.n_embd = n_embd;
        threads = 128;
    }
    const dim3 grid(static_cast<unsigned int>(2 * n_head + 2 * n_head_kv), static_cast<unsigned int>(n_tokens));
    uint8_t* kc = static_cast<uint8_t*>(k_cache);
    uint8_t* vc = static_cast<uint8_t*>(v_cache);
#define INK_QKV_SLOTS(T) k_qkv_post_proj_slots<T><<<grid, threads, 0, stream>>>( \
        Q_in, R_in, Q_out, R_out, Kproj, Vproj, q_in_stride, r_in_stride, k_in_stride, v_in_stride, \
        q_clip, rel_clip, k_conv_w, v_conv_w, k_taps, v_taps, k_conv_state, v_conv_state, kc, vc, \
        d_pos, slot_ids, slot_conv_floats, slot_kv_bytes, cache_len, is_swa, \
        n_head, n_head_kv, head_dim, n_rel, n_conv, qk_clip, rel_clip_val, rms_eps, log_floor, log_alpha, fz, sinks_out, \
        block_table, max_blocks)
    switch (kv_type) {
        case KVCacheType::F16: INK_QKV_SLOTS(KVCacheType::F16); break;
        case KVCacheType::INT8: INK_QKV_SLOTS(KVCacheType::INT8); break;
        case KVCacheType::INT4: INK_QKV_SLOTS(KVCacheType::INT4); break;
    }
#undef INK_QKV_SLOTS
    return true;
}

// Rebuild every short-conv state as it was after the first n_keep rows of a recorded batch:
// state = last n_past entries of [state_before_batch ++ recorded inputs of rows 0..n_keep-1].
// Slab per step: [k: kv_dim][v: kv_dim][attn_post: n_embd][ffn_post: n_embd] channels x n_past;
// history per step: same four segments, each [hist_rows][channels].
__global__ void k_conv_rollback(const float* __restrict__ backup, float* __restrict__ slab, const float* __restrict__ hist,
                                int kv_dim, int n_embd, int n_past, int hist_rows, int n_keep) {
    const int s = blockIdx.y;
    const int ch_all = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_ch = 2 * kv_dim + 2 * n_embd;
    if (ch_all >= n_ch) return;
    int seg, ch, seg_ch;
    if (ch_all < kv_dim) { seg = 0; ch = ch_all; seg_ch = kv_dim; }
    else if (ch_all < 2 * kv_dim) { seg = 1; ch = ch_all - kv_dim; seg_ch = kv_dim; }
    else if (ch_all < 2 * kv_dim + n_embd) { seg = 2; ch = ch_all - 2 * kv_dim; seg_ch = n_embd; }
    else { seg = 3; ch = ch_all - 2 * kv_dim - n_embd; seg_ch = n_embd; }
    const int64_t seg_state_off[4] = {0, static_cast<int64_t>(n_past) * kv_dim, 2LL * n_past * kv_dim,
                                      2LL * n_past * kv_dim + static_cast<int64_t>(n_past) * n_embd};
    const int64_t seg_hist_off[4] = {0, static_cast<int64_t>(hist_rows) * kv_dim, 2LL * hist_rows * kv_dim,
                                     2LL * hist_rows * kv_dim + static_cast<int64_t>(hist_rows) * n_embd};
    const int64_t per_step_state = static_cast<int64_t>(n_past) * n_ch;
    const int64_t per_step_hist = static_cast<int64_t>(hist_rows) * n_ch;
    const float* old = backup + s * per_step_state + seg_state_off[seg] + static_cast<int64_t>(ch) * n_past;
    const float* h = hist + s * per_step_hist + seg_hist_off[seg] + ch;
    float* dst = slab + s * per_step_state + seg_state_off[seg] + static_cast<int64_t>(ch) * n_past;
    for (int j = 0; j < n_past; ++j) {
        const int idx = n_keep + j; // index into [old(n_past) ++ hist(n_keep)]
        dst[j] = (idx < n_past) ? old[idx] : h[static_cast<int64_t>(idx - n_past) * seg_ch];
    }
}

void launch_conv_rollback(const float* backup, float* slab, const float* hist, int n_steps,
                          int kv_dim, int n_embd, int n_past, int hist_rows, int n_keep, cudaStream_t stream) {
    const int n_ch = 2 * kv_dim + 2 * n_embd;
    dim3 grid(static_cast<unsigned int>((n_ch + 255) / 256), static_cast<unsigned int>(n_steps));
    k_conv_rollback<<<grid, 256, 0, stream>>>(backup, slab, hist, kv_dim, n_embd, n_past, hist_rows, n_keep);
}

// ============================================================================
// Fused Sigmoid(gate) * attn_out + Q8_1
// ============================================================================
__global__ void k_sigmoid_mul_q8_1(
        const float* __restrict__ attn_out,
        const float* __restrict__ gate,
        float* __restrict__ dst_f32,
        block_q8_1* __restrict__ dst_q8,
        int n_cols, int64_t n_tokens, int64_t gate_stride) {
    const int64_t t = blockIdx.y;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t nb = (n_cols + 31) / 32;
    if (blk >= nb) return;

    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blk * 32 + lane);
    float val = 0.0f;
    if (col < n_cols) {
        const float a = attn_out[t * n_cols + col];
        const float g = gate[t * gate_stride + col];
        const float sig = 1.0f / (1.0f + expf(-g));
        val = a * sig;
        if (dst_f32) dst_f32[t * n_cols + col] = val;
    }
    if (dst_q8) {
        quantize_q8_1_lane(val, dst_q8 + t * nb + blk, lane);
    }
}

void launch_sigmoid_mul_q8_1(const float* attn_out, const float* gate,
                             float* dst_f32, block_q8_1* dst_q8_1,
                             int n_cols, int64_t n_tokens, int64_t gate_stride, cudaStream_t stream) {
    const int64_t g_stride = (gate_stride > 0) ? gate_stride : n_cols;
    const int64_t nb = (n_cols + 31) / 32;
    const int warps = 4;
    dim3 grid(static_cast<unsigned int>((nb + warps - 1) / warps), static_cast<unsigned int>(n_tokens));
    k_sigmoid_mul_q8_1<<<grid, warps * 32, 0, stream>>>(attn_out, gate, dst_f32, dst_q8_1, n_cols, n_tokens, g_stride);
}

// ============================================================================
// Post-Conv + Residual Add (or overwrite if block boundary)
// ============================================================================
__global__ void k_conv_residual_add(
        const float* __restrict__ x_in,
        const float* __restrict__ conv_w,
        float* __restrict__ conv_state,
        const float* __restrict__ residual_add,
        float* __restrict__ dst_out,
        int n_embd, int64_t n_tokens, int n_conv, float scale) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= n_embd) return;

    const int n_past = n_conv - 1;
    float hist[7];
    for (int j = 0; j < n_past; ++j) {
        hist[j] = conv_state[ch * n_past + j];
    }
    const float* cw = conv_w + ch * n_conv;

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float x_cur = x_in[t * n_embd + ch];
        float sumf = 0.0f;
        for (int j = 0; j < n_past; ++j) {
            sumf += hist[j] * cw[j];
        }
        sumf += x_cur * cw[n_past];
        const float y = (x_cur + sumf) * scale;
        dst_out[t * n_embd + ch] = residual_add ? (residual_add[t * n_embd + ch] + y) : y;

        for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
        if (n_past > 0) hist[n_past - 1] = x_cur;
    }

    for (int j = 0; j < n_past; ++j) {
        conv_state[ch * n_past + j] = hist[j];
    }
}

// Short causal conv input of channel ch at token time tau of the current batch: batch rows for tau >= 0, the
// conv state (oldest first, n_past entries) for tau < 0.
__device__ __forceinline__ float conv_tap_input(const float* __restrict__ x, int64_t x_stride, const float* state,
                                                int ch, int n_past, int64_t tau) {
    return tau >= 0 ? x[tau * x_stride + ch] : state[ch * n_past + (n_past + tau)];
}

// Token-parallel form of k_conv_residual_add for prefill: no recurrence across tokens (the conv input is the
// batch itself), so every (channel, token) is independent; the per-element arithmetic is identical to the
// sequential kernel. conv_state is only read here; k_conv_state_tail writes it afterwards.
__global__ void k_conv_residual_add_tp(
        const float* __restrict__ x_in, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
        const float* __restrict__ residual_add, float* __restrict__ dst_out,
        int n_embd, int n_conv, float scale) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (ch >= n_embd) return;
    const int n_past = n_conv - 1;
    const float* cw = conv_w + ch * n_conv;
    const float x_cur = x_in[t * n_embd + ch];
    float sumf = 0.0f;
    for (int j = 0; j < n_past; ++j) sumf += conv_tap_input(x_in, n_embd, conv_state, ch, n_past, t - n_past + j) * cw[j];
    sumf += x_cur * cw[n_past];
    const float y = (x_cur + sumf) * scale;
    dst_out[t * n_embd + ch] = residual_add ? (residual_add[t * n_embd + ch] + y) : y;
}

// conv_state <- the last n_past inputs of [conv_state ++ batch rows] (handles n_tokens < n_past). One thread
// owns a channel and reads everything it needs before writing, so the in-place update is race free; it runs
// as its own launch after every token-parallel reader of the old state has finished.
__global__ void k_conv_state_tail(const float* __restrict__ x, int64_t x_stride, float* __restrict__ conv_state,
                                  int n_ch, int64_t n_tokens, int n_past) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= n_ch || n_past <= 0) return;
    float v[7];
    for (int j = 0; j < n_past; ++j) v[j] = conv_tap_input(x, x_stride, conv_state, ch, n_past, n_tokens - n_past + j);
    for (int j = 0; j < n_past; ++j) conv_state[ch * n_past + j] = v[j];
}

void launch_conv_state_tail(const float* x, int64_t x_stride, float* conv_state, int n_ch, int64_t n_tokens,
                            int n_conv, cudaStream_t stream) {
    check_conv_taps("launch_conv_state_tail", n_conv);
    k_conv_state_tail<<<(n_ch + 255) / 256, 256, 0, stream>>>(x, x_stride, conv_state, n_ch, n_tokens, n_conv - 1);
}

// k_conv_state_tail for the K (blockIdx.y == 0) and V (1) conv states of the token-parallel post-proj in one launch.
__global__ void k_conv_state_tail_kv(const float* __restrict__ k_x, int64_t k_stride, const float* __restrict__ v_x,
                                     int64_t v_stride, float* __restrict__ k_state, float* __restrict__ v_state,
                                     int n_ch, int64_t n_tokens, int n_past) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= n_ch || n_past <= 0) return;
    const bool is_k = blockIdx.y == 0;
    const float* x = is_k ? k_x : v_x;
    const int64_t x_stride = is_k ? k_stride : v_stride;
    float* conv_state = is_k ? k_state : v_state;
    float v[7];
    for (int j = 0; j < n_past; ++j) v[j] = conv_tap_input(x, x_stride, conv_state, ch, n_past, n_tokens - n_past + j);
    for (int j = 0; j < n_past; ++j) conv_state[ch * n_past + j] = v[j];
}

void launch_conv_state_tail_kv(const float* k_x, int64_t k_stride, const float* v_x, int64_t v_stride,
                               float* k_state, float* v_state, int n_ch, int64_t n_tokens, int n_conv, cudaStream_t stream) {
    check_conv_taps("launch_conv_state_tail_kv", n_conv);
    k_conv_state_tail_kv<<<dim3((n_ch + 255) / 256, 2), 256, 0, stream>>>(k_x, k_stride, v_x, v_stride, k_state, v_state,
                                                                          n_ch, n_tokens, n_conv - 1);
}

void launch_conv_residual_add(const float* x_in, const float* conv_w, float* conv_state,
                              const float* residual_add, float* dst_out,
                              int n_embd, int64_t n_tokens, int n_conv, cudaStream_t stream) {
    check_conv_taps("launch_conv_residual_add", n_conv);
    const float scale = rsqrtf(static_cast<float>(n_conv + 1));
    int grid = (n_embd + 255) / 256;
    if (n_tokens > 16 && n_tokens <= 65535) {
        k_conv_residual_add_tp<<<dim3(grid, static_cast<unsigned int>(n_tokens)), 256, 0, stream>>>(
            x_in, conv_w, conv_state, residual_add, dst_out, n_embd, n_conv, scale);
        launch_conv_state_tail(x_in, n_embd, conv_state, n_embd, n_tokens, n_conv, stream);
        return;
    }
    k_conv_residual_add<<<grid, 256, 0, stream>>>(
        x_in, conv_w, conv_state, residual_add, dst_out, n_embd, n_tokens, n_conv, scale);
}

void launch_conv_residual_add_packed(const float* x_in, const float* conv_w, float* conv_state, int64_t slot_stride,
                                     const float* residual_add, float* dst_out, int n_embd, int n_conv,
                                     const PackedConvSeg* segs, int n_segs, cudaStream_t stream) {
    for (int i = 0; i < n_segs; ++i) {
        const PackedConvSeg& sg = segs[i];
        const int64_t off = static_cast<int64_t>(sg.row_off) * n_embd;
        launch_conv_residual_add(x_in + off, conv_w, conv_state + sg.slot * slot_stride,
                                 residual_add ? residual_add + off : nullptr, dst_out + off, n_embd, sg.n_tokens,
                                 n_conv, stream);
    }
}

// One step of k_conv_residual_add per row, against the conv state of that row's sequence (same arithmetic).
__global__ void k_conv_residual_add_slots(
        const float* __restrict__ x_in, const float* __restrict__ conv_w, float* __restrict__ conv_state,
        const float* __restrict__ residual_add, float* __restrict__ dst_out,
        int n_embd, int n_conv, float scale, const int32_t* __restrict__ slot_ids, int64_t slot_stride) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (ch >= n_embd) return;
    const int n_past = n_conv - 1;
    float* st = conv_state + slot_ids[t] * slot_stride + ch * n_past;
    const float* cw = conv_w + ch * n_conv;
    const float x_cur = x_in[t * n_embd + ch];
    float sumf = 0.0f;
    for (int j = 0; j < n_past; ++j) sumf += st[j] * cw[j];
    sumf += x_cur * cw[n_past];
    const float y = (x_cur + sumf) * scale;
    dst_out[t * n_embd + ch] = residual_add ? (residual_add[t * n_embd + ch] + y) : y;
    for (int j = 0; j < n_past - 1; ++j) st[j] = st[j + 1];
    if (n_past > 0) st[n_past - 1] = x_cur;
}

void launch_conv_residual_add_slots(const float* x_in, const float* conv_w, float* conv_state,
                                    const float* residual_add, float* dst_out, int n_embd, int64_t n_tokens, int n_conv,
                                    const int32_t* slot_ids, int64_t slot_stride, cudaStream_t stream) {
    check_conv_taps("launch_conv_residual_add_slots", n_conv);
    if (n_tokens <= 0) return;
    const float scale = rsqrtf(static_cast<float>(n_conv + 1));
    const dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(n_tokens));
    k_conv_residual_add_slots<<<grid, 256, 0, stream>>>(x_in, conv_w, conv_state, residual_add, dst_out, n_embd, n_conv,
                                                        scale, slot_ids, slot_stride);
}

__global__ void k_add_vec_f32(float* __restrict__ x, const float* __restrict__ vec,
                              float scale, int n_embd) {
    const int64_t b = blockIdx.y;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < n_embd) {
        x[b * n_embd + c] += scale * vec[c];
    }
}

void launch_add_vec_f32(float* x, const float* vec, float scale, int n_embd, int64_t B, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(B));
    k_add_vec_f32<<<grid, 256, 0, stream>>>(x, vec, scale, n_embd);
}

__global__ void k_fill_iota(int32_t* __restrict__ dst, int32_t start, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = start + static_cast<int32_t>(i);
}

void launch_fill_iota(int32_t* dst, int32_t start, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_fill_iota<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(dst, start, n);
}

// Copy-on-write of one paged K/V block: rows [0, n_rows) of block src_blk -> dst_blk in the K and V cache of every
// layer of one pool. Grid (n_layers, 2 = K / V): one launch instead of 2 * n_layers memcpys.
__global__ void k_kv_copy_block(uint8_t* const* __restrict__ k_ptrs, uint8_t* const* __restrict__ v_ptrs,
                                int src_blk, int dst_blk, int n_rows, int64_t row_bytes) {
    uint8_t* base = (blockIdx.y == 0 ? k_ptrs : v_ptrs)[blockIdx.x];
    const int64_t blk_bytes = 16 * row_bytes;
    const uint4* src = reinterpret_cast<const uint4*>(base + src_blk * blk_bytes);
    uint4* dst = reinterpret_cast<uint4*>(base + dst_blk * blk_bytes);
    const int64_t n = n_rows * row_bytes / 16;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

void launch_kv_copy_block(uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs, int n_layers, int src_blk, int dst_blk,
                          int n_rows, size_t kv_row_bytes, cudaStream_t stream) {
    if (n_layers <= 0 || n_rows <= 0) return;
    if (kv_row_bytes % 16 != 0 || n_rows > 16) throw std::runtime_error("launch_kv_copy_block: bad row shape");
    k_kv_copy_block<<<dim3(static_cast<unsigned int>(n_layers), 2), 256, 0, stream>>>(
        d_k_ptrs, d_v_ptrs, src_blk, dst_blk, n_rows, static_cast<int64_t>(kv_row_bytes));
}

} // namespace cuda
} // namespace inkling
