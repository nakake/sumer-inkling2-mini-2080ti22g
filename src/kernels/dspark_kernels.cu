#include "common.cuh"
#include "dspark_kernels.cuh"
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace inkling {
namespace cuda {

// F[j][r][:] = sum_k w[j][k] * f_k[r][:]   (optionally each f_k RMS-normalized first)
__global__ void k_dspark_fuse(FeaturePtrs4 src, const float* __restrict__ w, float* __restrict__ dst,
                              int n_rows, int n_embd, bool pre_norm, float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_inv[4];
    __shared__ float s_part[4][32];
    if (pre_norm) {
        for (int k = 0; k < 4; ++k) {
            float ss = 0.0f;
            for (int c = tid; c < n_embd; c += blockDim.x) {
                const float v = src.p[k][static_cast<int64_t>(r) * n_embd + c];
                ss += v * v;
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31) == 0) s_part[k][tid >> 5] = ss;
        }
        __syncthreads();
        if (tid < 4) {
            float t = 0.0f;
            for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) t += s_part[tid][i];
            s_inv[tid] = rsqrtf(t / static_cast<float>(n_embd) + eps);
        }
        __syncthreads();
    } else if (tid < 4) {
        s_inv[tid] = 1.0f;
    }
    __syncthreads();
    for (int c = tid; c < n_embd; c += blockDim.x) {
        float f[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = src.p[k][static_cast<int64_t>(r) * n_embd + c] * s_inv[k];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc += w[j * 4 + k] * f[k];
            dst[(static_cast<int64_t>(j) * n_rows + r) * n_embd + c] = acc;
        }
    }
}

void launch_dspark_fuse(const FeaturePtrs4& src, const float* w, float* dst, int n_rows, int n_embd,
                        bool pre_norm, float eps, cudaStream_t stream) {
    k_dspark_fuse<<<n_rows, 256, 0, stream>>>(src, w, dst, n_rows, n_embd, pre_norm, eps);
}

// NEOX RoPE in place on x[rows][n_heads][head_dim]; pos = pos0 + row
__global__ void k_rope_neox(float* __restrict__ x, int n_heads, int head_dim, int pos0, float base, int mode) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int half_d = head_dim / 2;
    const int i = threadIdx.x;
    if (i >= half_d || mode == 2) return;
    const float pos = static_cast<float>(pos0 + row);
    const float theta = pos * exp2f(-log2f(base) * 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    float s, c;
    sincosf(theta, &s, &c);
    float* p = x + (static_cast<int64_t>(row) * n_heads + h) * head_dim;
    const int ia = (mode == 0) ? i : 2 * i;
    const int ib = (mode == 0) ? i + half_d : 2 * i + 1;
    const float a = p[ia], b = p[ib];
    p[ia] = a * c - b * s;
    p[ib] = b * c + a * s;
}

void launch_rope_neox(float* x, int n_rows, int n_heads, int head_dim, int pos0, float base, cudaStream_t stream, int mode) {
    dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(n_heads));
    k_rope_neox<<<grid, head_dim / 2, 0, stream>>>(x, n_heads, head_dim, pos0, base, mode);
}

__global__ void k_store_kv_f16(const float* __restrict__ src, half* __restrict__ cache, int row_elems, int slot0) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x; c < row_elems; c += blockDim.x) {
        cache[static_cast<int64_t>(slot0 + r) * row_elems + c] = __float2half(src[static_cast<int64_t>(r) * row_elems + c]);
    }
}

void launch_store_kv_f16(const float* src, half* cache, int n_rows, int row_elems, int slot0, cudaStream_t stream) {
    k_store_kv_f16<<<n_rows, 256, 0, stream>>>(src, cache, row_elems, slot0);
}

// Non-causal block attention: queries Q[n_q][n_head][hd] see keys [k_lo, k_hi) of the cache.
__global__ void k_draft_attn(const float* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
                             float* __restrict__ out, int n_head, int n_head_kv, int k_lo, int k_hi, float scale) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int hk = h / (n_head / n_head_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    float q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = Q[(static_cast<int64_t>(qi) * n_head + h) * HD + i * 32 + lane] * scale;
    float m = -1e30f, l = 0.0f, o[4] = {0, 0, 0, 0};
    for (int j = k_lo + warp; j < k_hi; j += nw) {
        const half* kp = K + (static_cast<int64_t>(j) * n_head_kv + hk) * HD;
        const half* vp = V + (static_cast<int64_t>(j) * n_head_kv + hk) * HD;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s += q[i] * __half2float(kp[i * 32 + lane]);
        s = warp_reduce_sum(s);
        const float mn = fmaxf(m, s);
        const float a = expf(m - mn), p = expf(s - mn);
        l = l * a + p;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = o[i] * a + p * __half2float(vp[i * 32 + lane]);
        m = mn;
    }
    __shared__ float s_m[8], s_l[8], s_o[8][HD];
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 4; ++i) s_o[warp][i * 32 + lane] = o[i];
    __syncthreads();
    if (tid < HD) {
        float M = -1e30f;
        for (int w = 0; w < nw; ++w) M = fmaxf(M, s_m[w]);
        float L = 0.0f, O = 0.0f;
        for (int w = 0; w < nw; ++w) {
            const float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - M) : 0.0f;
            L += s_l[w] * sc;
            O += s_o[w][tid] * sc;
        }
        out[(static_cast<int64_t>(qi) * n_head + h) * HD + tid] = (L > 0.0f) ? O / L : 0.0f;
    }
}

void launch_draft_attn(const float* Q, const half* K, const half* V, float* out, int n_q, int n_head, int n_head_kv,
                       int head_dim, int k_lo, int k_hi, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(n_head), static_cast<unsigned int>(n_q));
    k_draft_attn<<<grid, 256, 0, stream>>>(Q, K, V, out, n_head, n_head_kv, k_lo, k_hi, rsqrtf(static_cast<float>(head_dim)));
}

__global__ void k_swiglu_f32(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        a[i] = gv / (1.0f + expf(-gv)) * u[i];
    }
}

void launch_swiglu_f32(const float* g, const float* u, float* a, int64_t n, cudaStream_t stream) {
    k_swiglu_f32<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(g, u, a, n);
}

__global__ void k_add_inplace(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

void launch_add_inplace(float* x, const float* y, int64_t n, cudaStream_t stream) {
    k_add_inplace<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(x, y, n);
}

__global__ void k_broadcast_rows(const float* __restrict__ src, float* __restrict__ dst, int n_embd) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[static_cast<int64_t>(r) * n_embd + c] = src[c];
}

void launch_broadcast_rows(const float* src, float* dst, int n_rows, int n_embd, cudaStream_t stream) {
    k_broadcast_rows<<<n_rows, 256, 0, stream>>>(src, dst, n_embd);
}

// y = x + W b + bias  (W already multiplied into wb)
__global__ void k_add2_bias(const float* __restrict__ x, const float* __restrict__ wb, const float* __restrict__ bias,
                            float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + wb[i] + (bias ? bias[i] : 0.0f);
}

void launch_add2_bias(const float* x, const float* wb, const float* bias, float* y, int n, cudaStream_t stream) {
    k_add2_bias<<<(n + 255) / 256, 256, 0, stream>>>(x, wb, bias, y, n);
}

// Per-row candidate selection: stage 1 keeps the top-4 of each 1/NSEG slice, stage 2 the top-K of those.
constexpr int kTopkSeg = 128;
constexpr int kTopkPerSeg = 4;

// Single pass: every thread keeps the top-4 of its strided elements in registers, then 4 rounds of warp argmax
// over the threads' heads give each warp's top-4, and thread 0 merges the 8 x 4 warp candidates.
__global__ void k_topk_stage1(const float* __restrict__ logits, int64_t row_stride, int n, float* __restrict__ cand_v,
                              int32_t* __restrict__ cand_i) {
    const int row = blockIdx.y;
    const int seg = blockIdx.x;
    const int seg_len = (n + kTopkSeg - 1) / kTopkSeg;
    const int lo = seg * seg_len, hi = min(n, lo + seg_len);
    const float* x = logits + row * row_stride;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float tv[kTopkPerSeg];
    int ti[kTopkPerSeg];
#pragma unroll
    for (int r = 0; r < kTopkPerSeg; ++r) { tv[r] = -1e30f; ti[r] = INT_MAX; }
    for (int i = lo + tid; i < hi; i += blockDim.x) {
        const float v = x[i];
        if (v > tv[kTopkPerSeg - 1]) { // indices ascend per thread, so equal values keep the earlier index
            int r = kTopkPerSeg - 1;
            while (r > 0 && v > tv[r - 1]) { tv[r] = tv[r - 1]; ti[r] = ti[r - 1]; --r; }
            tv[r] = v; ti[r] = i;
        }
    }
    __shared__ float s_v[8 * kTopkPerSeg];
    __shared__ int s_i[8 * kTopkPerSeg];
    int head = 0;
    for (int r = 0; r < kTopkPerSeg; ++r) {
        float bv = -1e30f;
        int bi = INT_MAX;
#pragma unroll
        for (int k = 0; k < kTopkPerSeg; ++k) if (k == head) { bv = tv[k]; bi = ti[k]; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (head < kTopkPerSeg) {
            float hv = -1e30f;
            int hi2 = INT_MAX;
#pragma unroll
            for (int k = 0; k < kTopkPerSeg; ++k) if (k == head) { hv = tv[k]; hi2 = ti[k]; }
            if (hv == bv && hi2 == bi) ++head;
        }
        if (lane == 0) { s_v[warp * kTopkPerSeg + r] = bv; s_i[warp * kTopkPerSeg + r] = bi; }
    }
    __syncthreads();
    if (tid == 0) {
        const int nc = static_cast<int>(blockDim.x >> 5) * kTopkPerSeg;
        for (int r = 0; r < kTopkPerSeg; ++r) {
            int best = 0;
            for (int c = 1; c < nc; ++c) {
                if (s_v[c] > s_v[best] || (s_v[c] == s_v[best] && s_i[c] < s_i[best])) best = c;
            }
            const int o = (row * kTopkSeg + seg) * kTopkPerSeg + r;
            cand_v[o] = s_v[best];
            cand_i[o] = s_i[best] == INT_MAX ? lo : s_i[best];
            s_v[best] = -INFINITY;
        }
    }
}

// Rank selection: element t is the rank(t)-th largest of the 512 (ties by position), kept when rank < K.
__global__ void k_topk_stage2(const float* __restrict__ cand_v, const int32_t* __restrict__ cand_i, int K,
                              int32_t* __restrict__ out_i, float* __restrict__ out_v) {
    const int row = blockIdx.x;
    constexpr int N = kTopkSeg * kTopkPerSeg; // 512
    __shared__ float v[N];
    for (int i = threadIdx.x; i < N; i += blockDim.x) v[i] = cand_v[row * N + i];
    __syncthreads();
    for (int t = threadIdx.x; t < N; t += blockDim.x) {
        const float x = v[t];
        int r = 0;
        for (int j = 0; j < N; ++j) {
            const float o = v[j];
            r += (o > x) || (o == x && j < t);
        }
        if (r < K) {
            out_i[row * K + r] = cand_i[row * N + t];
            out_v[row * K + r] = x;
        }
    }
}

void launch_topk_rows(const float* logits, int64_t row_stride, int n_rows, int n, int K, float* cand_v, int32_t* cand_i,
                      int32_t* out_i, float* out_v, cudaStream_t stream) {
    dim3 g1(kTopkSeg, static_cast<unsigned int>(n_rows));
    k_topk_stage1<<<g1, 256, 0, stream>>>(logits, row_stride, n, cand_v, cand_i);
    k_topk_stage2<<<n_rows, 256, 0, stream>>>(cand_v, cand_i, K, out_i, out_v);
}

__global__ void k_set_draft_ctl(DraftCtl* dst, DraftCtl v) { *dst = v; }

void launch_set_draft_ctl(DraftCtl* dst, const DraftCtl& v, cudaStream_t stream) {
    k_set_draft_ctl<<<1, 1, 0, stream>>>(dst, v);
}

__device__ __forceinline__ float block128_sum(float v, float* s_red) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float t = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return t;
}

__global__ void k_head_post(const float* __restrict__ in, int in_stride, int n_qh, int n_kvh,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
                            float rope_base, int rope_mode, const DraftCtl* __restrict__ ctl, int pos_add,
                            float* __restrict__ q_out, half* __restrict__ k_cache, half* __restrict__ v_cache,
                            int ring_mask) {
    constexpr int HD = 128;
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int t = threadIdx.x;
    const int kv_dim = n_kvh * HD;
    const int pos = ctl->pos0 + pos_add + row;
    const int slot = ring_mask ? (pos & ring_mask) : pos;
    __shared__ float s_v[HD];
    __shared__ float s_red[4];
    const float* src = in + static_cast<int64_t>(row) * in_stride + static_cast<int64_t>(h) * HD;
    float v = src[t];
    if (h >= n_qh + n_kvh) { // V head
        v_cache[static_cast<int64_t>(slot) * kv_dim + (h - n_qh - n_kvh) * HD + t] = __float2half(v);
        return;
    }
    const bool is_q = h < n_qh;
    const float ss = block128_sum(v * v, s_red);
    v = v * rsqrtf(ss / static_cast<float>(HD) + eps) * (is_q ? q_norm : k_norm)[t];
    if (rope_mode != 2) {
        s_v[t] = v;
        __syncthreads();
        const bool neox = rope_mode == 0;
        const int i = neox ? (t & (HD / 2 - 1)) : (t >> 1);         // frequency index
        const bool first = neox ? (t < HD / 2) : ((t & 1) == 0);    // a of the (a, b) pair
        const int partner = neox ? (first ? t + HD / 2 : t - HD / 2) : (t ^ 1);
        const float theta = static_cast<float>(pos) * exp2f(-log2f(rope_base) * 2.0f * static_cast<float>(i) / static_cast<float>(HD));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float o = s_v[partner];
        v = first ? (v * cs - o * sn) : (v * cs + o * sn);
    }
    if (is_q) {
        q_out[(static_cast<int64_t>(row) * n_qh + h) * HD + t] = v;
    } else {
        k_cache[static_cast<int64_t>(slot) * kv_dim + (h - n_qh) * HD + t] = __float2half(v);
    }
}

void launch_head_post(const float* in, int n_rows, int in_stride, int n_qh, int n_kvh, const float* q_norm,
                      const float* k_norm, float eps, float rope_base, int rope_mode, const DraftCtl* ctl, int pos_add,
                      float* q_out, half* k_cache, half* v_cache, cudaStream_t stream, int ring_mask) {
    dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(n_qh + 2 * n_kvh));
    k_head_post<<<grid, 128, 0, stream>>>(in, in_stride, n_qh, n_kvh, q_norm, k_norm, eps, rope_base, rope_mode, ctl,
                                          pos_add, q_out, k_cache, v_cache, ring_mask);
}

// Draft block attention, one CTA per (kv head, query row, key split) serving all G query heads of the kv head, so
// a K/V row is read n_q times instead of n_head * n_q times (the per-head kernel was L2-bound past ~2k keys).
// 16 lane groups of 8 lanes walk keys in parallel, a lane holding 16 channels (two 16-byte loads per row).
// The split count is fixed at launch (the draft graph is captured once and pos0 lives on the device); each split
// takes ceil((k_hi - k_lo) / n_split) keys and k_draft_attn_combine folds the partials. Scores are in the log2
// domain (Q pre-scaled by log2(e)) so the softmax uses bare exp2f.
template <int G>
__global__ void __launch_bounds__(128) k_draft_attn_dev(const float* __restrict__ Q, const half* __restrict__ K,
                                                        const half* __restrict__ V, float* __restrict__ part,
                                                        float2* __restrict__ meta, int n_k, int n_head, int n_head_kv,
                                                        const DraftCtl* __restrict__ ctl, bool is_swa, int n_swa,
                                                        float scale, int q_row0, int ring_mask) {
    constexpr int HD = 128;
    constexpr int NGRP = 16;
    const int hk = blockIdx.x;
    const int qi = blockIdx.y;
    const int split = blockIdx.z, n_split = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gidx = warp * 4 + (lane >> 3), sl = lane & 7;
    const int pos0 = ctl->pos0;
    const int q_pos = q_row0 < 0 ? pos0 : pos0 + q_row0 + qi;
    const int k_lo = is_swa ? max(0, q_pos - n_swa + 1) : 0;
    const int k_hi = pos0 + n_k;
    const int chunk = (k_hi - k_lo + n_split - 1) / n_split;
    const int j0 = k_lo + split * chunk;
    const int j1 = min(k_hi, j0 + chunk);

    float q[G][16], m[G], l[G], o[G][16];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(Q + (static_cast<int64_t>(qi) * n_head + hk * G + g) * HD + sl * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = qp[i];
            q[g][4 * i] = v.x * scale; q[g][4 * i + 1] = v.y * scale; q[g][4 * i + 2] = v.z * scale; q[g][4 * i + 3] = v.w * scale;
        }
        m[g] = -1e30f;
        l[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) o[g][d] = 0.0f;
    }
    // Warp-uniform trip count (full-mask shuffles); tail groups compute on a clamped key and skip the update.
    for (int jw = j0 + warp * 4; jw < j1; jw += NGRP) {
        const bool valid = jw + (lane >> 3) < j1;
        const int j = valid ? jw + (lane >> 3) : j0;
        const int slot = ring_mask ? (j & ring_mask) : j;
        const int64_t off = (static_cast<int64_t>(slot) * n_head_kv + hk) * HD + sl * 16;
        const uint4 k0 = *reinterpret_cast<const uint4*>(K + off), k1 = *reinterpret_cast<const uint4*>(K + off + 8);
        const uint4 v0 = *reinterpret_cast<const uint4*>(V + off), v1 = *reinterpret_cast<const uint4*>(V + off + 8);
        float kf[16], vf[16];
        const half2* kh0 = reinterpret_cast<const half2*>(&k0);
        const half2* kh1 = reinterpret_cast<const half2*>(&k1);
        const half2* vh0 = reinterpret_cast<const half2*>(&v0);
        const half2* vh1 = reinterpret_cast<const half2*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __half22float2(kh0[i]); kf[2 * i] = a.x; kf[2 * i + 1] = a.y;
            a = __half22float2(kh1[i]); kf[8 + 2 * i] = a.x; kf[8 + 2 * i + 1] = a.y;
            a = __half22float2(vh0[i]); vf[2 * i] = a.x; vf[2 * i + 1] = a.y;
            a = __half22float2(vh1[i]); vf[8 + 2 * i] = a.x; vf[8 + 2 * i + 1] = a.y;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < 16; ++d) s += q[g][d] * kf[d];
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            if (!valid) continue;
            const float mn = fmaxf(m[g], s);
            const float a = exp2f(m[g] - mn), p = exp2f(s - mn);
            m[g] = mn;
            l[g] = l[g] * a + p;
#pragma unroll
            for (int d = 0; d < 16; ++d) o[g][d] = o[g][d] * a + p * vf[d];
        }
    }

    __shared__ float s_m[NGRP][G], s_l[NGRP][G], s_o[NGRP][G][HD];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (sl == 0) { s_m[gidx][g] = m[g]; s_l[gidx][g] = l[g]; }
#pragma unroll
        for (int d = 0; d < 16; ++d) s_o[gidx][g][sl * 16 + d] = o[g][d];
    }
    __syncthreads();
    // tid == channel (128 threads == HD)
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -1e30f;
#pragma unroll
        for (int i = 0; i < NGRP; ++i) M = fmaxf(M, s_m[i][g]);
        float L = 0.0f, O = 0.0f;
#pragma unroll
        for (int i = 0; i < NGRP; ++i) {
            const float sc = s_l[i][g] > 0.0f ? exp2f(s_m[i][g] - M) : 0.0f;
            L += s_l[i][g] * sc;
            O += s_o[i][g][tid] * sc;
        }
        const int64_t idx = (static_cast<int64_t>(qi) * n_head + hk * G + g) * n_split + split;
        part[idx * HD + tid] = O;
        if (tid == 0) meta[idx] = make_float2(M, L);
    }
}

__global__ void k_draft_attn_combine(const float* __restrict__ part, const float2* __restrict__ meta,
                                     float* __restrict__ out, block_q8_1* __restrict__ out_q8, int n_head, int n_split) {
    constexpr int HD = 128;
    const int h = blockIdx.x, qi = blockIdx.y, tid = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(qi) * n_head + h) * n_split;
    float M = -1e30f;
    for (int sp = 0; sp < n_split; ++sp) {
        const float2 ml = meta[base + sp];
        if (ml.y > 0.0f) M = fmaxf(M, ml.x);
    }
    float L = 0.0f, O = 0.0f;
    for (int sp = 0; sp < n_split; ++sp) {
        const float2 ml = meta[base + sp];
        if (ml.y > 0.0f) {
            const float sc = exp2f(ml.x - M);
            L += ml.y * sc;
            O += part[(base + sp) * HD + tid] * sc;
        }
    }
    const float r = L > 0.0f ? O / L : 0.0f;
    const int64_t col = (static_cast<int64_t>(qi) * n_head + h) * HD + tid;
    out[col] = r;
    quantize_q8_1_lane(r, out_q8 + col / 32, tid & 31);
}

void launch_draft_attn_dev(const float* Q, const half* K, const half* V, float* out, block_q8_1* out_q8, float* part,
                           float2* meta, int n_split, int n_q, int n_k, int n_head, int n_head_kv, const DraftCtl* ctl,
                           bool is_swa, int n_swa, cudaStream_t stream, int q_row0, int ring_mask) {
    const int G = n_head / n_head_kv;
    dim3 grid(static_cast<unsigned int>(n_head_kv), static_cast<unsigned int>(n_q), static_cast<unsigned int>(n_split));
    const float scale = rsqrtf(128.0f) * 1.4426950408889634f;
    switch (n_head % n_head_kv == 0 ? G : 0) {
        case 1: k_draft_attn_dev<1><<<grid, 128, 0, stream>>>(Q, K, V, part, meta, n_k, n_head, n_head_kv, ctl, is_swa, n_swa, scale, q_row0, ring_mask); break;
        case 2: k_draft_attn_dev<2><<<grid, 128, 0, stream>>>(Q, K, V, part, meta, n_k, n_head, n_head_kv, ctl, is_swa, n_swa, scale, q_row0, ring_mask); break;
        case 3: k_draft_attn_dev<3><<<grid, 128, 0, stream>>>(Q, K, V, part, meta, n_k, n_head, n_head_kv, ctl, is_swa, n_swa, scale, q_row0, ring_mask); break;
        case 4: k_draft_attn_dev<4><<<grid, 128, 0, stream>>>(Q, K, V, part, meta, n_k, n_head, n_head_kv, ctl, is_swa, n_swa, scale, q_row0, ring_mask); break;
        default: throw std::runtime_error("launch_draft_attn_dev: unsupported GQA ratio");
    }
    k_draft_attn_combine<<<dim3(static_cast<unsigned int>(n_head), static_cast<unsigned int>(n_q)), 128, 0, stream>>>(
        part, meta, out, out_q8, n_head, n_split);
}

__global__ void k_add_rms_norm_q8_1(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ w,
                                    float* __restrict__ h, block_q8_1* __restrict__ hq, int n, float eps) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float* xr = x + row * n;
    const float* orow = o ? o + row * n : nullptr;
    float ss = 0.0f;
    for (int c = tid; c < n; c += blockDim.x) {
        float v = xr[c];
        if (orow) { v += orow[c]; xr[c] = v; }
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_part[32];
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? s_part[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = rsqrtf(v / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = s_part[0];
    const int nb = n / 32;
    for (int blk = warp; blk < nb; blk += nw) {
        const int c = blk * 32 + lane;
        const float v = xr[c] * inv * w[c];
        h[row * n + c] = v;
        quantize_q8_1_lane(v, hq + row * nb + blk, lane);
    }
}

void launch_add_rms_norm_q8_1(float* x, const float* o, const float* w, float* h, block_q8_1* hq, int n_embd, int n_rows,
                              float eps, cudaStream_t stream) {
    // 1024 threads: the per-block Q8_1 loop (72 blocks for 2304) is the latency, not the bandwidth
    k_add_rms_norm_q8_1<<<n_rows, 1024, 0, stream>>>(x, o, w, h, hq, n_embd, eps);
}

__global__ void k_swiglu_q8_1(const float* __restrict__ gu, int n_ff, block_q8_1* __restrict__ act) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = n_ff / 32;
    if (blk >= nb) return;
    const int c = blk * 32 + (threadIdx.x & 31);
    const float* r = gu + static_cast<int64_t>(row) * 2 * n_ff;
    const float g = r[c];
    quantize_q8_1_lane(g / (1.0f + expf(-g)) * r[n_ff + c], act + static_cast<int64_t>(row) * nb + blk, threadIdx.x & 31);
}

void launch_swiglu_q8_1(const float* gu, int n_ff, int n_rows, block_q8_1* act_q8, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>((n_ff / 32 + 7) / 8), static_cast<unsigned int>(n_rows));
    k_swiglu_q8_1<<<grid, 256, 0, stream>>>(gu, n_ff, act_q8);
}

constexpr int kMaxCand = 64;

__device__ __forceinline__ float splitmix_unit(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (static_cast<float>(x >> 40) + 0.5f) * (1.0f / 16777216.0f); // (0, 1)
}

// One warp per candidate: score = cand_v + LM_row . delta, 16 LM bytes per lane per load.
__global__ void k_rescore_scores(const int8_t* __restrict__ lm_qs, const half* __restrict__ lm_d, int64_t qs_row_bytes,
                                 int64_t d_row_elems, int n_embd, const int32_t* __restrict__ cand_i,
                                 const float* __restrict__ cand_v, int K, const float* __restrict__ delta,
                                 float* __restrict__ scores) {
    const int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (c >= K) return;
    const int tok = cand_i[c];
    const int4* q = reinterpret_cast<const int4*>(lm_qs + static_cast<int64_t>(tok) * qs_row_bytes);
    const half* d = lm_d + static_cast<int64_t>(tok) * d_row_elems;
    const float4* dl4 = reinterpret_cast<const float4*>(delta);
    float acc = 0.0f;
    for (int ch = lane; ch < n_embd / 16; ch += 32) {
        const int4 v = q[ch];
        const int w4[4] = {v.x, v.y, v.z, v.w};
        float part = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 dv = dl4[ch * 4 + j];
            part += static_cast<float>(static_cast<int8_t>(w4[j] & 0xff)) * dv.x +
                    static_cast<float>(static_cast<int8_t>((w4[j] >> 8) & 0xff)) * dv.y +
                    static_cast<float>(static_cast<int8_t>((w4[j] >> 16) & 0xff)) * dv.z +
                    static_cast<float>(static_cast<int8_t>((w4[j] >> 24) & 0xff)) * dv.w;
        }
        acc += __half2float(d[(ch * 16) >> 5]) * part;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) scores[c] = cand_v[c] + acc;
}

__global__ void k_cand_finalize(const int32_t* __restrict__ cand_i, const float* __restrict__ scores, int K,
                                bool apply_softcap, float softcap, const DraftCtl* __restrict__ ctl, int slot,
                                int32_t* __restrict__ out_tok, int32_t* __restrict__ out_ids, float* __restrict__ out_q,
                                float* __restrict__ out_conf) {
    __shared__ float s_score[kMaxCand];
    __shared__ float s_sorted[kMaxCand];
    __shared__ int s_sid[kMaxCand];
    __shared__ float s_q[kMaxCand];
    const int tid = threadIdx.x;
    if (tid < K) {
        float sc = scores[tid];
        if (apply_softcap && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
        s_score[tid] = sc;
    }
    __syncthreads();
    if (tid < K) { // rank sort, ties by candidate order
        const float v = s_score[tid];
        int r = 0;
        for (int j = 0; j < K; ++j) {
            const float o = s_score[j];
            r += (o > v) || (o == v && j < tid);
        }
        s_sorted[r] = v;
        s_sid[r] = cand_i[tid];
    }
    __syncthreads();
    if (tid == 0) {
        const float temp = ctl->temperature;
        const bool greedy = temp <= 0.0f;
        const float T = greedy ? 1.0f : temp;
        // sample_host semantics on the candidate set: top_k -> tempered softmax -> min_p -> top_p
        int keep = K;
        if (!greedy && ctl->top_k > 0 && ctl->top_k < keep) keep = ctl->top_k;
        float sum = 0.0f;
        for (int j = 0; j < keep; ++j) { s_q[j] = expf((s_sorted[j] - s_sorted[0]) / T); sum += s_q[j]; }
        int cut = keep;
        if (!greedy) {
            if (ctl->min_p > 0.0f) {
                for (int j = 1; j < cut; ++j) if (s_q[j] < ctl->min_p * s_q[0]) { cut = j; break; }
            }
            if (ctl->top_p < 1.0f) {
                float acc = 0.0f;
                for (int j = 0; j < cut; ++j) { acc += s_q[j] / sum; if (acc >= ctl->top_p) { cut = j + 1; break; } }
            }
        }
        float tot = 0.0f;
        for (int j = 0; j < cut; ++j) tot += s_q[j];
        for (int j = 0; j < K; ++j) s_q[j] = (j < cut) ? s_q[j] / tot : 0.0f;
        int pick = 0;
        if (!greedy) {
            const uint64_t seed = (static_cast<uint64_t>(ctl->seed_hi) << 32) | ctl->seed_lo;
            float u = splitmix_unit(seed ^ (static_cast<uint64_t>(slot + 1) * 0xD1B54A32D192ED03ULL));
            pick = cut - 1;
            for (int j = 0; j < cut; ++j) { u -= s_q[j]; if (u <= 0.0f) { pick = j; break; } }
        }
        *out_tok = s_sid[pick];
        *out_conf = s_q[0];
    }
    __syncthreads();
    if (tid < K) { out_ids[tid] = s_sid[tid]; out_q[tid] = s_q[tid]; }
}

void launch_rescore_finalize(const PackedWeight& lm, const int32_t* cand_i, const float* cand_v, int K, const float* delta,
                             bool apply_softcap, float softcap, const DraftCtl* ctl, int slot, float* scores_scratch,
                             int32_t* out_tok, int32_t* out_ids, float* out_q, float* out_conf, cudaStream_t stream) {
    const float* scores = cand_v;
    if (delta) {
        k_rescore_scores<<<(K + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const int8_t*>(lm.qs), reinterpret_cast<const half*>(lm.scales),
                                                          lm.qs_row_bytes, lm.d_row_bytes / 2, static_cast<int>(lm.K), cand_i,
                                                          cand_v, K, delta, scores_scratch);
        scores = scores_scratch;
    }
    k_cand_finalize<<<1, kMaxCand, 0, stream>>>(cand_i, scores, K, apply_softcap, softcap, ctl, slot, out_tok, out_ids, out_q,
                                                out_conf);
}

// x staged in shared memory; one warp per output row, 8 halves (one uint4) per lane per load.
__device__ __forceinline__ float dot_f16_row(const half* __restrict__ w, const float* __restrict__ sx, int K, int lane) {
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    float acc = 0.0f;
    for (int c = lane; c < K / 8; c += 32) {
        const uint4 u = w8[c];
        const half2* h = reinterpret_cast<const half2*>(&u);
        const float* x = sx + c * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            acc += f.x * x[2 * j] + f.y * x[2 * j + 1];
        }
    }
    return warp_reduce_sum(acc);
}

__global__ void k_markov_joint(const float* __restrict__ state, const half* __restrict__ w1, const int32_t* __restrict__ prev,
                               const float* __restrict__ a, const float* __restrict__ b, const half* __restrict__ wj,
                               float* __restrict__ out, int R, int E) {
    extern __shared__ float s_x[];
    const int K = 2 * R + 2 * E;
    const int tok = *prev;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v;
        if (i < R) v = state[i];
        else if (i < 2 * R) v = __half2float(w1[static_cast<int64_t>(tok) * R + (i - R)]);
        else if (i < 2 * R + E) v = a[i - 2 * R];
        else v = b[i - 2 * R - E];
        s_x[i] = v;
    }
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= 3 * R) return;
    const float r = dot_f16_row(wj + static_cast<int64_t>(row) * K, s_x, K, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) out[row] = r;
}

void launch_markov_joint(const float* state, const half* w1, const int32_t* prev, const float* a, const float* b,
                         const half* w_joint, float* joint_out, int R, int E, cudaStream_t stream) {
    const size_t smem = static_cast<size_t>(2 * R + 2 * E) * sizeof(float);
    k_markov_joint<<<(3 * R + 7) / 8, 256, smem, stream>>>(state, w1, prev, a, b, w_joint, joint_out, R, E);
}

__global__ void k_markov_hidden(const float* __restrict__ joint, const float* __restrict__ jb, float* __restrict__ state,
                                const half* __restrict__ who, const float* __restrict__ bho, float* __restrict__ delta,
                                int R, int E) {
    extern __shared__ float s_m[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        s_m[i] = tanhf(joint[2 * R + i] + jb[2 * R + i]);
        if (blockIdx.x == 0) { // the RNN state is read again only by the next slot's joint kernel
            const float g = 1.0f / (1.0f + expf(-(joint[i] + jb[i])));
            const float c = tanhf(joint[R + i] + jb[R + i]);
            state[i] = c + g * (state[i] - c);
        }
    }
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= E) return;
    const float r = dot_f16_row(who + static_cast<int64_t>(row) * R, s_m, R, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) delta[row] = r + (bho ? bho[row] : 0.0f);
}

void launch_markov_hidden(const float* joint_out, const float* joint_b, float* state, const half* w_ho, const float* b_ho,
                          float* delta, int R, int E, cudaStream_t stream) {
    k_markov_hidden<<<(E + 7) / 8, 256, static_cast<size_t>(R) * sizeof(float), stream>>>(joint_out, joint_b, state, w_ho, b_ho,
                                                                                        delta, R, E);
}

__global__ void k_dequant_soa_q8_0_rows(const int8_t* __restrict__ qs, const half* __restrict__ d, int64_t qs_rb,
                                        int64_t d_re, int K, int64_t v0, float* __restrict__ dst) {
    const int64_t r = blockIdx.x;
    const int64_t v = v0 + r;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        dst[r * K + k] = __half2float(d[v * d_re + (k >> 5)]) * static_cast<float>(qs[v * qs_rb + k]);
    }
}

void launch_dequant_soa_q8_0_rows_f32(const PackedWeight& W, int64_t v0, int64_t n, float* dst, cudaStream_t stream) {
    k_dequant_soa_q8_0_rows<<<static_cast<unsigned int>(n), 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales), W.qs_row_bytes, W.d_row_bytes / 2,
        static_cast<int>(W.K), v0, dst);
}

// One warp per 32-block, Q8_0 rounding (d = amax / 127, q = round(x / d)).
__global__ void k_quantize_rows_soa_q8_0(const float* __restrict__ src, int64_t v0, int R, int8_t* __restrict__ qs,
                                         half* __restrict__ d, int64_t qs_rb, int64_t d_re, float* __restrict__ c) {
    const int64_t r = blockIdx.x;
    const int64_t v = v0 + r;
    const int lane = threadIdx.x & 31, blk = threadIdx.x >> 5;
    const float* row = src + r * (R + 1);
    if (blk < R / 32) {
        const float x = row[blk * 32 + lane];
        const float amax = warp_reduce_max(fabsf(x));
        const float dd = amax / 127.0f;
        const float df = __half2float(__float2half(dd));
        qs[v * qs_rb + blk * 32 + lane] = (amax == 0.0f) ? 0 : static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, roundf(x / df))));
        if (lane == 0) d[v * d_re + blk] = __float2half(dd);
    }
    if (threadIdx.x == 0) c[v] = row[R];
}

void launch_quantize_rows_soa_q8_0(const float* src, int64_t v0, int64_t n, int R, PackedWeight& P, float* c,
                                   cudaStream_t stream) {
    // One thread per element and one warp per Q8_0 block: R is the block size and must fill whole warps.
    if (R <= 0 || R > 1024 || (R % 32) != 0) {
        throw std::runtime_error("launch_quantize_rows_soa_q8_0: R must be a multiple of 32 in [32, 1024] (R=" +
                                 std::to_string(R) + ")");
    }
    k_quantize_rows_soa_q8_0<<<static_cast<unsigned int>(n), R, 0, stream>>>(
        src, v0, R, reinterpret_cast<int8_t*>(P.qs), reinterpret_cast<half*>(P.scales), P.qs_row_bytes, P.d_row_bytes / 2, c);
}

__global__ void k_markov_update_q8(const float* __restrict__ joint, const float* __restrict__ jb, float* __restrict__ state,
                                   block_q8_1* __restrict__ m_q8, int R) {
    for (int i = threadIdx.x; i < R; i += blockDim.x) { // R % 32 == 0, blockDim multiple of 32
        const float g = 1.0f / (1.0f + expf(-(joint[i] + jb[i])));
        const float c = tanhf(joint[R + i] + jb[R + i]);
        state[i] = c + g * (state[i] - c);
        quantize_q8_1_lane(tanhf(joint[2 * R + i] + jb[2 * R + i]), m_q8 + i / 32, i & 31);
    }
}

void launch_markov_update_q8(const float* joint_out, const float* joint_b, float* state, block_q8_1* m_q8, int R,
                             cudaStream_t stream) {
    k_markov_update_q8<<<1, 256, 0, stream>>>(joint_out, joint_b, state, m_q8, R);
}

__global__ void k_combine_softcap(float* __restrict__ row, const float* __restrict__ pm, const float* __restrict__ c, int n,
                                  float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = row[i] + pm[i] + c[i];
    row[i] = softcap > 0.0f ? softcap * tanhf(v / softcap) : v;
}

void launch_combine_softcap(float* row, const float* pm, const float* c, int n, float softcap, cudaStream_t stream) {
    k_combine_softcap<<<(n + 255) / 256, 256, 0, stream>>>(row, pm, c, n, softcap);
}

} // namespace cuda
} // namespace inkling
