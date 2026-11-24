#include "common.cuh"
#include "kernels.cuh"
#include "kv_quant.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace inkling {
namespace cuda {

// ============================================================================
// Online Relative-Position-Bias + Dynamic Sink FlashAttention (Decode & Prefill)
// Eliminates kq_mask intermediate tensor completely!
//
// Inkling 2 Attention math:
//   score(t, j) = dot(Q[t, h], K[j, hk]) / sqrt(head_dim)
//               + (dist < n_extent ? dot(R[t, h], rel_bias[dist]) : 0)
//               - sink[t, h]
//   with zero sink: initial online softmax state on split 0 is (m = 0.0f, l = 1.0f, O = 0.0f)
//   so denominator = exp(0 - m) + sum_j exp(score_j - m).
//   SWA mask: attend j iff 0 <= (pos_q - pos_k) < n_swa  (ring buffer slot j = pos_k % cache_len)
//   Full mask: attend j iff 0 <= pos_k <= pos_q (slot j = pos_k)
// ============================================================================

template <int HEAD_DIM, int N_REL, int THREADS_PER_BLOCK, KVCacheType KV_T>
__global__ void k_inkling2_flash_attn_split(
        const float* __restrict__ Q,
        const float* __restrict__ R,
        const float* __restrict__ sinks,
        const uint8_t* __restrict__ K_cache,
        const uint8_t* __restrict__ V_cache,
        const float* __restrict__ rel_bias,
        float* __restrict__ out,
        float* __restrict__ split_partial,
        float2* __restrict__ split_meta,
        const int32_t* __restrict__ d_pos,
        int64_t n_tokens,
        int cache_len,
        bool is_swa,
        int n_swa,
        int n_head,
        int n_head_kv,
        int n_extent,
        int n_splits,
        const int32_t* __restrict__ block_table, int max_blocks) {
    // Grid: (n_head, n_splits, n_tokens)
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int64_t t = blockIdx.z;
    const int hk = h / (n_head / n_head_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = THREADS_PER_BLOCK >> 5;

    const int32_t pos_q = d_pos[t];
    const int32_t k_start = is_swa ? max(0, pos_q - n_swa + 1) : 0;
    const int32_t k_end = pos_q + 1;
    const int32_t total_kv = k_end - k_start;

    const int32_t chunk = (total_kv + n_splits - 1) / n_splits;
    const int32_t j0 = k_start + split_id * chunk;
    const int32_t j1 = min(k_end, j0 + chunk);

    // Load Q[h] (128 floats -> 4 per lane in a warp) and R[h] (16 floats -> first 16 lanes)
    // Wait: let's have every warp process different KV positions!
    // Each warp holds Q[h][lane + 32*d] (4 floats) and computes KQ dot across 32 lanes via warp_reduce_sum,
    // AND accumulates O[lane + 32*d]!
    static_assert(HEAD_DIM == 128, "Specialized for head_dim=128");
    const float q_scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const float* Q_ptr = Q + (t * n_head + h) * HEAD_DIM;
    const float* R_ptr = R + (t * n_head + h) * N_REL;
    const float sink_val = sinks[t * n_head + h];

    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = Q_ptr[i * 32 + lane] * q_scale;
    }
    const float r_reg = (lane < N_REL) ? R_ptr[lane] : 0.0f;

    // Online softmax state per warp:
    // Only warp 0 of split 0 starts with zero-sink (m=0, l=1); all others start with (-1e30, 0).
    float m_w = (split_id == 0 && warp == 0) ? 0.0f : -1e30f;
    float l_w = (split_id == 0 && warp == 0) ? 1.0f : 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t kv_row = kv_row_bytes(KV_T, static_cast<int64_t>(n_head_kv) * HEAD_DIM);
    const int64_t kv_data = kv_data_bytes_per_row(KV_T, static_cast<int64_t>(n_head_kv) * HEAD_DIM);

    for (int32_t pos_k = j0 + warp; pos_k < j1; pos_k += nwarps) {
        const int32_t slot = kv_phys_row(pos_k, cache_len, is_swa, block_table, max_blocks);
        const uint8_t* Kr = K_cache + static_cast<int64_t>(slot) * kv_row;
        const uint8_t* Vr = V_cache + static_cast<int64_t>(slot) * kv_row;

        float kq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kq += q_reg[i] * kv_load1<KV_T>(Kr, kv_data, hk * HEAD_DIM + i * 32 + lane);
        }

        const int32_t dist = pos_q - pos_k;
        float rb = 0.0f;
        if (lane < N_REL && dist < n_extent) {
            rb = r_reg * rel_bias[dist * N_REL + lane];
        }

        // Combined reduction for kq + rb!
        float s = warp_reduce_sum(kq + rb) - sink_val;

        const float m_new = fmaxf(m_w, s);
        const float alpha = expf(m_w - m_new);
        const float p = expf(s - m_new);
        m_w = m_new;
        l_w = l_w * alpha + p;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o_reg[i] = o_reg[i] * alpha + p * kv_load1<KV_T>(Vr, kv_data, hk * HEAD_DIM + i * 32 + lane);
        }
    }

    // Reduce across warps inside the CTA
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][HEAD_DIM];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp][i * 32 + lane] = o_reg[i];
    }
    __syncthreads();

    // Warp 0 combines all warps in this split
    if (warp == 0) {
        float m_blk = -1e30f;
        for (int wp = 0; wp < nwarps; ++wp) m_blk = fmaxf(m_blk, s_m[wp]);

        float l_blk = 0.0f;
        float o_blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int wp = 0; wp < nwarps; ++wp) {
            const float sc = (s_l[wp] > 0.0f) ? expf(s_m[wp] - m_blk) : 0.0f;
            l_blk += s_l[wp] * sc;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_blk[i] += s_o[wp][i * 32 + lane] * sc;
            }
        }

        if (n_splits == 1) {
            const float inv_l = 1.0f / l_blk;
            float* dst = out + (t * n_head + h) * HEAD_DIM;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[i * 32 + lane] = o_blk[i] * inv_l;
            }
        } else {
            const int64_t idx = (t * n_head + h) * n_splits + split_id;
            if (lane == 0) split_meta[idx] = make_float2(m_blk, l_blk);
            float* pdst = split_partial + idx * HEAD_DIM;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pdst[i * 32 + lane] = o_blk[i];
            }
        }
    }
}

template <int HEAD_DIM>
__global__ void k_inkling2_flash_attn_combine(
        const float* __restrict__ split_partial,
        const float2* __restrict__ split_meta,
        float* __restrict__ out,
        int n_head, int n_splits) {
    const int h = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (HEAD_DIM)
    if (tid >= HEAD_DIM) return;

    const int64_t base = (t * n_head + h) * n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        float2 ml = split_meta[base + s];
        if (ml.y > 0.0f) m_max = fmaxf(m_max, ml.x);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float2 ml = split_meta[base + s];
        if (ml.y > 0.0f) {
            float sc = expf(ml.x - m_max);
            l_tot += ml.y * sc;
            o_tot += split_partial[(base + s) * HEAD_DIM + tid] * sc;
        }
    }
    out[(t * n_head + h) * HEAD_DIM + tid] = o_tot / l_tot;
}

// Generic head_dim / n_rel fallback (for modified models with head_dim != 128 or n_rel != 16)
template <KVCacheType KV_T>
__global__ void k_inkling2_flash_attn_generic(
        const float* __restrict__ Q,
        const float* __restrict__ R,
        const float* __restrict__ sinks,
        const uint8_t* __restrict__ K_cache,
        const uint8_t* __restrict__ V_cache,
        const float* __restrict__ rel_bias,
        float* __restrict__ out,
        const int32_t* __restrict__ d_pos,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_extent,
        const int32_t* __restrict__ block_table, int max_blocks) {
    const int h = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int hk = h / (n_head / n_head_kv);
    const int tid = threadIdx.x; // 128 threads

    const int32_t pos_q = d_pos[t];
    const int32_t k_start = is_swa ? max(0, pos_q - n_swa + 1) : 0;
    const int32_t k_end = pos_q + 1;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));
    const float sink_val = sinks[t * n_head + h];
    const float* Q_ptr = Q + (t * n_head + h) * head_dim;
    const float* R_ptr = R + (t * n_head + h) * n_rel;

    extern __shared__ float smem[];
    float* s_o = smem; // [head_dim]
    float* s_part = smem + head_dim; // [4]
    for (int d = tid; d < head_dim; d += blockDim.x) s_o[d] = 0.0f;
    __shared__ float m_cur, l_cur;
    if (tid == 0) { m_cur = 0.0f; l_cur = 1.0f; }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int64_t kv_row = kv_row_bytes(KV_T, static_cast<int64_t>(n_head_kv) * head_dim);
    const int64_t kv_data = kv_data_bytes_per_row(KV_T, static_cast<int64_t>(n_head_kv) * head_dim);

    for (int32_t pos_k = k_start; pos_k < k_end; ++pos_k) {
        const int32_t slot = kv_phys_row(pos_k, cache_len, is_swa, block_table, max_blocks);
        const uint8_t* Kr = K_cache + static_cast<int64_t>(slot) * kv_row;
        const uint8_t* Vr = V_cache + static_cast<int64_t>(slot) * kv_row;

        float kq = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            kq += Q_ptr[d] * q_scale * kv_load1<KV_T>(Kr, kv_data, hk * head_dim + d);
        }
        const int32_t dist = pos_q - pos_k;
        if (tid < n_rel && dist < n_extent) {
            kq += R_ptr[tid] * rel_bias[dist * n_rel + tid];
        }
        kq = warp_reduce_sum(kq);
        if (lane == 0) s_part[warp] = kq;
        __syncthreads();
        __shared__ float alpha_s, p_s;
        if (tid == 0) {
            float s = 0.0f;
            for (int wp = 0; wp < nwarps; ++wp) s += s_part[wp];
            s -= sink_val;
            float mn = fmaxf(m_cur, s);
            alpha_s = expf(m_cur - mn);
            p_s = expf(s - mn);
            m_cur = mn;
            l_cur = l_cur * alpha_s + p_s;
        }
        __syncthreads();
        const float alpha = alpha_s;
        const float p = p_s;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            s_o[d] = s_o[d] * alpha + p * kv_load1<KV_T>(Vr, kv_data, hk * head_dim + d);
        }
        __syncthreads();
    }
    const float inv_l = 1.0f / l_cur;
    float* dst = out + (t * n_head + h) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        dst[d] = s_o[d] * inv_l;
    }
}

// GQA-shared decode/verify attention: one CTA per (kv head, split, token) serves all G query heads that
// share the kv head, so each K/V row is loaded once instead of G times. 16 lane-groups of 8 lanes each
// walk keys in parallel (lane = 16 dims, two 16-byte loads per row), which replaces the old
// one-key-per-warp loop that left ctx>=512 decode latency-bound on 24 CTAs.
// With n_splits > 1 the last CTA of a (token, kv head) folds the split partials (atomic ticket), and the
// output gate sigmoid + Q8_1 quantization for Wo are fused into the epilogue.
__host__ __device__ inline int attn_policy_splits(const AttnSplitPolicy& p, int pos, bool is_swa, int n_swa) {
    int bound = p.full_len;
    for (int i = 0; i < p.n_bounds; ++i) {
        if (pos < p.bounds[i]) { bound = p.bounds[i] < p.full_len ? p.bounds[i] : p.full_len; break; }
    }
    const int eff = is_swa ? (bound < n_swa ? bound : n_swa) : bound;
    int s = eff / 64;
    s = s < 1 ? 1 : s;
    const int cap = attn_decode_split_cap(eff, p.kv_type);
    return s > cap ? cap : s;
}

// PAGED: rows come from a block table (kv_phys_row); a separate instantiation so the contiguous kernels keep their
// code and register allocation.
template <int G, bool SLOTS, KVCacheType KV_T, bool PAGED>
__global__ void __launch_bounds__(128) k_attn_gqa(
        const float* __restrict__ Q,
        const float* __restrict__ R,
        const float* __restrict__ sinks,
        const uint8_t* __restrict__ K_cache,
        const uint8_t* __restrict__ V_cache,
        const float* __restrict__ rel_bias,
        const float* __restrict__ gate, int64_t gate_stride,
        float* __restrict__ out_f32,
        block_q8_1* __restrict__ out_q8,
        float* __restrict__ split_partial,
        float2* __restrict__ split_meta,
        unsigned int* __restrict__ split_counter,
        const int32_t* __restrict__ d_pos,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int n_extent, int n_splits_grid,
        AttnSplitPolicy policy, const int32_t* __restrict__ slot_ids, int64_t slot_kv_bytes,
        const int32_t* __restrict__ block_table, int max_blocks) {
    constexpr int HD = 128;
    constexpr int NGRP = 16;
    // G = heads handled by this CTA (all heads of one kv head, or 1 at short context for more CTAs)
    const int h0 = blockIdx.x * G;
    const int hk = h0 / (n_head / n_head_kv);
    const int split = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gidx = warp * 4 + (lane >> 3);
    const int sl = lane & 7;

    const int32_t pos_q = d_pos[t];
    if constexpr (PAGED) {
        if constexpr (SLOTS) block_table += slot_ids[t] * max_blocks;
    } else if constexpr (SLOTS && KV_T == KVCacheType::F16) {
        // Offset in halves, as before quantized caches: the byte form costs this instantiation 8 registers.
        const int64_t off = slot_ids[t] * (slot_kv_bytes >> 1);
        K_cache = reinterpret_cast<const uint8_t*>(reinterpret_cast<const half*>(K_cache) + off);
        V_cache = reinterpret_cast<const uint8_t*>(reinterpret_cast<const half*>(V_cache) + off);
    } else if constexpr (SLOTS) {
        const int64_t off = slot_ids[t] * slot_kv_bytes;
        K_cache += off;
        V_cache += off;
    }
    // With a policy, the split count is a function of the token position only, exactly what the B=1
    // decode graph of that position's KV bucket uses: verify batches then reproduce decode bit for bit.
    const int n_splits = policy.enabled ? attn_policy_splits(policy, pos_q, is_swa, n_swa) : n_splits_grid;
    if (split >= n_splits) return;
    const int32_t k_start = is_swa ? max(0, pos_q - n_swa + 1) : 0;
    const int32_t k_end = pos_q + 1;
    const int32_t chunk = (k_end - k_start + n_splits - 1) / n_splits;
    const int32_t j0 = k_start + split * chunk;
    const int32_t j1 = min(k_end, j0 + chunk);

    // Quantized caches keep scores in the log2 domain (Q, R and the sink pre-scaled by log2(e)): their decode is
    // ALU-bound and exp2f skips expf's range reduction. F16 stays in the natural domain, bit for bit as before.
    constexpr bool kLog2 = KV_T != KVCacheType::F16;
    constexpr float kDom = kLog2 ? 1.4426950408889634f : 1.0f;
    const float q_scale = kLog2 ? rsqrtf(static_cast<float>(HD)) * kDom : rsqrtf(static_cast<float>(HD));
    auto dexp = [](float x) { return kLog2 ? exp2f(x) : expf(x); };
    float q[G][16];
    float2 r[G];
    float sink[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = h0 + g;
        const float4* qp = reinterpret_cast<const float4*>(Q + (static_cast<int64_t>(t) * n_head + h) * HD + sl * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = qp[i];
            q[g][4 * i + 0] = v.x * q_scale;
            q[g][4 * i + 1] = v.y * q_scale;
            q[g][4 * i + 2] = v.z * q_scale;
            q[g][4 * i + 3] = v.w * q_scale;
        }
        r[g] = *reinterpret_cast<const float2*>(R + (static_cast<int64_t>(t) * n_head + h) * 16 + sl * 2);
        sink[g] = sinks[static_cast<int64_t>(t) * n_head + h];
        if constexpr (kLog2) {
            r[g].x *= kDom;
            r[g].y *= kDom;
            sink[g] *= kDom;
        }
    }
    // INT4: q . (code * scale + min) = scale * (q . code) + min * sum(q); the lane's 16 channels share one group.
    float q_sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q_sum[g] = 0.0f;
        if constexpr (KV_T == KVCacheType::INT4) {
#pragma unroll
            for (int d = 0; d < 16; ++d) q_sum[g] = __fadd_rn(q_sum[g], q[g][d]);
        }
    }

    // The zero-logit sink contributes exp(0 - m) to the denominator exactly once: (m=0, l=1) seed.
    const bool seed = (split == 0 && gidx == 0);
    // v_bias: INT4 sum_j p_j * min_j of the lane's group, the same for all 16 channels, added to o once at the end.
    float m[G], l[G], o[G][16], v_bias[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = seed ? 0.0f : -1e30f;
        l[g] = seed ? 1.0f : 0.0f;
        v_bias[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) o[g][d] = 0.0f;
    }

    // Trip count must be warp-uniform: the 8-lane shuffles below use a full mask, and letting one lane group
    // leave the loop early deadlocks the warp. Tail groups compute on a clamped key and skip the update.
    for (int32_t pkw = j0 + warp * 4; pkw < j1; pkw += NGRP) {
        const bool valid = (pkw + (lane >> 3)) < j1;
        const int32_t pk = valid ? (pkw + (lane >> 3)) : j0;
        int32_t slot;
        if constexpr (PAGED) slot = kv_phys_row(pk, cache_len, is_swa, block_table, max_blocks);
        else slot = is_swa ? (pk % cache_len) : pk;
        float kf[16], vf[16];
        float2 ksm = make_float2(1.0f, 0.0f), vsm = ksm; // quantized: (scale, min) of the codes in kf / vf
        if constexpr (KV_T == KVCacheType::F16) {
            const half* Kh = reinterpret_cast<const half*>(K_cache);
            const half* Vh = reinterpret_cast<const half*>(V_cache);
            const int64_t off = (static_cast<int64_t>(slot) * n_head_kv + hk) * HD + sl * 16;
            const uint4 k0 = *reinterpret_cast<const uint4*>(Kh + off);
            const uint4 k1 = *reinterpret_cast<const uint4*>(Kh + off + 8);
            const uint4 v0 = *reinterpret_cast<const uint4*>(Vh + off);
            const uint4 v1 = *reinterpret_cast<const uint4*>(Vh + off + 8);
            const half2* kh0 = reinterpret_cast<const half2*>(&k0);
            const half2* kh1 = reinterpret_cast<const half2*>(&k1);
            const half2* vh0 = reinterpret_cast<const half2*>(&v0);
            const half2* vh1 = reinterpret_cast<const half2*>(&v1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 a = __half22float2(kh0[i]); kf[2 * i] = a.x; kf[2 * i + 1] = a.y;
                float2 b = __half22float2(kh1[i]); kf[8 + 2 * i] = b.x; kf[8 + 2 * i + 1] = b.y;
                float2 c = __half22float2(vh0[i]); vf[2 * i] = c.x; vf[2 * i + 1] = c.y;
                float2 e = __half22float2(vh1[i]); vf[8 + 2 * i] = e.x; vf[8 + 2 * i + 1] = e.y;
            }
        } else {
            // Lane sl's 16 channels lie inside group (hk * HD + sl * 16) / 32: one data load + one scale load.
            const int64_t kv_row = kv_row_bytes(KV_T, static_cast<int64_t>(n_head_kv) * HD);
            const int64_t kv_data = kv_data_bytes_per_row(KV_T, static_cast<int64_t>(n_head_kv) * HD);
            const int64_t row_off = static_cast<int64_t>(slot) * kv_row;
            ksm = kv_load16_codes<KV_T>(K_cache + row_off, kv_data, hk * HD + sl * 16, kf);
            vsm = kv_load16_codes<KV_T>(V_cache + row_off, kv_data, hk * HD + sl * 16, vf);
        }
        const int32_t dist = pos_q - pk;
        const float2 rb = (dist < n_extent) ? *reinterpret_cast<const float2*>(rel_bias + static_cast<int64_t>(dist) * 16 + sl * 2)
                                            : make_float2(0.0f, 0.0f);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s;
            if constexpr (KV_T == KVCacheType::F16) {
                s = r[g].x * rb.x + r[g].y * rb.y;
#pragma unroll
                for (int d = 0; d < 16; ++d) s += q[g][d] * kf[d];
            } else {
                // Group scale applied once per lane, before the reduction (lanes of one group share it anyway).
                // Explicit roundings: free FMA contraction picked differently for G = 1 and G = 3, and the B = 1
                // decode (G = 3 at long context) must stay bitwise equal to verify (G = 1); see attn_gqa_plan.
                s = __fmaf_rn(r[g].y, rb.y, __fmul_rn(r[g].x, rb.x));
                float dot = __fmul_rn(q[g][0], kf[0]);
#pragma unroll
                for (int d = 1; d < 16; ++d) dot = __fmaf_rn(q[g][d], kf[d], dot);
                s = __fmaf_rn(dot, ksm.x, s);
                if constexpr (KV_T == KVCacheType::INT4) s = __fmaf_rn(q_sum[g], ksm.y, s);
            }
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s -= sink[g];
            if (!valid) continue;
            const float m_new = fmaxf(m[g], s);
            const float alpha = dexp(m[g] - m_new);
            const float p = dexp(s - m_new);
            m[g] = m_new;
            l[g] = l[g] * alpha + p;
            if constexpr (KV_T == KVCacheType::F16) {
#pragma unroll
                for (int d = 0; d < 16; ++d) o[g][d] = o[g][d] * alpha + p * vf[d];
            } else {
                const float pv = __fmul_rn(p, vsm.x);
#pragma unroll
                for (int d = 0; d < 16; ++d) o[g][d] = __fmaf_rn(pv, vf[d], __fmul_rn(o[g][d], alpha));
                if constexpr (KV_T == KVCacheType::INT4) v_bias[g] = __fmaf_rn(p, vsm.y, __fmul_rn(v_bias[g], alpha));
            }
        }
    }
    if constexpr (KV_T == KVCacheType::INT4) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[g][d] = __fadd_rn(o[g][d], v_bias[g]);
        }
    }

    __shared__ float s_m[NGRP][G];
    __shared__ float s_l[NGRP][G];
    __shared__ float s_o[NGRP][G][HD];
    __shared__ float s_fin[G][HD];
    __shared__ bool s_last;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (sl == 0) { s_m[gidx][g] = m[g]; s_l[gidx][g] = l[g]; }
#pragma unroll
        for (int d = 0; d < 16; ++d) s_o[gidx][g][sl * 16 + d] = o[g][d];
    }
    __syncthreads();

    __shared__ float s_sc[NGRP][G];
    __shared__ float s_ML[2][G];
    if (tid < G) {
        float M = -1e30f;
        for (int i = 0; i < NGRP; ++i) M = fmaxf(M, s_m[i][tid]);
        float L = 0.0f;
        for (int i = 0; i < NGRP; ++i) {
            const float sc = (s_l[i][tid] > 0.0f) ? dexp(s_m[i][tid] - M) : 0.0f;
            s_sc[i][tid] = sc;
            L += s_l[i][tid] * sc;
        }
        s_ML[0][tid] = M;
        s_ML[1][tid] = L;
    }
    __syncthreads();
    // tid == dim index (128 threads == HD)
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float O = 0.0f;
#pragma unroll
        for (int i = 0; i < NGRP; ++i) O += s_o[i][g][tid] * s_sc[i][g];
        if (n_splits == 1) {
            s_fin[g][tid] = O / s_ML[1][g];
        } else {
            const int h = h0 + g;
            const int64_t idx = (static_cast<int64_t>(t) * n_head + h) * n_splits_grid + split;
            split_partial[idx * HD + tid] = O;
            if (tid == 0) split_meta[idx] = make_float2(s_ML[0][g], s_ML[1][g]);
        }
    }

    if (n_splits > 1) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int ticket = atomicAdd(&split_counter[t * gridDim.x + blockIdx.x], 1u);
            s_last = (ticket == static_cast<unsigned int>(n_splits - 1));
            if (s_last) split_counter[t * gridDim.x + blockIdx.x] = 0u; // re-arm for the next launch / graph replay
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = h0 + g;
            const int64_t base = (static_cast<int64_t>(t) * n_head + h) * n_splits_grid;
            float M = -1e30f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float2 ml = __ldcg(split_meta + base + sp);
                if (ml.y > 0.0f) M = fmaxf(M, ml.x);
            }
            float L = 0.0f, O = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float2 ml = __ldcg(split_meta + base + sp);
                if (ml.y > 0.0f) {
                    const float sc = dexp(ml.x - M);
                    L += ml.y * sc;
                    O += __ldcg(split_partial + (base + sp) * HD + tid) * sc;
                }
            }
            s_fin[g][tid] = O / L;
        }
    }
    __syncthreads();

    // Epilogue: y = attn * sigmoid(gate) (if gate), written as f32 and (optionally) Q8_1 blocks of 32.
    const int q_dim = n_head * HD;
    for (int blk = warp; blk < G * (HD / 32); blk += 4) {
        const int g = blk / (HD / 32);
        const int col_in_head = (blk % (HD / 32)) * 32 + lane;
        const int c = (h0 + g) * HD + col_in_head;
        float v = s_fin[g][col_in_head];
        if (gate) {
            const float gv = gate[static_cast<int64_t>(t) * gate_stride + c];
            v = v * (1.0f / (1.0f + expf(-gv)));
        }
        out_f32[static_cast<int64_t>(t) * q_dim + c] = v;
        if (out_q8) quantize_q8_1_lane(v, out_q8 + static_cast<int64_t>(t) * (q_dim / 32) + c / 32, lane);
    }
}

bool attn_gqa_supported(int n_head, int n_head_kv, int head_dim, int n_rel) {
    if (head_dim != 128 || n_rel != 16 || n_head_kv <= 0 || n_head % n_head_kv != 0) return false;
    const int G = n_head / n_head_kv;
    return G == 1 || G == 2 || G == 3 || G == 4;
}

AttnPlan attn_gqa_plan(int max_ctx_hint, bool is_swa, int n_swa, int64_t n_tokens, int n_head, int n_head_kv,
                       int max_splits, int max_tok_splits, KVCacheType kv_type) {
    AttnPlan p;
    const int eff = is_swa ? std::min(max_ctx_hint, n_swa) : max_ctx_hint;
    // Measured on RTX 2080 Ti (mb_fa sweep): a single decode token is latency-bound, so one head per CTA
    // (3x the CTAs) wins at every length; multi-token batches are bandwidth-bound and want the shared K/V.
    // Exception: long-context quantized caches (attn_decode_long) share the dequantized rows.
    if (n_tokens == 1) {
        p.share_kv = attn_decode_long(eff, kv_type);
        p.n_splits = std::max(1, std::min(std::min(max_splits, attn_decode_split_cap(eff, kv_type)), eff / 64));
    } else {
        p.share_kv = true;
        p.n_splits = (eff > 256 && n_tokens * 2 <= max_tok_splits) ? 2 : 1;
    }
    return p;
}

int attn_policy_splits_host(const AttnSplitPolicy& p, int pos, bool is_swa, int n_swa) {
    return attn_policy_splits(p, pos, is_swa, n_swa);
}

void launch_attn_gqa_gated(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache, const float* rel_bias,
        const float* gate, int64_t gate_stride,
        float* out_f32, block_q8_1* out_q8,
        float* split_partial, float2* split_meta, unsigned int* split_counter,
        const int32_t* d_pos, int64_t n_tokens, int n_splits, bool share_kv,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int n_extent,
        cudaStream_t stream, const AttnSplitPolicy& policy, const int32_t* d_slot_ids, int64_t slot_kv_bytes,
        KVCacheType kv_type, const int32_t* block_table, int max_blocks) {
    const int G = share_kv ? n_head / n_head_kv : 1;
    dim3 grid(static_cast<unsigned int>(n_head / G), static_cast<unsigned int>(n_splits), static_cast<unsigned int>(n_tokens));
    const uint8_t* Kc = static_cast<const uint8_t*>(K_cache);
    const uint8_t* Vc = static_cast<const uint8_t*>(V_cache);
#define INK_ATTN_GQA_T(GG, T) (block_table ? (d_slot_ids ? k_attn_gqa<GG, true, T, true> : k_attn_gqa<GG, false, T, true>) \
                                           : (d_slot_ids ? k_attn_gqa<GG, true, T, false> : k_attn_gqa<GG, false, T, false>)) \
        <<<grid, 128, 0, stream>>>(Q, R, sinks, Kc, Vc, rel_bias, gate, gate_stride, \
        out_f32, out_q8, split_partial, split_meta, split_counter, d_pos, cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, n_splits, policy, \
        d_slot_ids, slot_kv_bytes, block_table, max_blocks)
#define INK_ATTN_GQA(GG) \
    switch (kv_type) { \
        case KVCacheType::F16: INK_ATTN_GQA_T(GG, KVCacheType::F16); break; \
        case KVCacheType::INT8: INK_ATTN_GQA_T(GG, KVCacheType::INT8); break; \
        case KVCacheType::INT4: INK_ATTN_GQA_T(GG, KVCacheType::INT4); break; \
    }
    switch (G) {
        case 1: INK_ATTN_GQA(1); break;
        case 2: INK_ATTN_GQA(2); break;
        case 3: INK_ATTN_GQA(3); break;
        case 4: INK_ATTN_GQA(4); break;
        default: throw std::runtime_error("launch_attn_gqa_gated: unsupported GQA ratio");
    }
#undef INK_ATTN_GQA
#undef INK_ATTN_GQA_T
}

// Tiled prefill attention (B > 16, head_dim 128, n_rel 16). k_attn_gqa runs one CTA per (kv head, token) and so
// streams the whole K/V window from L2 once per query token; here one CTA serves 16 consecutive query tokens of
// all G heads of a kv head (warp w = head hk * G + w), so each 32-key K/V tile is read into shared memory once per
// 16 tokens and both products run on tensor cores (mma.sync m16n8k8, FP32 accumulate).
// Q and P are split into FP16 hi + lo parts (two MMAs each) so the scores and the P @ V sum keep ~FP32 accuracy
// against k_attn_gqa (K / V are FP16 in the cache already, so they need no split).
// Measured and rejected: one FP16 MMA for P (kernel -10%, -21% with Q too; isolated error 3e-4 / 1.8e-3 against
// the 2e-3 bound) moves the real-model last-token logits to cos 0.989 against the split version, more than an
// INT8 cache does (0.994), which breaks the quantized-cache guard of the engine integration test.
// The C fragment of S = Q K^T has exactly the A layout of P for P @ V (common.cuh), so P never leaves registers.
namespace {

constexpr int kTqTok = 16;          // query tokens per CTA (the MMA M dimension)
constexpr int kTqKeys = 32;         // keys per shared-memory tile
constexpr int kTqLd = 128 + 8;      // halves per smem row: 272-byte stride puts the 8 ldmatrix rows in distinct banks

__device__ __forceinline__ uint32_t tq_pack(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void tq_split(float a, float b, uint32_t& hi, uint32_t& lo) {
    const half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = tq_pack(a - hf.x, b - hf.y);
}

template <int G, KVCacheType KV_T, bool PAGED>
__global__ void __launch_bounds__(G * 32) k_attn_prefill_tiled(
        const float* __restrict__ Q, const float* __restrict__ R, const float* __restrict__ sinks,
        const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache, const float* __restrict__ rel_bias,
        const float* __restrict__ gate, int64_t gate_stride, float* __restrict__ out_f32,
        const int32_t* __restrict__ d_pos, int n_tokens,
        int cache_len, bool is_swa, int n_swa, int n_head, int n_head_kv, int n_extent,
        const int32_t* __restrict__ block_table, int max_blocks) {
    constexpr int HD = 128;
    __shared__ __align__(16) half sK[kTqKeys * kTqLd];
    __shared__ __align__(16) half sV[kTqKeys * kTqLd];
    __shared__ __align__(16) float sR[G][kTqTok][16];

    const int hk = blockIdx.x;
    const int t0 = blockIdx.y * kTqTok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int h = hk * G + warp;
    const int tA = min(t0 + g, n_tokens - 1), tB = min(t0 + g + 8, n_tokens - 1);
    const int t_last = min(t0 + kTqTok - 1, n_tokens - 1);
    const int32_t posA = d_pos[tA], posB = d_pos[tB];
    const int32_t k_lo = is_swa ? max(0, d_pos[t0] - n_swa + 1) : 0;
    const int32_t k_hi = d_pos[t_last];

    const float q_scale = rsqrtf(static_cast<float>(HD));
    uint32_t qh[16][2], ql[16][2];
    {
        const float* qa = Q + (static_cast<int64_t>(tA) * n_head + h) * HD + 2 * qd;
        const float* qb = Q + (static_cast<int64_t>(tB) * n_head + h) * HD + 2 * qd;
#pragma unroll
        for (int kc = 0; kc < 16; ++kc) {
            const float2 a = *reinterpret_cast<const float2*>(qa + kc * 8);
            const float2 b = *reinterpret_cast<const float2*>(qb + kc * 8);
            tq_split(a.x * q_scale, a.y * q_scale, qh[kc][0], ql[kc][0]);
            tq_split(b.x * q_scale, b.y * q_scale, qh[kc][1], ql[kc][1]);
        }
    }
    for (int i = lane; i < kTqTok * 16; i += 32) {
        const int r = i >> 4, c = i & 15;
        sR[warp][r][c] = R[(static_cast<int64_t>(min(t0 + r, n_tokens - 1)) * n_head + h) * 16 + c];
    }
    const float sinkA = sinks[static_cast<int64_t>(tA) * n_head + h];
    const float sinkB = sinks[static_cast<int64_t>(tB) * n_head + h];

    // Zero-logit sink: (m = 0, l = 1) seed. l is kept as a per-thread partial (summed over the quad at the end),
    // so only one lane of each quad carries the 1.
    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mA = 0.0f, mB = 0.0f;
    float lA = (qd == 0) ? 1.0f : 0.0f, lB = lA;

    for (int32_t k0 = k_lo; k0 <= k_hi; k0 += kTqKeys) {
        for (int i = threadIdx.x; i < kTqKeys * 16; i += G * 32) {
            const int r = i >> 4, c = (i & 15) * 8;
            const int32_t pk = min(k0 + r, k_hi);
            int32_t slot;
            if constexpr (PAGED) slot = kv_phys_row(pk, cache_len, is_swa, block_table, max_blocks);
            else slot = is_swa ? (pk % cache_len) : pk;
            if constexpr (KV_T == KVCacheType::F16) {
                const half* Kh = reinterpret_cast<const half*>(K_cache);
                const half* Vh = reinterpret_cast<const half*>(V_cache);
                const int64_t off = (static_cast<int64_t>(slot) * n_head_kv + hk) * HD + c;
                *reinterpret_cast<int4*>(sK + r * kTqLd + c) = *reinterpret_cast<const int4*>(Kh + off);
                *reinterpret_cast<int4*>(sV + r * kTqLd + c) = *reinterpret_cast<const int4*>(Vh + off);
            } else {
                // Dequantized to FP16 on the way into shared memory; the MMA body below is format-agnostic.
                const int64_t row_off = static_cast<int64_t>(slot) * kv_row_bytes(KV_T, static_cast<int64_t>(n_head_kv) * HD);
                const int64_t kv_data = kv_data_bytes_per_row(KV_T, static_cast<int64_t>(n_head_kv) * HD);
                *reinterpret_cast<int4*>(sK + r * kTqLd + c) = kv_load8_h<KV_T>(K_cache + row_off, kv_data, hk * HD + c);
                *reinterpret_cast<int4*>(sV + r * kTqLd + c) = kv_load8_h<KV_T>(V_cache + row_off, kv_data, hk * HD + c);
            }
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
        for (int kc4 = 0; kc4 < 16; kc4 += 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                ldmatrix_x4(b, sK + (8 * j + (lane & 7)) * kTqLd + 8 * (kc4 + (lane >> 3)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma_m16n8k8_f32(s[j], qh[kc4 + i][0], qh[kc4 + i][1], b[i]);
                    mma_m16n8k8_f32(s[j], ql[kc4 + i][0], ql[kc4 + i][1], b[i]);
                }
            }
        }

        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool rowB = e >= 2;
                const int32_t key = k0 + 8 * j + 2 * qd + (e & 1);
                const int32_t dist = (rowB ? posB : posA) - key;
                const bool valid = key <= k_hi && dist >= 0 && (!is_swa || dist < n_swa);
                float v = -INFINITY;
                if (valid) {
                    float bias = 0.0f;
                    if (dist < n_extent) {
                        const float4* rr = reinterpret_cast<const float4*>(sR[warp][g + (rowB ? 8 : 0)]);
                        const float4* rb = reinterpret_cast<const float4*>(rel_bias + static_cast<int64_t>(dist) * 16);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 x = rr[i], y = __ldg(rb + i);
                            bias += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
                        }
                    }
                    v = s[j][e] + bias - (rowB ? sinkB : sinkA);
                }
                s[j][e] = v;
                if (rowB) mxB = fmaxf(mxB, v); else mxA = fmaxf(mxA, v);
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
        const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
        const float alA = expf(mA - mnA), alB = expf(mB - mnB);
        mA = mnA; mB = mnB;
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j][0] = expf(s[j][0] - mnA); s[j][1] = expf(s[j][1] - mnA);
            s[j][2] = expf(s[j][2] - mnB); s[j][3] = expf(s[j][3] - mnB);
            sumA += s[j][0] + s[j][1];
            sumB += s[j][2] + s[j][3];
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
#pragma unroll
        for (int n = 0; n < 16; ++n) { o[n][0] *= alA; o[n][1] *= alA; o[n][2] *= alB; o[n][3] *= alB; }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ph0, ph1, pl0, pl1;
            tq_split(s[j][0], s[j][1], ph0, pl0);
            tq_split(s[j][2], s[j][3], ph1, pl1);
#pragma unroll
            for (int n4 = 0; n4 < 16; n4 += 4) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + (8 * j + (lane & 7)) * kTqLd + 8 * (n4 + (lane >> 3)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma_m16n8k8_f32(o[n4 + i], ph0, ph1, b[i]);
                    mma_m16n8k8_f32(o[n4 + i], pl0, pl1, b[i]);
                }
            }
        }
        __syncthreads();
    }

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);
    const float invA = 1.0f / lA, invB = 1.0f / lB;
    const int q_dim = n_head * HD;
#pragma unroll
    for (int rsel = 0; rsel < 2; ++rsel) {
        const int t = t0 + g + 8 * rsel;
        if (t >= n_tokens) continue;
        const float inv = rsel ? invB : invA;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int c = h * HD + 8 * n + 2 * qd;
            float v0 = o[n][2 * rsel] * inv, v1 = o[n][2 * rsel + 1] * inv;
            if (gate) {
                const float2 gv = *reinterpret_cast<const float2*>(gate + static_cast<int64_t>(t) * gate_stride + c);
                v0 *= 1.0f / (1.0f + expf(-gv.x));
                v1 *= 1.0f / (1.0f + expf(-gv.y));
            }
            *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(t) * q_dim + c) = make_float2(v0, v1);
        }
    }
}

} // namespace

bool launch_attn_prefill_tiled(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache, const float* rel_bias,
        const float* gate, int64_t gate_stride, float* out_f32, block_q8_1* out_q8,
        const int32_t* d_pos, int64_t n_tokens, int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int n_extent, cudaStream_t stream, KVCacheType kv_type,
        const int32_t* block_table, int max_blocks) {
    if (n_tokens <= 0 || !attn_gqa_supported(n_head, n_head_kv, 128, 16)) return false;
    // float2 gate loads need an even stride
    if (gate && (gate_stride & 1)) return false;
    const int G = n_head / n_head_kv;
    dim3 grid(static_cast<unsigned int>(n_head_kv), static_cast<unsigned int>((n_tokens + kTqTok - 1) / kTqTok));
    const uint8_t* Kc = static_cast<const uint8_t*>(K_cache);
    const uint8_t* Vc = static_cast<const uint8_t*>(V_cache);
#define INK_ATTN_TILED_T(GG, T) (block_table ? k_attn_prefill_tiled<GG, T, true> : k_attn_prefill_tiled<GG, T, false>) \
        <<<grid, GG * 32, 0, stream>>>(Q, R, sinks, Kc, Vc, rel_bias, \
        gate, gate_stride, out_f32, d_pos, static_cast<int>(n_tokens), cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, \
        block_table, max_blocks)
#define INK_ATTN_TILED(GG) \
    switch (kv_type) { \
        case KVCacheType::F16: INK_ATTN_TILED_T(GG, KVCacheType::F16); break; \
        case KVCacheType::INT8: INK_ATTN_TILED_T(GG, KVCacheType::INT8); break; \
        case KVCacheType::INT4: INK_ATTN_TILED_T(GG, KVCacheType::INT4); break; \
    }
    switch (G) {
        case 1: INK_ATTN_TILED(1); break;
        case 2: INK_ATTN_TILED(2); break;
        case 3: INK_ATTN_TILED(3); break;
        case 4: INK_ATTN_TILED(4); break;
        default: return false;
    }
#undef INK_ATTN_TILED
#undef INK_ATTN_TILED_T
    if (out_q8) launch_quantize_q8_1(out_f32, out_q8, static_cast<int64_t>(n_head) * 128, n_tokens, stream);
    return true;
}

void launch_inkling2_flash_attn(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache,
        const float* rel_bias,
        float* out,
        float* split_partial, float2* split_meta,
        const int32_t* d_pos, int64_t n_tokens,
        int max_ctx_hint, int cache_len,
        bool is_swa, int n_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_extent,
        cudaStream_t stream, KVCacheType kv_type, const int32_t* block_table, int max_blocks) {
    if (kv_type != KVCacheType::F16 && head_dim % kKVQuantGroup != 0) {
        throw std::runtime_error("launch_inkling2_flash_attn: quantized K/V needs head_dim % 32 == 0");
    }
    const uint8_t* Kc = static_cast<const uint8_t*>(K_cache);
    const uint8_t* Vc = static_cast<const uint8_t*>(V_cache);
    if (head_dim == 128 && n_rel == 16) {
        // Choose splits so total CTAs >= ~136 on RTX 2080 Ti (68 SMs) for long KV
        int effective_kv = is_swa ? std::min(max_ctx_hint, n_swa) : max_ctx_hint;
        int n_splits = 1;
        if (n_tokens == 1 && split_partial != nullptr && split_meta != nullptr) {
            if (effective_kv > 4096) n_splits = 8;
            else if (effective_kv > 1024) n_splits = 4;
            else if (effective_kv > 512 && !is_swa) n_splits = 4;
        }
        constexpr int THREADS = 128; // 4 warps
        dim3 grid(static_cast<unsigned int>(n_head),
                  static_cast<unsigned int>(n_splits),
                  static_cast<unsigned int>(n_tokens));
#define INK_FA_SPLIT(T) k_inkling2_flash_attn_split<128, 16, THREADS, T><<<grid, THREADS, 0, stream>>>( \
            Q, R, sinks, Kc, Vc, rel_bias, out, split_partial, split_meta, d_pos, n_tokens, cache_len, \
            is_swa, n_swa, n_head, n_head_kv, n_extent, n_splits, block_table, max_blocks)
        switch (kv_type) {
            case KVCacheType::F16: INK_FA_SPLIT(KVCacheType::F16); break;
            case KVCacheType::INT8: INK_FA_SPLIT(KVCacheType::INT8); break;
            case KVCacheType::INT4: INK_FA_SPLIT(KVCacheType::INT4); break;
        }
#undef INK_FA_SPLIT
        if (n_splits > 1) {
            dim3 cgrid(static_cast<unsigned int>(n_head), static_cast<unsigned int>(n_tokens));
            k_inkling2_flash_attn_combine<128><<<cgrid, 128, 0, stream>>>(
                split_partial, split_meta, out, n_head, n_splits);
        }
    } else {
        dim3 grid(static_cast<unsigned int>(n_head), static_cast<unsigned int>(n_tokens));
        size_t smem = static_cast<size_t>(head_dim + 4) * sizeof(float);
#define INK_FA_GENERIC(T) k_inkling2_flash_attn_generic<T><<<grid, 128, smem, stream>>>( \
            Q, R, sinks, Kc, Vc, rel_bias, out, d_pos, cache_len, is_swa, n_swa, n_head, n_head_kv, head_dim, n_rel, n_extent, \
            block_table, max_blocks)
        switch (kv_type) {
            case KVCacheType::F16: INK_FA_GENERIC(KVCacheType::F16); break;
            case KVCacheType::INT8: INK_FA_GENERIC(KVCacheType::INT8); break;
            case KVCacheType::INT4: INK_FA_GENERIC(KVCacheType::INT4); break;
        }
#undef INK_FA_GENERIC
    }
}

} // namespace cuda
} // namespace inkling
