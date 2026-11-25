#include "vision_kernels.cuh"
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace inkling {
namespace cuda {

namespace {

__global__ void k_vision_add_pos_and_cls(float* __restrict__ hidden,
                                         const float* __restrict__ cls_embd,
                                         const float* __restrict__ pos_embd,
                                         int grid_size,
                                         int hp,
                                         int wp,
                                         int D) {
    const int row = static_cast<int>(blockIdx.x);
    const int d0 = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (d0 >= D) return;

    if (row == 0) {
        hidden[d0] = cls_embd[d0];
        return;
    }

    const int p = row - 1;
    const int py = p / wp;
    const int px = p - py * wp;

    const float src_y = (static_cast<float>(py) + 0.5f) * static_cast<float>(grid_size) / static_cast<float>(hp) - 0.5f;
    const float src_x = (static_cast<float>(px) + 0.5f) * static_cast<float>(grid_size) / static_cast<float>(wp) - 0.5f;

    const float fy = floorf(src_y);
    const float fx = floorf(src_x);
    const float frac_y = src_y - fy;
    const float frac_x = src_x - fx;

    const float wy0 = fmaxf(0.0f, 1.0f - frac_y);
    const float wy1 = fmaxf(0.0f, frac_y);
    const float wx0 = fmaxf(0.0f, 1.0f - frac_x);
    const float wx1 = fmaxf(0.0f, frac_x);

    const int iy0 = max(0, min(grid_size - 1, static_cast<int>(fy)));
    const int iy1 = max(0, min(grid_size - 1, static_cast<int>(fy) + 1));
    const int ix0 = max(0, min(grid_size - 1, static_cast<int>(fx)));
    const int ix1 = max(0, min(grid_size - 1, static_cast<int>(fx) + 1));

    const float pe =
        (wy0 * wx0) * pos_embd[static_cast<size_t>(iy0 * grid_size + ix0) * D + d0] +
        (wy0 * wx1) * pos_embd[static_cast<size_t>(iy0 * grid_size + ix1) * D + d0] +
        (wy1 * wx0) * pos_embd[static_cast<size_t>(iy1 * grid_size + ix0) * D + d0] +
        (wy1 * wx1) * pos_embd[static_cast<size_t>(iy1 * grid_size + ix1) * D + d0];

    hidden[static_cast<size_t>(row) * D + d0] += pe;
}

template <typename OutT, bool ToHalf>
__global__ void k_vision_layernorm(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   const float* __restrict__ b,
                                   OutT* __restrict__ y,
                                   int D,
                                   float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const float* xr = x + static_cast<size_t>(row) * D;
    OutT* yr = y + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        const float v = xr[i];
        sum += v;
        sum2 += v * v;
    }

    __shared__ float s_sum[32];
    __shared__ float s_sum2[32];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    sum = warp_reduce_sum(sum);
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) {
        s_sum[warp] = sum;
        s_sum2[warp] = sum2;
    }
    __syncthreads();

    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    float total_sum = 0.0f;
    float total_sum2 = 0.0f;
    if (warp == 0) {
        total_sum = (lane < n_warps) ? s_sum[lane] : 0.0f;
        total_sum2 = (lane < n_warps) ? s_sum2[lane] : 0.0f;
        total_sum = warp_reduce_sum(total_sum);
        total_sum2 = warp_reduce_sum(total_sum2);
        if (lane == 0) {
            const float mean = total_sum / static_cast<float>(D);
            const float var = fmaxf(0.0f, total_sum2 / static_cast<float>(D) - mean * mean);
            s_sum[0] = mean;
            s_sum2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_sum[0];
    const float inv_std = s_sum2[0];

    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        const float bias_val = b ? b[i] : 0.0f;
        const float norm_val = (xr[i] - mean) * inv_std * w[i] + bias_val;
        if constexpr (ToHalf) {
            yr[i] = __float2half(norm_val);
        } else {
            yr[i] = norm_val;
        }
    }
}

__global__ void k_vision_qkv_bias_rope2d_split(const float* __restrict__ qkv_f32,
                                             const float* __restrict__ bqkv,
                                             half* __restrict__ q_f16,
                                             half* __restrict__ k_f16,
                                             half* __restrict__ v_f16,
                                             int n_seq,
                                             int wp,
                                             int num_heads,
                                             int head_dim,
                                             float rope_theta) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_seq) return;

    const int D = num_heads * head_dim;
    const int quarter = head_dim >> 2;
    const int spatial_dim = head_dim >> 1;
    const int n_pairs_total = num_heads * (head_dim >> 1);

    const int pid = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (pid >= n_pairs_total) return;

    const int head = pid / spatial_dim;
    const int pair_in_head = pid - head * spatial_dim; // 0 .. head_dim/2 - 1
    const int d0 = pair_in_head * 2;
    const int d_in_model = head * head_dim + d0;

    const float* row = qkv_f32 + static_cast<size_t>(tok) * (3 * D);
    const float q0 = row[d_in_model] + (bqkv ? bqkv[d_in_model] : 0.0f);
    const float q1 = row[d_in_model + 1] + (bqkv ? bqkv[d_in_model + 1] : 0.0f);
    const float k0 = row[D + d_in_model] + (bqkv ? bqkv[D + d_in_model] : 0.0f);
    const float k1 = row[D + d_in_model + 1] + (bqkv ? bqkv[D + d_in_model + 1] : 0.0f);
    const float v0 = row[2 * D + d_in_model] + (bqkv ? bqkv[2 * D + d_in_model] : 0.0f);
    const float v1 = row[2 * D + d_in_model + 1] + (bqkv ? bqkv[2 * D + d_in_model + 1] : 0.0f);

    const size_t dst_off = static_cast<size_t>(tok) * D + d_in_model;
    v_f16[dst_off] = __float2half(v0);
    v_f16[dst_off + 1] = __float2half(v1);

    float pos = 0.0f;
    int freq_idx = pair_in_head;
    if (tok > 0) {
        const int p = tok - 1;
        const int py = p / wp;
        const int px = p - py * wp;
        // Width frequencies occupy [0, head_dim/2), height frequencies occupy [head_dim/2, head_dim).
        if (pair_in_head < quarter) {
            pos = static_cast<float>(px + 1);
            freq_idx = pair_in_head;
        } else {
            pos = static_cast<float>(py + 1);
            freq_idx = pair_in_head - quarter;
        }
    }

    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(spatial_dim));
    const float theta = pos * inv_freq;
    float s = 0.0f, c = 1.0f;
    sincosf(theta, &s, &c);

    q_f16[dst_off] = __float2half(q0 * c - q1 * s);
    q_f16[dst_off + 1] = __float2half(q1 * c + q0 * s);
    k_f16[dst_off] = __float2half(k0 * c - k1 * s);
    k_f16[dst_off + 1] = __float2half(k1 * c + k0 * s);
}

// 4 warps per CTA; each warp handles 1 query row; tiles of Bc=32 keys/values in shared memory.
// Supports any head_dim <= 128 divisible by 2.
template <int MAX_D_PER_LANE>
__global__ void k_vision_flash_attn_f16(const half* __restrict__ Q,
                                        const half* __restrict__ K,
                                        const half* __restrict__ V,
                                        half* __restrict__ out,
                                        int n_seq,
                                        int num_heads,
                                        int head_dim,
                                        float scale) {
    constexpr int Br = 4;
    constexpr int Bc = 32;

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;
    const int q_idx = static_cast<int>(blockIdx.x) * Br + warp;
    const int head = static_cast<int>(blockIdx.y);
    const int D = num_heads * head_dim;
    const int smem_stride = head_dim + 8; // +8 halfs avoids shared bank conflicts

    extern __shared__ half smem[];
    half* s_K = smem;
    half* s_V = s_K + Bc * smem_stride;

    float q_reg[MAX_D_PER_LANE];
    float acc[MAX_D_PER_LANE];
#pragma unroll
    for (int i = 0; i < MAX_D_PER_LANE; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }

    if (q_idx < n_seq) {
        const half* q_ptr = Q + static_cast<size_t>(q_idx) * D + head * head_dim;
#pragma unroll
        for (int i = 0; i < MAX_D_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) q_reg[i] = __half2float(q_ptr[d]);
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int tile_start = 0; tile_start < n_seq; tile_start += Bc) {
        const int tile_len = min(Bc, n_seq - tile_start);

        // Cooperatively load K and V tiles into shared memory across all 128 threads.
        for (int idx = tid; idx < Bc * head_dim; idx += Br * 32) {
            const int j = idx / head_dim;
            const int d = idx - j * head_dim;
            if (j < tile_len) {
                const size_t g_off = static_cast<size_t>(tile_start + j) * D + head * head_dim + d;
                s_K[j * smem_stride + d] = K[g_off];
                s_V[j * smem_stride + d] = V[g_off];
            } else {
                s_K[j * smem_stride + d] = __float2half(0.0f);
                s_V[j * smem_stride + d] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (q_idx < n_seq) {
            float my_score = -FLT_MAX;
            for (int j = 0; j < tile_len; ++j) {
                const half* kj = s_K + j * smem_stride;
                float part = 0.0f;
#pragma unroll
                for (int i = 0; i < MAX_D_PER_LANE; ++i) {
                    const int d = lane + i * 32;
                    if (d < head_dim) {
                        part = fmaf(q_reg[i], __half2float(kj[d]), part);
                    }
                }
                const float dot = warp_reduce_sum(part);
                if (lane == j) my_score = dot * scale;
            }

            const float tile_max = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, tile_max);
            const float rescale = (tile_start == 0) ? 0.0f : expf(m_i - m_new);
            const float my_w = (lane < tile_len) ? expf(my_score - m_new) : 0.0f;
            const float l_new = l_i * rescale + warp_reduce_sum(my_w);

#pragma unroll
            for (int i = 0; i < MAX_D_PER_LANE; ++i) {
                acc[i] *= rescale;
            }

            for (int j = 0; j < tile_len; ++j) {
                const float w_j = __shfl_sync(0xffffffff, my_w, j);
                const half* vj = s_V + j * smem_stride;
#pragma unroll
                for (int i = 0; i < MAX_D_PER_LANE; ++i) {
                    const int d = lane + i * 32;
                    if (d < head_dim) {
                        acc[i] = fmaf(w_j, __half2float(vj[d]), acc[i]);
                    }
                }
            }

            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (q_idx < n_seq) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        half* out_ptr = out + static_cast<size_t>(q_idx) * D + head * head_dim;
#pragma unroll
        for (int i = 0; i < MAX_D_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                out_ptr[d] = __float2half(acc[i] * inv_l);
            }
        }
    }
}

// Tensor-core bidirectional FlashAttention for head_dim == 64 (sm_75+):
// 4 warps/CTA = 64 query rows/CTA (16 per warp), Bc = 32 keys/tile in shared memory.
__global__ void __launch_bounds__(128) k_vision_flash_attn_mma_hd64(const half* __restrict__ Q,
                                                                    const half* __restrict__ K,
                                                                    const half* __restrict__ V,
                                                                    half* __restrict__ out,
                                                                    int n_seq,
                                                                    int num_heads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int HD = 64;
    constexpr int LD = HD + 8; // 144 B row stride keeps ldmatrix banks distinct
    constexpr int Bc = 32;
    constexpr int WARPS = 4;

    __shared__ __align__(16) half sK[Bc * LD];
    __shared__ __align__(16) half sV[Bc * LD];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;  // 0..7
    const int qd = lane & 3;  // 0..3
    const int h = static_cast<int>(blockIdx.y);
    const int q_base = static_cast<int>(blockIdx.x) * (WARPS * 16) + warp * 16;

    const int tA = min(q_base + g, n_seq - 1);
    const int tB = min(q_base + g + 8, n_seq - 1);

    uint32_t q[8][2];
    {
        const half* qa = Q + (static_cast<size_t>(tA) * num_heads + h) * HD + 2 * qd;
        const half* qb = Q + (static_cast<size_t>(tB) * num_heads + h) * HD + 2 * qd;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            q[kc][0] = *reinterpret_cast<const uint32_t*>(qa + kc * 8);
            q[kc][1] = *reinterpret_cast<const uint32_t*>(qb + kc * 8);
        }
    }

    float o[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float mA = -INFINITY;
    float mB = -INFINITY;
    float lA = 0.0f;
    float lB = 0.0f;
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    for (int k0 = 0; k0 < n_seq; k0 += Bc) {
        // Cooperatively load K and V [32, 64] tiles (32 * 8 = 256 int4s).
        for (int i = static_cast<int>(threadIdx.x); i < Bc * 8; i += WARPS * 32) {
            const int r = i >> 3;
            const int c = (i & 7) * 8;
            const int pk = min(k0 + r, n_seq - 1);
            const size_t off = (static_cast<size_t>(pk) * num_heads + h) * HD + c;
            *reinterpret_cast<int4*>(sK + r * LD + c) = *reinterpret_cast<const int4*>(K + off);
            *reinterpret_cast<int4*>(sV + r * LD + c) = *reinterpret_cast<const int4*>(V + off);
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j][0] = 0.0f;
            s[j][1] = 0.0f;
            s[j][2] = 0.0f;
            s[j][3] = 0.0f;
        }
#pragma unroll
        for (int kc4 = 0; kc4 < 8; kc4 += 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                ldmatrix_x4(b, sK + (8 * j + (lane & 7)) * LD + 8 * (kc4 + (lane >> 3)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma_m16n8k8_f32(s[j], q[kc4 + i][0], q[kc4 + i][1], b[i]);
                }
            }
        }

        float mxA = -INFINITY;
        float mxB = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key_even = k0 + 8 * j + 2 * qd;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = key_even + (e & 1);
                const float v = (key < n_seq) ? (s[j][e] * kScale) : -INFINITY;
                s[j][e] = v;
                if (e < 2) mxA = fmaxf(mxA, v);
                else mxB = fmaxf(mxB, v);
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));

        const float mnA = fmaxf(mA, mxA);
        const float mnB = fmaxf(mB, mxB);
        const float alA = (k0 == 0 || !isfinite(mA)) ? 0.0f : expf(mA - mnA);
        const float alB = (k0 == 0 || !isfinite(mB)) ? 0.0f : expf(mB - mnB);
        mA = mnA;
        mB = mnB;

        float sumA = 0.0f;
        float sumB = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j][0] = expf(s[j][0] - mnA);
            s[j][1] = expf(s[j][1] - mnA);
            s[j][2] = expf(s[j][2] - mnB);
            s[j][3] = expf(s[j][3] - mnB);
            sumA += s[j][0] + s[j][1];
            sumB += s[j][2] + s[j][3];
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;

#pragma unroll
        for (int n = 0; n < 8; ++n) {
            o[n][0] *= alA;
            o[n][1] *= alA;
            o[n][2] *= alB;
            o[n][3] *= alB;
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2 h0 = __floats2half2_rn(s[j][0], s[j][1]);
            const half2 h1 = __floats2half2_rn(s[j][2], s[j][3]);
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&h0);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&h1);
#pragma unroll
            for (int n4 = 0; n4 < 8; n4 += 4) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + (8 * j + (lane & 7)) * LD + 8 * (n4 + (lane >> 3)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma_m16n8k8_f32(o[n4 + i], p0, p1, b[i]);
                }
            }
        }
        __syncthreads();
    }

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);
    const float invA = (lA > 0.0f) ? (1.0f / lA) : 0.0f;
    const float invB = (lB > 0.0f) ? (1.0f / lB) : 0.0f;

#pragma unroll
    for (int rsel = 0; rsel < 2; ++rsel) {
        const int t = q_base + g + 8 * rsel;
        if (t >= n_seq) continue;
        const float inv = rsel ? invB : invA;
        half* out_row = out + (static_cast<size_t>(t) * num_heads + h) * HD + 2 * qd;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const half2 hv = __floats2half2_rn(o[n][2 * rsel] * inv, o[n][2 * rsel + 1] * inv);
            *reinterpret_cast<half2*>(out_row + 8 * n) = hv;
        }
    }
#endif
}

__global__ void k_vision_residual_bias_layerscale(float* __restrict__ hidden,
                                                  const float* __restrict__ proj,
                                                  const float* __restrict__ bias,
                                                  const float* __restrict__ ls,
                                                  int n_rows,
                                                  int D) {
    const size_t total = static_cast<size_t>(n_rows) * D;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx % D);
    const float v = proj[idx] + (bias ? bias[d] : 0.0f);
    hidden[idx] += ls ? (v * ls[d]) : v;
}

__global__ void k_vision_bias_gelu_f16(const float* __restrict__ in_f32,
                                       const float* __restrict__ bias,
                                       half* __restrict__ out_f16,
                                       int n_rows,
                                       int cols) {
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % cols);
    const float v = in_f32[idx] + (bias ? bias[c] : 0.0f);
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    out_f16[idx] = __float2half(g);
}

__global__ void k_vision_spatial_merge_f16(const float* __restrict__ hidden,
                                           half* __restrict__ merged_f16,
                                           int rows,
                                           int cols,
                                           int merge,
                                           int D) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= rows * cols) return;
    const int d0 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (d0 >= D) return;

    const int by = tok / cols;
    const int bx = tok - by * cols;
    const int wp = cols * merge;
    const int merged_dim = merge * merge * D;
    half* dst = merged_f16 + static_cast<size_t>(tok) * merged_dim;

    for (int ir = 0; ir < merge; ++ir) {
        const int py = by * merge + ir;
        for (int ic = 0; ic < merge; ++ic) {
            const int px = bx * merge + ic;
            // +1 skips CLS row 0
            const int src_row = 1 + py * wp + px;
            const int blk = ir * merge + ic;
            dst[static_cast<size_t>(blk) * D + d0] = __float2half(hidden[static_cast<size_t>(src_row) * D + d0]);
        }
    }
}

__global__ void k_vision_add_bias_f32(float* __restrict__ y,
                                      const float* __restrict__ bias,
                                      int n_rows,
                                      int cols) {
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    y[idx] += bias[idx % cols];
}

int choose_ln_block(int D) {
    int b = 256;
    if (D >= 1024) b = 512;
    return std::min(b, 1024);
}

} // namespace

void launch_vision_add_pos_and_cls(float* hidden,
                                     const float* cls_embd,
                                     const float* pos_embd,
                                     int grid_size,
                                     int hp,
                                     int wp,
                                     int D,
                                     cudaStream_t stream) {
    if (hp <= 0 || wp <= 0 || grid_size <= 0 || D <= 0) {
        throw std::runtime_error("launch_vision_add_pos_and_cls: invalid dimensions");
    }
    const int n_seq = hp * wp + 1;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(n_seq), static_cast<unsigned int>((D + 255) / 256));
    k_vision_add_pos_and_cls<<<grid, block, 0, stream>>>(hidden, cls_embd, pos_embd, grid_size, hp, wp, D);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_layernorm_f32(const float* x,
                                 const float* w,
                                 const float* b,
                                 float* y,
                                 int n_rows,
                                 int D,
                                 float eps,
                                 cudaStream_t stream) {
    if (n_rows <= 0 || D <= 0) throw std::runtime_error("launch_vision_layernorm_f32: invalid shape");
    const int bsz = choose_ln_block(D);
    k_vision_layernorm<float, false><<<n_rows, bsz, 0, stream>>>(x, w, b, y, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_layernorm_f16(const float* x,
                                 const float* w,
                                 const float* b,
                                 half* y,
                                 int n_rows,
                                 int D,
                                 float eps,
                                 cudaStream_t stream) {
    if (n_rows <= 0 || D <= 0) throw std::runtime_error("launch_vision_layernorm_f16: invalid shape");
    const int bsz = choose_ln_block(D);
    k_vision_layernorm<half, true><<<n_rows, bsz, 0, stream>>>(x, w, b, y, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_qkv_bias_rope2d_split(const float* qkv_f32,
                                         const float* bqkv,
                                         half* q_f16,
                                         half* k_f16,
                                         half* v_f16,
                                         int n_seq,
                                         int wp,
                                         int num_heads,
                                         int head_dim,
                                         float rope_theta,
                                         cudaStream_t stream) {
    if (n_seq <= 0 || wp <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 4) != 0) {
        throw std::runtime_error("launch_vision_qkv_bias_rope2d_split: head_dim must be divisible by 4");
    }
    const int n_pairs = num_heads * (head_dim / 2);
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(n_seq), static_cast<unsigned int>((n_pairs + 255) / 256));
    k_vision_qkv_bias_rope2d_split<<<grid, block, 0, stream>>>(
        qkv_f32, bqkv, q_f16, k_f16, v_f16, n_seq, wp, num_heads, head_dim, rope_theta);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_flash_attn_f16(const half* q,
                                  const half* k,
                                  const half* v,
                                  half* out,
                                  int n_seq,
                                  int num_heads,
                                  int head_dim,
                                  cudaStream_t stream,
                                  bool allow_mma) {
    if (n_seq <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 256) {
        throw std::runtime_error("launch_vision_flash_attn_f16: unsupported shape head_dim=" +
                                 std::to_string(head_dim));
    }
    auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    auto aligned4 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3) == 0; };
    if (allow_mma && head_dim == 64 && aligned16(q) && aligned16(k) && aligned16(v) && aligned4(out)) {
        const dim3 grid(static_cast<unsigned int>((n_seq + 63) / 64), static_cast<unsigned int>(num_heads));
        k_vision_flash_attn_mma_hd64<<<grid, 128, 0, stream>>>(q, k, v, out, n_seq, num_heads);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int Br = 4;
    constexpr int Bc = 32;
    const dim3 block(32, Br, 1);
    const dim3 grid(static_cast<unsigned int>((n_seq + Br - 1) / Br), static_cast<unsigned int>(num_heads));
    const size_t smem_bytes = static_cast<size_t>(2 * Bc * (head_dim + 8)) * sizeof(half);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (head_dim <= 64) {
        k_vision_flash_attn_f16<2><<<grid, block, smem_bytes, stream>>>(q, k, v, out, n_seq, num_heads, head_dim, scale);
    } else if (head_dim <= 128) {
        k_vision_flash_attn_f16<4><<<grid, block, smem_bytes, stream>>>(q, k, v, out, n_seq, num_heads, head_dim, scale);
    } else {
        k_vision_flash_attn_f16<8><<<grid, block, smem_bytes, stream>>>(q, k, v, out, n_seq, num_heads, head_dim, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_residual_bias_layerscale(float* hidden,
                                            const float* proj,
                                            const float* bias,
                                            const float* ls,
                                            int n_rows,
                                            int D,
                                            cudaStream_t stream) {
    if (n_rows <= 0 || D <= 0) return;
    const size_t total = static_cast<size_t>(n_rows) * D;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_vision_residual_bias_layerscale<<<blocks, threads, 0, stream>>>(hidden, proj, bias, ls, n_rows, D);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_bias_gelu_f16(const float* in_f32,
                                 const float* bias,
                                 half* out_f16,
                                 int n_rows,
                                 int cols,
                                 cudaStream_t stream) {
    if (n_rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_vision_bias_gelu_f16<<<blocks, threads, 0, stream>>>(in_f32, bias, out_f16, n_rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_spatial_merge_f16(const float* hidden,
                                     half* merged_f16,
                                     int rows,
                                     int cols,
                                     int merge,
                                     int D,
                                     cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || merge <= 0 || D <= 0) {
        throw std::runtime_error("launch_vision_spatial_merge_f16: invalid dimensions");
    }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(rows * cols), static_cast<unsigned int>((D + 255) / 256));
    k_vision_spatial_merge_f16<<<grid, block, 0, stream>>>(hidden, merged_f16, rows, cols, merge, D);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_add_bias_f32(float* y,
                                const float* bias,
                                int n_rows,
                                int cols,
                                cudaStream_t stream) {
    if (!bias || n_rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_vision_add_bias_f32<<<blocks, threads, 0, stream>>>(y, bias, n_rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

// k_dequant_generic_to_f16 spends one thread (and one block lookup) per weight; the vision encoder
// dequantizes every matrix on every encode, so Q8_0 gets a block-per-thread path with 16-byte stores.
__global__ void k_vision_dequant_q8_0_f16(const uint16_t* __restrict__ src, half* __restrict__ dst, int64_t n_blocks) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const uint16_t* b = src + i * 17; // 34-byte block = 17 halfwords: d, then 32 int8 quants
    const float d = __half2float(__ushort_as_half(__ldg(b)));
    half2 o[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint16_t q = __ldg(b + 1 + j);
        o[j] = __floats2half2_rn(d * static_cast<float>(static_cast<int8_t>(q & 0xFF)),
                                 d * static_cast<float>(static_cast<int8_t>(q >> 8)));
    }
    int4* out = reinterpret_cast<int4*>(dst + i * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = reinterpret_cast<const int4*>(o)[j];
}

void launch_vision_dequant_q8_0_f16(const void* src, half* dst_f16, int64_t n_blocks, cudaStream_t stream) {
    if (n_blocks <= 0) return;
    if ((reinterpret_cast<uintptr_t>(src) & 1) != 0 || (reinterpret_cast<uintptr_t>(dst_f16) & 15) != 0) {
        throw std::runtime_error("launch_vision_dequant_q8_0_f16: misaligned src/dst");
    }
    const int threads = 256;
    k_vision_dequant_q8_0_f16<<<static_cast<unsigned int>((n_blocks + threads - 1) / threads), threads, 0, stream>>>(
        static_cast<const uint16_t*>(src), dst_f16, n_blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cuda
} // namespace inkling
