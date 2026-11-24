#include "common.cuh"
#include "kernels.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace inkling {
namespace cuda {

__global__ void k_softcap_argmax(
        float* __restrict__ logits,
        int n_vocab, int64_t B, float softcap,
        int32_t* __restrict__ d_out_token,
        int32_t* __restrict__ d_pos,
        bool advance_pos, bool do_sample_greedy) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    for (int64_t b = blockIdx.x; b < B; b += gridDim.x) {
        float* row = logits + b * n_vocab;
        float best_val = -1e38f;
        int32_t best_id = 0;

        if (softcap > 0.0f) {
            const float inv_cap = 1.0f / softcap;
            for (int i = tid; i < n_vocab; i += blockDim.x) {
                float v = softcap * tanhf(row[i] * inv_cap);
                row[i] = v;
                if (v > best_val) { best_val = v; best_id = i; }
            }
        } else {
            for (int i = tid; i < n_vocab; i += blockDim.x) {
                float v = row[i];
                if (v > best_val) { best_val = v; best_id = i; }
            }
        }

        if (do_sample_greedy && b == B - 1) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, best_val, off);
                int32_t oid = __shfl_xor_sync(0xffffffff, best_id, off);
                if (ov > best_val || (ov == best_val && oid < best_id)) {
                    best_val = ov;
                    best_id = oid;
                }
            }
            __shared__ float s_v[32];
            __shared__ int32_t s_i[32];
            if (lane == 0) { s_v[warp] = best_val; s_i[warp] = best_id; }
            __syncthreads();
            if (warp == 0) {
                float bv = (lane < nwarps) ? s_v[lane] : -1e38f;
                int32_t bi = (lane < nwarps) ? s_i[lane] : 0;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, bv, off);
                    int32_t oid = __shfl_xor_sync(0xffffffff, bi, off);
                    if (ov > bv || (ov == bv && oid < bi)) { bv = ov; bi = oid; }
                }
                if (lane == 0) {
                    if (d_out_token) *d_out_token = bi;
                    if (advance_pos && d_pos) *d_pos += 1;
                }
            }
        }
    }
}

__global__ void k_gpu_sample_stochastic(
        const float* __restrict__ logits,
        int n_vocab, float temperature, int top_k, float top_p, float min_p, uint64_t rng_seed,
        int32_t* __restrict__ d_out_token, int32_t* __restrict__ d_pos, bool advance_pos,
        const uint64_t* __restrict__ d_rng_seed = nullptr) {
    // Runs on last row (1 block, 256 threads) for stochastic sampling
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    // 1. Find global max for numerical stability
    float lmax = -1e38f;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        lmax = fmaxf(lmax, logits[i]);
    }
    lmax = warp_reduce_max(lmax);
    __shared__ float s_part[32];
    if (lane == 0) s_part[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_part[lane] : -1e38f;
        v = warp_reduce_max(v);
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    const float max_logit = s_part[0];

    // 2. If top_k > 0 and top_k <= 64, or general threshold binary search for top_k / min_p
    // Fast Gumbel-max trick with temperature when top_p >= 1.0 && min_p <= 0 && top_k <= 0,
    // or general softmax + min_p + top_k/top_p via histogram/binary search!
    const float inv_temp = 1.0f / fmaxf(temperature, 1e-6f);
    // Compute exp sum
    float esum = 0.0f;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        esum += expf((logits[i] - max_logit) * inv_temp);
    }
    esum = warp_reduce_sum(esum);
    if (lane == 0) s_part[warp] = esum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_part[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    const float total_exp = s_part[0];

    // Use SplitMix64 RNG mixed with GPU position so CUDA Graph sampling yields fresh RNG per step
    const uint64_t base_seed = d_rng_seed ? *d_rng_seed : rng_seed;
    const uint64_t step_seed = base_seed ^ (static_cast<uint64_t>(d_pos ? *d_pos : 0) * 0x9E3779B97F4A7C15ULL);
    auto splitmix = [](uint64_t x) -> float {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        return static_cast<float>((x >> 40) + 1) * (1.0f / 16777216.0f);
    };

    // Binary search logit cutoff if top_p < 1.0 or top_k > 0
    float cutoff = -1e38f;
    if (min_p > 0.0f) {
        cutoff = max_logit + temperature * logf(min_p);
    }
    if (top_k > 0 || top_p < 1.0f) {
        float lo = max_logit - 30.0f * temperature;
        float hi = max_logit;
        for (int iter = 0; iter < 24; ++iter) {
            float mid = 0.5f * (lo + hi);
            int cnt = 0;
            float mass = 0.0f;
            for (int i = tid; i < n_vocab; i += blockDim.x) {
                float v = logits[i];
                if (v >= mid) {
                    ++cnt;
                    mass += expf((v - max_logit) * inv_temp);
                }
            }
            // reduce cnt & mass
            for (int off = 16; off > 0; off >>= 1) {
                cnt += __shfl_xor_sync(0xffffffff, cnt, off);
                mass += __shfl_xor_sync(0xffffffff, mass, off);
            }
            __shared__ int s_cnt[32];
            __shared__ float s_mass[32];
            if (lane == 0) { s_cnt[warp] = cnt; s_mass[warp] = mass; }
            __syncthreads();
            if (warp == 0) {
                int tc = (lane < nwarps) ? s_cnt[lane] : 0;
                float tm = (lane < nwarps) ? s_mass[lane] : 0.0f;
                for (int off = 16; off > 0; off >>= 1) {
                    tc += __shfl_xor_sync(0xffffffff, tc, off);
                    tm += __shfl_xor_sync(0xffffffff, tm, off);
                }
                if (lane == 0) {
                    s_cnt[0] = tc;
                    s_mass[0] = tm / total_exp;
                }
            }
            __syncthreads();
            bool too_many = (top_k > 0 && s_cnt[0] > top_k) || (top_p < 1.0f && s_mass[0] > top_p);
            if (too_many) lo = mid; else hi = mid;
        }
        cutoff = fmaxf(cutoff, hi);
    }

    // Gumbel-max sampling among filtered tokens >= cutoff
    float best_g = -1e38f;
    int32_t best_id = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v >= cutoff) {
            float u = splitmix(step_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B185EBCA87ULL));
            float gumbel = -logf(-logf(fmaxf(u, 1e-7f)));
            float score = (v - max_logit) * inv_temp + gumbel;
            if (score > best_g) { best_g = score; best_id = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float og = __shfl_xor_sync(0xffffffff, best_g, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_id, off);
        if (og > best_g) { best_g = og; best_id = oi; }
    }
    __shared__ float s_g[32];
    __shared__ int32_t s_id[32];
    if (lane == 0) { s_g[warp] = best_g; s_id[warp] = best_id; }
    __syncthreads();
    if (warp == 0) {
        float bg = (lane < nwarps) ? s_g[lane] : -1e38f;
        int32_t bi = (lane < nwarps) ? s_id[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float og = __shfl_xor_sync(0xffffffff, bg, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (og > bg) { bg = og; bi = oi; }
        }
        if (lane == 0) {
            if (d_out_token) *d_out_token = bi;
            if (advance_pos && d_pos) *d_pos += 1;
        }
    }
}

// blockIdx.y = row of a multi-row launch (launch_softcap_argmax_rows): row r's logits at r * row_stride and its
// gridDim.x partials at r * gridDim.x, i.e. exactly the single-row launch per row.
__global__ void k_softcap_argmax_p1(
        float* __restrict__ logits,
        int n_vocab, float softcap,
        float* __restrict__ out_vals,
        int32_t* __restrict__ out_ids,
        bool compute_argmax, int64_t row_stride = 0) {
    logits += blockIdx.y * row_stride;
    out_vals += blockIdx.y * gridDim.x;
    out_ids += blockIdx.y * gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int global_idx = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float best_val = -1e38f;
    int32_t best_id = 0;
    if (softcap > 0.0f) {
        const float inv_cap = 1.0f / softcap;
        for (int i = global_idx; i < n_vocab; i += stride) {
            float v = softcap * tanhf(logits[i] * inv_cap);
            logits[i] = v;
            if (v > best_val) { best_val = v; best_id = i; }
        }
    } else {
        for (int i = global_idx; i < n_vocab; i += stride) {
            float v = logits[i];
            if (v > best_val) { best_val = v; best_id = i; }
        }
    }

    if (!compute_argmax) return;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_val, off);
        int32_t oid = __shfl_xor_sync(0xffffffff, best_id, off);
        if (ov > best_val || (ov == best_val && oid < best_id)) {
            best_val = ov; best_id = oid;
        }
    }
    __shared__ float s_v[32];
    __shared__ int32_t s_i[32];
    if (lane == 0) { s_v[warp] = best_val; s_i[warp] = best_id; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < nwarps) ? s_v[lane] : -1e38f;
        int32_t bi = (lane < nwarps) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int32_t oid = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oid < bi)) { bv = ov; bi = oid; }
        }
        if (lane == 0) {
            out_vals[blockIdx.x] = bv;
            out_ids[blockIdx.x] = bi;
        }
    }
}

__global__ void k_argmax_p2(
        const float* __restrict__ in_vals,
        const int32_t* __restrict__ in_ids,
        int n_blocks,
        int32_t* __restrict__ d_out_token,
        int32_t* __restrict__ d_pos,
        bool advance_pos) {
    // blockIdx.x = row (one CTA per row of a multi-row launch)
    in_vals += blockIdx.x * n_blocks;
    in_ids += blockIdx.x * n_blocks;
    if (d_out_token) d_out_token += blockIdx.x;
    if (d_pos) d_pos += blockIdx.x;
    const int tid = threadIdx.x;
    float bv = (tid < n_blocks) ? in_vals[tid] : -1e38f;
    int32_t bi = (tid < n_blocks) ? in_ids[tid] : 0;
    for (int i = tid + blockDim.x; i < n_blocks; i += blockDim.x) {
        float v = in_vals[i];
        int32_t id = in_ids[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int32_t oid = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oid < bi)) { bv = ov; bi = oid; }
    }
    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        if (s_v[1] > s_v[0] || (s_v[1] == s_v[0] && s_i[1] < s_i[0])) {
            bi = s_i[1];
        } else {
            bi = s_i[0];
        }
        if (d_out_token) *d_out_token = bi;
        if (advance_pos && d_pos) *d_pos += 1;
    }
}

// Multi-CTA stochastic sampler (B = 1 decode). The single-CTA k_gpu_sample_stochastic above ran 24 binary-search
// passes over the whole vocabulary on one SM (~3 ms/token); this one reads the vocabulary once more after the
// softcap pass and does the exact cut on a small candidate set.
//   p1 (64 CTAs): softcap + per-CTA max (k_softcap_argmax_p1)
//   p2 (64 CTAs): per-CTA exp sum, plus either per-CTA Gumbel-max (no top_k / top_p: the kept set is a logit
//                 threshold, so Gumbel-max over it is exact) or compaction of every token above a weight floor
//   p3 (1 CTA)  : sort candidates, build_target_dist's top_k -> min_p -> top_p cut, inverse-CDF sample
//   fb (1 CTA)  : exits at once unless p3 found the candidates insufficient (overflow, or their mass below the
//                 top_p target), then does the exact cut by bisection over the vocabulary
// All launches are fixed, and the candidate counter / fallback flag are re-armed by p3 / fb, so the whole
// sequence lives inside the decode CUDA Graph.
namespace {

constexpr int kSampBlocks = 64;
constexpr int kSampMaxCand = 4096;
constexpr int kSampP3Threads = 1024;
// Weight floor (relative to the top token) of the compacted candidates when min_p does not bound the kept set.
constexpr float kSampWeightFloor = 1e-5f;

struct SampScratch {
    float bmax[kSampBlocks];
    int32_t bids[kSampBlocks];
    float bsum[kSampBlocks];
    float bgum[kSampBlocks];
    int32_t bgid[kSampBlocks];
    unsigned int cnt;
    int fallback;
    int32_t pad[62];
    int32_t cand_ids[kSampMaxCand];
    float cand_vals[kSampMaxCand];
};

__device__ __forceinline__ uint64_t samp_step_seed(uint64_t seed, const uint64_t* d_seed, const int32_t* d_pos) {
    return (d_seed ? *d_seed : seed) ^ (static_cast<uint64_t>(d_pos ? *d_pos : 0) * 0x9E3779B97F4A7C15ULL);
}

// u in (0, 1]
__device__ __forceinline__ float samp_uniform(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<float>((x >> 40) + 1) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float samp_gumbel(uint64_t step_seed, int i) {
    const float u = samp_uniform(step_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B185EBCA87ULL));
    return -logf(-logf(fminf(u, 0.99999994f)));
}

__device__ __forceinline__ float samp_global_max(const SampScratch* s) {
    const int lane = threadIdx.x & 31;
    return warp_reduce_max(fmaxf(s->bmax[lane], s->bmax[lane + 32]));
}

// Plain (non-Gumbel) mode: the kept set needs top_k or top_p, i.e. a sorted prefix.
__device__ __forceinline__ bool samp_needs_sort(int top_k, float top_p) { return top_k > 0 || top_p < 1.0f; }

// Candidates must contain the whole min_p set when min_p bounds it, else everything above kSampWeightFloor.
__device__ __forceinline__ bool samp_min_p_bounds(float min_p) { return min_p >= kSampWeightFloor; }

// Block-wide (sum over all threads) reduction; every thread gets the result. s_red needs 32 slots.
template <typename T>
__device__ __forceinline__ T samp_block_sum(T v, T* s_red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    __syncthreads();
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    T t = (lane < nw) ? s_red[lane] : T(0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffff, t, off);
    return t;
}

__global__ void __launch_bounds__(256) k_samp_p2(
        const float* __restrict__ logits, int n_vocab, float temperature, int top_k, float top_p, float min_p,
        uint64_t seed, const uint64_t* __restrict__ d_seed, const int32_t* __restrict__ d_pos, SampScratch* __restrict__ s) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float gmax = samp_global_max(s);
    const float inv_t = 1.0f / temperature;
    const bool gumbel = !samp_needs_sort(top_k, top_p);
    const uint64_t step_seed = samp_step_seed(seed, d_seed, d_pos);
    // Gumbel mode keeps exactly {w >= min_p}; compaction keeps a superset of the cut (0.25% weight margin so
    // float rounding of the threshold never drops a token the exact double test in p3 would keep).
    const float gum_cut = (min_p > 0.0f) ? gmax + temperature * logf(min_p) : -FLT_MAX;
    // top_k + top_p reads the whole top_k set's mass, so collect down to the floor even when min_p cuts higher.
    const float w_lo = (top_k > 0 && top_p < 1.0f) ? kSampWeightFloor : fmaxf(min_p, kSampWeightFloor);
    const float cand_cut = gmax + temperature * (logf(w_lo) - 2.5e-3f);

    float esum = 0.0f, best_g = -FLT_MAX;
    int32_t best_id = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n_vocab; base += stride) {
        const int i = base + tid;
        const bool valid = i < n_vocab;
        const float v = valid ? logits[i] : -FLT_MAX;
        if (valid) esum += expf((v - gmax) * inv_t);
        if (gumbel) {
            if (valid && v >= gum_cut) {
                const float g = (v - gmax) * inv_t + samp_gumbel(step_seed, i);
                if (g > best_g) { best_g = g; best_id = i; }
            }
        } else {
            const bool keep = valid && v >= cand_cut;
            const unsigned int m = __ballot_sync(0xffffffff, keep);
            if (m) {
                unsigned int slot0 = 0;
                if (lane == 0) slot0 = atomicAdd(&s->cnt, __popc(m));
                slot0 = __shfl_sync(0xffffffff, slot0, 0);
                if (keep) {
                    const unsigned int slot = slot0 + __popc(m & ((1u << lane) - 1u));
                    if (slot < kSampMaxCand) { s->cand_ids[slot] = i; s->cand_vals[slot] = v; }
                }
            }
        }
    }
    __shared__ float s_f[8];
    __shared__ int32_t s_i[8];
    esum = warp_reduce_sum(esum);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float og = __shfl_xor_sync(0xffffffff, best_g, off);
        const int32_t oi = __shfl_xor_sync(0xffffffff, best_id, off);
        if (og > best_g) { best_g = og; best_id = oi; }
    }
    __shared__ float s_g[8];
    if (lane == 0) { s_f[warp] = esum; s_g[warp] = best_g; s_i[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f, bg = -FLT_MAX;
        int32_t bi = 0;
        for (int w = 0; w < 8; ++w) {
            t += s_f[w];
            if (s_g[w] > bg) { bg = s_g[w]; bi = s_i[w]; }
        }
        s->bsum[blockIdx.x] = t;
        s->bgum[blockIdx.x] = bg;
        s->bgid[blockIdx.x] = bi;
    }
}

__device__ __forceinline__ uint64_t samp_key(float v, int32_t id) {
    // ascending key == descending logit, then ascending id (build_target_dist's by_logit order)
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(~u) << 32) | static_cast<uint32_t>(id);
}

__device__ __forceinline__ float samp_key_val(uint64_t k) {
    uint32_t u = ~static_cast<uint32_t>(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ void samp_finish(int32_t tok, int32_t* d_out_token, int32_t* d_pos, bool advance_pos) {
    if (d_out_token) *d_out_token = tok;
    if (advance_pos && d_pos) *d_pos += 1;
}

__global__ void __launch_bounds__(kSampP3Threads) k_samp_p3(
        float temperature, int top_k, float top_p, float min_p, uint64_t seed,
        const uint64_t* __restrict__ d_seed,
        int32_t* __restrict__ d_out_token, int32_t* __restrict__ d_pos, bool advance_pos, SampScratch* __restrict__ s) {
    constexpr int kPer = kSampMaxCand / kSampP3Threads;
    __shared__ uint64_t s_key[kSampMaxCand];
    __shared__ int s_ired[32];
    __shared__ float s_scan[32];
    __shared__ int s_cut_topp, s_pick;
    __shared__ float s_tot;
    __shared__ float s_gmax, s_total;
    __shared__ unsigned int s_cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (warp == 0) {
        const float gmax = samp_global_max(s);
        const float tot = warp_reduce_sum(s->bsum[lane] + s->bsum[lane + 32]);
        if (lane == 0) { s_gmax = gmax; s_total = tot; s_cnt = s->cnt; s->cnt = 0; }
    }
    __syncthreads();
    const float gmax = s_gmax, total_exp = s_total;
    const int cnt = static_cast<int>(s_cnt);

    if (!samp_needs_sort(top_k, top_p)) {
        if (warp == 0) {
            float bg = s->bgum[lane], g2 = s->bgum[lane + 32];
            int32_t bi = s->bgid[lane], i2 = s->bgid[lane + 32];
            if (g2 > bg) { bg = g2; bi = i2; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float og = __shfl_xor_sync(0xffffffff, bg, off);
                const int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
                if (og > bg) { bg = og; bi = oi; }
            }
            if (lane == 0) samp_finish(bi, d_out_token, d_pos, advance_pos);
        }
        return;
    }

    const bool minp_bounded = samp_min_p_bounds(min_p);
    // top_k > cnt: the top_k set reaches below the candidate floor. Only harmless when nothing reads its mass
    // (no top_p) and min_p cuts above the floor anyway.
    const bool topk_short = top_k > 0 && cnt < top_k && !(top_p >= 1.0f && minp_bounded);
    if (cnt > kSampMaxCand || cnt == 0 || topk_short) {
        if (tid == 0) s->fallback = 1;
        return;
    }

    int n2 = 1;
    while (n2 < cnt) n2 <<= 1;
    for (int i = tid; i < n2; i += blockDim.x) {
        s_key[i] = (i < cnt) ? samp_key(s->cand_vals[i], s->cand_ids[i]) : ~0ULL;
    }
    __syncthreads();
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n2; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a = s_key[i], b = s_key[ixj];
                    const bool up = (i & k) == 0;
                    if ((a > b) == up) { s_key[i] = b; s_key[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }

    const int kk = (top_k > 0) ? min(top_k, cnt) : cnt;
    const float inv_t = 1.0f / temperature;
    const double inv_td = 1.0 / static_cast<double>(temperature);
    float cum[kPer];
    int keep_minp = 0;
    float run = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int j = tid * kPer + e;
        float wj = 0.0f;
        if (j < kk) {
            const float v = samp_key_val(s_key[j]);
            wj = expf((v - gmax) * inv_t);
            // build_target_dist keeps index 0 and every later w >= min_p * w[0] (w[0] = 1), compared in double
            if (j == 0 || min_p <= 0.0f || exp(static_cast<double>(v - gmax) * inv_td) >= static_cast<double>(min_p)) {
                ++keep_minp;
            }
        }
        run += wj;
        cum[e] = run;
    }
    // exclusive block scan of the per-thread totals
    float incl = run;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float o = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += o;
    }
    if (lane == 31) s_scan[warp] = incl;
    if (tid == 0) { s_cut_topp = kk; s_pick = 0x7fffffff; }
    __syncthreads();
    if (warp == 0) {
        float t = s_scan[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float o = __shfl_up_sync(0xffffffff, t, off);
            if (lane >= off) t += o;
        }
        s_scan[lane] = t; // inclusive warp totals
    }
    __syncthreads();
    const float base = (incl - run) + (warp > 0 ? s_scan[warp - 1] : 0.0f);
#pragma unroll
    for (int e = 0; e < kPer; ++e) cum[e] += base;

    const int cut_minp = samp_block_sum(keep_minp, s_ired);
    // top_p reference mass: the top_k set's mass, else the whole vocabulary's
    __shared__ float s_ref;
    if (tid == (kk - 1) / kPer) s_ref = cum[(kk - 1) % kPer];
    __syncthreads();
    const float sum_ref = (top_k > 0) ? s_ref : total_exp;
    if (top_p < 1.0f) {
        const float target = top_p * sum_ref;
#pragma unroll
        for (int e = 0; e < kPer; ++e) {
            const int j = tid * kPer + e;
            if (j < kk && cum[e] >= target) { atomicMin(&s_cut_topp, j + 1); break; }
        }
    }
    __syncthreads();
    // Candidates cover only w >= kSampWeightFloor here: if their mass never reached the top_p target, the cut
    // lies below the floor.
    if (top_p < 1.0f && top_k <= 0 && !minp_bounded && s_ref < top_p * total_exp) {
        if (tid == 0) s->fallback = 1;
        return;
    }
    const int cut = min(kk, min(cut_minp, s_cut_topp));
    if (tid == (cut - 1) / kPer) s_tot = cum[(cut - 1) % kPer];
    __syncthreads();
    const float r = samp_uniform(samp_step_seed(seed, d_seed, d_pos) ^ 0xD1B54A32D192ED03ULL) * s_tot;
    float prev = base;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int j = tid * kPer + e;
        if (j < cut && r >= prev && r < cum[e]) { atomicMin(&s_pick, j); break; }
        prev = cum[e];
    }
    __syncthreads();
    if (tid == 0) {
        const int j = (s_pick == 0x7fffffff) ? cut - 1 : s_pick;
        samp_finish(static_cast<int32_t>(static_cast<uint32_t>(s_key[j])), d_out_token, d_pos, advance_pos);
    }
}

__device__ void samp_count_mass(const float* __restrict__ logits, int n, float c, float gmax, float inv_t,
                                int* s_ired, float* s_red, int* cnt_out, float* mass_out) {
    int cnt = 0;
    float mass = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v >= c) { ++cnt; mass += expf((v - gmax) * inv_t); }
    }
    *cnt_out = samp_block_sum(cnt, s_ired);
    *mass_out = samp_block_sum(mass, s_red);
}

// Exact cut by bisection on the logit threshold (40 halvings reach float resolution), then Gumbel-max over the
// kept set. Only runs when p3 raised the flag: very flat rows (temperature well above 1) or a huge top_k.
__global__ void __launch_bounds__(kSampP3Threads) k_samp_fallback(
        const float* __restrict__ logits, int n_vocab, float temperature, int top_k, float top_p, float min_p,
        uint64_t seed, const uint64_t* __restrict__ d_seed,
        int32_t* __restrict__ d_out_token, int32_t* __restrict__ d_pos, bool advance_pos,
        SampScratch* __restrict__ s) {
    if (s->fallback == 0) return;
    __shared__ float s_red[32];
    __shared__ int s_ired[32];
    __shared__ float s_gmax, s_total;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (warp == 0) {
        const float gmax = samp_global_max(s);
        const float tot = warp_reduce_sum(s->bsum[lane] + s->bsum[lane + 32]);
        if (lane == 0) { s_gmax = gmax; s_total = tot; }
    }
    __syncthreads();
    const float gmax = s_gmax;
    const float inv_t = 1.0f / temperature;
    int cnt;
    float mass;

    float c = -FLT_MAX;
    float sum_ref = s_total;
    if (top_k > 0 && top_k < n_vocab) {
        float lmin = FLT_MAX;
        for (int i = tid; i < n_vocab; i += blockDim.x) lmin = fminf(lmin, logits[i]);
        lmin = -warp_reduce_max(-lmin);
        if (lane == 0) s_red[warp] = lmin;
        __syncthreads();
        lmin = -warp_reduce_max(-s_red[lane]); // blockDim == 1024: exactly 32 warps
        __syncthreads();
        // count(>= lo) > top_k, count(>= hi) <= top_k
        float lo = lmin, hi = gmax;
        samp_count_mass(logits, n_vocab, hi, gmax, inv_t, s_ired, s_red, &cnt, &mass);
        if (cnt <= top_k) {
            for (int it = 0; it < 40; ++it) {
                const float mid = 0.5f * (lo + hi);
                samp_count_mass(logits, n_vocab, mid, gmax, inv_t, s_ired, s_red, &cnt, &mass);
                if (cnt > top_k) lo = mid; else hi = mid;
            }
        }
        c = hi;
        samp_count_mass(logits, n_vocab, c, gmax, inv_t, s_ired, s_red, &cnt, &sum_ref);
    }
    if (min_p > 0.0f) c = fmaxf(c, gmax + temperature * logf(min_p));
    if (top_p < 1.0f) {
        // largest threshold t >= c with mass(>= t) >= top_p * sum_ref
        const float target = top_p * sum_ref;
        samp_count_mass(logits, n_vocab, gmax, gmax, inv_t, s_ired, s_red, &cnt, &mass);
        if (mass >= target) {
            c = gmax;
        } else {
            samp_count_mass(logits, n_vocab, c, gmax, inv_t, s_ired, s_red, &cnt, &mass);
            if (mass >= target) {
                float lo = (c == -FLT_MAX) ? gmax - 1e4f : c, hi = gmax;
                for (int it = 0; it < 40; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    samp_count_mass(logits, n_vocab, mid, gmax, inv_t, s_ired, s_red, &cnt, &mass);
                    if (mass >= target) lo = mid; else hi = mid;
                }
                c = lo;
            }
        }
    }

    const uint64_t step_seed = samp_step_seed(seed, d_seed, d_pos);
    float best_g = -FLT_MAX;
    int32_t best_id = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v >= c) {
            const float g = (v - gmax) * inv_t + samp_gumbel(step_seed, i);
            if (g > best_g) { best_g = g; best_id = i; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float og = __shfl_xor_sync(0xffffffff, best_g, off);
        const int32_t oi = __shfl_xor_sync(0xffffffff, best_id, off);
        if (og > best_g) { best_g = og; best_id = oi; }
    }
    __shared__ int32_t s_id[32];
    __syncthreads();
    if (lane == 0) { s_red[warp] = best_g; s_id[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        best_g = s_red[0];
        best_id = s_id[0];
        for (int w = 1; w < 32; ++w) {
            if (s_red[w] > best_g) { best_g = s_red[w]; best_id = s_id[w]; }
        }
        s->fallback = 0;
        samp_finish(best_id, d_out_token, d_pos, advance_pos);
    }
}

// Device-side n / params (decode_step's CUDA Graph) let one captured fixed-grid launch serve every step.
// __fmul_rn / __fadd_rn keep nvcc from contracting into an FMA, so the result is bitwise the host's
// TokenPolicy::sample (openai_api.cpp, compiled without FMA).
__global__ void k_apply_penalties(float* __restrict__ logits, int n_vocab,
                                  const int32_t* __restrict__ pen_ids, const int32_t* __restrict__ pen_counts,
                                  const int32_t* __restrict__ d_pen_n, const float2* __restrict__ d_pen_params,
                                  int pen_n_val, float pres_val, float freq_val) {
    const int n = d_pen_n ? *d_pen_n : pen_n_val;
    const float pres = d_pen_params ? d_pen_params->x : pres_val;
    const float freq = d_pen_params ? d_pen_params->y : freq_val;
    if (n <= 0 || (pres == 0.0f && freq == 0.0f)) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int32_t id = pen_ids[i];
        const int32_t c = pen_counts[i];
        if (id >= 0 && id < n_vocab && c > 0) {
            logits[id] = __fsub_rn(logits[id], __fadd_rn(__fmul_rn(freq, static_cast<float>(c)), pres));
        }
    }
}

__global__ void k_pen_record(int32_t* __restrict__ ids, int32_t* __restrict__ counts, int32_t* __restrict__ d_n,
                             int idx, int32_t id, int32_t count, int32_t n) {
    ids[idx] = id;
    counts[idx] = count;
    *d_n = n;
}

} // namespace

size_t gpu_sampler_scratch_bytes() { return sizeof(SampScratch); }

void launch_softcap_argmax_rows(float* logits, int n_vocab_unpadded, int64_t row_stride, int rows, float softcap,
                                int32_t* d_out_tokens, float* scratch_val_idx, cudaStream_t stream) {
    constexpr int P1_BLOCKS = 64; // = the B == 1 greedy path of launch_softcap_and_sample
    float* out_vals = scratch_val_idx;
    int32_t* out_ids = reinterpret_cast<int32_t*>(scratch_val_idx + static_cast<int64_t>(rows) * P1_BLOCKS);
    k_softcap_argmax_p1<<<dim3(P1_BLOCKS, static_cast<unsigned int>(rows)), 256, 0, stream>>>(
        logits, n_vocab_unpadded, softcap, out_vals, out_ids, true, row_stride);
    k_argmax_p2<<<static_cast<unsigned int>(rows), 64, 0, stream>>>(out_vals, out_ids, P1_BLOCKS, d_out_tokens, nullptr, false);
}

void launch_softcap_only(float* logits, int n_vocab_unpadded, float softcap, cudaStream_t stream) {
    if (softcap <= 0.0f) return;
    // Same p1 grid as the B = 1 greedy path: the in-place tanh values do not depend on the grid anyway.
    k_softcap_argmax_p1<<<64, 256, 0, stream>>>(logits, n_vocab_unpadded, softcap, nullptr, nullptr, false);
}

void launch_apply_penalties(float* logits, int n_vocab, const int32_t* pen_ids, const int32_t* pen_counts,
                            const int32_t* d_pen_n, const float2* d_pen_params, int pen_n_val, float pres_val,
                            float freq_val, cudaStream_t stream) {
    unsigned int grid = 16;
    if (!d_pen_n) {
        if (pen_n_val <= 0) return;
        grid = static_cast<unsigned int>(std::min(16, (pen_n_val + 255) / 256));
    }
    if (!d_pen_params && pres_val == 0.0f && freq_val == 0.0f) return;
    k_apply_penalties<<<grid, 256, 0, stream>>>(logits, n_vocab, pen_ids, pen_counts, d_pen_n, d_pen_params,
                                                pen_n_val, pres_val, freq_val);
}

void launch_penalty_record(int32_t* ids, int32_t* counts, int32_t* d_n, int idx, int32_t id, int32_t count,
                           int32_t n, cudaStream_t stream) {
    k_pen_record<<<1, 1, 0, stream>>>(ids, counts, d_n, idx, id, count, n);
}

void launch_softcap_and_sample(
        float* logits, int n_vocab_unpadded, int64_t B, float softcap,
        float temperature, int top_k, float top_p, float min_p, uint64_t rng_seed,
        int32_t* d_out_token, int32_t* d_pos, bool advance_pos,
        cudaStream_t stream, float* scratch_val_idx, void* samp_scratch,
        const uint64_t* d_rng_seed) {
    const bool greedy = (temperature <= 0.0f);
    const bool sample = d_out_token != nullptr || advance_pos;
    if (!greedy && sample && B == 1 && samp_scratch != nullptr) {
        auto* ss = static_cast<SampScratch*>(samp_scratch);
        k_softcap_argmax_p1<<<kSampBlocks, 256, 0, stream>>>(logits, n_vocab_unpadded, softcap, ss->bmax, ss->bids, true);
        k_samp_p2<<<kSampBlocks, 256, 0, stream>>>(logits, n_vocab_unpadded, temperature, top_k, top_p, min_p,
                                                    rng_seed, d_rng_seed, d_pos, ss);
        k_samp_p3<<<1, kSampP3Threads, 0, stream>>>(temperature, top_k, top_p, min_p, rng_seed, d_rng_seed,
                                                    d_out_token, d_pos, advance_pos, ss);
        k_samp_fallback<<<1, kSampP3Threads, 0, stream>>>(logits, n_vocab_unpadded, temperature, top_k, top_p, min_p,
                                                          rng_seed, d_rng_seed, d_out_token, d_pos, advance_pos, ss);
        return;
    }
    if (B == 1 && scratch_val_idx != nullptr) {
        constexpr int P1_BLOCKS = 64;
        float* out_vals = scratch_val_idx;
        int32_t* out_ids = reinterpret_cast<int32_t*>(scratch_val_idx + P1_BLOCKS);
        k_softcap_argmax_p1<<<P1_BLOCKS, 256, 0, stream>>>(
            logits, n_vocab_unpadded, softcap, out_vals, out_ids, greedy && d_out_token != nullptr);
        if (greedy && sample) {
            if (d_out_token != nullptr) {
                k_argmax_p2<<<1, 64, 0, stream>>>(out_vals, out_ids, P1_BLOCKS, d_out_token, d_pos, advance_pos);
            } else if (advance_pos) {
                k_softcap_argmax<<<1, 32, 0, stream>>>(logits, 0, 1, 0.0f, nullptr, d_pos, true, true);
            }
        }
    } else {
        k_softcap_argmax<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
            logits, n_vocab_unpadded, B, softcap, d_out_token, d_pos, advance_pos, greedy);
    }
    if (!greedy && sample) {
        k_gpu_sample_stochastic<<<1, 256, 0, stream>>>(
            logits + (B - 1) * n_vocab_unpadded, n_vocab_unpadded,
            temperature, top_k, top_p, min_p, rng_seed, d_out_token, d_pos, advance_pos, d_rng_seed);
    }
}
} // namespace cuda
} // namespace inkling
