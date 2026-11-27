#pragma once

// Pieces shared by the decode sampler (sampler.cu) and the speculative verify (spec_verify.cu): both compact the
// tokens above a weight floor, sort them in build_target_dist's order and cut top_k -> min_p -> top_p on the sorted
// prefix.

#include "common.cuh"
#include <cstdint>

namespace inkling {
namespace cuda {

constexpr int kSampMaxCand = 4096;
constexpr int kSampP3Threads = 1024;
// Weight floor (relative to the top token) of the compacted candidates when min_p does not bound the kept set.
constexpr float kSampWeightFloor = 1e-5f;

// Candidates must contain the whole min_p set when min_p bounds it, else everything above kSampWeightFloor.
__device__ __forceinline__ bool samp_min_p_bounds(float min_p) { return min_p >= kSampWeightFloor; }

// Softcap (softcap > 0, in place) + per-CTA argmax; blockIdx.y = row at row_stride (sampler.cu).
__global__ void k_softcap_argmax_p1(float* __restrict__ logits, int n_vocab, float softcap, float* __restrict__ out_vals,
                                    int32_t* __restrict__ out_ids, bool compute_argmax, int64_t row_stride = 0);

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

// Exclusive block scan of one value per thread for a 1024-thread block: returns the sum over lower threads, computed
// as (warp-inclusive - run) + the lower warps' total. s_scan needs 32 slots; s_scan[31] holds the block total after.
template <typename T>
__device__ __forceinline__ T samp_block_excl_scan(T run, T* s_scan) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    T incl = run;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const T o = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += o;
    }
    if (lane == 31) s_scan[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        T t = s_scan[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const T o = __shfl_up_sync(0xffffffff, t, off);
            if (lane >= off) t += o;
        }
        s_scan[lane] = t; // inclusive warp totals
    }
    __syncthreads();
    return (incl - run) + (warp > 0 ? s_scan[warp - 1] : T(0));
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

__device__ __forceinline__ int32_t samp_key_id(uint64_t k) { return static_cast<int32_t>(static_cast<uint32_t>(k)); }

// Fills s_key[0, n2) (n2 = cnt rounded up to a power of two) with the candidates' keys and sorts them ascending.
__device__ __forceinline__ void samp_sort_candidates(uint64_t* s_key, const float* vals, const int32_t* ids, int cnt) {
    int n2 = 1;
    while (n2 < cnt) n2 <<= 1;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) s_key[i] = (i < cnt) ? samp_key(vals[i], ids[i]) : ~0ULL;
    __syncthreads();
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n2; i += blockDim.x) {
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
}

} // namespace cuda
} // namespace inkling
