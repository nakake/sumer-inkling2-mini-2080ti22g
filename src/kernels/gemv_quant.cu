#include "common.cuh"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace inkling {
namespace cuda {

// ============================================================================
// Activation Quantization: F32 -> block_q8_1 (1 warp per 32-element block)
// ============================================================================
__global__ void k_quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                int64_t K, int64_t nb) {
    const int64_t b = blockIdx.y;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    if (blk >= nb) return;

    const int lane = threadIdx.x & 31;
    const int64_t col = blk * 32 + lane;
    const float xi = (col < K) ? x[b * K + col] : 0.0f;
    quantize_q8_1_lane(xi, y + b * nb + blk, lane);
}

void launch_quantize_q8_1(const float* x, block_q8_1* y, int64_t K, int64_t B, cudaStream_t stream) {
    const int64_t nb = (K + 31) / 32;
    const int warps_per_blk = 4;
    dim3 block(warps_per_blk * WARP_SIZE);
    dim3 grid(static_cast<unsigned int>((nb + warps_per_blk - 1) / warps_per_blk),
              static_cast<unsigned int>(B));
    k_quantize_q8_1<<<grid, block, 0, stream>>>(x, y, K, nb);
}

// x is restaged as SoA (qs[B][K] int8 + d[B][nb] float) so each lane reads its 16 activation bytes
// with one conflict-free LDS.128; the 36-byte block_q8_1 stride made the old AoS staging bank-conflict
// bound at B=8 (205 GB/s vs 490 GB/s now on the 201024x2304 LM head).
__device__ __forceinline__ void stage_x_q8_1_soa(const block_q8_1* __restrict__ x, int8_t* s_qs, float* s_d, int nb_total) {
    const int n_int = nb_total * 8;
    for (int i = threadIdx.x; i < n_int; i += blockDim.x) {
        reinterpret_cast<int*>(s_qs)[i] = reinterpret_cast<const int*>(x[i >> 3].qs)[i & 7];
    }
    for (int i = threadIdx.x; i < nb_total; i += blockDim.x) s_d[i] = __low2float(x[i].ds);
}

__host__ __device__ inline size_t gemv_soa_smem_bytes(int64_t B, int64_t K) {
    return static_cast<size_t>(B * K) + static_cast<size_t>(B * (K / 32)) * sizeof(float);
}

// Columns [blk0, blk0 + nblk) blocks of every row of x [B][nb] into the same SoA layout with row stride kt
// (s_qs[b * kt + ...], s_d[b * (kt / 32) + ...]); kt = K stages exactly what stage_x_q8_1_soa does.
__device__ __forceinline__ void stage_x_q8_1_soa_tile(const block_q8_1* __restrict__ x, int nb, int blk0, int nblk,
                                                      int B, int kt, int8_t* s_qs, float* s_d) {
    const int n_int = nblk * 8;
    for (int i = threadIdx.x; i < B * n_int; i += blockDim.x) {
        const int b = i / n_int;
        const int r = i - b * n_int;
        reinterpret_cast<int*>(s_qs + b * kt)[r] = reinterpret_cast<const int*>(x[static_cast<int64_t>(b) * nb + blk0 + (r >> 3)].qs)[r & 7];
    }
    for (int i = threadIdx.x; i < B * nblk; i += blockDim.x) {
        const int b = i / nblk;
        const int r = i - b * nblk;
        s_d[b * (kt >> 5) + r] = __low2float(x[static_cast<int64_t>(b) * nb + blk0 + r].ds);
    }
}

// Grid-stride over rows: for small M at B>1 a capped grid amortizes the x staging (each CTA would
// otherwise re-stage up to 41 KB from L2 for only 32 rows).
// Optional per-row epilogue: short causal conv over the token axis + residual add (Inkling post-conv).
// Row == channel, so the lane that owns the row reduction can apply it in token order without a
// separate elementwise kernel; the math matches k_conv_residual_add exactly.
struct RowConvEpilogue {
    const float* conv_w = nullptr;   // [M, n_conv]
    float* conv_state = nullptr;     // [M, n_conv - 1]
    const float* residual = nullptr; // [B, M] or nullptr
    int n_conv = 0;
    float scale = 1.0f;
    float* hist = nullptr;           // [B, M] recorded conv inputs (speculative rollback), optional
    const int32_t* slot_ids = nullptr; // SLOTS: row b steps the state of sequence slot_ids[b]
    int64_t slot_stride = 0;
};

template <int B_MAX>
__device__ __forceinline__ void apply_row_conv_epilogue(const RowConvEpilogue& ep, const float* acc, float* dst,
                                                        int row, int M, int B) {
    const int n_past = ep.n_conv - 1;
    float hist[7];
    for (int j = 0; j < n_past; ++j) hist[j] = ep.conv_state[row * n_past + j];
    const float* cw = ep.conv_w + row * ep.n_conv;
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float x_cur = acc[b];
            if (ep.hist) ep.hist[static_cast<int64_t>(b) * M + row] = x_cur;
            float sumf = 0.0f;
            for (int j = 0; j < n_past; ++j) sumf += hist[j] * cw[j];
            sumf += x_cur * cw[n_past];
            const float y = (x_cur + sumf) * ep.scale;
            dst[static_cast<int64_t>(b) * M + row] = ep.residual ? (ep.residual[static_cast<int64_t>(b) * M + row] + y) : y;
            for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
            if (n_past > 0) hist[n_past - 1] = x_cur;
        }
    }
    for (int j = 0; j < n_past; ++j) ep.conv_state[row * n_past + j] = hist[j];
}

// Same per-element arithmetic as apply_row_conv_epilogue at B = 1, once per row against that row's own state.
// Rows b are independent sequences (distinct states, distinct dst), so lane k_lane of the TPR lanes that hold the
// reduced row handles b = k_lane, k_lane + TPR, ...
template <int B_MAX, int TPR>
__device__ __forceinline__ void apply_row_conv_epilogue_slots(const RowConvEpilogue& ep, const float* acc, float* dst,
                                                              int row, int M, int B, int k_lane) {
    const int n_past = ep.n_conv - 1;
    const float* cw = ep.conv_w + row * ep.n_conv;
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B && b % TPR == k_lane) {
            float* st = ep.conv_state + ep.slot_ids[b] * ep.slot_stride + row * n_past;
            const float x_cur = acc[b];
            float sumf = 0.0f;
            for (int j = 0; j < n_past; ++j) sumf += st[j] * cw[j];
            sumf += x_cur * cw[n_past];
            const float y = (x_cur + sumf) * ep.scale;
            dst[static_cast<int64_t>(b) * M + row] = ep.residual ? (ep.residual[static_cast<int64_t>(b) * M + row] + y) : y;
            for (int j = 0; j < n_past - 1; ++j) st[j] = st[j + 1];
            if (n_past > 0) st[n_past - 1] = x_cur;
        }
    }
}

// kt < K stages x in K tiles of kt elements (a multiple of TPR * 16) per row tile, so B * kt rather than B * K bytes of
// shared memory: B = 32 fits one launch, and smaller B keeps 2 CTAs per SM. Every lane still visits its chunks
// ch = k_lane, k_lane + TPR, ... in the same order into the same accumulator, so the result is bitwise equal to kt = K.
template <int B_MAX, int TPR, int NT, bool EPI = false, bool SLOTS = false>
__global__ void __launch_bounds__(NT) k_gemv_soa_q8_0(
        const int8_t* __restrict__ w_qs,
        const half* __restrict__ w_d,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ dst,
        int M, int K, int64_t qs_row_bytes, int64_t d_row_elems, int B, int kt,
        RowConvEpilogue ep = {}) {
    constexpr int RPC = NT / TPR;
    extern __shared__ int4 smem_gemv[];
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_gemv);
    // B = 1 always stages all of K (dispatch); fixing that at compile time keeps its decode code as tight as before.
    if constexpr (B_MAX == 1) kt = K;
    const int nb = K >> 5;
    const int nbt = kt >> 5;
    float* s_d = reinterpret_cast<float*>(s_qs + B * kt);
    const bool tiled = B_MAX > 1 && kt < K;
    if (!tiled) {
        stage_x_q8_1_soa(x_q8, s_qs, s_d, B * nb);
        __syncthreads();
    }

    const int tid = threadIdx.x;
    const int k_lane = tid % TPR;
    // Row tiles are walked uniformly by the whole CTA (the tiled path synchronizes inside); a row past M only
    // contributes zeros to the full-warp reductions.
    for (int tile = blockIdx.x; tile * RPC < M; tile += gridDim.x) {
        const int row = tile * RPC + tid / TPR;
        const bool active = row < M;
        const int4* rq = reinterpret_cast<const int4*>(w_qs + row * qs_row_bytes);
        const half* rd = w_d + row * d_row_elems;
        float acc[B_MAX];
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += kt) {
            const int klen = min(kt, K - k0);
            if (tiled) {
                __syncthreads();
                stage_x_q8_1_soa_tile(x_q8, nb, k0 >> 5, klen >> 5, B, kt, s_qs, s_d);
                __syncthreads();
            }
            if (active) {
                const int c0 = k0 >> 4;
                for (int c = k_lane; c < (klen >> 4); c += TPR) {
                    const int4 w = __ldg(rq + c0 + c);
                    const float dw = __half2float(rd[(c0 + c) >> 1]);
#pragma unroll
                    for (int b = 0; b < B_MAX; ++b) {
                        if (b < B) {
                            const int4 xv = *reinterpret_cast<const int4*>(s_qs + b * kt + c * 16);
                            int s = dp4a(w.x, xv.x, 0);
                            s = dp4a(w.y, xv.y, s);
                            s = dp4a(w.z, xv.z, s);
                            s = dp4a(w.w, xv.w, s);
                            acc[b] += dw * s_d[b * nbt + (c >> 1)] * static_cast<float>(s);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float v = subwarp_reduce_sum<TPR>(acc[b]);
                if constexpr (EPI) acc[b] = v;
                else if (k_lane == 0 && active) dst[static_cast<int64_t>(b) * M + row] = v;
            }
        }
        if constexpr (EPI && SLOTS) {
            if (active) apply_row_conv_epilogue_slots<B_MAX, TPR>(ep, acc, dst, row, M, B, k_lane);
        } else if constexpr (EPI) {
            if (k_lane == 0 && active) apply_row_conv_epilogue<B_MAX>(ep, acc, dst, row, M, B);
        }
    }
}

// One row's contribution over n_chunks 16-byte chunks of a staged x slice (row stride xs, scale stride ds): lane
// k_lane visits ch = k_lane, k_lane + TPR, ... exactly as k_gemv_soa_q8_0 does, with the same expression into the same
// accumulator, so the sums are bitwise equal. Only the loads move: up to U weight chunks are in flight before the
// first is consumed (k_gemv_soa_q8_0 waits on one LDG.128 per chunk, which leaves a 2304-row matrix latency bound).
template <int B_MAX, int TPR, int U>
__device__ __forceinline__ void soa_q8_0_row_dot(const int4* __restrict__ rq, const half* __restrict__ rd,
                                                 const int8_t* s_qs, const float* s_d, int xs, int ds, int n_chunks,
                                                 int k_lane, int B, float* acc) {
    for (int c = k_lane; c < n_chunks; c += U * TPR) {
        int4 w[U];
        float dw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int cc = c + u * TPR;
            w[u] = cc < n_chunks ? __ldg(rq + cc) : make_int4(0, 0, 0, 0);
            dw[u] = cc < n_chunks ? __half2float(rd[cc >> 1]) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int cc = c + u * TPR;
            if (cc < n_chunks) {
#pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        const int4 xv = *reinterpret_cast<const int4*>(s_qs + b * xs + cc * 16);
                        int s = dp4a(w[u].x, xv.x, 0);
                        s = dp4a(w[u].y, xv.y, s);
                        s = dp4a(w[u].z, xv.z, s);
                        s = dp4a(w[u].w, xv.w, s);
                        acc[b] += dw[u] * s_d[b * ds + (cc >> 1)] * static_cast<float>(s);
                    }
                }
            }
        }
    }
}

// k_gemv_soa_q8_0 for a matrix whose row tiles all fit one resident wave (Wo and the draft wo: M = 2304 is 144 CTAs at
// B = 1 and 72 at B > 1 on 68 SMs, so 8 resp. 4 SMs carry an extra CTA while every other SM sits half idle). x is staged
// whole once per CTA and nothing synchronizes after that, so the unit of work is a warp's RPW = 32 / TPR rows rather
// than a CTA's row tile: unit u goes to CTA u % grid, so every CTA, and with a grid of c CTAs per SM every SM, gets
// the same number of rows give or take one unit. Per-row arithmetic, reduction and epilogue are k_gemv_soa_q8_0's.
template <int B_MAX, int TPR, int NT, bool EPI = false, bool SLOTS = false>
__global__ void __launch_bounds__(NT) k_gemv_soa_q8_0_rows(
        const int8_t* __restrict__ w_qs,
        const half* __restrict__ w_d,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ dst,
        int M, int K, int64_t qs_row_bytes, int64_t d_row_elems, int B,
        RowConvEpilogue ep = {}) {
    constexpr int RPW = WARP_SIZE / TPR;
    constexpr int NW = NT / WARP_SIZE;
    extern __shared__ int4 smem_gemv[];
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_gemv);
    const int nb = K >> 5;
    float* s_d = reinterpret_cast<float*>(s_qs + B * K);
    stage_x_q8_1_soa(x_q8, s_qs, s_d, B * nb);
    __syncthreads();

    const int tid = threadIdx.x;
    const int k_lane = tid % TPR;
    const int n_units = (M + RPW - 1) / RPW;
    for (int unit = (tid / WARP_SIZE) * gridDim.x + blockIdx.x; unit < n_units; unit += gridDim.x * NW) {
        const int row = unit * RPW + (tid % WARP_SIZE) / TPR;
        const bool active = row < M;
        float acc[B_MAX];
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;
        if (active) {
            soa_q8_0_row_dot<B_MAX, TPR, 4>(reinterpret_cast<const int4*>(w_qs + row * qs_row_bytes),
                                            w_d + row * d_row_elems, s_qs, s_d, K, nb, K >> 4, k_lane, B, acc);
        }
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float v = subwarp_reduce_sum<TPR>(acc[b]);
                if constexpr (EPI) acc[b] = v;
                else if (k_lane == 0 && active) dst[static_cast<int64_t>(b) * M + row] = v;
            }
        }
        if constexpr (EPI && SLOTS) {
            if (active) apply_row_conv_epilogue_slots<B_MAX, TPR>(ep, acc, dst, row, M, B, k_lane);
        } else if constexpr (EPI) {
            if (k_lane == 0 && active) apply_row_conv_epilogue<B_MAX>(ep, acc, dst, row, M, B);
        }
    }
}

// Up to 3 independent SoA_Q8_0 matrices sharing K, each with its own [B][K] input, in one launch (loop-controller
// layers project Q/Rel/Gate, K and V from three different normalized inputs; on their own K and V are 32 CTAs each at
// B > 1). Every segment gets its own ceil(M / RPC) row tiles, so a CTA reads one segment and stages only its x, which
// keeps smem at one segment's (K-tiled like k_gemv_soa_q8_0 when B * K is large). Per-row math is
// soa_q8_0_row_dot, so results are bitwise equal to three separate launch_linear calls.
struct GemvSeg {
    const int8_t* qs;
    const half* d;
    int64_t qs_row_bytes;
    int64_t d_row_elems;
    const block_q8_1* x;
    float* dst;
    int M;
};
struct GemvSegs3 {
    GemvSeg s[3];
    int n;
};

template <int B_MAX, int TPR, int NT>
__global__ void __launch_bounds__(NT) k_gemv_soa_q8_0_multi(GemvSegs3 segs, int K, int B, int kt) {
    constexpr int RPC = NT / TPR;
    extern __shared__ int4 smem_gemv[];
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_gemv);
    if constexpr (B_MAX == 1) kt = K;
    const int nb = K >> 5;
    const int nbt = kt >> 5;
    float* s_d = reinterpret_cast<float*>(s_qs + B * kt);
    int tile = blockIdx.x, seg = 0;
    while (seg < segs.n && tile >= (segs.s[seg].M + RPC - 1) / RPC) {
        tile -= (segs.s[seg].M + RPC - 1) / RPC;
        ++seg;
    }
    if (seg >= segs.n) return;
    const GemvSeg& g = segs.s[seg];

    const int tid = threadIdx.x;
    const int k_lane = tid % TPR;
    const int row = tile * RPC + tid / TPR;
    const bool active = row < g.M;
    const int4* rq = reinterpret_cast<const int4*>(g.qs + row * g.qs_row_bytes);
    const half* rd = g.d + row * g.d_row_elems;
    float acc[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kt) {
        const int klen = min(kt, K - k0);
        if (k0 > 0) __syncthreads();
        if (kt == K) stage_x_q8_1_soa(g.x, s_qs, s_d, B * nb);
        else stage_x_q8_1_soa_tile(g.x, nb, k0 >> 5, klen >> 5, B, kt, s_qs, s_d);
        __syncthreads();
        // Tiles start on a multiple of 256 elements, so chunk c of the tile is chunk (k0 >> 4) + c of the row and its
        // scale is (k0 >> 5) + (c >> 1): the same chunk -> lane assignment as an untiled pass.
        if (active) soa_q8_0_row_dot<B_MAX, TPR, 4>(rq + (k0 >> 4), rd + (k0 >> 5), s_qs, s_d, kt, nbt, klen >> 4, k_lane, B, acc);
    }
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float v = subwarp_reduce_sum<TPR>(acc[b]);
            if (k_lane == 0 && active) g.dst[static_cast<int64_t>(b) * g.M + row] = v;
        }
    }
}

// SoA_NVFP4: one int4 = 32 FP4 weights = exactly one Q8_1 block, two UE4M3 scales (one per 16).
template <int B_MAX, int TPR, int NT>
__global__ void __launch_bounds__(NT) k_gemv_soa_nvfp4(
        const uint8_t* __restrict__ w_qs,
        const uint8_t* __restrict__ w_d,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ dst,
        int M, int K, int64_t qs_row_bytes, int64_t d_row_bytes, int B,
        float extra_scale) {
    extern __shared__ int4 smem_gemv[];
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_gemv);
    const int nb = K >> 5;
    float* s_d = reinterpret_cast<float*>(s_qs + B * K);
    stage_x_q8_1_soa(x_q8, s_qs, s_d, B * nb);
    __syncthreads();

    const int tid = threadIdx.x;
    const int k_lane = tid % TPR;
    for (int row = blockIdx.x * (NT / TPR) + tid / TPR; row < M; row += gridDim.x * (NT / TPR)) {
        const int4* rq = reinterpret_cast<const int4*>(w_qs + row * qs_row_bytes);
        const uint16_t* rd2 = reinterpret_cast<const uint16_t*>(w_d + row * d_row_bytes);
        float acc[B_MAX];
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;
        for (int blk = k_lane; blk < nb; blk += TPR) {
            const int4 w = __ldg(rq + blk);
            const uint16_t d2 = rd2[blk];
            const float d0 = ue4m3_half_to_f32(d2 & 0xFFu);
            const float d1 = ue4m3_half_to_f32(d2 >> 8);
            const int2 v0 = get_int_from_table_16(w.x, c_kvalues_fp4);
            const int2 v1 = get_int_from_table_16(w.y, c_kvalues_fp4);
            const int2 v2 = get_int_from_table_16(w.z, c_kvalues_fp4);
            const int2 v3 = get_int_from_table_16(w.w, c_kvalues_fp4);
#pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const int4 u0 = *reinterpret_cast<const int4*>(s_qs + b * K + blk * 32);
                    const int4 u1 = *reinterpret_cast<const int4*>(s_qs + b * K + blk * 32 + 16);
                    int s0 = dp4a(v0.x, u0.x, 0);
                    s0 = dp4a(v1.x, u0.y, s0);
                    s0 = dp4a(v0.y, u0.z, s0);
                    s0 = dp4a(v1.y, u0.w, s0);
                    int s1 = dp4a(v2.x, u1.x, 0);
                    s1 = dp4a(v3.x, u1.y, s1);
                    s1 = dp4a(v2.y, u1.z, s1);
                    s1 = dp4a(v3.y, u1.w, s1);
                    acc[b] += s_d[b * nb + blk] * (d0 * static_cast<float>(s0) + d1 * static_cast<float>(s1));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float v = subwarp_reduce_sum<TPR>(acc[b]) * extra_scale;
                if (k_lane == 0) dst[static_cast<int64_t>(b) * M + row] = v;
            }
        }
    }
}

// ============================================================================
// Dense / Generic Quantized Fallback GEMV (supports F32, F16, BF16, AoS Q8_0, NVFP4, Q4_0, MXFP4, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS)
// ============================================================================
__device__ __forceinline__ int get_unaligned_i32(const void* p) {
    const uint8_t* u = reinterpret_cast<const uint8_t*>(p);
    return static_cast<int>(u[0]) | (static_cast<int>(u[1]) << 8) |
           (static_cast<int>(u[2]) << 16) | (static_cast<int>(u[3]) << 24);
}

__device__ __forceinline__ float dot_q8_0_block(const block_q8_0& bw, const block_q8_1& bx) {
    half dh = __ushort_as_half(bw.d);
    const int* v = reinterpret_cast<const int*>(bw.qs);
    const int* u = reinterpret_cast<const int*>(bx.qs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumi = dp4a(v[i], u[i], sumi);
    return __half2float(dh) * __low2float(bx.ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_q4_0_block(const block_q4_0& bw, const block_q8_1& bx) {
    half dh = __ushort_as_half(bw.d);
    const int* u = reinterpret_cast<const int*>(bx.qs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v = get_unaligned_i32(bw.qs + i * 4);
        sumi = dp4a(v & 0x0F0F0F0F, u[i], sumi);
        sumi = dp4a((v >> 4) & 0x0F0F0F0F, u[i + 4], sumi);
    }
    const float2 ds = __half22float2(bx.ds);
    return __half2float(dh) * (ds.x * static_cast<float>(sumi) - 8.0f * ds.y);
}

__device__ __forceinline__ float dot_mxfp4_block(const block_mxfp4& bw, const block_q8_1& bx) {
    const int* u = reinterpret_cast<const int*>(bx.qs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q4 = get_unaligned_i32(bw.qs + i * 4);
        int2 v = get_int_from_table_16(q4, c_kvalues_fp4);
        sumi = dp4a(v.x, u[i], sumi);
        sumi = dp4a(v.y, u[i + 4], sumi);
    }
    return c_e8m0_half_lut[bw.e] * __low2float(bx.ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_iq4_nl_block(const block_iq4_nl& bw, const block_q8_1& bx) {
    half dh = __ushort_as_half(bw.d);
    const int* u = reinterpret_cast<const int*>(bx.qs);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q4 = get_unaligned_i32(bw.qs + i * 4);
        int2 v = get_int_from_table_16(q4, c_kvalues_iq4nl);
        sumi = dp4a(v.x, u[i], sumi);
        sumi = dp4a(v.y, u[i + 4], sumi);
    }
    return __half2float(dh) * __low2float(bx.ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_nvfp4_block(const block_nvfp4& bw, const block_q8_1* bx) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const block_q8_1& xsub = bx[s >> 1];
        const int* u = reinterpret_cast<const int*>(xsub.qs) + ((s & 1) << 2);
        const int w0 = get_unaligned_i32(bw.qs + s * 8 + 0);
        const int w1 = get_unaligned_i32(bw.qs + s * 8 + 4);
        const int2 v0 = get_int_from_table_16(w0, c_kvalues_fp4);
        const int2 v1 = get_int_from_table_16(w1, c_kvalues_fp4);
        int sumi = dp4a(v0.x, u[0], 0);
        sumi = dp4a(v1.x, u[1], sumi);
        sumi = dp4a(v0.y, u[2], sumi);
        sumi = dp4a(v1.y, u[3], sumi);
        sum += ue4m3_half_to_f32(bw.d[s]) * __low2float(xsub.ds) * static_cast<float>(sumi);
    }
    return sum;
}

__device__ __forceinline__ float dot_q4_K_block(const block_q4_K& bw, const block_q8_1* bx) {
    const float d = __half2float(__ushort_as_half(bw.d));
    const float dmin = __half2float(__ushort_as_half(bw.dmin));
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const uint8_t* q = bw.qs + j * 32;
        uint8_t sc0, m0, sc1, m1;
        if (j < 2) {
            int i0 = j * 2, i1 = j * 2 + 1;
            sc0 = bw.scales[i0] & 63; m0 = bw.scales[i0 + 4] & 63;
            sc1 = bw.scales[i1] & 63; m1 = bw.scales[i1 + 4] & 63;
        } else {
            int i0 = j * 2, i1 = j * 2 + 1;
            sc0 = (bw.scales[i0 + 4] & 0xF) | ((bw.scales[i0 - 4] >> 6) << 4);
            m0  = (bw.scales[i0 + 4] >> 4)  | ((bw.scales[i0]     >> 6) << 4);
            sc1 = (bw.scales[i1 + 4] & 0xF) | ((bw.scales[i1 - 4] >> 6) << 4);
            m1  = (bw.scales[i1 + 4] >> 4)  | ((bw.scales[i1]     >> 6) << 4);
        }
        const int* u0 = reinterpret_cast<const int*>(bx[j * 2 + 0].qs);
        const int* u1 = reinterpret_cast<const int*>(bx[j * 2 + 1].qs);
        const float2 ds0 = __half22float2(bx[j * 2 + 0].ds);
        const float2 ds1 = __half22float2(bx[j * 2 + 1].ds);
        int dot0 = 0, dot1 = 0;
        for (int l = 0; l < 8; ++l) {
            int ql = reinterpret_cast<const int*>(q)[l];
            dot0 = dp4a(ql & 0x0F0F0F0F, u0[l], dot0);
            dot1 = dp4a((ql >> 4) & 0x0F0F0F0F, u1[l], dot1);
        }
        sumf_d += ds0.x * (dot0 * sc0) + ds1.x * (dot1 * sc1);
        sumf_m += ds0.y * m0 + ds1.y * m1;
    }
    return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float dot_q5_K_block(const block_q5_K& bw, const block_q8_1* bx) {
    const float d = __half2float(__ushort_as_half(bw.d));
    const float dmin = __half2float(__ushort_as_half(bw.dmin));
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const uint8_t* q = bw.qs + j * 32;
        uint8_t sc0, m0, sc1, m1;
        if (j < 2) {
            int i0 = j * 2, i1 = j * 2 + 1;
            sc0 = bw.scales[i0] & 63; m0 = bw.scales[i0 + 4] & 63;
            sc1 = bw.scales[i1] & 63; m1 = bw.scales[i1 + 4] & 63;
        } else {
            int i0 = j * 2, i1 = j * 2 + 1;
            sc0 = (bw.scales[i0 + 4] & 0xF) | ((bw.scales[i0 - 4] >> 6) << 4);
            m0  = (bw.scales[i0 + 4] >> 4)  | ((bw.scales[i0]     >> 6) << 4);
            sc1 = (bw.scales[i1 + 4] & 0xF) | ((bw.scales[i1 - 4] >> 6) << 4);
            m1  = (bw.scales[i1 + 4] >> 4)  | ((bw.scales[i1]     >> 6) << 4);
        }
        const int* u0 = reinterpret_cast<const int*>(bx[j * 2 + 0].qs);
        const int* u1 = reinterpret_cast<const int*>(bx[j * 2 + 1].qs);
        const float2 ds0 = __half22float2(bx[j * 2 + 0].ds);
        const float2 ds1 = __half22float2(bx[j * 2 + 1].ds);
        int dot0 = 0, dot1 = 0;
        const int sh0 = j * 2;
        const int sh1 = j * 2 + 1;
        for (int l = 0; l < 8; ++l) {
            int ql = reinterpret_cast<const int*>(q)[l];
            int qh = reinterpret_cast<const int*>(bw.qh)[l];
            int v0 = (ql & 0x0F0F0F0F) | (((qh >> sh0) << 4) & 0x10101010);
            int v1 = ((ql >> 4) & 0x0F0F0F0F) | (((qh >> sh1) << 4) & 0x10101010);
            dot0 = dp4a(v0, u0[l], dot0);
            dot1 = dp4a(v1, u1[l], dot1);
        }
        sumf_d += ds0.x * (dot0 * sc0) + ds1.x * (dot1 * sc1);
        sumf_m += ds0.y * m0 + ds1.y * m1;
    }
    return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float dot_q6_K_block(const block_q6_K& bw, const block_q8_1* bx) {
    const float d = __half2float(__ushort_as_half(bw.d));
    float sumf = 0.0f;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = bw.ql + n * 64;
        const uint8_t* qh = bw.qh + n * 32;
        const int8_t* sc = bw.scales + n * 8;
        const block_q8_1* xb = bx + n * 4;
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            sumf += __low2float(xb[0].ds) * sc[is + 0] * q1 * xb[0].qs[l];
            sumf += __low2float(xb[1].ds) * sc[is + 2] * q2 * xb[1].qs[l];
            sumf += __low2float(xb[2].ds) * sc[is + 4] * q3 * xb[2].qs[l];
            sumf += __low2float(xb[3].ds) * sc[is + 6] * q4 * xb[3].qs[l];
        }
    }
    return d * sumf;
}

__device__ __forceinline__ float dot_iq4_xs_block(const block_iq4_xs& bw, const block_q8_1* bx) {
    const float d = __half2float(__ushort_as_half(bw.d));
    float sumf = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const int* u = reinterpret_cast<const int*>(bx[ib].qs);
        const uint8_t* qs = bw.qs + ib * 16;
        int sumi = 0;
        for (int i = 0; i < 4; ++i) {
            int q4 = reinterpret_cast<const int*>(qs)[i];
            int2 v = get_int_from_table_16(q4, c_kvalues_iq4nl);
            sumi = dp4a(v.x, u[i], sumi);
            sumi = dp4a(v.y, u[i + 4], sumi);
        }
        int ls = ((bw.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((bw.scales_h >> (2 * ib)) & 0x03) << 4);
        sumf += d * static_cast<float>(ls - 32) * __low2float(bx[ib].ds) * static_cast<float>(sumi);
    }
    return sumf;
}

template <QuantType QTYPE, int B_MAX>
__global__ void k_gemv_generic(
        const void* __restrict__ W,
        const float* __restrict__ x_f32,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ dst,
        int64_t M, int64_t K, int64_t B, float extra_scale) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    if (row >= M) return;
    const int lane = threadIdx.x & 31;

    float acc[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    if constexpr (QTYPE == QuantType::F32) {
        const float* wr = reinterpret_cast<const float*>(W) + row * K;
        for (int64_t k = lane; k < K; k += WARP_SIZE) {
            float wv = wr[k];
            for (int b = 0; b < B; ++b) acc[b] += wv * x_f32[b * K + k];
        }
    } else if constexpr (QTYPE == QuantType::F16) {
        const half* wr = reinterpret_cast<const half*>(W) + row * K;
        for (int64_t k = lane; k < K; k += WARP_SIZE) {
            float wv = __half2float(wr[k]);
            for (int b = 0; b < B; ++b) acc[b] += wv * x_f32[b * K + k];
        }
    } else if constexpr (QTYPE == QuantType::BF16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(W) + row * K;
        for (int64_t k = lane; k < K; k += WARP_SIZE) {
            float wv = __bfloat162float(wr[k]);
            for (int b = 0; b < B; ++b) acc[b] += wv * x_f32[b * K + k];
        }
    } else if constexpr (QTYPE == QuantType::Q8_0) {
        const int64_t nb = K / 32;
        const block_q8_0* wr = reinterpret_cast<const block_q8_0*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_q8_0 bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_q8_0_block(bw, x_q8[b * nb + blk]);
        }
    } else if constexpr (QTYPE == QuantType::Q4_0) {
        const int64_t nb = K / 32;
        const block_q4_0* wr = reinterpret_cast<const block_q4_0*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_q4_0 bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_q4_0_block(bw, x_q8[b * nb + blk]);
        }
    } else if constexpr (QTYPE == QuantType::MXFP4) {
        const int64_t nb = K / 32;
        const block_mxfp4* wr = reinterpret_cast<const block_mxfp4*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_mxfp4 bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_mxfp4_block(bw, x_q8[b * nb + blk]);
        }
    } else if constexpr (QTYPE == QuantType::IQ4_NL) {
        const int64_t nb = K / 32;
        const block_iq4_nl* wr = reinterpret_cast<const block_iq4_nl*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_iq4_nl bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_iq4_nl_block(bw, x_q8[b * nb + blk]);
        }
    } else if constexpr (QTYPE == QuantType::NVFP4) {
        const int64_t nb = K / 64;
        const int64_t nb8 = K / 32;
        const block_nvfp4* wr = reinterpret_cast<const block_nvfp4*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_nvfp4 bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_nvfp4_block(bw, x_q8 + b * nb8 + blk * 2);
        }
    } else if constexpr (QTYPE == QuantType::Q4_K) {
        const int64_t nb = K / 256;
        const int64_t nb8 = K / 32;
        const block_q4_K* wr = reinterpret_cast<const block_q4_K*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_q4_K bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_q4_K_block(bw, x_q8 + b * nb8 + blk * 8);
        }
    } else if constexpr (QTYPE == QuantType::Q5_K) {
        const int64_t nb = K / 256;
        const int64_t nb8 = K / 32;
        const block_q5_K* wr = reinterpret_cast<const block_q5_K*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_q5_K bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_q5_K_block(bw, x_q8 + b * nb8 + blk * 8);
        }
    } else if constexpr (QTYPE == QuantType::Q6_K) {
        const int64_t nb = K / 256;
        const int64_t nb8 = K / 32;
        const block_q6_K* wr = reinterpret_cast<const block_q6_K*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_q6_K bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_q6_K_block(bw, x_q8 + b * nb8 + blk * 8);
        }
    } else if constexpr (QTYPE == QuantType::IQ4_XS) {
        const int64_t nb = K / 256;
        const int64_t nb8 = K / 32;
        const block_iq4_xs* wr = reinterpret_cast<const block_iq4_xs*>(W) + row * nb;
        for (int64_t blk = lane; blk < nb; blk += WARP_SIZE) {
            const block_iq4_xs bw = wr[blk];
            for (int b = 0; b < B; ++b) acc[b] += dot_iq4_xs_block(bw, x_q8 + b * nb8 + blk * 8);
        }
    }

    for (int b = 0; b < B; ++b) {
        float sum = warp_reduce_sum(acc[b]) * extra_scale;
        if (lane == 0) dst[b * M + row] = sum;
    }
}

static int g_num_sms = 0;
static int num_sms() {
    if (g_num_sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
        if (g_num_sms <= 0) g_num_sms = 68;
    }
    return g_num_sms;
}

// A matrix with >= 4 row tiles (32 rows each at B > 1) per SM runs a capped grid that stages x once per CTA and
// reuses it across its row tiles (the LM head: ~46 per CTA), so it keeps staging all of K and takes batches in
// pieces that fit 48 KB. Every other matrix has one row tile per CTA and stages x per row tile anyway, so 32 rows go
// in one launch with K tiled to fit; with more row tiles than SMs the tiles are cut to <= 24 KB so 2 CTAs share an SM
// (B = 16 x K = 2304, 204 tiles: 83 -> 62 us; Wo 2304 x 3072 + conv, B = 32: 141 -> 122 us). Budgets of 18-30 KB
// measured the same, and a grid of fewer tiles than SMs gains nothing from the extra syncs.
static bool gemv_reuses_x(int64_t M) { return (M + 31) / 32 >= 4 * num_sms(); }

static int64_t gemv_soa_max_rows(const PackedWeight& W) {
    if (!gemv_reuses_x(W.M)) return 32;
    int64_t step = 16;
    while (step > 1 && gemv_soa_smem_bytes(step, W.K) > 48 * 1024) step >>= 1;
    return step;
}

// K tile (elements) staged per pass for B activation rows: all of K when it fits, else the fewest equal tiles
// rounded up to a multiple of TPR * 16 = 256 (tiles then start on a multiple of TPR chunks, which keeps every lane's
// chunk order; the last tile may be any multiple of 32). B <= 32 rows of a 256-element tile always fit.
static int gemv_soa_kt_budget(int64_t B, int64_t K, size_t budget) {
    if (gemv_soa_smem_bytes(B, K) <= budget) return static_cast<int>(K);
    for (int64_t n = 2;; ++n) {
        const int64_t kt = ((K + n - 1) / n + 255) / 256 * 256;
        if (kt <= 256 || gemv_soa_smem_bytes(B, kt) <= budget) return static_cast<int>(std::max<int64_t>(kt, 256));
    }
}

static int gemv_soa_kt(int64_t B, int64_t K, int64_t M) {
    return gemv_soa_kt_budget(B, K, (M + 31) / 32 > num_sms() && !gemv_reuses_x(M) ? 24 * 1024 : 48 * 1024);
}

// Resident CTAs per SM of `kernel` at (nt, smem); cached because dispatch asks on every launch_linear call.
template <typename F>
static int gemv_blocks_per_sm(F kernel, int nt, size_t smem) {
    static std::mutex mu;
    static std::map<std::tuple<const void*, int, size_t>, int> cache;
    const auto key = std::make_tuple(reinterpret_cast<const void*>(kernel), nt, smem);
    std::lock_guard<std::mutex> lock(mu);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, nt, smem) != cudaSuccess) {
        (void)cudaGetLastError();
        n = 0;
    }
    cache.emplace(key, n);
    return n;
}

constexpr int kGemvRowsNT = 256;

// Grid for k_gemv_soa_q8_0_rows, or 0 to keep the row-tile kernel (nt_tile threads, K tile kt_tile). Only a matrix
// whose row tiles fit one resident wave and whose x fits whole qualifies: there the busiest SM holds
// ceil(tiles / SMs) tiles (M = 2304 on 68 SMs: 3 x 16 rows at B = 1, 2 x 32 at B > 1, against 33.9 on average), while
// warp-sized units over c = min(occupancy, ceil(units / (SMs * warps))) CTAs per SM leave at most
// c * ceil(units / grid) units on one SM (M = 2304: 36 rows at B = 1..8). Matrices with several waves of tiles (QKV,
// the LM head) and perfectly divided ones (2 x 68 tiles) keep their measured launches.
template <int B_MAX, int NT_TILE, bool EPI, bool SLOTS>
static int gemv_soa_rows_grid(const PackedWeight& W, int64_t B, int kt_tile) {
    if constexpr (B_MAX > 16) {
        return 0;
    } else {
        constexpr int TPR = 16, RPW = WARP_SIZE / TPR, NW = kGemvRowsNT / WARP_SIZE;
        const size_t smem = gemv_soa_smem_bytes(B, W.K);
        if (gemv_reuses_x(W.M) || smem > 48 * 1024) return 0;
        const int64_t sms = num_sms();
        const int64_t rpc = NT_TILE / TPR;
        const int64_t tiles = (W.M + rpc - 1) / rpc;
        const int64_t occ_tile = gemv_blocks_per_sm(k_gemv_soa_q8_0<B_MAX, TPR, NT_TILE, EPI, SLOTS>, NT_TILE,
                                                    gemv_soa_smem_bytes(B, kt_tile));
        if (occ_tile < 1 || tiles > occ_tile * sms) return 0;
        const int64_t occ = gemv_blocks_per_sm(k_gemv_soa_q8_0_rows<B_MAX, TPR, kGemvRowsNT, EPI, SLOTS>, kGemvRowsNT, smem);
        if (occ < 1) return 0;
        const int64_t units = (W.M + RPW - 1) / RPW;
        const int64_t per_sm = std::min(occ, std::max<int64_t>(1, (units + sms * NW - 1) / (sms * NW)));
        const int64_t grid = std::min(per_sm * sms, units);
        const int64_t busiest_rows = per_sm * ((units + grid - 1) / grid) * RPW;
        return busiest_rows < (tiles + sms - 1) / sms * rpc ? static_cast<int>(grid) : 0;
    }
}

template <int B_MAX>
static void dispatch_soa(const PackedWeight& W, const block_q8_1* x_q8, float* dst, int64_t B, cudaStream_t stream) {
    constexpr int TPR = 16;
    // B=1 keeps a small CTA (x staging is 2.6 KB) and one row-tile per CTA; B>1 uses 512 threads and
    // a 2-waves grid cap so the larger staged x is reused across row tiles.
    constexpr int NT = (B_MAX == 1) ? 256 : 512;
    int grid = static_cast<int>((W.M + NT / TPR - 1) / (NT / TPR));
    if (W.type == QuantType::SOA_Q8_0) {
        const int kt = gemv_soa_kt(B, W.K, W.M);
        if constexpr (B_MAX <= 16) {
            if (const int rg = gemv_soa_rows_grid<B_MAX, NT, false, false>(W, B, kt)) {
                k_gemv_soa_q8_0_rows<B_MAX, TPR, kGemvRowsNT><<<rg, kGemvRowsNT, gemv_soa_smem_bytes(B, W.K), stream>>>(
                    reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales),
                    x_q8, dst, static_cast<int>(W.M), static_cast<int>(W.K), W.qs_row_bytes, W.d_row_bytes / 2,
                    static_cast<int>(B));
                return;
            }
        }
        // Cap only when there are many row tiles per resident CTA: capping a 144-tile matrix to 72 CTAs halved
        // occupancy, while the 6282-tile LM head gains ~25% from reusing the staged x.
        if (B_MAX > 1 && grid >= 4 * num_sms() && kt == W.K) grid = 2 * num_sms();
        k_gemv_soa_q8_0<B_MAX, TPR, NT><<<grid, NT, gemv_soa_smem_bytes(B, kt), stream>>>(
            reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales),
            x_q8, dst, static_cast<int>(W.M), static_cast<int>(W.K), W.qs_row_bytes, W.d_row_bytes / 2,
            static_cast<int>(B), kt);
    } else if constexpr (B_MAX <= 16) { // launch_linear sends SoA_NVFP4 only in <= 16-row pieces
        if (B_MAX > 1 && grid >= 4 * num_sms()) grid = 2 * num_sms();
        k_gemv_soa_nvfp4<B_MAX, TPR, NT><<<grid, NT, gemv_soa_smem_bytes(B, W.K), stream>>>(
            reinterpret_cast<const uint8_t*>(W.qs), reinterpret_cast<const uint8_t*>(W.scales),
            x_q8, dst, static_cast<int>(W.M), static_cast<int>(W.K), W.qs_row_bytes, W.d_row_bytes,
            static_cast<int>(B), 1.0f);
    }
}

template <int B_MAX, bool SLOTS = false>
static void dispatch_q8_0_conv(const PackedWeight& W, const block_q8_1* x_q8, float* dst, int64_t B,
                               const RowConvEpilogue& ep, cudaStream_t stream) {
    constexpr int TPR = 16;
    constexpr int NT = (B_MAX == 1) ? 256 : 512;
    const int kt = gemv_soa_kt(B, W.K, W.M);
    if constexpr (B_MAX <= 16) {
        if (const int rg = gemv_soa_rows_grid<B_MAX, NT, true, SLOTS>(W, B, kt)) {
            k_gemv_soa_q8_0_rows<B_MAX, TPR, kGemvRowsNT, true, SLOTS><<<rg, kGemvRowsNT, gemv_soa_smem_bytes(B, W.K), stream>>>(
                reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales),
                x_q8, dst, static_cast<int>(W.M), static_cast<int>(W.K), W.qs_row_bytes, W.d_row_bytes / 2,
                static_cast<int>(B), ep);
            return;
        }
    }
    int grid = static_cast<int>((W.M + NT / TPR - 1) / (NT / TPR));
    if (B_MAX > 1 && grid >= 4 * num_sms() && kt == W.K) grid = 2 * num_sms();
    k_gemv_soa_q8_0<B_MAX, TPR, NT, true, SLOTS><<<grid, NT, gemv_soa_smem_bytes(B, kt), stream>>>(
        reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales),
        x_q8, dst, static_cast<int>(W.M), static_cast<int>(W.K), W.qs_row_bytes, W.d_row_bytes / 2,
        static_cast<int>(B), kt, ep);
}

template <bool SLOTS>
static void dispatch_q8_0_conv_any(const PackedWeight& W, const block_q8_1* x, float* d, int64_t n,
                                   const RowConvEpilogue& ep, cudaStream_t stream) {
    if (n == 1) dispatch_q8_0_conv<1, SLOTS>(W, x, d, n, ep, stream);
    else if (n == 2) dispatch_q8_0_conv<2, SLOTS>(W, x, d, n, ep, stream);
    else if (n <= 4) dispatch_q8_0_conv<4, SLOTS>(W, x, d, n, ep, stream);
    else if (n <= 8) dispatch_q8_0_conv<8, SLOTS>(W, x, d, n, ep, stream);
    else if (!SLOTS || n <= 16) dispatch_q8_0_conv<16, SLOTS>(W, x, d, n, ep, stream);
    else if constexpr (SLOTS) dispatch_q8_0_conv<32, true>(W, x, d, n, ep, stream);
}

bool launch_linear_conv_residual(const PackedWeight& W, const block_q8_1* x_q8_1, float* dst, int64_t B,
                                 const float* conv_w, float* conv_state, const float* residual, int n_conv,
                                 cudaStream_t stream, float* hist, bool allow_tiled) {
    // Without allow_tiled, eligibility stays "all of K fits 48 KB" even though the kernel tiles K (gemv_soa_kt): a
    // caller that gets false takes the unfused cuBLAS route for prefill chunks (B = 15, 16 at K = 3072), and moving
    // those onto the GEMV would change their numerics. Verify passes allow_tiled: it must match decode's GEMV per
    // row, and the K tiles keep every lane's chunk order, so B = 15, 16 there are the same arithmetic as B <= 14.
    if (W.type != QuantType::SOA_Q8_0 || (W.K % 32) != 0 || B > 16 || n_conv < 1 || n_conv > 8 ||
        (!allow_tiled && gemv_soa_smem_bytes(B, W.K) > 48 * 1024)) {
        return false;
    }
    RowConvEpilogue ep;
    ep.conv_w = conv_w;
    ep.conv_state = conv_state;
    ep.residual = residual;
    ep.n_conv = n_conv;
    ep.scale = 1.0f / sqrtf(static_cast<float>(n_conv + 1));
    ep.hist = hist;
    dispatch_q8_0_conv_any<false>(W, x_q8_1, dst, B, ep, stream);
    return true;
}

bool launch_linear_conv_residual_slots(const PackedWeight& W, const block_q8_1* x_q8_1, float* dst, int64_t B,
                                       const float* conv_w, float* conv_state, const float* residual, int n_conv,
                                       const int32_t* slot_ids, int64_t slot_stride, cudaStream_t stream) {
    if (W.type != QuantType::SOA_Q8_0 || (W.K % 32) != 0 || n_conv < 1 || n_conv > 8) return false;
    // Rows are independent sequences, so a batch larger than the widest kernel simply runs in pieces.
    const int64_t step = gemv_soa_max_rows(W);
    const int64_t nb = W.K / 32;
    for (int64_t b0 = 0; b0 < B; b0 += step) {
        const int64_t n = std::min(step, B - b0);
        RowConvEpilogue ep;
        ep.conv_w = conv_w;
        ep.conv_state = conv_state;
        ep.residual = residual ? residual + b0 * W.M : nullptr;
        ep.n_conv = n_conv;
        ep.scale = 1.0f / sqrtf(static_cast<float>(n_conv + 1));
        ep.slot_ids = slot_ids + b0;
        ep.slot_stride = slot_stride;
        dispatch_q8_0_conv_any<true>(W, x_q8_1 + b0 * nb, dst + b0 * W.M, n, ep, stream);
    }
    return true;
}

template <int B_MAX>
static void launch_multi3_b(const GemvSegs3& segs, int64_t K, int64_t B, int64_t total_tiles, cudaStream_t stream) {
    constexpr int TPR = 16, NT = (B_MAX == 1) ? 256 : 512;
    // Same K-tile budget rule as gemv_soa_kt for a matrix with this many 32-row tiles (B > 1 only; B = 1 stages all K).
    const int kt = B_MAX == 1 ? static_cast<int>(K)
                              : gemv_soa_kt_budget(B, K, total_tiles > num_sms() ? 24 * 1024 : 48 * 1024);
    k_gemv_soa_q8_0_multi<B_MAX, TPR, NT><<<static_cast<unsigned int>(total_tiles), NT, gemv_soa_smem_bytes(B, kt), stream>>>(
        segs, static_cast<int>(K), static_cast<int>(B), kt);
}

bool launch_linear_multi3(const PackedWeight* const* Ws, const block_q8_1* const* xs, float* const* dsts, int n,
                          int64_t B, cudaStream_t stream) {
    if (n < 1 || n > 3 || B < 1 || B > 16) return false;
    const int64_t K = Ws[0]->K;
    if ((K % 32) != 0 || (B == 1 && gemv_soa_smem_bytes(1, K) > 48 * 1024)) return false;
    GemvSegs3 segs{};
    segs.n = n;
    const int64_t rpc = B == 1 ? 16 : 32; // NT / TPR of launch_multi3_b
    int64_t total_tiles = 0;
    for (int i = 0; i < n; ++i) {
        const PackedWeight& W = *Ws[i];
        if (W.type != QuantType::SOA_Q8_0 || W.K != K) return false;
        segs.s[i] = GemvSeg{reinterpret_cast<const int8_t*>(W.qs), reinterpret_cast<const half*>(W.scales),
                            W.qs_row_bytes, W.d_row_bytes / 2, xs[i], dsts[i], static_cast<int>(W.M)};
        total_tiles += (W.M + rpc - 1) / rpc;
    }
    if (B == 1) launch_multi3_b<1>(segs, K, B, total_tiles, stream);
    else if (B == 2) launch_multi3_b<2>(segs, K, B, total_tiles, stream);
    else if (B <= 4) launch_multi3_b<4>(segs, K, B, total_tiles, stream);
    else if (B <= 8) launch_multi3_b<8>(segs, K, B, total_tiles, stream);
    else launch_multi3_b<16>(segs, K, B, total_tiles, stream);
    return true;
}

int gemv_soa_rows_grid_for(const PackedWeight& W, int64_t B) {
    if (W.type != QuantType::SOA_Q8_0 || (W.K % 32) != 0) return 0;
    const int kt = gemv_soa_kt(B, W.K, W.M);
    if (B == 1) return gemv_soa_rows_grid<1, 256, false, false>(W, B, kt);
    if (B == 2) return gemv_soa_rows_grid<2, 512, false, false>(W, B, kt);
    if (B <= 4) return gemv_soa_rows_grid<4, 512, false, false>(W, B, kt);
    if (B <= 8) return gemv_soa_rows_grid<8, 512, false, false>(W, B, kt);
    if (B <= 16) return gemv_soa_rows_grid<16, 512, false, false>(W, B, kt);
    return 0;
}

static void dispatch_soa_any(const PackedWeight& W, const block_q8_1* x_q8, float* dst, int64_t B, cudaStream_t stream) {
    if (B == 1) dispatch_soa<1>(W, x_q8, dst, B, stream);
    else if (B == 2) dispatch_soa<2>(W, x_q8, dst, B, stream);
    else if (B <= 4) dispatch_soa<4>(W, x_q8, dst, B, stream);
    else if (B <= 8) dispatch_soa<8>(W, x_q8, dst, B, stream);
    else if (B <= 16) dispatch_soa<16>(W, x_q8, dst, B, stream);
    else dispatch_soa<32>(W, x_q8, dst, B, stream);
}

template <typename W_T, int B_MAX>
__global__ void k_gemv_dense_small_m(
        const W_T* __restrict__ W,
        const float* __restrict__ x_f32,
        float* __restrict__ dst,
        int64_t M, int64_t K, int64_t B) {
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int64_t K4 = K >> 2;

    float acc[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    if constexpr (std::is_same_v<W_T, float>) {
        const float4* w4 = reinterpret_cast<const float4*>(W + row * K);
        for (int64_t c = tid; c < K4; c += blockDim.x) {
            const float4 wv = w4[c];
#pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + b * K)[c];
                    acc[b] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        const uint2* w2 = reinterpret_cast<const uint2*>(W + row * K);
        for (int64_t c = tid; c < K4; c += blockDim.x) {
            const uint2 wr = w2[c];
            const float2 wlo = __half22float2(*reinterpret_cast<const half2*>(&wr.x));
            const float2 whi = __half22float2(*reinterpret_cast<const half2*>(&wr.y));
#pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + b * K)[c];
                    acc[b] += wlo.x * xv.x + wlo.y * xv.y + whi.x * xv.z + whi.y * xv.w;
                }
            }
        }
    }

    __shared__ float s_part[16][B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float ws = warp_reduce_sum(acc[b]);
            if (lane == 0) s_part[warp][b] = ws;
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float v = (lane < nwarps) ? s_part[lane][b] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) dst[b * M + row] = v;
            }
        }
    }
}

void launch_linear(const PackedWeight& W,
                   const float* x_f32,
                   const block_q8_1* x_q8_1,
                   float* dst,
                   int64_t B,
                   void* scratch_dequant,
                   cublasHandle_t cublas,
                   cudaStream_t stream,
                   bool fp16_accum) {
    // Prefill path for large batches when cublas and scratch are provided
    if (B > 8 && cublas != nullptr && scratch_dequant != nullptr) {
        half* w_f16 = reinterpret_cast<half*>(scratch_dequant);
        half* x_f16 = w_f16 + W.M * W.K;
        launch_gemm_prefill(W, x_f32, dst, B, w_f16, x_f16, cublas, stream, fp16_accum ? x_f16 + B * W.K : nullptr);
        return;
    }

    const bool is_soa = (W.type == QuantType::SOA_Q8_0 || W.type == QuantType::SOA_NVFP4) && (W.K % 32 == 0);
    constexpr size_t kMaxSmem = 48 * 1024;
    if (is_soa && W.type == QuantType::SOA_Q8_0) {
        // gemv_soa_kt tiles any K, so a batch only splits into gemv_soa_max_rows pieces.
        const int64_t step = gemv_soa_max_rows(W);
        const int64_t nb = W.K / 32;
        for (int64_t b0 = 0; b0 < B; b0 += step) {
            dispatch_soa_any(W, x_q8_1 + b0 * nb, dst + b0 * W.M, std::min<int64_t>(step, B - b0), stream);
        }
        return;
    }
    if (is_soa && B <= 16 && gemv_soa_smem_bytes(B, W.K) <= kMaxSmem) {
        dispatch_soa_any(W, x_q8_1, dst, B, stream);
        return;
    }

    // Larger batches (or long K) without cublas: chunk so each piece fits the SoA staging budget
    if (B > 8 || is_soa) {
        int64_t step = 8;
        if (is_soa) {
            step = 16;
            while (step > 1 && gemv_soa_smem_bytes(step, W.K) > kMaxSmem) step >>= 1;
            if (gemv_soa_smem_bytes(step, W.K) > kMaxSmem) {
                throw std::runtime_error("launch_linear: K too large for SoA GEMV staging");
            }
        }
        if (step < B) {
            const int64_t nb = (W.K + 31) / 32;
            for (int64_t b0 = 0; b0 < B; b0 += step) {
                int64_t chunk = std::min<int64_t>(step, B - b0);
                launch_linear(W,
                              x_f32 ? x_f32 + b0 * W.K : nullptr,
                              x_q8_1 ? x_q8_1 + b0 * nb : nullptr,
                              dst + b0 * W.M, chunk, nullptr, nullptr, stream);
            }
            return;
        }
    }

    // High-occupancy vectorized small-M F32/F16 GEMV (sink_proj, conv_proj, etc.)
    if (W.M <= 128 && (W.K % 4 == 0) && (W.type == QuantType::F32 || W.type == QuantType::F16)) {
        dim3 grid(static_cast<unsigned int>(W.M));
        if (W.type == QuantType::F32) {
            if (B == 1) k_gemv_dense_small_m<float, 1><<<grid, 512, 0, stream>>>(reinterpret_cast<const float*>(W.data), x_f32, dst, W.M, W.K, 1);
            else k_gemv_dense_small_m<float, 8><<<grid, 512, 0, stream>>>(reinterpret_cast<const float*>(W.data), x_f32, dst, W.M, W.K, B);
        } else {
            if (B == 1) k_gemv_dense_small_m<half, 1><<<grid, 512, 0, stream>>>(reinterpret_cast<const half*>(W.data), x_f32, dst, W.M, W.K, 1);
            else k_gemv_dense_small_m<half, 8><<<grid, 512, 0, stream>>>(reinterpret_cast<const half*>(W.data), x_f32, dst, W.M, W.K, B);
        }
        return;
    }

    // Generic fallback for any QuantType (or oversized K)
    const int warps_per_blk = 4;
    const int grid = static_cast<int>((W.M + warps_per_blk - 1) / warps_per_blk);
    const int threads = warps_per_blk * WARP_SIZE;

    auto run_gen = [&](auto qtag) {
        constexpr QuantType QT = decltype(qtag)::value;
        if (B == 1) {
            k_gemv_generic<QT, 1><<<grid, threads, 0, stream>>>(W.data, x_f32, x_q8_1, dst, W.M, W.K, 1, 1.0f);
        } else {
            k_gemv_generic<QT, 8><<<grid, threads, 0, stream>>>(W.data, x_f32, x_q8_1, dst, W.M, W.K, B, 1.0f);
        }
    };

    switch (W.type) {
        case QuantType::F32: run_gen(std::integral_constant<QuantType, QuantType::F32>{}); break;
        case QuantType::F16: run_gen(std::integral_constant<QuantType, QuantType::F16>{}); break;
        case QuantType::BF16: run_gen(std::integral_constant<QuantType, QuantType::BF16>{}); break;
        case QuantType::Q8_0: run_gen(std::integral_constant<QuantType, QuantType::Q8_0>{}); break;
        case QuantType::Q4_0: run_gen(std::integral_constant<QuantType, QuantType::Q4_0>{}); break;
        case QuantType::MXFP4: run_gen(std::integral_constant<QuantType, QuantType::MXFP4>{}); break;
        case QuantType::IQ4_NL: run_gen(std::integral_constant<QuantType, QuantType::IQ4_NL>{}); break;
        case QuantType::NVFP4: run_gen(std::integral_constant<QuantType, QuantType::NVFP4>{}); break;
        case QuantType::Q4_K: run_gen(std::integral_constant<QuantType, QuantType::Q4_K>{}); break;
        case QuantType::Q5_K: run_gen(std::integral_constant<QuantType, QuantType::Q5_K>{}); break;
        case QuantType::Q6_K: run_gen(std::integral_constant<QuantType, QuantType::Q6_K>{}); break;
        case QuantType::IQ4_XS: run_gen(std::integral_constant<QuantType, QuantType::IQ4_XS>{}); break;
        default:
            throw std::runtime_error(std::string("Unsupported weight quant in launch_linear: ") + quant_type_name(W.type));
    }
}

// Embedding lookup for F32, F16, BF16, Q8_0, Q4_0 and Q6_K tables (launch_embedding_lookup rejects the rest).
__global__ void k_embedding_lookup(const void* __restrict__ table, QuantType type,
                                   const int32_t* __restrict__ tokens,
                                   float* __restrict__ dst, int64_t K) {
    const int64_t b = blockIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= K) return;
    const int32_t tok = tokens[b];
    float val = 0.0f;
    if (type == QuantType::F32) {
        val = reinterpret_cast<const float*>(table)[tok * K + col];
    } else if (type == QuantType::F16) {
        val = __half2float(reinterpret_cast<const half*>(table)[tok * K + col]);
    } else if (type == QuantType::BF16) {
        val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(table)[tok * K + col]);
    } else if (type == QuantType::Q8_0) {
        const int64_t nb = K / 32;
        const block_q8_0* row = reinterpret_cast<const block_q8_0*>(table) + tok * nb;
        const block_q8_0& blk = row[col / 32];
        half d = __ushort_as_half(blk.d);
        val = __half2float(d) * static_cast<float>(blk.qs[col & 31]);
    } else if (type == QuantType::Q4_0) {
        const int64_t nb = K / 32;
        const block_q4_0* row = reinterpret_cast<const block_q4_0*>(table) + tok * nb;
        const block_q4_0& blk = row[col / 32];
        half d = __ushort_as_half(blk.d);
        int idx = static_cast<int>(col & 31);
        int q = (idx < 16) ? (blk.qs[idx] & 0xF) : (blk.qs[idx - 16] >> 4);
        val = __half2float(d) * static_cast<float>(q - 8);
    } else if (type == QuantType::Q6_K) {
        const int64_t nb = K / 256;
        const block_q6_K& bw = reinterpret_cast<const block_q6_K*>(table)[tok * nb + col / 256];
        half dh = __ushort_as_half(bw.d);
        int i = static_cast<int>(col & 255);
        int n = i / 128;
        int ii = i & 127;
        int l = ii & 31;
        int qidx = ii / 32;
        const uint8_t* ql = bw.ql + n * 64;
        const uint8_t* qh = bw.qh + n * 32;
        const int8_t* sc = bw.scales + n * 8;
        int is = l / 16;
        int q = 0;
        if (qidx == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (qidx == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (qidx == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        int sc_idx = (qidx == 0 ? 0 : qidx == 1 ? 2 : qidx == 2 ? 4 : 6) + is;
        val = __half2float(dh) * static_cast<float>(sc[sc_idx]) * static_cast<float>(q - 32);
    }
    dst[b * K + col] = val;
}

void launch_embedding_lookup(const PackedWeight& tok_embd,
                             const int32_t* d_tokens,
                             float* dst,
                             int64_t B,
                             cudaStream_t stream) {
    // k_embedding_lookup writes zeros for a type it does not decode; fail loudly instead.
    switch (tok_embd.type) {
        case QuantType::F32: case QuantType::F16: case QuantType::BF16:
        case QuantType::Q8_0: case QuantType::Q4_0: case QuantType::Q6_K:
            break;
        default:
            throw std::runtime_error(std::string("Unsupported token embedding quant in launch_embedding_lookup: ") +
                                     quant_type_name(tok_embd.type));
    }
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((tok_embd.K + 255) / 256), static_cast<unsigned int>(B));
    k_embedding_lookup<<<grid, block, 0, stream>>>(tok_embd.data, tok_embd.type, d_tokens, dst, tok_embd.K);
}

} // namespace cuda
} // namespace inkling
