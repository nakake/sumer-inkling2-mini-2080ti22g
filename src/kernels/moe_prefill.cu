#include "common.cuh"
#include "kernels.cuh"
#include <stdexcept>

// Grouped MoE FFN for prefill-sized batches (B > 16).
// The previous path synchronized with the host every layer to bucket tokens by expert and then issued one
// small-batch GEMV per active expert (~250 launches per layer, 66% of pp512 time). Here routing happens on
// the device and each expert's token group is one tile column of a grouped GEMM: SoA NVFP4 / Q8_0 weight
// tiles are expanded to FP16 in shared memory and multiplied on tensor cores (mma.sync m16n8k8).
// FP4 * UE4M3 products are exactly representable in FP16, so only the activations are rounded (to FP16,
// finer than the Q8_1 used by the decode kernels).

namespace inkling {
namespace cuda {

namespace {

constexpr int kTileM = 128;  // weight rows per CTA (gate_up: 64 gate + 64 matching up rows)
constexpr int kTileN = 32;   // routed token slots per CTA
constexpr int kTileK = 64;
constexpr int kLdA = kTileK + 8;  // +8 halves of padding against bank conflicts
constexpr int kLdB = kTileK + 8;
constexpr int kLdC = kTileN + 4;
constexpr int kThreads = 256;

// Route table: per expert slot counts/offsets and a flattened list of (expert, first packed slot, rows)
// token tiles so the GEMM grid can be sized without a host round trip.
__global__ void k_moe_route(const int32_t* __restrict__ topk_ids, int n_slots, int n_expert,
                            int32_t* __restrict__ p_to_slot, int32_t* __restrict__ slot_to_p,
                            int4* __restrict__ tiles, int32_t* __restrict__ n_tiles_out, int max_tiles) {
    extern __shared__ int32_t sm_route[];
    int32_t* cnt = sm_route;
    int32_t* off = sm_route + n_expert;
    int32_t* fill = sm_route + 2 * n_expert;
    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int s = tid; s < n_slots; s += blockDim.x) atomicAdd(&cnt[topk_ids[s]], 1);
    __syncthreads();
    if (tid == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < n_expert; ++e) {
            off[e] = acc;
            for (int r = 0; r < cnt[e] && nt < max_tiles; r += kTileN) {
                tiles[nt++] = make_int4(e, acc + r, min(kTileN, cnt[e] - r), 0);
            }
            acc += cnt[e];
        }
        *n_tiles_out = nt;
    }
    __syncthreads();
    // Placement inside an expert group is order-dependent, but every slot is computed independently and
    // reduced later in slot order, so results stay deterministic.
    for (int s = tid; s < n_slots; s += blockDim.x) {
        const int e = topk_ids[s];
        const int p = off[e] + atomicAdd(&fill[e], 1);
        p_to_slot[p] = s;
        slot_to_p[s] = p;
    }
}

__global__ void k_moe_gather_f16(const float* __restrict__ x, const int32_t* __restrict__ p_to_slot,
                                 int top_k, int n_embd, half* __restrict__ dst) {
    const int p = blockIdx.x;
    const int tok = p_to_slot[p] / top_k;
    const float4* src = reinterpret_cast<const float4*>(x + static_cast<int64_t>(tok) * n_embd);
    uint2* d = reinterpret_cast<uint2*>(dst + static_cast<int64_t>(p) * n_embd);
    for (int i = threadIdx.x; i < n_embd / 4; i += blockDim.x) {
        const float4 v = src[i];
        half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
        d[i] = make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
    }
}

// Raw (still quantized) 32-weight chunk held in registers between the global load and the smem expansion,
// so the next K step's loads are in flight while the tensor cores work on the current one.
struct WChunk {
    int4 q0;
    int4 q1;     // Q8_0 only (second 16 bytes)
    uint32_t d;  // NVFP4: two UE4M3 bytes; Q8_0: FP16 bits
};

template <int QM>
__device__ __forceinline__ WChunk load_wchunk(const uint8_t* __restrict__ qs_base, const uint8_t* __restrict__ d_base,
                                              int64_t qs_row_bytes, int64_t d_row_bytes, int row, int k0) {
    WChunk c;
    if constexpr (QM == 0) {
        c.q0 = __ldg(reinterpret_cast<const int4*>(qs_base + row * qs_row_bytes + k0 / 2));
        c.q1 = make_int4(0, 0, 0, 0);
        c.d = *reinterpret_cast<const uint16_t*>(d_base + row * d_row_bytes + k0 / 16);
    } else {
        const int8_t* qrow = reinterpret_cast<const int8_t*>(qs_base + row * qs_row_bytes + k0);
        c.q0 = __ldg(reinterpret_cast<const int4*>(qrow));
        c.q1 = __ldg(reinterpret_cast<const int4*>(qrow + 16));
        c.d = *reinterpret_cast<const uint16_t*>(d_base + row * d_row_bytes + (k0 / 32) * 2);
    }
    return c;
}

template <int QM>
__device__ __forceinline__ void expand_wchunk(const WChunk& c, half* dst) {
    half2 o[16];
    if constexpr (QM == 0) {
        // NVFP4 sub-block layout: byte b holds values b (low nibble) and b+8 (high nibble); FP4*UE4M3 is exact in FP16.
        const int qa[4] = {c.q0.x, c.q0.y, c.q0.z, c.q0.w};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const half2 sc = __float2half2_rn(ue4m3_half_to_f32(s == 0 ? (c.d & 0xFFu) : ((c.d >> 8) & 0xFFu)));
            const int2 v0 = get_int_from_table_16(qa[2 * s], c_kvalues_fp4);     // values 0..3 | 8..11
            const int2 v1 = get_int_from_table_16(qa[2 * s + 1], c_kvalues_fp4); // values 4..7 | 12..15
            i8x4_to_half2x2(v0.x, sc, o + s * 8 + 0);
            i8x4_to_half2x2(v1.x, sc, o + s * 8 + 2);
            i8x4_to_half2x2(v0.y, sc, o + s * 8 + 4);
            i8x4_to_half2x2(v1.y, sc, o + s * 8 + 6);
        }
    } else {
        const half2 sc = __half2half2(__ushort_as_half(static_cast<unsigned short>(c.d)));
        const int qa[8] = {c.q0.x, c.q0.y, c.q0.z, c.q0.w, c.q1.x, c.q1.y, c.q1.z, c.q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) i8x4_to_half2x2(qa[i], sc, o + 2 * i);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<int4*>(dst)[i] = reinterpret_cast<const int4*>(o)[i];
}

// MODE 0 (gate_up): weight rows [r0, r0+64) of gate and [n_ff + r0, ...) of up; epilogue applies the
//   expert scale and SITU and writes FP16 activations act[p, n_ff].
// MODE 1 (down): weight rows [r0, r0+128); epilogue writes FP32 out[p, M] scaled by the expert scale.
// ACC16: the tensor pipe (the bottleneck) runs twice as fast with FP16 accumulation on GeForce Turing. Each run
// of kFlushK products is accumulated in FP16 from zero and then flushed into the FP32 accumulators, so rounding
// error is bounded per run instead of growing with K.
// Flushing every 16 or 32 products instead of 64 was measured ~10% slower (pp512) with no NLL gain on the
// 1323-token text (all variants within +-0.003 of FP32 accumulation).
constexpr int kFlushK = 64;
// The down projection's 64-product partials reached 55k (and overflowed to inf) on Inkling-2-Mini, so the FP16
// path stores the SITU activations scaled by 2^-8 and the down epilogue scales back (exact powers of two).
template <bool ACC16>
constexpr float kActScale = ACC16 ? 1.0f / 256.0f : 1.0f;

template <int QM, int MODE, bool ACC16>
__global__ void __launch_bounds__(kThreads) k_moe_grouped_mma(
        const uint8_t* __restrict__ w_qs, const uint8_t* __restrict__ w_d,
        int64_t qs_slice_bytes, int64_t d_slice_bytes, int64_t qs_row_bytes, int64_t d_row_bytes,
        const float* __restrict__ exp_scales,
        const half* __restrict__ X,              // [n_packed, K]
        const int4* __restrict__ tiles, const int32_t* __restrict__ n_tiles,
        int K, int M_out,                        // M_out: n_ff (MODE 0) or n_embd (MODE 1)
        float situ_beta, float situ_linear_beta,
        half* __restrict__ act_out,              // MODE 0: [n_packed, n_ff]
        float* __restrict__ f32_out) {           // MODE 1: [n_packed, n_embd]
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles) return;
    const int4 tl = tiles[tile_idx];
    const int e = tl.x, p0 = tl.y, n_rows = tl.z;
    const int r0 = blockIdx.x * (MODE == 0 ? kTileM / 2 : kTileM);

    // The C staging tile is only used after the K loop (whose last __syncthreads retires every sA/sB read), so
    // it shares the buffer with sA/sB: 23 KB instead of 41.5 KB lets 2 CTAs per SM run on Turing (64 KB).
    constexpr size_t kAB = (static_cast<size_t>(kTileM) * kLdA + static_cast<size_t>(kTileN) * kLdB) * sizeof(half);
    constexpr size_t kC = static_cast<size_t>(kTileM) * kLdC * sizeof(float);
    __shared__ __align__(32) unsigned char smem_raw[kAB > kC ? kAB : kC];
    half* sA = reinterpret_cast<half*>(smem_raw);
    half* sB = sA + kTileM * kLdA;
    float* sC = reinterpret_cast<float*>(smem_raw);

    const uint8_t* qs_e = w_qs + static_cast<int64_t>(e) * qs_slice_bytes;
    const uint8_t* d_e = w_d + static_cast<int64_t>(e) * d_slice_bytes;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    // 8 warps: 4 along M (32 rows each: 2 m16 tiles) x 2 along N (16 tokens each: 2 n8 tiles)
    const int wm = warp & 3, wn = warp >> 2;

    float acc[2][2][4];
#pragma unroll
    for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int n = 0; n < 2; ++n) acc[f][n][0] = acc[f][n][1] = acc[f][n][2] = acc[f][n][3] = 0.0f;

    // A loader: 128 rows x 64 k = 256 chunks of 32 -> one chunk per thread
    const int a_row = tid >> 1;
    const int a_k = (tid & 1) * 32;
    int w_row;
    if (MODE == 0) w_row = (a_row < kTileM / 2) ? (r0 + a_row) : (M_out + r0 + a_row - kTileM / 2);
    else w_row = r0 + a_row;
    // B loader: 32 tokens x 64 k halves = 256 x 8 halves -> one 16-byte vector per thread
    const int b_tok = tid >> 3;
    const int b_k = (tid & 7) * 8;
    const half* xrow = X + static_cast<int64_t>(p0 + min(b_tok, n_rows - 1)) * K;
    // ldmatrix row addresses. A (x4): matrices (rows 0-7 | 8-15) x (k 0-7 | 8-15) -> a0, a1 of two k8 steps.
    // B (x4): (tokens 0-7, k 0-7), (0-7, k 8-15), (8-15, k 0-7), (8-15, k 8-15) -> b0 of 2 n8 tiles x 2 k8 steps.
    const half* a_ptr = sA + (wm * 32 + (lane & 15)) * kLdA + (lane >> 4) * 8;
    const half* b_ptr = sB + (wn * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdB + ((lane >> 3) & 1) * 8;
    // n8 token tiles that are all padding skip their MMAs (those columns are never stored): expert groups average
    // ~32 slots at pp512, so many tiles are partly empty and the tensor pipe is the bottleneck.
    const int n_live = min(2, max(0, (n_rows - wn * 16 + 7) / 8));
    const bool active = n_live > 0;

    WChunk wc = load_wchunk<QM>(qs_e, d_e, qs_row_bytes, d_row_bytes, w_row, a_k);
    int4 xv = *reinterpret_cast<const int4*>(xrow + b_k);
    for (int k0 = 0; k0 < K; k0 += kTileK) {
        expand_wchunk<QM>(wc, sA + a_row * kLdA + a_k);
        *reinterpret_cast<int4*>(sB + b_tok * kLdB + b_k) = (b_tok < n_rows) ? xv : make_int4(0, 0, 0, 0);
        __syncthreads();
        if (k0 + kTileK < K) {
            wc = load_wchunk<QM>(qs_e, d_e, qs_row_bytes, d_row_bytes, w_row, k0 + kTileK + a_k);
            xv = *reinterpret_cast<const int4*>(xrow + k0 + kTileK + b_k);
        }
        if (active) {
            uint32_t acc16[2][2][2] = {};
#pragma unroll
            for (int kk = 0; kk < kTileK; kk += 16) {
                uint32_t b[4];
                ldmatrix_x4(b, b_ptr + kk);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    uint32_t a[4];
                    ldmatrix_x4(a, a_ptr + f * 16 * kLdA + kk);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n >= n_live) break;
                        if constexpr (ACC16) {
                            mma_m16n8k8_f16(acc16[f][n], a[0], a[1], b[2 * n]);
                            mma_m16n8k8_f16(acc16[f][n], a[2], a[3], b[2 * n + 1]);
                        } else {
                            mma_m16n8k8_f32(acc[f][n], a[0], a[1], b[2 * n]);
                            mma_m16n8k8_f32(acc[f][n], a[2], a[3], b[2 * n + 1]);
                        }
                    }
                }
                if constexpr (ACC16) {
                    if ((kk + 16) % kFlushK == 0) {
#pragma unroll
                        for (int f = 0; f < 2; ++f)
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&acc16[f][n][0]));
                                const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&acc16[f][n][1]));
                                acc[f][n][0] += lo.x; acc[f][n][1] += lo.y; acc[f][n][2] += hi.x; acc[f][n][3] += hi.y;
                                acc16[f][n][0] = acc16[f][n][1] = 0u;
                            }
                    }
                }
            }
        }
        __syncthreads();
    }
    // C tile stored row-major [weight row][token]
    {
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float* c = sC + (wm * 32 + f * 16 + g) * kLdC + wn * 16 + n * 8 + 2 * q;
                c[0] = acc[f][n][0];
                c[1] = acc[f][n][1];
                c[8 * kLdC] = acc[f][n][2];
                c[8 * kLdC + 1] = acc[f][n][3];
            }
    }
    __syncthreads();

    const float es = exp_scales ? exp_scales[e] : 1.0f;
    if constexpr (MODE == 0) {
        constexpr int HALF = kTileM / 2;
        for (int i = tid; i < HALF * kTileN; i += kThreads) {
            const int r = i % HALF, t = i / HALF;
            if (t >= n_rows) continue;
            const float g = sC[r * kLdC + t] * es;
            const float u = sC[(r + HALF) * kLdC + t] * es;
            const float act = tanhf(g * (1.0f / situ_beta)) * situ_beta * (1.0f / (1.0f + expf(-g)));
            const float lin = (situ_linear_beta > 0.0f) ? (tanhf(u * (1.0f / situ_linear_beta)) * situ_linear_beta) : u;
            act_out[static_cast<int64_t>(p0 + t) * M_out + r0 + r] = __float2half(act * lin * kActScale<ACC16>);
        }
    } else {
        for (int i = tid; i < kTileM * kTileN; i += kThreads) {
            const int r = i % kTileM, t = i / kTileM;
            if (t >= n_rows) continue;
            f32_out[static_cast<int64_t>(p0 + t) * M_out + r0 + r] = sC[r * kLdC + t] * (es / kActScale<ACC16>);
        }
    }
}

__global__ void k_moe_scatter_sum_tok(const float* __restrict__ packed, const float* __restrict__ topk_weights,
                                      const int32_t* __restrict__ slot_to_p, float* __restrict__ dst,
                                      int n_embd, int top_k) {
    const int64_t b = blockIdx.y;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int64_t slot = b * top_k + k;
        sum += topk_weights[slot] * packed[static_cast<int64_t>(slot_to_p[slot]) * n_embd + col];
    }
    dst[b * n_embd + col] = sum;
}

bool soa_ok(const PackedWeight& w) {
    return w.is_valid() && (w.type == QuantType::SOA_NVFP4 || w.type == QuantType::SOA_Q8_0);
}

} // namespace

size_t moe_grouped_scratch_bytes(int64_t B, int top_k, int n_embd, int n_ff, int n_expert) {
    const int64_t S = B * top_k;
    const int64_t max_tiles = (S + kTileN - 1) / kTileN + n_expert;
    size_t bytes = 0;
    bytes += align_up(static_cast<size_t>(S) * 2 * sizeof(int32_t), 256);          // p_to_slot, slot_to_p
    bytes += align_up(static_cast<size_t>(max_tiles) * sizeof(int4) + 16, 256);    // tiles + count
    bytes += align_up(static_cast<size_t>(S) * n_embd * sizeof(half), 256);        // gathered X
    bytes += align_up(static_cast<size_t>(S) * n_ff * sizeof(half), 256);          // activations
    bytes += align_up(static_cast<size_t>(S) * n_embd * sizeof(float), 256);       // per-slot down outputs
    bytes += align_up(static_cast<size_t>(B) * n_embd * sizeof(float), 256);       // reduced
    return bytes;
}

bool moe_grouped_supported(const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
                           int n_embd, int n_ff, int n_expert) {
    return soa_ok(gate_up_exps) && soa_ok(down_exps) && (n_embd % kTileK) == 0 && (n_ff % kTileK) == 0 &&
           (n_ff % (kTileM / 2)) == 0 && (n_embd % kTileM) == 0 && n_expert <= 1024 &&
           gate_up_exps.K == n_embd && gate_up_exps.M == 2 * n_ff && down_exps.K == n_ff && down_exps.M == n_embd;
}

void launch_moe_ffn_grouped(
        const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
        const float* x_f32, const int32_t* topk_ids, const float* topk_weights,
        const float* post_conv_w, float* post_conv_state, const float* ffn_inp, float* dst_out,
        void* scratch, int n_embd, int n_ff, int n_expert, int top_k, int64_t B, int n_conv,
        float situ_beta, float situ_linear_beta, cudaStream_t stream, bool fp32_accum,
        const int32_t* slot_ids, int64_t slot_stride, const PackedConvSeg* packed_segs, int n_packed_segs) {
    const int64_t S = B * top_k;
    const int max_tiles = static_cast<int>((S + kTileN - 1) / kTileN + n_expert);
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch);
    auto take = [&](size_t bytes) { uint8_t* r = p; p += align_up(bytes, 256); return r; };
    int32_t* p_to_slot = reinterpret_cast<int32_t*>(take(static_cast<size_t>(S) * 2 * sizeof(int32_t)));
    int32_t* slot_to_p = p_to_slot + S;
    int4* tiles = reinterpret_cast<int4*>(take(static_cast<size_t>(max_tiles) * sizeof(int4) + 16));
    int32_t* n_tiles = reinterpret_cast<int32_t*>(tiles + max_tiles);
    half* X = reinterpret_cast<half*>(take(static_cast<size_t>(S) * n_embd * sizeof(half)));
    half* act = reinterpret_cast<half*>(take(static_cast<size_t>(S) * n_ff * sizeof(half)));
    float* dn = reinterpret_cast<float*>(take(static_cast<size_t>(S) * n_embd * sizeof(float)));
    float* red = reinterpret_cast<float*>(take(static_cast<size_t>(B) * n_embd * sizeof(float)));

    k_moe_route<<<1, 1024, 3 * n_expert * sizeof(int32_t), stream>>>(
        topk_ids, static_cast<int>(S), n_expert, p_to_slot, slot_to_p, tiles, n_tiles, max_tiles);
    k_moe_gather_f16<<<static_cast<unsigned int>(S), 256, 0, stream>>>(x_f32, p_to_slot, top_k, n_embd, X);

    dim3 grid_gu(static_cast<unsigned int>(n_ff / (kTileM / 2)), static_cast<unsigned int>(max_tiles));
    dim3 grid_dn(static_cast<unsigned int>(n_embd / kTileM), static_cast<unsigned int>(max_tiles));
    auto run = [&](auto kernel, const PackedWeight& w, dim3 grid, const half* x, int K, int M_out, half* act_o, float* f32_o) {
        kernel<<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(w.qs), reinterpret_cast<const uint8_t*>(w.scales),
            w.qs_slice_bytes, w.d_slice_bytes, w.qs_row_bytes, w.d_row_bytes,
            w.expert_scales, x, tiles, n_tiles, K, M_out, situ_beta, situ_linear_beta, act_o, f32_o);
    };
    const bool gu4 = gate_up_exps.type == QuantType::SOA_NVFP4, dn4 = down_exps.type == QuantType::SOA_NVFP4;
    if (fp32_accum) {
        if (gu4) run(k_moe_grouped_mma<0, 0, false>, gate_up_exps, grid_gu, X, n_embd, n_ff, act, nullptr);
        else run(k_moe_grouped_mma<1, 0, false>, gate_up_exps, grid_gu, X, n_embd, n_ff, act, nullptr);
        if (dn4) run(k_moe_grouped_mma<0, 1, false>, down_exps, grid_dn, act, n_ff, n_embd, nullptr, dn);
        else run(k_moe_grouped_mma<1, 1, false>, down_exps, grid_dn, act, n_ff, n_embd, nullptr, dn);
    } else {
        if (gu4) run(k_moe_grouped_mma<0, 0, true>, gate_up_exps, grid_gu, X, n_embd, n_ff, act, nullptr);
        else run(k_moe_grouped_mma<1, 0, true>, gate_up_exps, grid_gu, X, n_embd, n_ff, act, nullptr);
        if (dn4) run(k_moe_grouped_mma<0, 1, true>, down_exps, grid_dn, act, n_ff, n_embd, nullptr, dn);
        else run(k_moe_grouped_mma<1, 1, true>, down_exps, grid_dn, act, n_ff, n_embd, nullptr, dn);
    }
    dim3 grid_red(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(B));
    k_moe_scatter_sum_tok<<<grid_red, 256, 0, stream>>>(dn, topk_weights, slot_to_p, red, n_embd, top_k);
    if (slot_ids != nullptr) {
        launch_conv_residual_add_slots(red, post_conv_w, post_conv_state, ffn_inp, dst_out, n_embd, B, n_conv,
                                       slot_ids, slot_stride, stream);
    } else if (packed_segs != nullptr) {
        launch_conv_residual_add_packed(red, post_conv_w, post_conv_state, slot_stride, ffn_inp, dst_out, n_embd, n_conv,
                                        packed_segs, n_packed_segs, stream);
    } else {
        launch_conv_residual_add(red, post_conv_w, post_conv_state, ffn_inp, dst_out, n_embd, B, n_conv, stream);
    }
}

} // namespace cuda
} // namespace inkling
