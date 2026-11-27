#pragma once

#include "inkling/types.hpp"
#include "inkling/weights.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling {
namespace cuda {

void init_device_constants();

// Packed prefill: rows [row_off, row_off + n_tokens) of a batch continue sequence `slot` (its short-conv state is
// conv_state + slot * slot_stride), so recurrences over tokens restart at every segment boundary.
struct PackedConvSeg {
    int slot = 0;
    int row_off = 0;
    int n_tokens = 0;
};

// repack.cu
void launch_repack_q8_0_to_soa(const void* src, void* dst_qs, void* dst_d,
                               int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_bytes,
                               cudaStream_t stream);
void launch_repack_nvfp4_to_soa(const void* src, void* dst_qs, void* dst_d,
                                int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_bytes,
                                cudaStream_t stream);
void launch_f32_to_f16(const float* src, half* dst, int64_t n, cudaStream_t stream);
void launch_bf16_to_f16(const void* src, half* dst, int64_t n, cudaStream_t stream);
void launch_bf16_to_f32(const void* src, float* dst, int64_t n, cudaStream_t stream);
// gemm_prefill.cu: half2 -> float2 when n is even and src / dst are 4 / 8-byte aligned, scalar otherwise.
void launch_f16_to_f32(const half* src, float* dst, int64_t n, cudaStream_t stream);

// gemv_quant.cu
void launch_quantize_q8_1(const float* x, block_q8_1* y, int64_t K, int64_t B, cudaStream_t stream);

// General matrix-vector / small-batch multiply: dst[B, M] = x[B, K] * W^T (W is [M, K])
// x_f32 and/or x_q8_1 may be provided; for quantized W, x_q8_1 must be valid (if null and needed, quantized internally? No, caller passes scratch or pre-quantized)
void launch_linear(const PackedWeight& W,
                   const float* x_f32,
                   const block_q8_1* x_q8_1,
                   float* dst,
                   int64_t B,
                   void* scratch_dequant, // optional for cublas prefill when B > 8
                   cublasHandle_t cublas,
                   cudaStream_t stream,
                   bool fp16_accum = false); // cublas prefill: FP16 accumulation (scratch also holds B * M halves)

// Grid of the warp-row SoA_Q8_0 GEMV (k_gemv_soa_q8_0_rows) that launch_linear runs for one <= 16-row piece of W at
// B rows, or 0 when it runs the row-tile kernel. For tests and tuning; results are bitwise equal either way.
int gemv_soa_rows_grid_for(const PackedWeight& W, int64_t B);

// dst[B, M] = residual + post_conv(W * x) with the conv state advanced per token (Wo + attn post-conv).
// Returns false if W/B are unsupported (caller runs launch_linear + launch_conv_residual_add).
// allow_tiled also takes batches whose x does not fit 48 KB in one stage (K-tiled; verify passes it, since the
// unfused route cannot record `hist`). Without it those batches stay on the caller's cuBLAS prefill route.
bool launch_linear_conv_residual(const PackedWeight& W, const block_q8_1* x_q8_1, float* dst, int64_t B,
                                 const float* conv_w, float* conv_state, const float* residual, int n_conv,
                                 cudaStream_t stream, float* hist = nullptr, bool allow_tiled = false);
// Multi-sequence decode form: row b belongs to sequence slot_ids[b], whose conv state is
// conv_state + slot_ids[b] * slot_stride (one step per row, no recurrence across rows; slots must be distinct).
bool launch_linear_conv_residual_slots(const PackedWeight& W, const block_q8_1* x_q8_1, float* dst, int64_t B,
                                       const float* conv_w, float* conv_state, const float* residual, int n_conv,
                                       const int32_t* slot_ids, int64_t slot_stride, cudaStream_t stream);

// dsts[i][B, M_i] = Ws[i] * xs[i][B, K] for up to 3 SoA_Q8_0 matrices sharing K, B <= 16, in a single launch.
// Bitwise equal to separate GEMV launch_linear calls (no cuBLAS). Returns false when unsupported.
bool launch_linear_multi3(const PackedWeight* const* Ws, const block_q8_1* const* xs, float* const* dsts, int n,
                          int64_t B, cudaStream_t stream);
inline bool launch_linear_multi3_b1(const PackedWeight* const* Ws, const block_q8_1* const* xs, float* const* dsts,
                                    int n, cudaStream_t stream) {
    return launch_linear_multi3(Ws, xs, dsts, n, 1, stream);
}

// Dequantize embedding row(s) token_ids[B] -> dst[B, n_embd] (F32)
void launch_embedding_lookup(const PackedWeight& tok_embd,
                             const int32_t* d_tokens,
                             float* dst,
                             int64_t B,
                             cudaStream_t stream);

// gemm_prefill.cu
void launch_dequantize_to_f16(const PackedWeight& W, int64_t slice_idx, half* dst_f16, cudaStream_t stream);
void launch_gemm_prefill(const PackedWeight& W,
                         const float* x_f32,
                         float* dst,
                         int64_t B,
                         half* scratch_w_f16,
                         half* scratch_x_f16,
                         cublasHandle_t cublas,
                         cudaStream_t stream,
                         half* scratch_out_f16 = nullptr); // non-null: CUBLAS_COMPUTE_16F into it, then to FP32

// inkling_ops.cu
void launch_rms_norm(const float* x, const float* w, float* y,
                     int64_t ncols, int64_t nrows, float eps, cudaStream_t stream);
void launch_rms_norm_q8_1(const float* x, const float* w, float* y_f32, block_q8_1* y_q8_1,
                          int64_t ncols, int64_t nrows, float eps, cudaStream_t stream);
void launch_norm_q8_1_multi(const float* x_multi,
                            const float* w0, const float* w1, const float* w2,
                            float* y_f32, block_q8_1* y_q8_1,
                            int n_ctrl, int n_embd, int64_t n_tokens, float eps, cudaStream_t stream);

// DepthAttn: states_ptrs[n_states] on device (or passed directly up to 32 pointers) -> output [n_q, n_tokens, n_embd]
// When norm_w != nullptr and dst_q8_1 != nullptr and n_q == 1, also runs RMSNorm + Q8_1 quantization in the same kernel!
void launch_depth_attn(const float* const* state_ptrs_host, int n_states,
                       const float* query, float* dst_f32,
                       const float* norm_w, block_q8_1* dst_q8_1,
                       int n_embd, int n_q, int64_t n_tokens, float eps, cudaStream_t stream);

// Register-resident depth attention for up to 16 states and 1..3 queries; do_norm applies RMSNorm with
// per-query weights nw0..nw2 (nullable = 1) and dst_q8 (nullable) receives the Q8_1 blocks.
// Returns false when the shape is unsupported (caller falls back to launch_depth_attn).
bool launch_depth_attn_v2(const float* const* state_ptrs_host, int n_states,
                          const float* query, int n_q,
                          const float* nw0, const float* nw1, const float* nw2, bool do_norm,
                          float* dst_f32, block_q8_1* dst_q8,
                          int n_embd, int64_t n_tokens, float eps, cudaStream_t stream,
                          // grid (n_tokens, n_q) with one query per CTA (any n_q): more CTAs in flight for
                          // latency-bound decode shapes. Not guaranteed bitwise equal to the packed launch.
                          bool one_query_per_cta = false);

// Prefill (n_tokens > 16) GEMM route for the loop controllers and the MoE router: FP32 SGEMM on cuBLAS
// (F16 weights are widened into the scratch first), so precision is at least that of the per-row kernels.
struct PrefillGemm {
    cublasHandle_t handle = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    bool usable(int64_t n_tokens) const { return handle != nullptr && scratch != nullptr && n_tokens > 16; }
};

// F32 view of a weight: F32 used in place, F16 widened into dst (n elements); returns the F32 pointer.
const float* widen_weight_f32(const void* w, bool is_f16, int64_t n, float* dst, cudaStream_t stream);

// Fused loop control:
// Stage 1: message = depth_attn(bank_ptrs, n_bank, msg_query[n_msg_q]) -> [n_msg_q, n_tokens, n_embd];
//          then for c=0..n_ctrl-1: down_out[c] = ctrl_down[c] * rms_norm_cat(inputs[c], msg_out[c])
void launch_loop_ctrl_stage1(const float* const* bank_ptrs_host, int n_bank,
                             const float* msg_query, // [4, n_embd]
                             const float* inp0, const float* inp1, const float* inp2,
                             const void* const* ctrl_down, // n_ctrl pointers [gate_rank, 2*n_embd]
                             ScalarDType ctrl_dtype,
                             float* msg_out,    // [n_msg_q or n_ctrl, n_tokens, n_embd]
                             float* down_out,   // [n_ctrl, n_tokens, gate_rank]
                             int n_msg_q, int n_ctrl, int n_embd, int gate_rank, int64_t n_tokens, float eps,
                             cudaStream_t stream, const PrefillGemm& gemm = PrefillGemm{},
                             // per-token small-batch kernels for any n_tokens (multi-sequence decode)
                             bool small_any_batch = false);

void launch_loop_ctrl_stage2_norm_q8_1(
        const float* inp0, const float* inp1, const float* inp2,
        const float* msg_out,
        const float* down_out,
        const void* const* ctrl_gf, // [2*n_embd, gate_rank]
        ScalarDType ctrl_dtype,
        const float* norm_w0, const float* norm_w1, const float* norm_w2,
        float* out_f32,     // [n_ctrl, n_tokens, n_embd] (optional or used for F32 fallback/sink)
        block_q8_1* out_q8_1, // [n_ctrl, n_tokens, n_embd/32]
        int n_ctrl, int n_embd, int gate_rank, int64_t n_tokens, float eps,
        cudaStream_t stream,
        // When both are given, the RMSNorm+Q8_1 is fused into the gain/forget kernel (ticketed last CTA).
        // partial_ss: [n_ctrl * n_tokens * ceil(n_embd/64)], counters: [n_ctrl * n_tokens] zero-initialized.
        float* partial_ss = nullptr, unsigned int* counters = nullptr,
        const PrefillGemm& gemm = PrefillGemm{}, bool small_any_batch = false);

// QKV post-projection fusion (handles both B=1 and B>1):
// - Clips Qcur [n_tokens, n_head*head_dim] with q_clip and optional * tau
// - Clips Rcur [n_tokens, n_head*n_rel] with rel_clip and optional * tau
// - Convolves K [n_tokens, n_kv_dim] + dynamic taps -> clips -> writes K_cache[pos]
// - Convolves V [n_tokens, n_kv_dim] + dynamic taps -> rms_norm -> writes V_cache[pos]
// Also updates conv_state_k and conv_state_v in-place!
bool launch_qkv_post_proj(
        const float* Q_in, const float* R_in,
        float* Q_out, float* R_out,
        const float* Kproj, const float* Vproj,
        int64_t q_in_stride, int64_t r_in_stride,
        int64_t k_in_stride, int64_t v_in_stride,
        const float* q_clip, const float* rel_clip,
        const float* k_conv_w, const float* v_conv_w,
        const float* k_taps, const float* v_taps, // nullptr for SWA
        float* k_conv_state, float* v_conv_state, // [(n_conv-1) * n_kv_dim]
        void* k_cache, void* v_cache,             // [cache_len] rows of kv_row_bytes(kv_type, n_kv_dim)
        const int32_t* d_pos, int64_t n_tokens,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_conv,
        float qk_clip, float rel_clip_val, float rms_eps,
        int log_floor, float log_alpha,
        cudaStream_t stream,
        // Optional fusion of the sink projection (x0) and K/V dynamic conv taps (x1/x2) into the same launch.
        // Returns false (and launches nothing) if requested but the weights are not dense F16/F32.
        const PackedWeight* w_sink = nullptr, const PackedWeight* w_kc = nullptr, const PackedWeight* w_vc = nullptr,
        const float* x0 = nullptr, const float* x1 = nullptr, const float* x2 = nullptr, float* sinks_out = nullptr,
        // Optional per-row record of the K / V conv inputs [n_tokens, n_head_kv*head_dim] (speculative rollback)
        float* k_hist = nullptr, float* v_hist = nullptr, KVCacheType kv_type = KVCacheType::F16,
        // Paged K/V: k_cache / v_cache are pool bases and block_table the sequence's row of max_blocks entries
        // (kv_phys_row in kv_quant.cuh). nullptr keeps the contiguous [cache_len] layout.
        const int32_t* block_table = nullptr, int max_blocks = 0);

// Multi-sequence decode form of launch_qkv_post_proj: token b belongs to sequence slot_ids[b] (distinct) at its own
// position d_pos[b]. Its K/V conv states are k_conv_state / v_conv_state + slot_ids[b] * slot_conv_floats and its
// cache rows k_cache / v_cache + slot_ids[b] * slot_kv_bytes. Grid (blocks, n_tokens); each token's arithmetic,
// including the optional fused sink / tap prologue, is that of a single-token launch_qkv_post_proj.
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
        const PackedWeight* w_sink = nullptr, const PackedWeight* w_kc = nullptr, const PackedWeight* w_vc = nullptr,
        const float* x0 = nullptr, const float* x1 = nullptr, const float* x2 = nullptr, float* sinks_out = nullptr,
        KVCacheType kv_type = KVCacheType::F16,
        // Paged: token b's table row is block_table + slot_ids[b] * max_blocks (pass slot_kv_bytes = 0).
        const int32_t* block_table = nullptr, int max_blocks = 0);

// Paged K/V copy-on-write: rows [0, n_rows) of block src_blk -> dst_blk in K and V of n_layers layers (device
// arrays of the layers' pool bases), one launch.
void launch_kv_copy_block(uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs, int n_layers, int src_blk, int dst_blk,
                          int n_rows, size_t kv_row_bytes, cudaStream_t stream);

// Multi-sequence decode form of launch_conv_residual_add: row b advances the conv state of sequence slot_ids[b]
// (conv_state + slot_ids[b] * slot_stride) by one step. Grid (ceil(n_embd / 256), n_tokens).
void launch_conv_residual_add_slots(const float* x_in, const float* conv_w, float* conv_state,
                                    const float* residual_add, float* dst_out, int n_embd, int64_t n_tokens, int n_conv,
                                    const int32_t* slot_ids, int64_t slot_stride, cudaStream_t stream);

// Restore all short-conv states to "after the first n_keep rows" of a batch recorded via the hist outputs.
void launch_conv_rollback(const float* backup, float* slab, const float* hist, int n_steps,
                          int kv_dim, int n_embd, int n_past, int hist_rows, int n_keep, cudaStream_t stream);

// Post-conv + residual + optional gate*sigmoid before wo, or standalone post-conv + residual add
void launch_sigmoid_mul_q8_1(const float* attn_out, const float* gate,
                             float* dst_f32, block_q8_1* dst_q8_1,
                             int n_cols, int64_t n_tokens, int64_t gate_stride, cudaStream_t stream);

void launch_conv_residual_add(const float* x_in, const float* conv_w, float* conv_state,
                              const float* residual_add, // nullptr if block boundary!
                              float* dst_out,
                              int n_embd, int64_t n_tokens, int n_conv,
                              cudaStream_t stream);
// launch_conv_residual_add over each packed segment's rows against that segment's conv state.
void launch_conv_residual_add_packed(const float* x_in, const float* conv_w, float* conv_state, int64_t slot_stride,
                                     const float* residual_add, float* dst_out, int n_embd, int n_conv,
                                     const PackedConvSeg* segs, int n_segs, cudaStream_t stream);

// flash_attn.cu
void launch_inkling2_flash_attn(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache,
        const float* rel_bias,
        float* out, // [n_tokens, n_head * head_dim]
        float* split_partial, float2* split_meta, // workspace for Split-K decode
        const int32_t* d_pos, int64_t n_tokens,
        int max_ctx_hint, int cache_len,
        bool is_swa, int n_swa,
        int n_head, int n_head_kv, int head_dim, int n_rel, int n_extent,
        cudaStream_t stream, KVCacheType kv_type = KVCacheType::F16,
        const int32_t* block_table = nullptr, int max_blocks = 0); // paged: one sequence's table row

// GQA attention with fused split-combine (atomic ticket in split_counter[n_tokens * n_head],
// share_kv: one CTA serves all query heads of a kv head (long context), else one head per CTA;
// zero-initialized once) and fused sigmoid(gate) * attn -> out_f32 [+ Q8_1] epilogue for Wo.
// split_partial: [n_tokens, n_head, n_splits, 128], split_meta: [n_tokens, n_head, n_splits].
bool attn_gqa_supported(int n_head, int n_head_kv, int head_dim, int n_rel);
// Split cap of single-token decode attention over eff keys. Quantized caches past kAttnQuantLongCtx keys are
// dequant-ALU-bound rather than bandwidth-bound: one GQA-shared CTA per (kv head, split) unpacks each row once for
// all G heads, and 8 kv heads x 16 splits fill one wave on 68 SMs (int8 / int4 decode attention -23% at 32k-64k
// keys, -14% at 16k on the RTX 2080 Ti). F16 is bandwidth-bound there; 16 splits only lose L2 sharing, so it
// keeps 8 unshared splits.
constexpr int kAttnQuantLongCtx = 8192;
__host__ __device__ inline bool attn_decode_long(int eff, KVCacheType kv_type) {
    return kv_type != KVCacheType::F16 && eff >= kAttnQuantLongCtx;
}
__host__ __device__ inline int attn_decode_split_cap(int eff, KVCacheType kv_type) {
    return attn_decode_long(eff, kv_type) ? 16 : 8;
}
// Position -> split count rule shared by the B=1 decode graphs and batched verify (bit-identical results; the
// G = 1 kernel verify uses matches the G-shared one long-context decode uses bit for bit).
struct AttnSplitPolicy {
    bool enabled = false;
    int n_bounds = 0;
    int bounds[8] = {};
    int full_len = 0;
    KVCacheType kv_type = KVCacheType::F16; // split cap: attn_decode_split_cap
};
int attn_policy_splits_host(const AttnSplitPolicy& p, int pos, bool is_swa, int n_swa);

struct AttnPlan {
    int n_splits = 1;
    bool share_kv = true;
};
AttnPlan attn_gqa_plan(int max_ctx_hint, bool is_swa, int n_swa, int64_t n_tokens, int n_head, int n_head_kv,
                       int max_splits, int max_tok_splits, KVCacheType kv_type = KVCacheType::F16);
// Prefill (B > 16) attention with K/V tiles shared by 16 query tokens and tensor-core products; same math and
// epilogue (sigmoid gate, optional Q8_1) as launch_attn_gqa_gated. Positions must be consecutive (d_pos[t] =
// d_pos[0] + t). Returns false when the shape is not supported.
bool launch_attn_prefill_tiled(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache, const float* rel_bias,
        const float* gate, int64_t gate_stride, float* out_f32, block_q8_1* out_q8,
        const int32_t* d_pos, int64_t n_tokens, int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int n_extent, cudaStream_t stream, KVCacheType kv_type = KVCacheType::F16,
        const int32_t* block_table = nullptr, int max_blocks = 0); // paged: one sequence's table row

void launch_attn_gqa_gated(
        const float* Q, const float* R, const float* sinks,
        const void* K_cache, const void* V_cache, const float* rel_bias,
        const float* gate, int64_t gate_stride,
        float* out_f32, block_q8_1* out_q8,
        float* split_partial, float2* split_meta, unsigned int* split_counter,
        const int32_t* d_pos, int64_t n_tokens, int n_splits, bool share_kv,
        int cache_len, bool is_swa, int n_swa,
        int n_head, int n_head_kv, int n_extent,
        cudaStream_t stream, const AttnSplitPolicy& policy = AttnSplitPolicy{},
        // Multi-sequence decode: token t reads the cache of sequence d_slot_ids[t] at K/V_cache + id * slot_kv_bytes.
        const int32_t* d_slot_ids = nullptr, int64_t slot_kv_bytes = 0, KVCacheType kv_type = KVCacheType::F16,
        // Paged: the table row of the sequence (with d_slot_ids: block_table + d_slot_ids[t] * max_blocks).
        const int32_t* block_table = nullptr, int max_blocks = 0);

// moe.cu
void launch_moe_router_topk(
        const PackedWeight& gate_inp, // [n_embd, n_expert]
        const float* exp_probs_b,     // [n_expert] or nullptr
        const float* x_f32,           // [B, n_embd]
        int32_t* topk_ids,            // [B, top_k]
        float* topk_weights,          // [B, top_k]
        int n_embd, int n_expert, int top_k, int64_t B,
        float weights_scale, cudaStream_t stream,
        float* scratch_router = nullptr,
        unsigned int* counters = nullptr, // [B] zero-initialized: fuses top-k into the router launch
        const PrefillGemm& gemm = PrefillGemm{});

void launch_moe_ffn_fused_decode(
        const PackedWeight& gate_up_exps,
        const PackedWeight& down_exps,
        const PackedWeight& gate_exps_sep, // fallback if not merged
        const PackedWeight& up_exps_sep,
        const block_q8_1* x_q8_1,
        const int32_t* topk_ids,
        const float* topk_weights,
        const float* post_conv_w,
        float* post_conv_state,
        const float* ffn_inp,
        float* dst_out,
        block_q8_1* scratch_moe_q8_1, // [top_k, n_ff / 32]
        float* scratch_moe_f32,       // optional fallback
        int n_embd, int n_ff, int top_k, int n_conv,
        float situ_beta, float situ_linear_beta,
        cudaStream_t stream);

// Batch-invariant small-batch MoE (decode and speculative verify, n_tokens <= 16): every token runs the
// exact B=1 expert math; down + weighted reduce + post-conv + residual share one ticketed launch.
inline int moe_down_counter_count(int n_embd) { return (n_embd + 7) / 8; }
inline int moe_decode_counter_count(int n_embd, int n_ff, int top_k, int max_tokens) {
    return moe_down_counter_count(n_embd) + max_tokens * top_k * ((n_ff + 31) / 32);
}
bool moe_decode_tokens_supported(const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
                                 int n_embd, int n_ff, int top_k, int64_t n_tokens);
void launch_moe_ffn_decode_tokens(
        const PackedWeight& gate_up_exps,
        const PackedWeight& down_exps,
        const block_q8_1* x_q8_1,
        const int32_t* topk_ids,
        const float* topk_weights,
        const float* post_conv_w,
        float* post_conv_state,
        const float* ffn_inp,
        float* dst_out,
        block_q8_1* scratch_moe_q8_1,
        float* scratch_exp_out,        // [n_tokens, top_k, n_embd + n_ff]
        unsigned int* counters,        // moe_decode_counter_count(...) zero-initialized, self-re-arming
        int n_embd, int n_ff, int top_k, int64_t n_tokens, int n_conv,
        float situ_beta, float situ_linear_beta,
        cudaStream_t stream, float* hist = nullptr,
        // Scratch [moe_route_table_ints()] int32: enables the expert-deduplicated kernels for 2..16 tokens.
        int32_t* route_table = nullptr,
        // Multi-sequence decode: token t advances post_conv_state + slot_ids[t] * slot_stride by one step instead
        // of running the post-conv over the tokens in order (slots must be distinct). With a route table of
        // moe_route_table_ints() and 2..32 tokens, experts are deduplicated in entries of <= slot_group tokens
        // (without slot_ids: <= 2 tokens for 2 tokens, else <= 4; slot_group is ignored).
        const int32_t* slot_ids = nullptr, int64_t slot_stride = 0, int n_expert = 128, int slot_group = 4,
        // Packed prefill (slot_ids == nullptr): the post-conv runs per segment with state + seg.slot * slot_stride.
        // scratch_exp_out then also holds [n_tokens, n_embd] reduced rows after its [n_tokens, top_k, n_embd + n_ff].
        const PackedConvSeg* packed_segs = nullptr, int n_packed_segs = 0);
// Sized for the largest layout either route kernel writes (256 entries x 8 tokens of k_moe_route_groups<8>), so
// one engine-wide table serves verify and multi-sequence decode.
inline int moe_route_table_ints() { return 1 + 2 * 256 + 256 * 8; }

// Grouped tensor-core MoE for prefill batches (device-side routing, no host sync). scratch must hold
// moe_grouped_scratch_bytes(B, top_k, ...) bytes.
size_t moe_grouped_scratch_bytes(int64_t B, int top_k, int n_embd, int n_ff, int n_expert);
bool moe_grouped_supported(const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
                           int n_embd, int n_ff, int n_expert);
void launch_moe_ffn_grouped(
        const PackedWeight& gate_up_exps, const PackedWeight& down_exps,
        const float* x_f32, const int32_t* topk_ids, const float* topk_weights,
        const float* post_conv_w, float* post_conv_state, const float* ffn_inp, float* dst_out,
        void* scratch, int n_embd, int n_ff, int n_expert, int top_k, int64_t B, int n_conv,
        float situ_beta, float situ_linear_beta, cudaStream_t stream, bool fp32_accum = false,
        // Multi-sequence decode: the post-conv epilogue is launch_conv_residual_add_slots.
        const int32_t* slot_ids = nullptr, int64_t slot_stride = 0,
        // Packed prefill: the post-conv epilogue is launch_conv_residual_add_packed (slot_ids must be nullptr).
        const PackedConvSeg* packed_segs = nullptr, int n_packed_segs = 0);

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
        cudaStream_t stream,
        // Packed prefill: the post-conv runs per segment (launch_conv_residual_add_packed).
        int64_t slot_stride = 0, const PackedConvSeg* packed_segs = nullptr, int n_packed_segs = 0);

// Greedy rows of decode_batch in two launches: row r (logits at r * row_stride, softcapped in place) gets exactly the
// B = 1 greedy result of launch_softcap_and_sample into d_out_tokens[r]. scratch_val_idx: rows * 128 floats.
void launch_softcap_argmax_rows(float* logits, int n_vocab_unpadded, int64_t row_stride, int rows, float softcap,
                                int32_t* d_out_tokens, float* scratch_val_idx, cudaStream_t stream);
// Softcap one row in place (no argmax); no-op for softcap <= 0. With launch_apply_penalties and then
// launch_softcap_and_sample(softcap = 0) this is the penalized decode path.
void launch_softcap_only(float* logits, int n_vocab_unpadded, float softcap, cudaStream_t stream);
// logits[pen_ids[i]] -= freq * pen_counts[i] + pres for i < n. n / (pres, freq) come from d_pen_n / d_pen_params
// when non-null (fixed grid: CUDA Graph capture-safe while they change), else from the *_val arguments.
void launch_apply_penalties(float* logits, int n_vocab, const int32_t* pen_ids, const int32_t* pen_counts,
                            const int32_t* d_pen_n, const float2* d_pen_params, int pen_n_val, float pres_val,
                            float freq_val, cudaStream_t stream);
// ids[idx] = id; counts[idx] = count; *d_n = n. Values travel as kernel arguments (copied at launch), so no host
// staging buffer can be overwritten while an earlier update is still queued.
void launch_penalty_record(int32_t* ids, int32_t* counts, int32_t* d_n, int idx, int32_t id, int32_t count,
                           int32_t n, cudaStream_t stream);
// Final output + softcap + GPU sample & step advance
void launch_softcap_and_sample(
        float* logits, // [B, n_vocab_unpadded] (softcapped in place if cap > 0)
        int n_vocab_unpadded, int64_t B, float softcap,
        float temperature, int top_k, float top_p, float min_p, uint64_t rng_seed,
        int32_t* d_out_token, int32_t* d_pos, bool advance_pos,
        cudaStream_t stream, float* scratch_val_idx = nullptr, void* samp_scratch = nullptr,
        const uint64_t* d_rng_seed = nullptr);

// Device workspace of the multi-CTA stochastic sampler (B = 1, temperature > 0). Must be zeroed once at
// allocation; the kernels re-arm it afterwards. Without it the single-CTA bisection sampler is used.
size_t gpu_sampler_scratch_bytes();

// Exact speculative verification (Leviathan et al.) of one draft block on the GPU, for temperature > 0 without host
// row processing. Row r < d of the softcapped verify logits judges draft_tok[r] against the draft distribution
// (q_ids / q_probs, q_len entries, ids distinct); row d is the bonus row. The target distribution is
// build_target_dist's (sampling.hpp), computed in double. Every row is judged independently with its own seed;
// the host walks the rows in order and stops at the first rejection.
constexpr int kSpecVerifyMaxRows = 16;  // = InklingEngine::kMaxVerify
constexpr int kSpecVerifyMaxCand = 64;  // draft candidates per row (DSpark K = 64, DFlash2 K = 16)

struct SpecVerifyRequest {
    int32_t draft_tok[kSpecVerifyMaxRows];
    int32_t q_len[kSpecVerifyMaxRows];
    int32_t q_ids[kSpecVerifyMaxRows][kSpecVerifyMaxCand];
    float q_probs[kSpecVerifyMaxRows][kSpecVerifyMaxCand];
    uint64_t row_seeds[kSpecVerifyMaxRows]; // rows 0..d
};

struct SpecVerifyResult {
    int32_t accepted_flag[kSpecVerifyMaxRows]; // 1: draft_tok[r] accepted (sample_tok[r] == draft_tok[r])
    int32_t sample_tok[kSpecVerifyMaxRows];    // the residual sample of a rejected row, or row d's bonus sample
    // 1: the candidate set could not hold the row's top_k / top_p cut; nothing else of the row is valid and the
    // host must judge it with build_target_dist. Only with top_k or top_p (the plain temperature / min_p path
    // reads the whole vocabulary and never falls back).
    int32_t fallback[kSpecVerifyMaxRows];
};

// Workspace for max_rows rows; zero it once at allocation, the kernels re-arm it afterwards.
size_t gpu_spec_verify_scratch_bytes(int max_rows);
// logits: d + 1 rows at row_stride, n_vocab_unpadded valid columns. d_argmax: per-row argmax (the verify forward's
// d_verify_tok), or nullptr to find it here. 0 <= d < kSpecVerifyMaxRows, temperature > 0. Fixed launches (no host
// reads), so the result can be copied back asynchronously.
void launch_speculative_verify(const float* logits, int n_vocab_unpadded, int64_t row_stride, const int32_t* d_argmax,
                               int d, float temperature, int top_k, float top_p, float min_p,
                               const SpecVerifyRequest* d_req, SpecVerifyResult* d_res, void* scratch,
                               cudaStream_t stream);

// dst[i] = start + i. Positions are written by a kernel (arguments copied at launch) instead of an async
// H2D copy from a reused pinned buffer, which raced with the next chunk's host-side rewrite.
void launch_fill_iota(int32_t* dst, int32_t start, int64_t n, cudaStream_t stream);

// Optional steering vector add
void launch_add_vec_f32(float* x, const float* vec, float scale, int n_embd, int64_t B, cudaStream_t stream);

} // namespace cuda
} // namespace inkling
