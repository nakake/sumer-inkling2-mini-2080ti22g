#pragma once

#include "config.hpp"
#include "gguf.hpp"
#include "paged_kv.hpp"
#include "tokenizer.hpp"
#include "types.hpp"
#include "weights.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inkling {

namespace cuda {
struct SpecVerifyRequest;
struct SpecVerifyResult;
}

struct SamplerParams {
    float temperature = 0.0f; // <= 0.0f means greedy argmax
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 42;
    // OpenAI penalties over the tokens recorded with InklingEngine::record_penalty_token for the decoding slot:
    // logit[id] -= frequency_penalty * count(id) + presence_penalty, applied on the softcapped row before sampling.
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

struct EngineOptions {
    int max_context = 16384;
    int prefill_chunk = 512; // tokens per prefill forward; the grouped MoE amortizes expert weights over it
    bool use_cuda_graph = true;
    bool tiled_prefill_attn = true;   // B > 16: tensor-core attention over shared K/V tiles (else k_attn_gqa)
    bool prefill_fp32_accum = false;  // grouped MoE prefill: strict FP32 accumulation instead of FP16 + flush
    // Independent sequences (slots) with their own K/V + short-conv state, decoded together by decode_batch().
    // 1 keeps the single-sequence engine exactly as before (no extra VRAM, CUDA Graph decode, speculative verify).
    int max_batch = 1;
    // Element format of the main K/V cache (the DSpark draft keeps its own FP16 cache). F16 is bit-exact with the
    // engine before quantized caches existed; INT8 / INT4 hold 1.9x / 3.2x the tokens per byte.
    KVCacheType kv_type = KVCacheType::F16;
    // Paged K/V (paged_kv.hpp): every layer's rows live in one pool of 16-row blocks shared by all slots instead of
    // a fixed [max_batch][max_context] region, and prompt prefixes are shared between slots on the GPU
    // (paged_register_prefix / paged_restore_prefix). Off keeps the contiguous caches exactly as before.
    bool paged_kv = false;
    // Pool size: 0 sizes it from the free VRAM after every other allocation (minus a 512 MiB margin), capped at what
    // max_batch full-length sequences need.
    int kv_pool_mb = 0;
    // Speculative verify on any slot (DSpark with max_batch > 1): allocates the short-conv backup / input history the
    // rollback needs (one slot's worth). max_batch == 1 always has them; off keeps max_batch > 1 at zero extra VRAM.
    bool enable_speculative = false;
    // kv_pool_mb == 0: VRAM left free for allocations made after the engine (the DSpark draft) when sizing the pool,
    // and added to the oversubscription check of contiguous multi-slot caches.
    size_t kv_pool_extra_reserve_bytes = 0;

    // Optional steering vector (loads raw float32 [n_embd] or 1D .npy float32/float16)
    std::string steering_vec_path;
    float steering_scale = 0.0f;
    int steering_layer = -1; // logical layer [0..n_layer_logical-1]
};

// Everything a forward at position `tokens.size()` depends on: the K/V each layer can still attend to (full
// layers: all positions; SWA layers: the last n_swa) and the short-conv state. Restoring it and prefilling the
// rest of a prompt continues exactly where the captured prefill stopped (prefix reuse across requests).
// Page-locked host bytes: WSL2 moves pageable memory at ~1 GB/s, pinned at ~10 GB/s, and the restore is on the
// time-to-first-token path.
class PinnedBytes {
public:
    PinnedBytes() = default;
    PinnedBytes(PinnedBytes&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    PinnedBytes& operator=(PinnedBytes&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); return *this; }
    PinnedBytes(const PinnedBytes&) = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    ~PinnedBytes() { if (p_) cudaFreeHost(p_); }
    void resize(size_t n);
    uint8_t* data() { return p_; }
    const uint8_t* data() const { return p_; }
    size_t size() const { return n_; }
private:
    uint8_t* p_ = nullptr;
    size_t n_ = 0;
};

struct EmbedOverride {
    int offset = 0;               // starting token index in the tokens passed to prefill
    int n_tokens = 0;             // number of tokens to overwrite
    const float* embeds = nullptr; // host [n_tokens, n_embd] float32
};

// One sequence's share of a packed prefill forward (InklingEngine::prefill_slots_packed).
struct PrefillSegment {
    int slot = 0;
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    bool want_last_logits = false;
    const std::vector<EmbedOverride>* overrides = nullptr; // offsets relative to this segment's tokens
};

struct PrefixCheckpoint {
    std::vector<int32_t> tokens;
    std::vector<ImageSpanTag> image_tags; // vision spans overlapping [0, tokens.size())
    KVCacheType kv_type = KVCacheType::F16; // row format of kv (restore refuses a mismatch)
    PinnedBytes kv;    // per layer: K rows then V rows of the stored positions, in position order
    PinnedBytes conv;  // the whole short-conv slab
    PinnedBytes draft; // DSpark context K/V + extra feature (empty without a draft model)
    // Softcapped next-token logits at tokens.size() (n_vocab_unpadded) as the prefill that reached it returned them,
    // kept for a checkpoint of a whole prompt: the same prompt then restores it and samples its first token from
    // them (prefix_restorable). Empty for a shared-prefix checkpoint.
    std::vector<float> logits;
    bool seeded = false; // taken by a seeded request of the batch scheduler (PrefixMeta::seeded)
    size_t bytes() const {
        return tokens.size() * sizeof(int32_t) + image_tags.size() * sizeof(ImageSpanTag) +
               kv.size() + conv.size() + draft.size() + logits.size() * sizeof(float);
    }
};

struct StepTiming {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
};

class InklingEngine {
public:
    InklingEngine(const InklingWeights& weights, const EngineOptions& opts = {});
    ~InklingEngine();

    InklingEngine(const InklingEngine&) = delete;
    InklingEngine& operator=(const InklingEngine&) = delete;

    void reset();

    // Copy the state at position tokens.size() to host memory. Either tokens.size() == current_pos(), or
    // (from_snapshot) the short-conv state comes from the last snapshot_conv() taken at tokens.size() and the
    // K/V of the kept positions must not have been overwritten since (see kept_kv_intact).
    void capture_checkpoint(const std::vector<int32_t>& tokens, PrefixCheckpoint& out, bool from_snapshot = false);
    // Device-side copy of the short-conv state, so a checkpoint at this position can be taken after decoding on.
    void snapshot_conv();
    // True while every K/V row a checkpoint at L keeps is still resident, assuming positions up to
    // max_written_pos have been written since (the SWA rings wrap after cache_len positions).
    bool kept_kv_intact(int L, int max_written_pos) const;
    // Make the engine continue from cp (current_pos() == cp.tokens.size()). DSpark state is the draft's job.
    void restore_checkpoint(const PrefixCheckpoint& cp);

    // Prefill prompt tokens (returns logits of the last token on host if host_logits != nullptr, or all B tokens if all_logits_host != nullptr)
    void prefill(const std::vector<int32_t>& tokens,
                 std::vector<float>* last_logits_host = nullptr,
                 std::vector<float>* all_logits_host = nullptr);

    // Multimodal prefill: runs tok_embd + tok_norm on all tokens, then overwrites each EmbedOverride span in
    // d_embd_out_ directly (skipping tok_norm, matching Inkling2Model's masked_scatter after embed_norm).
    void prefill_multimodal(const std::vector<int32_t>& tokens,
                            const std::vector<EmbedOverride>& overrides,
                            std::vector<float>* last_logits_host = nullptr,
                            std::vector<float>* all_logits_host = nullptr);

    // Run B=1 decode for `token`, advance position by 1, and sample next token on GPU.
    // Reads GPU-side sampled token back to host (uses single CUDA Graph per KV bucket when enabled).
    int32_t decode_step(int32_t token, const SamplerParams& sampler = {},
                        std::vector<float>* logits_host = nullptr);

    // Multi-token verify / speculative forward (B >= 1) starting at current cur_pos_.
    // Advances cur_pos_ by B. Optionally returns logits [B, n_vocab_unpadded] on host.
    void forward_batch(const std::vector<int32_t>& tokens,
                       std::vector<float>* all_logits_host = nullptr,
                       bool only_last_logits = false);

    // Fast device-side token lookup helper for zero-copy verify (no host sync required before logits readout)
    void save_conv_state();
    void restore_conv_state(int new_pos);

    // Speculative verification (greedy). Runs `tokens` (<= kMaxVerify) at positions cur_pos.. and returns the
    // target's argmax after each row. Every row is computed with exactly the kernels and reduction order of a
    // B=1 decode_step at that position, so accepted tokens match non-speculative greedy decoding bit for bit.
    // The short-conv inputs are recorded so accept_verified() can rewind to any prefix.
    static constexpr int kMaxVerify = 16;
    std::vector<int32_t> verify_tokens(const std::vector<int32_t>& tokens);
    // Same graphed verify forward, plus the softcapped logits of every row ([B][n_vocab_unpadded], row-major)
    // for speculative rejection sampling. Returns the per-row argmax like verify_tokens.
    std::vector<int32_t> verify_tokens_logits(const std::vector<int32_t>& tokens, std::vector<float>& logits_out);
    // Keep the first n_keep rows of the last verify_tokens() call (KV beyond them is simply overwritten later).
    void accept_verified(int n_keep);
    // Speculative verify of any slot (paged or contiguous; max_batch > 1 needs EngineOptions::enable_speculative).
    // Slot 0 of a contiguous single-sequence engine is the graphed path above; every other case runs the same
    // kernels eagerly. Paged: the verify write maps (and copy-on-writes) blocks for all rows, and
    // accept_verified_slot returns the blocks of the rejected tail.
    std::vector<int32_t> verify_tokens_slot(int slot, const std::vector<int32_t>& tokens);
    std::vector<int32_t> verify_tokens_logits_slot(int slot, const std::vector<int32_t>& tokens, std::vector<float>& logits_out);
    void accept_verified_slot(int slot, int n_keep);
    // Speculative verify with exact rejection sampling on the GPU (temperature > 0, no host row processing):
    // block = [anchor, x_0..x_{d-1}], row i of q_ids / q_probs ([d][K], K <= cuda::kSpecVerifyMaxCand; zero
    // probabilities are skipped) the draft distribution of x_i, row_seeds[0..d] one seed per row. Only the per-row
    // verdicts come back; a row the GPU cannot cut exactly (top_k / top_p beyond its candidate set) is copied back
    // alone and judged by build_target_dist. Returns the accepted count n (then accept_verified_slot(slot, n + 1))
    // and sets *next_out to the residual sample (n < d) or the bonus sample (n == d): distributed exactly as
    // speculative_accept_block's result, with draws derived from the row seeds (a host-judged row uses
    // std::mt19937_64(row_seeds[r])).
    int verify_speculative_slot(int slot, const std::vector<int32_t>& block, int K, const int32_t* q_ids,
                                const float* q_probs, const SamplerParams& sp, const uint64_t* row_seeds,
                                int32_t* next_out);
    bool can_verify() const { return d_conv_backup_ != nullptr; }

    // ---- Multi-sequence (continuous batching) API; slot 0 is the sequence the single-slot methods above use ----
    static constexpr int kMaxBatch = 32;
    int max_batch() const { return max_batch_; }
    int slot_pos(int slot) const;
    void reset_slot(int slot);
    // Per-slot generated-token counts read by SamplerParams::presence_penalty / frequency_penalty. reset() and
    // reset_slot() clear them; the caller records each generated (non-special) token before the next decode.
    void reset_penalties(int slot = 0);
    void record_penalty_token(int slot, int32_t token_id);
    void prefill_slot(int slot, const std::vector<int32_t>& tokens, std::vector<float>* last_logits_host = nullptr);
    // Prefill n_tokens more tokens of one slot (chunks of different slots may be interleaved with decode_batch).
    void prefill_slot_chunk(int slot, const int32_t* tokens, int n_tokens, std::vector<float>* last_logits_host = nullptr,
                            const std::vector<EmbedOverride>* overrides = nullptr);
    // Prefill the next chunk of several slots (distinct) in one forward of sum(n_tokens) <= prefill_chunk() rows:
    // token-wise work (projections, norms, MoE experts, LM head) runs once over all rows, while the per-sequence
    // recurrences (K/V short conv + cache writes, attention, the attention / FFN post-convs) run per segment. Each
    // slot advances by its n_tokens. (*out_logits)[i] receives segment i's softcapped last-token logits when
    // want_last_logits (empty otherwise). Results match prefill_slot_chunk of each segment up to the
    // batch-size-dependent kernel choices (cuBLAS / grouped MoE), not bit for bit. One segment is exactly
    // prefill_slot_chunk.
    void prefill_slots_packed(const std::vector<PrefillSegment>& segments,
                              std::vector<std::vector<float>>* out_logits = nullptr);
    // One decode step for every listed slot (distinct): feeds tokens[b] at slot_pos(slots[b]), samples the next
    // token on the GPU with samplers[b] and advances each slot by 1. Each row is computed with the per-token
    // arithmetic of decode_step (bitwise equal for up to 16 rows; larger batches may take batched GEMM routes).
    // want_logits[b] (optional): also copy row b's softcapped logits (n_vocab_unpadded) into (*out_logits)[b], so
    // the caller can sample that row on the host (constrained decoding / penalties); other rows cost nothing extra.
    void decode_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                      const std::vector<SamplerParams>& samplers, std::vector<int32_t>& out_tokens,
                      const std::vector<bool>* want_logits = nullptr,
                      std::vector<std::vector<float>>* out_logits = nullptr);
    void capture_checkpoint_slot(int slot, const std::vector<int32_t>& tokens, PrefixCheckpoint& out,
                                 bool from_snapshot = false);
    void restore_checkpoint_slot(int slot, const PrefixCheckpoint& cp);
    void snapshot_conv_slot(int slot);
    bool kept_kv_intact_slot(int slot, int L, int max_written_pos) const;
    size_t kv_cache_bytes() const { return kv_cache_bytes_; }

    // ---- Paged K/V (EngineOptions::paged_kv) ----
    bool is_paged_kv() const { return paged_ != nullptr; }
    PagedKVStats paged_kv_stats() const;
    // Blocks a request with cached_tokens restored from the prefix cache needs for its prompt plus a little decode
    // headroom fit in the free + evictable blocks.
    bool paged_can_admit(int prompt_tokens, int cached_tokens) const;
    // New blocks the slot needs to reach target_pos (copy-on-write included) / a not yet admitted sequence needs.
    PagedBlockNeed paged_need_to_reach(int slot, int target_pos) const;
    PagedBlockNeed paged_need_fresh(int cached_tokens, int target_pos) const;
    // need fits in the free + evictable blocks; blocks of the entry keep_tokens / keep_tags would restore (with
    // keep_seeded_only, as paged_restore_prefix) excluded.
    bool paged_can_allocate(const PagedBlockNeed& need, const std::vector<int32_t>* keep_tokens = nullptr,
                            const std::vector<ImageSpanTag>* keep_tags = nullptr, bool keep_seeded_only = false) const;
    // Length of the longest registered prefix of tokens a request can restore (PagedKVManager::match_len; no LRU /
    // stats side effects). seeded_only: among the entries seeded requests registered (PrefixMeta::seeded).
    int paged_match_prefix(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags,
                           bool seeded_only = false) const;
    bool paged_has_prefix(const std::vector<int32_t>& tokens, int len, const std::vector<ImageSpanTag>& tags) const;
    // Maps the longest matching prefix's blocks (paged_match_prefix) into the (reset) slot and restores its
    // short-conv state; returns the restored length (0: miss). No K/V bytes move. A restore of all of tokens copies
    // the entry's next-token logits into *logits.
    int paged_restore_prefix(int slot, const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags,
                             std::vector<float>* logits = nullptr, bool seeded_only = false);
    // Registers tokens[0, len) of a slot sitting at position len: references its blocks and snapshots the
    // short-conv state to pinned host memory. No K/V bytes move. False if already registered. logits (empty: none):
    // the next-token logits at len, kept so that a prompt of exactly len tokens restores the entry. seeded: the slot
    // runs a seeded request (PrefixMeta::seeded).
    bool paged_register_prefix(int slot, const std::vector<int32_t>& tokens, int len, const std::vector<ImageSpanTag>& tags,
                               std::vector<float> logits = {}, bool seeded = false);
    // Host memory the registered prefixes hold (short-conv snapshots and next-token logits).
    size_t paged_prefix_host_bytes() const;
    bool paged_check_invariants(std::string* why = nullptr) const;
    void paged_clear_prefixes();
    int paged_swa_ring_blocks() const { return paged_swa_ring_; }
    size_t conv_state_bytes() const { return conv_slab_bytes_; } // one slot's short-conv state
    KVCacheType kv_type() const { return opts_.kv_type; }
    size_t kv_row_bytes() const { return kv_row_bytes_; }
    int swa_cache_len() const { return swa_cache_len_; }

    // Benchmarking helpers (mirrors llama-bench semantics cleanly)
    double bench_decode_loop(int n_gen, const SamplerParams& sampler = {});
    double bench_prefill(int n_prompt);

    int current_pos() const { return cur_pos_; }
    int max_context() const { return full_cache_len_; }
    int prefill_chunk() const { return B_max_; }
    const InklingConfig& config() const { return weights_.cfg; }
    const InklingWeights& weights() const { return weights_; }
    cudaStream_t stream() const { return stream_; }

    // Called after every forward chunk with (first position, n_tokens) while that chunk's per-step outputs
    // are still resident (DSpark feature injection during prefill).
    void set_chunk_callback(std::function<void(int, int)> cb) { chunk_cb_ = std::move(cb); }

    // Direct pointers for DSpark target hidden feature extraction after forward/decode
    const float* layer_output_ptr(int logical_step) const { return d_layer_out_[logical_step]; }
    // Rows of the last forward after the output depth attention + output_norm (the LM head input), [B_max, n_embd].
    // Decode / verify / decode_batch / all-logits prefill always write every row (the LM head reads it from here);
    // the last-logits-only and no-logits prefill paths write it only while the tap is on, at one extra launch.
    const float* final_hidden_ptr() const { return d_final_hidden_; }
    void set_final_hidden_tap(bool enable) { final_hidden_tap_ = enable; }
    bool final_hidden_tap() const { return final_hidden_tap_; }
    const float* logits_device_ptr() const { return d_logits_; }
    size_t vram_workspace_bytes() const { return workspace_vram_bytes_; }

private:
    const InklingWeights& weights_;
    EngineOptions opts_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    struct KVState {
        uint8_t* k_cache = nullptr; // [max_batch][cache_len] rows of kv_row_bytes_
        uint8_t* v_cache = nullptr;
        int cache_len = 0;
        bool is_swa = true;
    };
    struct ConvPtrs {
        float* k_conv = nullptr;
        float* v_conv = nullptr;
        float* attn_post = nullptr;
        float* ffn_post = nullptr;
    };

    std::vector<KVState> kv_states_;
    std::vector<ConvPtrs> conv_ptrs_;
    float* d_conv_slab_ = nullptr;
    float* d_conv_backup_ = nullptr;
    float* d_conv_snapshot_ = nullptr;  // prefix checkpoints (d_conv_backup_ belongs to speculative verify)
    size_t conv_slab_bytes_ = 0;
    int full_cache_len_ = 0;
    int swa_cache_len_ = 0;
    int B_max_ = 32;
    static constexpr int kMaxLogitsRows = 64;
    int logits_rows_ = 0;

    // Logical layer execution schedule
    struct ExecStep {
        int step_idx = 0;
        int phys_il = 0;
        int ip = 0;
        int pass = 0;
        bool has_loop_ctrl = false;
    };
    std::vector<ExecStep> exec_plan_;

    // Static device allocations (all non-aliasing per logical step!)
    float* d_embd_out_ = nullptr;
    std::vector<float*> d_layer_out_; // [n_layer_logical], each [B_max, n_embd]
    float* d_final_hidden_ = nullptr; // [B_max, n_embd] see final_hidden_ptr()
    bool final_hidden_tap_ = false;

    // Workspaces
    float* d_attn_inp_f32_ = nullptr;      // [3, B_max, n_embd]
    block_q8_1* d_attn_inp_q8_ = nullptr;  // [3, B_max, nb_embd]
    float* d_mixed_tmp_ = nullptr;         // [3, B_max, n_embd]
    float* d_ctrl_msg_ = nullptr;          // [4, B_max, n_embd]
    float* d_pass_ctrl_msg_ = nullptr;     // [n_core * 4, kMaxVerify, n_embd] per-pass batched messages
    float* d_ctrl_down_ = nullptr;         // [3, B_max, gate_rank]
    float* d_ctrl_partial_ss_ = nullptr;   // [3, B_max, ceil(n_embd/64)] fused gf+norm partials
    unsigned int* d_ctrl_counter_ = nullptr; // [3, B_max] tickets, self-re-arming
    unsigned int* d_router_counter_ = nullptr; // [B_max] tickets, self-re-arming
    unsigned int* d_moe_counter_ = nullptr;    // [moe_decode_counter_count(.., max(kMaxVerify, max_batch))] tickets, self-re-arming
    int32_t* d_moe_route_ = nullptr;           // [moe_route_table_ints()] expert-dedup route table (2561 ints)

    float* d_qrgkv_buf_ = nullptr;         // [B_max, 2*q_dim + r_dim + 2*kv_dim]
    float* d_q_ = nullptr;                 // [B_max, q_dim]
    float* d_r_ = nullptr;                 // [B_max, r_dim]
    float* d_k_ = nullptr;                 // [B_max, kv_dim]
    float* d_v_ = nullptr;                 // [B_max, kv_dim]
    float* d_sinks_ = nullptr;             // [B_max, n_head]
    float* d_k_taps_ = nullptr;            // [B_max, n_conv * n_head_kv]
    float* d_v_taps_ = nullptr;            // [B_max, n_conv * n_head_kv]
    float* d_attn_out_ = nullptr;          // [B_max, q_dim]
    float* d_wo_in_f32_ = nullptr;         // [B_max, q_dim]
    block_q8_1* d_wo_in_q8_ = nullptr;     // [B_max, nb_q]
    float* d_wo_out_ = nullptr;            // [B_max, n_embd]
    float* d_ffn_inp_ = nullptr;           // [B_max, n_embd]

    float* d_ffn_norm_f32_ = nullptr;      // [B_max, n_embd]
    block_q8_1* d_ffn_norm_q8_ = nullptr;  // [B_max, nb_embd]
    int32_t* d_topk_ids_ = nullptr;        // [B_max, n_expert] (or top_k)
    float* d_topk_weights_ = nullptr;      // [B_max, n_expert]
    block_q8_1* d_moe_q8_ = nullptr;       // [B_max * top_k, nb_ff]
    float* d_moe_f32_ = nullptr;           // decode fallback scratch
    void* d_moe_grouped_scratch_ = nullptr; // prefill grouped MoE workspace
    float* d_moe_batch_scratch_ = nullptr; // max(B_max * top_k * (3*n_ff + n_embd) + B_max * n_embd, 2 * B_max * n_expert)

    float* d_fa_split_partial_ = nullptr;
    float2* d_fa_split_meta_ = nullptr;
    unsigned int* d_fa_split_counter_ = nullptr; // [B_max, n_head_kv] tickets, self-re-arming
    static constexpr int kFaMaxSplits = 32;
    static constexpr int kFaMaxTokSplits = 128;  // n_tokens * n_splits budget for split partials

    void* d_scratch_dequant_ = nullptr;
    size_t scratch_dequant_bytes_ = 0;
    int64_t max_dequant_elems_ = 0;
    int64_t max_gemm16_m_ = 0;

    float* d_logits_ = nullptr;            // [B_max, n_vocab]
    int32_t* d_tokens_ = nullptr;          // [B_max]
    int32_t* d_pos_ = nullptr;             // [B_max]
    int32_t* d_sampled_token_ = nullptr;   // [1]
    uint64_t* d_rng_seed_ = nullptr;       // [1] device scalar for CUDA-Graph-safe per-step seed
    void* d_samp_scratch_ = nullptr;       // multi-CTA stochastic sampler workspace
    int32_t* h_pinned_token_ = nullptr;    // pinned host scalar for async D2H token copy

    float* d_steering_vec_ = nullptr;

    std::function<void(int, int)> chunk_cb_;
    float* d_conv_hist_ = nullptr;   // [n_steps][kMaxVerify rows][2*kv_dim + 2*n_embd] recorded conv inputs
    bool recording_ = false;
    bool verify_argmax_ = false;
    int32_t* d_verify_tok_ = nullptr;
    int32_t* h_verify_tok_ = nullptr;
    float* h_verify_logits_ = nullptr; // pinned [kMaxVerify][n_vocab_unpadded], allocated on first use
    // verify_speculative_slot, allocated on first use (d_spec_scratch_ zeroed then; the kernels re-arm it)
    void* d_spec_scratch_ = nullptr;
    cuda::SpecVerifyRequest* d_spec_req_ = nullptr;
    cuda::SpecVerifyResult* d_spec_res_ = nullptr;
    cuda::SpecVerifyRequest* h_spec_req_ = nullptr;
    cuda::SpecVerifyResult* h_spec_res_ = nullptr;
    float* h_verify_row_ = nullptr;    // pinned [n_vocab_unpadded]: one row for a fallback verdict
    void verify_launch(int slot, const std::vector<int32_t>& tokens);
    void verify_finish(int slot, int B);
    int verify_base_ = 0;
    int verify_B_ = 0;
    int verify_slot_ = -1;
    // One graph per verify batch size: the verify forward reads positions from d_pos_ and uses the
    // position-derived attention split policy, so nothing in it depends on the host-side position.
    cudaGraphExec_t verify_graphs_[kMaxVerify + 1] = {};
    cudaGraph_t verify_graph_defs_[kMaxVerify + 1] = {};
    bool can_use_cuda_graph_ = true;
    int cur_pos_ = 0;

    // Decode CUDA Graph per KV length bucket; buckets only differ in the attention split count
    struct DecodeGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        float captured_temp = -1.0f;
        int captured_top_k = -1;
        float captured_top_p = -1.0f;
        float captured_min_p = -1.0f;
        bool captured_penalties = false;
        bool valid = false;
    };
    static constexpr int kNumKvBuckets = 5;
    DecodeGraph decode_graphs_[kNumKvBuckets];

    // Multi-sequence state. Slot s owns K/V rows [s * cache_len, (s+1) * cache_len) of every layer cache and the conv
    // slab segment at s * slot_conv_floats_; cur_slot_ redirects single-sequence forwards (prefill_slot_chunk).
    int max_batch_ = 1;
    std::vector<int> slot_pos_;            // positions of slots 1..max_batch-1 (slot 0 is cur_pos_)
    int cur_slot_ = 0;
    size_t slot_conv_floats_ = 0;
    size_t kv_cache_bytes_ = 0;
    size_t kv_row_bytes_ = 0;               // one token of one layer's K (or V) cache
    int fa_max_tok_splits_ = kFaMaxTokSplits;
    int pass_msg_rows_ = kMaxVerify;       // token rows d_pass_ctrl_msg_ holds per message
    bool slot_mode_ = false;               // decode_batch forward: d_slot_ids_ maps rows to slots
    const std::vector<SamplerParams>* batch_samplers_ = nullptr;
    const std::vector<int>* batch_slots_ = nullptr;
    int32_t* d_slot_ids_ = nullptr;        // [max_batch]
    int32_t* d_batch_tokens_out_ = nullptr; // [max_batch]
    int32_t* h_batch_io_ = nullptr;        // pinned [4 * max_batch]: tokens, positions, slots, sampled
    // decode_batch routes: row counts at which the batched GEMM paths take over (kMaxBatch + 1 = never).
    // Measured on the 2080 Ti: cuBLAS FP16 and the SGEMM controllers lose to the per-row kernels at every B <= 32.
    // The grouped tensor-core MoE wins bench-batch at B >= 24 only because its synthetic decode routes very few
    // experts; with real chat traffic (16 / 32 concurrent requests) the expert-deduplicated kernels are faster.
    int slot_cublas_min_b_ = kMaxBatch + 1;
    int slot_moe_grouped_min_b_ = kMaxBatch + 1;
    int slot_pgemm_min_b_ = kMaxBatch + 1;
    int slot_moe_group_ = 4;               // tokens per deduplicated expert entry
    struct SlotScope;
    // prefill_slots_packed forward: row ranges of the batch and the sequence each belongs to (else nullptr).
    struct PackedSegMeta {
        int slot = 0;
        int row_off = 0;
        int n_tokens = 0;
        bool want_last_logits = false;
    };
    const std::vector<PackedSegMeta>* packed_segs_ = nullptr;
    int& slot_pos_ref(int slot) { return slot == 0 ? cur_pos_ : slot_pos_[slot]; }
    void check_slot(int slot) const;
    size_t slot_kv_bytes(const KVState& kv) const;

    // Penalty state, allocated on first use. Slot s owns entries [s * pen_cap_, (s + 1) * pen_cap_) of the
    // id / count arrays (distinct ids in first-seen order); d_pen_params_[0] feeds the B = 1 decode graph.
    int pen_cap_ = 0;
    int32_t* d_pen_ids_ = nullptr;     // [max_batch * pen_cap_]
    int32_t* d_pen_counts_ = nullptr;  // [max_batch * pen_cap_]
    int32_t* d_pen_n_ = nullptr;       // [max_batch]
    float2* d_pen_params_ = nullptr;   // [max_batch] {presence, frequency}
    float2* h_pen_params_ = nullptr;   // pinned staging of d_pen_params_[0]
    std::vector<std::unordered_map<int32_t, int32_t>> pen_index_; // per slot: id -> entry
    std::vector<std::vector<int32_t>> pen_counts_host_;
    std::vector<int32_t> pen_len_;
    void ensure_penalty_buffers();
    // softcap -> penalties -> sample(softcap = 0) for one d_logits_ row. Device n / params (graph) or host values.
    void sample_penalized_row(float* row, const SamplerParams& sp, int slot, bool device_params,
                              int32_t* d_out_token, int32_t* d_pos, bool advance_pos, const uint64_t* d_rng_seed);

    std::vector<void*> allocs_;
    size_t workspace_vram_bytes_ = 0;
    void* alloc_gpu(size_t bytes);

    void build_exec_plan();
    void load_steering_vec(const std::string& path);
    int kv_bucket_for_pos(int pos) const;
    int max_ctx_hint_for_bucket(int bucket) const;
    int max_policy_splits() const; // grid splits of the per-position policy launches

    struct ChunkEmbedOverride {
        int dst_row = 0;
        int n_tokens = 0;
        const float* embeds = nullptr;
    };
    std::vector<ChunkEmbedOverride> chunk_overrides_;
    void forward_batch_impl(const int32_t* tokens, size_t n_tok,
                            const std::vector<EmbedOverride>* overrides,
                            std::vector<float>* all_logits_host,
                            bool only_last_logits);

    void run_forward_internal(int64_t B, int max_ctx_hint, const SamplerParams* decode_sampler,
                              bool compute_logits, bool only_last_logits);
    void tap_final_hidden(const std::vector<const float*>& out_states, int64_t B);
    void run_layer(const ExecStep& st, const float* cur_in, float* cur_out,
                   std::vector<const float*>& blocks,
                   const std::vector<const float*>& bank_states_rev,
                   int64_t B, int max_ctx_hint, const float* pass_msg = nullptr);
    void free_graphs();
    // Calls fn(kv_state, first_pos, n_pos, slot0) for each contiguous slot run of the positions a checkpoint at
    // position L keeps.
    template <typename Fn> void for_each_kept_run(int L, Fn&& fn) const;
    // Paged form: fn(kv_state, first_pos, n_pos, pool_row) per run inside one block of the slot.
    template <typename Fn> void for_each_kept_run_paged(int slot, int L, Fn&& fn) const;

    // Paged K/V state (nullptr when contiguous).
    std::unique_ptr<PagedKVManager> paged_;
    int paged_max_full_blocks_ = 0;        // block table width of full layers (ceil(max_context / 16))
    int paged_swa_ring_ = 0;               // block table width of SWA layers
    int n_full_layers_ = 0, n_swa_layers_ = 0;
    int32_t* d_full_bt_ = nullptr;         // [max_batch][paged_max_full_blocks_]
    int32_t* d_swa_bt_ = nullptr;          // [max_batch][paged_swa_ring_]
    uint8_t** d_full_kv_ptrs_ = nullptr;   // [2][n_full_layers_] pool bases (K then V), copy-on-write kernel
    uint8_t** d_swa_kv_ptrs_ = nullptr;    // [2][n_swa_layers_]
    static constexpr int kTableStages = 4;
    int32_t* h_bt_stage_[kTableStages] = {}; // pinned staging for table uploads, reused once its event completed
    cudaEvent_t bt_stage_ev_[kTableStages] = {};
    int bt_stage_next_ = 0;
    std::vector<CowCopyOp> cow_ops_;
    std::unordered_map<uint64_t, PinnedBytes> paged_conv_; // prefix entry id -> short-conv snapshot
    std::vector<PinnedBytes> paged_conv_spare_;
    std::unordered_map<uint64_t, std::vector<float>> paged_logits_; // prefix entry id -> next-token logits (if kept)
    void init_paged_pools();
    // Maps blocks for [pos, pos + n) of a slot and queues the copy-on-write launches (tables not uploaded yet).
    void paged_prepare(int slot, int pos, int n);
    void paged_upload_tables();
    const int32_t* paged_table(bool is_swa, int slot) const {
        return is_swa ? d_swa_bt_ + static_cast<size_t>(slot) * paged_swa_ring_
                      : d_full_bt_ + static_cast<size_t>(slot) * paged_max_full_blocks_;
    }
    int decode_hint_ = 0; // decode_batch: largest position + 1 (attention plan of the fallback kernel)
};

} // namespace inkling
