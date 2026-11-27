#pragma once

#include "draft_provider.hpp"
#include "draft_weights.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "logprobs.hpp"
#include "types.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace inkling {

namespace cuda {
struct DraftCtl;
}

// DSpark block-diffusion draft for Inkling-2 (GGUF architecture "dflash" with markov_w1 / dspark_* tensors).
//
// llama.cpp (06f94e6) has no graph for this variant (no dflare_norm / attn_*_ctx / dspark_fuse /
// dspark_hidden_out), so the forward below is reconstructed from the tensor set and the generic
// DFlash/DSpark design (src/models/dflash.cpp, src/models/dspark.cpp):
//   * target features: inputs of target logical layers `target_layers` (48 == final hidden)
//   * dspark_fuse [4 out, 4 in]: per-output softmax mix of the 4 target features; outputs 0..2 feed the
//     draft layers' context K/V (after blk.l.dflare_norm), output 3 the DSpark head (dspark_norm)
//   * context K = attn_k_ctx -> per-head attn_k_ctx_norm -> RoPE; context V = attn_v_ctx
//   * noise block [anchor, mask x (block_size-1)] through Qwen3-style layers (q/k head norms, RoPE,
//     SwiGLU), non-causal attention over context + block, shared target tok_embd / LM head
//   * markov RNN head (joint_proj -> gate / candidate / output) whose output is mapped back to the hidden
//     size by dspark_hidden_out and added before the LM head
// Variant switches (DSparkOptions) exist because these choices are inferred, not specified.
struct DSparkOptions {
    int fuse_mode = 0;        // 0: softmax over target layers (dim -1), 1: softmax over dim 0, 2: raw linear
    bool norm_features = false; // RMS-normalize each target feature before fusing
    bool embed_norm = true;   // apply the target tok_norm to the anchor embedding (2x acceptance in dspark-eval)
    int markov_mode = 1;      // 0: off, 1: hidden_out added to the final hidden (pre LM head)
    int joint_extra = 1;      // 4th joint input: 0 = dspark feature (fused[3] normed), 1 = anchor embedding, 2 = zeros
    bool joint_swap = false;  // put the extra vector before the slot hidden in the joint input
    int markov_hidden = 0;    // slot hidden for the head: 0 = after output_norm, 1 = pre-norm residual (norm after adding)
    int rescore_k = 0;        // >0: score the Markov bias only on the top-K tokens of the base logits (approximate:
                              // ~90% of the exact acceptance at D >= 2); 0 = exact full-vocab head per slot
    bool lowrank = true;      // rescore_k == 0: per slot only P . markov (P = LM . W_ho, 201k x 256 Q8_0, 51 MB)
                              // instead of the 463 MB LM head; same full-vocab logits up to quantization
    int max_draft = 3;        // drafted tokens per block (<= block_size - 1)
    int rope_mode = 0;        // 0: NEOX (rotate half), 1: GPT-J interleaved pairs, 2: no RoPE
    int block_rows = 0;       // rows of the noise block: 0 = block_size (as trained), else max_draft + 1
    bool use_graph = true;    // CUDA Graphs for draft() and small inject()
    bool adaptive = true;     // verify only the confident prefix; fall back to plain decode when drafting loses
    float conf_threshold = 0.45f; // keep slot i while prod_{j<=i} conf_j >= threshold
    int probe_interval = 8;   // plain-decode steps between drafting probes while drafting is not paying off; 0 never
                              // falls back (SpecGate: decided from acceptance counts, never from wall-clock time)
};

struct DSparkStats {
    int64_t steps = 0;        // drafting steps (one verify each)
    int64_t decode_steps = 0; // plain decode steps (adaptive fallback / no confident draft)
    int64_t drafted = 0;      // verified draft tokens
    int64_t accepted = 0;
    int64_t tokens = 0;       // tokens emitted
    int64_t draft_calls = 0;  // draft() calls (drafting steps, including ones that verified nothing)
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double decode_ms = 0.0;
};

class DSparkDraft : public DraftModel {
public:
    DSparkDraft(const std::string& path, InklingEngine& target, const DSparkOptions& opts = {});
    ~DSparkDraft() override;
    DSparkDraft(const DSparkDraft&) = delete;
    DSparkDraft& operator=(const DSparkDraft&) = delete;

    int block_size() const { return block_size_; }
    const std::vector<int>& target_layers() const { return target_layers_; }
    std::string summary() const override;
    int max_draft() const override { return opts_.max_draft; }
    bool adaptive() const override { return opts_.adaptive; }
    float conf_threshold() const override { return opts_.conf_threshold; }
    int probe_interval() const override { return opts_.probe_interval; }

    // Inject the target's features of rows [row0, row0 + n) of its last forward (positions pos0..pos0+n-1)
    // into the draft's context K/V cache.
    void inject(int pos0, int row0, int n) override;

    // Draft opts.max_draft tokens following `anchor` at position `anchor_pos` (context = positions < anchor_pos
    // must have been injected). sp == nullptr or temperature <= 0: greedy.
    const DraftBlock& draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp = nullptr,
                                  uint64_t seed = 0) override;
    std::vector<int32_t> draft(int32_t anchor, int anchor_pos) { return draft_block(anchor, anchor_pos).tokens; }

    void set_options(const DSparkOptions& o);
    // Context K/V of positions [0, L) and the extra feature, for engine prefix checkpoints. Drafting only writes
    // positions >= its anchor, so [0, L) stays valid after decoding past L; the extra feature does not, so a later
    // capture passes the one saved by extra_feature() at L.
    void capture_context(int L, PinnedBytes& out, const std::vector<float>* extra = nullptr) override;
    std::vector<float> extra_feature() override;
    void restore_context(int L, const PinnedBytes& in) override;
    // Zeroes the extra feature (joint_extra == 0): a request that restores its whole prompt injects nothing, so the
    // value left by an earlier request must not reach its first draft.
    void clear_extra() override;
    const DSparkOptions& options() const { return opts_; }

private:
    struct Layer {
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* dflare_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* k_ctx_norm = nullptr;
        PackedWeight wqkv, wo, wkv_ctx, w_gate_up, w_down; // stacked [q|k|v], [k_ctx|v_ctx], [gate|up]
        bool is_swa = false;
        half* k_cache = nullptr;
        half* v_cache = nullptr;
    };

    InklingEngine& tgt_;
    DSparkOptions opts_;
    cudaStream_t stream_ = nullptr;
    DraftArena arena_;
    void* alloc(size_t bytes) { return arena_.alloc(bytes); }

    int n_layer_ = 3, n_embd_ = 2304, n_head_ = 24, n_head_kv_ = 8, head_dim_ = 128, n_ff_ = 9216;
    int block_size_ = 8, n_swa_ = 1024, markov_rank_ = 256, cache_len_ = 0;
    float eps_ = 1e-6f, rope_base_ = 1e6f, softcap_ = 30.0f;
    std::vector<int> target_layers_;
    std::vector<int> feature_steps_; // engine step index whose output is each target feature
    bool owns_tap_ = false;          // this draft turned the engine's final-hidden tap on
    bool uses_final_hidden(int k) const;

    float fuse_[16] = {};
    float* d_fuse_w_ = nullptr;     // [4 out][4 in] effective mixing weights
    float* mask_embd_ = nullptr;
    float* dspark_norm_ = nullptr;
    float* output_norm_ = nullptr;
    float* hidden_out_b_ = nullptr;
    float* joint_b_ = nullptr;
    half* hidden_out_w_ = nullptr;  // [n_embd, R]
    half* joint_w_ = nullptr;       // [3R, 2*n_embd + 2R]
    half* markov_w1_ = nullptr;     // [n_vocab, R]
    PackedWeight lm_ho_;            // P = LM . W_ho, SoA Q8_0 [n_vocab][R]
    float* lm_hb_ = nullptr;        // c = LM . b_ho [n_vocab]
    float* d_plog_ = nullptr;       // [n_vocab] P . markov of one slot
    block_q8_1* d_m_q8_ = nullptr;  // [R / 32]
    void build_lowrank_head(const GGUFFile& g);
    std::vector<Layer> layers_;

    // workspaces
    static constexpr int kCand = 64; // candidates per slot for q / confidence
    int max_rows_ = 512;
    float* d_feat_ = nullptr;       // [4][max_rows][n_embd] fused features
    float* d_x_ = nullptr;          // [B][n_embd]
    float* d_h_ = nullptr;
    block_q8_1* d_hq_ = nullptr;
    float* d_qkv_ = nullptr;        // [max_rows][q_dim + 2*kv_dim]
    float* d_q_ = nullptr;
    float* d_attn_ = nullptr;
    block_q8_1* d_attn_q8_ = nullptr;
    float* d_attn_part_ = nullptr;   // [block][n_head][kDraftAttnSplits][head_dim] split partials
    float2* d_attn_meta_ = nullptr;  // [block][n_head][kDraftAttnSplits] (max, sum)
    float* d_o_ = nullptr;
    float* d_gu_ = nullptr;         // [B][2*n_ff]
    block_q8_1* d_act_q8_ = nullptr;
    float* d_logits_ = nullptr;     // [block][n_vocab]
    float* d_scratch_ = nullptr;
    cuda::DraftCtl* d_ctl_ = nullptr;     // draft inputs (anchor token at offset 0)
    cuda::DraftCtl* d_inj_ctl_ = nullptr; // inject position
    int32_t* d_argmax_ = nullptr;   // [block] drafted tokens
    float* d_state_ = nullptr;      // markov RNN [R]
    float* d_extra_ = nullptr;      // [n_embd] 4th joint input
    float* d_hid_ = nullptr;        // [n_embd]
    block_q8_1* d_hid_q8_ = nullptr;
    float* d_cand_v_ = nullptr;     // [block][128*4] stage-1 candidates
    int32_t* d_cand_i_ = nullptr;
    float* d_top_v_ = nullptr;      // [block][64]
    int32_t* d_top_i_ = nullptr;
    // results, contiguous so one D2H copy returns them: [tok block][conf block][ids block*K][q block*K]
    void* d_out_ = nullptr;
    void* h_out_ = nullptr;         // pinned mirror
    DraftBlock result_;

    cudaGraphExec_t draft_graphs_[8] = {};
    // inject(n) after a verify of n = 1 + d <= kMaxVerify rows; larger n (prefill chunks) run eagerly.
    cudaGraphExec_t inject_graphs_[InklingEngine::kMaxVerify + 1] = {};

    void load(const GGUFFile& g);
    void upload_fuse();
    void free_graphs();
    void run_layers(int B, int D);
    void draft_body(int D);
    void inject_body(int row0, int n);
    int32_t* out_tok() const { return reinterpret_cast<int32_t*>(d_out_); }
    float* out_conf() const { return reinterpret_cast<float*>(d_out_) + block_size_; }
    int32_t* out_ids() const { return reinterpret_cast<int32_t*>(d_out_) + 2 * block_size_; }
    float* out_q() const { return reinterpret_cast<float*>(d_out_) + 2 * block_size_ + block_size_ * kCand; }
    size_t out_bytes() const { return static_cast<size_t>(2 * block_size_ + 2 * block_size_ * kCand) * 4; }
};

// Speculative generation after prefill (with the draft context injected by the engine's chunk callback):
// emits first_tok, then tokens from draft/verify steps until emit() returns false, max_new tokens were emitted
// or the context is full. temperature <= 0 is greedy and matches decode_step token for token; temperature > 0
// uses exact speculative rejection sampling against the target distribution (sampling.hpp).
DSparkStats speculative_generate(InklingEngine& engine, DraftProvider& provider, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const std::function<bool(int32_t)>& emit);
DSparkStats speculative_generate(InklingEngine& engine, DraftModel& draft, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const std::function<bool(int32_t)>& emit);

// Host row processing for speculative_generate (implemented by the server around its TokenPolicy, so this header
// stays free of openai_api.hpp). Rows are clean softcapped target rows; the policy owns the penalties then.
class SpecRowPolicy {
public:
    virtual ~SpecRowPolicy() = default;
    // The plain decode loop's choice for one row: gpu_tok is what the GPU sampler picked from the unprocessed row.
    // May modify the row exactly as that loop does (logprobs are read from it afterwards); commits the token.
    virtual int32_t pick(std::vector<float>& row, int32_t gpu_tok, uint64_t seed) = 0;
    // Processes the row in place without committing; returns the ids sampling is restricted to (nullptr: all).
    virtual const std::vector<int32_t>* prepare(float* row, int n_vocab) = 0;
    virtual void commit(int32_t t) = 0;
};

struct SpecOptions {
    SpecRowPolicy* policy = nullptr;          // its penalties replace sp's (sp's are ignored)
    // Without a policy, sp's presence / frequency penalties are applied to the host rows of every verify block
    // and recorded on the engine's slot 0 for the plain decode fallback; is_special ids are never counted.
    std::function<bool(int32_t)> is_special;
    int top_logprobs = -1;                    // >= 0: compute a TokenLogprob for every emitted token
    const TokenLogprob* first_lp = nullptr;   // passed along with first_tok
    // Never fall back to plain decode (DSparkOptions::probe_interval 0 for this sequence only). The fallback is a
    // function of the token history alone (SpecGate), so this is not needed for reproducibility; it only pins the
    // drafting schedule. The confidence cut of the drafted prefix stays.
    bool timing_independent = false;
};

// Every token is emitted with its logprob (nullptr unless opts.top_logprobs >= 0). Without a policy, penalties or
// logprobs this is the overload above, bit for bit. With them, every verified row goes to the host and is
// processed exactly as the plain decode loop processes its row (server_generator.cpp Generator::decode_plain), so
// greedy output still matches the plain loop token for token and sampling stays exact rejection sampling against the
// processed target distribution.
DSparkStats speculative_generate(InklingEngine& engine, DraftProvider& provider, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const SpecOptions& opts,
                                 const std::function<bool(int32_t, const TokenLogprob*)>& emit);
DSparkStats speculative_generate(InklingEngine& engine, DraftModel& draft, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const SpecOptions& opts,
                                 const std::function<bool(int32_t, const TokenLogprob*)>& emit);

// Adaptive fallback of SpecSession: whether drafting pays for itself, judged from what each drafting step emitted
// against its modelled cost (step_cost), never from wall-clock time, so the decision (and with temperature > 0 the
// token stream) is the same on every run. Wall-clock rates jittered into needless fallbacks (Step 9B: EN content,
// and seeded requests had to switch the fallback off). EWMAs of tokens and cost per drafting step; once kProbeSteps
// drafting steps have passed and tokens < kMargin * cost, drafting stops for probe_interval plain steps, after which
// the EWMAs restart from the next drafting step.
class SpecGate {
public:
    static constexpr int kProbeSteps = 6;
    static constexpr double kDecay = 0.85;  // half-life ~4.3 drafting steps
    static constexpr double kMargin = 0.90;

    // Step cost relative to a plain decode step (1.0): (verify T(d_eff + 1) + T_draft) / T(1) of Step 3's timing
    // (tb_step3.json, RTX 2080 Ti: d = 3 measures 1.94, d = 7 2.58). d_eff == 0 is a drafting call that verified
    // nothing (draft + plain decode).
    static double step_cost(int d_eff) { return d_eff <= 0 ? 1.26 : 1.38 + 0.19 * static_cast<double>(d_eff); }

    // Called at the start of a step that could draft; false: decode plainly this step (counts the wait down).
    bool may_draft();
    // A drafting step that verified d_eff drafts and accepted n of them (d_eff == 0: plain decode after drafting),
    // then arms the wait when the EWMAs show drafting losing. probe_interval 0 never waits.
    void record(int d_eff, int n, int probe_interval);

    bool waiting() const { return off_left_ > 0; }
    double ew_tokens() const { return ew_tok_; }
    double ew_cost() const { return ew_cost_; }

private:
    double ew_tok_ = 0.0, ew_cost_ = 0.0;
    int gate_n_ = 0;
    int off_left_ = 0;             // plain-decode steps left before the next drafting probe
    int probe_left_ = kProbeSteps; // drafting steps before the gate may switch drafting off
};

// One sequence's speculative decoding, one step at a time: the body of speculative_generate, so a continuous
// batching scheduler can run it on one slot while that slot decodes alone and fall back to batched decode when
// others join. Holds the adaptive gate, the RNG / seed schedule and the host penalty counts of the sequence.
// The provider must have observed the slot's positions [0, slot_pos) when step() runs.
class SpecSession {
public:
    SpecSession(InklingEngine& engine, DraftProvider& provider, int slot, const SamplerParams& sp, const SpecOptions& opts);
    // Drafts with the model through a ModelProvider the session owns.
    SpecSession(InklingEngine& engine, DraftModel& draft, int slot, const SamplerParams& sp, const SpecOptions& opts);

    // Counts a token the sequence emitted for the penalties (engine slot counts and host counts) or commits it to
    // the policy's state. Every committed token goes through here exactly once, including ones emitted by a
    // batched decode outside step(); policy requests that picked the token through TokenPolicy skip it.
    void commit(int32_t t);

    // One draft + verify (or plain decode) step from `anchor`, the last emitted and committed token, which the
    // slot has not consumed yet. Emits 1 .. 1 + max_draft tokens through put (false stops emission) and leaves the
    // last one in anchor. remaining: tokens the sequence may still emit. go turns false when put stopped emission
    // or the context is full. Returns false (nothing ran) when the paged K/V pool cannot take even one row.
    bool step(int32_t& anchor, int remaining, const std::function<bool(int32_t, const TokenLogprob*)>& put, bool& go);

    const DSparkStats& stats() const { return st_; }
    int slot() const { return slot_; }

private:
    // provider: the one to use; nullptr uses owned.
    SpecSession(InklingEngine& engine, std::unique_ptr<DraftProvider> owned, DraftProvider* provider, int slot,
                const SamplerParams& sp, const SpecOptions& opts);

    InklingEngine& eng_;
    std::unique_ptr<DraftProvider> owned_; // set by the DraftModel constructor; declared before provider_
    DraftProvider& provider_;
    int slot_;
    SamplerParams sp_, dec_sp_;
    SpecOptions opts_;
    DSparkStats st_;
    bool greedy_ = true, pen_ = false, want_lp_ = false, host_rows_ = false;
    int nv_ = 0;
    std::mt19937_64 rng_;
    SpecGate gate_;
    int64_t step_ = 0;
    std::vector<int32_t> pen_counts_, pen_ids_;
    std::vector<float> logits_, work_, scratch_;
    std::vector<int32_t> out_tok_;
    std::vector<TokenLogprob> out_lp_;
    DraftBlock prop_; // reused across steps so proposing does not allocate once its capacity is reached
    int32_t decode_row(int32_t anchor, const SamplerParams& s, std::vector<float>* row);
};

} // namespace inkling
