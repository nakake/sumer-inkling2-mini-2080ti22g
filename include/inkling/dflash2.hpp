#pragma once

#include "draft_provider.hpp"
#include "draft_weights.hpp"
#include "dspark.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

namespace cuda {
struct DraftCtl;
}

// DFlash2-only switches (DSparkOptions carries the options shared with DSpark).
struct DFlash2Options {
    // Shortlist the top-K candidates with an SoA_NVFP4 copy of the target LM head (quantized from the SoA_Q8_0 head on
    // the GPU at load, ~250 MiB), then rescore the K candidates of each slot with the exact Q8_0 rows. The full-vocab
    // pass reads about half the bytes; the unary logits stay those of the Q8_0 head.
    // Tri-state: -1 = auto (enabled when max_draft <= 4, where NVFP4 beats Q8_0 on Turing; at D > 4 full Q8_0 is
    // faster and avoids the shadow VRAM), 0 = off, 1 = force on. Still skipped with a warning when the head is not
    // SoA_Q8_0 with K % 64 == 0 or free VRAM is insufficient.
    int lm_nvfp4 = -1;
};

// load_draft_model (draft_provider.hpp) with the DFlash2-only switches; a DSpark draft ignores d2.
std::unique_ptr<DraftModel> load_draft_model(const std::string& path, InklingEngine& target, const DSparkOptions& opts,
                                             const DFlash2Options& d2, bool max_draft_explicit = false);

// DFlash2 block-diffusion draft for Inkling-2 (GGUF architecture "dflash2", tools/hf_to_inkling_gguf.py --arch
// dflash2; HF incoai/Inkling-2-Mini-DFlash2 with the z-lab/dflash DFlash2DraftModel forward):
//   * context: ctx = hidden_norm(fc(cat[f_l for l in target_layer_ids])) per committed position (48 == the target's
//     final hidden, as for DSpark); per layer K = RoPE(k_norm(k_proj(ctx))), V = v_proj(ctx) at the position.
//     The layer's own q/k/v projection is reused; no input norm or conv on the context path.
//   * noise block [anchor, mask x (block_size - 1)], embedded with the target tok_embd + tok_norm (embed_norm: without
//     it nothing is accepted), through 5 Qwen3-style layers:
//       h = conv_a.prepare(attn_norm(x)); x += conv_a.finish(o_proj(attn(h | ctx)))
//       h = conv_m.prepare(ffn_norm(x));  x += conv_m.finish(down(silu(gate(h)) * up(h)))
//     GroupedDynamicCausalConv (kernel 2, groups of conv_group_size channels, no activation): each stage adds the
//     base kernel and a per-row dynamic kernel projected from its prepare input; tap 1 is the previous block row.
//   * attention: non-causal over the block rows, plus the context positions within the sliding window of each
//     row (|q - k| < sliding_window); every layer is SWA, so the context K/V live in a ring of ring_len_ slots.
//   * output_norm -> target LM head over rows 1..D, then the CandidateSelector (after_correction): unary = top-16 raw
//     logits; walking anchor -> slot 1..D, score = softcap * tanh((unary + sum_r pred[prev]_r * Hproj(h)_r *
//     succ[cand]_r) / softcap), the token is the argmax (or a sample) of the 16 scores and conf its softmax mass.
class DFlash2Draft : public DraftModel {
public:
    static constexpr int kDefaultMaxDraft = 7; // Step 8: ad7@0.45 (adaptive cut, threshold 0.45)

    // Of opts only max_draft, use_graph, adaptive, conf_threshold and probe_interval apply (the rest are DSpark
    // variant switches).
    DFlash2Draft(const std::string& path, InklingEngine& target, const DSparkOptions& opts = {},
                 const DFlash2Options& d2 = {});
    ~DFlash2Draft() override;
    DFlash2Draft(const DFlash2Draft&) = delete;
    DFlash2Draft& operator=(const DFlash2Draft&) = delete;

    int block_size() const { return block_size_; }
    const std::vector<int>& target_layers() const { return target_layers_; }
    std::string summary() const override;
    int max_draft() const override { return opts_.max_draft; }
    bool adaptive() const override { return opts_.adaptive; }
    float conf_threshold() const override { return opts_.conf_threshold; }
    int probe_interval() const override { return opts_.probe_interval; }
    const DSparkOptions& options() const { return opts_; }
    // Whether the NVFP4 shortlist head is in use (DFlash2Options::lm_nvfp4 and the load-time checks passed).
    bool lm_nvfp4() const { return lm_nvfp4_; }
    void set_options(const DSparkOptions& o);

    void inject(int pos0, int row0, int n) override;
    const DraftBlock& draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp = nullptr,
                                  uint64_t seed = 0) override;

    // Checkpoint layout: per layer, K then V of the last min(L, sliding_window) positions before L (all a draft at
    // an anchor >= L reads), oldest first, [n][n_head_kv][head_dim] F16 each. No extra feature.
    void capture_context(int L, PinnedBytes& out, const std::vector<float>* extra = nullptr) override;
    std::vector<float> extra_feature() override { return {}; }
    void restore_context(int L, const PinnedBytes& in) override;
    bool context_intact(int L, int max_written_pos = -1) const override;

    // Ring geometry (power of two, >= sliding window + block): exposed for tests.
    int ring_len() const { return ring_len_; }
    int sliding_window() const { return n_swa_; }

private:
    struct Layer {
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        PackedWeight wqkv, wkv, wo, w_gate_up, w_down; // wkv: the [k|v] rows of wqkv (context path)
        PackedWeight attn_kp, mlp_kp;                  // conv kernel projections [2 * 2 * G][n_embd]
        float* attn_base = nullptr;                    // [stage][tap][n_embd]
        float* mlp_base = nullptr;
        half* k_cache = nullptr;                       // [ring_len][n_head_kv][head_dim]
        half* v_cache = nullptr;
    };

    InklingEngine& tgt_;
    DSparkOptions opts_;
    cudaStream_t stream_ = nullptr;
    DraftArena arena_;

    int n_layer_ = 5, n_embd_ = 2304, n_head_ = 32, n_head_kv_ = 8, head_dim_ = 128, n_ff_ = 6912;
    int block_size_ = 8, n_swa_ = 2048, mask_token_ = 0, conv_group_ = 16, n_cand_ = 16, sel_rank_ = 256;
    int valid_vocab_ = 0;
    float eps_ = 1e-6f, rope_base_ = 1e4f, softcap_ = 30.0f;
    // Smallest power of two holding the window and a block: the draft block's rows land on slots of positions
    // past the window, never on context a draft reads. 4096 for sliding_window 2048.
    int ring_len_ = 0, ring_mask_ = 0;
    // ring_pos_[s]: the position whose committed context slot s holds, -1 when a draft block (or nothing) wrote it.
    std::vector<int> ring_pos_;
    std::vector<int> target_layers_;
    std::vector<int> feature_steps_;
    bool owns_tap_ = false;
    bool uses_final_hidden(int k) const { return target_layers_[k] == tgt_.config().n_layer_logical; }

    PackedWeight fc_, hidden_proj_;
    // SoA_NVFP4 copy of rows [0, valid_vocab_ rounded up to even) of the target LM head: top-K never reads the
    // padding rows past valid_vocab_.
    PackedWeight lm_shadow_;
    bool lm_nvfp4_ = false;
    float* hidden_norm_ = nullptr;
    float* output_norm_ = nullptr;
    half* pred_cb_ = nullptr; // [n_vocab][rank]
    half* succ_cb_ = nullptr;
    float* mask_embd_ = nullptr; // tok_norm(tok_embd[mask_token_id]), computed at load
    std::vector<Layer> layers_;

    // workspaces
    int max_rows_ = 512;
    block_q8_1* d_feat_q8_ = nullptr; // [max_rows][4 * n_embd / 32]
    float* d_x_ = nullptr;            // [max_rows][n_embd] context projection / block residual
    float* d_h_ = nullptr;            // [max_rows][n_embd] normed
    block_q8_1* d_hq_ = nullptr;
    float* d_hc_ = nullptr;           // [block][n_embd] conv output
    block_q8_1* d_hcq_ = nullptr;
    float* d_dyn_a_ = nullptr;        // [block][2 * 2 * G]
    float* d_dyn_m_ = nullptr;
    float* d_qkv_ = nullptr;          // [max(max_rows * 2 * kv_dim, block * (q_dim + 2 * kv_dim))]
    float* d_q_ = nullptr;
    float* d_attn_ = nullptr;
    block_q8_1* d_attn_q8_ = nullptr;
    float* d_attn_part_ = nullptr;
    float2* d_attn_meta_ = nullptr;
    float* d_o_ = nullptr;
    float* d_gu_ = nullptr;
    block_q8_1* d_act_q8_ = nullptr;
    float* d_logits_ = nullptr;       // [block][n_vocab]
    float* d_hp_ = nullptr;           // [block][rank] selector hidden projection
    float* d_cand_v_ = nullptr;       // [block][kTopk16Seg * 16]
    int32_t* d_cand_i_ = nullptr;
    float* d_top_v_ = nullptr;        // [block][n_cand]
    int32_t* d_top_i_ = nullptr;
    float* d_scores_ = nullptr;       // [n_cand]
    cuda::DraftCtl* d_ctl_ = nullptr;
    cuda::DraftCtl* d_inj_ctl_ = nullptr;
    int32_t* d_mask_tok_ = nullptr;
    // results, one D2H copy: [tok block][conf block][ids block*n_cand][q block*n_cand]
    void* d_out_ = nullptr;
    void* h_out_ = nullptr;
    DraftBlock result_;

    cudaGraphExec_t draft_graphs_[8] = {};
    // inject(n) after a verify of n = 1 + d <= kMaxVerify rows; larger n (prefill chunks) run eagerly.
    cudaGraphExec_t inject_graphs_[InklingEngine::kMaxVerify + 1] = {};

    void load(const GGUFFile& g, const DFlash2Options& d2);
    void build_lm_shadow();
    void free_graphs();
    void run_layers();
    void draft_body(int D);
    void inject_body(int row0, int n);
    void mark_written(int pos0, int n, bool context);
    int32_t* out_tok() const { return reinterpret_cast<int32_t*>(d_out_); }
    float* out_conf() const { return reinterpret_cast<float*>(d_out_) + block_size_; }
    int32_t* out_ids() const { return reinterpret_cast<int32_t*>(d_out_) + 2 * block_size_; }
    float* out_q() const { return reinterpret_cast<float*>(d_out_) + 2 * block_size_ + block_size_ * n_cand_; }
    size_t out_bytes() const { return static_cast<size_t>(2 * block_size_ + 2 * block_size_ * n_cand_) * 4; }
};

} // namespace inkling
