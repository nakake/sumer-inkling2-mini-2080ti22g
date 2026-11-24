#pragma once

#include "config.hpp"
#include "gguf.hpp"
#include "types.hpp"
#include <memory>
#include <vector>

namespace inkling {

enum class ScalarDType {
    F32,
    F16,
};

struct LoadOptions {
    bool repack_soa = true;
    ScalarDType ctrl_dtype = ScalarDType::F32;   // F32 for exact parity, F16 for max speed
    ScalarDType router_dtype = ScalarDType::F32; // F32 for exact parity, F16 for max speed
};

struct LayerWeights {
    bool is_swa = true;
    bool has_attn_res_query = false;

    // Input norms [n_embd] (F32)
    float* attn_norm = nullptr;       // SWA
    float* attn_q_inp_norm = nullptr; // Full
    float* attn_k_inp_norm = nullptr; // Full
    float* attn_v_inp_norm = nullptr; // Full

    // Attention projections
    // Stacked [Q, Rel, Gate] when compatible, or [Q, Rel, Gate, K, V] on non-looped SWA layers
    PackedWeight attn_qrgkv; // non-looped SWA optional all-in-one (Q+Rel+Gate+K+V)
    PackedWeight attn_qrg;   // stacked Q + Rel + Gate
    PackedWeight wq;         // fallback if not stacked
    PackedWeight wrel;
    PackedWeight wgate;
    PackedWeight wk;
    PackedWeight wv;
    PackedWeight wo;

    PackedWeight attn_sink_proj;     // [n_embd, n_head]
    PackedWeight attn_k_conv_proj;   // Full only: [n_embd, n_conv * n_head_kv]
    PackedWeight attn_v_conv_proj;   // Full only: [n_embd, n_conv * n_head_kv]

    // Short convolutions & clips & relative bias (F32)
    float* attn_k_conv = nullptr;    // [n_conv, n_head_kv * head_dim]
    float* attn_v_conv = nullptr;    // [n_conv, n_head_kv * head_dim]
    float* attn_post_conv = nullptr; // [n_conv, n_embd]
    float* ffn_post_conv = nullptr;  // [n_conv, n_embd]

    float* attn_q_clip = nullptr;    // [head_dim, n_head]
    float* attn_rel_clip = nullptr;  // [n_relative, n_head]
    float* attn_rel_bias = nullptr;  // [n_relative, n_extent]

    // Depth attention residual queries (F32)
    float* attn_res_query = nullptr; // [n_embd, is_swa ? 1 : 3]
    float* ffn_res_query = nullptr;  // [n_embd]

    // MoE
    float* ffn_norm = nullptr;          // [n_embd] F32
    PackedWeight ffn_gate_inp;          // [n_embd, n_expert] (F32 or F16)
    float* ffn_exp_probs_b = nullptr;   // [n_expert] F32 (optional)
    PackedWeight ffn_gate_up_exps;      // [n_embd, 2*n_ff, n_expert]
    PackedWeight ffn_down_exps;         // [n_ff, n_embd, n_expert]
    // Fallback if separate gate/up in a custom GGUF of mixed types
    PackedWeight ffn_gate_exps;
    PackedWeight ffn_up_exps;

    // Loop controller (allocated only for core_start <= il < core_end when n_passes > 1)
    bool has_loop_ctrl = false;
    float* loop_msg_query = nullptr; // [n_embd, 4] F32 (Q, K, V, FFN)
    // 4 controllers: 0=Q, 1=K, 2=V, 3=FFN
    // Each down is [2*n_embd, gate_rank], gain_forget is [gate_rank, 2*n_embd] (gain rows then forget rows)
    void* ctrl_down[4] = {};
    void* ctrl_gain_forget[4] = {};
    ScalarDType ctrl_dtype = ScalarDType::F32;
};

struct InklingWeights {
    InklingConfig cfg;
    LoadOptions opts;

    // Raw embedding kept in native quant (e.g. Q8_0) for O(1) lookup without dequantizing 500MB
    PackedWeight tok_embd;
    float* tok_norm = nullptr;         // [n_embd] F32

    float* output_res_query = nullptr; // [n_embd] F32
    float* output_norm = nullptr;      // [n_embd] F32
    PackedWeight output;               // [n_embd, n_vocab] (LM Head)

    std::vector<LayerWeights> layers;

    // Core layers' loop_msg_query stacked as [n_core, 4, n_embd] (n_passes > 1): every pass > 0 attends the
    // same bank, so all n_core * 4 messages of a pass come from one launch.
    float* core_msg_query = nullptr;

    // Single arena or list of GPU allocations for clean RAII cleanup
    std::vector<void*> gpu_allocs;
    size_t total_vram_bytes = 0;

    ~InklingWeights();
    InklingWeights() = default;
    InklingWeights(const InklingWeights&) = delete;
    InklingWeights& operator=(const InklingWeights&) = delete;
    InklingWeights(InklingWeights&&) noexcept;
    InklingWeights& operator=(InklingWeights&&) noexcept;

    static InklingWeights load_from_gguf(const GGUFFile& gguf, const InklingConfig& cfg, const LoadOptions& opts);
};

} // namespace inkling
