#pragma once

#include "gguf.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

enum class ModelFormat {
    MAINLINE_LOOP,  // general.architecture == "inkling2_loop"
    UNSLOTH_LOOP,   // general.architecture == "inkling2" with num_loops > 1
    FLAT_NO_LOOP,   // general.architecture == "inkling2" without loop
};

struct InklingConfig {
    std::string arch_name;
    std::string model_name;
    ModelFormat format = ModelFormat::MAINLINE_LOOP;

    int n_layer_phys = 24;
    int n_layer_logical = 48; // total passes = prelude + n_passes * core + coda
    int core_start = 6;
    int core_end = 18;
    int n_passes = 3;
    int loop_gate_rank = 64;
    bool loop_varying = false;

    int n_embd = 2304;
    int n_head = 24;
    int n_head_kv = 8;
    int head_dim = 128;
    int n_ff = 1152;       // expert intermediate dim
    int n_expert = 128;
    int n_expert_used = 8; // Top-K (runtime overridable)

    int n_vocab = 201024;          // padded
    int n_vocab_unpadded = 200058; // active vocab
    int max_context = 1048576;

    int n_swa = 1024;
    std::vector<bool> is_swa; // length n_layer_phys

    int n_shortconv_l_cache = 4;
    int n_relative = 16;
    int n_relative_extent = 1024;
    int n_log_scale_floor = 8192;
    float f_log_scale_alpha = 0.1f;

    int attn_res_block_size = 6;

    float f_norm_rms_eps = 1e-6f;
    float f_qk_clip = 22.6274166f;
    float f_relative_clip = 8.0f;
    float expert_weights_scale = 8.0f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float f_final_logit_softcapping = 30.0f;

    int eos_token_id = 200006;
    int eot_token_id = 200006;
    int pad_token_id = 199999;

    // Runtime modification options
    void apply_json_override(const std::string& json_str);
    void recompute_logical_layers();
    std::string summary() const;

    static InklingConfig from_gguf(const GGUFFile& gguf);
};

} // namespace inkling
