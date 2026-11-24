#include "inkling/config.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace inkling {

void InklingConfig::recompute_logical_layers() {
    if (n_passes <= 1) {
        n_layer_logical = n_layer_phys;
    } else {
        n_layer_logical = n_layer_phys + (n_passes - 1) * (core_end - core_start);
    }
}

InklingConfig InklingConfig::from_gguf(const GGUFFile& gguf) {
    InklingConfig cfg;
    cfg.arch_name = gguf.get_str("general.architecture");
    cfg.model_name = gguf.get_str("general.name", "Inkling-2");

    if (cfg.arch_name != "inkling2_loop" && cfg.arch_name != "inkling2") {
        throw std::runtime_error("Unsupported architecture (expected inkling2 or inkling2_loop): " + cfg.arch_name);
    }

    auto arch_i64 = [&](const std::string& suf, int64_t def = 0) {
        auto v = gguf.get_arch_kv(cfg.arch_name, suf);
        return v ? v->as_i64(def) : def;
    };
    auto arch_f64 = [&](const std::string& suf, double def = 0.0) {
        auto v = gguf.get_arch_kv(cfg.arch_name, suf);
        return v ? v->as_f64(def) : def;
    };
    auto arch_bool = [&](const std::string& suf, bool def = false) {
        auto v = gguf.get_arch_kv(cfg.arch_name, suf);
        return v ? v->as_bool(def) : def;
    };

    cfg.n_embd = static_cast<int>(arch_i64("embedding_length", 2304));
    cfg.n_ff = static_cast<int>(arch_i64("expert_feed_forward_length", arch_i64("feed_forward_length", 1152)));
    cfg.n_expert = static_cast<int>(arch_i64("expert_count", 128));
    cfg.n_expert_used = static_cast<int>(arch_i64("expert_used_count", 8));
    cfg.n_vocab = static_cast<int>(arch_i64("vocab_size", 201024));
    cfg.n_vocab_unpadded = static_cast<int>(arch_i64("vocab_size_unpadded", cfg.n_vocab));
    cfg.max_context = static_cast<int>(arch_i64("context_length", 1048576));

    auto hc = gguf.get_arch_kv(cfg.arch_name, "attention.head_count");
    if (hc) {
        auto arr = hc->as_i64_arr();
        cfg.n_head = arr.empty() ? static_cast<int>(hc->as_i64(24)) : static_cast<int>(arr[0]);
    }
    auto hckv = gguf.get_arch_kv(cfg.arch_name, "attention.head_count_kv");
    if (hckv) {
        auto arr = hckv->as_i64_arr();
        cfg.n_head_kv = arr.empty() ? static_cast<int>(hckv->as_i64(8)) : static_cast<int>(arr[0]);
    }
    cfg.head_dim = static_cast<int>(arch_i64("attention.key_length", 128));

    cfg.n_swa = static_cast<int>(arch_i64("attention.sliding_window", 1024));
    cfg.n_shortconv_l_cache = static_cast<int>(arch_i64("shortconv.l_cache", 4));
    cfg.n_relative = static_cast<int>(arch_i64("attention.relative_length", 16));
    cfg.n_relative_extent = static_cast<int>(arch_i64("attention.relative_extent", 1024));
    cfg.n_log_scale_floor = static_cast<int>(arch_i64("attention.log_scale_floor", 8192));
    cfg.f_log_scale_alpha = static_cast<float>(arch_f64("attention.log_scale_alpha", 0.1));
    cfg.attn_res_block_size = static_cast<int>(arch_i64("attn_res.block_size", 6));

    cfg.f_norm_rms_eps = static_cast<float>(arch_f64("attention.layer_norm_rms_epsilon", 1e-6));
    cfg.f_qk_clip = static_cast<float>(arch_f64("attention.qk_clip", 22.6274166));
    cfg.f_relative_clip = static_cast<float>(arch_f64("attention.relative_clip", 8.0));
    cfg.expert_weights_scale = static_cast<float>(arch_f64("expert_weights_scale", 8.0));
    cfg.situ_beta = static_cast<float>(arch_f64("activation.situ_beta", 4.0));
    cfg.situ_linear_beta = static_cast<float>(arch_f64("activation.situ_linear_beta", 25.0));
    cfg.f_final_logit_softcapping = static_cast<float>(arch_f64("final_logit_softcapping", 30.0));

    int block_count = static_cast<int>(arch_i64("block_count", 24));

    if (cfg.arch_name == "inkling2_loop") {
        cfg.format = ModelFormat::MAINLINE_LOOP;
        cfg.n_layer_phys = block_count;
        cfg.core_start = static_cast<int>(arch_i64("loop.start", 6));
        cfg.core_end = static_cast<int>(arch_i64("loop.end", 18));
        cfg.n_passes = static_cast<int>(arch_i64("loop.count", 3));
        cfg.loop_gate_rank = static_cast<int>(arch_i64("loop.gate_rank", 64));
        cfg.loop_varying = arch_bool("loop.varying", false);
    } else {
        int num_loops = static_cast<int>(arch_i64("num_loops", 1));
        if (num_loops > 1 || gguf.has_arch_kv(cfg.arch_name, "loop.core_start")) {
            cfg.format = ModelFormat::UNSLOTH_LOOP;
            cfg.n_passes = std::max(1, num_loops);
            cfg.core_start = static_cast<int>(arch_i64("loop.core_start", 6));
            cfg.core_end = static_cast<int>(arch_i64("loop.core_end", 18));
            cfg.loop_gate_rank = static_cast<int>(arch_i64("loop.gate_rank", 64));
            // Determine physical layers directly from tensors present in GGUF
            int max_blk = -1;
            for (const auto& t : gguf.tensors()) {
                if (t.name.rfind("blk.", 0) == 0) {
                    size_t dot2 = t.name.find('.', 4);
                    if (dot2 != std::string::npos) {
                        int b = std::stoi(t.name.substr(4, dot2 - 4));
                        max_blk = std::max(max_blk, b);
                    }
                }
            }
            if (max_blk >= 0) {
                cfg.n_layer_phys = max_blk + 1;
            } else {
                cfg.n_layer_phys = block_count - (cfg.n_passes - 1) * (cfg.core_end - cfg.core_start);
            }
        } else {
            cfg.format = ModelFormat::FLAT_NO_LOOP;
            cfg.n_layer_phys = block_count;
            cfg.n_passes = 1;
            cfg.core_start = 0;
            cfg.core_end = 0;
            cfg.loop_gate_rank = 0;
        }
    }

    auto swa_kv = gguf.get_arch_kv(cfg.arch_name, "attention.sliding_window_pattern");
    if (swa_kv) {
        auto arr = swa_kv->as_bool_arr();
        cfg.is_swa.resize(cfg.n_layer_phys, true);
        for (int i = 0; i < cfg.n_layer_phys && i < static_cast<int>(arr.size()); ++i) {
            cfg.is_swa[i] = arr[i];
        }
    } else {
        cfg.is_swa.assign(cfg.n_layer_phys, false);
    }

    cfg.eos_token_id = static_cast<int>(gguf.get_i64("tokenizer.ggml.eos_token_id", 200006));
    cfg.eot_token_id = static_cast<int>(gguf.get_i64("tokenizer.ggml.eot_token_id", cfg.eos_token_id));
    cfg.pad_token_id = static_cast<int>(gguf.get_i64("tokenizer.ggml.padding_token_id", 199999));

    cfg.recompute_logical_layers();
    return cfg;
}

void InklingConfig::apply_json_override(const std::string& json_str) {
    if (json_str.empty()) return;
    // Minimal strict key:value JSON object parser supporting numbers & booleans
    auto skip_ws = [&](size_t& p) {
        while (p < json_str.size() && std::isspace(static_cast<unsigned char>(json_str[p]))) ++p;
    };
    size_t p = 0;
    skip_ws(p);
    if (p >= json_str.size() || json_str[p] != '{') {
        throw std::runtime_error("override-config must be a JSON object");
    }
    ++p;
    while (p < json_str.size()) {
        skip_ws(p);
        if (p < json_str.size() && json_str[p] == '}') break;
        if (json_str[p] == ',') { ++p; skip_ws(p); }
        if (json_str[p] != '"') throw std::runtime_error("Expected JSON key string in override-config");
        size_t kstart = ++p;
        while (p < json_str.size() && json_str[p] != '"') ++p;
        std::string key = json_str.substr(kstart, p - kstart);
        ++p;
        skip_ws(p);
        if (p >= json_str.size() || json_str[p] != ':') throw std::runtime_error("Expected ':' in override-config");
        ++p;
        skip_ws(p);
        size_t vstart = p;
        while (p < json_str.size() && json_str[p] != ',' && json_str[p] != '}' &&
               !std::isspace(static_cast<unsigned char>(json_str[p]))) {
            ++p;
        }
        std::string val = json_str.substr(vstart, p - vstart);
        if (key == "n_passes" || key == "loop_passes") {
            n_passes = std::stoi(val);
        } else if (key == "n_expert_used" || key == "top_k") {
            n_expert_used = std::stoi(val);
        } else if (key == "expert_weights_scale") {
            expert_weights_scale = std::stof(val);
        } else if (key == "situ_beta") {
            situ_beta = std::stof(val);
        } else if (key == "situ_linear_beta") {
            situ_linear_beta = std::stof(val);
        } else if (key == "f_final_logit_softcapping" || key == "final_logit_softcapping") {
            f_final_logit_softcapping = std::stof(val);
        } else if (key == "n_swa" || key == "sliding_window") {
            n_swa = std::stoi(val);
        } else if (key == "f_log_scale_alpha") {
            f_log_scale_alpha = std::stof(val);
        } else if (key == "n_log_scale_floor") {
            n_log_scale_floor = std::stoi(val);
        } else if (key == "f_qk_clip") {
            f_qk_clip = std::stof(val);
        } else if (key == "f_relative_clip") {
            f_relative_clip = std::stof(val);
        } else if (key == "core_start") {
            core_start = std::stoi(val);
        } else if (key == "core_end") {
            core_end = std::stoi(val);
        } else if (key == "attn_res_block_size") {
            attn_res_block_size = std::stoi(val);
        } else {
            throw std::runtime_error("Unknown override-config key: " + key);
        }
    }
    recompute_logical_layers();
}

std::string InklingConfig::summary() const {
    std::ostringstream os;
    const char* fmt_str = format == ModelFormat::MAINLINE_LOOP ? "MAINLINE_LOOP" :
                          format == ModelFormat::UNSLOTH_LOOP ? "UNSLOTH_LOOP" : "FLAT_NO_LOOP";
    os << model_name << " [" << fmt_str << "] phys=" << n_layer_phys
       << " logical=" << n_layer_logical
       << " core=[" << core_start << "," << core_end << ") x" << n_passes
       << " d_model=" << n_embd << " heads=" << n_head << "/" << n_head_kv
       << " (hd=" << head_dim << ") moe=" << n_expert_used << "/" << n_expert
       << " (ff=" << n_ff << ") vocab=" << n_vocab_unpadded << "/" << n_vocab;
    return os.str();
}

} // namespace inkling
