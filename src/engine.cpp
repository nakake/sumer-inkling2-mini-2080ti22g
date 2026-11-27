#include "inkling/engine.hpp"
#include "inkling/sampling.hpp"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace inkling {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + ": " +                   \
                                     cudaGetErrorString(err__));                         \
        }                                                                                \
    } while (0)

namespace {

void check_finite_helper(const std::string& path, std::vector<float>& out, int expected_dim) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open steering vector file: " + path);
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> raw(sz);
    ifs.read(reinterpret_cast<char*>(raw.data()), sz);

    // Raw float32 vector
    if (sz == static_cast<size_t>(expected_dim) * sizeof(float)) {
        out.resize(expected_dim);
        std::memcpy(out.data(), raw.data(), sz);
        return;
    }
    // Check .npy header ("\x93NUMPY")
    if (sz > 16 && raw[0] == 0x93 && raw[1] == 'N' && raw[2] == 'U' && raw[3] == 'M') {
        uint8_t ver = raw[6];
        size_t hdr_len = 0;
        size_t hdr_off = 0;
        if (ver == 1) {
            hdr_len = raw[8] | (raw[9] << 8);
            hdr_off = 10;
        } else {
            hdr_len = raw[8] | (raw[9] << 8) | (raw[10] << 16) | (raw[11] << 24);
            hdr_off = 12;
        }
        size_t data_off = hdr_off + hdr_len;
        std::string hdr(reinterpret_cast<const char*>(raw.data() + hdr_off), hdr_len);
        if (hdr.find("'<f4'") != std::string::npos || hdr.find("\"f4\"") != std::string::npos ||
            hdr.find("'float32'") != std::string::npos) {
            if (sz - data_off >= static_cast<size_t>(expected_dim) * 4) {
                out.resize(expected_dim);
                std::memcpy(out.data(), raw.data() + data_off, expected_dim * 4);
                return;
            }
        } else if (hdr.find("'<f2'") != std::string::npos || hdr.find("'float16'") != std::string::npos) {
            if (sz - data_off >= static_cast<size_t>(expected_dim) * 2) {
                out.resize(expected_dim);
                const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data() + data_off);
                for (int i = 0; i < expected_dim; ++i) out[i] = host_fp16_to_fp32(p[i]);
                return;
            }
        }
    }
    throw std::runtime_error("Unsupported steering vector format or wrong dimension (expected " +
                             std::to_string(expected_dim) + "): " + path);
}

bool weight_supports_fused_moe_decode(const LayerWeights& lw, int n_embd, int n_ff, int top_k) {
    bool gu_ok = lw.ffn_gate_up_exps.is_valid() &&
                 (lw.ffn_gate_up_exps.type == QuantType::SOA_NVFP4 || lw.ffn_gate_up_exps.type == QuantType::SOA_Q8_0) &&
                 (n_embd % 32 == 0) && (n_ff % 32 == 0);
    bool dn_ok = lw.ffn_down_exps.is_valid() &&
                 (lw.ffn_down_exps.type == QuantType::SOA_NVFP4 || lw.ffn_down_exps.type == QuantType::SOA_Q8_0) &&
                 (n_ff % 32 == 0);
    return gu_ok && dn_ok && (n_embd / 32 * sizeof(block_q8_1) + 128 <= 44000) &&
           (static_cast<size_t>(top_k) * (n_ff / 32) * sizeof(block_q8_1) <= 44000);
}

} // namespace

void* InklingEngine::alloc_gpu(size_t bytes) {
    if (bytes == 0) return nullptr;
    bytes = align_up(bytes, 256);
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    allocs_.push_back(p);
    workspace_vram_bytes_ += bytes;
    return p;
}

void InklingEngine::build_exec_plan() {
    const auto& cfg = weights_.cfg;
    exec_plan_.clear();
    if (cfg.n_passes <= 1) {
        for (int il = 0; il < cfg.n_layer_phys; ++il) {
            exec_plan_.push_back({il, il, il, 0, false});
        }
        return;
    }

    int step = 0;
    for (int il = 0; il < cfg.core_start; ++il) {
        exec_plan_.push_back({step++, il, il, 0, false});
    }
    for (int pass = 0; pass < cfg.n_passes; ++pass) {
        for (int ip = cfg.core_start; ip < cfg.core_end; ++ip) {
            exec_plan_.push_back({step++, ip, ip, pass, pass > 0});
        }
    }
    for (int il = cfg.core_end; il < cfg.n_layer_phys; ++il) {
        exec_plan_.push_back({step++, il, il, 0, false});
    }
}

InklingEngine::InklingEngine(const InklingWeights& weights, const EngineOptions& opts)
    : weights_(weights), opts_(opts) {
    cuda::init_device_constants();
    CUDA_CHECK(cudaStreamCreate(&stream_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    build_exec_plan();

    const auto& cfg = weights_.cfg;
    if (opts_.max_batch < 1 || opts_.max_batch > kMaxBatch) {
        throw std::runtime_error("max_batch must be in [1, " + std::to_string(kMaxBatch) + "]");
    }
    max_batch_ = opts_.max_batch;
    slot_pos_.assign(max_batch_, 0);
    full_cache_len_ = std::min(opts_.max_context, cfg.max_context);
    B_max_ = std::max({8, opts_.prefill_chunk, max_batch_});
    // A forward writes all B tokens' K/V before attending, so the ring must hold the oldest window key of the
    // first token (pos - n_swa + 1) while the last token (pos + B - 1) is written: n_swa + B - 1 slots. The old
    // n_swa + 64 let 512-token chunks past position 1088 overwrite keys their first queries still read.
    swa_cache_len_ = std::min(full_cache_len_ + 64, cfg.n_swa + std::max(64, B_max_));
    if (max_batch_ > 1) {
        // Every slot pays for its rings: a context that fits in n_swa never wraps (pos < full_cache_len_ <= n_swa),
        // so the 64-row slack of the single-sequence ring would be pure waste per slot.
        swa_cache_len_ = full_cache_len_ <= cfg.n_swa ? full_cache_len_
                                                       : std::min(full_cache_len_, cfg.n_swa + std::max(64, B_max_));
        fa_max_tok_splits_ = std::max(kFaMaxTokSplits, 8 * max_batch_);
        pass_msg_rows_ = std::max(kMaxVerify, max_batch_);
        auto env_int = [](const char* name, int def) {
            const char* v = std::getenv(name);
            return (v && *v) ? std::atoi(v) : def;
        };
        // Measured crossovers (README, Stage 4B); the environment overrides exist for re-tuning on other GPUs.
        slot_cublas_min_b_ = env_int("INKLING_BATCH_CUBLAS_MIN_B", slot_cublas_min_b_);
        slot_moe_grouped_min_b_ = env_int("INKLING_BATCH_MOE_GROUPED_MIN_B", slot_moe_grouped_min_b_);
        slot_pgemm_min_b_ = env_int("INKLING_BATCH_PGEMM_MIN_B", slot_pgemm_min_b_);
        slot_moe_group_ = env_int("INKLING_BATCH_MOE_GROUP", slot_moe_group_);
    }

    // Check whether all layers can run CUDA graph decode (i.e. fused MoE decode path supported without host sync)
    can_use_cuda_graph_ = opts_.use_cuda_graph;
    for (int i = 0; i < cfg.n_layer_phys; ++i) {
        if (!weight_supports_fused_moe_decode(weights_.layers[i], cfg.n_embd, cfg.n_ff, cfg.n_expert_used)) {
            can_use_cuda_graph_ = false;
            break;
        }
    }

    // Allocate KV caches and short-conv slab across all logical steps
    const int n_steps = static_cast<int>(exec_plan_.size());
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;
    if (opts_.kv_type != KVCacheType::F16 && cfg.head_dim % kKVQuantGroup != 0) {
        throw std::runtime_error(std::string("--kv-dtype ") + kv_cache_type_name(opts_.kv_type) +
                                 " needs head_dim % 32 == 0 (model head_dim=" + std::to_string(cfg.head_dim) + ")");
    }
    kv_row_bytes_ = static_cast<size_t>(inkling::kv_row_bytes(opts_.kv_type, kv_dim));
    const int q_dim = cfg.n_head * cfg.head_dim;
    const int r_dim = cfg.n_head * cfg.n_relative;
    const int n_past = std::max(0, cfg.n_shortconv_l_cache - 1);

    const size_t per_layer_conv_floats = static_cast<size_t>(n_past) * (2 * kv_dim + 2 * cfg.n_embd);
    slot_conv_floats_ = static_cast<size_t>(n_steps) * per_layer_conv_floats;
    conv_slab_bytes_ = slot_conv_floats_ * sizeof(float); // one slot; the slab holds max_batch of them
    d_conv_slab_ = reinterpret_cast<float*>(alloc_gpu(conv_slab_bytes_ * max_batch_));
    const bool speculative = max_batch_ == 1 || opts_.enable_speculative;
    if (speculative) d_conv_backup_ = reinterpret_cast<float*>(alloc_gpu(conv_slab_bytes_)); // one slot's state
    d_conv_snapshot_ = reinterpret_cast<float*>(alloc_gpu(conv_slab_bytes_));

    if (opts_.paged_kv) {
        // The ring must cover the largest forward one slot can take (B_max_ rows: a prefill chunk or packed batch).
        paged_swa_ring_ = inkling::paged_swa_ring_blocks(cfg.n_swa, B_max_);
        paged_max_full_blocks_ = kv_blocks_for(full_cache_len_);
        swa_cache_len_ = paged_swa_ring_ * kKVBlockSize;
    }
    kv_states_.resize(n_steps);
    conv_ptrs_.resize(n_steps);
    for (int s = 0; s < n_steps; ++s) {
        const auto& st = exec_plan_[s];
        const bool is_swa = weights_.layers[st.phys_il].is_swa;
        int clen = is_swa ? swa_cache_len_ : full_cache_len_;
        kv_states_[s].is_swa = is_swa;
        kv_states_[s].cache_len = clen;
        if (opts_.paged_kv) {
            (is_swa ? n_swa_layers_ : n_full_layers_) += 1; // pools are sized last (init_paged_pools)
        } else {
            const size_t kv_bytes = static_cast<size_t>(clen) * kv_row_bytes_ * max_batch_;
            kv_cache_bytes_ += 2 * align_up(kv_bytes, 256);
            kv_states_[s].k_cache = reinterpret_cast<uint8_t*>(alloc_gpu(kv_bytes));
            kv_states_[s].v_cache = reinterpret_cast<uint8_t*>(alloc_gpu(kv_bytes));
        }

        float* cbase = d_conv_slab_ + static_cast<size_t>(s) * per_layer_conv_floats;
        conv_ptrs_[s].k_conv = cbase;
        conv_ptrs_[s].v_conv = cbase + n_past * kv_dim;
        conv_ptrs_[s].attn_post = conv_ptrs_[s].v_conv + n_past * kv_dim;
        conv_ptrs_[s].ffn_post = conv_ptrs_[s].attn_post + n_past * cfg.n_embd;
    }

    // Dedicated non-aliasing per-step outputs
    d_embd_out_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));
    d_layer_out_.resize(n_steps);
    for (int s = 0; s < n_steps; ++s) {
        d_layer_out_[s] = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));
    }
    d_final_hidden_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));

    const int64_t nb_embd = (cfg.n_embd + 31) / 32;
    const int64_t nb_q = (q_dim + 31) / 32;
    const int64_t nb_ff = (cfg.n_ff + 31) / 32;

    d_attn_inp_f32_ = reinterpret_cast<float*>(alloc_gpu(3ULL * B_max_ * cfg.n_embd * sizeof(float)));
    d_attn_inp_q8_ = reinterpret_cast<block_q8_1*>(alloc_gpu(3ULL * B_max_ * nb_embd * sizeof(block_q8_1)));
    d_mixed_tmp_ = reinterpret_cast<float*>(alloc_gpu(3ULL * B_max_ * cfg.n_embd * sizeof(float)));
    d_ctrl_msg_ = reinterpret_cast<float*>(alloc_gpu(4ULL * B_max_ * cfg.n_embd * sizeof(float)));
    if (weights_.core_msg_query != nullptr) {
        const size_t n_core = static_cast<size_t>(cfg.core_end - cfg.core_start);
        d_pass_ctrl_msg_ = reinterpret_cast<float*>(alloc_gpu(n_core * 4 * pass_msg_rows_ * cfg.n_embd * sizeof(float)));
    }
    d_ctrl_down_ = reinterpret_cast<float*>(alloc_gpu(3ULL * B_max_ * std::max(1, cfg.loop_gate_rank) * sizeof(float)));
    d_ctrl_partial_ss_ = reinterpret_cast<float*>(alloc_gpu(3ULL * B_max_ * ((cfg.n_embd + 63) / 64) * sizeof(float)));
    d_ctrl_counter_ = reinterpret_cast<unsigned int*>(alloc_gpu(3ULL * B_max_ * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_ctrl_counter_, 0, 3ULL * B_max_ * sizeof(unsigned int)));
    d_router_counter_ = reinterpret_cast<unsigned int*>(alloc_gpu(static_cast<size_t>(B_max_) * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_router_counter_, 0, static_cast<size_t>(B_max_) * sizeof(unsigned int)));
    {
        // Slot decode runs up to max_batch_ tokens and can fall through to the per-token B=1 gate+up, whose
        // tickets are indexed by token (moe.cu launch_gate_up_b1), so kMaxVerify alone overruns for max_batch > 16.
        const int counter_tokens = std::max(kMaxVerify, max_batch_);
        const size_t n = static_cast<size_t>(cuda::moe_decode_counter_count(cfg.n_embd, cfg.n_ff, std::max(1, cfg.n_expert_used),
                                                                            counter_tokens)) * sizeof(unsigned int);
        d_moe_counter_ = reinterpret_cast<unsigned int*>(alloc_gpu(n));
        CUDA_CHECK(cudaMemset(d_moe_counter_, 0, n));
        d_moe_route_ = reinterpret_cast<int32_t*>(alloc_gpu(cuda::moe_route_table_ints() * sizeof(int32_t)));
    }

    const int qrgkv_dim = 2 * q_dim + r_dim + 2 * kv_dim;
    d_qrgkv_buf_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * qrgkv_dim * sizeof(float)));
    d_q_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * q_dim * sizeof(float)));
    d_r_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * r_dim * sizeof(float)));
    d_k_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * kv_dim * sizeof(float)));
    d_v_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * kv_dim * sizeof(float)));
    d_sinks_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_head * sizeof(float)));
    d_k_taps_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_shortconv_l_cache * cfg.n_head_kv * sizeof(float)));
    d_v_taps_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_shortconv_l_cache * cfg.n_head_kv * sizeof(float)));
    d_attn_out_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * q_dim * sizeof(float)));
    d_wo_in_f32_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * q_dim * sizeof(float)));
    d_wo_in_q8_ = reinterpret_cast<block_q8_1*>(alloc_gpu(static_cast<size_t>(B_max_) * nb_q * sizeof(block_q8_1)));
    d_wo_out_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));
    d_ffn_inp_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));

    d_ffn_norm_f32_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_embd * sizeof(float)));
    d_ffn_norm_q8_ = reinterpret_cast<block_q8_1*>(alloc_gpu(static_cast<size_t>(B_max_) * nb_embd * sizeof(block_q8_1)));
    d_topk_ids_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_expert * sizeof(int32_t)));
    d_topk_weights_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(B_max_) * cfg.n_expert * sizeof(float)));

    const int max_top_k = std::min(cfg.n_expert, std::max(cfg.n_expert_used, 1));
    d_moe_q8_ = reinterpret_cast<block_q8_1*>(alloc_gpu(static_cast<size_t>(B_max_) * max_top_k * std::max(nb_embd, nb_ff) * sizeof(block_q8_1)));
    const size_t moe_batch_floats = static_cast<size_t>(B_max_) * max_top_k * (2 * cfg.n_ff + cfg.n_ff + cfg.n_embd) +
                                    static_cast<size_t>(B_max_) * cfg.n_embd;
    d_moe_batch_scratch_ = reinterpret_cast<float*>(alloc_gpu(std::max<size_t>(moe_batch_floats, 2ULL * B_max_ * cfg.n_expert) * sizeof(float)));
    d_moe_f32_ = d_moe_batch_scratch_;
    d_moe_grouped_scratch_ = alloc_gpu(cuda::moe_grouped_scratch_bytes(B_max_, max_top_k, cfg.n_embd, cfg.n_ff, cfg.n_expert));

    // Policy launches (verify, decode_batch: B <= kMaxVerify tokens) index the partials with max_policy_splits().
    const size_t fa_rows = std::max<size_t>(fa_max_tok_splits_, static_cast<size_t>(kMaxVerify) * max_policy_splits());
    d_fa_split_partial_ = reinterpret_cast<float*>(alloc_gpu(fa_rows * cfg.n_head * cfg.head_dim * sizeof(float)));
    d_fa_split_meta_ = reinterpret_cast<float2*>(alloc_gpu(fa_rows * cfg.n_head * sizeof(float2)));
    {
        const size_t cnt_bytes = static_cast<size_t>(B_max_) * std::max(1, cfg.n_head) * sizeof(unsigned int);
        d_fa_split_counter_ = reinterpret_cast<unsigned int*>(alloc_gpu(cnt_bytes));
        CUDA_CHECK(cudaMemset(d_fa_split_counter_, 0, cnt_bytes));
    }

    // Dequantization scratch for cublas prefill (covers stacked qrgkv / wo / qrg, never output lm_head)
    max_dequant_elems_ = static_cast<int64_t>(std::max(qrgkv_dim, q_dim)) * std::max(cfg.n_embd, q_dim);
    // + FP16 GEMM outputs ([B, M] halves) for the FP16-accumulate cuBLAS path
    max_gemm16_m_ = std::max({qrgkv_dim, q_dim, cfg.n_embd});
    size_t dq_bytes = static_cast<size_t>(max_dequant_elems_ + B_max_ * std::max(cfg.n_embd, q_dim) +
                                          B_max_ * max_gemm16_m_) * sizeof(half);
    d_scratch_dequant_ = alloc_gpu(dq_bytes);
    scratch_dequant_bytes_ = dq_bytes;

    logits_rows_ = std::max(std::min(B_max_, kMaxLogitsRows), max_batch_);
    d_logits_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(logits_rows_) * cfg.n_vocab * sizeof(float)));
    d_tokens_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(B_max_) * sizeof(int32_t)));
    d_pos_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(B_max_) * sizeof(int32_t)));
    d_sampled_token_ = reinterpret_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
    d_rng_seed_ = reinterpret_cast<uint64_t*>(alloc_gpu(sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_rng_seed_, 0, sizeof(uint64_t)));
    d_samp_scratch_ = alloc_gpu(cuda::gpu_sampler_scratch_bytes());
    CUDA_CHECK(cudaMemset(d_samp_scratch_, 0, cuda::gpu_sampler_scratch_bytes()));

    CUDA_CHECK(cudaHostAlloc(&h_pinned_token_, sizeof(int32_t), cudaHostAllocDefault));
    if (speculative) {
        d_conv_hist_ = reinterpret_cast<float*>(alloc_gpu(static_cast<size_t>(n_steps) * kMaxVerify * (2 * kv_dim + 2 * cfg.n_embd) * sizeof(float)));
    }
    d_verify_tok_ = reinterpret_cast<int32_t*>(alloc_gpu(kMaxVerify * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&h_verify_tok_, kMaxVerify * sizeof(int32_t), cudaHostAllocDefault));
    if (max_batch_ > 1) {
        d_slot_ids_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(max_batch_) * sizeof(int32_t)));
        d_batch_tokens_out_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(max_batch_) * sizeof(int32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_batch_io_, 4ULL * max_batch_ * sizeof(int32_t), cudaHostAllocDefault));
    }

    if (!opts_.steering_vec_path.empty() && opts_.steering_scale != 0.0f) {
        load_steering_vec(opts_.steering_vec_path);
    }

    try {
        if (opts_.paged_kv) init_paged_pools();
    } catch (...) {
        for (void* p : allocs_) cudaFree(p);
        allocs_.clear();
        if (h_pinned_token_) { cudaFreeHost(h_pinned_token_); h_pinned_token_ = nullptr; }
        if (h_verify_tok_) { cudaFreeHost(h_verify_tok_); h_verify_tok_ = nullptr; }
        if (h_batch_io_) { cudaFreeHost(h_batch_io_); h_batch_io_ = nullptr; }
        for (int i = 0; i < kTableStages; ++i) {
            if (h_bt_stage_[i]) { cudaFreeHost(h_bt_stage_[i]); h_bt_stage_[i] = nullptr; }
            if (bt_stage_ev_[i]) { cudaEventDestroy(bt_stage_ev_[i]); bt_stage_ev_[i] = nullptr; }
        }
        cublasDestroy(cublas_);
        cudaStreamDestroy(stream_);
        throw;
    }

    if (max_batch_ > 1 || full_cache_len_ > 16384) {
        // WSL2 / WDDM does not fail an oversubscribed cudaMalloc: the excess silently lands in system memory and
        // decode drops to PCIe speed. Refuse a configuration that leaves no room for cuBLAS / lazily loaded kernels.
        // Long single-stream contexts are checked too; the default 16384 (which DSpark allocates on top of) is not.
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t kHeadroom = (size_t(160) << 20) + (paged_ ? 0 : opts_.kv_pool_extra_reserve_bytes);
        if (free_b < kHeadroom) {
            const double mib = 1024.0 * 1024.0;
            const std::string msg =
                "max_batch=" + std::to_string(max_batch_) + " x ctx=" + std::to_string(full_cache_len_) +
                " (kv-dtype " + kv_cache_type_name(opts_.kv_type) + ")" +
                " needs " + std::to_string(static_cast<long long>(workspace_vram_bytes_ / mib)) + " MiB (KV " +
                std::to_string(static_cast<long long>(kv_cache_bytes_ / mib)) + " MiB) but leaves only " +
                std::to_string(static_cast<long long>(free_b / mib)) + " MiB of " +
                std::to_string(static_cast<long long>(total_b / mib)) +
                " MiB free (oversubscribed memory spills to system RAM); lower --ctx, --max-batch or --chunk, or use a smaller --kv-dtype";
            for (void* p : allocs_) cudaFree(p);
            allocs_.clear();
            if (h_pinned_token_) { cudaFreeHost(h_pinned_token_); h_pinned_token_ = nullptr; }
            if (h_verify_tok_) { cudaFreeHost(h_verify_tok_); h_verify_tok_ = nullptr; }
            if (h_batch_io_) { cudaFreeHost(h_batch_io_); h_batch_io_ = nullptr; }
            for (int i = 0; i < kTableStages; ++i) {
                if (h_bt_stage_[i]) { cudaFreeHost(h_bt_stage_[i]); h_bt_stage_[i] = nullptr; }
                if (bt_stage_ev_[i]) { cudaEventDestroy(bt_stage_ev_[i]); bt_stage_ev_[i] = nullptr; }
            }
            cublasDestroy(cublas_);
            cudaStreamDestroy(stream_);
            throw std::runtime_error(msg);
        }
    }

    reset();
}

InklingEngine::~InklingEngine() {
    free_graphs();
    if (h_pinned_token_) cudaFreeHost(h_pinned_token_);
    if (h_verify_tok_) cudaFreeHost(h_verify_tok_);
    if (h_verify_logits_) cudaFreeHost(h_verify_logits_);
    if (h_spec_req_) cudaFreeHost(h_spec_req_);
    if (h_spec_res_) cudaFreeHost(h_spec_res_);
    if (h_verify_row_) cudaFreeHost(h_verify_row_);
    if (h_batch_io_) cudaFreeHost(h_batch_io_);
    if (h_pen_params_) cudaFreeHost(h_pen_params_);
    if (stream_) cudaStreamSynchronize(stream_);
    for (int i = 0; i < kTableStages; ++i) {
        if (h_bt_stage_[i]) cudaFreeHost(h_bt_stage_[i]);
        if (bt_stage_ev_[i]) cudaEventDestroy(bt_stage_ev_[i]);
    }
    paged_.reset();
    for (void* p : allocs_) {
        if (p) cudaFree(p);
    }
    allocs_.clear();
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void InklingEngine::free_graphs() {
    for (int b = 0; b <= kMaxVerify; ++b) {
        if (verify_graphs_[b]) { cudaGraphExecDestroy(verify_graphs_[b]); verify_graphs_[b] = nullptr; }
        if (verify_graph_defs_[b]) { cudaGraphDestroy(verify_graph_defs_[b]); verify_graph_defs_[b] = nullptr; }
    }
    for (auto& dg : decode_graphs_) {
        if (dg.exec) { cudaGraphExecDestroy(dg.exec); dg.exec = nullptr; }
        if (dg.graph) { cudaGraphDestroy(dg.graph); dg.graph = nullptr; }
        dg.valid = false;
    }
}

void InklingEngine::load_steering_vec(const std::string& path) {
    std::vector<float> hv;
    check_finite_helper(path, hv, weights_.cfg.n_embd);
    d_steering_vec_ = reinterpret_cast<float*>(alloc_gpu(hv.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_steering_vec_, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::reset() {
    if (paged_) paged_->reset_all();
    cur_pos_ = 0;
    std::fill(slot_pos_.begin(), slot_pos_.end(), 0);
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(d_conv_slab_, 0, conv_slab_bytes_ * max_batch_, stream_));
    }
    cuda::launch_fill_iota(d_pos_, 0, 1, stream_);
    for (int s = 0; s < max_batch_; ++s) reset_penalties(s);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void PinnedBytes::resize(size_t n) {
    if (n == n_) return;
    if (p_) { CUDA_CHECK(cudaFreeHost(p_)); p_ = nullptr; n_ = 0; }
    if (n) { CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&p_), n)); n_ = n; }
}

template <typename Fn>
void InklingEngine::for_each_kept_run(int L, Fn&& fn) const {
    const int n_swa = weights_.cfg.n_swa;
    for (const KVState& kv : kv_states_) {
        const int lo = kv.is_swa ? std::max(0, L - n_swa) : 0;
        for (int p = lo; p < L;) {
            const int slot = kv.is_swa ? p % kv.cache_len : p;
            const int n = std::min(L - p, kv.cache_len - slot);
            fn(kv, p, n, slot);
            p += n;
        }
    }
}

template <typename Fn>
void InklingEngine::for_each_kept_run_paged(int slot, int L, Fn&& fn) const {
    const int n_swa = weights_.cfg.n_swa;
    for (const KVState& kv : kv_states_) {
        const int lo = kv.is_swa ? std::max(0, L - n_swa) : 0;
        for (int p = lo; p < L;) {
            const int n = std::min(L - p, kKVBlockSize - (p & kKVBlockMask));
            const int blk = kv.is_swa ? paged_->swa_block_of(slot, p) : paged_->full_block_of(slot, p);
            if (blk < 0) throw std::runtime_error("checkpoint: position " + std::to_string(p) + " of slot " +
                                                 std::to_string(slot) + " is no longer resident");
            fn(kv, p, n, blk * kKVBlockSize + (p & kKVBlockMask));
            p += n;
        }
    }
}

void InklingEngine::check_slot(int slot) const {
    if (slot < 0 || slot >= max_batch_) {
        throw std::runtime_error("slot " + std::to_string(slot) + " out of range [0, " + std::to_string(max_batch_) + ")");
    }
}

int InklingEngine::slot_pos(int slot) const {
    check_slot(slot);
    return slot == 0 ? cur_pos_ : slot_pos_[slot];
}

size_t InklingEngine::slot_kv_bytes(const KVState& kv) const {
    return static_cast<size_t>(kv.cache_len) * kv_row_bytes_;
}

void InklingEngine::reset_slot(int slot) {
    check_slot(slot);
    if (paged_) paged_->reset_slot(slot); // the slot's blocks go back to the pool; prefix entries keep theirs
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(d_conv_slab_ + slot * slot_conv_floats_, 0, conv_slab_bytes_, stream_));
    }
    slot_pos_ref(slot) = 0;
    if (slot == 0) cuda::launch_fill_iota(d_pos_, 0, 1, stream_);
    reset_penalties(slot);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::ensure_penalty_buffers() {
    if (d_pen_ids_) return;
    // d_pen_ids_ doubles as the "allocated" flag, so it is set last: a failed allocation leaves a retryable state.
    if (!h_pen_params_) CUDA_CHECK(cudaHostAlloc(&h_pen_params_, sizeof(float2), cudaHostAllocDefault));
    pen_index_.assign(max_batch_, {});
    pen_counts_host_.assign(max_batch_, {});
    pen_len_.assign(max_batch_, 0);
    pen_cap_ = std::min(full_cache_len_, weights_.cfg.n_vocab_unpadded);
    const size_t entries = static_cast<size_t>(max_batch_) * pen_cap_;
    if (!d_pen_counts_) d_pen_counts_ = reinterpret_cast<int32_t*>(alloc_gpu(entries * sizeof(int32_t)));
    if (!d_pen_n_) d_pen_n_ = reinterpret_cast<int32_t*>(alloc_gpu(static_cast<size_t>(max_batch_) * sizeof(int32_t)));
    if (!d_pen_params_) d_pen_params_ = reinterpret_cast<float2*>(alloc_gpu(static_cast<size_t>(max_batch_) * sizeof(float2)));
    CUDA_CHECK(cudaMemsetAsync(d_pen_n_, 0, static_cast<size_t>(max_batch_) * sizeof(int32_t), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_pen_params_, 0, static_cast<size_t>(max_batch_) * sizeof(float2), stream_));
    d_pen_ids_ = reinterpret_cast<int32_t*>(alloc_gpu(entries * sizeof(int32_t)));
}

void InklingEngine::reset_penalties(int slot) {
    check_slot(slot);
    if (!d_pen_ids_) return; // nothing recorded yet
    pen_index_[slot].clear();
    pen_counts_host_[slot].clear();
    pen_len_[slot] = 0;
    CUDA_CHECK(cudaMemsetAsync(d_pen_n_ + slot, 0, sizeof(int32_t), stream_));
}

void InklingEngine::record_penalty_token(int slot, int32_t token_id) {
    check_slot(slot);
    if (token_id < 0 || token_id >= weights_.cfg.n_vocab_unpadded) {
        throw std::runtime_error("record_penalty_token: token " + std::to_string(token_id) + " out of range");
    }
    ensure_penalty_buffers();
    auto& index = pen_index_[slot];
    auto& counts = pen_counts_host_[slot];
    int entry;
    if (auto it = index.find(token_id); it != index.end()) {
        entry = it->second;
    } else {
        if (pen_len_[slot] >= pen_cap_) {
            throw std::runtime_error("record_penalty_token: slot " + std::to_string(slot) + " holds " +
                                     std::to_string(pen_cap_) + " distinct tokens (reset_penalties between requests)");
        }
        entry = pen_len_[slot]++;
        index.emplace(token_id, entry);
        counts.push_back(0);
    }
    ++counts[entry];
    const size_t base = static_cast<size_t>(slot) * pen_cap_;
    cuda::launch_penalty_record(d_pen_ids_ + base, d_pen_counts_ + base, d_pen_n_ + slot, entry, token_id,
                                counts[entry], pen_len_[slot], stream_);
}

void InklingEngine::sample_penalized_row(float* row, const SamplerParams& sp, int slot, bool device_params,
                                         int32_t* d_out_token, int32_t* d_pos, bool advance_pos,
                                         const uint64_t* d_rng_seed) {
    const auto& cfg = weights_.cfg;
    const size_t base = static_cast<size_t>(slot) * pen_cap_;
    cuda::launch_softcap_only(row, cfg.n_vocab_unpadded, cfg.f_final_logit_softcapping, stream_);
    cuda::launch_apply_penalties(row, cfg.n_vocab_unpadded, d_pen_ids_ + base, d_pen_counts_ + base,
                                 device_params ? d_pen_n_ + slot : nullptr,
                                 device_params ? d_pen_params_ + slot : nullptr,
                                 pen_len_[slot], sp.presence_penalty, sp.frequency_penalty, stream_);
    // softcap 0: the row is already capped, so p1 only finds the max / argmax of the penalized values.
    cuda::launch_softcap_and_sample(row, cfg.n_vocab_unpadded, 1, 0.0f, sp.temperature, sp.top_k, sp.top_p,
                                    sp.min_p, sp.seed, d_out_token, d_pos, advance_pos, stream_,
                                    d_moe_batch_scratch_, d_samp_scratch_, d_rng_seed);
}

void InklingEngine::snapshot_conv() { snapshot_conv_slot(0); }

void InklingEngine::snapshot_conv_slot(int slot) {
    check_slot(slot);
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_snapshot_, d_conv_slab_ + slot * slot_conv_floats_, conv_slab_bytes_,
                                   cudaMemcpyDeviceToDevice, stream_));
    }
}

bool InklingEngine::kept_kv_intact(int L, int max_written_pos) const {
    if (paged_) return false; // recycled SWA blocks: capture before writing on (deferred captures are not paged-aware)
    // Writing position q into an SWA ring clobbers position q - swa_cache_len_; the oldest kept one is L - n_swa.
    return max_written_pos < std::max(0, L - weights_.cfg.n_swa) + swa_cache_len_ && max_written_pos < full_cache_len_;
}

bool InklingEngine::kept_kv_intact_slot(int slot, int L, int max_written_pos) const {
    check_slot(slot);
    return kept_kv_intact(L, max_written_pos); // every slot has the same ring geometry
}

void InklingEngine::capture_checkpoint(const std::vector<int32_t>& tokens, PrefixCheckpoint& out, bool from_snapshot) {
    capture_checkpoint_slot(0, tokens, out, from_snapshot);
}

void InklingEngine::capture_checkpoint_slot(int slot, const std::vector<int32_t>& tokens, PrefixCheckpoint& out,
                                            bool from_snapshot) {
    check_slot(slot);
    const int L = static_cast<int>(tokens.size());
    const int pos = slot_pos(slot);
    if (from_snapshot ? L > pos : L != pos) throw std::runtime_error("capture_checkpoint: token count != position");
    const size_t row = kv_row_bytes_;
    // Paged runs end at block boundaries and address pool rows directly (row = absolute row in the layer pool).
    auto each_run = [&](auto&& fn) {
        if (paged_) for_each_kept_run_paged(slot, L, fn);
        else for_each_kept_run(L, fn);
    };
    auto run_off = [&](const KVState& kv, int ring) {
        return (paged_ ? 0 : slot * slot_kv_bytes(kv)) + static_cast<size_t>(ring) * row;
    };
    size_t total = 0;
    each_run([&](const KVState&, int, int n, int) { total += 2 * n * row; });
    out.tokens = tokens;
    out.kv_type = opts_.kv_type;
    out.kv.resize(total);
    out.conv.resize(conv_slab_bytes_);
    uint8_t* dst = out.kv.data();
    each_run([&](const KVState& kv, int, int n, int ring) {
        const size_t off = run_off(kv, ring);
        CUDA_CHECK(cudaMemcpyAsync(dst, kv.k_cache + off, n * row, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dst + n * row, kv.v_cache + off, n * row, cudaMemcpyDeviceToHost, stream_));
        dst += 2 * n * row;
    });
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(out.conv.data(), from_snapshot ? d_conv_snapshot_ : d_conv_slab_ + slot * slot_conv_floats_,
                                   conv_slab_bytes_, cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::restore_checkpoint(const PrefixCheckpoint& cp) { restore_checkpoint_slot(0, cp); }

void InklingEngine::restore_checkpoint_slot(int slot, const PrefixCheckpoint& cp) {
    check_slot(slot);
    const int L = static_cast<int>(cp.tokens.size());
    if (L > full_cache_len_ || cp.conv.size() != conv_slab_bytes_) throw std::runtime_error("restore_checkpoint: shape mismatch");
    if (cp.kv_type != opts_.kv_type) throw std::runtime_error("restore_checkpoint: K/V cache format mismatch");
    const size_t row = kv_row_bytes_;
    size_t total = 0;
    for_each_kept_run(L, [&](const KVState&, int, int n, int) { total += 2 * n * row; });
    if (total != cp.kv.size()) throw std::runtime_error("restore_checkpoint: KV size mismatch");
    if (paged_) {
        // Fresh private blocks for the kept rows; a capture of the same engine laid them out block by block.
        paged_->reset_slot(slot);
        paged_->map_fresh(slot, L);
        paged_upload_tables();
    }
    auto each_run = [&](auto&& fn) {
        if (paged_) for_each_kept_run_paged(slot, L, fn);
        else for_each_kept_run(L, fn);
    };
    const uint8_t* src = cp.kv.data();
    each_run([&](const KVState& kv, int, int n, int ring) {
        const size_t off = (paged_ ? 0 : slot * slot_kv_bytes(kv)) + static_cast<size_t>(ring) * row;
        CUDA_CHECK(cudaMemcpyAsync(kv.k_cache + off, src, n * row, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(kv.v_cache + off, src + n * row, n * row, cudaMemcpyHostToDevice, stream_));
        src += 2 * n * row;
    });
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_slab_ + slot * slot_conv_floats_, cp.conv.data(), conv_slab_bytes_,
                                   cudaMemcpyHostToDevice, stream_));
    }
    slot_pos_ref(slot) = L;
    if (slot == 0) cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
    // the copies must finish before cp can be evicted
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::save_conv_state() {
    if (max_batch_ > 1) throw std::runtime_error("speculative verify needs max_batch == 1");
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_backup_, d_conv_slab_, conv_slab_bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
}

void InklingEngine::restore_conv_state(int new_pos) {
    if (max_batch_ > 1) throw std::runtime_error("speculative verify needs max_batch == 1");
    cur_pos_ = new_pos;
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_slab_, d_conv_backup_, conv_slab_bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
    cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
}

// Bucket bounds are the largest KV length each captured decode graph is sized for (attention splits).
static constexpr int kKvBucketBound[] = {256, 1024, 4096, 16384};

void InklingEngine::verify_launch(int slot, const std::vector<int32_t>& tokens) {
    const int B = static_cast<int>(tokens.size());
    check_slot(slot);
    if (B < 1 || B > kMaxVerify || B > B_max_ || B > logits_rows_) throw std::runtime_error("verify_tokens: bad batch size");
    if (!d_conv_backup_ || !d_conv_hist_) {
        throw std::runtime_error("speculative verify with max_batch > 1 needs EngineOptions::enable_speculative");
    }
    const int pos = slot_pos(slot);
    if (pos + B > full_cache_len_) throw std::runtime_error("verify_tokens: context limit exceeded");
    // Slot 0 of the contiguous single-sequence engine keeps one graph per batch size (positions come from d_pos_).
    // Other slots and paged tables run eagerly: run_layer addresses cur_slot_'s cache rows / block table and conv
    // segment exactly as prefill_slot_chunk does, with the same kernels as the graphed verify.
    const bool graphed = slot == 0 && max_batch_ == 1 && !paged_ && opts_.use_cuda_graph && can_use_cuda_graph_;
    if (paged_) {
        // Throws PagedKVOutOfBlocks before any state changes; accept_verified_slot gives back the rejected rows.
        paged_prepare(slot, pos, B);
        paged_upload_tables();
    }
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_backup_, d_conv_slab_ + static_cast<size_t>(slot) * slot_conv_floats_,
                                   conv_slab_bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, tokens.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    cuda::launch_fill_iota(d_pos_, pos, B, stream_);
    struct VerifyGuard {
        InklingEngine& e;
        ~VerifyGuard() { e.recording_ = e.verify_argmax_ = false; e.cur_slot_ = 0; }
    } guard{*this};
    recording_ = true;
    verify_argmax_ = true;
    cur_slot_ = slot;
    if (graphed) {
        if (!verify_graphs_[B]) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_forward_internal(B, pos + B, nullptr, true, false);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &verify_graph_defs_[B]));
            CUDA_CHECK(cudaGraphInstantiate(&verify_graphs_[B], verify_graph_defs_[B], nullptr, nullptr, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(verify_graphs_[B], stream_));
    } else {
        run_forward_internal(B, pos + B, nullptr, true, false);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_verify_tok_, d_verify_tok_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
}

// Called once the verify forward was enqueued: the slot sits past all B rows until accept_verified_slot.
void InklingEngine::verify_finish(int slot, int B) {
    verify_base_ = slot_pos(slot);
    verify_B_ = B;
    verify_slot_ = slot;
    slot_pos_ref(slot) += B;
    // d_pos_ held the verify positions; slot 0's B=1 decode graph reads its own position from d_pos_[0].
    if (slot != 0) cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
}

std::vector<int32_t> InklingEngine::verify_tokens(const std::vector<int32_t>& tokens) {
    return verify_tokens_slot(0, tokens);
}

std::vector<int32_t> InklingEngine::verify_tokens_slot(int slot, const std::vector<int32_t>& tokens) {
    verify_launch(slot, tokens);
    const int B = static_cast<int>(tokens.size());
    verify_finish(slot, B);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return std::vector<int32_t>(h_verify_tok_, h_verify_tok_ + B);
}

std::vector<int32_t> InklingEngine::verify_tokens_logits(const std::vector<int32_t>& tokens, std::vector<float>& logits_out) {
    return verify_tokens_logits_slot(0, tokens, logits_out);
}

std::vector<int32_t> InklingEngine::verify_tokens_logits_slot(int slot, const std::vector<int32_t>& tokens,
                                                              std::vector<float>& logits_out) {
    const auto& cfg = weights_.cfg;
    const size_t nv = static_cast<size_t>(cfg.n_vocab_unpadded);
    if (!h_verify_logits_) {
        CUDA_CHECK(cudaHostAlloc(&h_verify_logits_, kMaxVerify * nv * sizeof(float), cudaHostAllocDefault));
    }
    verify_launch(slot, tokens);
    const int B = static_cast<int>(tokens.size());
    // The verify forward softcaps every d_logits_ row in place before its argmax, so the rows are final.
    CUDA_CHECK(cudaMemcpy2DAsync(h_verify_logits_, nv * sizeof(float), d_logits_, static_cast<size_t>(cfg.n_vocab) * sizeof(float),
                                 nv * sizeof(float), B, cudaMemcpyDeviceToHost, stream_));
    verify_finish(slot, B);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    logits_out.assign(h_verify_logits_, h_verify_logits_ + B * nv);
    return std::vector<int32_t>(h_verify_tok_, h_verify_tok_ + B);
}

int InklingEngine::verify_speculative_slot(int slot, const std::vector<int32_t>& block, int K, const int32_t* q_ids,
                                           const float* q_probs, const SamplerParams& sp, const uint64_t* row_seeds,
                                           int32_t* next_out) {
    const auto& cfg = weights_.cfg;
    const int nv = cfg.n_vocab_unpadded;
    const int B = static_cast<int>(block.size());
    const int d = B - 1;
    if (sp.temperature <= 0.0f) throw std::runtime_error("verify_speculative: needs temperature > 0");
    if (K < 0 || K > cuda::kSpecVerifyMaxCand) throw std::runtime_error("verify_speculative: too many draft candidates");
    if (B < 1 || B > cuda::kSpecVerifyMaxRows) throw std::runtime_error("verify_speculative: bad batch size");
    if (!d_spec_scratch_) {
        const size_t sb = cuda::gpu_spec_verify_scratch_bytes(kMaxVerify);
        d_spec_scratch_ = alloc_gpu(sb);
        CUDA_CHECK(cudaMemset(d_spec_scratch_, 0, sb));
        d_spec_req_ = static_cast<cuda::SpecVerifyRequest*>(alloc_gpu(sizeof(cuda::SpecVerifyRequest)));
        d_spec_res_ = static_cast<cuda::SpecVerifyResult*>(alloc_gpu(sizeof(cuda::SpecVerifyResult)));
        CUDA_CHECK(cudaHostAlloc(&h_spec_req_, sizeof(cuda::SpecVerifyRequest), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_spec_res_, sizeof(cuda::SpecVerifyResult), cudaHostAllocDefault));
    }
    cuda::SpecVerifyRequest& rq = *h_spec_req_;
    for (int r = 0; r < d; ++r) {
        rq.draft_tok[r] = block[1 + r];
        int n = 0;
        for (int k = 0; k < K; ++k) {
            const float qp = q_probs[r * K + k];
            if (qp > 0.0f) {
                rq.q_ids[r][n] = q_ids[r * K + k];
                rq.q_probs[r][n++] = qp;
            }
        }
        rq.q_len[r] = n;
    }
    for (int r = 0; r <= d; ++r) rq.row_seeds[r] = row_seeds[r];

    verify_launch(slot, block);
    // The previous call synchronized the stream, so the pinned request is free to be rewritten above.
    CUDA_CHECK(cudaMemcpyAsync(d_spec_req_, h_spec_req_, sizeof(cuda::SpecVerifyRequest), cudaMemcpyHostToDevice, stream_));
    cuda::launch_speculative_verify(d_logits_, nv, cfg.n_vocab, d_verify_tok_, d, sp.temperature, sp.top_k, sp.top_p,
                                    sp.min_p, d_spec_req_, d_spec_res_, d_spec_scratch_, stream_);
    CUDA_CHECK(cudaMemcpyAsync(h_spec_res_, d_spec_res_, sizeof(cuda::SpecVerifyResult), cudaMemcpyDeviceToHost, stream_));
    verify_finish(slot, B);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const cuda::SpecVerifyResult& rs = *h_spec_res_;
    SparseDist p, q;
    for (int r = 0; r <= d; ++r) {
        if (!rs.fallback[r]) {
            *next_out = rs.sample_tok[r];
            if (r < d && rs.accepted_flag[r]) continue;
            return r;
        }
        // d_logits_ keeps the verify rows until the next forward.
        if (!h_verify_row_) CUDA_CHECK(cudaHostAlloc(&h_verify_row_, static_cast<size_t>(nv) * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaMemcpy(h_verify_row_, d_logits_ + static_cast<size_t>(r) * cfg.n_vocab,
                              static_cast<size_t>(nv) * sizeof(float), cudaMemcpyDeviceToHost));
        build_target_dist(h_verify_row_, nv, sp, p);
        std::mt19937_64 rng(row_seeds[r]);
        if (r == d) {
            *next_out = p.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
            return d;
        }
        q.ids.assign(rq.q_ids[r], rq.q_ids[r] + rq.q_len[r]);
        q.probs.assign(rq.q_probs[r], rq.q_probs[r] + rq.q_len[r]);
        if (!speculative_accept_token(p, q, block[1 + r], rng, next_out)) return r;
    }
    return d; // unreachable: row d always returns
}

void InklingEngine::accept_verified(int n_keep) { accept_verified_slot(0, n_keep); }

void InklingEngine::accept_verified_slot(int slot, int n_keep) {
    if (slot != verify_slot_ || verify_B_ == 0) throw std::runtime_error("accept_verified: slot was not verified");
    if (n_keep < 1 || n_keep > verify_B_) throw std::runtime_error("accept_verified: bad row count");
    const auto& cfg = weights_.cfg;
    if (n_keep < verify_B_) {
        cuda::launch_conv_rollback(d_conv_backup_, d_conv_slab_ + static_cast<size_t>(slot) * slot_conv_floats_, d_conv_hist_,
                                   static_cast<int>(exec_plan_.size()), cfg.n_head_kv * cfg.head_dim, cfg.n_embd,
                                   std::max(0, cfg.n_shortconv_l_cache - 1), kMaxVerify, n_keep, stream_);
        if (paged_) {
            // Rows past the kept ones are never read again; blocks that hold only those go back to the pool.
            paged_->truncate_slot(slot, verify_base_ + n_keep);
            paged_upload_tables();
        }
    }
    slot_pos_ref(slot) = verify_base_ + n_keep;
    // No sync: every consumer (dsp.inject, verify_tokens, decode_step) is ordered on stream_ after this.
    if (slot == 0) cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
    verify_B_ = 0;
    verify_slot_ = -1;
}

int InklingEngine::kv_bucket_for_pos(int pos) const {
    for (int b = 0; b < kNumKvBuckets - 1; ++b) {
        if (pos < kKvBucketBound[b]) return b;
    }
    return kNumKvBuckets - 1;
}

int InklingEngine::max_policy_splits() const {
    return cuda::attn_decode_split_cap(full_cache_len_, opts_.kv_type); // the cap only grows with the key count
}

int InklingEngine::max_ctx_hint_for_bucket(int bucket) const {
    if (bucket < kNumKvBuckets - 1) return std::min(kKvBucketBound[bucket], full_cache_len_);
    return full_cache_len_;
}

void InklingEngine::run_layer(
        const ExecStep& st,
        const float* cur_in,
        float* cur_out,
        std::vector<const float*>& blocks,
        const std::vector<const float*>& bank_states_rev,
        int64_t B, int max_ctx_hint, const float* pass_msg) {
    const auto& cfg = weights_.cfg;
    const auto& lw = weights_.layers[st.phys_il];
    // A single-sequence forward of another slot (prefill_slot_chunk) addresses that slot's cache rows and conv
    // segment; decode_batch keeps slot 0's bases and maps each row through d_slot_ids_ instead.
    KVState kv = kv_states_[st.step_idx];
    ConvPtrs cp = conv_ptrs_[st.step_idx];
    // Paged: k_cache / v_cache stay pool bases and each sequence's block table row addresses its rows.
    const bool paged = paged_ != nullptr;
    const int bt_width = paged ? (kv.is_swa ? paged_swa_ring_ : paged_max_full_blocks_) : 0;
    const int32_t* bt_base = paged ? paged_table(kv.is_swa, 0) : nullptr;
    auto seq_table = [&](int seq) { return paged ? paged_table(kv.is_swa, seq) : nullptr; };
    const int64_t kv_slot_bytes = paged ? 0 : static_cast<int64_t>(slot_kv_bytes(kv));
    if (cur_slot_ != 0) {
        kv.k_cache += cur_slot_ * kv_slot_bytes;
        kv.v_cache += cur_slot_ * kv_slot_bytes;
        const size_t co = cur_slot_ * slot_conv_floats_;
        cp.k_conv += co;
        cp.v_conv += co;
        cp.attn_post += co;
        cp.ffn_post += co;
    }
    const bool slots = slot_mode_;
    const int64_t slot_cf = static_cast<int64_t>(slot_conv_floats_);
    // prefill_slots_packed: cache / conv bases stay at slot 0 and each segment offsets them by its own slot.
    const std::vector<PackedSegMeta>* packed = packed_segs_;
    cuda::PackedConvSeg conv_segs[kMaxBatch];
    int n_conv_segs = 0;
    if (packed) {
        for (const PackedSegMeta& sg : *packed) conv_segs[n_conv_segs++] = {sg.slot, sg.row_off, sg.n_tokens};
    }

    const float eps = cfg.f_norm_rms_eps;
    const int n_embd = cfg.n_embd;
    const int q_dim = cfg.n_head * cfg.head_dim;
    const int r_dim = cfg.n_head * cfg.n_relative;
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;
    float* hist_k = nullptr;
    float* hist_v = nullptr;
    float* hist_ap = nullptr;
    float* hist_fp = nullptr;
    if (recording_) {
        float* base = d_conv_hist_ + static_cast<size_t>(st.step_idx) * kMaxVerify * (2 * kv_dim + 2 * n_embd);
        hist_k = base;
        hist_v = hist_k + kMaxVerify * kv_dim;
        hist_ap = hist_v + kMaxVerify * kv_dim;
        hist_fp = hist_ap + kMaxVerify * n_embd;
    }
    const int64_t nb_embd = (n_embd + 31) / 32;
    // decode_batch rows take the GEMV / per-row kernels of decode until the measured GEMM crossovers. Verify
    // (recording_, B <= kMaxVerify) never takes cuBLAS: its rows must equal decode's dp4a GEMV bit for bit, and the
    // FP16 GEMM at B = 9..16 does not. That also nulls scratch_for, so wo_q8 keeps the Q8_1 copy the fused Wo reads.
    const bool use_cublas = B > 8 && !recording_ && (!slots || B >= slot_cublas_min_b_);
    void* dq_scratch = use_cublas ? d_scratch_dequant_ : nullptr;
    cublasHandle_t cb = use_cublas ? cublas_ : nullptr;

    cuda::PrefillGemm pgemm;
    if (B > 16 && (!slots || B >= slot_pgemm_min_b_)) {
        pgemm.handle = cublas_;
        pgemm.scratch = d_scratch_dequant_;
        pgemm.scratch_bytes = scratch_dequant_bytes_;
    }

    auto scratch_for = [&](const PackedWeight& W) -> void* {
        if (B <= 8 || W.M * W.K > max_dequant_elems_) return nullptr;
        return dq_scratch;
    };
    auto g16 = [&](const PackedWeight& W) { return !opts_.prefill_fp32_accum && W.M <= max_gemm16_m_; };

    // ------------------------------------------------------------------------
    // 1. Attention inputs (DepthAttn + optional Loop Control + Input RMSNorm + Q8_1)
    // ------------------------------------------------------------------------
    const float* x_f32[3] = {nullptr, nullptr, nullptr};
    const block_q8_1* x_q8[3] = {nullptr, nullptr, nullptr};

    if (!st.has_loop_ctrl) {
        if (lw.is_swa) {
            if (lw.has_attn_res_query) {
                std::vector<const float*> states(blocks.rbegin(), blocks.rend());
                states.push_back(cur_in);
                cuda::launch_depth_attn(
                    states.data(), static_cast<int>(states.size()),
                    lw.attn_res_query, d_attn_inp_f32_,
                    lw.attn_norm, d_attn_inp_q8_,
                    n_embd, 1, B, eps, stream_);
            } else {
                cuda::launch_rms_norm_q8_1(
                    cur_in, lw.attn_norm, d_attn_inp_f32_, d_attn_inp_q8_,
                    n_embd, B, eps, stream_);
            }
            for (int j = 0; j < 3; ++j) {
                x_f32[j] = d_attn_inp_f32_;
                x_q8[j] = d_attn_inp_q8_;
            }
        } else {
            const float* pre_norm = nullptr;
            if (lw.has_attn_res_query) {
                std::vector<const float*> states(blocks.rbegin(), blocks.rend());
                states.push_back(cur_in);
                if (!cuda::launch_depth_attn_v2(states.data(), static_cast<int>(states.size()),
                                                lw.attn_res_query, 3,
                                                lw.attn_q_inp_norm, lw.attn_k_inp_norm, lw.attn_v_inp_norm, true,
                                                d_attn_inp_f32_, d_attn_inp_q8_, n_embd, B, eps, stream_)) {
                    cuda::launch_depth_attn(
                        states.data(), static_cast<int>(states.size()),
                        lw.attn_res_query, d_mixed_tmp_,
                        nullptr, nullptr,
                        n_embd, 3, B, eps, stream_);
                    pre_norm = d_mixed_tmp_;
                    cuda::launch_norm_q8_1_multi(
                        pre_norm, lw.attn_q_inp_norm, lw.attn_k_inp_norm, lw.attn_v_inp_norm,
                        d_attn_inp_f32_, d_attn_inp_q8_, 3, n_embd, B, eps, stream_);
                }
            } else {
                cuda::launch_rms_norm_q8_1(cur_in, lw.attn_q_inp_norm, d_attn_inp_f32_ + 0 * B * n_embd, d_attn_inp_q8_ + 0 * B * nb_embd, n_embd, B, eps, stream_);
                cuda::launch_rms_norm_q8_1(cur_in, lw.attn_k_inp_norm, d_attn_inp_f32_ + 1 * B * n_embd, d_attn_inp_q8_ + 1 * B * nb_embd, n_embd, B, eps, stream_);
                cuda::launch_rms_norm_q8_1(cur_in, lw.attn_v_inp_norm, d_attn_inp_f32_ + 2 * B * n_embd, d_attn_inp_q8_ + 2 * B * nb_embd, n_embd, B, eps, stream_);
            }
            for (int j = 0; j < 3; ++j) {
                x_f32[j] = d_attn_inp_f32_ + j * B * n_embd;
                x_q8[j] = d_attn_inp_q8_ + j * B * nb_embd;
            }
        }
    } else {
        const float* inp0 = cur_in;
        const float* inp1 = cur_in;
        const float* inp2 = cur_in;
        if (lw.has_attn_res_query) {
            std::vector<const float*> states(blocks.rbegin(), blocks.rend());
            states.push_back(cur_in);
            int n_q = lw.is_swa ? 1 : 3;
            cuda::launch_depth_attn(
                states.data(), static_cast<int>(states.size()),
                lw.attn_res_query, d_mixed_tmp_,
                nullptr, nullptr,
                n_embd, n_q, B, eps, stream_);
            inp0 = d_mixed_tmp_;
            inp1 = lw.is_swa ? d_mixed_tmp_ : (d_mixed_tmp_ + B * n_embd);
            inp2 = lw.is_swa ? d_mixed_tmp_ : (d_mixed_tmp_ + 2 * B * n_embd);
        }

        // Stage 1: the 4 messages [0..3] (Q, K, V, FFN), unless the pass already computed them, + ctrl_down[0..2]
        if (pass_msg == nullptr) {
            cuda::launch_loop_ctrl_stage1(
                bank_states_rev.data(), static_cast<int>(bank_states_rev.size()),
                lw.loop_msg_query, inp0, inp1, inp2, &lw.ctrl_down[0], lw.ctrl_dtype,
                d_ctrl_msg_, d_ctrl_down_, 4, 3, n_embd, cfg.loop_gate_rank, B, eps, stream_, pgemm, slots);
        } else {
            cuda::launch_loop_ctrl_stage1(
                nullptr, 0, nullptr, inp0, inp1, inp2, &lw.ctrl_down[0], lw.ctrl_dtype,
                const_cast<float*>(pass_msg), d_ctrl_down_, 0, 3, n_embd, cfg.loop_gate_rank, B, eps, stream_,
                cuda::PrefillGemm{}, slots);
        }
        float* const ctrl_msg = pass_msg ? const_cast<float*>(pass_msg) : d_ctrl_msg_;

        const float* nw0 = lw.is_swa ? lw.attn_norm : lw.attn_q_inp_norm;
        const float* nw1 = lw.is_swa ? lw.attn_norm : lw.attn_k_inp_norm;
        const float* nw2 = lw.is_swa ? lw.attn_norm : lw.attn_v_inp_norm;
        cuda::launch_loop_ctrl_stage2_norm_q8_1(
            inp0, inp1, inp2, ctrl_msg, d_ctrl_down_, &lw.ctrl_gain_forget[0], lw.ctrl_dtype,
            nw0, nw1, nw2, d_attn_inp_f32_, d_attn_inp_q8_,
            3, n_embd, cfg.loop_gate_rank, B, eps, stream_, d_ctrl_partial_ss_, d_ctrl_counter_, pgemm, slots);

        for (int j = 0; j < 3; ++j) {
            x_f32[j] = d_attn_inp_f32_ + j * B * n_embd;
            x_q8[j] = d_attn_inp_q8_ + j * B * nb_embd;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Q / Rel / Gate / K / V + Sinks + Dynamic Conv Taps Projections
    // ------------------------------------------------------------------------
    const float *q_in = nullptr, *r_in = nullptr, *gate_ptr = nullptr;
    const float *k_proj = nullptr, *v_proj = nullptr;
    int64_t q_stride = q_dim, r_stride = r_dim, k_stride = kv_dim, v_stride = kv_dim, gate_stride = q_dim;

    if (!st.has_loop_ctrl && lw.attn_qrgkv.is_valid()) {
        cuda::launch_linear(lw.attn_qrgkv, x_f32[0], x_q8[0], d_qrgkv_buf_, B, scratch_for(lw.attn_qrgkv), cb, stream_, g16(lw.attn_qrgkv));
        int64_t stot = 2 * q_dim + r_dim + 2 * kv_dim;
        q_in = d_qrgkv_buf_;
        r_in = d_qrgkv_buf_ + q_dim;
        gate_ptr = d_qrgkv_buf_ + q_dim + r_dim;
        k_proj = d_qrgkv_buf_ + 2 * q_dim + r_dim;
        v_proj = d_qrgkv_buf_ + 2 * q_dim + r_dim + kv_dim;
        q_stride = r_stride = k_stride = v_stride = gate_stride = stot;
    } else {
        const PackedWeight* mw[3] = {&lw.attn_qrg, &lw.wk, &lw.wv};
        const block_q8_1* mx[3] = {x_q8[0], x_q8[1], x_q8[2]};
        float* md[3] = {d_qrgkv_buf_, d_k_, d_v_};
        // Without cuBLAS (decode, verify, small prefill chunks) launch_linear is the same GEMV per matrix, so one
        // launch is bitwise equal; at B > 1 it also spares K and V their 32-CTA launches.
        const bool multi = cb == nullptr && B <= 16 && lw.attn_qrg.is_valid() && lw.wk.is_valid() && lw.wv.is_valid() &&
                           cuda::launch_linear_multi3(mw, mx, md, 3, B, stream_);
        if (multi) {
            const int64_t sqrg = 2 * q_dim + r_dim;
            q_in = d_qrgkv_buf_;
            r_in = d_qrgkv_buf_ + q_dim;
            gate_ptr = d_qrgkv_buf_ + q_dim + r_dim;
            q_stride = r_stride = gate_stride = sqrg;
        } else if (lw.attn_qrg.is_valid()) {
            cuda::launch_linear(lw.attn_qrg, x_f32[0], x_q8[0], d_qrgkv_buf_, B, scratch_for(lw.attn_qrg), cb, stream_, g16(lw.attn_qrg));
            int64_t sqrg = 2 * q_dim + r_dim;
            q_in = d_qrgkv_buf_;
            r_in = d_qrgkv_buf_ + q_dim;
            gate_ptr = d_qrgkv_buf_ + q_dim + r_dim;
            q_stride = r_stride = gate_stride = sqrg;
        } else {
            // Put Q, Rel, Gate into disjoint regions of d_qrgkv_buf_ so Q_out (d_q_) and R_out (d_r_) never alias
            float* buf_q = d_qrgkv_buf_;
            float* buf_r = buf_q + B * q_dim;
            float* buf_g = buf_r + B * r_dim;
            cuda::launch_linear(lw.wq, x_f32[0], x_q8[0], buf_q, B, scratch_for(lw.wq), cb, stream_, g16(lw.wq));
            cuda::launch_linear(lw.wrel, x_f32[0], x_q8[0], buf_r, B, scratch_for(lw.wrel), cb, stream_, g16(lw.wrel));
            cuda::launch_linear(lw.wgate, x_f32[0], x_q8[0], buf_g, B, scratch_for(lw.wgate), cb, stream_, g16(lw.wgate));
            q_in = buf_q;
            r_in = buf_r;
            gate_ptr = buf_g;
        }
        if (!multi) {
            cuda::launch_linear(lw.wk, x_f32[1], x_q8[1], d_k_, B, scratch_for(lw.wk), cb, stream_, g16(lw.wk));
            cuda::launch_linear(lw.wv, x_f32[2], x_q8[2], d_v_, B, scratch_for(lw.wv), cb, stream_, g16(lw.wv));
        }
        k_proj = d_k_;
        v_proj = d_v_;
    }

    // Rows [r0, r0 + n) of the batch, continuing sequence `slot` (0 outside packed prefill: bases already set).
    const int64_t taps_w = static_cast<int64_t>(cfg.n_shortconv_l_cache) * cfg.n_head_kv;
    auto post_proj = [&](bool fuse_small, int64_t r0, int64_t n, int slot) {
        const int64_t co = slot * slot_cf;
        const int64_t ko = slot * kv_slot_bytes;
        return cuda::launch_qkv_post_proj(
            q_in + r0 * q_stride, r_in + r0 * r_stride, d_q_ + r0 * q_dim, d_r_ + r0 * r_dim,
            k_proj + r0 * k_stride, v_proj + r0 * v_stride,
            q_stride, r_stride, k_stride, v_stride,
            lw.attn_q_clip, lw.attn_rel_clip, lw.attn_k_conv, lw.attn_v_conv,
            lw.is_swa ? nullptr : d_k_taps_ + r0 * taps_w, lw.is_swa ? nullptr : d_v_taps_ + r0 * taps_w,
            cp.k_conv + co, cp.v_conv + co, kv.k_cache + ko, kv.v_cache + ko,
            d_pos_ + r0, n, kv.cache_len, lw.is_swa, cfg.n_swa,
            cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_relative, cfg.n_shortconv_l_cache,
            cfg.f_qk_clip, cfg.f_relative_clip, eps,
            cfg.n_log_scale_floor, cfg.f_log_scale_alpha, stream_,
            fuse_small ? &lw.attn_sink_proj : nullptr, fuse_small ? &lw.attn_k_conv_proj : nullptr,
            fuse_small ? &lw.attn_v_conv_proj : nullptr,
            x_f32[0], x_f32[1], x_f32[2], d_sinks_, hist_k, hist_v, opts_.kv_type,
            seq_table(packed ? slot : cur_slot_), bt_width);
    };
    auto post_proj_slots = [&](bool fuse) {
        return cuda::launch_qkv_post_proj_slots(
            q_in, r_in, d_q_, d_r_, k_proj, v_proj, q_stride, r_stride, k_stride, v_stride,
            lw.attn_q_clip, lw.attn_rel_clip, lw.attn_k_conv, lw.attn_v_conv,
            lw.is_swa ? nullptr : d_k_taps_, lw.is_swa ? nullptr : d_v_taps_,
            cp.k_conv, cp.v_conv, kv.k_cache, kv.v_cache, d_pos_, d_slot_ids_, slot_cf, kv_slot_bytes,
            B, kv.cache_len, lw.is_swa, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_relative, cfg.n_shortconv_l_cache,
            cfg.f_qk_clip, cfg.f_relative_clip, eps, cfg.n_log_scale_floor, cfg.f_log_scale_alpha, stream_,
            fuse ? &lw.attn_sink_proj : nullptr, fuse ? &lw.attn_k_conv_proj : nullptr,
            fuse ? &lw.attn_v_conv_proj : nullptr, x_f32[0], x_f32[1], x_f32[2], d_sinks_, opts_.kv_type,
            bt_base, bt_width);
    };
    if (slots) {
        if (!post_proj_slots(true)) {
            cuda::launch_linear(lw.attn_sink_proj, x_f32[0], nullptr, d_sinks_, B, scratch_for(lw.attn_sink_proj), cb, stream_, g16(lw.attn_sink_proj));
            if (!lw.is_swa) {
                cuda::launch_linear(lw.attn_k_conv_proj, x_f32[1], nullptr, d_k_taps_, B, scratch_for(lw.attn_k_conv_proj), cb, stream_, g16(lw.attn_k_conv_proj));
                cuda::launch_linear(lw.attn_v_conv_proj, x_f32[2], nullptr, d_v_taps_, B, scratch_for(lw.attn_v_conv_proj), cb, stream_, g16(lw.attn_v_conv_proj));
            }
            if (!post_proj_slots(false)) throw std::runtime_error("decode_batch: unsupported K/V conv shape");
        }
    } else if (packed || B > 16 || !post_proj(true, 0, B, 0)) {
        // Small batches fold the sink / conv-tap projections into the post-proj launch (prefill keeps cuBLAS);
        // packed prefill projects all rows at once and runs the stateful conv / cache write per segment.
        cuda::launch_linear(lw.attn_sink_proj, x_f32[0], nullptr, d_sinks_, B, scratch_for(lw.attn_sink_proj), cb, stream_, g16(lw.attn_sink_proj));
        if (!lw.is_swa) {
            cuda::launch_linear(lw.attn_k_conv_proj, x_f32[1], nullptr, d_k_taps_, B, scratch_for(lw.attn_k_conv_proj), cb, stream_, g16(lw.attn_k_conv_proj));
            cuda::launch_linear(lw.attn_v_conv_proj, x_f32[2], nullptr, d_v_taps_, B, scratch_for(lw.attn_v_conv_proj), cb, stream_, g16(lw.attn_v_conv_proj));
        }
        if (packed) {
            for (const PackedSegMeta& sg : *packed) post_proj(false, sg.row_off, sg.n_tokens, sg.slot);
        } else {
            post_proj(false, 0, B, 0);
        }
    }

    const int attn_extent = lw.is_swa ? cfg.n_swa : cfg.n_relative_extent;
    const int64_t nb_q = (q_dim + 31) / 32;
    // Prefill Wo goes through cuBLAS on the f32 activations, so the Q8_1 copy is only needed without it.
    const bool wo_q8 = scratch_for(lw.wo) == nullptr;
    // Attention of rows [r0, r0 + n) of sequence `slot` (0 outside packed prefill), keys up to `hint`.
    auto attend = [&](int64_t r0, int64_t n, int slot, int hint) {
        const int64_t ko = slot * kv_slot_bytes;
        const float* q = d_q_ + r0 * q_dim;
        const float* rel = d_r_ + r0 * r_dim;
        const float* sinks = d_sinks_ + r0 * cfg.n_head;
        const float* gate = gate_ptr + r0 * gate_stride;
        float* out_f32 = d_wo_in_f32_ + r0 * q_dim;
        block_q8_1* out_q8 = d_wo_in_q8_ + r0 * nb_q;
        const int32_t* pos = d_pos_ + r0;
        const uint8_t* kc = kv.k_cache + ko;
        const uint8_t* vc = kv.v_cache + ko;
        const int32_t* bt = seq_table(packed ? slot : cur_slot_);
        const bool tiled = !slots && n > 16 && opts_.tiled_prefill_attn && cfg.head_dim == 128 && cfg.n_relative == 16 &&
            cuda::launch_attn_prefill_tiled(
                q, rel, sinks, kc, vc, lw.attn_rel_bias, gate, gate_stride,
                out_f32, wo_q8 ? out_q8 : nullptr, pos, n, kv.cache_len, lw.is_swa, cfg.n_swa,
                cfg.n_head, cfg.n_head_kv, attn_extent, stream_, opts_.kv_type, bt, bt_width);
        if (tiled) return; // gated attention output is already in d_wo_in_f32_
        if (cuda::attn_gqa_supported(cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_relative)) {
            cuda::AttnPlan plan = cuda::attn_gqa_plan(hint, lw.is_swa, cfg.n_swa, n, cfg.n_head, cfg.n_head_kv,
                                                      kFaMaxSplits, fa_max_tok_splits_, opts_.kv_type);
            cuda::AttnSplitPolicy policy;
            if ((n > 1 || slots) && n <= kMaxVerify) {
                // Small batches (speculative verify) reproduce the per-position decode plan exactly.
                policy.enabled = true;
                policy.n_bounds = kNumKvBuckets - 1;
                for (int i = 0; i < policy.n_bounds; ++i) policy.bounds[i] = kKvBucketBound[i];
                policy.full_len = full_cache_len_;
                policy.kv_type = opts_.kv_type;
                plan.share_kv = false;
                plan.n_splits = max_policy_splits();
            }
            // Unpacked small batches keep the Q8_1 copy for the fused Wo + post-conv launch.
            cuda::launch_attn_gqa_gated(
                q, rel, sinks, kc, vc, lw.attn_rel_bias,
                gate, gate_stride, out_f32, (packed && !wo_q8) ? nullptr : out_q8,
                d_fa_split_partial_, d_fa_split_meta_, d_fa_split_counter_,
                pos, n, plan.n_splits, plan.share_kv, kv.cache_len, lw.is_swa, cfg.n_swa,
                cfg.n_head, cfg.n_head_kv, attn_extent, stream_, policy,
                slots ? d_slot_ids_ : nullptr, kv_slot_bytes, opts_.kv_type, slots ? bt_base : bt, bt_width);
        } else {
            if (slots) throw std::runtime_error("decode_batch: attention shape needs k_attn_gqa");
            float* attn_out = d_attn_out_ + r0 * q_dim;
            cuda::launch_inkling2_flash_attn(
                q, rel, sinks, kc, vc, lw.attn_rel_bias,
                attn_out, d_fa_split_partial_, d_fa_split_meta_,
                pos, n, hint, kv.cache_len, lw.is_swa, cfg.n_swa,
                cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_relative,
                attn_extent, stream_, opts_.kv_type, bt, bt_width);
            cuda::launch_sigmoid_mul_q8_1(attn_out, gate, out_f32, out_q8, q_dim, n, gate_stride, stream_);
        }
    };
    if (packed) {
        for (const PackedSegMeta& sg : *packed) attend(sg.row_off, sg.n_tokens, sg.slot, slot_pos(sg.slot) + sg.n_tokens);
    } else {
        attend(0, B, 0, max_ctx_hint);
    }
    const float* attn_residual = nullptr;
    if (st.ip % cfg.attn_res_block_size == 0) {
        blocks.push_back(cur_in);
        attn_residual = nullptr;
    } else {
        attn_residual = cur_in;
    }

    if (slots) {
        if (cb != nullptr || !cuda::launch_linear_conv_residual_slots(lw.wo, d_wo_in_q8_, d_ffn_inp_, B, lw.attn_post_conv,
                                                                      cp.attn_post, attn_residual, cfg.n_shortconv_l_cache,
                                                                      d_slot_ids_, slot_cf, stream_)) {
            cuda::launch_linear(lw.wo, d_wo_in_f32_, d_wo_in_q8_, d_wo_out_, B, scratch_for(lw.wo), cb, stream_, g16(lw.wo));
            cuda::launch_conv_residual_add_slots(d_wo_out_, lw.attn_post_conv, cp.attn_post, attn_residual, d_ffn_inp_,
                                                 n_embd, B, cfg.n_shortconv_l_cache, d_slot_ids_, slot_cf, stream_);
        }
    }
    if (packed) {
        // One Wo GEMM over every row; only the attention post-conv recurrence is per sequence.
        cuda::launch_linear(lw.wo, d_wo_in_f32_, d_wo_in_q8_, d_wo_out_, B, scratch_for(lw.wo), cb, stream_, g16(lw.wo));
        cuda::launch_conv_residual_add_packed(d_wo_out_, lw.attn_post_conv, cp.attn_post, slot_cf, attn_residual, d_ffn_inp_,
                                              n_embd, cfg.n_shortconv_l_cache, conv_segs, n_conv_segs, stream_);
    }
    const bool wo_fused = slots || packed || ((B <= 16) &&
        cuda::launch_linear_conv_residual(lw.wo, d_wo_in_q8_, d_ffn_inp_, B, lw.attn_post_conv, cp.attn_post,
                                          attn_residual, cfg.n_shortconv_l_cache, stream_, hist_ap, recording_));
    if (!wo_fused) {
        if (recording_) throw std::runtime_error("verify: Wo layout has no recording path");
        cuda::launch_linear(lw.wo, d_wo_in_f32_, d_wo_in_q8_, d_wo_out_, B, scratch_for(lw.wo), cb, stream_, g16(lw.wo));
        cuda::launch_conv_residual_add(
            d_wo_out_, lw.attn_post_conv, cp.attn_post, attn_residual, d_ffn_inp_,
            n_embd, B, cfg.n_shortconv_l_cache, stream_);
    }

    // ------------------------------------------------------------------------
    // 4. MoE FFN (DepthAttn + optional Loop Ctrl FFN + Router + Experts + Post-Conv + Res)
    // ------------------------------------------------------------------------
    {
        std::vector<const float*> states(blocks.rbegin(), blocks.rend());
        states.push_back(d_ffn_inp_);
        if (!st.has_loop_ctrl) {
            cuda::launch_depth_attn(
                states.data(), static_cast<int>(states.size()),
                lw.ffn_res_query, d_ffn_norm_f32_,
                lw.ffn_norm, d_ffn_norm_q8_,
                n_embd, 1, B, eps, stream_);
        } else {
            cuda::launch_depth_attn(
                states.data(), static_cast<int>(states.size()),
                lw.ffn_res_query, d_mixed_tmp_,
                nullptr, nullptr,
                n_embd, 1, B, eps, stream_);

            // The FFN message (row 3) was computed together with Q/K/V in step 1.
            float* msg_ffn = (pass_msg ? const_cast<float*>(pass_msg) : d_ctrl_msg_) + 3 * B * n_embd;
            cuda::launch_loop_ctrl_stage1(
                nullptr, 0, nullptr, d_mixed_tmp_, nullptr, nullptr,
                &lw.ctrl_down[3], lw.ctrl_dtype,
                msg_ffn, d_ctrl_down_, 0, 1, n_embd, cfg.loop_gate_rank, B, eps, stream_, pgemm, slots);
            cuda::launch_loop_ctrl_stage2_norm_q8_1(
                d_mixed_tmp_, nullptr, nullptr, msg_ffn, d_ctrl_down_,
                &lw.ctrl_gain_forget[3], lw.ctrl_dtype,
                lw.ffn_norm, nullptr, nullptr,
                d_ffn_norm_f32_, d_ffn_norm_q8_,
                1, n_embd, cfg.loop_gate_rank, B, eps, stream_, d_ctrl_partial_ss_, d_ctrl_counter_, pgemm, slots);
        }
    }

    cuda::launch_moe_router_topk(
        lw.ffn_gate_inp, lw.ffn_exp_probs_b, d_ffn_norm_f32_,
        d_topk_ids_, d_topk_weights_,
        n_embd, cfg.n_expert, cfg.n_expert_used, B, cfg.expert_weights_scale, stream_,
        d_moe_batch_scratch_, d_router_counter_, pgemm);

    if (slots) {
        const int top_k = cfg.n_expert_used;
        if (B >= slot_moe_grouped_min_b_ &&
            cuda::moe_grouped_supported(lw.ffn_gate_up_exps, lw.ffn_down_exps, n_embd, cfg.n_ff, cfg.n_expert)) {
            cuda::launch_moe_ffn_grouped(
                lw.ffn_gate_up_exps, lw.ffn_down_exps, d_ffn_norm_f32_, d_topk_ids_, d_topk_weights_,
                lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out, d_moe_grouped_scratch_,
                n_embd, cfg.n_ff, cfg.n_expert, top_k, B, cfg.n_shortconv_l_cache,
                cfg.situ_beta, cfg.situ_linear_beta, stream_, opts_.prefill_fp32_accum, d_slot_ids_, slot_cf);
        } else {
            // n_tokens = 1 checks only the layout: the slot path takes B up to max_batch_ (> the 16-token dedup
            // limit) and d_moe_counter_ is sized for max(kMaxVerify, max_batch_) tokens.
            if (!cuda::moe_decode_tokens_supported(lw.ffn_gate_up_exps, lw.ffn_down_exps, n_embd, cfg.n_ff, top_k, 1)) {
                throw std::runtime_error("decode_batch: MoE layout has no multi-sequence path");
            }
            cuda::launch_moe_ffn_decode_tokens(
                lw.ffn_gate_up_exps, lw.ffn_down_exps, d_ffn_norm_q8_, d_topk_ids_, d_topk_weights_,
                lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out, d_moe_q8_, d_moe_batch_scratch_, d_moe_counter_,
                n_embd, cfg.n_ff, top_k, B, cfg.n_shortconv_l_cache, cfg.situ_beta, cfg.situ_linear_beta, stream_,
                nullptr, B >= 2 ? d_moe_route_ : nullptr, d_slot_ids_, slot_cf, cfg.n_expert, slot_moe_group_);
        }
    } else if (B <= 16 && cuda::moe_decode_tokens_supported(lw.ffn_gate_up_exps, lw.ffn_down_exps, n_embd, cfg.n_ff,
                                                            cfg.n_expert_used, B)) {
        cuda::launch_moe_ffn_decode_tokens(
            lw.ffn_gate_up_exps, lw.ffn_down_exps,
            d_ffn_norm_q8_, d_topk_ids_, d_topk_weights_,
            lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out,
            d_moe_q8_, d_moe_batch_scratch_, d_moe_counter_,
            n_embd, cfg.n_ff, cfg.n_expert_used, B, cfg.n_shortconv_l_cache,
            cfg.situ_beta, cfg.situ_linear_beta, stream_, hist_fp, B >= 2 ? d_moe_route_ : nullptr,
            nullptr, slot_cf, cfg.n_expert, slot_moe_group_, packed ? conv_segs : nullptr, n_conv_segs);
    } else if (recording_) {
        throw std::runtime_error("verify: MoE layout has no recording path");
    } else if (B == 1 && !packed && weight_supports_fused_moe_decode(lw, n_embd, cfg.n_ff, cfg.n_expert_used)) {
        cuda::launch_moe_ffn_fused_decode(
            lw.ffn_gate_up_exps, lw.ffn_down_exps, lw.ffn_gate_exps, lw.ffn_up_exps,
            d_ffn_norm_q8_, d_topk_ids_, d_topk_weights_,
            lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out,
            d_moe_q8_, d_moe_f32_,
            n_embd, cfg.n_ff, cfg.n_expert_used, cfg.n_shortconv_l_cache,
            cfg.situ_beta, cfg.situ_linear_beta, stream_);
    } else if (B > 16 && cuda::moe_grouped_supported(lw.ffn_gate_up_exps, lw.ffn_down_exps, n_embd, cfg.n_ff, cfg.n_expert)) {
        cuda::launch_moe_ffn_grouped(
            lw.ffn_gate_up_exps, lw.ffn_down_exps, d_ffn_norm_f32_, d_topk_ids_, d_topk_weights_,
            lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out, d_moe_grouped_scratch_,
            n_embd, cfg.n_ff, cfg.n_expert, cfg.n_expert_used, B, cfg.n_shortconv_l_cache,
            cfg.situ_beta, cfg.situ_linear_beta, stream_, opts_.prefill_fp32_accum,
            nullptr, slot_cf, packed ? conv_segs : nullptr, n_conv_segs);
    } else {
        cuda::launch_moe_ffn_batch(
            lw.ffn_gate_up_exps, lw.ffn_down_exps, lw.ffn_gate_exps, lw.ffn_up_exps,
            d_ffn_norm_f32_, d_ffn_norm_q8_, d_topk_ids_, d_topk_weights_,
            lw.ffn_post_conv, cp.ffn_post, d_ffn_inp_, cur_out,
            d_moe_batch_scratch_, d_moe_q8_,
            n_embd, cfg.n_ff, cfg.n_expert_used, B, cfg.n_shortconv_l_cache,
            cfg.situ_beta, cfg.situ_linear_beta, stream_, slot_cf, packed ? conv_segs : nullptr, n_conv_segs);
    }

    if (d_steering_vec_ != nullptr && opts_.steering_layer == st.step_idx) {
        cuda::launch_add_vec_f32(cur_out, d_steering_vec_, opts_.steering_scale, n_embd, B, stream_);
    }
}

// All B rows of output depth attention + output_norm into d_final_hidden_, with the same kernel and arguments as
// the main LM-head path's launch_depth_attn (dst_q8 only adds the quantized copy, so the f32 rows are bitwise the
// same). Runs before any logits work of its forward: the fallback borrows d_attn_inp_q8_ as the fused kernel's
// Q8_1 output, which the logits paths overwrite afterwards.
void InklingEngine::tap_final_hidden(const std::vector<const float*>& out_states, int64_t B) {
    const auto& cfg = weights_.cfg;
    if (cuda::launch_depth_attn_v2(out_states.data(), static_cast<int>(out_states.size()), weights_.output_res_query, 1,
                                   weights_.output_norm, nullptr, nullptr, /*do_norm=*/true, d_final_hidden_,
                                   /*dst_q8=*/nullptr, cfg.n_embd, B, cfg.f_norm_rms_eps, stream_)) {
        return;
    }
    cuda::launch_depth_attn(out_states.data(), static_cast<int>(out_states.size()), weights_.output_res_query,
                            d_final_hidden_, weights_.output_norm, d_attn_inp_q8_, cfg.n_embd, 1, B, cfg.f_norm_rms_eps,
                            stream_);
}

void InklingEngine::run_forward_internal(
        int64_t B, int max_ctx_hint, const SamplerParams* decode_sampler,
        bool compute_logits, bool only_last_logits) {
    const auto& cfg = weights_.cfg;

    cuda::launch_embedding_lookup(weights_.tok_embd, d_tokens_, d_mixed_tmp_, B, stream_);
    cuda::launch_rms_norm(d_mixed_tmp_, weights_.tok_norm, d_embd_out_, cfg.n_embd, B, cfg.f_norm_rms_eps, stream_);
    if (!chunk_overrides_.empty()) {
        for (const auto& ov : chunk_overrides_) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_embd_out_ + static_cast<size_t>(ov.dst_row) * cfg.n_embd,
                ov.embeds,
                static_cast<size_t>(ov.n_tokens) * cfg.n_embd * sizeof(float),
                cudaMemcpyHostToDevice, stream_));
        }
    }

    const float* cur = d_embd_out_;
    std::vector<const float*> blocks;

    if (cfg.n_passes <= 1) {
        for (int s = 0; s < static_cast<int>(exec_plan_.size()); ++s) {
            float* out = d_layer_out_[s];
            run_layer(exec_plan_[s], cur, out, blocks, {}, B, max_ctx_hint);
            cur = out;
        }
    } else {
        int s = 0;
        for (int il = 0; il < cfg.core_start; ++il, ++s) {
            float* out = d_layer_out_[s];
            run_layer(exec_plan_[s], cur, out, blocks, {}, B, max_ctx_hint);
            cur = out;
        }

        const float* prelude = cur;
        const std::vector<const float*> prelude_blocks = blocks;

        for (int pass = 0; pass < cfg.n_passes; ++pass) {
            std::vector<const float*> bank_states_rev;
            if (pass > 0) {
                const float* bank_out = cur;
                size_t skip = prelude_blocks.size() + 1;
                if (blocks.size() > skip) {
                    for (size_t i = blocks.size(); i-- > skip;) {
                        bank_states_rev.push_back(blocks[i]);
                    }
                }
                bank_states_rev.push_back(bank_out);
                cur = prelude;
                blocks = prelude_blocks;
            }
            // pass > 0: the bank is fixed for the whole pass, so all n_core x 4 messages are one launch (one
            // query per CTA). Decode and verify both take this launch, which keeps verify bitwise equal to
            // decode; prefill keeps the per-layer messages so the buffer stays sized for verify batches.
            const bool batched_msg = pass > 0 && d_pass_ctrl_msg_ != nullptr && B <= (slot_mode_ ? pass_msg_rows_ : kMaxVerify) &&
                cuda::launch_depth_attn_v2(bank_states_rev.data(), static_cast<int>(bank_states_rev.size()),
                                           weights_.core_msg_query, 4 * (cfg.core_end - cfg.core_start),
                                           nullptr, nullptr, nullptr, false, d_pass_ctrl_msg_, nullptr,
                                           cfg.n_embd, B, cfg.f_norm_rms_eps, stream_, true);
            for (int ip = cfg.core_start; ip < cfg.core_end; ++ip, ++s) {
                float* out = d_layer_out_[s];
                const float* pmsg = batched_msg ? d_pass_ctrl_msg_ + static_cast<size_t>(ip - cfg.core_start) * 4 * B * cfg.n_embd
                                                : nullptr;
                run_layer(exec_plan_[s], cur, out, blocks, bank_states_rev, B, max_ctx_hint, pmsg);
                cur = out;
            }
        }

        for (int il = cfg.core_end; il < cfg.n_layer_phys; ++il, ++s) {
            float* out = d_layer_out_[s];
            run_layer(exec_plan_[s], cur, out, blocks, {}, B, max_ctx_hint);
            cur = out;
        }
    }

    if (!compute_logits && !decode_sampler && !final_hidden_tap_) return;

    // Final output depth_attn + output_norm + LM Head
    std::vector<const float*> out_states(blocks.rbegin(), blocks.rend());
    out_states.push_back(cur);

    if (!compute_logits && !decode_sampler) {
        tap_final_hidden(out_states, B);
        return;
    }

    const int64_t nb_embd = (cfg.n_embd + 31) / 32;
    if (packed_segs_ != nullptr) {
        if (final_hidden_tap_) tap_final_hidden(out_states, B);
        // Packed prefill: the last row of each segment that asked for logits, as rows 0.. of d_logits_.
        int n_rows = 0;
        std::vector<const float*> row_states(out_states.size());
        for (const PackedSegMeta& sg : *packed_segs_) {
            if (!sg.want_last_logits) continue;
            const int64_t row = sg.row_off + sg.n_tokens - 1;
            for (size_t i = 0; i < out_states.size(); ++i) row_states[i] = out_states[i] + row * cfg.n_embd;
            cuda::launch_depth_attn(
                row_states.data(), static_cast<int>(row_states.size()),
                weights_.output_res_query, d_attn_inp_f32_ + static_cast<int64_t>(n_rows) * cfg.n_embd,
                weights_.output_norm, d_attn_inp_q8_ + static_cast<int64_t>(n_rows) * nb_embd,
                cfg.n_embd, 1, 1, cfg.f_norm_rms_eps, stream_);
            ++n_rows;
        }
        if (n_rows == 0) return;
        cuda::launch_linear(weights_.output, d_attn_inp_f32_, d_attn_inp_q8_, d_logits_, n_rows, nullptr, nullptr, stream_);
        for (int r = 0; r < n_rows; ++r) {
            cuda::launch_softcap_and_sample(
                d_logits_ + static_cast<int64_t>(r) * cfg.n_vocab, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
                0.0f, 0, 1.0f, 0.0f, 0, nullptr, nullptr, false, stream_);
        }
        return;
    }
    if (only_last_logits && B > 1) {
        if (final_hidden_tap_) tap_final_hidden(out_states, B);
        std::vector<const float*> last_states(out_states.size());
        for (size_t i = 0; i < out_states.size(); ++i) {
            last_states[i] = out_states[i] + (B - 1) * cfg.n_embd;
        }
        cuda::launch_depth_attn(
            last_states.data(), static_cast<int>(last_states.size()),
            weights_.output_res_query, d_attn_inp_f32_,
            weights_.output_norm, d_attn_inp_q8_,
            cfg.n_embd, 1, 1, cfg.f_norm_rms_eps, stream_);
        cuda::launch_linear(weights_.output, d_attn_inp_f32_, d_attn_inp_q8_, d_logits_, 1, nullptr, nullptr, stream_);
        cuda::launch_softcap_and_sample(
            d_logits_, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
            decode_sampler ? decode_sampler->temperature : 0.0f,
            decode_sampler ? decode_sampler->top_k : 0,
            decode_sampler ? decode_sampler->top_p : 1.0f,
            decode_sampler ? decode_sampler->min_p : 0.0f,
            decode_sampler ? decode_sampler->seed : 0,
            nullptr, nullptr, false, stream_);
    } else {
        cuda::launch_depth_attn(
            out_states.data(), static_cast<int>(out_states.size()),
            weights_.output_res_query, d_final_hidden_,
            weights_.output_norm, d_attn_inp_q8_,
            cfg.n_embd, 1, B, cfg.f_norm_rms_eps, stream_);

        // decode_batch and verify: one launch_linear over all rows (the K-tiled SoA GEMV takes up to 32 per launch,
        // the LM head gemv_soa_max_rows = 16; per-row arithmetic is that of the 8-row pieces, only the weight re-reads
        // drop: verify B = 9..16 otherwise streams the LM head twice).
        const int64_t lm_rows = (slot_mode_ || recording_) ? B : 8;
        for (int64_t b0 = 0; b0 < B; b0 += lm_rows) {
            int64_t chunk = std::min<int64_t>(lm_rows, B - b0);
            cuda::launch_linear(
                weights_.output,
                d_final_hidden_ + b0 * cfg.n_embd,
                d_attn_inp_q8_ + b0 * nb_embd,
                d_logits_ + b0 * cfg.n_vocab,
                chunk, nullptr, nullptr, stream_);
        }

        const auto has_pen = [](const SamplerParams& sp) {
            return sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f;
        };
        const bool any_pen = slot_mode_ && std::any_of(batch_samplers_->begin(), batch_samplers_->end(), has_pen);
        const bool all_greedy = slot_mode_ && !any_pen &&
                                std::all_of(batch_samplers_->begin(), batch_samplers_->end(),
                                            [](const SamplerParams& sp) { return sp.temperature <= 0.0f; });
        if (all_greedy) {
            cuda::launch_softcap_argmax_rows(d_logits_, cfg.n_vocab_unpadded, cfg.n_vocab, static_cast<int>(B),
                                             cfg.f_final_logit_softcapping, d_batch_tokens_out_, d_moe_batch_scratch_, stream_);
        } else if (slot_mode_) {
            // Row b samples like the B=1 decode graph of its sequence (seeded by its own position).
            for (int64_t b = 0; b < B; ++b) {
                const SamplerParams& sp = (*batch_samplers_)[b];
                if (has_pen(sp)) {
                    sample_penalized_row(d_logits_ + b * cfg.n_vocab, sp, (*batch_slots_)[b], false,
                                         d_batch_tokens_out_ + b, d_pos_ + b, false, nullptr);
                    continue;
                }
                cuda::launch_softcap_and_sample(
                    d_logits_ + b * cfg.n_vocab, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
                    sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                    d_batch_tokens_out_ + b, d_pos_ + b, false, stream_, d_moe_batch_scratch_, d_samp_scratch_);
            }
        } else if (B == 1 && decode_sampler && has_pen(*decode_sampler)) {
            // decode_step: n and (presence, frequency) are read on the device, so the captured graph serves
            // every step of every penalized request.
            sample_penalized_row(d_logits_, *decode_sampler, 0, true, d_sampled_token_, d_pos_, true, d_rng_seed_);
        } else if (B == 1) {
            SamplerParams sp = decode_sampler ? *decode_sampler : SamplerParams{};
            cuda::launch_softcap_and_sample(
                d_logits_, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
                sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                decode_sampler ? d_sampled_token_ : nullptr,
                decode_sampler ? d_pos_ : nullptr,
                decode_sampler != nullptr, stream_,
                d_moe_batch_scratch_, d_samp_scratch_,
                decode_sampler ? d_rng_seed_ : nullptr);
        } else if (verify_argmax_) {
            // Same softcap + two-pass argmax kernels as the B=1 greedy decode path, one row at a time
            for (int64_t b = 0; b < B; ++b) {
                cuda::launch_softcap_and_sample(
                    d_logits_ + b * cfg.n_vocab, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
                    0.0f, 0, 1.0f, 0.0f, 0, d_verify_tok_ + b, nullptr, false, stream_, d_moe_batch_scratch_);
            }
        } else {
            // Note: B>1 row stride is n_vocab if n_vocab != n_vocab_unpadded!
            // Project B rows independently with stride n_vocab to softcap accurately
            for (int64_t b = 0; b < B; ++b) {
                cuda::launch_softcap_and_sample(
                    d_logits_ + b * cfg.n_vocab, cfg.n_vocab_unpadded, 1, cfg.f_final_logit_softcapping,
                    0.0f, 0, 1.0f, 0.0f, 0, nullptr, nullptr, false, stream_);
            }
        }
    }
}

void InklingEngine::forward_batch(
        const std::vector<int32_t>& tokens,
        std::vector<float>* all_logits_host,
        bool only_last_logits) {
    forward_batch_impl(tokens.data(), tokens.size(), nullptr, all_logits_host, only_last_logits);
}

void InklingEngine::forward_batch_impl(
        const int32_t* tokens,
        size_t n_tok,
        const std::vector<EmbedOverride>* overrides,
        std::vector<float>* all_logits_host,
        bool only_last_logits) {
    const auto& cfg = weights_.cfg;
    if (overrides) {
        for (const auto& ov : *overrides) {
            if (ov.offset < 0 || ov.n_tokens < 0 ||
                static_cast<size_t>(ov.offset) + static_cast<size_t>(ov.n_tokens) > n_tok) {
                throw std::runtime_error("prefill_multimodal: override span out of range");
            }
            if (ov.n_tokens > 0 && !ov.embeds) {
                throw std::runtime_error("prefill_multimodal: null embedding pointer");
            }
        }
    }
    if (n_tok == 0) return;

    if (cur_pos_ + static_cast<int>(n_tok) > full_cache_len_) {
        throw std::runtime_error("Context limit exceeded (" + std::to_string(cur_pos_ + n_tok) +
                                 " > " + std::to_string(full_cache_len_) + ")");
    }

    if (all_logits_host) {
        all_logits_host->clear();
        if (!only_last_logits) all_logits_host->resize(n_tok * cfg.n_vocab_unpadded);
    }

    struct OverrideGuard {
        std::vector<ChunkEmbedOverride>& vec;
        ~OverrideGuard() { vec.clear(); }
    } ov_guard{chunk_overrides_};

    // All-token logits need one d_logits_ row per token, so those runs use logits-buffer-sized chunks.
    const int64_t chunk = (all_logits_host && !only_last_logits) ? logits_rows_ : B_max_;
    for (size_t off = 0; off < n_tok; off += chunk) {
        int64_t B = std::min<int64_t>(chunk, n_tok - off);
        bool is_last_chunk = (off + static_cast<size_t>(B) == n_tok);
        chunk_overrides_.clear();
        if (overrides) {
            for (const auto& ov : *overrides) {
                if (ov.n_tokens == 0) continue;
                const int64_t a = std::max<int64_t>(ov.offset, static_cast<int64_t>(off));
                const int64_t b = std::min<int64_t>(static_cast<int64_t>(ov.offset) + ov.n_tokens,
                                                    static_cast<int64_t>(off) + B);
                if (b > a) {
                    chunk_overrides_.push_back({
                        static_cast<int>(a - static_cast<int64_t>(off)),
                        static_cast<int>(b - a),
                        ov.embeds + static_cast<size_t>(a - ov.offset) * cfg.n_embd,
                    });
                }
            }
        }
        if (paged_) {
            paged_prepare(cur_slot_, cur_pos_, static_cast<int>(B));
            paged_upload_tables();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tokens_, tokens + off, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        cuda::launch_fill_iota(d_pos_, cur_pos_, B, stream_);

        bool need_logits = (all_logits_host != nullptr) && (!only_last_logits || is_last_chunk);
        int hint = cur_pos_ + static_cast<int>(B);
        run_forward_internal(B, hint, nullptr, need_logits, only_last_logits);
        chunk_overrides_.clear();

        if (need_logits) {
            if (only_last_logits) {
                all_logits_host->resize(cfg.n_vocab_unpadded);
                CUDA_CHECK(cudaMemcpyAsync(all_logits_host->data(), d_logits_,
                                           cfg.n_vocab_unpadded * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            } else {
                for (int64_t b = 0; b < B; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        all_logits_host->data() + (off + b) * cfg.n_vocab_unpadded,
                        d_logits_ + b * cfg.n_vocab,
                        cfg.n_vocab_unpadded * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_));
                }
            }
        }
        if (chunk_cb_) chunk_cb_(cur_pos_, static_cast<int>(B));
        cur_pos_ += static_cast<int>(B);
        cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::prefill(
        const std::vector<int32_t>& tokens,
        std::vector<float>* last_logits_host,
        std::vector<float>* all_logits_host) {
    prefill_multimodal(tokens, {}, last_logits_host, all_logits_host);
}

void InklingEngine::prefill_multimodal(
        const std::vector<int32_t>& tokens,
        const std::vector<EmbedOverride>& overrides,
        std::vector<float>* last_logits_host,
        std::vector<float>* all_logits_host) {
    const std::vector<EmbedOverride>* ov_ptr = overrides.empty() ? nullptr : &overrides;
    if (all_logits_host) {
        forward_batch_impl(tokens.data(), tokens.size(), ov_ptr, all_logits_host, false);
        if (last_logits_host && !all_logits_host->empty()) {
            const int nv = weights_.cfg.n_vocab_unpadded;
            last_logits_host->assign(all_logits_host->end() - nv, all_logits_host->end());
        }
    } else if (last_logits_host) {
        forward_batch_impl(tokens.data(), tokens.size(), ov_ptr, last_logits_host, true);
    } else {
        forward_batch_impl(tokens.data(), tokens.size(), ov_ptr, nullptr, true);
    }
}

int32_t InklingEngine::decode_step(
        int32_t token,
        const SamplerParams& sampler,
        std::vector<float>* logits_host) {
    if (cur_pos_ >= full_cache_len_) {
        throw std::runtime_error("Context limit exceeded in decode_step");
    }
    if (paged_) {
        // Before any graph capture: the table upload and copy-on-write are host-driven, the graph only reads the
        // table through its fixed device pointer.
        paged_prepare(0, cur_pos_, 1);
        paged_upload_tables();
    }

    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, &token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (sampler.temperature > 0.0f) {
        CUDA_CHECK(cudaMemcpyAsync(d_rng_seed_, &sampler.seed, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
    }
    const bool has_pen = sampler.presence_penalty != 0.0f || sampler.frequency_penalty != 0.0f;
    if (has_pen) {
        ensure_penalty_buffers();
        // The previous decode_step synchronized, so its copy out of h_pen_params_ has completed.
        *h_pen_params_ = make_float2(sampler.presence_penalty, sampler.frequency_penalty);
        CUDA_CHECK(cudaMemcpyAsync(d_pen_params_, h_pen_params_, sizeof(float2), cudaMemcpyHostToDevice, stream_));
    }

    int bucket = kv_bucket_for_pos(cur_pos_);
    int max_hint = max_ctx_hint_for_bucket(bucket);

    // Step-dependent RNG inside k_gpu_sample_stochastic allows CUDA Graph capture even when sampling stochastically!
    bool graph_eligible = can_use_cuda_graph_;

    if (graph_eligible) {
        auto& dg = decode_graphs_[bucket];
        bool match = dg.valid &&
                     dg.captured_temp == sampler.temperature &&
                     dg.captured_top_k == sampler.top_k &&
                     dg.captured_top_p == sampler.top_p &&
                     dg.captured_min_p == sampler.min_p &&
                     dg.captured_penalties == has_pen;
        if (!match) {
            if (dg.exec) { cudaGraphExecDestroy(dg.exec); dg.exec = nullptr; }
            if (dg.graph) { cudaGraphDestroy(dg.graph); dg.graph = nullptr; }
            dg.valid = false;

            // Ensure d_pos_ matches cur_pos_ before capture (wait: capture records kernels reading *d_pos_)
            cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_forward_internal(1, max_hint, &sampler, true, false);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &dg.graph));
            CUDA_CHECK(cudaGraphInstantiate(&dg.exec, dg.graph, nullptr, nullptr, 0));
            dg.captured_temp = sampler.temperature;
            dg.captured_top_k = sampler.top_k;
            dg.captured_top_p = sampler.top_p;
            dg.captured_min_p = sampler.min_p;
            dg.captured_penalties = has_pen;
            dg.valid = true;
            // Notice BeginCapture does NOT execute kernels; now replay immediately!
        }
        CUDA_CHECK(cudaGraphLaunch(dg.exec, stream_));
    } else {
        cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
        run_forward_internal(1, max_hint, &sampler, true, false);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_pinned_token_, d_sampled_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (logits_host) {
        logits_host->resize(weights_.cfg.n_vocab_unpadded);
        CUDA_CHECK(cudaMemcpyAsync(logits_host->data(), d_logits_,
                                   weights_.cfg.n_vocab_unpadded * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    cur_pos_ += 1;
    return *h_pinned_token_;
}

// Points the single-sequence forward machinery (cur_pos_, run_layer's cache bases) at one slot for the duration
// of a prefill, then restores slot 0's view (cur_pos_ and the device position the B=1 decode graph reads).
struct InklingEngine::SlotScope {
    InklingEngine& e;
    int slot;
    int saved_pos0;
    SlotScope(InklingEngine& eng, int s) : e(eng), slot(s), saved_pos0(eng.cur_pos_) {
        if (slot != 0) {
            e.cur_pos_ = e.slot_pos_[slot];
            e.cur_slot_ = slot;
        }
    }
    ~SlotScope() {
        if (slot == 0) return;
        e.slot_pos_[slot] = e.cur_pos_;
        e.cur_pos_ = saved_pos0;
        e.cur_slot_ = 0;
        cuda::launch_fill_iota(e.d_pos_, e.cur_pos_, 1, e.stream_);
    }
};

void InklingEngine::prefill_slot(int slot, const std::vector<int32_t>& tokens, std::vector<float>* last_logits_host) {
    check_slot(slot);
    SlotScope scope(*this, slot);
    prefill(tokens, last_logits_host);
}

void InklingEngine::prefill_slot_chunk(int slot, const int32_t* tokens, int n_tokens,
                                       std::vector<float>* last_logits_host,
                                       const std::vector<EmbedOverride>* overrides) {
    check_slot(slot);
    if (n_tokens <= 0) return;
    SlotScope scope(*this, slot);
    forward_batch_impl(tokens, static_cast<size_t>(n_tokens), overrides, last_logits_host, true);
}

void InklingEngine::prefill_slots_packed(const std::vector<PrefillSegment>& segments,
                                         std::vector<std::vector<float>>* out_logits) {
    if (out_logits) out_logits->clear();
    if (segments.empty()) return;
    uint64_t seen = 0;
    int total = 0;
    for (const PrefillSegment& sg : segments) {
        check_slot(sg.slot);
        if (seen & (1ULL << sg.slot)) {
            throw std::runtime_error("prefill_slots_packed: slot " + std::to_string(sg.slot) + " listed twice");
        }
        seen |= 1ULL << sg.slot;
        if (sg.n_tokens <= 0 || sg.tokens == nullptr) throw std::runtime_error("prefill_slots_packed: empty segment");
        if (slot_pos(sg.slot) + sg.n_tokens > full_cache_len_) {
            throw std::runtime_error("Context limit exceeded (slot " + std::to_string(sg.slot) + ": " +
                                     std::to_string(slot_pos(sg.slot) + sg.n_tokens) + " > " +
                                     std::to_string(full_cache_len_) + ")");
        }
        if (sg.overrides) {
            for (const EmbedOverride& ov : *sg.overrides) {
                if (ov.offset < 0 || ov.n_tokens < 0 || ov.offset + ov.n_tokens > sg.n_tokens) {
                    throw std::runtime_error("prefill_slots_packed: override span out of range");
                }
                if (ov.n_tokens > 0 && !ov.embeds) throw std::runtime_error("prefill_slots_packed: null embedding pointer");
            }
        }
        total += sg.n_tokens;
    }
    if (total > B_max_) {
        throw std::runtime_error("prefill_slots_packed: " + std::to_string(total) + " tokens > prefill chunk " +
                                 std::to_string(B_max_));
    }
    if (segments.size() == 1) {
        const PrefillSegment& sg = segments[0];
        std::vector<float>* logits = nullptr;
        if (out_logits) {
            out_logits->resize(1);
            if (sg.want_last_logits) logits = &(*out_logits)[0];
        }
        prefill_slot_chunk(sg.slot, sg.tokens, sg.n_tokens, logits, sg.overrides);
        return;
    }
    // The DSpark chunk callback reads one sequence's consecutive positions; packed rows belong to several.
    if (chunk_cb_) throw std::runtime_error("prefill_slots_packed: not supported with a chunk callback (DSpark)");

    const auto& cfg = weights_.cfg;
    std::vector<PackedSegMeta> meta;
    meta.reserve(segments.size());
    std::vector<int32_t> h_tok(total), h_pos(total);
    struct PackedGuard {
        InklingEngine& e;
        ~PackedGuard() { e.packed_segs_ = nullptr; e.chunk_overrides_.clear(); }
    } guard{*this};
    chunk_overrides_.clear();
    int row = 0, hint = 1;
    bool any_logits = false;
    for (const PrefillSegment& sg : segments) {
        const int pos0 = slot_pos(sg.slot);
        const bool want = out_logits != nullptr && sg.want_last_logits;
        meta.push_back({sg.slot, row, sg.n_tokens, want});
        any_logits = any_logits || want;
        std::copy(sg.tokens, sg.tokens + sg.n_tokens, h_tok.begin() + row);
        for (int i = 0; i < sg.n_tokens; ++i) h_pos[row + i] = pos0 + i;
        if (sg.overrides) {
            for (const EmbedOverride& ov : *sg.overrides) {
                if (ov.n_tokens > 0) chunk_overrides_.push_back({ov.offset + row, ov.n_tokens, ov.embeds});
            }
        }
        row += sg.n_tokens;
        hint = std::max(hint, pos0 + sg.n_tokens);
    }
    if (paged_) {
        // All segments' blocks or none: a failed allocation must not advance some slots' block maps.
        PagedBlockNeed need;
        for (const PackedSegMeta& m : meta) need += paged_->need_to_reach(m.slot, slot_pos(m.slot) + m.n_tokens);
        if (!paged_->can_allocate(need.full, need.swa)) throw PagedKVOutOfBlocks("prefill_slots_packed: out of K/V blocks");
        for (const PackedSegMeta& m : meta) paged_prepare(m.slot, slot_pos(m.slot), m.n_tokens);
        paged_upload_tables();
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, h_tok.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    packed_segs_ = &meta;
    run_forward_internal(total, hint, nullptr, any_logits, false);
    packed_segs_ = nullptr;

    if (out_logits) {
        out_logits->resize(segments.size());
        const int nv = cfg.n_vocab_unpadded;
        int r = 0;
        for (size_t i = 0; i < meta.size(); ++i) {
            if (!meta[i].want_last_logits) continue;
            (*out_logits)[i].resize(nv);
            CUDA_CHECK(cudaMemcpyAsync((*out_logits)[i].data(), d_logits_ + static_cast<size_t>(r) * cfg.n_vocab,
                                       nv * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            ++r;
        }
    }
    // d_pos_ held the packed positions; slot 0's B=1 decode graph reads its own position from d_pos_[0].
    for (const PackedSegMeta& m : meta) slot_pos_ref(m.slot) += m.n_tokens;
    cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void InklingEngine::decode_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                 const std::vector<SamplerParams>& samplers, std::vector<int32_t>& out_tokens,
                                 const std::vector<bool>* want_logits, std::vector<std::vector<float>>* out_logits) {
    const int B = static_cast<int>(slots.size());
    if (B < 1 || B > max_batch_ || tokens.size() != slots.size() || samplers.size() != slots.size()) {
        throw std::runtime_error("decode_batch: need 1..max_batch rows with one token and sampler each");
    }
    const bool any_logits = want_logits && out_logits &&
                            std::find(want_logits->begin(), want_logits->end(), true) != want_logits->end();
    if (any_logits) {
        if (want_logits->size() != slots.size()) throw std::runtime_error("decode_batch: want_logits needs one entry per row");
        out_logits->resize(slots.size());
    }
    if (max_batch_ == 1) {
        if (slots[0] != 0) check_slot(slots[0]);
        out_tokens.assign(1, decode_step(tokens[0], samplers[0], any_logits && (*want_logits)[0] ? &(*out_logits)[0] : nullptr));
        return;
    }
    uint64_t seen = 0;
    int hint = 1;
    int32_t* h_tok = h_batch_io_;
    int32_t* h_pos = h_batch_io_ + max_batch_;
    int32_t* h_slot = h_batch_io_ + 2 * max_batch_;
    int32_t* h_out = h_batch_io_ + 3 * max_batch_;
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        check_slot(s);
        if (seen & (1ULL << s)) throw std::runtime_error("decode_batch: slot " + std::to_string(s) + " listed twice");
        seen |= 1ULL << s;
        const int pos = slot_pos(s);
        if (pos >= full_cache_len_) throw std::runtime_error("Context limit exceeded in decode_batch (slot " + std::to_string(s) + ")");
        h_tok[b] = tokens[b];
        h_pos[b] = pos;
        h_slot[b] = s;
        hint = std::max(hint, pos + 1);
    }
    if (paged_) {
        PagedBlockNeed need;
        for (int b = 0; b < B; ++b) need += paged_->need_to_reach(slots[b], h_pos[b] + 1);
        if (!paged_->can_allocate(need.full, need.swa)) throw PagedKVOutOfBlocks("decode_batch: out of K/V blocks");
        for (int b = 0; b < B; ++b) paged_prepare(slots[b], h_pos[b], 1);
        paged_upload_tables();
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, h_tok, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, h_slot, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    struct ModeGuard {
        InklingEngine& e;
        ~ModeGuard() { e.slot_mode_ = false; e.batch_samplers_ = nullptr; e.batch_slots_ = nullptr; }
    } guard{*this};
    if (std::any_of(samplers.begin(), samplers.end(), [](const SamplerParams& sp) {
            return sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f;
        })) {
        ensure_penalty_buffers();
    }
    slot_mode_ = true;
    batch_samplers_ = &samplers;
    batch_slots_ = &slots;
    run_forward_internal(B, hint, nullptr, true, false);
    CUDA_CHECK(cudaMemcpyAsync(h_out, d_batch_tokens_out_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (any_logits) {
        // Row b's sampler already softcapped (and penalized) d_logits_ row b in place (stride n_vocab).
        const int nv = weights_.cfg.n_vocab_unpadded;
        for (int b = 0; b < B; ++b) {
            if (!(*want_logits)[b]) continue;
            (*out_logits)[b].resize(nv);
            CUDA_CHECK(cudaMemcpyAsync((*out_logits)[b].data(), d_logits_ + static_cast<size_t>(b) * weights_.cfg.n_vocab,
                                       nv * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
    }
    // d_pos_ held the batch positions; slot 0's B=1 decode graph reads its own position from d_pos_[0].
    cuda::launch_fill_iota(d_pos_, cur_pos_ + (seen & 1ULL ? 1 : 0), 1, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    out_tokens.assign(h_out, h_out + B);
    for (int b = 0; b < B; ++b) slot_pos_ref(slots[b]) += 1;
}

double InklingEngine::bench_decode_loop(int n_gen, const SamplerParams& sampler) {
    // Capture/warmup 3 decode steps first, then time n_gen steps cleanly!
    int32_t tok = 1;
    for (int i = 0; i < 3; ++i) {
        tok = decode_step(tok, sampler, nullptr);
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (can_use_cuda_graph_ && !paged_) { // paged decode maps blocks on the host every step (decode_step)
        CUDA_CHECK(cudaEventRecord(ev0, stream_));
        for (int i = 0; i < n_gen; ++i) {
            if (cur_pos_ >= full_cache_len_) break;
            // Fast loop: zero redundant D2H token copy until end (only next token feedback!)
            CUDA_CHECK(cudaMemcpyAsync(d_tokens_, d_sampled_token_, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
            int bucket = kv_bucket_for_pos(cur_pos_);
            auto& dg = decode_graphs_[bucket];
            if (!dg.valid) {
                // Fallback through decode_step if bucket crossed mid-bench
                decode_step(tok, sampler, nullptr);
            } else {
                CUDA_CHECK(cudaGraphLaunch(dg.exec, stream_));
                cur_pos_ += 1;
            }
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream_));
        CUDA_CHECK(cudaEventSynchronize(ev1));
    } else {
        CUDA_CHECK(cudaEventRecord(ev0, stream_));
        for (int i = 0; i < n_gen; ++i) {
            if (cur_pos_ >= full_cache_len_) break;
            tok = decode_step(tok, sampler, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream_));
        CUDA_CHECK(cudaEventSynchronize(ev1));
    }

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms);
}

double InklingEngine::bench_prefill(int n_prompt) {
    std::vector<int32_t> dummy(n_prompt, 42);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    CUDA_CHECK(cudaEventRecord(ev0, stream_));
    prefill(dummy, nullptr, nullptr);
    CUDA_CHECK(cudaEventRecord(ev1, stream_));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms);
}

void InklingEngine::init_paged_pools() {
    constexpr size_t kSafetyMargin = size_t(512) << 20; // cuBLAS workspaces, lazily loaded kernels, vision scratch
    const double mib = 1024.0 * 1024.0;
    const size_t row = kv_row_bytes_;
    const size_t full_blk = static_cast<size_t>(n_full_layers_) * 2 * kKVBlockSize * row;
    const size_t swa_blk = static_cast<size_t>(n_swa_layers_) * 2 * kKVBlockSize * row;
    const size_t max_full = n_full_layers_ ? static_cast<size_t>(max_batch_) * paged_max_full_blocks_ : 0;
    const size_t max_swa = n_swa_layers_ ? static_cast<size_t>(max_batch_) * paged_swa_ring_ : 0;
    const size_t worst = full_blk * max_full + swa_blk * max_swa;

    const size_t full_bt_n = static_cast<size_t>(max_batch_) * paged_max_full_blocks_;
    const size_t swa_bt_n = static_cast<size_t>(max_batch_) * paged_swa_ring_;
    d_full_bt_ = reinterpret_cast<int32_t*>(alloc_gpu(full_bt_n * sizeof(int32_t)));
    d_swa_bt_ = reinterpret_cast<int32_t*>(alloc_gpu(swa_bt_n * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_full_bt_, 0, full_bt_n * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_swa_bt_, 0, swa_bt_n * sizeof(int32_t)));
    d_full_kv_ptrs_ = reinterpret_cast<uint8_t**>(alloc_gpu(2 * std::max(1, n_full_layers_) * sizeof(uint8_t*)));
    d_swa_kv_ptrs_ = reinterpret_cast<uint8_t**>(alloc_gpu(2 * std::max(1, n_swa_layers_) * sizeof(uint8_t*)));
    for (int i = 0; i < kTableStages; ++i) {
        CUDA_CHECK(cudaHostAlloc(&h_bt_stage_[i], (full_bt_n + swa_bt_n) * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&bt_stage_ev_[i], cudaEventDisableTiming));
    }

    // Sized last, so the vision encoder (loaded before the engine) and every fixed workspace are already resident.
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    // Allocations made after the engine (the DSpark draft) are reserved too: on WSL2 an oversubscribed cudaMalloc
    // does not fail but silently spills to system RAM.
    const size_t reserve = kSafetyMargin + opts_.kv_pool_extra_reserve_bytes;
    size_t budget = opts_.kv_pool_mb > 0 ? static_cast<size_t>(opts_.kv_pool_mb) << 20
                                         : (free_b > reserve ? free_b - reserve : 0);
    budget = std::min(budget, worst);
    // Every position needs one full and (while in the window) one SWA row per layer kind: equal block counts first,
    // then whatever the capped pool leaves goes to the other.
    size_t num_full = 0, num_swa = 0;
    if (full_blk > 0 && swa_blk > 0) {
        const size_t n_eq = budget / (full_blk + swa_blk);
        num_swa = std::min(max_swa, n_eq);
        size_t rem = budget - num_swa * swa_blk;
        num_full = std::min(max_full, rem / full_blk);
        rem -= num_full * full_blk;
        if (num_swa < max_swa) num_swa += std::min(max_swa - num_swa, rem / swa_blk);
    } else if (full_blk > 0) {
        num_full = std::min(max_full, budget / full_blk);
    } else if (swa_blk > 0) {
        num_swa = std::min(max_swa, budget / swa_blk);
    }
    // One forward of B_max_ rows into one slot (+ a copy-on-write tail) must always fit.
    const size_t min_blocks = static_cast<size_t>(kv_blocks_for(B_max_)) + 1;
    if ((n_full_layers_ > 0 && num_full < min_blocks) || (n_swa_layers_ > 0 && num_swa < min_blocks)) {
        const size_t need = (n_full_layers_ ? full_blk : 0) * min_blocks + (n_swa_layers_ ? swa_blk : 0) * min_blocks;
        throw std::runtime_error("paged K/V pool of " + std::to_string(static_cast<long long>(budget / mib)) +
                                 " MiB holds " + std::to_string(num_full) + " full / " + std::to_string(num_swa) +
                                 " SWA blocks, but one " + std::to_string(B_max_) + "-token forward needs " +
                                 std::to_string(min_blocks) + " of each (" +
                                 std::to_string(static_cast<long long>(need / mib + 1)) + " MiB; free VRAM " +
                                 std::to_string(static_cast<long long>(free_b / mib)) +
                                 " MiB); raise --kv-pool-mb or lower --chunk");
    }

    std::vector<uint8_t*> full_ptrs(2 * std::max(1, n_full_layers_), nullptr), swa_ptrs(2 * std::max(1, n_swa_layers_), nullptr);
    int fi = 0, si = 0;
    for (KVState& kv : kv_states_) {
        const size_t bytes = (kv.is_swa ? num_swa : num_full) * kKVBlockSize * row;
        kv.k_cache = reinterpret_cast<uint8_t*>(alloc_gpu(bytes));
        kv.v_cache = reinterpret_cast<uint8_t*>(alloc_gpu(bytes));
        kv_cache_bytes_ += 2 * align_up(bytes, 256);
        if (kv.is_swa) {
            swa_ptrs[si] = kv.k_cache;
            swa_ptrs[n_swa_layers_ + si++] = kv.v_cache;
        } else {
            full_ptrs[fi] = kv.k_cache;
            full_ptrs[n_full_layers_ + fi++] = kv.v_cache;
        }
    }
    CUDA_CHECK(cudaMemcpy(d_full_kv_ptrs_, full_ptrs.data(), full_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_swa_kv_ptrs_, swa_ptrs.data(), swa_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    PagedKVManager::Config pc;
    pc.max_batch = max_batch_;
    pc.max_full_blocks = paged_max_full_blocks_;
    pc.swa_ring_blocks = paged_swa_ring_;
    pc.num_full_blocks = static_cast<int>(num_full);
    pc.num_swa_blocks = static_cast<int>(num_swa);
    pc.n_swa = weights_.cfg.n_swa;
    pc.max_prefix_entries = 32; // each pins a ~3.5 MiB host short-conv snapshot
    paged_ = std::make_unique<PagedKVManager>(pc);
    paged_->set_on_evict([this](uint64_t id) {
        paged_logits_.erase(id);
        auto it = paged_conv_.find(id);
        if (it == paged_conv_.end()) return;
        if (paged_conv_spare_.size() < 4) paged_conv_spare_.push_back(std::move(it->second));
        paged_conv_.erase(it);
    });
}

void InklingEngine::paged_prepare(int slot, int pos, int n) {
    cow_ops_.clear();
    paged_->prepare_write(slot, pos, n, cow_ops_);
    for (const CowCopyOp& op : cow_ops_) {
        const int nl = op.swa ? n_swa_layers_ : n_full_layers_;
        uint8_t** ptrs = op.swa ? d_swa_kv_ptrs_ : d_full_kv_ptrs_;
        cuda::launch_kv_copy_block(ptrs, ptrs + nl, nl, op.src_blk, op.dst_blk, op.n_rows, kv_row_bytes_, stream_);
    }
}

void InklingEngine::paged_upload_tables() {
    // Rows go through a pinned staging buffer that is reused only after its previous upload completed: chunked
    // prefill enqueues the next chunk's table while the GPU may still be reading the last one.
    const size_t full_w = paged_max_full_blocks_, swa_w = paged_swa_ring_;
    int32_t* stage = nullptr;
    int si = 0;
    for (int s = 0; s < max_batch_; ++s) {
        if (!paged_->take_dirty(s)) continue;
        if (!stage) {
            si = bt_stage_next_;
            bt_stage_next_ = (bt_stage_next_ + 1) % kTableStages;
            CUDA_CHECK(cudaEventSynchronize(bt_stage_ev_[si]));
            stage = h_bt_stage_[si];
        }
        int32_t* row = stage + s * (full_w + swa_w);
        paged_->export_full_row(s, row);
        paged_->export_swa_row(s, row + full_w);
        CUDA_CHECK(cudaMemcpyAsync(d_full_bt_ + s * full_w, row, full_w * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_swa_bt_ + s * swa_w, row + full_w, swa_w * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    if (stage) CUDA_CHECK(cudaEventRecord(bt_stage_ev_[si], stream_));
}

PagedKVStats InklingEngine::paged_kv_stats() const { return paged_ ? paged_->stats() : PagedKVStats{}; }

PagedBlockNeed InklingEngine::paged_need_to_reach(int slot, int target_pos) const {
    check_slot(slot);
    return paged_ ? paged_->need_to_reach(slot, std::min(target_pos, full_cache_len_)) : PagedBlockNeed{};
}

PagedBlockNeed InklingEngine::paged_need_fresh(int cached_tokens, int target_pos) const {
    return paged_ ? paged_->need_fresh(cached_tokens, std::min(target_pos, full_cache_len_)) : PagedBlockNeed{};
}

bool InklingEngine::paged_can_allocate(const PagedBlockNeed& need, const std::vector<int32_t>* keep_tokens,
                                       const std::vector<ImageSpanTag>* keep_tags, bool keep_seeded_only) const {
    return !paged_ || paged_->can_allocate_keeping(need.full, need.swa, keep_tokens, keep_tags, keep_seeded_only);
}

bool InklingEngine::paged_can_admit(int prompt_tokens, int cached_tokens) const {
    constexpr int kDecodeHeadroom = kKVBlockSize; // the first decode steps never wait for a block
    return paged_can_allocate(paged_need_fresh(cached_tokens, prompt_tokens + kDecodeHeadroom));
}

int InklingEngine::paged_match_prefix(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags,
                                      bool seeded_only) const {
    return paged_ ? paged_->match_len(tokens, tags, seeded_only) : 0;
}

bool InklingEngine::paged_has_prefix(const std::vector<int32_t>& tokens, int len, const std::vector<ImageSpanTag>& tags) const {
    return paged_ && paged_->has_prefix(tokens, len, tags);
}

int InklingEngine::paged_restore_prefix(int slot, const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags,
                                        std::vector<float>* logits, bool seeded_only) {
    check_slot(slot);
    if (!paged_) return 0;
    if (slot_pos(slot) != 0 || paged_->slot_pos(slot) != 0) reset_slot(slot);
    uint64_t id = 0;
    const int L = paged_->restore_prefix(slot, tokens, tags, &id, seeded_only);
    if (L == 0) return 0;
    auto it = paged_conv_.find(id);
    const auto lg = paged_logits_.find(id);
    const bool whole = L == static_cast<int>(tokens.size());
    if (it == paged_conv_.end() || it->second.size() != conv_slab_bytes_ || (whole && lg == paged_logits_.end())) {
        paged_->reset_slot(slot);
        throw std::runtime_error("paged_restore_prefix: missing short-conv snapshot or logits");
    }
    if (whole && logits) *logits = lg->second;
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_slab_ + slot * slot_conv_floats_, it->second.data(), conv_slab_bytes_,
                                   cudaMemcpyHostToDevice, stream_));
    }
    paged_upload_tables();
    slot_pos_ref(slot) = L;
    if (slot == 0) cuda::launch_fill_iota(d_pos_, cur_pos_, 1, stream_);
    // the snapshot copy must finish before the entry can be evicted
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return L;
}

bool InklingEngine::paged_register_prefix(int slot, const std::vector<int32_t>& tokens, int len,
                                          const std::vector<ImageSpanTag>& tags, std::vector<float> logits,
                                          bool seeded) {
    check_slot(slot);
    // The short-conv state is the slot's current one, so the slot must sit exactly at len.
    if (!paged_ || len < 1 || len != slot_pos(slot) || len > static_cast<int>(tokens.size())) return false;
    if (paged_->has_prefix(tokens, len, tags)) return false;
    PinnedBytes snap;
    if (!paged_conv_spare_.empty()) {
        snap = std::move(paged_conv_spare_.back());
        paged_conv_spare_.pop_back();
    }
    snap.resize(conv_slab_bytes_);
    if (conv_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(snap.data(), d_conv_slab_ + slot * slot_conv_floats_, conv_slab_bytes_,
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    uint64_t id = 0;
    if (!paged_->register_prefix(slot, tokens, len, tags, &id, PrefixMeta{!logits.empty(), seeded})) {
        paged_conv_spare_.push_back(std::move(snap));
        return false;
    }
    paged_conv_[id] = std::move(snap);
    if (!logits.empty()) paged_logits_[id] = std::move(logits);
    return true;
}

size_t InklingEngine::paged_prefix_host_bytes() const {
    size_t n = paged_conv_.size() * conv_slab_bytes_;
    for (const auto& kv : paged_logits_) n += kv.second.size() * sizeof(float);
    return n;
}

bool InklingEngine::paged_check_invariants(std::string* why) const {
    if (!paged_) return true;
    if (!paged_->check_invariants(why)) return false;
    if (paged_conv_.size() != static_cast<size_t>(paged_->stats().prefix_entries)) {
        if (why) *why = "short-conv snapshots != prefix entries";
        return false;
    }
    for (const auto& kv : paged_logits_) {
        if (!paged_conv_.count(kv.first)) {
            if (why) *why = "logits of an evicted prefix entry";
            return false;
        }
    }
    return true;
}

void InklingEngine::paged_clear_prefixes() {
    if (paged_) paged_->clear_prefixes();
}

} // namespace inkling
