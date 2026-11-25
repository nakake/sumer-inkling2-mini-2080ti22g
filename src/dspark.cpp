#include "inkling/dspark.hpp"
#include "inkling/sampling.hpp"
#include "dspark_kernels.cuh"
#include "kernels.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace inkling {

namespace {

uint16_t f32_to_f16_bits(float f) {
    const half h = __float2half(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> tensor_to_f32(const GGUFTensorInfo* t) {
    int64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    std::vector<float> out(static_cast<size_t>(n));
    if (t->type == QuantType::F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(n) * 4);
    } else if (t->type == QuantType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(p[i]);
    } else if (t->type == QuantType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = host_fp16_to_fp32(p[i]);
    } else {
        throw std::runtime_error("DSpark: unsupported dense tensor type for " + t->name);
    }
    return out;
}

} // namespace

void* DSparkDraft::alloc(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, align_up(std::max<size_t>(bytes, 16), 256)));
    allocs_.push_back(p);
    return p;
}

DSparkDraft::DSparkDraft(const std::string& path, InklingEngine& target, const DSparkOptions& opts)
    : tgt_(target), opts_(opts) {
    stream_ = tgt_.stream();
    GGUFFile g(path);
    load(g);
}

DSparkDraft::~DSparkDraft() {
    free_graphs();
    if (h_out_) cudaFreeHost(h_out_);
    for (void* p : allocs_) cudaFree(p);
}

void DSparkDraft::free_graphs() {
    for (auto& g : draft_graphs_) {
        if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    }
    for (auto& g : inject_graphs_) {
        if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    }
}

void DSparkDraft::set_options(const DSparkOptions& o) {
    opts_ = o;
    opts_.max_draft = std::clamp(opts_.max_draft, 1, block_size_ - 1);
    opts_.rescore_k = std::clamp(opts_.rescore_k, 0, kCand);
    free_graphs();
    upload_fuse();
}

std::string DSparkDraft::summary() const {
    std::ostringstream os;
    os << "DSpark draft: layers=" << n_layer_ << " d=" << n_embd_ << " heads=" << n_head_ << "/" << n_head_kv_
       << " ff=" << n_ff_ << " block=" << block_size_ << " markov_rank=" << markov_rank_ << " target_layers=[";
    for (size_t i = 0; i < target_layers_.size(); ++i) os << (i ? "," : "") << target_layers_[i];
    os << "] D=" << opts_.max_draft << " rescore_k=" << opts_.rescore_k << " rows=" << (opts_.block_rows ? "D+1" : "block")
       << " lowrank=" << (opts_.lowrank && lm_ho_.is_valid() ? 1 : 0) << " graph=" << (opts_.use_graph ? 1 : 0) << " adaptive=" << (opts_.adaptive ? 1 : 0)
       << " conf=" << opts_.conf_threshold;
    return os.str();
}

void DSparkDraft::load(const GGUFFile& g) {
    const std::string arch = g.get_str("general.architecture");
    if (arch != "dflash" || !g.has_tensor("markov_w1.weight")) {
        throw std::runtime_error("DSpark: expected a dflash GGUF with markov_w1 (got arch '" + arch + "')");
    }
    const auto& tcfg = tgt_.config();
    n_layer_ = static_cast<int>(g.get_i64("dflash.block_count", 3));
    n_embd_ = static_cast<int>(g.get_i64("dflash.embedding_length", 2304));
    n_ff_ = static_cast<int>(g.get_i64("dflash.feed_forward_length", 9216));
    n_head_ = static_cast<int>(g.get_i64("dflash.attention.head_count", 24));
    n_head_kv_ = static_cast<int>(g.get_i64("dflash.attention.head_count_kv", 8));
    head_dim_ = static_cast<int>(g.get_i64("dflash.attention.key_length", 128));
    eps_ = static_cast<float>(g.get_f64("dflash.attention.layer_norm_rms_epsilon", 1e-6));
    rope_base_ = static_cast<float>(g.get_f64("dflash.rope.freq_base", 1e6));
    block_size_ = static_cast<int>(g.get_i64("dflash.block_size", 8));
    n_swa_ = static_cast<int>(g.get_i64("dflash.attention.sliding_window", 1024));
    markov_rank_ = static_cast<int>(g.get_i64("dflash.dspark.markov_rank", 256));
    softcap_ = static_cast<float>(g.get_f64("dflash.final_logit_softcapping", 30.0));
    for (int64_t v : g.get_i64_arr("dflash.target_layers")) target_layers_.push_back(static_cast<int>(v));
    std::vector<bool> swa_pat = g.get_bool_arr("dflash.attention.sliding_window_pattern");
    if (g.get_bool("dflash.attention.causal", false)) throw std::runtime_error("DSpark: causal drafts are not supported");
    if (g.get_bool("dflash.sample_from_anchor", false)) throw std::runtime_error("DSpark: sample_from_anchor=true is not supported");

    if (n_embd_ != tcfg.n_embd || head_dim_ != 128 || target_layers_.size() != 4 || block_size_ > 8 ||
        n_embd_ % 32 != 0 || n_ff_ % 32 != 0 || n_head_ % n_head_kv_ != 0) {
        throw std::runtime_error("DSpark: draft/target shape mismatch");
    }
    // target_layers are layer *inputs* (llama.cpp embeddings_layer_inp), so id L is the output of step L-1
    for (int id : target_layers_) {
        if (id < 1 || id > tcfg.n_layer_logical) throw std::runtime_error("DSpark: target layer out of range");
        feature_steps_.push_back(id - 1);
    }
    opts_.max_draft = std::clamp(opts_.max_draft, 1, block_size_ - 1);
    opts_.rescore_k = std::clamp(opts_.rescore_k, 0, kCand);

    auto f32_dev = [&](const std::string& name) -> float* {
        const GGUFTensorInfo* t = g.get_tensor(name);
        if (!t) throw std::runtime_error("DSpark: missing tensor " + name);
        std::vector<float> h = tensor_to_f32(t);
        float* d = reinterpret_cast<float*>(alloc(h.size() * 4));
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto f16_dev = [&](const std::string& name) -> half* {
        const GGUFTensorInfo* t = g.get_tensor(name);
        if (!t) throw std::runtime_error("DSpark: missing tensor " + name);
        std::vector<float> h = tensor_to_f32(t);
        std::vector<uint16_t> hb(h.size());
        for (size_t i = 0; i < h.size(); ++i) hb[i] = f32_to_f16_bits(h[i]);
        half* d = reinterpret_cast<half*>(alloc(hb.size() * 2));
        CUDA_CHECK(cudaMemcpy(d, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        return d;
    };
    void* staging = nullptr;
    size_t staging_cap = 0;
    // Q8_0 tensors sharing K, stacked along M into one SoA weight (rows are independent, so one GEMV over the
    // stack equals the separate GEMVs row for row).
    auto q8_soa = [&](const std::vector<std::string>& names) -> PackedWeight {
        std::vector<const GGUFTensorInfo*> ts;
        PackedWeight w;
        w.type = QuantType::SOA_Q8_0;
        for (const auto& name : names) {
            const GGUFTensorInfo* t = g.get_tensor(name);
            if (!t) throw std::runtime_error("DSpark: missing tensor " + name);
            if (t->type != QuantType::Q8_0) throw std::runtime_error("DSpark: expected Q8_0 for " + name);
            if (w.K && w.K != t->dims[0]) throw std::runtime_error("DSpark: stacked tensors differ in K: " + name);
            w.K = t->dims[0];
            w.M += t->dims[1];
            ts.push_back(t);
        }
        w.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K), 16));
        w.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 32) * 2, 4));
        w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * w.M;
        w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * w.M;
        w.qs = alloc(w.qs_slice_bytes);
        w.scales = alloc(w.d_slice_bytes);
        int64_t row = 0;
        for (const GGUFTensorInfo* t : ts) {
            if (t->n_bytes > staging_cap) {
                if (staging) cudaFree(staging);
                staging_cap = t->n_bytes;
                CUDA_CHECK(cudaMalloc(&staging, staging_cap));
            }
            CUDA_CHECK(cudaMemcpy(staging, t->data, t->n_bytes, cudaMemcpyHostToDevice));
            cuda::launch_repack_q8_0_to_soa(staging, static_cast<int8_t*>(w.qs) + row * w.qs_row_bytes,
                                            static_cast<uint8_t*>(w.scales) + row * w.d_row_bytes, t->dims[1], w.K,
                                            w.qs_row_bytes, w.d_row_bytes, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            row += t->dims[1];
        }
        return w;
    };

    {
        const GGUFTensorInfo* t = g.get_tensor("dspark_fuse.weight");
        if (!t) throw std::runtime_error("DSpark: missing dspark_fuse.weight");
        std::vector<float> h = tensor_to_f32(t);
        if (h.size() != 16) throw std::runtime_error("DSpark: dspark_fuse must be 4x4");
        std::memcpy(fuse_, h.data(), sizeof(fuse_));
    }
    d_fuse_w_ = reinterpret_cast<float*>(alloc(16 * sizeof(float)));
    upload_fuse();

    mask_embd_ = f32_dev("mask_embd.weight");
    dspark_norm_ = f32_dev("dspark_norm.weight");
    output_norm_ = f32_dev("output_norm.weight");
    hidden_out_b_ = f32_dev("dspark_hidden_out.bias");
    joint_b_ = f32_dev("joint_proj.bias");
    hidden_out_w_ = f16_dev("dspark_hidden_out.weight");
    joint_w_ = f16_dev("joint_proj.weight");
    markov_w1_ = f16_dev("markov_w1.weight");

    cache_len_ = tgt_.max_context() + block_size_ + 8;
    layers_.resize(n_layer_);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.attn_norm = f32_dev(p + "attn_norm.weight");
        L.ffn_norm = f32_dev(p + "ffn_norm.weight");
        L.dflare_norm = f32_dev(p + "dflare_norm.weight");
        L.q_norm = f32_dev(p + "attn_q_norm.weight");
        L.k_norm = f32_dev(p + "attn_k_norm.weight");
        L.k_ctx_norm = f32_dev(p + "attn_k_ctx_norm.weight");
        L.wqkv = q8_soa({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
        L.wo = q8_soa({p + "attn_output.weight"});
        L.wkv_ctx = q8_soa({p + "attn_k_ctx.weight", p + "attn_v_ctx.weight"});
        L.w_gate_up = q8_soa({p + "ffn_gate.weight", p + "ffn_up.weight"});
        L.w_down = q8_soa({p + "ffn_down.weight"});
        if (L.wqkv.M != (n_head_ + 2 * n_head_kv_) * head_dim_ || L.w_gate_up.M != 2 * n_ff_) {
            throw std::runtime_error("DSpark: unexpected projection shapes");
        }
        L.is_swa = il < static_cast<int>(swa_pat.size()) ? swa_pat[il] : false;
        const size_t kv_bytes = static_cast<size_t>(cache_len_) * n_head_kv_ * head_dim_ * sizeof(half);
        L.k_cache = reinterpret_cast<half*>(alloc(kv_bytes));
        L.v_cache = reinterpret_cast<half*>(alloc(kv_bytes));
    }
    if (staging) cudaFree(staging);

    const int kv_dim = n_head_kv_ * head_dim_;
    const int q_dim = n_head_ * head_dim_;
    const int bs = block_size_;
    const int R = max_rows_;
    const int nb_e = n_embd_ / 32;
    d_feat_ = reinterpret_cast<float*>(alloc(4ULL * R * n_embd_ * 4));
    d_x_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * n_embd_ * 4));
    d_h_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(R) * n_embd_ * 4));
    d_hq_ = reinterpret_cast<block_q8_1*>(alloc(static_cast<size_t>(R) * nb_e * sizeof(block_q8_1)));
    d_qkv_ = reinterpret_cast<float*>(alloc(std::max<size_t>(static_cast<size_t>(R) * 2 * kv_dim,
                                                             static_cast<size_t>(bs) * (q_dim + 2 * kv_dim)) * 4));
    d_q_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * q_dim * 4));
    d_attn_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * q_dim * 4));
    d_attn_q8_ = reinterpret_cast<block_q8_1*>(alloc(static_cast<size_t>(bs) * (q_dim / 32) * sizeof(block_q8_1)));
    d_attn_part_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * q_dim * cuda::kDraftAttnSplits * 4));
    d_attn_meta_ = reinterpret_cast<float2*>(alloc(static_cast<size_t>(bs) * n_head_ * cuda::kDraftAttnSplits * sizeof(float2)));
    d_o_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * n_embd_ * 4));
    d_gu_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * 2 * n_ff_ * 4));
    d_act_q8_ = reinterpret_cast<block_q8_1*>(alloc(static_cast<size_t>(bs) * (n_ff_ / 32) * sizeof(block_q8_1)));
    d_logits_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * tcfg.n_vocab * 4));
    d_scratch_ = reinterpret_cast<float*>(alloc(4096 * 4));
    d_ctl_ = reinterpret_cast<cuda::DraftCtl*>(alloc(sizeof(cuda::DraftCtl)));
    d_inj_ctl_ = reinterpret_cast<cuda::DraftCtl*>(alloc(sizeof(cuda::DraftCtl)));
    d_argmax_ = reinterpret_cast<int32_t*>(alloc(64 * 4));
    d_state_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(markov_rank_) * 4));
    d_extra_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(n_embd_) * 4));
    d_hid_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(n_embd_) * 4 * 2));
    d_hid_q8_ = reinterpret_cast<block_q8_1*>(alloc(static_cast<size_t>(nb_e) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemset(d_extra_, 0, static_cast<size_t>(n_embd_) * 4));
    d_cand_v_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * 512 * 4));
    d_cand_i_ = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(bs) * 512 * 4));
    d_top_v_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(bs) * kCand * 4));
    d_top_i_ = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(bs) * kCand * 4));
    d_plog_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(tcfg.n_vocab) * 4));
    d_m_q8_ = reinterpret_cast<block_q8_1*>(alloc(static_cast<size_t>(markov_rank_ / 32) * sizeof(block_q8_1)));
    if (markov_rank_ % 32 == 0 && tgt_.weights().output.type == QuantType::SOA_Q8_0) build_lowrank_head(g);
    d_out_ = alloc(out_bytes());
    CUDA_CHECK(cudaMemset(d_out_, 0, out_bytes()));
    CUDA_CHECK(cudaHostAlloc(&h_out_, out_bytes(), cudaHostAllocDefault));
}

void DSparkDraft::build_lowrank_head(const GGUFFile& g) {
    // P[v][:] = LM[v] . [W_ho | b_ho] in FP32 (cuBLAS, vocab chunks so the dequantized LM rows stay small)
    const PackedWeight& lm = tgt_.weights().output;
    const int R = markov_rank_, R1 = markov_rank_ + 1, E = n_embd_;
    const int64_t V = lm.M;
    std::vector<float> who = tensor_to_f32(g.get_tensor("dspark_hidden_out.weight")); // [E][R]
    std::vector<float> bho = tensor_to_f32(g.get_tensor("dspark_hidden_out.bias"));   // [E]
    std::vector<float> bext(static_cast<size_t>(E) * R1);
    for (int e = 0; e < E; ++e) {
        std::copy(who.begin() + static_cast<size_t>(e) * R, who.begin() + static_cast<size_t>(e + 1) * R, bext.begin() + static_cast<size_t>(e) * R1);
        bext[static_cast<size_t>(e) * R1 + R] = bho[e];
    }
    lm_ho_.type = QuantType::SOA_Q8_0;
    lm_ho_.K = R;
    lm_ho_.M = V;
    lm_ho_.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(R), 16));
    lm_ho_.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(R / 32) * 2, 4));
    lm_ho_.qs_slice_bytes = static_cast<size_t>(lm_ho_.qs_row_bytes) * V;
    lm_ho_.d_slice_bytes = static_cast<size_t>(lm_ho_.d_row_bytes) * V;
    lm_ho_.qs = alloc(lm_ho_.qs_slice_bytes);
    lm_ho_.scales = alloc(lm_ho_.d_slice_bytes);
    lm_hb_ = reinterpret_cast<float*>(alloc(static_cast<size_t>(V) * 4));
    constexpr int64_t kChunk = 8192;
    float *d_b = nullptr, *d_a = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_b, bext.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_a, static_cast<size_t>(kChunk) * E * 4));
    CUDA_CHECK(cudaMalloc(&d_c, static_cast<size_t>(kChunk) * R1 * 4));
    CUDA_CHECK(cudaMemcpy(d_b, bext.data(), bext.size() * 4, cudaMemcpyHostToDevice));
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("DSpark: cublasCreate failed");
    cublasSetStream(h, stream_);
    cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH); // FP32 accumulate of FP32 inputs, no TF32 shortcuts
    const float one = 1.0f, zero = 0.0f;
    bool ok = true;
    for (int64_t v0 = 0; v0 < V && ok; v0 += kChunk) {
        const int64_t n = std::min(kChunk, V - v0);
        cuda::launch_dequant_soa_q8_0_rows_f32(lm, v0, n, d_a, stream_);
        // row-major C[n][R1] = A[n][E] . B[E][R1]  ==  column-major C^T = B^T . A^T
        ok = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, R1, static_cast<int>(n), E, &one, d_b, R1, d_a, E, &zero, d_c, R1) ==
             CUBLAS_STATUS_SUCCESS;
        cuda::launch_quantize_rows_soa_q8_0(d_c, v0, n, R, lm_ho_, lm_hb_, stream_);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cublasDestroy(h);
    cudaFree(d_b);
    cudaFree(d_a);
    cudaFree(d_c);
    if (!ok) throw std::runtime_error("DSpark: low-rank head GEMM failed");
}

void DSparkDraft::upload_fuse() {
    float w[16];
    if (opts_.fuse_mode == 2) {
        std::memcpy(w, fuse_, sizeof(w));
    } else if (opts_.fuse_mode == 0) {
        for (int j = 0; j < 4; ++j) {
            float mx = -1e30f, s = 0.0f;
            for (int k = 0; k < 4; ++k) mx = std::max(mx, fuse_[j * 4 + k]);
            for (int k = 0; k < 4; ++k) { w[j * 4 + k] = std::exp(fuse_[j * 4 + k] - mx); s += w[j * 4 + k]; }
            for (int k = 0; k < 4; ++k) w[j * 4 + k] /= s;
        }
    } else {
        // softmax over dim 0 of the stored [4][4] (mix index is the column)
        for (int k = 0; k < 4; ++k) {
            float mx = -1e30f, s = 0.0f;
            for (int j = 0; j < 4; ++j) mx = std::max(mx, fuse_[j * 4 + k]);
            float e[4];
            for (int j = 0; j < 4; ++j) { e[j] = std::exp(fuse_[j * 4 + k] - mx); s += e[j]; }
            for (int j = 0; j < 4; ++j) w[k * 4 + j] = e[j] / s;
        }
    }
    // Synchronous: `w` is a stack array and this runs only at load / set_options.
    CUDA_CHECK(cudaMemcpyAsync(d_fuse_w_, w, sizeof(w), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DSparkDraft::inject_body(int row0, int n) {
    for (int off = 0; off < n; off += max_rows_) {
        const int m = std::min(max_rows_, n - off);
        cuda::FeaturePtrs4 fp{};
        for (int k = 0; k < 4; ++k) {
            fp.p[k] = tgt_.layer_output_ptr(feature_steps_[k]) + static_cast<int64_t>(row0 + off) * n_embd_;
        }
        cuda::launch_dspark_fuse(fp, d_fuse_w_, d_feat_, m, n_embd_, opts_.norm_features, eps_, stream_);
        for (int il = 0; il < n_layer_; ++il) {
            Layer& L = layers_[il];
            float* F = d_feat_ + static_cast<int64_t>(il) * m * n_embd_;
            cuda::launch_add_rms_norm_q8_1(F, nullptr, L.dflare_norm, d_h_, d_hq_, n_embd_, m, eps_, stream_);
            cuda::launch_linear(L.wkv_ctx, d_h_, d_hq_, d_qkv_, m, nullptr, nullptr, stream_);
            cuda::launch_head_post(d_qkv_, m, 2 * n_head_kv_ * head_dim_, 0, n_head_kv_, nullptr, L.k_ctx_norm, eps_,
                                   rope_base_, opts_.rope_mode, d_inj_ctl_, off, nullptr, L.k_cache, L.v_cache, stream_);
        }
        // DSpark-head feature of the newest committed position (joint_extra == 0)
        const float* F3_last = d_feat_ + (3LL * m + (m - 1)) * n_embd_;
        cuda::launch_rms_norm(F3_last, dspark_norm_, d_extra_, n_embd_, 1, eps_, stream_);
    }
}

std::vector<float> DSparkDraft::extra_feature() {
    std::vector<float> v(static_cast<size_t>(n_embd_));
    CUDA_CHECK(cudaMemcpyAsync(v.data(), d_extra_, v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return v;
}

void DSparkDraft::capture_context(int L, PinnedBytes& out, const std::vector<float>* extra) {
    // draft caches are linear (cache_len_ > max context), so positions [0, L) are rows [0, L)
    const size_t bytes = static_cast<size_t>(L) * n_head_kv_ * head_dim_ * sizeof(half);
    out.resize(2 * n_layer_ * bytes + static_cast<size_t>(n_embd_) * sizeof(float));
    uint8_t* dst = out.data();
    for (const Layer& l : layers_) {
        CUDA_CHECK(cudaMemcpyAsync(dst, l.k_cache, bytes, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dst + bytes, l.v_cache, bytes, cudaMemcpyDeviceToHost, stream_));
        dst += 2 * bytes;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (extra) {
        std::memcpy(dst, extra->data(), static_cast<size_t>(n_embd_) * sizeof(float));
    } else {
        CUDA_CHECK(cudaMemcpy(dst, d_extra_, static_cast<size_t>(n_embd_) * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

void DSparkDraft::restore_context(int L, const PinnedBytes& in) {
    const size_t bytes = static_cast<size_t>(L) * n_head_kv_ * head_dim_ * sizeof(half);
    if (in.size() != 2 * n_layer_ * bytes + static_cast<size_t>(n_embd_) * sizeof(float)) {
        throw std::runtime_error("DSpark restore_context: size mismatch");
    }
    const uint8_t* src = in.data();
    for (const Layer& l : layers_) {
        CUDA_CHECK(cudaMemcpyAsync(l.k_cache, src, bytes, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(l.v_cache, src + bytes, bytes, cudaMemcpyHostToDevice, stream_));
        src += 2 * bytes;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_extra_, src, static_cast<size_t>(n_embd_) * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DSparkDraft::inject(int pos0, int row0, int n) {
    if (n <= 0) return;
    cuda::DraftCtl c;
    c.pos0 = pos0;
    cuda::launch_set_draft_ctl(d_inj_ctl_, c, stream_);
    const bool graphed = opts_.use_graph && row0 == 0 && n < static_cast<int>(std::size(inject_graphs_));
    if (!graphed) {
        inject_body(row0, n);
        return;
    }
    if (!inject_graphs_[n]) {
        cudaGraph_t gr = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        inject_body(0, n);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&inject_graphs_[n], gr, nullptr, nullptr, 0));
        cudaGraphDestroy(gr);
    }
    CUDA_CHECK(cudaGraphLaunch(inject_graphs_[n], stream_));
}

void DSparkDraft::run_layers(int B, int D) {
    const int kv_dim = n_head_kv_ * head_dim_;
    const int q_dim = n_head_ * head_dim_;
    const int64_t E = n_embd_, nb_e = n_embd_ / 32;
    cuda::launch_add_rms_norm_q8_1(d_x_, nullptr, layers_[0].attn_norm, d_h_, d_hq_, n_embd_, B, eps_, stream_);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[il];
        const bool last = il + 1 == n_layer_;
        cuda::launch_linear(L.wqkv, d_h_, d_hq_, d_qkv_, B, nullptr, nullptr, stream_);
        // Block keys go to the cache slots of the block positions; injections overwrite them once committed.
        cuda::launch_head_post(d_qkv_, B, q_dim + 2 * kv_dim, n_head_, n_head_kv_, L.q_norm, L.k_norm, eps_, rope_base_,
                               opts_.rope_mode, d_ctl_, 0, d_q_, L.k_cache, L.v_cache, stream_);
        // After the last attention only rows 1..D reach the head, so the rest of that layer runs on D rows
        // (row r of the compact buffers is block row r + 1); keys/values above still cover the whole block.
        const int nr = last ? D : B;
        const int64_t r0 = last ? 1 : 0;
        cuda::launch_draft_attn_dev(d_q_ + r0 * q_dim, L.k_cache, L.v_cache, d_attn_, d_attn_q8_, d_attn_part_, d_attn_meta_,
                                    cuda::kDraftAttnSplits, nr, B, n_head_, n_head_kv_, d_ctl_, L.is_swa, n_swa_, stream_);
        cuda::launch_linear(L.wo, d_attn_, d_attn_q8_, d_o_, nr, nullptr, nullptr, stream_);
        cuda::launch_add_rms_norm_q8_1(d_x_ + r0 * E, d_o_, L.ffn_norm, d_h_ + r0 * E, d_hq_ + r0 * nb_e, n_embd_, nr, eps_, stream_);
        cuda::launch_linear(L.w_gate_up, d_h_ + r0 * E, d_hq_ + r0 * nb_e, d_gu_, nr, nullptr, nullptr, stream_);
        cuda::launch_swiglu_q8_1(d_gu_, n_ff_, nr, d_act_q8_, stream_);
        cuda::launch_linear(L.w_down, nullptr, d_act_q8_, d_o_, nr, nullptr, nullptr, stream_);
        // residual + the next layer's attn_norm (or the final output_norm) in one pass
        const float* next_norm = last ? output_norm_ : layers_[il + 1].attn_norm;
        cuda::launch_add_rms_norm_q8_1(d_x_ + r0 * E, d_o_, next_norm, d_h_ + r0 * E, d_hq_ + r0 * nb_e, n_embd_, nr, eps_, stream_);
    }
}

void DSparkDraft::draft_body(int D) {
    const auto& tcfg = tgt_.config();
    const auto& tw = tgt_.weights();
    const int B = opts_.block_rows ? std::min(block_size_, D + 1) : block_size_;
    const int32_t* d_anchor = reinterpret_cast<const int32_t*>(d_ctl_); // DraftCtl::anchor is the first member
    const int nb_e = n_embd_ / 32;
    const int nv = tcfg.n_vocab_unpadded;

    cuda::launch_embedding_lookup(tw.tok_embd, d_anchor, d_x_, 1, stream_);
    if (opts_.embed_norm && tw.tok_norm) cuda::launch_rms_norm(d_x_, tw.tok_norm, d_x_, n_embd_, 1, eps_, stream_);
    cuda::launch_broadcast_rows(mask_embd_, d_x_ + n_embd_, B - 1, n_embd_, stream_);

    // rows 1..D carry the predictions (slot 0 is the committed anchor); d_h_ / d_hq_ hold output_norm(x)
    run_layers(B, D);

    auto finalize_exact = [&](int i, const float* logits_row) {
        // softcap in place (no argmax), then the top candidates of the exact logits give q_i / conf_i
        cuda::launch_softcap_and_sample(const_cast<float*>(logits_row), nv, 1, softcap_, 0.0f, 0, 1.0f, 0.0f, 0, nullptr,
                                        nullptr, false, stream_, d_scratch_ + 4 * markov_rank_);
        cuda::launch_topk_rows(logits_row, tcfg.n_vocab, 1, nv, kCand, d_cand_v_, d_cand_i_, d_top_i_ + i * kCand,
                               d_top_v_ + i * kCand, stream_);
        cuda::launch_rescore_finalize(tw.output, d_top_i_ + i * kCand, d_top_v_ + i * kCand, kCand, nullptr, false,
                                      softcap_, d_ctl_, i, nullptr, out_tok() + i, out_ids() + i * kCand,
                                      out_q() + i * kCand, out_conf() + i, stream_);
    };

    if (opts_.markov_mode == 0) {
        cuda::launch_linear(tw.output, d_h_ + n_embd_, d_hq_ + nb_e, d_logits_, D, nullptr, nullptr, stream_);
        for (int i = 0; i < D; ++i) finalize_exact(i, d_logits_ + static_cast<int64_t>(i) * tcfg.n_vocab);
        return;
    }
    const int R = markov_rank_;
    CUDA_CHECK(cudaMemsetAsync(d_state_, 0, static_cast<size_t>(R) * 4, stream_));
    float* joint_out = d_scratch_;           // [3R]
    float* scores = d_scratch_ + 3 * R;      // [K]
    float* delta = d_hid_ + n_embd_;         // [E] W_ho * markov + b_ho
    if (opts_.joint_extra == 1) {
        cuda::launch_embedding_lookup(tw.tok_embd, d_anchor, d_extra_, 1, stream_);
    } else if (opts_.joint_extra == 2) {
        CUDA_CHECK(cudaMemsetAsync(d_extra_, 0, static_cast<size_t>(n_embd_) * 4, stream_));
    }
    const int K = opts_.rescore_k;
    const bool rescore = K > 0 && opts_.markov_hidden == 0 && tw.output.type == QuantType::SOA_Q8_0;
    const bool lowrank = K == 0 && opts_.lowrank && opts_.markov_hidden == 0 && lm_ho_.is_valid();
    if (lowrank) {
        // logits_i = LM . h_i + P . markov_i + c: the D base rows in one LM pass, then one small GEMV per slot
        cuda::launch_linear(tw.output, d_h_ + n_embd_, d_hq_ + nb_e, d_logits_, D, nullptr, nullptr, stream_);
        for (int i = 0; i < D; ++i) {
            const int32_t* prev = (i == 0) ? d_anchor : (out_tok() + i - 1);
            const float* hid_i = d_h_ + static_cast<int64_t>(i + 1) * n_embd_;
            const float* ja = opts_.joint_swap ? d_extra_ : hid_i;
            const float* jb = opts_.joint_swap ? hid_i : d_extra_;
            float* row = d_logits_ + static_cast<int64_t>(i) * tcfg.n_vocab;
            cuda::launch_markov_joint(d_state_, markov_w1_, prev, ja, jb, joint_w_, joint_out, R, n_embd_, stream_);
            cuda::launch_markov_update_q8(joint_out, joint_b_, d_state_, d_m_q8_, R, stream_);
            cuda::launch_linear(lm_ho_, nullptr, d_m_q8_, d_plog_, 1, nullptr, nullptr, stream_);
            cuda::launch_combine_softcap(row, d_plog_, lm_hb_, nv, softcap_, stream_);
            cuda::launch_topk_rows(row, tcfg.n_vocab, 1, nv, kCand, d_cand_v_, d_cand_i_, d_top_i_ + i * kCand,
                                   d_top_v_ + i * kCand, stream_);
            cuda::launch_rescore_finalize(tw.output, d_top_i_ + i * kCand, d_top_v_ + i * kCand, kCand, nullptr, false,
                                          softcap_, d_ctl_, i, nullptr, out_tok() + i, out_ids() + i * kCand,
                                          out_q() + i * kCand, out_conf() + i, stream_);
        }
        return;
    }
    if (rescore) {
        cuda::launch_linear(tw.output, d_h_ + n_embd_, d_hq_ + nb_e, d_logits_, D, nullptr, nullptr, stream_);
        cuda::launch_topk_rows(d_logits_, tcfg.n_vocab, D, nv, K, d_cand_v_, d_cand_i_, d_top_i_, d_top_v_, stream_);
    }
    for (int i = 0; i < D; ++i) {
        const int32_t* prev = (i == 0) ? d_anchor : (out_tok() + i - 1);
        const float* hid_i = d_h_ + static_cast<int64_t>(i + 1) * n_embd_;
        const float* x_i = d_x_ + static_cast<int64_t>(i + 1) * n_embd_;
        const float* hid_src = (opts_.markov_hidden == 1) ? x_i : hid_i;
        const float* ja = opts_.joint_swap ? d_extra_ : hid_src;
        const float* jb = opts_.joint_swap ? hid_src : d_extra_;
        cuda::launch_markov_joint(d_state_, markov_w1_, prev, ja, jb, joint_w_, joint_out, R, n_embd_, stream_);
        cuda::launch_markov_hidden(joint_out, joint_b_, d_state_, hidden_out_w_, hidden_out_b_, delta, R, n_embd_, stream_);
        if (rescore) {
            // logits(h + delta) = base + LM . delta on the candidates
            cuda::launch_rescore_finalize(tw.output, d_top_i_ + i * K, d_top_v_ + i * K, K, delta, true, softcap_, d_ctl_, i,
                                          scores, out_tok() + i, out_ids() + i * kCand, out_q() + i * kCand,
                                          out_conf() + i, stream_);
            continue;
        }
        if (opts_.markov_hidden == 1) {
            cuda::launch_add2_bias(x_i, delta, nullptr, d_hid_, n_embd_, stream_);
            cuda::launch_rms_norm_q8_1(d_hid_, output_norm_, d_hid_, d_hid_q8_, n_embd_, 1, eps_, stream_);
        } else {
            cuda::launch_add2_bias(hid_i, delta, nullptr, d_hid_, n_embd_, stream_);
            cuda::launch_quantize_q8_1(d_hid_, d_hid_q8_, n_embd_, 1, stream_);
        }
        cuda::launch_linear(tw.output, d_hid_, d_hid_q8_, d_logits_, 1, nullptr, nullptr, stream_);
        finalize_exact(i, d_logits_);
    }
}

const DraftBlock& DSparkDraft::draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp, uint64_t seed) {
    const int D = opts_.max_draft;
    cuda::DraftCtl c;
    c.anchor = anchor;
    c.pos0 = anchor_pos;
    if (sp && sp->temperature > 0.0f) {
        c.temperature = sp->temperature;
        c.top_k = sp->top_k;
        c.top_p = sp->top_p;
        c.min_p = sp->min_p;
    }
    c.seed_lo = static_cast<uint32_t>(seed);
    c.seed_hi = static_cast<uint32_t>(seed >> 32);
    cuda::launch_set_draft_ctl(d_ctl_, c, stream_);
    if (opts_.use_graph) {
        if (!draft_graphs_[D]) {
            cudaGraph_t gr = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            draft_body(D);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&draft_graphs_[D], gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
        }
        CUDA_CHECK(cudaGraphLaunch(draft_graphs_[D], stream_));
    } else {
        draft_body(D);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_out_, d_out_, out_bytes(), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t* h_tok = static_cast<const int32_t*>(h_out_);
    const float* h_conf = static_cast<const float*>(h_out_) + block_size_;
    const int32_t* h_ids = static_cast<const int32_t*>(h_out_) + 2 * block_size_;
    const float* h_q = static_cast<const float*>(h_out_) + 2 * block_size_ + block_size_ * kCand;
    const int K = (opts_.markov_mode != 0 && opts_.rescore_k > 0 && opts_.markov_hidden == 0 &&
                   tgt_.weights().output.type == QuantType::SOA_Q8_0) ? opts_.rescore_k : kCand;
    result_.K = K;
    result_.tokens.assign(h_tok, h_tok + D);
    result_.conf.assign(h_conf, h_conf + D);
    result_.cand_ids.resize(static_cast<size_t>(D) * K);
    result_.cand_q.resize(static_cast<size_t>(D) * K);
    for (int i = 0; i < D; ++i) {
        std::copy(h_ids + i * kCand, h_ids + i * kCand + K, result_.cand_ids.begin() + i * K);
        std::copy(h_q + i * kCand, h_q + i * kCand + K, result_.cand_q.begin() + i * K);
    }
    return result_;
}

namespace {

// EWMA of tokens per millisecond; samples above `outlier_ms` (graph captures, host hiccups) are dropped.
constexpr int kProbeSteps = 4;
constexpr double kGateMargin = 0.9;

struct RateEwma {
    double rate = 0.0;
    int n = 0;
    void add(double tokens, double ms) {
        if (ms <= 0.0 || ms > 60.0) return;
        const double r = tokens / ms;
        rate = n == 0 ? r : 0.7 * rate + 0.3 * r;
        ++n;
    }
};

} // namespace

DSparkStats speculative_generate(InklingEngine& eng, DSparkDraft& dsp, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const std::function<bool(int32_t)>& emit) {
    return speculative_generate(eng, dsp, first_tok, max_new, sp, SpecOptions{},
                                [&](int32_t t, const TokenLogprob*) { return emit(t); });
}

DSparkStats speculative_generate(InklingEngine& eng, DSparkDraft& dsp, int32_t first_tok, int max_new,
                                 const SamplerParams& sp, const SpecOptions& opts,
                                 const std::function<bool(int32_t, const TokenLogprob*)>& emit) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    DSparkStats st;
    const DSparkOptions& o = dsp.options();
    const bool greedy = sp.temperature <= 0.0f;
    const int nv = eng.config().n_vocab_unpadded;
    std::mt19937_64 rng(sp.seed ^ 0x2545F4914F6CDD1DULL);
    std::vector<float> logits;
    std::vector<SparseDist> q;
    RateEwma rate_dec, rate_spec;
    int off_left = 0;     // plain-decode steps left before the next drafting probe
    int probe_left = kProbeSteps; // drafting steps before the gate may switch drafting off (one unlucky block
                                  // in a probe would otherwise send a good span straight back to plain decode)
    int64_t step = 0;

    // Host rows: the verify rows come back to the host and are processed one by one in commit order (row i
    // depends on the tokens committed before it). Without these the GPU argmax / plain rejection path is kept.
    SpecRowPolicy* const pol = opts.policy;
    const bool pen = !pol && (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
    const bool want_lp = opts.top_logprobs >= 0;
    const bool host_rows = pol || pen || want_lp;
    SamplerParams dec_sp = sp; // plain decode steps: a policy applies its penalties on the host row itself
    if (pol) dec_sp.presence_penalty = dec_sp.frequency_penalty = 0.0f;
    std::vector<int32_t> pen_counts, pen_ids;
    std::vector<float> work, scratch;
    SparseDist pd;
    std::vector<int32_t> out_tok;
    std::vector<TokenLogprob> out_lp;
    // Same arithmetic as k_apply_penalties (sampler.cu): logit - (freq * count + pres), unfused. This file is not
    // built with FMA contraction (only sampling.cpp gets -march=native), so the rows match decode_step's bitwise.
    auto apply_pen = [&](float* row) {
        for (int32_t id : pen_ids) {
            row[id] = row[id] - (sp.frequency_penalty * static_cast<float>(pen_counts[id]) + sp.presence_penalty);
        }
    };
    // A committed token is penalized from the next row on; the engine's slot-0 counts track the host ones so a
    // plain decode_step in between applies exactly the same penalties.
    auto commit = [&](int32_t t) {
        if (pol) {
            pol->commit(t);
            return;
        }
        if (!pen || t < 0 || t >= nv || (opts.is_special && opts.is_special(t))) return;
        if (pen_counts.empty()) pen_counts.assign(static_cast<size_t>(nv), 0);
        if (pen_counts[t]++ == 0) pen_ids.push_back(t);
        eng.record_penalty_token(0, t);
    };

    auto put = [&](int32_t t, const TokenLogprob* lp) {
        ++st.tokens;
        return emit(t, lp) && st.tokens < max_new;
    };
    int32_t anchor = first_tok;
    bool go = max_new > 0 && put(anchor, opts.first_lp);
    // The policy sampled (and recorded) first_tok itself; penalties count it before the second token's row.
    if (go && !pol) commit(anchor);
    while (go) {
        const int p = eng.current_pos();
        const int room = eng.max_context() - p; // rows the target can still take
        if (room < 1) break;
        const int remaining = static_cast<int>(max_new - st.tokens);
        bool drafting = room >= 2 && remaining >= 2;
        if (drafting && o.adaptive && off_left > 0) {
            if (--off_left == 0) probe_left = kProbeSteps;
            drafting = false;
        }
        const auto t0 = clk::now();
        int d_eff = 0;
        const DraftBlock* blk = nullptr;
        if (drafting) {
            blk = &dsp.draft_block(anchor, p, greedy ? nullptr : &sp, rng());
            d_eff = static_cast<int>(blk->tokens.size());
            if (o.adaptive) {
                double c = 1.0;
                d_eff = 0;
                for (float ci : blk->conf) {
                    c *= ci;
                    if (c < o.conf_threshold) break;
                    ++d_eff;
                }
            }
            d_eff = std::min({d_eff, remaining - 1, room - 1});
        }
        const auto t1 = clk::now();
        if (drafting) {
            st.draft_ms += ms_since(t0, t1);
            ++st.draft_calls;
        }

        if (d_eff == 0) {
            SamplerParams s = dec_sp;
            s.seed = sp.seed + static_cast<uint64_t>(step) * 1315423911ULL; // same schedule as the plain loop
            int32_t next;
            std::optional<TokenLogprob> lp;
            if (!host_rows) {
                next = eng.decode_step(anchor, s, nullptr);
            } else {
                // decode_step applies the GPU penalties (recorded by commit) and returns the processed row.
                const int32_t g = eng.decode_step(anchor, s, (pol || want_lp) ? &work : nullptr);
                next = pol ? pol->pick(work, g, s.seed) : g;
                if (!pol) commit(next);
                if (want_lp) lp = compute_token_logprob(work, next, opts.top_logprobs);
            }
            dsp.inject(p, 0, 1);
            const auto t2 = clk::now();
            st.decode_ms += ms_since(t1, t2);
            ++st.decode_steps;
            rate_dec.add(1.0, ms_since(t1, t2));
            if (drafting) rate_spec.add(1.0, ms_since(t0, t2));
            anchor = next;
            go = put(anchor, lp ? &*lp : nullptr);
        } else {
            std::vector<int32_t> block(1 + d_eff);
            block[0] = anchor;
            std::copy(blk->tokens.begin(), blk->tokens.begin() + d_eff, block.begin() + 1);
            if (!greedy) {
                q.resize(d_eff);
                for (int i = 0; i < d_eff; ++i) {
                    q[i].ids.assign(blk->cand_ids.begin() + i * blk->K, blk->cand_ids.begin() + (i + 1) * blk->K);
                    q[i].probs.assign(blk->cand_q.begin() + i * blk->K, blk->cand_q.begin() + (i + 1) * blk->K);
                }
            }
            int n = 0;
            int32_t next = 0;
            if (!host_rows && greedy) {
                const std::vector<int32_t> tgt = eng.verify_tokens(block);
                while (n < d_eff && block[1 + n] == tgt[n]) ++n;
                next = tgt[n];
            } else if (!host_rows) {
                eng.verify_tokens_logits(block, logits);
                n = speculative_accept_block(logits.data(), nv, block.data() + 1, q.data(), d_eff, sp, rng, &next);
            } else {
                // Row i is the target's prediction after block[i]; every token before it is committed by now.
                eng.verify_tokens_logits(block, logits);
                out_tok.clear();
                out_lp.clear();
                const uint64_t seed = sp.seed + static_cast<uint64_t>(step) * 1315423911ULL;
                for (int i = 0; i <= d_eff; ++i) {
                    float* row = logits.data() + static_cast<size_t>(i) * nv;
                    int32_t t;
                    bool accepted;
                    if (greedy) {
                        // The plain loop's row and pick; pick() takes a vector, logprobs read the processed row.
                        if (pol) {
                            work.assign(row, row + nv);
                            const int32_t g = static_cast<int32_t>(std::max_element(work.begin(), work.end()) - work.begin());
                            t = pol->pick(work, g, seed);
                        } else {
                            if (pen) apply_pen(row);
                            t = static_cast<int32_t>(std::max_element(row, row + nv) - row);
                            commit(t);
                            if (want_lp) work.assign(row, row + nv);
                        }
                        accepted = i < d_eff && block[1 + i] == t;
                    } else {
                        const std::vector<int32_t>* allowed = nullptr;
                        if (pol) {
                            allowed = pol->prepare(row, nv);
                            build_masked_target_dist(row, nv, allowed, sp, scratch, pd);
                        } else {
                            if (pen) apply_pen(row);
                            build_target_dist(row, nv, sp, pd);
                        }
                        if (i < d_eff) {
                            accepted = speculative_accept_token(pd, q[i], block[1 + i], rng, &t);
                        } else {
                            t = pd.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
                            accepted = false;
                        }
                        commit(t);
                        if (want_lp) work.assign(row, row + nv);
                    }
                    out_tok.push_back(t);
                    if (want_lp) out_lp.push_back(compute_token_logprob(work, t, opts.top_logprobs));
                    if (!accepted) {
                        n = i;
                        next = t;
                        break;
                    }
                }
            }
            eng.accept_verified(n + 1);
            dsp.inject(p, 0, n + 1);
            const auto t2 = clk::now();
            st.verify_ms += ms_since(t1, t2);
            ++st.steps;
            st.drafted += d_eff;
            st.accepted += n;
            rate_spec.add(n + 1.0, ms_since(t0, t2));
            auto lp_of = [&](int i) { return want_lp ? &out_lp[static_cast<size_t>(i)] : nullptr; };
            for (int i = 0; i < n && go; ++i) go = put(block[1 + i], lp_of(i));
            if (go) go = put(next, lp_of(n));
            anchor = next;
        }
        // Drafting is clearly not paying for itself on this span: decode plainly and probe again later.
        if (drafting && probe_left > 0) --probe_left;
        if (o.adaptive && drafting && probe_left == 0 && rate_dec.n > 0 && rate_spec.n > 0 &&
            rate_spec.rate < kGateMargin * rate_dec.rate) {
            off_left = o.probe_interval;
        }
        ++step;
    }
    return st;
}

} // namespace inkling
