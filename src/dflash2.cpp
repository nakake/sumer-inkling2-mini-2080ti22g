#include "inkling/dflash2.hpp"
#include "dflash2_kernels.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace inkling {

namespace {

int ring_len_for(int window, int block) {
    int r = 1;
    while (r < window + block) r <<= 1;
    return r;
}

} // namespace

DraftArch draft_arch(const std::string& path) {
    GGUFFile g(path);
    const std::string arch = g.get_str("general.architecture");
    if (arch == "dflash") return DraftArch::DSpark;
    if (arch == "dflash2") return DraftArch::DFlash2;
    throw std::runtime_error("draft model " + path + ": unsupported general.architecture '" + arch +
                             "' (expected dflash = DSpark or dflash2 = DFlash2)");
}

std::unique_ptr<DraftModel> load_draft_model(const std::string& path, InklingEngine& target, const DSparkOptions& opts,
                                             const DFlash2Options& d2, bool max_draft_explicit) {
    if (draft_arch(path) == DraftArch::DSpark) return std::make_unique<DSparkDraft>(path, target, opts);
    DSparkOptions o = opts;
    if (!max_draft_explicit) o.max_draft = DFlash2Draft::kDefaultMaxDraft;
    return std::make_unique<DFlash2Draft>(path, target, o, d2);
}

std::unique_ptr<DraftModel> load_draft_model(const std::string& path, InklingEngine& target, const DSparkOptions& opts,
                                             bool max_draft_explicit) {
    return load_draft_model(path, target, opts, DFlash2Options{}, max_draft_explicit);
}

DFlash2Draft::DFlash2Draft(const std::string& path, InklingEngine& target, const DSparkOptions& opts,
                           const DFlash2Options& d2)
    : tgt_(target), opts_(opts), stream_(target.stream()), arena_("DFlash2", target.stream()) {
    GGUFFile g(path);
    load(g, d2);
    // As DSparkDraft: the engine writes prefill final hiddens only while its tap is on; turn it off only if we turned it on.
    for (int k = 0; k < static_cast<int>(target_layers_.size()); ++k) {
        if (uses_final_hidden(k)) {
            if (!tgt_.final_hidden_tap()) {
                tgt_.set_final_hidden_tap(true);
                owns_tap_ = true;
            }
            break;
        }
    }
}

DFlash2Draft::~DFlash2Draft() {
    if (owns_tap_) tgt_.set_final_hidden_tap(false);
    free_graphs();
    if (h_out_) cudaFreeHost(h_out_);
}

void DFlash2Draft::free_graphs() {
    for (auto& gr : draft_graphs_) {
        if (gr) { cudaGraphExecDestroy(gr); gr = nullptr; }
    }
    for (auto& gr : inject_graphs_) {
        if (gr) { cudaGraphExecDestroy(gr); gr = nullptr; }
    }
}

void DFlash2Draft::set_options(const DSparkOptions& o) {
    opts_ = o;
    opts_.max_draft = std::clamp(opts_.max_draft, 1, block_size_ - 1);
    free_graphs();
}

std::string DFlash2Draft::summary() const {
    std::ostringstream os;
    os << "DFlash2 draft: layers=" << n_layer_ << " d=" << n_embd_ << " heads=" << n_head_ << "/" << n_head_kv_
       << " ff=" << n_ff_ << " block=" << block_size_ << " swa=" << n_swa_ << " ring=" << ring_len_
       << " selector=top" << n_cand_ << "/rank" << sel_rank_ << " target_layers=[";
    for (size_t i = 0; i < target_layers_.size(); ++i) os << (i ? "," : "") << target_layers_[i];
    os << "] D=" << opts_.max_draft << " graph=" << (opts_.use_graph ? 1 : 0) << " adaptive=" << (opts_.adaptive ? 1 : 0)
       << " conf=" << opts_.conf_threshold << " probe=" << opts_.probe_interval << " lm_nvfp4=" << (lm_nvfp4_ ? 1 : 0);
    return os.str();
}

void DFlash2Draft::load(const GGUFFile& g, const DFlash2Options& d2) {
    const std::string arch = g.get_str("general.architecture");
    if (arch != "dflash2") throw std::runtime_error("DFlash2: expected a dflash2 GGUF (got arch '" + arch + "')");
    const auto& tcfg = tgt_.config();
    auto u = [&](const char* key) {
        const std::string k = std::string("dflash2.") + key;
        if (!g.has_kv(k)) throw std::runtime_error("DFlash2: missing " + k);
        return static_cast<int>(g.get_i64(k));
    };
    n_layer_ = u("block_count");
    n_embd_ = u("embedding_length");
    n_ff_ = u("feed_forward_length");
    n_head_ = u("attention.head_count");
    n_head_kv_ = u("attention.head_count_kv");
    head_dim_ = u("attention.key_length");
    n_swa_ = u("attention.sliding_window");
    block_size_ = u("block_size");
    mask_token_ = u("mask_token_id");
    conv_group_ = u("conv_group_size");
    n_cand_ = u("selector.num_candidates");
    sel_rank_ = u("selector.rank");
    valid_vocab_ = u("valid_vocab_size");
    eps_ = static_cast<float>(g.get_f64("dflash2.attention.layer_norm_rms_epsilon", 1e-6));
    rope_base_ = static_cast<float>(g.get_f64("dflash2.rope.freq_base", 1e4));
    softcap_ = static_cast<float>(g.get_f64("dflash2.selector.softcap", 30.0));
    for (int64_t v : g.get_i64_arr("dflash2.target_layer_ids")) target_layers_.push_back(static_cast<int>(v));
    // The converter only writes after_correction checkpoints; a key saying otherwise means another scoring order.
    const std::string mode = g.get_str("dflash2.selector.softcap_mode", "after_correction");
    if (mode != "after_correction") throw std::runtime_error("DFlash2: selector softcap mode '" + mode + "' is not supported");
    if (u("conv_kernel_size") != 2) throw std::runtime_error("DFlash2: only conv_kernel_size 2 is supported");

    if (n_embd_ != tcfg.n_embd || head_dim_ != 128 || target_layers_.size() != 4 || block_size_ < 2 || block_size_ > 8 ||
        n_embd_ % 32 != 0 || n_ff_ % 32 != 0 || n_head_ % n_head_kv_ != 0 || n_head_ / n_head_kv_ > 4 ||
        n_embd_ % conv_group_ != 0 || n_cand_ < 1 || n_cand_ > 16 || sel_rank_ % 32 != 0 || softcap_ <= 0.0f ||
        valid_vocab_ < n_cand_ || valid_vocab_ > tcfg.n_vocab || mask_token_ < 0 || mask_token_ >= tcfg.n_vocab ||
        n_swa_ < 1) {
        throw std::runtime_error("DFlash2: draft/target shape mismatch");
    }
    // Checked before any allocation: a throw after cudaHostAlloc(&h_out_) would leak it (the dtor never runs).
    if (!tgt_.weights().tok_norm) throw std::runtime_error("DFlash2: the target has no token_embd_norm (embed_norm is required)");
    // Feature ids follow DSpark's (dspark.cpp): id L is the output of the target's logical step L - 1, and
    // n_layer_logical is the final hidden (Step 8 dump-features used the same mapping).
    for (int id : target_layers_) {
        if (id < 1 || id > tcfg.n_layer_logical) throw std::runtime_error("DFlash2: target layer out of range");
        feature_steps_.push_back(id - 1);
    }
    opts_.max_draft = std::clamp(opts_.max_draft, 1, block_size_ - 1);
    ring_len_ = ring_len_for(n_swa_, block_size_);
    ring_mask_ = ring_len_ - 1;
    ring_pos_.assign(static_cast<size_t>(ring_len_), -1);

    const int G = n_embd_ / conv_group_;
    const int kv_dim = n_head_kv_ * head_dim_, q_dim = n_head_ * head_dim_;
    auto check_shape = [&](const std::string& name, std::initializer_list<int64_t> dims) {
        const GGUFTensorInfo* t = arena_.tensor(g, name);
        size_t i = 0;
        bool ok = t->n_dims == dims.size();
        for (int64_t d : dims) ok = ok && t->dims[i++] == d;
        if (!ok) throw std::runtime_error("DFlash2: unexpected shape of " + name);
    };
    check_shape("fc.weight", {4LL * n_embd_, n_embd_});
    check_shape("selector.hidden_proj.weight", {n_embd_, sel_rank_});
    check_shape("selector.pred_codebook", {sel_rank_, tcfg.n_vocab});
    check_shape("selector.succ_codebook", {sel_rank_, tcfg.n_vocab});
    if (arena_.tensor(g, "selector.pred_codebook")->type != QuantType::F16 ||
        arena_.tensor(g, "selector.succ_codebook")->type != QuantType::F16) {
        throw std::runtime_error("DFlash2: selector codebooks must be F16");
    }
    fc_ = arena_.q8_soa(g, {"fc.weight"});
    hidden_proj_ = arena_.q8_soa(g, {"selector.hidden_proj.weight"});
    hidden_norm_ = arena_.f32(g, "hidden_norm.weight");
    output_norm_ = arena_.f32(g, "output_norm.weight");
    pred_cb_ = arena_.f16(g, "selector.pred_codebook");
    succ_cb_ = arena_.f16(g, "selector.succ_codebook");

    layers_.resize(n_layer_);
    const size_t kv_bytes = static_cast<size_t>(ring_len_) * kv_dim * sizeof(half);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* c : {"attn_conv.", "mlp_conv."}) {
            check_shape(p + c + "base_kernel", {n_embd_, 2, 2});
            check_shape(p + c + "kernel_proj.weight", {n_embd_, 4LL * G});
        }
        L.attn_norm = arena_.f32(g, p + "attn_norm.weight");
        L.ffn_norm = arena_.f32(g, p + "ffn_norm.weight");
        L.q_norm = arena_.f32(g, p + "attn_q_norm.weight");
        L.k_norm = arena_.f32(g, p + "attn_k_norm.weight");
        L.attn_base = arena_.f32(g, p + "attn_conv.base_kernel");
        L.mlp_base = arena_.f32(g, p + "mlp_conv.base_kernel");
        L.wqkv = arena_.q8_soa(g, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
        L.wkv = soa_q8_0_rows(L.wqkv, q_dim, 2LL * kv_dim);
        L.wo = arena_.q8_soa(g, {p + "attn_output.weight"});
        L.w_gate_up = arena_.q8_soa(g, {p + "ffn_gate.weight", p + "ffn_up.weight"});
        L.w_down = arena_.q8_soa(g, {p + "ffn_down.weight"});
        L.attn_kp = arena_.q8_soa(g, {p + "attn_conv.kernel_proj.weight"});
        L.mlp_kp = arena_.q8_soa(g, {p + "mlp_conv.kernel_proj.weight"});
        if (L.wqkv.M != q_dim + 2 * kv_dim || L.wqkv.K != n_embd_ || L.wo.K != q_dim || L.wo.M != n_embd_ ||
            L.w_gate_up.M != 2 * n_ff_ || L.w_down.K != n_ff_ || L.w_down.M != n_embd_) {
            throw std::runtime_error("DFlash2: unexpected projection shapes");
        }
        L.k_cache = arena_.alloc_n<half>(kv_bytes / sizeof(half));
        L.v_cache = arena_.alloc_n<half>(kv_bytes / sizeof(half));
        CUDA_CHECK(cudaMemset(L.k_cache, 0, kv_bytes));
        CUDA_CHECK(cudaMemset(L.v_cache, 0, kv_bytes));
    }
    arena_.drop_staging();
    if (d2.lm_nvfp4 > 0 || (d2.lm_nvfp4 < 0 && opts_.max_draft <= 4)) build_lm_shadow();

    const int bs = block_size_, R = max_rows_, nb_e = n_embd_ / 32;
    d_feat_q8_ = arena_.alloc_n<block_q8_1>(static_cast<size_t>(R) * 4 * nb_e);
    d_x_ = arena_.alloc_n<float>(static_cast<size_t>(R) * n_embd_);
    d_h_ = arena_.alloc_n<float>(static_cast<size_t>(R) * n_embd_);
    d_hq_ = arena_.alloc_n<block_q8_1>(static_cast<size_t>(R) * nb_e);
    d_hc_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * n_embd_);
    d_hcq_ = arena_.alloc_n<block_q8_1>(static_cast<size_t>(bs) * nb_e);
    d_dyn_a_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * 4 * G);
    d_dyn_m_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * 4 * G);
    d_qkv_ = arena_.alloc_n<float>(std::max<size_t>(static_cast<size_t>(R) * 2 * kv_dim,
                                                    static_cast<size_t>(bs) * (q_dim + 2 * kv_dim)));
    d_q_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * q_dim);
    d_attn_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * q_dim);
    d_attn_q8_ = arena_.alloc_n<block_q8_1>(static_cast<size_t>(bs) * (q_dim / 32));
    d_attn_part_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * q_dim * cuda::kDraftAttnSplits);
    d_attn_meta_ = arena_.alloc_n<float2>(static_cast<size_t>(bs) * n_head_ * cuda::kDraftAttnSplits);
    d_o_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * n_embd_);
    d_gu_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * 2 * n_ff_);
    d_act_q8_ = arena_.alloc_n<block_q8_1>(static_cast<size_t>(bs) * (n_ff_ / 32));
    d_logits_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * tcfg.n_vocab);
    d_hp_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * sel_rank_);
    d_cand_v_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * cuda::kTopk16Seg * 16);
    d_cand_i_ = arena_.alloc_n<int32_t>(static_cast<size_t>(bs) * cuda::kTopk16Seg * 16);
    d_top_v_ = arena_.alloc_n<float>(static_cast<size_t>(bs) * n_cand_);
    d_top_i_ = arena_.alloc_n<int32_t>(static_cast<size_t>(bs) * n_cand_);
    d_scores_ = arena_.alloc_n<float>(static_cast<size_t>(n_cand_));
    d_ctl_ = arena_.alloc_n<cuda::DraftCtl>(1);
    d_inj_ctl_ = arena_.alloc_n<cuda::DraftCtl>(1);
    d_out_ = arena_.alloc(out_bytes());
    CUDA_CHECK(cudaMemset(d_out_, 0, out_bytes()));
    CUDA_CHECK(cudaHostAlloc(&h_out_, out_bytes(), cudaHostAllocDefault));

    // The mask rows of every block: the target embedding of mask_token_id under the same tok_norm as the anchor
    // (the target's eps, as the reference normalizes with T["eps"]).
    const auto& tw = tgt_.weights();
    d_mask_tok_ = arena_.alloc_n<int32_t>(1);
    mask_embd_ = arena_.alloc_n<float>(static_cast<size_t>(n_embd_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_tok_, &mask_token_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    cuda::launch_embedding_lookup(tw.tok_embd, d_mask_tok_, mask_embd_, 1, stream_);
    cuda::launch_rms_norm(mask_embd_, tw.tok_norm, mask_embd_, n_embd_, 1, tcfg.f_norm_rms_eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DFlash2Draft::build_lm_shadow() {
    const PackedWeight& lm = tgt_.weights().output;
    // k_gemv_soa_nvfp4 gives each half-warp its own row but reduces with full-warp shuffles, so M must be even (a
    // warp never straddles row M); the extra row past valid_vocab_ is the head's own padding row, never ranked.
    const int64_t M = align_up(static_cast<size_t>(valid_vocab_), 2);
    if (lm.type != QuantType::SOA_Q8_0 || lm.K != n_embd_ || lm.K % 64 != 0 || lm.E != 1 || lm.M < M) {
        std::fprintf(stderr, "[DFlash2] lm_nvfp4: the target LM head is not SoA_Q8_0 with K %% 64 == 0; using it directly\n");
        return;
    }
    PackedWeight w;
    w.type = QuantType::SOA_NVFP4;
    w.K = lm.K;
    w.M = M;
    w.E = 1;
    w.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 2), 16)); // weights.cpp SoA_NVFP4 strides
    w.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 16), 4));
    w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * static_cast<size_t>(w.M);
    w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * static_cast<size_t>(w.M);
    // The draft loads after the engine sized its K/V pool (serve reserves kv_pool_extra_reserve_bytes, main.cpp, for
    // it): a copy that does not fit leaves the Q8_0 head in use rather than failing the load. The margin covers the
    // workspaces allocated after this (~20 MB) and the graphs.
    constexpr size_t kMargin = 128ull << 20;
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t need = w.qs_slice_bytes + w.d_slice_bytes;
    if (free_b < need + kMargin) {
        std::fprintf(stderr, "[DFlash2] lm_nvfp4: %.1f MiB free < %.1f MiB needed; using the Q8_0 LM head\n",
                     free_b / 1048576.0, (need + kMargin) / 1048576.0);
        return;
    }
    w.qs = arena_.alloc(w.qs_slice_bytes);
    w.scales = arena_.alloc(w.d_slice_bytes);
    cuda::launch_quantize_soa_q8_0_to_nvfp4(lm, w, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    lm_shadow_ = w;
    lm_nvfp4_ = true;
}

void DFlash2Draft::mark_written(int pos0, int n, bool context) {
    for (int i = 0; i < n; ++i) {
        const int p = pos0 + i;
        ring_pos_[static_cast<size_t>(p & ring_mask_)] = context ? p : -1;
    }
}

bool DFlash2Draft::context_intact(int L, int max_written_pos) const {
    if (L <= 0) return true;
    const int p0 = std::max(0, L - n_swa_);
    // The first later write to wrap onto the slot of p0.
    if (max_written_pos >= p0 + ring_len_) return false;
    for (int p = p0; p < L; ++p) {
        if (ring_pos_[static_cast<size_t>(p & ring_mask_)] != p) return false;
    }
    return true;
}

void DFlash2Draft::inject_body(int row0, int n) {
    const int kv_dim = n_head_kv_ * head_dim_;
    for (int off = 0; off < n; off += max_rows_) {
        const int m = std::min(max_rows_, n - off);
        cuda::FeaturePtrs4 fp{};
        for (int k = 0; k < 4; ++k) {
            const float* base = uses_final_hidden(k) ? tgt_.final_hidden_ptr() : tgt_.layer_output_ptr(feature_steps_[k]);
            fp.p[k] = base + static_cast<int64_t>(row0 + off) * n_embd_;
        }
        cuda::launch_concat4_q8_1(fp, m, n_embd_, d_feat_q8_, stream_);
        cuda::launch_linear(fc_, nullptr, d_feat_q8_, d_x_, m, nullptr, nullptr, stream_);
        cuda::launch_add_rms_norm_q8_1(d_x_, nullptr, hidden_norm_, d_h_, d_hq_, n_embd_, m, eps_, stream_);
        for (Layer& L : layers_) {
            cuda::launch_linear(L.wkv, d_h_, d_hq_, d_qkv_, m, nullptr, nullptr, stream_);
            cuda::launch_head_post(d_qkv_, m, 2 * kv_dim, 0, n_head_kv_, nullptr, L.k_norm, eps_, rope_base_, 0, d_inj_ctl_,
                                   off, nullptr, L.k_cache, L.v_cache, stream_, ring_mask_);
        }
    }
}

void DFlash2Draft::inject(int pos0, int row0, int n) {
    if (n <= 0) return;
    cuda::DraftCtl c;
    c.pos0 = pos0;
    cuda::launch_set_draft_ctl(d_inj_ctl_, c, stream_);
    // A fresh prefill: slots of a longer earlier sequence must not count as intact for the new one.
    if (pos0 == 0) std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
    mark_written(pos0, n, true);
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

// All block rows run every layer (attention is non-causal over the block, so row 0's state reaches the
// predicting rows). Leaves output_norm(x) in d_h_ / d_hq_.
void DFlash2Draft::run_layers() {
    const int B = block_size_;
    const int kv_dim = n_head_kv_ * head_dim_, q_dim = n_head_ * head_dim_;
    const int G4 = 4 * (n_embd_ / conv_group_);
    const int G2 = G4 / 2; // stage offset inside a kernel projection row
    cuda::launch_add_rms_norm_q8_1(d_x_, nullptr, layers_[0].attn_norm, d_h_, d_hq_, n_embd_, B, eps_, stream_);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[il];
        cuda::launch_linear(L.attn_kp, d_h_, d_hq_, d_dyn_a_, B, nullptr, nullptr, stream_);
        cuda::launch_dyn_conv(d_h_, d_dyn_a_, G4, L.attn_base, B, n_embd_, conv_group_, d_hc_, d_hcq_, stream_);
        cuda::launch_linear(L.wqkv, d_hc_, d_hcq_, d_qkv_, B, nullptr, nullptr, stream_);
        // Block keys go to the ring slots of the block positions (past the window of any context a draft reads);
        // injections overwrite them once committed.
        cuda::launch_head_post(d_qkv_, B, q_dim + 2 * kv_dim, n_head_, n_head_kv_, L.q_norm, L.k_norm, eps_, rope_base_, 0,
                               d_ctl_, 0, d_q_, L.k_cache, L.v_cache, stream_, ring_mask_);
        cuda::launch_draft_attn_dev(d_q_, L.k_cache, L.v_cache, d_attn_, d_attn_q8_, d_attn_part_, d_attn_meta_,
                                    cuda::kDraftAttnSplits, B, B, n_head_, n_head_kv_, d_ctl_, true, n_swa_, stream_, 0,
                                    ring_mask_);
        cuda::launch_linear(L.wo, d_attn_, d_attn_q8_, d_o_, B, nullptr, nullptr, stream_);
        cuda::launch_dyn_conv(d_o_, d_dyn_a_ + G2, G4, L.attn_base + 2 * n_embd_, B, n_embd_, conv_group_, d_hc_, nullptr,
                              stream_);
        cuda::launch_add_rms_norm_q8_1(d_x_, d_hc_, L.ffn_norm, d_h_, d_hq_, n_embd_, B, eps_, stream_);
        cuda::launch_linear(L.mlp_kp, d_h_, d_hq_, d_dyn_m_, B, nullptr, nullptr, stream_);
        cuda::launch_dyn_conv(d_h_, d_dyn_m_, G4, L.mlp_base, B, n_embd_, conv_group_, d_hc_, d_hcq_, stream_);
        cuda::launch_linear(L.w_gate_up, d_hc_, d_hcq_, d_gu_, B, nullptr, nullptr, stream_);
        cuda::launch_swiglu_q8_1(d_gu_, n_ff_, B, d_act_q8_, stream_);
        cuda::launch_linear(L.w_down, nullptr, d_act_q8_, d_o_, B, nullptr, nullptr, stream_);
        cuda::launch_dyn_conv(d_o_, d_dyn_m_ + G2, G4, L.mlp_base + 2 * n_embd_, B, n_embd_, conv_group_, d_hc_, nullptr,
                              stream_);
        // residual + the next layer's attn_norm (or the final output_norm) in one pass
        const float* next_norm = il + 1 == n_layer_ ? output_norm_ : layers_[il + 1].attn_norm;
        cuda::launch_add_rms_norm_q8_1(d_x_, d_hc_, next_norm, d_h_, d_hq_, n_embd_, B, eps_, stream_);
    }
}

void DFlash2Draft::draft_body(int D) {
    const auto& tcfg = tgt_.config();
    const auto& tw = tgt_.weights();
    const int32_t* d_anchor = reinterpret_cast<const int32_t*>(d_ctl_); // DraftCtl::anchor is the first member
    const int nb_e = n_embd_ / 32;
    const int K = n_cand_;

    cuda::launch_embedding_lookup(tw.tok_embd, d_anchor, d_x_, 1, stream_);
    cuda::launch_rms_norm(d_x_, tw.tok_norm, d_x_, n_embd_, 1, tcfg.f_norm_rms_eps, stream_);
    cuda::launch_broadcast_rows(mask_embd_, d_x_ + n_embd_, block_size_ - 1, n_embd_, stream_);
    run_layers();

    // rows 1..D predict; unary = the raw (pre-softcap) LM logits of the top-K candidates. With lm_nvfp4 the NVFP4
    // head only shortlists them; their unary values are then the Q8_0 head's own.
    const PackedWeight& lm = lm_nvfp4_ ? lm_shadow_ : tw.output;
    cuda::launch_linear(lm, d_h_ + n_embd_, d_hq_ + nb_e, d_logits_, D, nullptr, nullptr, stream_);
    cuda::launch_topk16_rows(d_logits_, lm.M, D, valid_vocab_, K, d_cand_v_, d_cand_i_, d_top_i_, d_top_v_, stream_);
    if (lm_nvfp4_) cuda::launch_rescore_soa_q8_0_topk(tw.output, d_hq_ + nb_e, d_top_i_, d_top_v_, D, K, stream_);
    cuda::launch_linear(hidden_proj_, d_h_ + n_embd_, d_hq_ + nb_e, d_hp_, D, nullptr, nullptr, stream_);
    for (int i = 0; i < D; ++i) {
        const int32_t* prev = i == 0 ? d_anchor : out_tok() + i - 1;
        cuda::launch_selector_scores(pred_cb_, succ_cb_, d_hp_ + static_cast<int64_t>(i) * sel_rank_, sel_rank_, prev,
                                     d_top_i_ + i * K, d_top_v_ + i * K, K, d_scores_, stream_);
        // softcap(scores) -> argmax / sample over the K candidates, q, conf = max q (dspark_kernels.cuh)
        cuda::launch_rescore_finalize(tw.output, d_top_i_ + i * K, d_scores_, K, nullptr, true, softcap_, d_ctl_, i, nullptr,
                                      out_tok() + i, out_ids() + i * K, out_q() + i * K, out_conf() + i, stream_);
    }
}

const DraftBlock& DFlash2Draft::draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp, uint64_t seed) {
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
    mark_written(anchor_pos, block_size_, false);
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

    const int K = n_cand_;
    const int32_t* h_tok = static_cast<const int32_t*>(h_out_);
    const float* h_conf = static_cast<const float*>(h_out_) + block_size_;
    const int32_t* h_ids = static_cast<const int32_t*>(h_out_) + 2 * block_size_;
    const float* h_q = static_cast<const float*>(h_out_) + 2 * block_size_ + block_size_ * K;
    result_.K = K;
    result_.tokens.assign(h_tok, h_tok + D);
    result_.conf.assign(h_conf, h_conf + D);
    result_.cand_ids.assign(h_ids, h_ids + static_cast<size_t>(D) * K);
    result_.cand_q.assign(h_q, h_q + static_cast<size_t>(D) * K);
    return result_;
}

void DFlash2Draft::capture_context(int L, PinnedBytes& out, const std::vector<float>* extra) {
    (void)extra; // no extra feature
    if (!context_intact(L)) {
        throw std::runtime_error("DFlash2 capture_context: the ring no longer holds the context before " + std::to_string(L));
    }
    const int n = std::min(L, n_swa_);
    const int p0 = L - n;
    const size_t row = static_cast<size_t>(n_head_kv_) * head_dim_ * sizeof(half);
    const size_t bytes = static_cast<size_t>(n) * row;
    out.resize(2 * n_layer_ * bytes);
    // [p0, L) is at most two runs of ring slots
    const int s0 = p0 & ring_mask_;
    const int first = std::min(n, ring_len_ - s0);
    uint8_t* dst = out.data();
    for (const Layer& l : layers_) {
        for (const half* cache : {l.k_cache, l.v_cache}) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(cache);
            CUDA_CHECK(cudaMemcpyAsync(dst, src + s0 * row, first * row, cudaMemcpyDeviceToHost, stream_));
            if (first < n) CUDA_CHECK(cudaMemcpyAsync(dst + first * row, src, (n - first) * row, cudaMemcpyDeviceToHost, stream_));
            dst += bytes;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DFlash2Draft::restore_context(int L, const PinnedBytes& in) {
    const int n = std::min(L, n_swa_);
    const int p0 = L - n;
    const size_t row = static_cast<size_t>(n_head_kv_) * head_dim_ * sizeof(half);
    const size_t bytes = static_cast<size_t>(n) * row;
    if (in.size() != 2 * n_layer_ * bytes) throw std::runtime_error("DFlash2 restore_context: size mismatch");
    const int s0 = p0 & ring_mask_;
    const int first = std::min(n, ring_len_ - s0);
    const uint8_t* src = in.data();
    for (const Layer& l : layers_) {
        for (half* cache : {l.k_cache, l.v_cache}) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(cache);
            CUDA_CHECK(cudaMemcpyAsync(dst + s0 * row, src, first * row, cudaMemcpyHostToDevice, stream_));
            if (first < n) CUDA_CHECK(cudaMemcpyAsync(dst, src + first * row, (n - first) * row, cudaMemcpyHostToDevice, stream_));
            src += bytes;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    // Only [p0, L) is restored; slots still holding positions >= L from the clobbering sequence are stale.
    std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
    mark_written(p0, n, true);
}

} // namespace inkling
