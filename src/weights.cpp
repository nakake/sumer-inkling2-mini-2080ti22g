#include "inkling/weights.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace inkling {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_host(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t r = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + r));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t half_mant = mant >> 13;
    if ((mant >> 12) & 1u) {
        half_mant += 1u;
        if (half_mant & 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (half_mant & 0x3FFu));
}

struct GpuAllocator {
    std::vector<void*>& allocs;
    size_t& total_bytes;
    void* staging = nullptr;
    size_t staging_cap = 0;

    void* alloc(size_t bytes) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocs.push_back(p);
        total_bytes += bytes;
        return p;
    }

    void* ensure_staging(size_t bytes) {
        if (bytes > staging_cap) {
            if (staging) CUDA_CHECK(cudaFree(staging));
            staging_cap = std::max(bytes, size_t(64 * 1024 * 1024));
            CUDA_CHECK(cudaMalloc(&staging, staging_cap));
        }
        return staging;
    }

    ~GpuAllocator() {
        if (staging) cudaFree(staging);
    }
};

std::vector<float> convert_to_f32_host(const GGUFTensorInfo* t) {
    int64_t ne = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) ne *= t->dims[d];
    std::vector<float> out(ne);
    if (t->type == QuantType::F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(ne) * sizeof(float));
    } else if (t->type == QuantType::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < ne; ++i) out[i] = bf16_to_f32_host(src[i]);
    } else if (t->type == QuantType::F16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < ne; ++i) out[i] = host_fp16_to_fp32(src[i]);
    } else {
        throw std::runtime_error("Cannot convert non-float tensor to F32 host: " + t->name);
    }
    return out;
}

float* upload_f32(GpuAllocator& ga, const GGUFTensorInfo* t) {
    if (!t) return nullptr;
    auto h = convert_to_f32_host(t);
    size_t bytes = h.size() * sizeof(float);
    float* d = reinterpret_cast<float*>(ga.alloc(bytes));
    CUDA_CHECK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    return d;
}

PackedWeight upload_weight_tensor(GpuAllocator& ga,
                                  const GGUFTensorInfo* t,
                                  const GGUFTensorInfo* scale_t,
                                  bool repack_soa,
                                  cudaStream_t stream) {
    PackedWeight w;
    if (!t) return w;
    w.K = t->dims[0];
    w.M = t->n_dims >= 2 ? t->dims[1] : 1;
    w.E = t->n_dims >= 3 ? t->dims[2] : 1;

    if (scale_t) {
        w.expert_scales = upload_f32(ga, scale_t);
    }

    const size_t bs = quant_block_size(t->type);
    const size_t tb = quant_type_bytes(t->type);
    const size_t row_raw_bytes = (static_cast<size_t>(w.K) / bs) * tb;
    w.slice_bytes = row_raw_bytes * static_cast<size_t>(w.M);

    const bool can_soa_q8 = repack_soa && (t->type == QuantType::Q8_0) && ((w.K % 32) == 0);
    const bool can_soa_nvfp4 = repack_soa && (t->type == QuantType::NVFP4) && ((w.K % 64) == 0);

    if (can_soa_q8) {
        w.type = QuantType::SOA_Q8_0;
        w.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K), 16));
        w.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 32) * 2, 4));
        w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * static_cast<size_t>(w.M);
        w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * static_cast<size_t>(w.M);
        w.qs = ga.alloc(w.qs_slice_bytes * static_cast<size_t>(w.E));
        w.scales = ga.alloc(w.d_slice_bytes * static_cast<size_t>(w.E));

        void* stg = ga.ensure_staging(w.slice_bytes);
        for (int64_t e = 0; e < w.E; ++e) {
            const uint8_t* src_e = reinterpret_cast<const uint8_t*>(t->data) + static_cast<size_t>(e) * w.slice_bytes;
            CUDA_CHECK(cudaMemcpyAsync(stg, src_e, w.slice_bytes, cudaMemcpyHostToDevice, stream));
            cuda::launch_repack_q8_0_to_soa(
                stg,
                reinterpret_cast<uint8_t*>(w.qs) + static_cast<size_t>(e) * w.qs_slice_bytes,
                reinterpret_cast<uint8_t*>(w.scales) + static_cast<size_t>(e) * w.d_slice_bytes,
                w.M, w.K, w.qs_row_bytes, w.d_row_bytes, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return w;
    }

    if (can_soa_nvfp4) {
        w.type = QuantType::SOA_NVFP4;
        w.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 2), 16));
        w.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 16), 4));
        w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * static_cast<size_t>(w.M);
        w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * static_cast<size_t>(w.M);
        w.qs = ga.alloc(w.qs_slice_bytes * static_cast<size_t>(w.E));
        w.scales = ga.alloc(w.d_slice_bytes * static_cast<size_t>(w.E));

        void* stg = ga.ensure_staging(w.slice_bytes);
        for (int64_t e = 0; e < w.E; ++e) {
            const uint8_t* src_e = reinterpret_cast<const uint8_t*>(t->data) + static_cast<size_t>(e) * w.slice_bytes;
            CUDA_CHECK(cudaMemcpyAsync(stg, src_e, w.slice_bytes, cudaMemcpyHostToDevice, stream));
            cuda::launch_repack_nvfp4_to_soa(
                stg,
                reinterpret_cast<uint8_t*>(w.qs) + static_cast<size_t>(e) * w.qs_slice_bytes,
                reinterpret_cast<uint8_t*>(w.scales) + static_cast<size_t>(e) * w.d_slice_bytes,
                w.M, w.K, w.qs_row_bytes, w.d_row_bytes, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return w;
    }

    // Raw copy (F32, F16, BF16, Q4_K, etc.)
    w.type = t->type;
    w.data = ga.alloc(t->n_bytes);
    CUDA_CHECK(cudaMemcpy(w.data, t->data, t->n_bytes, cudaMemcpyHostToDevice));
    return w;
}

// Stack multiple 2D GGUF tensors of identical K and identical QuantType vertically (along M) into 1 PackedWeight
PackedWeight stack_weights_vertical(GpuAllocator& ga,
                                    const std::vector<const GGUFTensorInfo*>& list,
                                    bool repack_soa,
                                    cudaStream_t stream) {
    PackedWeight w;
    int64_t total_M = 0;
    int64_t K = list[0]->dims[0];
    QuantType qtype = list[0]->type;
    for (auto* t : list) {
        total_M += t->dims[1];
        if (t->dims[0] != K || t->type != qtype) {
            throw std::runtime_error("stack_weights_vertical mismatch");
        }
    }
    w.K = K;
    w.M = total_M;
    w.E = 1;

    const bool can_soa_q8 = repack_soa && (qtype == QuantType::Q8_0) && ((K % 32) == 0);
    const bool can_soa_nvfp4 = repack_soa && (qtype == QuantType::NVFP4) && ((K % 64) == 0);

    if (can_soa_q8 || can_soa_nvfp4) {
        w.type = can_soa_q8 ? QuantType::SOA_Q8_0 : QuantType::SOA_NVFP4;
        w.qs_row_bytes = static_cast<int64_t>(align_up(can_soa_q8 ? static_cast<size_t>(K) : static_cast<size_t>(K / 2), 16));
        w.d_row_bytes = static_cast<int64_t>(align_up(can_soa_q8 ? static_cast<size_t>(K / 32) * 2 : static_cast<size_t>(K / 16), 4));
        w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * static_cast<size_t>(w.M);
        w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * static_cast<size_t>(w.M);
        w.qs = ga.alloc(w.qs_slice_bytes);
        w.scales = ga.alloc(w.d_slice_bytes);

        int64_t row_off = 0;
        for (auto* t : list) {
            int64_t Mi = t->dims[1];
            void* stg = ga.ensure_staging(t->n_bytes);
            CUDA_CHECK(cudaMemcpyAsync(stg, t->data, t->n_bytes, cudaMemcpyHostToDevice, stream));
            uint8_t* dst_qs = reinterpret_cast<uint8_t*>(w.qs) + static_cast<size_t>(row_off) * w.qs_row_bytes;
            uint8_t* dst_d = reinterpret_cast<uint8_t*>(w.scales) + static_cast<size_t>(row_off) * w.d_row_bytes;
            if (can_soa_q8) {
                cuda::launch_repack_q8_0_to_soa(stg, dst_qs, dst_d, Mi, K, w.qs_row_bytes, w.d_row_bytes, stream);
            } else {
                cuda::launch_repack_nvfp4_to_soa(stg, dst_qs, dst_d, Mi, K, w.qs_row_bytes, w.d_row_bytes, stream);
            }
            row_off += Mi;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return w;
    }

    w.type = qtype;
    size_t total_bytes = 0;
    for (auto* t : list) total_bytes += t->n_bytes;
    w.slice_bytes = total_bytes;
    w.data = ga.alloc(total_bytes);
    size_t off = 0;
    for (auto* t : list) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(w.data) + off, t->data, t->n_bytes, cudaMemcpyHostToDevice));
        off += t->n_bytes;
    }
    return w;
}

PackedWeight upload_scalar_linear(GpuAllocator& ga, const GGUFTensorInfo* t, ScalarDType dtype) {
    PackedWeight w;
    if (!t) return w;
    w.K = t->dims[0];
    w.M = t->n_dims >= 2 ? t->dims[1] : 1;
    w.E = 1;
    auto h = convert_to_f32_host(t);
    if (dtype == ScalarDType::F32) {
        w.type = QuantType::F32;
        w.slice_bytes = h.size() * sizeof(float);
        w.data = ga.alloc(w.slice_bytes);
        CUDA_CHECK(cudaMemcpy(w.data, h.data(), w.slice_bytes, cudaMemcpyHostToDevice));
    } else {
        w.type = QuantType::F16;
        std::vector<uint16_t> hf(h.size());
        for (size_t i = 0; i < h.size(); ++i) hf[i] = f32_to_fp16_host(h[i]);
        w.slice_bytes = hf.size() * sizeof(uint16_t);
        w.data = ga.alloc(w.slice_bytes);
        CUDA_CHECK(cudaMemcpy(w.data, hf.data(), w.slice_bytes, cudaMemcpyHostToDevice));
    }
    return w;
}

void* upload_ctrl_down(GpuAllocator& ga, const GGUFTensorInfo* t, ScalarDType dtype) {
    auto h = convert_to_f32_host(t);
    if (dtype == ScalarDType::F32) {
        size_t bytes = h.size() * sizeof(float);
        void* d = ga.alloc(bytes);
        CUDA_CHECK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
        return d;
    } else {
        std::vector<uint16_t> hf(h.size());
        for (size_t i = 0; i < h.size(); ++i) hf[i] = f32_to_fp16_host(h[i]);
        size_t bytes = hf.size() * sizeof(uint16_t);
        void* d = ga.alloc(bytes);
        CUDA_CHECK(cudaMemcpy(d, hf.data(), bytes, cudaMemcpyHostToDevice));
        return d;
    }
}

// Transpose [rank, 2*n_embd] (GGUF dims: ne0=rank, ne1=n_embd) -> [2*rank, n_embd] (ne0=n_embd, ne1=2*rank)
void* upload_ctrl_gain_forget_transposed(GpuAllocator& ga,
                                         const GGUFTensorInfo* gain_t,
                                         const GGUFTensorInfo* forget_t,
                                         const GGUFTensorInfo* combined_t,
                                         int n_embd, int rank, ScalarDType dtype) {
    std::vector<float> dst(static_cast<size_t>(2 * rank) * n_embd);
    if (combined_t) {
        auto h = convert_to_f32_host(combined_t);
        for (int i = 0; i < 2 * n_embd; ++i) {
            int out_block = (i < n_embd) ? 0 : rank;
            int col = (i < n_embd) ? i : (i - n_embd);
            for (int r = 0; r < rank; ++r) {
                dst[static_cast<size_t>(out_block + r) * n_embd + col] = h[static_cast<size_t>(i) * rank + r];
            }
        }
    } else {
        auto hg = convert_to_f32_host(gain_t);
        auto hf = convert_to_f32_host(forget_t);
        for (int i = 0; i < n_embd; ++i) {
            for (int r = 0; r < rank; ++r) {
                dst[static_cast<size_t>(r) * n_embd + i] = hg[static_cast<size_t>(i) * rank + r];
                dst[static_cast<size_t>(rank + r) * n_embd + i] = hf[static_cast<size_t>(i) * rank + r];
            }
        }
    }

    if (dtype == ScalarDType::F32) {
        size_t bytes = dst.size() * sizeof(float);
        void* d = ga.alloc(bytes);
        CUDA_CHECK(cudaMemcpy(d, dst.data(), bytes, cudaMemcpyHostToDevice));
        return d;
    } else {
        std::vector<uint16_t> hf(dst.size());
        for (size_t i = 0; i < dst.size(); ++i) hf[i] = f32_to_fp16_host(dst[i]);
        size_t bytes = hf.size() * sizeof(uint16_t);
        void* d = ga.alloc(bytes);
        CUDA_CHECK(cudaMemcpy(d, hf.data(), bytes, cudaMemcpyHostToDevice));
        return d;
    }
}

} // namespace

InklingWeights::~InklingWeights() {
    for (void* p : gpu_allocs) {
        if (p) cudaFree(p);
    }
    gpu_allocs.clear();
}

InklingWeights::InklingWeights(InklingWeights&& other) noexcept
    : cfg(std::move(other.cfg)),
      opts(other.opts),
      tok_embd(other.tok_embd),
      tok_norm(other.tok_norm),
      output_res_query(other.output_res_query),
      output_norm(other.output_norm),
      output(other.output),
      layers(std::move(other.layers)),
      core_msg_query(other.core_msg_query),
      gpu_allocs(std::move(other.gpu_allocs)),
      total_vram_bytes(other.total_vram_bytes) {
    other.gpu_allocs.clear();
    other.total_vram_bytes = 0;
}

InklingWeights& InklingWeights::operator=(InklingWeights&& other) noexcept {
    if (this != &other) {
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
        cfg = std::move(other.cfg);
        opts = other.opts;
        tok_embd = other.tok_embd;
        tok_norm = other.tok_norm;
        output_res_query = other.output_res_query;
        output_norm = other.output_norm;
        output = other.output;
        layers = std::move(other.layers);
        core_msg_query = other.core_msg_query;
        gpu_allocs = std::move(other.gpu_allocs);
        total_vram_bytes = other.total_vram_bytes;
        other.gpu_allocs.clear();
        other.total_vram_bytes = 0;
    }
    return *this;
}

InklingWeights InklingWeights::load_from_gguf(const GGUFFile& gguf, const InklingConfig& cfg, const LoadOptions& opts) {
    cuda::init_device_constants();

    InklingWeights w;
    w.cfg = cfg;
    w.opts = opts;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    GpuAllocator ga{w.gpu_allocs, w.total_vram_bytes};

    // Embeddings & output
    w.tok_embd = upload_weight_tensor(ga, gguf.get_tensor("token_embd.weight"), nullptr, false, stream);
    w.tok_norm = upload_f32(ga, gguf.get_tensor("token_embd_norm.weight"));
    w.output_res_query = upload_f32(ga, gguf.get_tensor("output_res_query.weight"));
    w.output_norm = upload_f32(ga, gguf.get_tensor("output_norm.weight"));
    w.output = upload_weight_tensor(ga, gguf.get_tensor("output.weight"), nullptr, opts.repack_soa, stream);

    // Optional Unsloth global loop_res_query / loop_kv_res_query
    std::vector<float> unsloth_res_q, unsloth_kv_res_q;
    if (cfg.format == ModelFormat::UNSLOTH_LOOP) {
        auto* rq = gguf.get_tensor("loop_res_query.weight");
        auto* kvrq = gguf.get_tensor("loop_kv_res_query.weight");
        if (rq && kvrq) {
            unsloth_res_q = convert_to_f32_host(rq);
            unsloth_kv_res_q = convert_to_f32_host(kvrq);
        }
    }

    w.layers.resize(cfg.n_layer_phys);
    for (int i = 0; i < cfg.n_layer_phys; ++i) {
        auto& lw = w.layers[i];
        auto blk = [&](const std::string& suf) {
            return gguf.get_tensor("blk." + std::to_string(i) + "." + suf);
        };

        lw.is_swa = cfg.is_swa[i];
        if (lw.is_swa) {
            lw.attn_norm = upload_f32(ga, blk("attn_norm.weight"));
        } else {
            lw.attn_q_inp_norm = upload_f32(ga, blk("attn_q_inp_norm.weight"));
            lw.attn_k_inp_norm = upload_f32(ga, blk("attn_k_inp_norm.weight"));
            lw.attn_v_inp_norm = upload_f32(ga, blk("attn_v_inp_norm.weight"));
            lw.attn_k_conv_proj = upload_scalar_linear(ga, blk("attn_k_conv_proj.weight"), opts.ctrl_dtype);
            lw.attn_v_conv_proj = upload_scalar_linear(ga, blk("attn_v_conv_proj.weight"), opts.ctrl_dtype);
        }

        const bool in_loop_core = (cfg.n_passes > 1) && (i >= cfg.core_start) && (i < cfg.core_end);

        auto* t_qrg = blk("attn_q_rel_gate.weight");
        auto* t_q = blk("attn_q.weight");
        auto* t_rel = blk("attn_rel.weight");
        auto* t_gate = blk("attn_gate.weight");
        auto* t_k = blk("attn_k.weight");
        auto* t_v = blk("attn_v.weight");

        // On non-looped SWA layers where Q, Rel, Gate, K, V are separate and share QuantType, stack ALL 5 into 1 GEMV!
        if (lw.is_swa && !in_loop_core && !t_qrg && t_q && t_rel && t_gate && t_k && t_v &&
            t_q->type == t_rel->type && t_q->type == t_gate->type && t_q->type == t_k->type && t_q->type == t_v->type) {
            lw.attn_qrgkv = stack_weights_vertical(ga, {t_q, t_rel, t_gate, t_k, t_v}, opts.repack_soa, stream);
        } else if (t_qrg) {
            lw.attn_qrg = upload_weight_tensor(ga, t_qrg, nullptr, opts.repack_soa, stream);
            lw.wk = upload_weight_tensor(ga, t_k, nullptr, opts.repack_soa, stream);
            lw.wv = upload_weight_tensor(ga, t_v, nullptr, opts.repack_soa, stream);
        } else if (t_q && t_rel && t_gate && t_q->type == t_rel->type && t_q->type == t_gate->type) {
            lw.attn_qrg = stack_weights_vertical(ga, {t_q, t_rel, t_gate}, opts.repack_soa, stream);
            lw.wk = upload_weight_tensor(ga, t_k, nullptr, opts.repack_soa, stream);
            lw.wv = upload_weight_tensor(ga, t_v, nullptr, opts.repack_soa, stream);
        } else {
            lw.wq = upload_weight_tensor(ga, t_q, nullptr, opts.repack_soa, stream);
            lw.wrel = upload_weight_tensor(ga, t_rel, nullptr, opts.repack_soa, stream);
            lw.wgate = upload_weight_tensor(ga, t_gate, nullptr, opts.repack_soa, stream);
            lw.wk = upload_weight_tensor(ga, t_k, nullptr, opts.repack_soa, stream);
            lw.wv = upload_weight_tensor(ga, t_v, nullptr, opts.repack_soa, stream);
        }

        lw.wo = upload_weight_tensor(ga, blk("attn_output.weight"), nullptr, opts.repack_soa, stream);
        lw.attn_sink_proj = upload_scalar_linear(ga, blk("attn_sink_proj.weight"), opts.ctrl_dtype);

        lw.attn_k_conv = upload_f32(ga, blk("attn_k_conv.weight"));
        lw.attn_v_conv = upload_f32(ga, blk("attn_v_conv.weight"));
        lw.attn_post_conv = upload_f32(ga, blk("attn_post_conv.weight"));
        lw.ffn_post_conv = upload_f32(ga, blk("ffn_post_conv.weight"));

        lw.attn_q_clip = upload_f32(ga, blk("attn_q_clip.weight"));
        lw.attn_rel_clip = upload_f32(ga, blk("attn_rel_clip.weight"));
        lw.attn_rel_bias = upload_f32(ga, blk("attn_rel_bias.weight"));

        if (i > 0) {
            lw.attn_res_query = upload_f32(ga, blk("attn_res_query.weight"));
            lw.has_attn_res_query = (lw.attn_res_query != nullptr);
        }
        lw.ffn_res_query = upload_f32(ga, blk("ffn_res_query.weight"));

        lw.ffn_norm = upload_f32(ga, blk("ffn_norm.weight"));
        lw.ffn_gate_inp = upload_scalar_linear(ga, blk("ffn_gate_inp.weight"), opts.router_dtype);
        lw.ffn_exp_probs_b = upload_f32(ga, blk("exp_probs_b.bias"));

        auto* t_gu = blk("ffn_gate_up_exps.weight");
        if (t_gu) {
            lw.ffn_gate_up_exps = upload_weight_tensor(ga, t_gu, blk("ffn_gate_up_exps.scale"), opts.repack_soa, stream);
        } else {
            lw.ffn_gate_exps = upload_weight_tensor(ga, blk("ffn_gate_exps.weight"), blk("ffn_gate_exps.scale"), opts.repack_soa, stream);
            lw.ffn_up_exps = upload_weight_tensor(ga, blk("ffn_up_exps.weight"), blk("ffn_up_exps.scale"), opts.repack_soa, stream);
        }
        lw.ffn_down_exps = upload_weight_tensor(ga, blk("ffn_down_exps.weight"), blk("ffn_down_exps.scale"), opts.repack_soa, stream);

        if (in_loop_core) {
            lw.has_loop_ctrl = true;
            lw.ctrl_dtype = opts.ctrl_dtype;
            if (auto* mq = blk("loop_msg_query.weight")) {
                lw.loop_msg_query = upload_f32(ga, mq);
            } else if (!unsloth_res_q.empty() && !unsloth_kv_res_q.empty()) {
                // Reconstruct [4, n_embd]: rows [Q, K, V, FFN]
                int k = i - cfg.core_start;
                std::vector<float> mq(4 * cfg.n_embd);
                std::memcpy(mq.data() + 0 * cfg.n_embd, unsloth_res_q.data() + (2 * k + 0) * cfg.n_embd, cfg.n_embd * sizeof(float));
                std::memcpy(mq.data() + 1 * cfg.n_embd, unsloth_kv_res_q.data() + (2 * k + 0) * cfg.n_embd, cfg.n_embd * sizeof(float));
                std::memcpy(mq.data() + 2 * cfg.n_embd, unsloth_kv_res_q.data() + (2 * k + 1) * cfg.n_embd, cfg.n_embd * sizeof(float));
                std::memcpy(mq.data() + 3 * cfg.n_embd, unsloth_res_q.data() + (2 * k + 1) * cfg.n_embd, cfg.n_embd * sizeof(float));
                lw.loop_msg_query = reinterpret_cast<float*>(ga.alloc(mq.size() * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(lw.loop_msg_query, mq.data(), mq.size() * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                throw std::runtime_error("Missing loop_msg_query for layer " + std::to_string(i));
            }

            const char* main_names[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
            const char* unsloth_names[4] = {"loop_attn", "loop_k", "loop_v", "loop_mlp"};
            for (int c = 0; c < 4; ++c) {
                const GGUFTensorInfo* td = blk(std::string(main_names[c]) + "_down.weight");
                const GGUFTensorInfo* tgf = blk(std::string(main_names[c]) + "_gain_forget.weight");
                const GGUFTensorInfo* tg = blk(std::string(main_names[c]) + "_gain.weight");
                const GGUFTensorInfo* tf = blk(std::string(main_names[c]) + "_forget.weight");
                if (!td) {
                    td = blk(std::string(unsloth_names[c]) + "_down.weight");
                    tg = blk(std::string(unsloth_names[c]) + "_gain.weight");
                    tf = blk(std::string(unsloth_names[c]) + "_forget.weight");
                }
                if (!td || (!tgf && (!tg || !tf))) {
                    throw std::runtime_error("Missing loop controller tensors at layer " + std::to_string(i));
                }
                lw.ctrl_down[c] = upload_ctrl_down(ga, td, opts.ctrl_dtype);
                lw.ctrl_gain_forget[c] = upload_ctrl_gain_forget_transposed(
                    ga, tg, tf, tgf, cfg.n_embd, cfg.loop_gate_rank, opts.ctrl_dtype);
            }
        }
    }

    if (cfg.n_passes > 1 && cfg.core_end > cfg.core_start) {
        const size_t per = static_cast<size_t>(4) * cfg.n_embd;
        bool all = true;
        for (int i = cfg.core_start; i < cfg.core_end; ++i) all = all && w.layers[i].loop_msg_query != nullptr;
        if (all) {
            w.core_msg_query = reinterpret_cast<float*>(ga.alloc(per * (cfg.core_end - cfg.core_start) * sizeof(float)));
            for (int i = cfg.core_start; i < cfg.core_end; ++i) {
                CUDA_CHECK(cudaMemcpy(w.core_msg_query + (i - cfg.core_start) * per, w.layers[i].loop_msg_query,
                                      per * sizeof(float), cudaMemcpyDeviceToDevice));
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return w;
}

} // namespace inkling
