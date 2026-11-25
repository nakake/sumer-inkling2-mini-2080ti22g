#include "inkling/vision.hpp"

#include "inkling/gguf.hpp"
#include "inkling/types.hpp"
#include "kernels.cuh"
#include "vision_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {

namespace {

#define CUBLAS_CHECK(call)                                                                 \
    do {                                                                                   \
        cublasStatus_t st__ = (call);                                                      \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                               \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + " code=" +                 \
                                     std::to_string(static_cast<int>(st__)));              \
        }                                                                                  \
    } while (0)

uint16_t bf16_to_f16_bits(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return __half_as_ushort(__float2half(f));
}

std::vector<float> tensor_to_f32(const GGUFTensorInfo* t) {
    int64_t ne = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) ne *= t->dims[d];
    std::vector<float> out(static_cast<size_t>(ne));
    if (t->type == QuantType::F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(ne) * sizeof(float));
    } else if (t->type == QuantType::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < ne; ++i) out[i] = host_fp16_to_fp32(s[i]);
    } else if (t->type == QuantType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < ne; ++i) {
            uint32_t u = static_cast<uint32_t>(s[i]) << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
    } else {
        throw std::runtime_error("Unsupported mmproj tensor dtype for " + t->name + ": " +
                                 quant_type_name(t->type));
    }
    return out;
}

std::vector<uint16_t> tensor_to_f16(const GGUFTensorInfo* t) {
    int64_t ne = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) ne *= t->dims[d];
    std::vector<uint16_t> out(static_cast<size_t>(ne));
    if (t->type == QuantType::F16) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(ne) * sizeof(uint16_t));
    } else if (t->type == QuantType::F32) {
        const float* s = reinterpret_cast<const float*>(t->data);
        for (int64_t i = 0; i < ne; ++i) out[i] = __half_as_ushort(__float2half(s[i]));
    } else if (t->type == QuantType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < ne; ++i) out[i] = bf16_to_f16_bits(s[i]);
    } else {
        throw std::runtime_error("Unsupported mmproj matrix dtype for " + t->name + ": " +
                                 quant_type_name(t->type));
    }
    return out;
}

const GGUFTensorInfo* require_tensor(const GGUFFile& gguf, const std::string& name) {
    const GGUFTensorInfo* t = gguf.get_tensor(name);
    if (!t) throw std::runtime_error("mmproj missing required tensor: " + name);
    return t;
}

int64_t tensor_ne(const GGUFTensorInfo* t) {
    int64_t ne = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) ne *= t->dims[d];
    return ne;
}

void gemm_f16_f32(cublasHandle_t handle,
                  cudaStream_t stream,
                  int M_rows,
                  int N_out,
                  int K,
                  const half* X_f16,
                  const half* W_f16,
                  float* Y_f32,
                  half* scratch_out_f16) {
    // Row-major Y[M_rows, N_out] = X[M_rows, K] * W[N_out, K]^T
    if (scratch_out_f16 != nullptr && (static_cast<int64_t>(M_rows) * N_out) % 2 == 0) {
        const half alpha16 = __float2half(1.0f);
        const half beta16 = __float2half(0.0f);
        CUBLAS_CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N_out,
            M_rows,
            K,
            &alpha16,
            W_f16,
            CUDA_R_16F,
            K,
            X_f16,
            CUDA_R_16F,
            K,
            &beta16,
            scratch_out_f16,
            CUDA_R_16F,
            N_out,
            CUBLAS_COMPUTE_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        cuda::launch_f16_to_f32(scratch_out_f16, Y_f32, static_cast<int64_t>(M_rows) * N_out, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N_out,
        M_rows,
        K,
        &alpha,
        W_f16,
        CUDA_R_16F,
        K,
        X_f16,
        CUDA_R_16F,
        K,
        &beta,
        Y_f32,
        CUDA_R_32F,
        N_out,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

std::string VisionConfig::summary() const {
    std::ostringstream os;
    os << projector_type << " D=" << hidden_size << " L=" << num_layers
       << " H=" << num_heads << " patch=" << patch_size
       << " merge=" << spatial_merge_size << " grid=" << posemb_grid_size
       << " -> proj=" << projection_dim;
    return os.str();
}

void* InklingVision::alloc_weight(size_t bytes) {
    if (bytes == 0) return nullptr;
    bytes = align_up(bytes, 256);
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    weight_allocs_.push_back(p);
    weights_vram_bytes_ += bytes;
    return p;
}

void InklingVision::ensure_scratch(size_t bytes) {
    bytes = align_up(bytes, 256);
    if (bytes <= scratch_cap_) return;
    if (d_scratch_) {
        CUDA_CHECK(cudaFree(d_scratch_));
        d_scratch_ = nullptr;
        scratch_cap_ = 0;
    }
    CUDA_CHECK(cudaMalloc(&d_scratch_, bytes));
    scratch_cap_ = bytes;
}

void InklingVision::release_oversized_scratch() {
    if (d_scratch_ && scratch_cap_ > kRetainedScratchBytes) {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
        scratch_cap_ = 0;
    }
}

InklingVision::InklingVision(const std::string& mmproj_path, int expected_text_dim, bool fp16_accum)
    : fp16_accum_(fp16_accum) {
    try {
        GGUFFile gguf(mmproj_path);
        const std::string gtype = gguf.get_str("general.type", "");
        if (!gtype.empty() && gtype != "mmproj") {
            throw std::runtime_error("GGUF file is not an mmproj (general.type=" + gtype + ")");
        }
        if (!gguf.get_bool("clip.has_vision_encoder", true)) {
            throw std::runtime_error("mmproj has clip.has_vision_encoder=false");
        }
        cfg_.projector_type = gguf.get_str("clip.vision.projector_type", "");
        if (cfg_.projector_type != "inkling2v") {
            throw std::runtime_error("Unsupported mmproj projector_type '" + cfg_.projector_type +
                                     "' (expected 'inkling2v')");
        }

        cfg_.hidden_size = static_cast<int>(gguf.get_i64("clip.vision.embedding_length", 1024));
        cfg_.intermediate_size = static_cast<int>(gguf.get_i64("clip.vision.feed_forward_length", 4096));
        cfg_.num_layers = static_cast<int>(gguf.get_i64("clip.vision.block_count", 23));
        cfg_.num_heads = static_cast<int>(gguf.get_i64("clip.vision.attention.head_count", 16));
        cfg_.patch_size = static_cast<int>(gguf.get_i64("clip.vision.patch_size", 20));
        cfg_.spatial_merge_size = static_cast<int>(gguf.get_i64("clip.vision.spatial_merge_size", 2));
        cfg_.projection_dim = static_cast<int>(gguf.get_i64("clip.vision.projection_dim", 2304));
        cfg_.layer_norm_eps = static_cast<float>(gguf.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-5));
        cfg_.rope_theta = static_cast<float>(gguf.get_f64("clip.vision.rope_freq_base", 10000.0));

        if (cfg_.hidden_size <= 0 || cfg_.num_heads <= 0 || (cfg_.hidden_size % cfg_.num_heads) != 0) {
            throw std::runtime_error("Invalid vision hidden_size/num_heads in mmproj");
        }
        cfg_.head_dim = cfg_.hidden_size / cfg_.num_heads;
        if ((cfg_.head_dim % 4) != 0) {
            throw std::runtime_error("Vision head_dim must be divisible by 4 for 2D RoPE");
        }
        if (expected_text_dim > 0 && cfg_.projection_dim != expected_text_dim) {
            throw std::runtime_error("mmproj projection_dim (" + std::to_string(cfg_.projection_dim) +
                                     ") does not match text model n_embd (" +
                                     std::to_string(expected_text_dim) + ")");
        }

        auto mean_arr = gguf.get_f64_arr("clip.vision.image_mean");
        auto std_arr = gguf.get_f64_arr("clip.vision.image_std");
        if (mean_arr.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg_.image_mean[c] = static_cast<float>(mean_arr[c]);
        }
        if (std_arr.size() == 3) {
            for (int c = 0; c < 3; ++c) {
                if (std_arr[c] <= 0.0) throw std::runtime_error("mmproj image_std must be > 0");
                cfg_.image_std[c] = static_cast<float>(std_arr[c]);
            }
        }

        const GGUFTensorInfo* pos_t = require_tensor(gguf, "v.position_embd.weight");
        if (pos_t->n_dims != 2 || pos_t->dims[0] != cfg_.hidden_size) {
            throw std::runtime_error("Unexpected v.position_embd.weight shape");
        }
        const int grid_sq = static_cast<int>(pos_t->dims[1]);
        const int gside = static_cast<int>(std::llround(std::sqrt(static_cast<double>(grid_sq))));
        if (gside * gside != grid_sq) {
            throw std::runtime_error("v.position_embd.weight must have a square grid");
        }
        cfg_.posemb_grid_size = gside;

        const GGUFTensorInfo* mm1_w = require_tensor(gguf, "mm.1.weight");
        const GGUFTensorInfo* mm2_w = require_tensor(gguf, "mm.2.weight");
        const int merged_dim = cfg_.hidden_size * cfg_.spatial_merge_size * cfg_.spatial_merge_size;
        if (mm1_w->n_dims != 2 || mm1_w->dims[0] != merged_dim) {
            throw std::runtime_error("Unexpected mm.1.weight input dimension");
        }
        cfg_.projection_hidden_dim = static_cast<int>(mm1_w->dims[1]);
        if (mm2_w->n_dims != 2 || mm2_w->dims[0] != cfg_.projection_hidden_dim || mm2_w->dims[1] != cfg_.projection_dim) {
            throw std::runtime_error("Unexpected mm.2.weight dimensions");
        }

        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

        auto upload_f32_vec = [&](const GGUFTensorInfo* t, int64_t expect_ne) -> float* {
            if (tensor_ne(t) != expect_ne) {
                throw std::runtime_error("Unexpected element count for " + t->name);
            }
            auto v = tensor_to_f32(t);
            float* d = reinterpret_cast<float*>(alloc_weight(v.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
            return d;
        };

        auto upload_f16_mat = [&](const GGUFTensorInfo* t, int64_t expect_ne) -> half* {
            if (tensor_ne(t) != expect_ne) {
                throw std::runtime_error("Unexpected element count for " + t->name);
            }
            auto v = tensor_to_f16(t);
            half* d = reinterpret_cast<half*>(alloc_weight(v.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            return d;
        };

        const int D = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int patch_elems = 3 * cfg_.patch_size * cfg_.patch_size;

        // Patch embedding
        const GGUFTensorInfo* pe_t = require_tensor(gguf, "v.patch_embd.weight");
        d_patch_embd_w_ = upload_f16_mat(pe_t, static_cast<int64_t>(D) * patch_elems);

        // Sum class_embd + class_position_embd once on host
        {
            const GGUFTensorInfo* ce = require_tensor(gguf, "v.class_embd");
            const GGUFTensorInfo* cpe = require_tensor(gguf, "v.class_position_embd.weight");
            auto h_ce = tensor_to_f32(ce);
            auto h_cpe = tensor_to_f32(cpe);
            if (static_cast<int>(h_ce.size()) != D || static_cast<int>(h_cpe.size()) != D) {
                throw std::runtime_error("Unexpected class embedding dimensions");
            }
            for (int i = 0; i < D; ++i) h_ce[i] += h_cpe[i];
            d_cls_embd_ = reinterpret_cast<float*>(alloc_weight(static_cast<size_t>(D) * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cls_embd_, h_ce.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice));
        }

        d_pos_embd_ = upload_f32_vec(pos_t, static_cast<int64_t>(grid_sq) * D);
        d_pre_ln_w_ = upload_f32_vec(require_tensor(gguf, "v.pre_ln.weight"), D);
        if (const GGUFTensorInfo* plb = gguf.get_tensor("v.pre_ln.bias")) {
            d_pre_ln_b_ = upload_f32_vec(plb, D);
        }

        layers_.resize(cfg_.num_layers);
        for (int il = 0; il < cfg_.num_layers; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            Layer& lw = layers_[il];
            lw.ln1_w = upload_f32_vec(require_tensor(gguf, p + "ln1.weight"), D);
            if (auto* t = gguf.get_tensor(p + "ln1.bias")) lw.ln1_b = upload_f32_vec(t, D);
            lw.ln2_w = upload_f32_vec(require_tensor(gguf, p + "ln2.weight"), D);
            if (auto* t = gguf.get_tensor(p + "ln2.bias")) lw.ln2_b = upload_f32_vec(t, D);

            if (auto* t = gguf.get_tensor(p + "ls1.weight")) lw.ls1 = upload_f32_vec(t, D);
            if (auto* t = gguf.get_tensor(p + "ls2.weight")) lw.ls2 = upload_f32_vec(t, D);

            // Fuse Q, K, V matrices [3 * D, D] and biases [3 * D]
            const int64_t qkv_mat_elems = static_cast<int64_t>(D) * D;
            auto hq = tensor_to_f16(require_tensor(gguf, p + "attn_q.weight"));
            auto hk = tensor_to_f16(require_tensor(gguf, p + "attn_k.weight"));
            auto hv = tensor_to_f16(require_tensor(gguf, p + "attn_v.weight"));
            if (static_cast<int64_t>(hq.size()) != qkv_mat_elems ||
                static_cast<int64_t>(hk.size()) != qkv_mat_elems ||
                static_cast<int64_t>(hv.size()) != qkv_mat_elems) {
                throw std::runtime_error("Unexpected Q/K/V weight size at vision layer " + std::to_string(il));
            }
            std::vector<uint16_t> hqkv(3 * qkv_mat_elems);
            std::memcpy(hqkv.data() + 0 * qkv_mat_elems, hq.data(), qkv_mat_elems * sizeof(uint16_t));
            std::memcpy(hqkv.data() + 1 * qkv_mat_elems, hk.data(), qkv_mat_elems * sizeof(uint16_t));
            std::memcpy(hqkv.data() + 2 * qkv_mat_elems, hv.data(), qkv_mat_elems * sizeof(uint16_t));
            lw.wqkv = reinterpret_cast<half*>(alloc_weight(hqkv.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(lw.wqkv, hqkv.data(), hqkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            auto* qb = gguf.get_tensor(p + "attn_q.bias");
            auto* kb = gguf.get_tensor(p + "attn_k.bias");
            auto* vb = gguf.get_tensor(p + "attn_v.bias");
            if (qb || kb || vb) {
                std::vector<float> bqkv(static_cast<size_t>(3) * D, 0.0f);
                if (qb) {
                    auto v = tensor_to_f32(qb);
                    if (static_cast<int>(v.size()) != D) throw std::runtime_error("bad attn_q.bias");
                    std::memcpy(bqkv.data() + 0 * D, v.data(), D * sizeof(float));
                }
                if (kb) {
                    auto v = tensor_to_f32(kb);
                    if (static_cast<int>(v.size()) != D) throw std::runtime_error("bad attn_k.bias");
                    std::memcpy(bqkv.data() + 1 * D, v.data(), D * sizeof(float));
                }
                if (vb) {
                    auto v = tensor_to_f32(vb);
                    if (static_cast<int>(v.size()) != D) throw std::runtime_error("bad attn_v.bias");
                    std::memcpy(bqkv.data() + 2 * D, v.data(), D * sizeof(float));
                }
                lw.bqkv = reinterpret_cast<float*>(alloc_weight(bqkv.size() * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(lw.bqkv, bqkv.data(), bqkv.size() * sizeof(float), cudaMemcpyHostToDevice));
            }

            lw.wout = upload_f16_mat(require_tensor(gguf, p + "attn_out.weight"), qkv_mat_elems);
            if (auto* t = gguf.get_tensor(p + "attn_out.bias")) lw.bout = upload_f32_vec(t, D);

            lw.w_up = upload_f16_mat(require_tensor(gguf, p + "ffn_up.weight"), static_cast<int64_t>(I) * D);
            if (auto* t = gguf.get_tensor(p + "ffn_up.bias")) lw.b_up = upload_f32_vec(t, I);

            lw.w_down = upload_f16_mat(require_tensor(gguf, p + "ffn_down.weight"), static_cast<int64_t>(D) * I);
            if (auto* t = gguf.get_tensor(p + "ffn_down.bias")) lw.b_down = upload_f32_vec(t, D);
        }

        d_mm1_w_ = upload_f16_mat(mm1_w, static_cast<int64_t>(cfg_.projection_hidden_dim) * merged_dim);
        if (auto* t = gguf.get_tensor("mm.1.bias")) d_mm1_b_ = upload_f32_vec(t, cfg_.projection_hidden_dim);

        d_mm2_w_ = upload_f16_mat(mm2_w, static_cast<int64_t>(cfg_.projection_dim) * cfg_.projection_hidden_dim);
        if (auto* t = gguf.get_tensor("mm.2.bias")) d_mm2_b_ = upload_f32_vec(t, cfg_.projection_dim);
    } catch (...) {
        if (d_scratch_) cudaFree(d_scratch_);
        for (void* p : weight_allocs_) cudaFree(p);
        if (cublas_) cublasDestroy(cublas_);
        if (stream_) cudaStreamDestroy(stream_);
        throw;
    }
}

InklingVision::~InklingVision() {
    if (d_scratch_) cudaFree(d_scratch_);
    for (void* p : weight_allocs_) {
        if (p) cudaFree(p);
    }
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void InklingVision::validate_image_size(int width, int height) const {
    const VisionGrid g = compute_vision_grid(width, height, cfg_.patch_size, cfg_.spatial_merge_size);
    if (g.n_patches > kMaxPatches) {
        throw std::runtime_error("image produces " + std::to_string(g.n_patches) + " ViT patches (" +
                                 std::to_string(g.n_tokens) + " tokens), exceeding limit of " +
                                 std::to_string(kMaxPatches) + " patches");
    }
}

bool InklingVision::fit_image_to_limits(DecodedImage& img) const {
    return downscale_image_to_max_patches(img, kMaxPatches, cfg_.patch_size, cfg_.spatial_merge_size);
}

int InklingVision::estimate_tokens(int width, int height) const {
    return compute_vision_grid(width, height, cfg_.patch_size, cfg_.spatial_merge_size).n_tokens;
}

EncodedImage InklingVision::encode(const DecodedImage& img) {
    validate_image_size(img.width, img.height);
    const VisionGrid g = compute_vision_grid(img.width, img.height, cfg_.patch_size, cfg_.spatial_merge_size);
    const int n_seq = g.n_patches + 1;
    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int patch_elems = 3 * cfg_.patch_size * cfg_.patch_size;
    const int merged_dim = cfg_.spatial_merge_size * cfg_.spatial_merge_size * D;
    const int proj_hid = cfg_.projection_hidden_dim;
    const int proj_dim = cfg_.projection_dim;

    const std::vector<uint16_t> h_patches =
        extract_vision_patches_f16(img, cfg_.patch_size, cfg_.spatial_merge_size, cfg_.image_mean, cfg_.image_std);

    std::lock_guard<std::mutex> lk(mu_);

    // Scratch layout (all 256-byte aligned offsets within a single allocation)
    size_t off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        size_t cur = off;
        off += align_up(bytes, 256);
        return cur;
    };

    const size_t max_gemm_elems = std::max<size_t>(
        static_cast<size_t>(n_seq) * 3 * D,
        static_cast<size_t>(n_seq) * I
    );
    const size_t off_patches = reserve(h_patches.size() * sizeof(uint16_t));
    const size_t off_hidden = reserve(static_cast<size_t>(n_seq) * D * sizeof(float));
    const size_t off_x_f16 = reserve(static_cast<size_t>(n_seq) * D * sizeof(half));
    const size_t off_qkv = reserve(static_cast<size_t>(n_seq) * 3 * D * sizeof(float));
    const size_t off_q = reserve(static_cast<size_t>(n_seq) * D * sizeof(half));
    const size_t off_k = reserve(static_cast<size_t>(n_seq) * D * sizeof(half));
    const size_t off_v = reserve(static_cast<size_t>(n_seq) * D * sizeof(half));
    const size_t off_attn_out = reserve(static_cast<size_t>(n_seq) * D * sizeof(half));
    const size_t off_proj = reserve(static_cast<size_t>(n_seq) * std::max({D, proj_hid, proj_dim}) * sizeof(float));
    const size_t off_ffn_mid = reserve(static_cast<size_t>(std::max(n_seq * I, g.n_tokens * proj_hid)) * sizeof(float));
    const size_t off_ffn_act = reserve(static_cast<size_t>(std::max(n_seq * I, g.n_tokens * proj_hid)) * sizeof(half));
    const size_t off_merged = reserve(static_cast<size_t>(g.n_tokens) * merged_dim * sizeof(half));
    const size_t off_gemm_f16 = fp16_accum_ ? reserve(max_gemm_elems * sizeof(half)) : 0;

    ensure_scratch(off);
    uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_);

    half* d_patches = reinterpret_cast<half*>(base + off_patches);
    float* d_hidden = reinterpret_cast<float*>(base + off_hidden);
    half* d_x_f16 = reinterpret_cast<half*>(base + off_x_f16);
    float* d_qkv = reinterpret_cast<float*>(base + off_qkv);
    half* d_q = reinterpret_cast<half*>(base + off_q);
    half* d_k = reinterpret_cast<half*>(base + off_k);
    half* d_v = reinterpret_cast<half*>(base + off_v);
    half* d_attn_out = reinterpret_cast<half*>(base + off_attn_out);
    float* d_proj = reinterpret_cast<float*>(base + off_proj);
    float* d_ffn_mid = reinterpret_cast<float*>(base + off_ffn_mid);
    half* d_ffn_act = reinterpret_cast<half*>(base + off_ffn_act);
    half* d_merged = reinterpret_cast<half*>(base + off_merged);
    half* d_gemm_f16 = fp16_accum_ ? reinterpret_cast<half*>(base + off_gemm_f16) : nullptr;

    EncodedImage out;
    out.rows = g.rows;
    out.cols = g.cols;
    out.n_tokens = g.n_tokens;
    out.hidden_dim = proj_dim;
    out.hash0 = img.hash0;
    out.hash1 = img.hash1;
    out.embeds.resize(static_cast<size_t>(g.n_tokens) * proj_dim);

    try {
        CUDA_CHECK(cudaMemcpyAsync(d_patches, h_patches.data(), h_patches.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream_));

        // 1. Patch embedding into rows [1..n_patches] (keep FP32 accum for input projection precision)
        gemm_f16_f32(cublas_, stream_, g.n_patches, D, patch_elems, d_patches, d_patch_embd_w_, d_hidden + D, nullptr);

        // 2. Write CLS token into row 0 & add bilinearly interpolated 2D position embeddings to patch rows
        cuda::launch_vision_add_pos_and_cls(d_hidden, d_cls_embd_, d_pos_embd_, cfg_.posemb_grid_size,
                                            g.hp, g.wp, D, stream_);

        // 3. pre_layernorm (in-place)
        cuda::launch_vision_layernorm_f32(d_hidden, d_pre_ln_w_, d_pre_ln_b_, d_hidden, n_seq, D,
                                          cfg_.layer_norm_eps, stream_);

        // 4. ViT encoder blocks
        for (int il = 0; il < cfg_.num_layers; ++il) {
            const Layer& lw = layers_[il];

            cuda::launch_vision_layernorm_f16(d_hidden, lw.ln1_w, lw.ln1_b, d_x_f16, n_seq, D,
                                              cfg_.layer_norm_eps, stream_);
            gemm_f16_f32(cublas_, stream_, n_seq, 3 * D, D, d_x_f16, lw.wqkv, d_qkv, d_gemm_f16);
            cuda::launch_vision_qkv_bias_rope2d_split(d_qkv, lw.bqkv, d_q, d_k, d_v, n_seq, g.wp,
                                                      cfg_.num_heads, cfg_.head_dim, cfg_.rope_theta, stream_);
            cuda::launch_vision_flash_attn_f16(d_q, d_k, d_v, d_attn_out, n_seq,
                                               cfg_.num_heads, cfg_.head_dim, stream_);
            gemm_f16_f32(cublas_, stream_, n_seq, D, D, d_attn_out, lw.wout, d_proj, d_gemm_f16);
            cuda::launch_vision_residual_bias_layerscale(d_hidden, d_proj, lw.bout, lw.ls1, n_seq, D, stream_);

            cuda::launch_vision_layernorm_f16(d_hidden, lw.ln2_w, lw.ln2_b, d_x_f16, n_seq, D,
                                              cfg_.layer_norm_eps, stream_);
            gemm_f16_f32(cublas_, stream_, n_seq, I, D, d_x_f16, lw.w_up, d_ffn_mid, d_gemm_f16);
            cuda::launch_vision_bias_gelu_f16(d_ffn_mid, lw.b_up, d_ffn_act, n_seq, I, stream_);
            gemm_f16_f32(cublas_, stream_, n_seq, D, I, d_ffn_act, lw.w_down, d_proj, d_gemm_f16);
            cuda::launch_vision_residual_bias_layerscale(d_hidden, d_proj, lw.b_down, lw.ls2, n_seq, D, stream_);
        }

        // 5. Drop CLS & 2x2 spatial merge -> [n_tokens, merged_dim]
        cuda::launch_vision_spatial_merge_f16(d_hidden, d_merged, g.rows, g.cols,
                                              cfg_.spatial_merge_size, D, stream_);

        // 6. Projector MLP: mm.1 -> GELU -> mm.2 -> [n_tokens, proj_dim] (keep FP32 accum for output precision)
        gemm_f16_f32(cublas_, stream_, g.n_tokens, proj_hid, merged_dim, d_merged, d_mm1_w_, d_ffn_mid, nullptr);
        cuda::launch_vision_bias_gelu_f16(d_ffn_mid, d_mm1_b_, d_ffn_act, g.n_tokens, proj_hid, stream_);
        gemm_f16_f32(cublas_, stream_, g.n_tokens, proj_dim, proj_hid, d_ffn_act, d_mm2_w_, d_proj, nullptr);
        if (d_mm2_b_) {
            cuda::launch_vision_add_bias_f32(d_proj, d_mm2_b_, g.n_tokens, proj_dim, stream_);
        }

        CUDA_CHECK(cudaMemcpyAsync(out.embeds.data(), d_proj, out.embeds.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } catch (...) {
        cudaStreamSynchronize(stream_);
        release_oversized_scratch();
        throw;
    }

    release_oversized_scratch();
    return out;
}

} // namespace inkling
