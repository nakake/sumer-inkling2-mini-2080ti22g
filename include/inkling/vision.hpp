#pragma once

#include "image_decode.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace inkling {

struct VisionConfig {
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int num_layers = 23;
    int num_heads = 16;
    int head_dim = 64;
    int patch_size = 20;
    int spatial_merge_size = 2;
    int posemb_grid_size = 32;
    int projection_hidden_dim = 4096;
    int projection_dim = 2304;
    float layer_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    std::string projector_type = "inkling2v";
    std::string summary() const;
};

struct EncodedImage {
    int rows = 0;
    int cols = 0;
    int n_tokens = 0;
    int hidden_dim = 0;
    std::vector<float> embeds; // [n_tokens, hidden_dim] row-major on host
    uint64_t hash0 = 0;
    uint64_t hash1 = 0;
};

// Loads an Inkling 2 vision projector (`mmproj-F16.gguf`) onto the GPU and encodes RGB images
// into text-model hidden embeddings (`[rows * cols, projection_dim]`). Thread-safe via internal mutex.
class InklingVision {
public:
    // Caps native ViT patches per image (8192 patches = 2048 LM tokens) so huge images cannot OOM VRAM.
    static constexpr int kMaxPatches = 8192;

    InklingVision(const std::string& mmproj_path, int expected_text_dim = 0, bool fp16_accum = false);
    ~InklingVision();

    InklingVision(const InklingVision&) = delete;
    InklingVision& operator=(const InklingVision&) = delete;

    const VisionConfig& config() const { return cfg_; }
    size_t vram_bytes() const { return weights_vram_bytes_; }
    void set_fp16_accum(bool enabled) { fp16_accum_ = enabled; }
    bool fp16_accum() const { return fp16_accum_; }

    // Throws std::runtime_error if width/height produces more than kMaxPatches ViT patches.
    void validate_image_size(int width, int height) const;
    int estimate_tokens(int width, int height) const;
    // Downscales img (aspect-preserving, area filter) so it fits kMaxPatches; returns whether it was resized.
    bool fit_image_to_limits(DecodedImage& img) const;

    // Runs image patchification, ViT + 2D RoPE + 2x2 merge + MLP projector on GPU.
    EncodedImage encode(const DecodedImage& img);

private:
    struct Layer {
        float* ln1_w = nullptr;
        float* ln1_b = nullptr;
        half* wqkv = nullptr;      // [3 * D, D] (Q, K, V concatenated)
        float* bqkv = nullptr;     // [3 * D]
        half* wout = nullptr;      // [D, D]
        float* bout = nullptr;     // [D]
        float* ls1 = nullptr;      // [D]
        float* ln2_w = nullptr;
        float* ln2_b = nullptr;
        half* w_up = nullptr;      // [I, D]
        float* b_up = nullptr;     // [I]
        half* w_down = nullptr;    // [D, I]
        float* b_down = nullptr;   // [D]
        float* ls2 = nullptr;      // [D]
    };

    VisionConfig cfg_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    std::mutex mu_;

    // Uploaded weights
    half* d_patch_embd_w_ = nullptr;  // [D, 3 * patch_size * patch_size]
    float* d_cls_embd_ = nullptr;     // class_embd + class_position_embd [D]
    float* d_pos_embd_ = nullptr;     // [grid * grid, D]
    float* d_pre_ln_w_ = nullptr;     // [D]
    float* d_pre_ln_b_ = nullptr;     // [D]
    std::vector<Layer> layers_;
    half* d_mm1_w_ = nullptr;         // [proj_hidden, D * merge^2]
    float* d_mm1_b_ = nullptr;        // optional
    half* d_mm2_w_ = nullptr;         // [proj_dim, proj_hidden]
    float* d_mm2_b_ = nullptr;        // optional

    std::vector<void*> weight_allocs_;
    size_t weights_vram_bytes_ = 0;

    // Dynamic workspace (retained up to kRetainedScratchBytes)
    static constexpr size_t kRetainedScratchBytes = 64ULL * 1024 * 1024;
    bool fp16_accum_ = false;
    void* d_scratch_ = nullptr;
    size_t scratch_cap_ = 0;

    void* alloc_weight(size_t bytes);
    void ensure_scratch(size_t bytes);
    void release_oversized_scratch();
};

} // namespace inkling
