#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace inkling {
namespace cuda {

// Writes row 0 (CLS) from cls_embd[D] and adds bilinearly interpolated pos_embd[grid_size*grid_size, D]
// (align_corners=false, border clamp) to patch rows hidden[1..hp*wp, D] in-place.
void launch_vision_add_pos_and_cls(float* hidden,
                                     const float* cls_embd,
                                     const float* pos_embd,
                                     int grid_size,
                                     int hp,
                                     int wp,
                                     int D,
                                     cudaStream_t stream);

// Standard LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b. Supports y == x in-place.
void launch_vision_layernorm_f32(const float* x,
                                 const float* w,
                                 const float* b,
                                 float* y,
                                 int n_rows,
                                 int D,
                                 float eps,
                                 cudaStream_t stream);

void launch_vision_layernorm_f16(const float* x,
                                 const float* w,
                                 const float* b,
                                 half* y,
                                 int n_rows,
                                 int D,
                                 float eps,
                                 cudaStream_t stream);

// Adds bias bqkv[3*D] to qkv_f32[n_seq, 3*D], splits Q/K/V into [n_seq, num_heads, head_dim] halfs,
// and applies 2D axial pairwise interleaved RoPE (width on [0, hd/2), height on [hd/2, hd)) to Q and K.
// Row 0 (CLS) has (pos_w, pos_h) = (0, 0); row 1 + py*wp + px has (px + 1, py + 1).
void launch_vision_qkv_bias_rope2d_split(const float* qkv_f32,
                                         const float* bqkv,
                                         half* q_f16,
                                         half* k_f16,
                                         half* v_f16,
                                         int n_seq,
                                         int wp,
                                         int num_heads,
                                         int head_dim,
                                         float rope_theta,
                                         cudaStream_t stream);

// Bidirectional online-softmax tiled attention over [n_seq, num_heads, head_dim] FP16 tensors.
// Uses Turing+ Tensor Core mma.sync m16n8k8 when head_dim == 64, 16-byte aligned pointers, and allow_mma == true.
void launch_vision_flash_attn_f16(const half* q,
                                  const half* k,
                                  const half* v,
                                  half* out,
                                  int n_seq,
                                  int num_heads,
                                  int head_dim,
                                  cudaStream_t stream,
                                  bool allow_mma = true);

// hidden[i, d] += ls[d] * (proj[i, d] + bias[d]) (bias or ls may be nullptr, treating bias=0 / ls=1).
void launch_vision_residual_bias_layerscale(float* hidden,
                                            const float* proj,
                                            const float* bias,
                                            const float* ls,
                                            int n_rows,
                                            int D,
                                            cudaStream_t stream);

// out_f16[i, c] = half(gelu_erf(in_f32[i, c] + bias[c])) (bias may be nullptr).
void launch_vision_bias_gelu_f16(const float* in_f32,
                                 const float* bias,
                                 half* out_f16,
                                 int n_rows,
                                 int cols,
                                 cudaStream_t stream);

// Skips row 0 (CLS) of hidden[1 + hp*wp, D] and packs merge*merge spatial blocks into
// merged_f16[rows * cols, merge * merge * D] in (in_r, in_c) raster order within each block.
void launch_vision_spatial_merge_f16(const float* hidden,
                                     half* merged_f16,
                                     int rows,
                                     int cols,
                                     int merge,
                                     int D,
                                     cudaStream_t stream);

// y[i, c] += bias[c] (in-place, float32).
void launch_vision_add_bias_f32(float* y,
                                const float* bias,
                                int n_rows,
                                int cols,
                                cudaStream_t stream);

// dst_f16[n_blocks * 32] = dequantized GGUF Q8_0 blocks (34-byte AoS, src 2-byte aligned, dst 16-byte
// aligned). Bit-identical to the Q8_0 branch of launch_dequantize_to_f16, at one block per thread.
void launch_vision_dequant_q8_0_f16(const void* src, half* dst_f16, int64_t n_blocks, cudaStream_t stream);

} // namespace cuda
} // namespace inkling
