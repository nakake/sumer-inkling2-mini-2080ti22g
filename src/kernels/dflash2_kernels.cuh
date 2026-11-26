#pragma once

#include "dspark_kernels.cuh"
#include "inkling/types.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling {
namespace cuda {

// DFlash2 draft kernels (dflash2.cpp). Attention, RoPE / head norms, SwiGLU and the candidate finalize are the
// DSpark kernels (dspark_kernels.cuh).

// out[r] = Q8_1(cat[f0[r], f1[r], f2[r], f3[r]]) for the fc projection; n_embd % 32 == 0.
void launch_concat4_q8_1(const FeaturePtrs4& src, int n_rows, int n_embd, block_q8_1* out, cudaStream_t stream);

// GroupedDynamicCausalConv, one stage (prepare or finish), kernel size 2, over the block rows r = 0 .. n_rows-1:
//   out[r][e] = sum_tap (base[tap][e] + dyn[r][tap * G + e / group]) * in[r - tap][e]   (in[-1] = 0)
// with G = n_embd / group. base is the stage's [2][n_embd] of base_kernel [stage][tap][n_embd] and dyn the stage's
// [2][G] of the kernel projection row (dyn_stride floats per row). No activation. out_q8 (Q8_1 of out) may be null.
void launch_dyn_conv(const float* in, const float* dyn, int dyn_stride, const float* base, int n_rows, int n_embd,
                     int group, float* out, block_q8_1* out_q8, cudaStream_t stream);

// Exact top-K (K <= 16) of each row's first n values: ids (ties to the lower id) and values, value-descending.
// cand_v / cand_i: [n_rows][kTopk16Seg * 16] scratch.
constexpr int kTopk16Seg = 64;
void launch_topk16_rows(const float* logits, int64_t row_stride, int n_rows, int n, int K, float* cand_v,
                        int32_t* cand_i, int32_t* out_i, float* out_v, cudaStream_t stream);

// CandidateSelector correction of one slot (pre-softcap):
//   scores[k] = cand_v[k] + sum_r pred[*prev][r] * hp[r] * succ[cand_i[k]][r]    (codebooks F16 [vocab][R])
// K <= 32, R % 32 == 0.
void launch_selector_scores(const half* pred, const half* succ, const float* hp, int R, const int32_t* prev,
                            const int32_t* cand_i, const float* cand_v, int K, float* scores, cudaStream_t stream);

} // namespace cuda
} // namespace inkling
