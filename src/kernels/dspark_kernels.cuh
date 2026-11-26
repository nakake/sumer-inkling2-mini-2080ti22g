#pragma once

#include "inkling/types.hpp"
#include "inkling/weights.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling {
namespace cuda {

struct FeaturePtrs4 {
    const float* p[4];
};

void launch_dspark_fuse(const FeaturePtrs4& src, const float* w, float* dst, int n_rows, int n_embd,
                        bool pre_norm, float eps, cudaStream_t stream);
void launch_rope_neox(float* x, int n_rows, int n_heads, int head_dim, int pos0, float base, cudaStream_t stream, int mode = 0);
void launch_store_kv_f16(const float* src, half* cache, int n_rows, int row_elems, int slot0, cudaStream_t stream);
void launch_draft_attn(const float* Q, const half* K, const half* V, float* out, int n_q, int n_head, int n_head_kv,
                       int head_dim, int k_lo, int k_hi, cudaStream_t stream);
void launch_swiglu_f32(const float* g, const float* u, float* a, int64_t n, cudaStream_t stream);
void launch_add_inplace(float* x, const float* y, int64_t n, cudaStream_t stream);
void launch_broadcast_rows(const float* src, float* dst, int n_rows, int n_embd, cudaStream_t stream);
void launch_add2_bias(const float* x, const float* wb, const float* bias, float* y, int n, cudaStream_t stream);

// Top-K (K <= 64) indices/values per row (approximate beyond the per-slice top-4, fine for drafting).
void launch_topk_rows(const float* logits, int64_t row_stride, int n_rows, int n, int K, float* cand_v, int32_t* cand_i,
                      int32_t* out_i, float* out_v, cudaStream_t stream);

// Per-call draft inputs read by the captured graphs (written by launch_set_draft_ctl, by value, so no
// host buffer outlives the launch).
struct DraftCtl {
    int32_t anchor = 0;
    int32_t pos0 = 0;
    float temperature = 0.0f; // <= 0: greedy (argmax), q is the T=1 softmax over the candidates (confidence)
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t seed_lo = 0, seed_hi = 0;
};
void launch_set_draft_ctl(DraftCtl* dst, const DraftCtl& v, cudaStream_t stream);

// Per (row, head) of in[row][in_stride] = [Q heads | K heads | V heads] (n_qh may be 0):
// Q: RMSNorm(q_norm) + RoPE -> q_out[row][n_qh*128]; K: RMSNorm(k_norm) + RoPE -> k_cache slot; V -> v_cache slot.
// Position of row r is ctl->pos0 + pos_add + r. Its cache slot is the position, or position & ring_mask for a
// power-of-two ring of 2^k slots (ring_mask = 2^k - 1; 0 = linear cache).
void launch_head_post(const float* in, int n_rows, int in_stride, int n_qh, int n_kvh, const float* q_norm,
                      const float* k_norm, float eps, float rope_base, int rope_mode, const DraftCtl* ctl, int pos_add,
                      float* q_out, half* k_cache, half* v_cache, cudaStream_t stream, int ring_mask = 0);
// Non-causal block attention of n_q query rows over key positions [k_lo, pos0 + n_k) (pos0 from ctl). Writes f32
// and Q8_1 outputs. head_dim 128, n_head / n_head_kv in 1..4. The keys are cut into n_split fixed splits
// (graph-safe: independent of pos0) whose partials go to part [n_q][n_head][n_split][128] / meta [n_q][n_head][n_split].
//   q_row0 < 0 (DSpark): one window for the block, k_lo = is_swa ? max(0, pos0 - n_swa + 1) : 0.
//   q_row0 >= 0: query qi is block row q_row0 + qi at position pos0 + q_row0 + qi and sees the keys within n_swa
//                of it, k_lo = is_swa ? max(0, pos0 + q_row0 + qi - n_swa + 1) : 0 (HF sliding_window |q - k| < n_swa).
// ring_mask != 0: key position j is read from cache slot j & ring_mask (launch_head_post's ring).
constexpr int kDraftAttnSplits = 4;
void launch_draft_attn_dev(const float* Q, const half* K, const half* V, float* out, block_q8_1* out_q8, float* part,
                           float2* meta, int n_split, int n_q, int n_k, int n_head, int n_head_kv, const DraftCtl* ctl,
                           bool is_swa, int n_swa, cudaStream_t stream, int q_row0 = -1, int ring_mask = 0);
// x += o (o may be null); h = RMSNorm(x) * w; hq = Q8_1(h)
void launch_add_rms_norm_q8_1(float* x, const float* o, const float* w, float* h, block_q8_1* hq, int n_embd, int n_rows,
                              float eps, cudaStream_t stream);
// a = silu(gu[:, :n_ff]) * gu[:, n_ff:] -> Q8_1
void launch_swiglu_q8_1(const float* gu, int n_ff, int n_rows, block_q8_1* act_q8, cudaStream_t stream);

// One draft slot: scores = cand_v (+ LM_row . delta if delta != null), softcapped when apply_softcap, then the
// draft token: argmax (greedy) or a sample from q (ctl sampling params over the K candidates, sample_host
// semantics). Writes the token, the K candidate ids (score-descending) with their q, and conf = max q.
// scores_scratch: [K] floats.
void launch_rescore_finalize(const PackedWeight& lm, const int32_t* cand_i, const float* cand_v, int K, const float* delta,
                             bool apply_softcap, float softcap, const DraftCtl* ctl, int slot, float* scores_scratch,
                             int32_t* out_tok, int32_t* out_ids, float* out_q, float* out_conf, cudaStream_t stream);

// Markov head, one slot. joint_out[3R] = W_joint . [state; w1[*prev]; a; b]  (W_joint F16 [3R][2R+2E])
void launch_markov_joint(const float* state, const half* w1, const int32_t* prev, const float* a, const float* b,
                         const half* w_joint, float* joint_out, int R, int E, cudaStream_t stream);
// state <- cand + gate * (state - cand); delta[E] = W_ho . tanh(chunk2) + b_ho  (W_ho F16 [E][R])
void launch_markov_hidden(const float* joint_out, const float* joint_b, float* state, const half* w_ho, const float* b_ho,
                          float* delta, int R, int E, cudaStream_t stream);

// Low-rank Markov head: P = LM . [W_ho | b_ho] precomputed at load (rows [v0, v0 + n) of the SoA Q8_0 LM head).
void launch_dequant_soa_q8_0_rows_f32(const PackedWeight& W, int64_t v0, int64_t n, float* dst, cudaStream_t stream);
// src[n][R + 1] f32 -> rows [v0, v0 + n) of the SoA Q8_0 P (first R columns) and c[v] (last column)
void launch_quantize_rows_soa_q8_0(const float* src, int64_t v0, int64_t n, int R, PackedWeight& P, float* c,
                                   cudaStream_t stream);
// state <- cand + gate * (state - cand); m = tanh(chunk2) as Q8_1 (one CTA)
void launch_markov_update_q8(const float* joint_out, const float* joint_b, float* state, block_q8_1* m_q8, int R,
                             cudaStream_t stream);
// row[i] = softcap(row[i] + pm[i] + c[i]) for i < n
void launch_combine_softcap(float* row, const float* pm, const float* c, int n, float softcap, cudaStream_t stream);

} // namespace cuda
} // namespace inkling
