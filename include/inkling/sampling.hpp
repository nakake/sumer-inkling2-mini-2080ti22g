#pragma once

#include "engine.hpp"
#include <cstdint>
#include <random>
#include <vector>

namespace inkling {

// Distribution over a subset of the vocabulary (ids with probs summing to 1; everything else has p = 0).
struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<float> probs;
    float prob_of(int32_t id) const;
    int32_t sample(double u) const; // u in [0, 1)
};

// Target distribution of one logits row with sample_host semantics (openai_api.cpp): top_k -> tempered softmax ->
// min_p (relative to the top token) -> top_p (cumulative over the score-sorted list, mass relative to the top_k
// set) -> renormalize. temperature <= 0 gives the argmax as a point mass.
void build_target_dist(const float* logits, int n_vocab, const SamplerParams& sp, SparseDist& out);

// build_target_dist of a host-processed row (TokenPolicy / grammar): ids whose logit is -inf, and with `allowed`
// every id outside it, get probability exactly 0 and never appear in `out`. sampling.cpp is built with
// -ffast-math, so the -inf entries are clamped to a finite floor before any arithmetic touches them. A row with
// nothing left falls back to a point mass on allowed[0] (or id 0).
void build_masked_target_dist(const float* logits, int n_vocab, const std::vector<int32_t>* allowed,
                              const SamplerParams& sp, std::vector<float>& scratch, SparseDist& out);

// One step of exact speculative sampling (Leviathan et al.): draft token x was drawn from q. Accept x with
// probability min(1, p(x) / q(x)); otherwise return a sample of normalize(max(0, p - q)). The result is
// distributed exactly as p. Returns true when x was accepted (then *out = x).
bool speculative_accept_token(const SparseDist& p, const SparseDist& q, int32_t x, std::mt19937_64& rng, int32_t* out);

// Full block: rows = d + 1 target logit rows ([anchor, x_0..x_{d-1}] verify), q[i] the draft distribution of
// slot i. Returns the number of accepted drafts n (0..d) and sets *next to the residual sample (n < d) or the
// bonus sample from row d (n == d).
int speculative_accept_block(const float* rows, int n_vocab, const int32_t* drafts, const SparseDist* q, int d,
                             const SamplerParams& sp, std::mt19937_64& rng, int32_t* next);

} // namespace inkling
