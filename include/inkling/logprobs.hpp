#pragma once

// OpenAI `logprobs` / `top_logprobs`: request parsing, per-token log-softmax with a bounded top-k, and the JSON
// shapes of /v1/chat/completions (`choices[].logprobs.content`) and /v1/completions (`choices[].logprobs`).

#include "json.hpp"
#include "tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

// OpenAI caps top_logprobs (chat) and logprobs (completions) at 20.
inline constexpr int kMaxTopLogprobs = 20;

// Reported for a token whose logit is masked (-inf / <= -1e30, out of range or an all-masked row). OpenAI's API
// itself reports -9999.0 for such tokens, and a finite value keeps every emitted document valid JSON.
inline constexpr float kMaskedLogprob = -9999.0f;

struct TopLogprobEntry {
    int32_t token_id = 0;
    float logprob = 0.0f;
};

struct TokenLogprob {
    int32_t token_id = 0;
    float logprob = 0.0f;
    std::vector<TopLogprobEntry> top; // descending logprob, ties broken by smaller token_id
};

// Chat: `logprobs` (bool, default false) and `top_logprobs` (integer 0..20, default 0). A non-null
// `top_logprobs` without `logprobs: true` is rejected. Throws RequestError(400, ..., param).
void parse_chat_logprobs(const Json& req, bool& logprobs, int& top_logprobs);
// Completions: `logprobs` is an integer 0..20 (null/absent: off). Throws RequestError(400, ..., "logprobs").
void parse_completion_logprobs(const Json& req, bool& logprobs, int& top_logprobs);

// Log-softmax of `logits` (one full row; entries that are non-finite or <= -1e30 count as masked) evaluated at
// `chosen_id`, plus the top_k (clamped to [0, min(V, 20)]) unmasked entries. O(V log K) with a size-K heap.
// The chosen logprob is kMaskedLogprob when chosen_id is masked or out of range; `top` holds only unmasked ids,
// so it can be shorter than top_k (empty for an all-masked row).
TokenLogprob compute_token_logprob(const std::vector<float>& logits, int32_t chosen_id, int top_k);

// {"token":..,"logprob":..,"bytes":[..],"top_logprobs":[{"token":..,"logprob":..,"bytes":[..]},..]}
// `token` is the decoded text (invalid UTF-8 of a partial byte token becomes U+FFFD); `bytes` are the exact raw bytes.
std::string format_chat_logprob_item(const InklingTokenizer& tok, const TokenLogprob& lp);
// {"content":[item,..]}
std::string format_chat_logprobs_object(const InklingTokenizer& tok, const std::vector<TokenLogprob>& items);
// {"tokens":[..],"token_logprobs":[..],"top_logprobs":[..],"text_offset":[..]}
// top_k > 0: top_logprobs[i] is {token: logprob, ..} (a key repeated after U+FFFD replacement keeps its first,
// higher value); top_k == 0: "top_logprobs":[]. Only the first min(items, text_offsets) tokens are emitted so the
// arrays always have equal length.
std::string format_completion_logprobs(const InklingTokenizer& tok, const std::vector<TokenLogprob>& items,
                                       const std::vector<size_t>& text_offsets, int top_k);

} // namespace inkling
