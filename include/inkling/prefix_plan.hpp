#pragma once

// Where to take prefix checkpoints of a prompt (host-only, shared by the single-sequence Generator and the batch
// scheduler). A checkpoint can sit at any position, so a prompt is checkpointed at its full length (the next turn
// of a chat extends it) and, when it shares an earlier prefix with a recent prompt but diverges after it (a common
// system / tool prompt, or the same prompt sent again), also at the end of that shared prefix: the cache restores
// only strict prefixes, so without the interior split such requests would never hit.

#include "engine.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <vector>

namespace inkling {

// Pulls len back to the start of an image span it would cut: the span's embeddings come from one encoder run,
// and a checkpoint inside it could not tell a later request with a different image apart.
inline int clamp_out_of_image_span(int len, const std::vector<ImageSpanTag>& tags) {
    for (const auto& t : tags) {
        if (t.offset < len && len < t.offset + t.n_tokens) len = t.offset;
    }
    return len;
}

// Longest prefix two prompts share as model input: equal tokens and, for every image span starting inside it,
// the same span and image hashes (image placeholder tokens are identical whatever the image).
inline int compute_prefix_lcp(const std::vector<int32_t>& tok_a, const std::vector<ImageSpanTag>& tags_a,
                              const std::vector<int32_t>& tok_b, const std::vector<ImageSpanTag>& tags_b) {
    const size_t n = std::min(tok_a.size(), tok_b.size());
    int k = static_cast<int>(std::mismatch(tok_a.begin(), tok_a.begin() + n, tok_b.begin()).first - tok_a.begin());
    for (size_t i = 0; i < std::max(tags_a.size(), tags_b.size()); ++i) {
        const bool in_a = i < tags_a.size(), in_b = i < tags_b.size();
        const int first = std::min(in_a ? tags_a[i].offset : k, in_b ? tags_b[i].offset : k);
        if (first >= k) break;
        if (in_a && in_b && tags_a[i] == tags_b[i]) continue;
        k = first;
        break;
    }
    return clamp_out_of_image_span(clamp_out_of_image_span(k, tags_a), tags_b);
}

// The last few prompts (tokens and image tags only), most recent first, for finding shared prefixes.
class RecentPrompts {
public:
    static constexpr size_t kMaxRecent = 16;

    int longest_match(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags) const {
        int best = 0;
        for (const auto& e : entries_) best = std::max(best, compute_prefix_lcp(tokens, tags, e.tokens, e.tags));
        return best;
    }

    void record(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens == tokens && it->tags == tags) {
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        entries_.push_front({tokens, tags});
        if (entries_.size() > kMaxRecent) entries_.pop_back();
    }

    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::vector<int32_t> tokens;
        std::vector<ImageSpanTag> tags;
    };
    std::list<Entry> entries_;
};

// Checkpoint lengths to capture while prefilling a prompt of prompt_len tokens, in increasing order (at most 2):
// the end of the prefix shared with a recent prompt (recent_lcp; kept below prompt_len so an identical prompt
// sent again restores all but its last token), then the whole prompt. restored_len tokens were restored from a
// checkpoint, so nothing at or below it is worth capturing again.
inline std::vector<int> plan_prefix_checkpoints(int prompt_len, int restored_len, int recent_lcp,
                                                int min_checkpoint_tokens, const std::vector<ImageSpanTag>& tags,
                                                const std::function<bool(int)>& has_checkpoint) {
    std::vector<int> out;
    const int k = clamp_out_of_image_span(std::min(recent_lcp, prompt_len - 1), tags);
    if (k >= min_checkpoint_tokens && k > restored_len && k < prompt_len && !has_checkpoint(k)) out.push_back(k);
    if (prompt_len >= min_checkpoint_tokens && prompt_len > restored_len && !has_checkpoint(prompt_len)) {
        out.push_back(prompt_len);
    }
    return out;
}

// A single-slot cache would evict the shared-prefix checkpoint with the full-prompt one stored right after it;
// the shared prefix is the one the next different request can use.
inline void limit_checkpoints_to_slots(std::vector<int>& targets, int slots) {
    if (slots <= 1 && targets.size() > 1) targets.resize(1);
}

} // namespace inkling
