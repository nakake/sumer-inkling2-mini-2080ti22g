#include "inkling/server_common.hpp"

#include <string>

namespace inkling {

void validate_prompt(const std::vector<int32_t>& prompt, int ctx) {
    if (prompt.empty()) throw RequestError(400, "prompt is empty after tokenization");
    if (static_cast<int64_t>(prompt.size()) >= ctx) {
        throw RequestError(400, "prompt has " + std::to_string(prompt.size()) +
                                    " tokens, which exceeds the context window (" + std::to_string(ctx) + ")");
    }
}

bool prefix_tags_match(const std::vector<ImageSpanTag>& cp_tags, int cp_len,
                       const std::vector<ImageSpanTag>& req_tags) {
    std::vector<ImageSpanTag> expected;
    for (const auto& t : req_tags) {
        if (t.offset < cp_len) expected.push_back(t);
    }
    return cp_tags == expected;
}

std::vector<EmbedOverride> build_range_overrides(int start_pos, int end_pos,
                                                 const std::vector<ImageSpanTag>& tags,
                                                 const std::vector<EncodedImage>& encs) {
    std::vector<EmbedOverride> ovs;
    for (size_t i = 0; i < tags.size(); ++i) {
        const int a = std::max(tags[i].offset, start_pos);
        const int b = std::min(tags[i].offset + tags[i].n_tokens, end_pos);
        if (b > a) {
            ovs.push_back({
                a - start_pos,
                b - a,
                encs[i].embeds.data() + static_cast<size_t>(a - tags[i].offset) * encs[i].hidden_dim,
            });
        }
    }
    return ovs;
}

} // namespace inkling
