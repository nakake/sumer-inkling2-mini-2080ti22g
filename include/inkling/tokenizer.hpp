#pragma once

#include "gguf.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

// One assistant tool call as the chat template renders it.
struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments; // args object as the template prints it (top-level keys sorted, compact; see server)
};

struct ChatContentPart {
    enum class Type { Text, Image };
    Type type = Type::Text;
    std::string text;
    int image_index = -1; // index into caller's image array when type == Image
};

struct ChatMessage {
    std::string role;    // system, user, assistant, tool
    std::string content;
    std::string reasoning_content;
    std::string name;
    // The template distinguishes `content` as a string, a list of parts (one text/image block per part) and null
    // (no text block at all).
    bool content_null = false;
    bool content_is_parts = false;
    std::vector<std::string> content_parts;
    std::vector<ChatContentPart> parts;   // ordered multimodal parts (if populated, overrides content_parts)
    std::vector<ChatToolCall> tool_calls; // assistant
    std::string tool_call_id;             // tool: resolves the header name when `name` is empty
};

struct ChatFormatOptions {
    double reasoning_effort = 0.9;
    bool add_generation_prompt = true;
    std::string tools_json; // tool_declare payload (sorted-key compact JSON array); empty: no declaration
    std::vector<std::string> trailing_system; // system messages right before the generation prompt
};

class InklingTokenizer {
public:
    static InklingTokenizer from_gguf(const GGUFFile& gguf);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            double reasoning_effort = 0.9,
                            bool add_generation_prompt = true) const;
    // Mirrors the GGUF's tokenizer.chat_template (tools, tool calls, tool results, content forms), plus the
    // generation prompt and the server's trailing system messages.
    std::string format_chat(const std::vector<ChatMessage>& messages, const ChatFormatOptions& opt) const;

    // Encodes a multimodal chat directly into token IDs, expanding each Image part into
    // image_token_counts[part.image_index] copies of image_token_id() without letting literal
    // `<|unused_200054|>` text interfere, and writes each image's start offset into out_image_offsets.
    void encode_chat_multimodal(const std::vector<ChatMessage>& messages,
                                const ChatFormatOptions& opt,
                                const std::vector<int>& image_token_counts,
                                std::vector<int32_t>& out_tokens,
                                std::vector<int>& out_image_offsets) const;

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    int32_t eos_id() const { return eos_id_; }
    int32_t eot_id() const { return eot_id_; }
    int32_t image_token_id() const { return image_token_id_; }
    bool is_special(int32_t id) const;

private:
    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::string> sorted_specials_;
    std::unordered_map<std::string, int32_t> merge_ranks_;

    int32_t eos_id_ = 200006;
    int32_t eot_id_ = 200006;
    int32_t image_token_id_ = 200054;

    // TokenVocab::get's per-instance cache (a const TokenVocab), guarded by TokenVocab's lock. It lives here, not
    // in a map keyed by address, so a tokenizer recreated at a freed one's address never sees a stale vocab.
    friend class TokenVocab;
    mutable std::shared_ptr<const void> token_vocab_;

    std::vector<int32_t> bpe_encode_chunk(const std::string& chunk) const;
    std::vector<std::string> pretokenize_gpt4o(const std::string& text) const;
};

} // namespace inkling
