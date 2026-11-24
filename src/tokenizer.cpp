#include "inkling/tokenizer.hpp"
#include "inkling/json.hpp"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace inkling {

namespace {

// GPT-2 byte-to-unicode mapping (inverse and forward)
struct ByteUnicodeTable {
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteUnicodeTable() {
        bool is_direct[256]{};
        for (int b = 33; b <= 126; ++b) is_direct[b] = true;
        for (int b = 161; b <= 172; ++b) is_direct[b] = true;
        for (int b = 174; b <= 255; ++b) is_direct[b] = true;

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
            // Encode cp to UTF-8
            if (cp < 0x80) {
                byte_to_utf8[b].push_back(static_cast<char>(cp));
            } else {
                byte_to_utf8[b].push_back(static_cast<char>(0xC0 | (cp >> 6)));
                byte_to_utf8[b].push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
    }
};

const ByteUnicodeTable& get_byte_table() {
    static const ByteUnicodeTable tbl;
    return tbl;
}

// Decode one UTF-8 codepoint at pos, advancing pos
uint32_t next_utf8(const std::string& s, size_t& pos) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) {
        ++pos;
        return c;
    }
    uint32_t cp = 0;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) {
        cp = c & 0x1F;
        len = 2;
    } else if ((c & 0xF0) == 0xE0) {
        cp = c & 0x0F;
        len = 3;
    } else if ((c & 0xF8) == 0xF0) {
        cp = c & 0x07;
        len = 4;
    } else {
        ++pos;
        return c;
    }
    if (pos + len > s.size()) {
        ++pos;
        return c;
    }
    for (size_t i = 1; i < len; ++i) {
        uint8_t cc = static_cast<uint8_t>(s[pos + i]);
        if ((cc & 0xC0) != 0x80) {
            ++pos;
            return c;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    pos += len;
    return cp;
}

bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0xA0 || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200B);
}

bool is_cp_newline(uint32_t cp) {
    return cp == '\n' || cp == '\r';
}

bool is_cp_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_cp_upper(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) ||
           (cp >= 0xFF21 && cp <= 0xFF3A);
}

bool is_cp_lower(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF) ||
           (cp >= 0xFF41 && cp <= 0xFF5A);
}

bool is_cp_letter(uint32_t cp) {
    if (is_cp_upper(cp) || is_cp_lower(cp)) return true;
    // Latin Extended, Greek, Cyrillic, Japanese, CJK, Hangul, Combining marks
    if (cp >= 0x0100 && cp <= 0x02AF) return true;
    if (cp >= 0x0300 && cp <= 0x036F) return true; // combining marks
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek/Cyrillic
    if (cp >= 0x3040 && cp <= 0x309F) return true; // Hiragana
    if (cp >= 0x30A0 && cp <= 0x30FF) return true; // Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0xFF66 && cp <= 0xFF9F) return true; // Halfwidth Katakana
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

bool match_contraction(const std::string& text, size_t pos, size_t& end_pos) {
    if (pos + 1 >= text.size() || text[pos] != '\'') return false;
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        end_pos = pos + 2;
        return true;
    }
    if (pos + 2 < text.size()) {
        char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            end_pos = pos + 3;
            return true;
        }
    }
    return false;
}

} // namespace

InklingTokenizer InklingTokenizer::from_gguf(const GGUFFile& gguf) {
    InklingTokenizer tok;
    tok.id_to_token_ = gguf.get_str_arr("tokenizer.ggml.tokens");
    if (tok.id_to_token_.empty()) {
        throw std::runtime_error("GGUF missing tokenizer.ggml.tokens");
    }
    auto types = gguf.get_i64_arr("tokenizer.ggml.token_type");
    tok.token_types_.resize(tok.id_to_token_.size(), 1);
    for (size_t i = 0; i < types.size() && i < tok.token_types_.size(); ++i) {
        tok.token_types_[i] = static_cast<int32_t>(types[i]);
    }

    tok.token_to_id_.reserve(tok.id_to_token_.size());
    for (size_t i = 0; i < tok.id_to_token_.size(); ++i) {
        int32_t id = static_cast<int32_t>(i);
        const std::string& s = tok.id_to_token_[i];
        tok.token_to_id_[s] = id;
        // Special / control tokens (type 3 = control, type 4 = user_defined / unused)
        if (tok.token_types_[i] == 3 || tok.token_types_[i] == 4 ||
            (s.size() >= 4 && s.rfind("<|", 0) == 0 && s.substr(s.size() - 2) == "|>")) {
            tok.special_to_id_[s] = id;
            tok.sorted_specials_.push_back(s);
        }
    }
    std::sort(tok.sorted_specials_.begin(), tok.sorted_specials_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    auto merges = gguf.get_str_arr("tokenizer.ggml.merges");
    tok.merge_ranks_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        tok.merge_ranks_.emplace(merges[i], static_cast<int32_t>(i));
    }

    tok.eos_id_ = static_cast<int32_t>(gguf.get_i64("tokenizer.ggml.eos_token_id", 200006));
    tok.eot_id_ = static_cast<int32_t>(gguf.get_i64("tokenizer.ggml.eot_token_id", tok.eos_id_));
    if (auto it = tok.special_to_id_.find("<|unused_200054|>"); it != tok.special_to_id_.end()) {
        tok.image_token_id_ = it->second;
    } else if (auto it2 = tok.token_to_id_.find("<|unused_200054|>"); it2 != tok.token_to_id_.end()) {
        tok.image_token_id_ = it2->second;
    }
    return tok;
}

bool InklingTokenizer::is_special(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(token_types_.size())) return false;
    if (token_types_[id] == 3 || token_types_[id] == 4) return true;
    const std::string& s = id_to_token_[id];
    return s.size() >= 4 && s.rfind("<|", 0) == 0 && s.substr(s.size() - 2) == "|>";
}

std::vector<std::string> InklingTokenizer::pretokenize_gpt4o(const std::string& text) const {
    // Matches GPT-4o pattern:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | \p{N}{1,3}
    // |  ?[^\s\p{L}\p{N}]+[\r\n/]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    std::vector<std::string> out;
    size_t pos = 0;
    const size_t n = text.size();

    auto peek_cp = [&](size_t p, size_t& next_p) -> uint32_t {
        next_p = p;
        return next_utf8(text, next_p);
    };

    while (pos < n) {
        size_t p1 = pos;
        uint32_t cp0 = next_utf8(text, p1);

        // Helper for word run starting at letter_start (with optional 1 non-letter prefix)
        auto try_word = [&](size_t start, size_t cur_pos, uint32_t first_cp) -> bool {
            // Branch 1: zero or more non-lower letters followed by >=1 non-upper letters, OR >=1 non-lower followed by >=0 non-upper
            // Since CJK/Hiragana/Katakana are neither ASCII upper nor ASCII lower, treat them as Lo (both non-lower and non-upper).
            // In GPT-4o regex: upper/Lo* + lower/Lo+ OR upper/Lo+ + lower/Lo*
            // Wait: if we have Upper followed by Lower, e.g. "Hello" -> 1 token; "HELLO" -> 1 token; "HTMLParser" -> "HTML" + "Parser"?
            // In GPT-4o: (?!\p{Ll})* (\p{Ll})+ takes Lower after Upper, so "HTMLParser" -> "HTMLP"? No, greedy [^\p{Ll}]* before [^\p{Lu}]+ would eat HTMLP and backtrack 1 to leave P for "Parser"!
            // Actually let's check both branches cleanly:
            size_t p = cur_pos;
            bool has_upper = is_cp_upper(first_cp);
            bool has_lower = !has_upper; // lower or caseless letter (Lo)
            while (p < n) {
                size_t np = p;
                uint32_t cp = peek_cp(p, np);
                if (!is_cp_letter(cp)) break;
                if (is_cp_upper(cp)) {
                    if (has_lower) break; // upper after lower starts a new token
                    has_upper = true;
                } else if (is_cp_lower(cp)) {
                    has_lower = true;
                } else {
                    // Caseless letter (CJK/Hiragana/Katakana/etc.)
                    has_lower = true;
                }
                p = np;
            }
            // Note: for CamelCase like "HTMLParser": first branch fails on 'P' because 'a' needs [^\p{Lu}]+ after [^\p{Ll}]*, wait: in regex `U* L+`, 'H','T','M','L' are U, 'P' is U, 'a','r','s','e','r' are L -> so HTMLParser is ONE token unless separated! Actually wait: in GPT4o regex `[U]*[L]+` matches "HTMLParser" as ONE token, while "XMLHTTP" matches branch 2 `[U]+[L]*` as "XMLHTTP"! Wait: what about "helloWorld"? "hello" is L+, stops at 'W', then "World" is U+L+! Our `if (is_cp_upper(cp) && has_lower) break;` handles "helloWorld" -> "hello", "World" AND "HTMLParser" -> "HTMLParser" AND "XML" -> "XML" identically!
            size_t end_c = p;
            if (match_contraction(text, p, end_c)) {
                p = end_c;
            }
            out.push_back(text.substr(start, p - start));
            pos = p;
            return true;
        };

        if (is_cp_letter(cp0)) {
            try_word(pos, p1, cp0);
            continue;
        }

        if (is_cp_digit(cp0)) {
            size_t p = p1;
            int cnt = 1;
            while (cnt < 3 && p < n) {
                size_t np = p;
                uint32_t cp = peek_cp(p, np);
                if (!is_cp_digit(cp)) break;
                p = np;
                ++cnt;
            }
            out.push_back(text.substr(pos, p - pos));
            pos = p;
            continue;
        }

        // Non-newline, non-letter, non-digit prefix followed by letter: `[^\r\n\p{L}\p{N}]?` + word
        if (!is_cp_newline(cp0) && p1 < n) {
            size_t p2 = p1;
            uint32_t cp1 = peek_cp(p1, p2);
            if (is_cp_letter(cp1)) {
                try_word(pos, p2, cp1);
                continue;
            }
        }

        // Optional single space followed by punctuation: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        if (cp0 == ' ' && p1 < n) {
            size_t p2 = p1;
            uint32_t cp1 = peek_cp(p1, p2);
            if (!is_cp_space(cp1) && !is_cp_letter(cp1) && !is_cp_digit(cp1)) {
                size_t p = p2;
                while (p < n) {
                    size_t np = p;
                    uint32_t cp = peek_cp(p, np);
                    if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                    p = np;
                }
                while (p < n && (text[p] == '\r' || text[p] == '\n' || text[p] == '/')) ++p;
                out.push_back(text.substr(pos, p - pos));
                pos = p;
                continue;
            }
        }

        if (!is_cp_space(cp0)) {
            size_t p = p1;
            while (p < n) {
                size_t np = p;
                uint32_t cp = peek_cp(p, np);
                if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                p = np;
            }
            while (p < n && (text[p] == '\r' || text[p] == '\n' || text[p] == '/')) ++p;
            out.push_back(text.substr(pos, p - pos));
            pos = p;
            continue;
        }

        // Whitespace handling: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
        size_t p = p1;
        size_t last_nl_end = is_cp_newline(cp0) ? p1 : std::string::npos;
        while (p < n) {
            size_t np = p;
            uint32_t cp = peek_cp(p, np);
            if (!is_cp_space(cp)) break;
            p = np;
            if (is_cp_newline(cp)) last_nl_end = p;
        }
        if (last_nl_end != std::string::npos) {
            out.push_back(text.substr(pos, last_nl_end - pos));
            pos = last_nl_end;
        } else {
            // If followed by non-space and run length > 1, `\s+(?!\S)` leaves the last space for the next token
            if (p < n && p > p1) {
                // Step back 1 space char if ASCII space
                size_t split = p;
                if (split > pos + 1 && text[split - 1] == ' ') {
                    --split;
                }
                out.push_back(text.substr(pos, split - pos));
                pos = split;
            } else {
                out.push_back(text.substr(pos, p - pos));
                pos = p;
            }
        }
    }
    return out;
}

std::vector<int32_t> InklingTokenizer::bpe_encode_chunk(const std::string& chunk) const {
    const auto& tbl = get_byte_table();
    std::vector<std::string> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) {
        syms.push_back(tbl.byte_to_utf8[b]);
    }
    if (syms.empty()) return {};

    // Fast path for 1-byte/symbol chunks that already exist
    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string pair = syms[i] + " " + syms[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback
            for (unsigned char c : s) {
                auto it2 = token_to_id_.find(tbl.byte_to_utf8[c]);
                if (it2 != token_to_id_.end()) ids.push_back(it2->second);
            }
        }
    }
    return ids;
}

std::vector<int32_t> InklingTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    size_t plain_start = 0;

    auto flush_plain = [&](size_t end) {
        if (end <= plain_start) return;
        std::string sub = text.substr(plain_start, end - plain_start);
        auto chunks = pretokenize_gpt4o(sub);
        for (const auto& ch : chunks) {
            auto sub_ids = bpe_encode_chunk(ch);
            ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
        }
    };

    while (pos < text.size()) {
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            bool matched = false;
            for (const auto& sp : sorted_specials_) {
                if (text.compare(pos, sp.size(), sp) == 0) {
                    flush_plain(pos);
                    ids.push_back(special_to_id_.at(sp));
                    pos += sp.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        ++pos;
    }
    flush_plain(text.size());
    return ids;
}

std::string InklingTokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) return "";
    const std::string& tok = id_to_token_[id];
    if (is_special(id)) return tok;

    const auto& tbl = get_byte_table();
    std::string out;
    out.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = next_utf8(tok, pos);
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            // Pass through raw UTF-8 if outside GPT-2 table
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
    }
    return out;
}

std::string InklingTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

std::string InklingTokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                          double reasoning_effort,
                                          bool add_generation_prompt) const {
    ChatFormatOptions opt;
    opt.reasoning_effort = reasoning_effort;
    opt.add_generation_prompt = add_generation_prompt;
    return format_chat(messages, opt);
}

namespace {

template <typename ImageCb>
void render_chat_impl(const std::vector<ChatMessage>& messages,
                      const ChatFormatOptions& opt,
                      std::ostringstream& os,
                      ImageCb&& on_image) {
    bool effort_emitted = false;

    auto emit_effort = [&]() {
        os << "<|message_system|><|content_text|>Thinking effort level: ";
        if (opt.reasoning_effort <= 0.0) {
            os << "0";
        } else {
            std::ostringstream ns;
            ns << std::setprecision(6) << opt.reasoning_effort;
            std::string s = ns.str();
            if (s.find('.') != std::string::npos) {
                while (!s.empty() && s.back() == '0') s.pop_back();
                if (!s.empty() && s.back() == '.') s.pop_back();
            }
            os << s;
        }
        os << "<|end_message|>";
    };

    if (!opt.tools_json.empty()) {
        os << "<|message_system|>tool_declare<|content_xml|>" << opt.tools_json << "<|end_message|>";
    }
    for (const auto& msg : messages) {
        if (!effort_emitted && msg.role != "system") {
            emit_effort();
            effort_emitted = true;
        }
        const bool assistant = msg.role == "assistant";
        std::string rtok;
        if (msg.role == "user") rtok = "<|message_user|>";
        else if (assistant) rtok = "<|message_model|>";
        else if (msg.role == "system") rtok = "<|message_system|>";
        else if (msg.role == "tool") rtok = "<|message_tool|>";
        else rtok = "<|message_user|>";

        if (msg.role == "tool") {
            if (!msg.name.empty()) {
                rtok += msg.name;
            } else if (!msg.tool_call_id.empty()) {
                // The template scans every assistant message; the last matching call wins.
                for (const auto& prev : messages) {
                    if (prev.role != "assistant") continue;
                    for (const auto& tc : prev.tool_calls) {
                        if (tc.id == msg.tool_call_id) rtok += tc.name;
                    }
                }
            }
        } else if (assistant && !msg.name.empty()) {
            rtok += msg.name;
        }

        if (assistant && !msg.reasoning_content.empty()) {
            os << rtok << "<|content_thinking|>" << msg.reasoning_content << "<|end_message|>";
        }
        if (msg.content_is_parts || !msg.parts.empty()) {
            if (!msg.parts.empty()) {
                for (const auto& part : msg.parts) {
                    if (part.type == ChatContentPart::Type::Image) {
                        if (msg.role != "user" && msg.role != "tool") {
                            throw std::runtime_error("Image content is only supported for user and tool messages");
                        }
                        on_image(part.image_index, rtok);
                    } else {
                        os << rtok << "<|content_text|>" << part.text << "<|end_message|>";
                    }
                }
            } else {
                for (const auto& part : msg.content_parts) {
                    os << rtok << "<|content_text|>" << part << "<|end_message|>";
                }
            }
        } else if (!msg.content_null &&
                   (!msg.content.empty() || !(assistant && (!msg.tool_calls.empty() || !msg.reasoning_content.empty())))) {
            os << rtok << "<|content_text|>" << msg.content << "<|end_message|>";
        }
        if (assistant) {
            for (const auto& tc : msg.tool_calls) {
                os << "<|message_model|>" << tc.name << "<|content_invoke_tool_json|>{\"name\":" << jstr(tc.name)
                   << ",\"args\":" << (tc.arguments.empty() ? std::string("{}") : tc.arguments) << "}<|end_message|>";
            }
            os << "<|content_model_end_sampling|>";
        }
    }
    if (!effort_emitted) {
        emit_effort();
    }
    for (const auto& s : opt.trailing_system) {
        os << "<|message_system|><|content_text|>" << s << "<|end_message|>";
    }
    if (opt.add_generation_prompt) {
        os << "<|message_model|>";
    }
}

} // namespace

std::string InklingTokenizer::format_chat(const std::vector<ChatMessage>& messages, const ChatFormatOptions& opt) const {
    std::ostringstream os;
    render_chat_impl(messages, opt, os, [&](int, const std::string& rtok) {
        os << rtok << "<|content_image|><|unused_200054|><|end_message|>";
    });
    return os.str();
}

void InklingTokenizer::encode_chat_multimodal(const std::vector<ChatMessage>& messages,
                                              const ChatFormatOptions& opt,
                                              const std::vector<int>& image_token_counts,
                                              std::vector<int32_t>& out_tokens,
                                              std::vector<int>& out_image_offsets) const {
    out_tokens.clear();
    out_image_offsets.assign(image_token_counts.size(), -1);
    std::ostringstream os;
    auto flush = [&]() {
        const std::string s = os.str();
        if (!s.empty()) {
            auto ids = encode(s);
            out_tokens.insert(out_tokens.end(), ids.begin(), ids.end());
            os.str("");
            os.clear();
        }
    };
    render_chat_impl(messages, opt, os, [&](int image_idx, const std::string& rtok) {
        if (image_idx < 0 || static_cast<size_t>(image_idx) >= image_token_counts.size()) {
            throw std::runtime_error("encode_chat_multimodal: image index out of range");
        }
        os << rtok << "<|content_image|>";
        flush();
        out_image_offsets[image_idx] = static_cast<int>(out_tokens.size());
        const int count = image_token_counts[image_idx];
        if (count < 0) {
            throw std::runtime_error("encode_chat_multimodal: negative image token count");
        }
        out_tokens.insert(out_tokens.end(), static_cast<size_t>(count), image_token_id_);
        os << "<|end_message|>";
    });
    flush();
}

} // namespace inkling
