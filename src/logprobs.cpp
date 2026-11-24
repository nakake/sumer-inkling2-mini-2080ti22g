#include "inkling/logprobs.hpp"
#include "inkling/openai_api.hpp" // RequestError (header-only), so this file links without openai_api.cpp

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>

namespace inkling {

namespace {

// An integer literal in [lo, hi]. The parser keeps the literal in Json::str, so `1.5`, `2.0` and `1e1` are told
// apart from integers by their spelling rather than by num (1e500 is already rejected by parse_json).
int int_in_range(const Json& v, const char* key, int lo, int hi) {
    bool is_int = false;
    if (v.is_num()) {
        if (!v.str.empty()) {
            is_int = v.str.find_first_of(".eE") == std::string::npos;
        } else {
            is_int = std::isfinite(v.num) && std::floor(v.num) == v.num;
        }
    }
    if (!is_int || v.num < lo || v.num > hi) {
        throw RequestError(400,
                           std::string("'") + key + "' must be an integer between " + std::to_string(lo) + " and " +
                               std::to_string(hi),
                           key);
    }
    return static_cast<int>(v.num);
}

bool masked(float x) { return !std::isfinite(x) || x <= -1e30f; }

// Shortest %g spelling that reads back as the same float. %g may print an exponent ("1e-05"), which RFC 8259
// accepts; inf/nan never reach here and -0 is printed as 0.
std::string format_logprob(float v) {
    if (!std::isfinite(v)) v = kMaskedLogprob;
    if (v == 0.0f) return "0";
    char buf[32];
    for (int prec = 1; prec <= 9; ++prec) {
        std::snprintf(buf, sizeof(buf), "%.*g", prec, static_cast<double>(v));
        if (std::strtof(buf, nullptr) == v) break;
    }
    return buf;
}

void append_bytes(std::string& out, const std::string& s) {
    out += '[';
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(static_cast<unsigned>(static_cast<unsigned char>(s[i])));
    }
    out += ']';
}

void append_token_fields(std::string& out, const InklingTokenizer& tok, int32_t id, float logprob) {
    const std::string text = tok.decode_token(id);
    out += "\"token\":";
    out += jstr(text);
    out += ",\"logprob\":";
    out += format_logprob(logprob);
    out += ",\"bytes\":";
    append_bytes(out, text);
}

} // namespace

void parse_chat_logprobs(const Json& req, bool& logprobs, int& top_logprobs) {
    logprobs = false;
    top_logprobs = 0;
    if (const Json* v = req.get("logprobs"); v && !v->is_null()) {
        if (!v->is_bool()) throw RequestError(400, "'logprobs' must be a boolean", "logprobs");
        logprobs = v->b;
    }
    if (const Json* v = req.get("top_logprobs"); v && !v->is_null()) {
        top_logprobs = int_in_range(*v, "top_logprobs", 0, kMaxTopLogprobs);
        if (!logprobs) throw RequestError(400, "'top_logprobs' requires 'logprobs' to be true", "top_logprobs");
    }
}

void parse_completion_logprobs(const Json& req, bool& logprobs, int& top_logprobs) {
    logprobs = false;
    top_logprobs = 0;
    const Json* v = req.get("logprobs");
    if (!v || v->is_null()) return;
    top_logprobs = int_in_range(*v, "logprobs", 0, kMaxTopLogprobs);
    logprobs = true;
}

TokenLogprob compute_token_logprob(const std::vector<float>& logits, int32_t chosen_id, int top_k) {
    TokenLogprob out;
    out.token_id = chosen_id;
    out.logprob = kMaskedLogprob;
    const size_t n = logits.size();
    const size_t k = static_cast<size_t>(std::clamp(top_k, 0, kMaxTopLogprobs));

    double m = -INFINITY;
    for (float x : logits) {
        if (!masked(x) && x > m) m = x;
    }
    if (!std::isfinite(m)) return out; // empty or all-masked row
    double sum = 0.0;
    for (float x : logits) {
        if (!masked(x)) sum += std::exp(static_cast<double>(x) - m);
    }
    const double log_z = m + std::log(sum);

    if (chosen_id >= 0 && static_cast<size_t>(chosen_id) < n && !masked(logits[static_cast<size_t>(chosen_id)])) {
        out.logprob = static_cast<float>(static_cast<double>(logits[static_cast<size_t>(chosen_id)]) - log_z);
    }
    if (k == 0) return out;

    // Min-heap of the best k so far: heap.front() is the worst kept entry (lowest logit, then larger id).
    // Sorting the 200k-entry vocabulary per token would dominate decode time.
    struct Cand {
        float logit;
        int32_t id;
    };
    auto better = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
    std::vector<Cand> heap;
    heap.reserve(k);
    for (size_t i = 0; i < n; ++i) {
        const float x = logits[i];
        if (masked(x)) continue;
        const Cand c{x, static_cast<int32_t>(i)};
        if (heap.size() < k) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), better);
        } else if (better(c, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = c;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    out.top.reserve(heap.size());
    for (const Cand& c : heap) {
        out.top.push_back({c.id, static_cast<float>(static_cast<double>(c.logit) - log_z)});
    }
    return out;
}

std::string format_chat_logprob_item(const InklingTokenizer& tok, const TokenLogprob& lp) {
    std::string out = "{";
    append_token_fields(out, tok, lp.token_id, lp.logprob);
    out += ",\"top_logprobs\":[";
    for (size_t i = 0; i < lp.top.size(); ++i) {
        if (i) out += ',';
        out += '{';
        append_token_fields(out, tok, lp.top[i].token_id, lp.top[i].logprob);
        out += '}';
    }
    out += "]}";
    return out;
}

std::string format_chat_logprobs_object(const InklingTokenizer& tok, const std::vector<TokenLogprob>& items) {
    std::string out = "{\"content\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ',';
        out += format_chat_logprob_item(tok, items[i]);
    }
    out += "]}";
    return out;
}

std::string format_completion_logprobs(const InklingTokenizer& tok, const std::vector<TokenLogprob>& items,
                                       const std::vector<size_t>& text_offsets, int top_k) {
    const size_t n = std::min(items.size(), text_offsets.size());
    std::string tokens, values, tops, offsets;
    for (size_t i = 0; i < n; ++i) {
        const char* sep = i ? "," : "";
        tokens += sep + jstr(tok.decode_token(items[i].token_id));
        values += sep + format_logprob(items[i].logprob);
        offsets += sep + std::to_string(text_offsets[i]);
        if (top_k <= 0) continue;
        // Distinct ids can decode to the same key once partial UTF-8 becomes U+FFFD; duplicate object keys are
        // ambiguous to JSON readers, so the first (highest) one wins.
        std::unordered_set<std::string> seen;
        tops += sep;
        tops += '{';
        const size_t limit = std::min(items[i].top.size(), static_cast<size_t>(top_k));
        for (size_t j = 0; j < limit; ++j) {
            std::string key = jstr(tok.decode_token(items[i].top[j].token_id));
            if (!seen.insert(key).second) continue;
            if (seen.size() > 1) tops += ',';
            tops += key + ":" + format_logprob(items[i].top[j].logprob);
        }
        tops += '}';
    }
    return "{\"tokens\":[" + tokens + "],\"token_logprobs\":[" + values + "],\"top_logprobs\":[" + tops +
           "],\"text_offset\":[" + offsets + "]}";
}

} // namespace inkling
