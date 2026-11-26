#pragma once
// Offline prompt-lookup (suffix n-gram) draft evaluation for `--mode ngram-eval`.
// NgramMatcher is the lookup core a SuffixDrafter can reuse; NgramEval scores it against one greedy target
// generation and reports, for every (min match length m, draft length d), what a suffix drafter would have
// proposed and how much of it the target would have accepted. Header-only and host-only (no tokenizer or CUDA
// dependency), so tests/test_server_api.cpp covers it without a model.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

class NgramMatcher {
public:
    // Only the newest kMaxBuckets end positions of each 2-gram are kept, so one lookup costs at most
    // kMaxBuckets x max_lookback compares however long the context grows (327k tokens of a repetitive file
    // would otherwise give one 2-gram thousands of candidates). Older occurrences are dropped first because
    // ties go to the newest match anyway.
    static constexpr int kMaxBuckets = 64;

    struct MatchResult {
        int match_len = 0;   // tokens of the history suffix matched (0: no match of length >= k_min)
        int match_end = -1;  // position of the last matched token of the earlier occurrence
        int avail = 0;       // continuation tokens hist[match_end + 1 .. cur] a draft can copy
        int dist = 0;        // cur - match_end
    };

    void clear() {
        hist_.clear();
        index_.clear();
    }
    int size() const { return static_cast<int>(hist_.size()); }
    const std::vector<int32_t>& history() const { return hist_; }

    void push_back(int32_t tok) {
        hist_.push_back(tok);
        const int p = size() - 1;
        if (p < 1) return;
        Bucket& b = index_[key(hist_[p - 1], hist_[p])];
        if (static_cast<int>(b.pos.size()) < kMaxBuckets) {
            b.pos.push_back(p);
        } else {
            b.pos[b.head] = p;
            b.head = (b.head + 1) % kMaxBuckets;
        }
    }
    void push_batch(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) push_back(toks[i]);
    }

    // Longest earlier occurrence of the history's suffix (length >= k_min, capped at max_lookback); among equal
    // lengths the most recent one wins, because candidates are visited newest first and only a strictly longer
    // match replaces the best.
    //
    // A single call with k_min = 2 answers every threshold m >= 2 exactly: a match of length >= m is also a
    // match of length >= 2, so the longest match of length >= m is this one when match_len >= m and there is
    // none otherwise. NgramEval relies on this to score the whole m grid from one lookup per step.
    MatchResult find_longest(int k_min = 2, int max_lookback = 128) const {
        MatchResult best;
        const int cur = size() - 1;
        if (cur < 1) return best;
        k_min = std::max(k_min, 2);
        auto it = index_.find(key(hist_[cur - 1], hist_[cur]));
        if (it == index_.end()) return best;
        const Bucket& b = it->second;
        const int n = static_cast<int>(b.pos.size());
        for (int k = 0; k < n; ++k) {
            // newest first: once the ring is full, the newest entry sits just before head
            const int cand = b.pos[(b.head + n - 1 - k) % n];
            if (cand >= cur) continue;  // the current position indexes itself
            int len = 0;
            while (len < max_lookback && cand - len >= 0 && hist_[cur - len] == hist_[cand - len]) ++len;
            if (len > best.match_len) {
                best.match_len = len;
                best.match_end = cand;
                if (len >= max_lookback) break;  // nothing older can be strictly longer
            }
        }
        if (best.match_len < k_min) return MatchResult{};
        // The continuation is read from committed history only: hist[match_end + 1 .. cur]. A periodic
        // self-extension (wrapping back to match_end + 1 once cur is reached) would let a short repeat such as
        // "1 2 1 2" draft an arbitrarily long cycle the history never contained; standard prompt lookup does
        // not do that, and the drafted tokens past cur would be guesses rather than copies.
        best.dist = cur - best.match_end;
        best.avail = best.dist;
        return best;
    }

    // Copies k = min(max_d, avail) continuation tokens into out; returns k.
    int draft_from(const MatchResult& mr, int max_d, int32_t* out) const {
        if (mr.match_len <= 0) return 0;
        const int k = std::max(0, std::min(max_d, mr.avail));
        for (int j = 0; j < k; ++j) out[j] = hist_[mr.match_end + 1 + j];
        return k;
    }

private:
    struct Bucket {
        std::vector<int32_t> pos;
        int head = 0;  // oldest slot once pos holds kMaxBuckets entries
    };
    static uint64_t key(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }
    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, Bucket> index_;
};

// True when the UTF-8 text contains Japanese script or CJK ideographs/punctuation. Deliberately not
// "any code point >= U+3040": emoji (U+1F300..) and other astral symbols would then mark English chats as
// Japanese. Counted: CJK symbols & punctuation U+3000-303F, Hiragana/Katakana U+3040-30FF, Katakana phonetic
// extensions U+31F0-31FF, CJK Extension A U+3400-4DBF, CJK Unified U+4E00-9FFF, CJK compatibility ideographs
// U+F900-FAFF, half/full-width forms U+FF00-FFEF, and CJK Extensions B+ U+20000-3FFFF. Invalid or truncated
// sequences (a byte-level token may hold half a character) are skipped byte by byte, never read past the end.
inline bool contains_ja_cjk(const std::string& s) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = p[i];
        int len = 0;
        uint32_t cp = 0;
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
        else { ++i; continue; }
        if (i + len > n) { ++i; continue; }
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            if ((p[i + k] & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (p[i + k] & 0x3F);
        }
        if (!ok) { ++i; continue; }
        i += len;
        if ((cp >= 0x3000 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
            (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFF00 && cp <= 0xFFEF) ||
            (cp >= 0x20000 && cp <= 0x3FFFF)) {
            return true;
        }
    }
    return false;
}

// Channel-switch token ids of the Inkling chat format (ChatTokenIds in openai_api.hpp). A generation after
// `<|message_model|>` reads `<|content_thinking|>` reasoning `<|end_message|><|message_model|><|content_text|>`
// answer; a step is "content" while the last switch seen was `<|content_text|>`, as ChannelSplitter does.
struct NgramChannelIds {
    int32_t thinking = -1, text = -1, model = -1, end_msg = -1;
};

class NgramEval {
public:
    static constexpr int kMGrid[] = {2, 3, 4, 5, 6, 8};
    static constexpr int kDGrid[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16};
    static constexpr int kMaxD = 16;
    static constexpr int kMaxLookback = 128;

    // One per target step i: the context ends with gen[i] and the drafter proposes gen[i + 1 ..].
    struct Step {
        int idx = 0;
        int pos = 0;            // KV position of gen[i] (prompt.size() + i)
        bool content = false;   // gen[i + 1] is produced in the answer channel
        bool ja = false;        // gen[i + 1] decodes to Japanese/CJK text
        int32_t target = 0;     // gen[i + 1]
        int rem = 0;            // target tokens left: gen[i + 1 .. end]
        int best_len = 0;       // NgramMatcher::find_longest(2) match_len
        int best_dist = 0;
        int avail = 0;
        int drafted16 = 0;      // min(16, avail)
        int accepted16 = 0;     // leading draft tokens equal to the target, over min(16, avail, rem)
        // A drafter with threshold m and length d drafts min(d, avail) tokens when best_len >= m and accepts
        // min(accepted16, d) of them (accepted16 already stops at avail and rem). Verify batch B = 1 + drafted.
        bool hit(int m) const { return best_len >= m && avail >= 1; }
        int drafted(int m, int d) const { return hit(m) ? std::min(d, avail) : 0; }
        int accepted(int m, int d) const { return hit(m) ? std::min(accepted16, d) : 0; }
    };

    struct Cell {
        int64_t steps = 0, hits = 0, drafted = 0, accepted = 0;
        std::vector<int64_t> hist;  // accepted count 0..d over hit steps
    };

    // prompt: the prefilled tokens; gen[0] is the token sampled from the prefill logits, gen[1..] the decoded
    // ones. Mirrors the runtime order DraftProvider::observe(prompt), observe(anchor), propose(anchor): gen[i] is
    // pushed before the lookup that predicts gen[i + 1]. chat = false marks every step as content.
    static std::vector<Step> evaluate(const std::vector<int32_t>& prompt, const std::vector<int32_t>& gen, bool chat,
                                      const NgramChannelIds& ch,
                                      const std::function<std::string(int32_t)>& decode) {
        std::vector<Step> out;
        NgramMatcher mt;
        mt.push_batch(prompt.data(), static_cast<int>(prompt.size()));
        bool content = !chat;
        int32_t draft[kMaxD];
        for (size_t i = 0; i + 1 < gen.size(); ++i) {
            const int32_t t = gen[i];
            if (chat) {
                if (t == ch.text) content = true;
                else if (t == ch.thinking || t == ch.model || t == ch.end_msg) content = false;
            }
            mt.push_back(t);
            const NgramMatcher::MatchResult mr = mt.find_longest(2, kMaxLookback);
            Step s;
            s.idx = static_cast<int>(i);
            s.pos = static_cast<int>(prompt.size() + i);
            s.content = content;
            s.target = gen[i + 1];
            s.ja = decode ? contains_ja_cjk(decode(s.target)) : false;
            s.rem = static_cast<int>(gen.size() - 1 - i);
            s.best_len = mr.match_len;
            s.best_dist = mr.dist;
            s.avail = mr.avail;
            s.drafted16 = mt.draft_from(mr, kMaxD, draft);
            const int lim = std::min(s.drafted16, s.rem);
            while (s.accepted16 < lim && draft[s.accepted16] == gen[i + 1 + s.accepted16]) ++s.accepted16;
            out.push_back(s);
        }
        return out;
    }

    static Cell aggregate(const std::vector<Step>& steps, int m, int d, const std::function<bool(const Step&)>& keep) {
        Cell c;
        c.hist.assign(d + 1, 0);
        for (const Step& s : steps) {
            if (keep && !keep(s)) continue;
            ++c.steps;
            if (!s.hit(m)) continue;
            ++c.hits;
            c.drafted += s.drafted(m, d);
            const int a = s.accepted(m, d);
            c.accepted += a;
            ++c.hist[a];
        }
        return c;
    }

    static void print_report(std::FILE* f, const std::vector<Step>& steps) {
        const auto all = [](const Step&) { return true; };
        const auto content = [](const Step& s) { return s.content; };
        const auto content_ja = [](const Step& s) { return s.content && s.ja; };
        int64_t n_content = 0, n_ja = 0;
        for (const Step& s : steps) {
            n_content += s.content;
            n_ja += s.content && s.ja;
        }
        std::fprintf(f, "[Ngram eval] steps=%zu content=%lld content_ja=%lld max_lookback=%d buckets=%d\n", steps.size(),
                     static_cast<long long>(n_content), static_cast<long long>(n_ja), kMaxLookback,
                     NgramMatcher::kMaxBuckets);
        const struct {
            const char* name;
            std::function<bool(const Step&)> keep;
        } subsets[] = {{"all", all}, {"content", content}, {"content_ja", content_ja}};
        for (const auto& sub : subsets) {
            std::fprintf(f, "[Ngram eval] subset=%s: hit%% | mean accepted on hit | mean accepted per step\n", sub.name);
            std::fprintf(f, "  m\\d ");
            for (int d : kDGrid) std::fprintf(f, " %15d", d);
            std::fprintf(f, "\n");
            for (int m : kMGrid) {
                std::fprintf(f, "  m=%-2d", m);
                for (int d : kDGrid) {
                    const Cell c = aggregate(steps, m, d, sub.keep);
                    const double hit = c.steps ? 100.0 * c.hits / c.steps : 0.0;
                    const double on_hit = c.hits ? static_cast<double>(c.accepted) / c.hits : 0.0;
                    const double per_step = c.steps ? static_cast<double>(c.accepted) / c.steps : 0.0;
                    std::fprintf(f, " %4.1f|%4.2f|%4.2f", hit, on_hit, per_step);
                }
                std::fprintf(f, "\n");
            }
        }
        for (int m : kMGrid) {
            const Cell c = aggregate(steps, m, kMaxD, all);
            std::fprintf(f, "[Ngram eval] m=%d d=16 steps=%lld hits=%lld hist:", m, static_cast<long long>(c.steps),
                         static_cast<long long>(c.hits));
            for (int a = 0; a <= kMaxD; ++a) std::fprintf(f, " %d:%lld", a, static_cast<long long>(c.hist[a]));
            std::fprintf(f, "\n");
        }
    }

    static bool write_jsonl(const std::string& path, const std::vector<Step>& steps) {
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return false;
        for (const Step& s : steps) {
            std::fprintf(f,
                         "{\"idx\":%d,\"pos\":%d,\"phase\":\"%s\",\"ja\":%s,\"target_tok\":%d,\"rem\":%d,"
                         "\"best_match_len\":%d,\"best_match_dist\":%d,\"avail\":%d,\"drafted_max16\":%d,"
                         "\"accepted_len_16\":%d}\n",
                         s.idx, s.pos, s.content ? "content" : "thinking", s.ja ? "true" : "false", s.target, s.rem,
                         s.best_len, s.best_dist, s.avail, s.drafted16, s.accepted16);
        }
        return std::fclose(f) == 0;
    }
};

} // namespace inkling
