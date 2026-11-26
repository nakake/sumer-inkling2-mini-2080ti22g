#pragma once

#include "inkling/prefix_plan.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace inkling {

inline void test_prefix_plan(const std::function<void(bool, const std::string&)>& check) {
    auto seq = [](int n, int32_t base) {
        std::vector<int32_t> v(n);
        for (int i = 0; i < n; ++i) v[i] = base + i;
        return v;
    };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const std::vector<ImageSpanTag> none;
    const ImageSpanTag img{100, 64, 0x11, 0x22};

    // clamp_out_of_image_span
    check(clamp_out_of_image_span(120, {img}) == 100, "clamp: inside an image span -> span start");
    check(clamp_out_of_image_span(100, {img}) == 100, "clamp: at the span start stays");
    check(clamp_out_of_image_span(164, {img}) == 164, "clamp: at the span end stays");
    check(clamp_out_of_image_span(50, {img}) == 50 && clamp_out_of_image_span(500, {img}) == 500,
          "clamp: outside every span stays");
    check(clamp_out_of_image_span(300, {img, ImageSpanTag{250, 64, 1, 2}}) == 250, "clamp: second span");

    // compute_prefix_lcp
    const auto sys = seq(700, 1000);
    const auto a = cat(sys, seq(50, 5000));
    const auto b = cat(sys, seq(40, 9000));
    check(compute_prefix_lcp(a, none, a, none) == 750, "lcp: identical prompts -> full length");
    check(compute_prefix_lcp(a, none, b, none) == 700, "lcp: shared system prompt then divergent users");
    check(compute_prefix_lcp(sys, none, a, none) == 700, "lcp: one prompt extends the other");
    check(compute_prefix_lcp(seq(10, 1), none, seq(10, 2), none) == 0, "lcp: divergent from the first token");
    check(compute_prefix_lcp({}, none, a, none) == 0, "lcp: empty prompt");
    const ImageSpanTag img_other{100, 64, 0x33, 0x22};
    check(compute_prefix_lcp(a, {img}, a, {img}) == 750, "lcp: same image -> full length");
    check(compute_prefix_lcp(a, {img}, a, {img_other}) == 100, "lcp: different image hash stops at the span");
    check(compute_prefix_lcp(a, {img}, a, none) == 100, "lcp: image only in one prompt stops at the span");
    check(compute_prefix_lcp(a, {img}, b, {img, ImageSpanTag{720, 16, 7, 7}}) == 700,
          "lcp: span starting past the token LCP is ignored");
    auto c = a;
    c[130] = -1;
    check(compute_prefix_lcp(a, {img}, c, {img}) == 100, "lcp: token LCP inside an image span is clamped");

    // RecentPrompts
    {
        RecentPrompts rp;
        check(rp.longest_match(a, none) == 0, "recent: empty -> 0");
        rp.record(a, none);
        rp.record(a, none);
        check(rp.size() == 1, "recent: identical prompt+tags recorded once");
        rp.record(a, {img});
        check(rp.size() == 2, "recent: same tokens, different tags -> separate entry");
        check(rp.longest_match(b, none) == 700, "recent: shared prefix found");
        check(rp.longest_match(a, none) == 750, "recent: identical prompt found");
        for (int i = 0; i < static_cast<int>(RecentPrompts::kMaxRecent) - 1; ++i) rp.record(seq(20, 100000 + i * 100), none);
        check(rp.size() == RecentPrompts::kMaxRecent, "recent: bounded at kMaxRecent");
        check(rp.longest_match(a, none) == 100, "recent: oldest entry (a, no tags) evicted");
        rp.record(a, {img});  // re-recording moves it to the front
        for (int i = 0; i < static_cast<int>(RecentPrompts::kMaxRecent) - 1; ++i) rp.record(seq(20, 200000 + i * 100), none);
        check(rp.longest_match(a, {img}) == 750, "recent: re-recorded entry survives LRU eviction");
    }

    // prefix_restorable
    check(prefix_restorable(699, 700, false) && prefix_restorable(699, 700, true), "restorable: strict prefix");
    check(prefix_restorable(700, 700, true), "restorable: the whole prompt with its first-token logits");
    check(!prefix_restorable(700, 700, false), "restorable: the whole prompt without logits leaves nothing to prefill");
    check(!prefix_restorable(701, 700, true), "restorable: longer than the prompt");

    // plan_prefix_checkpoints
    const auto no_cp = [](int) { return false; };
    auto plan = [&](int L, int restored, int lcp, const std::vector<ImageSpanTag>& tags,
                    const std::function<bool(int)>& has) {
        return plan_prefix_checkpoints(L, restored, lcp, 16, tags, has);
    };
    check(plan(700, 0, 0, none, no_cp) == std::vector<int>{700}, "plan: first turn -> full prompt only, no split");
    check(plan(950, 700, 700, none, no_cp) == std::vector<int>{950},
          "plan: next turn restores the whole previous prompt, no split");
    check(plan(740, 0, 700, none, no_cp) == (std::vector<int>{700, 740}), "plan: shared system prompt -> K then L");
    check(plan(730, 700, 700, none, no_cp) == std::vector<int>{730}, "plan: shared prefix already restored");
    check(plan(700, 700, 700, none, [](int n) { return n == 700; }).empty(),
          "plan: repeated identical prompt restored whole -> nothing new, no split");
    check(plan(700, 0, 700, none, no_cp) == std::vector<int>{700},
          "plan: repeated identical prompt whose checkpoint was evicted -> the whole prompt again, no split");
    check(plan(600, 0, 600, none, [](int n) { return n == 700; }) == std::vector<int>{600},
          "plan: a prompt that is a prefix of a recent one -> its whole length, no split");
    check(plan(740, 0, 700, none, [](int n) { return n == 700; }) == std::vector<int>{740}, "plan: K already cached");
    check(plan(740, 0, 700, none, [](int n) { return n == 740; }) == std::vector<int>{700}, "plan: L already cached");
    check(plan(12, 0, 0, none, no_cp).empty(), "plan: prompt below min_checkpoint_tokens");
    check(plan(740, 0, 10, none, no_cp) == std::vector<int>{740}, "plan: shared prefix below min_checkpoint_tokens");
    check(plan(740, 0, 130, {img}, no_cp) == (std::vector<int>{100, 740}), "plan: split clamped out of an image span");
    {
        auto t = plan(740, 0, 700, none, no_cp);
        limit_checkpoints_to_slots(t, 1);
        check(t == std::vector<int>{700}, "plan: one cache slot keeps the shared prefix");
        auto t2 = plan(740, 0, 700, none, no_cp);
        limit_checkpoints_to_slots(t2, 2);
        check(t2 == (std::vector<int>{700, 740}), "plan: two cache slots keep both");
        auto t3 = plan(700, 0, 0, none, no_cp);
        limit_checkpoints_to_slots(t3, 1);
        check(t3 == std::vector<int>{700}, "plan: one cache slot, full prompt only");
    }
}

} // namespace inkling
