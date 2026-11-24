#pragma once

#include "inkling/json.hpp"
#include "inkling/logprobs.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace inkling {

inline void test_logprobs(const InklingTokenizer& tok, const std::function<void(bool, const std::string&)>& check) {
    // True when fn throws RequestError(400) naming `param`.
    auto rejects = [](const std::function<void()>& fn, const std::string& param) {
        try {
            fn();
        } catch (const RequestError& e) {
            return e.status == 400 && e.param == param;
        } catch (...) {
            return false;
        }
        return false;
    };

    {
        bool lp = true;
        int top = 7;
        parse_chat_logprobs(parse_json("{}"), lp, top);
        check(!lp && top == 0, "chat logprobs: absent -> off");
        parse_chat_logprobs(parse_json(R"({"logprobs":null,"top_logprobs":null})"), lp, top);
        check(!lp && top == 0, "chat logprobs: null -> off");
        parse_chat_logprobs(parse_json(R"({"logprobs":true})"), lp, top);
        check(lp && top == 0, "chat logprobs: true, no top");
        parse_chat_logprobs(parse_json(R"({"logprobs":false})"), lp, top);
        check(!lp && top == 0, "chat logprobs: false");
        bool all_ok = true;
        for (int n = 0; n <= 20; ++n) {
            parse_chat_logprobs(parse_json(R"({"logprobs":true,"top_logprobs":)" + std::to_string(n) + "}"), lp, top);
            all_ok = all_ok && lp && top == n;
        }
        check(all_ok, "chat top_logprobs 0..20 accepted");
        for (const char* bad : {"-1", "21", "1.5", "2.0", "1e1", "\"3\"", "true", "[]", "{}"}) {
            check(rejects([&] { parse_chat_logprobs(parse_json(std::string(R"({"logprobs":true,"top_logprobs":)") + bad + "}"), lp, top); },
                          "top_logprobs"),
                  std::string("chat top_logprobs rejects ") + bad);
        }
        for (const char* bad : {"1", "0", "\"true\"", "[]"}) {
            check(rejects([&] { parse_chat_logprobs(parse_json(std::string(R"({"logprobs":)") + bad + "}"), lp, top); }, "logprobs"),
                  std::string("chat logprobs rejects ") + bad);
        }
        check(rejects([&] { parse_chat_logprobs(parse_json(R"({"top_logprobs":3})"), lp, top); }, "top_logprobs"),
              "chat top_logprobs without logprobs -> 400");
        check(rejects([&] { parse_chat_logprobs(parse_json(R"({"logprobs":false,"top_logprobs":0})"), lp, top); }, "top_logprobs"),
              "chat top_logprobs with logprobs false -> 400");
        try {
            parse_chat_logprobs(parse_json(R"({"top_logprobs":3})"), lp, top);
            check(false, "chat top_logprobs requires logprobs message");
        } catch (const RequestError& e) {
            check(std::string(e.what()) == "'top_logprobs' requires 'logprobs' to be true",
                  "chat top_logprobs requires logprobs message");
        }
    }

    {
        bool lp = true;
        int top = 7;
        parse_completion_logprobs(parse_json("{}"), lp, top);
        check(!lp && top == 0, "completion logprobs: absent -> off");
        lp = true;
        top = 7;
        parse_completion_logprobs(parse_json(R"({"logprobs":null})"), lp, top);
        check(!lp && top == 0, "completion logprobs: null -> off");
        bool all_ok = true;
        for (int n = 0; n <= 20; ++n) {
            parse_completion_logprobs(parse_json(R"({"logprobs":)" + std::to_string(n) + "}"), lp, top);
            all_ok = all_ok && lp && top == n;
        }
        check(all_ok, "completion logprobs 0..20 accepted");
        for (const char* bad : {"-1", "21", "true", "false", "2.5", "1e1", "\"5\"", "[]"}) {
            check(rejects([&] { parse_completion_logprobs(parse_json(std::string(R"({"logprobs":)") + bad + "}"), lp, top); }, "logprobs"),
                  std::string("completion logprobs rejects ") + bad);
        }
    }

    const float kInf = std::numeric_limits<float>::infinity();
    {
        const std::vector<float> logits = {1.0f, 3.5f, -2.0f, 0.25f, 3.5f, -7.0f};
        double mx = 3.5, s = 0.0;
        for (float x : logits) s += std::exp(static_cast<double>(x) - mx);
        const double lz = mx + std::log(s);
        bool exact = true;
        for (int32_t id = 0; id < static_cast<int32_t>(logits.size()); ++id) {
            const TokenLogprob r = compute_token_logprob(logits, id, 0);
            exact = exact && r.token_id == id &&
                    r.logprob == static_cast<float>(static_cast<double>(logits[static_cast<size_t>(id)]) - lz) && r.top.empty();
        }
        check(exact, "compute: exact vs double reference, top_k 0 -> empty top");

        const TokenLogprob r = compute_token_logprob(logits, 0, 3);
        check(r.top.size() == 3 && r.top[0].token_id == 1 && r.top[1].token_id == 4 && r.top[2].token_id == 0,
              "compute: top-3 order with tie broken by smaller id");
        check(r.top.size() == 3 && r.top[0].logprob == r.top[1].logprob && r.top[2].logprob == r.logprob,
              "compute: top logprobs match chosen");

        double total = 0.0;
        for (const TopLogprobEntry& e : compute_token_logprob(logits, 0, 100).top) total += std::exp(static_cast<double>(e.logprob));
        check(compute_token_logprob(logits, 0, 100).top.size() == logits.size() && std::fabs(total - 1.0) < 1e-5,
              "compute: top_k > V clamps to V and sums to 1");

        for (float shift : {1000.0f, -1000.0f}) {
            std::vector<float> sh = logits;
            for (float& x : sh) x += shift;
            const TokenLogprob a = compute_token_logprob(logits, 3, 4), b = compute_token_logprob(sh, 3, 4);
            bool same = std::fabs(a.logprob - b.logprob) < 1e-4f && a.top.size() == b.top.size();
            for (size_t i = 0; same && i < a.top.size(); ++i) {
                same = a.top[i].token_id == b.top[i].token_id && std::fabs(a.top[i].logprob - b.top[i].logprob) < 1e-4f;
            }
            check(same && std::isfinite(b.logprob), "compute: shift invariance " + std::to_string(static_cast<int>(shift)));
        }
    }
    {
        const std::vector<float> logits = {-kInf, 2.0f, -kInf, 2.0f, -1e31f, std::nanf("")};
        const TokenLogprob r = compute_token_logprob(logits, 1, 5);
        check(std::fabs(r.logprob - static_cast<float>(-std::log(2.0))) < 1e-6f, "compute: masked entries excluded from softmax");
        check(r.top.size() == 2 && r.top[0].token_id == 1 && r.top[1].token_id == 3, "compute: masked entries excluded from top");
        check(compute_token_logprob(logits, 0, 0).logprob == kMaskedLogprob, "compute: -inf chosen -> finite fallback");
        check(compute_token_logprob(logits, 99, 0).logprob == kMaskedLogprob && compute_token_logprob(logits, -1, 0).logprob == kMaskedLogprob,
              "compute: out-of-range chosen -> finite fallback");
        const TokenLogprob all = compute_token_logprob({-kInf, -kInf, -kInf}, 1, 3);
        check(all.logprob == kMaskedLogprob && all.top.empty(), "compute: all -inf -> finite fallback, empty top");
        const TokenLogprob empty = compute_token_logprob({}, 0, 3);
        check(empty.logprob == kMaskedLogprob && empty.top.empty(), "compute: empty row");
        check(compute_token_logprob({0.5f, 1.0f}, 0, -3).top.empty(), "compute: negative top_k -> no top");
        check(compute_token_logprob({5.0f}, 0, 1).logprob == 0.0f, "compute: single token -> logprob 0");
    }
    {
        const size_t V = 200058;
        std::vector<float> logits(V);
        uint32_t st = 12345;
        for (float& x : logits) {
            st = st * 1664525u + 1013904223u;
            x = static_cast<float>(st >> 8) / static_cast<float>(1u << 24) * 20.0f - 10.0f;
        }
        logits[123456] = 30.0f;
        logits[777] = 29.0f;
        compute_token_logprob(logits, 0, 5); // warm-up
        const auto t0 = std::chrono::steady_clock::now();
        const TokenLogprob r = compute_token_logprob(logits, 123456, 5);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check(ms < 50.0, "compute: V=200058 top_k=5 under 50 ms (" + std::to_string(ms) + " ms)");
        bool desc = r.top.size() == 5 && r.top[0].token_id == 123456 && r.top[1].token_id == 777;
        for (size_t i = 1; desc && i < r.top.size(); ++i) desc = r.top[i - 1].logprob >= r.top[i].logprob;
        check(desc && r.logprob == r.top[0].logprob, "compute: large vocab top-5 correct and descending");
    }

    auto bytes_of = [](const Json& arr) {
        std::string s;
        for (const Json& b : arr.arr) s.push_back(static_cast<char>(static_cast<unsigned char>(b.num)));
        return s;
    };
    auto same_float = [](const Json* j, float v) { return j && j->is_num() && static_cast<float>(j->num) == v; };

    {
        const std::vector<int32_t> ascii = tok.encode("Hello world");
        check(!ascii.empty(), "tokenizer encodes ASCII");
        const std::vector<float> logits(static_cast<size_t>(tok.vocab_size()), 0.0f);
        std::vector<float> lg = logits;
        if (!ascii.empty()) lg[static_cast<size_t>(ascii[0])] = 8.0f;
        const TokenLogprob lp = compute_token_logprob(lg, ascii.empty() ? 0 : ascii[0], 3);
        const std::string s = format_chat_logprob_item(tok, lp);
        try {
            const Json j = parse_json(s);
            const std::string text = tok.decode_token(lp.token_id);
            check(j.get("token") && j.get("token")->str == text, "chat item: token text");
            check(same_float(j.get("logprob"), lp.logprob), "chat item: logprob round-trips");
            check(j.get("bytes") && bytes_of(*j.get("bytes")) == text && j.get("bytes")->arr.size() == text.size(),
                  "chat item: ASCII bytes exact");
            const Json* top = j.get("top_logprobs");
            bool ok = top && top->is_arr() && top->arr.size() == 3;
            for (size_t i = 0; ok && i < 3; ++i) {
                const Json& e = top->arr[i];
                const std::string t = tok.decode_token(lp.top[i].token_id);
                ok = e.get("token") && e.get("token")->str == t && same_float(e.get("logprob"), lp.top[i].logprob) &&
                     e.get("bytes") && bytes_of(*e.get("bytes")) == t && !e.get("top_logprobs");
            }
            check(ok, "chat item: top_logprobs entries");
        } catch (const std::exception& e) {
            check(false, std::string("chat item parses: ") + e.what() + " in " + s);
        }
    }
    {
        const std::string ja = "こんにちは世界、日本語のテストです";
        const std::vector<int32_t> ids = tok.encode(ja);
        std::vector<TokenLogprob> items;
        std::vector<size_t> offsets;
        size_t off = 0;
        for (int32_t id : ids) {
            TokenLogprob lp;
            lp.token_id = id;
            lp.logprob = -0.125f * static_cast<float>(items.size() + 1);
            lp.top = {{id, lp.logprob}, {ids[0], -3.5f}};
            items.push_back(lp);
            offsets.push_back(off);
            off += tok.decode_token(id).size();
        }
        const std::string s = format_chat_logprobs_object(tok, items);
        try {
            const Json j = parse_json(s);
            const Json* content = j.get("content");
            bool ok = content && content->is_arr() && content->arr.size() == ids.size();
            std::string all;
            bool multibyte = false;
            for (size_t i = 0; ok && i < ids.size(); ++i) {
                const std::string raw = tok.decode_token(ids[i]);
                const std::string b = bytes_of(*content->arr[i].get("bytes"));
                ok = b == raw && same_float(content->arr[i].get("logprob"), items[i].logprob) &&
                     content->arr[i].get("top_logprobs")->arr.size() == 2;
                multibyte = multibyte || (!raw.empty() && static_cast<unsigned char>(raw[0]) >= 0x80);
                all += b;
            }
            check(ok, "chat object: per-token bytes and logprobs");
            check(multibyte, "chat object: Japanese tokens carry multi-byte UTF-8");
            check(all == ja, "chat object: concatenated bytes reproduce the Japanese text");
        } catch (const std::exception& e) {
            check(false, std::string("chat object parses: ") + e.what());
        }
        check(parse_json(format_chat_logprobs_object(tok, {})).get("content")->arr.empty(), "chat object: empty content");

        const std::string c = format_completion_logprobs(tok, items, offsets, 2);
        try {
            const Json j = parse_json(c);
            const Json *tk = j.get("tokens"), *tl = j.get("token_logprobs"), *tp = j.get("top_logprobs"), *to = j.get("text_offset");
            bool ok = tk && tl && tp && to && tk->arr.size() == ids.size() && tl->arr.size() == ids.size() &&
                      tp->arr.size() == ids.size() && to->arr.size() == ids.size();
            for (size_t i = 0; ok && i < ids.size(); ++i) {
                ok = same_float(&tl->arr[i], items[i].logprob) && to->arr[i].num == static_cast<double>(offsets[i]) &&
                     tp->arr[i].is_obj() && !tp->arr[i].keys.empty() && tp->arr[i].keys.size() <= 2 &&
                     same_float(&tp->arr[i].vals[0], items[i].logprob);
            }
            check(ok, "completion: arrays aligned, values and offsets round-trip");
            const Json* first = tp && !tp->arr.empty() ? tp->arr[0].get(tok.decode_token(ids[0])) : nullptr;
            check(first && static_cast<float>(first->num) == items[0].logprob && tp->arr[0].keys.size() == 1,
                  "completion: duplicate top key collapsed to first");
        } catch (const std::exception& e) {
            check(false, std::string("completion parses: ") + e.what());
        }
        const Json z = parse_json(format_completion_logprobs(tok, items, offsets, 0));
        check(z.get("top_logprobs")->is_arr() && z.get("top_logprobs")->arr.empty() && z.get("tokens")->arr.size() == ids.size(),
              "completion: top_k 0 -> empty top_logprobs");
        std::vector<size_t> short_off(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(offsets.size() / 2));
        const Json t = parse_json(format_completion_logprobs(tok, items, short_off, 2));
        check(t.get("tokens")->arr.size() == short_off.size() && t.get("token_logprobs")->arr.size() == short_off.size() &&
                  t.get("top_logprobs")->arr.size() == short_off.size(),
              "completion: short text_offsets truncates all arrays equally");
    }
    {
        TokenLogprob odd;
        odd.token_id = 0;
        odd.logprob = std::numeric_limits<float>::quiet_NaN();
        odd.top = {{0, -0.0f}, {1, 1e-7f}, {2, -kInf}};
        try {
            const Json j = parse_json(format_chat_logprob_item(tok, odd));
            const Json* top = j.get("top_logprobs");
            check(j.get("logprob")->num == static_cast<double>(kMaskedLogprob) && top->arr[0].get("logprob")->num == 0.0 &&
                      !std::signbit(top->arr[0].get("logprob")->num) && same_float(top->arr[1].get("logprob"), 1e-7f) &&
                      top->arr[2].get("logprob")->num == static_cast<double>(kMaskedLogprob),
                  "chat item: NaN/-inf/-0/tiny logprobs stay valid JSON numbers");
        } catch (const std::exception& e) {
            check(false, std::string("chat item with odd floats parses: ") + e.what());
        }
    }
}

} // namespace inkling
