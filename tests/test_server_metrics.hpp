#pragma once

// Host-only tests of include/inkling/server_metrics.hpp. Header so the server test binary can call
// test_server_metrics(check) with its own pass/fail counter.

#include "inkling/server_metrics.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace inkling {

namespace server_metrics_test_detail {

inline bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

inline bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

inline MetricsSnapshot snap(const ServerMetrics& m) { return m.snapshot(0, 0, 0, 1, 0); }

} // namespace server_metrics_test_detail

inline void test_server_metrics(const std::function<void(bool, const std::string&)>& check) {
    using namespace server_metrics_test_detail;

    {
        ServerMetrics m;
        const MetricsSnapshot s = m.snapshot(3, 64, 2, 4, 5);
        check(s.uptime_seconds >= 0.0 && std::isfinite(s.uptime_seconds), "initial uptime non-negative and finite");
        check(s.chat_200 == 0 && s.chat_4xx == 0 && s.chat_5xx == 0, "initial chat counters zero");
        check(s.cmpl_200 == 0 && s.cmpl_4xx == 0 && s.cmpl_5xx == 0, "initial completions counters zero");
        check(s.requests_in_flight == 0, "initial in-flight zero");
        check(s.prompt_tokens_total == 0 && s.completion_tokens_total == 0 && s.cached_prompt_tokens_total == 0,
              "initial token counters zero");
        check(s.prefill_seconds_total == 0.0 && s.decode_seconds_total == 0.0, "initial durations zero");
        check(s.prefix_cache_hits_total == 0 && s.prefix_cache_misses_total == 0 && s.prefix_cache_entries == 0 &&
                  s.prefix_cache_bytes == 0,
              "initial prefix cache stats zero");
        check(s.vision_cache_hits_total == 0 && s.vision_cache_misses_total == 0 && s.vision_cache_entries == 0 &&
                  s.vision_cache_bytes == 0,
              "initial vision cache stats zero");
        check(s.speculative_accepted_tokens_total == 0 && s.speculative_steps_total == 0, "initial speculative zero");
        check(!s.has_gpu_vram && s.gpu_vram_used_bytes == 0 && s.gpu_vram_total_bytes == 0, "initial vram absent");
        check(s.active_connections == 3 && s.max_connections == 64, "snapshot passes through connection gauges");
        check(s.batch_active_slots == 2 && s.batch_max_slots == 4 && s.batch_queued_requests == 5,
              "snapshot passes through batch gauges");
        const MetricsSnapshot v = m.snapshot(0, 0, 0, 1, 0, true, 123, 456);
        check(v.has_gpu_vram && v.gpu_vram_used_bytes == 123 && v.gpu_vram_total_bytes == 456,
              "snapshot passes through vram");
    }

    {
        ServerMetrics m;
        {
            ServerMetrics::InFlightGuard g1(m);
            check(m.requests_in_flight() == 1, "guard increments in-flight");
            {
                ServerMetrics::InFlightGuard g2(m);
                check(m.requests_in_flight() == 2, "nested guard increments in-flight");
                check(snap(m).requests_in_flight == 2, "snapshot reports in-flight");
            }
            check(m.requests_in_flight() == 1, "nested guard decrements on scope exit");
        }
        check(m.requests_in_flight() == 0, "guard decrements on scope exit");

        bool caught = false;
        try {
            ServerMetrics::InFlightGuard g(m);
            check(m.requests_in_flight() == 1, "guard increments before throw");
            throw std::runtime_error("boom");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught && m.requests_in_flight() == 0, "guard decrements during exception unwind");
    }

    {
        ServerMetrics m;
        for (int st : {200, 201, 299}) m.record_http_result(true, st);
        for (int st : {400, 404, 499}) m.record_http_result(true, st);
        for (int st : {500, 503}) m.record_http_result(true, st);
        m.record_http_result(false, 200);
        for (int st : {400, 429}) m.record_http_result(false, st);
        for (int st : {500, 502, 504, 599}) m.record_http_result(false, st);
        for (int st : {0, -1, 100, 302, 399}) {
            m.record_http_result(true, st);
            m.record_http_result(false, st);
        }
        const MetricsSnapshot s = snap(m);
        check(s.chat_200 == 3, "chat 2xx bucket");
        check(s.chat_4xx == 3, "chat 4xx bucket");
        check(s.chat_5xx == 2, "chat 5xx bucket");
        check(s.cmpl_200 == 1, "completions 2xx bucket");
        check(s.cmpl_4xx == 2, "completions 4xx bucket");
        check(s.cmpl_5xx == 4, "completions 5xx bucket");
    }

    {
        ServerMetrics m;
        m.record_generation(100, 50, 30, 1500.0, 2500.5, 40, 12);
        MetricsSnapshot s = snap(m);
        check(s.prompt_tokens_total == 100 && s.completion_tokens_total == 50 && s.cached_prompt_tokens_total == 30,
              "record_generation accumulates tokens");
        check(near(s.prefill_seconds_total, 1.5), "prefill ms -> seconds");
        check(near(s.decode_seconds_total, 2.5005), "decode ms -> seconds keeps microseconds");
        check(s.speculative_accepted_tokens_total == 40 && s.speculative_steps_total == 12,
              "record_generation accumulates speculative stats");

        m.record_generation(1, 2, 3, 0.0004, 0.0006);  // rounds to 0 us and 1 us
        s = snap(m);
        check(near(s.prefill_seconds_total, 1.5) && near(s.decode_seconds_total, 2.500501),
              "sub-microsecond durations round to nearest us");
        check(s.speculative_accepted_tokens_total == 40 && s.speculative_steps_total == 12,
              "speculative args default to 0");

        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        m.record_generation(-5, -6, -7, -100.0, nan, -3, -4);
        m.record_generation(0, 0, 0, inf, -inf);
        s = snap(m);
        check(s.prompt_tokens_total == 101 && s.completion_tokens_total == 52 && s.cached_prompt_tokens_total == 33,
              "negative token counts ignored");
        check(near(s.prefill_seconds_total, 1.5) && near(s.decode_seconds_total, 2.500501),
              "negative / NaN / Inf durations ignored");
        check(s.speculative_accepted_tokens_total == 40 && s.speculative_steps_total == 12,
              "negative speculative counts ignored");

        m.record_generation(0, 0, 0, 1e300, 0.0);
        s = snap(m);
        check(std::isfinite(s.prefill_seconds_total) && s.prefill_seconds_total > 1e8,
              "huge duration clamped to a finite value");
    }

    {
        ServerMetrics m;
        m.record_prefix_cache(true);
        m.record_prefix_cache(true);
        m.record_prefix_cache(false);
        m.set_prefix_cache_usage(4, 1u << 20);
        m.record_vision_cache(false);
        m.record_vision_cache(false);
        m.record_vision_cache(true);
        m.record_vision_cache(false);
        m.set_vision_cache_usage(7, 9000);
        MetricsSnapshot s = snap(m);
        check(s.prefix_cache_hits_total == 2 && s.prefix_cache_misses_total == 1, "prefix cache hits/misses");
        check(s.prefix_cache_entries == 4 && s.prefix_cache_bytes == (1u << 20), "prefix cache usage gauges");
        check(s.vision_cache_hits_total == 1 && s.vision_cache_misses_total == 3, "vision cache hits/misses");
        check(s.vision_cache_entries == 7 && s.vision_cache_bytes == 9000, "vision cache usage gauges");
        m.set_prefix_cache_usage(1, 10);
        m.set_vision_cache_usage(0, 0);
        s = snap(m);
        check(s.prefix_cache_entries == 1 && s.prefix_cache_bytes == 10, "prefix cache gauges overwrite, not add");
        check(s.vision_cache_entries == 0 && s.vision_cache_bytes == 0, "vision cache gauges overwrite, not add");
        check(s.prefix_cache_hits_total == 2 && s.vision_cache_misses_total == 3, "gauge updates leave counters alone");
    }

    {
        ServerMetrics m;
        m.record_http_result(true, 200);
        m.record_http_result(false, 503);
        m.record_generation(10, 20, 5, 250.0, 1000.0, 7, 3);
        m.record_prefix_cache(true);
        m.set_prefix_cache_usage(2, 2048);
        m.record_vision_cache(false);
        m.set_vision_cache_usage(1, 512);
        ServerMetrics::InFlightGuard g(m);
        const std::string out = render_prometheus(m.snapshot(3, 64, 1, 4, 2));

        check(!out.empty() && out.back() == '\n', "exposition ends with newline");
        check(!contains(out, "\n\n"), "exposition has no blank lines");
        check(contains(out, "# HELP inkling_uptime_seconds ") && contains(out, "# TYPE inkling_uptime_seconds gauge\n"),
              "uptime HELP/TYPE");
        check(contains(out, "# HELP inkling_requests_total ") && contains(out, "# TYPE inkling_requests_total counter\n"),
              "requests_total HELP/TYPE");
        check(contains(out, "\ninkling_requests_total{endpoint=\"chat\",status=\"200\"} 1\n"), "chat 200 series");
        check(contains(out, "\ninkling_requests_total{endpoint=\"chat\",status=\"4xx\"} 0\n"), "chat 4xx series");
        check(contains(out, "\ninkling_requests_total{endpoint=\"chat\",status=\"5xx\"} 0\n"), "chat 5xx series");
        check(contains(out, "\ninkling_requests_total{endpoint=\"completions\",status=\"200\"} 0\n"),
              "completions 200 series");
        check(contains(out, "\ninkling_requests_total{endpoint=\"completions\",status=\"4xx\"} 0\n"),
              "completions 4xx series");
        check(contains(out, "\ninkling_requests_total{endpoint=\"completions\",status=\"5xx\"} 1\n"),
              "completions 5xx series");

        const struct {
            const char* name;
            const char* type;
            const char* value;
        } expect[] = {
            {"inkling_requests_in_flight", "gauge", "1"},
            {"inkling_active_connections", "gauge", "3"},
            {"inkling_max_connections", "gauge", "64"},
            {"inkling_batch_active_slots", "gauge", "1"},
            {"inkling_batch_max_slots", "gauge", "4"},
            {"inkling_batch_queued_requests", "gauge", "2"},
            {"inkling_prompt_tokens_total", "counter", "10"},
            {"inkling_completion_tokens_total", "counter", "20"},
            {"inkling_cached_prompt_tokens_total", "counter", "5"},
            {"inkling_prefill_seconds_total", "counter", "0.25"},
            {"inkling_decode_seconds_total", "counter", "1"},
            {"inkling_prefix_cache_hits_total", "counter", "1"},
            {"inkling_prefix_cache_misses_total", "counter", "0"},
            {"inkling_prefix_cache_entries", "gauge", "2"},
            {"inkling_prefix_cache_bytes", "gauge", "2048"},
            {"inkling_vision_cache_hits_total", "counter", "0"},
            {"inkling_vision_cache_misses_total", "counter", "1"},
            {"inkling_vision_cache_entries", "gauge", "1"},
            {"inkling_vision_cache_bytes", "gauge", "512"},
            {"inkling_speculative_accepted_tokens_total", "counter", "7"},
            {"inkling_speculative_steps_total", "counter", "3"},
        };
        for (const auto& e : expect) {
            const std::string n = e.name;
            check(contains(out, "\n# HELP " + n + " "), n + " HELP line");
            check(contains(out, "\n# TYPE " + n + " " + e.type + "\n"), n + " TYPE " + e.type);
            check(contains(out, "\n" + n + " " + e.value + "\n"), n + " sample == " + e.value);
        }

        check(!contains(out, "inkling_gpu_vram"), "VRAM block omitted when has_gpu_vram=false");
        const std::string with_vram = render_prometheus(m.snapshot(3, 64, 1, 4, 2, true, 1000, 22000));
        check(contains(with_vram, "# TYPE inkling_gpu_vram_used_bytes gauge\n") &&
                  contains(with_vram, "\ninkling_gpu_vram_used_bytes 1000\n"),
              "VRAM used present when has_gpu_vram=true");
        check(contains(with_vram, "# TYPE inkling_gpu_vram_total_bytes gauge\n") &&
                  contains(with_vram, "\ninkling_gpu_vram_total_bytes 22000\n"),
              "VRAM total present when has_gpu_vram=true");
        check(with_vram.back() == '\n', "VRAM exposition ends with newline");
        check(!contains(out, "inkling_kv_blocks"), "paged K/V gauges omitted when has_paged_kv=false");
        MetricsSnapshot paged = m.snapshot(3, 64, 1, 4, 2);
        paged.has_paged_kv = true;
        paged.kv_blocks_used_full = 913;
        paged.kv_blocks_used_swa = 246;
        paged.kv_blocks_cached_full = 12;
        paged.kv_blocks_cached_swa = 7;
        paged.kv_blocks_total_full = 5958;
        paged.kv_blocks_total_swa = 1296;
        const std::string with_paged = render_prometheus(paged);
        check(contains(with_paged, "# TYPE inkling_kv_blocks_used gauge\n") &&
                  contains(with_paged, "\ninkling_kv_blocks_used{pool=\"full\"} 913\n") &&
                  contains(with_paged, "\ninkling_kv_blocks_used{pool=\"swa\"} 246\n"),
              "paged K/V used gauges per pool");
        check(contains(with_paged, "\ninkling_kv_blocks_cached{pool=\"full\"} 12\n") &&
                  contains(with_paged, "\ninkling_kv_blocks_cached{pool=\"swa\"} 7\n"),
              "paged K/V cached gauges per pool");
        check(contains(with_paged, "\ninkling_kv_blocks_total{pool=\"full\"} 5958\n") &&
                  contains(with_paged, "\ninkling_kv_blocks_total{pool=\"swa\"} 1296\n") && with_paged.back() == '\n',
              "paged K/V total gauges per pool");

        // Every non-comment line is `name[{labels}] value` with a parseable, finite value.
        bool lines_ok = true;
        size_t pos = 0;
        while (pos < with_vram.size()) {
            const size_t nl = with_vram.find('\n', pos);
            const std::string line = with_vram.substr(pos, nl - pos);
            pos = nl + 1;
            if (line.rfind("# ", 0) == 0) continue;
            const size_t sp = line.rfind(' ');
            if (sp == std::string::npos || line.rfind("inkling_", 0) != 0) {
                lines_ok = false;
                continue;
            }
            const std::string val = line.substr(sp + 1);
            char* end = nullptr;
            const double d = std::strtod(val.c_str(), &end);
            if (val.empty() || *end != '\0' || !std::isfinite(d)) lines_ok = false;
        }
        check(lines_ok, "every sample line is name + finite number");
    }

    {
        MetricsSnapshot odd;
        odd.uptime_seconds = std::numeric_limits<double>::quiet_NaN();
        odd.prefill_seconds_total = std::numeric_limits<double>::infinity();
        odd.decode_seconds_total = -std::numeric_limits<double>::infinity();
        odd.has_gpu_vram = true;
        const std::string out = render_prometheus(odd);
        std::string lower;
        for (char c : out) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        check(!contains(lower, "nan") && !contains(lower, "inf"), "no nan/inf rendered from non-finite snapshot");
        check(contains(out, "\ninkling_uptime_seconds 0\n"), "NaN uptime renders as 0");
        check(contains(out, "\ninkling_prefill_seconds_total 0\n") && contains(out, "\ninkling_decode_seconds_total 0\n"),
              "Inf durations render as 0");
        check(out.back() == '\n', "odd snapshot exposition ends with newline");
    }

    {
        ServerMetrics m;
        constexpr int kThreads = 4, kIters = 10000;
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&m, t] {
                for (int i = 0; i < kIters; ++i) {
                    ServerMetrics::InFlightGuard g(m);
                    m.record_http_result(t % 2 == 0, i % 3 == 0 ? 200 : (i % 3 == 1 ? 404 : 500));
                    m.record_generation(2, 3, 1, 1.0, 2.0, 1, 1);
                    m.record_prefix_cache(i % 2 == 0);
                    m.record_vision_cache(i % 4 == 0);
                }
            });
        }
        for (auto& th : ts) th.join();
        const MetricsSnapshot s = snap(m);
        const uint64_t n = uint64_t(kThreads) * kIters;
        // i % 3 over 0..9999: 3334 zeros, 3333 ones, 3333 twos; two threads per endpoint.
        check(s.chat_200 == 2 * 3334 && s.chat_4xx == 2 * 3333 && s.chat_5xx == 2 * 3333, "concurrent chat buckets");
        check(s.cmpl_200 == 2 * 3334 && s.cmpl_4xx == 2 * 3333 && s.cmpl_5xx == 2 * 3333,
              "concurrent completions buckets");
        check(s.prompt_tokens_total == 2 * n && s.completion_tokens_total == 3 * n && s.cached_prompt_tokens_total == n,
              "concurrent token totals");
        check(near(s.prefill_seconds_total, double(n) * 1e-3) && near(s.decode_seconds_total, double(n) * 2e-3),
              "concurrent duration totals");
        check(s.speculative_accepted_tokens_total == n && s.speculative_steps_total == n, "concurrent speculative");
        check(s.prefix_cache_hits_total == n / 2 && s.prefix_cache_misses_total == n / 2, "concurrent prefix cache");
        check(s.vision_cache_hits_total == n / 4 && s.vision_cache_misses_total == 3 * n / 4,
              "concurrent vision cache");
        check(s.requests_in_flight == 0, "concurrent guards balance to zero");
    }
}

} // namespace inkling
