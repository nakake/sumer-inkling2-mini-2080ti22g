#pragma once

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace inkling {

// Point-in-time copy of the server's statistics, rendered by render_prometheus(). The connection / batch / VRAM
// gauges are owned by other components, so snapshot() takes them as arguments instead of tracking them here.
struct MetricsSnapshot {
    double uptime_seconds = 0.0;
    uint64_t chat_200 = 0, chat_4xx = 0, chat_5xx = 0;
    uint64_t cmpl_200 = 0, cmpl_4xx = 0, cmpl_5xx = 0;
    int64_t requests_in_flight = 0;
    int64_t active_connections = 0, max_connections = 0;
    int64_t batch_active_slots = 0, batch_max_slots = 1, batch_queued_requests = 0;
    uint64_t prompt_tokens_total = 0, completion_tokens_total = 0, cached_prompt_tokens_total = 0;
    double prefill_seconds_total = 0.0, decode_seconds_total = 0.0;
    uint64_t prefix_cache_hits_total = 0, prefix_cache_misses_total = 0;
    uint64_t prefix_cache_entries = 0, prefix_cache_bytes = 0;
    uint64_t vision_cache_hits_total = 0, vision_cache_misses_total = 0;
    uint64_t vision_cache_entries = 0, vision_cache_bytes = 0;
    uint64_t speculative_accepted_tokens_total = 0, speculative_steps_total = 0;
    bool has_gpu_vram = false;
    uint64_t gpu_vram_used_bytes = 0, gpu_vram_total_bytes = 0;
    // Paged K/V pool (16-token blocks): used = referenced by a running sequence, cached = held only by prefixes.
    bool has_paged_kv = false;
    uint64_t kv_blocks_used_full = 0, kv_blocks_used_swa = 0;
    uint64_t kv_blocks_cached_full = 0, kv_blocks_cached_swa = 0;
    uint64_t kv_blocks_total_full = 0, kv_blocks_total_swa = 0;
};

// Lock-free counters shared by all connection threads. Every stat is independent of the others, so relaxed
// ordering suffices: a scrape may see one counter a request ahead of another, which Prometheus tolerates.
class ServerMetrics {
public:
    ServerMetrics() : start_time_(std::chrono::steady_clock::now()) {}
    ServerMetrics(const ServerMetrics&) = delete;
    ServerMetrics& operator=(const ServerMetrics&) = delete;

    // Statuses outside 2xx/4xx/5xx (1xx, 3xx, garbage) are not counted: the server never answers chat or
    // completions with them, and an extra bucket would only ever read 0.
    void record_http_result(bool is_chat, int status) {
        std::atomic<uint64_t>* bucket = nullptr;
        if (status >= 200 && status <= 299) {
            bucket = is_chat ? &chat_200_ : &cmpl_200_;
        } else if (status >= 400 && status <= 499) {
            bucket = is_chat ? &chat_4xx_ : &cmpl_4xx_;
        } else if (status >= 500) {
            bucket = is_chat ? &chat_5xx_ : &cmpl_5xx_;
        }
        if (bucket) bucket->fetch_add(1, std::memory_order_relaxed);
    }

    // Durations are accumulated as integer microseconds because std::atomic<double>::fetch_add is not lock-free
    // on every target; a CAS loop would be the alternative.
    void record_generation(int prompt_tokens,
                           int completion_tokens,
                           int cached_tokens,
                           double prefill_ms,
                           double decode_ms,
                           int64_t spec_accepted = 0,
                           int64_t spec_steps = 0) {
        prompt_tokens_.fetch_add(non_negative(prompt_tokens), std::memory_order_relaxed);
        completion_tokens_.fetch_add(non_negative(completion_tokens), std::memory_order_relaxed);
        cached_prompt_tokens_.fetch_add(non_negative(cached_tokens), std::memory_order_relaxed);
        prefill_us_.fetch_add(ms_to_us(prefill_ms), std::memory_order_relaxed);
        decode_us_.fetch_add(ms_to_us(decode_ms), std::memory_order_relaxed);
        spec_accepted_.fetch_add(non_negative(spec_accepted), std::memory_order_relaxed);
        spec_steps_.fetch_add(non_negative(spec_steps), std::memory_order_relaxed);
    }

    void record_prefix_cache(bool hit) {
        (hit ? prefix_hits_ : prefix_misses_).fetch_add(1, std::memory_order_relaxed);
    }
    void set_prefix_cache_usage(size_t entries, size_t bytes) {
        prefix_entries_.store(entries, std::memory_order_relaxed);
        prefix_bytes_.store(bytes, std::memory_order_relaxed);
    }

    void record_vision_cache(bool hit) {
        (hit ? vision_hits_ : vision_misses_).fetch_add(1, std::memory_order_relaxed);
    }
    void set_vision_cache_usage(size_t entries, size_t bytes) {
        vision_entries_.store(entries, std::memory_order_relaxed);
        vision_bytes_.store(bytes, std::memory_order_relaxed);
    }

    // Pinned to one ServerMetrics for its lifetime; copying or moving would double-decrement.
    struct InFlightGuard {
        explicit InFlightGuard(ServerMetrics& m) : m_(m) {
            m_.requests_in_flight_.fetch_add(1, std::memory_order_relaxed);
        }
        ~InFlightGuard() { m_.requests_in_flight_.fetch_sub(1, std::memory_order_relaxed); }
        InFlightGuard(const InFlightGuard&) = delete;
        InFlightGuard& operator=(const InFlightGuard&) = delete;
        InFlightGuard(InFlightGuard&&) = delete;
        InFlightGuard& operator=(InFlightGuard&&) = delete;

    private:
        ServerMetrics& m_;
    };

    int64_t requests_in_flight() const { return requests_in_flight_.load(std::memory_order_relaxed); }

    MetricsSnapshot snapshot(int64_t active_conns,
                             int64_t max_conns,
                             int64_t active_slots,
                             int64_t max_slots,
                             int64_t queued,
                             bool has_vram = false,
                             uint64_t vram_used = 0,
                             uint64_t vram_total = 0) const {
        constexpr auto r = std::memory_order_relaxed;
        MetricsSnapshot s;
        s.uptime_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        s.chat_200 = chat_200_.load(r);
        s.chat_4xx = chat_4xx_.load(r);
        s.chat_5xx = chat_5xx_.load(r);
        s.cmpl_200 = cmpl_200_.load(r);
        s.cmpl_4xx = cmpl_4xx_.load(r);
        s.cmpl_5xx = cmpl_5xx_.load(r);
        s.requests_in_flight = requests_in_flight_.load(r);
        s.active_connections = active_conns;
        s.max_connections = max_conns;
        s.batch_active_slots = active_slots;
        s.batch_max_slots = max_slots;
        s.batch_queued_requests = queued;
        s.prompt_tokens_total = prompt_tokens_.load(r);
        s.completion_tokens_total = completion_tokens_.load(r);
        s.cached_prompt_tokens_total = cached_prompt_tokens_.load(r);
        s.prefill_seconds_total = static_cast<double>(prefill_us_.load(r)) / 1e6;
        s.decode_seconds_total = static_cast<double>(decode_us_.load(r)) / 1e6;
        s.prefix_cache_hits_total = prefix_hits_.load(r);
        s.prefix_cache_misses_total = prefix_misses_.load(r);
        s.prefix_cache_entries = prefix_entries_.load(r);
        s.prefix_cache_bytes = prefix_bytes_.load(r);
        s.vision_cache_hits_total = vision_hits_.load(r);
        s.vision_cache_misses_total = vision_misses_.load(r);
        s.vision_cache_entries = vision_entries_.load(r);
        s.vision_cache_bytes = vision_bytes_.load(r);
        s.speculative_accepted_tokens_total = spec_accepted_.load(r);
        s.speculative_steps_total = spec_steps_.load(r);
        s.has_gpu_vram = has_vram;
        s.gpu_vram_used_bytes = vram_used;
        s.gpu_vram_total_bytes = vram_total;
        return s;
    }

private:
    static uint64_t non_negative(int64_t v) { return v > 0 ? static_cast<uint64_t>(v) : 0; }

    // Casting NaN, Inf or an out-of-range double to an integer is UB, so those are rejected before the cast.
    // The 1e15 us (~31 years) cap per call keeps the cast in range with margin.
    static uint64_t ms_to_us(double ms) {
        if (!std::isfinite(ms) || ms <= 0.0) return 0;
        const double us = std::round(ms * 1000.0);
        return us >= 1e15 ? static_cast<uint64_t>(1e15) : static_cast<uint64_t>(us);
    }

    const std::chrono::steady_clock::time_point start_time_;
    std::atomic<uint64_t> chat_200_{0}, chat_4xx_{0}, chat_5xx_{0};
    std::atomic<uint64_t> cmpl_200_{0}, cmpl_4xx_{0}, cmpl_5xx_{0};
    std::atomic<int64_t> requests_in_flight_{0};
    std::atomic<uint64_t> prompt_tokens_{0}, completion_tokens_{0}, cached_prompt_tokens_{0};
    std::atomic<uint64_t> prefill_us_{0}, decode_us_{0};
    std::atomic<uint64_t> prefix_hits_{0}, prefix_misses_{0}, prefix_entries_{0}, prefix_bytes_{0};
    std::atomic<uint64_t> vision_hits_{0}, vision_misses_{0}, vision_entries_{0}, vision_bytes_{0};
    std::atomic<uint64_t> spec_accepted_{0}, spec_steps_{0};
};

namespace metrics_detail {

// std::to_chars rather than snprintf: snprintf follows LC_NUMERIC, so a process that called setlocale() with a
// comma-decimal locale would emit "1,5", which Prometheus rejects. to_chars is always C-locale.
inline void append_value(std::string& out, double v) {
    if (!std::isfinite(v)) v = 0.0;  // the exposition format allows NaN/Inf, but a scrape showing them is a bug
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}
inline void append_value(std::string& out, uint64_t v) {
    char buf[32];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}
inline void append_value(std::string& out, int64_t v) {
    char buf[32];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}

inline void append_header(std::string& out, std::string_view name, std::string_view type, std::string_view help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
}

template <typename T>
void append_metric(std::string& out, std::string_view name, std::string_view type, std::string_view help, T v) {
    append_header(out, name, type, help);
    out.append(name).append(" ");
    append_value(out, v);
    out.append("\n");
}

} // namespace metrics_detail

// Prometheus text exposition format 0.0.4 (Content-Type: text/plain; version=0.0.4).
inline std::string render_prometheus(const MetricsSnapshot& s) {
    using namespace metrics_detail;
    std::string out;
    out.reserve(4096);

    append_metric(out, "inkling_uptime_seconds", "gauge", "Seconds since the server started.", s.uptime_seconds);

    append_header(out, "inkling_requests_total", "counter", "Completed generation requests by endpoint and status class.");
    const struct {
        const char* endpoint;
        const char* status;
        uint64_t v;
    } reqs[] = {
        {"chat", "200", s.chat_200},        {"chat", "4xx", s.chat_4xx},        {"chat", "5xx", s.chat_5xx},
        {"completions", "200", s.cmpl_200}, {"completions", "4xx", s.cmpl_4xx}, {"completions", "5xx", s.cmpl_5xx},
    };
    for (const auto& r : reqs) {
        out.append("inkling_requests_total{endpoint=\"").append(r.endpoint);
        out.append("\",status=\"").append(r.status).append("\"} ");
        append_value(out, r.v);
        out.append("\n");
    }

    append_metric(out, "inkling_requests_in_flight", "gauge", "Generation requests currently being handled.",
                  s.requests_in_flight);
    append_metric(out, "inkling_active_connections", "gauge", "Open client connections.", s.active_connections);
    append_metric(out, "inkling_max_connections", "gauge", "Connection limit.", s.max_connections);
    append_metric(out, "inkling_batch_active_slots", "gauge", "Batch slots currently decoding.", s.batch_active_slots);
    append_metric(out, "inkling_batch_max_slots", "gauge", "Maximum concurrent batch slots.", s.batch_max_slots);
    append_metric(out, "inkling_batch_queued_requests", "gauge", "Requests waiting for a batch slot.",
                  s.batch_queued_requests);
    append_metric(out, "inkling_prompt_tokens_total", "counter", "Prompt tokens processed.", s.prompt_tokens_total);
    append_metric(out, "inkling_completion_tokens_total", "counter", "Completion tokens generated.",
                  s.completion_tokens_total);
    append_metric(out, "inkling_cached_prompt_tokens_total", "counter", "Prompt tokens served from the prefix cache.",
                  s.cached_prompt_tokens_total);
    append_metric(out, "inkling_prefill_seconds_total", "counter", "Time spent in prefill.", s.prefill_seconds_total);
    append_metric(out, "inkling_decode_seconds_total", "counter", "Time spent in decode.", s.decode_seconds_total);
    append_metric(out, "inkling_prefix_cache_hits_total", "counter", "Prefix cache lookups that hit.",
                  s.prefix_cache_hits_total);
    append_metric(out, "inkling_prefix_cache_misses_total", "counter", "Prefix cache lookups that missed.",
                  s.prefix_cache_misses_total);
    append_metric(out, "inkling_prefix_cache_entries", "gauge", "Prefix cache checkpoints held.",
                  s.prefix_cache_entries);
    append_metric(out, "inkling_prefix_cache_bytes", "gauge", "Host memory held by the prefix cache.",
                  s.prefix_cache_bytes);
    append_metric(out, "inkling_vision_cache_hits_total", "counter", "Vision embedding cache lookups that hit.",
                  s.vision_cache_hits_total);
    append_metric(out, "inkling_vision_cache_misses_total", "counter", "Vision embedding cache lookups that missed.",
                  s.vision_cache_misses_total);
    append_metric(out, "inkling_vision_cache_entries", "gauge", "Vision embedding cache entries held.",
                  s.vision_cache_entries);
    append_metric(out, "inkling_vision_cache_bytes", "gauge", "Memory held by the vision embedding cache.",
                  s.vision_cache_bytes);
    append_metric(out, "inkling_speculative_accepted_tokens_total", "counter",
                  "Draft tokens accepted by speculative decoding.", s.speculative_accepted_tokens_total);
    append_metric(out, "inkling_speculative_steps_total", "counter", "Speculative decoding verify steps.",
                  s.speculative_steps_total);

    if (s.has_gpu_vram) {
        append_metric(out, "inkling_gpu_vram_used_bytes", "gauge", "GPU memory in use.", s.gpu_vram_used_bytes);
        append_metric(out, "inkling_gpu_vram_total_bytes", "gauge", "GPU memory capacity.", s.gpu_vram_total_bytes);
    }
    if (s.has_paged_kv) {
        const struct {
            const char* name;
            const char* help;
            uint64_t full, swa;
        } pools[] = {
            {"inkling_kv_blocks_used", "Paged K/V blocks referenced by running sequences.", s.kv_blocks_used_full, s.kv_blocks_used_swa},
            {"inkling_kv_blocks_cached", "Paged K/V blocks held only by cached prefixes (evictable).", s.kv_blocks_cached_full, s.kv_blocks_cached_swa},
            {"inkling_kv_blocks_total", "Paged K/V pool size in blocks.", s.kv_blocks_total_full, s.kv_blocks_total_swa},
        };
        for (const auto& p : pools) {
            append_header(out, p.name, "gauge", p.help);
            out.append(p.name).append("{pool=\"full\"} ");
            append_value(out, p.full);
            out.append("\n").append(p.name).append("{pool=\"swa\"} ");
            append_value(out, p.swa);
            out.append("\n");
        }
    }
    return out;
}

} // namespace inkling
