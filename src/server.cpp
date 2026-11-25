#include "inkling/server.hpp"

#include "inkling/image_decode.hpp"
#include "inkling/json.hpp"
#include "inkling/logprobs.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/server_auth.hpp"
#include "inkling/server_batch.hpp"
#include "inkling/server_generator.hpp"
#include "inkling/server_http.hpp"
#include "inkling/server_metrics.hpp"

#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace inkling {

// Signal handlers may only touch lock-free atomics; everything else polls this flag.
std::atomic<bool> g_stop{false};

namespace {

void on_stop_signal(int) { g_stop.store(true); }

constexpr int kMaxConnections = 64;

std::string usage_json(const GenResult& r) {
    return "{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
           ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.cached_tokens) + "}}";
}

// OpenAI has no "abort" finish_reason; clients only see stop/length (tool_calls is decided by the chat handler).
std::string public_finish(const std::string& f) { return f == "length" ? "length" : "stop"; }

void log_gen(const char* what, const GenResult& r) {
    double tps = r.decode_ms > 0.0 ? r.completion_tokens * 1000.0 / r.decode_ms : 0.0;
    std::fprintf(stderr, "[server] %s prompt=%d (cached=%d restored in %.1f ms, prefill=%d, total %.1f ms) gen=%d (%.1f ms, %.2f t/s) finish=%s",
                 what, r.prompt_tokens, r.cached_tokens, r.restore_ms, r.prompt_tokens - r.cached_tokens, r.prefill_ms,
                 r.completion_tokens, r.decode_ms, tps, r.finish_reason.c_str());
    if (r.speculative) {
        const int64_t steps = r.spec.steps + r.spec.decode_steps;
        std::fprintf(stderr, " spec: steps=%lld decode_steps=%lld mean_accept=%.3f tokens/step=%.3f",
                     static_cast<long long>(r.spec.steps), static_cast<long long>(r.spec.decode_steps),
                     r.spec.steps ? static_cast<double>(r.spec.accepted) / r.spec.steps : 0.0,
                     steps ? static_cast<double>(r.spec.tokens) / steps : 0.0);
    }
    if (r.host_sampled) std::fprintf(stderr, " host_sampled");
    std::fprintf(stderr, "\n");
}

void log_policy(const GenParams& gp) {
    if (gp.policy && gp.policy->masked_steps() > 0) {
        std::fprintf(stderr, "[server] grammar: %d masked steps, %.3f ms/step mask\n", gp.policy->masked_steps(),
                     gp.policy->mask_ms() / gp.policy->masked_steps());
    }
}

// ---------------------------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------------------------

struct ServerCtx {
    InklingVision* vision = nullptr;
    ServerMetrics metrics;
    VisionEmbedCache vision_cache;
    Generator gen;
    std::unique_ptr<BatchScheduler> sched; // max_batch > 1: continuous batching instead of gen
    const InklingTokenizer& tok;
    std::string model;
    long created;
    KVCacheType kv_type = KVCacheType::F16;
    std::string api_key;
    std::atomic<int>* active_conns = nullptr;
    ImageFetchConfig image_fetch;
};

void record_gen_metrics(ServerCtx& ctx, const GenResult& r) {
    ctx.metrics.record_generation(
        r.prompt_tokens,
        r.completion_tokens,
        r.cached_tokens,
        r.prefill_ms,
        r.decode_ms,
        r.speculative ? r.spec.accepted : 0,
        r.speculative ? r.spec.steps : 0);
}

// The single-sequence path runs under the caller's Generator lock exactly as before; the batch scheduler queues.
GenResult run_gen(ServerCtx& ctx, const PromptInput& pi, const GenParams& gp,
                  const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit) {
    return ctx.sched ? ctx.sched->run(pi, gp, emit) : ctx.gen.run(pi, gp, emit);
}

struct Reply {
    int status = 200;
    std::string body;
    bool streamed = false;   // response already written by an SSE handler
    bool close_conn = false; // the SSE stream was cut short (no terminating chunk): the socket cannot be reused
    std::string content_type = "application/json";
    std::string extra_headers;

    Reply() = default;
    Reply(int s,
          std::string b,
          bool st = false,
          bool cc = false,
          std::string ct = "application/json",
          std::string eh = "")
        : status(s),
          body(std::move(b)),
          streamed(st),
          close_conn(cc),
          content_type(std::move(ct)),
          extra_headers(std::move(eh)) {}
};

std::string tool_calls_json(const std::vector<ToolCallOut>& calls) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) out += ",";
        out += "{\"id\":" + jstr(calls[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" + jstr(calls[i].name) +
               ",\"arguments\":" + jstr(calls[i].arguments) + "}}";
    }
    return out + "]";
}

Reply handle_chat(ServerCtx& ctx, const Json& req, int fd, bool keep_alive, bool& sse_started) {
    ServerMetrics::InFlightGuard inflight(ctx.metrics);
    ChatRequest cr = parse_chat_request(req, ctx.vision != nullptr, &ctx.image_fetch);
    cr.gp.policy = make_token_policy(ctx.tok, cr);
    const GenParams& gp = cr.gp;

    PromptInput pi;
    if (cr.images.empty()) {
        std::string prompt_text = ctx.tok.format_chat(cr.messages, cr.fmt);
        pi.tokens = ctx.tok.encode(prompt_text);
    } else {
        std::vector<int> counts;
        counts.reserve(cr.images.size());
        pi.images.reserve(cr.images.size());
        try {
            for (const auto& bytes : cr.images) {
                DecodedImage img = decode_image_bytes(bytes.data(), bytes.size());
                ctx.vision->fit_image_to_limits(img);
                ctx.vision->validate_image_size(img.width, img.height);
                counts.push_back(ctx.vision->estimate_tokens(img.width, img.height));
                pi.images.push_back(std::move(img));
            }
        } catch (const std::runtime_error& e) {
            throw RequestError(400, e.what(), "messages");
        }
        std::vector<int> offsets;
        ctx.tok.encode_chat_multimodal(cr.messages, cr.fmt, counts, pi.tokens, offsets);
        pi.image_tags.resize(cr.images.size());
        for (size_t i = 0; i < cr.images.size(); ++i) {
            pi.image_tags[i] = {offsets[i], counts[i], pi.images[i].hash0, pi.images[i].hash1};
        }
    }
    validate_prompt(pi.tokens, ctx.gen.max_context());

    const std::string id = random_id("chatcmpl-");
    const long created = static_cast<long>(std::time(nullptr));
    const std::string head = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
                             std::to_string(created) + ",\"model\":" + jstr(ctx.model) + ",\"choices\":[";
    ChannelSplitter splitter(ctx.tok, cr.tools_active);
    StopFilter stop(gp.stop);

    // Splitter delta -> what the client sees: `stop` applies to the content channel only.
    struct Visible {
        std::string reasoning, content;
        std::vector<ToolCallOut> calls;
    };
    std::vector<TokenLogprob> pending_lps;
    std::vector<TokenLogprob> fallback_lps;
    bool saw_explicit_channel = false;

    auto on_fed_delta = [&](const ChannelSplitter::Delta& d, const TokenLogprob* lp) {
        if (!gp.logprobs) return;
        if (d.in_content) {
            saw_explicit_channel = true;
            fallback_lps.clear();
            if (lp) pending_lps.push_back(*lp);
        } else if (d.is_fallback_candidate) {
            if (lp) fallback_lps.push_back(*lp);
        } else if (!d.reasoning.empty() || !d.tool_calls.empty()) {
            saw_explicit_channel = true;
            fallback_lps.clear();
        }
    };
    auto visible = [&](const ChannelSplitter::Delta& d, bool final, Visible& v, std::vector<TokenLogprob>* out_lps) {
        v.reasoning = d.reasoning;
        auto f = stop.push(d.content);
        v.content = std::move(f.text);
        if (final && !f.matched) v.content += stop.flush();
        if (gp.logprobs && out_lps) {
            out_lps->clear();
            if (final && !saw_explicit_channel && !v.content.empty() && !fallback_lps.empty()) {
                pending_lps.insert(pending_lps.end(), fallback_lps.begin(), fallback_lps.end());
                fallback_lps.clear();
            }
            if (!v.content.empty()) {
                out_lps->swap(pending_lps);
            } else if (f.matched || final) {
                pending_lps.clear();
                fallback_lps.clear();
            }
        }
        v.calls = d.tool_calls;
        if (f.matched || d.stop) return EmitAction::Stop;
        if (!v.calls.empty() && !cr.parallel_tool_calls) return EmitAction::Stop;
        return EmitAction::Continue;
    };
    auto finish_reason = [&](const GenResult& r) {
        const std::string f = public_finish(r.finish_reason);
        return splitter.tool_call_count() > 0 && f != "length" ? std::string("tool_calls") : f;
    };

    std::unique_lock<std::mutex> lk;
    if (!ctx.sched) lk = std::unique_lock<std::mutex>(ctx.gen.mutex());
    if (!cr.stream) {
        std::string reasoning, content;
        std::vector<ToolCallOut> calls;
        std::vector<TokenLogprob> all_lps;
        auto absorb = [&](const ChannelSplitter::Delta& d, bool final) {
            Visible v;
            std::vector<TokenLogprob> chunk_lps;
            const EmitAction a = visible(d, final, v, gp.logprobs ? &chunk_lps : nullptr);
            reasoning += v.reasoning;
            content += v.content;
            if (!chunk_lps.empty()) all_lps.insert(all_lps.end(), chunk_lps.begin(), chunk_lps.end());
            calls.insert(calls.end(), v.calls.begin(), v.calls.end());
            return a;
        };
        GenResult r = run_gen(ctx, pi, gp, [&](int32_t id_, const TokenLogprob* lp) {
            ChannelSplitter::Delta d = splitter.feed(id_);
            on_fed_delta(d, lp);
            return absorb(d, false);
        });
        absorb(splitter.finish(), true);
        log_gen("chat", r);
        log_policy(gp);
        record_gen_metrics(ctx, r);
        std::string msg = "{\"role\":\"assistant\",\"content\":" +
                          (content.empty() && !calls.empty() ? std::string("null") : jstr(content));
        if (!reasoning.empty()) msg += ",\"reasoning_content\":" + jstr(reasoning);
        if (!calls.empty()) msg += ",\"tool_calls\":" + tool_calls_json(calls);
        msg += "}";
        const std::string lp_json = gp.logprobs ? format_chat_logprobs_object(ctx.tok, all_lps) : std::string("null");
        Reply rep;
        rep.body = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                   ",\"model\":" + jstr(ctx.model) + ",\"choices\":[{\"index\":0,\"message\":" + msg +
                   ",\"logprobs\":" + lp_json + ",\"finish_reason\":" + jstr(finish_reason(r)) +
                   "}],\"usage\":" + usage_json(r) + "}";
        return rep;
    }

    SseWriter sse(fd);
    Reply rep;
    rep.streamed = true;
    // Every return below goes through this: a stream without its terminating chunk must not be reused.
    auto finish_stream = [&] {
        rep.close_conn = !sse.ok();
        return rep;
    };
    sse_started = true;
    if (!sse.begin(keep_alive)) return finish_stream();
    auto send_delta = [&](const std::string& delta_body, const std::string& lp_json = "null") {
        return sse.event(head + "{\"index\":0,\"delta\":" + delta_body + ",\"logprobs\":" + lp_json +
                         ",\"finish_reason\":null}]}");
    };
    auto send_visible = [&](const Visible& v, const std::vector<TokenLogprob>* lps) {
        bool ok = true;
        if (!v.reasoning.empty()) ok = send_delta("{\"reasoning_content\":" + jstr(v.reasoning) + "}") && ok;
        if (!v.content.empty()) {
            const std::string lp_json = (gp.logprobs && lps && !lps->empty())
                                            ? format_chat_logprobs_object(ctx.tok, *lps)
                                            : std::string("null");
            ok = send_delta("{\"content\":" + jstr(v.content) + "}", lp_json) && ok;
        }
        for (const ToolCallOut& tc : v.calls) {
            const std::string idx = std::to_string(tc.index);
            ok = send_delta("{\"tool_calls\":[{\"index\":" + idx + ",\"id\":" + jstr(tc.id) +
                            ",\"type\":\"function\",\"function\":{\"name\":" + jstr(tc.name) + ",\"arguments\":\"\"}}]}") && ok;
            ok = send_delta("{\"tool_calls\":[{\"index\":" + idx + ",\"function\":{\"arguments\":" + jstr(tc.arguments) +
                            "}}]}") && ok;
        }
        return ok;
    };

    int err_status = 500;
    const SseGuardResult guard = run_after_sse_begin(
        sse_started,
        [&] {
            send_delta("{\"role\":\"assistant\",\"content\":\"\"}");
            GenResult r = run_gen(ctx, pi, gp, [&](int32_t id_, const TokenLogprob* lp) {
                ChannelSplitter::Delta d = splitter.feed(id_);
                on_fed_delta(d, lp);
                Visible v;
                std::vector<TokenLogprob> chunk_lps;
                const EmitAction a = visible(d, false, v, gp.logprobs ? &chunk_lps : nullptr);
                if (!send_visible(v, &chunk_lps)) return EmitAction::Abort;
                return a;
            });
            {
                Visible v;
                std::vector<TokenLogprob> tail_lps;
                visible(splitter.finish(), true, v, gp.logprobs ? &tail_lps : nullptr);
                send_visible(v, &tail_lps);
            }
            log_gen("chat(stream)", r);
            log_policy(gp);
            record_gen_metrics(ctx, r);
            if (r.finish_reason == "abort" && !sse.ok()) {
                rep.close_conn = true;
                return;
            }
            sse.event(head + "{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":" +
                      jstr(finish_reason(r)) + "}]}");
            if (cr.include_usage) sse.event(head + "],\"usage\":" + usage_json(r) + "}");
            sse.end();
            rep.close_conn = !sse.ok();
        },
        [&](const std::string& msg, bool is_request_err, const std::string& param) {
            err_status = is_request_err ? 400 : 500;
            if (sse.ok()) {
                sse.event(error_json(msg, is_request_err ? "invalid_request_error" : "server_error", param));
                sse.end();
            }
        });
    if (guard.close_conn) {
        rep.status = err_status;
        rep.close_conn = true;
    }
    return rep;
}

std::vector<int32_t> parse_completion_prompt(const ServerCtx& ctx, const Json& req) {
    const Json* p = req.get("prompt");
    if (!p) throw RequestError(400, "'prompt' is required", "prompt");
    if (p->is_str()) return ctx.tok.encode(p->str);
    if (p->is_arr() && !p->arr.empty()) {
        if (p->arr.size() == 1 && p->arr[0].is_str()) return ctx.tok.encode(p->arr[0].str);
        // Pre-tokenized prompt: an array of token ids.
        std::vector<int32_t> ids;
        for (const auto& v : p->arr) {
            if (!v.is_num() || v.num < 0 || v.num >= ctx.tok.vocab_size()) {
                throw RequestError(400, "'prompt' must be a string, [string] or an array of valid token ids", "prompt");
            }
            ids.push_back(static_cast<int32_t>(v.num));
        }
        return ids;
    }
    throw RequestError(400, "'prompt' must be a string, [string] or an array of token ids", "prompt");
}

Reply handle_completions(ServerCtx& ctx, const Json& req, int fd, bool keep_alive, bool& sse_started) {
    ServerMetrics::InFlightGuard inflight(ctx.metrics);
    std::vector<int32_t> prompt = parse_completion_prompt(ctx, req);
    validate_prompt(prompt, ctx.gen.max_context());
    GenParams gp = parse_gen_params(req);
    parse_completion_logprobs(req, gp.logprobs, gp.top_logprobs);
    if (gp.max_tokens < 0) gp.max_tokens = 16; // OpenAI /v1/completions default
    StopFilter stop(gp.stop);
    bool stream = bool_field(req, "stream", false);
    bool include_usage = false;
    if (const Json* so = req.get("stream_options"); so && so->is_obj()) {
        include_usage = bool_field(*so, "include_usage", false);
    }

    const std::string id = random_id("cmpl-");
    const long created = static_cast<long>(std::time(nullptr));
    const std::string head = "{\"id\":" + jstr(id) + ",\"object\":\"text_completion\",\"created\":" +
                             std::to_string(created) + ",\"model\":" + jstr(ctx.model) + ",\"choices\":[";
    // Raw completions keep special tokens verbatim; only EOS/EOT (handled by Generator) ends the text.
    Utf8Stream utf8;
    struct HeldToken {
        TokenLogprob lp;
        size_t byte_len = 0;
    };
    std::vector<HeldToken> held_tokens;
    size_t emitted_bytes = 0;

    auto release_logprobs = [&](const std::string& emitted_text,
                                bool stop_matched,
                                std::vector<TokenLogprob>& out_lps,
                                std::vector<size_t>& out_offsets) {
        out_lps.clear();
        out_offsets.clear();
        if (!gp.logprobs) return;
        if (!emitted_text.empty()) {
            const size_t base = emitted_bytes;
            size_t cur = base;
            for (auto& ht : held_tokens) {
                out_lps.push_back(std::move(ht.lp));
                out_offsets.push_back(cur);
                cur += ht.byte_len;
            }
            held_tokens.clear();
            emitted_bytes = base + emitted_text.size();
        } else if (stop_matched) {
            held_tokens.clear();
        }
    };

    std::unique_lock<std::mutex> lk;
    if (!ctx.sched) lk = std::unique_lock<std::mutex>(ctx.gen.mutex());
    if (!stream) {
        std::string text;
        std::vector<TokenLogprob> all_lps;
        std::vector<size_t> all_offsets;
        PromptInput pi;
        pi.tokens = prompt;
        GenResult r = run_gen(ctx, pi, gp, [&](int32_t t, const TokenLogprob* lp) {
            const std::string piece = ctx.tok.decode_token(t);
            if (gp.logprobs && lp) held_tokens.push_back({*lp, piece.size()});
            auto f = stop.push(piece);
            text += f.text;
            std::vector<TokenLogprob> step_lps;
            std::vector<size_t> step_offs;
            release_logprobs(f.text, f.matched, step_lps, step_offs);
            all_lps.insert(all_lps.end(), step_lps.begin(), step_lps.end());
            all_offsets.insert(all_offsets.end(), step_offs.begin(), step_offs.end());
            return f.matched ? EmitAction::Stop : EmitAction::Continue;
        });
        const std::string tail = stop.flush();
        text += tail;
        std::vector<TokenLogprob> tail_lps;
        std::vector<size_t> tail_offs;
        release_logprobs(tail, stop.matched(), tail_lps, tail_offs);
        all_lps.insert(all_lps.end(), tail_lps.begin(), tail_lps.end());
        all_offsets.insert(all_offsets.end(), tail_offs.begin(), tail_offs.end());
        log_gen("completion", r);
        record_gen_metrics(ctx, r);
        const std::string lp_json = gp.logprobs
                                        ? format_completion_logprobs(ctx.tok, all_lps, all_offsets, gp.top_logprobs)
                                        : std::string("null");
        Reply rep;
        rep.body = head + "{\"text\":" + jstr(text) + ",\"index\":0,\"logprobs\":" + lp_json +
                   ",\"finish_reason\":" + jstr(public_finish(r.finish_reason)) + "}],\"usage\":" + usage_json(r) + "}";
        return rep;
    }

    SseWriter sse(fd);
    Reply rep;
    rep.streamed = true;
    // Every return below goes through this: a stream without its terminating chunk must not be reused.
    auto finish_stream = [&] {
        rep.close_conn = !sse.ok();
        return rep;
    };
    sse_started = true;
    if (!sse.begin(keep_alive)) return finish_stream();
    auto send_text = [&](const std::string& t,
                         const std::vector<TokenLogprob>& lps,
                         const std::vector<size_t>& offs) {
        if (t.empty()) return true;
        const std::string lp_json = (gp.logprobs && !lps.empty())
                                        ? format_completion_logprobs(ctx.tok, lps, offs, gp.top_logprobs)
                                        : std::string("null");
        return sse.event(head + "{\"text\":" + jstr(t) + ",\"index\":0,\"logprobs\":" + lp_json +
                         ",\"finish_reason\":null}]}");
    };
    PromptInput pi;
    pi.tokens = std::move(prompt);

    int err_status = 500;
    const SseGuardResult guard = run_after_sse_begin(
        sse_started,
        [&] {
            GenResult r = run_gen(ctx, pi, gp, [&](int32_t t, const TokenLogprob* lp) {
                const std::string raw_piece = ctx.tok.decode_token(t);
                const std::string u8 = utf8.push(raw_piece);
                if (gp.logprobs && lp) held_tokens.push_back({*lp, raw_piece.size()});
                auto f = stop.push(u8);
                std::vector<TokenLogprob> chunk_lps;
                std::vector<size_t> chunk_offs;
                release_logprobs(f.text, f.matched, chunk_lps, chunk_offs);
                if (!send_text(f.text, chunk_lps, chunk_offs)) return EmitAction::Abort;
                return f.matched ? EmitAction::Stop : EmitAction::Continue;
            });
            if (!stop.matched()) {
                const std::string tail = stop.push(utf8.flush()).text + stop.flush();
                std::vector<TokenLogprob> tail_lps;
                std::vector<size_t> tail_offs;
                release_logprobs(tail, false, tail_lps, tail_offs);
                send_text(tail, tail_lps, tail_offs);
            }
            log_gen("completion(stream)", r);
            record_gen_metrics(ctx, r);
            if (r.finish_reason == "abort" && !sse.ok()) {
                rep.close_conn = true;
                return;
            }
            sse.event(head + "{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":" +
                      jstr(public_finish(r.finish_reason)) + "}]}");
            if (include_usage) sse.event(head + "],\"usage\":" + usage_json(r) + "}");
            sse.end();
            rep.close_conn = !sse.ok();
        },
        [&](const std::string& msg, bool is_request_err, const std::string& param) {
            err_status = is_request_err ? 400 : 500;
            if (sse.ok()) {
                sse.event(error_json(msg, is_request_err ? "invalid_request_error" : "server_error", param));
                sse.end();
            }
        });
    if (guard.close_conn) {
        rep.status = err_status;
        rep.close_conn = true;
    }
    return rep;
}

std::string paged_health_json(const BatchScheduler& b) {
    if (!b.paged()) return "";
    const PagedKVStats ps = b.paged_stats();
    return ",\"paged_kv\":{\"full_used\":" + std::to_string(ps.full_used) + ",\"full_cached\":" + std::to_string(ps.full_cached) +
           ",\"full_total\":" + std::to_string(ps.full_total) + ",\"swa_used\":" + std::to_string(ps.swa_used) +
           ",\"swa_cached\":" + std::to_string(ps.swa_cached) + ",\"swa_total\":" + std::to_string(ps.swa_total) +
           ",\"prefix_entries\":" + std::to_string(ps.prefix_entries) + ",\"cow_copies\":" + std::to_string(ps.cow_copies) + "}";
}

std::string model_obj(const ServerCtx& ctx) {
    return "{\"id\":" + jstr(ctx.model) + ",\"object\":\"model\",\"created\":" + std::to_string(ctx.created) +
           ",\"owned_by\":\"inkling\"}";
}

Reply dispatch(ServerCtx& ctx, const HttpRequest& req, int fd, bool keep_alive, bool& sse_started) {
    const std::string& m = req.method;
    const std::string& p = req.path;
    if (!ctx.api_key.empty() && !is_auth_exempt_request(m, p) && !check_bearer_auth(req.headers, ctx.api_key)) {
        return {401, error_json("invalid or missing API key", "authentication_error"), false, false,
                "application/json", "WWW-Authenticate: Bearer\r\n"};
    }
    if (p == "/health" || p == "/v1/health") {
        if (m != "GET" && m != "HEAD") return {405, error_json("method not allowed")};
        const char* vis_s = ctx.vision ? "true" : "false";
        const std::string remote_s =
            std::string(",\"remote_image_urls\":") + (ctx.vision && ctx.image_fetch.enabled ? "true" : "false");
        if (ctx.sched) {
            const BatchScheduler& b = *ctx.sched;
            return {200, std::string("{\"status\":\"ok\",\"model\":") + jstr(ctx.model) +
                             ",\"busy\":" + (b.active_slots() + b.queued() > 0 ? "true" : "false") +
                             ",\"speculative\":" + (b.speculative() ? "true" : "false") +
                             ",\"max_batch\":" + std::to_string(b.max_batch()) +
                             ",\"active_slots\":" + std::to_string(b.active_slots()) +
                             ",\"queued\":" + std::to_string(b.queued()) +
                             ",\"prefix_cache_slots\":" + std::to_string(b.prefix_slots()) +
                             ",\"kv_dtype\":" + jstr(kv_cache_type_name(ctx.kv_type)) + paged_health_json(b) +
                             ",\"tools\":true,\"structured_outputs\":true,\"vision\":" + vis_s + remote_s + "}"};
        }
        return {200, std::string("{\"status\":\"ok\",\"model\":") + jstr(ctx.model) +
                         ",\"busy\":" + (ctx.gen.busy() ? "true" : "false") +
                         ",\"speculative\":" + (ctx.gen.speculative() ? "true" : "false") +
                         ",\"prefix_cache_slots\":" + std::to_string(ctx.gen.prefix_slots()) +
                         ",\"kv_dtype\":" + jstr(kv_cache_type_name(ctx.kv_type)) +
                         ",\"tools\":true,\"structured_outputs\":true,\"vision\":" + vis_s + remote_s + "}"};
    }
    if (p == "/metrics") {
        if (m != "GET" && m != "HEAD") return {405, error_json("method not allowed")};
        size_t free_b = 0, total_b = 0;
        const bool has_vram = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        const int64_t active_slots = ctx.sched ? ctx.sched->active_slots() : (ctx.gen.busy() ? 1 : 0);
        const int64_t max_slots = ctx.sched ? ctx.sched->max_batch() : 1;
        const int64_t queued = ctx.sched ? ctx.sched->queued() : 0;
        const int64_t active_conns = ctx.active_conns ? ctx.active_conns->load(std::memory_order_relaxed) : 0;
        MetricsSnapshot snap = ctx.metrics.snapshot(
            active_conns, kMaxConnections, active_slots, max_slots, queued,
            has_vram, has_vram ? (total_b - free_b) : 0, has_vram ? total_b : 0);
        if (ctx.sched && ctx.sched->paged()) {
            const PagedKVStats ps = ctx.sched->paged_stats();
            snap.has_paged_kv = true;
            snap.kv_blocks_used_full = ps.full_used;
            snap.kv_blocks_used_swa = ps.swa_used;
            snap.kv_blocks_cached_full = ps.full_cached;
            snap.kv_blocks_cached_swa = ps.swa_cached;
            snap.kv_blocks_total_full = ps.full_total;
            snap.kv_blocks_total_swa = ps.swa_total;
        }
        return {200, render_prometheus(snap), false, false, "text/plain; version=0.0.4; charset=utf-8", ""};
    }
    if (p == "/v1/models" || p == "/models") {
        if (m != "GET") return {405, error_json("method not allowed")};
        return {200, "{\"object\":\"list\",\"data\":[" + model_obj(ctx) + "]}"};
    }
    if (p.rfind("/v1/models/", 0) == 0) {
        if (m != "GET") return {405, error_json("method not allowed")};
        if (p.substr(11) != ctx.model) return {404, error_json("model not found: " + p.substr(11), "invalid_request_error", "model")};
        return {200, model_obj(ctx)};
    }
    const bool is_chat = (p == "/v1/chat/completions" || p == "/chat/completions");
    const bool is_cmpl = (p == "/v1/completions" || p == "/completions");
    if (is_chat || is_cmpl) {
        if (m != "POST") return {405, error_json("method not allowed")};
        Json body;
        try {
            body = parse_json(req.body);
        } catch (const std::exception& e) {
            return {400, error_json(e.what())};
        }
        if (!body.is_obj()) return {400, error_json("request body must be a JSON object")};
        return is_chat ? handle_chat(ctx, body, fd, keep_alive, sse_started)
                       : handle_completions(ctx, body, fd, keep_alive, sse_started);
    }
    return {404, error_json("unknown endpoint: " + m + " " + p)};
}

void serve_connection(ServerCtx& ctx, int fd) {
    std::string buf;
    while (!g_stop.load()) {
        HttpRequest req;
        int err = 0;
        if (!read_request(fd, buf, req, err)) {
            if (err) send_response(fd, err, "application/json", error_json(status_text(err)), false);
            break;
        }
        const bool keep_alive = (req.version == "HTTP/1.1")
                                    ? to_lower(req.header("connection")) != "close"
                                    : to_lower(req.header("connection")) == "keep-alive";
        auto t0 = std::chrono::steady_clock::now();
        if (req.method == "OPTIONS") {
            send_response(fd, 204, "", "", keep_alive);
            if (!keep_alive) break;
            continue;
        }
        Reply rep;
        bool sse_started = false;
        try {
            rep = dispatch(ctx, req, fd, keep_alive, sse_started);
        } catch (const RequestError& e) {
            if (sse_started) {
                rep.streamed = true;
                rep.close_conn = true;
                rep.status = e.status;
            } else {
                rep = {e.status, error_json(e.what(), "invalid_request_error", e.param), false};
            }
        } catch (const std::exception& e) {
            if (sse_started) {
                rep.streamed = true;
                rep.close_conn = true;
                rep.status = 500;
            } else {
                rep = {500, error_json(e.what(), "server_error"), false};
            }
        }
        if (req.path == "/v1/chat/completions" || req.path == "/chat/completions") {
            ctx.metrics.record_http_result(true, rep.status);
        } else if (req.path == "/v1/completions" || req.path == "/completions") {
            ctx.metrics.record_http_result(false, rep.status);
        }
        bool ok = true;
        if (!rep.streamed) {
            std::string body = req.method == "HEAD" ? std::string() : rep.body;
            ok = send_response(fd, rep.status, rep.content_type, body, keep_alive, rep.extra_headers);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[server] %s %s -> %d%s (%.1f ms)\n", req.method.c_str(), req.path.c_str(),
                     rep.status, rep.streamed ? " sse" : "", ms);
        if (!ok || !keep_alive || rep.close_conn) break;
    }
}

int bind_listen(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    int rc = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_s.c_str(), &hints, &res);
    if (rc != 0) {
        std::fprintf(stderr, "[server] getaddrinfo(%s): %s\n", host.c_str(), gai_strerror(rc));
        return -1;
    }
    int fd = -1;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 128) == 0) break;
        std::fprintf(stderr, "[server] bind/listen failed: %s\n", std::strerror(errno));
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    return fd;
}

} // namespace

int run_http_server(InklingEngine& engine,
                    const InklingTokenizer& tokenizer,
                    const std::string& model_name,
                    int port,
                    const std::string& host,
                    DSparkDraft* draft,
                    int prefix_cache_slots,
                    InklingVision* vision,
                    const std::string& api_key,
                    const ImageFetchConfig& image_fetch) {
    int lfd = bind_listen(host, port);
    if (lfd < 0) {
        std::fprintf(stderr, "[server] could not listen on %s:%d\n", host.c_str(), port);
        return 1;
    }

    g_stop.store(false);
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART: poll() must return EINTR so shutdown is immediate
    struct sigaction old_int{}, old_term{}, old_pipe{};
    ::sigaction(SIGINT, &sa, &old_int);
    ::sigaction(SIGTERM, &sa, &old_term);
    struct sigaction ign{};
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    ::sigaction(SIGPIPE, &ign, &old_pipe);

    std::atomic<int> active_conns{0};
    ServerCtx ctx{
        vision,
        ServerMetrics{},
        VisionEmbedCache(&ctx.metrics),
        Generator(engine, tokenizer, draft, prefix_cache_slots, vision, &ctx.vision_cache, &ctx.metrics),
        nullptr,
        tokenizer,
        model_name,
        static_cast<long>(std::time(nullptr)),
        engine.kv_type(),
        api_key,
        &active_conns,
        image_fetch
    };
    if (engine.max_batch() > 1) {
        ctx.sched = std::make_unique<BatchScheduler>(
            engine, tokenizer, prefix_cache_slots, vision, &ctx.vision_cache, &ctx.metrics, draft);
    }

    std::mutex conn_mu;
    std::condition_variable conn_cv;
    int active = 0;

    std::fprintf(stderr,
                 "[server] %s listening on http://%s:%d (ctx=%d, max_batch=%d, kv_dtype=%s, vision=%s, auth=%s, "
                 "image_urls=%s)\n",
                 model_name.c_str(), host.c_str(), port, engine.max_context(), engine.max_batch(),
                 kv_cache_type_name(engine.kv_type()), vision ? "on" : "off", api_key.empty() ? "off" : "on",
                 vision && image_fetch.enabled ? "on" : "off");

    while (!g_stop.load()) {
        pollfd pfd{lfd, POLLIN, 0};
        int r = ::poll(&pfd, 1, 500);
        if (r < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "[server] poll: %s\n", std::strerror(errno));
            break;
        }
        if (r == 0) continue;
        int cfd = ::accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
            std::fprintf(stderr, "[server] accept: %s\n", std::strerror(errno));
            continue;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        bool full = false;
        {
            std::lock_guard<std::mutex> lk(conn_mu);
            full = active >= kMaxConnections;
            if (!full) {
                ++active;
                active_conns.store(active, std::memory_order_relaxed);
            }
        }
        if (full) {
            // Outside conn_mu (exiting workers decrement under it) and with a short send timeout: a client that
            // never reads may stall this accept loop for at most a second.
            timeval rej_to{1, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &rej_to, sizeof(rej_to));
            send_response(cfd, 503, "application/json", error_json("too many connections", "server_error"), false);
            ::close(cfd);
            continue;
        }
        timeval snd_to{30, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to));
        std::thread([&ctx, &conn_mu, &conn_cv, &active, &active_conns, cfd] {
            try {
                serve_connection(ctx, cfd);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[server] connection error: %s\n", e.what());
            }
            ::shutdown(cfd, SHUT_RDWR);
            ::close(cfd);
            std::lock_guard<std::mutex> lk(conn_mu);
            --active;
            active_conns.store(active, std::memory_order_relaxed);
            conn_cv.notify_all();
        }).detach();
    }

    std::fprintf(stderr, "[server] shutting down...\n");
    ::close(lfd);
    {
        // Workers hold references to ctx/engine; they observe g_stop within one poll tick or one
        // decode step, so this wait is short.
        std::unique_lock<std::mutex> lk(conn_mu);
        conn_cv.wait(lk, [&] { return active == 0; });
    }
    ::sigaction(SIGINT, &old_int, nullptr);
    ::sigaction(SIGTERM, &old_term, nullptr);
    ::sigaction(SIGPIPE, &old_pipe, nullptr);
    return 0;
}

} // namespace inkling
