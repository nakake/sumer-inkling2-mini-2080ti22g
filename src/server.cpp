#include "inkling/server.hpp"

#include "inkling/image_decode.hpp"
#include "inkling/json.hpp"
#include "inkling/logprobs.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/prefix_plan.hpp"
#include "inkling/server_auth.hpp"
#include "inkling/server_metrics.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <optional>
#include <poll.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace inkling {

namespace {

// Signal handlers may only touch lock-free atomics; everything else polls this flag.
std::atomic<bool> g_stop{false};

void on_stop_signal(int) { g_stop.store(true); }

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;
constexpr int kMaxConnections = 64;
constexpr int kIdleTimeoutMs = 30000;    // keep-alive wait for the first byte of the next request
constexpr int kHeaderTimeoutMs = 30000;  // whole header block, from its first byte (a slow drip cannot reset it)
constexpr int kBodyTimeoutMs = 120000;   // whole body, from the end of the headers
constexpr int kPollTickMs = 200;
constexpr int kDefaultMaxTokens = 4096;

// ---------------------------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------------------------

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    HttpHeaders headers; // names lower-cased
    std::string body;

    std::string header(const std::string& name) const {
        for (const auto& [k, v] : headers) {
            if (k == name) return v;
        }
        return "";
    }
};

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        ssize_t n = ::send(fd, data, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

enum class ReadResult { Ok, Closed, Timeout, Stopped, Error };

using Clock = std::chrono::steady_clock;

// poll() in short ticks so a blocked reader notices shutdown without SO_RCVTIMEO. The deadline is absolute: a
// caller looping over recv_more keeps one budget for the whole header block / body however slowly bytes arrive.
ReadResult recv_more(int fd, std::string& buf, Clock::time_point deadline) {
    while (true) {
        if (g_stop.load()) return ReadResult::Stopped;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) return ReadResult::Timeout;
        pollfd pfd{fd, POLLIN, 0};
        int r = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(left, kPollTickMs)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return ReadResult::Error;
        }
        if (r == 0) continue;
        char tmp[16384];
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            return ReadResult::Error;
        }
        if (n == 0) return ReadResult::Closed;
        buf.append(tmp, static_cast<size_t>(n));
        return ReadResult::Ok;
    }
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Unknown";
    }
}

const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, OpenAI-Organization, OpenAI-Project\r\n"
    "Access-Control-Max-Age: 86400\r\n";

bool send_response(int fd,
                   int code,
                   const std::string& content_type,
                   const std::string& body,
                   bool keep_alive,
                   const std::string& extra_headers = "") {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
       << kCorsHeaders
       << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
       << "Content-Length: " << body.size() << "\r\n";
    if (!content_type.empty()) os << "Content-Type: " << content_type << "\r\n";
    if (!extra_headers.empty()) os << extra_headers;
    os << "\r\n";
    std::string head = os.str();
    return send_all(fd, head) && send_all(fd, body);
}

std::string error_json(const std::string& message, const std::string& type = "invalid_request_error",
                       const std::string& param = "") {
    return "{\"error\":{\"message\":" + jstr(message) + ",\"type\":" + jstr(type) +
           ",\"param\":" + (param.empty() ? std::string("null") : jstr(param)) + ",\"code\":null}}";
}

// Server-Sent Events over chunked transfer encoding.
class SseWriter {
public:
    explicit SseWriter(int fd) : fd_(fd) {}

    bool begin(bool keep_alive) {
        std::string head = std::string("HTTP/1.1 200 OK\r\n") + kCorsHeaders +
                           "Content-Type: text/event-stream\r\n"
                           "Cache-Control: no-cache\r\n"
                           "X-Accel-Buffering: no\r\n"
                           "Connection: " + (keep_alive ? "keep-alive" : "close") + "\r\n"
                           "Transfer-Encoding: chunked\r\n\r\n";
        ok_ = send_all(fd_, head);
        return ok_;
    }
    bool event(const std::string& data) {
        if (!ok_) return false;
        std::string payload = "data: " + data + "\n\n";
        char sz[32];
        std::snprintf(sz, sizeof(sz), "%zx\r\n", payload.size());
        ok_ = send_all(fd_, std::string(sz) + payload + "\r\n");
        return ok_;
    }
    bool end() {
        if (!ok_) return false;
        event("[DONE]");
        ok_ = ok_ && send_all(fd_, "0\r\n\r\n");
        return ok_;
    }
    bool ok() const { return ok_; }

private:
    int fd_;
    bool ok_ = true;
};

// ---------------------------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------------------------

struct GenResult {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string finish_reason = "stop";
    int cached_tokens = 0;     // prompt prefix restored from a prefix checkpoint instead of prefilled
    double restore_ms = 0.0;
    double prefill_ms = 0.0;   // checkpoint restore + suffix prefill + first sample
    double decode_ms = 0.0;
    bool speculative = false;
    bool host_sampled = false; // TokenPolicy path (response_format grammar)
    DSparkStats spec;
};

enum class EmitAction { Continue, Stop, Abort };

// Checked by the handlers before an SSE stream starts (so a bad prompt is a plain HTTP 400) and again by the
// generators, which are the ones relying on it.
void validate_prompt(const std::vector<int32_t>& prompt, int ctx) {
    if (prompt.empty()) throw RequestError(400, "prompt is empty after tokenization");
    if (static_cast<int64_t>(prompt.size()) >= ctx) {
        throw RequestError(400, "prompt has " + std::to_string(prompt.size()) +
                                    " tokens, which exceeds the context window (" + std::to_string(ctx) + ")");
    }
}

struct PromptInput {
    std::vector<int32_t> tokens;
    std::vector<DecodedImage> images;
    std::vector<ImageSpanTag> image_tags; // sorted by offset, 1 per image
};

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

class VisionEmbedCache {
public:
    static constexpr size_t kMaxEntries = 8;
    static constexpr size_t kMaxBytes = 64ULL * 1024 * 1024;

    explicit VisionEmbedCache(ServerMetrics* metrics = nullptr) : metrics_(metrics) {}

    EncodedImage get_or_encode(InklingVision& vision, const DecodedImage& img) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->hash0 == img.hash0 && it->hash1 == img.hash1 && !it->embeds.empty()) {
                    entries_.splice(entries_.begin(), entries_, it);
                    if (metrics_) metrics_->record_vision_cache(true);
                    return entries_.front();
                }
            }
        }
        EncodedImage enc = vision.encode(img);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->hash0 == enc.hash0 && it->hash1 == enc.hash1) {
                    entries_.splice(entries_.begin(), entries_, it);
                    if (metrics_) metrics_->record_vision_cache(true);
                    return enc;
                }
            }
            if (metrics_) metrics_->record_vision_cache(false);
            entries_.push_front(enc);
            size_t total = 0;
            for (const auto& e : entries_) total += e.embeds.size() * sizeof(float);
            while (entries_.size() > 1 && (entries_.size() > kMaxEntries || total > kMaxBytes)) {
                total -= entries_.back().embeds.size() * sizeof(float);
                entries_.pop_back();
            }
            if (metrics_) metrics_->set_vision_cache_usage(entries_.size(), total);
        }
        return enc;
    }

private:
    ServerMetrics* metrics_ = nullptr;
    std::mutex mu_;
    std::list<EncodedImage> entries_;
};

// The request's TokenPolicy as DSpark's row processor: pick() is the plain decode loop's own step below.
class PolicyRows final : public SpecRowPolicy {
public:
    explicit PolicyRows(const GenParams& gp) : gp_(gp) {}
    int32_t pick(std::vector<float>& row, int32_t gpu_tok, uint64_t seed) override {
        return gp_.policy->try_accept(gpu_tok) ? gpu_tok : gp_.policy->sample(row, gp_, seed);
    }
    const std::vector<int32_t>* prepare(float* row, int n_vocab) override { return gp_.policy->prepare_row(row, n_vocab); }
    void commit(int32_t t) override { gp_.policy->record(t); }

private:
    const GenParams& gp_;
};

class Generator {
public:
    Generator(InklingEngine& engine, const InklingTokenizer& tok, DSparkDraft* draft, int prefix_slots,
              InklingVision* vision = nullptr, VisionEmbedCache* vcache = nullptr, ServerMetrics* metrics = nullptr)
        : engine_(engine), tok_(tok), draft_(draft), prefix_slots_(std::max(0, prefix_slots)),
          vision_(vision), vcache_(vcache), metrics_(metrics) {}

    int prefix_slots() const { return prefix_slots_; }
    int max_context() const { return engine_.max_context(); }

    std::mutex& mutex() { return mu_; }
    bool busy() const { return busy_.load(); }
    bool speculative() const { return draft_ != nullptr; }

    // Caller must hold mutex(). The engine is reset before and after so no KV/conv state leaks
    // between requests even when generation throws or the client disconnects; prompt prefixes are reused only
    // through host checkpoints, which hold the exact state of a prefill at some prompt position.
    GenResult run(const PromptInput& pi, const GenParams& gp,
                  const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit) {
        struct BusyGuard {
            Generator& g;
            // snap_pos >= 0: snapshot the conv state (and the draft's extra feature) when a chunk ends there
            BusyGuard(Generator& gen, int snap_pos, std::vector<float>* extra) : g(gen) {
                g.busy_.store(true);
                g.engine_.reset();
                DSparkDraft* d = g.draft_;
                g.engine_.set_chunk_callback([&eng = g.engine_, d, snap_pos, extra](int pos0, int n) {
                    // prefill chunks feed the draft's context K/V while their target features are resident
                    if (d) d->inject(pos0, 0, n);
                    if (pos0 + n == snap_pos) {
                        eng.snapshot_conv();
                        if (d) *extra = d->extra_feature();
                    }
                });
            }
            ~BusyGuard() {
                try {
                    g.engine_.set_chunk_callback(nullptr);
                    g.engine_.reset();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[server] engine reset failed: %s\n", e.what());
                }
                g.busy_.store(false);
            }
        };

        const auto& prompt = pi.tokens;
        GenResult res;
        res.prompt_tokens = static_cast<int>(prompt.size());
        res.host_sampled = gp.policy != nullptr;
        const int ctx = engine_.max_context();
        validate_prompt(prompt, ctx);
        const int room = ctx - res.prompt_tokens;
        int max_new = gp.max_tokens < 0 ? std::min(room, kDefaultMaxTokens) : std::min(room, gp.max_tokens);
        if (max_new <= 0) {
            res.finish_reason = "length";
            return res;
        }

        // Checkpoints sit at any prompt position (prefix_plan.hpp). A restore or a split moves the following
        // chunk boundaries off the cold prefill's, which changes the prefill batch shapes: a cached request
        // computes bit for bit what a prefill split at the same position does, and the cold prefill only to
        // rounding (no closer than two chunk sizes agree with each other; see test_kernels (p2)).
        const int L = static_cast<int>(prompt.size());
        const PrefixCheckpoint* cp = prefix_slots_ > 0 ? find_prefix(pi) : nullptr;
        if (prefix_slots_ > 0 && metrics_) metrics_->record_prefix_cache(cp != nullptr);
        const int restored = cp ? static_cast<int>(cp->tokens.size()) : 0;
        std::vector<int> targets;
        if (prefix_slots_ > 0) {
            targets = plan_prefix_checkpoints(L, restored, recent_prompts_.longest_match(pi.tokens, pi.image_tags),
                                              kMinCheckpointTokens, pi.image_tags,
                                              [&](int n) { return has_checkpoint(pi, n); });
            limit_checkpoints_to_slots(targets, prefix_slots_);
            recent_prompts_.record(pi.tokens, pi.image_tags);
        }
        const int split_k = !targets.empty() && targets.front() < L ? targets.front() : 0;
        const bool keep_full = !targets.empty() && targets.back() == L;
        std::vector<float> draft_extra;
        BusyGuard guard(*this, keep_full ? L : -1, &draft_extra);
        SamplerParams sp;
        sp.temperature = gp.temperature;
        sp.top_k = gp.top_k;
        sp.top_p = gp.top_p;
        sp.min_p = gp.min_p;
        // A TokenPolicy (grammar) applies the penalties on the host row itself.
        const bool has_gpu_pen = !gp.policy && (gp.presence_penalty != 0.0f || gp.frequency_penalty != 0.0f);
        sp.presence_penalty = has_gpu_pen ? gp.presence_penalty : 0.0f;
        sp.frequency_penalty = has_gpu_pen ? gp.frequency_penalty : 0.0f;

        auto t0 = std::chrono::steady_clock::now();
        if (cp) {
            engine_.restore_checkpoint(*cp);
            if (draft_) draft_->restore_context(restored, cp->draft);
            res.cached_tokens = restored;
            res.restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<EncodedImage> encs(pi.images.size());
        if (!pi.images.empty()) {
            if (!vision_) throw RequestError(400, "vision encoder is not loaded");
            for (size_t i = 0; i < pi.images.size(); ++i) {
                if (pi.image_tags[i].offset + pi.image_tags[i].n_tokens > res.cached_tokens) {
                    encs[i] = vcache_ ? vcache_->get_or_encode(*vision_, pi.images[i]) : vision_->encode(pi.images[i]);
                }
            }
        }
        const auto prefill_range = [&](int a, int b, std::vector<float>* last_logits) {
            const std::vector<int32_t> part(prompt.begin() + a, prompt.begin() + b);
            const auto ovs = pi.images.empty() ? std::vector<EmbedOverride>{}
                                               : build_range_overrides(a, b, pi.image_tags, encs);
            if (ovs.empty()) {
                engine_.prefill(part, last_logits);
            } else {
                engine_.prefill_multimodal(part, ovs, last_logits);
            }
        };
        std::vector<float> logits;
        if (split_k > 0) {
            // The shared prefix is checkpointed on the way (engine and draft both sit exactly at split_k), at the
            // cost of one extra prefill forward on this request's time to first token.
            prefill_range(res.cached_tokens, split_k, nullptr);
            try_store_checkpoint(std::vector<int32_t>(prompt.begin(), prompt.begin() + split_k),
                                 tags_before(pi.image_tags, split_k), nullptr, false);
            prefill_range(split_k, L, &logits);
        } else {
            prefill_range(res.cached_tokens, L, &logits);
        }
        int32_t tok = gp.policy ? gp.policy->sample(logits, gp, gp.seed) : sample_host(logits, gp, gp.seed);
        std::optional<TokenLogprob> cur_lp;
        if (gp.logprobs) cur_lp = compute_token_logprob(logits, tok, gp.top_logprobs);
        auto t1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Store the full-prompt checkpoint at the end of the request (off the time-to-first-token path) unless
        // decoding could overwrite the kept SWA K/V by then. Either way the conv state is BusyGuard's snapshot at L.
        const std::vector<int32_t>& cp_tokens = prompt;
        const std::vector<ImageSpanTag>& cp_tags = pi.image_tags;
        const bool defer = keep_full && engine_.kept_kv_intact(L, L + max_new + InklingEngine::kMaxVerify);
        if (keep_full && !defer) try_store_checkpoint(cp_tokens, cp_tags, &draft_extra, true);
        struct DeferredCapture {
            Generator& g;
            const std::vector<int32_t>& tokens;
            const std::vector<ImageSpanTag>& tags;
            const std::vector<float>& extra;
            bool armed;
            // Unwinding (a failed decode step) leaves the engine state suspect: never checkpoint it then.
            int uncaught;
            ~DeferredCapture() {
                if (armed && std::uncaught_exceptions() <= uncaught) g.try_store_checkpoint(tokens, tags, &extra, true);
            }
        } deferred{*this, cp_tokens, cp_tags, draft_extra, defer, std::uncaught_exceptions()};

        res.finish_reason = "length";
        // Policy, logprobs and penalty requests run speculatively too: their verify rows are processed on the host
        // exactly as this loop processes its decode rows (dspark.hpp SpecOptions).
        if (draft_) {
            res.speculative = true;
            sp.seed = gp.seed;
            PolicyRows policy_rows(gp);
            SpecOptions so;
            so.policy = gp.policy ? &policy_rows : nullptr;
            so.is_special = [this](int32_t t) { return tok_.is_special(t); };
            so.top_logprobs = gp.logprobs ? gp.top_logprobs : -1;
            so.first_lp = cur_lp ? &*cur_lp : nullptr;
            // speculative_generate stops when this returns false; finish_reason records why
            res.spec = speculative_generate(engine_, *draft_, tok, max_new, sp, so, [&](int32_t t, const TokenLogprob* lp) {
                if (g_stop.load()) {
                    res.finish_reason = "abort";
                    return false;
                }
                if (t == tok_.eos_id() || t == tok_.eot_id()) {
                    res.finish_reason = "stop";
                    return false;
                }
                ++res.completion_tokens;
                EmitAction act = emit(t, lp);
                if (act == EmitAction::Stop) {
                    res.finish_reason = "stop";
                    return false;
                }
                if (act == EmitAction::Abort) {
                    res.finish_reason = "abort";
                    return false;
                }
                return true;
            });
            res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            return res;
        }
        for (int step = 0; step < max_new; ++step) {
            if (g_stop.load()) {
                res.finish_reason = "abort";
                break;
            }
            if (tok == tok_.eos_id() || tok == tok_.eot_id()) {
                res.finish_reason = "stop";
                break;
            }
            ++res.completion_tokens;
            EmitAction act = emit(tok, cur_lp ? &*cur_lp : nullptr);
            if (act == EmitAction::Stop) {
                res.finish_reason = "stop";
                break;
            }
            if (act == EmitAction::Abort) {
                res.finish_reason = "abort";
                break;
            }
            if (step + 1 == max_new) break;
            // The step that consumes tok penalizes it, as TokenPolicy::sample does after accept(tok).
            if (has_gpu_pen && !tok_.is_special(tok)) engine_.record_penalty_token(0, tok);
            // Same per-step seed schedule as the CLI so a given seed reproduces across front-ends.
            sp.seed = gp.seed + static_cast<uint64_t>(step) * 1315423911ULL;
            const bool need_logits = (gp.policy != nullptr) || gp.logprobs;
            if (need_logits) {
                // Same sampler (and CUDA Graph) as an unconstrained request; the host row feeds policy/logprobs.
                const int32_t g = engine_.decode_step(tok, sp, &step_logits_);
                tok = gp.policy
                          ? (gp.policy->try_accept(g) ? g : gp.policy->sample(step_logits_, gp, sp.seed))
                          : g;
                if (gp.logprobs) cur_lp = compute_token_logprob(step_logits_, tok, gp.top_logprobs);
                else cur_lp.reset();
            } else {
                tok = engine_.decode_step(tok, sp, nullptr);
                cur_lp.reset();
            }
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        return res;
    }

private:
    static constexpr int kMinCheckpointTokens = 16;
    // Host RAM bound across all checkpoints (a 16k-token checkpoint is ~0.7 GB: full layers keep every position).
    static constexpr size_t kMaxCheckpointBytes = size_t(3) << 30;

    // Longest checkpoint that is a strict prefix of the prompt (at least one token is always prefilled, which
    // yields the first-token logits). Moves it to the front (most recently used).
    const PrefixCheckpoint* find_prefix(const PromptInput& pi) {
        const auto& prompt = pi.tokens;
        auto best = prefix_cache_.end();
        for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
            const auto& t = it->tokens;
            if (t.size() < prompt.size() && (best == prefix_cache_.end() || t.size() > best->tokens.size()) &&
                std::equal(t.begin(), t.end(), prompt.begin()) &&
                prefix_tags_match(it->image_tags, static_cast<int>(t.size()), pi.image_tags)) {
                best = it;
            }
        }
        if (best == prefix_cache_.end()) return nullptr;
        prefix_cache_.splice(prefix_cache_.begin(), prefix_cache_, best);
        return &prefix_cache_.front();
    }

    bool has_checkpoint(const PromptInput& pi, int n) const {
        const auto& prompt = pi.tokens;
        for (const auto& c : prefix_cache_) {
            if (static_cast<int>(c.tokens.size()) == n &&
                std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin()) &&
                prefix_tags_match(c.image_tags, n, pi.image_tags)) {
                return true;
            }
        }
        return false;
    }

    static std::vector<ImageSpanTag> tags_before(const std::vector<ImageSpanTag>& tags, int n) {
        std::vector<ImageSpanTag> out;
        for (const auto& t : tags) {
            if (t.offset < n) out.push_back(t);
        }
        return out;
    }

    // A failed checkpoint (e.g. no pinned host memory left) only costs the reuse, never the request.
    void try_store_checkpoint(const std::vector<int32_t>& tokens,
                              const std::vector<ImageSpanTag>& tags,
                              const std::vector<float>* draft_extra, bool from_snapshot) noexcept {
        try {
            store_checkpoint(tokens, tags, draft_extra, from_snapshot);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[server] prefix checkpoint failed: %s\n", e.what());
        }
    }

    // tokens: a prompt prefix. from_snapshot: the engine has moved past it and the conv state (and draft_extra)
    // were snapshotted when this request's prefill reached it; otherwise the engine and draft sit exactly there.
    void store_checkpoint(const std::vector<int32_t>& tokens,
                          const std::vector<ImageSpanTag>& tags,
                          const std::vector<float>* draft_extra, bool from_snapshot) {
        const auto t0 = std::chrono::steady_clock::now();
        PrefixCheckpoint cp;
        engine_.capture_checkpoint(tokens, cp, from_snapshot);
        cp.image_tags = tags_before(tags, static_cast<int>(tokens.size()));
        if (draft_) draft_->capture_context(static_cast<int>(tokens.size()), cp.draft, from_snapshot ? draft_extra : nullptr);
        std::fprintf(stderr, "[server] prefix checkpoint: %zu tokens, %.1f MB in %.1f ms\n", tokens.size(),
                     static_cast<double>(cp.bytes()) / (1 << 20),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        prefix_cache_.push_front(std::move(cp));
        size_t total = 0;
        for (const auto& c : prefix_cache_) total += c.bytes();
        while (prefix_cache_.size() > 1 &&
               (prefix_cache_.size() > static_cast<size_t>(prefix_slots_) || total > kMaxCheckpointBytes)) {
            total -= prefix_cache_.back().bytes();
            prefix_cache_.pop_back();
        }
        if (metrics_) metrics_->set_prefix_cache_usage(prefix_cache_.size(), total);
    }

    InklingEngine& engine_;
    const InklingTokenizer& tok_;
    DSparkDraft* draft_ = nullptr;
    int prefix_slots_ = 0;
    InklingVision* vision_ = nullptr;
    VisionEmbedCache* vcache_ = nullptr;
    ServerMetrics* metrics_ = nullptr;
    std::list<PrefixCheckpoint> prefix_cache_;  // most recently used first
    RecentPrompts recent_prompts_;              // shared-prefix detection for checkpoint placement
    std::vector<float> step_logits_;           // host logits row of TokenPolicy requests
    std::mutex mu_;
    std::atomic<bool> busy_{false};
};

// ---------------------------------------------------------------------------------------------
// Continuous batching (engine.max_batch() > 1)
// ---------------------------------------------------------------------------------------------

// Host checkpoints of prompt prefixes for the batch scheduler (same policy as Generator's cache: longest strict
// prefix wins, LRU order, slot count and byte bound), plus the recent prompts that place them. Only the GPU worker
// thread touches it.
class SlotPrefixCache {
public:
    explicit SlotPrefixCache(int slots, ServerMetrics* metrics = nullptr)
        : slots_(std::max(0, slots)), metrics_(metrics) {}
    int slots() const { return slots_; }
    size_t size() const { return entries_.size(); }

    const PrefixCheckpoint* find(const PromptInput& pi) {
        if (slots_ <= 0) return nullptr;
        const auto& prompt = pi.tokens;
        auto best = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& t = it->tokens;
            if (t.size() < prompt.size() && (best == entries_.end() || t.size() > best->tokens.size()) &&
                std::equal(t.begin(), t.end(), prompt.begin()) &&
                prefix_tags_match(it->image_tags, static_cast<int>(t.size()), pi.image_tags)) {
                best = it;
            }
        }
        if (metrics_) metrics_->record_prefix_cache(best != entries_.end());
        if (best == entries_.end()) return nullptr;
        entries_.splice(entries_.begin(), entries_, best);
        return &entries_.front();
    }

    bool has(const PromptInput& pi, int n) const {
        const auto& prompt = pi.tokens;
        for (const auto& c : entries_) {
            if (static_cast<int>(c.tokens.size()) == n &&
                std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin()) &&
                prefix_tags_match(c.image_tags, n, pi.image_tags)) {
                return true;
            }
        }
        return false;
    }

    void store(PrefixCheckpoint&& cp) {
        entries_.push_front(std::move(cp));
        size_t total = 0;
        for (const auto& c : entries_) total += c.bytes();
        while (entries_.size() > 1 && (entries_.size() > static_cast<size_t>(slots_) || total > kMaxBytes)) {
            total -= entries_.back().bytes();
            entries_.pop_back();
        }
        if (metrics_) metrics_->set_prefix_cache_usage(entries_.size(), total);
    }

    int longest_recent_match(const PromptInput& pi) const { return recent_.longest_match(pi.tokens, pi.image_tags); }
    void record_recent(const PromptInput& pi) { recent_.record(pi.tokens, pi.image_tags); }

private:
    static constexpr size_t kMaxBytes = size_t(3) << 30;
    int slots_;
    ServerMetrics* metrics_ = nullptr;
    std::list<PrefixCheckpoint> entries_;
    RecentPrompts recent_;
};

// One GPU worker thread owns the engine. Each step it admits queued requests into free slots (restoring a prefix
// checkpoint when one matches), prefills one chunk of one admitted request, then decodes every decoding slot in a
// single decode_batch. Tokens travel to the request's connection thread through a per-request queue, so socket
// writes never block the GPU loop; a client that stops reading or disconnects cancels its request, and the slot
// is released on the next step. Prefill chunks are those of a single-sequence prefill of the same request (ending
// at each checkpoint it takes) and every decode row computes exactly what decode_step would, so a request's tokens
// do not depend on its neighbours.
class BatchScheduler {
public:
    // draft: one DSpark draft shared by all slots. Its context follows one slot at a time (draft_slot_); while that
    // request is the only one decoding (nothing queued or prefilling), it decodes speculatively.
    BatchScheduler(InklingEngine& engine, const InklingTokenizer& tok, int prefix_slots,
                   InklingVision* vision = nullptr, VisionEmbedCache* vcache = nullptr,
                   ServerMetrics* metrics = nullptr, DSparkDraft* draft = nullptr)
        : engine_(engine), tok_(tok), cache_(prefix_slots, metrics), vision_(vision), vcache_(vcache),
          metrics_(metrics), draft_(draft), paged_(engine.is_paged_kv()), slot_free_(engine.max_batch(), true),
          slot_held_(engine.max_batch(), false) {
        if (draft_ && !engine.can_verify()) {
            std::fprintf(stderr, "[server] engine built without enable_speculative: draft model unused\n");
            draft_ = nullptr;
        }
        if (paged_) paged_stats_ = engine.paged_kv_stats();
        worker_ = std::thread([this] { loop(); });
    }
    ~BatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    int max_batch() const { return engine_.max_batch(); }
    int active_slots() const { return active_count_.load(); }
    int queued() const { return queued_count_.load(); }
    int prefix_slots() const { return cache_.slots(); }
    bool paged() const { return paged_; }
    bool speculative() const { return draft_ != nullptr; }
    PagedKVStats paged_stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        return paged_stats_;
    }

    GenResult run(const PromptInput& pi, const GenParams& gp,
                  const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit) {
        const auto& prompt = pi.tokens;
        GenResult res;
        res.prompt_tokens = static_cast<int>(prompt.size());
        res.host_sampled = gp.policy != nullptr;
        const int ctx = engine_.max_context();
        validate_prompt(prompt, ctx);
        const int room = ctx - res.prompt_tokens;
        const int max_new = gp.max_tokens < 0 ? std::min(room, kDefaultMaxTokens) : std::min(room, gp.max_tokens);
        if (max_new <= 0) {
            res.finish_reason = "length";
            return res;
        }
        auto job = std::make_shared<Job>();
        job->pi = pi;
        job->gp = gp;
        job->max_new = max_new;
        job->t_submit = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.push_back(job);
            queued_count_.store(static_cast<int>(pending_.size()));
        }
        cv_.notify_all();

        std::string finish;
        std::chrono::steady_clock::time_point t_first_seen{};
        while (true) {
            std::deque<Job::Emitted> got;
            bool done = false;
            {
                std::unique_lock<std::mutex> lk(job->mu);
                job->cv.wait(lk, [&] { return !job->q.empty() || job->done; });
                got.swap(job->q);
                done = job->done;
            }
            if (!got.empty() && res.completion_tokens == 0) t_first_seen = std::chrono::steady_clock::now();
            for (const auto& item : got) {
                ++res.completion_tokens;
                const EmitAction act = emit(item.id, item.lp ? &*item.lp : nullptr);
                if (act != EmitAction::Continue) {
                    finish = act == EmitAction::Stop ? "stop" : "abort";
                    break;
                }
            }
            if (!finish.empty()) {
                job->cancel.store(true);
                cv_.notify_all();
                break;
            }
            if (done) break;
        }
        std::lock_guard<std::mutex> lk(job->mu);
        if (!job->error.empty() && finish.empty()) throw std::runtime_error(job->error);
        res.finish_reason = finish.empty() ? job->finish : finish;
        res.speculative = draft_ != nullptr;
        res.spec = job->spec_stats;
        res.cached_tokens = job->cached;
        res.restore_ms = job->restore_ms;
        res.prefill_ms = job->prefill_ms;
        res.decode_ms = job->done || res.completion_tokens == 0
                            ? job->decode_ms
                            : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_first_seen).count();
        return res;
    }

private:
    struct Job {
        struct Emitted {
            int32_t id = 0;
            std::optional<TokenLogprob> lp;
        };
        PromptInput pi;
        std::vector<EncodedImage> encoded_images; // populated on GPU worker at admit() if needed
        GenParams gp;
        int max_new = 0;
        // worker thread only
        int slot = -1;
        int prefilled = 0;
        int emitted = 0;
        int32_t next = 0;
        bool decoding = false;
        std::vector<int> keep_lens; // prompt prefixes to checkpoint once prefilled, increasing
        // With a draft: speculative state (adaptive gate, RNG, penalty counts), used while the job decodes alone.
        std::unique_ptr<PolicyRows> policy_rows;
        std::unique_ptr<SpecSession> spec;
        std::chrono::steady_clock::time_point t_submit, t_admit, t_first;
        // shared with the connection thread (mu)
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Emitted> q;
        bool done = false;
        std::string finish = "length";
        std::string error;
        int cached = 0;
        double restore_ms = 0.0, prefill_ms = 0.0, decode_ms = 0.0;
        DSparkStats spec_stats;
        std::atomic<bool> cancel{false};
    };
    using JobPtr = std::shared_ptr<Job>;
    static constexpr int kMinCheckpointTokens = 16;
    static constexpr uint64_t kSeedStride = 1315423911ULL; // same per-step seed schedule as Generator / CLI

    void push_token(Job& j, int32_t t, std::optional<TokenLogprob> lp) {
        {
            std::lock_guard<std::mutex> lk(j.mu);
            j.q.push_back({t, std::move(lp)});
        }
        j.cv.notify_one();
    }

    void finish(const JobPtr& j, const std::string& reason, const std::string& error = "") {
        const auto now = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(j->mu);
            j->done = true;
            j->finish = reason;
            j->error = error;
            if (j->decoding || j->emitted > 0) j->decode_ms = std::chrono::duration<double, std::milli>(now - j->t_first).count();
            if (j->spec) j->spec_stats = j->spec->stats();
        }
        j->cv.notify_one();
        if (j->slot >= 0 && j->slot == draft_slot_) drop_draft();
        if (j->slot >= 0) slot_free_[j->slot] = true;
        j->slot = -1;
        j->decoding = false;
    }

    // Generator's emission rule: EOS/EOT ends the request, otherwise the token is delivered and the request either
    // reaches max_new or feeds the token back into the next decode step.
    // Penalty-only requests (no TokenPolicy) count their generated tokens on the GPU; admit's reset_slot clears them.
    void record_gpu_penalty(const JobPtr& j, int32_t t) {
        if (j->gp.policy || (j->gp.presence_penalty == 0.0f && j->gp.frequency_penalty == 0.0f)) return;
        if (t == tok_.eos_id() || t == tok_.eot_id() || tok_.is_special(t)) return;
        // The speculative session keeps host counts next to the engine's, for its verify rows.
        if (j->spec) j->spec->commit(t);
        else engine_.record_penalty_token(j->slot, t);
    }

    // The draft cache keeps the rows it was given after its slot lets go (drafting writes only rows at or past its
    // anchor), so draft_hist_ (the tokens of those rows) lets a request whose restored prefix matches pick it up.
    void drop_draft() {
        draft_slot_ = -1;
        draft_pos_ = 0;
    }
    void note_draft(int pos, const int32_t* toks, int n, bool images) {
        draft_hist_.resize(std::min(static_cast<size_t>(pos), draft_hist_.size()));
        if (draft_hist_.size() != static_cast<size_t>(pos)) return; // a gap: the rows before pos are unknown
        if (pos == 0) draft_hist_images_ = false;
        draft_hist_images_ = draft_hist_images_ || images;
        draft_hist_.insert(draft_hist_.end(), toks, toks + n);
    }
    // A job at its first prefill chunk can take over the draft if the draft's rows cover its restored prefix.
    bool draft_covers(const Job& j) const {
        if (j.prefilled == 0) return true;
        if (draft_hist_images_ || static_cast<size_t>(j.prefilled) > draft_hist_.size()) return false;
        for (const ImageSpanTag& t : j.pi.image_tags) {
            if (t.offset < j.prefilled) return false;
        }
        return std::equal(draft_hist_.begin(), draft_hist_.begin() + j.prefilled, j.pi.tokens.begin());
    }

    void on_token(const JobPtr& j, int32_t t, std::optional<TokenLogprob> lp) {
        if (t == tok_.eos_id() || t == tok_.eot_id()) {
            finish(j, "stop");
            return;
        }
        push_token(*j, t, std::move(lp));
        ++j->emitted;
        if (j->emitted >= j->max_new) {
            finish(j, "length");
            return;
        }
        j->next = t;
        j->decoding = true;
    }

    void admit(const JobPtr& j) {
        j->t_admit = std::chrono::steady_clock::now();
        if (j->slot == draft_slot_) drop_draft();
        engine_.reset_slot(j->slot);
        if (draft_) {
            SamplerParams sp;
            sp.temperature = j->gp.temperature;
            sp.top_k = j->gp.top_k;
            sp.top_p = j->gp.top_p;
            sp.min_p = j->gp.min_p;
            sp.seed = j->gp.seed;
            sp.presence_penalty = j->gp.presence_penalty;
            sp.frequency_penalty = j->gp.frequency_penalty;
            SpecOptions so;
            if (j->gp.policy) {
                j->policy_rows = std::make_unique<PolicyRows>(j->gp);
                so.policy = j->policy_rows.get();
            }
            so.is_special = [this](int32_t t) { return tok_.is_special(t); };
            so.top_logprobs = j->gp.logprobs ? j->gp.top_logprobs : -1;
            j->spec = std::make_unique<SpecSession>(engine_, *draft_, j->slot, sp, so);
        }
        if (paged_) {
            slot_held_[j->slot] = true;
            if (cache_.slots() > 0) {
                // GPU-resident prefix: the matched blocks are mapped into the slot, only the short-conv state moves.
                const auto t0 = std::chrono::steady_clock::now();
                const int L = engine_.paged_restore_prefix(j->slot, j->pi.tokens, j->pi.image_tags);
                if (metrics_) metrics_->record_prefix_cache(L > 0);
                if (L > 0) {
                    std::lock_guard<std::mutex> lk(j->mu);
                    j->cached = L;
                    j->restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
            }
        } else if (const PrefixCheckpoint* cp = cache_.find(j->pi)) {
            const auto t0 = std::chrono::steady_clock::now();
            engine_.restore_checkpoint_slot(j->slot, *cp);
            std::lock_guard<std::mutex> lk(j->mu);
            j->cached = static_cast<int>(cp->tokens.size());
            j->restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        j->prefilled = j->cached;
        if (cache_.slots() > 0) {
            j->keep_lens = plan_prefix_checkpoints(static_cast<int>(j->pi.tokens.size()), j->cached,
                                                   cache_.longest_recent_match(j->pi), kMinCheckpointTokens,
                                                   j->pi.image_tags, [&](int n) { return has_prefix(j->pi, n); });
            limit_checkpoints_to_slots(j->keep_lens, cache_.slots());
            cache_.record_recent(j->pi);
        }
        if (!j->pi.images.empty()) {
            if (!vision_) throw std::runtime_error("vision encoder is not loaded");
            j->encoded_images.resize(j->pi.images.size());
            for (size_t i = 0; i < j->pi.images.size(); ++i) {
                if (j->pi.image_tags[i].offset + j->pi.image_tags[i].n_tokens > j->cached) {
                    j->encoded_images[i] = vcache_ ? vcache_->get_or_encode(*vision_, j->pi.images[i])
                                                   : vision_->encode(j->pi.images[i]);
                }
            }
        }
    }

    // One packed forward over the admitted requests still prefilling, oldest first, up to max_tokens (at most one
    // prefill chunk) in total; returns the tokens prefilled (0: none pending).
    int prefill_step(int max_tokens) {
        struct Seg {
            JobPtr j;
            int slot = 0;
            int n = 0;
            bool is_end = false;
        };
        std::vector<Seg> picked;
        std::vector<std::vector<EmbedOverride>> ovs;
        ovs.reserve(active_.size()); // PrefillSegment::overrides points into it
        std::vector<PrefillSegment> segs;
        int budget = std::min(max_tokens, engine_.prefill_chunk());
        PagedBlockNeed paged_need;
        for (const JobPtr& j : active_) {
            if (budget <= 0) break;
            if (j->decoding || j->slot < 0) continue;
            const auto& prompt = j->pi.tokens;
            const int L = static_cast<int>(prompt.size());
            // chunks end at every planned checkpoint, where the slot then holds exactly that prefix's state
            const int next_cap = j->keep_lens.empty() ? L : j->keep_lens.front();
            const int n = std::min(budget, next_cap - j->prefilled);
            if (n <= 0) continue;
            if (paged_) {
                // Admission reserved the prompt's blocks, but decoders may have grown past their reservations:
                // oldest first, stop at the first chunk that does not fit (it waits for blocks to come back).
                PagedBlockNeed with = paged_need;
                with += engine_.paged_need_to_reach(j->slot, j->prefilled + n);
                if (!engine_.paged_can_allocate(with)) {
                    paged_prefill_blocked_ = true;
                    break;
                }
                paged_need = with;
            }
            const bool is_end = j->prefilled + n == L;
            ovs.emplace_back();
            if (!j->pi.image_tags.empty()) {
                ovs.back() = build_range_overrides(j->prefilled, j->prefilled + n, j->pi.image_tags, j->encoded_images);
            }
            PrefillSegment sg;
            sg.slot = j->slot;
            sg.tokens = prompt.data() + j->prefilled;
            sg.n_tokens = n;
            sg.want_last_logits = is_end;
            sg.overrides = ovs.back().empty() ? nullptr : &ovs.back();
            segs.push_back(sg);
            picked.push_back({j, j->slot, n, is_end});
            budget -= n;
        }
        if (segs.empty()) return 0;
        // The draft context follows one slot from its first prompt token: the slot that holds it, else a fresh
        // prompt when no slot holds it (or nothing else runs). Its features are the rows of this forward.
        int draft_seg = -1, draft_row = 0;
        if (draft_) {
            int row = 0;
            for (size_t i = 0; i < picked.size(); ++i) {
                const Job& j = *picked[i].j;
                const bool holds = j.slot == draft_slot_ && j.prefilled == draft_pos_;
                const bool first_chunk = j.prefilled == j.cached;
                const bool claims = first_chunk && (draft_slot_ < 0 || active_.size() == 1) && draft_covers(j);
                if (draft_seg < 0 && (holds || claims)) {
                    draft_seg = static_cast<int>(i);
                    draft_row = row;
                }
                row += picked[i].n;
            }
            if (draft_seg >= 0) {
                draft_slot_ = picked[draft_seg].slot;
                draft_pos_ = picked[draft_seg].j->prefilled;
            } else if (std::any_of(picked.begin(), picked.end(), [&](const Seg& sg) { return sg.slot == draft_slot_; })) {
                drop_draft();
            }
        }
        std::vector<std::vector<float>> logits;
        if (segs.size() == 1) {
            logits.resize(1);
            engine_.prefill_slot_chunk(segs[0].slot, segs[0].tokens, segs[0].n_tokens,
                                       segs[0].want_last_logits ? &logits[0] : nullptr, segs[0].overrides);
        } else {
            engine_.prefill_slots_packed(segs, &logits);
        }
        if (draft_seg >= 0) {
            const Job& j = *picked[draft_seg].j;
            const int n = picked[draft_seg].n;
            draft_->inject(draft_pos_, draft_row, n);
            note_draft(draft_pos_, j.pi.tokens.data() + draft_pos_, n, !j.pi.image_tags.empty());
            draft_pos_ += n;
        }
        int packed_tokens = 0;
        // Every finished prompt's first token goes out before any checkpoint's device-to-host copy, so one job's
        // capture does not delay the next job's first token.
        for (size_t i = 0; i < picked.size(); ++i) {
            const JobPtr& j = picked[i].j;
            j->prefilled += picked[i].n;
            packed_tokens += picked[i].n;
            if (picked[i].is_end) {
                std::vector<float>& lg = logits[i];
                const int32_t t = j->gp.policy ? j->gp.policy->sample(lg, j->gp, j->gp.seed) : sample_host(lg, j->gp, j->gp.seed);
                record_gpu_penalty(j, t);
                std::optional<TokenLogprob> lp;
                if (j->gp.logprobs) lp = compute_token_logprob(lg, t, j->gp.top_logprobs);
                j->t_first = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(j->mu);
                    j->prefill_ms = std::chrono::duration<double, std::milli>(j->t_first - j->t_admit).count();
                }
                on_token(j, t, std::move(lp));
            }
        }
        for (const Seg& sg : picked) {
            const JobPtr& j = sg.j;
            // on_token may have finished the job (EOS, max_new == 1) and cleared j->slot; the slot is not reused
            // before the next loop() iteration admits, so the checkpoint can still read sg.slot
            if (!j->keep_lens.empty() && j->prefilled == j->keep_lens.front()) {
                const int target = j->keep_lens.front();
                j->keep_lens.erase(j->keep_lens.begin());
                if (has_prefix(j->pi, target)) continue;
                // A finished prompt's slot stays at target until the next decode step, so its checkpoint waits for
                // the other prefill passes of this step (their first tokens go out first); a mid-prompt one is
                // taken before the job's next chunk moves the slot.
                if (sg.is_end) deferred_captures_.push_back({j, sg.slot, target});
                else capture_prefix(*j, sg.slot, target);
            }
        }
        return packed_tokens;
    }

    void flush_deferred_captures() {
        for (const DeferredCapture& c : deferred_captures_) {
            if (!has_prefix(c.j->pi, c.target)) capture_prefix(*c.j, c.slot, c.target);
        }
        deferred_captures_.clear();
    }

    // The slot sits exactly at position target (no decode step has run on it yet).
    void capture_prefix(const Job& j, int slot, int target) {
        if (paged_) {
            // Zero-copy: the entry references the slot's blocks; only the short-conv state is snapshotted.
            try {
                const auto t0 = std::chrono::steady_clock::now();
                if (engine_.paged_register_prefix(slot, j.pi.tokens, target, j.pi.image_tags)) {
                    std::fprintf(stderr, "[server] gpu prefix: %d tokens in %.2f ms (slot %d)\n", target,
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), slot);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[server] gpu prefix registration failed: %s\n", e.what());
            }
            return;
        }
        try {
            const auto t0 = std::chrono::steady_clock::now();
            PrefixCheckpoint cp;
            engine_.capture_checkpoint_slot(slot, std::vector<int32_t>(j.pi.tokens.begin(), j.pi.tokens.begin() + target), cp);
            for (const auto& tag : j.pi.image_tags) {
                if (tag.offset < target) cp.image_tags.push_back(tag);
            }
            std::fprintf(stderr, "[server] prefix checkpoint: %d tokens, %.1f MB in %.1f ms (slot %d)\n", target,
                         static_cast<double>(cp.bytes()) / (1 << 20),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), slot);
            cache_.store(std::move(cp));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[server] prefix checkpoint failed: %s\n", e.what());
        }
    }

    // The draft-holding request decodes speculatively while it is the only request on the GPU: nothing else decodes,
    // prefills or waits for a slot (a newcomer gets the next step, which batches as usual).
    bool spec_step() {
        if (!draft_ || draft_slot_ < 0) return false;
        JobPtr solo;
        for (const JobPtr& j : active_) {
            if (j->slot < 0) continue;
            if (solo || !j->decoding || j->slot != draft_slot_) return false;
            solo = j;
        }
        if (!solo || !solo->spec || engine_.slot_pos(draft_slot_) != draft_pos_) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!pending_.empty()) return false;
        }
        const int slot = solo->slot;
        const int pos0 = draft_pos_;
        int32_t anchor = solo->next;
        bool go = true;
        // rows the step feeds: the anchor, then every emitted token but the last
        std::vector<int32_t> fed{anchor};
        const bool ran = solo->spec->step(anchor, solo->max_new - solo->emitted, [&](int32_t t, const TokenLogprob* lp) {
            fed.push_back(t);
            std::optional<TokenLogprob> l;
            if (lp) l = *lp;
            on_token(solo, t, std::move(l));
            return solo->slot >= 0 && !solo->cancel.load() && !g_stop.load();
        }, go);
        if (!ran) return false; // the pool cannot take a row: the batched path evicts
        const int advanced = engine_.slot_pos(slot) - pos0;
        // emission stopped early (the job finished): rows past the fed tokens are unknown and stay out of the history
        note_draft(pos0, fed.data(), std::min(advanced, static_cast<int>(fed.size())), false);
        if (!go && solo->slot >= 0 && solo->max_new - solo->emitted > 0 && engine_.slot_pos(slot) >= engine_.max_context()) {
            finish(solo, "length");
        }
        if (draft_slot_ == slot) draft_pos_ = engine_.slot_pos(slot);
        return true;
    }

    bool decode_step() {
        if (spec_step()) return true;
        std::vector<int> slots;
        std::vector<int32_t> toks, out;
        std::vector<SamplerParams> sps;
        std::vector<JobPtr> rows;
        std::vector<bool> want;
        bool any_logits = false;
        for (const JobPtr& j : active_) {
            if (!j->decoding || j->slot < 0) continue;
            SamplerParams sp;
            sp.seed = j->gp.seed + static_cast<uint64_t>(j->emitted - 1) * kSeedStride;
            sp.temperature = j->gp.temperature;
            sp.top_k = j->gp.top_k;
            sp.top_p = j->gp.top_p;
            sp.min_p = j->gp.min_p;
            if (!j->gp.policy) {
                sp.presence_penalty = j->gp.presence_penalty;
                sp.frequency_penalty = j->gp.frequency_penalty;
            }
            slots.push_back(j->slot);
            toks.push_back(j->next);
            sps.push_back(sp);
            rows.push_back(j);
            const bool need_logits = (j->gp.policy != nullptr) || j->gp.logprobs;
            want.push_back(need_logits);
            any_logits = any_logits || need_logits;
        }
        if (paged_) {
            // Every row that starts a new block (or copies a shared tail) needs one now. If the pool cannot give
            // them even after evicting cached prefixes, the newest rows end early ("length") and free theirs.
            while (!rows.empty()) {
                PagedBlockNeed need;
                for (int s : slots) need += engine_.paged_need_to_reach(s, engine_.slot_pos(s) + 1);
                if (engine_.paged_can_allocate(need)) break;
                const JobPtr victim = rows.back();
                const int vs = victim->slot;
                std::fprintf(stderr, "[server] K/V pool full: request in slot %d stops after %d tokens\n", vs, victim->emitted);
                finish(victim, "length");
                release_slot(vs);
                rows.pop_back();
                slots.pop_back();
                toks.pop_back();
                sps.pop_back();
                want.pop_back();
            }
            any_logits = std::find(want.begin(), want.end(), true) != want.end();
        }
        if (rows.empty()) return false;
        // The draft-holding slot's features are one row of this batch: injecting them keeps its context in sync,
        // so the request goes speculative again as soon as it decodes alone.
        int draft_row = -1;
        if (draft_ && draft_slot_ >= 0) {
            const auto it = std::find(slots.begin(), slots.end(), draft_slot_);
            if (it != slots.end()) {
                if (engine_.slot_pos(draft_slot_) == draft_pos_) draft_row = static_cast<int>(it - slots.begin());
                else drop_draft();
            }
        }
        engine_.decode_batch(slots, toks, sps, out, any_logits ? &want : nullptr, any_logits ? &row_logits_ : nullptr);
        if (draft_row >= 0) {
            draft_->inject(draft_pos_, draft_row, 1);
            note_draft(draft_pos_, &toks[draft_row], 1, false);
            ++draft_pos_;
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            const JobPtr& j = rows[i];
            if (j->gp.policy && !j->gp.policy->try_accept(out[i])) out[i] = j->gp.policy->sample(row_logits_[i], j->gp, sps[i].seed);
            std::optional<TokenLogprob> lp;
            if (j->gp.logprobs) lp = compute_token_logprob(row_logits_[i], out[i], j->gp.top_logprobs);
            record_gpu_penalty(j, out[i]);
            on_token(j, out[i], std::move(lp));
        }
        return true;
    }

    void loop() {
        while (true) {
            std::vector<JobPtr> admitted;
            {
                std::unique_lock<std::mutex> lk(mu_);
                const auto idle = [&] { return active_.empty() && pending_.empty(); };
                while (!quit_ && idle()) cv_.wait_for(lk, std::chrono::milliseconds(kPollTickMs));
                if (quit_) break;
                for (int s = 0; s < static_cast<int>(slot_free_.size()) && !pending_.empty() && !paged_; ++s) {
                    if (!slot_free_[s]) continue;
                    JobPtr j = pending_.front();
                    pending_.pop_front();
                    if (j->cancel.load()) { finish(j, "abort"); --s; continue; }
                    slot_free_[s] = false;
                    j->slot = s;
                    admitted.push_back(j);
                }
                queued_count_.store(static_cast<int>(pending_.size()));
            }
            try {
                if (paged_) admit_paged();
                for (const JobPtr& j : admitted) {
                    active_.push_back(j);
                    admit(j);
                }
                // cancelled (client gone / stop sequence) or server stopping: release the slots first
                for (const JobPtr& j : active_) {
                    if (j->slot >= 0 && (j->cancel.load() || g_stop.load())) finish(j, "abort");
                }
                prune();
                // Up to one chunk's worth of prefill tokens per step, packed over the pending requests. While
                // nothing decodes yet (a burst of new requests), a pass that stops short at a checkpoint boundary
                // leaves budget for another; otherwise one pass per step keeps decode latency bounded.
                const bool any_decoding = std::any_of(active_.begin(), active_.end(), [](const JobPtr& j) { return j->decoding; });
                int budget = engine_.prefill_chunk();
                paged_prefill_blocked_ = false;
                while (budget > 0) {
                    const int n = prefill_step(budget);
                    if (n == 0) break;
                    budget = any_decoding ? 0 : budget - n;
                }
                flush_deferred_captures();
                const bool decoded = decode_step();
                if (paged_ && paged_prefill_blocked_ && !decoded) unblock_prefill();
                if (paged_) release_free_slots();
            } catch (const std::exception& e) {
                // An engine failure poisons every in-flight sequence (shared stream); fail them and start clean.
                std::fprintf(stderr, "[server] batch step failed: %s\n", e.what());
                deferred_captures_.clear();
                for (const JobPtr& j : active_) if (j->slot >= 0) finish(j, "abort", e.what());
                drop_draft();
                draft_hist_.clear(); // a failure inside inject may have left the draft rows half written
                try { engine_.reset(); } catch (...) {}
                std::fill(slot_held_.begin(), slot_held_.end(), false);
            }
            prune();
            if (paged_) publish_paged_stats();
            if (g_stop.load()) {
                std::lock_guard<std::mutex> lk(mu_);
                for (const JobPtr& j : pending_) finish(j, "abort");
                pending_.clear();
                queued_count_.store(0);
            }
        }
        for (const JobPtr& j : active_) if (j->slot >= 0) finish(j, "abort");
        std::lock_guard<std::mutex> lk(mu_);
        for (const JobPtr& j : pending_) finish(j, "abort");
        pending_.clear();
    }

    bool has_prefix(const PromptInput& pi, int n) const {
        return paged_ ? engine_.paged_has_prefix(pi.tokens, n, pi.image_tags) : cache_.has(pi, n);
    }

    // Paged admission reserves each request's prompt blocks plus this much decode, so admitted requests never wait
    // for blocks mid-prompt; decode past it takes blocks as they come (decode_step's guard handles a full pool).
    static constexpr int kPagedDecodeReserve = 256;
    int paged_target(const Job& j) const {
        return std::min(engine_.max_context(), static_cast<int>(j.pi.tokens.size()) + std::min(j.max_new, kPagedDecodeReserve));
    }

    // Admits pending requests one at a time, oldest first, while a slot is free and the pool (free + evictable
    // cached blocks, minus what the running requests still reserve) can take the next one's uncached prompt.
    void admit_paged() {
        const PagedKVStats st = engine_.paged_kv_stats();
        while (true) {
            JobPtr j;
            int slot = -1;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (int s = 0; s < static_cast<int>(slot_free_.size()); ++s) {
                    if (slot_free_[s]) { slot = s; break; }
                }
                if (slot < 0 || pending_.empty()) return;
                j = pending_.front();
                pending_.pop_front();
                queued_count_.store(static_cast<int>(pending_.size()));
            }
            if (j->cancel.load()) { finish(j, "abort"); continue; }
            const int L = static_cast<int>(j->pi.tokens.size());
            const int cached = cache_.slots() > 0 ? engine_.paged_match_prefix(j->pi.tokens, j->pi.image_tags) : 0;
            const PagedBlockNeed minimal = engine_.paged_need_fresh(cached, L + 1);
            if (minimal.full > st.full_total || minimal.swa > st.swa_total) {
                finish(j, "abort", "prompt of " + std::to_string(L) + " tokens needs " + std::to_string(minimal.full) +
                       " full / " + std::to_string(minimal.swa) + " SWA K/V blocks, the pool holds " +
                       std::to_string(st.full_total) + " / " + std::to_string(st.swa_total) + " (raise --kv-pool-mb)");
                continue;
            }
            PagedBlockNeed need = engine_.paged_need_fresh(cached, paged_target(*j));
            need.full = std::min(need.full, st.full_total);
            need.swa = std::min(need.swa, st.swa_total);
            for (const JobPtr& a : active_) {
                if (a->slot >= 0) need += engine_.paged_need_to_reach(a->slot, std::max(paged_target(*a), engine_.slot_pos(a->slot)));
            }
            if (!active_.empty() && !engine_.paged_can_allocate(need, &j->pi.tokens, &j->pi.image_tags)) {
                // Wait at the head of the queue (FIFO: later requests do not overtake it) until blocks come back.
                // With nothing running, waiting cannot help: it runs, and a prompt that cannot fit fails in prefill.
                std::lock_guard<std::mutex> lk(mu_);
                pending_.push_front(j);
                queued_count_.store(static_cast<int>(pending_.size()));
                return;
            }
            slot_free_[slot] = false;
            j->slot = slot;
            active_.push_back(j);
            admit(j);
        }
    }

    // Returns a finished request's blocks to the pool (registered prefixes keep theirs).
    void release_slot(int s) {
        if (s < 0 || !slot_held_[s]) return;
        engine_.reset_slot(s);
        slot_held_[s] = false;
    }
    void release_free_slots() {
        for (int s = 0; s < static_cast<int>(slot_free_.size()); ++s) {
            if (slot_free_[s]) release_slot(s);
        }
    }

    // Nothing decoded and the oldest prefill chunk did not fit: no running request will give blocks back, so the
    // newest prefilling request fails to let the older ones finish.
    void unblock_prefill() {
        for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
            const JobPtr& j = *it;
            if (j->slot < 0 || j->decoding) continue;
            const int s = j->slot;
            std::fprintf(stderr, "[server] K/V pool full: dropping the prefill in slot %d\n", s);
            finish(j, "abort", "out of K/V blocks (raise --kv-pool-mb)");
            release_slot(s);
            return;
        }
    }

    void publish_paged_stats() {
        const PagedKVStats st = engine_.paged_kv_stats();
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            paged_stats_ = st;
        }
        if (metrics_) metrics_->set_prefix_cache_usage(st.prefix_entries, st.prefix_entries * engine_.conv_state_bytes());
    }

    void prune() {
        active_.erase(std::remove_if(active_.begin(), active_.end(), [](const JobPtr& j) { return j->slot < 0; }), active_.end());
        active_count_.store(static_cast<int>(active_.size()));
    }

    InklingEngine& engine_;
    const InklingTokenizer& tok_;
    SlotPrefixCache cache_;           // worker thread only
    InklingVision* vision_ = nullptr;
    VisionEmbedCache* vcache_ = nullptr;
    ServerMetrics* metrics_ = nullptr;
    DSparkDraft* draft_ = nullptr;
    int draft_slot_ = -1;             // worker thread only: the slot whose positions [0, draft_pos_) the draft holds
    int draft_pos_ = 0;
    std::vector<int32_t> draft_hist_; // worker thread only: tokens of the draft cache's valid rows
    bool draft_hist_images_ = false;  // some of those rows came from image embeddings
    const bool paged_;                // engine K/V is paged: GPU prefix cache + block-aware admission
    std::vector<bool> slot_free_;     // worker thread only
    std::vector<bool> slot_held_;     // worker thread only, paged: the slot still maps blocks (reset pending)
    bool paged_prefill_blocked_ = false;
    mutable std::mutex stats_mu_;     // guards paged_stats_ (read by /health and /metrics)
    PagedKVStats paged_stats_;
    std::vector<JobPtr> active_;      // worker thread only, admission order
    std::vector<std::vector<float>> row_logits_; // worker thread only: host rows of TokenPolicy requests
    struct DeferredCapture {
        JobPtr j;
        int slot = 0;
        int target = 0;
    };
    std::vector<DeferredCapture> deferred_captures_; // worker thread only: prompt-end checkpoints of this step
    std::mutex mu_;                   // guards pending_ / quit_
    std::condition_variable cv_;
    std::deque<JobPtr> pending_;
    bool quit_ = false;
    std::atomic<int> active_count_{0};
    std::atomic<int> queued_count_{0};
    std::thread worker_;
};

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

// Returns false when the connection must be closed.
bool read_request(int fd, std::string& buf, HttpRequest& req, int& err_status) {
    err_status = 0;
    size_t hdr_end;
    // Idle keep-alive connections close silently; once a request has started, its header block shares one budget.
    const Clock::time_point idle_deadline = Clock::now() + std::chrono::milliseconds(kIdleTimeoutMs);
    std::optional<Clock::time_point> header_deadline;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeaderBytes) {
            err_status = 431;
            return false;
        }
        if (!buf.empty() && !header_deadline) header_deadline = Clock::now() + std::chrono::milliseconds(kHeaderTimeoutMs);
        ReadResult rr = recv_more(fd, buf, header_deadline ? *header_deadline : idle_deadline);
        if (rr != ReadResult::Ok) {
            if (rr == ReadResult::Timeout && !buf.empty()) err_status = 408;
            return false;
        }
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t line_end = std::min(head.find('\n'), head.size());
    {
        std::istringstream ls(trim(head.substr(0, line_end)));
        std::string target;
        ls >> req.method >> target >> req.version;
        if (req.method.empty() || target.empty() || req.version.rfind("HTTP/1.", 0) != 0) {
            err_status = 400;
            return false;
        }
        size_t q = target.find('?');
        req.path = q == std::string::npos ? target : target.substr(0, q);
        if (req.path.size() > 1 && req.path.back() == '/') req.path.pop_back();
    }
    if (!parse_header_fields(head.substr(std::min(line_end + 1, head.size())), req.headers)) {
        err_status = 400;
        return false;
    }
    buf.erase(0, hdr_end + 4);

    const BodyFraming framing = body_framing(req.headers, req.method == "POST", kMaxBodyBytes);
    if (framing.error) {
        err_status = framing.error;
        return false;
    }
    const Clock::time_point body_deadline = Clock::now() + std::chrono::milliseconds(kBodyTimeoutMs);
    const bool expect_continue = to_lower(req.header("expect")) == "100-continue";
    if (framing.kind == BodyFraming::Kind::Chunked) {
        if (expect_continue && buf.empty()) {
            if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
        }
        ChunkedDecoder dec(kMaxBodyBytes);
        while (true) {
            const ChunkedDecoder::Status st = dec.feed(buf, req.body);
            if (st == ChunkedDecoder::Status::Done) return true;
            if (st == ChunkedDecoder::Status::Error || st == ChunkedDecoder::Status::TooLarge) {
                err_status = st == ChunkedDecoder::Status::Error ? 400 : 413;
                return false;
            }
            ReadResult rr = recv_more(fd, buf, body_deadline);
            if (rr != ReadResult::Ok) {
                if (rr == ReadResult::Timeout) err_status = 408;
                return false;
            }
        }
    }
    const size_t content_len = framing.length; // 0 for BodyFraming::Kind::None
    if (content_len > 0 && expect_continue && buf.size() < content_len) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }
    while (buf.size() < content_len) {
        ReadResult rr = recv_more(fd, buf, body_deadline);
        if (rr != ReadResult::Ok) {
            if (rr == ReadResult::Timeout) err_status = 408;
            return false;
        }
    }
    req.body = buf.substr(0, content_len);
    buf.erase(0, content_len);
    return true;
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
