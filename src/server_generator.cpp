#include "inkling/server_generator.hpp"

#include "inkling/logprobs.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <optional>

namespace inkling {

GenResult Generator::run(const PromptInput& pi, const GenParams& gp,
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
    const PrefixCheckpoint* cp = cache_.find(pi);
    const int restored = cp ? static_cast<int>(cp->tokens.size()) : 0;
    std::vector<int> targets;
    if (cache_.slots() > 0) {
        targets = plan_prefix_checkpoints(L, restored, cache_.longest_recent_match(pi), kMinCheckpointTokens,
                                          pi.image_tags, [&](int n) { return cache_.has(pi, n); });
        limit_checkpoints_to_slots(targets, cache_.slots());
        cache_.record_recent(pi);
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

std::vector<ImageSpanTag> Generator::tags_before(const std::vector<ImageSpanTag>& tags, int n) {
    std::vector<ImageSpanTag> out;
    for (const auto& t : tags) {
        if (t.offset < n) out.push_back(t);
    }
    return out;
}

void Generator::try_store_checkpoint(const std::vector<int32_t>& tokens,
                                     const std::vector<ImageSpanTag>& tags,
                                     const std::vector<float>* draft_extra, bool from_snapshot) noexcept {
    try {
        store_checkpoint(tokens, tags, draft_extra, from_snapshot);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[server] prefix checkpoint failed: %s\n", e.what());
    }
}

void Generator::store_checkpoint(const std::vector<int32_t>& tokens,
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
    cache_.store(std::move(cp));
}

} // namespace inkling
