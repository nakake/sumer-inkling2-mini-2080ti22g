#include "inkling/server_batch.hpp"

#include "inkling/logprobs.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace inkling {

BatchScheduler::BatchScheduler(InklingEngine& engine, const InklingTokenizer& tok, int prefix_slots,
                               InklingVision* vision, VisionEmbedCache* vcache,
                               ServerMetrics* metrics, DraftModel* draft)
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

BatchScheduler::~BatchScheduler() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

GenResult BatchScheduler::run(const PromptInput& pi, const GenParams& gp,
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

void BatchScheduler::push_token(Job& j, int32_t t, std::optional<TokenLogprob> lp) {
    {
        std::lock_guard<std::mutex> lk(j.mu);
        j.q.push_back({t, std::move(lp)});
    }
    j.cv.notify_one();
}

void BatchScheduler::finish(const JobPtr& j, const std::string& reason, const std::string& error) {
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

void BatchScheduler::record_gpu_penalty(const JobPtr& j, int32_t t) {
    if (j->gp.policy || (j->gp.presence_penalty == 0.0f && j->gp.frequency_penalty == 0.0f)) return;
    if (t == tok_.eos_id() || t == tok_.eot_id() || tok_.is_special(t)) return;
    // The speculative session keeps host counts next to the engine's, for its verify rows.
    if (j->spec) j->spec->commit(t);
    else engine_.record_penalty_token(j->slot, t);
}

void BatchScheduler::note_draft(int pos, const int32_t* toks, int n, bool images) {
    draft_hist_.resize(std::min(static_cast<size_t>(pos), draft_hist_.size()));
    if (draft_hist_.size() != static_cast<size_t>(pos)) return; // a gap: the rows before pos are unknown
    if (pos == 0) draft_hist_images_ = false;
    draft_hist_images_ = draft_hist_images_ || images;
    draft_hist_.insert(draft_hist_.end(), toks, toks + n);
}

bool BatchScheduler::draft_covers(const Job& j) const {
    if (j.prefilled == 0) return true;
    if (draft_hist_images_ || static_cast<size_t>(j.prefilled) > draft_hist_.size()) return false;
    // A ring-buffered draft (DFlash2) may have overwritten those positions since, decoding past them.
    if (!draft_->context_intact(j.prefilled)) return false;
    for (const ImageSpanTag& t : j.pi.image_tags) {
        if (t.offset < j.prefilled) return false;
    }
    return std::equal(draft_hist_.begin(), draft_hist_.begin() + j.prefilled, j.pi.tokens.begin());
}

void BatchScheduler::on_token(const JobPtr& j, int32_t t, std::optional<TokenLogprob> lp) {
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

void BatchScheduler::admit(const JobPtr& j) {
    j->t_admit = std::chrono::steady_clock::now();
    if (j->slot == draft_slot_) drop_draft();
    engine_.reset_slot(j->slot);
    if (draft_ && may_speculate(j->gp)) {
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
        so.timing_independent = j->gp.seeded;
        j->provider = std::make_unique<ModelProvider>(*draft_);
        j->spec = std::make_unique<SpecSession>(engine_, *j->provider, j->slot, sp, so);
    }
    std::vector<float> whole_logits; // restored the whole prompt: its first-token logits
    if (paged_) {
        slot_held_[j->slot] = true;
        if (cache_.slots() > 0) {
            // GPU-resident prefix: the matched blocks are mapped into the slot, only the short-conv state moves.
            const auto t0 = std::chrono::steady_clock::now();
            const int L = engine_.paged_restore_prefix(j->slot, j->pi.tokens, j->pi.image_tags, &whole_logits, j->gp.seeded);
            if (metrics_) metrics_->record_prefix_cache(L > 0);
            if (L > 0) {
                std::lock_guard<std::mutex> lk(j->mu);
                j->cached = L;
                j->restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
    } else if (const PrefixCheckpoint* cp = cache_.find(j->pi, j->gp.seeded)) {
        const auto t0 = std::chrono::steady_clock::now();
        engine_.restore_checkpoint_slot(j->slot, *cp);
        if (cp->tokens.size() == j->pi.tokens.size()) whole_logits = cp->logits;
        std::lock_guard<std::mutex> lk(j->mu);
        j->cached = static_cast<int>(cp->tokens.size());
        j->restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    j->prefilled = j->cached;
    j->keep_lens = cache_.plan_checkpoints(j->pi, j->cached, [&](int n) { return has_prefix(j->pi, n); });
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
    if (j->prefilled == static_cast<int>(j->pi.tokens.size())) {
        // Nothing to prefill: the job takes the draft and its first token as prefill_step would after a last chunk.
        if (draft_ && can_claim_draft(*j)) {
            draft_slot_ = j->slot;
            draft_pos_ = j->prefilled;
            // No inject follows, so the extra feature is still the last one of whatever the draft injected before
            // (often past this prompt's end).
            draft_->clear_extra();
        }
        emit_first(j, whole_logits);
    }
}

bool BatchScheduler::may_speculate(const GenParams& gp) { return !(gp.seeded && gp.temperature > 0.0f); }

int BatchScheduler::seeded_chunk(const Job& j, int next_cap) const {
    const int c = engine_.prefill_chunk();
    return std::min(next_cap, j.cached + ((j.prefilled - j.cached) / c + 1) * c) - j.prefilled;
}

void BatchScheduler::emit_first(const JobPtr& j, std::vector<float>& lg) {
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

int BatchScheduler::prefill_step(int max_tokens) {
    struct Seg {
        JobPtr j;
        int slot = 0;
        int n = 0;
        bool is_end = false;
        std::vector<float> cp_logits; // is_end and the whole prompt is checkpointed: the last row as prefilled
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
        const bool seeded = j->gp.seeded;
        if (seeded && !segs.empty()) continue;
        // A seeded request prefills alone, in the chunks it gets when nothing else runs (one chunk per step from
        // where its prompt starts, cut at its checkpoints), whatever the budget left by others.
        const int n = seeded ? seeded_chunk(*j, next_cap) : std::min(budget, next_cap - j->prefilled);
        if (n <= 0 || n > budget) continue;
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
        picked.push_back({j, j->slot, n, is_end, {}});
        budget -= n;
        if (seeded) break;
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
            const bool claims = first_chunk && can_claim_draft(j);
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
            // The checkpoint keeps the row as prefilled: copied first when a policy will edit it in place, else
            // moved after the first token is out (a copy here would sit on the time to first token).
            const bool keep = !j->keep_lens.empty() && j->keep_lens.front() == j->prefilled;
            if (keep && j->gp.policy) picked[i].cp_logits = logits[i];
            emit_first(j, logits[i]);
            if (keep && !j->gp.policy) picked[i].cp_logits = std::move(logits[i]);
        }
    }
    for (Seg& sg : picked) {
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
            if (sg.is_end) deferred_captures_.push_back({j, sg.slot, target, std::move(sg.cp_logits)});
            else capture_prefix(*j, sg.slot, target, {});
        }
    }
    return packed_tokens;
}

void BatchScheduler::flush_deferred_captures() {
    for (DeferredCapture& c : deferred_captures_) {
        if (!has_prefix(c.j->pi, c.target)) capture_prefix(*c.j, c.slot, c.target, std::move(c.logits));
    }
    deferred_captures_.clear();
}

void BatchScheduler::capture_prefix(const Job& j, int slot, int target, std::vector<float> logits) {
    if (paged_) {
        // Zero-copy: the entry references the slot's blocks; only the short-conv state is snapshotted.
        try {
            const auto t0 = std::chrono::steady_clock::now();
            if (engine_.paged_register_prefix(slot, j.pi.tokens, target, j.pi.image_tags, std::move(logits), j.gp.seeded)) {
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
        cp.logits = std::move(logits);
        cp.seeded = j.gp.seeded;
        std::fprintf(stderr, "[server] prefix checkpoint: %d tokens, %.1f MB in %.1f ms (slot %d)\n", target,
                     static_cast<double>(cp.bytes()) / (1 << 20),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), slot);
        cache_.store(std::move(cp));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[server] prefix checkpoint failed: %s\n", e.what());
    }
}

bool BatchScheduler::spec_step() {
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

bool BatchScheduler::decode_step() {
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

void BatchScheduler::loop() {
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

void BatchScheduler::admit_paged() {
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
        const int cached = cache_.slots() > 0 ? engine_.paged_match_prefix(j->pi.tokens, j->pi.image_tags, j->gp.seeded) : 0;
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
        if (!active_.empty() && !engine_.paged_can_allocate(need, &j->pi.tokens, &j->pi.image_tags, j->gp.seeded)) {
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

void BatchScheduler::release_slot(int s) {
    if (s < 0 || !slot_held_[s]) return;
    engine_.reset_slot(s);
    slot_held_[s] = false;
}

void BatchScheduler::release_free_slots() {
    for (int s = 0; s < static_cast<int>(slot_free_.size()); ++s) {
        if (slot_free_[s]) release_slot(s);
    }
}

void BatchScheduler::unblock_prefill() {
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

void BatchScheduler::publish_paged_stats() {
    const PagedKVStats st = engine_.paged_kv_stats();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        paged_stats_ = st;
    }
    if (metrics_) metrics_->set_prefix_cache_usage(st.prefix_entries, engine_.paged_prefix_host_bytes());
}

void BatchScheduler::prune() {
    active_.erase(std::remove_if(active_.begin(), active_.end(), [](const JobPtr& j) { return j->slot < 0; }), active_.end());
    active_count_.store(static_cast<int>(active_.size()));
}

} // namespace inkling
