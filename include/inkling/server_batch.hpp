#pragma once

#include "server_common.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace inkling {

// One GPU worker thread owns the engine. Each step it admits queued requests into free slots (restoring a prefix
// checkpoint when one matches), prefills one chunk of one admitted request, then decodes every decoding slot in a
// single decode_batch. Tokens travel to the request's connection thread through a per-request queue, so socket
// writes never block the GPU loop; a client that stops reading or disconnects cancels its request, and the slot
// is released on the next step. Every decode row computes exactly what decode_step would, but a seed-less request's
// tokens can still depend on its neighbours: requests prefilling in the same step share one packed forward
// (prefill_slots_packed), whose chunk sizes and batch-size-dependent GEMM / MoE paths round differently from the
// request's lone prefill, and with a draft a temperature > 0 request samples differently while it decodes
// speculatively (alone) than in a batched step. A seeded request (GenParams::seeded) does neither: it prefills alone
// in its own chunks (seeded_chunk), restores only prefixes other seeded requests computed (PrefixMeta::seeded),
// and at temperature > 0 never speculates.
class BatchScheduler {
public:
    // draft: one draft model (DSpark / DFlash2) shared by all slots. Its context follows one slot at a time
    // (draft_slot_); while that request is the only one decoding (nothing queued or prefilling), it decodes
    // speculatively.
    BatchScheduler(InklingEngine& engine, const InklingTokenizer& tok, int prefix_slots,
                   InklingVision* vision = nullptr, VisionEmbedCache* vcache = nullptr,
                   ServerMetrics* metrics = nullptr, DraftModel* draft = nullptr);
    ~BatchScheduler();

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
                  const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit);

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
        std::unique_ptr<DraftProvider> provider; // spec holds a reference: declared first so spec is destroyed first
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
    static constexpr uint64_t kSeedStride = 1315423911ULL; // same per-step seed schedule as Generator / CLI

    void push_token(Job& j, int32_t t, std::optional<TokenLogprob> lp);

    void finish(const JobPtr& j, const std::string& reason, const std::string& error = "");

    // Generator's emission rule: EOS/EOT ends the request, otherwise the token is delivered and the request either
    // reaches max_new or feeds the token back into the next decode step.
    // Penalty-only requests (no TokenPolicy) count their generated tokens on the GPU; admit's reset_slot clears them.
    void record_gpu_penalty(const JobPtr& j, int32_t t);

    // The draft cache keeps the rows it was given after its slot lets go (drafting writes only rows at or past its
    // anchor), so draft_hist_ (the tokens of those rows) lets a request whose restored prefix matches pick it up.
    void drop_draft() {
        draft_slot_ = -1;
        draft_pos_ = 0;
    }
    void note_draft(int pos, const int32_t* toks, int n, bool images);
    // A job at its first prefill chunk can take over the draft if the draft's rows cover its restored prefix.
    bool draft_covers(const Job& j) const;
    bool can_claim_draft(const Job& j) const {
        return j.spec && (draft_slot_ < 0 || active_.size() == 1) && draft_covers(j);
    }
    // A seeded request with temperature > 0 never decodes speculatively here: it would only while alone, and
    // rejection sampling draws differently from a batched step, so its tokens would depend on when others arrive.
    static bool may_speculate(const GenParams& gp);
    // A seeded job's next prefill chunk, which it runs alone: up to the next multiple of prefill_chunk() past where
    // its prefill started (cached), cut at next_cap. The chunks are those of the job's prefill with nothing else
    // running, so they do not depend on what else prefills or decodes.
    int seeded_chunk(const Job& j, int next_cap) const;

    void on_token(const JobPtr& j, int32_t t, std::optional<TokenLogprob> lp);

    // A job that restored its whole prompt starts decoding here, without a prefill pass.
    void admit(const JobPtr& j);

    // The job's first token, from the logits after its last prompt token (its last prefill chunk, or the checkpoint
    // of its whole prompt). lg is the policy's to edit.
    void emit_first(const JobPtr& j, std::vector<float>& lg);

    // One packed forward over the admitted requests still prefilling, oldest first, up to max_tokens (at most one
    // prefill chunk) in total; returns the tokens prefilled (0: none pending).
    int prefill_step(int max_tokens);

    void flush_deferred_captures();

    // The slot sits exactly at position target (no decode step has run on it yet). logits (empty: none): the
    // prefill's next-token logits there, for the checkpoint of the whole prompt.
    void capture_prefix(const Job& j, int slot, int target, std::vector<float> logits);

    // The draft-holding request decodes speculatively while it is the only request on the GPU: nothing else decodes,
    // prefills or waits for a slot (a newcomer gets the next step, which batches as usual).
    bool spec_step();

    bool decode_step();

    void loop();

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
    void admit_paged();

    // Returns a finished request's blocks to the pool (registered prefixes keep theirs).
    void release_slot(int s);
    void release_free_slots();

    // Nothing decoded and the oldest prefill chunk did not fit: no running request will give blocks back, so the
    // newest prefilling request fails to let the older ones finish.
    void unblock_prefill();

    void publish_paged_stats();

    void prune();

    InklingEngine& engine_;
    const InklingTokenizer& tok_;
    PrefixCheckpointCache cache_;     // worker thread only
    InklingVision* vision_ = nullptr;
    VisionEmbedCache* vcache_ = nullptr;
    ServerMetrics* metrics_ = nullptr;
    DraftModel* draft_ = nullptr;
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
        std::vector<float> logits;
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

} // namespace inkling
