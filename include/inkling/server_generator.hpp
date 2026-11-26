#pragma once

#include "server_common.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <vector>

namespace inkling {

class Generator {
public:
    Generator(InklingEngine& engine, const InklingTokenizer& tok, DSparkDraft* draft, int prefix_slots,
              InklingVision* vision = nullptr, VisionEmbedCache* vcache = nullptr, ServerMetrics* metrics = nullptr)
        : engine_(engine), tok_(tok), draft_(draft), cache_(prefix_slots, metrics),
          vision_(vision), vcache_(vcache) {}

    int prefix_slots() const { return cache_.slots(); }
    int max_context() const { return engine_.max_context(); }

    std::mutex& mutex() { return mu_; }
    bool busy() const { return busy_.load(); }
    bool speculative() const { return draft_ != nullptr; }

    // Caller must hold mutex(). The engine is reset before and after so no KV/conv state leaks
    // between requests even when generation throws or the client disconnects; prompt prefixes are reused only
    // through host checkpoints, which hold the exact state of a prefill at some prompt position.
    GenResult run(const PromptInput& pi, const GenParams& gp,
                  const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit);

private:
    // run()'s scope guards: the engine reset around the request, and the end-of-request full-prompt checkpoint.
    struct BusyGuard;
    struct DeferredCapture;

    // Where the prompt's prefix comes from: a checkpoint to restore, and the checkpoints to take on the way.
    struct PrefixPlan {
        const PrefixCheckpoint* cp = nullptr;
        int restored = 0;       // prompt tokens cp covers
        int split_k = 0;        // > 0: prefill stops there once to checkpoint the shared prefix
        bool keep_full = false; // checkpoint the whole prompt
    };
    PrefixPlan plan_prefix(const PromptInput& pi);
    // Restores plan.cp, encodes the images it does not cover and prefills the rest; returns the last row's logits.
    // t0: when the request's prefill phase started (res.restore_ms counts from it).
    std::vector<float> prefill(const PromptInput& pi, const PrefixPlan& plan, std::chrono::steady_clock::time_point t0,
                               GenResult& res);
    // Emit tok (sampled from the prefill logits, with first_lp) and up to max_new - 1 more tokens.
    void decode_speculative(int32_t tok, const std::optional<TokenLogprob>& first_lp, int max_new, SamplerParams sp,
                            const GenParams& gp, const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit,
                            GenResult& res);
    void decode_plain(int32_t tok, std::optional<TokenLogprob> cur_lp, int max_new, SamplerParams sp, bool has_gpu_pen,
                      const GenParams& gp, const std::function<EmitAction(int32_t, const TokenLogprob*)>& emit,
                      GenResult& res);

    static std::vector<ImageSpanTag> tags_before(const std::vector<ImageSpanTag>& tags, int n);

    // A failed checkpoint (e.g. no pinned host memory left) only costs the reuse, never the request.
    void try_store_checkpoint(const std::vector<int32_t>& tokens,
                              const std::vector<ImageSpanTag>& tags,
                              const std::vector<float>* draft_extra, bool from_snapshot,
                              const std::vector<float>* logits = nullptr) noexcept;

    // tokens: a prompt prefix. from_snapshot: the engine has moved past it and the conv state (and draft_extra)
    // were snapshotted when this request's prefill reached it; otherwise the engine and draft sit exactly there.
    // logits: the prefill's next-token logits at tokens.size() (PrefixCheckpoint::logits), for the whole prompt.
    void store_checkpoint(const std::vector<int32_t>& tokens,
                          const std::vector<ImageSpanTag>& tags,
                          const std::vector<float>* draft_extra, bool from_snapshot,
                          const std::vector<float>* logits = nullptr);

    InklingEngine& engine_;
    const InklingTokenizer& tok_;
    DSparkDraft* draft_ = nullptr;
    PrefixCheckpointCache cache_;
    InklingVision* vision_ = nullptr;
    VisionEmbedCache* vcache_ = nullptr;
    std::vector<float> step_logits_;           // host logits row of TokenPolicy requests
    std::mutex mu_;
    std::atomic<bool> busy_{false};
};

} // namespace inkling
