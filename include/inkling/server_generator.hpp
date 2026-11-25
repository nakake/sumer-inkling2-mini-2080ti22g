#pragma once

#include "server_common.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <functional>
#include <mutex>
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
    static constexpr int kMinCheckpointTokens = 16;

    static std::vector<ImageSpanTag> tags_before(const std::vector<ImageSpanTag>& tags, int n);

    // A failed checkpoint (e.g. no pinned host memory left) only costs the reuse, never the request.
    void try_store_checkpoint(const std::vector<int32_t>& tokens,
                              const std::vector<ImageSpanTag>& tags,
                              const std::vector<float>* draft_extra, bool from_snapshot) noexcept;

    // tokens: a prompt prefix. from_snapshot: the engine has moved past it and the conv state (and draft_extra)
    // were snapshotted when this request's prefill reached it; otherwise the engine and draft sit exactly there.
    void store_checkpoint(const std::vector<int32_t>& tokens,
                          const std::vector<ImageSpanTag>& tags,
                          const std::vector<float>* draft_extra, bool from_snapshot);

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
