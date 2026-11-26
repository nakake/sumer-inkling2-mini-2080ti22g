#pragma once

// Shared by the server's translation units: the stop flag, and the request / result types and caches that the
// single-sequence Generator and the continuous-batching BatchScheduler both use.

#include "dspark.hpp"
#include "engine.hpp"
#include "image_decode.hpp"
#include "openai_api.hpp"
#include "prefix_plan.hpp"
#include "server_metrics.hpp"
#include "vision.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <vector>

namespace inkling {

extern std::atomic<bool> g_stop; // set by the SIGINT / SIGTERM handler (server.cpp)

constexpr int kPollTickMs = 200;
constexpr int kDefaultMaxTokens = 4096;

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
void validate_prompt(const std::vector<int32_t>& prompt, int ctx);

struct PromptInput {
    std::vector<int32_t> tokens;
    std::vector<DecodedImage> images;
    std::vector<ImageSpanTag> image_tags; // sorted by offset, 1 per image
};

bool prefix_tags_match(const std::vector<ImageSpanTag>& cp_tags, int cp_len,
                       const std::vector<ImageSpanTag>& req_tags);

std::vector<EmbedOverride> build_range_overrides(int start_pos, int end_pos,
                                                 const std::vector<ImageSpanTag>& tags,
                                                 const std::vector<EncodedImage>& encs);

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

// The request's TokenPolicy as DSpark's row processor: pick() is the plain decode loop's own step
// (Generator::decode_plain).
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

// Host checkpoints of prompt prefixes (longest restorable prefix wins, LRU order, slot count and byte bound), plus the
// recent prompts that place them. Generator and BatchScheduler each own one; only one thread uses it at a time
// (Generator's mutex holder / the batch worker thread).
class PrefixCheckpointCache {
public:
    explicit PrefixCheckpointCache(int slots, ServerMetrics* metrics = nullptr)
        : slots_(std::max(0, slots)), metrics_(metrics) {}
    int slots() const { return slots_; }

    // Prompt prefixes to checkpoint once prefilled (increasing; empty without slots), then records the prompt so a
    // later request sharing its prefix places a checkpoint there. has_checkpoint is the owner's own lookup: the
    // batch scheduler's paged prefixes live on the GPU, not in this cache.
    std::vector<int> plan_checkpoints(const PromptInput& pi, int restored_len,
                                      const std::function<bool(int)>& has_checkpoint) {
        if (slots_ <= 0) return {};
        std::vector<int> targets =
            plan_prefix_checkpoints(static_cast<int>(pi.tokens.size()), restored_len, longest_recent_match(pi),
                                    kMinCheckpointTokens, pi.image_tags, has_checkpoint);
        limit_checkpoints_to_slots(targets, slots_);
        record_recent(pi);
        return targets;
    }

    // Longest checkpoint the prompt can restore (prefix_restorable: a strict prefix, or the whole prompt with its
    // first-token logits; with seeded_only, among PrefixCheckpoint::seeded ones). Moves it to the front (most
    // recently used).
    const PrefixCheckpoint* find(const PromptInput& pi, bool seeded_only = false) {
        if (slots_ <= 0) return nullptr;
        const auto& prompt = pi.tokens;
        auto best = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& t = it->tokens;
            if ((it->seeded || !seeded_only) && prefix_restorable(t.size(), prompt.size(), !it->logits.empty()) &&
                (best == entries_.end() || t.size() > best->tokens.size()) &&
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
    static constexpr int kMinCheckpointTokens = 16;
    // Host RAM bound across all checkpoints (a 16k-token checkpoint is ~0.7 GB: full layers keep every position).
    static constexpr size_t kMaxBytes = size_t(3) << 30;
    int slots_;
    ServerMetrics* metrics_ = nullptr;
    std::list<PrefixCheckpoint> entries_; // most recently used first
    RecentPrompts recent_;                // shared-prefix detection for checkpoint placement
};

} // namespace inkling
