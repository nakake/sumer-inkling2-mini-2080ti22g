#pragma once

#include "engine.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

// Draft output for one block: tokens[i] (argmax, or a sample from q_i when temperature > 0), conf[i] = max q_i,
// and q_i as K (id, prob) pairs (ids score-descending; probs sum to 1 over the kept candidates).
struct DraftBlock {
    std::vector<int32_t> tokens;
    std::vector<float> conf;
    int K = 0;
    std::vector<int32_t> cand_ids; // [D][K]
    std::vector<float> cand_q;     // [D][K]
};

// Per-sequence source of draft tokens for SpecSession. A model-backed provider and a model-free one (n-gram /
// prompt lookup) both fit: SpecSession reports what the target forwarded and asks for the next proposal.
class DraftProvider {
public:
    virtual ~DraftProvider() = default;
    // The target forwarded tokens[0, n) at positions pos0..; their hidden features are rows row0.. of its last forward.
    virtual void observe(int pos0, int row0, const int32_t* tokens, int n) = 0;
    // Up to max_d tokens following `anchor` at position `pos` (sp == nullptr: greedy). false: no proposal, decode
    // plainly. SpecSession draws `seed` from its RNG before every call, so whether a provider uses it or returns
    // false does not shift the RNG stream. On true, out.tokens.size() is in [1, max_d] and cand_ids / cand_q hold
    // [size][K] (or are empty when the provider has no distribution).
    virtual bool propose(int32_t anchor, int pos, int max_d, const SamplerParams* sp, uint64_t seed, DraftBlock& out) = 0;
    // A verify step checked `drafted` proposed tokens and the target accepted the first `accepted`.
    virtual void feedback(int drafted, int accepted) { (void)drafted; (void)accepted; }
    // Whether SpecSession may fall back to plain decode when drafting measures slower (DSparkOptions::adaptive),
    // and how many plain steps it then waits before probing again (DSparkOptions::probe_interval).
    virtual bool adaptive_gate() const { return false; }
    virtual int probe_interval() const { return 0; }
    virtual int max_draft() const = 0;
};

// A GPU draft model whose context K/V is filled from the target's features. One instance serves one sequence at
// a time (Generator, BatchScheduler's draft slot); ModelProvider adapts it to DraftProvider.
class DraftModel {
public:
    virtual ~DraftModel() = default;
    virtual int max_draft() const = 0;
    virtual bool adaptive() const = 0;
    virtual float conf_threshold() const = 0;
    virtual int probe_interval() const = 0;
    virtual std::string summary() const = 0;
    // Rows [row0, row0 + n) of the target's last forward (positions pos0..pos0+n-1) into the draft's context.
    virtual void inject(int pos0, int row0, int n) = 0;
    // max_draft() tokens following `anchor` at `anchor_pos` (positions < anchor_pos injected). sp == nullptr or
    // temperature <= 0: greedy.
    virtual const DraftBlock& draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp = nullptr,
                                          uint64_t seed = 0) = 0;
    // Context of positions [0, L) and the extra feature, for engine prefix checkpoints (DSparkDraft documents
    // why a later capture passes the extra feature saved at L).
    virtual void capture_context(int L, PinnedBytes& out, const std::vector<float>* extra = nullptr) = 0;
    virtual std::vector<float> extra_feature() = 0;
    virtual void restore_context(int L, const PinnedBytes& in) = 0;
    virtual void clear_extra() {}
    // Whether a draft at an anchor >= L still reads the context injected for positions < L, now and after further
    // writes up to position max_written_pos (-1: none). A linear cache (DSpark) always does; a ring of sliding-window
    // K/V (DFlash2) loses a position once a later write lands on its slot.
    virtual bool context_intact(int L, int max_written_pos = -1) const {
        (void)L;
        (void)max_written_pos;
        return true;
    }
};

struct DSparkOptions;

enum class DraftArch { DSpark, DFlash2 };

// The DraftModel a draft GGUF holds, from general.architecture: "dflash" (the DSpark checkpoints) or "dflash2".
// Anything else throws std::runtime_error naming the architecture found.
DraftArch draft_arch(const std::string& path);
// Loads the draft GGUF at `path` as DSparkDraft or DFlash2Draft. max_draft_explicit false: a DFlash2 draft uses its
// own default (DFlash2Draft::kDefaultMaxDraft) instead of opts.max_draft (DSparkOptions' default is DSpark's).
std::unique_ptr<DraftModel> load_draft_model(const std::string& path, InklingEngine& target, const DSparkOptions& opts,
                                             bool max_draft_explicit = false);

class ModelProvider final : public DraftProvider {
public:
    explicit ModelProvider(DraftModel& m) : model_(m) {}

    void observe(int pos0, int row0, const int32_t* tokens, int n) override {
        (void)tokens; // the model reads the target's features, not the ids
        model_.inject(pos0, row0, n);
    }

    bool propose(int32_t anchor, int pos, int max_d, const SamplerParams* sp, uint64_t seed, DraftBlock& out) override {
        const DraftBlock& blk = model_.draft_block(anchor, pos, sp, seed);
        int d_eff = static_cast<int>(blk.tokens.size());
        if (model_.adaptive()) {
            // Keep slot i while prod_{j<=i} conf_j >= threshold. The product is accumulated in double and compared
            // against the float threshold exactly as SpecSession did before this split, so the cut is bit-identical.
            double c = 1.0;
            const float thr = model_.conf_threshold();
            d_eff = 0;
            for (float ci : blk.conf) {
                c *= ci;
                if (c < thr) break;
                ++d_eff;
            }
        }
        d_eff = std::min(d_eff, std::max(0, max_d));
        out.K = blk.K;
        if (d_eff <= 0) {
            out.tokens.clear();
            out.conf.clear();
            out.cand_ids.clear();
            out.cand_q.clear();
            return false;
        }
        // assign() reuses out's capacity: SpecSession keeps one DraftBlock, so steady-state steps do not allocate.
        out.tokens.assign(blk.tokens.begin(), blk.tokens.begin() + d_eff);
        out.conf.assign(blk.conf.begin(), blk.conf.begin() + std::min<std::ptrdiff_t>(d_eff, blk.conf.size()));
        if (blk.cand_ids.empty()) {
            out.cand_ids.clear();
            out.cand_q.clear();
        } else {
            const std::ptrdiff_t nk = static_cast<std::ptrdiff_t>(d_eff) * blk.K;
            out.cand_ids.assign(blk.cand_ids.begin(), blk.cand_ids.begin() + nk);
            out.cand_q.assign(blk.cand_q.begin(), blk.cand_q.begin() + nk);
        }
        return true;
    }

    bool adaptive_gate() const override { return model_.adaptive(); }
    int probe_interval() const override { return model_.probe_interval(); }
    int max_draft() const override { return model_.max_draft(); }

private:
    DraftModel& model_;
};

} // namespace inkling
