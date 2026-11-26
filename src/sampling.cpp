#include "inkling/sampling.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <numeric>

namespace inkling {

float SparseDist::prob_of(int32_t id) const {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == id) return probs[i];
    }
    return 0.0f;
}

int32_t SparseDist::sample(double u) const {
    double acc = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        acc += probs[i];
        if (u < acc) return ids[i];
    }
    return ids.back();
}

void build_target_dist(const float* logits, int n, const SamplerParams& sp, SparseDist& out) {
    out.ids.clear();
    out.probs.clear();
    if (sp.temperature <= 0.0f) {
        out.ids.push_back(static_cast<int32_t>(std::max_element(logits, logits + n) - logits));
        out.probs.push_back(1.0f);
        return;
    }
    const double inv_t = 1.0 / sp.temperature;
    const float mx = *std::max_element(logits, logits + n);
    // One float exp pass over the vocabulary (the double exp of every token was ~1 ms per verified row);
    // the kept tokens' weights are recomputed in double below.
    thread_local std::vector<float> wf;
    wf.resize(static_cast<size_t>(n));
    const float inv_tf = static_cast<float>(inv_t);
    for (int32_t i = 0; i < n; ++i) wf[i] = std::exp((logits[i] - mx) * inv_tf);
    auto weight = [&](int32_t i) { return std::exp(static_cast<double>(logits[i] - mx) * inv_t); };
    auto by_logit = [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };

    // sorted: the head of the score-sorted list that can contain the kept tokens; sum: the top_p reference mass
    std::vector<int32_t> sorted;
    double sum = 0.0;
    if (sp.top_k > 0 && sp.top_k < n) {
        sorted.resize(n);
        std::iota(sorted.begin(), sorted.end(), 0);
        std::partial_sort(sorted.begin(), sorted.begin() + sp.top_k, sorted.end(), by_logit);
        sorted.resize(sp.top_k);
        for (int32_t id : sorted) sum += weight(id);
    } else {
        for (int32_t i = 0; i < n; ++i) sum += wf[i];
        if (sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
            sorted.resize(n);
            std::iota(sorted.begin(), sorted.end(), 0);
        } else {
            // A full 200k sort per row is ~10 ms; only tokens with weight >= w_lo can be inside the cut, so
            // collect those, and widen w_lo until their mass reaches top_p (or the min_p floor is hit).
            const double floor_w = sp.min_p > 0.0f ? sp.min_p : 0.0;
            for (double w_lo = std::max(1e-4, floor_w);; w_lo = (w_lo * 1e-3 > std::max(floor_w, 1e-12)) ? w_lo * 1e-3 : floor_w) {
                const float l_lo = (w_lo > 0.0) ? mx + static_cast<float>(std::log(w_lo) / inv_t) : -FLT_MAX;
                sorted.clear();
                double mass = 0.0;
                for (int32_t i = 0; i < n; ++i) {
                    if (logits[i] >= l_lo) { sorted.push_back(i); mass += wf[i]; }
                }
                if (w_lo <= floor_w || sp.top_p >= 1.0f || mass >= sp.top_p * sum) break;
            }
            std::sort(sorted.begin(), sorted.end(), by_logit);
        }
    }
    std::vector<double> w(sorted.size());
    for (size_t i = 0; i < sorted.size(); ++i) w[i] = weight(sorted[i]);
    size_t cut = sorted.size();
    if (sp.min_p > 0.0f) {
        const double thr = sp.min_p * w[0];
        for (size_t i = 1; i < cut; ++i) {
            if (w[i] < thr) { cut = i; break; }
        }
    }
    if (sp.top_p < 1.0f) {
        double acc = 0.0;
        for (size_t i = 0; i < cut; ++i) {
            acc += w[i] / sum;
            if (acc >= sp.top_p) { cut = i + 1; break; }
        }
    }
    double tot = 0.0;
    for (size_t i = 0; i < cut; ++i) tot += w[i];
    out.ids.assign(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(cut));
    out.probs.resize(cut);
    for (size_t i = 0; i < cut; ++i) out.probs[i] = static_cast<float>(w[i] / tot);
}

void build_masked_target_dist(const float* logits, int n, const std::vector<int32_t>* allowed,
                              const SamplerParams& sp, std::vector<float>& scratch, SparseDist& out) {
    // exp((floor - mx) / T) is exactly 0 for any finite mx >= -softcap and T <= 1e5, in float and in double.
    // std::max is a hardware compare (maxss), which -ffinite-math-only cannot fold away, so -inf maps to the floor.
    constexpr float kFloor = -1e30f;
    scratch.resize(static_cast<size_t>(n));
    int live = 0;
    if (allowed) {
        std::fill(scratch.begin(), scratch.end(), kFloor);
        for (int32_t id : *allowed) {
            if (id < 0 || id >= n) continue;
            scratch[id] = std::max(logits[id], kFloor);
        }
    } else {
        for (int32_t i = 0; i < n; ++i) scratch[i] = std::max(logits[i], kFloor);
    }
    for (int32_t i = 0; i < n; ++i) live += scratch[i] > kFloor;
    if (live == 0) {
        out.ids.assign(1, allowed && !allowed->empty() ? (*allowed)[0] : 0);
        out.probs.assign(1, 1.0f);
        return;
    }
    build_target_dist(scratch.data(), n, sp, out);
    // Floored ids carry weight 0, but SparseDist::sample's rounding fallback returns ids.back(): drop them.
    size_t k = 0;
    for (size_t i = 0; i < out.ids.size(); ++i) {
        if (scratch[out.ids[i]] > kFloor) {
            out.ids[k] = out.ids[i];
            out.probs[k] = out.probs[i];
            ++k;
        }
    }
    out.ids.resize(k);
    out.probs.resize(k);
}

bool speculative_accept_token(const SparseDist& p, const SparseDist& q, int32_t x, std::mt19937_64& rng, int32_t* out) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double px = p.prob_of(x), qx = q.prob_of(x);
    if (qx > 0.0) {
        // px > 0 keeps u == 0 from accepting a token the target cannot emit; the draw stays unconditional so the
        // RNG advances the same way as before.
        const double u = uni(rng);
        if (px > 0.0 && u * qx <= px) {
            *out = x;
            return true;
        }
    }
    // residual max(0, p - q) lives on p's support
    std::vector<double> r(p.ids.size());
    double tot = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        r[i] = std::max(0.0, static_cast<double>(p.probs[i]) - q.prob_of(p.ids[i]));
        tot += r[i];
    }
    if (tot <= 0.0) { // p == q up to rounding: the residual is empty, p itself is the right fallback
        *out = p.sample(uni(rng));
        return false;
    }
    double u = uni(rng) * tot;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        u -= r[i];
        if (u < 0.0) { *out = p.ids[i]; return false; }
    }
    for (size_t i = p.ids.size(); i-- > 0;) {
        if (r[i] > 0.0) { *out = p.ids[i]; break; }
    }
    return false;
}

int speculative_accept_block(const float* rows, int n_vocab, const int32_t* drafts, const SparseDist* q, int d,
                             const SamplerParams& sp, std::mt19937_64& rng, int32_t* next) {
    SparseDist p;
    for (int i = 0; i < d; ++i) {
        build_target_dist(rows + static_cast<size_t>(i) * n_vocab, n_vocab, sp, p);
        if (!speculative_accept_token(p, q[i], drafts[i], rng, next)) return i;
    }
    build_target_dist(rows + static_cast<size_t>(d) * n_vocab, n_vocab, sp, p);
    *next = p.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
    return d;
}

} // namespace inkling
