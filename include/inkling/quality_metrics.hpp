#pragma once

// Q0 quality harness: full-vocabulary comparison of a candidate model's logits against a stored reference run
// (forward KL, top-1 agreement, paired target-token NLL with a seeded bootstrap) and the binary archive that
// carries the reference logits between the two runs. Host-only: no CUDA, so the host tests cover all of it.
// The two runs cannot share a process because two 16 GB models do not fit the GPU together.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling::quality {

// Accumulated in double: the vocabulary is ~200k entries, and a float sum of that many exps loses the tail that
// small KL values live in.
inline double log_sum_exp(const float* x, int n) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(x[i]));
    if (!std::isfinite(mx)) return mx; // all -inf (or +inf present): nothing sensible to normalize
    double se = 0.0;
    for (int i = 0; i < n; ++i) se += std::exp(static_cast<double>(x[i]) - mx);
    return mx + std::log(se);
}

inline void log_softmax(const float* x, int n, std::vector<double>& out) {
    const double lse = log_sum_exp(x, n);
    out.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out[i] = static_cast<double>(x[i]) - lse;
}

inline int argmax(const float* x, int n) {
    return static_cast<int>(std::max_element(x, x + n) - x);
}

inline double token_nll(const float* logits, int n, int target) {
    return log_sum_exp(logits, n) - static_cast<double>(logits[target]);
}

struct TokenCompare {
    double kld = 0.0;      // D_KL(P_ref || Q_cand), nats
    double nll_ref = 0.0;  // -log P_ref(target)
    double nll_cand = 0.0; // -log Q_cand(target)
    bool top1_match = false;
    double delta_nll() const { return nll_cand - nll_ref; }
};

inline TokenCompare compare_token(const float* ref, const float* cand, int n, int target) {
    const double lse_r = log_sum_exp(ref, n);
    const double lse_c = log_sum_exp(cand, n);
    double kld = 0.0;
    for (int i = 0; i < n; ++i) {
        const double lp = static_cast<double>(ref[i]) - lse_r;
        const double p = std::exp(lp);
        // p underflows to exactly 0 below ~e^-745; skipping it also keeps -inf ref logits from producing 0 * inf.
        if (p == 0.0) continue;
        kld += p * (lp - (static_cast<double>(cand[i]) - lse_c));
    }
    TokenCompare r;
    r.kld = kld > 0.0 ? kld : 0.0; // KL >= 0; tiny negatives are rounding of identical distributions
    r.nll_ref = lse_r - static_cast<double>(ref[target]);
    r.nll_cand = lse_c - static_cast<double>(cand[target]);
    r.top1_match = argmax(ref, n) == argmax(cand, n);
    return r;
}

inline uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u); // rounds past 65504: overflow to inf
    if (ax < 0x38800000u) {                                              // half subnormal or zero
        if (ax < 0x33000000u) return static_cast<uint16_t>(sign);        // below half the smallest subnormal
        const uint32_t mant = (ax & 0x7fffffu) | 0x800000u;
        const int shift = 126 - static_cast<int>(ax >> 23); // 14..24
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = ((ax >> 13) - (112u << 10)); // rebias exponent 127 -> 15
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h; // carry into the exponent is the correct rounding
    return static_cast<uint16_t>(sign | h);
}

inline float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0x1fu) {
        x = sign | 0x7f800000u | (mant << 13);
    } else if (exp != 0) {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (mant == 0) {
        x = sign;
    } else { // subnormal: normalize
        int e = -1;
        uint32_t m = mant;
        do { m <<= 1; ++e; } while ((m & 0x400u) == 0);
        x = sign | ((112u - static_cast<uint32_t>(e)) << 23) | ((m & 0x3ffu) << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// SplitMix64: tiny, seedable and identical on every platform, so a bootstrap CI is reproducible bit for bit.
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    size_t below(size_t n) { // Lemire's multiply-shift; the bias at n << 2^64 is far below bootstrap noise
        return static_cast<size_t>((static_cast<unsigned __int128>(next()) * n) >> 64);
    }
};

// Linear interpolation between order statistics (numpy's default), on an already sorted vector.
inline double quantile_sorted(const std::vector<double>& v, double q) {
    if (v.empty()) return 0.0;
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

struct KldSummary {
    double mean = 0.0, p50 = 0.0, p95 = 0.0, p99 = 0.0, max = 0.0;
};

inline KldSummary summarize_kld(std::vector<double> v) {
    KldSummary s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    std::sort(v.begin(), v.end());
    s.mean = sum / static_cast<double>(v.size());
    s.p50 = quantile_sorted(v, 0.50);
    s.p95 = quantile_sorted(v, 0.95);
    s.p99 = quantile_sorted(v, 0.99);
    s.max = v.back();
    return s;
}

// Percentile CI of the relative NLL change sum(nll_cand) / sum(nll_ref) - 1 (token-weighted, the same quantity as
// the point estimate) and of the PPL change exp(mean delta) - 1.
struct PairedBootstrapResult {
    std::string unit; // "doc" (resample whole sequences) or "token"
    int n_units = 0;
    int n_resamples = 0;
    double delta_nll_rel_ci95_low = 0.0, delta_nll_rel_ci95_high = 0.0;
    double ppl_rel_ci95_low = 0.0, ppl_rel_ci95_high = 0.0;
};

struct UnitSums {
    double nll_ref = 0.0, nll_cand = 0.0;
    double n = 0.0;
};

inline PairedBootstrapResult paired_bootstrap(const std::vector<UnitSums>& units, const std::string& unit_name,
                                              int n_resamples, uint64_t seed) {
    PairedBootstrapResult r;
    r.unit = unit_name;
    r.n_units = static_cast<int>(units.size());
    r.n_resamples = n_resamples;
    if (units.empty() || n_resamples <= 0) return r;
    SplitMix64 rng(seed);
    std::vector<double> rel, ppl;
    rel.reserve(static_cast<size_t>(n_resamples));
    ppl.reserve(static_cast<size_t>(n_resamples));
    for (int b = 0; b < n_resamples; ++b) {
        UnitSums t;
        for (size_t k = 0; k < units.size(); ++k) {
            const UnitSums& u = units[rng.below(units.size())];
            t.nll_ref += u.nll_ref;
            t.nll_cand += u.nll_cand;
            t.n += u.n;
        }
        rel.push_back(t.nll_ref > 0.0 ? t.nll_cand / t.nll_ref - 1.0 : 0.0);
        ppl.push_back(t.n > 0.0 ? std::exp((t.nll_cand - t.nll_ref) / t.n) - 1.0 : 0.0);
    }
    std::sort(rel.begin(), rel.end());
    std::sort(ppl.begin(), ppl.end());
    r.delta_nll_rel_ci95_low = quantile_sorted(rel, 0.025);
    r.delta_nll_rel_ci95_high = quantile_sorted(rel, 0.975);
    r.ppl_rel_ci95_low = quantile_sorted(ppl, 0.025);
    r.ppl_rel_ci95_high = quantile_sorted(ppl, 0.975);
    return r;
}

struct QualitySummary {
    int n_tokens = 0;
    int n_docs = 0;
    KldSummary kld;
    double mean_nll_ref = 0.0, mean_nll_cand = 0.0;
    double ppl_ref = 0.0, ppl_cand = 0.0;
    double delta_nll_mean = 0.0; // nats per token
    double delta_nll_rel = 0.0;  // (mean_nll_cand - mean_nll_ref) / mean_nll_ref
    double ppl_rel = 0.0;        // ppl_cand / ppl_ref - 1
    double top1_rate = 0.0;
    std::optional<PairedBootstrapResult> boot_doc; // needs >= 2 docs
    PairedBootstrapResult boot_token;
    // Upper 95% bound the gate uses: the larger of the doc- and token-level bounds. Tokens within one sequence are
    // correlated, so the token bootstrap alone is too narrow; with very few docs the doc bootstrap is coarse.
    double delta_nll_rel_upper95() const {
        double u = boot_token.delta_nll_rel_ci95_high;
        if (boot_doc) u = std::max(u, boot_doc->delta_nll_rel_ci95_high);
        return u;
    }
};

// Per-token records, grouped by doc id (0-based, dense) so the bootstrap can resample whole sequences.
class QualityAccumulator {
public:
    void add(int doc_id, const TokenCompare& t) {
        if (doc_id < 0) throw std::invalid_argument("QualityAccumulator: negative doc_id");
        doc_.push_back(doc_id);
        kld_.push_back(t.kld);
        nll_ref_.push_back(t.nll_ref);
        nll_cand_.push_back(t.nll_cand);
        top1_.push_back(t.top1_match ? 1 : 0);
        n_docs_ = std::max(n_docs_, doc_id + 1);
    }
    size_t size() const { return kld_.size(); }
    int n_docs() const { return n_docs_; }

    // Docs that received no tokens are dropped from the doc bootstrap rather than resampled as empty units.
    std::vector<UnitSums> doc_sums() const {
        std::vector<UnitSums> d(static_cast<size_t>(n_docs_));
        for (size_t i = 0; i < kld_.size(); ++i) {
            UnitSums& u = d[static_cast<size_t>(doc_[i])];
            u.nll_ref += nll_ref_[i];
            u.nll_cand += nll_cand_[i];
            u.n += 1.0;
        }
        d.erase(std::remove_if(d.begin(), d.end(), [](const UnitSums& u) { return u.n == 0.0; }), d.end());
        return d;
    }

    // Per-doc KLD mean and relative NLL change, for locating which slice of the corpus regressed.
    struct DocRow {
        int n = 0;
        double kld_mean = 0.0, nll_ref = 0.0, nll_cand = 0.0, top1_rate = 0.0;
    };
    std::vector<DocRow> doc_rows() const {
        std::vector<DocRow> d(static_cast<size_t>(n_docs_));
        for (size_t i = 0; i < kld_.size(); ++i) {
            DocRow& r = d[static_cast<size_t>(doc_[i])];
            ++r.n;
            r.kld_mean += kld_[i];
            r.nll_ref += nll_ref_[i];
            r.nll_cand += nll_cand_[i];
            r.top1_rate += top1_[i];
        }
        for (DocRow& r : d) {
            if (r.n == 0) continue;
            r.kld_mean /= r.n;
            r.nll_ref /= r.n;
            r.nll_cand /= r.n;
            r.top1_rate /= r.n;
        }
        return d;
    }

    QualitySummary summarize(int n_resamples = 2000, uint64_t seed = 0x51u) const {
        QualitySummary s;
        s.n_tokens = static_cast<int>(kld_.size());
        if (kld_.empty()) return s;
        s.kld = summarize_kld(kld_);
        double sr = 0.0, sc = 0.0, t1 = 0.0;
        std::vector<UnitSums> tok(kld_.size());
        for (size_t i = 0; i < kld_.size(); ++i) {
            sr += nll_ref_[i];
            sc += nll_cand_[i];
            t1 += top1_[i];
            tok[i] = {nll_ref_[i], nll_cand_[i], 1.0};
        }
        const double n = static_cast<double>(kld_.size());
        s.mean_nll_ref = sr / n;
        s.mean_nll_cand = sc / n;
        s.ppl_ref = std::exp(s.mean_nll_ref);
        s.ppl_cand = std::exp(s.mean_nll_cand);
        s.delta_nll_mean = s.mean_nll_cand - s.mean_nll_ref;
        s.delta_nll_rel = s.mean_nll_ref > 0.0 ? s.delta_nll_mean / s.mean_nll_ref : 0.0;
        s.ppl_rel = std::exp(s.delta_nll_mean) - 1.0;
        s.top1_rate = t1 / n;
        const std::vector<UnitSums> docs = doc_sums();
        s.n_docs = static_cast<int>(docs.size());
        s.boot_token = paired_bootstrap(tok, "token", n_resamples, seed);
        if (docs.size() >= 2) s.boot_doc = paired_bootstrap(docs, "doc", n_resamples, seed ^ 0xd0c5u);
        return s;
    }

private:
    std::vector<int> doc_;
    std::vector<double> kld_, nll_ref_, nll_cand_;
    std::vector<uint8_t> top1_;
    int n_docs_ = 0;
};

// User-locked thresholds for non-lossless changes (fable_3track_plan.md §4.6).
struct GateThresholds {
    double kld_mean_max = 0.010;
    double kld_p99_max = 0.10;
    double delta_nll_rel_upper95_max = 0.005;
    double top1_rate_min = 0.985;
};

struct GateResult {
    bool kld_mean_ok = false;
    bool kld_p99_ok = false;
    bool delta_nll_ok = false;
    bool top1_ok = false;
    bool pass() const { return kld_mean_ok && kld_p99_ok && delta_nll_ok && top1_ok; }
};

inline GateResult evaluate_gate1(const QualitySummary& s, const GateThresholds& t = {}) {
    GateResult g;
    if (s.n_tokens == 0) return g; // nothing measured is not a pass
    g.kld_mean_ok = s.kld.mean <= t.kld_mean_max;
    g.kld_p99_ok = s.kld.p99 <= t.kld_p99_max;
    g.delta_nll_ok = s.delta_nll_rel_upper95() <= t.delta_nll_rel_upper95_max;
    g.top1_ok = s.top1_rate >= t.top1_rate_min;
    return g;
}

// Reference logit archive layout (little-endian):
//   char[8] "INKQLOG1" | u32 version | u32 dtype | u32 n_vocab | u32 n_docs | u64 n_tokens | u64 n_rows | u64 hash
//   u32 doc_len[n_docs] | i32 tokens[n_tokens] | rows: n_rows x n_vocab of dtype
// Row r of doc d is the logit vector at position i (0 <= i < doc_len - 1); its target is tokens[d][i + 1], so
// n_rows = sum(doc_len - 1). The tokens are stored so the comparison run can prove it saw the same sequences.

enum class LogitDType : uint32_t { F32 = 0, F16 = 1 };

inline size_t dtype_bytes(LogitDType t) { return t == LogitDType::F16 ? 2 : 4; }

inline LogitDType parse_logit_dtype(const std::string& s) {
    if (s == "f16" || s == "fp16") return LogitDType::F16;
    if (s == "f32" || s == "fp32") return LogitDType::F32;
    throw std::runtime_error("logit dtype must be f16 or f32, got '" + s + "'");
}

// FNV-1a 64 over (n_vocab, doc count, each doc's length and tokens).
inline uint64_t token_sequence_hash(const std::vector<std::vector<int32_t>>& docs, uint32_t n_vocab) {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&h](uint32_t v) {
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 0x100000001b3ULL;
        }
    };
    mix(n_vocab);
    mix(static_cast<uint32_t>(docs.size()));
    for (const auto& d : docs) {
        mix(static_cast<uint32_t>(d.size()));
        for (int32_t t : d) mix(static_cast<uint32_t>(t));
    }
    return h;
}

inline uint64_t archive_rows(const std::vector<std::vector<int32_t>>& docs) {
    uint64_t r = 0;
    for (const auto& d : docs) r += d.size() >= 1 ? d.size() - 1 : 0;
    return r;
}

struct LogitArchiveHeader {
    static constexpr char kMagic[9] = "INKQLOG1";
    static constexpr uint32_t kVersion = 1;
    LogitDType dtype = LogitDType::F16;
    uint32_t n_vocab = 0;
    uint64_t n_rows = 0;
    uint64_t hash = 0;
    std::vector<std::vector<int32_t>> docs;
};

namespace detail {
template <class T> void put(std::ofstream& o, const T& v) { o.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <class T> T get(std::ifstream& i, const std::string& path) {
    T v{};
    if (!i.read(reinterpret_cast<char*>(&v), sizeof(T))) throw std::runtime_error(path + ": truncated archive header");
    return v;
}
} // namespace detail

class LogitArchiveWriter {
public:
    LogitArchiveWriter(const std::string& path, const std::vector<std::vector<int32_t>>& docs, uint32_t n_vocab,
                       LogitDType dtype)
        : path_(path), out_(path, std::ios::binary | std::ios::trunc), n_vocab_(n_vocab), dtype_(dtype),
          expected_rows_(archive_rows(docs)) {
        if (!out_) throw std::runtime_error(path + ": cannot open for writing");
        uint64_t n_tokens = 0;
        for (const auto& d : docs) n_tokens += d.size();
        out_.write(LogitArchiveHeader::kMagic, 8);
        detail::put(out_, LogitArchiveHeader::kVersion);
        detail::put(out_, static_cast<uint32_t>(dtype));
        detail::put(out_, n_vocab);
        detail::put(out_, static_cast<uint32_t>(docs.size()));
        detail::put(out_, n_tokens);
        detail::put(out_, expected_rows_);
        detail::put(out_, token_sequence_hash(docs, n_vocab));
        for (const auto& d : docs) detail::put(out_, static_cast<uint32_t>(d.size()));
        for (const auto& d : docs) out_.write(reinterpret_cast<const char*>(d.data()), d.size() * sizeof(int32_t));
        if (dtype_ == LogitDType::F16) buf_.resize(n_vocab);
    }

    void write_row(const float* logits) {
        if (rows_ >= expected_rows_) throw std::runtime_error(path_ + ": more rows than the header declares");
        if (dtype_ == LogitDType::F32) {
            out_.write(reinterpret_cast<const char*>(logits), static_cast<std::streamsize>(n_vocab_) * 4);
        } else {
            for (uint32_t i = 0; i < n_vocab_; ++i) buf_[i] = float_to_half(logits[i]);
            out_.write(reinterpret_cast<const char*>(buf_.data()), static_cast<std::streamsize>(n_vocab_) * 2);
        }
        ++rows_;
    }

    // Throws unless every declared row was written: a short archive would silently shrink the comparison.
    void finish() {
        if (rows_ != expected_rows_) {
            throw std::runtime_error(path_ + ": wrote " + std::to_string(rows_) + " rows, header declares " +
                                     std::to_string(expected_rows_));
        }
        out_.flush();
        if (!out_) throw std::runtime_error(path_ + ": write failed");
        out_.close();
    }

    uint64_t rows_written() const { return rows_; }

private:
    std::string path_;
    std::ofstream out_;
    uint32_t n_vocab_;
    LogitDType dtype_;
    uint64_t expected_rows_;
    uint64_t rows_ = 0;
    std::vector<uint16_t> buf_;
};

class LogitArchiveReader {
public:
    explicit LogitArchiveReader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error(path + ": cannot open");
        char magic[8];
        if (!in_.read(magic, 8) || std::memcmp(magic, LogitArchiveHeader::kMagic, 8) != 0) {
            throw std::runtime_error(path + ": not an INKQLOG1 logit archive");
        }
        const uint32_t ver = detail::get<uint32_t>(in_, path);
        if (ver != LogitArchiveHeader::kVersion) throw std::runtime_error(path + ": unsupported archive version");
        const uint32_t dt = detail::get<uint32_t>(in_, path);
        if (dt > 1) throw std::runtime_error(path + ": unknown logit dtype");
        h_.dtype = static_cast<LogitDType>(dt);
        h_.n_vocab = detail::get<uint32_t>(in_, path);
        const uint32_t n_docs = detail::get<uint32_t>(in_, path);
        const uint64_t n_tokens = detail::get<uint64_t>(in_, path);
        h_.n_rows = detail::get<uint64_t>(in_, path);
        h_.hash = detail::get<uint64_t>(in_, path);
        std::vector<uint32_t> lens(n_docs);
        uint64_t sum = 0;
        for (auto& l : lens) {
            l = detail::get<uint32_t>(in_, path);
            sum += l;
        }
        if (sum != n_tokens) throw std::runtime_error(path + ": doc lengths do not add up to the token count");
        h_.docs.resize(n_docs);
        for (uint32_t d = 0; d < n_docs; ++d) {
            h_.docs[d].resize(lens[d]);
            if (!in_.read(reinterpret_cast<char*>(h_.docs[d].data()), lens[d] * sizeof(int32_t))) {
                throw std::runtime_error(path + ": truncated token table");
            }
        }
        if (archive_rows(h_.docs) != h_.n_rows) throw std::runtime_error(path + ": row count does not match docs");
        if (token_sequence_hash(h_.docs, h_.n_vocab) != h_.hash) throw std::runtime_error(path + ": token hash mismatch");
        if (h_.dtype == LogitDType::F16) buf_.resize(h_.n_vocab);
    }

    const LogitArchiveHeader& header() const { return h_; }

    // Throws with the first difference, so a changed tokenizer, chat template or corpus is caught before any
    // logits are compared.
    void verify_matches(const std::vector<std::vector<int32_t>>& docs, uint32_t n_vocab) const {
        if (n_vocab != h_.n_vocab) {
            throw std::runtime_error(path_ + ": vocab " + std::to_string(h_.n_vocab) + " != model vocab " +
                                     std::to_string(n_vocab));
        }
        if (docs.size() != h_.docs.size()) {
            throw std::runtime_error(path_ + ": archive has " + std::to_string(h_.docs.size()) + " sequences, corpus " +
                                     std::to_string(docs.size()));
        }
        for (size_t d = 0; d < docs.size(); ++d) {
            if (docs[d] == h_.docs[d]) continue;
            throw std::runtime_error(path_ + ": sequence " + std::to_string(d) + " differs (" +
                                     std::to_string(h_.docs[d].size()) + " archived tokens vs " +
                                     std::to_string(docs[d].size()) + " now)");
        }
    }

    // Reads the next row as float32 (F16 archives are widened).
    void read_row(float* out) {
        if (rows_ >= h_.n_rows) throw std::runtime_error(path_ + ": read past the last row");
        const std::streamsize n = h_.n_vocab;
        if (h_.dtype == LogitDType::F32) {
            if (!in_.read(reinterpret_cast<char*>(out), n * 4)) throw std::runtime_error(path_ + ": truncated logits");
        } else {
            if (!in_.read(reinterpret_cast<char*>(buf_.data()), n * 2)) {
                throw std::runtime_error(path_ + ": truncated logits");
            }
            for (uint32_t i = 0; i < h_.n_vocab; ++i) out[i] = half_to_float(buf_[i]);
        }
        ++rows_;
    }

private:
    std::string path_;
    std::ifstream in_;
    LogitArchiveHeader h_;
    uint64_t rows_ = 0;
    std::vector<uint16_t> buf_;
};

// Rounds logits through the archive's storage type. The comparison applies it to the candidate so both sides carry
// the same quantization: an unchanged engine then compares bit-identical rows (KLD exactly 0) instead of measuring
// F16 rounding noise (~1e-5 nat).
inline void round_through(LogitDType t, float* x, size_t n) {
    if (t != LogitDType::F16) return;
    for (size_t i = 0; i < n; ++i) x[i] = half_to_float(float_to_half(x[i]));
}

inline std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    char b[40];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

inline std::string bootstrap_json(const PairedBootstrapResult& b) {
    return "{\"unit\":\"" + b.unit + "\",\"n_units\":" + std::to_string(b.n_units) +
           ",\"n_resamples\":" + std::to_string(b.n_resamples) +
           ",\"delta_nll_rel_ci95_low\":" + json_num(b.delta_nll_rel_ci95_low) +
           ",\"delta_nll_rel_ci95_high\":" + json_num(b.delta_nll_rel_ci95_high) +
           ",\"ppl_rel_ci95_low\":" + json_num(b.ppl_rel_ci95_low) +
           ",\"ppl_rel_ci95_high\":" + json_num(b.ppl_rel_ci95_high) + "}";
}

inline std::string summary_json(const QualitySummary& s, const GateResult& g, const GateThresholds& t = {}) {
    std::string j = "{\"n_tokens\":" + std::to_string(s.n_tokens) + ",\"n_docs\":" + std::to_string(s.n_docs);
    j += ",\"kld\":{\"mean\":" + json_num(s.kld.mean) + ",\"p50\":" + json_num(s.kld.p50) +
         ",\"p95\":" + json_num(s.kld.p95) + ",\"p99\":" + json_num(s.kld.p99) + ",\"max\":" + json_num(s.kld.max) + "}";
    j += ",\"mean_nll_ref\":" + json_num(s.mean_nll_ref) + ",\"mean_nll_cand\":" + json_num(s.mean_nll_cand);
    j += ",\"ppl_ref\":" + json_num(s.ppl_ref) + ",\"ppl_cand\":" + json_num(s.ppl_cand);
    j += ",\"delta_nll_mean\":" + json_num(s.delta_nll_mean) + ",\"delta_nll_rel\":" + json_num(s.delta_nll_rel);
    j += ",\"ppl_rel\":" + json_num(s.ppl_rel) + ",\"top1_rate\":" + json_num(s.top1_rate);
    j += ",\"bootstrap_token\":" + bootstrap_json(s.boot_token);
    j += ",\"bootstrap_doc\":" + (s.boot_doc ? bootstrap_json(*s.boot_doc) : std::string("null"));
    j += ",\"delta_nll_rel_upper95\":" + json_num(s.delta_nll_rel_upper95());
    auto b = [](bool v) { return v ? std::string("true") : std::string("false"); };
    j += ",\"gate1\":{\"pass\":" + b(g.pass()) + ",\"kld_mean_ok\":" + b(g.kld_mean_ok) +
         ",\"kld_p99_ok\":" + b(g.kld_p99_ok) + ",\"delta_nll_ok\":" + b(g.delta_nll_ok) +
         ",\"top1_ok\":" + b(g.top1_ok) + ",\"thresholds\":{\"kld_mean_max\":" + json_num(t.kld_mean_max) +
         ",\"kld_p99_max\":" + json_num(t.kld_p99_max) +
         ",\"delta_nll_rel_upper95_max\":" + json_num(t.delta_nll_rel_upper95_max) +
         ",\"top1_rate_min\":" + json_num(t.top1_rate_min) + "}}}";
    return j;
}

} // namespace inkling::quality
