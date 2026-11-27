// Exact speculative verification on the GPU (launch_speculative_verify, kernels.cuh). Every row r of the block is
// judged on its own with seed row_seeds[r]; the target distribution is build_target_dist's, in double.
//   top_k / top_p (sorted cut):  cand (64 CTAs x rows): total mass + compaction of every token above a weight floor
//                                                        (raised once more, cand_raised, when too many clear it)
//                                sort (1 CTA per row):   sort, top_k -> min_p -> top_p cut, accept test, inverse-CDF
//                                                        sample of the residual (or of p for the bonus row)
//   temperature / min_p only:    full (64 CTAs x rows):  the kept mass of each of 64 contiguous vocabulary chunks, with
//                                                        and without the draft's q tokens
//                                finish (1 CTA per row): the <= 64 q tokens exactly, accept test, then an inverse-CDF
//                                                        pick of a chunk from the partial sums and of a token by one
//                                                        scan of that chunk
// The second path reads the whole vocabulary and never falls back: outside q the residual max(0, p - q) is p itself,
// so its mass per chunk is the chunk's kept mass without the q tokens. Vocabulary passes work in float (Turing runs
// FP64 at 1/32 rate) with compensated sums added in double, as build_target_dist's own float-exp total.
#include "common.cuh"
#include "kernels.cuh"
#include "sampler_common.cuh"
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace inkling {
namespace cuda {

namespace {

constexpr int kSvBlocks = 64;
constexpr int kSvThreads = 256;

// Independent streams of a row seed: acceptance draw, inverse-CDF draw.
constexpr uint64_t kAcceptStream = 0xA0761D6478BD642FULL;
constexpr uint64_t kSampleStream = 0xE7037ED1A0B428DBULL;
// Sorted path: when more than kSampMaxCand tokens clear the candidate floor, the floor is raised by 10x up to
// kSvLevels times (to the lowest one that fits) and the row compacted again; k_sv_sort checks the cut still fits.
constexpr int kSvLevels = 4;
// Vocabulary chunk of one full-path CTA, scanned by one 1024-thread CTA in finish (4 tokens per thread).
constexpr int kSvChunkMax = kSampP3Threads * 4;

struct SvRow {
    double bsum[kSvBlocks];  // per-CTA mass (total for the top_p reference, or the kept mass of a chunk)
    double bnq[kSvBlocks];   // full path: the chunk's kept mass outside q
    // sorted path: candidates above the floor (re-armed by k_sv_sort), and the counts above the raised floors
    unsigned int cnt, cnt_raised;
    int32_t lvl_cnt[kSvBlocks][kSvLevels];
    int32_t cand_ids[kSampMaxCand];
    float cand_vals[kSampMaxCand];
};

struct SvScratch {
    float bmax[kSpecVerifyMaxRows * kSvBlocks]; // d_argmax == nullptr: k_softcap_argmax_p1 partials, row-major
    int32_t bids[kSpecVerifyMaxRows * kSvBlocks];
    SvRow rows[1];
};

__device__ __forceinline__ uint64_t sv_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// [0, 1), 53 bits
__device__ __forceinline__ double sv_uniform(uint64_t x) {
    return static_cast<double>(sv_mix(x) >> 11) * (1.0 / 9007199254740992.0);
}

// Compensated (Neumaier) float sum of one thread's terms: the rounding of a float sum without FP64 adds per term
// (Turing runs FP64 at 1/32 rate); the partials are added in double.
struct SvSum {
    float s = 0.0f, c = 0.0f;
    __device__ __forceinline__ void add(float x) {
        const float t = s + x;
        c += (fabsf(s) >= fabsf(x)) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    __device__ __forceinline__ double value() const { return static_cast<double>(s) + static_cast<double>(c); }
};

__device__ __forceinline__ double sv_warp_sum(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

static_assert(kSvBlocks == 64 && kSpecVerifyMaxCand == 64, "SvScan64 holds one chunk partial / q candidate per slot");

// Inclusive scan of 64 values over one warp (lane l holds v[2l], v[2l + 1]); every lane gets the total.
struct SvScan64 {
    double v0, v1, excl, c0, c1, total;
    __device__ __forceinline__ void init(const double* v) {
        const int lane = threadIdx.x & 31;
        v0 = v[2 * lane];
        v1 = v[2 * lane + 1];
        double incl = v0 + v1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double o = __shfl_up_sync(0xffffffff, incl, off);
            if (lane >= off) incl += o;
        }
        excl = __shfl_up_sync(0xffffffff, incl, 1);
        if (lane == 0) excl = 0.0;
        c0 = excl + v0;
        c1 = c0 + v1;
        total = __shfl_sync(0xffffffff, c1, 31);
    }
    // The first k with t < cumulative_k and *rem = t - cumulative_{k-1}; when rounding leaves t past the end, the
    // last k with v_k > 0 and *rem = its whole value (the caller's scan then clamps to its last positive token).
    __device__ __forceinline__ int find(double t, double* rem) const {
        const bool h0 = t < c0, h1 = t < c1;
        const unsigned int m = __ballot_sync(0xffffffff, h0 || h1);
        if (m) {
            const int L = __ffs(m) - 1;
            const bool first = __shfl_sync(0xffffffff, h0, L);
            const double prev = __shfl_sync(0xffffffff, first ? excl : c0, L);
            *rem = t - prev;
            return 2 * L + (first ? 0 : 1);
        }
        const unsigned int pm = __ballot_sync(0xffffffff, v0 > 0.0 || v1 > 0.0);
        const int L = pm ? 31 - __clz(pm) : 0;
        const bool second = __shfl_sync(0xffffffff, v1 > 0.0, L);
        *rem = __shfl_sync(0xffffffff, second ? v1 : v0, L);
        return 2 * L + (second ? 1 : 0);
    }
};

// Row max of the d + 1 rows: the verify argmax when given, else the k_softcap_argmax_p1 partials. Every thread
// gets it (one __syncthreads inside).
__device__ __forceinline__ float sv_row_max(const float* row, const int32_t* d_argmax, const SvScratch* s, int r) {
    __shared__ float s_gmax;
    if (threadIdx.x < 32) {
        float g;
        if (d_argmax) {
            g = row[d_argmax[r]];
        } else {
            const float* bm = s->bmax + r * kSvBlocks;
            g = warp_reduce_max(fmaxf(bm[threadIdx.x], bm[threadIdx.x + 32]));
        }
        if (threadIdx.x == 0) s_gmax = g;
    }
    __syncthreads();
    return s_gmax;
}

// What build_target_dist keeps on the temperature / min_p path: the top token and every w >= min_p (w[0] = 1), with
// w compared in double. The float weight wf = expf((v - gmax) / T) is within ~1e-6 (relative) of the double one, so
// only a weight within 1e-5 of min_p needs the double exp to decide.
__device__ __forceinline__ bool sv_kept_fast(float v, float gmax, float wf, double inv_td, float min_p) {
    if (min_p <= 0.0f || v == gmax || wf > min_p * 1.00001f) return true;
    if (wf < min_p * 0.99999f) return false;
    return exp(static_cast<double>(v - gmax) * inv_td) >= static_cast<double>(min_p);
}

__device__ __forceinline__ void sv_write(SpecVerifyResult* res, int r, int accepted, int32_t tok, int fallback) {
    res->accepted_flag[r] = accepted;
    res->sample_tok[r] = tok;
    res->fallback[r] = fallback;
}

// ---- sorted path (top_k / top_p) ----

// Weight floor of the candidates relative to the top token: top_k + top_p reads the whole top_k set's mass, so it
// collects down to kSampWeightFloor even when min_p cuts higher. level > 0: raised by 10^level.
__device__ __forceinline__ float sv_cand_floor(int top_k, float top_p, float min_p, int level) {
    const float w_lo = (top_k > 0 && top_p < 1.0f) ? kSampWeightFloor : fmaxf(min_p, kSampWeightFloor);
    return w_lo * exp10f(static_cast<float>(level));
}

// Logit threshold of a floor: 0.25% weight margin so float rounding never drops a token the exact double test in
// k_sv_sort would keep (as k_samp_p2).
__device__ __forceinline__ float sv_cand_cut(float gmax, float temperature, float w) {
    return gmax + temperature * (logf(w) - 2.5e-3f);
}

// The lowest floor whose candidates fit (0: the base floor), or -1. Same answer in every kernel that asks.
__device__ __forceinline__ int sv_cand_level(const SvRow* R) {
    if (R->cnt <= static_cast<unsigned int>(kSampMaxCand)) return 0;
    for (int l = 0; l < kSvLevels; ++l) {
        int c = 0;
        for (int b = 0; b < kSvBlocks; ++b) c += R->lvl_cnt[b][l];
        if (c > 0 && c <= kSampMaxCand) return l + 1;
    }
    return -1;
}

// Ballot-compacts the tokens with v >= cut into the row's candidate arrays through *cnt (all lanes of the warp call).
__device__ __forceinline__ void sv_compact(SvRow* R, unsigned int* cnt, bool keep, int i, float v) {
    const int lane = threadIdx.x & 31;
    const unsigned int m = __ballot_sync(0xffffffff, keep);
    if (!m) return;
    unsigned int slot0 = 0;
    if (lane == 0) slot0 = atomicAdd(cnt, __popc(m));
    slot0 = __shfl_sync(0xffffffff, slot0, 0);
    if (keep) {
        const unsigned int slot = slot0 + __popc(m & ((1u << lane) - 1u));
        if (slot < kSampMaxCand) { R->cand_ids[slot] = i; R->cand_vals[slot] = v; }
    }
}

__global__ void __launch_bounds__(kSvThreads) k_sv_cand(const float* __restrict__ logits, int n_vocab,
                                                       int64_t row_stride, const int32_t* __restrict__ d_argmax,
                                                       float temperature, int top_k, float top_p, float min_p,
                                                       SvScratch* __restrict__ s) {
    __shared__ double s_red[32];
    __shared__ int s_ired[32];
    const int r = blockIdx.y, tid = threadIdx.x;
    const float* row = logits + r * row_stride;
    SvRow* R = s->rows + r;
    const float gmax = sv_row_max(row, d_argmax, s, r);
    const float inv_t = 1.0f / temperature;
    float cut[kSvLevels + 1];
#pragma unroll
    for (int l = 0; l <= kSvLevels; ++l) cut[l] = sv_cand_cut(gmax, temperature, sv_cand_floor(top_k, top_p, min_p, l));
    // The top_p reference is the whole vocabulary's mass only without top_k.
    const bool need_total = top_k <= 0 && top_p < 1.0f;

    SvSum esum;
    int lc[kSvLevels] = {};
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n_vocab; base += stride) {
        const int i = base + tid;
        const bool valid = i < n_vocab;
        const float v = valid ? row[i] : -FLT_MAX;
        // build_target_dist's top_p reference sums float exps too
        if (valid && need_total) esum.add(expf((v - gmax) * inv_t));
#pragma unroll
        for (int l = 0; l < kSvLevels; ++l) lc[l] += v >= cut[l + 1];
        sv_compact(R, &R->cnt, valid && v >= cut[0], i, v);
    }
#pragma unroll
    for (int l = 0; l < kSvLevels; ++l) {
        const int c = samp_block_sum(lc[l], s_ired);
        if (tid == 0) R->lvl_cnt[blockIdx.x][l] = c;
    }
    if (need_total) {
        const double tot = samp_block_sum(esum.value(), s_red);
        if (tid == 0) R->bsum[blockIdx.x] = tot;
    }
}

// Second compaction at the raised floor, only for rows whose base floor overflowed.
__global__ void __launch_bounds__(kSvThreads) k_sv_cand_raised(const float* __restrict__ logits, int n_vocab,
                                                              int64_t row_stride, const int32_t* __restrict__ d_argmax,
                                                              float temperature, int top_k, float top_p, float min_p,
                                                              SvScratch* __restrict__ s) {
    const int r = blockIdx.y, tid = threadIdx.x;
    SvRow* R = s->rows + r;
    const int level = sv_cand_level(R);
    if (level <= 0) return;
    const float* row = logits + r * row_stride;
    const float gmax = sv_row_max(row, d_argmax, s, r);
    const float cut = sv_cand_cut(gmax, temperature, sv_cand_floor(top_k, top_p, min_p, level));
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n_vocab; base += stride) {
        const int i = base + tid;
        const bool valid = i < n_vocab;
        const float v = valid ? row[i] : -FLT_MAX;
        sv_compact(R, &R->cnt_raised, valid && v >= cut, i, v);
    }
}

__global__ void __launch_bounds__(kSampP3Threads) k_sv_sort(const float* __restrict__ logits, int64_t row_stride,
                                                           const int32_t* __restrict__ d_argmax, int d,
                                                           float temperature, int top_k, float top_p, float min_p,
                                                           const SpecVerifyRequest* __restrict__ req,
                                                           SpecVerifyResult* __restrict__ res, SvScratch* __restrict__ s) {
    constexpr int kPer = kSampMaxCand / kSampP3Threads;
    __shared__ uint64_t s_key[kSampMaxCand];
    __shared__ double s_scan[32];
    __shared__ int s_ired[32];
    __shared__ int32_t s_qid[kSpecVerifyMaxCand];
    __shared__ float s_qp[kSpecVerifyMaxCand];
    __shared__ double s_total, s_ref, s_z, s_px, s_qx;
    __shared__ unsigned int s_cnt;
    __shared__ int s_level, s_cut_topp, s_pick, s_last;
    const int r = blockIdx.x, tid = threadIdx.x;
    SvRow* R = s->rows + r;
    const float gmax = sv_row_max(logits + r * row_stride, d_argmax, s, r);
    const bool draft_row = r < d;
    const int q_len = draft_row ? req->q_len[r] : 0;
    if (tid < 32) {
        const double tot = (top_k <= 0 && top_p < 1.0f) ? sv_warp_sum(R->bsum[tid] + R->bsum[tid + 32]) : 0.0;
        if (tid == 0) {
            const int level = sv_cand_level(R);
            s_total = tot;
            s_level = level;
            s_cnt = level > 0 ? R->cnt_raised : R->cnt;
            R->cnt = R->cnt_raised = 0;
        }
    }
    if (tid < q_len) { s_qid[tid] = req->q_ids[r][tid]; s_qp[tid] = req->q_probs[r][tid]; }
    __syncthreads();
    const int cnt = static_cast<int>(s_cnt);
    const double total_exp = s_total;
    // Candidates hold the whole min_p set when min_p is at or above their floor.
    const bool minp_bounded = s_level >= 0 && min_p >= sv_cand_floor(top_k, top_p, min_p, s_level);
    // top_k > cnt: the top_k set reaches below the candidate floor. Only harmless when nothing reads its mass
    // (no top_p) and min_p cuts above the floor anyway.
    const bool topk_short = top_k > 0 && cnt < top_k && !(top_p >= 1.0f && minp_bounded);
    if (s_level < 0 || cnt > kSampMaxCand || cnt == 0 || topk_short) {
        if (tid == 0) sv_write(res, r, 0, -1, 1);
        return;
    }
    samp_sort_candidates(s_key, R->cand_vals, R->cand_ids, cnt);

    const int kk = (top_k > 0) ? min(top_k, cnt) : cnt;
    const double inv_td = 1.0 / static_cast<double>(temperature);
    double w[kPer], cum[kPer];
    int keep_minp = 0;
    double run = 0.0;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int j = tid * kPer + e;
        w[e] = 0.0;
        if (j < kk) {
            w[e] = exp(static_cast<double>(samp_key_val(s_key[j]) - gmax) * inv_td);
            // build_target_dist keeps index 0 and every later w >= min_p * w[0] (w[0] = 1)
            if (j == 0 || min_p <= 0.0f || w[e] >= static_cast<double>(min_p)) ++keep_minp;
        }
        run += w[e];
        cum[e] = run;
    }
    if (tid == 0) { s_cut_topp = kk; s_pick = 0x7fffffff; s_last = -1; s_px = 0.0; }
    const double base = samp_block_excl_scan(run, s_scan);
#pragma unroll
    for (int e = 0; e < kPer; ++e) cum[e] += base;
    const int cut_minp = samp_block_sum(keep_minp, s_ired);
    if (tid == (kk - 1) / kPer) s_ref = cum[(kk - 1) % kPer];
    __syncthreads();
    // top_p reference mass: the top_k set's mass, else the whole vocabulary's
    const double sum_ref = (top_k > 0) ? s_ref : total_exp;
    if (top_p < 1.0f) {
        const double target = static_cast<double>(top_p) * sum_ref;
#pragma unroll
        for (int e = 0; e < kPer; ++e) {
            const int j = tid * kPer + e;
            if (j < kk && cum[e] >= target) { atomicMin(&s_cut_topp, j + 1); break; }
        }
    }
    __syncthreads();
    // Candidates cover only w >= kSampWeightFloor here: if their mass never reached the top_p target, the cut lies
    // below the floor.
    if (top_p < 1.0f && top_k <= 0 && !minp_bounded && s_ref < static_cast<double>(top_p) * total_exp) {
        if (tid == 0) sv_write(res, r, 0, -1, 1);
        return;
    }
    const int cut = min(kk, min(cut_minp, s_cut_topp));
    if (tid == (cut - 1) / kPer) s_z = cum[(cut - 1) % kPer];
    __syncthreads();
    const double Z = s_z;
    const uint64_t seed = req->row_seeds[r];
    const int32_t x = draft_row ? req->draft_tok[r] : -1;

    // q(id) of the draft candidates (ids distinct, so at most one match)
    auto q_of = [&](int32_t id) {
        for (int k = 0; k < q_len; ++k) {
            if (s_qid[k] == id) return static_cast<double>(s_qp[k]);
        }
        return 0.0;
    };
    // Inverse-CDF pick over the scanned weights c[e] (exclusive start b) of total t; s_pick stays unset when
    // rounding leaves t at or past the last cumulative value.
    auto pick = [&](const double* c, double b, double t) {
        double prev = b;
#pragma unroll
        for (int e = 0; e < kPer; ++e) {
            const int j = tid * kPer + e;
            if (j < cut && t >= prev && t < c[e]) { atomicMin(&s_pick, j); break; }
            prev = c[e];
        }
    };

    if (draft_row) {
#pragma unroll
        for (int e = 0; e < kPer; ++e) {
            const int j = tid * kPer + e;
            if (j < cut && samp_key_id(s_key[j]) == x) s_px = w[e] / Z;
        }
        if (tid == 0) s_qx = q_of(x);
        __syncthreads();
        const double px = s_px, qx = s_qx;
        // px > 0 keeps u == 0 from accepting a token the target cannot emit (sampling.cpp speculative_accept_token)
        if (qx > 0.0 && px > 0.0 && sv_uniform(seed ^ kAcceptStream) * qx <= px) {
            if (tid == 0) sv_write(res, r, 1, x, 0);
            return;
        }
        // residual max(0, p - q) on p's support
        double rr[kPer], rcum[kPer], rrun = 0.0;
#pragma unroll
        for (int e = 0; e < kPer; ++e) {
            const int j = tid * kPer + e;
            rr[e] = 0.0;
            if (j < cut) { // a branch, not a select: the q scan must not run for the rows past the cut
                rr[e] = fmax(0.0, w[e] / Z - q_of(samp_key_id(s_key[j])));
                if (rr[e] > 0.0) atomicMax(&s_last, j);
            }
            rrun += rr[e];
            rcum[e] = rrun;
        }
        const double rbase = samp_block_excl_scan(rrun, s_scan);
        const double r_tot = s_scan[31];
#pragma unroll
        for (int e = 0; e < kPer; ++e) rcum[e] += rbase;
        if (r_tot > 0.0) {
            pick(rcum, rbase, sv_uniform(seed ^ kSampleStream) * r_tot);
            __syncthreads();
            if (tid == 0) sv_write(res, r, 0, samp_key_id(s_key[s_pick == 0x7fffffff ? s_last : s_pick]), 0);
            return;
        }
        // p == q up to rounding: the residual is empty, p itself is the right fallback
    }
    pick(cum, base, sv_uniform(seed ^ kSampleStream) * Z);
    __syncthreads();
    if (tid == 0) sv_write(res, r, 0, samp_key_id(s_key[s_pick == 0x7fffffff ? cut - 1 : s_pick]), 0);
}

// ---- full path (temperature / min_p only) ----

// The row's q ids in a shared open-addressing table (load <= 1/2, so a miss probes ~1.5 slots).
struct SvQSet {
    static constexpr int kSlots = 2 * kSpecVerifyMaxCand;
    int32_t slot[kSlots]; // -1: empty
    int len;
    static __device__ __forceinline__ int hash(int32_t id) {
        return static_cast<int>((static_cast<uint32_t>(id) * 0x9E3779B1u) >> 25);
    }
    // Before a __syncthreads: empty table and the row's length.
    __device__ __forceinline__ void clear(const SpecVerifyRequest* req, int r, int d) {
        if (threadIdx.x < kSlots) slot[threadIdx.x] = -1;
        if (threadIdx.x == 0) len = r < d ? req->q_len[r] : 0;
    }
    // After it: the first len threads insert; usable after the next __syncthreads.
    __device__ __forceinline__ void fill(const SpecVerifyRequest* req, int r) {
        if (threadIdx.x >= len) return;
        const int32_t id = req->q_ids[r][threadIdx.x];
        for (int h = hash(id);; h = (h + 1) & (kSlots - 1)) {
            if (atomicCAS(&slot[h], -1, id) == -1) return;
        }
    }
    __device__ __forceinline__ bool has(int32_t id) const {
        for (int h = hash(id);; h = (h + 1) & (kSlots - 1)) {
            const int32_t v = slot[h];
            if (v == id) return true;
            if (v < 0) return false;
        }
    }
};
static_assert((SvQSet::kSlots & (SvQSet::kSlots - 1)) == 0 && SvQSet::kSlots == 128, "hash() yields 7 bits");

__device__ __forceinline__ int sv_chunk(int n_vocab) { return (n_vocab + kSvBlocks - 1) / kSvBlocks; }

// The float weight of token i of the row when build_target_dist keeps it, else 0. Every pass computes it the same way.
__device__ __forceinline__ float sv_kept_weight(float v, float gmax, float inv_t, double inv_td, float min_p) {
    const float wf = expf((v - gmax) * inv_t);
    return (wf > 0.0f && sv_kept_fast(v, gmax, wf, inv_td, min_p)) ? wf : 0.0f;
}

__global__ void __launch_bounds__(kSvThreads) k_sv_full(const float* __restrict__ logits, int n_vocab,
                                                       int64_t row_stride, const int32_t* __restrict__ d_argmax, int d,
                                                       float temperature, float min_p,
                                                       const SpecVerifyRequest* __restrict__ req,
                                                       SvScratch* __restrict__ s) {
    __shared__ SvQSet q;
    __shared__ double s_red[32];
    const int r = blockIdx.y, tid = threadIdx.x;
    const float* row = logits + r * row_stride;
    SvRow* R = s->rows + r;
    q.clear(req, r, d);
    __syncthreads();
    q.fill(req, r);
    const float gmax = sv_row_max(row, d_argmax, s, r); // its __syncthreads publishes q
    const float inv_t = 1.0f / temperature;
    const double inv_td = 1.0 / static_cast<double>(temperature);
    const int chunk = sv_chunk(n_vocab);
    const int lo = blockIdx.x * chunk, hi = min(n_vocab, lo + chunk);
    SvSum all, nq;
    constexpr int kUnroll = 4; // loads issued ahead of the exps
    for (int base = lo + tid; base < hi; base += kUnroll * kSvThreads) {
        float v[kUnroll];
#pragma unroll
        for (int e = 0; e < kUnroll; ++e) v[e] = base + e * kSvThreads < hi ? row[base + e * kSvThreads] : -FLT_MAX;
#pragma unroll
        for (int e = 0; e < kUnroll; ++e) {
            const float w = base + e * kSvThreads < hi ? sv_kept_weight(v[e], gmax, inv_t, inv_td, min_p) : 0.0f;
            if (w == 0.0f) continue;
            all.add(w);
            if (!q.has(base + e * kSvThreads)) nq.add(w);
        }
    }
    const double t_all = samp_block_sum(all.value(), s_red);
    const double t_nq = samp_block_sum(nq.value(), s_red);
    if (tid == 0) {
        R->bsum[blockIdx.x] = t_all;
        R->bnq[blockIdx.x] = t_nq;
    }
}

__global__ void __launch_bounds__(kSampP3Threads) k_sv_finish(const float* __restrict__ logits, int n_vocab,
                                                             int64_t row_stride, const int32_t* __restrict__ d_argmax,
                                                             int d, float temperature, float min_p,
                                                             const SpecVerifyRequest* __restrict__ req,
                                                             SpecVerifyResult* __restrict__ res,
                                                             SvScratch* __restrict__ s) {
    constexpr int kPer = kSvChunkMax / kSampP3Threads;
    __shared__ SvQSet q;
    __shared__ double s_r[kSpecVerifyMaxCand], s_scan[32];
    __shared__ double s_t, s_z;
    __shared__ int s_chunk, s_excl_q, s_done, s_pick, s_last;
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* row = logits + r * row_stride;
    const SvRow* R = s->rows + r;
    const bool draft_row = r < d;
    q.clear(req, r, d);
    if (tid == 0) { s_pick = 0x7fffffff; s_last = -1; }
    __syncthreads();
    q.fill(req, r);
    const float gmax = sv_row_max(row, d_argmax, s, r);
    const float inv_t = 1.0f / temperature;
    const double inv_td = 1.0 / static_cast<double>(temperature);
    const uint64_t seed = req->row_seeds[r];

    // Z, then the residual of the q candidates: max(0, p_j - q_j) with p_j = w_j / Z (zero past q_len)
    if (tid < 32) {
        SvScan64 zs;
        zs.init(R->bsum);
        if (tid == 0) s_z = zs.total;
    }
    __syncthreads();
    const double Z = s_z;
    if (tid < kSpecVerifyMaxCand) {
        double rj = 0.0;
        if (tid < q.len) {
            const double pj = static_cast<double>(sv_kept_weight(row[req->q_ids[r][tid]], gmax, inv_t, inv_td, min_p)) / Z;
            rj = fmax(0.0, pj - static_cast<double>(req->q_probs[r][tid]));
        }
        s_r[tid] = rj;
    }
    __syncthreads();
    if (tid < 32) {
        // One warp decides; a pick outside q leaves (chunk, target within it) for the scan below.
        const int32_t x = draft_row ? req->draft_tok[r] : -1;
        double qx = 0.0;
        for (int k = tid; k < q.len; k += 32) {
            if (req->q_ids[r][k] == x) qx = static_cast<double>(req->q_probs[r][k]);
        }
        qx = sv_warp_sum(qx); // x appears at most once
        const double px = draft_row ? static_cast<double>(sv_kept_weight(row[x], gmax, inv_t, inv_td, min_p)) / Z : 0.0;
        const double u2 = sv_uniform(seed ^ kSampleStream);
        int done = 0;
        bool excl_q = false;
        double t = u2 * Z; // weight units over all kept tokens: a sample of p
        if (draft_row && qx > 0.0 && px > 0.0 && sv_uniform(seed ^ kAcceptStream) * qx <= px) {
            if (tid == 0) sv_write(res, r, 1, x, 0);
            done = 1;
        } else if (draft_row) {
            SvScan64 rq, nq;
            rq.init(s_r);
            nq.init(R->bnq);
            const double r_tot = rq.total + nq.total / Z;
            if (r_tot > 0.0) { // else p == q up to rounding: the residual is empty, p itself is the right fallback
                const double tr = u2 * r_tot;
                if (tr < rq.total) {
                    double rem;
                    const int k = rq.find(tr, &rem);
                    if (tid == 0) sv_write(res, r, 0, req->q_ids[r][k], 0);
                    done = 1;
                } else {
                    excl_q = true;
                    t = (tr - rq.total) * Z;
                }
            }
        }
        if (!done) {
            SvScan64 part;
            part.init(excl_q ? R->bnq : R->bsum);
            double rem;
            const int c = part.find(t, &rem);
            if (tid == 0) { s_chunk = c; s_t = rem; s_excl_q = excl_q; }
        }
        if (tid == 0) s_done = done;
    }
    __syncthreads();
    if (s_done) return;

    // inverse-CDF scan of the chunk in vocabulary order
    const int chunk = sv_chunk(n_vocab);
    const int lo = s_chunk * chunk, hi = min(n_vocab, lo + chunk);
    const bool excl_q = s_excl_q;
    double cum[kPer], run = 0.0;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int i = lo + tid * kPer + e;
        float w = 0.0f;
        if (i < hi) {
            w = sv_kept_weight(row[i], gmax, inv_t, inv_td, min_p);
            if (excl_q && w > 0.0f && q.has(i)) w = 0.0f;
        }
        if (w > 0.0f) atomicMax(&s_last, i);
        run += static_cast<double>(w);
        cum[e] = run;
    }
    const double base = samp_block_excl_scan(run, s_scan);
    const double t = s_t;
    double prev = base;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const double ce = cum[e] + base;
        if (lo + tid * kPer + e < hi && t >= prev && t < ce) { atomicMin(&s_pick, lo + tid * kPer + e); break; }
        prev = ce;
    }
    __syncthreads();
    if (tid == 0) sv_write(res, r, 0, s_pick == 0x7fffffff ? s_last : s_pick, 0);
}

} // namespace

size_t gpu_spec_verify_scratch_bytes(int max_rows) {
    return offsetof(SvScratch, rows) + static_cast<size_t>(max_rows) * sizeof(SvRow);
}

void launch_speculative_verify(const float* logits, int n_vocab_unpadded, int64_t row_stride, const int32_t* d_argmax,
                               int d, float temperature, int top_k, float top_p, float min_p,
                               const SpecVerifyRequest* d_req, SpecVerifyResult* d_res, void* scratch,
                               cudaStream_t stream) {
    const int B = d + 1;
    if (d < 0 || B > kSpecVerifyMaxRows || n_vocab_unpadded > kSvBlocks * kSvChunkMax) {
        throw std::runtime_error("launch_speculative_verify: block or vocabulary too large");
    }
    auto* s = static_cast<SvScratch*>(scratch);
    if (!d_argmax) {
        // softcap 0: reads only (the rows are already softcapped)
        k_softcap_argmax_p1<<<dim3(kSvBlocks, B), 256, 0, stream>>>(const_cast<float*>(logits), n_vocab_unpadded, 0.0f,
                                                                     s->bmax, s->bids, true, row_stride);
    }
    // top_k >= n_vocab keeps everything, as in build_target_dist
    const int tk = (top_k > 0 && top_k < n_vocab_unpadded) ? top_k : 0;
    if (tk > 0 || top_p < 1.0f) {
        k_sv_cand<<<dim3(kSvBlocks, B), kSvThreads, 0, stream>>>(logits, n_vocab_unpadded, row_stride, d_argmax,
                                                                 temperature, tk, top_p, min_p, s);
        k_sv_cand_raised<<<dim3(kSvBlocks, B), kSvThreads, 0, stream>>>(logits, n_vocab_unpadded, row_stride, d_argmax,
                                                                        temperature, tk, top_p, min_p, s);
        k_sv_sort<<<B, kSampP3Threads, 0, stream>>>(logits, row_stride, d_argmax, d, temperature, tk, top_p, min_p,
                                                    d_req, d_res, s);
    } else {
        k_sv_full<<<dim3(kSvBlocks, B), kSvThreads, 0, stream>>>(logits, n_vocab_unpadded, row_stride, d_argmax, d,
                                                                 temperature, min_p, d_req, s);
        k_sv_finish<<<B, kSampP3Threads, 0, stream>>>(logits, n_vocab_unpadded, row_stride, d_argmax, d, temperature,
                                                      min_p, d_req, d_res, s);
    }
}

} // namespace cuda
} // namespace inkling
