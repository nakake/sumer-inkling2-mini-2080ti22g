#pragma once

// Paged K/V bookkeeping for the multi-sequence engine (host only, no CUDA headers, unit-tested in test_server_api).
//
// Every logical layer keeps its K/V rows in a pool of 16-row blocks instead of one fixed [max_batch][ctx] region.
// A physical block id b names rows [16 b, 16 b + 16) of *every* layer of its pool, so one block table row per slot
// serves all layers: full-attention layers draw from the Full pool, sliding-window layers from the SWA pool. A
// slot's SWA table is a ring of swa_ring_blocks entries: logical block i lives at entry i % ring, and blocks that
// fell out of the window (every query still to come is at >= pos, and attends keys > pos - n_swa) go back to the
// pool, so a long sequence holds only ~n_swa positions of SWA rows.
//
// Prefix sharing: a registered prefix of L tokens holds references (cache_ref) on the slot's blocks covering
// [0, L) (SWA: only the window the next query reads), plus a short-conv snapshot kept by the engine under the
// entry's id. Restoring maps those blocks into another slot (active_ref) and copies nothing. A block whose
// references sum to more than one is never written: a write into its rows goes to a fresh copy of the rows below
// the write position first (copy-on-write, CowCopyOp, executed on the GPU by the engine).

#include <algorithm>
#include <cstdint>
#include <functional>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

constexpr int kKVBlockSize = 16;
constexpr int kKVBlockShift = 4;
constexpr int kKVBlockMask = kKVBlockSize - 1;
static_assert(kKVBlockSize == 1 << kKVBlockShift, "block size / shift mismatch");

inline int kv_blocks_for(int n_pos) { return (n_pos + kKVBlockMask) >> kKVBlockShift; }

// Whether a cached prefix of len tokens (host checkpoint or paged entry) that matches a prompt of prompt_len tokens
// can be restored for it. A strict prefix leaves at least one token to prefill, which yields the first token's
// logits; the whole prompt needs those logits stored with the prefix (has_logits), and then nothing is prefilled.
inline bool prefix_restorable(size_t len, size_t prompt_len, bool has_logits) {
    return len < prompt_len || (len == prompt_len && has_logits);
}

// A forward writes all of its n <= max_chunk tokens before attending, so the ring holds the oldest key the first
// token reads (pos0 - n_swa + 1) through the last written (pos0 + n - 1) at any alignment of pos0: that span covers
// at most (n_swa + n - 1) / 16 + 2 blocks.
inline int paged_swa_ring_blocks(int n_swa, int max_chunk) {
    return (n_swa + std::max(64, max_chunk) - 1) / kKVBlockSize + 2;
}

struct ImageSpanTag {
    int offset = 0;
    int n_tokens = 0;
    uint64_t hash0 = 0;
    uint64_t hash1 = 0;
    bool operator==(const ImageSpanTag& o) const {
        return offset == o.offset && n_tokens == o.n_tokens && hash0 == o.hash0 && hash1 == o.hash1;
    }
};

// What the owner of a prefix entry keeps with it and how its state was computed (PagedKVManager::register_prefix).
struct PrefixMeta {
    bool has_logits = false; // the next-token logits at the entry's end: a prompt of exactly its tokens restores it
    // Registered by a seeded request, whose prefills run alone (never packed with other requests') from seeded
    // entries only; seeded requests restore no other kind, so their tokens never depend on what else was running.
    bool seeded = false;
};

// Copy rows [0, n_rows) of physical block src_blk to dst_blk in every layer of one pool.
struct CowCopyOp {
    bool swa = false;
    int src_blk = 0;
    int dst_blk = 0;
    int n_rows = 0;
};

// used: blocks some slot references; cached: blocks only prefix entries reference (evictable); the rest is free.
struct PagedKVStats {
    int full_used = 0, full_cached = 0, full_total = 0;
    int swa_used = 0, swa_cached = 0, swa_total = 0;
    int prefix_entries = 0;
    uint64_t prefix_hits = 0, prefix_misses = 0;
    uint64_t cow_copies = 0;
};

// New blocks a write needs from each pool (net of the SWA blocks the write's own window advance frees).
struct PagedBlockNeed {
    int full = 0;
    int swa = 0;
    PagedBlockNeed& operator+=(const PagedBlockNeed& o) { full += o.full; swa += o.swa; return *this; }
};

class PagedKVOutOfBlocks : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class PagedKVManager {
public:
    struct Config {
        int max_batch = 1;
        int max_full_blocks = 0;  // per slot: ceil(max_context / 16)
        int swa_ring_blocks = 0;  // per slot
        int num_full_blocks = 0;  // pool sizes (0: the model has no layer of that kind)
        int num_swa_blocks = 0;
        int n_swa = 0;
        int max_prefix_entries = 64;
    };

    explicit PagedKVManager(const Config& c) : cfg_(c) {
        if (cfg_.max_batch < 1 || cfg_.max_full_blocks < 1 || cfg_.swa_ring_blocks < 1 || cfg_.n_swa < 1 ||
            cfg_.num_full_blocks < 0 || cfg_.num_swa_blocks < 0) {
            throw std::invalid_argument("PagedKVManager: bad geometry");
        }
        full_.init(cfg_.num_full_blocks);
        swa_.init(cfg_.num_swa_blocks);
        full_.index = &full_index_;
        swa_.index = &swa_index_;
        slots_.resize(cfg_.max_batch);
        for (Slot& s : slots_) {
            s.full.assign(cfg_.max_full_blocks, -1);
            s.swa.assign(cfg_.swa_ring_blocks, -1);
        }
    }

    PagedKVManager(const PagedKVManager&) = delete; // the pools point at this object's hash indexes
    PagedKVManager& operator=(const PagedKVManager&) = delete;

    const Config& config() const { return cfg_; }
    bool has_full() const { return cfg_.num_full_blocks > 0; }
    bool has_swa() const { return cfg_.num_swa_blocks > 0; }

    // Called with an entry's id when it is evicted or cleared (the engine frees its short-conv snapshot).
    void set_on_evict(std::function<void(uint64_t)> cb) { on_evict_ = std::move(cb); }

    int slot_pos(int s) const { return slot(s).pos; }
    int slot_swa_lo(int s) const { return slot(s).swa_lo; }
    // Block table rows as the kernels read them (unmapped entries read as block 0, never addressed).
    void export_full_row(int s, int32_t* dst) const {
        const Slot& sl = slot(s);
        for (int i = 0; i < cfg_.max_full_blocks; ++i) dst[i] = sl.full[i] < 0 ? 0 : sl.full[i];
    }
    void export_swa_row(int s, int32_t* dst) const {
        const Slot& sl = slot(s);
        for (int i = 0; i < cfg_.swa_ring_blocks; ++i) dst[i] = sl.swa[i] < 0 ? 0 : sl.swa[i];
    }
    // Physical block holding logical position pos of slot s (-1: unmapped).
    int full_block_of(int s, int pos) const {
        const Slot& sl = slot(s);
        const int b = pos >> kKVBlockShift;
        return (b >= 0 && b < sl.full_n) ? sl.full[b] : -1;
    }
    int swa_block_of(int s, int pos) const {
        const Slot& sl = slot(s);
        const int b = pos >> kKVBlockShift;
        return (b >= sl.swa_lo && b < sl.swa_hi) ? sl.swa[b % cfg_.swa_ring_blocks] : -1;
    }
    bool take_dirty(int s) {
        Slot& sl = slot(s);
        const bool d = sl.dirty;
        sl.dirty = false;
        return d;
    }

    void reset_slot(int s) {
        Slot& sl = slot(s);
        for (int i = 0; i < sl.full_n; ++i) full_.dec_active(sl.full[i]);
        for (int b = sl.swa_lo; b < sl.swa_hi; ++b) swa_.dec_active(sl.swa[b % cfg_.swa_ring_blocks]);
        std::fill(sl.full.begin(), sl.full.end(), -1);
        std::fill(sl.swa.begin(), sl.swa.end(), -1);
        sl.full_n = sl.swa_lo = sl.swa_hi = sl.pos = 0;
        sl.dirty = true;
    }

    void reset_all() {
        for (int s = 0; s < cfg_.max_batch; ++s) reset_slot(s);
        clear_prefixes();
    }

    void clear_prefixes() {
        while (!lru_.empty()) evict_lru();
    }

    // Blocks the slot needs to go from its position to target_pos in one write (copy-on-write of a shared tail
    // block included, SWA blocks its window advance frees subtracted). A reservation for a longer stretch caps the
    // SWA count at the ring: blocks recycled further on come back as the slot advances.
    PagedBlockNeed need_to_reach(int s, int target_pos) const {
        const Slot& sl = slot(s);
        PagedBlockNeed need;
        if (target_pos <= sl.pos) return need;
        const int pos = sl.pos;
        const int hi = kv_blocks_for(target_pos);
        if (has_full()) {
            need.full = std::max(0, hi - sl.full_n);
            if ((pos & kKVBlockMask) && sl.full_n > (pos >> kKVBlockShift) && full_.refs(sl.full[pos >> kKVBlockShift]) > 1) {
                ++need.full;
            }
        }
        if (has_swa()) {
            const int cut = swa_cut(pos);
            int freed = 0;
            for (int b = sl.swa_lo; b < std::min(cut, sl.swa_hi); ++b) {
                const int p = sl.swa[b % cfg_.swa_ring_blocks];
                if (swa_.active[p] == 1 && swa_.cache[p] == 0) ++freed;
            }
            int gross = std::max(0, hi - std::max(sl.swa_hi, cut));
            const int tb = pos >> kKVBlockShift;
            if ((pos & kKVBlockMask) && tb >= std::max(sl.swa_lo, cut) && tb < sl.swa_hi &&
                swa_.refs(sl.swa[tb % cfg_.swa_ring_blocks]) > 1) {
                ++gross;
            }
            need.swa = std::max(0, std::min(gross, cfg_.swa_ring_blocks) - freed);
        }
        return need;
    }

    // need_to_reach for a sequence not admitted yet that will restore cached_len tokens from a prefix entry.
    PagedBlockNeed need_fresh(int cached_len, int target_pos) const {
        PagedBlockNeed need;
        if (target_pos <= cached_len) return need;
        const int n = kv_blocks_for(target_pos) - (cached_len >> kKVBlockShift);
        if (has_full()) need.full = n;
        if (has_swa()) need.swa = std::min(n, cfg_.swa_ring_blocks);
        return need;
    }

    // Free blocks plus those only prefix entries hold (evicting every entry frees them). Blocks of the entry
    // keep_tokens / keep_tags would restore (with keep_seeded_only, as restore_prefix) are not counted: the caller is
    // about to pin them.
    bool can_allocate(int full_needed, int swa_needed) const {
        return can_allocate_keeping(full_needed, swa_needed, nullptr, nullptr);
    }
    bool can_allocate_keeping(int full_needed, int swa_needed, const std::vector<int32_t>* keep_tokens,
                              const std::vector<ImageSpanTag>* keep_tags, bool keep_seeded_only = false) const {
        const Entry* keep =
            keep_tokens ? match(*keep_tokens, keep_tags ? *keep_tags : no_tags(), keep_seeded_only) : nullptr;
        auto avail = [&](const Pool& p, const std::vector<int>* kept) {
            int n = p.n_free();
            std::vector<uint8_t> pinned;
            if (kept) {
                pinned.assign(p.active.size(), 0);
                for (int b : *kept) pinned[b] = 1;
            }
            for (size_t b = 0; b < p.active.size(); ++b) {
                if (p.active[b] == 0 && p.cache[b] > 0 && !(kept && pinned[b])) ++n;
            }
            return n;
        };
        return avail(full_, keep ? &keep->full : nullptr) >= full_needed &&
               avail(swa_, keep ? &keep->swa : nullptr) >= swa_needed;
    }

    // Maps blocks for writing positions [pos, pos + n) of slot s (pos must be the slot's position): unmaps SWA
    // blocks that left the window, copies a shared partial tail block (cow), allocates the rest (evicting LRU
    // prefix entries when the free list runs dry), then advances the slot to pos + n. Throws PagedKVOutOfBlocks
    // before changing any slot state when the pool cannot hold the write.
    void prepare_write(int s, int pos, int n, std::vector<CowCopyOp>& cow) {
        Slot& sl = slot(s);
        if (pos != sl.pos) throw std::logic_error("paged kv: write at " + std::to_string(pos) + " but slot " +
                                                  std::to_string(s) + " is at " + std::to_string(sl.pos));
        if (n <= 0) return;
        if (kv_blocks_for(pos + n) > cfg_.max_full_blocks) throw std::runtime_error("paged kv: context limit exceeded");
        const PagedBlockNeed need = need_to_reach(s, pos + n);
        reserve(need.full, need.swa);
        const size_t cow0 = cow.size();
        const int full_n0 = sl.full_n, swa_lo0 = sl.swa_lo, swa_hi0 = sl.swa_hi;
        const int hi = kv_blocks_for(pos + n);
        const int tb = pos >> kKVBlockShift;
        const int rows = pos & kKVBlockMask;
        if (has_full()) {
            if (rows && tb < sl.full_n && full_.refs(sl.full[tb]) > 1) {
                const int src = sl.full[tb];
                const int dst = alloc(full_);
                cow.push_back({false, src, dst, rows});
                full_.dec_active(src);
                sl.full[tb] = dst;
                ++stats_cow_;
            }
            while (sl.full_n < hi) sl.full[sl.full_n++] = alloc(full_);
        }
        if (has_swa()) {
            const int R = cfg_.swa_ring_blocks;
            const int cut = swa_cut(pos);
            while (sl.swa_lo < std::min(cut, sl.swa_hi)) {
                int& e = sl.swa[sl.swa_lo % R];
                swa_.dec_active(e);
                e = -1;
                ++sl.swa_lo;
            }
            if (rows && tb >= sl.swa_lo && tb < sl.swa_hi && swa_.refs(sl.swa[tb % R]) > 1) {
                int& e = sl.swa[tb % R];
                const int dst = alloc(swa_);
                cow.push_back({true, e, dst, rows});
                swa_.dec_active(e);
                e = dst;
                ++stats_cow_;
            }
            if (sl.swa_hi <= sl.swa_lo) sl.swa_lo = sl.swa_hi = std::max(sl.swa_lo, cut);
            if (hi - sl.swa_lo > R) throw std::logic_error("paged kv: SWA ring overflow");
            while (sl.swa_hi < hi) {
                sl.swa[sl.swa_hi % R] = alloc(swa_);
                ++sl.swa_hi;
            }
        }
        sl.pos = pos + n;
        // A write inside already mapped blocks (most decode steps) leaves the device table as it is.
        if (cow.size() != cow0 || sl.full_n != full_n0 || sl.swa_lo != swa_lo0 || sl.swa_hi != swa_hi0) sl.dirty = true;
    }

    // Rolls slot s back to new_pos (speculative verify rejecting its tail): blocks holding no position below new_pos
    // go back (a block other slots or prefix entries also reference just loses this slot's reference), and a partial
    // tail block stays mapped, so the next write at new_pos lands in it (copied first if shared). SWA blocks below
    // the window were already unmapped by the write being undone: rolling back further than that write's start
    // would leave keys the next query reads unmapped, so that throws (nothing changes).
    void truncate_slot(int s, int new_pos) {
        Slot& sl = slot(s);
        if (new_pos < 0 || new_pos > sl.pos) {
            throw std::logic_error("paged kv: truncate slot " + std::to_string(s) + " to " + std::to_string(new_pos) +
                                   " but it is at " + std::to_string(sl.pos));
        }
        if (new_pos == sl.pos) return;
        const int keep = kv_blocks_for(new_pos);
        if (has_swa() && new_pos > 0 && sl.swa_lo > swa_cut(new_pos)) {
            throw std::logic_error("paged kv: truncate slot " + std::to_string(s) + " to " + std::to_string(new_pos) +
                                   " needs SWA block " + std::to_string(swa_cut(new_pos)) + " that was already recycled");
        }
        bool changed = false;
        if (has_full()) {
            while (sl.full_n > keep) {
                int& e = sl.full[--sl.full_n];
                full_.dec_active(e);
                e = -1;
                changed = true;
            }
        }
        if (has_swa()) {
            const int R = cfg_.swa_ring_blocks;
            while (sl.swa_hi > std::max(keep, sl.swa_lo)) {
                int& e = sl.swa[--sl.swa_hi % R];
                swa_.dec_active(e);
                e = -1;
                changed = true;
            }
            if (sl.swa_hi <= sl.swa_lo) sl.swa_lo = sl.swa_hi = std::min(sl.swa_lo, keep);
        }
        sl.pos = new_pos;
        if (changed) sl.dirty = true;
    }

    // Maps fresh blocks for positions [0, L) of an empty slot (host checkpoint restore: the caller fills them).
    void map_fresh(int s, int L) {
        Slot& sl = slot(s);
        if (sl.pos != 0 || sl.full_n != 0 || sl.swa_hi != 0) throw std::logic_error("paged kv: map_fresh needs an empty slot");
        if (L <= 0) return;
        if (kv_blocks_for(L) > cfg_.max_full_blocks) throw std::runtime_error("paged kv: context limit exceeded");
        const int hi = kv_blocks_for(L);
        const int lo = swa_first_block(L);
        reserve(has_full() ? hi : 0, has_swa() ? hi - lo : 0);
        if (has_full()) {
            while (sl.full_n < hi) sl.full[sl.full_n++] = alloc(full_);
        }
        if (has_swa()) {
            sl.swa_lo = sl.swa_hi = lo;
            while (sl.swa_hi < hi) {
                sl.swa[sl.swa_hi % cfg_.swa_ring_blocks] = alloc(swa_);
                ++sl.swa_hi;
            }
        }
        sl.pos = L;
        sl.dirty = true;
    }

    // Lowest SWA block a prefix of L tokens keeps: the next query (position L) reads keys > L - n_swa.
    int swa_first_block(int L) const { return std::max(0, L - cfg_.n_swa) >> kKVBlockShift; }

    // Longest registered prefix of tokens it can restore (prefix_restorable; same tokens, same image spans; with
    // seeded_only, among PrefixMeta::seeded entries), without touching LRU or stats.
    int match_len(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags, bool seeded_only = false) const {
        const Entry* e = match(tokens, tags, seeded_only);
        return e ? static_cast<int>(e->tokens.size()) : 0;
    }

    bool has_prefix(const std::vector<int32_t>& tokens, int len, const std::vector<ImageSpanTag>& tags) const {
        if (len <= 0 || len > static_cast<int>(tokens.size())) return false;
        for (const Entry& e : lru_) {
            if (static_cast<int>(e.tokens.size()) == len && std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin()) &&
                tags_match(e.tags, len, tags)) {
                return true;
            }
        }
        return false;
    }

    // Maps the longest matching entry (match_len) into empty slot s (active_ref), counts a hit or miss and moves the
    // entry to the LRU front. Returns the restored length (0: miss) and the entry id (the engine's short-conv snapshot).
    int restore_prefix(int s, const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags, uint64_t* id_out,
                       bool seeded_only = false) {
        Slot& sl = slot(s);
        if (sl.pos != 0 || sl.full_n != 0 || sl.swa_hi != 0) throw std::logic_error("paged kv: restore needs an empty slot");
        auto it = lru_.end();
        for (auto i = lru_.begin(); i != lru_.end(); ++i) {
            if (entry_matches(*i, tokens, tags, seeded_only) && (it == lru_.end() || i->tokens.size() > it->tokens.size())) it = i;
        }
        if (it == lru_.end()) {
            ++stats_misses_;
            return 0;
        }
        ++stats_hits_;
        lru_.splice(lru_.begin(), lru_, it);
        const Entry& e = lru_.front();
        const int L = static_cast<int>(e.tokens.size());
        for (int b : e.full) full_.inc_active(b);
        for (int i = 0; i < static_cast<int>(e.full.size()); ++i) sl.full[i] = e.full[i];
        sl.full_n = static_cast<int>(e.full.size());
        sl.swa_lo = e.swa_first;
        sl.swa_hi = e.swa_first + static_cast<int>(e.swa.size());
        for (int i = 0; i < static_cast<int>(e.swa.size()); ++i) {
            swa_.inc_active(e.swa[i]);
            sl.swa[(e.swa_first + i) % cfg_.swa_ring_blocks] = e.swa[i];
        }
        sl.pos = L;
        sl.dirty = true;
        if (id_out) *id_out = e.id;
        return L;
    }

    // Registers tokens[0, len) of slot s (which must hold at least len positions with the window of position len
    // still mapped) as a prefix entry: cache_ref on its blocks, complete blocks deduplicated against those of other
    // entries by a chained hash of their tokens and image spans. Returns false (nothing changes) if an equal entry
    // exists or the slot no longer holds the rows; otherwise *id_out names the new entry. An entry with
    // meta.has_logits or meta.seeded keeps the slot's own blocks: equal token history does not mean equal bits
    // (another entry's blocks may come from a differently packed or split prefill), and the request restoring it
    // must continue from exactly the state its registering request computed.
    bool register_prefix(int s, const std::vector<int32_t>& tokens, int len, const std::vector<ImageSpanTag>& tags,
                         uint64_t* id_out, PrefixMeta meta = {}) {
        const Slot& sl = slot(s);
        if (len < 1 || len > static_cast<int>(tokens.size()) || len > sl.pos) return false;
        if (has_prefix(tokens, len, tags)) return false;
        const int hi = kv_blocks_for(len);
        const int first = swa_first_block(len);
        if (has_full() && sl.full_n < hi) return false;
        if (has_swa() && (sl.swa_lo > first || sl.swa_hi < hi)) return false;
        Entry e;
        e.id = next_id_++;
        e.tokens.assign(tokens.begin(), tokens.begin() + len);
        for (const ImageSpanTag& t : tags) {
            if (t.offset < len) e.tags.push_back(t);
        }
        e.swa_first = has_swa() ? first : 0;
        e.meta = meta;
        const bool share = !meta.has_logits && !meta.seeded;
        const int complete = len >> kKVBlockShift;
        Hash128 h{0x9e3779b97f4a7c15ULL, 0x6a09e667f3bcc909ULL};
        for (int b = 0; b < hi; ++b) {
            const bool whole = b < complete;
            if (whole) h = chain_hash(h, e.tokens.data() + b * kKVBlockSize, b * kKVBlockSize, e.tags);
            if (has_full()) e.full.push_back(adopt(full_, full_index_, sl.full[b], whole, share, h));
            if (has_swa() && b >= first) {
                e.swa.push_back(adopt(swa_, swa_index_, sl.swa[b % cfg_.swa_ring_blocks], whole, share, h));
            }
        }
        lru_.push_front(std::move(e));
        if (id_out) *id_out = lru_.front().id;
        while (cfg_.max_prefix_entries > 0 && static_cast<int>(lru_.size()) > cfg_.max_prefix_entries) evict_lru();
        return true;
    }

    PagedKVStats stats() const {
        PagedKVStats st;
        count(full_, st.full_used, st.full_cached);
        count(swa_, st.swa_used, st.swa_cached);
        st.full_total = cfg_.num_full_blocks;
        st.swa_total = cfg_.num_swa_blocks;
        st.prefix_entries = static_cast<int>(lru_.size());
        st.prefix_hits = stats_hits_;
        st.prefix_misses = stats_misses_;
        st.cow_copies = stats_cow_;
        return st;
    }

    // Recounts every reference from the slot tables and entries and checks it against the pools (tests, debug).
    bool check_invariants(std::string* why = nullptr) const {
        auto fail = [&](const std::string& m) { if (why) *why = m; return false; };
        std::vector<int> fa(full_.active.size(), 0), fc(full_.active.size(), 0);
        std::vector<int> sa(swa_.active.size(), 0), sc(swa_.active.size(), 0);
        for (const Slot& sl : slots_) {
            for (int i = 0; i < sl.full_n; ++i) ++fa.at(sl.full[i]);
            for (int b = sl.swa_lo; b < sl.swa_hi; ++b) ++sa.at(sl.swa[b % cfg_.swa_ring_blocks]);
            if (sl.swa_hi - sl.swa_lo > cfg_.swa_ring_blocks) return fail("ring overflow");
        }
        for (const Entry& e : lru_) {
            for (int b : e.full) ++fc.at(b);
            for (int b : e.swa) ++sc.at(b);
        }
        if (fa != full_.active || fc != full_.cache) return fail("full refcount mismatch");
        if (sa != swa_.active || sc != swa_.cache) return fail("swa refcount mismatch");
        auto free_ok = [](const Pool& p) {
            std::vector<uint8_t> in(p.active.size(), 0);
            for (int b : p.free_list) {
                if (in[b]++ || p.active[b] || p.cache[b]) return false;
            }
            for (size_t b = 0; b < p.active.size(); ++b) {
                if (!in[b] && !p.active[b] && !p.cache[b]) return false;
            }
            return true;
        };
        if (!free_ok(full_) || !free_ok(swa_)) return fail("free list mismatch");
        return true;
    }

private:
    struct Hash128 {
        uint64_t a = 0, b = 0;
        bool operator==(const Hash128& o) const { return a == o.a && b == o.b; }
    };
    struct Hash128Hasher {
        size_t operator()(const Hash128& h) const { return static_cast<size_t>(h.a ^ (h.b * 0x9e3779b97f4a7c15ULL)); }
    };
    using HashIndex = std::unordered_map<Hash128, int, Hash128Hasher>;

    struct Pool {
        std::vector<int> active, cache;
        std::vector<int> free_list;
        std::vector<Hash128> hash;       // valid while has_hash
        std::vector<uint8_t> has_hash;
        HashIndex* index = nullptr;
        void init(int n) {
            active.assign(n, 0);
            cache.assign(n, 0);
            hash.assign(n, Hash128{});
            has_hash.assign(n, 0);
            free_list.clear();
            for (int b = n - 1; b >= 0; --b) free_list.push_back(b); // pop_back hands out 0, 1, 2, ...
        }
        int n_free() const { return static_cast<int>(free_list.size()); }
        int refs(int b) const { return active[b] + cache[b]; }
        void inc_active(int b) { ++active[b]; }
        void dec_active(int b) {
            if (active[b] <= 0) throw std::logic_error("paged kv: active_ref underflow");
            --active[b];
            maybe_free(b);
        }
        void inc_cache(int b) { ++cache[b]; }
        void dec_cache(int b) {
            if (cache[b] <= 0) throw std::logic_error("paged kv: cache_ref underflow");
            if (--cache[b] == 0 && has_hash[b]) {
                auto it = index->find(hash[b]);
                if (it != index->end() && it->second == b) index->erase(it);
                has_hash[b] = 0;
            }
            maybe_free(b);
        }
        void maybe_free(int b) {
            if (active[b] == 0 && cache[b] == 0) free_list.push_back(b);
        }
    };

    struct Slot {
        int pos = 0;
        std::vector<int> full;   // [max_full_blocks], logical block i -> physical (-1 unmapped)
        std::vector<int> swa;    // [swa_ring_blocks], logical block i at i % ring
        int full_n = 0;          // full[0, full_n) mapped
        int swa_lo = 0, swa_hi = 0; // logical SWA blocks [swa_lo, swa_hi) mapped
        bool dirty = true;
    };

    struct Entry {
        uint64_t id = 0;
        std::vector<int32_t> tokens;
        std::vector<ImageSpanTag> tags;   // spans starting before tokens.size()
        std::vector<int> full;            // logical blocks [0, ceil(L / 16))
        int swa_first = 0;
        std::vector<int> swa;             // logical blocks [swa_first, ceil(L / 16))
        PrefixMeta meta;
    };

    static const std::vector<ImageSpanTag>& no_tags() {
        static const std::vector<ImageSpanTag> none;
        return none;
    }

    // Same rule as the host checkpoints: the entry's spans are exactly the request's spans that start inside it.
    static bool tags_match(const std::vector<ImageSpanTag>& entry_tags, int len, const std::vector<ImageSpanTag>& req) {
        size_t k = 0;
        for (const ImageSpanTag& t : req) {
            if (t.offset >= len) continue;
            if (k >= entry_tags.size() || !(entry_tags[k] == t)) return false;
            ++k;
        }
        return k == entry_tags.size();
    }

    static bool entry_matches(const Entry& e, const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags,
                              bool seeded_only) {
        const size_t L = e.tokens.size();
        return (e.meta.seeded || !seeded_only) && prefix_restorable(L, tokens.size(), e.meta.has_logits) &&
               std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin()) && tags_match(e.tags, static_cast<int>(L), tags);
    }

    const Entry* match(const std::vector<int32_t>& tokens, const std::vector<ImageSpanTag>& tags, bool seeded_only) const {
        const Entry* best = nullptr;
        for (const Entry& e : lru_) {
            if (entry_matches(e, tokens, tags, seeded_only) && (!best || e.tokens.size() > best->tokens.size())) best = &e;
        }
        return best;
    }

    static uint64_t mix(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Two independently seeded 64-bit chains over (previous block hash, the block's 16 tokens, image spans that
    // overlap the block), so equal hashes mean equal token / image history up to the block's end.
    static Hash128 chain_hash(Hash128 h, const int32_t* toks, int pos0, const std::vector<ImageSpanTag>& tags) {
        uint64_t a = mix(h.a ^ 0x243f6a8885a308d3ULL), b = mix(h.b ^ 0x13198a2e03707344ULL);
        auto feed = [&](uint64_t v) {
            a = mix(a ^ v);
            b = mix(b + v * 0x9e3779b97f4a7c15ULL);
        };
        for (int i = 0; i < kKVBlockSize; ++i) feed(static_cast<uint32_t>(toks[i]));
        for (const ImageSpanTag& t : tags) {
            if (t.offset < pos0 + kKVBlockSize && t.offset + t.n_tokens > pos0) {
                feed(static_cast<uint64_t>(static_cast<uint32_t>(t.offset)) << 32 | static_cast<uint32_t>(t.n_tokens));
                feed(t.hash0);
                feed(t.hash1);
            }
        }
        return {a, b};
    }

    // The block an entry references for logical block slot_blk: an identical complete block another entry already
    // holds (when share), else the slot's own (indexed if complete). Takes a cache reference on the result.
    int adopt(Pool& p, HashIndex& index, int slot_blk, bool whole, bool share, const Hash128& h) {
        int b = slot_blk;
        if (whole) {
            auto it = index.find(h);
            if (it != index.end()) {
                if (share) b = it->second;
            } else if (!p.has_hash[b]) {
                index.emplace(h, b);
                p.hash[b] = h;
                p.has_hash[b] = 1;
            }
        }
        p.inc_cache(b);
        return b;
    }

    // SWA blocks before this one hold no key a query at >= pos reads: (b + 1) * 16 <= pos - n_swa (k_attn_gqa and
    // k_attn_prefill_tiled read keys >= pos - n_swa + 1).
    int swa_cut(int pos) const { return std::max(0, pos - cfg_.n_swa) >> kKVBlockShift; }

    int alloc(Pool& p) {
        if (p.free_list.empty()) throw PagedKVOutOfBlocks("paged kv: pool exhausted");
        const int b = p.free_list.back();
        p.free_list.pop_back();
        p.active[b] = 1;
        return b;
    }

    // Evicts LRU entries until each pool has the requested free blocks; throws (slot state untouched) if even an
    // empty cache cannot provide them.
    void reserve(int full_needed, int swa_needed) {
        while ((full_.n_free() < full_needed || swa_.n_free() < swa_needed) && !lru_.empty()) evict_lru();
        if (full_.n_free() < full_needed || swa_.n_free() < swa_needed) {
            throw PagedKVOutOfBlocks("paged kv: out of K/V blocks (need full " + std::to_string(full_needed) + " / swa " +
                                     std::to_string(swa_needed) + ", free " + std::to_string(full_.n_free()) + " / " +
                                     std::to_string(swa_.n_free()) + ")");
        }
    }

    void evict_lru() {
        Entry e = std::move(lru_.back());
        lru_.pop_back();
        for (int b : e.full) full_.dec_cache(b);
        for (int b : e.swa) swa_.dec_cache(b);
        if (on_evict_) on_evict_(e.id);
    }

    static void count(const Pool& p, int& used, int& cached) {
        used = cached = 0;
        for (size_t b = 0; b < p.active.size(); ++b) {
            if (p.active[b] > 0) ++used;
            else if (p.cache[b] > 0) ++cached;
        }
    }

    Slot& slot(int s) {
        if (s < 0 || s >= cfg_.max_batch) throw std::out_of_range("paged kv: slot out of range");
        return slots_[s];
    }
    const Slot& slot(int s) const {
        if (s < 0 || s >= cfg_.max_batch) throw std::out_of_range("paged kv: slot out of range");
        return slots_[s];
    }

    Config cfg_;
    Pool full_, swa_;
    HashIndex full_index_, swa_index_;
    std::vector<Slot> slots_;
    std::list<Entry> lru_; // most recently used first
    uint64_t next_id_ = 1;
    uint64_t stats_hits_ = 0, stats_misses_ = 0, stats_cow_ = 0;
    std::function<void(uint64_t)> on_evict_;
};

} // namespace inkling
