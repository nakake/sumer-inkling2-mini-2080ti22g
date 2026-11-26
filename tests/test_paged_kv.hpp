#pragma once

#include "inkling/paged_kv.hpp"

#include <cstdint>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace inkling {

inline void test_paged_kv(const std::function<void(bool, const std::string&)>& check) {
    auto seq = [](int n, int32_t base) {
        std::vector<int32_t> v(n);
        for (int i = 0; i < n; ++i) v[i] = base + i;
        return v;
    };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    auto inv = [&](const PagedKVManager& m, const std::string& what) {
        std::string why;
        const bool ok = m.check_invariants(&why);
        check(ok, what + (ok ? "" : " (" + why + ")"));
    };
    const std::vector<ImageSpanTag> none;
    auto geometry = [](int batch, int full_blocks, int swa_blocks) {
        PagedKVManager::Config c;
        c.max_batch = batch;
        c.max_full_blocks = 64;   // 1024 positions per slot
        c.n_swa = 64;
        c.swa_ring_blocks = paged_swa_ring_blocks(c.n_swa, 64); // (64 + 64 - 1) / 16 + 2 = 9
        c.num_full_blocks = full_blocks;
        c.num_swa_blocks = swa_blocks;
        return c;
    };

    check(kv_blocks_for(0) == 0 && kv_blocks_for(1) == 1 && kv_blocks_for(16) == 1 && kv_blocks_for(17) == 2,
          "paged: kv_blocks_for rounds up to 16-row blocks");
    check(paged_swa_ring_blocks(1024, 256) == 81 && paged_swa_ring_blocks(1024, 16) == 69,
          "paged: ring = (n_swa + max(64, chunk) - 1) / 16 + 2");

    // Allocation, release and stats.
    {
        PagedKVManager m(geometry(2, 32, 32));
        std::vector<CowCopyOp> cow;
        m.prepare_write(0, 0, 20, cow);
        PagedKVStats st = m.stats();
        check(cow.empty() && st.full_used == 2 && st.swa_used == 2 && st.full_total == 32 && m.slot_pos(0) == 20,
              "paged: 20 tokens map 2 full + 2 swa blocks");
        check(m.full_block_of(0, 0) >= 0 && m.full_block_of(0, 19) >= 0 && m.full_block_of(0, 20) != m.full_block_of(0, 0) &&
              m.full_block_of(0, 32) == -1, "paged: positions map to their block, unwritten ones do not");
        bool threw = false;
        try { m.prepare_write(0, 5, 3, cow); } catch (const std::logic_error&) { threw = true; }
        check(threw, "paged: a write must start at the slot position");
        m.reset_slot(0);
        st = m.stats();
        check(st.full_used == 0 && st.swa_used == 0 && m.slot_pos(0) == 0, "paged: reset_slot frees every block");
        inv(m, "paged: invariants after alloc/free");
    }

    // SWA recycling and ring wrap at unaligned chunk starts: the window of the next query stays mapped, older
    // blocks return to the pool, and a slot never holds more than the ring.
    {
        PagedKVManager m(geometry(1, 64, 9));
        std::vector<CowCopyOp> cow;
        const int chunks[] = {13, 64, 7, 64, 1, 1, 30, 64, 64, 3, 64, 50, 64, 64, 64, 9, 64};
        bool window_ok = true, bounded = true, need_ok = true;
        int pos = 0;
        for (int n : chunks) {
            const PagedKVStats before = m.stats();
            const PagedBlockNeed need = m.need_to_reach(0, pos + n);
            m.prepare_write(0, pos, n, cow);
            const PagedKVStats after = m.stats();
            need_ok &= after.full_used - before.full_used == need.full && std::max(0, after.swa_used - before.swa_used) == need.swa; // net frees read as 0
            pos += n;
            for (int p = std::max(0, pos - 64); p < pos; ++p) window_ok &= m.swa_block_of(0, p) >= 0;
            bounded &= after.swa_used <= 9 && m.slot_swa_lo(0) == (std::max(0, pos - n - 64) >> 4);
        }
        check(pos > 600 && window_ok, "paged: SWA window of the next query stays mapped across ring wraps");
        check(bounded, "paged: SWA blocks older than the window are recycled (slot holds <= ring)");
        check(need_ok, "paged: need_to_reach predicts the blocks each write takes");
        check(m.stats().full_used == kv_blocks_for(pos), "paged: full layers keep every block");
        check(cow.empty(), "paged: an unshared slot never copies");
        inv(m, "paged: invariants after ring wrap");
        m.reset_slot(0);
        check(m.stats().swa_used == 0 && m.stats().full_used == 0, "paged: reset after recycling frees everything");
    }

    // Exact-length prefix sharing with copy-on-write of the partial tail block.
    {
        PagedKVManager m(geometry(3, 64, 64));
        std::vector<uint64_t> evicted;
        m.set_on_evict([&](uint64_t id) { evicted.push_back(id); });
        std::vector<CowCopyOp> cow;
        const auto sys = seq(58, 1000);
        const auto p1 = cat(sys, seq(12, 5000));
        const auto p2 = cat(sys, seq(9, 7000));
        m.prepare_write(0, 0, 58, cow);
        uint64_t id = 0;
        check(m.register_prefix(0, p1, 58, none, &id) && id != 0, "paged: register a 58-token prefix");
        check(!m.register_prefix(0, p1, 58, none, nullptr), "paged: the same prefix registers once");
        check(m.has_prefix(p2, 58, none) && m.match_len(p2, none) == 58 && m.match_len(sys, none) == 0,
              "paged: lookups match strict prefixes only");
        const PagedKVStats st0 = m.stats();
        uint64_t rid = 0;
        check(m.restore_prefix(1, p1, none, &rid) == 58 && rid == id && m.slot_pos(1) == 58, "paged: restore maps 58 tokens");
        bool same = true;
        for (int p = 0; p < 58; ++p) same &= m.full_block_of(1, p) == m.full_block_of(0, p);
        for (int p = 0; p < 58; ++p) same &= m.swa_block_of(1, p) == m.swa_block_of(0, p);
        const PagedKVStats st1 = m.stats();
        check(same && st1.full_used == st0.full_used && st1.swa_used == st0.swa_used,
              "paged: restore shares the physical blocks (nothing allocated)");
        const int shared_tail = m.full_block_of(1, 57);
        m.prepare_write(1, 58, 12, cow);
        check(cow.size() == 2 && cow[0].n_rows == 10 && cow[1].n_rows == 10 && cow[0].src_blk == shared_tail &&
              !cow[0].swa && cow[1].swa, "paged: write after a non-aligned restore copies the 10-row tail (full + swa)");
        check(m.full_block_of(1, 57) != shared_tail && m.full_block_of(1, 48) == m.full_block_of(1, 63) &&
              m.full_block_of(1, 47) == m.full_block_of(0, 47), "paged: only the tail block is private after the copy");
        cow.clear();
        m.prepare_write(1, 70, 5, cow);
        check(cow.empty(), "paged: a private tail block is written in place");
        m.prepare_write(0, 58, 1, cow);
        check(cow.size() == 2 && cow[0].src_blk == shared_tail, "paged: the registering slot copies too (entry keeps its rows)");
        cow.clear();
        // Block-aligned prefix: no copy at all.
        m.prepare_write(0, 59, 5, cow);
        const auto p3 = cat(seq(64, 2000), seq(4, 1));
        m.reset_slot(2);
        m.prepare_write(2, 0, 64, cow);
        check(m.register_prefix(2, p3, 64, none, nullptr), "paged: register a 64-token prefix");
        m.reset_slot(2);
        cow.clear();
        check(m.restore_prefix(2, p3, none, nullptr) == 64, "paged: restore the aligned prefix");
        m.prepare_write(2, 64, 4, cow);
        check(cow.empty(), "paged: block-aligned restore needs no copy-on-write");
        check(m.stats().cow_copies == 4 && m.stats().prefix_hits == 2, "paged: stats count copies and hits");
        inv(m, "paged: invariants after sharing");
        for (int s = 0; s < 3; ++s) m.reset_slot(s);
        const PagedKVStats st2 = m.stats();
        check(st2.full_used == 0 && st2.swa_used == 0 && st2.full_cached > 0 && st2.prefix_entries == 2,
              "paged: entries keep their blocks after every slot resets");
        m.clear_prefixes();
        const PagedKVStats st3 = m.stats();
        check(st3.full_cached == 0 && st3.swa_cached == 0 && evicted.size() == 2, "paged: clearing entries frees their blocks");
        inv(m, "paged: invariants after clear");
    }

    // Image spans: a different image (same placeholder tokens) never matches.
    {
        PagedKVManager m(geometry(2, 64, 64));
        std::vector<CowCopyOp> cow;
        const auto toks = seq(80, 300);
        const ImageSpanTag img{10, 20, 0xaa, 0xbb}, other{10, 20, 0xac, 0xbb}, late{70, 5, 1, 2};
        m.prepare_write(0, 0, 40, cow);
        check(m.register_prefix(0, toks, 40, {img}, nullptr), "paged: register a prefix with an image span");
        check(m.match_len(toks, {img}) == 40, "paged: same image hash matches");
        check(m.match_len(toks, {other}) == 0, "paged: different image hash does not match");
        check(m.match_len(toks, none) == 0, "paged: missing image span does not match");
        check(m.match_len(toks, {img, late}) == 40, "paged: spans starting past the prefix are ignored");
        check(m.restore_prefix(1, toks, {other}, nullptr) == 0 && m.slot_pos(1) == 0, "paged: restore refuses the other image");
        check(m.stats().prefix_misses == 1, "paged: the refused restore counts as a miss");
    }

    // Dedup: a second prefix computed independently in another slot reuses the first entry's complete blocks.
    {
        PagedKVManager m(geometry(3, 64, 64));
        std::vector<CowCopyOp> cow;
        const auto sys = seq(48, 4000);
        const auto a = cat(sys, seq(20, 1));
        const auto b = cat(sys, seq(20, 2));
        m.prepare_write(0, 0, 48, cow);
        m.prepare_write(1, 0, 60, cow);
        check(m.register_prefix(0, a, 48, none, nullptr) && m.register_prefix(1, b, 60, none, nullptr), "paged: two entries");
        m.reset_slot(0);
        m.reset_slot(1);
        check(m.restore_prefix(2, cat(b, {9}), none, nullptr) == 60, "paged: restore the longer entry");
        // Blocks 0..2 come from slot 0's entry, the partial tail (48..59) from slot 1's.
        const PagedKVStats st = m.stats();
        check(st.full_used == 4 && st.full_cached == 0, "paged: deduplicated entry references 3 shared + 1 own block");
        m.reset_slot(2);
        check(m.stats().full_cached == 4, "paged: the duplicate complete blocks of slot 1 were released");
        inv(m, "paged: invariants after dedup");
    }

    // Whole-prompt entries (registered with logits): a prompt equal to the entry restores it whole, and the entry
    // keeps the registering slot's own blocks even where another entry holds blocks of the same token history.
    {
        PagedKVManager m(geometry(3, 64, 64));
        std::vector<CowCopyOp> cow;
        const auto sys = seq(48, 4000);
        const auto p = cat(sys, seq(20, 1)); // 68 tokens
        m.prepare_write(0, 0, 48, cow);
        m.prepare_write(1, 0, 68, cow); // the same 48-token history again, in slot 1's own blocks
        check(m.register_prefix(0, p, 48, none, nullptr), "paged whole: shared-prefix entry");
        check(m.match_len(p, none) == 48, "paged whole: before the whole-prompt entry the strict prefix matches");
        check(m.register_prefix(1, p, 68, none, nullptr, PrefixMeta{true, false}), "paged whole: whole-prompt entry");
        check(m.match_len(p, none) == 68 && m.match_len(cat(p, {9}), none) == 68 && m.match_len(cat(sys, {7}), none) == 48,
              "paged whole: the equal prompt and a longer one match it, a diverging one the shared prefix");
        check(m.restore_prefix(2, p, none, nullptr) == 68 && m.slot_pos(2) == 68, "paged whole: restore maps all 68 tokens");
        bool own = true;
        for (int pos = 0; pos < 68; ++pos) {
            own &= m.full_block_of(2, pos) == m.full_block_of(1, pos) && m.swa_block_of(2, pos) == m.swa_block_of(1, pos);
        }
        check(own && m.full_block_of(2, 0) != m.full_block_of(0, 0),
              "paged whole: the restored blocks are the registering slot's, not the shared-prefix entry's");
        inv(m, "paged whole: invariants");
    }

    // Seeded entries: a seeded lookup sees only them (seed-less ones may come from packed prefills), a seed-less lookup
    // sees every entry, and a seeded entry keeps its slot's blocks even where a seed-less entry has the same history.
    {
        PagedKVManager m(geometry(3, 64, 64));
        std::vector<CowCopyOp> cow;
        const auto t = seq(100, 300);
        m.prepare_write(0, 0, 64, cow);
        m.prepare_write(1, 0, 40, cow);
        check(m.register_prefix(0, t, 64, none, nullptr), "paged seeded: seed-less 64-token entry");
        check(m.register_prefix(1, t, 40, none, nullptr, PrefixMeta{false, true}), "paged seeded: seeded 40-token entry");
        check(m.match_len(t, none) == 64 && m.match_len(t, none, true) == 40,
              "paged seeded: a seeded lookup skips the longer seed-less entry");
        std::vector<int> seeded_blocks, seedless_blocks;
        for (int pos = 0; pos < 40; pos += kKVBlockSize) seeded_blocks.push_back(m.full_block_of(1, pos));
        for (int pos = 0; pos < 40; pos += kKVBlockSize) seedless_blocks.push_back(m.full_block_of(0, pos));
        m.reset_slot(0);
        m.reset_slot(1);
        // 57 free + the other entry's evictable blocks: 4 (seed-less) when keeping the seeded entry, 3 the other way
        check(m.can_allocate_keeping(61, 0, &t, nullptr, true) && !m.can_allocate_keeping(61, 0, &t, nullptr, false),
              "paged seeded: can_allocate_keeping pins the entry the same filter restores");
        check(m.restore_prefix(2, t, none, nullptr, true) == 40, "paged seeded: a seeded restore maps the seeded entry");
        std::vector<int> restored;
        for (int pos = 0; pos < 40; pos += kKVBlockSize) restored.push_back(m.full_block_of(2, pos));
        check(restored == seeded_blocks && restored != seedless_blocks,
              "paged seeded: the seeded entry keeps its own blocks, not the seed-less entry's of the same history");
        m.reset_slot(2);
        check(m.restore_prefix(2, t, none, nullptr) == 64, "paged seeded: a seed-less restore takes the longest entry");
        inv(m, "paged seeded: invariants");
    }

    // LRU eviction with shared parent blocks, OOM and can_allocate.
    {
        PagedKVManager m(geometry(2, 12, 12));
        std::vector<uint64_t> evicted;
        m.set_on_evict([&](uint64_t id) { evicted.push_back(id); });
        std::vector<CowCopyOp> cow;
        const auto t = seq(200, 7);
        uint64_t ida = 0, idb = 0;
        m.prepare_write(0, 0, 64, cow);
        m.register_prefix(0, t, 64, none, &ida);
        m.prepare_write(0, 64, 36, cow);
        m.register_prefix(0, t, 100, none, &idb);
        m.reset_slot(0);
        PagedKVStats st = m.stats();
        check(st.full_cached == 7 && st.full_used == 0 && st.prefix_entries == 2, "paged: A (64) and B (100) share 4 blocks");
        check(m.can_allocate(12, 0) && !m.can_allocate(13, 0), "paged: can_allocate counts cached blocks as evictable");
        check(!m.can_allocate_keeping(12, 0, &t, nullptr) && m.can_allocate_keeping(5, 0, &t, nullptr),
              "paged: blocks of the entry about to be restored are not evictable");
        m.match_len(t, none); // does not touch LRU: A stays the oldest
        m.prepare_write(1, 0, 16 * 7, cow); // 7 blocks: 5 free + evict A (frees nothing: B shares them) + evict B
        check(evicted.size() == 2 && evicted[0] == ida && evicted[1] == idb, "paged: eviction is LRU (A before B)");
        m.reset_slot(1);
        for (int p = 0; p < 160; p += 64) m.prepare_write(0, p, std::min(64, 160 - p), cow); // chunks <= the ring's 64
        const int pos_before = m.slot_pos(0);
        bool oom = false;
        try { m.prepare_write(0, pos_before, 16 * 3, cow); } catch (const PagedKVOutOfBlocks&) { oom = true; }
        check(oom && m.slot_pos(0) == pos_before && !m.can_allocate(3, 0) && m.can_allocate(2, 0),
              "paged: an oversized write throws PagedKVOutOfBlocks and leaves the slot as it was");
        inv(m, "paged: invariants after OOM");
        check(m.need_fresh(70, 200).full == kv_blocks_for(200) - 4 && m.need_fresh(0, 2000).swa == 9,
              "paged: need_fresh counts the uncached tail (swa capped at the ring)");
    }

    // truncate_slot (speculative verify rollback): after writing [p, p + B) and keeping k rows, the slot maps exactly
    // what writing [p, p + k) would have mapped, so the next write and need_to_reach see no difference.
    {
        auto mapped_like = [](const PagedKVManager& m, int s, int pos, int n_swa) {
            const int hi = kv_blocks_for(pos) * kKVBlockSize;
            for (int p = 0; p < pos; ++p) if (m.full_block_of(s, p) < 0) return false;
            if (m.full_block_of(s, hi) >= 0) return false;
            for (int p = std::max(0, pos - n_swa); p < pos; ++p) if (m.swa_block_of(s, p) < 0) return false;
            return m.swa_block_of(s, hi) < 0;
        };
        PagedKVManager m(geometry(2, 32, 32));
        std::vector<CowCopyOp> cow;
        m.prepare_write(0, 0, 5, cow);
        m.prepare_write(0, 5, 8, cow); // within block 0
        m.truncate_slot(0, 7);
        PagedKVStats st = m.stats();
        check(m.slot_pos(0) == 7 && st.full_used == 1 && st.swa_used == 1 && mapped_like(m, 0, 7, 64),
              "paged truncate: within a block keeps the block");
        inv(m, "paged truncate: invariants within a block");
        m.prepare_write(0, 7, 8, cow);  // 7..14
        m.prepare_write(0, 15, 6, cow); // 15..20 crosses into block 1
        st = m.stats();
        check(st.full_used == 2 && st.swa_used == 2, "paged truncate: cross-block write maps block 1");
        m.truncate_slot(0, 16);
        st = m.stats();
        check(m.slot_pos(0) == 16 && st.full_used == 1 && st.swa_used == 1 && mapped_like(m, 0, 16, 64),
              "paged truncate: rollback to a block boundary frees the new block");
        m.prepare_write(0, 16, 4, cow);
        m.truncate_slot(0, 17);
        check(m.stats().full_used == 2 && mapped_like(m, 0, 17, 64), "paged truncate: one kept row keeps its block");
        m.truncate_slot(0, 17);
        check(m.slot_pos(0) == 17 && m.stats().full_used == 2, "paged truncate: to the current position is a no-op");
        bool threw = false;
        try { m.truncate_slot(0, 18); } catch (const std::logic_error&) { threw = true; }
        check(threw && m.slot_pos(0) == 17, "paged truncate: cannot grow the slot");
        m.truncate_slot(0, 0);
        st = m.stats();
        check(m.slot_pos(0) == 0 && st.full_used == 0 && st.swa_used == 0, "paged truncate: to 0 frees every block");
        inv(m, "paged truncate: invariants after cross-block rollbacks");
        m.prepare_write(0, 0, 3, cow);
        check(m.stats().full_used == 1 && mapped_like(m, 0, 3, 64), "paged truncate: the slot writes again from 0");
        m.reset_slot(0);
    }

    // Copy-on-write tail: a restored prefix ends mid-block, so the verify write copies the shared block; rolling
    // back keeps the private copy (the cached entry's block is untouched) and frees blocks past the kept rows.
    {
        PagedKVManager m(geometry(2, 32, 32));
        std::vector<CowCopyOp> cow;
        const std::vector<int32_t> prompt = seq(60, 7);
        m.prepare_write(0, 0, 20, cow);
        check(m.register_prefix(0, prompt, 20, none, nullptr), "paged truncate: prefix registered");
        m.reset_slot(1);
        check(m.restore_prefix(1, prompt, none, nullptr) == 20, "paged truncate: prefix restored into slot 1");
        const int shared_tail = m.full_block_of(1, 19);
        check(shared_tail == m.full_block_of(0, 19), "paged truncate: slots share the tail block before the write");
        cow.clear();
        m.prepare_write(1, 20, 8, cow); // 20..27: copy-on-write of block 1 (full + swa)
        check(cow.size() == 2 && m.full_block_of(1, 19) != shared_tail, "paged truncate: verify write copies the tail");
        m.truncate_slot(1, 21);
        check(m.slot_pos(1) == 21 && m.full_block_of(1, 19) != shared_tail && m.full_block_of(1, 20) == m.full_block_of(1, 19) &&
              m.full_block_of(0, 19) == shared_tail, "paged truncate: rollback keeps the private tail copy");
        inv(m, "paged truncate: invariants after a copy-on-write rollback");
        // A rollback into the restored prefix itself drops only this slot's reference on the shared block.
        m.reset_slot(1);
        m.restore_prefix(1, prompt, none, nullptr);
        m.prepare_write(1, 20, 12, cow); // 20..31
        m.prepare_write(1, 32, 4, cow);  // 32..35: block 2
        m.truncate_slot(1, 32);
        check(m.full_block_of(1, 32) == -1 && m.full_block_of(1, 31) >= 0, "paged truncate: block 2 freed after COW");
        inv(m, "paged truncate: invariants with a shared prefix");
        m.reset_slot(0);
        m.reset_slot(1);
        m.clear_prefixes();
        const PagedKVStats st = m.stats();
        check(st.full_used == 0 && st.full_cached == 0 && st.swa_used == 0 && st.swa_cached == 0,
              "paged truncate: no leak after copy-on-write rollbacks");
    }

    // SWA wrap-around: a verify-sized write past n_swa recycles the oldest ring entry and may allocate the next
    // block; rolling back must keep the window of the kept position mapped and return exactly the new block.
    // Real geometry (n_swa 1024, chunk 512: 97-block ring), > 2000 positions, every verify size and keep count.
    {
        PagedKVManager::Config c;
        c.max_batch = 2;
        c.max_full_blocks = 256; // 4096 positions
        c.n_swa = 1024;
        c.swa_ring_blocks = paged_swa_ring_blocks(c.n_swa, 512);
        c.num_full_blocks = 600;
        c.num_swa_blocks = 2 * c.swa_ring_blocks + 4;
        PagedKVManager m(c);
        std::vector<CowCopyOp> cow;
        std::mt19937 rng(777);
        auto window_ok = [&](int s) {
            const int pos = m.slot_pos(s);
            for (int p = std::max(0, pos - c.n_swa); p < pos; ++p) if (m.swa_block_of(s, p) < 0) return false;
            for (int p = 0; p < pos; ++p) if (m.full_block_of(s, p) < 0) return false;
            return m.full_block_of(s, kv_blocks_for(pos) * kKVBlockSize) < 0 && m.swa_block_of(s, kv_blocks_for(pos) * kKVBlockSize) < 0;
        };
        m.prepare_write(0, 0, 512, cow);
        m.prepare_write(0, 512, 512, cow);
        m.prepare_write(1, 0, 512, cow);
        m.prepare_write(1, 512, 512, cow);
        bool ok = true, need_same = true;
        int rollbacks = 0, crossed = 0;
        while (m.slot_pos(0) < 2600 && ok) {
            const int p = m.slot_pos(0);
            const int B = 1 + static_cast<int>(rng() % 8);
            const int keep = 1 + static_cast<int>(rng() % B);
            // Slot 1 writes only the kept rows: the reference the rolled-back slot 0 must equal.
            m.prepare_write(1, p, keep, cow);
            const PagedKVStats before = m.stats();
            m.prepare_write(0, p, B, cow);
            if (kv_blocks_for(p + B) != kv_blocks_for(p)) ++crossed;
            m.truncate_slot(0, p + keep);
            if (keep < B) ++rollbacks;
            const PagedKVStats after = m.stats();
            ok = m.check_invariants() && window_ok(0) && m.slot_pos(0) == p + keep;
            // Both slots now hold the same position, so they map the same number of blocks.
            const PagedBlockNeed n0 = m.need_to_reach(0, p + keep + 9), n1 = m.need_to_reach(1, p + keep + 9);
            need_same &= n0.full == n1.full && n0.swa == n1.swa;
            ok = ok && after.full_used - before.full_used == kv_blocks_for(p + keep) - kv_blocks_for(p);
        }
        check(ok && rollbacks > 100 && crossed > 50, "paged truncate: SWA ring wrap past 2000 positions keeps the window");
        check(need_same, "paged truncate: rolled-back slot needs exactly what a slot that wrote only the kept rows needs");
        check(m.stats().swa_used <= 2 * c.swa_ring_blocks, "paged truncate: SWA blocks stay bounded by the rings");
        bool threw = false;
        try { m.truncate_slot(0, 100); } catch (const std::logic_error&) { threw = true; }
        check(threw && m.check_invariants(), "paged truncate: rollback below the recycled window throws, state intact");
        m.reset_slot(0);
        m.reset_slot(1);
        const PagedKVStats st = m.stats();
        check(st.full_used == 0 && st.swa_used == 0 && m.can_allocate(c.num_full_blocks, c.num_swa_blocks),
              "paged truncate: no block leaks after SWA wrap rollbacks");
    }

    // Random stress: writes, registrations, restores, resets; no leak at the end.
    {
        PagedKVManager m(geometry(4, 40, 30));
        std::mt19937 rng(12345);
        std::vector<CowCopyOp> cow;
        std::vector<std::vector<int32_t>> prompts;
        for (int i = 0; i < 6; ++i) prompts.push_back(cat(seq(40 + 7 * i, 100), seq(300, 1000 * (i + 1))));
        std::vector<int> owner(4, -1);
        bool ok = true;
        int ooms = 0, restores = 0, truncs = 0;
        for (int it = 0; it < 4000 && ok; ++it) {
            const int s = static_cast<int>(rng() % 4);
            const int op = static_cast<int>(rng() % 10);
            if (op == 0 || owner[s] < 0) {
                m.reset_slot(s);
                owner[s] = static_cast<int>(rng() % prompts.size());
                if (m.restore_prefix(s, prompts[owner[s]], none, nullptr) > 0) ++restores;
            } else if (op <= 6) {
                const int pos = m.slot_pos(s);
                const int n = 1 + static_cast<int>(rng() % 40);
                if (pos + n > static_cast<int>(prompts[owner[s]].size())) { owner[s] = -1; continue; }
                try { m.prepare_write(s, pos, n, cow); } catch (const PagedKVOutOfBlocks&) { ++ooms; m.reset_slot(s); owner[s] = -1; }
            } else if (op == 7) {
                // speculative verify: write up to 8 rows, keep a prefix
                const int pos = m.slot_pos(s);
                const int n = 1 + static_cast<int>(rng() % 8);
                if (pos + n > static_cast<int>(prompts[owner[s]].size())) { owner[s] = -1; continue; }
                try {
                    m.prepare_write(s, pos, n, cow);
                    m.truncate_slot(s, pos + 1 + static_cast<int>(rng() % n));
                    ++truncs;
                } catch (const PagedKVOutOfBlocks&) { ++ooms; m.reset_slot(s); owner[s] = -1; }
            } else {
                const int pos = m.slot_pos(s);
                if (pos > 0) m.register_prefix(s, prompts[owner[s]], pos - static_cast<int>(rng() % std::min(pos, 3)), none, nullptr);
            }
            ok = m.check_invariants();
        }
        check(ok, "paged: invariants hold through 4000 random operations");
        check(restores > 50 && ooms > 0 && truncs > 100 && m.stats().cow_copies > 0,
              "paged: stress exercised restores, OOM, rollbacks and copy-on-write");
        for (int s = 0; s < 4; ++s) m.reset_slot(s);
        m.clear_prefixes();
        const PagedKVStats st = m.stats();
        check(st.full_used == 0 && st.full_cached == 0 && st.swa_used == 0 && st.swa_cached == 0 && m.can_allocate(40, 30),
              "paged: no block leaks after the stress cycles");
    }
}

} // namespace inkling
