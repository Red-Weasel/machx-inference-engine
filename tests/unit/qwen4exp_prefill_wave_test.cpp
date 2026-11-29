// CPU-only scheduling invariant check; no SYCL runtime or model. Assertions must stay enabled.
#include "ie/qwen4_prefill_wave.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Job { int expert; std::uint8_t grp; };

struct RetainJob { unsigned e, n, off = 0; std::uint8_t grp = 2; };

static std::vector<int> check_retention(unsigned slots, unsigned ring, unsigned resident,
                                       unsigned misses, bool split, bool reverse_input) {
    const unsigned count = slots + misses;
    std::vector<int> slot_of(count, -1), expert_in(slots + 2, -1), reader(slots + 2, -1);
    std::vector<unsigned> generation(slots + 2, 0);
    std::vector<std::uint64_t> stamp(slots + 2, UINT64_MAX);
    // Reversed physical layout plus quarantined slots at both ends: ids are not slot addresses.
    for (unsigned e = 0; e < slots; ++e) {
        const unsigned s = slots - e;
        slot_of[e] = int(s); expert_in[s] = int(e); stamp[s] = e + 1;
    }
    std::uint64_t clock = slots + 1;
    std::vector<RetainJob> jobs;
    for (unsigned e = 0; e < resident; ++e) jobs.push_back({e, 1 + (e * 37) % 17, 0, 0});
    for (unsigned e = slots; e < count; ++e) jobs.push_back({e, 1 + (e * 37) % 17});
    if (reverse_input) std::reverse(jobs.begin(), jobs.end());
    std::vector<unsigned> res;
    for (unsigned j = 0; j < jobs.size(); ++j) if (jobs[j].grp == 0) res.push_back(j);
    std::sort(res.begin(), res.end(), [&](unsigned a, unsigned b) {
        return ie::q4e_prefill_pin_before(jobs[a], stamp[slot_of[jobs[a].e]], jobs[b], stamp[slot_of[jobs[b].e]]);
    });
    const unsigned keep = std::min(resident, slots - ring);
    for (unsigned i = 0; i < keep; ++i) {
        jobs[res[i]].grp = 1;
        stamp[slot_of[jobs[res[i]].e]] = UINT64_MAX - 1;
    }
    std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return ie::q4e_prefill_retention_before(a, b); });

    // Rebuild the gathered layout exactly as scheduling requires; reduction still visits expert ids ascending.
    std::vector<unsigned> offsets(count), lengths(count), gathered;
    for (auto& j : jobs) {
        j.off = unsigned(gathered.size()); offsets[j.e] = j.off; lengths[j.e] = j.n;
        for (unsigned row = 0; row < j.n; ++row) gathered.push_back(j.e * 100 + row);
    }
    for (unsigned row = 0; row < 17; ++row) {
        int previous = -1;
        for (unsigned e = 0; e < count; ++e) if (row < lengths[e]) {
            const unsigned cell = offsets[e] + row;
            assert(cell < gathered.size() && gathered[cell] == e * 100 + row);
            assert(int(gathered[cell] / 100) > previous);
            previous = int(e);
        }
    }

    unsigned uploaded = 0;
    int wave = 0;
    for (std::size_t begin = 0; begin < jobs.size(); ++wave) {
        const auto end = ie::q4e_prefill_wave_end(jobs, begin, ring / 2, split);
        assert(end > begin);
        struct Use { unsigned slot, gen, expert; };
        std::vector<Use> uses;
        for (auto j = begin; j < end; ++j) {
            int s = slot_of[jobs[j].e];
            if (s < 0) {
                s = int(std::min_element(stamp.begin(), stamp.end()) - stamp.begin());
                assert(s > 0 && unsigned(s) <= slots);
                assert(reader[s] <= (wave < 2 ? -1 : wave - 2));
                slot_of[expert_in[s]] = -1;
                expert_in[s] = int(jobs[j].e); slot_of[jobs[j].e] = s;
                ++generation[s]; ++uploaded;
            }
            stamp[s] = jobs[j].grp == 1 ? UINT64_MAX - 1 : ++clock;
            reader[s] = wave;
            uses.push_back({unsigned(s), generation[s], jobs[j].e});
        }
        for (auto u : uses) { assert(expert_in[u.slot] == int(u.expert)); assert(generation[u.slot] == u.gen); }
        begin = end;
    }
    assert(uploaded == misses);
    std::vector<RetainJob> missed;
    for (const auto& j : jobs) {
        if (j.grp == 1) assert(slot_of[j.e] >= 0);
        if (j.grp == 2) missed.push_back(j);
    }
    std::sort(missed.begin(), missed.end(), [](const auto& a, const auto& b) { return ie::q4e_prefill_demand_before(a, b); });
    for (unsigned i = 0; i < std::min(misses, ring); ++i) assert(slot_of[missed[missed.size() - 1 - i].e] >= 0);

    const auto old_map = slot_of, old_experts = expert_in;
    const auto old_generation = generation;
    const auto old_clock = clock;
    ie::q4e_prefill_restamp(jobs, slot_of, expert_in, stamp, clock);
    assert(slot_of == old_map && expert_in == old_experts && generation == old_generation);
    assert(stamp.front() == UINT64_MAX && stamp.back() == UINT64_MAX);
    std::vector<RetainJob> live;
    for (const auto& j : jobs) if (slot_of[j.e] >= 0) live.push_back(j);
    std::sort(live.begin(), live.end(), [](const auto& a, const auto& b) { return ie::q4e_prefill_demand_before(a, b); });
    for (unsigned i = 0; i < live.size(); ++i) assert(stamp[slot_of[live[i].e]] == old_clock + i + 1);
    std::sort(expert_in.begin(), expert_in.end());
    return expert_in;
}

static void check(unsigned slots, unsigned ring, unsigned resident, unsigned misses, bool split) {
    const unsigned pinned = std::min(resident, slots - ring);
    const unsigned unpinned = resident - pinned;
    std::vector<Job> jobs;
    for (unsigned e = 0; e < resident; ++e) jobs.push_back({int(e), std::uint8_t(e < unpinned ? 0 : 1)});
    for (unsigned e = 0; e < misses; ++e) jobs.push_back({int(slots + e), 2});
    // One additional quarantined slot: neither ordinary LRU nor pinning may take it.
    std::vector<int> expert(slots + 1), reader(slots + 1, -1);
    std::vector<std::uint64_t> stamp(slots + 1);
    for (unsigned s = 0; s <= slots; ++s) { expert[s] = int(s); stamp[s] = s + 1; }
    expert[slots] = -1;
    stamp[slots] = UINT64_MAX;
    for (unsigned s = unpinned; s < resident; ++s) stamp[s] = UINT64_MAX - 1;
    std::uint64_t clock = slots + 1;
    unsigned uploaded = 0, mixed = 0;
    int wave = 0;
    for (std::size_t begin = 0; begin < jobs.size(); ++wave) {
        const auto end = ie::q4e_prefill_wave_end(jobs, begin, ring / 2, split);
        assert(end > begin && end <= jobs.size());
        if (!split) {
            // The disabled feature must retain the previous loop's exact boundaries.
            auto old_end = begin;
            for (unsigned np = 0; old_end < jobs.size() && (jobs[old_end].grp == 1 || np < ring / 2); ++old_end)
                if (jobs[old_end].grp != 1) ++np;
            assert(end == old_end);
        }
        unsigned np = 0, hits = 0, fills = 0;
        std::vector<unsigned> used;
        for (auto j = begin; j < end; ++j) {
            np += jobs[j].grp != 1;
            auto it = std::find(expert.begin(), expert.end(), jobs[j].expert);
            unsigned slot;
            if (it == expert.end()) {
                slot = unsigned(std::min_element(stamp.begin(), stamp.end()) - stamp.begin());
                assert(slot < slots);
                // The copy-queue fence waits for wave i-2 and all earlier readers (or the initial q fence).
                assert(reader[slot] <= (wave < 2 ? -1 : wave - 2));
                expert[slot] = jobs[j].expert;
                ++uploaded; ++fills;
            } else { slot = unsigned(it - expert.begin()); ++hits; }
            stamp[slot] = ++clock;
            if (jobs[j].grp == 1) stamp[slot] = UINT64_MAX - 1;
            reader[slot] = wave;
            used.push_back(slot);
        }
        assert(np <= ring / 2);
        // No fill may overwrite an earlier job of this wave before its kernels run.
        for (auto j = begin; j < end; ++j) assert(expert[used[j - begin]] == jobs[j].expert);
        mixed += hits && fills;
        begin = end;
    }
    assert(uploaded == misses); // every initial resident reused; every absent expert uploaded exactly once
    if (split) assert(mixed == 0);
}

int main() {
    unsigned cases = 0;
    for (unsigned slots : {33u, 64u, 157u, 257u, 304u})
        for (unsigned ring : {16u, 32u, 64u, 96u}) {
            if (ring > slots) continue;
            for (unsigned resident = 0; resident <= slots; ++resident)
                for (unsigned misses : {0u, 1u, 7u, 47u, 48u, 49u, 200u, 512u})
                    for (bool split : {false, true}) { check(slots, ring, resident, misses, split); ++cases; }
        }
    // A short resident wave otherwise waits for the following misses' uploads.
    std::vector<Job> boundary{{0, 0}, {1, 1}, {2, 1}, {3, 2}};
    assert(ie::q4e_prefill_wave_end(boundary, 0, 48, false) == 4);
    assert(ie::q4e_prefill_wave_end(boundary, 0, 48, true) == 3);
    std::printf("PASS: %u cache/wave cases; default boundaries, refill fences, quarantine, exact-once uploads\n", cases);

    RetainJob a{1, 5}, b{2, 5}, hot{3, 6};
    assert(ie::q4e_prefill_pin_before(hot, 1, a, 100));
    assert(ie::q4e_prefill_pin_before(a, 20, b, 10));
    assert(ie::q4e_prefill_pin_before(a, 20, b, 20));
    assert(!ie::q4e_prefill_pin_before(b, 20, a, 20));
    assert(ie::q4e_prefill_demand_before(b, a)); // lower id survives later on equal demand
    std::vector<RetainJob> stale{{0, 9}, {1, 8}};
    std::vector<int> stale_map{1, 0}, stale_experts{1, 2};
    std::vector<std::uint64_t> stale_stamps{UINT64_MAX, 7};
    std::uint64_t stale_clock = 10;
    ie::q4e_prefill_restamp(stale, stale_map, stale_experts, stale_stamps, stale_clock);
    assert(stale_clock == 10 && stale_stamps[0] == UINT64_MAX && stale_stamps[1] == 7);

    unsigned retention_cases = 0;
    for (unsigned slots : {33u, 64u, 157u, 257u, 304u})
        for (unsigned ring : {16u, 32u, 64u, 96u}) {
            if (ring > slots) continue;
            for (unsigned resident : {0u, 1u, slots / 2, slots - 1, slots})
                for (unsigned misses : {0u, 1u, ring - 1, ring + 1, 512u - slots})
                    for (bool split : {false, true}) {
                        const auto normal = check_retention(slots, ring, resident, misses, split, false);
                        assert(normal == check_retention(slots, ring, resident, misses, split, true));
                        retention_cases += 2;
                    }
        }
    std::printf("PASS: %u retention cases; deterministic ties, survivors, generations, fences and reduction layout\n", retention_cases);
}
