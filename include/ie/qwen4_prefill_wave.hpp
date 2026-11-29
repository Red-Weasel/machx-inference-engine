#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace ie {

// Short-continuation retention: n is this chunk's routed-row count, not an across-request heat estimate.
// Keep the busiest residents; break ties by recency, then expert id for a deterministic pin set.
template <class Job>
bool q4e_prefill_pin_before(const Job& a, std::uint64_t astamp,
                           const Job& b, std::uint64_t bstamp) {
    if (a.n != b.n) return a.n > b.n;
    if (astamp != bstamp) return astamp > bstamp;
    return a.e < b.e;
}

// Consume low-demand misses first so the bounded ring finishes with the highest-demand misses.
// On equal demand, lower expert ids survive last. This also defines the post-pass LRU stamp order.
template <class Job>
bool q4e_prefill_demand_before(const Job& a, const Job& b) {
    if (a.n != b.n) return a.n < b.n;
    return a.e > b.e;
}

template <class Job>
bool q4e_prefill_retention_before(const Job& a, const Job& b) {
    if (a.grp != b.grp) return a.grp < b.grp;
    if (a.grp == 2) return q4e_prefill_demand_before(a, b);
    return a.e < b.e; // keep resident execution in expert-id order
}

// After ALL wave fills/reads have been submitted, rank only the survivors for the next forward. Never use
// a job's saved slot pointer: a later wave may have replaced that generation. Neither maps nor bytes move.
// The caller clears temporary pin masks first. Quarantined slots and inconsistent/stale mappings are untouched.
template <class Jobs, class SlotMap, class Experts, class Stamps>
void q4e_prefill_restamp(const Jobs& jobs, const SlotMap& slot_of, const Experts& expert_in,
                         Stamps& last_use, std::uint64_t& clock) {
    std::vector<std::size_t> live;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto s = slot_of[jobs[j].e];
        if (s >= 0 && std::size_t(s) < expert_in.size() && expert_in[s] == int(jobs[j].e) &&
            last_use[s] != UINT64_MAX) live.push_back(j);
    }
    std::sort(live.begin(), live.end(), [&](std::size_t a, std::size_t b) {
        return q4e_prefill_demand_before(jobs[a], jobs[b]);
    });
    for (auto j : live) last_use[slot_of[jobs[j].e]] = ++clock;
}

// Prefill jobs are ordered as unpinned residents (grp=0), pinned residents (1), then misses (2).
// Pinned slots cannot be refilled during this pass, so they do not consume the wave's eviction budget.
// hits_first ends a resident wave before its first miss: cached kernels can be submitted before the
// next wave's uploads, rather than waiting behind that wave's copy-queue fence. It does not reorder jobs
// or enlarge any wave's unpinned budget. The caller must supply begin < jobs.size() and wave_max > 0.
template <class Jobs>
std::size_t q4e_prefill_wave_end(const Jobs& jobs, std::size_t begin,
                               std::uint32_t wave_max, bool hits_first) {
    std::size_t end = begin;
    std::uint32_t unpinned = 0;
    while (end < jobs.size() && (jobs[end].grp == 1 || unpinned < wave_max)) {
        if (hits_first && jobs[begin].grp != 2 && jobs[end].grp == 2) break;
        if (jobs[end].grp != 1) ++unpinned;
        ++end;
    }
    return end;
}

} // namespace ie
