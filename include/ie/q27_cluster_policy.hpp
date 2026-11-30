#pragma once
#include <cstdint>

namespace ie {
// One stable cohort, not a server-wide performance history. Call issue once per
// dispatched group, even if its landing later proves unusable as a sample.
struct Q27ClusterPolicy {
    static constexpr uint64_t probe_floor = 90000, band_width = 16384;
    // Split each band at the legacy wall too: a new cohort with no samples
    // starts from the same choice the fixed budget would have made.
    static constexpr uint64_t band(uint64_t sum, uint64_t budget) {
        return 2 * (sum / band_width) + (sum <= budget);
    }
    struct Cost {
        unsigned n = 0;
        double ms = 0;
        uint64_t tokens = 0;
        constexpr double per_token() const { return tokens ? ms / double(tokens) : 0; }
    } cost[2];
    unsigned issued = 0;
    bool winner = false;
    constexpr void reset(bool legacy) { *this = {}; winner = legacy; }
    constexpr void observe(bool round, double ms, uint64_t tokens) {
        if (issued > 8 || !tokens || !(ms > 0)) return;
        auto& c = cost[round]; ++c.n; c.ms += ms; c.tokens += tokens;
    }
    constexpr bool issue() {
        if (issued == 72) { issued = 0; cost[0] = {}; cost[1] = {}; }
        if (issued == 8 && cost[0].n >= 3 && cost[1].n >= 3 &&
            cost[!winner].per_token() < 0.95 * cost[winner].per_token()) winner = !winner;
        ++issued;
        return issued <= 4 ? false : issued <= 8 ? true : winner;
    }
};
} // namespace ie
