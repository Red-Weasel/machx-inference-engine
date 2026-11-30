// Host-only, injected complete-group wall times and actual emitted token counts.
#include "ie/q27_cluster_policy.hpp"
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

constexpr int exercise_policy() {
    ie::Q27ClusterPolicy p;
    CHECK(p.band(100000, 100000) != p.band(100001, 100000));
    CHECK(p.band(120000, 100000) == p.band(128000, 100000));
    CHECK(p.band(128000, 100000) != p.band(160000, 100000));
    p.reset(false); // over budget: legacy winner is plain
    for (unsigned i = 0; i < 8; ++i) {
        const bool r = p.issue(); CHECK(r == (i >= 4));
        // Plain: 10 ms/token. Rounds: 280/32 = 8.75, even though
        // averaging the four per-cycle ratios would give 11.67 ms/token.
        p.observe(r, r ? 70 : 40, r && i % 2 ? 12 : 4);
    }
    for (unsigned i = 0; i < 64; ++i) CHECK(p.issue());
    CHECK(p.winner);
    for (unsigned i = 0; i < 8; ++i) {
        const bool r = p.issue(); CHECK(r == (i >= 4));
        p.observe(r, r ? 41 : 40, 4); // only 2.4% in favour of plain
    }
    for (unsigned i = 0; i < 64; ++i) CHECK(p.issue());
    for (unsigned i = 0; i < 8; ++i) {
        const bool r = p.issue(); p.observe(r, r ? 70 : 40, 4); // low acceptance
    }
    CHECK(!p.issue()); CHECK(!p.winner);

    p.reset(false);
    for (unsigned i = 0; i < 8; ++i) {
        bool r = p.issue();
        if (i < 6) p.observe(r, r ? 10 : 40, 4); // two round landings lost
    }
    for (unsigned i = 0; i < 64; ++i) CHECK(!p.issue()); // no endless retrials
    p.reset(true); // new near-wall cohort does not inherit the old verdict
    CHECK(p.winner && !p.issued && !p.cost[0].n && !p.cost[1].n);
    return 0;
}
static_assert(exercise_policy() == 0);
int main() { return exercise_policy(); }
