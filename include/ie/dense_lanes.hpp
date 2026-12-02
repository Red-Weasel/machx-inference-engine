// include/ie/dense_lanes.hpp -- the dense fleet class's request lanes (DenseModelTP, `ie serve --parallel N`): the host-side
// rules, no SYCL, unit-tested on the CPU (tests/unit/dense_lanes_test.cpp). 2026-10-29, serving campaign P3
// (docs/research/2026-10-28-nanbeige43-serving-campaign.md); the 27B's q27_lanes.hpp is the model.
//
// A lane is one sequence's KV on every card (head-sharded: this card's kv heads at the lane's context). Lane 0 is the
// state the load allocated at --ctx; lanes 1..n-1 are allocated at --slot-ctx. The class is ONE pipe stage over all its
// cards (the tensor-parallel forward already runs both cards inside one call), so a lane's prefill pieces are plain
// pf_chunk-row cuts with no pipelined kinds: a 1-row piece is a decode row.
#pragma once

#include "ie/lanes_serve.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

namespace ie {

// One card's slice of a lane's KV: every layer, this card's kv heads, the head dim.
struct DenseLaneShape { uint32_t n_layers = 0, n_kv_heads_card = 0, head_dim = 0; };

// Device bytes of ONE lane on a card at `ctx` positions: K + V, fp16 (KvCache::init without the int8 shadow).
inline uint64_t dense_lane_bytes(const DenseLaneShape& s, uint32_t ctx) {
    return 2ull * s.n_layers * s.n_kv_heads_card * uint64_t(ctx) * s.head_dim * sizeof(uint16_t);
}

// Lanes 1..n-1's context: --slot-ctx, 0 = 65,536 (the engine's lanes default), never above --ctx.
inline uint32_t dense_lane_ctx(uint32_t slot_ctx, uint32_t max_ctx) {
    const uint32_t c = slot_ctx ? slot_ctx : 65536u;
    return c < max_ctx ? c : max_ctx;
}

// The load-time admission of --parallel n_lanes on one card: the n_lanes - 1 extra lanes of lane_bytes each plus the reserve
// must fit what the card reports free (after the weights, lane 0's KV and the workspace). "" = fits; else the refusal.
inline std::string dense_lanes_fit(uint64_t free_bytes, uint64_t lane_bytes, uint32_t n_lanes, uint32_t lane_ctx, uint64_t reserve,
                                   uint32_t card) {
    if (n_lanes <= 1) return {};
    const uint64_t need = uint64_t(n_lanes - 1) * lane_bytes + reserve;
    if (free_bytes >= need) return {};
    char b[320];
    std::snprintf(b, sizeof b, "request lanes: card %u has %.2f GiB free; %u extra lane(s) at ctx %u need %.2f GiB "
                  "(%.3f GiB each) + a %.2f GiB reserve. Lower --parallel or --slot-ctx.", card, free_bytes / 1073741824.0,
                  n_lanes - 1, lane_ctx, (need - reserve) / 1073741824.0, lane_bytes / 1073741824.0, reserve / 1073741824.0);
    return b;
}

// Why `ie serve` runs a one-card dense model WITHOUT request lanes: "" = the lanes are on. asked = IE_DENSE_LANES=1 (off by
// default); parallel = --parallel (0 = auto: one at a time here). Not asked or one request: no reason to report.
struct DenseLanesAsk { bool asked = false, one_card = false, spec = false; uint32_t parallel = 1, max_lanes = 16; };
inline bool dense_lanes_wanted(const DenseLanesAsk& a) { return a.asked && a.parallel > 1; }
inline std::string dense_lanes_refusal(const DenseLanesAsk& a) {
    if (!dense_lanes_wanted(a)) return "not asked for";
    if (!a.one_card)     return "one card only";
    if (a.spec)          return "not with --spec";
    if (a.parallel > a.max_lanes) return "at most " + std::to_string(a.max_lanes) + " lanes";
    return {};
}

// The scheduler's options for dense lanes. The decode quota is on: a long prompt's next piece waits until every decoding lane
// made this many steps (at most quota_max_ms); without it a chat wrote 3 tok/s beside a 6.5K-token prompt (2026-12-02). Only
// the order of whole pieces changes. short_rows = 0: long = above two pieces, not above the default 16,384 rows (short_first
// is off, so it does nothing else). env = IE_DENSE_DECODE_QUOTA (may be null): 0 = off.
inline LanesServe::Options dense_lanes_options(const char* env) {
    LanesServe::Options o;
    o.decode_quota = env && *env ? uint32_t(std::atoi(env) > 0 ? std::atoi(env) : 0) : 32u;
    o.short_rows = 0;
    return o;
}

// The rows of one shared step, before anything runs: every lane exists and appears once (two rows on one KV would race on
// it), and each row's position is the lane's length and inside its context. "" = fine. ctx(lane) / len(lane): its numbers.
template <class Ctx, class Len>
std::string dense_rows_check(const uint32_t* lanes, const uint32_t* pos, uint32_t G, uint32_t n_lanes, Ctx ctx, Len len) {
    for (uint32_t i = 0; i < G; ++i) {
        const std::string at = "row " + std::to_string(i) + ": lane " + std::to_string(lanes[i]);
        if (lanes[i] >= n_lanes) return at + " of " + std::to_string(n_lanes);
        for (uint32_t j = 0; j < i; ++j)
            if (lanes[j] == lanes[i]) return at + " is also row " + std::to_string(j);
        if (pos[i] >= ctx(lanes[i])) return at + ": position " + std::to_string(pos[i]) + " is past its context " + std::to_string(ctx(lanes[i]));
        if (pos[i] != len(lanes[i])) return at + ": position " + std::to_string(pos[i]) + ", but it holds " + std::to_string(len(lanes[i]));
    }
    return {};
}

// [p, end) in pf_chunk-row pieces (the last one shorter).
inline void dense_lane_pieces(uint32_t p, uint32_t end, uint32_t pf_chunk, std::vector<LanesChunk>& out) {
    const uint32_t piece = pf_chunk ? pf_chunk : 1u;
    for (uint32_t q = p; q < end; q += piece) out.emplace_back(q, end - q < piece ? end - q : piece);
}

// The lane plan for a T-token prompt with [0, reused) restored: the pipe runs [reused, Tp) in pf_chunk pieces, where Tp is
// the prompt-cache boundary snap_at (the cache on and snap_at past what was restored: prompt_end inserts there and runs the
// tail [snap_at, T) in its turn, the 27B's protocol) else T. No shared-prefix mark yet (dense inserts no shared prefix).
inline LanesPlan dense_lane_plan(uint32_t T, uint32_t reused, uint32_t snap_at, bool cache_on, uint32_t pf_chunk) {
    LanesPlan p;
    p.Tp = (cache_on && snap_at > reused && snap_at <= T) ? snap_at : T;
    dense_lane_pieces(reused, p.Tp, pf_chunk, p.chunks);
    return p;
}

// The prompt positions a restore serves when the cache's deepest entry holds `match` of them: at least one row is left to
// run (its logits sample the first id). KV only, so a deeper entry serves any shorter prefix (fleet_cache_restore's rule).
inline uint32_t dense_cache_serves(uint32_t match, uint32_t T) { return T == 0 ? 0u : match < T ? match : T - 1; }

// The prompt's end, [0, Tp) in: the snapshot at snap_at (--parallel 1's rule: the cache on and snap_at past what was
// restored), then the rows [Tp, T). held() = the lane's KV length. insert(n) snapshots the lane's [0, n); run(p0, n) runs
// prompt rows. Nothing is inserted unless the lane holds exactly Tp: a wrong snapshot would reach other chats. ran = run() ran.
template <class Held, class Insert, class Run>
std::string dense_lane_prompt_end(uint32_t T, uint32_t Tp, uint32_t reused, uint32_t snap_at, bool cache_on, uint32_t pf_chunk,
                                  Held held, Insert insert, Run run, bool& ran) {
    ran = false;
    const bool snap = cache_on && snap_at > reused && snap_at <= T;
    if (Tp != (snap ? snap_at : T)) return "the plan ends at " + std::to_string(Tp) + " of " + std::to_string(T);
    if (held() != Tp) return "the lane holds " + std::to_string(held()) + " positions, the plan ends at " + std::to_string(Tp);
    if (snap) insert(Tp);
    std::vector<LanesChunk> tail;
    dense_lane_pieces(Tp, T, pf_chunk, tail);
    for (const auto& [p0, n] : tail) {
        if (auto e = run(p0, n); !e.empty()) return e;
        ran = true;
    }
    return {};
}

// The reply snapshot (prompt ++ out). pos = the positions the lane has run; a "length" reply's last id has not run yet, so
// run(id, pos) runs it first (--parallel 1 does too). insert(tokens) only when the lane holds exactly those tokens' positions.
template <class Held, class Run, class Insert>
std::string dense_lane_finish(const std::vector<int32_t>& prompt, std::span<const int32_t> out, uint32_t pos,
                              Held held, Run run, Insert insert) {
    std::vector<int32_t> full(prompt);
    full.insert(full.end(), out.begin(), out.end());
    if (held() != pos) return "reply snapshot: the lane holds " + std::to_string(held()) + " positions, not " + std::to_string(pos);
    if (uint64_t(pos) + 1 == full.size()) {
        if (auto e = run(full[pos], pos); !e.empty()) return "reply snapshot: forwarding the last id: " + e;
    }
    if (held() != full.size())
        return "reply snapshot: the lane holds " + std::to_string(held()) + " positions, prompt ++ reply is " + std::to_string(full.size());
    insert(full);
    return {};
}

}  // namespace ie
