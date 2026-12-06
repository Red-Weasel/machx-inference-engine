// src/engine/engine.cpp — product-facing ie::Engine: load once, streaming
// generate/chat.  Load sequence mirrors tools/ie_bench.cpp; decode loop
// mirrors tools/forward_test.cpp.  Prefill is chunked at opts.prefill_chunk
// (hard cap 256 per docs/known_bugs.md — never submit larger T).
#include "ie/engine.hpp"
#include "ie/ds41_engine.hpp"
#include "ie/mimo26_engine.hpp"
#include "ie/laguna_engine.hpp"
#include "ie/hy4flash_engine.hpp"
#include "ie/xing4_engine.hpp"
#include "ie/lanes_serve.hpp"
#include "ie/inkling_engine.hpp"
#include "ie/inkling2_engine.hpp"
#include "ie/ling32_engine.hpp"
#include "ie/raon1_engine.hpp"
#include "ie/mimo26_host_rules.hpp"  // mimo26_vision_refusal (vision_status_json)
#include "ie/vision_required.hpp"   // vision_required_error: the image encoder is part of the load
#include "ie/ds41_vision.hpp"        // kDs41VisMaxTok (vision_status_json)
#include "ie/prompt_cache_slots.hpp" // prompt_cache_slots_rule (/props "prompt_cache_slots", P4 B45 (3))
#include "ie/dense_lanes.hpp"
#include "ie/dense_fleet_rules.hpp"  // dense_fleet_loads: one-card dense on the fleet class (2026-10-28, serving campaign P1)
#include "ie/prompt_guard.hpp"       // known_bugs 45 (2026-11-05): the content ranges of a rendered chat prompt
#include "../../third_party/nlohmann/json.hpp"
#include "ie/reasoning.hpp"
#include <functional>
#include <future>
#include "ie/qwen4exp.hpp"
#include "ie/deep_pipe.hpp"
#include "ie/q4e_lane_ladder.hpp"
#include "ie/q4e_lanes.hpp"
#include "ie/q35m_lanes.hpp"
#include "ie/q27_lanes.hpp"
#include "ie/lanes_serve.hpp"
#include "ie/glm5next.hpp"
#include "ie/glm5_server.hpp"
#include "ie/server_capabilities.hpp"
#include <charconv>
#include <cmath>
#include "ie/deepseek4.hpp"
#include "ie/dspark_drafter.hpp"
#include "ie/memory_plan.hpp"
#include "ie/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <filesystem>
#include <random>
#include <fstream>
#include <iterator>
#include <vector>

namespace ie {

// known_bugs 45 (2026-11-05): the content ranges of the chat prompt being served on THIS thread. Engine::chat sets them for
// the families that render plain strings (prompt_guard.hpp finds them after the render) and clears them when it returns;
// every encode of that prompt, or of a prefix of it, on the way to the forward goes through encode_served, which clips the
// ranges to its text, so a control-token spelling inside the request's text stays text. Thread-local: a chat() and the
// generate() / lanes entry it calls run on one server thread; a raw-prompt completion never sets them and tokenises as before.
static thread_local std::vector<std::pair<size_t, size_t>> t_chat_guard;
struct ChatGuardScope { ChatGuardScope() { t_chat_guard.clear(); } ~ChatGuardScope() { t_chat_guard.clear(); } };
static std::vector<int32_t> encode_served(const Tokenizer& tok, std::string_view text) {
    return tok.encode(text, /*allow_special=*/true, prompt_guard_clip(t_chat_guard, text.size()));
}

// DeepSeek-V4-Flash state. Opaque to engine.hpp (see the forward declaration
// there) so the whole deepseek4 stack — model, both runtimes, expert cache —
// stays out of every translation unit that only wants an Engine.
struct Q4eBundle {
    Qwen4ExpConfig  cfg;
    DeviceAllocator a1;          // the tail stage's card (split mode only: card nst-1)
    std::vector<std::unique_ptr<DeviceAllocator>> mid_alloc;   // 2026-11-02: the middle stages' cards (cards 1..nst-2)
    Qwen4ExpModel   A, B;        // A: [0, per) or the whole model; B: the tail [.., 48) (lm_head, the MTP head)
    std::vector<std::unique_ptr<Qwen4ExpModel>> mid;           // the middle stages in chain order (nst >= 3), own allocators
    uint32_t        nst = 1;     // pipeline stages: 1 (one card), 2 (A -> B, the two-card split), N (A -> mid... -> B)
    uint32_t        tail_card = 1;   // the card the tail runs on (nst - 1, or nst - 1 / k under IE_Q4E_LOGICAL_CARDS=k)
    bool            split = false;
    bool            p2p   = false;  // wide handoff pushes device-to-device
    bool            vis_card0 = false;   // 2026-10-23: the vision tower on card 0 (the head's bank is on card 1); else card 1
    std::vector<float> wide_b;   // second parity buffer (pipelined prefill)
    std::vector<float> wide;     // pipeline handoff [chunk, 4, hidden]
    // Agent-turn prefix reuse via the engine's generic prompt-cache flow:
    // snapshot at the stable conversation depth, restore when the next
    // prompt extends those tokens (all-or-nothing, like DS4 — the DeltaNet
    // state cannot be truncated).
    std::vector<int32_t> snap_tokens;

    // 2026-11-02: the stage chain, in order: A, the middle stages, B. EVERY path through the model goes through these
    // (GitHub issue 3's first N-card cut wired the middle stages into some paths and not others: a 4-card serve ran 24 of
    // 48 layers and passed its gates), so a new path cannot skip a stage.
    uint32_t n_stages() const noexcept { return split ? 2u + uint32_t(mid.size()) : 1u; }
    Qwen4ExpModel& stage(uint32_t s) { return s == 0 ? A : (split && s + 1 == n_stages()) ? B : *mid[s - 1]; }
    template <class F> std::string each_stage(F&& f) {   // the first message stops the chain
        std::string m = f(A);
        for (size_t i = 0; m.empty() && i < mid.size(); ++i) m = f(*mid[i]);
        if (m.empty() && split) m = f(B);
        return m;
    }
    template <class F> void each_stage_v(F&& f) { f(A); for (auto& M : mid) f(*M); if (split) f(B); }
    // one forward over the split: A embeds and writes the wide state to the host buffer, each middle stage reads and
    // rewrites it (its input copy lands on the card before its blocks run, its output is downloaded after), B reads it and
    // leaves the logits. p2p (nst == 2 only) pushes A's wide state straight into B's device buffer.
    std::string chain(const int32_t* t, uint32_t T, uint32_t pos) {
        std::string m = A.forward_range(t, T, pos, nullptr, wide.data(), nullptr);
        for (size_t i = 0; m.empty() && i < mid.size(); ++i) m = mid[i]->forward_range(t, T, pos, wide.data(), wide.data(), nullptr);
        if (m.empty()) m = B.forward_range(t, T, pos, p2p ? nullptr : wide.data(), nullptr, nullptr, /*wide_in_device=*/p2p);
        return m;
    }
    void reset_all() { each_stage_v([](Qwen4ExpModel& M) { M.reset_state(); }); }
    // 2026-11-08: the deep prefill pipeline for three or more stages (GitHub issue 3's finding 7, rebuilt on our gates): each
    // stage after A reads its part of a chunk on its own thread, chunk k on stage s beside chunk k + 1 on stage s - 1, so an
    // N-card prompt read is bounded by the slowest stage instead of stages 1..N-1 in a row on one thread. The scheduling
    // (both waits, the shared futures, the ring rule) is ie::DeepPipe (include/ie/deep_pipe.hpp, gated by deep_pipe_test).
    // Same kernels in the same order on every stage and the same exact fp32 handoff: bit-identical to the serial chain.
    // IE_Q4E_NO_DEEP_PIPE=1 = the two-thread form (A beside the rest of the chain in a row). Two stages are unchanged.
    std::vector<std::vector<float>> wide_ring;   // [N] the handoff slots: chunk k uses slot k % N
    static bool deep_pipe_on() { static const bool on = std::getenv("IE_Q4E_NO_DEEP_PIPE") == nullptr; return on; }
    float* deep_slot(uint32_t k, uint64_t floats) {
        const uint32_t N = n_stages();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "[qwen4exp] prefill: the deep pipeline, %u stages each on its own thread (IE_Q4E_NO_DEEP_PIPE=1 = "
                                 "stage 0 beside the rest in a row)\n", N);
        if (wide_ring.size() < N) wide_ring.resize(N);
        auto& w = wide_ring[k % N];
        if (w.size() < floats) w.resize(floats);
        return w.data();
    }
    // Stage s's part of chunk [p0, p0 + n) (wb holds the wide state stage s - 1 left): a middle stage rewrites wb, the tail
    // leaves the logits.
    std::string deep_part(uint32_t s, float* wb, const int32_t* bt, uint32_t n, uint32_t p0) {
        const bool tail = s + 1 == n_stages();
        if (auto e = stage(s).forward_range(tail ? nullptr : bt, n, p0, wb, tail ? nullptr : wb, nullptr); !e.empty())
            return "stage " + std::to_string(s) + ": " + e;
        return {};
    }
    // P4 B56: prompt-lookup drafts at one request lane (the 35B split's look_step, qwen35moe_split.hpp, over the two
    // stages). look_step(token, pos) gives the logits of position `pos` for the input `token`, as fwd(T = 1) does. When
    // the last tokens repeat an earlier span of the history, the tokens that followed it run with `token` in ONE
    // forward through the prefill path (every row's logits kept: logits_rows), and the next calls are answered from
    // those rows while the caller's token is the drafted one. A row not followed: both stages go back to
    // look_snapshot's state and the followed rows run again. The rows of a round carry the prefill path's numerics.
    struct Look {
        uint32_t rows = 0, V = 0;
        Ds41NgramIndex idx;
        std::vector<int32_t> vin;
        uint32_t base = 0, n_rows = 0, next = 0;
        sycl::half* d_all = nullptr;                     // [rows, vocab] on the tail stage's card
        // (small rounds do not pay here: 8 rows cost 200 ms, 32 rows 570, 64 rows 720, against a 35-42 ms plain step,
        // and a reply that quotes short pieces of its prompt lost 5-7 % to them. So a lookup needs a repeat of 32
        // tokens, starts at 64 rows, and a failed one blocks lookups for 48 tokens, doubling.)
        uint32_t streak = 0, blocked = 0, block_len = 48, grow = 64;
        uint32_t min = 32, probe = 64, strong = 32, strong_rows = 64, block0 = 48, block_max = 96;
        // A round's cost grows slowly with its rows here (measured 2026-10-04, 2.2K context: 8 rows 200 ms, 32 rows
        // 570, 128 rows 1,350, a 512-row prefill piece ~1,200; a plain step 42 ms): long rounds are what pays, so a
        // round followed to its end is followed by one 4x as long.
        uint32_t grow_mul = 4;
        // The copy cursor: where in the history the round's drafts came from. A reply that copies a text with small
        // changes (a renamed identifier) leaves the draft for a token or two and then goes on copying; the n-gram
        // index would need `min` fresh tokens to find the place again. Instead, after a round with >= kCurKeep rows
        // followed, the next tokens are compared with the source just past the miss: kCurMatch tokens in a row equal
        // to the source within kCurSkip source tokens of it (and kCurAge reply tokens) and the copy goes on from there,
        // at the size it had.
        std::vector<int32_t> hist;
        size_t   src = 0;                  // history index of the round's first draft (vin[1])
        size_t   cur = 0; uint32_t cur_age = 0; bool cur_on = false;
        static constexpr uint32_t kCurKeep = 4, kCurMatch = 4, kCurSkip = 12, kCurAge = 24;
        uint64_t resyncs = 0;
        // The change list: the source tokens a copy did NOT follow (the first token of a renamed identifier). A draft is
        // cut just before the next one, so the round ends where the reply is expected to change and no rows are
        // rolled back; the cursor waits there. A draft cut to fewer than min_rows rows is not run (small rounds do
        // not pay here).
        std::vector<std::pair<int32_t, int32_t>> miss_tok;   // (the token, the source token after it); at most kMissToks, oldest replaced
        uint64_t why_blocked = 0, why_nomatch = 0, why_short = 0;   // plain steps by reason (IE_Q4E_LOOKUP_STATS)
        bool     cut = false;              // this round's draft was cut at a listed token
        uint32_t min_rows = 32;
        static constexpr size_t kMissToks = 32;
        uint64_t cuts = 0;
        uint64_t rounds = 0, drafted = 0, hits = 0, redo = 0, plain = 0;
        double   ms_round = 0, ms_redo = 0, ms_plain = 0;
    } look;
    // P4 B62: the in-place restart points' copies, per stage, in pinned host memory (ie/dn_ladder_plan.hpp keeps the depths)
    std::vector<std::vector<Qwen4ExpModel::StateCopy>> lad;   // [stage][slot] (2026-11-02: a row per stage of the chain)
    uint32_t lad_step = 0, lad_k = 0;                          // fwd_pipelined's regular copies (0 = none)
    std::vector<std::pair<uint32_t, uint32_t>> lad_taken;      // (slot, depth) it took
    void lad_resize(size_t slots) {
        lad.resize(n_stages());
        for (auto& row : lad) if (row.size() < slots) row.resize(slots);
    }
    std::string lad_take(uint32_t slot, uint32_t depth) {
        lad_resize(size_t(slot) + 1);
        std::string m;
        for (uint32_t st = 0; st < n_stages() && m.empty(); ++st) m = stage(st).state_save(lad[st][slot], depth);
        if (!m.empty()) lad[0][slot].depth = 0;
        return m;
    }
    std::string lad_restore(uint32_t slot) {
        if (lad.size() != n_stages() || slot >= lad[0].size() || !lad[0][slot].depth) return "no copy in the slot";
        for (uint32_t st = 1; st < n_stages(); ++st) if (lad[st][slot].depth != lad[0][slot].depth) return "no copy in the slot";
        std::string m;
        for (uint32_t st = 0; st < n_stages() && m.empty(); ++st) m = stage(st).state_restore(lad[st][slot]);
        return m;
    }
    Qwen4ExpModel& tail() { return split ? B : A; }
    std::string look_init(uint32_t rows, uint32_t vocab, uint32_t min_match) {
        if (look.rows) return {};
        look.d_all = sycl::malloc_device<sycl::half>(uint64_t(rows) * vocab, tail().queue());
        if (!look.d_all) return "lookup logits alloc failed";
        look.vin.assign(rows, 0);
        look.V = vocab; look.min = min_match; look.rows = rows;
        return {};
    }
    void look_free() { if (look.d_all) { sycl::free(look.d_all, tail().queue()); look.d_all = nullptr; look.rows = 0; } }
    void look_context(const int32_t* ids, uint32_t n) {
        look.hist.assign(ids, ids + n);
        look.idx.reset(look.hist);
        look.cur_on = false;
    }
    // where the n-gram draft `d` (the continuation of the history's tail) starts in the history: the earlier occurrence
    // whose match with the tail reaches furthest back (ties: the most recent), as Ds41NgramIndex::draft picks it
    size_t look_find_src(const std::vector<int32_t>& d) const {
        const std::vector<int32_t>& h = look.hist;
        const size_t end = h.size(), n = d.size();
        size_t best = 0, best_m = 0;
        for (size_t e = 2; e + n <= end && e < end; ++e) {
            if (h[e - 1] != h[end - 1] || h[e - 2] != h[end - 2]) continue;
            if (!std::equal(d.begin(), d.end(), h.begin() + std::ptrdiff_t(e))) continue;
            size_t m = 2;
            while (m < 64 && e > m && end > m && h[e - m - 1] == h[end - m - 1]) ++m;
            if (m >= best_m) { best_m = m; best = e; }
        }
        return best;
    }
    void look_reset() {
        look_stats();
        Look& s = look;
        s.rounds = s.drafted = s.hits = s.redo = s.plain = s.resyncs = s.cuts = 0; s.cur_on = false; s.cut = false;
        s.why_blocked = s.why_nomatch = s.why_short = 0;
        s.miss_tok.clear(); s.ms_round = s.ms_redo = s.ms_plain = 0;
        s.n_rows = s.next = 0; s.streak = s.blocked = 0; s.block_len = s.block0; s.grow = s.probe;
    }
    // IE_Q4E_LOOKUP_STATS=1: the lookup's and the head's counters of the request so far, then cleared (at a request's end
    // and at the next one's start, whichever first prints)
    void look_stats() {
        Look& s = look;
        if (std::getenv("IE_Q4E_LOOKUP_STATS") && (s.rounds || s.plain))
            std::fprintf(stderr, "[qwen4exp LOOKUP] rounds=%llu drafted=%llu accepted=%llu re-run after a miss=%llu plain steps=%llu "
                         "(%.3f tokens a forward); ms: rounds %.1f, re-runs %.1f, plain %.1f; cursor resyncs %llu\n",
                         (unsigned long long)s.rounds, (unsigned long long)s.drafted, (unsigned long long)s.hits,
                         (unsigned long long)s.redo, (unsigned long long)s.plain,
                         double(s.rounds + s.hits + s.plain) / double(s.rounds + s.redo + s.plain), s.ms_round, s.ms_redo, s.ms_plain,
                         (unsigned long long)s.resyncs);
        if (std::getenv("IE_Q4E_LOOKUP_STATS") && (spec.rounds || spec.off_total))
            std::fprintf(stderr, "[qwen4exp SPEC] draft rounds=%llu, rows answered without a forward=%llu (%.2f tokens a round; %s drafts%s); "
                                 "guard: plain step %.1f ms, steps with rounds off %llu\n",
                         (unsigned long long)spec.rounds, (unsigned long long)spec.hits,
                         spec.rounds ? double(spec.rounds + spec.hits) / double(spec.rounds) : 0.0,
                         ss.on ? "sampled" : "argmax", ss.on ? (" at q temperature x " + std::to_string(ss.qtemp)).c_str() : "",
                         spec.step_n ? spec.step_ms / double(std::min<uint32_t>(spec.step_n, 64)) : 0.0, (unsigned long long)spec.off_total);
        spec.rounds = spec.hits = 0; spec.off_total = spec.on_total = 0;
        if (std::getenv("IE_Q4E_LOOKUP_STATS") && s.plain)
            std::fprintf(stderr, "[qwen4exp LOOKUP] drafts cut at a listed change: %llu (%zu listed); plain steps: %llu no repeat, %llu blocked, "
                         "%llu draft too short\n", (unsigned long long)s.cuts, s.miss_tok.size(), (unsigned long long)s.why_nomatch,
                         (unsigned long long)s.why_blocked, (unsigned long long)s.why_short);
        s.rounds = s.drafted = s.hits = s.redo = s.plain = s.resyncs = s.cuts = 0;
        s.why_blocked = s.why_nomatch = s.why_short = 0;
    }
    std::string look_flush() {
        Look& s = look;
        if (auto e = spec_resolve(); !e.empty()) return e;   // (P4 B63)
        if (s.next < s.n_rows) {
            const uint32_t accepted = s.next;
            const uint32_t n_rows0 = s.n_rows; (void)n_rows0;
            if (s.src) {   // the cursor waits where the reply left the source (a changed word, or the source's other
                           // version in the history: the text after it is the same)
                s.cur = s.src + accepted - 1; s.cur_age = 0; s.cur_on = true;
                if (accepted + 1 < s.n_rows) {   // the source token the reply did not follow, with the one after it
                    const std::pair<int32_t, int32_t> mt{s.vin[accepted], s.vin[accepted + 1]};
                    if (std::find(s.miss_tok.begin(), s.miss_tok.end(), mt) == s.miss_tok.end()) {
                        if (s.miss_tok.size() >= Look::kMissToks) s.miss_tok.erase(s.miss_tok.begin());
                        s.miss_tok.push_back(mt);
                    }
                }
            }
            // the next round is sized to the run that was followed: twice it (a 512-row round costs ~2.3 s, a 128-row
            // one 1.35 s: a reply that leaves the source every 60 tokens wasted most of each long round)
            if (accepted >= Look::kCurKeep) s.grow = std::max(s.probe, std::min(2u * accepted, s.rows));
            else {   // the n-gram lookups step back; the cursor above is not blocked
                s.streak = 0;
                if (accepted < 3) { s.blocked = s.block_len; s.block_len = std::min(s.block_len * 2u, s.block_max); }
            }
            s.n_rows = s.next = 0;
            const auto t0 = std::chrono::steady_clock::now();
            std::string m = each_stage([](Qwen4ExpModel& M) { return M.look_restore(); });
            if (m.empty()) m = fwd(s.vin.data(), accepted, s.base);
            if (!m.empty()) return "look step re-run: " + m;
            s.ms_redo += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++s.redo;
        }
        s.n_rows = s.next = 0;
        return {};
    }
    // max_pos: positions the model holds. logits_host: [vocab] fp16.
    std::string look_step(int32_t token, uint32_t pos, uint32_t max_pos, sycl::half* logits_host) {
        Look& s = look;
        s.idx.push(token);
        s.hist.push_back(token);
        if (s.blocked) --s.blocked;
        sycl::queue& qt = tail().queue();
        const uint64_t row_bytes = uint64_t(s.V) * sizeof(sycl::half);
        if (spec.n) {   // P4 B63: a draft round's rows
            if (spec.next < spec.n && pos == spec.base + spec.next && token == spec.batch[spec.next]) {
                if (ss.on && spec.next + 1 < spec.n) ss_onehot(logits_host, ss.out[spec.next]);   // the row's decided outcome
                else qt.memcpy(logits_host, s.d_all + uint64_t(spec.next) * s.V, row_bytes).wait();   // the last row: the engine samples
                ++spec.next; ++spec.hits;
                if (spec.next == spec.n) return spec_resolve();
                return {};
            }
            if (auto e = spec_resolve(); !e.empty()) return e;
        }
        if (s.next < s.n_rows && pos == s.base + s.next && token == s.vin[s.next]) {
            qt.memcpy(logits_host, s.d_all + uint64_t(s.next) * s.V, row_bytes).wait();
            ++s.next; ++s.hits;
            if (s.next == s.n_rows) {
                ++s.streak; s.block_len = s.block0;
                if (s.cut) {   // the round ended at a listed token: the reply may change here; the cursor waits at it
                    if (s.src) { s.cur = s.src + s.n_rows - 1; s.cur_age = 0; s.cur_on = true; }
                } else
                    s.grow = std::min(std::max(s.n_rows, s.probe) * s.grow_mul, s.rows);
                s.n_rows = s.next = 0;
            }
            return {};
        }
        if (auto e = look_flush(); !e.empty()) return e;
        std::vector<int32_t> d;
        size_t d_src = 0;
        const bool room = pos != 0 && pos + s.rows <= max_pos;
        if (s.cur_on && room) {   // the copy cursor: the last kCurMatch tokens against the source just past the miss
            const std::vector<int32_t>& h = s.hist;
            const size_t end = h.size(), M = Look::kCurMatch;
            if (++s.cur_age > Look::kCurAge) s.cur_on = false;
            else if (s.cur_age >= M)
                for (size_t o = 0; o <= Look::kCurSkip && d.empty(); ++o) {
                    const size_t a0 = s.cur + o;
                    if (a0 + M + 2 >= end - M) break;   // the source must lie before the reply's own tail
                    if (!std::equal(h.begin() + std::ptrdiff_t(a0), h.begin() + std::ptrdiff_t(a0 + M), h.end() - std::ptrdiff_t(M))) continue;
                    const size_t c0 = a0 + M, cap = std::min<size_t>(s.grow - 1, end - M - c0);
                    for (size_t c = c0; c < c0 + cap && h[c] >= 0; ++c) d.push_back(h[c]);
                    if (d.size() < 2) { d.clear(); continue; }
                    d_src = c0; s.cur_on = false; ++s.resyncs;
                }
        }
        if (d.empty() && !s.blocked && room) {
            if (!s.streak) d = s.idx.draft(std::min(s.rows, s.strong_rows) - 1, s.strong);
            if (d.size() < 2) d = s.idx.draft((s.streak ? s.grow : s.probe) - 1, s.min);
            if (d.size() < 2) d.clear();
            else { d_src = look_find_src(d); s.cur_on = false; }
        }
        bool cut = false;
        if (!d.empty() && !s.miss_tok.empty()) {
            for (size_t j = 0; j + 1 < d.size(); ++j)
                if (std::find(s.miss_tok.begin(), s.miss_tok.end(), std::pair<int32_t, int32_t>{d[j], d[j + 1]}) != s.miss_tok.end()) {
                    d.resize(j); cut = true; ++s.cuts; break;
                }
        }
        const bool had = !d.empty() || cut;
        if (!d.empty() && d.size() + 1 < s.min_rows && (cut || s.streak)) d.clear();   // (a first probe keeps its size)
        if (d.size() < 2) d.clear();
        if (d.empty()) { if (had) ++s.why_short; else if (s.blocked) ++s.why_blocked; else ++s.why_nomatch; }
        const auto t0 = std::chrono::steady_clock::now();
        if (d.empty() && mtp_on && mtp_ok && ss.rounds_ok && spec_rounds_now() && mtp_to == pos && pos != 0 &&
            pos + mtp_k + 1 <= max_pos && mtp_k + 1 <= s.rows) {
            std::string m = spec_round(token, pos, logits_host);   // P4 B63: no repeat to copy: the head drafts
            if (m.empty() && spec.n == 0) {   // the gate drafted nothing: a plain step
                ++s.plain;
                m = fwd(&token, 1, pos);
                if (m.empty()) qt.memcpy(logits_host, tail().logits(), row_bytes).wait();
                spec_note_step(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            } else spec.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            s.ms_plain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return m;
        }
        if (d.empty()) {
            ++s.plain;
            if (mtp_on && spec.off) ++spec.off_total;
            std::string m = fwd(&token, 1, pos);
            if (m.empty()) qt.memcpy(logits_host, tail().logits(), row_bytes).wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (mtp_on) spec_note_step(ms);
            s.ms_plain += ms;
            return m;
        }
        const uint32_t Vr = 1 + uint32_t(d.size());
        s.vin[0] = token;
        for (uint32_t j = 1; j < Vr; ++j) s.vin[j] = d[j - 1];
        std::string m = each_stage([pos](Qwen4ExpModel& M) { return M.look_snapshot(pos); });
        if (m.empty()) m = fwd(s.vin.data(), Vr, pos, /*feed=*/false);
        if (m.empty()) m = tail().logits_rows(Vr, s.d_all);
        if (!m.empty()) return m;
        mtp_feed(s.vin.data(), Vr, pos);   // (P4 B63: after the rows' logits were taken)
        qt.memcpy(logits_host, s.d_all, row_bytes).wait();   // row 0 = this position
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        s.ms_round += ms;
        if (std::getenv("IE_Q4E_LOOKUP_STATS")) std::fprintf(stderr, "[qwen4exp LOOKUP] round of %u rows at %u: %.1f ms\n", Vr, pos, ms);
        s.base = pos; s.n_rows = Vr; s.next = 1; s.src = d_src; s.cut = cut;
        ++s.rounds; s.drafted += d.size();
        return {};
    }
    // feed = false: the caller reads the rows' logits first (logits_rows reads the workspace the head's ingest reuses)
    // and calls mtp_feed itself
    std::string fwd(const int32_t* t, uint32_t T, uint32_t pos, bool feed = true) {
        std::string m = split ? chain(t, T, pos) : A.forward(t, T, pos, nullptr);
        if (m.empty() && feed) mtp_feed(t, T, pos);
        return m;
    }
    // ---- P4 B63: the MTP draft head in the engine (tools/qwen4exp_spec2.cpp's loop as a step of the decode loop) ------
    // The head is one decoder layer on the tail stage with a positional KV of its own: every committed forward is
    // ingested (mtp_feed), a rewind clears its one-row carry. mtp_to = the positions ingested for the live sequence;
    // a forward that starts past it (a restore the head did not see) turns drafting off until a sequence starts at 0.
    bool     mtp_on = false, mtp_ok = false;
    uint32_t mtp_to = 0, mtp_k = 3;
    GgufReader mtp_g;
    // --spec at one request lane WITH --spec-head <mtp-head.gguf> (or IE_Q4E_MTP_HEAD): the MTP draft head. Call after the
    // tail stage's load() and BEFORE its init_runtime (the expert cache budgets around the head's ~4.7 GiB). "" = loaded
    // or no path given; a message = given and failed.
    std::string mtp_load(const std::string& model_path, std::string path, const GgufReader& main_g, uint32_t K) {
        namespace fs = std::filesystem;
        if (path.empty()) if (const char* v = std::getenv("IE_Q4E_MTP_HEAD")) path = v;
        (void)model_path;
        // The path comes from the load (--spec-head / IE_Q4E_MTP_HEAD / the first mtp*.gguf beside the model; 2026-10-22 the
        // default at one lane). History: measured 2026-10-05 as opt-in (UD-Q4_K_XL, both cards): decode 28.7 / 28.3 -> 30.8 /
        // 33.7 tok/s greedy, no gain at temperature 0.7, prefill 502 -> 412 tok/s (the head ingested every chunk through its
        // whole layer; since 2026-10-22 the ingest stops after the attention half, mtp_layer_fwd kv_only) and ~4.7 GiB less
        // expert cache on the tail card. Re-measured 2026-10-22 (ie-prompt-bench, greedy, K = 3): 35.6 -> 38.9 tok/s on short
        // prompts, 26.4 -> 31.4 at 8-64K of context, the tokens plain decoding's (ie-qwen4exp-spec2 gate).
        if (path.empty()) return {};
        if (auto e = mtp_g.open(path); !e.empty()) return "mtp head " + path + ": " + e;
        if (auto e = tail().load_mtp(mtp_g, split ? &main_g : nullptr); !e.empty()) return "mtp head: " + e;
        mtp_on = true;
        // (K = 3 only for now: measured 2026-10-05, 800 greedy tokens equal to plain decoding at K = 3; at K = 5 the tokens
        // differed and it was slower -- not investigated)
        mtp_k = std::min<uint32_t>(3u, std::max<uint32_t>(2u, K));
        std::fprintf(stderr, "[qwen4exp] --spec: MTP draft head %s (K=%u; every token is verified with the exact kernels: the tokens are plain "
                             "decoding's)\n", path.c_str(), mtp_k);
        return {};
    }
    void mtp_feed(const int32_t* t, uint32_t T, uint32_t pos) {
        if (!mtp_on) return;
        if (pos == 0) { mtp_ok = true; mtp_to = 0; }
        if (!mtp_ok) return;
        if (pos > mtp_to) { mtp_ok = false; return; }
        if (pos < mtp_to) tail().mtp_rewind();
        if (!tail().mtp_ingest(t, T, pos).empty()) { mtp_ok = false; return; }
        mtp_to = pos + T;
    }
    // the live state was set to `depth` by a restore / restart (0 = a new sequence follows)
    void mtp_sync(uint32_t depth) {
        if (!mtp_on) return;
        if (depth == 0) { mtp_ok = true; mtp_to = 0; tail().mtp_rewind(); return; }
        if (!mtp_ok || depth > mtp_to) { mtp_ok = false; return; }
        tail().mtp_rewind();
        mtp_to = depth;
    }
    // A draft round in flight: rows [0, n) of batch at `base`, verified with the exact kernels (spec-verify mode: each row
    // is the T = 1 step's bytes, each stage checkpoints its state after every row); `next` rows were followed.
    struct Spec {
        std::vector<int32_t> batch; uint32_t base = 0, n = 0, next = 0; uint64_t rounds = 0, hits = 0;
        // 2026-10-22: the adaptive guard (IE_Q4E_MTP_ADAPT=0 = off). A round pays only when its tokens outnumber its cost
        // in plain steps (on this MoE a 4-row verify streams ~27 distinct experts against a step's 10: a round costs
        // ~2.6 steps served; at the owner's sampler prose gave 2.25-2.6 tokens a round, maths 3.4). So each request
        // starts with kProbe plain steps (their time is the yardstick), then rounds; after kWin rounds, when their
        // tokens x step time < their time, rounds stop for kOff plain steps and are probed again.
        static constexpr uint32_t kProbe = 4, kWin = 6;
        // The off period: 6 plain steps, was 48 (IE_Q4E_MTP_OFF_STEPS=N), as the lanes' guard below. Measured on this path
        // 2026-11-10 (--parallel 1, ctx 262000, --spec --spec-k 3, one conversation at 33-39K): 41.85 (48) -> 44.18 tok/s (6),
        // the greedy replies identical; with the day's other changes 38.80 -> 44.18.
        static inline const uint32_t kOff = [] { const char* v = std::getenv("IE_Q4E_MTP_OFF_STEPS"); return v && std::atoi(v) > 0 ? uint32_t(std::atoi(v)) : 6u; }();
        double win_ms[kWin] = {}; uint32_t win_tok[kWin] = {}; uint32_t win_n = 0, win_i = 0;
        double step_ms = 0; uint32_t step_n = 0;
        double last_ms = 0;
        uint32_t probe = kProbe, off_steps = 0; bool off = false;
        uint64_t off_total = 0, on_total = 0;   // rounds skipped / run (stats)
        void reset() { win_n = win_i = 0; step_ms = 0; step_n = 0; probe = kProbe; off_steps = 0; off = false; }
    } spec;
    static bool spec_adapt() { static const bool on = [] { const char* v = std::getenv("IE_Q4E_MTP_ADAPT"); return !(v && *v == '0'); }(); return on; }
    void spec_note_step(double ms) {   // a plain step's time (the yardstick), the probe and the off-period count down
        Spec& s = spec;
        if (s.step_n < 64) { s.step_ms += ms; ++s.step_n; } else s.step_ms += (ms - s.step_ms / s.step_n);   // mean of 64, then an EMA of the same weight
        if (s.probe) --s.probe;
        if (s.off && s.off_steps && --s.off_steps == 0) { s.off = false; s.win_n = s.win_i = 0; }
    }
    void spec_note_round(uint32_t tokens) {   // a resolved round: its tokens against its time
        Spec& s = spec;
        s.win_ms[s.win_i] = s.last_ms; s.win_tok[s.win_i] = tokens; s.win_i = (s.win_i + 1) % Spec::kWin;
        if (s.win_n < Spec::kWin) ++s.win_n;
        ++s.on_total;
        if (!spec_adapt() || s.win_n < Spec::kWin || s.step_n < Spec::kProbe) return;
        double ms = 0, tok = 0;
        for (uint32_t i = 0; i < Spec::kWin; ++i) { ms += s.win_ms[i]; tok += s.win_tok[i]; }
        const double step = s.step_ms / double(std::min<uint32_t>(s.step_n, 64));
        if (tok * step < ms) { s.off = true; s.off_steps = Spec::kOff; s.win_n = s.win_i = 0; }
    }
    bool spec_rounds_now() const { return !spec_adapt() || (!spec.off && spec.probe == 0); }
    // 2026-10-22: sampled rounds, exact for any temperature / top-k / top-p / min-p (speculative sampling, Leviathan et
    // al. 2023). Draft k is DRAWN from the head's own sampler-cut distribution q_k (not its argmax); each verify row j's
    // target distribution p_j is cut the same way (sampler_candidates = the GPU sampler's candidates and probabilities,
    // without its draw); draft j + 1 is kept with probability min(1, p_j(d) / q(d)) and a rejection draws from
    // (p_j - q)+ renormalised: every row's outcome has the plain sampler's distribution (not plain decoding's token for
    // a given seed: the draws differ). The outcomes reach the engine's sampler as one-hot logits, which any cut picks.
    // Penalties change p after the fact, so with one on the rounds stay off; a greedy request (temperature 0 or top_k 1)
    // takes the argmax drafts and the compare path. The acceptance is sum_x min(p, q) instead of p(argmax q): measured
    // 2026-10-22 at the owner's temperature 1.0 / top_k 20 / top_p 0.95 the argmax drafts LOST (31.0 -> 26.1 tok/s).
    struct SpecSampler {
        bool on = false, rounds_ok = true;
        float qtemp = 1.f;               // IE_Q4E_MTP_QTEMP: the drafts' cut uses temperature x qtemp (any proposal is exact)
        float qmin = 0.5f;               // IE_Q4E_MTP_QMIN: stop drafting at a row whose top candidate is below this (0 = off;
                                         // served at the owner's sampler, guard on: off 28.2, 0.3 29.7, 0.5 30.2 tok/s median)
        SamplingParams sp;
        std::mt19937_64 rng{0x5EED5EEDull};
        uint32_t V = 0;
        sycl::half* scratch = nullptr;   // [V] device: the candidate kernel's row (it tombstones)
        int32_t* d_idx = nullptr; float* d_p = nullptr; uint32_t* d_n = nullptr;   // [1024], [1024], [1] device
        struct Dist { std::vector<int32_t> ids; std::vector<double> p; };
        std::vector<Dist> q;             // q[k]: draft k + 1's distribution
        std::vector<int32_t> out;        // the outcomes of rows 0 .. K-1
    } ss;
    const LaneGuard* guard = nullptr;   // 2026-11-30: this request's tool-call guard at one lane (Engine::generate sets and clears it)
    void ss_setup(const SamplingParams& sp) {
        ss.sp = sp;
        const bool greedy = sp.temperature <= 0.f || sp.top_k == 1;
        const bool penalties = sp.repeat_penalty != 1.f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f;
        const bool env_off = [] { const char* v = std::getenv("IE_Q4E_MTP_SAMPLED"); return v && *v == '0'; }();   // = the compare path
        ss.on = mtp_on && !greedy && !penalties && !env_off;
        ss.rounds_ok = greedy || ss.on;
        ss.qtemp = [] { const char* v = std::getenv("IE_Q4E_MTP_QTEMP"); const float f = v ? float(std::atof(v)) : 1.f;
                        return f > 0.f ? f : 1.f; }();
        ss.qmin = [] { const char* v = std::getenv("IE_Q4E_MTP_QMIN"); const float f = v ? float(std::atof(v)) : 0.5f;
                       return f > 0.f && f < 1.f ? f : 0.f; }();
        ss.rng.seed(sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    }
    std::string ss_init() {
        if (ss.scratch) return {};
        sycl::queue& qt = tail().queue();
        ss.V = look.V;
        ss.scratch = sycl::malloc_device<sycl::half>(ss.V, qt);
        ss.d_idx = sycl::malloc_device<int32_t>(1024, qt);
        ss.d_p = sycl::malloc_device<float>(1024, qt);
        ss.d_n = sycl::malloc_device<uint32_t>(1, qt);
        if (!ss.scratch || !ss.d_idx || !ss.d_p || !ss.d_n) { ss_free(); return "sampled rounds: device alloc failed"; }
        return {};
    }
    void ss_free() {
        sycl::queue& qt = tail().queue();
        if (ss.scratch) sycl::free(ss.scratch, qt);
        if (ss.d_idx) sycl::free(ss.d_idx, qt);
        if (ss.d_p) sycl::free(ss.d_p, qt);
        if (ss.d_n) sycl::free(ss.d_n, qt);
        ss.scratch = nullptr; ss.d_idx = nullptr; ss.d_p = nullptr; ss.d_n = nullptr;
    }
    // the sampler's candidates of a device logits row, renormalised, in its extraction order
    std::string ss_dist(const sycl::half* row_dev, SpecSampler::Dist& d, float temp_scale = 1.f) {
        sycl::queue& qt = tail().queue();
        qt.memcpy(ss.scratch, row_dev, uint64_t(ss.V) * sizeof(sycl::half));
        sampler_candidates(qt, ss.scratch, ss.d_idx, ss.d_p, ss.d_n, ss.V, ss.sp.temperature * temp_scale, ss.sp.top_k, ss.sp.top_p, ss.sp.min_p);
        uint32_t n = 0;
        qt.memcpy(&n, ss.d_n, sizeof(uint32_t)).wait();
        n = std::min<uint32_t>(n, 1024u);
        if (n == 0) return "sampled rounds: a row kept no candidate";
        std::vector<float> pf(n);
        d.ids.resize(n); d.p.resize(n);
        qt.memcpy(d.ids.data(), ss.d_idx, n * sizeof(int32_t));
        qt.memcpy(pf.data(), ss.d_p, n * sizeof(float));
        qt.wait();
        double z = 0; for (float v : pf) z += v;
        for (uint32_t i = 0; i < n; ++i) d.p[i] = z > 0 ? double(pf[i]) / z : 1.0 / n;
        return {};
    }
    static double ss_prob(const SpecSampler::Dist& d, int32_t id) {
        for (size_t i = 0; i < d.ids.size(); ++i) if (d.ids[i] == id) return d.p[i];
        return 0.0;
    }
    int32_t ss_draw(const std::vector<int32_t>& ids, const std::vector<double>& p) {
        double z = 0; for (double v : p) z += v;
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(ss.rng) * z;
        double c = 0;
        for (size_t i = 0; i < ids.size(); ++i) { c += p[i]; if (p[i] > 0 && c > r) return ids[i]; }
        return ids.back();
    }
    void ss_onehot(sycl::half* logits_host, int32_t id) {   // any sampler cut picks `id`
        std::fill(logits_host, logits_host + ss.V, sycl::half(-10000.f));
        if (id >= 0 && uint32_t(id) < ss.V) logits_host[id] = sycl::half(10000.f);
    }
    std::string spec_resolve() {   // adopt the followed rows on both stages, ingest them into the head
        Spec& s = spec;
        if (!s.n) return {};
        const uint32_t acc = s.next;
        s.n = s.next = 0;
        spec_note_round(acc);   // (the round gave `acc` tokens: the first row's and the drafts followed)
        std::string m = each_stage([acc](Qwen4ExpModel& M) { return M.commit_verify(acc); });
        if (!m.empty()) return "spec commit: " + m;
        tail().mtp_rewind();   // (the verify forward's rows are in wide_: the carry before them is the round's first input row)
        if (!tail().mtp_ingest(s.batch.data(), acc, s.base).empty()) mtp_ok = false; else mtp_to = s.base + acc;
        return {};
    }
    std::string spec_round(int32_t token, uint32_t pos, sycl::half* logits_host) {
        Spec& s = spec;
        const uint32_t K = mtp_k;
        uint32_t Kd = K;   // the rows drafted (the gate may stop early)
        s.batch.assign(K + 1, 0);
        s.batch[0] = token;
        if (ss.on) {   // sampled rounds: the drafts are drawn from the head's sampler-cut distributions (kept for the verify)
            if (auto e = ss_init(); !e.empty()) return e;
            ss.q.assign(K, {});
            const std::function<int32_t(sycl::half*, uint32_t)> pick = [this](sycl::half* lg, uint32_t k) -> int32_t {
                if (!ss_dist(lg, ss.q[k], ss.qtemp).empty() || ss.q[k].ids.empty()) return -1;
                if (k >= 1 && ss.qmin > 0.f && ss.q[k].p[0] < double(ss.qmin)) return -2;   // the gate: an unsure row ends the draft
                return ss_draw(ss.q[k].ids, ss.q[k].p);
            };
            if (auto e = tail().mtp_draft(token, pos, K, s.batch.data() + 1, &pick, &Kd); !e.empty()) return "draft: " + e;
        } else if (auto e = tail().mtp_draft(token, pos, K, s.batch.data() + 1); !e.empty()) return "draft: " + e;
        if (Kd == 0) { s.n = 0; return {}; }   // (the caller takes the plain step)
        s.batch.resize(Kd + 1);
        each_stage_v([](Qwen4ExpModel& M) { M.set_spec_verify(true); });
        std::string m = split ? chain(s.batch.data(), Kd + 1, pos) : A.forward(s.batch.data(), Kd + 1, pos, nullptr);
        each_stage_v([](Qwen4ExpModel& M) { M.set_spec_verify(false); });
        if (m.empty()) m = tail().logits_rows(Kd + 1, look.d_all);
        if (!m.empty()) return "spec verify: " + m;
        if (ss.on) {   // decide every row now: accept draft j + 1 against row j's target cut, else draw the residual
            ss.out.assign(Kd, -1);
            for (uint32_t j = 0; j < Kd; ++j) {
                SpecSampler::Dist pj;
                if (auto e = ss_dist(look.d_all + uint64_t(j) * look.V, pj); !e.empty()) return e;
                const int32_t d = s.batch[j + 1];
                const double pd = ss_prob(pj, d), qd = ss_prob(ss.q[j], d);
                const double u = std::uniform_real_distribution<double>(0.0, 1.0)(ss.rng);
                if (qd > 0 && (pd >= qd || u < pd / qd)) { ss.out[j] = d; continue; }
                std::vector<int32_t> rid; std::vector<double> rp;   // (p - q)+, never holds d
                for (size_t i = 0; i < pj.ids.size(); ++i) {
                    const double r = pj.p[i] - ss_prob(ss.q[j], pj.ids[i]);
                    if (r > 0) { rid.push_back(pj.ids[i]); rp.push_back(r); }
                }
                if (rid.empty()) { ss.out[j] = d; continue; }   // (p == q on p's support up to rounding: keeping d is the limit)
                ss.out[j] = ss_draw(rid, rp);
                break;   // the rows after a rejection are moot
            }
            // 2026-11-30: a guarded request (one lane): the decided outcomes against a copy of the guard, in order. The
            // round ends at the first one the guard refuses: that row reaches the engine's sampler as the real logits
            // (the last row's path in look_step), where the guard masks it.
            uint32_t n_rows = Kd + 1;
            if (guard) {
                LaneGuard gc = *guard;
                for (uint32_t j = 0; j < Kd && ss.out[j] >= 0; ++j) {
                    const int32_t id = ss.out[j];
                    bool ok;
                    if (gc.stop && gc.stop(id)) ok = gc.g->may_stop(gc.st);
                    else if (size_t(id) >= gc.pieces->size()) ok = false;
                    else { ToolGuard::State t = gc.st; ok = gc.g->feed(t, (*gc.pieces)[size_t(id)]); }
                    if (!ok) { n_rows = j + 1; break; }
                    gc.advance(id);
                }
            }
            if (n_rows == 1) tail().queue().memcpy(logits_host, look.d_all, uint64_t(look.V) * sizeof(sycl::half)).wait();
            else ss_onehot(logits_host, ss.out[0]);
            s.base = pos; s.n = n_rows; s.next = 1; ++s.rounds;
            return {};
        } else tail().queue().memcpy(logits_host, look.d_all, uint64_t(look.V) * sizeof(sycl::half)).wait();
        s.base = pos; s.n = Kd + 1; s.next = 1; ++s.rounds;
        return {};
    }
    // The deep form of fwd_pipelined below (three or more stages; ie::DeepPipe): the same chunks, restart points and draft
    // head ingest, every stage on its own thread.
    std::string fwd_pipelined_deep(const int32_t* t, uint32_t count, uint32_t pos, uint32_t PC) {
        const uint32_t N = n_stages();
        const uint64_t wsz = uint64_t(PC) * cfg.hc_count * cfg.hidden;
        std::string err;
        uint32_t done = 0;
        if (mtp_on && pos == 0) { mtp_ok = true; mtp_to = 0; }
        const bool mtp_feeding = mtp_on && mtp_ok && pos <= mtp_to;
        if (mtp_feeding && pos < mtp_to) B.mtp_rewind();
        if (mtp_on && !mtp_feeding) mtp_ok = false;
        {
            DeepPipe pipe(N);
            for (uint32_t k = 0; done < count; ++k) {
                const uint32_t n = std::min(PC, count - done);
                if (auto e = pipe.slot_free(k); !e.empty()) { err = e; break; }
                float* wb = deep_slot(k, wsz);
                if (auto e = A.forward_range(t + done, n, pos + done, nullptr, wb, nullptr); !e.empty()) { err = "A: " + e; break; }
                const uint32_t ld = pos + done + n;
                std::vector<Qwen4ExpModel::StateCopy*> lc(N, nullptr);   // a restart point in this chunk: each stage copies after its part
                if (lad_step && lad_k && ld / lad_step > (pos + done) / lad_step) {
                    const uint32_t sl = (ld / lad_step - 1) % lad_k;
                    if (lad.size() == N && sl < lad[0].size() && A.state_save(lad[0][sl], ld).empty()) {
                        for (uint32_t s = 1; s < N; ++s) { lc[s] = &lad[s][sl]; lc[s]->depth = 0; }
                        lad_taken.emplace_back(sl, ld);
                    }
                }
                const int32_t* bt = t + done;
                const uint32_t bpos = pos + done;
                const bool feed = mtp_feeding;
                pipe.enqueue([this, lc, ld, feed, wb, bt, n, bpos, N](uint32_t s) -> std::string {
                    if (auto e = deep_part(s, wb, bt, n, bpos); !e.empty()) return e;
                    if (lc[s]) (void)stage(s).state_save(*lc[s], ld);   // (a failed copy leaves depth 0: the slot does not count)
                    if (feed && s + 1 == N) return B.mtp_ingest(bt, n, bpos);   // (P4 B63: the head reads every chunk)
                    return {};
                });
                done += n;
            }
            if (const std::string e = pipe.drain(); err.empty()) err = e;
        }
        if (!err.empty()) lad_taken.clear();
        if (mtp_feeding) { if (err.empty()) mtp_to = pos + count; else mtp_ok = false; }
        return err;
    }
    // Chunk-PIPELINED prefill over the split (run2's certified overlap: A
    // runs chunk k+1 while B runs chunk k; B is sequential with itself via
    // the future chain; double host wide buffers). P2P peer handoff is OFF
    // inside (single peer target would clobber B's in-flight chunk) and
    // restored after. 1024-token chunks — the run2-certified pipeline shape
    // (the serial path's big-chunk default trades misses for no overlap).
    // Caller owns the pos==0 reset semantics (mirrors fwd()).
    std::string fwd_pipelined(const int32_t* t, uint32_t count, uint32_t pos) {
        // 2026-10-22: IE_Q4E_PIPE_CHUNK=N (1024..4096) = the pipeline's chunk; the default stays 2048 (the run2-certified
        // shape). 4096 for a prompt of 8192+ tokens measured 1018 -> 1078 tok/s at 16K and 1012 -> 1112 at 32K with the
        // expert ring (equal at 8K), but it is NOT the same arithmetic: ie-qwen4exp-ppl over 8192 tokens gave 1.0841
        // through 2048-token chunks and 1.0854 through 4096 (+1.4 % NLL), and a 32K prompt's greedy text changed. Where
        // the 4096 path diverges (the attention / DeltaNet chunk kernels) is open: an opt-in until it is understood.
        static const uint32_t pc_env = [] {
            const char* v = std::getenv("IE_Q4E_PIPE_CHUNK"); const int n = v ? std::atoi(v) : 0;
            return n ? uint32_t(std::min(4096, std::max(1024, n))) : 0u; }();
        const uint32_t PC = pc_env ? pc_env : 2048u;
        (void)count;
        if (!split || count <= PC) return "q4e pipeline: not applicable";
        if (!mid.empty() && !p2p && deep_pipe_on()) return fwd_pipelined_deep(t, count, pos, PC);
        // P2P + pipelining now coexist via B's double wide banks: A pushes
        // chunk k into bank k&1 while B reads chunk k-1 from the other bank.
        // Bank alloc failure (or no P2P) falls back to the host double-bounce.
        // Bank guard includes B.max_chunk() >= PC: the peer push lands in B's
        // [max_chunk, 4, H] bank BEFORE B's own T guard could refuse it.
        const bool banks = p2p && B.max_chunk() >= PC &&
                           B.alloc_wide_bank2().empty();
        if (p2p && !banks) A.set_wide_peer(nullptr);
        const uint64_t wsz = uint64_t(PC) * cfg.hc_count * cfg.hidden;
        if (wide.size() < wsz) wide.resize(wsz);
        if (!banks && wide_b.size() < wsz) wide_b.resize(wsz);
        float* wb2[2] = {wide.data(), banks ? wide.data() : wide_b.data()};
        std::future<std::string> bfut;
        std::string err;
        uint32_t done = 0;
        // P4 B63: the draft head ingests the chunks in order on B when the run starts where its record ends
        if (mtp_on && pos == 0) { mtp_ok = true; mtp_to = 0; }
        const bool mtp_feeding = mtp_on && mtp_ok && pos <= mtp_to;
        if (mtp_feeding && pos < mtp_to) B.mtp_rewind();
        if (mtp_on && !mtp_feeding) mtp_ok = false;
        for (uint32_t k = 0; done < count; ++k) {
            const uint32_t n = std::min(PC, count - done);
            float* wb = wb2[k & 1];
            if (banks) A.set_wide_peer(B.wide_bank(k & 1));
            if (auto e = A.forward_range(t + done, n, pos + done, nullptr,
                                         wb, nullptr); !e.empty()) {
                err = "A: " + e; break;
            }
            // P4 B62: a restart point where this chunk passes a multiple of lad_step: each stage copies its state right
            // after ITS part of the chunk, so the pipeline is not cut (a cut cost ~2.4 s on a 15.7K-token prompt)
            // 2026-11-02: the rest of the chain (the middle stages, then B) runs chunk k on the tail thread, in order, while
            // A reads chunk k+1; each stage copies its state right after its part when a restart point falls in this chunk
            std::vector<Qwen4ExpModel*> rest;
            for (auto& M : mid) rest.push_back(M.get());
            rest.push_back(&B);
            std::vector<Qwen4ExpModel::StateCopy*> lrest(rest.size(), nullptr);
            const uint32_t ld = pos + done + n;
            if (lad_step && lad_k && ld / lad_step > (pos + done) / lad_step) {
                const uint32_t sl = (ld / lad_step - 1) % lad_k;
                if (lad.size() == n_stages() && sl < lad[0].size() && A.state_save(lad[0][sl], ld).empty()) {
                    for (size_t i = 0; i < rest.size(); ++i) { lrest[i] = &lad[i + 1][sl]; lrest[i]->depth = 0; }
                    lad_taken.emplace_back(sl, ld);
                }
            }
            if (bfut.valid())
                if (auto e = bfut.get(); !e.empty()) { err = "B: " + e; break; }
            const uint32_t bn = n, bpos = pos + done, bank = k & 1;
            const int32_t* bt = t + done;
            const bool feed = mtp_feeding;
            bfut = std::async(std::launch::async, [rest, lrest, wb, bn, bpos, banks, bank, ld, bt, feed]() {
                std::string e;
                for (size_t i = 0; i < rest.size() && e.empty(); ++i) {
                    Qwen4ExpModel* S = rest[i];
                    const bool last = i + 1 == rest.size();   // B: the tail (the logits); a middle stage rewrites the wide buffer
                    if (last && banks) S->use_wide_bank(bank);
                    e = S->forward_range(last ? nullptr : bt, bn, bpos,
                                         (last && banks) ? nullptr : wb, last ? nullptr : wb, nullptr,
                                         /*wide_in_device=*/last && banks);
                    if (e.empty() && lrest[i]) (void)S->state_save(*lrest[i], ld);   // (a failed copy leaves depth 0: the slot does not count)
                }
                if (e.empty() && feed) e = rest.back()->mtp_ingest(bt, bn, bpos);   // (P4 B63: the head reads every chunk)
                return e;
            });
            done += n;
        }
        if (bfut.valid()) {
            const std::string e = bfut.get();
            if (err.empty() && !e.empty()) err = "B: " + e;
        }
        if (!err.empty()) lad_taken.clear();
        if (mtp_feeding) { if (err.empty()) mtp_to = pos + count; else mtp_ok = false; }
        if (banks) B.use_wide_bank(0);
        if (p2p) A.set_wide_peer(B.wide_device());
        return err;
    }
    std::string snap(uint32_t depth) { return each_stage([depth](Qwen4ExpModel& M) { return M.snapshot(depth); }); }
    std::string rest() { return each_stage([](Qwen4ExpModel& M) { return M.restore(); }); }
    // P4 B8 (docs/qwen4exp/P4_B8_LANES.md): --parallel N > 1 on a split load serves N requests at once on N request lanes
    // through the shared lanes module (ie/lanes_serve.hpp); null at --parallel 1 (the path above, unchanged).
    std::unique_ptr<LanesModel> lanes;
    std::unique_ptr<LanesServe> serve;
    ~Q4eBundle() {
        if (serve) serve->shutdown();   // the pipe's stage threads and the serial worker end before the models go
        serve.reset();
        ss_free();     // (2026-10-22: the sampled rounds' device scratch, likewise)
        look_free();   // (P4 B56: on the tail stage's queue, before the models go)
        lad.clear();   // (P4 B62: pinned host memory of the stages' queues)
        lanes.reset();
    }
};

// P4 B8: Flash-Next's LanesModel -- the hooks the shared lanes module calls. A lane is one sequence's state on BOTH stage
// objects (Qwen4ExpModel::select_lane on A and on B). Stage 0 of the card pipe runs A's layers into the lane's host residual,
// stage 1 runs B's layers and leaves the logits in B.logits(); the done callback samples them on card 1 with the engine's
// own GPU sampler (the kernels --parallel 1 runs on card 0), so a lane's ids are the serial loop's.

// Guarded Qwen lane rows: retain masks across the GPU penalty clamp, apply the
// grammar on the host, and return false if no finite candidate survives. No draw
// may run on an empty row (the device sampler's fallback is token zero).
static bool guard_mask_half(sycl::queue& q, sycl::half* lg, uint32_t V, const LanesSampling& sp,
                            const int32_t* recent, uint32_t n_recent) {
    // 2026-11-28: in ordinary text almost no token is invalid, and which ones are does not depend on the logits: the
    // guard names them and they are ruled out on the card (after the penalties, so nothing can raise them again). The
    // whole row goes to the host and back only in a restricted state (inside a call's tags, names and typed values).
    if (const auto* lgd = dynamic_cast<const LaneGuard*>(sp.filter)) {
        std::vector<int32_t> ids;
        if (lgd->sparse_forbidden(ids, V) && ids.size() <= 64) {
            if (n_recent && sp.penalties())
                sampling_penalties(q, lg, V, recent, n_recent, sp.repeat_penalty, sp.presence_penalty, sp.frequency_penalty);
            const sycl::half off(-std::numeric_limits<float>::infinity());
            for (int32_t id : ids) q.fill(lg + id, off, 1);
            return true;
        }
    }
    std::vector<sycl::half> h(V), before;
    q.memcpy(h.data(), lg, size_t(V) * sizeof(sycl::half)).wait();
    if (n_recent && sp.penalties()) {
        before = h;
        sampling_penalties(q, lg, V, recent, n_recent, sp.repeat_penalty, sp.presence_penalty, sp.frequency_penalty);
        q.memcpy(h.data(), lg, size_t(V) * sizeof(sycl::half)).wait();
    }
    if (!lanes_filter_half(h, *sp.filter, std::span<const sycl::half>(before))) return false;
    q.memcpy(lg, h.data(), size_t(V) * sizeof(sycl::half)).wait();
    return true;
}
// the request's tools for the Qwen family's lanes: chat() renders the prompt and reaches the lanes through generate(),
// on this same thread
thread_local std::string_view t_guard_tools;
thread_local std::string_view t_guard_choice;
thread_local bool t_guard_think = false;
class Q4eLanesModel final : public LanesModel {
public:
    // P4 B17: rows = the pipe groups the decoding lanes' 1-row steps (up to max_group a group; group_cap 0 = AUTO, one group
    // per card) and a group runs as one card step (Qwen4ExpModel::forward_rows); off: the per-lane pipe (B8), unchanged.
    Q4eLanesModel(Q4eBundle& b, const Tokenizer& tok, const int32_t* stop_ids, const int32_t* tool_ids,
                  uint32_t pf_chunk, uint32_t n_lanes, bool rows = false, uint32_t max_group = 1, uint32_t group_cap = 0)
        : b_(b), tok_(tok), pf_chunk_(pf_chunk), pipeline_(std::getenv("IE_Q4E_NO_PIPELINE") == nullptr),
          snap_(n_lanes), vis_(n_lanes, nullptr), rows_(rows),
          pipe_(make_pipe(this, b, n_lanes, q4e_plan_max_rows(pf_chunk, pipeline_), rows, max_group, group_cap)) {
        stop_[0] = tok.eos_token_id(); stop_[1] = stop_ids[0]; stop_[2] = stop_ids[1];
        tool_[0] = tool_ids[0]; tool_[1] = tool_ids[1];
        lad_init();
    }
    ~Q4eLanesModel() override {
        (void)pipe_.stop();
        if (lad_step_)
            std::fprintf(stderr, "[qwen4exp] lane restart points: %llu copies taken, %llu restarts, %llu tokens not re-read\n",
                         (unsigned long long)lad_copies_, (unsigned long long)lad_restores_, (unsigned long long)lad_saved_);
        if (rows_) {   // P4 B17: how the decode steps grouped (groups that finished every stage, by size)
            const std::vector<uint64_t> gs = pipe_.group_sizes();
            std::string line;
            for (size_t g = 1; g < gs.size(); ++g)
                if (gs[g]) line += " " + std::to_string(g) + ":" + std::to_string(gs[g]);
            std::fprintf(stderr, "[qwen4exp] lane rows: groups by size (rows:count)%s\n", line.empty() ? " none" : line.c_str());
        }
        sycl::queue& q = b_.B.queue();
        try { q.wait(); } catch (...) {}
        for (void* p : dev_) if (p) sycl::free(p, q);
    }
    // Per-lane sampler buffers on card 1 (the pick, the repetition window, the prompt's kept logits).
    std::string init() {
        sycl::queue& q = b_.B.queue();
        const uint32_t n = uint32_t(snap_.size());
        lg_.assign(n, b_.B.logits());
        if (rows_) {   // P4 B17: a group's picks, one readback
            picks_dev_  = sycl::malloc_device<int32_t>(n, q);
            picks_host_ = sycl::malloc_host<int32_t>(n, q);
            dev_.insert(dev_.end(), {picks_dev_, picks_host_});
            if (!picks_dev_ || !picks_host_) return "qwen4exp lanes: group sampler buffers alloc failed";
        }
        pick_.resize(n); recent_.resize(n); kept_.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            pick_[i]   = sycl::malloc_device<int32_t>(1, q);
            recent_[i] = sycl::malloc_device<int32_t>(512, q);
            kept_[i]   = sycl::malloc_device<sycl::half>(b_.cfg.vocab, q);
            dev_.insert(dev_.end(), {pick_[i], recent_[i], kept_[i]});
            if (!pick_[i] || !recent_[i] || !kept_[i]) return "qwen4exp lanes: sampler buffers (card 1) alloc failed";
        }
        const uint64_t ww = uint64_t(q4e_plan_max_rows(pf_chunk_, pipeline_)) * b_.cfg.hc_count * b_.cfg.hidden;
        if (b_.wide.size() < ww) b_.wide.resize(ww);
        if (b_.wide_b.size() < ww) b_.wide_b.resize(ww);
        return {};
    }
    uint64_t host_bytes() const { return pipe_.host_bytes(); }

    // ---- 2026-10-23: the MTP head's draft rounds on the lanes (LanesServe::Options::draft; the 27B's hooks) -------------
    // A decoding lane alone on the cards: draft() runs the head on card 1 (the lane's done-callback thread) -- the sampled
    // drafts of Q4eBundle::spec_round (exact speculative sampling at any temperature; penalties -> plain steps; a greedy
    // request takes the argmax drafts and the compare path), the QMIN gate and the adaptive guard per lane; the round's
    // K+1 rows run through the pipe as one step in spec-verify mode on each card (stage(): every row the T=1 step's bytes,
    // the DeltaNet/PLE state checkpointed after every row), card 1 keeps every row's logits (rl_[lane]); sample_draft
    // decides each row; draft_keep commits row kept-1's checkpoint on card 1 at once and marks card 0's commit PENDING
    // (pend_, one row per non-tail stage), applied on that stage's own thread before its next step or in the next serial turn -- no stage
    // object is touched from another card's thread. The head's record per lane (hr_: the positions its KV covers) is fed
    // by every step and prefill piece on card 1; a restore to a depth it covers rewinds it, a deeper one or a
    // shared-prefix restore (the stash holds no head state) breaks it: plain steps until the lane's next sequence.
    std::string init_draft(uint32_t K) {
        sycl::queue& q = b_.B.queue();
        const uint32_t n = n_lanes(), V = b_.cfg.vocab;
        if (K < 1 || K > 7) return "MTP rounds: K " + std::to_string(K);
        rl_.assign(n, nullptr);
        for (uint32_t i = 0; i < n; ++i) {
            rl_[i] = sycl::malloc_device<sycl::half>(uint64_t(K + 1) * V, q);
            dev_.push_back(rl_[i]);
            if (!rl_[i]) return "MTP rounds: round logits alloc failed";
        }
        dpicks_      = sycl::malloc_device<int32_t>(16, q);
        dpicks_host_ = sycl::malloc_host<int32_t>(16, q);
        ss_scratch_  = sycl::malloc_device<sycl::half>(V, q);
        ss_idx_      = sycl::malloc_device<int32_t>(1024, q);
        ss_p_        = sycl::malloc_device<float>(1024, q);
        ss_n_        = sycl::malloc_device<uint32_t>(1, q);
        dev_.insert(dev_.end(), {dpicks_, dpicks_host_, ss_scratch_, ss_idx_, ss_p_, ss_n_});
        if (!dpicks_ || !dpicks_host_ || !ss_scratch_ || !ss_idx_ || !ss_p_ || !ss_n_) return "MTP rounds: scratch alloc failed";
        round_.assign(n, {0u, 0u});
        pend_.assign(b_.n_stages() - 1, std::vector<uint32_t>(n, 0u));   // (2026-11-02: every stage but the tail commits later)
        hr_.assign(n, {});
        guard_.assign(n, {});
        qd_.assign(n, {});
        rids_.assign(n, {});
        units_.assign(n, 0u);
        ss_qtemp_ = [] { const char* v = std::getenv("IE_Q4E_MTP_QTEMP"); const float f = v ? float(std::atof(v)) : 1.f; return f > 0.f ? f : 1.f; }();
        ss_qmin_  = [] { const char* v = std::getenv("IE_Q4E_MTP_QMIN"); const float f = v ? float(std::atof(v)) : 0.5f;
                         return f > 0.f && f < 1.f ? f : 0.f; }();
        draft_V_ = K + 1;
        return {};
    }
    uint32_t draft_rows() const override { return draft_V_; }
    // (2026-10-23: lazy lanes. Lane 0 is the whole --ctx lane: a prompt beyond the pipe lanes' context lands there.)
    bool lane_warm(uint32_t lane) const override { return lane != 0 && b_.A.lane_ready(lane); }
    std::string draft(uint32_t lane, int32_t next, uint32_t pos, const LanesSampling& sp, uint64_t seed,
                      std::vector<int32_t>& out) override {
        out.clear();
        if (!draft_V_ || lane >= hr_.size()) return {};
        Guard& g = guard_[lane];
        {   // the unit that just ended (a plain step, or a round and its sampling) against the guard's yardstick
            const auto now = std::chrono::steady_clock::now();
            if (g.t_valid) {
                const double ms = std::chrono::duration<double, std::milli>(now - g.t_last).count();
                if (g.last_round) g.note_round(g.last_tokens, ms); else g.note_step(ms);
            }
            g.t_last = now; g.t_valid = true; g.last_round = false;
        }
        HeadRec& h = hr_[lane];
        if (!h.ok || h.to != pos) return {};                 // the head's record does not reach the lane's position
        const bool greedy = sp.temperature <= 0.f || sp.top_k == 1;
        const bool penalties = sp.repeat_penalty != 1.f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f;
        static const bool env_off = [] { const char* v = std::getenv("IE_Q4E_MTP_SAMPLED"); return v && *v == '0'; }();
        const bool sampled = !greedy && !penalties && !env_off;
        if (!greedy && !sampled) return {};                  // penalties change p after the fact: plain steps
        if (!g.rounds_now()) return {};
        if (auto e = b_.B.select_lane(lane); !e.empty()) return e;
        if (!b_.B.mtp_lane_ready()) return {};
        const uint32_t K = draft_V_ - 1;
        uint32_t Kd = K;
        std::vector<int32_t> d(K, 0);
        std::string e;
        if (sampled) {   // the drafts drawn from the head's sampler-cut distributions (kept for the verify)
            qd_[lane].assign(K, {});
            std::mt19937_64 rng(seed ^ 0x5EED5EEDull);
            const std::function<int32_t(sycl::half*, uint32_t)> pick = [&](sycl::half* lg, uint32_t k) -> int32_t {
                if (!ss_dist(lg, sp, qd_[lane][k], ss_qtemp_).empty() || qd_[lane][k].ids.empty()) return -1;
                if (k >= 1 && ss_qmin_ > 0.f && qd_[lane][k].p[0] < double(ss_qmin_)) return -2;   // the gate: an unsure row ends it
                return ss_draw(rng, qd_[lane][k].ids, qd_[lane][k].p);
            };
            e = b_.B.mtp_draft(next, pos, K, d.data(), &pick, &Kd);
        } else e = b_.B.mtp_draft(next, pos, K, d.data(), nullptr, &Kd);
        if (!e.empty()) return e;
        if (Kd == 0) return {};
        out.assign(d.begin(), d.begin() + Kd);
        g.sampled = sampled;
        return {};
    }
    bool draft_guarded() const override { return true; }   // (sample_draft's guarded rows)
    std::string pipe_submit_draft(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override {
        if (!draft_V_ || lane >= round_.size() || T < 2 || T > draft_V_) return "MTP rounds are off";
        rids_[lane].assign(ids, ids + T);
        { std::lock_guard<std::mutex> g(round_mu_); round_[lane] = {T, pos0}; }
        std::string e = pipe_.submit(lane, ids, T, pos0);
        if (!e.empty()) forget_round(lane);
        return e;
    }
    std::string sample_draft(uint32_t lane, uint32_t rows, const LanesSampling& sp, std::span<const std::span<const int32_t>> windows,
                             std::span<const uint64_t> seeds, std::span<int32_t> picks) override {
        if (!draft_V_ || lane >= rl_.size() || rows < 2 || rows > draft_V_) return "sample_draft: " + std::to_string(rows) + " rows";
        if (rids_[lane].size() != rows) return "sample_draft: the round has " + std::to_string(rids_[lane].size()) + " ids";
        sycl::queue& q = b_.B.queue();
        const uint32_t V = b_.cfg.vocab;
        sycl::half* all = rl_[lane];
        const Guard& g = guard_[lane];
        if (sp.filter) {   // 2026-11-29: a guarded round (draft_guarded), as the 27B's: row by row, the tool-call guard
                           // advancing with each pick. Always the compare rule (the row's own draw against the draft):
                           // exact for any drafter, whether the drafts were sampled or not.
            if (!sp.advance) return "sample_draft: a guarded round needs the advance hook";
            try {
                for (uint32_t r = 0; r < rows; ++r) {
                    sycl::half* lg = all + uint64_t(r) * V;
                    if (!windows[r].empty()) q.memcpy(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t)).wait();
                    if (!guard_mask_half(q, lg, V, sp, recent_[lane], uint32_t(windows[r].size()))) {
                        for (uint32_t k = r; k < rows; ++k) picks[k] = kLanesNoSelectableToken;   // (commit ends the lane at row r)
                        return {};
                    }
                    sample_softmax_topk_topp(q, lg, dpicks_ + r, V, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
                    q.memcpy(dpicks_host_ + r, dpicks_ + r, sizeof(int32_t)).wait();
                    picks[r] = dpicks_host_[r];
                    (*sp.advance)(picks[r]);
                }
            } catch (const sycl::exception& x) { return x.what(); }
            return {};
        }
        try {
            if (!g.sampled) {   // the compare path: the request's sampler on each row (penalties, then the cut)
                for (uint32_t r = 0; r < rows; ++r) {
                    sycl::half* lg = all + uint64_t(r) * V;
                    if (!windows[r].empty()) {
                        q.memcpy(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                        sampling_penalties(q, lg, V, recent_[lane], uint32_t(windows[r].size()), sp.repeat_penalty, sp.presence_penalty,
                                           sp.frequency_penalty);
                    }
                    sample_softmax_topk_topp(q, lg, dpicks_ + r, V, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
                }
                q.memcpy(dpicks_host_, dpicks_, rows * sizeof(int32_t)).wait();
                for (uint32_t r = 0; r < rows; ++r) picks[r] = dpicks_host_[r];
                return {};
            }
            // exact speculative sampling: row j's target cut p_j against draft j+1's distribution q_j; accept with
            // min(1, p/q), else draw the residual (p - q)+ and stop; the last row has no draft: the plain draw
            const std::vector<SpecDist>& qd = qd_[lane];
            for (uint32_t j = 0; j < rows; ++j) picks[j] = 0;
            for (uint32_t j = 0; j + 1 < rows; ++j) {
                SpecDist pj;
                if (auto e = ss_dist(all + uint64_t(j) * V, sp, pj, 1.f); !e.empty()) return e;
                if (j >= qd.size()) return "sample_draft: no draft distribution for row " + std::to_string(j);
                std::mt19937_64 rng(seeds[j] ^ 0xA11CE5EEDull);
                const int32_t dtok = rids_[lane][j + 1];
                const double pd = ss_prob(pj, dtok), qdv = ss_prob(qd[j], dtok);
                const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                if (qdv > 0 && (pd >= qdv || u < pd / qdv)) { picks[j] = dtok; continue; }
                std::vector<int32_t> rid; std::vector<double> rp;   // (p - q)+, never holds the draft
                for (size_t i = 0; i < pj.ids.size(); ++i) {
                    const double r = pj.p[i] - ss_prob(qd[j], pj.ids[i]);
                    if (r > 0) { rid.push_back(pj.ids[i]); rp.push_back(r); }
                }
                picks[j] = rid.empty() ? dtok : ss_draw(rng, rid, rp);   // (p == q on p's support up to rounding: keep d)
                return {};   // the rows after a rejection are moot
            }
            {   // every draft followed: the last row's token is the plain sampler's draw
                const uint32_t r = rows - 1;
                sycl::half* lg = all + uint64_t(r) * V;
                sample_softmax_topk_topp(q, lg, dpicks_ + r, V, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
                q.memcpy(dpicks_host_ + r, dpicks_ + r, sizeof(int32_t)).wait();
                picks[r] = dpicks_host_[r];
            }
        } catch (const sycl::exception& x) { return x.what(); }
        return {};
    }
    std::string draft_keep(uint32_t lane, uint32_t rows, uint32_t kept, uint32_t pos0) override {
        if (!draft_V_ || lane >= hr_.size() || kept == 0 || kept > rows) return "draft_keep: bad round";
        if (auto e = b_.B.select_lane(lane); !e.empty()) return e;
        if (auto e = b_.B.commit_verify(kept); !e.empty()) return "card 1: " + e;
        { std::lock_guard<std::mutex> g(round_mu_); for (auto& row : pend_) if (lane < row.size()) row[lane] = kept; }
        // the head: the rows followed into its record (the verify's rows are still in card 1's wide buffer; the draft's
        // first step already paired the carry with the round's first input, hence the rewind first: Q4eBundle::spec_resolve)
        HeadRec& h = hr_[lane];
        b_.B.mtp_rewind();
        if (h.ok) {
            if (auto e = b_.B.mtp_ingest(rids_[lane].data(), kept, pos0); e.empty()) h.to = pos0 + kept;
            else h.ok = false;
        }
        Guard& g = guard_[lane];
        g.last_round = true; g.last_tokens = kept;
        return kept < rows ? pipe_.rewind_lane(lane, pos0 + kept) : std::string();
    }

    const char* tag() const override { return "q4e lanes"; }
    uint32_t n_lanes() const override { return uint32_t(snap_.size()); }
    // the engine's rule: a prompt must be below ctx - 8, and the reply fits in ctx - 8 - prompt
    uint32_t lane_cap(uint32_t lane) const override { const uint32_t c = b_.A.lane_ctx(lane); return c > 8 ? c - 8 : 0; }
    uint32_t own_match(uint32_t lane, std::span<const int32_t> ids) const override {
        const uint32_t s = q4e_snap_match(snap_[lane], ids);
        return std::max(s, lad_own(lane, ids));   // (2026-11-10: the lane's restart points, for a prompt that is this lane's conversation)
    }
    bool occupied(uint32_t lane) const override { return !snap_[lane].empty(); }
    uint32_t last_end(uint32_t lane) const override { return uint32_t(snap_[lane].size()); }

    std::string prefix_prepare(uint32_t lane, const LanesRequest& rq, uint32_t& reused, std::string& source) override {
        reused = 0;
        if (lane < lad_pt_.size()) { std::lock_guard<std::mutex> g(lad_mu_); lad_pt_[lane] = uint32_t(rq.ids->size()); }
        // 2026-10-23: a lazy lane's state (and lane 0's head state) on its first request -- out of the expert cache
        if (auto e = b_.each_stage([lane](Qwen4ExpModel& M) { return M.lane_ensure(lane); }); !e.empty()) return e;
        if (auto e = select(lane); !e.empty()) return e;
        // 2026-11-10: the cards keep a low-water mark of free memory (another process, the driver's own growth): the caches give
        // slots here, with nothing in flight, before an over-committed card makes the driver migrate device memory
        b_.each_stage([](Qwen4ExpModel& M) { return M.ecache_ensure_free(0); });
        if (lane == 0) {   // 2026-11-10 elastic context: lane 0's buffers hold this prompt and its reply before anything is read
            const uint32_t T = uint32_t(rq.ids->size()), lim = b_.A.lane_ctx(0);
            const uint32_t need = T + lanes_reply_budget(T, rq.sp.max_tokens, lim > 8 ? lim - 8 : 0) + 64;
            if (auto e = b_.each_stage([need](Qwen4ExpModel& M) { return M.ctx_reserve(need); }); !e.empty()) return e;
        }
        if (draft_V_ && lane < guard_.size()) { guard_[lane].reset(); qd_[lane].clear(); forget_round(lane); }
        if (lane < vis_.size()) vis_[lane] = rq.vision;   // (the request's images, for the pipe's pos-0 reset; null = text)
        if (rq.vision) {   // 2026-10-23: the request's images on its lane (qvis_apply's staging, per lane): a new sequence, no
                           // restore, snapshot or shared prefix (pad ids cannot key the cache). The head's rounds run on it too:
                           // the head sees the pad tokens, not the picture (its rope knows no images), the verify is exact, and
                           // a picture description still gave 120 tokens in 50 steps (gated byte-equal with and without --spec)
            const LanesVision& v = *rq.vision;
            source = "none";
            b_.reset_all();   // (drops the staging of an earlier image request too)
            b_.each_stage_v([](Qwen4ExpModel& M) { M.drop_snapshot(); });
            snap_[lane].clear();
            lad_reset(lane);
            head_sync(lane, 0);
            for (uint32_t st = 0; st < b_.n_stages(); ++st)   // (the serial turn's prefill runs on this staging)
                if (auto e = stage_vision(b_.stage(st), st, v); !e.empty()) return e;
            return {};
        }
        // --parallel 1's rule: restore only when the snapshot's tokens are a STRICT prefix of the prompt (all or nothing)
        const uint32_t D = q4e_snap_match(snap_[lane], *rq.ids);
        if (D == 0) diverge_note(lane, *rq.ids);   // 2026-11-10: a long conversation the prompt does not extend: say where it leaves
        // 2026-11-10: the lane's in-place restart points (ie/q4e_lane_ladder.hpp). The snapshot rule above is all or nothing (the recurrent state cannot
        // be truncated), so ONE changed token anywhere in the history re-read the whole prompt -- the owner's 37 h session:
        // 53 full re-reads, 7,711 s, up to 332 s for 215K tokens. The KV / indexer rows below the change are still in place;
        // a copy of the recurrent state at a depth below it (taken while the prompt was read, and at the turn boundaries) lets
        // the read start there. Deeper than the lane's snapshot and at least what the shared store holds, or not taken.
        if (lad_step_) {
            int sl = -1;
            const uint32_t c = lad_best(lane, *rq.ids, &sl);
            if (c > D && sl >= 0 && c >= cache_peek(rq)) {
                const auto t0 = std::chrono::steady_clock::now();
                if (std::string e = b_.lad_restore(lad_base(lane) + uint32_t(sl)); e.empty()) {
                    reused = c; source = "restart point";
                    b_.each_stage_v([](Qwen4ExpModel& M) { M.drop_snapshot(); M.clear_vision(); });
                    snap_[lane].clear();
                    head_sync(lane, c);   // (the head's record rewinds with the lane when it covers c; else plain steps)
                    lad_keep(lane, c);
                    ++lad_restores_; lad_saved_ += c;
                    std::fprintf(stderr, "[q4e lanes] lane %u: restart point at %u of %zu (the lane's snapshot would give %u): %zu tokens "
                                         "to read instead of %zu (%.1f ms)\n", lane, c, rq.ids->size(), D, rq.ids->size() - c, rq.ids->size(),
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    return {};
                } else {   // a stage may hold the copy's state and another not: a new sequence
                    std::fprintf(stderr, "[q4e lanes] lane %u restart point at %u: %s; full prefill\n", lane, c, e.c_str());
                    source = "none";
                    b_.reset_all();
                    b_.each_stage_v([](Qwen4ExpModel& M) { M.drop_snapshot(); });
                    snap_[lane].clear();
                    lad_reset(lane);
                    head_sync(lane, 0);
                    return {};
                }
            }
        }
        // P4 B15: a longer SHARED prefix (another lane's, from the host store) is copied in whole: KV rows, indexer caches,
        // DeltaNet / PLE state -- the lane's own snapshot is void after (its KV rows are overwritten)
        if (SharedEntry* se = shared_best(*rq.ids, b_.A.lane_ctx(lane)); se && !se->st.empty() && se->st[0].depth > D) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string e = se->st.size() == b_.n_stages() ? std::string() : std::string("the entry holds another stage count");
            for (uint32_t st = 0; st < b_.n_stages() && e.empty(); ++st) e = b_.stage(st).unstash_slot(se->st[st]);
            if (e.empty()) {
                se->tick = ++shared_tick_;
                reused = se->st[0].depth; source = "shared";
                b_.each_stage_v([](Qwen4ExpModel& M) { M.drop_snapshot(); });
                snap_[lane].clear();
                b_.each_stage_v([](Qwen4ExpModel& M) { M.clear_vision(); });
                lad_reset(lane);   // (the stash overwrote the lane's rows)
                if (lane < hr_.size()) hr_[lane] = {false, 0};   // (2026-10-23: the stash holds no head state: plain steps)
                std::fprintf(stderr, "[q4e lanes] lane %u: shared prefix %u restored (%.1f ms)\n", lane, reused,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                return {};
            }
            // a part-copied lane: its own snapshot's KV rows may be overwritten too -- a new sequence
            std::fprintf(stderr, "[q4e lanes] lane %u shared-prefix restore: %s; full prefill\n", lane, e.c_str());
            source = "none";
            b_.reset_all();
            b_.each_stage_v([](Qwen4ExpModel& M) { M.drop_snapshot(); });
            snap_[lane].clear();
            lad_reset(lane);
            head_sync(lane, 0);
            return {};
        }
        if (D > 0 && b_.A.snapshot_depth() == D) {
            if (auto e = b_.rest(); e.empty()) {
                reused = D; source = "snapshot";
                b_.each_stage_v([](Qwen4ExpModel& M) { M.clear_vision(); });
                head_sync(lane, D);   // (2026-10-23: the head's record rewinds with the lane when it covers D)
                lad_keep(lane, D);
                return {};
            } else std::fprintf(stderr, "[q4e lanes] lane %u restore: %s\n", lane, e.c_str());
        }
        source = "none";
        b_.reset_all();   // a new sequence (drops the lane's snapshot)
        snap_[lane].clear();
        lad_reset(lane);
        head_sync(lane, 0);
        return {};
    }
    // --parallel 1's prefill_to(snap_at), snapshot, prefill_to(T): the pipe's part ends at the snapshot boundary when one is due
    LanesPlan plan(const LanesRequest& rq, uint32_t reused) override {
        LanesPlan p;
        const uint32_t T = uint32_t(rq.ids->size());
        p.Tp = rq.snap_at > reused ? rq.snap_at : T;
        // P4 B15: cut at the shared-prefix boundary as --parallel 1 does (prefill_to(share_at), prefill_to(snap_at))
        q4e_plan_split(reused, p.Tp, rq.share_at, pf_chunk_, pipeline_, p.chunks);
        if (rq.share_at > reused && rq.share_at < p.Tp) p.mark = rq.share_at;
        return p;
    }
    // P4 B15: the lane's state at pos (== the shared-prefix boundary) into the host store, whole (Qwen4ExpModel::stash_slot into
    // pinned host memory), restorable into any lane. LRU within IE_Q4E_SHARED_PREFIX_GIB (default 2; 0 = no store).
    std::string mark(uint32_t lane, const LanesRequest& rq, uint32_t pos) override {
        if (shared_cap_ == 0 || rq.vision) return {};   // (2026-10-23: an image request's pad ids cannot key the store)
        const std::vector<int32_t> pref(rq.ids->begin(), rq.ids->begin() + pos);
        std::lock_guard<std::mutex> g(shared_mu_);
        for (auto& e : shared_) if (e->tokens == pref) { e->tick = ++shared_tick_; return {}; }   // (already stored)
        if (auto e = select(lane); !e.empty()) return e;
        const auto t0 = std::chrono::steady_clock::now();
        auto ent = std::make_unique<SharedEntry>();
        ent->st.resize(b_.n_stages());
        std::string e;
        for (uint32_t st = 0; st < b_.n_stages() && e.empty(); ++st) {
            bind(ent->st[st], &b_.stage(st).queue());
            e = b_.stage(st).stash_slot(ent->st[st], pos);
        }
        if (!e.empty()) return "shared prefix " + std::to_string(pos) + ": " + e;
        ent->tokens = pref; ent->tick = ++shared_tick_; ent->bytes = 0;
        for (const auto& x : ent->st) ent->bytes += slot_bytes(x);
        if (ent->bytes > shared_cap_)
            return "shared prefix " + std::to_string(pos) + ": " + std::to_string(ent->bytes >> 20) + " MiB > the store's " +
                   std::to_string(shared_cap_ >> 20) + " MiB (IE_Q4E_SHARED_PREFIX_GIB); not kept";
        shared_.push_back(std::move(ent));
        uint64_t total = 0;
        for (auto& x : shared_) total += x->bytes;
        while (total > shared_cap_) {   // evict the least recently used other entry
            size_t v = 0;
            for (size_t i = 1; i + 1 < shared_.size(); ++i) if (shared_[i]->tick < shared_[v]->tick) v = i;
            total -= shared_[v]->bytes;
            shared_.erase(shared_.begin() + long(v));
        }
        std::fprintf(stderr, "[q4e lanes] lane %u: shared prefix %u stored (%.0f MiB pinned, %zu entries, %.0f MiB; %.1f ms)\n", lane, pos,
                     shared_.back()->bytes / 1048576.0, shared_.size(), total / 1048576.0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return {};
    }
    uint32_t cache_peek(const LanesRequest& rq) const override {
        std::lock_guard<std::mutex> g(shared_mu_);
        uint32_t best = 0;
        for (const auto& e : shared_)
            if (q4e_snap_match(e->tokens, *rq.ids) > best) best = uint32_t(e->tokens.size());
        return best;
    }
    std::string prefill_serial(uint32_t lane, const LanesRequest& rq, std::span<const LanesChunk> chunks,
                               const std::function<bool()>& stop, size_t& done) override {
        done = 0;
        if (auto e = select(lane); !e.empty()) return e;
        return run_chunks(lane, rq.ids->data(), chunks, stop, done);
    }
    std::string prompt_end(uint32_t lane, const LanesRequest& rq, uint32_t Tp, uint32_t reused, bool kept) override {
        if (auto e = select(lane); !e.empty()) return e;
        const std::vector<int32_t>& ids = *rq.ids;
        const uint32_t T = uint32_t(ids.size());
        if (!rq.vision && rq.snap_at > reused && Tp == rq.snap_at) {   // --parallel 1's snapshot at the stable conversation depth
            if (auto e = b_.snap(Tp); e.empty()) snap_[lane].assign(ids.begin(), ids.begin() + Tp);
            else { snap_[lane].clear(); std::fprintf(stderr, "[q4e lanes] lane %u snapshot: %s\n", lane, e.c_str()); }
            lad_turn(lane, Tp);   // 2026-11-10: the turn boundary's copy outlives the next turn's snapshot
        }
        if (Tp < T) {
            std::vector<LanesChunk> rest;
            q4e_plan_range(Tp, T, pf_chunk_, pipeline_, rest);
            size_t done = 0;
            if (auto e = run_chunks(lane, ids.data(), rest, {}, done); !e.empty()) return e;
            kept = false;
        }
        if (!kept) { lg_[lane] = b_.B.logits(); keep_logits(lane); }   // (the serial chunks' logits)
        return {};
    }
    std::string reset_lane(uint32_t lane) override {
        // the pipe's record first (position 0, a failed step's mark cleared): it touches no device state, and it must happen
        // even when the model's reset below returns early or throws (the B9 gate's finding 1), or the lane stays unusable
        const std::string pe = pipe_.reset_lane(lane);
        forget_round(lane);
        { std::lock_guard<std::mutex> g(round_mu_); for (auto& row : pend_) if (lane < row.size()) row[lane] = 0; }
        if (lane < hr_.size()) hr_[lane] = {};
        if (lane < vis_.size()) vis_[lane] = nullptr;
        snap_[lane].clear();
        lad_reset(lane);
        if (!b_.A.lane_ready(lane)) return pe;   // (2026-10-23: a lazy lane that never woke holds nothing)
        try {
            if (auto e = select(lane); !e.empty()) return e;
            b_.reset_all();
        } catch (const sycl::exception& x) { return x.what(); }
        return pe;
    }
    int32_t sample(uint32_t lane, bool first, const LanesSampling& sp, std::span<const int32_t> window, uint64_t seed,
                   std::string& err) override {
        sycl::queue& q = b_.B.queue();
        sycl::half* lg = first ? kept_[lane] : lg_[lane];
        const uint32_t V = b_.cfg.vocab;
        int32_t pick = 0;
        try {
            if (!window.empty()) {
                q.memcpy(recent_[lane], window.data(), window.size() * sizeof(int32_t));
                if (!sp.filter) sampling_penalties(q, lg, V, recent_[lane], uint32_t(window.size()), sp.repeat_penalty, sp.presence_penalty,
                                   sp.frequency_penalty);
            }
            if (sp.filter && !guard_mask_half(q, lg, V, sp, recent_[lane], uint32_t(window.size()))) {
                return kLanesNoSelectableToken;
            }
            sample_softmax_topk_topp(q, lg, pick_[lane], V, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seed);
            q.memcpy(&pick, pick_[lane], sizeof(pick)).wait();
        } catch (const sycl::exception& x) { err = x.what(); }
        return pick;
    }
    void keep_logits(uint32_t lane) override {
        b_.B.queue().memcpy(kept_[lane], lg_[lane], uint64_t(b_.cfg.vocab) * sizeof(sycl::half)).wait();
    }
    // P4 B17: a group's ids -- per row sample()'s kernels on that lane's logits row (penalties, then the sampler into the
    // row's slot), then ONE readback of the G picks through pinned host memory (the crown's B14 sample_rows)
    std::string sample_rows(std::span<const uint32_t> lanes, std::span<const LanesSampling* const> sp,
                            std::span<const std::span<const int32_t>> windows, std::span<const uint64_t> seeds,
                            std::span<int32_t> picks) override {
        sycl::queue& q = b_.B.queue();
        const uint32_t G = uint32_t(lanes.size()), V = b_.cfg.vocab;
        if (!picks_dev_ || G > n_lanes()) return "sample_rows: " + std::to_string(G) + " rows, " + std::to_string(n_lanes()) + " lanes";
        try {
            for (uint32_t r = 0; r < G; ++r) {
                const uint32_t lane = lanes[r];
                const LanesSampling& s = *sp[r];
                sycl::half* lg = lg_[lane];
                if (!windows[r].empty()) {
                    q.memcpy(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    if (!s.filter) sampling_penalties(q, lg, V, recent_[lane], uint32_t(windows[r].size()), s.repeat_penalty, s.presence_penalty,
                                       s.frequency_penalty);
                }
                if (s.filter && !guard_mask_half(q, lg, V, s, recent_[lane], uint32_t(windows[r].size()))) {
                    // Initialize this result slot without drawing from the empty row.
                    // The common readback preserves this row-local failure alongside healthy picks.
                    q.fill(picks_dev_ + r, kLanesNoSelectableToken, 1);
                    continue;
                }
                sample_softmax_topk_topp(q, lg, picks_dev_ + r, V, s.temperature, s.top_k, s.top_p, s.min_p, seeds[r]);
            }
            q.memcpy(picks_host_, picks_dev_, G * sizeof(int32_t)).wait();
        } catch (const sycl::exception& x) { return x.what(); }
        for (uint32_t r = 0; r < G; ++r) picks[r] = picks_host_[r];
        return {};
    }
    bool is_stop(int32_t id) const override { return id == stop_[0] || id == stop_[1] || id == stop_[2]; }
    std::string detok(std::span<const int32_t> out) const override {
        return tok_.decode(out, /*skip_special=*/true, /*keep_special=*/std::span<const int32_t>(tool_, 2));
    }
    std::string guard_detok(std::span<const int32_t> out) const override { return tok_.decode(out, /*skip_special=*/false); }
    uint32_t vocab() const override { return b_.cfg.vocab; }
    std::string pipe_start(DoneFn done) override { return pipe_.start(std::move(done)); }
    bool        rows() const override { return rows_; }
    std::string pipe_start_rows(DoneFn done, RowsDoneFn rows_done) override { return pipe_.start(std::move(done), std::move(rows_done)); }
    std::string pipe_submit(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe_.submit(lane, ids, T, pos0); }
    uint32_t    abort() override { return pipe_.cancel(); }   // P4 B33 (its forward has no layer-boundary stop)
    std::string pipe_pause() override { return pipe_.pause(); }
    std::string pipe_resume() override { return pipe_.resume(); }
    bool        pipe_paused() const override { return pipe_.paused(); }
    std::string pipe_stop() override { return pipe_.stop(); }
    std::string pipe_error() const override { return pipe_.error(); }
    uint32_t    pipe_max_rows() const override { return pipe_.max_rows(); }

private:
    // The card pipe: the B8 per-lane pipe, or (rows) the same pipe with the rows stage (CardPipe's second constructor; the
    // group pool's host buffers are made here, at load). A prvalue per branch (CardPipe is neither copied nor moved).
    static CardPipe make_pipe(Q4eLanesModel* self, const Q4eBundle& b, uint32_t n_lanes, uint32_t max_rows, bool rows,
                              uint32_t max_group, uint32_t group_cap) {
        const uint64_t wide_row = uint64_t(b.cfg.hc_count) * b.cfg.hidden;
        if (!rows)
            return CardPipe(n_lanes, max_rows, wide_row, b.n_stages(),
                            [self](uint32_t s, const Glm5LanePipe::Step& st) { return self->stage(s, st); });
        return CardPipe(n_lanes, max_rows, wide_row, b.n_stages(),
                        [self](uint32_t s, const Glm5LanePipe::Step& st) { return self->stage(s, st); },
                        [self](uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gw) {
                            return self->stage_rows(s, steps, gw);
                        },
                        max_group, group_cap);
    }
    std::string select(uint32_t lane) {
        if (auto e = apply_pending_all(); !e.empty()) return e;   // (2026-10-23: the serial turn, the pipe drained)
        return b_.each_stage([lane](Qwen4ExpModel& M) { return M.select_lane(lane); });
    }
    // ---- 2026-10-23: the rounds' helpers --------------------------------------------------------------------------------
    struct HeadRec { bool ok = true; uint32_t to = 0; };   // the lane's head record: its KV covers [0, to)
    struct SpecDist { std::vector<int32_t> ids; std::vector<double> p; };
    // Q4eBundle::Spec's adaptive guard, per lane (IE_Q4E_MTP_ADAPT=0 = off): kProbe plain steps give the yardstick, then
    // rounds; after kWin rounds whose tokens x step time < their time, rounds stop for kOff plain steps and are probed again
    struct Guard {
        static constexpr uint32_t kProbe = 4, kWin = 6;
        // The plain steps a losing window turns the rounds off for. 2026-11-10: 6, was 48 (IE_Q4E_MTP_OFF_STEPS=N sets it).
        // With the cached experts computing beside the miss fills a round costs ~65 ms against ~27.8 ms a plain step, so
        // the text passes the break-even (2.36 tokens a round) again long before 48 steps are over. Measured at the owner's
        // launch, one conversation at 33-39K: greedy 40.2 (48) / 41.9 (12) / 42.6 (6) / 43.1 tok/s (the guard off), the
        // replies identical; temperature 1.0: 39.8 (48) / 41.5 (12) / 42.1 (6).
        static inline const uint32_t kOff = [] { const char* v = std::getenv("IE_Q4E_MTP_OFF_STEPS"); return v && std::atoi(v) > 0 ? uint32_t(std::atoi(v)) : 6u; }();
        double win_ms[kWin] = {}; uint32_t win_tok[kWin] = {}; uint32_t win_n = 0, win_i = 0;
        double step_ms = 0; uint32_t step_n = 0;
        uint32_t probe = kProbe, off_steps = 0; bool off = false;
        std::chrono::steady_clock::time_point t_last{}; bool t_valid = false; uint32_t units_at = 0;
        bool last_round = false; uint32_t last_tokens = 0;
        bool sampled = false;
        uint64_t rounds = 0, tokens = 0, off_total = 0;
        static bool adapt() { static const bool on = [] { const char* v = std::getenv("IE_Q4E_MTP_ADAPT"); return !(v && *v == '0'); }(); return on; }
        void reset() { win_n = win_i = 0; step_ms = 0; step_n = 0; probe = kProbe; off_steps = 0; off = false; t_valid = false; last_round = false; }
        void note_step(double ms) {
            if (step_n < 64) { step_ms += ms; ++step_n; } else step_ms += (ms - step_ms / step_n);
            if (probe) --probe;
            if (off && off_steps && --off_steps == 0) { off = false; win_n = win_i = 0; }
        }
        void note_round(uint32_t tok, double ms) {
            ++rounds; tokens += tok;
            win_ms[win_i] = ms; win_tok[win_i] = tok; win_i = (win_i + 1) % kWin;
            if (win_n < kWin) ++win_n;
            if (!adapt() || win_n < kWin || step_n < kProbe) return;
            double tms = 0, ttok = 0;
            for (uint32_t i = 0; i < kWin; ++i) { tms += win_ms[i]; ttok += win_tok[i]; }
            const double step = step_ms / double(std::min<uint32_t>(step_n, 64));
            if (ttok * step < tms) { off = true; off_steps = kOff; win_n = win_i = 0; ++off_total; }
        }
        bool rounds_now() const { return !adapt() || (!off && probe == 0); }
    };
    void forget_round(uint32_t lane) {
        std::lock_guard<std::mutex> g(round_mu_);
        if (lane < round_.size()) round_[lane] = {0u, 0u};
    }
    // 2026-10-23: a request's images on the live lane of stage `s` (qvis_apply's staging): the image rows on the head stage,
    // the M-RoPE table on both
    std::string stage_vision(Qwen4ExpModel& M, uint32_t s, const LanesVision& v) {
        if (s == 0) {
            const uint32_t H = b_.cfg.hidden;
            size_t row = 0;
            for (const auto& [t0, n] : v.spans) {
                if (auto e = M.set_vision(v.rows.data() + row * H, t0, n); !e.empty()) return e;
                row += n;
            }
        }
        M.set_mrope(v.pos3.data(), uint32_t(v.pos3.size() / 3), v.delta);
        return {};
    }
    // card 0's verify commits draft_keep left (card 0's stage thread before its next step, or the serial turn, pipe drained)
    std::string apply_pending(uint32_t s) {   // stage s's own thread (or the serial turn, the pipe drained)
        if (!draft_V_ || s >= pend_.size()) return {};
        Qwen4ExpModel& M = b_.stage(s);
        for (uint32_t l = 0; l < pend_[s].size(); ++l) {
            uint32_t kept = 0;
            { std::lock_guard<std::mutex> g(round_mu_); kept = pend_[s][l]; pend_[s][l] = 0; }
            if (!kept) continue;
            if (auto e = M.select_lane(l); !e.empty()) return e;
            if (auto e = M.commit_verify(kept); !e.empty()) return "stage " + std::to_string(s) + ": " + e;
        }
        return {};
    }
    std::string apply_pending_all() {
        for (uint32_t s = 0; s < pend_.size(); ++s) if (auto e = apply_pending(s); !e.empty()) return e;
        return {};
    }
    // the head's record of `lane` (card 1's live lane) takes a step's / a prefill piece's rows (Q4eBundle::mtp_feed)
    void head_feed(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos) {
        if (!draft_V_ || lane >= hr_.size()) return;
        HeadRec& h = hr_[lane];
        if (pos == 0) { h.ok = true; h.to = 0; }
        if (!h.ok) return;
        if (!b_.B.mtp_lane_ready() || pos > h.to) { h.ok = false; return; }
        if (pos < h.to) b_.B.mtp_rewind();
        if (auto e = b_.B.mtp_ingest(ids, T, pos); !e.empty()) { h.ok = false; return; }
        h.to = pos + T;
    }
    void head_feed_row(uint32_t lane, int32_t id, uint32_t pos, uint32_t row) {   // a rows group's row (card 1's live lane = lane)
        if (!draft_V_ || lane >= hr_.size()) return;
        HeadRec& h = hr_[lane];
        if (!h.ok) return;
        if (!b_.B.mtp_lane_ready() || pos > h.to) { h.ok = false; return; }
        if (pos < h.to) b_.B.mtp_rewind();
        if (auto e = b_.B.mtp_ingest_row(id, pos, row); !e.empty()) { h.ok = false; return; }
        h.to = pos + 1;
    }
    // the lane's state was set to `depth` by a restore (0 = a new sequence follows); card 1's live lane = lane
    void head_sync(uint32_t lane, uint32_t depth) {
        if (!draft_V_ || lane >= hr_.size()) return;
        HeadRec& h = hr_[lane];
        if (depth == 0) { h.ok = true; h.to = 0; b_.B.mtp_rewind(); return; }
        if (!h.ok || depth > h.to) { h.ok = false; return; }
        b_.B.mtp_rewind();
        h.to = depth;
    }
    // the sampler's candidates of a device logits row on card 1, renormalised (Q4eBundle::ss_dist)
    std::string ss_dist(const sycl::half* row_dev, const LanesSampling& sp, SpecDist& d, float temp_scale) {
        sycl::queue& q = b_.B.queue();
        const uint32_t V = b_.cfg.vocab;
        q.memcpy(ss_scratch_, row_dev, uint64_t(V) * sizeof(sycl::half));
        sampler_candidates(q, ss_scratch_, ss_idx_, ss_p_, ss_n_, V, sp.temperature * temp_scale, sp.top_k, sp.top_p, sp.min_p);
        uint32_t n = 0;
        q.memcpy(&n, ss_n_, sizeof(uint32_t)).wait();
        n = std::min<uint32_t>(n, 1024u);
        if (n == 0) return "sampled rounds: a row kept no candidate";
        std::vector<float> pf(n);
        d.ids.resize(n); d.p.resize(n);
        q.memcpy(d.ids.data(), ss_idx_, n * sizeof(int32_t));
        q.memcpy(pf.data(), ss_p_, n * sizeof(float));
        q.wait();
        double z = 0; for (float v : pf) z += v;
        for (uint32_t i = 0; i < n; ++i) d.p[i] = z > 0 ? double(pf[i]) / z : 1.0 / n;
        return {};
    }
    static double ss_prob(const SpecDist& d, int32_t id) {
        for (size_t i = 0; i < d.ids.size(); ++i) if (d.ids[i] == id) return d.p[i];
        return 0.0;
    }
    static int32_t ss_draw(std::mt19937_64& rng, const std::vector<int32_t>& ids, const std::vector<double>& p) {
        double z = 0; for (double v : p) z += v;
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * z;
        double c = 0;
        for (size_t i = 0; i < ids.size(); ++i) { c += p[i]; if (p[i] > 0 && c > r) return ids[i]; }
        return ids.back();
    }
    // P4 B15: the shared-prefix store (host, pinned; see mark)
    struct SharedEntry {
        std::vector<int32_t> tokens;
        std::vector<Qwen4ExpModel::PinnedSlotState> st;   // one per stage of the chain (2026-11-02; was stage A / stage B)
        uint64_t tick = 0, bytes = 0;
    };
    static void bind(Qwen4ExpModel::PinnedSlotState& s, sycl::queue* q) {
        for (auto* x : {&s.kv_k, &s.kv_v, &s.idxk, &s.blkk, &s.dns, &s.dnc, &s.ple}) x->bind(q);
    }
    static uint64_t slot_bytes(const Qwen4ExpModel::PinnedSlotState& s) {
        return s.kv_k.capacity() + s.kv_v.capacity() + s.idxk.capacity() + s.blkk.capacity() + s.dns.capacity() + s.dnc.capacity() +
               s.ple.capacity();
    }
    // the deepest stored prefix of ids that fits a lane of `cap` positions (strictly shorter than ids)
    SharedEntry* shared_best(const std::vector<int32_t>& ids, uint32_t cap) {
        std::lock_guard<std::mutex> g(shared_mu_);
        SharedEntry* best = nullptr;
        for (auto& e : shared_)
            if (e->tokens.size() < cap && q4e_snap_match(e->tokens, ids) && (!best || e->tokens.size() > best->tokens.size()))
                best = e.get();
        return best;
    }
    static uint64_t shared_cap_env() {
        double gib = 2.0;
        if (const char* v = std::getenv("IE_Q4E_SHARED_PREFIX_GIB")) gib = std::max(0.0, std::atof(v));
        return uint64_t(gib * 1073741824.0);
    }
    std::vector<std::unique_ptr<SharedEntry>> shared_;
    mutable std::mutex shared_mu_;
    uint64_t shared_tick_ = 0;
    uint64_t shared_cap_ = shared_cap_env();
    // One stage of one lane's step (a stage thread; only this thread touches its stage object while the pipe runs).
    // 2026-10-23: a step marked as the lane's MTP round runs in spec-verify mode (every row the T=1 step's bytes, the
    // recurrent state checkpointed after every row); card 1 keeps every row's logits for sample_draft.
    std::string stage(uint32_t s, const Glm5LanePipe::Step& st) {
        Qwen4ExpModel& M = b_.stage(s);
        const bool last = s + 1 == b_.n_stages();   // the tail: the logits, the head's record (2026-11-02: any stage count)
        if (!last) if (auto e = apply_pending(s); !e.empty()) return e;   // (a verify commit draft_keep left for this stage)
        bool round = false;   // the lane's MTP round (its mark: the rows and the position it was submitted with)
        if (draft_V_ && st.T >= 2) {
            std::lock_guard<std::mutex> g(round_mu_);
            round = st.lane < round_.size() && round_[st.lane].first == st.T && round_[st.lane].second == st.pos0;
            if (round && last) round_[st.lane] = {0u, 0u};
        }
        if (auto e = M.select_lane(st.lane); !e.empty()) return e;
        if (st.pos0 == 0) {
            M.reset_state();   // a new sequence (the forward's pos 0 rule)
            // 2026-10-23: the reset wiped the lane's image staging (prefix_prepare's): re-arm it, as qvis_apply does after
            // --parallel 1's reset (an image prompt whose pieces go through the pipe, beside other lanes)
            if (st.lane < vis_.size() && vis_[st.lane])
                if (auto e = stage_vision(M, s, *vis_[st.lane]); !e.empty()) return e;
        }
        if (round) M.set_spec_verify(true);
        // 2026-11-10: a prompt piece read here (other lanes are busy) takes the lane's restart points as the serial turn does
        int lsl = -1;
        const bool lpiece = !round && lad_pipe_piece(s, st, lsl);
        std::string e;
        try {
            e = M.forward_range(st.ids, st.T, st.pos0, s == 0 ? nullptr : st.wide, last ? nullptr : st.wide, nullptr);
        } catch (const std::exception& x) { e = x.what(); }
        if (round) M.set_spec_verify(false);
        if (!e.empty()) {   // nothing of a failed step still reads the lane's buffers
            try { M.queue().wait(); } catch (...) {}
            if (round) forget_round(st.lane);
            return e;
        }
        if (lpiece && lsl >= 0) (void)M.state_save(b_.lad[s][lad_base(st.lane) + size_t(lsl)], st.pos0 + st.T);   // (a failed copy leaves depth 0)
        if (lpiece && last) lad_pipe_commit(st, lsl);
        if (last) {
            if (round) {
                if (auto m = M.logits_rows(st.T, rl_[st.lane]); !m.empty()) { forget_round(st.lane); return "round logits: " + m; }
                lg_[st.lane] = rl_[st.lane];
            } else {
                lg_[st.lane] = M.logits();
                head_feed(st.lane, st.ids, st.T, st.pos0);   // (the head's record: a step or a prefill piece)
            }
            if (st.lane < units_.size()) ++units_[st.lane];
        }
        return e;
    }
    // P4 B17: one card's part of a group's step (G >= 2 lanes, one row each); card 1 leaves row r's logits at
    // rows_logits() + r * vocab, lane steps[r].lane's until its callback ran (the card's next step waits for it)
    std::string stage_rows(uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gwide) {
        const uint32_t G = uint32_t(steps.size());
        if (G > Qwen4ExpModel::kMaxRows) return "stage_rows: " + std::to_string(G) + " rows";
        Qwen4ExpModel& M = b_.stage(s);
        const bool last = s + 1 == b_.n_stages();
        if (!last) if (auto e = apply_pending(s); !e.empty()) return e;   // (2026-10-23)
        uint32_t lanes[Qwen4ExpModel::kMaxRows], pos[Qwen4ExpModel::kMaxRows];
        int32_t ids[Qwen4ExpModel::kMaxRows];
        for (uint32_t r = 0; r < G; ++r) { lanes[r] = steps[r].lane; ids[r] = steps[r].ids[0]; pos[r] = steps[r].pos0; }
        std::string e;
        try {
            e = M.forward_rows(lanes, ids, pos, G, s == 0 ? nullptr : gwide, last ? nullptr : gwide);
        } catch (const std::exception& x) { e = x.what(); }   // (any throw, then the drain below)
        if (!e.empty()) { try { M.queue().wait(); } catch (...) {} }
        else if (last) {
            for (uint32_t r = 0; r < G; ++r) lg_[lanes[r]] = M.rows_logits() + uint64_t(r) * b_.cfg.vocab;
            if (draft_V_)   // 2026-10-23: each row into its lane's head record (its final wide row is still in wide_)
                for (uint32_t r = 0; r < G; ++r) {
                    if (lanes[r] < hr_.size() && hr_[lanes[r]].ok && M.select_lane(lanes[r]).empty())
                        head_feed_row(lanes[r], ids[r], pos[r], r);
                    if (lanes[r] < units_.size()) ++units_[lanes[r]];
                }
        }
        return e;
    }
    // Chunks on the selected lane, stage B of chunk k beside stage A of chunk k + 1 (Q4eBundle::fwd_pipelined's overlap:
    // the same launches, bit-identical to serial), `stop` asked before each chunk after the first.
    std::string run_chunks(uint32_t lane, const int32_t* ids, std::span<const LanesChunk> ch, const std::function<bool()>& stop,
                           size_t& done) {
        done = 0;
        // 2026-11-10: the lane's restart points: where a chunk passes a multiple of the step every stage copies its recurrent
        // state right after ITS part of the chunk (the pipeline is not cut: fwd_pipelined's P4 B62 rule). Only while the record
        // is whole up to the first chunk (a prompt part read through the lane pipe leaves a gap: no copies past it).
        const bool lad = lad_step_ && lane < lad_.size() && !ch.empty() && !(lane < vis_.size() && vis_[lane]) &&
                         lad_whole_to(lane, ch[0].first);
        const uint32_t lbase = lad_base(lane);
        std::vector<int> lsl(ch.size(), -1);   // [chunk] the slot its copy went to (-1 = none)
        auto lad_slot = [&](size_t k) -> int {   // stage 0's copy of chunk k, taken on this thread after A's part
            if (!lad) return -1;
            int s;
            { std::lock_guard<std::mutex> g(lad_mu_); s = lad_[lane].regular_slot(ch[k].first, ch[k].second); if (s >= 0) lad_[lane].depth[size_t(s)] = 0; }
            if (s < 0) return -1;
            for (uint32_t st = 1; st < b_.n_stages(); ++st) b_.lad[st][lbase + uint32_t(s)].depth = 0;
            return b_.A.state_save(b_.lad[0][lbase + uint32_t(s)], ch[k].first + ch[k].second).empty() ? s : -1;
        };
        if (!b_.mid.empty() && Q4eBundle::deep_pipe_on()) {   // 2026-11-08: three or more stages, each on its own thread
            const uint32_t N = b_.n_stages();
            DeepPipe pipe(N);
            std::string err;
            for (size_t k = 0; k < ch.size(); ++k) {
                if (k > 0 && stop && stop()) break;
                const auto [p0, n] = ch[k];
                if (auto e = pipe.slot_free(k); !e.empty()) { err = e; break; }
                float* wb = b_.deep_slot(uint32_t(k), b_.wide.size());
                if (auto e = b_.A.forward_range(ids + p0, n, p0, nullptr, wb, nullptr); !e.empty()) { err = "A: " + e; break; }
                const int sl = lsl[k] = lad_slot(k);
                const int32_t* bt = ids + p0;
                pipe.enqueue([this, lane, wb, bt, n, p0, N, sl, lbase](uint32_t s) -> std::string {
                    if (auto e = b_.deep_part(s, wb, bt, n, p0); !e.empty()) return e;
                    if (sl >= 0) (void)b_.stage(s).state_save(b_.lad[s][lbase + size_t(sl)], p0 + n);   // (a failed copy leaves depth 0)
                    if (s + 1 == N) head_feed(lane, bt, n, p0);   // (the head's record reads every chunk; the tail's thread)
                    return {};
                });
            }
            if (const std::string e = pipe.drain(); err.empty()) err = e;
            done = pipe.done();
            if (lad) lad_commit(lane, ids, ch, done, lsl);
            return err;
        }
        float* wb2[2] = {b_.wide.data(), b_.wide_b.data()};
        std::future<std::string> bfut;
        std::string err;
        size_t k = 0;
        for (; k < ch.size(); ++k) {
            if (k > 0 && stop && stop()) break;
            const auto [p0, n] = ch[k];
            float* wb = wb2[k & 1];
            if (auto e = b_.A.forward_range(ids + p0, n, p0, nullptr, wb, nullptr); !e.empty()) { err = "A: " + e; break; }
            const int sl = lsl[k] = lad_slot(k);
            if (bfut.valid()) {
                if (auto e = bfut.get(); !e.empty()) { err = "B: " + e; break; }
                ++done;
            }
            std::vector<Qwen4ExpModel*> rest;   // (2026-11-02: the middle stages, then B, in order on the tail thread)
            for (auto& M : b_.mid) rest.push_back(M.get());
            rest.push_back(&b_.B);
            const int32_t* bt = ids + p0;
            bfut = std::async(std::launch::async, [this, rest, wb, n, p0, bt, lane, sl, lbase]() {
                std::string e;
                for (size_t i = 0; i < rest.size() && e.empty(); ++i) {
                    const bool last = i + 1 == rest.size();
                    e = rest[i]->forward_range(last ? nullptr : bt, n, p0, wb, last ? nullptr : wb, nullptr);
                    if (!e.empty()) e = "stage " + std::to_string(i + 1) + ": " + e;
                    else if (sl >= 0) (void)rest[i]->state_save(b_.lad[i + 1][lbase + size_t(sl)], p0 + n);   // (a failed copy leaves depth 0)
                }
                if (e.empty()) head_feed(lane, bt, n, p0);   // (2026-10-23: the head's record reads every chunk; B's thread)
                return e;
            });
        }
        if (bfut.valid()) {
            const std::string e = bfut.get();
            if (e.empty()) ++done;
            else if (err.empty()) err = "B: " + e;
        }
        if (lad) lad_commit(lane, ids, ch, done, lsl);
        return err;
    }

    // ---- 2026-11-10: the lanes' in-place restart points (the one-lane path's P4 B62 and the crown lanes' P4 B59, here) -------
    // ie/q4e_lane_ladder.hpp holds the rules (the record, the slots' depths; gated on the host by q4e_lane_ladder_test); here
    // are the copies: Qwen4ExpModel::StateCopy per stage in b_.lad, slot lad_base(lane) + s, pinned host RAM allocated on a
    // slot's first use. Everything that sets a lane's state to a depth calls lad_keep (the record and the slots above go) or
    // lad_reset. own_match reads the rules on a request thread, the rest runs on the serial worker: lad_mu_.
    static constexpr uint32_t kLadRegular = 32, kLadTurns = 4;
    uint32_t lad_step_ = 0;                  // 0 = off
    std::vector<Q4eLaneLadder> lad_;         // [lane]
    mutable std::mutex lad_mu_;
    uint64_t lad_restores_ = 0, lad_saved_ = 0, lad_copies_ = 0;
    bool diverge_text_ = true;
    // the lane pipe's side (a prompt read beside other lanes' steps): the prompt's length (a step below it is a prompt piece),
    // the end of the pieces stage 0 has taken in order, and the pieces in flight with the slot stage 0 chose for them
    std::vector<uint32_t> lad_pt_, lad_admit_;
    struct LadPend { uint32_t pos0; int slot; };
    std::vector<std::vector<LadPend>> lad_pend_;
    uint32_t lad_base(uint32_t lane) const { return lane * (kLadRegular + kLadTurns); }
    // stage `s` meets a step of the pipe: is it a prompt piece that continues the lane's record, and which slot (or -1)
    // does its copy go to? Stage 0 decides and reserves; the later stages look the piece up.
    bool lad_pipe_piece(uint32_t s, const Glm5LanePipe::Step& st, int& slot) {
        slot = -1;
        if (!lad_step_ || st.lane >= lad_.size() || (st.lane < vis_.size() && vis_[st.lane])) return false;
        std::lock_guard<std::mutex> g(lad_mu_);
        if (st.pos0 + st.T > lad_pt_[st.lane]) return false;   // a decode step
        auto& pend = lad_pend_[st.lane];
        if (s == 0) {
            if (lad_admit_[st.lane] != st.pos0) return false;   // not the next piece of a whole record
            lad_admit_[st.lane] = st.pos0 + st.T;
            const int sl = lad_[st.lane].regular_slot(st.pos0, st.T);
            if (sl >= 0) {
                lad_[st.lane].depth[size_t(sl)] = 0;
                for (uint32_t k = 0; k < b_.n_stages(); ++k) b_.lad[k][lad_base(st.lane) + size_t(sl)].depth = 0;
            }
            pend.push_back({st.pos0, sl});
            slot = sl;
            return true;
        }
        for (const auto& pe : pend) if (pe.pos0 == st.pos0) { slot = pe.slot; return true; }
        return false;
    }
    // the last stage finished the piece: it joins the record, its copy counts once every stage holds it
    void lad_pipe_commit(const Glm5LanePipe::Step& st, int slot) {
        std::lock_guard<std::mutex> g(lad_mu_);
        auto& pend = lad_pend_[st.lane];
        for (size_t i = 0; i < pend.size(); ++i) if (pend[i].pos0 == st.pos0) { pend.erase(pend.begin() + long(i)); break; }
        Q4eLaneLadder& l = lad_[st.lane];
        if (!l.append_piece(st.ids, st.pos0, st.T)) return;
        if (slot < 0) return;
        bool all = true;
        for (uint32_t k = 0; k < b_.n_stages(); ++k) all = all && b_.lad[k][lad_base(st.lane) + size_t(slot)].depth == st.pos0 + st.T;
        if (all) { l.set(slot, st.pos0 + st.T); ++lad_copies_; }
    }
    void lad_init() {
        const char* off = std::getenv("IE_Q4E_LANE_LADDER");
        if (const char* v = std::getenv("IE_Q4E_DIVERGE_LOG"); v && *v == '0') diverge_text_ = false;
        if (off && *off == '0') return;
        const char* sv = std::getenv("IE_Q4E_LANE_LADDER_STEP");
        const uint32_t want = sv && std::atoi(sv) > 0 ? uint32_t(std::atoi(sv)) : 8192u;
        const uint32_t n = uint32_t(snap_.size());
        lad_.resize(n); lad_pt_.assign(n, 0u); lad_admit_.assign(n, 0u); lad_pend_.assign(n, {});
        for (uint32_t l = 0; l < n; ++l) lad_[l].init(dn_ladder_step(b_.A.lane_ctx(l), kLadRegular, want), kLadRegular, kLadTurns);
        lad_step_ = lad_[0].step;
        b_.lad_resize(size_t(n) * (kLadRegular + kLadTurns));
        std::fprintf(stderr, "[qwen4exp] lane restart points ON: every lane keeps copies of its recurrent state while a prompt is read "
                             "(every %u tokens on lane 0, up to %u a lane) and at its last %u turn boundaries, in pinned system RAM "
                             "(tens of MiB a copy, on first use) -- a prompt that changes its history is read from the copy below the "
                             "change, not from 0 (IE_Q4E_LANE_LADDER=0 = off)\n", lad_step_, kLadRegular, kLadTurns);
    }
    void lad_reset(uint32_t lane) {
        std::lock_guard<std::mutex> g(lad_mu_);
        if (lane < lad_.size()) { lad_[lane].reset(); lad_admit_[lane] = 0; lad_pend_[lane].clear(); }
    }
    void lad_keep(uint32_t lane, uint32_t depth) {
        std::lock_guard<std::mutex> g(lad_mu_);
        if (lane < lad_.size()) { lad_[lane].keep(depth); lad_admit_[lane] = uint32_t(lad_[lane].rec.size()); lad_pend_[lane].clear(); }
    }
    bool lad_whole_to(uint32_t lane, uint32_t pos) const { std::lock_guard<std::mutex> g(lad_mu_); return lane < lad_.size() && lad_[lane].whole_to(pos); }
    uint32_t lad_own(uint32_t lane, std::span<const int32_t> ids) const {
        std::lock_guard<std::mutex> g(lad_mu_);
        return lane < lad_.size() ? lad_[lane].own(ids) : 0u;
    }
    uint32_t lad_best(uint32_t lane, std::span<const int32_t> ids, int* slot = nullptr) const {
        std::lock_guard<std::mutex> g(lad_mu_);
        return lane < lad_.size() ? lad_[lane].best(ids, slot) : 0u;
    }
    // run_chunks' end: the chunks that finished every stage join the record, and their copies count once every stage holds one
    void lad_commit(uint32_t lane, const int32_t* ids, std::span<const LanesChunk> ch, size_t done, const std::vector<int>& lsl) {
        std::lock_guard<std::mutex> g(lad_mu_);
        Q4eLaneLadder& l = lad_[lane];
        const uint32_t base = lad_base(lane);
        for (size_t k = 0; k < done && k < ch.size(); ++k) {
            const uint32_t p0 = ch[k].first, n = ch[k].second;
            if (!l.append(ids, p0, n)) break;    // (not contiguous: stop here, the slots so far stand)
            if (lsl[k] < 0) continue;
            bool all = true;
            for (uint32_t st = 0; st < b_.n_stages(); ++st) all = all && b_.lad[st][base + size_t(lsl[k])].depth == p0 + n;
            if (all) { l.set(lsl[k], p0 + n); ++lad_copies_; }
        }
        lad_admit_[lane] = uint32_t(l.rec.size());   // (the pipe may read the rest of this prompt)
    }
    void lad_turn(uint32_t lane, uint32_t Tp) {   // the lane is at the prompt boundary Tp (prompt_end, after its snapshot)
        if (!lad_step_ || lane >= lad_.size()) return;
        int slot;
        { std::lock_guard<std::mutex> g(lad_mu_); slot = lad_[lane].turn_slot(Tp); }
        if (slot < 0) return;
        if (b_.lad_take(lad_base(lane) + uint32_t(slot), Tp).empty()) {
            std::lock_guard<std::mutex> g(lad_mu_);
            lad_[lane].set(slot, Tp); ++lad_copies_;
        }
    }
    // A long conversation on the lane that the prompt does not extend: where it leaves, and the text on both sides, so the
    // log names the cause of a re-read (a changed early block, a rewritten tool result, another conversation).
    void diverge_note(uint32_t lane, const std::vector<int32_t>& ids) {
        std::vector<int32_t> rec;
        { std::lock_guard<std::mutex> g(lad_mu_); if (lane < lad_.size() && lad_[lane].rec.size() > snap_[lane].size()) rec = lad_[lane].rec; }
        const std::vector<int32_t>& had = rec.empty() ? snap_[lane] : rec;
        if (had.size() < 2048) return;
        const uint32_t L = dn_ladder_lcp(had, ids);
        auto text = [&](const std::vector<int32_t>& v, uint32_t at) {
            if (!diverge_text_) return std::string("(text off)");
            if (at >= v.size()) return std::string("(the end)");
            std::string t = tok_.decode(std::span<const int32_t>(v.data() + at, std::min<size_t>(24, v.size() - at)));
            for (char& c : t) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            if (t.size() > 110) t.resize(110);
            return t;
        };
        const uint32_t b0 = L > 12 ? L - 12 : 0;
        std::string before = diverge_text_ ? tok_.decode(std::span<const int32_t>(ids.data() + b0, L - b0)) : std::string();
        for (char& c : before) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        std::fprintf(stderr, "[q4e lanes] lane %u: the prompt (%zu tokens) leaves the lane's conversation (%zu tokens) at token %u (%.1f %% in)%s, "
                             "after \"%s\": the conversation went on \"%s\", the prompt goes on \"%s\" (IE_Q4E_DIVERGE_LOG=0 = no text)\n",
                     lane, ids.size(), had.size(), L, had.empty() ? 0.0 : 100.0 * L / double(had.size()),
                     uint64_t(L) * 20 < had.size() ? " -- another conversation took the lane, or this one's start changed" : "",
                     before.c_str(), text(had, L).c_str(), text(ids, L).c_str());
    }

    Q4eBundle& b_;
    const Tokenizer& tok_;
    uint32_t pf_chunk_;
    bool pipeline_;
    std::vector<std::vector<int32_t>> snap_;   // per lane: the tokens of its prompt-cache snapshot (empty = none)
    std::vector<const LanesVision*> vis_;      // 2026-10-23: per lane, the running request's images (null = text); the caller owns them
    bool rows_;
    CardPipe pipe_;
    int32_t stop_[3] = {-1, -1, -1};
    int32_t tool_[2] = {-1, -1};
    std::vector<int32_t*> pick_, recent_;
    std::vector<sycl::half*> kept_;
    std::vector<sycl::half*> lg_;          // [lane] where its last pipe step's logits are (card 1): B.logits() or a rows row
    int32_t* picks_dev_ = nullptr;         // [n_lanes] a group's picks (card 1; rows only)
    int32_t* picks_host_ = nullptr;        // [n_lanes] pinned host (rows only)
    std::vector<void*> dev_;
    // 2026-10-23: the head's rounds on the lanes (init_draft)
    uint32_t draft_V_ = 0;                 // rows a round (K + 1); 0 = off
    std::vector<sycl::half*> rl_;          // [lane] a round's logits [draft_V_, vocab] on card 1
    int32_t* dpicks_ = nullptr; int32_t* dpicks_host_ = nullptr;
    sycl::half* ss_scratch_ = nullptr; int32_t* ss_idx_ = nullptr; float* ss_p_ = nullptr; uint32_t* ss_n_ = nullptr;
    float ss_qtemp_ = 1.f, ss_qmin_ = 0.5f;
    std::vector<std::pair<uint32_t, uint32_t>> round_;   // [lane] the round in the pipe: (rows, pos0); (0, 0) = none
    std::vector<std::vector<uint32_t>> pend_;   // [stage][lane] a non-tail stage's verify commit still to apply (rows kept; 0 = none)
    std::mutex round_mu_;
    std::vector<HeadRec> hr_;              // [lane] the head's record
    std::vector<Guard> guard_;             // [lane]
    std::vector<std::vector<SpecDist>> qd_;   // [lane][k] the drafts' distributions of the round in flight
    std::vector<std::vector<int32_t>> rids_;  // [lane] the round's ids (its first input, then the drafts)
    std::vector<uint32_t> units_;          // [lane] steps and rounds that landed on card 1 (its thread)
};

// P4 B10 (docs/lanes/LANES_SERVE.md): the crown split at --parallel N > 1 -- the shared lanes module over the
// model's request lanes; the hooks are Q35mLanesModel (defined beside Engine::q35m_lanes_init).
struct Q35mLanes {
    std::unique_ptr<LanesModel> lanes;
    std::unique_ptr<LanesServe> serve;
    ~Q35mLanes() {
        if (serve) serve->shutdown();   // the pipe's stage threads and the serial worker end before the hooks go
        serve.reset();
        lanes.reset();
    }
};

// The GLM diagnostics that keep function-static state (Glm5NextModel::pipe_refusal's list): with one set, the two
// stages never run concurrently -- no pipelined prefill, no pipelined draft.
static bool glm5_serial_diagnostics() {
    for (const char* k : {"IE_QUEUE_PROFILING", "IE_G5_DUMP_WIDE", "IE_G5_DUMP_MOE", "IE_G5_NAN_PROBE", "IE_G5_TRACE_FIRST"})
        if (std::getenv(k)) return true;
    return false;
}
// The MTP pipelined draft at decode on two cards (Glm5Bundle::draft_step). ON by default since the 2026-10-19 serve
// gate (decode 10.9-11.5 -> 13.2-13.6 tok/s, prefill -4%; with IE_G5_CPU_MISS=0 greedy replies identical to plain
// decode, results/glm53-2026-10-19); IE_G5_PIPEDRAFT=0 turns it off.
static bool glm5_pipedraft_requested() {
    const char* v = std::getenv("IE_G5_PIPEDRAFT");
    return !(v && *v == '0') && !glm5_serial_diagnostics();
}

struct Glm5Bundle {
    Glm5NextConfig cfg;
    DeviceAllocator a1;
    Glm5NextModel A, B;
    bool split = false;
    uint32_t chunk = 0;            // the load's prefill chunk: each stage's workspaces hold this many rows
    std::vector<float> wide;       // stage handoff [chunk, hc, H]
    std::vector<float> wide_b;     // the pipelined prefill's second parity buffer
    // The prompt cache: one live conversation, all-or-nothing like Flash-Next's (the KDA state cannot be truncated).
    // Each stage's state at the stable conversation depth in pinned host memory, and the tokens it was taken over;
    // restored when the next prompt extends those tokens. The rows below it stay on the cards, so a sequence that
    // starts again at position 0 drops it (Engine::glm5_forward and the pipelined prefill's caller).
    Glm5NextModel::StateCopy snap_a, snap_b;
    std::vector<int32_t> snap_tokens;
    ~Glm5Bundle() {
        A.shutdown(); if (split) B.shutdown();
        snap_a.release(); snap_b.release();
        if (dr.hid_d) sycl::free(dr.hid_d, A.queue());
    }
    std::string fwd(const int32_t* ids, uint32_t n, uint32_t pos) {
        if (!split) return A.forward(ids, n, pos, nullptr);
        if (auto m=A.forward_range(ids,n,pos,nullptr,wide.data(),nullptr); !m.empty()) return m;
        dr.last_rows = n;
        return B.forward_range(ids,n,pos,wide.data(),nullptr,nullptr);
    }
    // MTP pipelined draft at decode (two cards, default on; IE_G5_PIPEDRAFT=0 off: ie-glm5next-run's --pipedraft,
    // docs/glm53/CAMPAIGN_2026-09-02.md G5', DECODE_HOST_WAITS_2026-09-10.md G6: 12.61 -> 14.5-14.9 tok/s at 16K,
    // greedy). The stages run serially per token, so card 0 idles while card 1 runs stage B. While B runs token t at
    // pos, card 0 drafts the next token with the MTP head (its kit on stage A) and runs A on the draft at pos + 1
    // behind a KDA snapshot. The next step takes that work when the token the ENGINE'S SAMPLER picked is the draft,
    // else restores A and runs it on the real token, so every token comes from the sampler over B's logits. With the
    // CPU expert leg off (IE_G5_CPU_MISS=0) the logits are the plain decode's bit for bit; with it on, the cache
    // admissions of a rejected draft and q*_A 0.5 move which experts take the CPU's Q8 path, a rounding difference
    // of the same kind as any other schedule change (README: q* routing differs between schedules).
    struct Draft {
        bool on = false;                  // the load carries the kit on stage A
        bool live = false;                // this request decodes through draft_step
        uint32_t last_rows = 0;           // rows of the last tail-stage forward: its last mean row is hidden(pos - 1)
        std::vector<float> wd[2];         // A's wide output [hc, H] by parity; wd[cur] feeds the next B
        uint32_t cur = 0;
        bool spec = false;                // A ran ahead on (tok, pos), past the committed stream
        int32_t tok = -1;
        uint32_t pos = 0;
        std::vector<float> hid[2];        // hidden(pos - 1) host rows, ping-pong by round
        uint32_t par = 0;
        float* hid_d = nullptr;           // the row on card 0, the MTP step's input
        std::vector<sycl::half> lg;       // the draft's logits, host
        uint64_t steps = 0, taken = 0;
    } dr;
    std::string draft_begin(uint32_t pos) {
        dr.live = false;
        const uint32_t H = cfg.hidden;
        if (!dr.on || !split) return "no MTP kit on stage A";
        if (!dr.last_rows) return "no tail-stage forward seeds the first draft";
        if (!dr.hid_d && !(dr.hid_d = sycl::malloc_device<float>(H, A.queue()))) return "draft row alloc failed";
        for (auto& h : dr.hid) h.resize(H);
        for (auto& w : dr.wd) w.resize(uint64_t(cfg.hc_count) * H);
        dr.lg.resize(cfg.vocab);
        B.queue().memcpy(dr.hid[0].data(), B.mean_rows() + uint64_t(dr.last_rows - 1) * H, uint64_t(H) * 4).wait();
        dr.par = 0; dr.cur = 0; dr.spec = false; dr.steps = dr.taken = 0;
        A.mtp_reset(pos);   // the head attends over this generation's positions only
        dr.live = true;
        return {};
    }
    // One decode step: token t at pos in, the tail's fp16 logits [vocab] in logits_host out.
    std::string draft_step(int32_t t, uint32_t pos, sycl::half* logits_host) {
        const uint32_t H = cfg.hidden, V = cfg.vocab;
        if (dr.spec && dr.tok == t && dr.pos == pos) ++dr.taken;
        else {
            if (dr.spec) if (auto e = A.restore_state(); !e.empty()) return "draft restore: " + e;
            if (auto e = A.forward_range(&t, 1, pos, nullptr, dr.wd[dr.cur].data(), nullptr); !e.empty()) return "stage A: " + e;
        }
        dr.spec = false;
        ++dr.steps;
        const uint32_t par = dr.par, nxt = dr.cur ^ 1;
        int32_t d = -1;
        std::future<std::string> fa = std::async(std::launch::async, [&, par, nxt]() -> std::string {
            sycl::queue& qa = A.queue();
            qa.memcpy(dr.hid_d, dr.hid[par].data(), uint64_t(H) * 4).wait();
            if (auto e = A.mtp_step(dr.hid_d, t, pos); !e.empty()) return "mtp: " + e;
            qa.memcpy(dr.lg.data(), A.logits(), uint64_t(V) * 2).wait();
            float mx = -1e30f;
            for (uint32_t v = 0; v < V; ++v) if (float(dr.lg[v]) > mx) { mx = float(dr.lg[v]); d = int32_t(v); }
            if (d < 0) return {};   // no finite draft logit: no speculative run (the next step runs A itself)
            if (auto e = A.snapshot_state(); !e.empty()) return e;
            return A.forward_range(&d, 1, pos + 1, nullptr, dr.wd[nxt].data(), nullptr);
        });
        std::string eb = B.forward_range(&t, 1, pos, dr.wd[dr.cur].data(), nullptr, nullptr);
        if (eb.empty()) {
            dr.last_rows = 1;
            B.queue().memcpy(logits_host, B.logits(), uint64_t(V) * 2);
            B.queue().memcpy(dr.hid[par ^ 1].data(), B.mean_rows(), uint64_t(H) * 4).wait();   // hidden(pos)
        }
        const std::string ea = fa.get();
        if (!eb.empty()) return "stage B: " + eb;
        if (!ea.empty()) return "draft: " + ea;
        dr.spec = d >= 0; dr.tok = d; dr.pos = pos + 1;
        dr.cur = nxt; dr.par ^= 1;
        return {};
    }
    // After the request's last step: A back on the committed stream (both stages at one depth).
    std::string draft_end() {
        dr.live = false;
        std::string m;
        if (dr.spec) m = A.restore_state();
        dr.spec = false;
        if (dr.steps)
            std::fprintf(stderr, "[glm5-draft] %llu steps, %llu drafts taken (%.1f%%)\n", (unsigned long long)dr.steps,
                         (unsigned long long)dr.taken, 100.0 * double(dr.taken) / double(dr.steps));
        return m;
    }
    // Chunk-PIPELINED prefill over the split (ie-glm5next-run's --prefill --pipeline, gated 2026-09-04: 32 greedy
    // tokens after an 8000-token prefill byte-identical to serial, 42.8 -> 75.8 tok/s): stage A runs chunk k+1 on
    // card 0 while stage B runs chunk k on card 1. Each stage sees its chunks in order, so its state is the serial
    // sequence's. A(k+1) writes wide[(k+1)&1] while B(k) reads wide[k&1]; A(k+2) starts only after B(k) returned.
    // The caller owns the pos == 0 reset. A failed range leaves the stages at different depths.
    std::string fwd_pipelined(const int32_t* ids, uint32_t count, uint32_t pos) {
        if (!split || count <= chunk) return "glm5next pipeline: not applicable";
        if (wide_b.size() < wide.size()) wide_b.resize(wide.size());
        float* wb[2] = {wide.data(), wide_b.data()};
        const uint32_t nck = (count + chunk - 1) / chunk;
        auto rows = [&](uint32_t k) { return std::min(chunk, count - k * chunk); };
        auto stage_a = [&](uint32_t k) {
            return A.forward_range(ids + uint64_t(k) * chunk, rows(k), pos + k * chunk, nullptr, wb[k & 1], nullptr);
        };
        std::future<std::string> fa = std::async(std::launch::async, stage_a, 0u);
        std::string err;
        for (uint32_t k = 0; k < nck; ++k) {
            if (auto e = fa.get(); !e.empty()) { err = "stage A: " + e; break; }
            if (k + 1 < nck) fa = std::async(std::launch::async, stage_a, k + 1);
            if (auto e = B.forward_range(ids + uint64_t(k) * chunk, rows(k), pos + k * chunk, wb[k & 1], nullptr, nullptr);
                !e.empty()) { err = "stage B: " + e; break; }
            dr.last_rows = rows(k);
        }
        if (fa.valid()) {
            const std::string e = fa.get();
            if (err.empty() && !e.empty()) err = "stage A: " + e;
        }
        return err;
    }
    uint32_t snap_depth() const { return snap_a.depth && (!split || snap_b.depth == snap_a.depth) ? snap_a.depth : 0; }
    void drop() { snap_tokens.clear(); snap_a.depth = 0; snap_b.depth = 0; }
    std::string snap() {
        drop();
        std::string m = A.state_save(snap_a);
        if (m.empty() && split) m = B.state_save(snap_b);
        if (m.empty() && split && snap_b.depth != snap_a.depth) m = "the stages are at different depths";
        if (!m.empty()) drop();
        return m;
    }
    std::string rest() {
        std::string m = A.state_restore(snap_a);
        if (m.empty() && split) m = B.state_restore(snap_b);
        return m;
    }
};

struct Ds4Bundle {
    DeepSeek4Config                     cfg{};
    DeepSeek4Model                      model;      // points into Engine::gguf_'s mmap
    std::unique_ptr<DeepSeek4Runtime>   rt;         // single card
    std::unique_ptr<DeepSeek4TpRuntime> tp;         // >1 card, driven in lockstep
    std::vector<float>                  logits;     // host fp32 [vocab], reused per step
    // Prompt cache (docs/deepseek4/72 Phase L3): N conversations' states in
    // PINNED HOST memory, one Ds4HostSnapshot per card, with the tokens each was
    // taken over.  Lookup = the deepest slot whose tokens are an exact prefix of
    // the request (all-or-nothing at that depth: a DS4 snapshot cannot be
    // truncated); insert = the slot this conversation already occupied (it grew
    // by a turn) or the least recently used one.  Declared after rt/tp so it is
    // destroyed first (its buffers are pinned on the runtimes' queues).
    struct Slot {
        std::vector<int32_t>         tokens;   // empty <=> no snapshot
        std::vector<Ds4HostSnapshot> cards;
        uint64_t                     stamp = 0;
    };
    std::vector<Slot> slots;
    uint64_t          slot_clock = 0;
};

// GPUs available to the deepseek4 runtimes, counted the way THEY index them:
// deepseek4.cpp builds its device list from LEVEL-ZERO GPUs only and
// Ds4Options::device_ordinal is an index into that list. count_matching_gpus()
// cannot stand in — it walks every backend, so each B70 is seen twice (once
// level_zero, once opencl) and it answers 4 on a two-card box. The name filter
// then drops the iGPU, which shares that list. $IE_GPU_FILTER overrides it, and
// $DS4_GPU / $DS4_TP_GPUS override the ordinals themselves.
static uint32_t ds4_count_gpus() {
    std::string_view filter = kGpuNameFilter;
    if (const char* f = std::getenv("IE_GPU_FILTER"); f && *f) filter = f;
    uint32_t n = 0;
    for (const auto& d : sycl::device::get_devices()) {
        if (!d.is_gpu() || d.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        if (filter.empty() ||
            d.get_info<sycl::info::device::name>().find(filter) != std::string::npos) ++n;
    }
    return n;
}

size_t utf8_complete_prefix_len(std::string_view s) {
    if (s.empty()) return 0;
    size_t i = s.size();
    size_t cont = 0;
    while (i > 0 && cont < 3 && (uint8_t(s[i - 1]) & 0xC0u) == 0x80u) { --i; ++cont; }
    if (i == 0) return 0;
    const uint8_t lead = uint8_t(s[i - 1]);
    size_t need = (lead & 0x80u) == 0 ? 1 : (lead & 0xE0u) == 0xC0u ? 2
                : (lead & 0xF0u) == 0xE0u ? 3 : (lead & 0xF8u) == 0xF0u ? 4 : 1;
    return (cont + 1 >= need) ? i - 1 + need : i - 1;
}

std::unique_ptr<Engine> Engine::load(const std::string& gguf_path,
                                     const EngineOptions& opts_in,
                                     std::string& err) {
    if (opts_in.max_ctx < 9 || (opts_in.slot_ctx && opts_in.slot_ctx < 9)) {
        err = "context and nonzero slot context must be at least 9 tokens";
        return nullptr;
    }
    if (opts_in.parallel > kMaxParallel && !(inkling2_dir(gguf_path) && opts_in.parallel <= kMaxParallelInkling2)) {
        err = "parallel " + std::to_string(opts_in.parallel) + " exceeds the engine's " + std::to_string(kMaxParallel);
        return nullptr;
    }
    auto e = std::unique_ptr<Engine>(new Engine());
    EngineOptions opts = opts_in;   // mutable working copy (the planner resolves n_gpus)
    e->opts_ = opts;
    e->model_path_ = gguf_path;
    if (ds41_dir(gguf_path)) {                       // DeepSeek-V4.1-Flash: a safetensors directory, its own runtime
        if (auto m = e->ds41_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (mimo26_dir(gguf_path)) {                     // MiMo-V2.6: a safetensors directory, its own runtime
        if (auto m = e->mimo26_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (hy4flash_dir(gguf_path)) {                   // Hy4-flash: the engine's directory (8-bit pack), its own runtime
        if (auto m = e->hy4flash_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (ling32_dir(gguf_path)) {                     // Ling-3.2-air: an FP8 safetensors directory, its own runtime (one card or two), text only
        if (auto m = e->ling32_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (inkling2_dir(gguf_path)) {                   // Inkling 2 Mini: a safetensors directory, its own one-card runtime
        if (auto m = e->inkling2_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (xing4_gguf(gguf_path)) {                     // Xing4: its own runtime on request lanes
        if (auto m = e->xing4_load(gguf_path); !m.empty()) { err = m; return nullptr; }
        return e;
    }
    if (auto m = e->gguf_.open(gguf_path); !m.empty())   { err = "gguf: " + m;  return nullptr; }

    // Arch dispatch (detected BEFORE the allocator so the qwen4exp 2-GPU
    // P2P path can join a shared context): qwen35moe → crown QwenModel path
    // (behavior unchanged), qwen3 → DenseModel (every layer full-attention;
    // no DeltaNetState).
    e->arch_ = detect_arch(e->gguf_);
    if (!server_supports_arch(e->arch_)) {
        const auto* a = e->gguf_.find_kv("general.architecture");
        err = "unsupported architecture: " +
              (a ? std::string(a->as_string()) : std::string("<missing>"));
        return nullptr;
    }
    if (e->arch_ == ModelArch::kLaguna) {            // Laguna-S-2.1: its own runtime, one card or two (src/engine/laguna_engine.cpp)
        if (auto m = e->laguna_load(); !m.empty()) { err = m; return nullptr; }
        e->prompt_cache_on_ = e->opts_.prompt_cache; // it keeps the live conversation's prefix
        return e;
    }
    if (e->arch_ == ModelArch::kRaon1) {             // Raon-1 mini: its own one-card runtime, text only (src/engine/raon1_engine.cpp)
        if (auto m = e->raon1_load(); !m.empty()) { err = m; return nullptr; }
        e->prompt_cache_on_ = e->opts_.prompt_cache; // it keeps the live conversation's prefix
        return e;
    }
    if (e->arch_ == ModelArch::kInkling) {           // Inkling-Small: its own runtime, one card or two (src/engine/inkling_engine.cpp)
        if (auto m = e->inkling_load(); !m.empty()) { err = m; return nullptr; }
        e->prompt_cache_on_ = e->opts_.prompt_cache;
        return e;
    }
    // IE_P2P=1 + qwen4exp: both stage allocators join ONE shared context
    // with peer access — the A->B wide handoff then PUSHES device-to-device
    // (bit-eq certified by ie-qwen4exp-run2's gate) instead of bouncing
    // through host. The sycl handles are refcounted, so the queues keep the
    // shared context alive; no storage needed here.
    std::vector<sycl::device> q4e_p2p_gpus;
    std::unique_ptr<sycl::context> q4e_p2p_ctx;
    const bool q4e_p2p = e->arch_ == ModelArch::kQwen4Exp &&
                         std::getenv("IE_P2P") != nullptr &&
                         gpu_p2p_shared_context("B70", q4e_p2p_gpus, q4e_p2p_ctx);
    if (q4e_p2p) {
        if (auto m = e->alloc_.init_with(*q4e_p2p_ctx, q4e_p2p_gpus[0]); !m.empty()) {
            err = "alloc: " + m; return nullptr;
        }
    } else if (auto m = e->alloc_.init(); !m.empty())   { err = "alloc: " + m; return nullptr; }
    e->tp_logits_host_.bind(e->alloc_.queue().get_context());   // pinned logits staging

    // VRAM-aware placement: when n_gpus==0 (auto, the CLI default) sense per-card
    // VRAM and pick single vs multi-GPU; an explicit --gpus N is respected. Only
    // arches with a working >1-GPU path may be split (gemma4/qwen3moe/crown are
    // single-GPU today). Resolves opts.n_gpus to a concrete >=1 for the branches.
    if (e->arch_ == ModelArch::kGlm5Next) {
        if (e->alloc_.device().get_backend() != sycl::backend::ext_oneapi_level_zero) {
            err="glm5next requires Level Zero devices; set ONEAPI_DEVICE_SELECTOR=level_zero:gpu"; return nullptr;
        }
        const uint32_t avail = ds4_count_gpus();
        if (!avail || opts.n_gpus > std::min(avail,2u)) {
            err = "glm5next requires one or two available physical Level Zero GPUs"; return nullptr;
        }
        if (!opts.n_gpus) opts.n_gpus = std::min(avail,2u);
        e->opts_.n_gpus = opts.n_gpus;
        if (opts.int8_kv || opts.spec || !opts.spec_draft.empty() || !opts.spec_head.empty()) {
            err = "glm5next server does not support int8 KV or speculative decoding"; return nullptr;
        }
        // These research switches add unbudgeted allocations or require a
        // different executor. Refuse them rather than inherit runner state.
        for (const char* key : {"IE_G5_MTP","IE_G5_EP_DECODE","IE_G5_PP_STREAM","IE_G5_ECACHE_PAD"}) {
            const char* v=std::getenv(key);
            // (the two-card MTP pipelined draft sets IE_G5_MTP itself and budgets the kit)
            if (v && !(glm5_pipedraft_requested() && opts.n_gpus==2 && std::string_view(key)=="IE_G5_MTP")) {
                err=std::string("glm5next server does not support ")+key+"; unset it before serving"; return nullptr;
            }
        }
        std::fprintf(stderr,"[mem-plan] glm5next: %u physical GPU(s); host expert streaming, per-stage resident/context/cache guard\n", opts.n_gpus);
    } else if (e->arch_ == ModelArch::kQwen4Exp) {
        // Flash-Next plans its own placement (per-card dense halves + VRAM
        // expert caches sized adaptively inside init_runtime); the generic
        // planner would sum all 103 GiB against per-card VRAM and refuse.
        // 2026-11-02: --gpus N up to the discrete cards present (the N-stage layer split: A -> the middle stages -> B); the
        // auto pick stays at two cards. IE_Q4E_LOGICAL_CARDS=k (a TEST switch, deepseek41_cards.hpp's idea) runs each card
        // as k stages, so a 4-stage chain is proven byte-identical on two cards before a 4-card box runs it.
        const uint32_t avail = std::max<uint32_t>(1u, ds4_count_gpus());
        if (opts.n_gpus == 0) opts.n_gpus = std::min(avail, 2u);
        if (opts.n_gpus > avail) {
            err = "qwen4exp: --gpus " + std::to_string(opts.n_gpus) + " but " + std::to_string(avail) +
                  " discrete GPU(s) match the filter (IE_GPU_FILTER, default B70)";
            return nullptr;
        }
        opts.n_gpus     = std::max<uint32_t>(1u, opts.n_gpus);
        e->opts_.n_gpus = opts.n_gpus;
        std::fprintf(stderr, "[mem-plan] qwen4exp: engine planner bypassed (routed experts "
                             "stream through per-card VRAM caches); %u of %u GPU(s)\n",
                     opts.n_gpus, avail);
    } else if (e->arch_ == ModelArch::kDeepSeek4) {
        // The generic planner CANNOT plan this arch and would refuse every load:
        // it sums every GGUF tensor (151 GB for UD-Q8_K_XL) against per-card
        // VRAM, but deepseek4 is designed to hold only the always-resident set
        // plus a routed-expert slot cache in VRAM and STREAM the rest out of a
        // pinned host arena. Its own planner (ds4_plan_residency_tp, run inside
        // DeepSeek4Runtime::load) does the real per-card arithmetic and refuses
        // an over-cap plan by name. So: resolve the card count here and let the
        // arch's own planner own the fit decision.
        const uint32_t avail = std::max<uint32_t>(1u, ds4_count_gpus());
        if (opts.n_gpus == 0) opts.n_gpus = avail;               // auto → every card
        opts.n_gpus     = std::min(std::max<uint32_t>(1u, opts.n_gpus), avail);
        e->opts_.n_gpus = opts.n_gpus;
        std::fprintf(stderr, "[mem-plan] deepseek4: engine planner bypassed (routed experts "
                             "stream from pinned host RAM); %u of %u GPU(s)\n",
                     opts.n_gpus, avail);
    } else {
        const bool mgpu = arch_can_multigpu(e->arch_);
        PlacementPlan plan = plan_placement(e->gguf_, e->arch_, opts.n_gpus,
                                            opts.max_ctx, opts.int8_kv, mgpu,
                                            e->alloc_.device());
        std::fprintf(stderr, "[mem-plan] %s\n", plan.note.c_str());
        opts.n_gpus     = plan.n_gpus;
        e->opts_.n_gpus = plan.n_gpus;
        // Hard gate: when the planner is confident the footprint won't fit even
        // after splitting (and the user neither forced --gpus nor set the
        // override), refuse here with an actionable message instead of crashing
        // deep in an OOM during weight upload. IE_ALLOW_OOM=1 attempts anyway.
        if (should_block_oom(plan, std::getenv("IE_ALLOW_OOM") != nullptr)) {
            const uint64_t need = plan.weights_bytes + plan.kv_bytes + plan.ws_bytes;
            err = "won't fit in VRAM: needs ~" + human_gb(need) + " but have " +
                  human_gb(plan.per_card_bytes) + "/card x " +
                  std::to_string(plan.avail_gpus) + " GPU(s). Options: use a smaller "
                  "quant, add --gpus N (if the arch splits), or lower --ctx. "
                  "Set IE_ALLOW_OOM=1 to attempt anyway.";
            return nullptr;
        }
    }
    uint32_t vocab = 0;
    if (is_dense_arch(e->arch_)) {
        // Reads <arch>.* for the actual arch ("qwen3" or "qwen2" — both ride this
        // dense path; the forward gates QK-norm vs attention-bias on presence).
        if (auto m = read_dense_config_auto(e->gguf_, e->dcfg_); !m.empty()) { err = "config: " + m; return nullptr; }
        // 2026-10-28 (serving campaign P1, docs/research/2026-10-28-nanbeige43-serving-campaign.md): ONE card takes the
        // fleet class too -- DenseModelTP on a one-card fleet, no reduction (the 27B's B58 rule: "one card takes the split
        // model") -- so the prompt cache, and the lookup drafts and the request lanes after it, are built once for one
        // and two cards. The previous one-card path (DenseModel + Engine::kv_) stays for --int8-kv (the fleet class has
        // fp16 KV only), for a file the fleet class does not load (Q8_0 / Q5_K projections: the F16 expansion is
        // DenseModel's; dense_fleet_rules.hpp) and under IE_DENSE_ONE_CARD_FLEET=0.
        const bool one_card_fleet = opts.n_gpus <= 1 && !opts.int8_kv &&
                                    dense_fleet_loads(e->gguf_, e->dcfg_.n_layers, e->arch_ == ModelArch::kLlama3,
                                                      e->dcfg_.n_q_heads * e->dcfg_.head_dim, e->dcfg_.ffn) &&
                                    !(std::getenv("IE_DENSE_ONE_CARD_FLEET") && *std::getenv("IE_DENSE_ONE_CARD_FLEET") == '0');
        if (opts.n_gpus > 1 || one_card_fleet) {
            // Tensor-parallel across n_gpus cards (every layer split, two host-bounce all-reduces a layer), or the same
            // class on one card. The single-GPU dense_/kv_ are NOT loaded. int8 KV is unsupported here (fp16 only).
            const uint32_t ndev = opts.n_gpus > 1 ? opts.n_gpus : 1u;
            if (auto m = e->fleet_.init(ndev); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (ndev > 1 && e->fleet_.size() < 2) { err = "tensor-parallel needs >=2 GPUs (have " +
                                                          std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            if (one_card_fleet)
                std::fprintf(stderr, "[dense] one card: the fleet class on one card (the prompt cache's path; "
                                     "IE_DENSE_ONE_CARD_FLEET=0 = the previous one-card path)\n");
            if (auto m = e->tp_model_.load(e->fleet_, e->gguf_, e->dcfg_, opts.max_ctx); !m.empty())
                { err = "tp model: " + m; return nullptr; }
            e->tp_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(e->dcfg_.vocab);
            // The workspace now: the prompt cache's room below is measured after it, and the first request allocates nothing
            if (auto m = e->tp_model_.ensure_workspace(std::max<uint32_t>(opts.prefill_chunk, 1u)); !m.empty())
                { err = "tp workspace: " + m; return nullptr; }
            {   // request lanes (IE_DENSE_LANES=1, off by default). A refusal keeps one request at a time; a failed allocation does too.
                const char* dl = std::getenv("IE_DENSE_LANES");
                DenseLanesAsk ask;
                ask.asked = dl && *dl == '1';
                ask.one_card = one_card_fleet;
                ask.spec = opts.spec;
                ask.parallel = opts.parallel;
                ask.max_lanes = DenseModelTP::kRowsMax;
                if (dense_lanes_wanted(ask)) {
                    std::string why = dense_lanes_refusal(ask);
                    if (why.empty()) why = e->tp_model_.init_lanes(opts.parallel, opts.slot_ctx, uint64_t(1) << 30);
                    if (why.empty()) e->lane_ctx_ = e->tp_model_.lane_ctx(1);
                    else std::fprintf(stderr, "[dense lanes] OFF, one request at a time: %s\n", why.c_str());
                }
            }
            // The prompt cache: the fleet cache on the per-card KV (the 27B split's rules: P4 B45 for the prefix bound, B60
            // for the room). Every turn re-prefilled the whole conversation before this.
            if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
                FleetPrefixCacheConfig pcfg;
                pcfg.max_prefix_len = opts.max_ctx;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_ENTRIES"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_entries = v;
                if (auto m = e->fleet_cache_.init(e->tp_model_, pcfg); !m.empty()) {
                    err = "dense prompt-cache: " + m; return nullptr;
                }
                e->prompt_cache_on_ = true;
                e->q_prompt_cache_room(e->tp_model_, "dense");
            }
        } else {
            if (auto m = e->dense_.load(e->alloc_, e->gguf_, e->dcfg_); !m.empty())  { err = "model: " + m;  return nullptr; }
            KvCacheConfig kvcfg{};
            kvcfg.n_layers_full = e->dcfg_.n_layers;     // all layers full-attention
            kvcfg.n_kv_heads    = e->dcfg_.n_kv_heads;
            kvcfg.max_ctx       = opts.max_ctx;
            kvcfg.head_dim      = e->dcfg_.head_dim;
            kvcfg.use_int8      = opts.int8_kv;
            if (auto m = e->kv_.init(e->alloc_, kvcfg); !m.empty()) { err = "kv: " + m; return nullptr; }
            // dn_ deliberately NOT inited — dense arch has no linear-attn layers;
            // DeltaNetState::reset() on the uninited state is a safe no-op.
            if (auto m = e->dense_.ensure_workspace(opts.prefill_chunk); !m.empty()) { err = "ws: " + m; return nullptr; }
            if (auto m = e->dense_.ensure_attn_partials(opts.max_ctx); !m.empty())  { err = "partials: " + m; return nullptr; }
        }
        vocab = e->dcfg_.vocab;
    } else if (e->arch_ == ModelArch::kQwen35Dense) {
        // qwen35 dense-hybrid (Qwen3.6-27B): gated-DeltaNet linear layers +
        // gated full-attn every full_attn_interval-th layer + dense SwiGLU.
        // Hybrid caches like the crown: KV holds the full-attn layers, the
        // DeltaNet state holds the linear ones.
        Qwen35Config qcfg;
        if (auto m = read_qwen35_config(e->gguf_, qcfg); !m.empty()) { err = "config: " + m; return nullptr; }
        // Q8_0-packed path (Qwen35SplitModel). --gpus>1 → layer-split across cards;
        // --gpus 1 + IE_QWEN35_Q8=1 → SINGLE-GPU Q8 (fits ~28.6 GB on one 32 GB card,
        // no cross-card serial tax → faster decode + big context since the 27B's KV
        // is tiny). The plain --gpus 1 default stays on the F16 Qwen35DenseModel (for
        // non-Q8 27B GGUFs that would otherwise need this packing).
        // TENSOR-PARALLEL path: IE_QWEN35_TP=1 + --gpus>1 → both cards on the same
        // token (Megatron). Mutually exclusive with the layer-split Q8 path below.
        // 2026-11-21: IE_QWEN35_TP=1 = the split model's own tensor parallel (Qwen35SplitModel::set_tensor_parallel: every
        // layer on both cards, half of each projection a card, the lanes / prompt cache / MTP rounds kept). The older
        // FFN-only Qwen35TpModel (replicated attention + DeltaNet, no lanes, no cache) stays behind IE_QWEN35_TP=legacy.
        const char* q35_tp_env = std::getenv("IE_QWEN35_TP");
        const bool use_tp = opts.n_gpus > 1 && q35_tp_env && std::string_view(q35_tp_env) == "legacy";
        bool split_tp = opts.n_gpus == 2 && q35_tp_env && *q35_tp_env == '1';
        // P4 B58: ONE card takes the split model too (one stage) when the file is one it packs natively (Q8_0 / Q6_K /
        // Q5_K / Q4_K, the last since 2026-10-20's c32 Q4_K): its prefill and decode kernels, prompt cache, --spec with
        // lookup drafts and restart points are the two-card path's. Measured 2026-10-05 (Q6_K, one B70, 2.4K / 10.7K-token
        // prompts): prefill 190 / 173 -> 818 / 827 tok/s, decode 13.1 / 12.5 -> 21.9 / 20.2. IE_QWEN35_ONE_CARD_SPLIT=0
        // keeps the F16 Qwen35DenseModel; other files stay on it.
        const bool one_card_split = [&] {
            if (opts.n_gpus > 1) return false;
            if (const char* v = std::getenv("IE_QWEN35_ONE_CARD_SPLIT"); v && *v == '0') return false;
            const auto* t = e->gguf_.find_tensor("blk.0.ffn_up.weight");
            return t && (t->dtype == DType::kQ8_0 || t->dtype == DType::kQ6_K || t->dtype == DType::kQ5_K ||
                         t->dtype == DType::kQ4_K);
        }();
        const bool use_split = !use_tp && (opts.n_gpus > 1 || std::getenv("IE_QWEN35_Q8") || one_card_split);
        if (one_card_split) std::fprintf(stderr, "[qwen35] one card: the split model's kernels on one stage (IE_QWEN35_ONE_CARD_SPLIT=0 = the previous one-card path)\n");
        if (use_tp) {
            // P2P transfers are OFF everywhere (2026-08-16): on this client bridge
            // peer READS return garbage (standalone test: 100% corrupt) and peer
            // writes proved unreliable under load — the 2026-08-15 "TP 20.8" was
            // measured on corrupted output and is retracted. Host-staged TP is the
            // real path: 19.11 plain / 22.70 with --spec (correct text, tau~2).
            // The P2P machinery stays behind enable_p2p_transfers for future
            // hardware; IE_NO_P2P=1 remains the global kill switch.
            // P4 B52: IE_QWEN35_TP_P2P=1 re-enables the push-only peer all-reduce for a re-test (the August verdict
            // predates the RAM fix of 2026-09-01 and the P2P soak of 2026-08-27).
            const bool tp_p2p = std::getenv("IE_QWEN35_TP_P2P") != nullptr;
            if (auto m = e->fleet_.init(opts.n_gpus, "B70", /*enable_p2p_transfers=*/tp_p2p); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (e->fleet_.size() < 2) { err = "tensor-parallel needs >=2 GPUs (have " +
                                              std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            if (auto m = e->qwen35_tp_model_.load(e->fleet_, e->gguf_, qcfg, opts.max_ctx); !m.empty())
                { err = "tp model: " + m; return nullptr; }
            e->qwen35_tp_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(qcfg.dense.vocab);
            if (opts.spec) {
                if (auto m = e->qwen35_tp_model_.load_mtp_head(e->gguf_, opts.max_ctx);
                    !m.empty())
                    std::fprintf(stderr,
                        "[spec] TP MTP head load failed (continuing without): %s\n",
                        m.c_str());
                else
                    e->spec_ = true;
            }
            vocab = qcfg.dense.vocab;
        } else if (use_split) {
            const uint32_t ndev = opts.n_gpus > 1 ? opts.n_gpus : 1;
            // tensor parallel: one shared context with peer access (the card-to-card sums are pushes); without it the load
            // goes on as the layer split, with a warning
            if (auto m = e->fleet_.init(ndev, "B70", /*enable_p2p_transfers=*/split_tp, /*shared_ctx=*/split_tp); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (ndev > 1 && e->fleet_.size() < 2) { err = "layer-split needs >=2 GPUs (have " +
                                              std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            if (split_tp && (!e->fleet_.p2p() || !e->fleet_.shared_ctx())) {
                std::fprintf(stderr, "[qwen35split] WARNING: IE_QWEN35_TP=1 needs peer access between the two cards (P2P %s, shared "
                                     "context %s) -- loading the layer split instead\n", e->fleet_.p2p() ? "on" : "off",
                             e->fleet_.shared_ctx() ? "yes" : "no");
                split_tp = false;
                if (auto m = e->fleet_.init(ndev, "B70", false, /*shared_ctx=*/false); !m.empty()) { err = "fleet: " + m; return nullptr; }
            }
            const uint32_t n_tx = qcfg.n_transformer_layers();
            LayerPlan plan = LayerPlan::contiguous(n_tx, ndev);
            // tensor parallel: every layer on both cards; the embedding on card 0 and the head (with the MTP head and the logits
            // buffers, ~2 GiB) on card 1, as in the layer split (2026-11-28: with both on card 0 it had 6.4 GiB free against
            // card 1's 12.1, and the lanes are limited by the fuller card)
            (void)split_tp;
            e->qwen35_split_model_.set_tensor_parallel(split_tp);
            if (auto m = e->qwen35_split_model_.load(e->fleet_, plan, e->gguf_, qcfg, opts.max_ctx, opts.int8_kv); !m.empty())
                { err = "model: " + m; return nullptr; }
            e->qwen35_split_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(qcfg.dense.vocab);
            // --int8-kv coexists with the prompt cache: copy_prefix_from snapshots the
            // int8 shadow + scales and regenerates fp16 on restore (int8 KV snapshot).
            if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
                FleetPrefixCacheConfig pcfg;
                pcfg.max_prefix_len = opts.max_ctx;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
                // Entry cap (IE_PROMPT_CACHE_MAX_ENTRIES). The cache's bytes are bounded by
                // what the cards have free (q_prompt_cache_room, P4 B60), not by a count
                // of full contexts.
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_ENTRIES"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_entries = v;
                e->split_cache_cfg_ = pcfg;
                if (auto m = e->fleet_cache_.init(e->qwen35_split_model_, pcfg); !m.empty()) {
                    err = "27B-split prompt-cache: " + m; return nullptr;
                }
                e->prompt_cache_on_ = true;
            }
            // --spec on the split: NextN/MTP head onto head_dev (+~0.6 GB there).
            if (opts.spec) {
                if (auto m = e->qwen35_split_model_.load_mtp_head(e->gguf_, opts.max_ctx); !m.empty())
                    std::fprintf(stderr,
                        "[spec] split MTP head load failed (continuing without): %s\n",
                        m.c_str());
                else
                    e->spec_ = true;
            }
            // P4 B18: --parallel N > 1 = N request lanes served by the shared lanes module (lane 0 = the live state at --ctx,
            // lanes 1..N-1 at --slot-ctx, 0 = 65,536; Engine::q27_lanes_init after the tokenizer). IE_QWEN35_LANES=0 keeps the
            // joint-step path (slot banks + BatchStepper). 2026-10-21: with --spec too -- the lanes run MTP draft rounds
            // (q27_lanes_init); before, --spec took the joint-step path. (--int8-kv with --parallel > 1 is refused at the CLI;
            // init_lanes refuses it too.)
            const bool q27_lanes_on = [] { const char* v = std::getenv("IE_QWEN35_LANES"); return !(v && *v == '0'); }();
            // P4 B60: no --parallel = ONE request lane on the 27B (as it has been in practice); --parallel N sets the count
            const bool q27_auto = false;
            const bool q27_lanes = (opts.parallel > 1 && q27_lanes_on) || q27_auto;
            if (opts.parallel > 1 && !q27_lanes)
                std::fprintf(stderr, "[qwen35split] --parallel %u: the joint-step path (IE_QWEN35_LANES=0)\n", opts.parallel);
            // The shared-prefix split + snapshot at --parallel 1 AND on the lanes, ON by default like the crown and Flash-Next
            // (P4 B25: the cut sits on the prefill piece grid, q27_share_cut, so --parallel 1's bytes are the cache-off path's;
            // release gate F1 failed a2046bf's unaligned cut). IE_QWEN35_SHARED_PREFIX=0: --parallel 1's prefill as before B18,
            // and the lanes match it.
            e->q27_share_ = [] { const char* v = std::getenv("IE_QWEN35_SHARED_PREFIX"); return !(v && *v == '0'); }();
            // P4 B45: --mmproj loads the vision tower NOW (CPU weights; its mm.2 width must be 5120) so the budget below
            // counts it on the head card (card 1 of the two-card plan; card 0 of a one-card IE_QWEN35_Q8 plan), where it
            // is uploaded once the check passes. Without the flag the first image loads it (IE_MMPROJ or mmproj-F16.gguf
            // beside the model), as Flash-Next does.
            uint64_t vis_bytes = 0;
            if (!opts.mmproj.empty()) {
                if (auto m = e->qvis_load_tower(); !m.empty()) { err = m; return nullptr; }
                vis_bytes = e->qvis_tower_->gpu_weight_bytes() + e->qvis_tower_->gpu_scratch_bytes(kVisMaxPatches);
            }
            // P4 B60 (2026-10-05): there is NO load-time memory rule here any more. The block that stood here priced a "worst
            // case" (weights + context + banks + the prompt cache at max_entries full-depth snapshots) and refused or shrank
            // the load from it. A load is tried as asked: what the user sets is what is allocated, and an allocation the card
            // cannot make fails as itself. The prompt cache gets what the cards really have left, measured after everything
            // else is allocated (q_prompt_cache_room below).
            // P4 B45: the tower onto the head card before the lanes, so their free-VRAM measure sees it.
            if (vis_bytes) { if (auto m = e->qvis_upload_tower(); !m.empty()) { err = m; return nullptr; } }
            // --parallel>1: allocate the per-slot decode banks and spawn the
            // joint-step scheduler (Phase 2b). Bank alloc failure is a clean
            // load-time refusal — shrink --slot-ctx or --parallel to fit.
            // P4 B14: --parallel <= kMaxParallel (Engine::load) is what forward_slots batches, so every slot fits one step
            static_assert(kMaxParallel <= Qwen35SplitModel::kMaxSlots, "--parallel above the 27B split path's batched-step cap");
            if (q27_lanes) {
                constexpr uint64_t kReserve = 1536ull << 20;   // per card, left free after the lanes (the crown's pick, not measured)
                const uint32_t pf = q27_prefill_chunk(opts.max_ctx, std::getenv("IE_QWEN35_PREFILL_CHUNK"));
                const uint32_t lane_ctx = q27_lane_ctx(opts.slot_ctx, opts.max_ctx);
                if (auto m = e->qwen35_split_model_.init_lanes(opts.parallel, lane_ctx, pf, kReserve, nullptr);
                    !m.empty()) {
                    err = "qwen35 split --parallel " + (q27_auto ? std::string("auto") : std::to_string(opts.parallel)) + ": " + m +
                          " (IE_QWEN35_LANES=0 serves them through the joint-step path)";
                    return nullptr;
                }
                e->lane_ctx_ = e->qwen35_split_model_.n_lanes() > 1 ? lane_ctx : 0u;   // P4 B38
            } else if (opts.parallel == kLanesAuto) {   // P4 B30: no lanes on this load
                opts.parallel = e->opts_.parallel = 1;
                std::fprintf(stderr, "%s\n", lanes_auto_line("qwen35", 1, 0, "the 27B's default").c_str());
            } else if (opts.parallel > 1) {
                uint32_t sctx = opts.slot_ctx ? opts.slot_ctx : 65536u;
                sctx = std::min<uint32_t>(sctx, opts.max_ctx);
                if (auto m = e->qwen35_split_model_.alloc_slot_banks(opts.parallel, sctx);
                    !m.empty()) {
                    err = "slot banks (--parallel " + std::to_string(opts.parallel) +
                          ", slot-ctx " + std::to_string(sctx) + "): " + m;
                    return nullptr;
                }
                std::fprintf(stderr,
                    "[batch] %u decode slot banks @ ctx %u (joint-step scheduler on)\n",
                    opts.parallel, sctx);
                e->stepper_spawn_();
            }
            e->q_prompt_cache_room(e->qwen35_split_model_, "qwen35");
            vocab = qcfg.dense.vocab;
        } else {
        if (auto m = e->qwen35_.load(e->alloc_, e->gguf_, qcfg); !m.empty()) { err = "model: " + m; return nullptr; }
        const uint32_t n_tx   = qcfg.n_transformer_layers();          // 64 (skips NextN)
        const uint32_t L_full = n_tx / qcfg.full_attn_interval;       // 16
        const uint32_t L_lin  = n_tx - L_full;                        // 48
        {
            KvCacheConfig kvcfg{};
            kvcfg.n_layers_full = L_full;
            kvcfg.n_kv_heads    = qcfg.dense.n_kv_heads;
            kvcfg.max_ctx       = opts.max_ctx;
            kvcfg.head_dim      = qcfg.dense.head_dim;
            kvcfg.use_int8      = opts.int8_kv;
            if (auto m = e->kv_.init(e->alloc_, kvcfg); !m.empty()) { err = "kv: " + m; return nullptr; }
        }
        // conv_channels computed DIRECTLY (R1: never ssm_inner*2 for this arch).
        const uint32_t conv_ch = qcfg.ssm_inner + 2u * qcfg.ssm_n_k_heads * qcfg.ssm_state;  // 10240
        if (auto m = e->dn_.init(e->alloc_, DeltaNetStateConfig{
                L_lin, qcfg.ssm_n_v_heads, qcfg.ssm_state, qcfg.ssm_state,
                conv_ch, qcfg.ssm_conv_kernel}); !m.empty()) {
            err = "dn: " + m; return nullptr;
        }
        if (auto m = e->qwen35_.ensure_workspace(opts.prefill_chunk); !m.empty()) { err = "ws: " + m; return nullptr; }
        if (auto m = e->qwen35_.ensure_attn_partials(opts.max_ctx); !m.empty())  { err = "partials: " + m; return nullptr; }
        // MTP self-speculative decode (single-GPU kQwen35Dense, --spec). Loads the
        // native MTP/NextN head (~0.6 GB) only when requested → default memory
        // unchanged. Greedy-only; generate() falls back to plain decode otherwise.
        if (opts.spec) {
            if (auto m = e->qwen35_.load_mtp_head(e->gguf_, opts.max_ctx); !m.empty()) {
                err = "mtp head: " + m; return nullptr;
            }
            e->spec_ = true;
        }
        // dspark separate-draft speculative decode (single-GPU kQwen35Dense,
        // --spec-draft <dspark.gguf>). Loads a target-conditioned DsparkDrafter
        // (mirrors the gemma4 --spec-head precedent) and tells the target which
        // layer outputs to export as conditioning taps. Greedy-only; generate()
        // falls back to plain decode for temperature > 0. Mutually independent of
        // --spec (native MTP): --spec-draft takes precedence in generate().
        if (!opts.spec_draft.empty()) {
            GgufReader draft_g;
            if (auto m = draft_g.open(opts.spec_draft); !m.empty()) {
                err = "spec-draft gguf: " + m; return nullptr;
            }
            e->dspark_drafter_ = std::make_unique<DsparkDrafter>();
            // Cumulative context can reach the full sequence length (recompute-all
            // M1 drafter), so size the drafter scratch for max_ctx rows.
            if (auto m = e->dspark_drafter_->load(e->alloc_, draft_g, opts.max_ctx);
                !m.empty()) { err = "dspark drafter: " + m; return nullptr; }
            if (e->dspark_drafter_->vocab != qcfg.dense.vocab) {
                err = "spec-draft: drafter/target vocab mismatch"; return nullptr;
            }
            if (e->dspark_drafter_->H != qcfg.dense.hidden) {
                err = "spec-draft: drafter/target hidden-size mismatch"; return nullptr;
            }
            e->qwen35_.set_tap_layers(e->dspark_drafter_->target_layers);
            e->spec_draft_ = true;
            std::fprintf(stderr, "[spec] dspark drafter: %s (block_size=%u, taps=%zu)\n",
                         opts.spec_draft.c_str(), e->dspark_drafter_->block_size,
                         e->dspark_drafter_->target_layers.size());
        }
        vocab = qcfg.dense.vocab;
        }
    } else if (e->arch_ == ModelArch::kQwen3Moe) {
        // Qwen3 standard MoE (Qwen3-Coder-30B-A3B): dense QK-norm attention +
        // top-k MoE FFN. Every layer full-attn (KV for all layers); no DeltaNet.
        Qwen3MoeConfig q3mcfg;
        if (auto m = read_qwen3moe_config(e->gguf_, q3mcfg); !m.empty()) { err = "config: " + m; return nullptr; }
        // TENSOR-PARALLEL opt-in (IE_QWEN3MOE_TP=1 + --gpus>1): head-shard the
        // attention so BOTH cards compute it concurrently over half the heads +
        // half the KV (the long-ctx decode lever, where the layer-split is bound by
        // attention-at-depth at single-card parity) + expert-shard the MoE. Mirrors
        // the crown IE_QWEN35_TP opt-in; the DEFAULT stays the layer-split below.
        const bool q3moe_tp = opts.n_gpus > 1 && std::getenv("IE_QWEN3MOE_TP");
        if (q3moe_tp) {
            if (auto m = e->fleet_.init(opts.n_gpus); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (e->fleet_.size() < 2) { err = "tensor-parallel needs >=2 GPUs (have " +
                                              std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            if (auto m = e->q3moe_tp_model_.load(e->fleet_, e->gguf_, q3mcfg, opts.max_ctx, opts.int8_kv); !m.empty())
                { err = "q3moe-tp model: " + m; return nullptr; }
            e->q3moe_tp_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(q3mcfg.dense.vocab);
            if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
                FleetPrefixCacheConfig pcfg;
                pcfg.max_prefix_len = opts.max_ctx;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
                if (auto m = e->fleet_cache_.init(e->q3moe_tp_model_, pcfg); !m.empty()) {
                    err = "q3moe-tp prompt-cache: " + m; return nullptr;
                }
                e->prompt_cache_on_ = true;
            }
        } else if (opts.n_gpus > 1) {
            // Multi-GPU LAYER-SPLIT (kQwen3Moe): per-card weights + full-attn KV,
            // host-logits bounce like the crown split. Splits the 130k KV across
            // cards. The single-GPU q3moe_ is NOT loaded on this path.
            if (auto m = e->fleet_.init(opts.n_gpus, "B70", false, /*shared_ctx=*/false); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (e->fleet_.size() < 2) { err = "layer-split needs >=2 GPUs (have " +
                                              std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            LayerPlan plan = LayerPlan::contiguous(q3mcfg.dense.n_layers, opts.n_gpus);
            if (auto m = e->q3moe_split_model_.load(e->fleet_, plan, e->gguf_, q3mcfg, opts.max_ctx, opts.int8_kv); !m.empty())
                { err = "model: " + m; return nullptr; }
            e->q3moe_split_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(q3mcfg.dense.vocab);
            // --int8-kv coexists with the prompt cache: copy_prefix_from snapshots the
            // int8 shadow + scales and regenerates fp16 on restore (int8 KV snapshot).
            if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
                FleetPrefixCacheConfig pcfg;
                pcfg.max_prefix_len = opts.max_ctx;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
                if (auto m = e->fleet_cache_.init(e->q3moe_split_model_, pcfg); !m.empty()) {
                    err = "q3moe-split prompt-cache: " + m; return nullptr;
                }
                e->prompt_cache_on_ = true;
            }
        } else {
            if (auto m = e->q3moe_.load(e->alloc_, e->gguf_, q3mcfg); !m.empty()) { err = "model: " + m; return nullptr; }
            KvCacheConfig kvcfg{};
            kvcfg.n_layers_full = q3mcfg.dense.n_layers;
            kvcfg.n_kv_heads    = q3mcfg.dense.n_kv_heads;
            kvcfg.max_ctx       = opts.max_ctx;
            kvcfg.head_dim      = q3mcfg.dense.head_dim;
            kvcfg.use_int8      = opts.int8_kv;
            if (auto m = e->kv_.init(e->alloc_, kvcfg); !m.empty()) { err = "kv: " + m; return nullptr; }
            if (auto m = e->q3moe_.ensure_workspace(opts.prefill_chunk); !m.empty()) { err = "ws: " + m; return nullptr; }
        }
        vocab = q3mcfg.dense.vocab;
    } else if (e->arch_ == ModelArch::kGptOss) {
        // gpt-oss (OpenAI MoE, 20b/120b): GQA attention with per-head sinks +
        // alternating SWA(even)/full(odd) + top-4 MXFP4 MoE. Every layer carries
        // full KV (n_kv_heads=8, head_dim=64); SWA is a softmax-mask applied inside
        // attention, not a cache-geometry concern → KV is full like q3moe.
        GptOssConfig gcfg;
        if (auto m = read_gptoss_config(e->gguf_, gcfg); !m.empty()) { err = "config: " + m; return nullptr; }
        if (opts.n_gpus > 1) {
            // Multi-GPU TENSOR-PARALLEL (the 120b lever): MXFP4 experts sharded
            // across the fleet, attention replicated (Phase 1). Host-bounce like
            // the other TP paths; int8-KV unsupported (fp16 all-reduce only).
            if (auto m = e->fleet_.init(opts.n_gpus); !m.empty()) { err = "fleet: " + m; return nullptr; }
            if (e->fleet_.size() < 2) { err = "tensor-parallel needs >=2 GPUs (have " +
                                              std::to_string(e->fleet_.size()) + ")"; return nullptr; }
            if (auto m = e->gptoss_tp_model_.load(e->fleet_, e->gguf_, gcfg, opts.max_ctx); !m.empty())
                { err = "gptoss-tp model: " + m; return nullptr; }
            e->gptoss_tp_ = true;
            e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
            e->tp_logits_host_.resize(gcfg.dense.vocab);
            // Fleet prompt/KV cache for gpt-oss TP (council's second model) — was
            // re-prefilling the whole convo every turn. Same FleetPrefixCache as the
            // 80B/crown-split paths; gpt-oss is KV-only (no DeltaNet). Default-ON,
            // opt-out IE_NO_PROMPT_CACHE. Cap at max_ctx; oversize snapshot fails
            // alloc → skipped gracefully.
            if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
                FleetPrefixCacheConfig pcfg;
                pcfg.max_prefix_len = opts.max_ctx;
                if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                    if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
                if (auto m = e->fleet_cache_.init(e->gptoss_tp_model_, pcfg); !m.empty()) {
                    err = "gptoss-tp prompt-cache: " + m; return nullptr;
                }
                e->prompt_cache_on_ = true;
            }
        } else {
            if (auto m = e->gptoss_.load(e->alloc_, e->gguf_, gcfg); !m.empty()) { err = "model: " + m; return nullptr; }
            KvCacheConfig kvcfg{};
            kvcfg.n_layers_full = gcfg.dense.n_layers;
            kvcfg.n_kv_heads    = gcfg.dense.n_kv_heads;
            kvcfg.max_ctx       = opts.max_ctx;
            kvcfg.head_dim      = gcfg.dense.head_dim;
            kvcfg.use_int8      = opts.int8_kv;
            if (auto m = e->kv_.init(e->alloc_, kvcfg); !m.empty()) { err = "kv: " + m; return nullptr; }
            if (auto m = e->gptoss_.ensure_workspace(opts.prefill_chunk); !m.empty()) { err = "ws: " + m; return nullptr; }
            if (auto m = e->gptoss_.ensure_attn_partials(opts.max_ctx); !m.empty()) { err = "partials: " + m; return nullptr; }
        }
        vocab = gcfg.dense.vocab;
    } else if (e->arch_ == ModelArch::kQwen3Next) {
        // Qwen3-Next-80B (hybrid gated-DeltaNet + gated full-attn + 512-expert MoE
        // + shared expert). 46 GB Q4 → MUST layer-split across the fleet (won't fit
        // one 32 GB card). Like the TP path: the model owns the split weights +
        // per-card KV/DeltaNet, forward bounces host logits into d_logits_.
        Qwen3NextConfig ncfg;
        if (auto m = read_qwen3next_config(e->gguf_, ncfg); !m.empty()) { err = "config: " + m; return nullptr; }
        const uint32_t n_gpus = opts.n_gpus ? opts.n_gpus : 1;
        if (auto m = e->fleet_.init(n_gpus, "B70", false, /*shared_ctx=*/false); !m.empty()) { err = "fleet: " + m; return nullptr; }
        const uint32_t n_layers = ncfg.hybrid.n_transformer_layers();
        LayerPlan plan = LayerPlan::contiguous(n_layers, n_gpus);
        if (auto m = e->next_model_.load(e->fleet_, plan, e->gguf_, ncfg, opts.max_ctx, opts.int8_kv); !m.empty())
            { err = "qwen3next model: " + m; return nullptr; }
        e->next_ = true;
        e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
        e->tp_logits_host_.resize(ncfg.hybrid.dense.vocab);
        // Fleet prompt/KV cache (default-ON; opt out IE_NO_PROMPT_CACHE → byte-identical
        // OFF path). Reuses prompt_cache_on_; generate() next_ branch restores per-card state.
        if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
            FleetPrefixCacheConfig pcfg;
            // Cap at the model's context, not the 8192 default: any conversation
            // past 8k tokens was rejected by insert() → never cached → every turn
            // re-prefilled the WHOLE context ("0 cached" in the [gen] log). Snapshots
            // are depth-sized (insert sets kc.max_ctx=N) and a too-big snapshot fails
            // alloc → skips gracefully (KvCache::init null-checks), so a big cap
            // enables incremental prefill on long chats with no crash risk.
            pcfg.max_prefix_len = opts.max_ctx;
            if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
            if (auto m = e->fleet_cache_.init(e->next_model_, pcfg); !m.empty()) {
                err = "fleet prompt-cache: " + m; return nullptr;
            }
            e->prompt_cache_on_ = true;
        }
        vocab = ncfg.hybrid.dense.vocab;
    } else if (e->arch_ == ModelArch::kGemma4) {
        // Gemma 4 (gemma4): dense 31B + MoE 26B-A4B, single-GPU. Self-manages its
        // per-layer KV (variable head geometry) + workspace; forward_step calls it
        // like the dense path (writes device logits directly). SPM tokenizer +
        // <start_of_turn> template + softcap. Correctness-first forward (slow).
        GemmaConfig gcfg;
        if (auto m = read_gemma4_config(e->gguf_, gcfg); !m.empty()) { err = "config: " + m; return nullptr; }
        if (auto m = e->gemma_model_.load(e->alloc_, e->gguf_, gcfg); !m.empty()) { err = "gemma4 model: " + m; return nullptr; }
        if (auto m = e->gemma_model_.ensure_workspace(opts.prefill_chunk); !m.empty()) { err = "ws: " + m; return nullptr; }
        if (auto m = e->gemma_model_.ensure_kv(opts.max_ctx); !m.empty()) { err = "kv: " + m; return nullptr; }
        // VRAM-guarded single-endpoint prompt/KV cache (task #6). Gemma self-manages
        // its per-layer KV (variable head geometry → fits neither KvCache nor
        // FleetPrefixCache), so the snapshot lives IN the model (snapshot_kv/
        // restore_kv) — no separate cache object to init here, just flip the shared
        // gate. generate()'s kGemma4 restore + snapshot branches drive it. Default-ON;
        // opt-out IE_NO_PROMPT_CACHE → byte-identical OFF path (no snapshot ever taken,
        // full prefill each turn). A too-big snapshot fails its VRAM alloc and is
        // skipped gracefully (no crash), so long-ctx sessions are safe.
        if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE"))
            e->prompt_cache_on_ = true;
        // MTP self-speculative decode (--spec): load gemma's official MTP draft head
        // from a SEPARATE GGUF. Path = opts.spec_head, else convention: the first
        // mtp-*.gguf next to the target. Greedy-only; falls back to plain decode.
        // Google ships gemma-4 to be run WITH this head — strictly lossless, beats llama.
        if (opts.spec) {
            std::string head_path = opts.spec_head;
            if (head_path.empty()) {
                namespace fs = std::filesystem;
                std::error_code ec;
                fs::path dir = fs::path(gguf_path).parent_path();
                for (fs::directory_iterator it(dir, ec), end; !ec && it != end; ++it) {
                    const std::string fn = it->path().filename().string();
                    if (fn.rfind("mtp", 0) == 0 && fn.size() > 5 &&
                        fn.substr(fn.size()-5) == ".gguf") { head_path = it->path().string(); break; }
                }
                if (head_path.empty()) { err = "spec: no MTP head GGUF found next to target (pass --spec-head)"; return nullptr; }
            }
            GgufReader head_g;
            if (auto m = head_g.open(head_path); !m.empty()) { err = "spec head gguf: " + m; return nullptr; }
            if (auto m = e->gemma_model_.load_mtp_head(head_g, opts.max_ctx); !m.empty()) { err = m; return nullptr; }
            e->spec_ = true;
            std::fprintf(stderr, "[spec] gemma4 MTP head: %s\n", head_path.c_str());
        }
        vocab = gcfg.vocab;
    } else if (e->arch_ == ModelArch::kQwen35Moe &&
               (opts.n_gpus > 1 || [&] {   // P4 B58: one card takes the split model (one stage) for Q8_0 / Q6_K / Q5_K files
                    if (const char* v = std::getenv("IE_Q35MOE_ONE_CARD_SPLIT"); v && *v == '0') return false;
                    const auto* t = e->gguf_.find_tensor("token_embd.weight");
                    return t && (t->dtype == DType::kQ8_0 || t->dtype == DType::kQ6_K || t->dtype == DType::kQ5_K);
                }())) {
        // Crown (kQwen35Moe) all-Q8_0 LAYER-SPLIT across the fleet. The ~34 GiB Q8_0
        // crown won't fit one 32 GB card and the single-GPU QwenModel has no other
        // multi-GPU path. Per-card weights + KV/DeltaNet; host-logits bounce like the
        // 27B split. The single-GPU crown (model_) is untouched → PPL gate safe.
        QwenConfig cfg;
        if (auto m = read_qwen35moe_config(e->gguf_, cfg); !m.empty()) { err = "config: " + m; return nullptr; }
        if (auto m = qwen35moe_shape_check(cfg); !m.empty()) { err = m; return nullptr; }
        const uint32_t q35m_cards = std::max<uint32_t>(opts.n_gpus, 1u);
        if (auto m = e->fleet_.init(q35m_cards, "B70", false, /*shared_ctx=*/false); !m.empty()) { err = "fleet: " + m; return nullptr; }
        if (q35m_cards > 1 && e->fleet_.size() < 2) { err = "layer-split needs >=2 GPUs (have " +
                                          std::to_string(e->fleet_.size()) + ")"; return nullptr; }
        if (q35m_cards == 1)
            std::fprintf(stderr, "[qwen35moe] one card: the split model's kernels on one stage (IE_Q35MOE_ONE_CARD_SPLIT=0 = the previous one-card path)\n");
        LayerPlan plan = LayerPlan::contiguous(cfg.n_layers, q35m_cards);
        if (auto m = e->qwen35moe_split_model_.load(e->fleet_, plan, e->gguf_, cfg, opts.max_ctx, opts.int8_kv); !m.empty())
            { err = "model: " + m; return nullptr; }
        e->qwen35moe_split_ = true;
        e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
        e->tp_logits_host_.resize(e->qwen35moe_split_model_.config().vocab);
        // Fleet prompt/KV cache for the crown Q8 2-card split — the daily-driver
        // path that previously re-prefilled the WHOLE conversation every turn
        // ("0 cached"). Reuses the proven FleetPrefixCache (per-card Kv+DeltaNet
        // snapshot/restore) + the shared prompt_cache_on_ gate; generate()'s
        // qwen35moe_split_ branch restores/snapshots per card. Default-ON; opt out
        // IE_NO_PROMPT_CACHE → byte-identical OFF path. Cap at max_ctx (not the 8192
        // default) so long chats are cached; a too-big snapshot fails alloc and is
        // skipped gracefully (no crash).
        // --int8-kv now coexists with the prompt cache: FleetPrefixCache's
        // copy_prefix_from snapshots the per-card int8 KV shadow + scales and
        // regenerates fp16 on restore, so int8-KV chats also get re-prefill savings.
        if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
            FleetPrefixCacheConfig pcfg;
            pcfg.max_prefix_len = opts.max_ctx;
            if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
            // P4 B15 (B14 gate #8): the entry cap, as the 27B split honours it (default 12). With 12, a server that runs more
            // than ~6 conversations between a conversation's turns evicts its snapshot (every turn inserts the conversation
            // depth and, on non-thinking templates, the reply): its follow-up then reports 0 cached. Each entry is VRAM sized
            // by its depth; nothing budgets it at load (a failed snapshot allocation is skipped), so raise it with care.
            if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_ENTRIES"))
                if (unsigned v = unsigned(std::atoi(s))) pcfg.max_entries = v;
            if (auto m = e->fleet_cache_.init(e->qwen35moe_split_model_, pcfg); !m.empty()) {
                err = "crown-split prompt-cache: " + m; return nullptr;
            }
            e->prompt_cache_on_ = true;
        }
        // P4 B45 step 2: --mmproj places the vision tower (CPU load + the upload onto the head card, card 1) NOW, before the
        // lanes: init_lanes' free-VRAM measure and the lanes' prompt-cache budget then see it (the study's risk 1: a tower
        // landing after the budget was fixed). Without the flag the first image loads it (IE_MMPROJ / an mmproj*.gguf
        // beside the model) -- on a 16-lane load that is a late ~1.6 GB allocation on card 1; prefer the flag.
        if (!opts.mmproj.empty()) {
            if (auto m = e->qvis_upload_tower(); !m.empty()) { err = m; return nullptr; }
        }
        // P4 B10: --parallel N > 1 = N request lanes on the two cards (lanes 1..N-1 at --slot-ctx, 0 = 32,768), served together
        // by the lanes module (Engine::q35m_lanes_init, after the tokenizer). IE_Q35MOE_LANES=0 keeps the one-at-a-time path.
        // P4 B30: no --parallel = the most lanes, up to 16, that fit at the default lane ctx (init_lanes measures), keeping each
        // lane's sticky checkpoint (P4 B29) and, with the prompt cache on, kLanesAutoCacheFloor for its snapshots
        const bool q35m_lanes_on = [] { const char* v = std::getenv("IE_Q35MOE_LANES"); return !(v && *v == '0'); }();
        const bool q35m_auto = opts.parallel == kLanesAuto &&
                               // (P4 B58: the lanes run on one card too -- one stage; the plan's "two cards" rule is asked as 2)
                               lanes_auto_plan(LanesArch::kCrownSplit, std::max<uint32_t>(uint32_t(e->fleet_.size()), 2u),
                                               q35m_lanes_on && e->fleet_.size() <= 2, opts.slot_ctx).measure;
        if ((opts.parallel > 1 && q35m_lanes_on) || q35m_auto) {
            constexpr uint64_t kReserve = 1536ull << 20;   // per card, left free after the lanes (a pick, unverified)
            const uint32_t pf = q35m_prefill_chunk(opts.max_ctx, std::getenv("IE_QWEN36_NO_MOE_ONEDNN"),
                                                   std::getenv("IE_QWEN36_MOE_ONEDNN"), std::getenv("IE_QWEN35_PREFILL_CHUNK"));
            const uint32_t lane_ctx = q4e_lane_ctx(opts.slot_ctx, opts.max_ctx);
            LanesAutoFit fit;
            fit.dn_checkpoint = [] { const char* v = std::getenv("IE_Q35MOE_STICKY_LANES"); return !(v && *v == '0'); }();
            fit.keep = e->prompt_cache_on_ ? kLanesAutoCacheFloor : 0;
            if (auto m = e->qwen35moe_split_model_.init_lanes(opts.parallel, lane_ctx, pf, kReserve, q35m_auto ? &fit : nullptr);
                !m.empty()) {
                err = "qwen35moe --parallel " + (q35m_auto ? std::string("auto") : std::to_string(opts.parallel)) + ": " + m +
                      " (IE_Q35MOE_LANES=0 serves the requests one at a time)";
                return nullptr;
            }
            e->lane_ctx_ = e->qwen35moe_split_model_.n_lanes() > 1 ? lane_ctx : 0u;   // P4 B38
            if (q35m_auto)
                std::fprintf(stderr, "%s\n", lanes_auto_line("qwen35moe", fit.n, lane_ctx, std::string("the most, up to 16, that fit; ") +
                    "kept = the 1.50 GiB reserve + the rows buffers" +
                    (fit.keep ? " + " + std::to_string(fit.keep >> 20) + " MiB for the prompt cache's snapshots" : "") +
                    (fit.dn_checkpoint ? ", and a sticky checkpoint per lane" : ""), fit.cards).c_str());
        } else if (opts.parallel == kLanesAuto)
            std::fprintf(stderr, "%s\n", lanes_auto_line("qwen35moe", 1, 0, q35m_lanes_on ? "the lanes need two cards"
                                                                                         : "IE_Q35MOE_LANES=0").c_str());
        if (opts.parallel == kLanesAuto) opts.parallel = e->opts_.parallel = e->qwen35moe_split_model_.n_lanes();
        if (e->qwen35moe_split_model_.n_lanes() <= 1) e->q_prompt_cache_room(e->qwen35moe_split_model_, "qwen35moe");   // (the lanes set theirs in q35m_lanes_init)
        vocab = e->qwen35moe_split_model_.config().vocab;
    } else if (e->arch_ == ModelArch::kGlm5Next) {
        auto* b=(e->glm5_=std::make_unique<Glm5Bundle>()).get();
        if (auto m=read_glm5next_config(e->gguf_,b->cfg); !m.empty()) { err="glm5next config: "+m; return nullptr; }
        // Prefill streams the whole host expert bank over PCIe once per chunk (0.2% expert-cache hits in prefill), so
        // the chunk sets the prefill rate (serve 2026-10-19, 9.6K-token prompt, pipelined: 256 -> 74 tok/s, 1024 ->
        // 148). The 256 EngineOptions default is a Qwen bound: GLM takes its own unless --prefill-chunk was given;
        // IE_G5_PREFILL_CHUNK overrides both. Each chunk row costs ~1.4 MB of VRAM out of the decode expert cache.
        uint32_t want_chunk=opts.prefill_chunk_set?opts.prefill_chunk:kGlm5PrefillChunk;
        if (const char* c=std::getenv("IE_G5_PREFILL_CHUNK"); c && *c) want_chunk=uint32_t(std::max(0,std::atoi(c)));
        if (!opts.max_ctx || (b->cfg.ctx_train && opts.max_ctx>b->cfg.ctx_train) ||
            !want_chunk || want_chunk>kGlm5MaxPrefillChunk) {
            err="glm5next requires context within the model training limit and prefill chunk 1.."+
                std::to_string(kGlm5MaxPrefillChunk)+" (larger chunks overflow a kernel's 32-bit range)"; return nullptr;
        }
        if (want_chunk!=opts.prefill_chunk)
            std::fprintf(stderr,"[glm5next] prefill chunk %u -> %u (%s)\n",opts.prefill_chunk,want_chunk,
                         std::getenv("IE_G5_PREFILL_CHUNK")?"$IE_G5_PREFILL_CHUNK":"GLM default: the expert bank streams once per chunk");
        const uint32_t chunk=std::min(want_chunk,opts.max_ctx);
        e->opts_.prefill_chunk=chunk;
        b->chunk=chunk;   // the pipelined forward width; runtime buffers below are sized max(chunk, 8)
        b->split=opts.n_gpus==2;
        // Two cards and a GGUF with the MTP block (IE_G5_PIPEDRAFT=0 = off): the MTP pipelined draft at decode
        // (Glm5Bundle::draft_step). The kit goes on stage A, the card that idles while B runs, before anything is
        // planned: plan_device_weights reads these switches, so stage A's weights below include it, and its latent
        // cache joins stage A's runtime reserve. q*_A 0.5 is the runner's lever 4 for this mode (stage A's link idles
        // while B runs, so A fills more of its misses on the GPU: B's round 80 -> 67 ms, 2026-09-02 glm5t).
        const bool pipedraft=b->split && b->cfg.nextn_predict_layers>0 && glm5_pipedraft_requested();
        // IE_G5_MTP / IE_G5_MTP_STAGE are read only while the stages load: put back what the process had on EVERY
        // exit from this load, a refusal included, so a later load in the process decides afresh. IE_G5_QSTAR_A stays:
        // Glm5NextModel reads it into a function static at its first MoE call, after load, so q* is process-wide.
        struct MtpEnvRestore {
            std::optional<std::string> mtp, stage;
            static std::optional<std::string> get(const char* k) {
                const char* v=std::getenv(k); return v?std::optional<std::string>(v):std::nullopt;
            }
            static void put(const char* k, const std::optional<std::string>& v) {
                if (v) setenv(k,v->c_str(),1); else unsetenv(k);
            }
            ~MtpEnvRestore() { put("IE_G5_MTP",mtp); put("IE_G5_MTP_STAGE",stage); }
        };
        std::optional<MtpEnvRestore> mtp_env;
        if(pipedraft) {
            mtp_env.emplace(MtpEnvRestore{MtpEnvRestore::get("IE_G5_MTP"),MtpEnvRestore::get("IE_G5_MTP_STAGE")});
            setenv("IE_G5_MTP","1",1);
            setenv("IE_G5_MTP_STAGE","head",1);
            if(!std::getenv("IE_G5_QSTAR") && !std::getenv("IE_G5_QSTAR_A")) setenv("IE_G5_QSTAR_A","0.5",0);
        }
        const uint32_t n_tf=b->cfg.n_transformer_layers();
        uint32_t split=(n_tf+1)/2;
        if (const char* v=std::getenv("IE_G5_SPLIT")) {
            auto r=std::from_chars(v,v+std::strlen(v),split);
            if (r.ec!=std::errc{} || *r.ptr || !split || split>=n_tf) { err="invalid IE_G5_SPLIT"; return nullptr; }
        }
        Glm5MemoryPolicy memory;
        if (auto m=glm5_memory_policy(std::getenv("IE_G5_PIN_BANKS"),std::getenv("IE_G5_ECACHE_MB"),
                std::getenv("IE_G5_PIN_FLOOR_GIB"),std::getenv("IE_G5_PIN_MAX_GIB"),
                std::getenv("IE_G5_PIN_OVERHEAD"),memory); !m.empty()) { err=m; return nullptr; }
        // Mmap experts are reclaimable page-cache pages. Only staging must
        // fit in host RAM; optional bank pinning separately enforces its own
        // live MemAvailable floor and falls back per layer to mmap.
        uint64_t host_available=0;
        { std::ifstream mem("/proc/meminfo"); std::string line;
          while(std::getline(mem,line)) if(line.starts_with("MemAvailable:")) {
              const auto first=line.find_first_of("0123456789");
              if(first!=line.npos)std::from_chars(line.data()+first,line.data()+line.size(),host_available);
              host_available*=1024;break;
          }
        }
        uint64_t max_expert=0,host_experts=0;
        for(const auto& t:e->gguf_.tensors()) if(std::string_view(t.name).find("_exps.")!=std::string_view::npos) {
            host_experts+=t.nbytes;
            max_expert=std::max(max_expert,t.nbytes/std::max(1u,b->cfg.n_experts));
        }
        // A slot contains gate/up/down. Ring 8 + optional 16 fill-lane
        // buffers + two prefetch buffers, with the measured pin overhead.
        const uint64_t host_reserve=(8ull<<30)+max_expert*3*26*opts.n_gpus*2;
        if(!host_available || host_available<host_reserve)   // P4 B61: a warning, the load goes on as asked
            std::fprintf(stderr,"[glm5next] WARNING: %.1f GiB of system RAM reported available, %.1f GiB wanted for load scratch and expert "
                                "staging; the load goes on\n",host_available/1073741824.,host_reserve/1073741824.);
        std::fprintf(stderr,"[mem-plan] glm5next: %.2f GiB mmap expert banks; host staging/load reserve %.2f GiB, available %.2f GiB\n",host_experts/1073741824.,host_reserve/1073741824.,host_available/1073741824.);
        if (b->split) {
            if (auto m=b->a1.init(kGpuNameFilter,1); !m.empty()) { err="glm5next gpu1: "+m; return nullptr; }
            if(b->a1.device().get_backend()!=sycl::backend::ext_oneapi_level_zero ||
               b->a1.device()==e->alloc_.device()) {
                err="glm5next requires distinct Level Zero GPUs; set ONEAPI_DEVICE_SELECTOR=level_zero:gpu";return nullptr;
            }
            b->wide.resize(uint64_t(std::max(chunk,8u))*b->cfg.hc_count*b->cfg.hidden);
        }
        // Every stage is checked BEFORE either uploads weights. The runtime's
        // own exact resident-weight guard receives only the remaining budget.
        const uint64_t pin_cap=glm5_pin_budget(host_available,host_reserve,opts.n_gpus,memory);
        std::fprintf(stderr,"[mem-plan] glm5next: host pinning %s; per-stage pin cap %.2f GiB, host floor %.2f GiB + staging reserve\n",
                     memory.pin_banks?"on":"off (explicit override)",pin_cap/1073741824.,memory.floor_gib);
        uint64_t weight_budget[2]{}, cache_budget[2]{};
        for (uint32_t stage=0;stage<opts.n_gpus;++stage) {
            auto& al=stage?b->a1:e->alloc_;
            const uint32_t lo=stage?split:0, hi=b->split&&!stage?split:n_tf;
            uint64_t usable=usable_card_vram(al.device());
            try {
                if (al.device().has(sycl::aspect::ext_intel_free_memory))
                    usable=std::min(usable,uint64_t(al.device().get_info<sycl::ext::intel::info::device::free_memory>()*0.90));
            } catch (...) {} // some Level Zero drivers cannot report free memory
            const uint64_t reserve=glm5_runtime_reserve(b->cfg,opts.max_ctx,std::max(chunk,8u),lo,hi)+
                (pipedraft && stage==0 ? glm5_mtp_reserve(b->cfg,opts.max_ctx) : 0);
            uint64_t weights=0, experts=0, max_slot=0, moe_layers=0;
            // (the MTP block, blk.n_tf, is one more MoE layer on the stage that hosts the kit: stage A here)
            const uint32_t l_end=(pipedraft && stage==0)?hi+1:hi;
            for(uint32_t l0=lo;l0<l_end;++l0) {
                const uint32_t l=l0<hi?l0:n_tf;
                uint64_t layer_bytes=0;
                for(const char* name:{"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"})
                    if(const auto* t=e->gguf_.find_tensor("blk."+std::to_string(l)+"."+name))layer_bytes+=t->nbytes;
                if(layer_bytes) { ++moe_layers; experts+=layer_bytes;
                    max_slot=std::max(max_slot,layer_bytes/std::max(1u,b->cfg.n_experts)); }
            }
            if(auto x=Glm5NextModel::plan_device_weights(e->gguf_,b->cfg,lo,hi,weights);!x.empty()) {
                err="glm5next weight plan: "+x;return nullptr;
            }
            const uint64_t cache=glm5_cache_budget(usable,weights,reserve,experts,memory);
            const uint64_t minimum_cache=moe_layers*max_slot*b->cfg.n_experts_used;
            if(cache<minimum_cache) {
                err="glm5next stage "+std::to_string(stage)+" expert cache cannot hold one token's routed experts; reduce context/prefill or increase IE_G5_ECACHE_MB";return nullptr;
            }
            cache_budget[stage]=cache;
            std::fprintf(stderr,"[mem-plan] glm5next stage %u: weights <= %.2f GiB, runtime reserve %.2f GiB, expert cache %.2f GiB, available %.2f GiB\n",stage,weights/1073741824.,reserve/1073741824.,cache/1073741824.,usable/1073741824.);
            if (!glm5_residency_fits(weights,reserve,cache,usable)) {
                err="glm5next stage "+std::to_string(stage)+" resident weights + context/workspaces + expert cache exceed available VRAM; reduce context, prefill chunk, or IE_G5_ECACHE_MB"; return nullptr;
            }
            weight_budget[stage]=usable-reserve-cache;
        }
        for (uint32_t stage=0;stage<opts.n_gpus;++stage) {
            auto& m=stage?b->B:b->A; auto& al=stage?b->a1:e->alloc_;
            const uint32_t lo=stage?split:0, hi=b->split&&!stage?split:n_tf;
            m.configure_server_memory(memory,cache_budget[stage],pin_cap,host_reserve);
            m.set_cpu_threads(opts.cpu_threads);
            if (auto x=m.load(al,e->gguf_,b->cfg,weight_budget[stage],lo,hi);!x.empty()) { err="glm5next load: "+x;return nullptr; }
            if (auto x=m.init_runtime(opts.max_ctx,std::max(chunk,8u));!x.empty()) { err="glm5next runtime: "+x;return nullptr; }
        }
        uint64_t pinned=0, mapped=0;
        std::string stages="[";
        for(uint32_t stage=0;stage<opts.n_gpus;++stage) {
            const auto& m=stage?b->B:b->A;
            pinned+=m.pinned_bank_bytes();mapped+=m.host_bank_bytes()-m.pinned_bank_bytes();
            if(stage)stages+=",";
            stages+=std::to_string(m.expert_cache_bytes());
            std::fprintf(stderr,"[mem-plan] glm5next stage %u actual: %.2f GiB pinned host banks, %.2f GiB mmap banks, %.2f GiB GPU expert cache\n",
                stage,m.pinned_bank_bytes()/1073741824.,(m.host_bank_bytes()-m.pinned_bank_bytes())/1073741824.,m.expert_cache_bytes()/1073741824.);
        }
        e->memory_residency_json_="{\"host_pinned_bytes\":"+std::to_string(pinned)+
            ",\"host_mmap_bytes\":"+std::to_string(mapped)+",\"gpu_expert_cache_bytes\":"+stages+"]}";
        if(mapped)std::fprintf(stderr,"[mem-plan] glm5next: PARTIAL host residency; %.2f GiB remain reclaimable mmap banks and may read from disk\n",mapped/1073741824.);
        if(auto m=b->A.warm_banks();!m.empty()){err=m;return nullptr;}
        if(b->split) if(auto m=b->B.warm_banks();!m.empty()){err=m;return nullptr;}
        if(const char* profile=std::getenv("IE_G5_WARM_CACHE")) {
            if(auto m=b->A.warm_cache(profile);!m.empty()){err=m;return nullptr;}
            if(b->split) if(auto m=b->B.warm_cache(profile);!m.empty()){err=m;return nullptr;}
        }
        vocab=e->glm5_vocab_=b->cfg.vocab;
        if(pipedraft) {
            b->dr.on=b->A.mtp_loaded();
            for(auto* m:{&b->A,&b->B}) m->set_cpu_partition(b->dr.on);   // the stages run concurrently at decode
            std::fprintf(stderr,b->dr.on
                ?"[glm5next] MTP pipelined draft ON: card 0 drafts the next token and runs stage A on it while card 1 runs the "
                 "current one; a sampled token that is not the draft redoes stage A (IE_G5_PIPEDRAFT=0 = off)\n"
                :"[glm5next] the MTP kit did not load on stage A: plain decode (no MTP pipelined draft)\n");
        }
        e->prompt_cache_on_=opts.prompt_cache;
        std::fprintf(stderr,e->prompt_cache_on_
            ?"[glm5next] prompt cache ON: one conversation -- each stage's KDA + open-pool state at the stable conversation depth in pinned "
             "system RAM, restored when the next prompt extends it (--no-prompt-cache = off)\n"
            :"[glm5next] prompt cache off: requests reset and prefill independently\n");
        if(b->split) std::fprintf(stderr,std::getenv("IE_G5_NO_PIPELINE")
            ?"[glm5next] prefill serial across the two cards (IE_G5_NO_PIPELINE)\n"
            :"[glm5next] prefill over %u tokens pipelined across the two cards in %u-token chunks (IE_G5_NO_PIPELINE=1 = serial)\n",
            b->chunk,b->chunk);
    } else if (e->arch_ == ModelArch::kQwen4Exp) {
        // Qwen3.8-Flash-Next: HC wide-residual DeltaNet/QSA hybrid, host-
        // streamed routed experts behind per-card VRAM LRU caches. 1 GPU runs
        // the whole model; 2 GPUs run the layer-split pipeline [0,24)/[24,48)
        // (bit-identical to single-GPU — the ie-qwen4exp-run2 gate). The
        // engine's KvCache/DeltaNetState/prefix machinery is UNUSED: the model
        // owns its state, and q4e_forward resets it at pos==0.
        Q4eBundle* b = (e->q4e_ = std::make_unique<Q4eBundle>()).get();
        if (auto m = read_qwen4exp_config(e->gguf_, b->cfg); !m.empty()) {
            err = "config: " + m; e->q4e_.reset(); return nullptr;
        }
        // Big-chunk default (2026-08-27): prefill is dominated by expert-slot
        // H2D, and the per-chunk expert union is ~all 512 experts regardless
        // of chunk size — bigger chunks amortize the uploads. Probe (single
        // B70, 4096 toks): chunk 1024 = 293 tok/s / 40.6K misses; 2048 = 346;
        // 4096 = 404-413 tok/s / 15.2K misses. The gptoss big-chunk pattern:
        // arch default, IE_Q4E_PREFILL_CHUNK overrides (=1024 reverts; lower
        // it if VRAM-bound — the MoE mega buffers grow ~T*n_used*EF).
        uint32_t chunk = std::min(4096u, opts.max_ctx);
        if (const char* c = std::getenv("IE_Q4E_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 64 && uint32_t(v) <= opts.max_ctx) chunk = uint32_t(v);
        }
        // 2026-11-13 (issue 3): a --prefill-chunk that Flash-Next does not take was dropped without a word
        if (opts.prefill_chunk_set && opts.prefill_chunk != chunk)
            std::fprintf(stderr, "[qwen4exp] --prefill-chunk %u is not used: Flash-Next reads a prompt in chunks of %u (its own default, the "
                                 "fastest measured); IE_Q4E_PREFILL_CHUNK=N sets another\n", opts.prefill_chunk, chunk);
        e->opts_.prefill_chunk = chunk;
        b->split = opts.n_gpus >= 2;
        const uint32_t q4e_logical = [] { const char* v = std::getenv("IE_Q4E_LOGICAL_CARDS"); const int k = v ? std::atoi(v) : 1;
                                          return uint32_t(std::clamp(k, 1, 8)); }();
        b->nst = b->split ? opts.n_gpus * q4e_logical : 1u;
        if (b->nst > b->cfg.n_layers / 2) {
            err = "qwen4exp: " + std::to_string(b->nst) + " pipeline stages (--gpus " + std::to_string(opts.n_gpus) +
                  (q4e_logical > 1 ? " x IE_Q4E_LOGICAL_CARDS " + std::to_string(q4e_logical) : "") + ") for " +
                  std::to_string(b->cfg.n_layers) + " layers; at most " + std::to_string(b->cfg.n_layers / 2);
            e->q4e_.reset(); return nullptr;
        }
        // stage s owns layers [q4e_lo(s), q4e_lo(s + 1)) on card q4e_card(s) (48 layers: 24 / 24 at 2 stages, 12 each at 4)
        const auto q4e_lo   = [&](uint32_t st) { return uint32_t(uint64_t(st) * b->cfg.n_layers / b->nst); };
        const auto q4e_card = [&](uint32_t st) { return st / q4e_logical; };
        // this stage's share of its card's free VRAM: itself and the stages still to be placed on the same card
        const auto q4e_share = [&](uint32_t st) { return (q4e_card(st) + 1) * q4e_logical - st; };
        if (b->nst > 2) {
            std::fprintf(stderr, "[qwen4exp] %u pipeline stages on %u card(s)%s: the wide state crosses every stage boundary through "
                                 "the host\n", b->nst, opts.n_gpus, q4e_logical > 1 ? " (IE_Q4E_LOGICAL_CARDS: a test of the chain, not of the speed)" : "");
            if (q4e_p2p) std::fprintf(stderr, "[qwen4exp] IE_P2P: the device-to-device wide push is a two-stage feature; host handoff here\n");
        }
        // P4 B8: --parallel N > 1 on two cards = N request lanes per stage (lanes 1..N-1 at --slot-ctx, out of the expert
        // cache) served by the lanes module. One card, or IE_Q4E_LANES=0, keeps the time-sliced path.
        const bool lanes_off = [] { const char* v = std::getenv("IE_Q4E_LANES"); return v && *v == '0'; }();
        // P4 B30: no --parallel = the fixed pick (lanes_auto.hpp: 4 lanes at 16K, a placeholder here), their state out of the
        // expert cache; one lane where the lanes would not run (one card, IE_Q4E_LANES=0, IE_P2P)
        uint32_t q4e_slot_ctx = opts.slot_ctx;
        if (opts.parallel == kLanesAuto) {
            const LanesAutoPlan p = lanes_auto_plan(LanesArch::kFlashNext, b->split ? b->nst : 1u, !lanes_off && !q4e_p2p, opts.slot_ctx);
            opts.parallel = e->opts_.parallel = p.n;
            q4e_slot_ctx = p.slot_ctx;
            std::fprintf(stderr, "%s\n", lanes_auto_line("qwen4exp", p.n, q4e_lane_ctx(p.slot_ctx, opts.max_ctx),
                p.n > 1 ? "a fixed pick (the lanes come out of the expert cache; a placeholder, not measured at this pick); the "
                          "lane line below gives their VRAM"
                : !b->split ? "the lanes need two cards" : lanes_off ? "IE_Q4E_LANES=0" : "IE_P2P (the lanes run the host handoff)").c_str());
        }
        const uint32_t n_lanes = (opts.parallel > 1 && b->split && !lanes_off) ? opts.parallel : 1u;
        const uint32_t lane_ctx = q4e_lane_ctx(q4e_slot_ctx, opts.max_ctx);
        e->lane_ctx_ = n_lanes > 1 ? lane_ctx : 0u;   // P4 B38
        if (n_lanes > 1 && q4e_p2p) {
            err = "qwen4exp: --parallel " + std::to_string(opts.parallel) + " request lanes run the host handoff; unset IE_P2P "
                  "(or IE_Q4E_LANES=0 for the time-sliced path)";
            e->q4e_.reset(); return nullptr;
        }
        if (opts.parallel > 1 && n_lanes == 1)
            std::fprintf(stderr, "[qwen4exp] --parallel %u: time-sliced (%s)\n", opts.parallel,
                         lanes_off ? "IE_Q4E_LANES=0" : "request lanes need two cards");
        if (opts.spec && n_lanes > 1)
            std::fprintf(stderr, "[qwen4exp] --spec: lookup drafts run at one request lane; with --parallel %u they are off\n", opts.parallel);
        const uint32_t hi = b->split ? q4e_lo(1) : b->cfg.n_layers;
        if (auto m = b->A.load(e->alloc_, e->gguf_, b->cfg, 0, 0, hi); !m.empty()) {
            err = "qwen4exp A: " + m; e->q4e_.reset(); return nullptr;
        }
        if (b->split) std::fprintf(stderr, "[qwen4exp] stage 0/%u: layers [0, %u) on card 0 (the embedding and the PLE table)\n", b->nst, hi);
        // P4 B63: --spec at one lane loads the MTP draft head onto the tail stage, before that stage sizes its expert cache.
        // 2026-10-22: the head is the DEFAULT at one request lane. The file: --spec-head, else IE_Q4E_MTP_HEAD, else the first
        // mtp*.gguf beside the model (the gemma4 convention; scripts/fetch_mtp_head.py + scripts/mtp_to_gguf.py make it from the
        // official checkpoint). A found head turns --spec on (the lookup drafts and the head's rounds; every row is verified
        // with the exact kernels, the sampler runs on each row's own logits, so the tokens are plain decoding's at any
        // temperature) with --spec-k 3 unless given (the certified K; K = 5 gave different tokens, B63). IE_Q4E_MTP=0 = off.
        // 2026-10-23: at --parallel N > 1 too -- the head's rounds run on the request lanes (Q4eLanesModel's draft hooks)
        const bool q4e_mtp_off = [] { const char* v = std::getenv("IE_Q4E_MTP"); return v && *v == '0'; }();
        std::string q4e_head = opts.spec_head;
        if (q4e_head.empty()) if (const char* v = std::getenv("IE_Q4E_MTP_HEAD")) q4e_head = v;
        if (q4e_head.empty() && !q4e_mtp_off) {
            namespace fs = std::filesystem;
            std::error_code ec;
            for (fs::directory_iterator it(fs::path(gguf_path).parent_path(), ec), end; !ec && it != end; ++it) {
                const std::string fn = it->path().filename().string();
                if (fn.rfind("mtp", 0) == 0 && fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") { q4e_head = it->path().string(); break; }
            }
            // 2026-11-07: unsloth's layout -- the heads in <repo>/MTP/ beside the quant folders (the "shared" file omits the
            // embedding and lm_head the main model has; preferred), then the model's own nextn block (llama.cpp's export
            // without --no-mtp). load_mtp binds the nextn layout (qwen4exp_mtp_nextn_block).
            if (q4e_head.empty()) {
                std::error_code ec2;
                std::string first;
                for (fs::directory_iterator it(fs::path(gguf_path).parent_path().parent_path() / "MTP", ec2), end; !ec2 && it != end; ++it) {
                    const std::string fn = it->path().filename().string();
                    if (fn.rfind("mtp", 0) != 0 || fn.size() <= 5 || fn.substr(fn.size() - 5) != ".gguf") continue;
                    if (fn.find("shared") != std::string::npos) { q4e_head = it->path().string(); break; }
                    if (first.empty()) first = it->path().string();
                }
                if (q4e_head.empty()) q4e_head = first;
            }
            if (q4e_head.empty() && ie::qwen4exp_mtp_nextn_block(e->gguf_) >= 0) q4e_head = gguf_path;
        }
        // 2026-10-23: the head is the DEFAULT at one request lane (v0.2.30); on the request lanes (--parallel > 1) it runs with
        // --spec (Dream's speculation toggle): its rounds give one conversation +10-26 % but its expert bank costs card 1
        // ~35 expert slots a layer, which three or four conversations decoding at once feel (-17 %) -- the owner's call per launch
        if (!q4e_head.empty() && !q4e_mtp_off && !opts.spec && n_lanes == 1) {
            opts.spec = e->opts_.spec = true;
            std::fprintf(stderr, "[qwen4exp] --spec on: the MTP draft head %s is beside the model (IE_Q4E_MTP=0 = off)\n", q4e_head.c_str());
        } else if (!q4e_head.empty() && !q4e_mtp_off && !opts.spec)
            std::fprintf(stderr, "[qwen4exp] the MTP draft head %s is beside the model; --spec (Dream's speculation toggle) runs its rounds "
                                 "on the %u request lanes (+10-26 %% for one conversation; its expert bank costs card 1 ~35 expert slots "
                                 "a layer, -17 %% with 3-4 conversations decoding at once)\n", q4e_head.c_str(), n_lanes);
        const uint32_t q4e_k = opts.spec_k_set ? opts.spec_k : 3u;
        const bool q4e_mtp = opts.spec && !q4e_mtp_off;
        if (q4e_mtp && !b->split)
            if (auto m = b->mtp_load(gguf_path, q4e_head, e->gguf_, q4e_k); !m.empty())
                std::fprintf(stderr, "[qwen4exp] %s -- lookup drafts only\n", m.c_str());
        if (q4e_mtp && n_lanes > 1) b->A.set_verify_rows(8);   // (2026-10-23: the lanes' rounds verify on both stages)
        // 2026-10-23: the request lanes take images, so the vision tower is placed NOW, before the expert caches are sized (a
        // late 1.6 GB allocation beside a full card is what the 27B's lanes refuse): on card 0 when the head's bank will sit
        // on card 1, else on card 1 (the tail stage's card, as at one lane). No mmproj found = images refused on the lanes.
        // 2026-11-10 / 11 (ie/vision_required.hpp): the image encoder is part of the load at every lane count -- its weights
        // on a card before that card's expert cache is sized, its encode scratch in that card's reserve; no first-image
        // upload. Without an mmproj file the load goes on TEXT-ONLY and says so (the public default: some run without
        // images); IE_VISION_REQUIRED=1 makes that load fail instead, naming what to put beside the model.
        const bool q4e_vis = !e->qvis_resolve_mmproj().empty();
        {
            std::string warn;
            err = vision_required_error("qwen4exp", q4e_vis ? "" : "no mmproj file was found",
                                        "put the model's mmproj-F16.gguf / mmproj-BF16.gguf (any mmproj*.gguf) beside the model or one "
                                        "directory up, or pass --mmproj <file>", vision_required_env(), &warn);
            if (!err.empty()) { e->q4e_.reset(); return nullptr; }
            if (!warn.empty()) std::fprintf(stderr, "%s\n", warn.c_str());
        }
        b->vis_card0 = !b->split || q4e_mtp;   // (card 0: the only card, or the head stage's card when the head's bank sits on the tail's)
        if (q4e_vis && b->vis_card0) {
            if (auto m = e->qvis_upload_tower(); !m.empty()) { err = "vision: " + m; e->q4e_.reset(); return nullptr; }
            // (the tower's encode scratch comes on the first image: counted in this card's reserve)
            b->A.set_late_reserve(e->qvis_tower_->gpu_scratch_bytes(kVisMaxPatches));
        }
        b->A.set_ctx_elastic(true);   // (2026-11-10: the context buffers of lane 0 -- the only lane at --parallel 1 -- grow with its conversation)
        if (auto m = b->A.init_runtime(opts.max_ctx, chunk, n_lanes, lane_ctx, b->split ? q4e_share(0) : 1u, b->split && q4e_logical > 1); !m.empty()) {
            err = "qwen4exp A runtime: " + m; e->q4e_.reset(); return nullptr;
        }
        if (b->split) {
            // 2026-11-02: the middle stages (nst >= 3), each on its own card with its own allocator, loaded and sized in
            // chain order before the tail (the tail's card holds the head's bank and the vision tower, sized last)
            for (uint32_t st = 1; st + 1 < b->nst; ++st) {
                auto al = std::make_unique<DeviceAllocator>();
                if (auto m = al->init("B70", q4e_card(st)); !m.empty()) {
                    err = "qwen4exp stage " + std::to_string(st) + " (card " + std::to_string(q4e_card(st)) + "): " + m;
                    e->q4e_.reset(); return nullptr;
                }
                auto M = std::make_unique<Qwen4ExpModel>();
                if (auto m = M->load(*al, e->gguf_, b->cfg, 0, q4e_lo(st), q4e_lo(st + 1)); !m.empty()) {
                    err = "qwen4exp stage " + std::to_string(st) + ": " + m; e->q4e_.reset(); return nullptr;
                }
                if (q4e_mtp && n_lanes > 1) M->set_verify_rows(8);   // (the lanes' rounds verify on every stage)
                M->set_ctx_elastic(true);
                if (auto m = M->init_runtime(opts.max_ctx, chunk, n_lanes, lane_ctx, q4e_share(st), q4e_logical > 1); !m.empty()) {
                    err = "qwen4exp stage " + std::to_string(st) + " runtime: " + m; e->q4e_.reset(); return nullptr;
                }
                std::fprintf(stderr, "[qwen4exp] stage %u/%u: layers [%u, %u) on card %u\n", st, b->nst, q4e_lo(st), q4e_lo(st + 1), q4e_card(st));
                b->mid_alloc.push_back(std::move(al));
                b->mid.push_back(std::move(M));
            }
            b->p2p = q4e_p2p && b->nst == 2;   // (the device-to-device wide push stays a two-stage feature)
            if (b->p2p) {
                if (auto m = b->a1.init_with(*q4e_p2p_ctx, q4e_p2p_gpus[1]); !m.empty()) {
                    err = "qwen4exp gpu1: " + m; e->q4e_.reset(); return nullptr;
                }
            } else if (auto m = b->a1.init("B70", b->tail_card = q4e_card(b->nst - 1)); !m.empty()) {
                err = "qwen4exp gpu" + std::to_string(q4e_card(b->nst - 1)) + ": " + m; e->q4e_.reset(); return nullptr;
            }
            if (auto m = b->B.load(b->a1, e->gguf_, b->cfg, 0, q4e_lo(b->nst - 1), b->cfg.n_layers); !m.empty()) {
                err = "qwen4exp B: " + m; e->q4e_.reset(); return nullptr;
            }
            std::fprintf(stderr, "[qwen4exp] stage %u/%u: layers [%u, %u) on card %u (the final merge, lm_head%s)\n", b->nst - 1, b->nst,
                         q4e_lo(b->nst - 1), b->cfg.n_layers, q4e_card(b->nst - 1), q4e_mtp ? ", the MTP head" : "");
            if (q4e_mtp)
                if (auto m = b->mtp_load(gguf_path, q4e_head, e->gguf_, q4e_k); !m.empty())
                    std::fprintf(stderr, "[qwen4exp] %s -- lookup drafts only\n", m.c_str());
            if (q4e_mtp && n_lanes > 1) b->B.set_verify_rows(8);   // (2026-10-23)
            if (q4e_vis && !b->vis_card0) {   // (2026-10-23: the tower on the tail's card, before its cache; 2026-11-10: at every lane count)
                if (auto m = e->qvis_upload_tower(); !m.empty()) { err = "vision: " + m; e->q4e_.reset(); return nullptr; }
                b->B.set_late_reserve(e->qvis_tower_->gpu_scratch_bytes(kVisMaxPatches));   // (2026-11-10: its encode scratch, in the reserve)
            }
            b->B.set_ctx_elastic(true);
            if (auto m = b->B.init_runtime(opts.max_ctx, chunk, n_lanes, lane_ctx, q4e_share(b->nst - 1), q4e_logical > 1); !m.empty()) {
                err = "qwen4exp B runtime: " + m; e->q4e_.reset(); return nullptr;
            }
            if (q4e_logical > 1)   // 2026-11-02: stages share the cards: every context and the head are placed, now the caches in order
                for (uint32_t st = 0; st < b->nst; ++st)
                    if (auto m = b->stage(st).init_ecache(q4e_share(st)); !m.empty()) {
                        err = "qwen4exp stage " + std::to_string(st) + " expert cache: " + m; e->q4e_.reset(); return nullptr;
                    }
            if (b->p2p) b->A.set_wide_peer(b->B.wide_device());
            b->wide.resize(uint64_t(chunk) * b->cfg.hc_count * b->cfg.hidden);
        }
        e->q4e_vocab_ = b->cfg.vocab;
        vocab = b->cfg.vocab;
        // snapshot/restore via the generic flow. 2026-11-13 (issue 3): --no-prompt-cache is honoured at one request lane --
        // every prompt is read from its first token (it was ignored: the live sequence's prefix was still reused)
        e->prompt_cache_on_ = opts.prompt_cache || opts.parallel > 1;   // (the lanes: exactly as before)
        if (!opts.prompt_cache)
            std::fprintf(stderr, "[qwen4exp] --no-prompt-cache: %s\n", opts.parallel > 1
                ? "it does not apply to the request lanes (--parallel > 1): a lane continues its own conversation; the per-request log line states the cached tokens"
                : "every prompt is read from its first token");
    } else if (e->arch_ == ModelArch::kDeepSeek4) {
        // DeepSeek-V4-Flash (deepseek4): MLA with q/kv/o LoRA, a lightning
        // indexer that picks the top-k KV entries, per-layer KV compressors,
        // hyper-connections, and a 256-expert MoE with one shared expert. Only a
        // few GB per card is always resident; the routed experts live in a pinned
        // host arena and stream into a VRAM slot cache on demand. The runtime
        // therefore owns its own device(s), queues and caches — the engine's
        // KvCache/DeltaNetState/prefix cache are all UNUSED on this path, and
        // forward_step bounces host logits into d_logits_ like the fleet paths.
        Ds4Bundle* b = (e->ds4_ = std::make_unique<Ds4Bundle>()).get();
        if (auto m = read_deepseek4_config(e->gguf_, b->cfg); !m.empty()) {
            err = "config: " + m; e->ds4_.reset(); return nullptr;
        }
        // Vision-Exp sidecar: $IE_DS4_VISION, else the one `*Native.safetensors`
        // beside the GGUF. Uploaded on GPU 0 NOW so the runtime's expert-arena
        // derivation below sees it (vram_reserved_extra). A GGUF without the
        // exp_probs_b_vl bias is text-only even with a sidecar present.
        // This block runs BEFORE model.load(): DeepSeek4Model copies cfg by
        // value and the runtime takes ITS copy, so an rms_eps written here after
        // the load would only change the log line (P0 gate finding 7).
        {
            namespace fs = std::filesystem;
            std::string side;
            if (const char* v = std::getenv("IE_DS4_VISION")) side = v;
            else {
                const fs::path dir = fs::path(e->model_path_).parent_path();
                std::error_code ec;
                for (const auto& ent : fs::directory_iterator(dir, ec)) {
                    const std::string nm = ent.path().filename().string();
                    static constexpr std::string_view kSuffix = "-Native.safetensors";
                    if (nm.size() > kSuffix.size() &&
                        std::string_view(nm).substr(nm.size() - kSuffix.size()) == kSuffix) {
                        side = ent.path().string(); break;
                    }
                }
            }
            if (!side.empty() && !std::getenv("IE_DS4_NO_VISION")) {
                auto v = std::make_unique<Ds4Vision>();
                if (auto m = v->load(side); !m.empty()) {
                    err = "deepseek4 vision sidecar: " + m; e->ds4_.reset(); return nullptr;
                }
                if (auto m = v->upload(e->alloc_); !m.empty()) {
                    err = "deepseek4 vision upload: " + m; e->ds4_.reset(); return nullptr;
                }
                e->ds4_vis_ = std::move(v);
                e->ds4_vis_path_ = side;
                // Official Vision-Exp config: rms_norm_eps = 1e-20 (the GGUF key
                // carries the 0731 value 1e-6). config.json beside the GGUF wins
                // over the file key; $IE_DS4_RMS_EPS (already applied) wins over both.
                if (!std::getenv("IE_DS4_RMS_EPS")) {
                    const fs::path cj = fs::path(side).parent_path() / "config.json";
                    if (std::ifstream f{cj}) {
                        std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                        if (auto p = body.find("\"rms_norm_eps\""); p != std::string::npos)
                            if (auto c = body.find(':', p); c != std::string::npos)
                                b->cfg.rms_eps = std::strtof(body.c_str() + c + 1, nullptr);
                    }
                }
                std::fprintf(stderr, "[ds4] vision sidecar %s uploaded on GPU 0 (%.2f GB); rms_eps %g\n",
                             side.c_str(), double(Ds4Vision::device_bytes()) / 1e9, double(b->cfg.rms_eps));
            }
        }
        if (auto m = b->model.load(e->gguf_, b->cfg); !m.empty()) {
            err = "deepseek4 model: " + m; e->ds4_.reset(); return nullptr;
        }
        Ds4Options o;
        // Largest T one forward() may submit. generate() chunks the prefill at
        // opts_.prefill_chunk and decodes at T=1, so this is exactly that bound.
        o.max_seq     = std::max<uint32_t>(1u, opts.prefill_chunk);
        // deepseek4 prefill is DMA-bound per chunk (a 512-token chunk streams
        // ~26 GB of experts per card, a 1024-token chunk ~31 GB), so the chunk
        // size sets the tok/s almost directly: measured 2026-09-02 on 2x B70,
        // pp1024 328 vs 270 tok/s and pp2048 305 vs 244 at 1024- vs 512-token
        // chunks, decode unchanged (28.8 vs 27.7-29.6), one expert slot fewer
        // (87 vs 88) for the larger batch workspace (docs/deepseek4/72 Phase H).
        // The 256 default in EngineOptions is a Qwen linear-attention bound
        // (docs/known_bugs.md) and does not apply here.  $IE_DS4_PREFILL_CHUNK
        // overrides in either direction.  2048 since docs/deepseek4/72 Phase N
        // (with the XMX attention of Phase K the chunk is DMA-bound again and a
        // 2048-token chunk halves the expert bytes per token; the batch
        // workspace cap kDs4BatchTokenCap moved with it).
        {
            uint32_t want = 2048u;
            if (const char* c = std::getenv("IE_DS4_PREFILL_CHUNK"); c && *c)
                want = std::max<uint32_t>(1u, uint32_t(std::atoi(c)));
            if (o.max_seq != want) {
                std::fprintf(stderr, "[ds4] prefill chunk %u -> %u (%s)\n", o.max_seq, want,
                             std::getenv("IE_DS4_PREFILL_CHUNK") ? "$IE_DS4_PREFILL_CHUNK"
                                                                  : "deepseek4 default, DMA-bound chunks");
                o.max_seq = want;
                e->opts_.prefill_chunk = want;
            }
        }
        if (e->ds4_vis_) {
            // An image block (<= 384 rows + 3 pad) must be prefilled in ONE
            // forward(): floor the chunk at 512 for a vision-capable load.
            if (o.max_seq < 512u) {
                std::fprintf(stderr, "[ds4] vision: prefill chunk %u -> 512 (an image block must fit one forward)\n",
                             o.max_seq);
                o.max_seq = 512u;
                e->opts_.prefill_chunk = 512u;
            }
            o.vram_reserved_extra = Ds4Vision::device_bytes();
        }
        o.max_context = opts.max_ctx;
        // Options with no EngineOptions equivalent keep their Ds4Options default
        // of 0/empty, which is what makes them resolve through the DS4_* env vars
        // the runtime already reads ($DS4_PIN_CAP_GB, $DS4_STREAM_SLOTS,
        // $DS4_EXPERT_PRIORITY_FILE, $DS4_EXPERT_PROFILE) — so serving behaves
        // exactly like the test/bench harness. pin_layers has no such fallback
        // inside the runtime, so it is read here (same var the harness uses).
        if (const char* s = std::getenv("DS4_PIN_LAYERS")) {
            const int v = std::atoi(s);
            if (v > 0) o.pin_layers = uint32_t(v);
        }
        if (opts.n_gpus > 1) {
            // Tensor-parallel: n_cards runtimes, each holding
            // expert_ffn / n_cards of EVERY routed expert plus its share of the
            // split non-expert set, driven in lockstep with one cross-card
            // reduction per layer. This is the ONLY supported way to run a sliced
            // load (a lone sliced runtime refuses its own forward).
            Ds4TpOptions to;
            to.base    = o;             // device_ordinal/n_cards/card stay at the
            to.n_cards = opts.n_gpus;   // defaults — load() refuses otherwise
            // $DS4_TP_GPUS ("0,1") pins the card→GPU map, same var the harness
            // uses; empty is the identity map {0..n_cards-1}.
            if (const char* s = std::getenv("DS4_TP_GPUS"); s && *s) {
                std::string cur;
                for (const char* p = s;; ++p) {
                    if (*p == ',' || *p == 0) {
                        if (!cur.empty()) to.device_ordinals.push_back(uint32_t(std::atoi(cur.c_str())));
                        cur.clear();
                        if (*p == 0) break;
                    } else cur.push_back(*p);
                }
                if (to.device_ordinals.size() != to.n_cards) {
                    err = "DS4_TP_GPUS lists " + std::to_string(to.device_ordinals.size()) +
                          " GPU(s) but --gpus is " + std::to_string(to.n_cards);
                    e->ds4_.reset(); return nullptr;
                }
            }
            if (std::getenv("IE_DS4_DRY_RUN")) {
                err = "deepseek4 dry-run (IE_DS4_DRY_RUN): stopped before the runtime load";
                std::fprintf(stderr,
                    "[ds4] DRY RUN: %llu tensors bound | %u layers, %u experts (top-%u), hidden %u,"
                    " vocab %u | TENSOR-PARALLEL over %u card(s) | max_seq %u, max_context %u\n",
                    (unsigned long long)b->model.n_bound(), b->cfg.n_layers, b->cfg.n_experts,
                    b->cfg.n_experts_used, b->cfg.hidden, b->cfg.vocab, to.n_cards,
                    o.max_seq, o.max_context);
                e->ds4_.reset(); return nullptr;
            }
            b->tp = std::make_unique<DeepSeek4TpRuntime>();
            if (auto m = b->tp->load(b->model, to); !m.empty()) {
                err = "deepseek4 tp runtime: " + m; e->ds4_.reset(); return nullptr;
            }
        } else {
            // Single card. $DS4_GPU picks which one (the harness's variable);
            // absent, card 0, like every other single-GPU path.
            if (const char* s = std::getenv("DS4_GPU")) o.device_ordinal = uint32_t(std::atoi(s));
            if (std::getenv("IE_DS4_DRY_RUN")) {
                err = "deepseek4 dry-run (IE_DS4_DRY_RUN): stopped before the runtime load";
                std::fprintf(stderr,
                    "[ds4] DRY RUN: %llu tensors bound | %u layers, %u experts (top-%u), hidden %u,"
                    " vocab %u | SINGLE card, GPU %u | max_seq %u, max_context %u\n",
                    (unsigned long long)b->model.n_bound(), b->cfg.n_layers, b->cfg.n_experts,
                    b->cfg.n_experts_used, b->cfg.hidden, b->cfg.vocab, o.device_ordinal,
                    o.max_seq, o.max_context);
                e->ds4_.reset(); return nullptr;
            }
            b->rt = std::make_unique<DeepSeek4Runtime>();
            if (auto m = b->rt->load(b->model, o); !m.empty()) {
                err = "deepseek4 runtime: " + m; e->ds4_.reset(); return nullptr;
            }
        }
        // Prompt cache (task: DS4 prefix reuse). Before this, deepseek4 was
        // excluded from prefix caching BY OMISSION — there was no guard here, so
        // prompt_cache_on_ stayed false and ds4_forward's `pos == 0 →
        // reset_context()` fired on every request. Turn 10 of a conversation
        // re-prefilled turns 1-9: 2 000 tokens at the measured pp512 = 52.91
        // tok/s is 37.8 s of TTFT (docs/deepseek4/60_CONTINUOUS_BATCHING.md §6.4).
        //
        // The snapshot is model-owned and single-endpoint, following Gemma4 —
        // the DS4 caches are nothing like KvCache/DeltaNetState, so PrefixCache
        // and FleetPrefixCache cannot be reused for them.
        //
        // THE DEPTH CAP IS LOAD-BEARING, NOT A TUNABLE. A snapshot costs
        // 22.55 MiB + 6.88 kB per cached token PER CARD (13.76 before the fp16
        // compressed entries of docs/deepseek4/73 Phase 2), and it is drawn from
        // the same ~2 GiB reserve the expert arena is derived from
        // (`global_mem - resident - 2 GiB`, deepseek4.cpp). At --ctx 200000 an
        // uncapped snapshot would be 2.8 GB and would take the arena with it —
        // and a shrunken arena is measured in decode throughput (residency is
        // what bought 3.79 → 24.80 tok/s). The cap was 8 192 (~135 MB/card)
        // until docs/deepseek4/72 Phase L: an agent conversation is routinely
        // 16-64K tokens and re-prefilling its tail every turn (at ~360 tok/s,
        // 45 s per turn at 24K) is the single largest agentic latency on this
        // path. 65 536 tokens costs at most ~925 MB/card, inside the reserve,
        // and the operator's --ctx bounds it below that. Override either way
        // with $IE_DS4_PROMPT_CACHE_MAX_PREFIX and watch VRAM.
        if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) &&
            !std::getenv("IE_NO_PROMPT_CACHE")) {
            e->ds4_cache_max_prefix_ = std::min<uint32_t>(opts.max_ctx, 65536u);
            if (const char* s = std::getenv("IE_DS4_PROMPT_CACHE_MAX_PREFIX"))
                if (unsigned v = unsigned(std::atoi(s)))
                    e->ds4_cache_max_prefix_ = std::min<uint32_t>(opts.max_ctx, v);
            e->prompt_cache_on_ = true;
            // Host-resident slots (Phase L3): each holds one conversation's state
            // in pinned host memory; $IE_DS4_PROMPT_CACHE_SLOTS sets how many.
            uint32_t n_slots = 4;
            if (const char* s = std::getenv("IE_DS4_PROMPT_CACHE_SLOTS"))
                if (int v = std::atoi(s); v > 0) n_slots = uint32_t(v);
            e->ds4_->slots.resize(n_slots);
            std::fprintf(stderr,
                "[ds4-cache] prompt cache on: %u host slots, prefix depth cap %u tokens (a full-depth snapshot is ~%u MB/card per slot)\n",
                n_slots, e->ds4_cache_max_prefix_,
                unsigned((22.55 * 1048576.0 + 6880.0 * e->ds4_cache_max_prefix_) / 1e6));
        }
        b->logits.resize(b->cfg.vocab);
        e->ds4_vocab_ = b->cfg.vocab;
        e->tp_ids_host_.resize(std::max<uint32_t>(opts.prefill_chunk, 1u));
        e->tp_logits_host_.resize(b->cfg.vocab);
        vocab = b->cfg.vocab;
    } else {
        QwenConfig cfg;
        if (auto m = read_qwen35moe_config(e->gguf_, cfg); !m.empty()) { err = "config: " + m; return nullptr; }
        if (auto m = qwen35moe_shape_check(cfg); !m.empty()) { err = m; return nullptr; }
        if (auto m = e->model_.load(e->alloc_, e->gguf_, cfg); !m.empty()) { err = "model: " + m; return nullptr; }
        cfg = e->model_.config();

        // Caches sized for max_ctx (pattern from tools/ie_bench.cpp).
        const uint32_t L_full = cfg.n_layers / cfg.full_attn_interval;
        const uint32_t L_lin  = cfg.n_layers - L_full;
        {
            KvCacheConfig kvcfg{};
            kvcfg.n_layers_full = L_full;
            kvcfg.n_kv_heads    = cfg.n_kv_heads;
            kvcfg.max_ctx       = opts.max_ctx;
            kvcfg.head_dim      = cfg.head_dim;
            kvcfg.use_int8      = opts.int8_kv;
            if (auto m = e->kv_.init(e->alloc_, kvcfg); !m.empty()) { err = "kv: " + m; return nullptr; }
        }
        if (auto m = e->dn_.init(e->alloc_, DeltaNetStateConfig{
                L_lin, cfg.ssm_n_v_heads, cfg.ssm_head_dim, cfg.ssm_head_dim,
                cfg.ssm_inner * 2, cfg.ssm_conv_kernel}); !m.empty()) {
            err = "dn: " + m; return nullptr;
        }
        // Crown long-ctx oneDNN-MoE lever (DEFAULT-ON for max_ctx>=8192): size the
        // forward workspace to the BIG prefill chunk NOW. ensure_workspace decides
        // whether to allocate the oneDNN MoE buffers + 8192 scratch from its max_T
        // arg, and it only re-runs when max_T grows — so if we sized it to the prompt
        // length at first forward, a prompt in [4096, 8192) would miss the lever (and
        // hit the per-token cliff). Sizing to min(8192,max_ctx) here makes ANY prompt
        // >=4096 engage oneDNN. Opt-out IE_QWEN36_NO_MOE_ONEDNN; explicit
        // IE_QWEN36_MOE_ONEDNN forces it below 8192 (testing).
        uint32_t crown_ws = opts.prefill_chunk;
        if (std::getenv("IE_QWEN36_NO_MOE_ONEDNN") == nullptr &&
            (opts.max_ctx >= 8192u || std::getenv("IE_QWEN36_MOE_ONEDNN")))
            crown_ws = std::max<uint32_t>(crown_ws, std::min<uint32_t>(8192u, opts.max_ctx));
        if (auto m = e->model_.ensure_workspace(crown_ws); !m.empty()) { err = "ws: " + m; return nullptr; }
        if (auto m = e->model_.ensure_attn_partials(opts.max_ctx); !m.empty())  { err = "partials: " + m; return nullptr; }
        // Prompt/KV cache — crown (kQwen35Moe) single-GPU only; PrefixCache::init is
        // typed to QwenConfig. Default-ON; opt out IE_NO_PROMPT_CACHE → byte-identical OFF path.
        if ((opts.prompt_cache || std::getenv("IE_PROMPT_CACHE")) && !std::getenv("IE_NO_PROMPT_CACHE")) {
            PrefixCacheConfig pcfg;
            pcfg.max_prefix_len = opts.max_ctx;   // was 4096 — cache long single-GPU sessions too
            if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_PREFIX"))
                if (unsigned v = unsigned(std::atoi(s))) pcfg.max_prefix_len = v;
            if (auto m = e->prefix_cache_.init(e->alloc_, cfg, pcfg); !m.empty()) {
                err = "prompt-cache: " + m; return nullptr;
            }
            e->prompt_cache_on_ = true;
        }
        vocab = cfg.vocab;
    }
    if (auto m = e->tok_.load_from_gguf(e->gguf_); !m.empty()) { err = "tokenizer: " + m; return nullptr; }

    auto& q = e->alloc_.queue();
    e->d_logits_ = sycl::malloc_device<sycl::half>(vocab, q);
    e->d_ids_    = sycl::malloc_device<int32_t>(opts.max_ctx, q);
    e->d_pick_   = sycl::malloc_device<int32_t>(1, q);
    e->d_recent_ = sycl::malloc_device<int32_t>(512, q);
    if (!e->d_logits_ || !e->d_ids_ || !e->d_pick_ || !e->d_recent_) { err = "device alloc"; return nullptr; }
    // Stop set, keyed FIRST on the Wave-1 template family (a Mistral/DeepSeek
    // GGUF detects as kLlama3/kQwen3Dense but needs its own stop token), then on
    // arch_. Every CURRENT model is kAuto → it keeps its exact arch-based branch.
    using TF = DenseConfig::TemplateFamily;
    const TF tf = is_dense_arch(e->arch_) ? e->dcfg_.template_family : TF::kAuto;
    if (tf == TF::kMistral) {
        // Mistral turns close on </s> (which is also the GGUF eos, caught at
        // sampling); set it explicitly so a non-eos </s> id still stops.
        e->stop_ids_[0] = e->tok_.find_token("</s>");
        e->stop_ids_[1] = -1;
    } else if (tf == TF::kDeepSeek) {
        // R1-Distill assistant turns close on <｜end▁of▁sentence｜> (the GGUF eos,
        // already caught at sampling); set it explicitly for robustness.
        e->stop_ids_[0] = e->tok_.find_token(
            "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>");
        e->stop_ids_[1] = -1;
    } else if (tf == TF::kGranite) {
        // Granite assistant turns close on <|end_of_text|> (=GGUF eos id 0,
        // already caught at sampling); set it explicitly for robustness.
        e->stop_ids_[0] = e->tok_.find_token("<|end_of_text|>");
        e->stop_ids_[1] = -1;
    } else if (tf == TF::kChatML && e->arch_ != ModelArch::kQwen3Dense) {
        // ChatML-template GGUF on a non-Qwen3 dense arch (Phi-4: arch phi3→kLlama3,
        // but its template/eos are ChatML). It would otherwise fall to the kLlama3
        // branch and set absent <|eot_id|>/<|end_of_text|>. Phi-4 closes turns on
        // <|im_end|> (=GGUF eos, already caught at sampling); <|endoftext|> is the
        // model's second EOG token — set BOTH so a non-eos EOG id still stops.
        // Qwen3-dense (also a kChatML template) is EXCLUDED so it keeps its exact
        // prior stop set (<|im_end|> only); adding <|endoftext|>=151643 there would
        // change its behavior. Phi-3.5-mini (also phi3) will share this branch.
        e->stop_ids_[0] = e->tok_.find_token("<|im_end|>");
        e->stop_ids_[1] = e->tok_.find_token("<|endoftext|>");
    } else if (e->arch_ == ModelArch::kLlama3) {
        e->stop_ids_[0] = e->tok_.find_token("<|eot_id|>");
        e->stop_ids_[1] = e->tok_.find_token("<|end_of_text|>");
    } else if (e->arch_ == ModelArch::kGemma4) {
        // Gemma 4 model turns close on <turn|> (id 106); <eos>=1 caught at sampling.
        e->stop_ids_[0] = e->tok_.find_token("<turn|>");
        e->stop_ids_[1] = -1;
    } else if (e->arch_ == ModelArch::kDeepSeek4) {
        // DeepSeek-V4-Flash assistant turns close on <｜end▁of▁sentence｜> — the
        // same literal build_deepseek4_prompt() emits after an assistant turn,
        // and the GGUF eos (already caught at sampling). Set explicitly so a
        // non-eos occurrence of that id still stops, mirroring the kDeepSeek
        // (R1-Distill) branch above.
        e->stop_ids_[0] = e->tok_.find_token(
            "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>");
        e->stop_ids_[1] = -1;
    } else if (e->arch_ == ModelArch::kGlm5Next) {
        e->stop_ids_[0] = e->tok_.find_token("<|user|>");
        e->stop_ids_[1] = e->tok_.find_token("<|observation|>");
    } else if (e->arch_ == ModelArch::kGptOss) {
        // gpt-oss Harmony: the assistant FINAL turn closes on <|return|>=200002 (the
        // GGUF eos, caught at sampling); tool calls close on <|call|>=200012. <|end|>
        // (200007) is NOT a stop — it closes the analysis channel mid-generation.
        e->stop_ids_[0] = e->tok_.find_token("<|call|>");   // 200012
        e->stop_ids_[1] = -1;
    } else {
        e->stop_ids_[0] = e->tok_.find_token("<|im_end|>");
        e->stop_ids_[1] = -1;
    }
    e->tool_call_ids_[0] = e->tok_.find_token("<tool_call>");
    e->tool_call_ids_[1] = e->tok_.find_token("</tool_call>");
    e->think_close_id_   = e->tok_.find_token("</think>");   // P4 B27: GenerateResult::answer_start
    // P4 B35: a Qwen thinking template -- its </think> shows in every decoded reply (the request lanes' detok uses this
    // tokenizer too), so Engine::chat and the server can split the reasoning off there
    if (const auto* ct = e->gguf_.find_kv("tokenizer.chat_template");
        e->think_close_id_ >= 0 && ct && ct->type == GgufValueType::kString && chatml_think_split(e->arch_, ct->as_string())) {
        e->tok_.show_special(e->think_close_id_);
        e->chatml_think_ = true;
    }
    if (e->tool_call_ids_[0] == -1 || e->tool_call_ids_[1] == -1)
        fprintf(stderr, "[ie] warning: model vocab lacks <tool_call> markers;"
                        " tool-call text may lose framing\n");
    // P4 B8: Flash-Next's request lanes (allocated by init_runtime above) go to the shared lanes module; the stop set and the
    // tool-call ids it needs are known only here.
    if (e->q4e_ && e->q4e_->A.n_lanes() > 1) {
        Q4eBundle& b = *e->q4e_;
        // P4 B17: rows (the decoding lanes' steps grouped into one card step each) on by default when both stages can serve
        // them; IE_Q4E_ROWS=0 = the per-lane pipe; IE_Q4E_GROUP_LANES = a fixed group cap (0 / unset = AUTO: one group per
        // card). A group carries at most min(A, B).rows_max() rows (each stage's expert cache holds the group's union).
        std::string rows_why;
        for (uint32_t st = 0; st < b.n_stages() && rows_why.empty(); ++st)
            if (std::string w = b.stage(st).rows_off_reason(); !w.empty()) rows_why = "stage " + std::to_string(st) + ": " + w;
        const char* rv = std::getenv("IE_Q4E_ROWS");
        const bool rows = rows_why.empty() && !(rv && std::string(rv) == "0");
        // (2026-10-23: at the slots the cache keeps once every lazy lane is awake, so a group's expert union always fits)
        uint32_t max_group = b.A.rows_max_floor();
        for (uint32_t st = 1; st < b.n_stages(); ++st) max_group = std::min(max_group, b.stage(st).rows_max_floor());
        uint32_t gcap = 0;
        if (const char* v = std::getenv("IE_Q4E_GROUP_LANES")) gcap = uint32_t(std::clamp(std::atoi(v), 0, int(max_group)));
        auto lm = std::make_unique<Q4eLanesModel>(b, e->tok_, e->stop_ids_, e->tool_call_ids_, e->opts_.prefill_chunk,
                                                  b.A.n_lanes(), rows, rows ? max_group : 1u, gcap);
        if (auto m = lm->init(); !m.empty()) { err = m; return nullptr; }
        std::fprintf(stderr, "[qwen4exp] %u request lanes (lane 0 ctx %u, lanes 1..%u ctx %u; %.2f + %.2f GiB VRAM per extra "
                             "lane, host %.2f GiB): ie serve --parallel decodes them together through the card pipe\n",
                     b.A.n_lanes(), b.A.lane_ctx(0), b.A.n_lanes() - 1, b.A.lane_ctx(1), b.A.lane_bytes() / 1073741824.0,
                     b.B.lane_bytes() / 1073741824.0, lm->host_bytes() / 1073741824.0);
        std::string slots_line;   // every stage's expert slots a layer (2026-11-02: the chain's stages, not only the ends)
        for (uint32_t st = 0; st < b.n_stages(); ++st) slots_line += (st ? " / " : "") + std::to_string(b.stage(st).ecache_slots());
        if (rows) std::fprintf(stderr, "[qwen4exp] lane rows ON: decoding lanes' steps grouped, up to %u rows a card step "
                                       "(%s expert slots/layer), group cap %s (IE_Q4E_ROWS=0 = one lane a step)\n",
                               max_group, slots_line.c_str(),
                               gcap ? std::to_string(gcap).c_str() : "AUTO (one group per card)");
        else std::fprintf(stderr, "[qwen4exp] lane rows OFF (%s): one lane a card step\n",
                          rows_why.empty() ? "IE_Q4E_ROWS=0" : rows_why.c_str());
        LanesServe::Options so;
        if (const char* v = std::getenv("IE_Q4E_MIX_CHUNK")) so.mix_chunk = uint32_t(std::max(0, std::atoi(v)));
        if (const char* v = std::getenv("IE_Q4E_STEP_TRACE")) so.trace = *v == '1';
        // 2026-10-23: the MTP head's rounds on the lanes (Q4eLanesModel::init_draft): a lane that decodes alone drafts with
        // the head and verifies the drafts in one step (the sampled rounds of one lane, exact at any temperature); more
        // decoding lanes share the cards in rows groups as before. IE_Q4E_LANES_MTP=0 = off, IE_Q4E_LANES_MTP_MAX = the lanes.
        if (b.mtp_on && ![] { const char* v = std::getenv("IE_Q4E_LANES_MTP"); return v && *v == '0'; }()) {
            if (auto m = lm->init_draft(b.mtp_k); !m.empty()) std::fprintf(stderr, "[qwen4exp] lanes MTP OFF: %s\n", m.c_str());
            else {
                so.draft = true;
                so.draft_max = 1;
                if (const char* v = std::getenv("IE_Q4E_LANES_MTP_MAX")) so.draft_max = uint32_t(std::clamp(std::atoi(v), 1, int(b.A.n_lanes())));
                std::fprintf(stderr, "[qwen4exp] lanes MTP ON: rounds of %u rows (the head's %u drafts + the lane's next input) while at "
                                     "most %u lane(s) decode; the head's state per lane %.0f MiB at ctx %u on card 1, lazy "
                                     "(IE_Q4E_LANES_MTP=0 = off, IE_Q4E_LANES_MTP_MAX = the lanes)\n",
                             b.mtp_k + 1, b.mtp_k, so.draft_max, b.B.mtp_lane_bytes(b.B.lane_ctx(1)) / 1048576.0, b.B.lane_ctx(1));
            }
        } else if (b.mtp_on) std::fprintf(stderr, "[qwen4exp] lanes MTP OFF (IE_Q4E_LANES_MTP=0)\n");
        // 2026-10-23: images on the lanes (the tower placed at the load; Q4eLanesModel::prefix_prepare stages a request's)
        if (e->qvis_tower_ && e->qvis_tower_->gpu_resident())
            std::fprintf(stderr, "[vision] Flash-Next: images on all %u request lanes, tower resident on card %u (%s)\n", b.A.n_lanes(),
                         b.vis_card0 ? 0u : b.tail_card, e->qvis_mmproj_.c_str());
        else
            std::fprintf(stderr, "[vision] Flash-Next: images refused on the request lanes (no mmproj at the load: --mmproj, IE_MMPROJ, or "
                                 "mmproj*.gguf beside the model)\n");
        b.lanes = std::move(lm);
        b.serve = std::make_unique<LanesServe>(*b.lanes, so);
    }
    // P4 B10: the crown split's request lanes (allocated in the load branch) go to the shared lanes module.
    if (e->qwen35moe_split_ && e->qwen35moe_split_model_.n_lanes() > 1)
        if (auto m = e->q35m_lanes_init(); !m.empty()) { err = m; return nullptr; }
    // P4 B18: the 27B split's request lanes likewise
    if (e->qwen35_split_ && e->qwen35_split_model_.n_lanes() > 1)
        if (auto m = e->q27_lanes_init(); !m.empty()) { err = m; return nullptr; }
    if (e->tp_ && e->tp_model_.n_lanes() > 1)   // the dense request lanes
        if (auto m = e->dense_lanes_init(); !m.empty()) { err = m; return nullptr; }
    // P4 B45: the Qwen3.8 vision projector's path, known at load so /props "vision" and Engine::chat's refusal can read it
    // (the tower itself loads at the first image unless --mmproj asked for it at load: Flash-Next here, the 27B in its branch).
    if (e->q4e_ || e->qwen35_split_ || e->qwen35moe_split_) {
        e->qvis_resolve_mmproj();
        if (e->q4e_ && !opts.mmproj.empty())
            if (auto m = e->qvis_upload_tower(); !m.empty()) { err = m; return nullptr; }
        if (e->qwen35_split_ || e->qwen35moe_split_) {
            // 2026-10-21: the request lanes take images too (the 27B's, then the crown's)
            const bool lanes27 = (e->q27_ && e->q27_->serve) || (e->q35m_ && e->q35m_->serve);
            const bool resident = e->qvis_tower_ && e->qvis_tower_->gpu_resident();
            const uint32_t nl = e->qwen35_split_ ? e->qwen35_split_model_.n_lanes() : e->qwen35moe_split_model_.n_lanes();
            const std::string where = lanes27 ? "images on all " + std::to_string(nl) + " request lanes"
                                              : std::string("images at --parallel 1");
            const std::string state = e->qvis_mmproj_.empty()
                ? std::string("no mmproj (images refused: --mmproj <mmproj-F16.gguf> or IE_MMPROJ enables them)")
                : lanes27 && !resident
                ? "images refused on the request lanes: the tower must load at start (--mmproj " + e->qvis_mmproj_ + ")"
                : where + (e->qvis_tower_ ? ", tower resident (" : ", tower loads at the first image (") + e->qvis_mmproj_ + ")";
            std::fprintf(stderr, "[vision] %s split: %s\n", e->qwen35_split_ ? "27B" : "35B-A3B", state.c_str());
        }
    }
    // P4 B30: the archs (and loads) without request lanes serve one request at a time under auto; the lanes archs picked above
    if (e->opts_.parallel == kLanesAuto) {
        e->opts_.parallel = 1;
        const auto* a = e->gguf_.find_kv("general.architecture");
        std::fprintf(stderr, "%s\n", lanes_auto_line(a ? std::string(a->as_string()).c_str() : "this model", 1, 0,
                                                     "no request lanes for this arch on this load").c_str());
    }
    return e;
}

sycl::event Engine::ds4_forward(sycl::queue& q, const int32_t* ids, uint32_t T,
                                uint32_t pos) {
    // Host-bounce, like every fleet path: `ids` is a device pointer into d_ids_,
    // the runtime wants host ids and writes host logits. Two differences from the
    // others: the logits arrive fp32 (the whole deepseek4 activation path is
    // fp32) so they are narrowed into tp_logits_host_ for the shared fp16 GPU
    // sampler, and the per-layer caches are cleared HERE at pos==0 — the runtime
    // has no reset_kv flag, it has reset_context().
    if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
    alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
    if (pos == 0) {
        if (ds4_->tp) { ds4_->tp->reset_context(); ds4_->tp->clear_vision(); }
        else          { ds4_->rt->reset_context(); ds4_->rt->clear_vision(); }
        if (ds4_vis_active_) ds4_apply_vision();
    }
    const uint32_t V = ds4_vocab_;
    if (ds4_->logits.size() < V)      ds4_->logits.resize(V);
    if (tp_logits_host_.size() < V)   tp_logits_host_.resize(V);
    const std::string m =
        ds4_->tp ? ds4_->tp->forward(tp_ids_host_.data(), T, pos, ds4_->logits.data(),
                                     /*last_only=*/true)
                 : ds4_->rt->forward(tp_ids_host_.data(), T, pos, ds4_->logits.data(),
                                     /*last_only=*/true);
    if (!m.empty()) {
        std::fprintf(stderr, "deepseek4 forward: %s\n", m.c_str());
        if (ds4_err_.empty()) ds4_err_ = m;   // latched; generate() stops on it
    }
    for (uint32_t v = 0; v < V; ++v) tp_logits_host_[v] = sycl::half(ds4_->logits[v]);
    return q.memcpy(d_logits_, tp_logits_host_.data(), uint64_t(V) * sizeof(sycl::half));
}

// ---- Qwen3.8 vision (Flash-Next + the 27B split; the header's note) ----------------
std::string Engine::qvis_resolve_mmproj() {
    if (!qvis_mmproj_.empty()) return qvis_mmproj_;
    if (!opts_.mmproj.empty()) return qvis_mmproj_ = opts_.mmproj;            // P4 B45: --mmproj
    if (const char* mp = std::getenv("IE_MMPROJ")) return qvis_mmproj_ = mp;
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(model_path_).parent_path();
    for (const auto* cand : {"mmproj-F16.gguf", "mmproj-BF16.gguf"}) {
        if (fs::exists(dir / cand)) return qvis_mmproj_ = (dir / cand).string();
        if (fs::exists(dir.parent_path() / cand)) return qvis_mmproj_ = (dir.parent_path() / cand).string();
    }
    // P4 B45 step 2: any mmproj*.gguf beside the model or one dir up (the 35B Distill repo ships
    // mmproj-Qwen3.8-35B-A3B-F16.gguf), an F16 first, then a BF16, else the first by name.
    for (const fs::path& d : {dir, dir.parent_path()}) {
        std::error_code ec;
        std::vector<std::string> cands;
        for (const auto& ent : fs::directory_iterator(d, ec)) {
            const std::string n = ent.path().filename().string();
            if (n.rfind("mmproj", 0) == 0 && n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0) cands.push_back(n);
        }
        if (cands.empty()) continue;
        std::sort(cands.begin(), cands.end());
        auto has = [](const std::string& n, const char* tag) { return n.find(tag) != std::string::npos; };
        for (const char* tag : {"F16", "f16", "BF16", "bf16"})
            for (const std::string& n : cands) if (has(n, tag)) return qvis_mmproj_ = (d / n).string();
        return qvis_mmproj_ = (d / cands.front()).string();
    }
    return {};
}

DeviceAllocator* Engine::qvis_alloc() {
    if (q4e_) return q4e_->split && !q4e_->vis_card0 ? &q4e_->a1 : &alloc_;   // Flash-Next: the tail stage's card (2026-10-23: card 0 beside the head's bank on card 1)
    if (qwen35_split_) return &fleet_.dev(qwen35_split_model_.head_dev());   // the 27B split: the head card (card 1)
    if (qwen35moe_split_) return &fleet_.dev(qwen35moe_split_model_.head_dev());   // the crown split: likewise (step 2)
    return nullptr;
}

std::string Engine::qvis_load_tower() {
    if (qvis_tower_) return {};
    if (qvis_resolve_mmproj().empty())
        return "vision: no mmproj (pass --mmproj <mmproj-F16.gguf>, set IE_MMPROJ, or put mmproj-F16.gguf / mmproj-BF16.gguf beside the model)";
    auto v = std::make_unique<Qwen4Vision>();
    if (auto e = v->load(qvis_mmproj_); !e.empty()) return "vision: " + e;
    // The projector must emit this model's width: the tower is one class for the family, mm.2 is the model's.
    const uint32_t hidden = q4e_ ? q4e_->cfg.hidden
                          : qwen35_split_ ? qwen35_split_model_.config().dense.hidden
                          : qwen35moe_split_ ? qwen35moe_split_model_.config().hidden : 0u;
    if (hidden == 0) return "vision: this load has no model to splice into";
    if (v->out_d() != hidden)
        return "vision: " + qvis_mmproj_ + " projects to " + std::to_string(v->out_d()) + " but this model's hidden size is " +
               std::to_string(hidden) + " (2560 = Flash-Next, 5120 = the 27B, 2048 = the 35B-A3B)";
    qvis_tower_ = std::move(v);
    std::fprintf(stderr, "[vision] loaded %s (projector out %u, %.2f GiB of f16 weights on the card)\n", qvis_mmproj_.c_str(),
                 qvis_tower_->out_d(), qvis_tower_->gpu_weight_bytes() / 1073741824.0);
    return {};
}

std::string Engine::qvis_upload_tower() {
    if (auto e = qvis_load_tower(); !e.empty()) return e;
    DeviceAllocator* va = qvis_alloc();
    if (!va) return "vision: this load has no vision card";
    if (qvis_tower_->gpu_resident()) return {};
    if (auto e = qvis_tower_->upload_gpu(*va); !e.empty()) return "vision: " + e;
    const std::string where = qwen35_split_ ? "card " + std::to_string(qwen35_split_model_.head_dev())
                            : qwen35moe_split_ ? "card " + std::to_string(qwen35moe_split_model_.head_dev())
                            : std::string(q4e_ && q4e_->split ? (q4e_->vis_card0 ? "card 0 (the head's bank is on card 1)" : "the tail stage's card")
                                                              : "the model's card");
    std::fprintf(stderr, "[vision] tower on %s: %.2f GiB weights + up to %.2f GiB encode scratch (%u-patch cap)\n", where.c_str(),
                 qvis_tower_->gpu_weight_bytes() / 1073741824.0,
                 qvis_tower_->gpu_scratch_bytes(kVisMaxPatches) / 1073741824.0, kVisMaxPatches);
    return {};
}

std::string Engine::qvis_encode(const std::vector<int32_t>& ids, std::vector<QvisPendingImage>& imgs, std::vector<float>& rows,
                                std::vector<std::pair<uint32_t, uint32_t>>& spans, std::vector<uint64_t>& hash,
                                std::vector<int32_t>& pos3, int32_t& delta) {
    std::lock_guard<std::mutex> lk(qvis_mu_);   // one tower, one encode scratch
    if (auto e = qvis_upload_tower(); !e.empty()) return e;   // lazy (no --mmproj): the first image loads + uploads
    DeviceAllocator& va = *qvis_alloc();
    // The image-pad id: Flash-Next's PLE key when the GGUF has one, else the vocabulary's <|image_pad|> -- the token chat()'s
    // pad-run rewrite renders (248056 in every Qwen3.8 vocabulary).
    int32_t pad = q4e_ && q4e_->cfg.ple_image_token ? int32_t(q4e_->cfg.ple_image_token) : -1;
    if (pad < 0) {
        const auto pid = tok_.encode("<|image_pad|>", /*allow_special=*/true);
        if (pid.size() != 1) return "vision: the vocabulary has no <|image_pad|> token";
        pad = pid[0];
    }
    // Pad runs in prompt order must match the pending images one-to-one.
    rows.clear();
    spans.clear();
    hash.clear();
    std::vector<Qwen4VisGrid> grids;
    size_t img = 0;
    for (uint32_t t = 0; t < ids.size(); ) {
        if (ids[t] != pad) { ++t; continue; }
        uint32_t n = 0;
        while (t + n < ids.size() && ids[t + n] == pad) ++n;
        if (img >= imgs.size())
            return "vision: more image_pad runs than attached images";
        auto& im = imgs[img];
        const uint32_t gh2 = im.H / 32, gw2 = im.W / 32;
        if (n != gh2 * gw2)
            return "vision: image_pad run length mismatch (client-injected pads?)";
        std::vector<float> emb;
        if (auto e = qvis_tower_->encode_gpu(va, im.px.data(), im.H, im.W, emb);
            !e.empty()) return "vision encode: " + e;
        spans.push_back({t, n});
        {   // P4 B62: the image's identity for the restart points (its pad ids cannot tell one image from another)
            uint64_t h = 0xCBF29CE484222325ull ^ (uint64_t(im.H) << 32 | im.W);
            const unsigned char* pb = reinterpret_cast<const unsigned char*>(im.px.data());
            const size_t nb = im.px.size() * sizeof(float);
            for (size_t i = 0; i + 8 <= nb; i += 8) { uint64_t w; std::memcpy(&w, pb + i, 8); h = (h ^ w) * 0x100000001B3ull; h ^= h >> 29; }
            hash.push_back(h);
        }
        grids.push_back({t, gh2, gw2});
        rows.insert(rows.end(), emb.begin(), emb.end());
        ++img;
        t += n;
    }
    if (img != imgs.size())
        return "vision: fewer image_pad runs than attached images";
    qwen4_build_mrope3(uint32_t(ids.size()), grids, pos3, delta);
    return {};
}

std::string Engine::qvis_stage(const std::vector<int32_t>& ids) {
    if (auto e = qvis_encode(ids, qvis_pending_, qvis_rows_, qvis_spans_, qvis_hash_, qvis_pos3_, qvis_delta_); !e.empty())
        return e;
    qvis_pending_.clear();
    qvis_active_ = true;
    return {};
}

std::string Engine::qvis_apply() {
    if (!qvis_active_) return {};
    const uint32_t np = uint32_t(qvis_pos3_.size() / 3);
    std::string first;
    if (q4e_) {
        const uint32_t H = q4e_->cfg.hidden;
        size_t row = 0;
        for (const auto& [t0, n] : qvis_spans_) {
            if (auto e = q4e_->A.set_vision(qvis_rows_.data() + row * H, t0, n); !e.empty()) {
                if (q4e_err_.empty()) q4e_err_ = e;   // (the Flash-Next latch generate() checks after the prefill)
                if (first.empty()) first = e;
            }
            row += n;
        }
        q4e_->A.set_mrope(qvis_pos3_.data(), np, qvis_delta_);
        for (auto& M : q4e_->mid) M->set_mrope(qvis_pos3_.data(), np, qvis_delta_);   // (2026-11-02: every stage ropes its layers)
        if (q4e_->split) q4e_->B.set_mrope(qvis_pos3_.data(), np, qvis_delta_);
    } else if (qwen35_split_) {   // P4 B45: one model object holds both cards' staging
        const uint32_t H = qwen35_split_model_.config().dense.hidden;
        size_t row = 0;
        for (const auto& [t0, n] : qvis_spans_) {
            if (auto e = qwen35_split_model_.set_vision(qvis_rows_.data() + row * H, t0, n); !e.empty() && first.empty()) first = e;
            row += n;
        }
        qwen35_split_model_.set_mrope(qvis_pos3_.data(), np, qvis_delta_);
    } else if (qwen35moe_split_) {   // step 2: the crown, the same contract
        const uint32_t H = qwen35moe_split_model_.config().hidden;
        size_t row = 0;
        for (const auto& [t0, n] : qvis_spans_) {
            if (auto e = qwen35moe_split_model_.set_vision(qvis_rows_.data() + row * H, t0, n); !e.empty() && first.empty()) first = e;
            row += n;
        }
        qwen35moe_split_model_.set_mrope(qvis_pos3_.data(), np, qvis_delta_);
    }
    return first;
}

// ---- DeepSeek-V4-Flash-Vision-Exp ---------------------------------------
// Placeholder token: the official tokenizer names id 129264 `<｜deepseek_image｜>`;
// the GGUF vocab (converted from the 0731 tokenizer) labels the same id
// `<｜image2｜>`. chat() emits whatever text the loaded vocab has for the id.
static constexpr int32_t kDs4ImagePlaceholderId = 129264;

std::string Engine::ds4_expand_vision(std::vector<int32_t>& ids) {
    ds4_vis_spans_.clear();
    ds4_vis_rows_.clear();
    std::vector<int32_t> out;
    out.reserve(ids.size() + size_t(ds4_pending_imgs_.size()) * (kDs4VisMaxTok + 4));
    size_t img = 0;
    for (int32_t id : ids) {
        if (id != kDs4ImagePlaceholderId) { out.push_back(id); continue; }
        if (img >= ds4_pending_imgs_.size())
            return "vision: more image placeholders in the prompt than attached images";
        Ds4PendingImage& im = ds4_pending_imgs_[img++];
        const uint32_t start = uint32_t(out.size());
        ds4_vis_build_block(im.geom.n_llm_h, im.geom.n_llm_w, start, im.types, im.perm);
        if (im.types.size() > opts_.prefill_chunk)
            return "vision: image block of " + std::to_string(im.types.size()) +
                   " rows exceeds the prefill chunk " + std::to_string(opts_.prefill_chunk);
        const uint32_t compress_pad = kDs4VisPadTo - 1 - start % kDs4VisPadTo;
        ds4_vis_spans_.push_back({start, uint32_t(im.types.size()), compress_pad});
        // Every block row carries the placeholder id: the embedding row is
        // overwritten by the splice and the routers never hash an image row.
        out.insert(out.end(), im.types.size(), kDs4ImagePlaceholderId);
    }
    if (img != ds4_pending_imgs_.size())
        return "vision: fewer image placeholders in the prompt than attached images";
    ids.swap(out);
    ds4_vis_active_ = true;
    return {};
}

std::string Engine::ds4_stage_vision() {
    if (!ds4_vis_) return "vision: no sidecar loaded";
    ds4_vis_rows_.clear();
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t n_patches = 0;
    for (Ds4PendingImage& im : ds4_pending_imgs_) {
        n_patches += (im.H / kDs4VisPatch) * (im.W / kDs4VisPatch);
        std::vector<float> aligned, rows;
        if (auto e = ds4_vis_->encode_gpu(alloc_, im.px.data(), im.H, im.W, aligned); !e.empty())
            return "vision encode: " + e;
        if (auto e = ds4_vis_->assemble_rows(aligned, im.types, im.perm, rows); !e.empty())
            return "vision rows: " + e;
        ds4_vis_rows_.insert(ds4_vis_rows_.end(), rows.begin(), rows.end());
    }
    std::fprintf(stderr, "[vision] %zu image(s), %u patches, %zu rows encoded in %.0f ms\n",
                 ds4_pending_imgs_.size(), n_patches, ds4_vis_rows_.size() / size_t(ds4_->cfg.hidden),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    ds4_pending_imgs_.clear();
    return {};
}

void Engine::ds4_apply_vision() {
    if (!ds4_ || !ds4_vis_active_) return;
    const uint32_t H = ds4_->cfg.hidden;
    size_t row = 0;
    for (const Ds4VisSpan& sp : ds4_vis_spans_) {
        const float* rows = ds4_vis_rows_.data() + row * H;
        const std::string e = ds4_->tp ? ds4_->tp->set_vision(rows, sp.t0, sp.n, sp.start_off)
                                       : ds4_->rt->set_vision(rows, sp.t0, sp.n, sp.start_off);
        if (!e.empty() && ds4_err_.empty()) ds4_err_ = e;
        row += sp.n;
    }
}

sycl::event Engine::glm5_forward(sycl::queue& q,const int32_t* ids,uint32_t T,uint32_t pos) {
    if(!glm5_err_.empty()) return {};
    tp_ids_host_.resize(T);
    q.memcpy(tp_ids_host_.data(),ids,uint64_t(T)*sizeof(int32_t)).wait();
    // a new sequence rewrites the rows the prompt cache's copy stands on
    if(pos==0) { glm5_->A.reset_state(); if(glm5_->split) glm5_->B.reset_state(); glm5_->drop(); }
    if(T==1 && glm5_->dr.live) {   // a decode step through the MTP pipelined draft
        tp_logits_host_.resize(glm5_vocab_);
        if(auto m=glm5_->draft_step(tp_ids_host_[0],pos,tp_logits_host_.data());!m.empty()) { glm5_err_=m;return {}; }
        return glm5_host_logits(q);
    }
    if(auto m=glm5_->fwd(tp_ids_host_.data(),T,pos);!m.empty()) { glm5_err_=m;return {}; }
    return glm5_logits(q);
}

// The tail stage's last-row logits -> d_logits_ (the engine's sampler), refusing non-finite ones.
sycl::event Engine::glm5_logits(sycl::queue& q) {
    auto& tail=glm5_->split?glm5_->B:glm5_->A;
    tp_logits_host_.resize(glm5_vocab_);
    tail.queue().memcpy(tp_logits_host_.data(),tail.logits(),uint64_t(glm5_vocab_)*2).wait();
    return glm5_host_logits(q);
}

sycl::event Engine::glm5_host_logits(sycl::queue& q) {
    for(auto v:tp_logits_host_) if(!std::isfinite(float(v))) {glm5_err_="non-finite logits";return {};}
    return q.memcpy(d_logits_,tp_logits_host_.data(),uint64_t(glm5_vocab_)*2);
}

sycl::event Engine::q4e_forward(sycl::queue& q, const int32_t* ids, uint32_t T,
                                uint32_t pos) {
    // Host-bounce like ds4_forward: device ids in, model-owned state, fp16
    // logits bounced from the tail card into the engine's sampler buffer.
    if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
    alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
    if (pos == 0) {
        q4e_->reset_all();
        qvis_apply();   // reset just wiped staging; re-arm for this request
    }
    const uint32_t V = q4e_vocab_;
    if (tp_logits_host_.size() < V) tp_logits_host_.resize(V);
    Q4eBundle& b = *q4e_;
    Qwen4ExpModel& tail = b.split ? b.B : b.A;
    if (T == 1 && q4e_look_step_) {   // P4 B56: a decode step through the bundle's lookup step
        if (std::string m = b.look_step(tp_ids_host_[0], pos, opts_.max_ctx, tp_logits_host_.data()); !m.empty()) {
            std::fprintf(stderr, "qwen4exp look step: %s\n", m.c_str());
            if (q4e_err_.empty()) q4e_err_ = m;
        }
        return q.memcpy(d_logits_, tp_logits_host_.data(), uint64_t(V) * sizeof(sycl::half));
    }
    std::string m = b.fwd(tp_ids_host_.data(), T, pos);
    if (!m.empty()) {
        std::fprintf(stderr, "qwen4exp forward: %s\n", m.c_str());
        if (q4e_err_.empty()) q4e_err_ = m;
    } else {
        tail.queue().memcpy(tp_logits_host_.data(), tail.logits(),
                            uint64_t(V) * sizeof(sycl::half)).wait();
    }
    return q.memcpy(d_logits_, tp_logits_host_.data(), uint64_t(V) * sizeof(sycl::half));
}

Engine::~Engine() {
    // Stop the joint-step scheduler before any device teardown.
    if (stepper_.th.joinable()) {
        {
            std::lock_guard<std::mutex> l(stepper_.mu);
            stepper_.shutdown = true;
        }
        stepper_.cv.notify_all();
        stepper_.th.join();
    }
    // The DeltaNet ladder's copies come from fleet_'s per-card allocators, and ladder_ is declared before fleet_: left to
    // the member order it outlives them (the 27B's exit segfaulted in sycl::free on a dead queue). Free them while the cards
    // are alive.
    ladder_.free_all();
    if (stepper_.d_pick || stepper_.d_recent) {
        sycl::queue& hq = qwen35_split_model_.fleet()
            ? qwen35_split_model_.fleet()->dev(qwen35_split_model_.head_dev()).queue()
            : alloc_.queue();
        if (stepper_.d_pick)   sycl::free(stepper_.d_pick, hq);
        if (stepper_.d_recent) sycl::free(stepper_.d_recent, hq);
    }
    if (!alloc_.ready()) return;
    auto& q = alloc_.queue();
    // Free the dspark drafter (device weights + scratch) while alloc_ is still live.
    dspark_drafter_.reset();
    if (d_logits_) sycl::free(d_logits_, q);
    if (d_ids_)    sycl::free(d_ids_, q);
    if (d_pick_)   sycl::free(d_pick_, q);
    if (d_recent_) sycl::free(d_recent_, q);
}

void Engine::stepper_spawn_() {
    stepper_.slots.assign(opts_.parallel, {});
    sycl::queue& hq = qwen35_split_model_.fleet()
                          ->dev(qwen35_split_model_.head_dev()).queue();
    stepper_.d_pick   = sycl::malloc_device<int32_t>(opts_.parallel, hq);
    stepper_.d_recent = sycl::malloc_device<int32_t>(512, hq);
    if (!stepper_.d_pick || !stepper_.d_recent) {
        // ~2 KB — failure here means the card is beyond full anyway. Without
        // the scratch the stepper cannot sample; run without banks instead
        // (generate() falls back to the time-slice path when n_slot_banks()==0).
        std::fprintf(stderr, "[batch] stepper scratch alloc failed — "
                             "falling back to time-slice scheduling\n");
        qwen35_split_model_.free_slot_banks();
        return;
    }
    stepper_.th = std::thread([this] { stepper_loop_(); });
}

void Engine::stepper_loop_() {
    auto& model = qwen35_split_model_;
    const uint32_t V = model.config().dense.vocab;
    sycl::queue& hq = model.fleet()->dev(model.head_dev()).queue();
    constexpr uint32_t kMaxRepeatWindow = 512;
    struct RowCtx {
        SamplingParams sp;
        uint64_t rng;
        uint32_t step;
        uint32_t nw;
        int32_t  win[kMaxRepeatWindow];
    };
    std::vector<RowCtx>   rows;
    std::vector<uint32_t> idx, banks, poss;
    std::vector<int32_t>  toks, picks;

    std::unique_lock<std::mutex> lk(stepper_.mu);
    for (;;) {
        stepper_.cv.wait(lk, [&] {
            if (stepper_.shutdown) return true;
            for (auto& s : stepper_.slots)
                if (s.running && !s.finished) return true;
            return false;
        });
        if (stepper_.shutdown) return;

        // Build the step group + snapshot everything sampling needs, so no
        // slot field is touched outside the lock.
        idx.clear(); banks.clear(); poss.clear(); toks.clear(); rows.clear();
        for (uint32_t i = 0; i < stepper_.slots.size(); ++i) {
            auto& s = stepper_.slots[i];
            if (!s.running || s.finished) continue;
            if (s.want_stop) {
                s.finished = true;
                s.finish_reason = "abort";
                continue;
            }
            idx.push_back(i);
            banks.push_back(i);          // bank id == slot index
            poss.push_back(s.pos);
            toks.push_back(s.pending);
            RowCtx rc;
            rc.sp = s.sp; rc.rng = s.rng; rc.step = s.made;
            rc.nw = 0;
            if (s.sp.repeat_penalty != 1.0f || s.sp.presence_penalty != 0.f || s.sp.frequency_penalty != 0.f) {
                const uint32_t total = uint32_t(s.hist.size());
                rc.nw = std::min({s.sp.repeat_window, total, kMaxRepeatWindow});
                for (uint32_t k = 0; k < rc.nw; ++k)
                    rc.win[k] = s.hist[total - rc.nw + k];
            }
            rows.push_back(rc);
        }
        if (idx.empty()) { stepper_.cv.notify_all(); continue; }
        lk.unlock();

        gate_.acquire();
        std::string err = model.forward_slots(uint32_t(idx.size()), toks.data(),
                                              poss.data(), banks.data(),
                                              /*out_logits_host=*/nullptr);
        picks.assign(idx.size(), 0);
        if (err.empty()) {
            sycl::half* lg = model.slot_logits_dev();
            for (size_t r = 0; r < idx.size(); ++r) {
                const RowCtx& rc = rows[r];
                sycl::half* row = lg + r * uint64_t(V);
                if (rc.nw > 0) {
                    model.fleet()->dev(model.head_dev()).h2d_async(stepper_.d_recent, rc.win, rc.nw * sizeof(int32_t));
                    sampling_penalties(hq, row, V, stepper_.d_recent, rc.nw,
                                       rc.sp.repeat_penalty, rc.sp.presence_penalty, rc.sp.frequency_penalty);
                }
                sample_softmax_topk_topp(hq, row, stepper_.d_pick + r, V,
                                         rc.sp.temperature, rc.sp.top_k,
                                         rc.sp.top_p, rc.sp.min_p,
                                         rc.rng + rc.step);
            }
            model.fleet()->dev(model.head_dev()).d2h(picks.data(), stepper_.d_pick, idx.size() * sizeof(int32_t));
        }
        gate_.release();

        lk.lock();
        for (size_t r = 0; r < idx.size(); ++r) {
            auto& s = stepper_.slots[idx[r]];
            if (!err.empty()) {
                s.finished = true;
                s.finish_reason = "error: slot-step: " + err;
                continue;
            }
            const int32_t pick = picks[r];
            s.pos  += 1;
            s.made += 1;
            // Solo-loop semantics: EOS/stop tokens end the generation WITHOUT
            // being delivered; any other pick is delivered, then the budget
            // check may end it with "length".
            if (!s.sp.ignore_eos &&
                (pick == tok_.eos_token_id() || pick == stop_ids_[0] ||
                 pick == stop_ids_[1])) {
                s.finished = true;
                s.finish_reason = "stop";
                continue;
            }
            s.hist.push_back(pick);
            s.pending = pick;
            s.outbox.push_back(pick);
            if (s.made >= s.budget) {
                s.finished = true;
                s.finish_reason = "length";
            }
        }
        stepper_.cv.notify_all();
    }
}

namespace {
// Restore the longest cached prefix into a multi-GPU hybrid model's per-card
// KvCache + DeltaNetState. Returns the restored depth M (>0) on FULL success; 0
// on a miss OR any per-card failure — the caller then does a clean pos=0 full
// prefill, which resets every card via reset_kv=(pos==0), wiping any half-restore.
// Shared by the 80B-next and crown-Q8-split paths (identical per-card contract).
template <class Model>
uint32_t fleet_cache_restore(Model& m, FleetPrefixCache& cache,
                             const std::vector<int32_t>& ids, const char* tag, double* restore_ms = nullptr,
                             bool* cold_reset_done = nullptr) {
    if (cold_reset_done) *cold_reset_done = false;
    auto hit = cache.find_longest_match(ids);
    if constexpr (std::is_same_v<Model, Qwen35SplitModel>) {
        if (cache.cold_enabled()) {
            const auto start = std::chrono::steady_clock::now();
            uint32_t restored = 0;
            if (cache.restore_cold_if_deeper(m, ids, hit.match_len, restored)) {
                if (restore_ms) *restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
                if (cold_reset_done) *cold_reset_done = restored == 0;
                return restored; // zero only after a checked two-shard reset; never try another hit
            }
        }
    }
    const uint32_t cap = uint32_t(ids.size()) - 1;   // always leave >=1 token to prefill
    const uint32_t M   = std::min<uint32_t>(hit.match_len, cap);
    if (!(M > 0 && hit.kv && hit.dn)) return 0;
    // DeltaNet safety: dn_state.copy_from restores the FULL recurrent state at the
    // snapshot depth (== hit.match_len) — it has no positional prefix, so KV must land
    // at that SAME depth. If `cap` clamped M below match_len (the exact full-length
    // repeat, match_len == ids.size()), restoring KV@M with DN@match_len would
    // double-apply the last token in the recurrence → corrupt state. Skip (full
    // prefill) for DeltaNet-bearing models; KV-only models are position-keyed and safe.
    if (M < hit.match_len)
        for (uint32_t d = 0; d < m.n_devices(); ++d)
            if (m.dev_has_dn(d)) return 0;
    DeviceFleet* fleet = m.fleet();
    std::string emsg;
    using Clock = std::chrono::steady_clock;
    const auto start = restore_ms ? Clock::now() : Clock::time_point{};
    for (uint32_t dev = 0; dev < m.n_devices(); ++dev) {
        sycl::queue& dq = fleet->dev(dev).queue();
        if (m.dev_has_kv(dev)) {
            if (!(*hit.kv)[dev]) { emsg = "missing kv snapshot"; break; }
            if (auto e = m.kv_cache(dev).copy_prefix_from(dq, *(*hit.kv)[dev], M); !e.empty()) { emsg = e; break; }
        }
        if (m.dev_has_dn(dev)) {
            if (!(*hit.dn)[dev]) { emsg = "missing dn snapshot"; break; }
            if (auto e = m.dn_state(dev).copy_from(dq, *(*hit.dn)[dev]); !e.empty()) { emsg = e; break; }
        }
    }
    if (restore_ms) *restore_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (emsg.empty()) return M;
    std::fprintf(stderr, "[%s] restore failed (%s); full prefill\n", tag, emsg.c_str());
    return 0;
}

// Phase 1b: per-slot suspend/resume state for a mid-flight generation on the
// 27B split path. Suspended state goes to HOST RAM, not VRAM: at agent depth a
// suspended slot's KV is ~0.7 GB/card and up to 3 slots may be suspended at
// once, which does not fit beside a live long-ctx cache; host RAM absorbs it
// and the PCIe round-trip on in-order queues is cheap relative to a decode
// slice. Slot-owned (never in the LRU prompt-cache trie), so an active
// generation can never be evicted. Vectors resize exactly per stash (capacity
// is retained, so steady-state stashes do not reallocate).
struct HostSlotStash {
    struct Card {
        std::vector<uint8_t> k, v;      // [L_full][n_kv_h][depth][head_dim] fp16, packed
        std::vector<uint8_t> dns, dnc;  // DeltaNet fp32 state + fp16 conv, flat
    };
    std::vector<Card> cards;
    uint32_t depth = 0;

    // Snapshot the model's live per-card state at depth N (state covers tokens
    // [0..N)). K/V rows are copied per (layer, kv_head) slice — the live cache
    // is strided by max_ctx, the stash packs by N. int8-kv is not supported
    // (--parallel>1 + --int8-kv is refused at CLI parse). Returns "" on
    // success; on failure depth stays 0 and the live state is untouched.
    template <class Model>
    std::string stash(Model& m, uint32_t N) {
        depth = 0;
        DeviceFleet* fleet = m.fleet();
        cards.resize(m.n_devices());
        for (uint32_t dev = 0; dev < m.n_devices(); ++dev) {
            sycl::queue& q = fleet->dev(dev).queue();
            Card& c = cards[dev];
            if (m.dev_has_kv(dev)) {
                const KvCacheConfig& kc = m.kv_cache(dev).config();
                if (kc.use_int8) return "slot stash: int8-kv unsupported";
                const uint64_t slice  = uint64_t(N) * kc.head_dim * sizeof(sycl::half);
                const uint64_t stride = uint64_t(kc.max_ctx) * kc.head_dim;   // halves
                const uint64_t nsl    = uint64_t(kc.n_layers_full) * kc.n_kv_heads;
                c.k.resize(nsl * slice);
                c.v.resize(nsl * slice);
                const sycl::half* ks = m.kv_cache(dev).k_ptr();
                const sycl::half* vs = m.kv_cache(dev).v_ptr();
                for (uint64_t s = 0; s < nsl; ++s) {   // through the card's pinned stage (blocking; issue #2)
                    fleet->dev(dev).d2h(c.k.data() + s * slice, ks + s * stride, slice);
                    fleet->dev(dev).d2h(c.v.data() + s * slice, vs + s * stride, slice);
                }
            }
            if (m.dev_has_dn(dev)) {
                const DeltaNetState& d = m.dn_state(dev);
                const uint64_t sb = d.state_elems_per_layer() *
                                    d.config().n_layers_linear * sizeof(float);
                const uint64_t cb = d.conv_elems_per_layer() *
                                    d.config().n_layers_linear * sizeof(sycl::half);
                c.dns.resize(sb);
                c.dnc.resize(cb);
                fleet->dev(dev).d2h(c.dns.data(), d.state_ptr(), sb);
                fleet->dev(dev).d2h(c.dnc.data(), d.conv_state_ptr(), cb);
            }
            q.wait();   // d2h copies must land before the gate is released
        }
        depth = N;
        return {};
    }

    // Bitwise compare of two stashes at the same depth — the ground truth for
    // suspend/resume losslessness (generation-level text comparison cannot
    // serve: decode kernels have per-invocation nondeterminism, see the
    // campaign doc; copies either preserve bytes or they don't). Vectors are
    // exact-sized per stash, so whole-vector compares are valid.
    static std::string equal(const HostSlotStash& a, const HostSlotStash& b,
                             bool& eq) {
        eq = false;
        if (a.depth == 0 || a.depth != b.depth) return "equal: depth mismatch";
        if (a.cards.size() != b.cards.size())   return "equal: card-count mismatch";
        for (size_t i = 0; i < a.cards.size(); ++i) {
            const Card& x = a.cards[i];
            const Card& y = b.cards[i];
            if (x.k.size() != y.k.size() || x.dns.size() != y.dns.size())
                return "equal: payload-shape mismatch card " + std::to_string(i);
            if (x.k != y.k || x.v != y.v || x.dns != y.dns || x.dnc != y.dnc)
                return {};
        }
        eq = true;
        return {};
    }

    // Restore the stashed state into the model's live per-card caches and set
    // the per-layer KV lengths to the stash depth (the device-path
    // copy_prefix_from does this internally; a raw h2d copy must do it
    // explicitly). KV rows beyond `depth` are left stale — kernels never read
    // past the current position (same contract as the prefix cache).
    template <class Model>
    std::string unstash(Model& m) {
        if (depth == 0) return "slot unstash: nothing stashed";
        DeviceFleet* fleet = m.fleet();
        for (uint32_t dev = 0; dev < m.n_devices(); ++dev) {
            sycl::queue& q = fleet->dev(dev).queue();
            Card& c = cards[dev];
            if (m.dev_has_kv(dev)) {
                KvCache& live = m.kv_cache(dev);
                const KvCacheConfig& kc = live.config();
                const uint64_t slice  = uint64_t(depth) * kc.head_dim * sizeof(sycl::half);
                const uint64_t stride = uint64_t(kc.max_ctx) * kc.head_dim;
                const uint64_t nsl    = uint64_t(kc.n_layers_full) * kc.n_kv_heads;
                for (uint64_t s = 0; s < nsl; ++s) {   // through the card's pinned stage (blocking; issue #2)
                    fleet->dev(dev).h2d(live.k_ptr() + s * stride, c.k.data() + s * slice, slice);
                    fleet->dev(dev).h2d(live.v_ptr() + s * stride, c.v.data() + s * slice, slice);
                }
                for (uint32_t l = 0; l < kc.n_layers_full; ++l) live.set_length(l, depth);
            }
            if (m.dev_has_dn(dev)) {
                DeltaNetState& d = m.dn_state(dev);
                fleet->dev(dev).h2d(d.state_ptr(), c.dns.data(), c.dns.size());
                fleet->dev(dev).h2d(d.conv_state_ptr(), c.dnc.data(), c.dnc.size());
            }
            q.wait();   // h2d must land before the holder's next forward
        }
        return {};
    }
};
}  // namespace

namespace {
// P4 B10 (docs/lanes/LANES_SERVE.md): the crown split's LanesModel -- the hooks the shared lanes module calls. A lane
// is one sequence's KV + DeltaNet state on both cards (Qwen35MoeSplitModel::select_lane). The card pipe's stage 0 runs card 0's
// layers into the lane's host residual, stage 1 runs card 1's layers and the head (the logits stay on card 1, in the model's
// logits()); the done callback samples them there with the engine's own GPU sampler and seed rule. The prompt cache is the
// engine's shared FleetPrefixCache, used exactly as --parallel 1 uses it (restore = fleet_cache_restore into the lane, the
// snapshot at the stable conversation depth), so a lane's prefill pieces -- and its numerics -- are --parallel 1's.
class Q35mLanesModel final : public LanesModel {
public:
    // P4 B14: rows = the pipe groups the decoding lanes' 1-row steps (up to 16 a group; group_cap 0 = AUTO, one group per
    // card) and a group runs as one card step (Qwen35MoeSplitModel::forward_stage_rows); off: today's per-lane pipe.
    // P4 B34: pipeline = the lane pipeline (a lane's next prefill piece on card 0 while card 1 runs the piece before; a second
    // residual buffer per lane); off: one piece of a lane in the pipe at a time (B10-B33).
    // P4 B39: the serial turns run BESIDE the lane pipe by default (serial_drains below; the plan puts the prompt's tail through
    // the pipe behind its snapshot boundary); IE_Q35MOE_TURN_DRAIN=1 = B10-B38's protocol (every turn pauses the pipe, the tail
    // runs in prompt_end).
    Q35mLanesModel(Qwen35MoeSplitModel& m, FleetPrefixCache* cache, const Tokenizer& tok, const int32_t* stop_ids,
                   const int32_t* tool_ids, uint32_t pf_chunk, bool rows, uint32_t group_cap, bool pipeline)
        : m_(m), cache_(cache), tok_(tok), pf_chunk_(pf_chunk), H_(m.config().hidden), V_(m.config().vocab), rows_(rows),
          pipeline_(pipeline),
          drain_([] { const char* v = std::getenv("IE_Q35MOE_TURN_DRAIN"); return v && *v == '1'; }()),
          pipe_(m.n_lanes(), pf_chunk, H_ / 2, m.n_devices(),   // the residual [T, hidden] fp16 = hidden / 2 floats a row; P4 B58: one stage a card
                [this](uint32_t s, const Glm5LanePipe::Step& st) { return stage(s, st); },
                [this](uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gw) { return stage_rows(s, steps, gw); },
                Qwen35MoeSplitModel::kMaxRows, group_cap, pipeline) {
        stop_[0] = tok.eos_token_id(); stop_[1] = stop_ids[0]; stop_[2] = stop_ids[1];
        tool_[0] = tool_ids[0]; tool_[1] = tool_ids[1];
    }
    bool turn_drain() const { return drain_; }
    ~Q35mLanesModel() override {
        (void)pipe_.stop();
        if (rows_) {   // P4 B14: how the decode steps grouped (groups that finished every stage, by size); P4 B42: the regroup's counts
            const std::vector<uint64_t> gs = pipe_.group_sizes();
            std::string line;
            for (size_t g = 1; g < gs.size(); ++g)
                if (gs[g]) line += " " + std::to_string(g) + ":" + std::to_string(gs[g]);
            const Glm5LanePipe::RegroupStats rg = pipe_.regroup_stats();
            std::fprintf(stderr, "[qwen35moe] lane rows: groups by size (rows:count)%s; regroup waits %llu (merged %llu, timed out %llu, %.0f ms)\n",
                         line.empty() ? " none" : line.c_str(), (unsigned long long)rg.waits, (unsigned long long)rg.merges,
                         (unsigned long long)rg.timeouts, rg.wait_ms);
        }
        sycl::queue& q = hq();
        try { q.wait(); } catch (...) {}
        for (void* p : dev_) if (p) sycl::free(p, q);
    }
    // Per-lane sampler buffers on card 1 (the pick, the repetition window, the prompt's kept logits) and the serial turn's two
    // residual buffers.
    std::string init() {
        if (H_ % 2) return "qwen35moe lanes: odd hidden size";
        sycl::queue& q = hq();
        const uint32_t n = m_.n_lanes();
        pick_.resize(n); recent_.resize(n); kept_.resize(n);
        lg_.assign(n, m_.logits());
        picks_dev_  = sycl::malloc_device<int32_t>(n, q);
        picks_host_ = sycl::malloc_host<int32_t>(n, q);
        dev_.insert(dev_.end(), {picks_dev_, picks_host_});
        if (!picks_dev_ || !picks_host_) return "qwen35moe lanes: group sampler buffers alloc failed";
        for (uint32_t i = 0; i < n; ++i) {
            pick_[i]   = sycl::malloc_device<int32_t>(1, q);
            recent_[i] = sycl::malloc_device<int32_t>(512, q);
            kept_[i]   = sycl::malloc_device<sycl::half>(V_, q);
            dev_.insert(dev_.end(), {pick_[i], recent_[i], kept_[i]});
            if (!pick_[i] || !recent_[i] || !kept_[i]) return "qwen35moe lanes: sampler buffers (card 1) alloc failed";
        }
        for (auto& x : xb_) x.resize(uint64_t(pf_chunk_) * H_);
        return {};
    }
    uint64_t host_bytes() const { return pipe_.host_bytes() + 2 * uint64_t(pf_chunk_) * H_ * sizeof(sycl::half); }
    bool pipeline() const { return pipeline_; }
    // P4 B42: the rows-mode regroup wait (IE_Q35MOE_GROUP_WAIT_US; 0 = IE_Q35MOE_REGROUP=0, off)
    void set_regroup(uint32_t wait_us) { pipe_.set_regroup(wait_us); }
    // /health "pipe": the decode groups by size so far and the regroup's counts (P4 B42)
    std::string pipe_stats() const override {
        if (!rows_) return {};
        const std::vector<uint64_t> gs = pipe_.group_sizes();
        const Glm5LanePipe::RegroupStats rg = pipe_.regroup_stats();
        std::string js = "{\"groups\":[";
        for (size_t g = 1; g < gs.size(); ++g) js += (g > 1 ? "," : "") + std::to_string(gs[g]);
        char b[160];
        std::snprintf(b, sizeof b, "],\"regroup_waits\":%llu,\"regroup_merges\":%llu,\"regroup_timeouts\":%llu,\"regroup_wait_ms\":%.0f}",
                      (unsigned long long)rg.waits, (unsigned long long)rg.merges, (unsigned long long)rg.timeouts, rg.wait_ms);
        return js + b;
    }

    const char* tag() const override { return "q35m lanes"; }
    uint32_t n_lanes() const override { return m_.n_lanes(); }
    // the engine's rule: a prompt must be below ctx - 8, and the reply fits in ctx - 8 - prompt
    uint32_t lane_cap(uint32_t lane) const override { const uint32_t c = m_.lane_ctx(lane); return c > 8 ? c - 8 : 0; }
    // P4 B29 Fix B (q35m_lanes.hpp Q35mSticky): a lane whose in-place checkpoint the prompt extends is preferred; otherwise an
    // empty lane, then the smallest capacity, then the least recently used. Sticky off: no lane serves more than another
    // (every restore is the shared cache's).
    uint32_t own_match(uint32_t lane, std::span<const int32_t> ids) const override {
        return std::max(sticky_.match(lane, ids), lad_best(lane, ids));   // (P4 B59: the lead lane's restart points too)
    }
    bool occupied(uint32_t lane) const override { return sticky_.end(lane) > 0; }
    uint32_t last_end(uint32_t lane) const override { return sticky_.end(lane); }

    // P4 B29 Fix B: the per-lane DeltaNet + conv checkpoints (one DeltaNetState per lane per card that has DeltaNet layers),
    // allocated once at load when every card keeps `reserve` free after them. IE_Q35MOE_STICKY_LANES=0 = none. A message =
    // sticky lanes off (not an error).
    std::string init_sticky(uint64_t reserve) {
        if (const char* v = std::getenv("IE_Q35MOE_STICKY_LANES"); v && *v == '0') return "IE_Q35MOE_STICKY_LANES=0";
        const uint32_t n = m_.n_lanes();
        for (uint32_t dev = 0; dev < m_.n_devices(); ++dev) {
            if (!m_.dev_has_dn(dev)) continue;
            m_.select_lane(0);
            const DeltaNetState& d = m_.dn_state(dev);
            const uint64_t need = uint64_t(n) * d.config().n_layers_linear *
                                  (d.state_elems_per_layer() * sizeof(float) + d.conv_elems_per_layer() * sizeof(sycl::half));
            const sycl::device dv = m_.fleet()->dev(dev).device();
            if (!dv.has(sycl::aspect::ext_intel_free_memory)) return "card " + std::to_string(dev) + " does not report free memory";
            const uint64_t fr = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            if (fr < need + reserve)
                return "card " + std::to_string(dev) + " has " + std::to_string(fr >> 20) + " MiB free; the checkpoints need " +
                       std::to_string(need >> 20) + " MiB + the " + std::to_string(reserve >> 20) + " MiB reserve";
            ck_mib_ = std::max<uint64_t>(ck_mib_, need >> 20);
        }
        ckdn_.resize(uint64_t(n) * 2);
        for (uint32_t l = 0; l < n; ++l) {
            m_.select_lane(l);
            for (uint32_t dev = 0; dev < m_.n_devices(); ++dev) {
                if (!m_.dev_has_dn(dev)) continue;
                auto c = std::make_unique<DeltaNetState>();
                if (auto e = c->init(m_.fleet()->dev(dev), m_.dn_state(dev).config()); !e.empty()) {
                    ckdn_.clear();
                    return "lane " + std::to_string(l) + " card " + std::to_string(dev) + " checkpoint: " + e;
                }
                ckdn_[uint64_t(l) * 2 + dev] = std::move(c);
            }
        }
        sticky_.resize(n);
        sticky_.on = true;
        // P4 B59: the lead lane's in-place restart points (ie/dn_ladder.hpp's idea on lane 0, the lane that holds the long
        // conversation): kLadSlots copies of its DeltaNet state, one taken whenever a piece of its prompt passes a multiple
        // of the step. Allocated here, before the prompt cache measures its budget. IE_Q35MOE_LANE_LADDER=0 off.
        if (const char* v = std::getenv("IE_Q35MOE_LANE_LADDER"); !(v && *v == '0')) {
            lad_step_ = dn_ladder_step(m_.lane_ctx(0), kLadSlots, 8192u);
            lad_dn_.resize(size_t(kLadSlots) * 2);
            bool ok = true;
            m_.select_lane(0);
            for (uint32_t sl = 0; sl < kLadSlots && ok; ++sl)
                for (uint32_t dev = 0; dev < m_.n_devices() && ok; ++dev) {
                    if (!m_.dev_has_dn(dev)) continue;
                    auto c = std::make_unique<DeltaNetState>();
                    ok = c->init(m_.fleet()->dev(dev), m_.dn_state(dev).config()).empty();
                    if (ok) lad_dn_[size_t(sl) * 2 + dev] = std::move(c);
                }
            if (!ok) { lad_dn_.clear(); std::fprintf(stderr, "[qwen35moe] lead-lane restart points OFF: no room for the copies\n"); }
            else {
                lad_on_ = true;
                std::fprintf(stderr, "[qwen35moe] lead-lane restart points ON: lane 0 keeps up to %u copies of its DeltaNet state, one about "
                                     "every %u tokens of its prompt (IE_Q35MOE_LANE_LADDER=0 = off)\n", kLadSlots, lad_step_);
            }
        }
        return {};
    }
    uint64_t sticky_mib() const { return ck_mib_; }

    // P4 B39: every serial hook addresses the lane BY INDEX (Qwen35MoeSplitModel::lane_kv_cache / lane_dn_state /
    // reset_lane_state, Q35mLaneView for the cache) and never calls select_lane: with the turns beside the running pipe, a
    // stage thread may be running another lane's step on either card through cur_ (forward_stage sets cur_[card] itself for
    // the pieces run_chunks runs here). The prompt cache's trie is under cache_mu_: a done callback's cache_peek meets the
    // serial worker's restore or insert now, and answers 0 while the worker holds it (the re-prepare check is re-run at the
    // next callback).
    std::string prefix_prepare(uint32_t lane, const LanesRequest& rq, uint32_t& reused, std::string& source) override {
        source.clear();   // (--parallel 1 reports no cache source on this arch)
        std::lock_guard<std::mutex> cl(cache_mu_);
        if (rq.vision) {   // 2026-10-21: the request's images on its lane; a new sequence (pad ids cannot key a restore)
            const LanesVision& v = *rq.vision;
            sticky_.drop(lane);          // (the lane's rows are about to be overwritten)
            lad_set_live(lane, {}, 0);   // (lane 0's restart points: none of this sequence's)
            m_.reset_lane_state(lane);
            reused = 0;
            return m_.set_lane_vision(lane, v.rows.data(), v.spans, v.pos3.data(), uint32_t(v.pos3.size() / 3), v.delta);
        }
        m_.clear_lane_vision(lane);   // (a text request after an image one: the text path's rope, no splice)
        // P4 B29 Fix B: the lane's own checkpoint, in place, when it serves at least as much as the shared cache would
        const uint32_t own = sticky_.match(lane, *rq.ids), peek = peek_locked(rq);
        // P4 B59: the lead lane's restart point, when it is deeper than the lane's one checkpoint and at least as deep as
        // the shared cache's hit (an edit in the middle of the conversation, or a conversation the cache could not keep)
        if (const uint32_t lad = lad_best(lane, *rq.ids); lad > own && lad >= peek) {
            if (auto e = lad_restore(lane, lad); e.empty()) {
                if (sticky_.end(lane) > lad) sticky_.drop(lane);   // (its rows past `lad` are about to be overwritten)
                std::fprintf(stderr, "[q35m lanes] lane %u restart in place at %u of %zu (its checkpoint had %u, the prompt cache %u)\n",
                             lane, lad, rq.ids->size(), own, peek);
                reused = lad;
                return {};
            } else std::fprintf(stderr, "[q35m lanes] lane %u restart at %u: %s; the checkpoint, the cache or a full prefill\n", lane, lad, e.c_str());
        }
        if (Q35mSticky::own_wins(own, peek)) {
            if (auto e = restore_own(lane, own); e.empty()) { lad_set_live(lane, *rq.ids, own); reused = own; return {}; }
            else std::fprintf(stderr, "[q35m lanes] lane %u in-place restore at %u: %s; the cache or a full prefill\n", lane, own, e.c_str());
        }
        sticky_.drop(lane);   // the lane's rows are about to be overwritten (a cache restore or a new sequence)
        Q35mLaneView view{m_, lane};
        reused = cache_ ? fleet_cache_restore(view, *cache_, *rq.ids, "crown-split-cache") : 0;
        if (!reused) m_.reset_lane_state(lane);   // a new sequence (a failed restore's half-copied state goes too)
        lad_set_live(lane, *rq.ids, reused);      // (P4 B59: the copies the prompt shares up to `reused` stay; 0 drops all)
        return {};
    }
    // P4 B39: the prompt's tail [snap_at, T) through the pipe behind the snapshot boundary (q35m_plan pipe_tail), unless the
    // drain switch keeps B10-B38's plan (the tail in prompt_end)
    LanesPlan plan(const LanesRequest& rq, uint32_t reused) override {
        return q35m_plan(uint32_t(rq.ids->size()), rq.snap_at, reused, pf_chunk_, cache_ ? rq.share_at : 0u, /*pipe_tail=*/!drain_);
    }
    // P4 B15: the shared prefix [0, pos) into the prompt cache (--parallel 1's insert at share_at): any lane restores it
    // (prefix_prepare's fleet_cache_restore finds the deepest endpoint along a prompt)
    std::string mark(uint32_t lane, const LanesRequest& rq, uint32_t pos) override {
        if (!cache_ || rq.vision) return {};
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> pref(rq.ids->begin(), rq.ids->begin() + pos);
        Q35mLaneView view{m_, lane};
        std::string e;
        {
            std::lock_guard<std::mutex> cl(cache_mu_);
            e = cache_->insert(view, pref, /*shared=*/true);   // (P4 B29: never superseded)
        }
        std::fprintf(stderr, "[crown-split-cache] lane %u shared prefix %u: %s (%.1f ms)\n", lane, pos, e.empty() ? "inserted" : e.c_str(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return e;
    }
    // what prefix_prepare's fleet_cache_restore would restore now (its clamp: a DeltaNet model never restores a full-length match)
    uint32_t cache_peek(const LanesRequest& rq) const override {
        if (rq.vision) return 0;   // (an image request restores nothing)
        std::unique_lock<std::mutex> cl(cache_mu_, std::try_to_lock);
        if (!cl.owns_lock()) return 0;   // (P4 B39: the serial worker holds the cache -- a restore or an insert -- nothing to report now)
        return peek_locked(rq);
    }
    std::string prefill_serial(uint32_t lane, const LanesRequest& rq, std::span<const LanesChunk> chunks,
                               const std::function<bool()>& stop, size_t& done) override {
        return run_chunks(lane, rq.ids->data(), chunks, stop, done);
    }
    // P4 B36 (B): IE_Q35MOE_ANCHOR (on unless 0): a prompt that ends with a user query snapshots as the conversation's anchor
    void set_anchor(bool on) { anchor_ = on; }
    bool anchor() const { return anchor_; }
    // P4 B39: the conversation snapshot at plan.snap (the lane's state ends exactly there; the tail follows through the pipe):
    // what prompt_end does at Tp == snap_at
    std::string snapshot(uint32_t lane, const LanesRequest& rq, uint32_t pos) override {
        conv_snapshot(lane, rq, pos);
        return {};
    }
    // --parallel 1's insert at the snapshot boundary (when [reused, snap_at) was prefilled), then the rest of the prompt. P4 B39:
    // with the tail through the pipe, Tp == T past the boundary (the snapshot turn took it) and kept: nothing to do here.
    std::string prompt_end(uint32_t lane, const LanesRequest& rq, uint32_t Tp, uint32_t reused, bool kept) override {
        const std::vector<int32_t>& ids = *rq.ids;
        const uint32_t T = uint32_t(ids.size());
        if (rq.snap_at > reused && Tp == rq.snap_at) conv_snapshot(lane, rq, Tp);
        if (Tp < T) {
            std::vector<LanesChunk> rest;
            q35m_chunks(Tp, T, pf_chunk_, rest);
            size_t done = 0;
            if (auto e = run_chunks(lane, ids.data(), rest, {}, done); !e.empty()) return e;
            kept = false;
        }
        if (!kept) { lg_[lane] = m_.logits(); keep_logits(lane); }   // (the serial chunks' logits)
        return {};
    }
    std::string reset_lane(uint32_t lane) override {
        // the pipe's record first (position 0, a failed step's mark cleared; P4 B9): no device state, and it must happen even
        // when the model's reset below throws (the B9 gate's finding 1)
        const std::string pe = pipe_.reset_lane(lane);
        sticky_.drop(lane);   // (P4 B29)
        lad_set_live(lane, {}, 0);   // (P4 B59)
        m_.clear_lane_vision(lane);
        try {
            m_.reset_lane_state(lane);
            for (uint32_t d = 0; d < m_.n_devices(); ++d) m_.fleet()->dev(d).queue().wait();
        } catch (const sycl::exception& x) { return x.what(); }
        return pe;
    }
    // --parallel 1's reply snapshot (the gen-cache endpoint at prompt ++ reply). --parallel 1 forwards every sampled id, the
    // last one of a "length" reply too; a lane has not forwarded that one yet, so it runs here first (one row, like the
    // serial loop's step; that turn drains the pipe: serial_drains) and the state is then prompt ++ reply exactly.
    std::string finish(uint32_t lane, const LanesRequest& rq, std::span<const int32_t> out, const std::string&,
                       uint32_t pos) override {
        if (!cache_ || rq.vision) return {};
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> full(rq.ids->begin(), rq.ids->end());
        full.insert(full.end(), out.begin(), out.end());
        if (pos + 1 == full.size()) {
            const LanesChunk last{pos, 1};
            size_t done = 0;
            if (auto e = run_chunks(lane, full.data(), std::span<const LanesChunk>(&last, 1), {}, done); !e.empty())
                return "reply snapshot: forwarding the last id: " + e;
            pos += 1;
        }
        if (pos != full.size())
            return "reply snapshot: the lane holds " + std::to_string(pos) + " positions, prompt ++ reply is " + std::to_string(full.size());
        Q35mLaneView view{m_, lane};
        std::string e;
        {
            std::lock_guard<std::mutex> cl(cache_mu_);
            e = cache_->insert(view, full);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (e.empty()) { ++snaps_; std::fprintf(stderr, "[crown-split-cache] reply snapshot at depth %zu (%.1f ms)\n", full.size(), ms); }
        else           std::fprintf(stderr, "[crown-split-cache] reply snapshot skipped: %s\n", e.c_str());
        return {};
    }
    uint64_t snapshots() const override { return snaps_.load(); }
    int32_t sample(uint32_t lane, bool first, const LanesSampling& sp, std::span<const int32_t> window, uint64_t seed,
                   std::string& err) override {
        sycl::queue& q = hq();
        sycl::half* lg = first ? kept_[lane] : lg_[lane];
        int32_t pick = 0;
        try {
            if (!window.empty()) {
                m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], window.data(), window.size() * sizeof(int32_t));
                if (!sp.filter) sampling_penalties(q, lg, V_, recent_[lane], uint32_t(window.size()), sp.repeat_penalty, sp.presence_penalty,
                                   sp.frequency_penalty);
            }
            if (sp.filter && !guard_mask_half(q, lg, V_, sp, recent_[lane], uint32_t(window.size()))) {
                return kLanesNoSelectableToken;
            }
            sample_softmax_topk_topp(q, lg, pick_[lane], V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seed);
            m_.fleet()->dev(m_.head_dev()).d2h(&pick, pick_[lane], sizeof(pick));   // pinned stage (issue #2)
        } catch (const sycl::exception& x) { err = x.what(); }
        return pick;
    }
    void keep_logits(uint32_t lane) override {
        hq().memcpy(kept_[lane], lg_[lane], uint64_t(V_) * sizeof(sycl::half)).wait();
    }
    // P4 B14: a group's ids -- per row sample()'s kernels on that lane's logits row (penalties, then the sampler into the
    // row's slot), then ONE readback of the G picks through pinned host memory
    std::string sample_rows(std::span<const uint32_t> lanes, std::span<const LanesSampling* const> sp,
                            std::span<const std::span<const int32_t>> windows, std::span<const uint64_t> seeds,
                            std::span<int32_t> picks) override {
        sycl::queue& q = hq();
        const uint32_t G = uint32_t(lanes.size());
        if (G > m_.n_lanes()) return "sample_rows: " + std::to_string(G) + " rows, " + std::to_string(m_.n_lanes()) + " lanes";
        try {
            for (uint32_t r = 0; r < G; ++r) {
                const uint32_t lane = lanes[r];
                const LanesSampling& s = *sp[r];
                sycl::half* lg = lg_[lane];
                if (!windows[r].empty()) {
                    m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    if (!s.filter) sampling_penalties(q, lg, V_, recent_[lane], uint32_t(windows[r].size()), s.repeat_penalty, s.presence_penalty,
                                       s.frequency_penalty);
                }
                if (s.filter && !guard_mask_half(q, lg, V_, s, recent_[lane], uint32_t(windows[r].size()))) {
                    // Initialize this result slot without drawing from the empty row.
                    // The common readback preserves this row-local failure alongside healthy picks.
                    q.fill(picks_dev_ + r, kLanesNoSelectableToken, 1);
                    continue;
                }
                sample_softmax_topk_topp(q, lg, picks_dev_ + r, V_, s.temperature, s.top_k, s.top_p, s.min_p, seeds[r]);
            }
            q.memcpy(picks_host_, picks_dev_, G * sizeof(int32_t)).wait();
        } catch (const sycl::exception& x) { return x.what(); }
        for (uint32_t r = 0; r < G; ++r) picks[r] = picks_host_[r];
        return {};
    }
    bool is_stop(int32_t id) const override { return id == stop_[0] || id == stop_[1] || id == stop_[2]; }
    std::string detok(std::span<const int32_t> out) const override {
        return tok_.decode(out, /*skip_special=*/true, /*keep_special=*/std::span<const int32_t>(tool_, 2));
    }
    std::string guard_detok(std::span<const int32_t> out) const override { return tok_.decode(out, /*skip_special=*/false); }
    uint32_t vocab() const override { return V_; }
    std::string pipe_start(DoneFn done) override { return pipe_.start(std::move(done)); }
    bool        rows() const override { return rows_; }
    std::string pipe_start_rows(DoneFn done, RowsDoneFn rows_done) override { return pipe_.start(std::move(done), std::move(rows_done)); }
    std::string pipe_submit(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe_.submit(lane, ids, T, pos0); }
    // P4 B55: lookup rounds. init_look allocates the model's round buffers and the rows' picks; the marker tells the two
    // stage threads which step is the round (1) or its redo (2); card 1 clears it.
    std::string init_look() {
        if (auto e = m_.look_step_init(); !e.empty()) return e;
        sycl::queue& q = hq();
        look_picks_dev_  = sycl::malloc_device<int32_t>(m_.look_rows_max(), q);
        look_picks_host_ = sycl::malloc_host<int32_t>(m_.look_rows_max(), q);
        dev_.insert(dev_.end(), {look_picks_dev_, look_picks_host_});
        if (!look_picks_dev_ || !look_picks_host_) return "lookup picks alloc failed";
        look_rows_ = m_.look_rows_max();
        return {};
    }
    uint32_t look_rows() const override { return look_rows_; }
    std::string pipe_submit_look(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override {
        { std::lock_guard<std::mutex> g(look_mu_); look_mark_ = {lane, T, pos0, 1}; }
        return pipe_.submit(lane, ids, T, pos0);
    }
    std::string pipe_submit_redo(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override {
        m_.lane_look_restore(lane);
        if (auto e = pipe_.rewind_lane(lane, pos0); !e.empty()) return e;
        { std::lock_guard<std::mutex> g(look_mu_); look_mark_ = {lane, T, pos0, 2}; }
        return pipe_.submit(lane, ids, T, pos0);
    }
    std::string sample_look(uint32_t lane, uint32_t rows, const LanesSampling& sp, std::span<const std::span<const int32_t>> windows,
                            std::span<const uint64_t> seeds, std::span<int32_t> picks) override {
        if (rows > look_rows_) return "sample_look: " + std::to_string(rows) + " rows";
        sycl::queue& q = hq();
        try {
            for (uint32_t r = 0; r < rows; ++r) {   // (the queue runs these in order: recent_[lane] is row r's while its kernels run)
                sycl::half* lg = m_.look_logits() + uint64_t(r) * V_;
                if (!windows[r].empty()) {
                    m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    sampling_penalties(q, lg, V_, recent_[lane], uint32_t(windows[r].size()), sp.repeat_penalty, sp.presence_penalty,
                                       sp.frequency_penalty);
                }
                sample_softmax_topk_topp(q, lg, look_picks_dev_ + r, V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
            }
            q.memcpy(look_picks_host_, look_picks_dev_, rows * sizeof(int32_t)).wait();
        } catch (const sycl::exception& x) { return x.what(); }
        for (uint32_t r = 0; r < rows; ++r) picks[r] = look_picks_host_[r];
        return {};
    }
    // P4 B39 (5): the prompt's tail piece to the front of stage 0's queue
    std::string pipe_submit_front(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe_.submit(lane, ids, T, pos0, true); }
    // P4 B34: the lane pipeline. Two pieces of one lane in flight touch different cards' state (forward_stage: card 0's KV,
    // DeltaNet + conv state and workspace for piece k + 1 while card 1's run piece k, as run_chunks has them), and each in its
    // own residual buffer (the pipe's two slots a lane); per card the lane's launches stay in piece order.
    bool pipe_lookahead(std::function<void()> idle) override {
        if (!pipeline_) return false;
        pipe_.set_idle(std::move(idle));
        return true;
    }
    std::string pipe_submit_ahead(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0, bool& taken) override {
        return pipe_.submit_ahead(lane, ids, T, pos0, taken);
    }
    // P4 B33: the steps not started are dropped; a prefill step running on a card (a pipe stage's or the serial turn's
    // run_chunks) ends at its next layer boundary (Qwen35MoeSplitModel::request_abort)
    uint32_t    abort() override { const uint32_t held = pipe_.cancel(); m_.request_abort(); return held; }
    std::string pipe_pause() override { return pipe_.pause(); }
    std::string pipe_resume() override { return pipe_.resume(); }
    bool        pipe_paused() const override { return pipe_.paused(); }
    std::string pipe_stop() override { return pipe_.stop(); }
    std::string pipe_error() const override { return pipe_.error(); }
    uint32_t    pipe_max_rows() const override { return pipe_.max_rows(); }
    // P4 B39: which turns pause the pipe. Default: none but a "length" reply's finish (it forwards the last id: a full forward
    // on the cards' shared workspace) and a lost lane's reset. The rest -- the restore (prefix_prepare), the shared-prefix mark,
    // the conversation snapshot, the prompt end (its tail went through the pipe; the first sample reads the lane's kept logits)
    // and a "stop" reply's snapshot -- copy only the lane's own KV / DeltaNet state and the cache's buffers, by lane index, on
    // the cards' in-order queues (ordered behind the steps in flight there), and the sampler uses the lane's own buffers.
    // IE_Q35MOE_TURN_DRAIN=1: every turn drains (B10-B38).
    bool serial_drains(Turn k) const override {
        if (drain_) return true;
        return k == Turn::kFinishLength || k == Turn::kReset;
    }
    std::string pipe_wait_lane(uint32_t lane) override { return pipe_.wait_lane(lane); }

private:
    sycl::queue& hq() { return m_.fleet()->dev(m_.head_dev()).queue(); }
    // (cache_mu_ held) what prefix_prepare's fleet_cache_restore would restore
    uint32_t peek_locked(const LanesRequest& rq) const {
        if (!cache_) return 0;
        const uint32_t M = cache_->peek_longest_match(*rq.ids);
        return M < rq.ids->size() ? M : 0u;
    }
    // The conversation snapshot at `pos` (the lane's state ends exactly there): --parallel 1's insert at the snapshot boundary
    // (P4 B36 (B): as the anchor when the prompt ends with a user query) and P4 B29 Fix B's in-place checkpoint (the lane's
    // DeltaNet + conv state; its KV rows stay). By lane index (P4 B39).
    void conv_snapshot(uint32_t lane, const LanesRequest& rq, uint32_t pos) {
        if (rq.vision) return;   // (2026-10-21: an image request's state keys nothing -- no insert, no lane checkpoint)
        const std::vector<int32_t>& ids = *rq.ids;
        if (cache_) {
            const std::vector<int32_t> pref(ids.begin(), ids.begin() + pos);
            Q35mLaneView view{m_, lane};
            std::string e;
            {
                std::lock_guard<std::mutex> cl(cache_mu_);
                e = cache_->insert(view, pref, /*shared=*/false, /*anchor=*/anchor_ && rq.anchor);
            }
            if (!e.empty()) std::fprintf(stderr, "[crown-split-cache] insert: %s\n", e.c_str());
            else ++snaps_;   // P4 B29: /health "snapshots" (a success is not logged per insert)
        }
        if (sticky_.on) {
            std::string e;
            for (uint32_t dev = 0; dev < m_.n_devices() && e.empty(); ++dev)
                if (m_.dev_has_dn(dev)) e = ckdn_[uint64_t(lane) * 2 + dev]->copy_from(m_.fleet()->dev(dev).queue(), m_.lane_dn_state(lane, dev));
            if (e.empty()) sticky_.set(lane, ids, pos);
            else { sticky_.drop(lane); std::fprintf(stderr, "[q35m lanes] lane %u checkpoint at %u: %s\n", lane, pos, e.c_str()); }
        }
    }
    // One card's part of one lane's step (a stage thread; only this thread touches that card while the pipe runs).
    std::string stage(uint32_t s, const Glm5LanePipe::Step& st) {
        std::string e;
        int look = 0;   // P4 B55: this step is a lookup round (1) or its redo (2)
        {
            std::lock_guard<std::mutex> g(look_mu_);
            if (look_mark_.kind && look_mark_.lane == st.lane && look_mark_.T == st.T && look_mark_.pos0 == st.pos0) {
                look = look_mark_.kind;
                if (s == m_.head_dev()) look_mark_.kind = 0;
            }
        }
        try { e = m_.forward_stage(s, st.lane, st.ids, st.T, st.pos0, reinterpret_cast<sycl::half*>(st.wide), look); }
        catch (const sycl::exception& x) { e = x.what(); }
        if (!e.empty()) { try { m_.fleet()->dev(s).queue().wait(); } catch (...) {} }   // nothing of a failed step still runs
        else if (s == m_.head_dev() && look != 1) lg_[st.lane] = m_.logits();
        if (e.empty()) lad_track(s, st.lane, st.ids, st.T, st.pos0, look);   // (P4 B59)
        return e;
    }
    // P4 B14: one card's part of a group's step (G >= 2 lanes, one decode row each); card 1 leaves row r's logits at
    // rows_logits() + r * vocab, lane steps[r].lane's until its callback ran (the card's next step waits for it)
    std::string stage_rows(uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gwide) {
        const uint32_t G = uint32_t(steps.size());
        if (G > Qwen35MoeSplitModel::kMaxRows) return "stage_rows: " + std::to_string(G) + " rows";
        uint32_t lanes[Qwen35MoeSplitModel::kMaxRows], pos[Qwen35MoeSplitModel::kMaxRows];
        int32_t ids[Qwen35MoeSplitModel::kMaxRows];
        for (uint32_t r = 0; r < G; ++r) { lanes[r] = steps[r].lane; ids[r] = steps[r].ids[0]; pos[r] = steps[r].pos0; }
        std::string e;
        try { e = m_.forward_stage_rows(s, std::span<const uint32_t>(lanes, G), ids, pos, reinterpret_cast<sycl::half*>(gwide)); }
        catch (const std::exception& x) { e = x.what(); }   // (B14 gate #4: any throw, then the drain below)
        if (!e.empty()) { try { m_.fleet()->dev(s).queue().wait(); } catch (...) {} }
        else if (s == m_.head_dev())
            for (uint32_t r = 0; r < G; ++r) lg_[lanes[r]] = m_.rows_logits() + uint64_t(r) * V_;
        if (e.empty() && lad_on_ && s == 0)   // (P4 B59: the lead lane's decode row keeps its token record in step)
            for (uint32_t r = 0; r < G; ++r) if (lanes[r] == 0) lad_track(0, 0, &ids[r], 1, pos[r], /*look=*/1);
        return e;
    }
    // Chunks on the lane, card 1 of chunk k beside card 0 of chunk k + 1 (per card the same launches in the same order as
    // --parallel 1's chunk-by-chunk forward), `stop` asked before each chunk after the first.
    std::string run_chunks(uint32_t lane, const int32_t* ids, std::span<const LanesChunk> ch, const std::function<bool()>& stop,
                           size_t& done) {
        done = 0;
        if (m_.n_devices() == 1) {   // P4 B58: one card, one stage: the chunks in order
            for (size_t k = 0; k < ch.size(); ++k) {
                if (k > 0 && stop && stop()) break;
                std::string e0;
                try { e0 = m_.forward_stage(0, lane, ids + ch[k].first, ch[k].second, ch[k].first, xb_[0].data()); }
                catch (const sycl::exception& x) { e0 = x.what(); }
                if (!e0.empty()) return "card 0: " + e0;
                lad_track(0, lane, ids + ch[k].first, ch[k].second, ch[k].first, 0);
                ++done;
            }
            return {};
        }
        sycl::half* wb2[2] = {xb_[0].data(), xb_[1].data()};
        std::future<std::string> bfut;
        std::string err;
        for (size_t k = 0; k < ch.size(); ++k) {
            if (k > 0 && stop && stop()) break;
            const uint32_t p0 = ch[k].first, n = ch[k].second;
            sycl::half* wb = wb2[k & 1];
            std::string e0;
            try { e0 = m_.forward_stage(0, lane, ids + p0, n, p0, wb); }
            catch (const sycl::exception& x) { e0 = x.what(); }
            if (!e0.empty()) { err = "card 0: " + e0; break; }
            lad_track(0, lane, ids + p0, n, p0, 0);
            if (bfut.valid()) {
                if (auto e = bfut.get(); !e.empty()) { err = "card 1: " + e; break; }
                ++done;
            }
            Qwen35MoeSplitModel* mp = &m_;
            bfut = std::async(std::launch::async, [this, mp, lane, wb, n, p0]() -> std::string {
                try {
                    std::string e1 = mp->forward_stage(1, lane, nullptr, n, p0, wb);
                    if (e1.empty()) lad_track(1, lane, nullptr, n, p0, 0);
                    return e1;
                }
                catch (const sycl::exception& x) { return x.what(); }
            });
        }
        if (bfut.valid()) {
            const std::string e = bfut.get();
            if (e.empty()) ++done;
            else if (err.empty()) err = "card 1: " + e;
        }
        return err;
    }

    // ---- P4 B59: the lead lane's restart points -----------------------------------------------------------------------
    // lad_live_ = the tokens lane 0's state covers, kept in step by every forward on the lane (card 0's stage: a piece at
    // the record's end appends, one below it truncates first -- a lookup round's redo -- and one past it means the record
    // is unknown until prefix_prepare sets it). A copy is taken on each card right after its part of a step that passes a
    // multiple of lad_step_ (never a lookup round: its rows may be rolled back); a slot counts once both cards hold the
    // same depth. All under lad_mu_ (two stage threads, the serial worker, the serve mutex's own_match).
    static constexpr uint32_t kLadSlots = 16;
    bool     lad_on_ = false;
    uint32_t lad_step_ = 0;
    std::vector<std::unique_ptr<DeltaNetState>> lad_dn_;   // [slot * 2 + card]
    uint32_t lad_depth_[kLadSlots][2] = {};
    std::vector<int32_t> lad_live_;
    bool     lad_live_ok_ = false;
    mutable std::mutex lad_mu_;
    uint32_t lad_slot_depth(uint32_t sl) const {   // (lad_mu_ held) the slot's depth when every card agrees, else 0
        uint32_t d = 0;
        for (uint32_t dev = 0; dev < m_.n_devices(); ++dev) {
            if (!lad_dn_[size_t(sl) * 2 + dev]) continue;
            if (!lad_depth_[sl][dev] || (d && lad_depth_[sl][dev] != d)) return 0;
            d = lad_depth_[sl][dev];
        }
        return d;
    }
    // the deepest restart point the lane has at or below what `ids` shares with its record, leaving >= 1 row to read
    uint32_t lad_best(uint32_t lane, std::span<const int32_t> ids) const {
        if (!lad_on_ || lane != 0 || ids.empty()) return 0;
        std::lock_guard<std::mutex> g(lad_mu_);
        if (!lad_live_ok_) return 0;
        const uint32_t lim = std::min<uint32_t>(dn_ladder_lcp(lad_live_, ids), uint32_t(ids.size()) - 1);
        uint32_t best = 0;
        for (uint32_t sl = 0; sl < kLadSlots; ++sl)
            if (const uint32_t d = lad_slot_depth(sl); d && d <= lim && d > best) best = d;
        return best;
    }
    void lad_drop_above(uint32_t d) {   // (lad_mu_ held)
        for (auto& row : lad_depth_) for (uint32_t& x : row) if (x > d) x = 0;
    }
    // prefix_prepare / reset_lane: lane 0's state now covers ids[0, depth) (0 = nothing, or unknown)
    void lad_set_live(uint32_t lane, std::span<const int32_t> ids, uint32_t depth) {
        if (!lad_on_ || lane != 0) return;
        std::lock_guard<std::mutex> g(lad_mu_);
        const uint32_t keep = depth ? std::min<uint32_t>(lad_live_ok_ ? dn_ladder_lcp(lad_live_, ids) : 0u, depth) : 0u;
        lad_drop_above(keep);
        lad_live_.assign(ids.begin(), ids.begin() + std::min<size_t>(depth, ids.size()));
        lad_live_ok_ = true;
    }
    std::string lad_restore(uint32_t lane, uint32_t depth) {
        std::lock_guard<std::mutex> g(lad_mu_);
        uint32_t sl = kLadSlots;
        for (uint32_t k = 0; k < kLadSlots; ++k) if (lad_slot_depth(k) == depth) { sl = k; break; }
        if (sl == kLadSlots) return "no copy at that depth";
        for (uint32_t dev = 0; dev < m_.n_devices(); ++dev) {
            if (m_.dev_has_dn(dev))
                if (auto e = m_.lane_dn_state(lane, dev).copy_from(m_.fleet()->dev(dev).queue(), *lad_dn_[size_t(sl) * 2 + dev]); !e.empty()) {
                    lad_drop_above(0); lad_live_.clear(); lad_live_ok_ = false;
                    return e;
                }
            if (m_.dev_has_kv(dev)) {
                KvCache& kv = m_.lane_kv_cache(lane, dev);
                for (uint32_t li = 0; li < kv.config().n_layers_full; ++li) kv.set_length(li, depth);
            }
        }
        lad_drop_above(depth);
        lad_live_.resize(depth);
        return {};
    }
    // card `dev` finished its part of a step of T rows at pos0 on `lane` (ids: card 0 only). look != 0: no copy.
    void lad_track(uint32_t dev, uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0, int look) {
        if (!lad_on_ || lane != 0) return;
        std::lock_guard<std::mutex> g(lad_mu_);
        if (m_.lane_vision_active(lane)) { lad_live_.clear(); lad_live_ok_ = false; lad_drop_above(0); return; }   // (2026-10-21)
        if (dev == 0) {
            if (pos0 == 0) { lad_live_.clear(); lad_live_ok_ = true; lad_drop_above(0); }
            if (!lad_live_ok_ || pos0 > lad_live_.size() || !ids) { lad_live_.clear(); lad_live_ok_ = false; lad_drop_above(0); return; }
            if (pos0 < lad_live_.size()) { lad_live_.resize(pos0); lad_drop_above(pos0); }
            lad_live_.insert(lad_live_.end(), ids, ids + T);
        }
        if (look || !lad_live_ok_ || !m_.dev_has_dn(dev)) return;
        const uint32_t d = pos0 + T;
        if (d / lad_step_ == pos0 / lad_step_) return;   // the step passed no multiple of lad_step_
        const uint32_t sl = (d / lad_step_) % kLadSlots;
        lad_depth_[sl][dev] = 0;
        if (m_.lane_dn_state(lane, dev).ready() &&
            lad_dn_[size_t(sl) * 2 + dev]->copy_from(m_.fleet()->dev(dev).queue(), m_.lane_dn_state(lane, dev)).empty())
            lad_depth_[sl][dev] = d;
    }

    // P4 B29 Fix B: the lane back to its checkpoint at `depth`: the DeltaNet + conv state copied back on every card that has
    // DeltaNet layers, every full-attention layer's KV length set to `depth` (its rows below are the lane's own). By index.
    std::string restore_own(uint32_t lane, uint32_t depth) {
        for (uint32_t dev = 0; dev < m_.n_devices(); ++dev) {
            if (m_.dev_has_dn(dev)) {
                const DeltaNetState* c = ckdn_[uint64_t(lane) * 2 + dev].get();
                if (!c) return "no checkpoint on card " + std::to_string(dev);
                if (auto e = m_.lane_dn_state(lane, dev).copy_from(m_.fleet()->dev(dev).queue(), *c); !e.empty()) return e;
            }
            if (m_.dev_has_kv(dev)) {
                KvCache& kv = m_.lane_kv_cache(lane, dev);
                for (uint32_t li = 0; li < kv.config().n_layers_full; ++li) kv.set_length(li, depth);
            }
        }
        return {};
    }

    Qwen35MoeSplitModel& m_;
    FleetPrefixCache* cache_;   // null = the prompt cache is off
    mutable std::mutex cache_mu_;      // P4 B39: the trie, between the serial worker's restore / insert and a callback's cache_peek
    std::atomic<uint64_t> snaps_{0};   // P4 B29: successful prompt-end + reply snapshots
    Q35mSticky sticky_;                // P4 B29 Fix B (off until init_sticky)
    std::vector<std::unique_ptr<DeltaNetState>> ckdn_;   // [lane * 2 + card] the in-place checkpoints
    uint64_t ck_mib_ = 0;
    const Tokenizer& tok_;
    uint32_t pf_chunk_, H_, V_;
    bool rows_;
    bool pipeline_;                        // P4 B34
    bool drain_;                           // P4 B39: IE_Q35MOE_TURN_DRAIN=1 (every serial turn pauses the pipe; the tail in prompt_end)
    bool anchor_ = false;                  // P4 B36 (B)
    CardPipe pipe_;
    std::vector<sycl::half> xb_[2];
    int32_t stop_[3] = {-1, -1, -1};
    int32_t tool_[2] = {-1, -1};
    std::vector<int32_t*> pick_, recent_;
    std::vector<sycl::half*> kept_;
    std::vector<sycl::half*> lg_;          // [lane] where its last pipe step's logits are (card 1)
    // P4 B55
    struct LookMark { uint32_t lane = 0, T = 0, pos0 = 0; int kind = 0; };
    LookMark   look_mark_;
    std::mutex look_mu_;
    uint32_t   look_rows_ = 0;
    int32_t*   look_picks_dev_ = nullptr;  // [look_rows_] a round's picks (card 1)
    int32_t*   look_picks_host_ = nullptr;
    int32_t* picks_dev_ = nullptr;         // [n_lanes] a group's picks (card 1)
    int32_t* picks_host_ = nullptr;        // [n_lanes] pinned host
    std::vector<void*> dev_;
};
}  // namespace

std::string Engine::q35m_lanes_init() {
    Qwen35MoeSplitModel& m = qwen35moe_split_model_;
    const uint32_t pf = q35m_prefill_chunk(opts_.max_ctx, std::getenv("IE_QWEN36_NO_MOE_ONEDNN"), std::getenv("IE_QWEN36_MOE_ONEDNN"),
                                           std::getenv("IE_QWEN35_PREFILL_CHUNK"));
    // P4 B14: rows (the decoding lanes' steps grouped into one card step each) on by default; IE_Q35MOE_ROWS=0 = the per-lane
    // pipe; IE_Q35MOE_GROUP_LANES = a fixed group cap (0 / unset = AUTO: one group per card)
    const std::string rows_why = m.rows_off_reason();
    const char* rv = std::getenv("IE_Q35MOE_ROWS");
    const bool rows = rows_why.empty() && !(rv && std::string(rv) == "0");
    uint32_t gcap = 0;
    if (const char* v = std::getenv("IE_Q35MOE_GROUP_LANES"))
        gcap = uint32_t(std::clamp(std::atoi(v), 0, int(Qwen35MoeSplitModel::kMaxRows)));
    // P4 B34: the lane pipeline on by default; IE_Q35MOE_LANE_PIPELINE=0 = one piece of a lane in the pipe at a time (B10-B33)
    const char* lpv = std::getenv("IE_Q35MOE_LANE_PIPELINE");
    const bool lpipe = !(lpv && std::string(lpv) == "0") && m.n_devices() > 1;   // (P4 B58: one stage has nothing to look ahead to)
    auto lm = std::make_unique<Q35mLanesModel>(m, prompt_cache_on_ ? &fleet_cache_ : nullptr, tok_, stop_ids_, tool_call_ids_, pf,
                                               rows, gcap, lpipe);
    if (auto e = lm->init(); !e.empty()) return e;
    // P4 B29 Fix B: sticky lanes (per-lane in-place checkpoints), allocated BEFORE the prompt cache measures its budget
    if (auto e = lm->init_sticky(1536ull << 20); e.empty())
        std::fprintf(stderr, "[qwen35moe] sticky lanes ON: a conversation's next turn restores in place on its own lane (%u lanes x "
                             "a DeltaNet checkpoint, %llu MiB per card; IE_Q35MOE_STICKY_LANES=0 = off)\n", m.n_lanes(),
                     (unsigned long long)lm->sticky_mib());
    else std::fprintf(stderr, "[qwen35moe] sticky lanes OFF (%s)\n", e.c_str());
    // P4 B36 (B): the anchor, on with the prompt cache (IE_Q35MOE_ANCHOR=0 = off): a prompt that ends with a user query keeps its
    // snapshot (that query's end) through the supersede, so the conversation's next query restores at least that far. The B35
    // gate's tool loop: a new query after 4 tool rounds restored 0 tokens on v0.2.2 and v0.2.3 -- the template re-renders the
    // turns after the old query and the supersede had dropped round 1's snapshot. A conversation can then hold 2 entries (its
    // anchor + its latest turn): the entry cap below counts 2 a lane; the VRAM budget is unchanged.
    const char* anv = std::getenv("IE_Q35MOE_ANCHOR");
    lm->set_anchor(prompt_cache_on_ && !(anv && std::string(anv) == "0"));
    // P4 B29: the prompt cache sized for the lanes. The load's cap (12 entries) is below a swarm's working set (16+ conversations
    // plus shared prefixes: the 2026-09-30 swarm restored only the 1,087-token system prefix on most follow-ups, and the lead's
    // 54K conversation was gone by its next turn). Now max(12, lanes + 8) entries (2 x lanes + 8 with the anchor; P4 B36;
    // IE_PROMPT_CACHE_MAX_ENTRIES still wins),
    // under a per-card byte budget = the free VRAM measured here, after the lanes, minus the lanes' 1.5 GiB reserve
    // (IE_PROMPT_CACHE_VRAM_MIB overrides): insert evicts LRU before it allocates, so the snapshots never take the reserve.
    // IE_Q35MOE_LANES_CACHE=0 = the load's rule (12 entries or the env's, no budget). No free-memory query = the load's rule.
    if (prompt_cache_on_ && [] { const char* v = std::getenv("IE_Q35MOE_LANES_CACHE"); return !(v && *v == '0'); }()) {
        constexpr uint64_t kReserve = 1536ull << 20;   // = init_lanes' reserve (the load's kReserve)
        uint32_t ents = std::max<uint32_t>(12u, (lm->anchor() ? 2u : 1u) * m.n_lanes() + 8u);
        if (const char* s = std::getenv("IE_PROMPT_CACHE_MAX_ENTRIES"))
            if (unsigned v = unsigned(std::atoi(s))) ents = v;
        const uint32_t ents0 = fleet_cache_.config().max_entries;
        uint64_t budget = UINT64_MAX, free_min = UINT64_MAX;
        bool query = true;
        for (uint32_t d = 0; d < m.n_devices() && budget; ++d) {
            const sycl::device dv = m.fleet()->dev(d).device();
            if (!dv.has(sycl::aspect::ext_intel_free_memory)) { budget = 0; query = false; break; }
            const uint64_t fr = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            free_min = std::min(free_min, fr);
            budget = std::min(budget, fr > kReserve ? fr - kReserve : 0);
        }
        if (const char* s = std::getenv("IE_PROMPT_CACHE_VRAM_MIB"))
            if (unsigned v = unsigned(std::atoi(s))) budget = uint64_t(v) << 20;
        if (budget && budget != UINT64_MAX) {
            fleet_cache_.set_limits(ents, budget);
            std::fprintf(stderr, "[qwen35moe] prompt cache for the lanes: up to %u entries in %.2f GiB of snapshots per card (%.2f GiB "
                                 "free after the lanes, %.2f reserved); IE_Q35MOE_LANES_CACHE=0 = %u entries, no budget\n",
                         ents, budget / 1073741824.0, free_min == UINT64_MAX ? 0.0 : free_min / 1073741824.0,
                         kReserve / 1073741824.0, ents0);
        } else {
            std::fprintf(stderr, "[qwen35moe] prompt cache for the lanes: no VRAM budget (%s); %u entries, as loaded\n",
                         query ? "no free VRAM past the reserve" : "no free-memory query", ents0);
        }
    }
    // P4 B29 Fix A: a conversation snapshot drops that conversation's earlier ones (FleetPrefixCacheConfig::supersede), so 15
    // workers hold ~15 entries, not one per turn (the gate's 15 of 45 follow-ups lost to the LRU). IE_Q35MOE_CACHE_SUPERSEDE=0
    // = off. The marks (shared prefixes) are never superseded.
    if (prompt_cache_on_) {
        const char* v = std::getenv("IE_Q35MOE_CACHE_SUPERSEDE");
        fleet_cache_.set_supersede(!(v && *v == '0'));
        std::fprintf(stderr, "[qwen35moe] prompt cache: a conversation snapshot supersedes its earlier turns %s "
                             "(IE_Q35MOE_CACHE_SUPERSEDE=0 = off)\n", fleet_cache_.config().supersede ? "ON" : "OFF");
        std::fprintf(stderr, "[qwen35moe] prompt cache: the anchor (a conversation's last user query's end, kept until its next query) %s "
                             "(IE_Q35MOE_ANCHOR=0 = off)\n", lm->anchor() ? "ON" : "OFF");
    }
    std::fprintf(stderr, "[qwen35moe] %u request lanes (lane 0 ctx %u, lanes 1..%u ctx %u; %.3f + %.3f GiB VRAM per extra lane, "
                         "prefill pieces of %u rows, host %.2f GiB): ie serve --parallel decodes them together through the card pipe\n",
                 m.n_lanes(), m.lane_ctx(0), m.n_lanes() - 1, m.lane_ctx(1), m.lane_bytes(0) / 1073741824.0,
                 m.lane_bytes(1) / 1073741824.0, pf, lm->host_bytes() / 1073741824.0);
    if (rows) std::fprintf(stderr, "[qwen35moe] lane rows ON: decoding lanes' steps grouped, up to %u rows a card step, group cap %s "
                                   "(IE_Q35MOE_ROWS=0 = one lane a step)\n", Qwen35MoeSplitModel::kMaxRows,
                           gcap ? std::to_string(gcap).c_str() : "AUTO (one group per card)");
    else std::fprintf(stderr, "[qwen35moe] lane rows OFF (%s): one lane a card step\n",
                      rows_why.empty() ? "IE_Q35MOE_ROWS=0" : rows_why.c_str());
    // P4 B42: the decode regroup, on by default with rows. The B39 gate's replay (2026-10-02): without the paused turns' release
    // bursts the decode groups stayed as the lanes' arrival aligned them (3.42 rows per card step vs 4.69 on v0.2.6; 1,698 singleton
    // steps vs 607), the reason the per-request decode p50 did not move when the drains went. Stage 0 now waits -- at most
    // IE_Q35MOE_GROUP_WAIT_US (default 20,000: one 8-row card-1 step is 17.5-20.7 ms, the landing lag is uniform over it) -- for
    // the decode group landing on card 1 before forming a group that would leave >= 3 groups rotating; one or two decoders never
    // wait. IE_Q35MOE_REGROUP=0 = off (B14-B39's formation).
    uint32_t regroup_us = 0;
    if (rows) {
        const char* rgv = std::getenv("IE_Q35MOE_REGROUP");
        regroup_us = (rgv && std::string(rgv) == "0") ? 0u : 20000u;
        if (const char* v = std::getenv("IE_Q35MOE_GROUP_WAIT_US"); v && regroup_us)
            regroup_us = uint32_t(std::clamp(std::atoi(v), 1, 1000000));
        lm->set_regroup(regroup_us);
        if (regroup_us)
            std::fprintf(stderr, "[qwen35moe] decode regroup ON: stage 0 waits up to %u us for the decode group landing on card 1 before "
                                 "forming a group that would leave 3+ groups rotating (IE_Q35MOE_GROUP_WAIT_US; IE_Q35MOE_REGROUP=0 = off)\n",
                         regroup_us);
        else std::fprintf(stderr, "[qwen35moe] decode regroup OFF (IE_Q35MOE_REGROUP=0): groups form from the lanes queued at stage 0\n");
    }
    std::fprintf(stderr, "[qwen35moe] lane pipeline %s (IE_Q35MOE_LANE_PIPELINE=0 = a lane's pieces one at a time)\n",
                 lm->pipeline() ? "ON: a prefilling lane's next piece goes onto card 0 while card 1 runs the piece before, when "
                                  "card 0 is idle" : "OFF");
    // P4 B39: the serial turns beside the pipe (the 2026-10-02 trace026 swarm replay: 84 turn drains, 16.5 s, 89 % of them the
    // prompt-end turn's -- its 3-6 tail rows ran in the turn on the cards' shared workspace, so the whole pipe had to stand still
    // for every request's prompt end; the restore / snapshot copies touch one lane only). IE_Q35MOE_TURN_DRAIN=1 = B10-B38.
    std::fprintf(stderr, "[qwen35moe] serial turns %s (IE_Q35MOE_TURN_DRAIN=1 = every turn pauses the lane pipe, the prompt's tail rows run in "
                         "the turn, B10-B38)\n",
                 lm->turn_drain() ? "DRAIN the lane pipe (IE_Q35MOE_TURN_DRAIN=1)"
                                  : "run BESIDE the lane pipe: a request's restore, conversation snapshot, prompt end and reply snapshot wait "
                                    "for their own lane only; the prompt's tail rows go through the pipe behind the snapshot (a \"length\" "
                                    "reply's snapshot and a lost lane's reset still drain)");
    LanesServe::Options so;
    // P4 B29: a prompt that starts while other lanes run goes through the pipe in pieces of at most 2,048 rows (default on), so
    // the decoding lanes' groups step between pieces instead of queueing behind an 8,192-row piece per card (the 2026-09-30
    // swarm: decode 0.2-1.5 tok/s per lane beside deep pieces). A capped piece computes other bits than the plan's pieces
    // (lanes_serve.hpp); a prompt prefilled alone (its serial turn) is untouched, and --parallel 1 does not use the lanes.
    // IE_Q35MOE_MIX_CHUNK=<rows> sets the cap, 0 = off (the plan's 8,192-row pieces, B10-B28).
    // P4 B36 (D): 512, not 2,048 -- the B36 gate (2026-10-01, abliterated 35B at Dream's flags): the swarm replay 142.7-144.6 s vs
    // 155.8-158.0 (aggregate +8 %), the b2 lead -8 %, its workers' first token 13 s instead of 53 s, the longest drain ~1 s.
    so.mix_chunk = std::min<uint32_t>(512u, pf);
    if (const char* v = std::getenv("IE_Q35MOE_MIX_CHUNK")) so.mix_chunk = uint32_t(std::max(0, std::atoi(v)));
    if (const char* v = std::getenv("IE_Q35MOE_STEP_TRACE")) so.trace = *v == '1';
    // P4 B29: the prefill FIFO on by default on this arch (LanesServe reads IE_LANES_PREFILL_FIFO=0 over it): prompts' pieces go
    // through the pipe one prompt at a time in arrival order, and a queued prompt that shares an earlier one's still-due shared
    // prefix waits for its mark and restores it. Off, the 2026-09-30 wave of 15 workers with one identical 30,181-token system
    // prefix prefilled it 15 times at once (0 cached each, 723-734 s, 41 tok/s per lane). B15 st1-st3 (this split, --parallel 8)
    // measured the FIFO's decoders 82 vs 35 tokens in a burst of 4 new ~13K prompts, burst TTFTs 45-91 s vs 52 s.
    so.prefill_fifo = true;
    std::fprintf(stderr, "[qwen35moe] a prompt arriving beside running lanes prefills in pieces of %s (IE_Q35MOE_MIX_CHUNK; 0 = the "
                         "plan's %u-row pieces)\n", so.mix_chunk ? (std::to_string(so.mix_chunk) + " rows").c_str() : "the plan's rows", pf);
    // P4 B34 (3): short-first on by default (LanesServe::Options). The 2026-10-01 B33 gate's Dream-shaped run (an 80K lead + 6
    // ~2.2K workers): the FIFO held 5 of 6 workers behind the lead and each worker piece queued behind a 7-15 s lead piece per
    // card (worker 1's first token at 48.7 s). IE_Q35MOE_SHORT_FIRST=0 = the FIFO window and arrival order alone (B15-B34 (2)).
    const char* sfv = std::getenv("IE_Q35MOE_SHORT_FIRST");
    so.short_first = !(sfv && std::string(sfv) == "0");
    if (const char* v = std::getenv("IE_Q35MOE_SHORT_ROWS")) so.short_rows = uint32_t(std::max(1, std::atoi(v)));
    if (const char* v = std::getenv("IE_Q35MOE_SHORT_SLOTS")) so.short_slots = uint32_t(std::max(1, std::atoi(v)));
    if (const char* v = std::getenv("IE_Q35MOE_SHORT_WAIT_MS")) so.short_wait_ms = uint32_t(std::max(0, std::atoi(v)));
    if (so.short_first)
        std::fprintf(stderr, "[qwen35moe] short-first ON: a prompt with at most max(2 pieces, %u) rows left skips the prefill FIFO's window "
                             "and goes ahead of a long prompt's next piece, which waits at most %u short pieces or %u ms "
                             "(IE_Q35MOE_SHORT_ROWS / _SLOTS / _WAIT_MS; IE_Q35MOE_SHORT_FIRST=0 = off)\n",
                     so.short_rows, so.short_slots, so.short_wait_ms);
    else std::fprintf(stderr, "[qwen35moe] short-first OFF (IE_Q35MOE_SHORT_FIRST=0)\n");
    // P4 B36 (A): re-cut on by default (LanesServe::Options). The B34 gate's b2 shape: while an 80K lead (planned alone, 8192-row
    // pieces) prefilled, its 6 workers decoded at 0.42-0.51 tok/s, each step behind a whole lead piece per card, and finished
    // only when the lead's prefill did. IE_Q35MOE_RECUT=0 = a lane keeps its plan's pieces (B29-B34). Needs the mix cap.
    const char* rcv = std::getenv("IE_Q35MOE_RECUT");
    so.recut = so.mix_chunk > 0 && !(rcv && std::string(rcv) == "0");
    std::fprintf(stderr, "[qwen35moe] re-cut %s (IE_Q35MOE_RECUT=0 = off)\n",
                 so.recut ? ("ON: a prompt planned alone cuts its remaining pieces to " + std::to_string(so.mix_chunk) +
                             " rows once another lane decodes or prefills a short prompt").c_str()
                          : (so.mix_chunk ? "OFF" : "OFF (IE_Q35MOE_MIX_CHUNK=0)"));
    // P4 B36 (C): the decode quota on by default (LanesServe::Options). The B34 gate's b2 trace: each card ran one lead piece,
    // then the decode groups, then the next lead piece, so a worker got one token per lead piece (~0.06 tok/s at 24-65K depth
    // with 8192-row pieces). Now a long prompt's next piece waits until every decoding lane made IE_Q35MOE_DECODE_QUOTA steps
    // (default 32 since B36 (D); 0 = off) since its latest piece landed, at most IE_Q35MOE_QUOTA_MAX_MS (default 2000) a wait.
    // P4 B36 (D): 32, not 8 -- the B36 gate's grids (80K lead + 6 workers, mix 512): with 1,200-token workers quota 32 gave them
    // 11.6 tok/s during the lead's prefill and finished them in 116 s (quota 0: 0.51 tok/s, 187.5 s; quota 8: 258 s), the lead
    // +32 % vs quota 0 and less than quota 8 / 16 cost; with short tool-call-sized turns the lead was 3 % faster than v0.2.3 and
    // the workers done in ~30 s instead of 179 s. A pause's cost is mostly fixed (the lead loses its two-card overlap), so a
    // larger quota buys more worker tokens per pause. The swarm replay never engages it (no long prompt).
    so.decode_quota = 32;
    if (const char* v = std::getenv("IE_Q35MOE_DECODE_QUOTA")) so.decode_quota = uint32_t(std::max(0, std::atoi(v)));
    if (const char* v = std::getenv("IE_Q35MOE_QUOTA_MAX_MS")) so.quota_max_ms = uint32_t(std::max(0, std::atoi(v)));
    if (so.decode_quota)
        std::fprintf(stderr, "[qwen35moe] decode quota ON: a long prompt's next piece waits until every decoding lane made %u steps since "
                             "its latest piece landed, at most %u ms (IE_Q35MOE_DECODE_QUOTA / _QUOTA_MAX_MS; IE_Q35MOE_DECODE_QUOTA=0 = off)\n",
                     so.decode_quota, so.quota_max_ms);
    else std::fprintf(stderr, "[qwen35moe] decode quota OFF (IE_Q35MOE_DECODE_QUOTA=0)\n");
    // P4 B55: prompt-lookup rounds on the lanes, with --spec (LanesServe::Options::look; qwen35moe_split.hpp look_step for
    // the kernels and the numerics: a round's rows are the prefill path's). IE_Q35MOE_LANES_LOOKUP=0 = off.
    if (opts_.spec && ![] { const char* v = std::getenv("IE_Q35MOE_LANES_LOOKUP"); return v && *v == '0'; }()) {
        if (auto e = lm->init_look(); !e.empty())
            std::fprintf(stderr, "[qwen35moe] lanes lookup OFF: %s\n", e.c_str());
        else {
            so.look = true;
            if (const char* v = std::getenv("IE_Q35MOE_LOOKUP_MIN")) so.look_min = uint32_t(std::max(2, std::atoi(v)));
            if (const char* v = std::getenv("IE_Q35MOE_LOOKUP_GAP")) so.look_gap = uint32_t(std::max(0, std::atoi(v)));
            std::fprintf(stderr, "[qwen35moe] lanes lookup ON (--spec): rounds of up to %u rows when a lane repeats %u tokens of its "
                                 "history, one round at a time (IE_Q35MOE_LANES_LOOKUP=0 = off)\n", lm->look_rows(), so.look_min);
        }
    }
    q35m_ = std::make_unique<Q35mLanes>();
    q35m_->lanes = std::move(lm);
    q35m_->serve = std::make_unique<LanesServe>(*q35m_->lanes, so);
    std::fprintf(stderr, "[qwen35moe] prefill FIFO %s (IE_LANES_PREFILL_FIFO=0 = every waiting prompt's pieces at once, B10-B28)\n",
                 [] { const char* v = std::getenv("IE_LANES_PREFILL_FIFO"); return v && *v == '0'; }() ? "OFF" : "ON");
    return {};
}

// P4 B10: the crown split at --parallel N > 1. generate()'s front half as it is at --parallel 1 (the prompt's ids, the context
// refusal, the sampler's seed, the snapshot boundary), then the request runs on a lane through the shared lanes module instead
// of the generation gate. The reply snapshot --parallel 1 inserts after a reply (the gen-cache endpoint, when chat() passes
// reply_cache) is Q35mLanesModel::finish, in a serial turn after the reply.
GenerateResult Engine::q35m_generate_lanes(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token,
                                           uint32_t cache_prefix_len, bool reply_cache, uint32_t shared_prefix_len, bool anchor,
                                           std::vector<QvisPendingImage>* imgs) {
    GenerateResult res;
    const auto ids = encode_served(tok_, prompt);
    res.prompt_tokens = uint32_t(ids.size());
    const uint32_t budget = opts_.max_ctx - 8;
    if (ids.size() >= budget) { res.finish_reason = "context_length_exceeded"; return res; }
    if (ids.empty()) { res.finish_reason = "length"; return res; }
    LanesRequest rq;
    rq.ids = &ids;
    if (!dense_lanes_ && !t_guard_tools.empty() && !(std::getenv("IE_TOOL_GUARD") && *std::getenv("IE_TOOL_GUARD") == '0')) {   // every tool call valid (dense: none, as at --parallel 1)
        std::string gerr;
        rq.guard = ToolGuard::make_xml(t_guard_tools, gerr);
        if (!gerr.empty()) std::fprintf(stderr, "[lanes] tool-call guard off for this request: %s\n", gerr.c_str());
        if (rq.guard && !t_guard_choice.empty()) {
            rq.guard = rq.guard->with_choice(t_guard_choice, gerr);
            if (!rq.guard) { res.finish_reason = "error: " + gerr; return res; }
        }
        rq.guard_think = t_guard_think;
    }
    rq.sp.temperature = sp.temperature; rq.sp.top_k = sp.top_k; rq.sp.top_p = sp.top_p; rq.sp.min_p = sp.min_p;
    rq.sp.presence_penalty = sp.presence_penalty; rq.sp.frequency_penalty = sp.frequency_penalty;
    rq.sp.repeat_penalty = sp.repeat_penalty; rq.sp.repeat_window = sp.repeat_window;
    rq.sp.max_tokens = sp.max_tokens; rq.sp.ignore_eos = sp.ignore_eos;
    rq.rng = sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    // --parallel 1's snapshot boundary: the stable conversation depth when the cache is on, else the whole prompt (no insert)
    rq.snap_at = (prompt_cache_on_ && cache_prefix_len > 0) ? std::min<uint32_t>(cache_prefix_len, uint32_t(ids.size()))
                                                            : uint32_t(ids.size());
    // P4 B15: --parallel 1's shared-prefix boundary (the same rule: below the snapshot boundary, the cache on; the 27B unless
    // IE_QWEN35_SHARED_PREFIX=0, P4 B18 / B25 -- its model rounds it onto the piece grid, q27_prefill_ops)
    rq.share_at = (q35m_ || q27_share_) ? shared_prefix_boundary(shared_prefix_len, rq.snap_at, prompt_cache_on_) : 0u;
    // --parallel 1's reply snapshot rule (the gen-cache): the caller asks, the cache is on, IE_NO_GEN_CACHE unset
    rq.reply_cache = reply_cache && prompt_cache_on_ && std::getenv("IE_NO_GEN_CACHE") == nullptr;
    rq.think_close = think_close_id_;   // P4 B27
    rq.anchor = anchor && prompt_cache_on_ && cache_prefix_len > 0;   // P4 B36 (B): snap_at is the last user query's end
    if (rq.sp.max_tokens == 0) { res.finish_reason = "length"; return res; }   // --parallel 1: zero steps
    // 2026-10-21: the lanes' images (the 27B's, the crown's), encoded now on this request's thread (the tower on card 1
    // beside the running pipe, under qvis_mu_) and staged on the lane in its serial turn (the lanes model's prefix_prepare).
    // Pad ids cannot tell one image from another, so the request stays out of the prompt cache: no restore, snapshot, shared
    // prefix or reply snapshot (--parallel 1's rule for image requests); on the crown, out of the lane's own checkpoint and
    // lane 0's restart points too.
    LanesVision vis;
    if (imgs && !imgs->empty()) {
        std::vector<uint64_t> hash;
        const auto t0 = std::chrono::steady_clock::now();
        if (auto e = qvis_encode(ids, *imgs, vis.rows, vis.spans, hash, vis.pos3, vis.delta); !e.empty()) {
            res.finish_reason = "error: " + e;
            return res;
        }
        rq.vision = &vis;
        rq.snap_at = uint32_t(ids.size());
        rq.share_at = 0;
        rq.reply_cache = false;
        rq.anchor = false;
        std::fprintf(stderr, "[vision] lanes: %zu image span(s), %zu prompt rows, decode rope delta %d (encoded in %.0f ms)\n",
                     vis.spans.size(), vis.pos3.size() / 3, vis.delta,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (q27_) rq.restore_ms = &res.restore_ms;   // 27B only; run waits for all prepare work on this request
    const LanesResult lr = (q35m_ ? q35m_->serve : q27_ ? q27_->serve : dense_lanes_->serve)->run(rq, on_token);   // (P4 B18: the 27B's lanes too)
    res.text = lr.text;
    res.answer_start = lr.answer_start;
    res.finish_reason = lr.finish_reason;
    res.cached_tokens = lr.cached_tokens;
    res.lane = lr.lane; res.lane_ctx = lr.lane_ctx;
    res.completion_tokens = lr.completion_tokens;
    res.prefill_ms = lr.prefill_ms;
    res.decode_ms = lr.decode_ms;
    res.cache_source = lr.cache_source;
    return res;
}

namespace {
// P4 B18 (docs/lanes/LANES_SERVE.md): the Qwen3.8-27B split's LanesModel -- the hooks the shared lanes module calls, in place of
// the slot banks + BatchStepper (IE_QWEN35_LANES=0 keeps those). A lane is one sequence's KV + DeltaNet state on both cards
// (Qwen35SplitModel::select_lane). The card pipe's stage 0 runs card 0's layers into the lane's host residual, stage 1 runs
// card 1's layers and the head (the logits stay on card 1); the done callback samples them there with the engine's own GPU
// sampler and seed rule. The prompt cache is the engine's shared FleetPrefixCache, used exactly as --parallel 1 uses it. Every
// prefill piece is --parallel 1's (include/ie/q27_lanes.hpp: the pipelined ranges, the kernels of each 1-row piece), so a
// lane's numerics are --parallel 1's; decode rows run forward_slots' walk (bit-identical to forward(T = 1), Phase 2a).
class Q27LanesModel final : public LanesModel {
public:
    // rows = the pipe groups the decoding lanes' 1-row steps (up to 16 a group; group_cap 0 = AUTO: one group per card, the two
    // cards pipelined; 16 = every decoding lane in one group, the cards in sequence like the joint step) and a group runs as one
    // card step (Qwen35SplitModel::forward_stage_rows); off: one lane a card step.
    Q27LanesModel(Qwen35SplitModel& m, FleetPrefixCache* cache, const Tokenizer& tok, const int32_t* stop_ids, const int32_t* tool_ids,
                  uint32_t pf_chunk, bool pipeline, bool rows, uint32_t group_cap)
        : m_(m), cache_(cache), tok_(tok), pf_chunk_(pf_chunk), pipeline_(pipeline), H_(m.config().dense.hidden),
          V_(m.config().dense.vocab), rows_(rows),
          pipe_(m.n_lanes(), pf_chunk, H_ / 2, m.n_stages(),   // the residual [T, hidden] fp16 = hidden / 2 floats a row; P4 B58: one stage a card (tensor parallel: one stage, both cards)
                [this](uint32_t s, const Glm5LanePipe::Step& st) { return stage(s, st); },
                [this](uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gw) { return stage_rows(s, steps, gw); },
                Qwen35SplitModel::kMaxRows, group_cap) {
        stop_[0] = tok.eos_token_id(); stop_[1] = stop_ids[0]; stop_[2] = stop_ids[1];
        tool_[0] = tool_ids[0]; tool_[1] = tool_ids[1];
    }
    ~Q27LanesModel() override {
        (void)pipe_.stop();
        if (rows_) {   // how the decode steps grouped (groups that finished every stage, by size)
            const std::vector<uint64_t> gs = pipe_.group_sizes();
            std::string line;
            for (size_t g = 1; g < gs.size(); ++g)
                if (gs[g]) line += " " + std::to_string(g) + ":" + std::to_string(gs[g]);
            const Glm5LanePipe::RegroupStats rg = pipe_.regroup_stats();
            std::fprintf(stderr, "[qwen35split] lane rows: groups by size (rows:count)%s; regroup waits %llu, merges %llu, timeouts %llu "
                                 "(%.0f ms waited)\n", line.empty() ? " none" : line.c_str(), (unsigned long long)rg.waits,
                         (unsigned long long)rg.merges, (unsigned long long)rg.timeouts, rg.wait_ms);
        }
        sycl::queue& q = hq();
        try { q.wait(); } catch (...) {}
        for (void* p : dev_) if (p) sycl::free(p, q);
    }
    // Per-lane sampler buffers on card 1 (the pick, the repetition window, the prompt's kept logits), a group's picks, and the
    // serial turn's two residual buffers.
    std::string init() {
        if (H_ % 2) return "qwen35split lanes: odd hidden size";
        sycl::queue& q = hq();
        const uint32_t n = m_.n_lanes();
        pick_.resize(n); recent_.resize(n); kept_.resize(n);
        lg_.assign(n, m_.logits());
        picks_dev_  = sycl::malloc_device<int32_t>(n, q);
        picks_host_ = sycl::malloc_host<int32_t>(n, q);
        dev_.insert(dev_.end(), {picks_dev_, picks_host_});
        if (!picks_dev_ || !picks_host_) return "qwen35split lanes: group sampler buffers alloc failed";
        for (uint32_t i = 0; i < n; ++i) {
            pick_[i]   = sycl::malloc_device<int32_t>(1, q);
            recent_[i] = sycl::malloc_device<int32_t>(512, q);
            kept_[i]   = sycl::malloc_device<sycl::half>(V_, q);
            dev_.insert(dev_.end(), {pick_[i], recent_[i], kept_[i]});
            if (!pick_[i] || !recent_[i] || !kept_[i]) return "qwen35split lanes: sampler buffers (card 1) alloc failed";
        }
        for (auto& x : xb_) x.resize(uint64_t(pf_chunk_) * H_);
        return {};
    }
    uint64_t host_bytes() const { return pipe_.host_bytes() + 2 * uint64_t(pf_chunk_) * H_ * sizeof(sycl::half); }
    // 2026-10-21: the crown's rows-mode regroup wait (P4 B42; 0 = off), and its counts with the decode groups by size for
    // /health "pipe"
    void set_regroup(uint32_t wait_us) { pipe_.set_regroup(wait_us); }
    std::string pipe_stats() const override {
        if (!rows_) return {};
        const std::vector<uint64_t> gs = pipe_.group_sizes();
        const Glm5LanePipe::RegroupStats rg = pipe_.regroup_stats();
        std::string js = "{\"groups\":[";
        for (size_t g = 1; g < gs.size(); ++g) js += (g > 1 ? "," : "") + std::to_string(gs[g]);
        char b[160];
        std::snprintf(b, sizeof b, "],\"regroup_waits\":%llu,\"regroup_merges\":%llu,\"regroup_timeouts\":%llu,\"regroup_wait_ms\":%.0f}",
                      (unsigned long long)rg.waits, (unsigned long long)rg.merges, (unsigned long long)rg.timeouts, rg.wait_ms);
        return js + b;
    }

    const char* tag() const override { return "q27 lanes"; }
    // (2026-10-22: lazy lanes. Lane 0 is the serial-turn lane with the whole --ctx: not "warm" for the choice, or every single
    // request would land on it and a second request on a pipe lane could not overlap with it -- measured 33 tok/s for the
    // pair against ~53 for two pipe lanes; it is still the lane for a prompt beyond the pipe lanes' context.)
    bool lane_warm(uint32_t lane) const override { return lane != 0 && m_.lane_ready(lane); }
    // (lanes_serve.hpp) a lane created on its first request needs its KV / DeltaNet state and round buffers on BOTH cards;
    // the prompt cache gives its memory back to a filling lane, so what it holds counts as free
    // (1 GiB stays free for a first request's working buffers). 2026-11-28: at ctx 222222 / 8 lanes of 60000 eight at once filled both cards to the
    // last MiB and every lane stalled.
    bool lane_usable(uint32_t lane) const override {
        if (lane == 0 || m_.lane_ready(lane)) return true;
        const uint64_t fr = free_vram_min();
        if (!fr) return true;                                   // a card that does not report its free memory: as before
        uint64_t need = 0;
        for (uint32_t d = 0; d < m_.n_devices(); ++d) need = std::max(need, m_.lane_bytes(d) + m_.lane_mtp_bytes(d));
        bool ok = fr + (cache_ ? cache_->held_bytes_max() : 0) >= need + (uint64_t(1) << 30);
        if (!ok) {   // 2026-11-29: a lone lane's long rounds give their checkpoints back for the lane (Qwen35SplitModel::drop_long_rounds)
            const uint64_t lb = m_.long_rounds_bytes();
            if (lb && fr + lb + (cache_ ? cache_->held_bytes_max() : 0) >= need + (uint64_t(1) << 30)) ok = m_.drop_long_rounds();
        }
        static std::atomic<bool> said{false};
        if (!ok && !said.exchange(true))
            std::fprintf(stderr, "[lanes] lane %u is not created: the cards have %.2f GiB free and a lane takes %.2f GiB (1 GiB stays free). "
                                 "Requests beyond the lanes already in use wait for one of them.\n", lane, fr / 1073741824.0, need / 1073741824.0);
        return ok;
    }
    // the smallest free memory over the cards, now (0 when a card does not report it)
    uint64_t free_vram_min() const {
        uint64_t mn = UINT64_MAX;
        for (uint32_t d = 0; d < m_.n_devices(); ++d) {
            const sycl::device dv = m_.fleet()->dev(d).device();
            if (!dv.has(sycl::aspect::ext_intel_free_memory)) return 0;
            mn = std::min(mn, uint64_t(dv.get_info<sycl::ext::intel::info::device::free_memory>()));
        }
        return mn == UINT64_MAX ? 0 : mn;
    }
    uint32_t n_lanes() const override { return m_.n_lanes(); }
    // the engine's rule: a prompt must be below ctx - 8, and the reply fits in ctx - 8 - prompt
    uint32_t lane_cap(uint32_t lane) const override { const uint32_t c = m_.lane_ctx(lane); return c > 8 ? c - 8 : 0; }
    // The prompt cache is shared by every lane (a restore copies into the lane): the choice is the reply room, then the
    // smallest capacity, then the least recently used.
    uint32_t own_match(uint32_t, std::span<const int32_t>) const override { return 0; }
    bool occupied(uint32_t) const override { return false; }
    uint32_t last_end(uint32_t) const override { return 0; }

    std::string prefix_prepare(uint32_t lane, const LanesRequest& rq, uint32_t& reused, std::string& source) override {
        source.clear();   // (--parallel 1 reports no cache source on this arch)
        {   // 2026-10-22: a lazy lane's state on its first request; it takes its VRAM back from the prompt cache, which
            // sized itself with the lanes idle (an eager-sized cache beside a filling lane paged the cards: 4 s stalls)
            const bool had = m_.lane_ready(lane);
            if (auto e = m_.lane_ensure(lane); !e.empty()) return e;
            if (!had && cache_) {   // Q27's exclusive serial turn, not the scheduler mutex
                const uint64_t before = cache_->config().max_dev_bytes;
                cache_->fit_budget(free_vram_min(), uint64_t(2) << 30);
                std::fprintf(stderr, "[27b-split-cache] lane %u filled: the cache's budget %.2f -> %.2f GB a card (what the cards hold "
                                     "for it plus their free memory less 2 GiB)\n", lane, before / 1e9, cache_->config().max_dev_bytes / 1e9);
            }
        }
        m_.select_lane(lane);
        forget_round(lane);   // (2026-10-21: the lane's next MTP round waits for a step of this sequence)
        if (rq.vision) {   // 2026-10-21: the request's images on its lane; no restore (pad ids cannot key the cache)
            const LanesVision& v = *rq.vision;
            reused = 0;
            m_.reset_state();
            return m_.set_lane_vision(lane, v.rows.data(), v.spans, v.pos3.data(), uint32_t(v.pos3.size() / 3), v.delta);
        }
        m_.clear_lane_vision(lane);   // (a text request after an image one: the text path's rope, no splice)
        bool cold_reset_done = false;
        reused = cache_ ? fleet_cache_restore(m_, *cache_, *rq.ids, "27b-split-cache", rq.restore_ms, &cold_reset_done) : 0;
        if (!reused && !cold_reset_done) m_.reset_state(); // ordinary miss or hot-restore failure
        return {};
    }
    LanesPlan plan(const LanesRequest& rq, uint32_t reused) override { return q27_plan(ops(rq, reused), reused, uint32_t(rq.ids->size())); }
    // the shared prefix [0, pos) into the prompt cache (--parallel 1's insert at the grid cut of share_at; IE_QWEN35_SHARED_PREFIX=0 off)
    std::string mark(uint32_t lane, const LanesRequest& rq, uint32_t pos) override {
        if (!cache_ || rq.vision) return {};
        m_.select_lane(lane);
        return insert(rq, pos, "shared prefix");
    }
    uint32_t cache_peek(const LanesRequest& rq) const override {
        if (!cache_ || rq.vision) return 0;
        // Q27 drains every serial turn: no callback peeks during mutation. A
        // drain-free prepare/mark must add a cache lock before enabling it.
        const uint32_t M = cache_->peek_longest_match(*rq.ids);
        return M < rq.ids->size() ? M : 0u;
    }
    std::string prefill_serial(uint32_t lane, const LanesRequest& rq, std::span<const LanesChunk> chunks,
                               const std::function<bool()>& stop, size_t& done) override {
        m_.select_lane(lane);
        std::vector<Q27Piece> ps;
        for (const auto& [p0, n] : chunks) ps.push_back(Q27Piece{p0, n, false});   // (a plan never holds a 1-row pk piece)
        return run_pieces(lane, rq.ids->data(), ps, stop, done);
    }
    // --parallel 1's ops from Tp on: the pieces (a 1-row pipelined one through the prefill kernels) and the inserts
    std::string prompt_end(uint32_t lane, const LanesRequest& rq, uint32_t Tp, uint32_t reused, bool kept) override {
        m_.select_lane(lane);
        bool ran = false;
        const std::string e = q27_walk_rest(
            q27_rest(ops(rq, reused), Tp),
            [&](std::span<const Q27Piece> ps) { size_t done = 0; return run_pieces(lane, rq.ids->data(), ps, {}, done); },
            [&](const Q27Op& o) { (void)insert(rq, o.at, o.kind == Q27Op::kShared ? "shared prefix" : "snapshot"); },
            ran);
        if (!e.empty()) return e;
        if (ran) kept = false;
        if (!kept) { lg_[lane] = m_.logits(); keep_logits(lane); }   // (the serial pieces' logits)
        return {};
    }
    std::string reset_lane(uint32_t lane) override {
        // the pipe's record first (position 0, a failed step's mark cleared): no device state, and it must happen even when
        // the model's reset below throws
        const std::string pe = pipe_.reset_lane(lane);
        try {
            m_.select_lane(lane);
            m_.reset_state();
            m_.clear_lane_vision(lane);
            forget_round(lane);
            for (uint32_t d = 0; d < m_.n_devices(); ++d) m_.fleet()->dev(d).queue().wait();
        } catch (const sycl::exception& x) { return x.what(); }
        return pe;
    }
    // --parallel 1's reply snapshot (the gen-cache endpoint at prompt ++ reply). --parallel 1 forwards every sampled id, the
    // last one of a "length" reply too (a 1-row decode step); a lane has not forwarded that one yet, so it runs here first.
    std::string finish(uint32_t lane, const LanesRequest& rq, std::span<const int32_t> out, const std::string&,
                       uint32_t pos) override {
        if (!cache_ || rq.vision) return {};
        const auto t0 = std::chrono::steady_clock::now();
        m_.select_lane(lane);
        std::vector<int32_t> full(rq.ids->begin(), rq.ids->end());
        full.insert(full.end(), out.begin(), out.end());
        if (pos + 1 == full.size()) {
            const Q27Piece last{pos, 1, false};
            size_t done = 0;
            if (auto e = run_pieces(lane, full.data(), std::span<const Q27Piece>(&last, 1), {}, done); !e.empty())
                return "reply snapshot: forwarding the last id: " + e;
            pos += 1;
        }
        if (pos != full.size())
            return "reply snapshot: the lane holds " + std::to_string(pos) + " positions, prompt ++ reply is " + std::to_string(full.size());
        const std::string e = cache_->insert(m_, full);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (e.empty()) std::fprintf(stderr, "[27b-split-cache] reply snapshot at depth %zu (%.1f ms)\n", full.size(), ms);
        else           std::fprintf(stderr, "[27b-split-cache] reply snapshot skipped: %s\n", e.c_str());
        return {};
    }
    int32_t sample(uint32_t lane, bool first, const LanesSampling& sp, std::span<const int32_t> window, uint64_t seed,
                   std::string& err) override {
        sycl::queue& q = hq();
        sycl::half* lg = first ? kept_[lane] : lg_[lane];
        int32_t pick = 0;
        try {
            if (!window.empty()) {
                m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], window.data(), window.size() * sizeof(int32_t));
                if (!sp.filter) sampling_penalties(q, lg, V_, recent_[lane], uint32_t(window.size()), sp.repeat_penalty, sp.presence_penalty,
                                   sp.frequency_penalty);
            }
            if (sp.filter && !guard_mask_half(q, lg, V_, sp, recent_[lane], uint32_t(window.size()))) {
                return kLanesNoSelectableToken;
            }
            sample_softmax_topk_topp(q, lg, pick_[lane], V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seed);
            m_.fleet()->dev(m_.head_dev()).d2h(&pick, pick_[lane], sizeof(pick));   // pinned stage (issue #2)
        } catch (const sycl::exception& x) { err = x.what(); }
        return pick;
    }
    void keep_logits(uint32_t lane) override {
        hq().memcpy(kept_[lane], lg_[lane], uint64_t(V_) * sizeof(sycl::half)).wait();
    }
    // a group's ids: per row sample()'s kernels on that lane's logits row, then ONE readback of the G picks (pinned host)
    std::string sample_rows(std::span<const uint32_t> lanes, std::span<const LanesSampling* const> sp,
                            std::span<const std::span<const int32_t>> windows, std::span<const uint64_t> seeds,
                            std::span<int32_t> picks) override {
        sycl::queue& q = hq();
        const uint32_t G = uint32_t(lanes.size());
        if (G > m_.n_lanes()) return "sample_rows: " + std::to_string(G) + " rows, " + std::to_string(m_.n_lanes()) + " lanes";
        try {
            for (uint32_t r = 0; r < G; ++r) {
                const uint32_t lane = lanes[r];
                const LanesSampling& s = *sp[r];
                sycl::half* lg = lg_[lane];
                if (!windows[r].empty()) {
                    m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    if (!s.filter) sampling_penalties(q, lg, V_, recent_[lane], uint32_t(windows[r].size()), s.repeat_penalty, s.presence_penalty,
                                       s.frequency_penalty);
                }
                if (s.filter && !guard_mask_half(q, lg, V_, s, recent_[lane], uint32_t(windows[r].size()))) {
                    // Initialize this result slot without drawing from the empty row.
                    // The common readback preserves this row-local failure alongside healthy picks.
                    q.fill(picks_dev_ + r, kLanesNoSelectableToken, 1);
                    continue;
                }
                sample_softmax_topk_topp(q, lg, picks_dev_ + r, V_, s.temperature, s.top_k, s.top_p, s.min_p, seeds[r]);
            }
            q.memcpy(picks_host_, picks_dev_, G * sizeof(int32_t)).wait();
        } catch (const sycl::exception& x) { return x.what(); }
        for (uint32_t r = 0; r < G; ++r) picks[r] = picks_host_[r];
        return {};
    }
    bool is_stop(int32_t id) const override { return id == stop_[0] || id == stop_[1] || id == stop_[2]; }
    std::string detok(std::span<const int32_t> out) const override {
        return tok_.decode(out, /*skip_special=*/true, /*keep_special=*/std::span<const int32_t>(tool_, 2));
    }
    std::string guard_detok(std::span<const int32_t> out) const override { return tok_.decode(out, /*skip_special=*/false); }
    uint32_t vocab() const override { return V_; }
    std::string pipe_start(DoneFn done) override { return pipe_.start(std::move(done)); }
    bool        rows() const override { return rows_; }
    std::string pipe_start_rows(DoneFn done, RowsDoneFn rows_done) override { return pipe_.start(std::move(done), std::move(rows_done)); }
    std::string pipe_submit(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe_.submit(lane, ids, T, pos0); }
    uint32_t    abort() override { return pipe_.cancel(); }   // P4 B33 (its forward has no layer-boundary stop)
    std::string pipe_pause() override { return pipe_.pause(); }
    std::string pipe_resume() override { return pipe_.resume(); }
    bool        pipe_paused() const override { return pipe_.paused(); }
    std::string pipe_stop() override { return pipe_.stop(); }
    std::string pipe_error() const override { return pipe_.error(); }
    uint32_t    pipe_max_rows() const override { return pipe_.max_rows(); }

    // 2026-10-21: MTP draft rounds on the lanes (--spec): the model's round state for every lane (V rows a round), the
    // rows' picks, and the per-lane mark that tells the two stage threads which step is a round
    std::string init_draft(uint32_t V) {
        if (auto e = m_.init_lane_mtp(V); !e.empty()) return e;
        sycl::queue& q = hq();
        draft_picks_dev_  = sycl::malloc_device<int32_t>(16, q);
        draft_picks_host_ = sycl::malloc_host<int32_t>(16, q);
        dev_.insert(dev_.end(), {draft_picks_dev_, draft_picks_host_});
        if (!draft_picks_dev_ || !draft_picks_host_) return "MTP round picks alloc failed";
        round_.assign(m_.n_lanes(), {0u, 0u});
        draft_V_ = m_.lane_mtp_rows();
        return {};
    }
    uint32_t draft_rows() const override { return draft_V_; }
    std::string draft(uint32_t lane, int32_t next, uint32_t pos, const LanesSampling& sp, uint64_t seed,
                      std::vector<int32_t>& out) override {
        Qwen35SplitModel::SpecDraftSampling ds;
        ds.temperature = sp.temperature; ds.top_k = sp.top_k; ds.top_p = sp.top_p; ds.min_p = sp.min_p; ds.seed = seed;
        return m_.lane_draft(lane, next, pos, ds, out);
    }
    void set_round_rows(uint32_t rows) { pipe_.set_round_rows(rows); }   // (2026-11-28: rounds of several lanes in one step)
    bool draft_guarded() const override { return true; }   // (sample_draft's guarded rows)
    void draft_alone(bool alone) override { m_.set_lane_alone(alone); }
    bool draft_rows(std::span<const uint32_t> lanes, std::span<const int32_t> next, std::span<const uint32_t> pos,
                    std::vector<std::vector<int32_t>>& outs) override {
        if (lanes.size() != next.size() || lanes.size() != pos.size()) return false;
        return m_.lane_draft_rows(lanes, next.data(), pos.data(), outs);
    }
    std::string pipe_submit_draft(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override {
        if (!draft_V_ || lane >= round_.size()) return "MTP rounds are off";
        { std::lock_guard<std::mutex> g(round_mu_); round_[lane] = {T, pos0}; }
        std::string e = pipe_.submit(lane, ids, T, pos0, /*front=*/false, /*round=*/true);
        if (!e.empty()) forget_round(lane);
        return e;
    }
    std::string sample_draft(uint32_t lane, uint32_t rows, const LanesSampling& sp, std::span<const std::span<const int32_t>> windows,
                             std::span<const uint64_t> seeds, std::span<int32_t> picks) override {
        if (rows > draft_V_ || rows > 16) return "sample_draft: " + std::to_string(rows) + " rows";
        const sycl::half* all = m_.lane_round_logits(lane);
        if (!all) return "sample_draft: lane " + std::to_string(lane) + " has no round logits";
        sycl::queue& q = hq();
        if (sp.filter) {   // 2026-11-28: a guarded round (draft_guarded): row by row, the guard advancing with each pick
            if (!sp.advance) return "sample_draft: a guarded round needs the advance hook";
            try {
                for (uint32_t r = 0; r < rows; ++r) {
                    sycl::half* lg = const_cast<sycl::half*>(all) + uint64_t(r) * V_;
                    if (!windows[r].empty())
                        m_.fleet()->dev(m_.head_dev()).h2d(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    if (!guard_mask_half(q, lg, V_, sp, recent_[lane], uint32_t(windows[r].size()))) {
                        for (uint32_t k = r; k < rows; ++k) picks[k] = kLanesNoSelectableToken;   // (commit ends the lane at row r)
                        return {};
                    }
                    sample_softmax_topk_topp(q, lg, draft_picks_dev_ + r, V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
                    q.memcpy(draft_picks_host_ + r, draft_picks_dev_ + r, sizeof(int32_t)).wait();
                    picks[r] = draft_picks_host_[r];
                    (*sp.advance)(picks[r]);
                }
            } catch (const sycl::exception& x) { return x.what(); }
            return {};
        }
        try {
            for (uint32_t r = 0; r < rows; ++r) {   // (in order on the queue: recent_[lane] is row r's while its kernels run)
                sycl::half* lg = const_cast<sycl::half*>(all) + uint64_t(r) * V_;
                if (!windows[r].empty()) {
                    m_.fleet()->dev(m_.head_dev()).h2d_async(recent_[lane], windows[r].data(), windows[r].size() * sizeof(int32_t));
                    sampling_penalties(q, lg, V_, recent_[lane], uint32_t(windows[r].size()), sp.repeat_penalty, sp.presence_penalty,
                                       sp.frequency_penalty);
                }
                sample_softmax_topk_topp(q, lg, draft_picks_dev_ + r, V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seeds[r]);
            }
            q.memcpy(draft_picks_host_, draft_picks_dev_, rows * sizeof(int32_t)).wait();
        } catch (const sycl::exception& x) { return x.what(); }
        for (uint32_t r = 0; r < rows; ++r) picks[r] = draft_picks_host_[r];
        return {};
    }
    std::string draft_keep(uint32_t lane, uint32_t rows, uint32_t kept, uint32_t pos0) override {
        if (auto e = m_.lane_round_keep(lane, kept); !e.empty()) return e;
        return kept < rows ? pipe_.rewind_lane(lane, pos0 + kept) : std::string();
    }

private:
    sycl::queue& hq() { return m_.fleet()->dev(m_.head_dev()).queue(); }
    void forget_round(uint32_t lane) {
        m_.lane_mtp_forget(lane);
        std::lock_guard<std::mutex> g(round_mu_);
        if (lane < round_.size()) round_[lane] = {0u, 0u};
    }
    std::vector<Q27Op> ops(const LanesRequest& rq, uint32_t reused) const {   // (an image request: no cache inserts)
        return q27_prefill_ops(uint32_t(rq.ids->size()), reused, rq.snap_at, rq.share_at, cache_ != nullptr && !rq.vision,
                               pf_chunk_, pipeline_);
    }
    // the selected lane's state [0, pos) of rq.ids into the prompt cache (--parallel 1's inserts); logged, never the request's error
    std::string insert(const LanesRequest& rq, uint32_t pos, const char* what) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> pref(rq.ids->begin(), rq.ids->begin() + pos);
        const std::string e = cache_->insert(m_, pref);
        std::fprintf(stderr, "[27b-split-cache] %s %u: %s (%.1f ms)\n", what, pos, e.empty() ? "inserted" : e.c_str(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return e;
    }
    // One card's part of one lane's step (a stage thread; only this thread touches that card while the pipe runs). A 1-row
    // pipe step is a decode row (the plan keeps 1-row pipelined pieces out of the pipe).
    std::string stage(uint32_t s, const Glm5LanePipe::Step& st) {
        bool round = false;   // 2026-10-21: the lane's MTP round (its mark: the rows and the position it was submitted with)
        if (draft_V_ && st.T >= 2) {
            std::lock_guard<std::mutex> g(round_mu_);
            round = st.lane < round_.size() && round_[st.lane].first == st.T && round_[st.lane].second == st.pos0;
            if (round && s == m_.head_stage()) round_[st.lane] = {0u, 0u};
        }
        std::string e;
        try {
            e = round ? m_.forward_stage_verify(s, st.lane, st.ids, st.T, st.pos0, reinterpret_cast<sycl::half*>(st.wide))
                      : m_.forward_stage(s, st.lane, st.ids, st.T, st.pos0, reinterpret_cast<sycl::half*>(st.wide), false);
        }
        catch (const std::exception& x) { e = x.what(); }
        if (!e.empty()) {
            try { m_.fleet()->dev(s).queue().wait(); } catch (...) {}   // nothing of a failed step still runs
            if (round) forget_round(st.lane);
        }
        else if (s == m_.head_stage() && !round) lg_[st.lane] = m_.logits();   // (a round's rows: lane_round_logits)
        return e;
    }
    // one card's part of a group's step (G >= 2 lanes, one decode row each); card 1 leaves row r's logits at rows_logits() +
    // r * vocab, lane steps[r].lane's until its callback ran (the card's next step waits for it)
    std::string stage_rows(uint32_t s, std::span<const Glm5LanePipe::Step> steps, float* gwide) {
        const uint32_t G = uint32_t(steps.size());
        if (G > Qwen35SplitModel::kMaxRows) return "stage_rows: " + std::to_string(G) + " rows";
        uint32_t lanes[Qwen35SplitModel::kMaxRows], pos[Qwen35SplitModel::kMaxRows];
        int32_t ids[Qwen35SplitModel::kMaxRows];
        if (steps[0].T >= 2) {   // 2026-11-28: a group of draft ROUNDS (the pipe groups rounds only with rounds; one stage)
            uint32_t Ts[Qwen35SplitModel::kMaxRows], R = 0;
            for (uint32_t g = 0; g < G; ++g) {
                if (steps[g].T < 2 || R + steps[g].T > Qwen35SplitModel::kMaxRows) return "stage_rows: a rounds group of " + std::to_string(G) + " lanes does not fit";
                lanes[g] = steps[g].lane; pos[g] = steps[g].pos0; Ts[g] = steps[g].T;
                for (uint32_t t = 0; t < steps[g].T; ++t) ids[R + t] = steps[g].ids[t];
                R += steps[g].T;
            }
            {
                std::lock_guard<std::mutex> g2(round_mu_);
                for (uint32_t g = 0; g < G; ++g) if (lanes[g] < round_.size()) round_[lanes[g]] = {0u, 0u};
            }
            std::string e;
            try { e = m_.forward_stage_verify_rows(s, std::span<const uint32_t>(lanes, G), ids, Ts, pos); }
            catch (const std::exception& x) { e = x.what(); }
            if (!e.empty()) {
                for (uint32_t d = 0; d < m_.n_devices(); ++d) { try { m_.fleet()->dev(d).queue().wait(); } catch (...) {} }
                for (uint32_t g = 0; g < G; ++g) m_.lane_mtp_forget(lanes[g]);
            }
            return e;
        }
        for (uint32_t r = 0; r < G; ++r) { lanes[r] = steps[r].lane; ids[r] = steps[r].ids[0]; pos[r] = steps[r].pos0; }
        std::string e;
        try { e = m_.forward_stage_rows(s, std::span<const uint32_t>(lanes, G), ids, pos, reinterpret_cast<sycl::half*>(gwide)); }
        catch (const std::exception& x) { e = x.what(); }
        if (!e.empty()) { try { m_.fleet()->dev(s).queue().wait(); } catch (...) {} }
        else if (s == m_.head_stage())
            for (uint32_t r = 0; r < G; ++r) lg_[lanes[r]] = m_.rows_logits() + uint64_t(r) * V_;
        return e;
    }
    // Pieces on the lane, card 1 of piece k beside card 0 of piece k + 1 (per card the same launches in the same order as
    // --parallel 1's forward_pipelined), `stop` asked before each piece after the first.
    std::string run_pieces(uint32_t lane, const int32_t* ids, std::span<const Q27Piece> ps, const std::function<bool()>& stop,
                           size_t& done) {
        done = 0;
        if (m_.n_stages() == 1) {   // P4 B58: one card, one stage: the pieces in order (tensor parallel: one stage, both cards)
            for (size_t k = 0; k < ps.size(); ++k) {
                if (k > 0 && stop && stop()) break;
                std::string e0;
                try { e0 = m_.forward_stage(0, lane, ids + ps[k].pos0, ps[k].rows, ps[k].pos0, xb_[0].data(), ps[k].pk); }
                catch (const std::exception& x) { e0 = x.what(); }
                if (!e0.empty()) return "card 0: " + e0;
                ++done;
            }
            return {};
        }
        sycl::half* wb2[2] = {xb_[0].data(), xb_[1].data()};
        std::future<std::string> bfut;
        std::string err;
        for (size_t k = 0; k < ps.size(); ++k) {
            if (k > 0 && stop && stop()) break;
            const uint32_t p0 = ps[k].pos0, n = ps[k].rows;
            const bool pk = ps[k].pk;
            sycl::half* wb = wb2[k & 1];
            std::string e0;
            try { e0 = m_.forward_stage(0, lane, ids + p0, n, p0, wb, pk); }
            catch (const std::exception& x) { e0 = x.what(); }
            if (!e0.empty()) { err = "card 0: " + e0; break; }
            if (bfut.valid()) {
                if (auto e = bfut.get(); !e.empty()) { err = "card 1: " + e; break; }
                ++done;
            }
            Qwen35SplitModel* mp = &m_;
            bfut = std::async(std::launch::async, [mp, lane, wb, n, p0, pk]() -> std::string {
                try { return mp->forward_stage(1, lane, nullptr, n, p0, wb, pk); }
                catch (const std::exception& x) { return x.what(); }
            });
        }
        if (bfut.valid()) {
            const std::string e = bfut.get();
            if (e.empty()) ++done;
            else if (err.empty()) err = "card 1: " + e;
        }
        return err;
    }

    Qwen35SplitModel& m_;
    FleetPrefixCache* cache_;   // null = the prompt cache is off
    const Tokenizer& tok_;
    uint32_t pf_chunk_;
    bool pipeline_;             // --parallel 1's pipelined prefill (IE_QWEN35_NO_PIPELINE / IE_QWEN35_PIPELINE=0 off)
    uint32_t H_, V_;
    bool rows_;
    CardPipe pipe_;
    std::vector<sycl::half> xb_[2];
    int32_t stop_[3] = {-1, -1, -1};
    int32_t tool_[2] = {-1, -1};
    std::vector<int32_t*> pick_, recent_;
    std::vector<sycl::half*> kept_;
    std::vector<sycl::half*> lg_;          // [lane] where its last step's logits are (card 1)
    int32_t* picks_dev_ = nullptr;         // [n_lanes] a group's picks (card 1)
    int32_t* picks_host_ = nullptr;        // [n_lanes] pinned host
    std::vector<void*> dev_;
    // 2026-10-21 MTP rounds (init_draft)
    uint32_t draft_V_ = 0;
    std::mutex round_mu_;
    std::vector<std::pair<uint32_t, uint32_t>> round_;   // [lane] (rows, pos0) of its round in the pipe; (0, 0) = none
    int32_t* draft_picks_dev_ = nullptr;   // [16] a round's picks (card 1)
    int32_t* draft_picks_host_ = nullptr;
};
}  // namespace

// P4 B18: the 27B split's lanes (allocated in the load branch) to the shared lanes module. Rows on by default when every
// projection is Q8_0 (IE_QWEN35_ROWS=0 = one lane a card step); IE_QWEN35_GROUP_LANES = a fixed group cap (0 / unset = AUTO:
// one group per card, the cards pipelined; 16 = one group of every decoding lane, the cards in sequence).
std::string Engine::q27_lanes_init() {
    Qwen35SplitModel& m = qwen35_split_model_;
    const char* cold = std::getenv("IE_QWEN35_LANES_COLD_PREFIX");
    if (cold && std::strcmp(cold,"1")==0 && prompt_cache_on_ && !opts_.int8_kv && m.tensor_parallel() && m.n_devices()==2)
        fleet_cache_.enable_q27_cold();
    const uint32_t pf = q27_prefill_chunk(opts_.max_ctx, std::getenv("IE_QWEN35_PREFILL_CHUNK"));
    const bool pipeline = !std::getenv("IE_QWEN35_NO_PIPELINE") &&
                          !(std::getenv("IE_QWEN35_PIPELINE") && std::atoi(std::getenv("IE_QWEN35_PIPELINE")) == 0);   // (generate's rule)
    const std::string rows_why = m.rows_off_reason();
    const char* rv = std::getenv("IE_QWEN35_ROWS");
    const bool rows = rows_why.empty() && !(rv && std::string(rv) == "0");
    uint32_t gcap = 0;
    if (const char* v = std::getenv("IE_QWEN35_GROUP_LANES"))
        gcap = uint32_t(std::clamp(std::atoi(v), 0, int(Qwen35SplitModel::kMaxRows)));
    auto lm = std::make_unique<Q27LanesModel>(m, prompt_cache_on_ ? &fleet_cache_ : nullptr, tok_, stop_ids_, tool_call_ids_, pf,
                                              pipeline, rows, gcap);
    if (auto e = lm->init(); !e.empty()) return e;
    std::fprintf(stderr, "[qwen35split] %u request lanes (lane 0 ctx %u, lanes 1..%u ctx %u; %.3f + %.3f GiB VRAM per extra lane, "
                         "prefill pieces of %u rows, host %.2f GiB): ie serve --parallel decodes them together through the card pipe "
                         "(IE_QWEN35_LANES=0 = the joint-step path)\n",
                 m.n_lanes(), m.lane_ctx(0), m.n_lanes() - 1, m.lane_ctx(1), m.lane_bytes(0) / 1073741824.0,
                 m.lane_bytes(1) / 1073741824.0, pf, lm->host_bytes() / 1073741824.0);
    if (rows) std::fprintf(stderr, "[qwen35split] lane rows ON: decoding lanes' steps grouped, up to %u rows a card step, group cap %s "
                                   "(IE_QWEN35_ROWS=0 = one lane a step)\n", Qwen35SplitModel::kMaxRows,
                           gcap ? std::to_string(gcap).c_str() : "AUTO (one group per card)");
    else std::fprintf(stderr, "[qwen35split] lane rows OFF (%s): one lane a card step\n",
                      rows_why.empty() ? "IE_QWEN35_ROWS=0" : rows_why.c_str());
    // 2026-10-21 (known_bugs 20): the crown's decode regroup (P4 B42), on by default with rows. Card 1 (the head) is the slower
    // stage, so a landing hands stage 0 one lane at a time: four lanes that fell out of step (a release-candidate run: groups
    // 1:1015 2:255, 44.3 tok/s together against 63.9-65.0 in pairs) kept forming one-lane groups for the rest of the batch.
    // Stage 0 now waits -- at most IE_QWEN35_GROUP_WAIT_US (default 50,000: four Q8_0 lanes in pairs write 64.8 tok/s, one
    // card-1 step ~31 ms, longer at depth) -- for the decode group landing on card 1 before forming a group that would leave
    // 3+ groups rotating; one or two decoders and an MTP round (a multi-row step, which runs alone) never wait. IE_QWEN35_REGROUP=0 = off.
    if (rows) {
        const char* rgv = std::getenv("IE_QWEN35_REGROUP");
        uint32_t regroup_us = (rgv && std::string(rgv) == "0") ? 0u : 50000u;
        if (const char* v = std::getenv("IE_QWEN35_GROUP_WAIT_US"); v && regroup_us)
            regroup_us = uint32_t(std::clamp(std::atoi(v), 1, 1000000));
        lm->set_regroup(regroup_us);
        if (regroup_us)
            std::fprintf(stderr, "[qwen35split] decode regroup ON: stage 0 waits up to %u us for the decode group landing on card 1 before "
                                 "forming a group that would leave 3+ groups rotating (IE_QWEN35_GROUP_WAIT_US; IE_QWEN35_REGROUP=0 = off)\n",
                         regroup_us);
        else std::fprintf(stderr, "[qwen35split] decode regroup OFF (IE_QWEN35_REGROUP=0): groups form from the lanes queued at stage 0\n");
    }
    if (q27_share_) std::fprintf(stderr, "[qwen35split] shared-prefix cache ON (--parallel 1 splits its prefill there too, on the "
                                         "%u-row piece grid; IE_QWEN35_SHARED_PREFIX=0 = off)\n", pf);
    LanesServe::Options so;
    if (const char* v = std::getenv("IE_QWEN35_STEP_TRACE")) so.trace = *v == '1';
    // 2026-10-21: --spec on the lanes = MTP draft rounds (Qwen35SplitModel::init_lane_mtp; --spec-k rows a round): a lane that
    // decodes while at most IE_QWEN35_LANES_MTP_MAX lanes decode (default: the card count -- two lanes on two cards fill
    // both stages, 63.1 against rows groups' 51.8 tok/s together; four lanes are faster in rows groups) drafts with the MTP
    // head and verifies the drafts in one step; more decoding lanes share the cards in rows groups. IE_QWEN35_LANES_MTP=0
    // = off. Rows a round: --spec-k when given, else 3 (two lanes, one alone / both together, tok/s: Q8_0 K=2 27.4 / 49.0, K=3
    // 30.6 / 53.1. The K-quants took 2 until the c32 rows ran on the hardware dot (2026-10-21): Q4_K_M K=2 38.9 / 67.5, K=3
    // 41.9 / 66.2, K=4 41.0 / 64.2; Q6_K K=2 33.1 / 57.1, K=3 37.4 / 61.7).
    if (spec_ && m.mtp_loaded() && ![] { const char* v = std::getenv("IE_QWEN35_LANES_MTP"); return v && *v == '0'; }()) {
        // 2026-11-29: with the draft head's context window one lane's own round takes up to 6 rows and picks its count
        // from how its drafts are doing (Qwen35SplitModel::set_lane_group_rows' note); rounds drafted for several lanes
        // at once keep `rows`.
        const uint32_t rows = opts_.spec_k_set ? opts_.spec_k : 3u;
        const uint32_t rows_max = opts_.spec_k_set || !m.mtp_window() ? rows : 6u;
        m.set_lane_group_rows(rows);
        if (auto e = lm->init_draft(rows_max); !e.empty())
            std::fprintf(stderr, "[qwen35split] lanes MTP OFF: %s\n", e.c_str());
        else {
            so.draft = true;
            // (2026-11-28: the STAGE count, not the card count. Two lanes' rounds overlap only when each can sit on its own
            // stage; tensor parallel is one stage, where two lanes in rounds took turns: 41.2 tok/s together against 51.5
            // in a rows group, the owner's launch, Q8_0)
            so.draft_max = std::min(m.n_stages(), m.n_lanes());
            // 2026-11-28: on ONE stage (tensor parallel, one card) the rounds of several lanes share a step -- every weight
            // read once for all their rows (Glm5LanePipe::set_round_rows, forward_stage_verify_rows) -- so more lanes may
            // draft at once: as many as fit the 16-row step, at most IE_QWEN35_ROUND_LANES. IE_QWEN35_ROUND_GROUPS=0 = each
            // round alone, as before. Default (2026-11-29): 5 on an all-Q8_0 file, where a 9..15-row step has the matrix
            // engine (s8_rows) and the lanes' drafts are made in one pass (lane_draft_rows): Q8_0 2 / 3 / 4 / 5 at once
            // 75.4 / 89.4 / 108.7 / 116.6 tok/s together against 67.5 / 72.0 / 88.5 / 103.0 with 2. A file with K-quant
            // tensors keeps 2: its rows are ALU-bound above 8 (Q6_K with 5: 74.9 / 77.3 / 76.8 against 82.1 / 99.7 / 114.2).
            uint32_t round_lanes = 1;
            if (m.n_stages() == 1 && ![] { const char* v = std::getenv("IE_QWEN35_ROUND_GROUPS"); return v && *v == '0'; }()) {
                round_lanes = m.rows_all_q8() ? 5 : 2;
                if (const char* v = std::getenv("IE_QWEN35_ROUND_LANES")) round_lanes = uint32_t(std::clamp(std::atoi(v), 1, 16));
                round_lanes = std::min({round_lanes, Qwen35SplitModel::kMaxRows / rows, m.n_lanes()});
                if (round_lanes >= 2) { lm->set_round_rows(Qwen35SplitModel::kMaxRows); so.draft_max = round_lanes; }
            }
            if (const char* v = std::getenv("IE_QWEN35_LANES_MTP_MAX"))
                so.draft_max = uint32_t(std::clamp(std::atoi(v), 1, int(m.n_lanes())));
            // rounds while the decoding lanes' contexts sum to at most this many tokens (LanesServe::Options::
            // draft_ctx_budget; measured break-even ~100K: a row's attention ~0.33 ms per 1K of context against a
            // 36 ms step). IE_QWEN35_ROUND_CTX_BUDGET (0 = no limit).
            so.draft_ctx_budget = 100000;
            if (const char* v = std::getenv("IE_QWEN35_ROUND_CTX_BUDGET")) so.draft_ctx_budget = uint64_t(std::max(0ll, std::atoll(v)));
            else if (const char* adaptive = std::getenv("IE_QWEN35_ROUND_CTX_ADAPTIVE");
                     adaptive && std::strcmp(adaptive, "1") == 0 && lm->rows() && m.rows_all_q8() &&
                     m.tensor_parallel() && round_lanes >= 2 && so.draft_max >= 2 && so.draft_max <= round_lanes) {
                so.q27_cluster_policy = true;
                std::fprintf(stderr, "[qwen35split] adaptive round context policy ON for complete Q8 TP decode groups\n");
            }
            std::string per_card;
            for (uint32_t d = 0; d < m.n_devices(); ++d) {
                char b[64];
                std::snprintf(b, sizeof b, "%s%.3f on card %u", d ? ", " : "", m.lane_mtp_bytes(d) / 1073741824.0, d);
                per_card += b;
            }
            std::fprintf(stderr, "[qwen35split] lanes MTP ON (--spec): rounds of %u rows (the MTP head's %u drafts + the lane's next "
                                 "input) while at most %u lane(s) decode; GiB a lane: %s "
                                 "(IE_QWEN35_LANES_MTP=0 = off, IE_QWEN35_LANES_MTP_MAX = the lanes)\n",
                         m.lane_mtp_rows(), m.lane_mtp_rows() - 1, so.draft_max, per_card.c_str());
            if (prompt_cache_on_) {   // 2026-10-22: the rounds' buffers come out of what the prompt cache sized itself on
                uint64_t fmin = UINT64_MAX;
                for (uint32_t d = 0; d < m.n_devices(); ++d) {
                    const sycl::device dv = m.fleet()->dev(d).device();
                    if (!dv.has(sycl::aspect::ext_intel_free_memory)) { fmin = 0; break; }
                    fmin = std::min(fmin, uint64_t(dv.get_info<sycl::ext::intel::info::device::free_memory>()));
                }
                const uint64_t before = fleet_cache_.config().max_dev_bytes;
                fleet_cache_.fit_budget(fmin == UINT64_MAX ? 0 : fmin, uint64_t(2) << 30);
                std::fprintf(stderr, "[27b-split-cache] the MTP rounds are allocated: the cache's budget %.2f -> %.2f GB a card\n",
                             before / 1e9, fleet_cache_.config().max_dev_bytes / 1e9);
            }
        }
    } else if (spec_) std::fprintf(stderr, "[qwen35split] lanes MTP OFF (%s)\n", m.mtp_loaded() ? "IE_QWEN35_LANES_MTP=0" : "no MTP head");
    q27_ = std::make_unique<Q35mLanes>();
    q27_->lanes = std::move(lm);
    q27_->serve = std::make_unique<LanesServe>(*q27_->lanes, so);
    return {};
}

namespace {
// 2026-12-01: a one-card dense model's LanesModel (DenseModelTP's lanes; Q27LanesModel is the model). One stage: a step
// is one forward() of a lane, or one forward_rows() of several lanes' decode rows. No drafts, images or tool-call
// guard. The prompt cache is the engine's, shared by every lane: only the serial turns change it, with the pipe paused
// (serial_drains stays true), and a restore copies into the lane, so an eviction never touches a running chat.
// The pipe's one stage thread and the serial turns (the pipe is paused then) never use the model together.
class DenseLanesModel final : public LanesModel {
public:
    DenseLanesModel(DenseModelTP& m, FleetPrefixCache* cache, const Tokenizer& tok, const int32_t* stop_ids, const int32_t* tool_ids, uint32_t pf_chunk)
        : m_(m), cache_(cache), tok_(tok), pf_chunk_(pf_chunk), V_(m.config().vocab), rows_(m.rows_batched()), host_(V_),
          pipe_(m.n_lanes(), pf_chunk, 1, 1,   // one stage: nothing is handed between cards
                [this](uint32_t, const Glm5LanePipe::Step& st) { return step(st.lane, st.ids, st.T, st.pos0); },
                [this](uint32_t, std::span<const Glm5LanePipe::Step> steps, float*) { return step_rows(steps); },
                DenseModelTP::kRowsMax, DenseModelTP::kRowsMax) {
        stop_[0] = tok.eos_token_id(); stop_[1] = stop_ids[0]; stop_[2] = stop_ids[1];
        tool_[0] = tool_ids[0]; tool_[1] = tool_ids[1];
    }
    ~DenseLanesModel() override {
        (void)pipe_.stop();
        std::string line;
        const std::vector<uint64_t> gs = pipe_.group_sizes();
        for (size_t g = 1; g < gs.size(); ++g)
            if (gs[g]) line += " " + std::to_string(g) + ":" + std::to_string(gs[g]);
        if (rows_) std::fprintf(stderr, "[dense lanes] groups by size (rows:count)%s\n", line.empty() ? " none" : line.c_str());
        wait();
        for (void* p : dev_) if (p) sycl::free(p, hq());
    }
    std::string init() {
        sycl::queue& q = hq();
        const uint32_t n = m_.n_lanes();
        pick_.resize(n); recent_.resize(n); kept_.resize(n);
        lg_.assign(n, m_.logits());
        picks_dev_  = sycl::malloc_device<int32_t>(n, q);
        picks_host_ = sycl::malloc_host<int32_t>(n, q);
        rows_lg_    = sycl::malloc_device<sycl::half>(uint64_t(DenseModelTP::kRowsMax) * V_, q);
        dev_.insert(dev_.end(), {picks_dev_, picks_host_, rows_lg_});
        bool ok = picks_dev_ && picks_host_ && rows_lg_;
        for (uint32_t i = 0; i < n; ++i) {
            pick_[i]   = sycl::malloc_device<int32_t>(1, q);
            recent_[i] = sycl::malloc_device<int32_t>(512, q);
            kept_[i]   = sycl::malloc_device<sycl::half>(V_, q);
            dev_.insert(dev_.end(), {pick_[i], recent_[i], kept_[i]});
            ok = ok && pick_[i] && recent_[i] && kept_[i];
        }
        return ok ? std::string() : std::string("dense lanes: sampler buffers alloc failed");
    }

    const char* tag() const override { return "dense lanes"; }
    uint32_t n_lanes() const override { return m_.n_lanes(); }
    uint32_t lane_cap(uint32_t lane) const override { const uint32_t c = m_.lane_ctx(lane); return c > 8 ? c - 8 : 0; }   // the engine's rule
    uint32_t own_match(uint32_t, std::span<const int32_t>) const override { return 0; }
    bool occupied(uint32_t) const override { return false; }
    uint32_t last_end(uint32_t) const override { return 0; }
    std::string prefix_prepare(uint32_t lane, const LanesRequest& rq, uint32_t& reused, std::string& source) override {
        source.clear();
        reused = 0;
        if (auto e = clear(lane); !e.empty() || !cache_) return e;   // (clear selects the lane)
        reused = fleet_cache_restore(m_, *cache_, *rq.ids, "dense-cache", rq.restore_ms);
        return reused ? std::string() : clear(lane);                  // a miss or a failed restore: a full prefill
    }
    uint32_t cache_peek(const LanesRequest& rq) const override {
        return cache_ ? dense_cache_serves(cache_->peek_longest_match(*rq.ids), uint32_t(rq.ids->size())) : 0u;
    }
    LanesPlan plan(const LanesRequest& rq, uint32_t reused) override {
        return dense_lane_plan(uint32_t(rq.ids->size()), reused, rq.snap_at, cache_ != nullptr, pf_chunk_);
    }
    std::string prefill_serial(uint32_t lane, const LanesRequest& rq, std::span<const LanesChunk> chunks,
                               const std::function<bool()>& stop, size_t& done) override {
        done = 0;
        for (const auto& [p0, n] : chunks) {
            if (done > 0 && stop && stop()) break;
            if (auto e = step(lane, rq.ids->data() + p0, n, p0); !e.empty()) return e;
            ++done;
        }
        return {};
    }
    std::string prompt_end(uint32_t lane, const LanesRequest& rq, uint32_t Tp, uint32_t reused, bool kept) override {
        if (auto e = m_.select_lane(lane); !e.empty()) return e;
        bool ran = false;
        const std::string e = dense_lane_prompt_end(
            uint32_t(rq.ids->size()), Tp, reused, rq.snap_at, cache_ != nullptr, pf_chunk_, [&] { return m_.kv_cache(0).length(0); },
            [&](uint32_t n) { insert(std::vector<int32_t>(rq.ids->begin(), rq.ids->begin() + n), "insert"); },
            [&](uint32_t p0, uint32_t n) { return step(lane, rq.ids->data() + p0, n, p0); }, ran);
        if (!e.empty()) return "dense lanes: " + e;
        if (ran || !kept) keep_logits(lane);
        return {};
    }
    // --parallel 1's reply snapshot (only after "stop" / "length": a cancelled reply never gets here)
    std::string finish(uint32_t lane, const LanesRequest& rq, std::span<const int32_t> out, const std::string&, uint32_t pos) override {
        if (!cache_) return {};
        if (auto e = m_.select_lane(lane); !e.empty()) return e;
        return dense_lane_finish(*rq.ids, out, pos, [&] { return m_.kv_cache(0).length(0); },
                                 [&](int32_t id, uint32_t p) { return step(lane, &id, 1, p); },
                                 [&](const std::vector<int32_t>& full) { insert(full, "reply snapshot"); });
    }
    std::string reset_lane(uint32_t lane) override {
        const std::string pe = pipe_.reset_lane(lane);   // first: it must happen even when the model's reset fails
        const std::string e = clear(lane);
        return e.empty() ? pe : e;
    }
    int32_t sample(uint32_t lane, bool first, const LanesSampling& sp, std::span<const int32_t> window, uint64_t seed,
                   std::string& err) override {
        sycl::half* lg = first ? kept_[lane] : lg_[lane];
        int32_t pick = 0;
        try {
            if (auto e = pick_kernels(lane, lg, sp, window, seed, pick_[lane]); !e.empty()) { err = e; return 0; }
            m_.fleet()->dev(0).d2h(&pick, pick_[lane], sizeof(pick));
        } catch (const std::exception& x) { err = x.what(); wait(); }
        return pick;
    }
    void keep_logits(uint32_t lane) override { hq().memcpy(kept_[lane], lg_[lane], uint64_t(V_) * sizeof(sycl::half)).wait(); }
    std::string sample_rows(std::span<const uint32_t> lanes, std::span<const LanesSampling* const> sp,
                            std::span<const std::span<const int32_t>> windows, std::span<const uint64_t> seeds,
                            std::span<int32_t> picks) override {
        const uint32_t G = uint32_t(lanes.size());
        if (G > m_.n_lanes()) return "sample_rows: " + std::to_string(G) + " rows, " + std::to_string(m_.n_lanes()) + " lanes";
        try {
            for (uint32_t r = 0; r < G; ++r)
                if (auto e = pick_kernels(lanes[r], lg_[lanes[r]], *sp[r], windows[r], seeds[r], picks_dev_ + r); !e.empty()) { wait(); return e; }
            hq().memcpy(picks_host_, picks_dev_, G * sizeof(int32_t)).wait();
        } catch (const std::exception& x) { wait(); return x.what(); }
        for (uint32_t r = 0; r < G; ++r) picks[r] = picks_host_[r];
        return {};
    }
    bool is_stop(int32_t id) const override { return id == stop_[0] || id == stop_[1] || id == stop_[2]; }
    std::string detok(std::span<const int32_t> out) const override {
        return tok_.decode(out, /*skip_special=*/true, /*keep_special=*/std::span<const int32_t>(tool_, 2));
    }
    uint32_t vocab() const override { return V_; }
    std::string pipe_start(DoneFn done) override { return pipe_.start(std::move(done)); }
    bool        rows() const override { return rows_; }
    std::string pipe_start_rows(DoneFn done, RowsDoneFn rows_done) override { return pipe_.start(std::move(done), std::move(rows_done)); }
    std::string pipe_submit(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe_.submit(lane, ids, T, pos0); }
    uint32_t    abort() override { return pipe_.cancel(); }
    std::string pipe_pause() override { return pipe_.pause(); }
    std::string pipe_resume() override { return pipe_.resume(); }
    bool        pipe_paused() const override { return pipe_.paused(); }
    std::string pipe_stop() override { return pipe_.stop(); }
    std::string pipe_error() const override { return pipe_.error(); }
    uint32_t    pipe_max_rows() const override { return pipe_.max_rows(); }

private:
    sycl::queue& hq() { return m_.fleet()->dev(0).queue(); }
    void wait() { try { hq().wait(); } catch (...) {} }
    std::string clear(uint32_t lane) {
        try {
            hq().wait();
            if (auto e = m_.select_lane(lane); !e.empty()) return e;
            m_.kv_cache(0).reset();
        } catch (const std::exception& x) { return x.what(); }
        return {};
    }
    // the selected lane's state, which holds exactly `tokens`, into the prompt cache; logged, never the request's error
    void insert(const std::vector<int32_t>& tokens, const char* what) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        try { e = cache_->insert(m_, tokens); }
        catch (const std::exception& x) { e = x.what(); wait(); }
        std::fprintf(stderr, "[dense-cache] %s %zu tokens: %s (%.1f ms)\n", what, tokens.size(), e.empty() ? "inserted" : e.c_str(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::string pick_kernels(uint32_t lane, sycl::half* lg, const LanesSampling& sp, std::span<const int32_t> window, uint64_t seed,
                             int32_t* out) {
        if (sp.filter) return "dense lanes: no tool-call guard";
        sycl::queue& q = hq();
        if (!window.empty()) {
            m_.fleet()->dev(0).h2d_async(recent_[lane], window.data(), window.size() * sizeof(int32_t));
            sampling_penalties(q, lg, V_, recent_[lane], uint32_t(window.size()), sp.repeat_penalty, sp.presence_penalty, sp.frequency_penalty);
        }
        sample_softmax_topk_topp(q, lg, out, V_, sp.temperature, sp.top_k, sp.top_p, sp.min_p, seed);
        return {};
    }
    std::string step(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) {
        std::string e;
        try {
            e = m_.select_lane(lane);
            if (e.empty()) e = m_.forward(ids, T, pos0, /*reset_kv=*/false, host_.data());
        } catch (const std::exception& x) { e = x.what(); }
        if (!e.empty()) wait();   // nothing of a failed step still runs
        else lg_[lane] = m_.logits();
        return e;
    }
    std::string step_rows(std::span<const Glm5LanePipe::Step> steps) {
        const uint32_t G = uint32_t(steps.size());
        if (G > DenseModelTP::kRowsMax) return "dense lanes: " + std::to_string(G) + " rows";
        uint32_t lanes[DenseModelTP::kRowsMax], pos[DenseModelTP::kRowsMax];
        int32_t ids[DenseModelTP::kRowsMax];
        for (uint32_t r = 0; r < G; ++r) {
            if (steps[r].T != 1) return "dense lanes: a group step of " + std::to_string(steps[r].T) + " rows";
            lanes[r] = steps[r].lane; ids[r] = steps[r].ids[0]; pos[r] = steps[r].pos0;
        }
        std::string e;
        try { e = m_.forward_rows(lanes, ids, pos, G, rows_lg_); }
        catch (const std::exception& x) { e = x.what(); }
        if (!e.empty()) wait();
        else for (uint32_t r = 0; r < G; ++r) lg_[lanes[r]] = rows_lg_ + uint64_t(r) * V_;
        return e;
    }

    DenseModelTP& m_;
    FleetPrefixCache* cache_;              // null = the prompt cache is off
    const Tokenizer& tok_;
    uint32_t pf_chunk_, V_;
    bool rows_;
    std::vector<sycl::half> host_;         // forward()'s host logits (not used)
    int32_t stop_[3] = {-1, -1, -1};
    int32_t tool_[2] = {-1, -1};
    std::vector<int32_t*> pick_, recent_;
    std::vector<sycl::half*> kept_;        // [lane] the prompt's last logits
    std::vector<sycl::half*> lg_;          // [lane] where its last step's logits are, until the next step
    sycl::half* rows_lg_ = nullptr;        // [kRowsMax x vocab] a group's logits
    int32_t* picks_dev_ = nullptr;
    int32_t* picks_host_ = nullptr;
    std::vector<void*> dev_;
    CardPipe pipe_;                        // last: its stage thread ends before the buffers above go
};
}  // namespace

std::string Engine::dense_lanes_init() {
    auto lm = std::make_unique<DenseLanesModel>(tp_model_, prompt_cache_on_ ? &fleet_cache_ : nullptr, tok_, stop_ids_, tool_call_ids_, std::max<uint32_t>(opts_.prefill_chunk, 1u));
    if (auto e = lm->init(); !e.empty()) return e;
    std::fprintf(stderr, "[dense lanes] ON: ie serve writes up to %u chats at once, %s (unset IE_DENSE_LANES = one at a time)\n",
                 tp_model_.n_lanes(), lm->rows() ? "their tokens in one shared step" : "one lane a step");
    dense_lanes_ = std::make_unique<Q35mLanes>();
    dense_lanes_->lanes = std::move(lm);
    const LanesServe::Options so = dense_lanes_options(std::getenv("IE_DENSE_DECODE_QUOTA"));
    if (so.decode_quota)
        std::fprintf(stderr, "[dense lanes] decode quota ON: a long prompt's next piece waits until every decoding lane made %u steps, at most "
                             "%u ms (IE_DENSE_DECODE_QUOTA=0 = no wait)\n", so.decode_quota, so.quota_max_ms);
    dense_lanes_->serve = std::make_unique<LanesServe>(*dense_lanes_->lanes, so);
    return {};
}

GenerateResult Engine::generate(const std::string& prompt,
                                const SamplingParams& sp,
                                const TokenCallback& on_token,
                                uint32_t cache_prefix_len,
                                bool reply_cache,
                                uint32_t shared_prefix_len,
                                bool anchor) {
    if (arch_ == ModelArch::kDeepSeek41) return ds41_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kMimo26) return mimo26_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kHy4Flash) return hy4flash_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kXing4) return xing4_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kLaguna) return laguna_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kInkling) return inkling_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kInkling2) return inkling2_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kLing32) return ling32_generate(prompt, sp, on_token);
    if (arch_ == ModelArch::kRaon1) return raon1_generate(prompt, sp, on_token);
    if (q4e_ && q4e_->serve) return q4e_generate_lanes(prompt, sp, on_token, cache_prefix_len, shared_prefix_len);
    if (q35m_ && q35m_->serve) return q35m_generate_lanes(prompt, sp, on_token, cache_prefix_len, reply_cache, shared_prefix_len, anchor);
    if (q27_ && q27_->serve) return q35m_generate_lanes(prompt, sp, on_token, cache_prefix_len, reply_cache, shared_prefix_len);   // P4 B18
    if (dense_lanes_ && dense_lanes_->serve) return q35m_generate_lanes(prompt, sp, on_token, cache_prefix_len, reply_cache, shared_prefix_len);
    GenerateResult res;
    auto& q = alloc_.queue();
    qvis_active_ = false;   // re-armed below iff this request carries images
    // 2026-11-30: the tool-call guard at ONE request lane (--parallel 1) for the Qwen family (Flash-Next, the 27B, the 35B),
    // which only the lanes had. The decode loop below masks each step's logits with it before the sampler and advances it
    // with the pick, so the drafts that hand the loop a real logits row (the 27B's spec step, the lookup rows, greedy MTP
    // rounds) stay on: a draft the guarded pick does not follow is rolled back as any other. Flash-Next's sampled rounds
    // decide their rows ahead of the loop, so the bundle checks them against a copy (Q4eBundle::guard). The greedy-only
    // branches with their own loops and the slot-bank stepper step aside for a guarded request. IE_TOOL_GUARD=0: off.
    std::unique_ptr<LaneGuard> sguard;
    struct SGuardScope { Q4eBundle* b; ~SGuardScope() { if (b) b->guard = nullptr; } } sguard_scope{nullptr};
    if (!t_guard_tools.empty() && (q4e_ || arch_ == ModelArch::kQwen35Moe || arch_ == ModelArch::kQwen35Dense) &&
        !(std::getenv("IE_TOOL_GUARD") && *std::getenv("IE_TOOL_GUARD") == '0')) {
        std::string gerr;
        std::shared_ptr<const ToolGuard> g = ToolGuard::make_xml(t_guard_tools, gerr);
        if (!gerr.empty()) std::fprintf(stderr, "[guard] tool-call guard off for this request: %s\n", gerr.c_str());
        if (g && !t_guard_choice.empty()) {
            g = g->with_choice(t_guard_choice, gerr);
            if (!g) { res.finish_reason = "error: " + gerr; return res; }
        }
        if (g) {
            std::call_once(sguard_once_, [&] {
                const auto t0 = std::chrono::steady_clock::now();
                sguard_pieces_ = tool_guard_pieces(vocab(), [&](const int32_t* p, size_t n) {
                    return tok_.decode(std::span<const int32_t>(p, n), /*skip_special=*/false); });
                std::fprintf(stderr, "[guard] tool-call guard (one lane): %u token texts in %.0f ms\n", vocab(),
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            });
            sguard = std::make_unique<LaneGuard>();
            sguard->g = g.get(); sguard->keep = g; sguard->st = g->start(t_guard_think); sguard->pieces = &sguard_pieces_;
            sguard->stop = [this](int32_t id) { return id == tok_.eos_token_id() || id == stop_ids_[0] || id == stop_ids_[1]; };
            if (q4e_) { q4e_->guard = sguard.get(); sguard_scope.b = q4e_.get(); }
        }
    }
    ds4_vis_active_ = false;
    auto ids = encode_served(tok_, prompt);   // known_bugs 45: chat()'s content ranges when this is a chat, none for a raw prompt
    if (ds4_ && !ds4_pending_imgs_.empty()) {
        if (auto e = ds4_expand_vision(ids); !e.empty()) {
            ds4_pending_imgs_.clear();
            res.finish_reason = "error: " + e;
            return res;
        }
    }
    if (std::getenv("IE_DUMP_PROMPT")) {
        std::fprintf(stderr, "[prompt %zu toks]", ids.size());
        for (size_t i = 0; i < ids.size() && i < 24; ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, "\n[prompt text] %.300s\n", prompt.c_str());
    }
    res.prompt_tokens = uint32_t(ids.size());
    const uint32_t budget = opts_.max_ctx - 8;
    // Prompt alone exceeds the context window: no generation is possible.
    // Distinct from "length" (generation hit max_tokens) so the server can
    // surface a clear context_length_exceeded error and the agent can compact
    // + retry, instead of receiving an empty "length" completion that reads as
    // a generic failure. Does NOT cap context — budget is the full max_ctx.
    if (ids.size() >= budget) { res.finish_reason = "context_length_exceeded"; return res; }
    if (ids.empty()) { res.finish_reason = "length"; return res; }

    // --- Multi-slot gate (Phase 1b): all GPU work below runs under the FIFO
    // ticket lock; the 27B-split prefill/decode loops yield it at slice
    // boundaries when contended. RAII so every return path releases. Solo
    // requests pay one uncontended lock — nothing else changes for them. ---
    gate_.acquire();
    struct GateGuard {
        Gate* g;
        bool held = true;
        void release_early() { if (held) { g->release(); held = false; } }
        ~GateGuard() { if (held) g->release(); }
    } gate_guard_{&gate_};

    glm5_err_.clear(); // request-local reset under the generation gate
    // A request that left its decode without draft_end (an exception) must not take this prompt's 1-row pieces
    // through draft_step: stage A back on the committed stream, the draft off until this request's decode
    if (glm5_ && glm5_->dr.live)
        if (auto m = glm5_->draft_end(); !m.empty()) std::fprintf(stderr, "[glm5-draft] reset: %s\n", m.c_str());
    // The other two forward-failure latches are cleared here too, UNDER the
    // gate: cleared before it, a queued request (--parallel > 1) could wipe a
    // running one's latched error between its forward and its check.
    ds4_err_.clear();   // deepseek4 latch (inert on every other arch)
    q4e_err_.clear();   // qwen4exp latch, same contract
    // 2026-11-10 elastic context (one lane): the context buffers hold this prompt, its reply budget and a round's rows before
    // anything is restored or read (Qwen4ExpModel::ctx_reserve; under the gate, nothing in flight). A no-op unless the load
    // made the context elastic.
    if (q4e_ && !(q4e_->serve)) {
        {   // the VRAM guard (Qwen4ExpModel::ecache_ensure_free): the low-water mark on every card, and on the vision card
            // what this request's images are about to allocate (the tower's weights when it is not up yet, its scratch)
            uint64_t vneed = 0;
            if (!qvis_pending_.empty())
                vneed = qvis_tower_ ? (qvis_tower_->gpu_resident() ? 0 : qvis_tower_->gpu_weight_bytes()) + qvis_tower_->gpu_scratch_bytes(kVisMaxPatches)
                                    : (uint64_t(1700) << 20);
            Qwen4ExpModel& vis_stage = q4e_->split && !q4e_->vis_card0 ? q4e_->B : q4e_->A;
            q4e_->each_stage([&](Qwen4ExpModel& M) { return M.ecache_ensure_free(&M == &vis_stage ? vneed : 0); });
        }
        const uint32_t T = uint32_t(ids.size());
        const uint32_t need = T + lanes_reply_budget(T, sp.max_tokens, budget) + 256;
        if (auto m = q4e_->each_stage([need](Qwen4ExpModel& M) { return M.ctx_reserve(need); }); !m.empty()) {
            res.finish_reason = "error: " + m;
            return res;
        }
    }

    // Vision staging (qwen4exp; P4 B45: the 27B split too): encode the images chat()
    // left pending against this prompt's pad runs. GPU work — runs under the gate
    // like the rest. The 27B split's model keeps the staging across its resets, so
    // every request clears it first (a text request after an image one ropes with
    // rope_partial again: its bytes are the pre-B45 bytes) and an image request
    // applies it once, here, before its prefill.
    if (qwen35_split_) qwen35_split_model_.clear_vision();
    if (qwen35moe_split_) qwen35moe_split_model_.clear_vision();   // (step 2: the crown keeps its staging the same way)
    if ((q4e_ || qwen35_split_ || qwen35moe_split_) && !qvis_pending_.empty()) {
        if (auto e = qvis_stage(ids); !e.empty()) {
            qvis_pending_.clear();
            res.finish_reason = "error: " + e;
            return res;
        }
        if (qwen35_split_ || qwen35moe_split_) {
            if (auto e = qvis_apply(); !e.empty()) { res.finish_reason = "error: vision: " + e; return res; }
            std::fprintf(stderr, "[vision] %zu image span(s), %u prompt rows, decode rope delta %d\n", qvis_spans_.size(),
                         uint32_t(qvis_pos3_.size() / 3), qvis_delta_);
        }
    }
    if (ds4_ && ds4_vis_active_) {
        if (auto e = ds4_stage_vision(); !e.empty()) {
            ds4_pending_imgs_.clear();
            ds4_vis_active_ = false;
            res.finish_reason = "error: " + e;
            return res;
        }
    }

    // --- dspark separate-draft GREEDY spec decode (single-GPU kQwen35Dense,
    //     --spec-draft). Greedy only, near-lossless: the split's --spec, whose T=V verify works the same way,
    //     flips a rare near-tie token vs plain greedy (2026-10-15); temperature>0 falls through to
    //     plain decode. Takes precedence over --spec (MTP) when both are set. ---
    if (spec_draft_ && dspark_drafter_ && dspark_drafter_->loaded &&
        arch_ == ModelArch::kQwen35Dense && !qwen35_split_ && !qwen35_tp_ && !sguard &&
        sp.temperature == 0.0f &&
        (sp.repeat_window == 0 || (sp.repeat_penalty == 1.f && sp.presence_penalty == 0.f && sp.frequency_penalty == 0.f))) {
        const uint32_t H    = qwen35_.config().dense.hidden;
        const uint32_t V    = vocab();
        const uint32_t nc   = dspark_drafter_->n_capture;
        const uint32_t ncap = dspark_drafter_->n_embd_cap;   // nc * H
        const uint32_t P0   = uint32_t(ids.size());

        // Full prefill (spec v1 does not use the prompt cache), exporting the
        // dspark conditioning taps for EVERY prompt position into the cumulative
        // host feed (positions 0..P0-1). Grown in place each round thereafter.
        kv_.reset(); dn_.reset(q);
        q.memcpy(d_ids_, ids.data(), ids.size() * sizeof(int32_t)).wait();
        uint32_t pf_chunk = std::min<uint32_t>(512u, opts_.max_ctx);
        if (const char* c = std::getenv("IE_QWEN35_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) pf_chunk = uint32_t(v);
        }
        auto* d_taps_pf = sycl::malloc_device<sycl::half>(uint64_t(nc) * pf_chunk * H, q);
        if (!d_taps_pf) { res.finish_reason = "error: spec-draft prefill alloc"; return res; }

        const uint32_t reserve_rows = P0 + std::min<uint32_t>(sp.max_tokens, budget - P0);
        std::vector<float>   feat;  feat.reserve(size_t(reserve_rows) * ncap);
        std::vector<int32_t> pos;   pos.reserve(reserve_rows);
        std::vector<sycl::half> chunk_taps(size_t(nc) * pf_chunk * H);

        const auto t_pf0 = std::chrono::steady_clock::now();
        uint32_t cpos = 0;
        while (cpos < P0) {
            const uint32_t n = std::min<uint32_t>(pf_chunk, P0 - cpos);
            qwen35_.forward(q, d_ids_ + cpos, n, cpos, kv_, dn_, d_logits_,
                            /*all_logits=*/nullptr, /*hidden_pre_norm=*/nullptr,
                            /*ckpt=*/nullptr, /*taps_out=*/d_taps_pf).wait();
            q.memcpy(chunk_taps.data(), d_taps_pf,
                     uint64_t(nc) * n * H * sizeof(sycl::half)).wait();
            const size_t base = cpos;   // rows already staged (== positions done)
            feat.resize((base + n) * size_t(ncap));
            pos.resize(base + n);
            for (uint32_t r = 0; r < n; ++r) {
                float* dst = feat.data() + (base + r) * size_t(ncap);
                for (uint32_t c = 0; c < nc; ++c) {
                    const sycl::half* src = chunk_taps.data() + (uint64_t(c) * n + r) * H;
                    float* dcol = dst + size_t(c) * H;
                    for (uint32_t h = 0; h < H; ++h) dcol[h] = float(src[h]);
                }
                pos[base + r] = int32_t(cpos + r);
            }
            cpos += n;
        }
        sycl::free(d_taps_pf, q);
        res.prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pf0).count();

        // target argmax @ last prompt position (d_logits_ holds the last row) → the
        // round-1 anchor (identical to the plain-greedy first generated token).
        std::vector<sycl::half> lrow(V);
        q.memcpy(lrow.data(), d_logits_, uint64_t(V) * sizeof(sycl::half)).wait();
        int32_t tn = 0; { float best = float(lrow[0]);
            for (uint32_t v = 1; v < V; ++v) { float x = float(lrow[v]); if (x > best) { best = x; tn = int32_t(v); } } }

        std::vector<int32_t> generated;
        std::string decoded_all;
        size_t emitted = 0;
        res.finish_reason = "length";
        const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, budget - P0);
        const auto t_dec0 = std::chrono::steady_clock::now();
        auto emit = [&](int32_t pick) -> bool {
            if (!sp.ignore_eos &&
                (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
                res.finish_reason = "stop"; return false;
            }
            generated.push_back(pick);
            decoded_all = tok_.decode(std::span<const int32_t>(generated), /*skip_special=*/true,
                                      /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2));
            const size_t safe = utf8_complete_prefix_len(decoded_all);
            if (safe > emitted && on_token) {
                if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                    res.finish_reason = "abort"; emitted = safe; return false;
                }
                emitted = safe;
            }
            return true;
        };
        Qwen35DenseModel::SpecStats stats;
        std::string serr = qwen35_.spec_generate_dspark(q, kv_, dn_, *dspark_drafter_,
                                                        feat, pos, tn, P0, max_new, emit, &stats);
        res.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dec0).count();
        if (!serr.empty() && res.finish_reason != "abort" && res.finish_reason != "stop")
            std::fprintf(stderr, "[spec] %s\n", serr.c_str());
        std::fprintf(stderr,
            "[spec-draft] rounds=%llu drafted=%llu accepted=%llu bonus=%llu tau=%.3f\n",
            (unsigned long long)stats.rounds, (unsigned long long)stats.drafted,
            (unsigned long long)stats.accepted, (unsigned long long)stats.bonus, stats.tau);
        if (on_token && decoded_all.size() > emitted)
            on_token(std::string_view(decoded_all).substr(emitted));
        res.answer_start = reply_answer_start(generated);   // P4 B27
        res.text = std::move(decoded_all);
        res.completion_tokens = uint32_t(generated.size());
        return res;
    }

    // --- MTP self-speculative GREEDY decode on the 2-card fleet paths (--spec) ---
    // Same lossless-greedy contract as the single-GPU branch below; each fleet
    // backend owns its prefill + draft/verify loop and per-card checkpoints.
    // Context cutoff: spec verify re-reads the KV K× per round, so the
    // weight-amortization win decays with context and eventually inverts.
    //
    // The original 2048 (2026-08-15) was measured while the SPEC prefill path was
    // silently running 256-token chunks (the big-chunk fix applied only to the
    // non-spec path — see the spec_pf comment below), which made spec look far
    // worse than it was. Re-measured 2026-08-23 with prefill fixed, TP+spec K3,
    // prefill matched in both arms so this is a clean decode comparison:
    //   3.5K  17.26 -> 22.59  (+31%)
    //   5K    16.35 -> 17.31  (+5.9%)
    //   8K    15.07 -> 12.37  (-18%)
    //   13K   12.89 -> 11.01  (-15%)
    // The true crossover is ~6K. 4096 sits inside the winning region with margin
    // rather than on the boundary. Above the cutoff, fall through to plain decode
    // (still greedy; still correct).
    static const uint32_t spec_max_prompt = []{
        const char* e = std::getenv("IE_QWEN35_SPEC_MAX_PROMPT");
        return (e && std::atoi(e) > 0) ? uint32_t(std::atoi(e)) : 4096u;
    }();
    const bool fleet_spec_loaded =
        (qwen35_split_ && qwen35_split_model_.mtp_loaded()) ||
        (qwen35_tp_ && qwen35_tp_model_.mtp_loaded());
    // P4 B45: an image request takes the plain decode below -- spec_generate's own prefill has no splice and its
    // draft / verify rows no M-RoPE shift (the Flash-Next precedent: MTP + vision unsupported). Greedy, still exact.
    if (spec_ && fleet_spec_loaded && qvis_active_)
        std::fprintf(stderr, "[vision] --spec: this request carries images, so it takes the plain (non-speculative) decode\n");
    // P4 B48: with --spec the 27B split speculates inside the normal decode loop below (any sampler, the normal prefill
    // and its prompt cache, no prompt-length cut-off), and this greedy-only branch steps aside. IE_QWEN35_SPEC_STEP=0
    // restores the branch.
    static const bool q27_step_env = [] {
        const char* e = std::getenv("IE_QWEN35_SPEC_STEP");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool q27_step = q27_step_env && spec_ && qwen35_split_ && !qwen35_tp_ && qwen35_split_model_.mtp_loaded() &&
                          !qvis_active_ && !opts_.int8_kv && qwen35_split_model_.n_lanes() <= 1 &&
                          qwen35_split_model_.n_slot_banks() == 0;
    if (spec_ && fleet_spec_loaded && !qvis_active_ && !q27_step && !sguard &&
        arch_ == ModelArch::kQwen35Dense && sp.temperature == 0.0f &&
        (sp.repeat_window == 0 || (sp.repeat_penalty == 1.f && sp.presence_penalty == 0.f && sp.frequency_penalty == 0.f)) &&
        uint32_t(ids.size()) <= spec_max_prompt) {
        const uint32_t P0 = uint32_t(ids.size());
        std::vector<int32_t> generated;
        std::string decoded_all;
        size_t emitted = 0;
        res.finish_reason = "length";
        const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, budget - P0);
        const uint32_t K = std::min<uint32_t>(16u, std::max<uint32_t>(2u, opts_.spec_k));
        auto emit = [&](int32_t pick) -> bool {
            if (!sp.ignore_eos &&
                (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
                res.finish_reason = "stop"; return false;
            }
            generated.push_back(pick);
            decoded_all = tok_.decode(std::span<const int32_t>(generated), /*skip_special=*/true,
                                      /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2));
            const size_t safe = utf8_complete_prefix_len(decoded_all);
            if (safe > emitted && on_token) {
                if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                    res.finish_reason = "abort"; emitted = safe; return false;
                }
                emitted = safe;
            }
            return true;
        };
        double pf_ms = 0.0;
        // Prefill chunk for the SPEC path. The tuned chunk selection further down
        // (§ TP big-chunk, 3072) computes a LOCAL value used only by the non-spec
        // path, while this call passed the raw option — default 256. Since the TP
        // model is only ever driven through spec_generate, that meant TP+spec
        // prefilled a 3,514-token prompt in 14 chunks and measured 315 tok/s
        // against the certified 894. Apply the same rule here, without overriding
        // a chunk the caller set explicitly.
        uint32_t spec_pf = std::max<uint32_t>(1u, opts_.prefill_chunk);
        if (opts_.prefill_chunk <= 256u) {           // i.e. still the default
            if (arch_ == ModelArch::kQwen35Dense && qwen35_tp_)
                spec_pf = std::min<uint32_t>(3072u, opts_.max_ctx);
            else if (arch_ == ModelArch::kQwen35Dense)
                spec_pf = std::min<uint32_t>(512u, opts_.max_ctx);   // split optimum
        }
        if (const char* c = std::getenv("IE_QWEN35_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) spec_pf = uint32_t(v);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string serr = qwen35_tp_
            ? qwen35_tp_model_.spec_generate(
                  ids.data(), P0, spec_pf, max_new, K, emit, &pf_ms)
            : qwen35_split_model_.spec_generate(
                  ids.data(), P0, spec_pf, max_new, K, emit, &pf_ms);
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        res.prefill_ms = pf_ms;
        res.decode_ms  = std::max(0.0, total_ms - pf_ms);
        if (!serr.empty() && res.finish_reason != "abort" && res.finish_reason != "stop")
            std::fprintf(stderr, qwen35_tp_ ? "[spec-tp] %s\n" : "[spec-split] %s\n",
                         serr.c_str());
        if (on_token && decoded_all.size() > emitted)
            on_token(std::string_view(decoded_all).substr(emitted));
        res.prompt_tokens = P0;
        res.answer_start = reply_answer_start(generated);   // P4 B27
        res.text = std::move(decoded_all);
        res.completion_tokens = uint32_t(generated.size());
        return res;
    }

    // --- MTP self-speculative GREEDY decode (single-GPU kQwen35Dense, --spec) ---
    // Only when spec is loaded AND sampling is greedy (temperature == 0): the
    // lossless guarantee holds for argmax decode only. Any temperature > 0 falls
    // through to the normal sampled decode below (byte-identical to non-spec).
    if (spec_ && qwen35_.mtp_loaded() && arch_ == ModelArch::kQwen35Dense && !sguard &&
        !qwen35_split_ && !qwen35_tp_ && sp.temperature == 0.0f &&
        (sp.repeat_window == 0 || (sp.repeat_penalty == 1.f && sp.presence_penalty == 0.f && sp.frequency_penalty == 0.f))) {
        const uint32_t H = vocab() ? qwen35_.config().dense.hidden : 0;
        const uint32_t V = vocab();
        // Full prefill (spec v1 does not use the prompt cache). Grab the
        // pre-output_norm hidden over all prompt positions → take the last row.
        kv_.reset(); dn_.reset(q);
        q.memcpy(d_ids_, ids.data(), ids.size() * sizeof(int32_t)).wait();
        uint32_t pf_chunk = std::min<uint32_t>(512u, opts_.max_ctx);
        if (const char* c = std::getenv("IE_QWEN35_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) pf_chunk = uint32_t(v);
        }
        const uint32_t P0 = uint32_t(ids.size());
        auto* d_hid_pf = sycl::malloc_device<sycl::half>(uint64_t(P0) * H, q);
        auto* d_hlast  = sycl::malloc_device<sycl::half>(uint64_t(H), q);
        if (!d_hid_pf || !d_hlast) {
            if (d_hid_pf) sycl::free(d_hid_pf, q);
            if (d_hlast)  sycl::free(d_hlast, q);
            res.finish_reason = "error: spec prefill alloc"; return res;
        }
        const auto t_pf0 = std::chrono::steady_clock::now();
        // The hidden_pre_norm buffer must cover [0..P0); chunked prefill writes each
        // chunk's rows at the chunk's absolute offset (forward writes rows for the
        // T submitted positions starting at row 0 of the passed pointer → offset it).
        uint32_t pos = 0;
        while (pos < P0) {
            const uint32_t n = std::min<uint32_t>(pf_chunk, P0 - pos);
            qwen35_.forward(q, d_ids_ + pos, n, pos, kv_, dn_, d_logits_,
                            /*all_logits=*/nullptr,
                            /*hidden_pre_norm=*/d_hid_pf + uint64_t(pos) * H).wait();
            pos += n;
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pf0).count();
        // target argmax @ last prompt position (d_logits_ holds the last row)
        std::vector<sycl::half> lrow(V);
        q.memcpy(lrow.data(), d_logits_, uint64_t(V) * sizeof(sycl::half)).wait();
        int32_t tn = 0; { float best = float(lrow[0]);
            for (uint32_t v = 1; v < V; ++v) { float x = float(lrow[v]); if (x > best) { best = x; tn = int32_t(v); } } }
        q.memcpy(d_hlast, d_hid_pf + uint64_t(P0 - 1) * H, uint64_t(H) * sizeof(sycl::half)).wait();
        sycl::free(d_hid_pf, q);

        std::vector<int32_t> generated;
        std::string decoded_all;
        size_t emitted = 0;
        res.finish_reason = "length";
        const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, budget - P0);
        const uint32_t K = std::max<uint32_t>(1u, opts_.spec_k);
        const auto t_dec0 = std::chrono::steady_clock::now();
        // emit() is called per committed token IN ORDER. Returning false stops the
        // loop (stop token: not surfaced to the user, mirrors plain decode's break
        // before push_back). max_tokens is enforced inside spec_generate via max_new.
        auto emit = [&](int32_t pick) -> bool {
            if (!sp.ignore_eos &&
                (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
                res.finish_reason = "stop"; return false;
            }
            generated.push_back(pick);
            decoded_all = tok_.decode(std::span<const int32_t>(generated), /*skip_special=*/true,
                                      /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2));
            const size_t safe = utf8_complete_prefix_len(decoded_all);
            if (safe > emitted && on_token) {
                if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                    res.finish_reason = "abort"; emitted = safe; return false;
                }
                emitted = safe;
            }
            return true;
        };
        std::string serr = qwen35_.spec_generate(q, kv_, dn_, d_hlast, tn, P0,
                                                 max_new, K, emit);
        sycl::free(d_hlast, q);
        res.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dec0).count();
        if (!serr.empty() && res.finish_reason != "abort" && res.finish_reason != "stop")
            std::fprintf(stderr, "[spec] %s\n", serr.c_str());
        if (on_token && decoded_all.size() > emitted)
            on_token(std::string_view(decoded_all).substr(emitted));
        res.answer_start = reply_answer_start(generated);   // P4 B27
        res.text = std::move(decoded_all);
        res.completion_tokens = uint32_t(generated.size());
        return res;
    }

    // --- Gemma-4 MTP self-speculative GREEDY decode (kGemma4, --spec) ---
    // Same shape as the qwen35 path but: backbone-wide hidden, NO DeltaNet (gemma
    // self-manages KV; rollback is implicit), and the official gemma4-assistant head
    // (loaded above). Strictly token-lossless vs plain greedy; beats llama on B70.
    if (spec_ && gemma_model_.mtp_loaded() && arch_ == ModelArch::kGemma4 &&
        sp.temperature == 0.0f &&
        (sp.repeat_window == 0 || (sp.repeat_penalty == 1.f && sp.presence_penalty == 0.f && sp.frequency_penalty == 0.f))) {
        const uint32_t H = gemma_model_.hidden();   // backbone (e.g. 5376)
        const uint32_t V = vocab();
        q.memcpy(d_ids_, ids.data(), ids.size() * sizeof(int32_t)).wait();
        const uint32_t P0 = uint32_t(ids.size());
        auto* d_hid_pf = sycl::malloc_device<sycl::half>(uint64_t(P0) * H, q);
        auto* d_hlast  = sycl::malloc_device<sycl::half>(uint64_t(H), q);
        if (!d_hid_pf || !d_hlast) {
            if (d_hid_pf) sycl::free(d_hid_pf, q);
            if (d_hlast)  sycl::free(d_hlast, q);
            res.finish_reason = "error: spec prefill alloc"; return res;
        }
        const uint32_t pf_chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
        const auto t_pf0 = std::chrono::steady_clock::now();
        uint32_t pos = 0;
        while (pos < P0) {
            const uint32_t n = std::min<uint32_t>(pf_chunk, P0 - pos);
            gemma_model_.forward(q, d_ids_ + pos, n, pos, kv_, d_logits_,
                                 /*hidden_pre_norm=*/d_hid_pf + uint64_t(pos) * H,
                                 /*all_logits=*/nullptr).wait();
            pos += n;
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pf0).count();
        std::vector<sycl::half> lrow(V);
        q.memcpy(lrow.data(), d_logits_, uint64_t(V) * sizeof(sycl::half)).wait();
        int32_t tn = 0; { float best = float(lrow[0]);
            for (uint32_t v = 1; v < V; ++v) { float x = float(lrow[v]); if (x > best) { best = x; tn = int32_t(v); } } }
        q.memcpy(d_hlast, d_hid_pf + uint64_t(P0 - 1) * H, uint64_t(H) * sizeof(sycl::half)).wait();
        sycl::free(d_hid_pf, q);

        std::vector<int32_t> generated;
        std::string decoded_all;
        size_t emitted = 0;
        res.finish_reason = "length";
        const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, budget - P0);
        const uint32_t K = std::max<uint32_t>(1u, opts_.spec_k);
        const auto t_dec0 = std::chrono::steady_clock::now();
        auto emit = [&](int32_t pick) -> bool {
            if (!sp.ignore_eos &&
                (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
                res.finish_reason = "stop"; return false;
            }
            generated.push_back(pick);
            decoded_all = tok_.decode(std::span<const int32_t>(generated), /*skip_special=*/true,
                                      /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2));
            const size_t safe = utf8_complete_prefix_len(decoded_all);
            if (safe > emitted && on_token) {
                if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                    res.finish_reason = "abort"; emitted = safe; return false;
                }
                emitted = safe;
            }
            return true;
        };
        std::string serr = gemma_model_.spec_generate(q, d_hlast, tn, P0, max_new, K, emit);
        sycl::free(d_hlast, q);
        res.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dec0).count();
        if (!serr.empty() && res.finish_reason != "abort" && res.finish_reason != "stop")
            std::fprintf(stderr, "[spec] %s\n", serr.c_str());
        if (on_token && decoded_all.size() > emitted)
            on_token(std::string_view(decoded_all).substr(emitted));
        res.answer_start = reply_answer_start(generated);   // P4 B27
        res.text = std::move(decoded_all);
        res.completion_tokens = uint32_t(generated.size());
        return res;
    }

    // Prompt/KV cache (crown single-GPU; gated). Restore the longest cached prefix
    // instead of re-prefilling it. find_longest_match returns an endpoint whose
    // tokens are EXACTLY a prefix of `ids`, so its DeltaNet snapshot is valid at
    // that depth (state at pos N is a function of tokens [0..N)). Always leave >=1
    // token to prefill so d_logits_ holds the last prompt token's logits for the
    // first decode step (restore copies state, not logits). Default-OFF → the path
    // below is byte-identical to the prior stateless behavior.
    uint32_t restored = 0;
    // P4 B57: the in-place restart (ie/dn_ladder.hpp). With the prompt cache on, the 27B / 35B split at one request lane
    // keeps copies of its DeltaNet state at depths of the live sequence; a prompt that shares its beginning with the
    // live tokens restarts from the deepest copy at or below the shared part when that is at least as deep as what the
    // prompt cache would restore (no KV copy; the rows below are still in place). IE_DN_LADDER=0 off;
    // IE_DN_LADDER_STEP (8192) the spacing while a prompt is read, raised until 16 copies cover --ctx.
    auto ladder_model = [&](auto&& fn) { return qwen35_split_ ? fn(qwen35_split_model_) : fn(qwen35moe_split_model_); };
    if (!ladder_tried_) {
        ladder_tried_ = true;
        const bool lad_q4e = q4e_ && !q4e_->serve;   // P4 B62: Flash-Next at one request lane (copies in host RAM)
        const bool arch_ok = (qwen35_split_ && !qwen35_tp_ && qwen35_split_model_.n_lanes() <= 1 && qwen35_split_model_.n_slot_banks() == 0) ||
                             (qwen35moe_split_ && qwen35moe_split_model_.n_lanes() <= 1) || lad_q4e;
        const char* off = std::getenv("IE_DN_LADDER");
        if (arch_ok && prompt_cache_on_ && !opts_.int8_kv && !(off && *off == '0')) {
            constexpr uint32_t kRegular = 16;
            const char* sv = std::getenv("IE_DN_LADDER_STEP");
            const uint32_t step = dn_ladder_step(opts_.max_ctx, kRegular, sv && std::atoi(sv) > 0 ? uint32_t(std::atoi(sv)) : 8192u);
            const uint32_t nd = lad_q4e ? 0u : ladder_model([](auto& m) { return m.n_devices(); });
            ladder_.init(nd, step, kRegular);
            uint64_t mb = 0;
            for (uint32_t d = 0; d < nd; ++d) mb = std::max<uint64_t>(mb, ladder_model([&](auto& m) { return ladder_.slot_bytes(m, d); }) >> 20);
            if (lad_q4e) { q4e_->lad_k = kRegular; q4e_->lad_resize(kRegular + 2); }
            if (lad_q4e)
                std::fprintf(stderr, "[dn-ladder] Flash-Next in-place restart points ON: a copy of the recurrent state every %u tokens while a "
                                     "prompt is read (up to %u), one at the conversation boundary and one at the reply's end, kept in pinned "
                                     "system RAM (IE_DN_LADDER=0 = off)\n", step, kRegular);
            else
            std::fprintf(stderr, "[dn-ladder] in-place restart points ON: a copy of the DeltaNet state every %u tokens while a prompt is read "
                                 "(up to %u), one at the prompt's end and one at the reply's end; %llu MiB a copy a card, allocated on first use "
                                 "(IE_DN_LADDER=0 = off)\n", step, kRegular, (unsigned long long)mb);
        }
    }
    const bool lad_q4e = q4e_ && !q4e_->serve;
    // P4 B62: an image request keeps its restart points: the ladder's token record carries, at every image position, a
    // key made of that image's hash (negative, so never a token id), and a different image at the same place ends the
    // shared part there. IE_DN_LADDER_VISION=0 = image requests take no restart points (as before).
    std::vector<int32_t> lad_key;
    bool lad_vis_ok = !qvis_active_;
    if (qvis_active_ && ladder_.on && qvis_hash_.size() == qvis_spans_.size() &&
        ![] { const char* v = std::getenv("IE_DN_LADDER_VISION"); return v && *v == '0'; }()) {
        lad_key.assign(ids.begin(), ids.end());
        for (size_t k = 0; k < qvis_spans_.size(); ++k) {
            const auto [t0, n] = qvis_spans_[k];
            for (uint32_t j = 0; j < n && t0 + j < lad_key.size(); ++j)
                lad_key[t0 + j] = -2 - int32_t((qvis_hash_[k] ^ (uint64_t(j) * 0x9E3779B97F4A7C15ull)) >> 34);
        }
        lad_vis_ok = true;
    }
    const std::vector<int32_t>& lad_ids = lad_key.empty() ? ids : lad_key;
    bool lad = ladder_.on && lad_vis_ok && (qwen35_split_ || qwen35moe_split_ || lad_q4e);
    const uint64_t lad_epoch = ladder_epoch_;
    uint32_t lad_shared = 0;   // the leading tokens this prompt shares with the live sequence
    if (lad) {
        const uint32_t L = lad_shared = dn_ladder_lcp(ladder_.live, lad_ids);
        const int slot = L ? ladder_.plan.best(std::min<uint32_t>(L, uint32_t(ids.size()) - 1)) : -1;
        if (std::getenv("IE_DN_LADDER_DEBUG")) {
            std::string ds;
            for (uint32_t d : ladder_.plan.depth) ds += " " + std::to_string(d);
            std::fprintf(stderr, "[dn-ladder debug] live %zu, prompt %zu, shared %u, slot %d; depths:%s\n", ladder_.live.size(), ids.size(), L, slot, ds.c_str());
        }
        const uint32_t c = slot >= 0 ? ladder_.plan.depth[uint32_t(slot)] : 0;
        uint32_t M = 0;   // what the prompt cache would restore (fleet_cache_restore's rule; Flash-Next: its one snapshot)
        if (c && lad_q4e) {
            const std::vector<int32_t>& st = q4e_->snap_tokens;
            const uint32_t D = q4e_->A.snapshot_depth();
            if (D > 0 && st.size() == size_t(D) && size_t(D) < ids.size() && std::equal(st.begin(), st.end(), ids.begin())) M = D;
        } else if (c && !qvis_active_) {   // (an image request restores nothing from the prompt cache)
            const auto hit = fleet_cache_.find_longest_match(ids);
            if (hit.kv && hit.dn && hit.match_len < ids.size()) M = hit.match_len;
        }
        if (c && c >= M) {
            const auto t_r = std::chrono::steady_clock::now();
            std::string e;
            if (lad_q4e) {
                e = q4e_->lad_restore(uint32_t(slot));
                if (e.empty()) { ladder_.plan.drop_above(c); ladder_.live.resize(std::min<size_t>(ladder_.live.size(), c)); ++ladder_.restores; }
            } else e = ladder_model([&](auto& m) { return ladder_.restore(m, uint32_t(slot)); });
            if (e.empty()) {
                restored = c;
                std::fprintf(stderr, "[dn-ladder] restart in place at %u of %zu (the live sequence shares %u; the prompt cache had %u): %.1f ms\n",
                             c, ids.size(), L, M, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r).count());
            } else {
                std::fprintf(stderr, "[dn-ladder] restart at %u failed (%s): the prompt cache or a full read\n", c, e.c_str());
                ladder_.clear();
            }
        }
        ladder_.live.clear();             // in flux until this request ends
    }
    const bool lad_in_place = restored != 0;
    if (restored) {
    } else if (prompt_cache_on_ && next_) {
        // 80B fleet path: restore the longest cached prefix into every card's live
        // kv_[dev]/dn_[dev]. Hit (M>0) → forward starts at pos=M≠0, reset_kv=false,
        // uses the restored state; miss/partial → restored=0, pos=0 resets all cards.
        restored = fleet_cache_restore(next_model_, fleet_cache_, ids, "fleet-cache");
    } else if (prompt_cache_on_ && qwen35moe_split_) {
        // Crown Q8 2-card split — identical per-card contract as the 80B path. This
        // is the fix for "0 cached every turn" on the daily-driver 2-card crown.
        // (P4 B45 step 2: an image request neither restores nor snapshots -- the 27B's rule below.)
        if (!qvis_active_) restored = fleet_cache_restore(qwen35moe_split_model_, fleet_cache_, ids, "crown-split-cache");
    } else if (prompt_cache_on_ && gptoss_tp_) {
        // gpt-oss tensor-parallel — KV-only (no DeltaNet); the DN half of the restore
        // is a no-op (dev_has_dn=false on every card).
        restored = fleet_cache_restore(gptoss_tp_model_, fleet_cache_, ids, "gptoss-tp-cache");
    } else if (prompt_cache_on_ && q3moe_split_) {
        // qwen3moe (Coder/Tongyi) layer-split — KV-only.
        restored = fleet_cache_restore(q3moe_split_model_, fleet_cache_, ids, "q3moe-split-cache");
    } else if (prompt_cache_on_ && q3moe_tp_) {
        // qwen3moe (Coder/Tongyi) tensor-parallel — KV-only, head-sharded per card.
        restored = fleet_cache_restore(q3moe_tp_model_, fleet_cache_, ids, "q3moe-tp-cache");
    } else if (prompt_cache_on_ && tp_) {
        // 2026-10-28 (serving campaign P1): the dense fleet class (one card or tensor-parallel; Nanbeige4.3-33B) -- KV-only,
        // head-sharded a card; the per-card snapshot restores exactly (the all-reduce is downstream of attention).
        const auto t_r = std::chrono::steady_clock::now();
        restored = fleet_cache_restore(tp_model_, fleet_cache_, ids, "dense-cache");
        if (restored) {
            res.restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r).count();
            std::fprintf(stderr, "[dense-cache] restored %u of %zu prompt tokens (%.1f ms)\n", restored, ids.size(), res.restore_ms);
        }
    } else if (prompt_cache_on_ && qwen35_split_) {
        // 27B DeltaNet+dense layer-split — snapshots per-card KV + DeltaNet (like crown).
        // P4 B45: an image request neither restores nor snapshots (the insert below): its pad ids cannot tell one
        // image's rows from another's, so no cached state may be keyed by them (step 3 of the study weighs hashed ids /
        // restoring a text-only prefix into an image request, Flash-Next's rule).
        if (!qvis_active_) restored = fleet_cache_restore(qwen35_split_model_, fleet_cache_, ids, "27b-split-cache");
    } else if (prompt_cache_on_ && arch_ == ModelArch::kGemma4) {
        // Gemma4 VRAM-guarded single-endpoint snapshot (task #6). LCP-match the
        // incoming ids against the stored snapshot tokens; restore that depth (leave
        // >=1 token to prefill so d_logits_ holds the last prompt token's logits).
        // Gemma self-manages KV and never resets in forward_step (attention reads
        // [0,pos]) → restoring [0,M) then prefilling from pos=M is exact (KV is purely
        // positional; the matched tokens are identical). Miss → M=0, full prefill from
        // pos=0 overwrites the cache. MUST precede the single-GPU crown branch below
        // (gemma is !tp_ && !next_ and would otherwise hit the QwenConfig-typed
        // prefix_cache_ that was never inited for gemma).
        const std::vector<int32_t>& snaptok = gemma_model_.snapshot_tokens();
        const uint32_t D = gemma_model_.snapshot_depth();
        if (D > 0 && !snaptok.empty()) {
            uint32_t lim = std::min<uint32_t>(D, uint32_t(snaptok.size()));
            lim = std::min<uint32_t>(lim, uint32_t(ids.size()));
            uint32_t lcp = 0;
            while (lcp < lim && ids[lcp] == snaptok[lcp]) ++lcp;
            const uint32_t cap = uint32_t(ids.size()) - 1;   // prefill >=1 token
            const uint32_t M   = std::min<uint32_t>(lcp, cap);
            if (M > 0) restored = gemma_model_.restore_kv(q, M);
        }
    } else if (prompt_cache_on_ && arch_ == ModelArch::kQwen4Exp) {
        // Same all-or-nothing contract as DS4 below: the DeltaNet/PLE state
        // cannot be truncated, so restore only when the snapshot tokens are a
        // STRICT prefix of the new prompt (strict → the volatile tail always
        // recomputes, so sampling never sees stale logits).
        const std::vector<int32_t>& snaptok = q4e_->snap_tokens;
        const uint32_t D = q4e_->A.snapshot_depth();
        if (D > 0 && snaptok.size() == size_t(D) && size_t(D) < ids.size()) {
            bool is_prefix = true;
            for (uint32_t i = 0; i < D && is_prefix; ++i)
                is_prefix = (ids[i] == snaptok[i]);
            if (is_prefix) {
                if (std::string rm = q4e_->rest(); rm.empty()) restored = D;
                else std::fprintf(stderr, "[q4e-cache] restore: %s\n", rm.c_str());
            }
        }
    } else if (prompt_cache_on_ && glm5_) {
        // GLM-5.3-Flash: one live conversation, all-or-nothing as Flash-Next above (the KDA state cannot be
        // truncated): the copy restores when its tokens are a STRICT prefix of the new prompt. The latent KV and the
        // pool keys below it are the rows still on the cards (a sequence that started again at 0 dropped the copy).
        const std::vector<int32_t>& st = glm5_->snap_tokens;
        const uint32_t D = glm5_->snap_depth();
        if (D > 0 && st.size() == size_t(D) && size_t(D) < ids.size() && std::equal(st.begin(), st.end(), ids.begin())) {
            const auto t_r = std::chrono::steady_clock::now();
            if (std::string rm = glm5_->rest(); rm.empty()) {
                restored = D;
                std::fprintf(stderr, "[glm5-cache] restored %u of %zu prompt tokens (%.1f ms)\n", D, ids.size(),
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r).count());
            } else {
                std::fprintf(stderr, "[glm5-cache] restore: %s; full prefill\n", rm.c_str());
                glm5_->drop();
            }
        }
    } else if (prompt_cache_on_ && arch_ == ModelArch::kDeepSeek4) {
        // DeepSeek-V4 single-endpoint snapshot (runtime-owned device state, tokens
        // here). MUST precede the single-GPU branch below for the same reason
        // gemma4 does: DS4 is !tp_ && !next_ and would otherwise reach the
        // QwenConfig-typed prefix_cache_ that was never inited for it.
        //
        // ALL-OR-NOTHING, and that is the difference from every other branch here.
        // Gemma4 restores the first M rows of a positional KV slab; the fleet
        // caches copy a prefix of theirs. A DS4 snapshot cannot be truncated: the
        // CSA/HCA compressors carry a partially-filled window buffer, a monotone
        // emitted-entry count and a ping-pong overlap slice, and there is no
        // function from "state at depth D" to "state at depth M < D". So a
        // partial match restores NOTHING — restoring D rows of a conversation the
        // caller did not ask for would answer with somebody else's context and
        // never look like an error.
        const uint32_t cap = uint32_t(ids.size()) - 1;      // always prefill >= 1 token,
                                                            // so d_logits_ holds the last
                                                            // prompt token's logits
        // A vision request never restores (its image rows are not in the
        // cached state) and never snapshots (see the insert below).  Among the
        // host slots, the DEEPEST exact prefix wins.
        if (!ds4_vis_active_) {
            int best = -1; uint32_t bestD = 0;
            for (size_t k = 0; k < ds4_->slots.size(); ++k) {
                const auto& sl = ds4_->slots[k];
                const uint32_t D = uint32_t(sl.tokens.size());
                if (D == 0 || D > cap || D <= bestD) continue;
                bool is_prefix = true;
                for (uint32_t i = 0; i < D && is_prefix; ++i) is_prefix = (ids[i] == sl.tokens[i]);
                if (is_prefix) { best = int(k); bestD = D; }
            }
            if (best >= 0) {
                auto& sl = ds4_->slots[size_t(best)];
                if (ds4_->tp) restored = ds4_->tp->restore_from_host(sl.cards);
                else          restored = sl.cards.empty() ? 0u : ds4_->rt->restore_from_host(sl.cards[0]);
                if (restored == bestD) sl.stamp = ++ds4_->slot_clock;
                else { restored = 0; sl.tokens.clear(); }   // a broken slot never matches again
            }
        }
    } else if (prompt_cache_on_ && !tp_ && !next_) {
        auto hit = prefix_cache_.find_longest_match(ids);
        const uint32_t cap = uint32_t(ids.size()) - 1;          // prefill >=1 token
        // Crown here is the DeltaNet hybrid: dn_.copy_from restores the full recurrent
        // state at match_len, so a cap-clamped M (exact full-length repeat) would leave
        // KV one token behind DN → double-applied recurrence. Skip the restore in that
        // case (M<match_len) → clean full prefill.
        const uint32_t M   = (hit.match_len <= cap) ? hit.match_len : 0u;
        kv_.reset();
        dn_.reset(q);
        if (M > 0 && hit.kv && hit.dn) {
            std::string e1 = kv_.copy_prefix_from(q, *hit.kv, M);
            std::string e2 = e1.empty() ? dn_.copy_from(q, *hit.dn) : e1;
            if (e1.empty() && e2.empty()) {
                restored = M;                                   // suffix prefill starts here
            } else {
                kv_.reset(); dn_.reset(q);                      // partial restore → clean full prefill
                std::fprintf(stderr, "[prompt-cache] restore failed (%s); full prefill\n",
                             (!e1.empty() ? e1 : e2).c_str());
            }
        }
    } else if (!tp_) {
        // Stateless path: reset caches, full prefill. The TP path owns its per-card
        // KV and resets inside forward_step (reset_kv at pos==0), so kv_/dn_ (not
        // inited under tp_) are left alone. dn_.reset is a no-op for dense.
        kv_.reset();
        dn_.reset(q);
    }
    // Diagnose the intermittent full re-prefill (0 cached) on the dn-ladder cache path (27B/crown):
    // a 0-cached turn costs a whole-context re-read (~5 min at 160k+). Name WHY the restore found
    // nothing, so a live stall self-explains instead of staying "cause UNKNOWN". stderr-only, no
    // behaviour change; gated to the dn-ladder models and long prompts. (IE_NO_CACHE_MISS_DIAG=1 off.)
    if (restored == 0 && ids.size() > 4096 && (qwen35_split_ || qwen35moe_split_) &&
        !std::getenv("IE_NO_CACHE_MISS_DIAG")) {
        const uint32_t trie_peek = prompt_cache_on_ ? fleet_cache_.peek_longest_match(ids) : 0u;
        const unsigned long long trie_bytes = prompt_cache_on_ ? (unsigned long long)fleet_cache_.total_bytes() : 0ull;
        const char* why =
            (trie_peek > 0)       ? "the trie HELD a usable prefix but the restore was skipped -- restore-path bug" :
            (trie_bytes == 0)     ? "the trie is empty (first turn after load, or every snapshot was evicted)" :
            (lad_shared > 0)      ? "this prompt shares its head with the live sequence but NOT with any trie snapshot -- the conversation's early tokens changed between turns (the 'head constant, 0 cached' case) or its snapshot was evicted" :
                                    "the trie holds other prefixes but this prompt shares none (a new or branched conversation)";
        std::fprintf(stderr, "[cache-miss-diag] full prefill of %zu tok (0 cached): live-LCP=%u, trie best-match=%u, trie bytes=%llu -- %s\n",
                     ids.size(), lad_shared, trie_peek, trie_bytes, why);
    }
    q.memcpy(d_ids_, ids.data(), ids.size() * sizeof(int32_t)).wait();
    // Prefill chunk. The global default is 256 (the §1 BMG DeltaNet-recurrence
    // HW-bug cap — docs/known_bugs.md). The gated-DeltaNet family now runs at 512:
    //   - qwen3next: EMPIRICALLY CLEAN at 512 (25/25 bit-identical; ie-qwen3next-ppl).
    //   - crown (qwen36 35B, kQwen35Moe) + 27B (qwen35, kQwen35Dense): RAISED to 512
    //     on 2026-06-20 after the §1 non-determinism was found NOT REPRODUCIBLE on
    //     NEO 26.14/26.18 + kernel 6.17.0-35: ie-bug-monitor 1024-iter ×3 (24 chains)
    //     = 0 divergence; crown PPL chunk-512 ×3 bit-identical (16.27) + no collapse
    //     at 512/1024.
    // A 512-tok single-call prefill is ~1.1× faster than 2×256 on >256-tok prompts
    // (closes the pp512 gap vs llama.cpp SYCL) at zero decode/short-prompt cost.
    // Revert to 256 (or A/B) via the env vars; never exceed max_ctx; 1024+ is NOT
    // yet determinism-validated (single clean run only).
    uint32_t pf_chunk = opts_.prefill_chunk;
    if (next_) {
        pf_chunk = std::min<uint32_t>(512u, opts_.max_ctx);
        // 80B oneDNN-MoE lever (Step 2c): feed a BIG prefill chunk so the MoE sees
        // large rows/expert (≈T·K/E), where per-expert oneDNN GEMM beats int-dot.
        // The DeltaNet recurrence is internally sub-chunked to ≤512 inside forward()
        // (§1-safe, Step 2a). OPT-IN IE_QWEN3NEXT_MOE_ONEDNN — multi-card-safe via the
        // per-device oneDNN ctx map (Step 1). M=T·10/512 needs ~8K for M≈160, so match
        // the chunk to the MoE T-gate. DEFAULT-ON for long-ctx (max_ctx>=8192) — the
        // clean-box A/B confirmed 1.53× over int-dot at M≈160 (919 vs 601 tok/s @8K,
        // new-old-new); opt-out IE_QWEN3NEXT_NO_MOE_ONEDNN; explicit IE_QWEN3NEXT_MOE_ONEDNN
        // force-enables below 8192 (testing). Short-ctx (<8192) stays 512 — unchanged.
        // IE_QWEN3NEXT_PREFILL_CHUNK still overrides either way.
        if (std::getenv("IE_QWEN3NEXT_NO_MOE_ONEDNN") == nullptr &&
            (opts_.max_ctx >= 8192u || std::getenv("IE_QWEN3NEXT_MOE_ONEDNN")))
            pf_chunk = std::min<uint32_t>(8192u, opts_.max_ctx);
        if (const char* c = std::getenv("IE_QWEN3NEXT_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) pf_chunk = uint32_t(v);
        }
    } else if (arch_ == ModelArch::kQwen35Moe || arch_ == ModelArch::kQwen35Dense) {
        pf_chunk = std::min<uint32_t>(512u, opts_.max_ctx);
        // qwen35 TP (2026-08-16): no pipeline → big chunks amortize the per-chunk
        // weight dequant + gemm weight re-reads. Measured @2K: 295→500 tok/s
        // (chunk 512→2048/3072 + fa2 tile at 1024); @9K: 279→426 (chunk 3072).
        // 4096 REGRESSED @9K (223.9). Text byte-identical at 2K and 9K vs the
        // chunk-512 reference. Split keeps 512 (its pipeline's measured optimum).
        if (arch_ == ModelArch::kQwen35Dense && qwen35_tp_)
            pf_chunk = std::min<uint32_t>(3072u, opts_.max_ctx);
        // Crown (kQwen35Moe) long-ctx oneDNN-MoE lever: feed a BIG prefill chunk so
        // the MoE sees large rows/expert (oneDNN engages at T>=minT). The DeltaNet
        // recurrence is internally sub-chunked to <=512 launches inside forward()
        // (§1-safe). DEFAULT-ON for long-ctx configs (max_ctx>=8192, matching the
        // model's load-time buffer alloc); opt-out IE_QWEN36_NO_MOE_ONEDNN; explicit
        // IE_QWEN36_MOE_ONEDNN force-enables below 8192 (testing). 27B dense
        // (kQwen35Dense) has no MoE so it stays at 512. IE_QWEN35_PREFILL_CHUNK
        // still overrides.
        if (arch_ == ModelArch::kQwen35Moe &&
            std::getenv("IE_QWEN36_NO_MOE_ONEDNN") == nullptr &&
            (opts_.max_ctx >= 8192u || std::getenv("IE_QWEN36_MOE_ONEDNN")))
            pf_chunk = std::min<uint32_t>(8192u, opts_.max_ctx);
        if (const char* c = std::getenv("IE_QWEN35_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) pf_chunk = uint32_t(v);
        }
    } else if (arch_ == ModelArch::kGptOss) {
        // gpt-oss is NOT DeltaNet → the §1 256-cap does not apply. The default-256
        // chunk was the prefill wall: each tiny chunk re-dequants all active experts
        // and pays the TP all-reduce/launch overhead. A big chunk amortizes both
        // across many tokens (~7× fewer expert-dequant passes on a long prompt).
        // 4096 is the measured sweet spot on 2×B70 @65k ctx: prefill 256→433 tok/s
        // (12.7× the T=1 path); 8192 spills the TP MoE workspace to host RAM and
        // REGRESSES (301 tok/s, decode thrashes). Override via IE_GPTOSS_PREFILL_CHUNK
        // (=256 reverts; lower it if VRAM-bound at very long ctx; the workspace grows ~T·K).
        pf_chunk = std::min<uint32_t>(4096u, opts_.max_ctx);
        if (const char* c = std::getenv("IE_GPTOSS_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v >= 1 && uint32_t(v) <= opts_.max_ctx) pf_chunk = uint32_t(v);
        }
    }
    if (q4e_) q4e_->mtp_sync(restored);   // P4 B63: the draft head follows the live state's depth
    if (q4e_ && restored > 0) {
        // Restore path skips the pos==0 reset, so staging from any previous
        // request must be dropped by hand; this request's (if any) re-arms.
        q4e_->each_stage_v([](Qwen4ExpModel& M) { M.clear_vision(); });
        qvis_apply();
    }
    res.cached_tokens = restored;
    // Snapshot boundary: the STABLE conversation depth (cache_prefix_len, no gen-prompt/
    // think suffix) so the next turn restores it; 0 → full depth (exact-repeat reuse).
    // The DeltaNet state is position-dependent, so we must snapshot when kv_/dn_ hold
    // EXACTLY the boundary state — hence split the prefill there.
    uint32_t snap_at = (prompt_cache_on_ && cache_prefix_len > 0)
        ? std::min<uint32_t>(cache_prefix_len, uint32_t(ids.size()))
        : uint32_t(ids.size());
    // DS4 only: never snapshot deeper than the VRAM cap set at load. Clamping the
    // BOUNDARY rather than skipping the insert means a long conversation still
    // caches its first ds4_cache_max_prefix_ tokens instead of caching nothing.
    if (prompt_cache_on_ && arch_ == ModelArch::kDeepSeek4 && ds4_cache_max_prefix_)
        snap_at = std::min<uint32_t>(snap_at, ds4_cache_max_prefix_);
    if (ds4_vis_active_) snap_at = uint32_t(ids.size());   // no snapshot boundary inside a block
    // P4 B15: the shared-prefix boundary (the system prompt + tools; chat() computes it). The crown split and Flash-Next split
    // their prefill there exactly as their request lanes do (Q35mLanesModel / Q4eLanesModel::plan), so --parallel 1 and a lane
    // cut the same pieces; the crown also snapshots it into fleet_cache_ (restorable by any later prompt that extends it).
    // Other archs ignore it. A vision request: none (image rows cannot be told apart by their ids). P4 B25: the 27B cuts on its
    // piece grid (q27_share_cut: the pieces of the uncut, cache-off prefill; its lanes round the same way).
    const uint32_t share_at = [&] {
        const uint32_t s = ((qwen35moe_split_ || q4e_ || (qwen35_split_ && q27_share_)) && !qvis_active_ && !ds4_vis_active_)
            ? shared_prefix_boundary(shared_prefix_len, snap_at, prompt_cache_on_) : 0u;
        return qwen35_split_ ? q27_share_cut(s, pf_chunk) : s;
    }();
    // P4 B57: a prompt-cache restore of M tokens replaced the rows [0, M) with a snapshot of the SAME tokens: the copies at
    // depths the live sequence shared with this prompt, up to M, still describe it. A new sequence (nothing restored)
    // rewrites every row: all copies go.
    if (lad && !lad_in_place) {
        if (restored) ladder_.plan.drop_above(std::min(lad_shared, restored));
        else ladder_.plan.clear();
    }
    uint32_t pos = restored;            // cache restore (if any) already loaded [0..restored)
    // P4 B25: with the 27B's cut in play, the ranges [restored, cut) and [cut, snap_at) take the pipelined kind of the uncut range
    // (q27_pk_base: a restore of the shared prefix itself = the cache-off path's cold prefill from 0), so a 1-row last piece runs
    // the same kernels as with the cache off; forward_pipelined takes a range of any length. The lanes plan the same kinds.
    const bool q27_pk = qwen35_split_ && share_at > 0 && snap_at > restored &&
                        snap_at - q27_pk_base(restored, share_at) > pf_chunk;
    // Per-request suspend buffer (host RAM) for gate yields — 27B split only.
    HostSlotStash slot_stash;
    // qwen4exp per-generation slots (A + B stage when split): same yield
    // contract as the 27B stash, over Qwen4ExpModel::stash_slot/unstash_slot
    // (byte-exactness gated by ie-qwen4exp-slot-test).
    std::vector<Qwen4ExpModel::SlotState> q4e_ss(q4e_ ? q4e_->n_stages() : 0u);   // (2026-11-02: one per stage of the chain)
    auto q4e_stash = [&](uint32_t depth) -> std::string {
        std::string e;
        for (uint32_t st = 0; st < q4e_->n_stages() && e.empty(); ++st) e = q4e_->stage(st).stash_slot(q4e_ss[st], depth);
        return e;
    };
    auto q4e_unstash = [&]() -> std::string {
        std::string e;
        for (uint32_t st = 0; st < q4e_->n_stages() && e.empty(); ++st) e = q4e_->stage(st).unstash_slot(q4e_ss[st]);
        return e;
    };
    std::string slot_err;               // fatal yield failure (unstash after handoff)
    bool pf_abort = false;              // client left during prefill (liveness probe)
    const auto t_pf0 = std::chrono::steady_clock::now();
    auto prefill_to = [&](uint32_t end, bool whole_pk = false) {   // whole_pk: P4 B25, the 27B's cut ranges (q27_pk above)
        if (pf_abort) return;   // client left during an earlier range: nothing more runs
        // 27B-split PIPELINED prefill — DEFAULT ON since the 2026-08-15 A/B: 9K-token
        // prompt pp 219.5 → 424.7 (+93%, near the theoretical 2×), byte-identical
        // output (gated with oneDNN pinned off on both sides). Card 1 runs chunk c
        // while card 0 runs c+1; engages only past one chunk; serial fallback on any
        // error/topology mismatch. Kill switch: IE_QWEN35_NO_PIPELINE=1
        // (IE_QWEN35_PIPELINE=0 also disables).
        static const bool split_pipeline = []{
            if (std::getenv("IE_QWEN35_NO_PIPELINE")) return false;
            const char* e = std::getenv("IE_QWEN35_PIPELINE");
            return !e || std::atoi(e) != 0;
        }();
        // Contended gate → take the serial chunk loop below instead: it has
        // yield points between chunks, the pipelined range does not.
        if (split_pipeline && qwen35_split_ && !gate_.contended() &&
            end > pos && (whole_pk || (end - pos) > pf_chunk)) {
            if (auto m = qwen35_split_model_.forward_pipelined(
                    ids.data() + pos, end - pos, pos, /*reset_kv=*/(pos == 0),
                    pf_chunk, tp_logits_host_.data()); m.empty()) {
                pos = end;
                q.memcpy(d_logits_, tp_logits_host_.data(),
                         uint64_t(vocab()) * sizeof(sycl::half)).wait();
                return;
            } else {
                std::fprintf(stderr, "[pipeline] %s — serial fallback\n", m.c_str());
            }
        }
        // qwen4exp split: chunk-pipelined range (run2's certified overlap;
        // bit-identical to serial — same kernels, same order, exact fp32
        // handoff). Serial fallback on any error. IE_Q4E_NO_PIPELINE=1
        // disables.
        static const bool q4e_pipeline =
            std::getenv("IE_Q4E_NO_PIPELINE") == nullptr;
        if (q4e_pipeline && q4e_ && q4e_->split && !gate_.contended() &&
            end > pos && (end - pos) > 1024) {
            if (pos == 0) {
                q4e_->reset_all();
                // P4 B62: the reset wipes the image staging (the vision rows and the M-RoPE table), as q4e_forward's
                // does -- which re-arms it. This branch did not: an image prompt of more than 2,048 tokens was read
                // WITHOUT its image (a green square answered "red circle"; every release that pipelines, back to
                // v0.2.10 at least).
                qvis_apply();
            }
            if (auto m = q4e_->fwd_pipelined(ids.data() + pos, end - pos, pos);
                m.empty()) {
                pos = end;
                const uint32_t V = q4e_vocab_;
                if (tp_logits_host_.size() < V) tp_logits_host_.resize(V);
                q4e_->B.queue().memcpy(tp_logits_host_.data(),
                                       q4e_->B.logits(),
                                       uint64_t(V) * sizeof(sycl::half)).wait();
                q.memcpy(d_logits_, tp_logits_host_.data(),
                         uint64_t(V) * sizeof(sycl::half)).wait();
                return;
            } else {
                // The reason was dropped before 2026-10-02 (the owner's 250K-context load fell back and
                // nothing said why): print it.
                std::fprintf(stderr, "[q4e-pipeline] serial fallback: %s\n", m.c_str());
            }
        }
        // glm5next split: the chunk-pipelined range (Glm5Bundle::fwd_pipelined), in the load's chunk. No serial
        // fallback: a failed range leaves the stages at different depths, so the request ends with its error.
        // IE_G5_NO_PIPELINE=1 = the serial chunk loop below.
        static const bool g5_pipeline = std::getenv("IE_G5_NO_PIPELINE") == nullptr && !glm5_serial_diagnostics();
        if (g5_pipeline && glm5_ && glm5_->split && glm5_err_.empty() && end > pos && end - pos > glm5_->chunk) {
            if (pos == 0) { glm5_->A.reset_state(); glm5_->B.reset_state(); glm5_->drop(); }
            if (auto m = glm5_->fwd_pipelined(ids.data() + pos, end - pos, pos); !m.empty()) {
                glm5_err_ = m; slot_err = "glm5next: " + m; return;
            }
            pos = end;
            glm5_logits(q).wait();
            if (!glm5_err_.empty()) slot_err = "glm5next: " + glm5_err_;
            return;
        }
        while (pos < end && slot_err.empty() && !pf_abort) {
            uint32_t n = std::min<uint32_t>(pf_chunk, end - pos);
            if (ds4_vis_active_) {
                // Never cut an image block: the runtime refuses a straddling
                // chunk, so end this chunk right before a block that would not
                // fit whole. Blocks are <= pf_chunk (checked at expand time).
                for (const auto& sp : ds4_vis_spans_)
                    if (sp.t0 > pos && sp.t0 < pos + n && sp.t0 + sp.n > pos + n) n = sp.t0 - pos;
            }
            forward_step(q, d_ids_ + pos, n, pos).wait();
            pos += n;
            if (!glm5_err_.empty()) { slot_err="glm5next: "+glm5_err_; break; }
            // P4 B33: the server is stopping (abort_all): nothing more of this prompt runs -- the chunk may have stopped at a
            // layer boundary (the crown split), so no snapshot and no first token either
            if (stopping_.load(std::memory_order_relaxed)) { pf_abort = true; break; }
            // Client-liveness probe between chunks: an EMPTY fragment asks the
            // callback whether to continue, so a caller that disconnected during
            // a long prefill stops it here instead of after the first token.
            // (The pipelined split ranges above run whole and are not probed.)
            if (on_token && pos < end && !on_token(std::string_view{})) { pf_abort = true; break; }
            // Yield between prefill chunks when contended (27B split): bounds a
            // queued request's wait to ~one chunk instead of a whole long
            // prefill. d_ids_ is engine-shared — re-upload our remaining ids
            // after getting the gate back. A STASH failure skips the yield
            // (we still hold the gate, state untouched — safe to continue); an
            // UNSTASH failure after re-acquiring is fatal for this generation
            // (the live state belongs to another slot now) → slot_err aborts.
            if (qwen35_split_ && gate_.contended() && pos < end) {
                std::string se = slot_stash.stash(qwen35_split_model_, pos);
                if (se.empty()) {
                    gate_.release();
                    gate_.acquire();
                    se = slot_stash.unstash(qwen35_split_model_); ladder_.clear(); ++ladder_epoch_;   // (P4 B57)
                    if (!se.empty()) { slot_err = se; break; }
                    if (pos < ids.size())
                        q.memcpy(d_ids_ + pos, ids.data() + pos,
                                 (ids.size() - pos) * sizeof(int32_t)).wait();
                } else {
                    std::fprintf(stderr, "[slot] prefill yield skipped (%s)\n",
                                 se.c_str());
                }
            }
            if (q4e_ && gate_.contended() && pos < end) {
                std::string se = q4e_stash(pos);
                if (se.empty()) {
                    gate_.release();
                    gate_.acquire();
                    se = q4e_unstash(); ladder_.clear(); ++ladder_epoch_; q4e_->mtp_ok = false;   // (P4 B62 / B63)
                    if (!se.empty()) { slot_err = se; break; }
                    if (pos < ids.size())
                        q.memcpy(d_ids_ + pos, ids.data() + pos,
                                 (ids.size() - pos) * sizeof(int32_t)).wait();
                } else {
                    std::fprintf(stderr, "[q4e-slot] prefill yield skipped (%s)\n",
                                 se.c_str());
                }
            }
        }
    };
    // P4 B57: a prompt is read up to each regular ladder depth on the way, and a copy taken there (both cards idle)
    auto ladder_take = [&](uint32_t slot, uint32_t depth) {
        if (!lad || ladder_epoch_ != lad_epoch || !ladder_.on) { lad = false; return; }
        std::string e;
        if (lad_q4e) {
            ladder_.plan.depth[slot] = 0;
            e = q4e_->lad_take(slot, depth);
            if (e.empty()) { ladder_.plan.depth[slot] = depth; ++ladder_.takes; }
        } else e = ladder_model([&](auto& m) { return ladder_.take(m, slot, depth); });
        if (!e.empty()) {
            std::fprintf(stderr, "[dn-ladder] off: %s\n", e.c_str());
            lad = false;
        }
    };
    auto prefill_plain = prefill_to;
    auto prefill_lad = [&](uint32_t end, bool whole_pk = false) {
        if (lad_q4e) {   // P4 B62: Flash-Next's regular copies are taken inside its pipelined prefill (no cut)
            const bool on = lad && ladder_epoch_ == lad_epoch;
            q4e_->lad_step = on ? ladder_.plan.step : 0;
            q4e_->lad_taken.clear();
            prefill_plain(end, whole_pk);
            if (on && ladder_epoch_ == lad_epoch && !pf_abort && slot_err.empty())
                for (const auto& [sl, d] : q4e_->lad_taken)
                    if (d <= pos && sl < ladder_.plan.n_regular) { ladder_.plan.depth[sl] = d; ++ladder_.takes; }
            q4e_->lad_step = 0; q4e_->lad_taken.clear();
            return;
        }
        while (lad && ladder_epoch_ == lad_epoch && !pf_abort && slot_err.empty()) {
            const uint32_t d = ladder_.plan.next_regular(pos, end);
            if (!d) break;
            prefill_plain(d, whole_pk);
            if (pos != d || pf_abort || !slot_err.empty()) break;
            ladder_take(ladder_.plan.regular_slot(d), d);
        }
        prefill_plain(end, whole_pk);
    };
    if (share_at > restored) {
        prefill_lad(share_at, q27_pk);
        if ((qwen35moe_split_ || qwen35_split_) && !pf_abort && slot_err.empty() && pos == share_at) {
            const auto t_s = std::chrono::steady_clock::now();
            const std::vector<int32_t> pref(ids.begin(), ids.begin() + share_at);
            const std::string m = qwen35moe_split_ ? fleet_cache_.insert(qwen35moe_split_model_, pref)
                                                   : fleet_cache_.insert(qwen35_split_model_, pref);   // (P4 B18; B25: the grid cut)
            std::fprintf(stderr, qwen35moe_split_ ? "[crown-split-cache] shared prefix %u: %s (%.1f ms)\n"
                                                  : "[27b-split-cache] shared prefix %u: %s (%.1f ms)\n", share_at,
                         m.empty() ? "inserted" : m.c_str(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s).count());
        }
    }
    prefill_lad(snap_at, q27_pk);
    // P4 B57: the "prompt end" copy sits at the conversation boundary (what the next turn's prompt shares: the template
    // renders the generation prompt after it differently in the history), or at the prompt's last token without one
    if (lad && snap_at && !pf_abort && slot_err.empty() && pos == snap_at) ladder_take(ladder_.plan.slot_prompt_end(), pos);
    // Snapshot the boundary state (kv_/dn_ or per-card kv_[dev]/dn_[dev] now hold
    // [0..snap_at)) — only if we actually prefilled new tokens up to it (snap_at >
    // restored). This else-if chain MIRRORS the restore dispatch above so exactly one
    // cache owns each model; the single-GPU prefix_cache_.insert must not fire on a
    // multi-GPU path (its kv_/dn_ are uninitialized there).
    if (prompt_cache_on_ && snap_at > restored && !pf_abort) {
        const std::vector<int32_t> pref(ids.begin(), ids.begin() + snap_at);
        std::string m;
        const char* tag = nullptr;
        if (next_)                   { m = fleet_cache_.insert(next_model_, pref);            tag = "fleet-cache"; }
        else if (qwen35moe_split_)   { if (!qvis_active_) { m = fleet_cache_.insert(qwen35moe_split_model_, pref); tag = "crown-split-cache"; } }   // (P4 B45: never an image request)
        else if (gptoss_tp_)         { m = fleet_cache_.insert(gptoss_tp_model_, pref);       tag = "gptoss-tp-cache"; }
        else if (q3moe_split_)       { m = fleet_cache_.insert(q3moe_split_model_, pref);     tag = "q3moe-split-cache"; }
        else if (q3moe_tp_)          { m = fleet_cache_.insert(q3moe_tp_model_, pref);        tag = "q3moe-tp-cache"; }
        else if (qwen35_split_)      { if (!qvis_active_) { m = fleet_cache_.insert(qwen35_split_model_, pref); tag = "27b-split-cache"; } }   // (P4 B45: never an image request)
        else if (arch_ == ModelArch::kGemma4) { m = gemma_model_.snapshot_kv(q, snap_at, pref); tag = "gemma4-cache"; }
        else if (arch_ == ModelArch::kQwen4Exp) {
            // Never snapshot a vision request: a later prompt with the SAME pad
            // pattern but DIFFERENT image bytes would restore silently wrong KV
            // (token ids cannot distinguish the images).
            if (!qvis_active_) {
                tag = "q4e-cache";
                m = q4e_->snap(snap_at);
                if (m.empty()) q4e_->snap_tokens = pref;
                else           q4e_->snap_tokens.clear();
            }
        }
        else if (arch_ == ModelArch::kDeepSeek4) {
            tag = "ds4-cache";
            // The runtime holds the device state; the tokens live beside it. They
            // are written ONLY on success, so a failed capture leaves no snapshot
            // AND no tokens claiming there is one — the restore above requires
            // snap_tokens.size() == snapshot_depth() and would refuse a mismatch.
            if (ds4_vis_active_) {
                // Never snapshot a vision request: the token ids cannot tell
                // one image's bytes from another's (same rule as qwen4exp).
                tag = nullptr;
            } else if (!ds4_->slots.empty()) {
                // The slot this conversation already lives in (its tokens are a
                // prefix of the new boundary), else an empty one, else the LRU.
                size_t pick = 0; bool found = false;
                for (size_t k = 0; k < ds4_->slots.size() && !found; ++k) {
                    const auto& sl = ds4_->slots[k];
                    if (sl.tokens.empty() || sl.tokens.size() > pref.size()) continue;
                    if (std::equal(sl.tokens.begin(), sl.tokens.end(), pref.begin())) { pick = k; found = true; }
                }
                for (size_t k = 0; k < ds4_->slots.size() && !found; ++k)
                    if (ds4_->slots[k].tokens.empty()) { pick = k; found = true; }
                if (!found)
                    for (size_t k = 1; k < ds4_->slots.size(); ++k)
                        if (ds4_->slots[k].stamp < ds4_->slots[pick].stamp) pick = k;
                auto& sl = ds4_->slots[pick];
                if (ds4_->tp) m = ds4_->tp->snapshot_to_host(sl.cards);
                else { sl.cards.resize(1); m = ds4_->rt->snapshot_to_host(sl.cards[0]); }
                if (m.empty()) { sl.tokens = pref; sl.stamp = ++ds4_->slot_clock; }
                else           sl.tokens.clear();
            }
        }
        else if (glm5_) {
            // only a state that IS the prompt's first snap_at tokens (a failed forward leaves the stages elsewhere)
            if (glm5_err_.empty() && glm5_->A.depth() == snap_at && (!glm5_->split || glm5_->B.depth() == snap_at)) {
                tag = "glm5-cache";
                m = glm5_->snap();
                if (m.empty()) glm5_->snap_tokens = pref;
            }
        }
        else if (tp_) {   // 2026-10-28 P1: the dense fleet class. Its cost is logged on success too: the insert sits inside
                          // the [gen] line's "new in X ms" window (the P1 gate measured ~220 ms of a 5K-token turn there).
            const auto t_i = std::chrono::steady_clock::now();
            m = fleet_cache_.insert(tp_model_, pref); tag = "dense-cache";
            if (m.empty())
                std::fprintf(stderr, "[dense-cache] insert %u tokens (%.1f ms)\n", snap_at,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_i).count());
        }
        else                         { m = prefix_cache_.insert(q, pref, kv_, dn_);           tag = "prompt-cache"; }
        if (!m.empty() && tag) std::fprintf(stderr, "[%s] insert: %s\n", tag, m.c_str());
    }
    prefill_lad(uint32_t(ids.size()));   // volatile suffix (gen-prompt/think), if any
    res.prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pf0).count();
    if (lad && !snap_at && !pf_abort && slot_err.empty() && pos == ids.size()) ladder_take(ladder_.plan.slot_prompt_end(), pos);   // P4 B57
    // A failed deepseek4 prefill leaves d_logits_ holding whatever the last good
    // step wrote. Sampling it would produce text that reads like an answer, so
    // stop here with the runtime's own diagnostic instead.
    if (!ds4_err_.empty()) { res.finish_reason = "error: deepseek4: " + ds4_err_; return res; }
    if (!glm5_err_.empty()) { res.finish_reason="error: glm5next: "+glm5_err_; return res; }
    if (!q4e_err_.empty()) { res.finish_reason = "error: qwen4exp: " + q4e_err_; return res; }

    uint64_t rng = sp.seed ? sp.seed
        : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    std::vector<int32_t> generated;
    std::string decoded_all;
    size_t emitted = 0;
    res.finish_reason = "length";
    const uint32_t max_new = std::min<uint32_t>(sp.max_tokens, budget - uint32_t(ids.size()));
    // Decode slice between gate yields under contention (27B split). ~32 tokens
    // ≈ 2.3 s at 14 tok/s against a ~0.1 s host-stash round-trip at agent
    // depth. Override: IE_PARALLEL_SLICE.
    const uint32_t slice_tokens = [] {
        const char* e = std::getenv("IE_PARALLEL_SLICE");
        const int v = e ? std::atoi(e) : 0;
        return v > 0 ? uint32_t(v) : 32u;
    }();
    if (!slot_err.empty()) {
        res.finish_reason = "error: slot: " + slot_err;
        return res;
    }
    if (pf_abort) { res.finish_reason = "abort"; return res; }
    const auto t_dec0 = std::chrono::steady_clock::now();

    // --- Joint-step batched decode (Phase 2b). With slot banks allocated,
    // this request samples its FIRST token from the live prefill logits (same
    // math as step 0 of the loop below), banks its state, releases its gate
    // ticket, and consumes the rest of its tokens from the stepper. The
    // stash-yield loop below serves --parallel 1 (banks absent) AND any
    // request whose context is too deep for a slot bank — a prompt past
    // slot_ctx falls back to time-slicing instead of failing at bank_store.
    if (qwen35_split_ && qwen35_split_model_.n_slot_banks() > 0 && !sguard &&
        uint64_t(ids.size()) + max_new + 8 <= qwen35_split_model_.slot_ctx()) {
        auto dec_ms = [&] {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_dec0).count();
        };
        if (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f) {
            constexpr uint32_t kMaxRepeatWindow = 512;
            const uint32_t P  = uint32_t(ids.size());
            const uint32_t nw = std::min({sp.repeat_window, P, kMaxRepeatWindow});
            if (nw > 0) {
                int32_t win[kMaxRepeatWindow];
                for (uint32_t k = 0; k < nw; ++k) win[k] = ids[P - nw + k];
                alloc_.h2d(d_recent_, win, nw * sizeof(int32_t));   // pinned stage (issue #2)
                sampling_penalties(q, d_logits_, vocab(), d_recent_, nw,
                                   sp.repeat_penalty, sp.presence_penalty, sp.frequency_penalty);
            }
        }
        sample_softmax_topk_topp(q, d_logits_, d_pick_, vocab(), sp.temperature,
                                 sp.top_k, sp.top_p, sp.min_p, rng).wait();
        int32_t pick = 0;
        alloc_.d2h(&pick, d_pick_, sizeof(pick));
        if (!sp.ignore_eos &&
            (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
            res.finish_reason = "stop";
            res.decode_ms = dec_ms();
            return res;
        }
        generated.push_back(pick);
        decoded_all = tok_.decode(std::span<const int32_t>(generated), true,
                                  std::span<const int32_t>(tool_call_ids_, 2));
        {
            const size_t safe = utf8_complete_prefix_len(decoded_all);
            if (safe > emitted && on_token) {
                if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                    res.finish_reason = "abort";
                    res.text = std::move(decoded_all);
                    res.completion_tokens = 1;
                    res.decode_ms = dec_ms();
                    return res;
                }
                emitted = safe;
            }
        }
        if (max_new <= 1) {
            res.finish_reason = "length";
            res.text = std::move(decoded_all);
            res.completion_tokens = 1;
            res.decode_ms = dec_ms();
            return res;
        }
        // Claim a bank (admission bounds concurrency to the bank count).
        uint32_t bank = UINT32_MAX;
        {
            std::lock_guard<std::mutex> l(stepper_.mu);
            for (uint32_t i = 0; i < stepper_.slots.size(); ++i)
                if (!stepper_.slots[i].used) { bank = i; stepper_.slots[i].used = true; break; }
        }
        if (bank == UINT32_MAX) {
            res.finish_reason = "error: no free decode slot";
            res.decode_ms = dec_ms();
            return res;
        }
        struct BankRelease {
            Engine* e; uint32_t b;
            ~BankRelease() {
                std::lock_guard<std::mutex> l(e->stepper_.mu);
                e->stepper_.slots[b] = {};
            }
        } bank_rel{this, bank};
        if (auto m = qwen35_split_model_.bank_store(bank, pos); !m.empty()) {
            res.finish_reason = "error: bank-store: " + m;
            res.decode_ms = dec_ms();
            return res;
        }
        {
            std::lock_guard<std::mutex> l(stepper_.mu);
            auto& s = stepper_.slots[bank];
            s.running = true;
            s.pos = pos;
            s.pending = pick;
            s.sp = sp;
            s.rng = rng;
            s.made = 1;                       // step-0 token counted
            s.budget = max_new;
            s.hist.assign(ids.begin(), ids.end());
            s.hist.push_back(pick);
        }
        gate_guard_.release_early();          // the stepper takes the gate per step
        stepper_.cv.notify_all();
        std::string fin;
        {
            std::unique_lock<std::mutex> l(stepper_.mu);
            for (;;) {
                stepper_.cv.wait(l, [&] {
                    auto& s = stepper_.slots[bank];
                    return !s.outbox.empty() || s.finished;
                });
                bool got = false;
                {
                    auto& s = stepper_.slots[bank];
                    while (!s.outbox.empty()) {
                        generated.push_back(s.outbox.front());
                        s.outbox.pop_front();
                        got = true;
                    }
                }
                if (got) {
                    l.unlock();
                    decoded_all = tok_.decode(std::span<const int32_t>(generated), true,
                                              std::span<const int32_t>(tool_call_ids_, 2));
                    const size_t safe = utf8_complete_prefix_len(decoded_all);
                    bool aborted = false;
                    if (safe > emitted && on_token) {
                        if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted)))
                            aborted = true;
                        else
                            emitted = safe;
                    }
                    l.lock();
                    if (aborted) stepper_.slots[bank].want_stop = true;
                }
                if (stepper_.slots[bank].finished) {
                    fin = stepper_.slots[bank].finish_reason;
                    break;
                }
            }
        }
        stepper_.cv.notify_all();             // wake the stepper past our slot
        if (on_token && decoded_all.size() > emitted)
            on_token(std::string_view(decoded_all).substr(emitted));
        res.answer_start = reply_answer_start(generated);   // P4 B27
        res.text = std::move(decoded_all);
        res.completion_tokens = uint32_t(generated.size());
        res.finish_reason = fin.empty() ? "length" : fin;
        res.decode_ms = dec_ms();
        return res;
    }
    // P4 B48. Rows a round: --spec-k when given, else 3 as on the lanes (2026-10-21, one request, tok/s K=2 / 3 / 4: Q4_K_M
    // 37.7 / 38.9 / 37.5, Q6_K 31.2 / 34.7 / 33.5, Q8_0 26.8 / 29.4 / 30.1; replies equal at every K).
    if (q27_step) {
        if (auto m = qwen35_split_model_.spec_step_init(opts_.spec_k_set ? opts_.spec_k : 3u, !opts_.spec_k_set); !m.empty())
            std::fprintf(stderr, "[spec-step] %s -- plain decode\n", m.c_str());
        else {
            qwen35_split_model_.spec_step_reset();
            qwen35_split_model_.spec_step_context(ids.data(), pos);   // P4 B52: the prompt, for lookup drafts
            q27_spec_step_ = true;
        }
    }
    // P4 B56: Flash-Next at one request lane with --spec: prompt-lookup drafts (Q4eBundle::look_step). IE_Q4E_LOOKUP=0 off;
    // IE_Q4E_LOOKUP_ROWS (512, 8..1024; at most the prefill chunk) the longest round; IE_Q4E_LOOKUP_MIN (32) the repeated span that starts one.
    if (opts_.spec && q4e_ && !q4e_->serve && !qvis_active_ && q4e_err_.empty() &&
        ![] { const char* v = std::getenv("IE_Q4E_LOOKUP"); return v && *v == '0'; }()) {
        static const uint32_t rows = [] { const char* e = std::getenv("IE_Q4E_LOOKUP_ROWS"); const int n = e ? std::atoi(e) : 512;
                                          return uint32_t(std::min(1024, std::max(8, n))); }();
        static const uint32_t minm = [] { const char* e = std::getenv("IE_Q4E_LOOKUP_MIN"); const int n = e ? std::atoi(e) : 32;
                                          return uint32_t(n >= 2 ? n : 32); }();
        if (auto m = q4e_->look_init(std::min(rows, opts_.prefill_chunk ? opts_.prefill_chunk : rows), q4e_vocab_, minm); !m.empty())
            std::fprintf(stderr, "[look-step] %s -- plain decode\n", m.c_str());
        else {
            q4e_->look_reset();
            q4e_->look_context(ids.data(), pos);
            q4e_->ss_setup(sp);   // (2026-10-22: sampled rounds at this request's sampler)
            q4e_->spec.reset();   // (the adaptive guard starts each request with its probe steps)
            q4e_look_step_ = true;
        }
    }
    // P4 B53: the 35B split at one request lane with --spec: prompt-lookup drafts (qwen35moe_split.hpp look_step)
    if (opts_.spec && qwen35moe_split_ && qwen35moe_split_model_.n_lanes() <= 1 && !qvis_active_ && !opts_.int8_kv) {
        if (auto m = qwen35moe_split_model_.look_step_init(); !m.empty())
            std::fprintf(stderr, "[look-step] %s -- plain decode\n", m.c_str());
        else {
            qwen35moe_split_model_.look_step_reset();
            qwen35moe_split_model_.look_step_context(ids.data(), pos);
            q35m_look_step_ = true;
        }
    }
    // 2026-10-28 (serving campaign P2): the dense fleet class at --parallel 1 with --spec: prompt-lookup drafts
    // (DenseModelTP::look_step; the policy of dense_lookup.hpp). IE_DENSE_LOOKUP=0 off; IE_DENSE_LOOKUP_MIN (16) the repeated
    // span that starts a draft; IE_DENSE_LOOKUP_ROWS (16; 8..16, the batched lm_head's rows) the longest round;
    // IE_DENSE_LOOKUP_STATS=1 a line per request.
    if (opts_.spec && tp_) {
        static const bool off = [] { const char* v = std::getenv("IE_DENSE_LOOKUP"); return v && *v == '0'; }();
        static bool said = false;
        if (off || opts_.int8_kv) {
            if (!said) { said = true; std::fprintf(stderr, "[look-step] dense lookup off (%s) -- plain decode\n", off ? "IE_DENSE_LOOKUP=0" : "--int8-kv"); }
        } else {
            DenseLookupParams lp;
            lp.rows = 16;
            if (const char* e = std::getenv("IE_DENSE_LOOKUP_ROWS")) lp.rows = uint32_t(std::clamp(std::atoi(e), 8, 16));
            lp.strong_rows = lp.rows;
            if (const char* e = std::getenv("IE_DENSE_LOOKUP_MIN")) { const int n = std::atoi(e); lp.min_match = uint32_t(n >= 2 ? n : 16); }
            if (auto m = tp_model_.look_step_init(lp); !m.empty()) {
                if (!said) { said = true; std::fprintf(stderr, "[look-step] %s -- plain decode\n", m.c_str()); }
            } else {
                tp_model_.look_step_reset();
                tp_model_.look_step_context(ids.data(), pos);
                dense_look_step_ = true;
            }
        }
    }
    // GLM-5.3-Flash with the MTP pipelined draft on: this request's decode steps through it
    if (glm5_ && glm5_->dr.on && glm5_err_.empty())
        if (auto m = glm5_->draft_begin(pos); !m.empty()) std::fprintf(stderr, "[glm5-draft] %s -- plain decode\n", m.c_str());
    for (uint32_t step = 0; step < max_new; ++step) {
        if (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f) {
            // llama.cpp-style penalty_last_n: the window is the last N tokens of
            // (prompt ids ++ generated), so it covers the PROMPT TAIL and fires
            // from the very first decode step — not just already-generated tokens.
            // d_recent_ is sized kMaxRepeatWindow; clamp nw to match.
            constexpr uint32_t kMaxRepeatWindow = 512;
            const uint32_t P = uint32_t(ids.size());
            const uint32_t G = uint32_t(generated.size());
            const uint32_t nw = std::min({sp.repeat_window, P + G, kMaxRepeatWindow});
            if (nw > 0) {
                int32_t win[kMaxRepeatWindow];
                const uint32_t start = (P + G) - nw;   // window = C[start .. P+G-1]
                for (uint32_t k = 0; k < nw; ++k) {
                    const uint32_t i = start + k;       // index into ids++generated
                    win[k] = (i < P) ? ids[i] : generated[i - P];
                }
                alloc_.h2d(d_recent_, win, nw * sizeof(int32_t));   // pinned stage (issue #2)
                sampling_penalties(q, d_logits_, vocab(), d_recent_, nw, sp.repeat_penalty, sp.presence_penalty, sp.frequency_penalty);
            }
        }
        // Debug (IE_DEBUG_TOPK=1): for the first few steps dump the top-3 logits
        // AND (after sampling) the picked token + its RANK in the full distribution
        // — diagnoses the qwen35 temp>0 chat bug. rank ≤ top_k → legit; rank ≫ top_k
        // → the sampler selected outside the top-k/top-p set (selection bug). Zero
        // cost when the env is unset. NOTE: the sampler tombstones d_logits_, so the
        // host copy MUST be taken before sampling.
        static const bool dbg_topk = std::getenv("IE_DEBUG_TOPK") != nullptr;
        std::vector<float> dbg_logits;
        auto dbg_tok = [&](int32_t tid) {
            return tok_.decode(std::span<const int32_t>(&tid, 1), true,
                               std::span<const int32_t>{});
        };
        if (dbg_topk && step < 4) {
            std::vector<sycl::half> hl(vocab());
            q.memcpy(hl.data(), d_logits_, vocab() * sizeof(sycl::half)).wait();
            dbg_logits.resize(vocab());
            for (uint32_t i = 0; i < vocab(); ++i) dbg_logits[i] = float(hl[i]);
            std::vector<std::pair<float, int>> v(vocab());
            for (uint32_t i = 0; i < vocab(); ++i) v[i] = {dbg_logits[i], int(i)};
            std::partial_sort(v.begin(), v.begin() + 3, v.end(),
                              [](auto& a, auto& b) { return a.first > b.first; });
            std::fprintf(stderr, "[topk step %u] top-3:", step);
            for (int j = 0; j < 3; ++j)
                std::fprintf(stderr, "  (%.2f '%s')", v[j].first, dbg_tok(v[j].second).c_str());
            std::fprintf(stderr, "\n");
        }
        // IE_LOGITS_DUMP=<prefix> (2026-11-08, the generic mini-model oracle, scripts/mini_oracle): the prompt's ids
        // (<prefix>.prompt.i32), every step's logits as fp16 rows (<prefix>.logits.f16: step 0 = the prompt's last row) and
        // the picks (<prefix>.picks.i32) of this request, rewritten at its step 0. Zero cost when unset; copied before the
        // sampler, which tombstones d_logits_.
        static const char* logits_dump = std::getenv("IE_LOGITS_DUMP");
        if (logits_dump && *logits_dump) {
            const std::string pre(logits_dump);
            if (step == 0)
                if (FILE* f = std::fopen((pre + ".prompt.i32").c_str(), "wb")) {
                    std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
                    std::fclose(f);
                }
            std::vector<sycl::half> hl(vocab());
            q.memcpy(hl.data(), d_logits_, vocab() * sizeof(sycl::half)).wait();
            if (FILE* f = std::fopen((pre + ".logits.f16").c_str(), step == 0 ? "wb" : "ab")) {
                std::fwrite(hl.data(), sizeof(sycl::half), hl.size(), f);
                std::fclose(f);
            }
        }
        // In-order queue: the sampler is ordered after the forward that wrote
        // d_logits_, so the 4-byte pick readback below is the ONE host sync per
        // token (was four: sampler wait, pick D2H, pick H2D, forward wait).
        if (sguard) {   // 2026-11-30: the tool-call guard at one request lane (after the penalties, as on the lanes)
            LanesSampling gs;
            gs.filter = sguard.get();
            if (!guard_mask_half(q, d_logits_, vocab(), gs, nullptr, 0)) {
                res.finish_reason = "error: tool guard: no selectable token"; break;
            }
        }
        sample_softmax_topk_topp(q, d_logits_, d_pick_, vocab(),
                                 sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                                 rng + step);
        int32_t pick = 0;
        alloc_.d2h(&pick, d_pick_, sizeof(pick));
        if (logits_dump && *logits_dump)
            if (FILE* f = std::fopen((std::string(logits_dump) + ".picks.i32").c_str(), step == 0 ? "wb" : "ab")) {
                std::fwrite(&pick, sizeof(pick), 1, f);
                std::fclose(f);
            }
        {   // IE_DEBUG_PICKS=1 (P4 B49): every picked token id and its text, one line a step (stderr).
            static const bool dbg_picks = std::getenv("IE_DEBUG_PICKS") != nullptr;
            if (dbg_picks) {
                const std::string piece = tok_.decode(std::span<const int32_t>(&pick, 1), /*skip_special=*/false,
                                                      std::span<const int32_t>{});
                std::fprintf(stderr, "[pick] step %u pos %u id %d '%s'\n", step, pos, pick, piece.c_str());
            }
        }
        if (dbg_topk && step < 4 && !dbg_logits.empty()) {
            const float pl = dbg_logits[pick];
            uint32_t rank = 0;
            for (float x : dbg_logits) if (x > pl) ++rank;
            std::fprintf(stderr, "[topk step %u] PICKED id=%d logit=%.3f rank=%u '%s'\n",
                         step, pick, pl, rank, dbg_tok(pick).c_str());
        }
        if (!sp.ignore_eos &&
            (pick == tok_.eos_token_id() || pick == stop_ids_[0] || pick == stop_ids_[1])) {
            res.finish_reason = "stop"; break;
        }
        generated.push_back(pick);
        if (sguard) sguard->advance(pick);   // (before the forward: a sampled round checks its rows from this state)
        // Cooperative yield (Phase 1b): when other requests hold gate tickets,
        // hand the GPUs over at slice boundaries — stash to host RAM, release,
        // re-acquire (FIFO puts us behind the waiters), restore, continue. The
        // yield point is exact: state covers [0..pos), the sampled token is
        // appended but not yet forwarded, and the code below re-uploads it to
        // d_ids_ before the next forward regardless.
        //
        // Test harness: IE_TEST_FORCE_YIELD=K drives the same stash machinery
        // deterministically every K tokens — stash, CLOBBER the live state by
        // forwarding a wrong token (what another slot's activity does), then
        // unstash; IE_TEST_STASH_VERIFY=1 additionally re-stashes and
        // bit-compares (state-level losslessness proof, immune to the decode
        // kernels' per-invocation nondeterminism). Re-read per token (not a
        // static) so the test tool can toggle between generations.
        const uint32_t force_yield = [] {
            const char* e = std::getenv("IE_TEST_FORCE_YIELD");
            const int v = e ? std::atoi(e) : 0;
            return v > 0 ? uint32_t(v) : 0u;
        }();
        const bool test_yield = force_yield && ((step + 1) % force_yield) == 0;
        const bool real_yield = !force_yield && gate_.contended() &&
                                ((step + 1) % slice_tokens) == 0;
        // A yield (real or test) releases the gate: another request's sampler
        // may overwrite the engine-wide d_pick_ meanwhile, and the test path
        // clobbers d_ids_[pos] on purpose. Either way the token must then be
        // re-uploaded from the host `pick` below, not copied from d_pick_.
        const bool yielded = (qwen35_split_ || q4e_) && (test_yield || real_yield);
        if (qwen35_split_ && (test_yield || real_yield)) {
            std::string se = q27_spec_step_ ? qwen35_split_model_.spec_step_flush() : std::string();   // P4 B48
            if (se.empty()) se = slot_stash.stash(qwen35_split_model_, pos);
            if (se.empty() && test_yield) {
                const int32_t wrong = (pick + 1 < int32_t(vocab())) ? pick + 1 : 0;
                alloc_.h2d(d_ids_ + pos, &wrong, sizeof(wrong));
                forward_step(q, d_ids_ + pos, /*T=*/1, pos).wait();
                se = slot_stash.unstash(qwen35_split_model_); ladder_.clear(); ++ladder_epoch_;   // (P4 B57)
                if (se.empty() && std::getenv("IE_TEST_STASH_VERIFY")) {
                    static HostSlotStash re_stash;   // test-only, single-thread
                    se = re_stash.stash(qwen35_split_model_, pos);
                    bool eq = false;
                    if (se.empty())
                        se = HostSlotStash::equal(slot_stash, re_stash, eq);
                    if (se.empty() && !eq)
                        se = "restore not bit-exact at depth " + std::to_string(pos);
                    if (se.empty())
                        std::fprintf(stderr, "[stash-verify] depth %u OK\n", pos);
                }
            } else if (se.empty()) {
                gate_.release();
                gate_.acquire();
                se = slot_stash.unstash(qwen35_split_model_); ladder_.clear(); ++ladder_epoch_;   // (P4 B57)
            }
            if (q27_spec_step_) qwen35_split_model_.spec_step_reset();   // P4 B48: the state was replaced
            if (!se.empty()) {
                res.finish_reason = "error: slot-stash: " + se;
                break;
            }
        }
        if (q4e_ && (test_yield || real_yield)) {
            std::string se = q4e_look_step_ ? q4e_->look_flush() : std::string();   // P4 B56: the state back at `pos` first
            if (se.empty()) se = q4e_stash(pos);
            if (se.empty() && test_yield) {
                // Corrupt-then-restore probe (engine-level restore check):
                // advance the live state with a WRONG token, then unstash.
                const int32_t wrong = (pick + 1 < int32_t(vocab())) ? pick + 1 : 0;
                alloc_.h2d(d_ids_ + pos, &wrong, sizeof(wrong));
                forward_step(q, d_ids_ + pos, /*T=*/1, pos).wait();
                se = q4e_unstash(); ladder_.clear(); ++ladder_epoch_; q4e_->mtp_ok = false;   // (P4 B62 / B63)
            } else if (se.empty()) {
                gate_.release();
                gate_.acquire();
                se = q4e_unstash(); ladder_.clear(); ++ladder_epoch_; q4e_->mtp_ok = false;   // (P4 B62 / B63)
            }
            if (!se.empty()) {
                res.finish_reason = "error: q4e-slot: " + se;
                break;
            }
        }
        // The token never leaves the device on the common path: D2D copy of the
        // pick into the id buffer (ordered after the sampler), then
        // the next forward is ENQUEUED without waiting so the host work below
        // (detokenize + stream callback) overlaps the GPU. The next iteration's
        // pick readback is the sync point, so a device-side failure surfaces
        // there — one token later, same exception. The host-runtime arches
        // (deepseek4/glm5next/qwen4exp) run their forward synchronously inside
        // forward_step and latch errors before it returns, unchanged.
        if (yielded) alloc_.h2d(d_ids_ + pos, &pick, sizeof(pick));   // gate was released: see above
        else         q.memcpy(d_ids_ + pos, d_pick_, sizeof(int32_t));
        if (q27_spec_step_) {   // P4 B48: the sampler and the seed of the NEXT token, for the step's drafts
            // Off by default: measured 2026-10-04 (ie serve, temperature 0.7, seed 7, three requests) the sampled drafts
            // were accepted slightly LESS often than argmax drafts (tokens a forward 1.62 / 1.34 / 1.31 against 1.68 /
            // 1.40 / 1.35). IE_QWEN35_SPEC_DRAFT_SAMPLED=1 turns them on.
            static const bool sampled_drafts = [] {
                const char* e = std::getenv("IE_QWEN35_SPEC_DRAFT_SAMPLED");
                return e && std::atoi(e) != 0;
            }();
            q27_draft_on_ = sampled_drafts;
            q27_draft_ = {sp.temperature, sp.top_k, sp.top_p, sp.min_p, uint64_t(rng + step + 1)};
        }
        forward_step(q, d_ids_ + pos, /*T=*/1, pos);
        pos += 1;
        // deepseek4 keeps its special tokens in the decoded text (Phase L): the
        // reasoning boundary </think> and the DSML tool-call markers are
        // special tokens, and Engine::chat parses the completion by them.
        decoded_all = tok_.decode(std::span<const int32_t>(generated),
                                  /*skip_special=*/arch_ != ModelArch::kDeepSeek4 && arch_ != ModelArch::kGlm5Next,
                                  /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2));
        const size_t safe = utf8_complete_prefix_len(decoded_all);
        if (safe > emitted && on_token) {
            if (!on_token(std::string_view(decoded_all).substr(emitted, safe - emitted))) {
                res.finish_reason = "abort"; emitted = safe; break;
            }
            emitted = safe;
        }
        // Same reason as after the prefill: never sample a failed step's stale
        // logits. The tokens produced BEFORE the failure are kept and returned.
        if (!ds4_err_.empty()) { res.finish_reason = "error: deepseek4: " + ds4_err_; break; }
        if (!glm5_err_.empty()) { res.finish_reason="error: glm5next: "+glm5_err_; break; }
        if (!q4e_err_.empty()) { res.finish_reason = "error: qwen4exp: " + q4e_err_; break; }
    }
    if (glm5_ && glm5_->dr.live)   // stage A back on the committed stream
        if (auto m = glm5_->draft_end(); !m.empty()) {
            std::fprintf(stderr, "[glm5-draft] end: %s\n", m.c_str());
            if (glm5_err_.empty()) glm5_err_ = m;
        }
    if (q4e_look_step_) {   // P4 B56: likewise for Flash-Next's lookup rows
        if (auto m = q4e_->look_flush(); !m.empty()) {
            std::fprintf(stderr, "[look-step] flush: %s\n", m.c_str());
            if (q4e_err_.empty()) q4e_err_ = m;
        }
        q4e_->look_reset();
        q4e_look_step_ = false;
    }
    if (q35m_look_step_) {   // P4 B53: likewise for the 35B's lookup rows
        if (auto m = qwen35moe_split_model_.look_step_flush(); !m.empty())
            std::fprintf(stderr, "[look-step] flush: %s\n", m.c_str());
        qwen35moe_split_model_.look_step_reset();
        q35m_look_step_ = false;
    }
    if (dense_look_step_) {   // 2026-10-28 (P2): likewise for the dense fleet class's lookup rows
        if (auto m = tp_model_.look_step_flush(); !m.empty())
            std::fprintf(stderr, "[look-step] flush: %s\n", m.c_str());
        tp_model_.look_step_reset();
        dense_look_step_ = false;
    }
    if (q27_spec_step_) {   // P4 B48: the model's state back at `pos` (rows the sampler did not follow are rolled back)
        if (auto m = qwen35_split_model_.spec_step_flush(); !m.empty())
            std::fprintf(stderr, "[spec-step] flush: %s\n", m.c_str());
        q27_spec_step_ = false;
    }
    res.decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();
    // --- Reply snapshot (gen-cache). The next turn of this conversation sends
    // this prompt AND this reply back; snapshotting the state at the END of the
    // reply lets the trie restore [prompt ++ reply) and prefill only the
    // template tail + the new user message, instead of re-prefilling the whole
    // reply every turn. Trie-backed caches only (single-GPU prefix_cache_, the
    // fleet caches): one more LRU endpoint there is a pure win. The single-
    // endpoint caches (gemma4, qwen4exp, deepseek4 slots) would OVERWRITE the
    // prompt-boundary snapshot, which a regenerate — or a thinking model, whose
    // history drops the <think> block so the reply re-tokenizes differently —
    // still needs. Depth == pos: every generated token was forwarded (EOS is
    // never pushed), so the live state is exactly [prompt ++ reply).
    // Only when the caller (chat()) says the template can hit it: on Qwen's
    // thinking-capable templates the generation prompt carries a <think> block
    // that the history render of the same turn does not, so the next turn's
    // tokens diverge right after the assistant header and a prompt++reply
    // endpoint would only waste an LRU slot (measured 2026-09-10 on the 27B
    // split: turn-2/3 hit depth identical with and without it).
    // Kill switch: IE_NO_GEN_CACHE=1. Capacity: IE_PROMPT_CACHE_MAX_ENTRIES.
    // P4 B57: the live sequence as this request leaves it: its tokens, and a copy at the reply's end
    if (lad && ladder_epoch_ == lad_epoch && ladder_.on && res.finish_reason.rfind("error", 0) != 0 &&
        pos >= ids.size() && uint64_t(pos) <= uint64_t(ids.size()) + generated.size()) {
        if (pos > ids.size()) ladder_take(ladder_.plan.slot_reply_end(), pos);
        if (lad) {
            ladder_.live.assign(lad_ids.begin(), lad_ids.end());
            ladder_.live.insert(ladder_.live.end(), generated.begin(), generated.begin() + std::ptrdiff_t(pos - ids.size()));
        }
    }
    static const bool gen_cache_off = std::getenv("IE_NO_GEN_CACHE") != nullptr;
    if (reply_cache && prompt_cache_on_ && !gen_cache_off && !generated.empty() &&
        (res.finish_reason == "stop" || res.finish_reason == "length") &&
        uint64_t(ids.size()) + generated.size() == pos) {
        std::vector<int32_t> full(ids.begin(), ids.end());
        full.insert(full.end(), generated.begin(), generated.end());
        const auto t_gc0 = std::chrono::steady_clock::now();
        std::string m;
        const char* tag = nullptr;
        if (next_)                 { m = fleet_cache_.insert(next_model_, full);            tag = "fleet-cache"; }
        else if (qwen35moe_split_) { m = fleet_cache_.insert(qwen35moe_split_model_, full); tag = "crown-split-cache"; }
        else if (gptoss_tp_)       { m = fleet_cache_.insert(gptoss_tp_model_, full);       tag = "gptoss-tp-cache"; }
        else if (q3moe_split_)     { m = fleet_cache_.insert(q3moe_split_model_, full);     tag = "q3moe-split-cache"; }
        else if (q3moe_tp_)        { m = fleet_cache_.insert(q3moe_tp_model_, full);        tag = "q3moe-tp-cache"; }
        else if (qwen35_split_)    { m = fleet_cache_.insert(qwen35_split_model_, full);    tag = "27b-split-cache"; }
        else if (tp_)              { m = fleet_cache_.insert(tp_model_, full);              tag = "dense-cache"; }   // 2026-10-28 P1
        else if (!tp_ && arch_ != ModelArch::kGemma4 && arch_ != ModelArch::kQwen4Exp &&
                 arch_ != ModelArch::kDeepSeek4 && arch_ != ModelArch::kGlm5Next) {
            m = prefix_cache_.insert(q, full, kv_, dn_); tag = "prompt-cache";
        }
        if (tag) {
            const double gc_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_gc0).count();
            if (m.empty())
                std::fprintf(stderr, "[%s] reply snapshot at depth %zu (%.1f ms)\n",
                             tag, full.size(), gc_ms);
            else
                std::fprintf(stderr, "[%s] reply snapshot skipped: %s\n", tag, m.c_str());
        }
    }
    // Phase 2 (empty-response defect): a generation that decodes to empty or
    // whitespace-only text despite producing tokens is the exact signature of
    // the 2026-08-25 agent failures (825/964 tokens decoded, nothing
    // delivered). Dump the evidence unconditionally — it is rare, cheap, and
    // undiagnosable after the fact without the ids. (P4 B35: a shown </think> is no text either.)
    const auto blank = [](std::string_view s) { return s.find_first_not_of(" \t\r\n") == std::string_view::npos; };
    const ChatmlThinkSplit shown = chatml_think_ ? split_chatml_think(decoded_all) : ChatmlThinkSplit{};
    if (!generated.empty() && (chatml_think_ ? blank(shown.reasoning) && blank(shown.content) : blank(decoded_all))) {
        const std::string raw =
            tok_.decode(generated, /*skip_special=*/false, std::span<const int32_t>{});
        std::fprintf(stderr,
            "[empty-gen] %zu tokens decoded to empty/whitespace text; first ids:",
            generated.size());
        for (size_t i = 0; i < generated.size() && i < 32; ++i)
            std::fprintf(stderr, " %d", generated[i]);
        std::fprintf(stderr, "\n[empty-gen] raw-with-specials (first 400): %.400s\n",
                     raw.c_str());
    }
    if (on_token && decoded_all.size() > emitted)
        on_token(std::string_view(decoded_all).substr(emitted));
    // Harmony: res.text = the FINAL-channel answer only (tokens after the LAST
    // <|message|>=200008). The analysis/thinking trace is dropped from res.text
    // (still streamed live via on_token above — clean-streaming is a v1 follow-up).
    if (arch_ == ModelArch::kGptOss && !generated.empty()) {
        // Decode WITH the Harmony markers to detect a tool call (commentary
        // channel: "…to=functions.NAME …<|message|>{json}<|call|>"). If present,
        // re-emit it as the canonical <tool_call> the OpenAI server already parses
        // into structured tool_calls; otherwise take the final-channel answer.
        const std::string raw = tok_.decode(generated, /*skip_special=*/false,
                                             std::span<const int32_t>{});
        bool is_tool = false;
        const size_t tp = raw.find("to=functions.");
        if (tp != std::string::npos) {
            const size_t ns = tp + 13;  // strlen("to=functions.")
            const size_t ne = raw.find_first_of(" \t\r\n<", ns);
            const std::string name = raw.substr(ns, ne == std::string::npos ? ne : ne - ns);
            const size_t mp = raw.find("<|message|>", tp);
            if (!name.empty() && mp != std::string::npos) {
                const size_t as = mp + 11;  // strlen("<|message|>")
                size_t ae = raw.find("<|call|>", as);
                if (ae == std::string::npos) ae = raw.size();
                std::string args = raw.substr(as, ae - as);
                const size_t l = args.find_first_not_of(" \t\r\n");
                const size_t r = args.find_last_not_of(" \t\r\n");
                args = (l == std::string::npos) ? std::string("{}") : args.substr(l, r - l + 1);
                if (args.empty()) args = "{}";
                decoded_all = "<tool_call>\n{\"name\": \"" + name +
                              "\", \"arguments\": " + args + "}\n</tool_call>";
                is_tool = true;
            }
        }
        if (!is_tool) {
            const int32_t msg_id = tok_.find_token("<|message|>");   // 200008
            size_t last_msg = generated.size();
            for (size_t k = 0; k < generated.size(); ++k)
                if (generated[k] == msg_id) last_msg = k;
            if (msg_id >= 0 && last_msg + 1 < generated.size()) {
                std::span<const int32_t> fin(generated.data() + last_msg + 1,
                                             generated.size() - last_msg - 1);
                decoded_all = tok_.decode(fin, /*skip_special=*/true, std::span<const int32_t>{});
            }
        }
    }
    res.answer_start = reply_answer_start(generated);   // P4 B27
    res.text = std::move(decoded_all);
    res.completion_tokens = uint32_t(generated.size());
    return res;
}

// P4 B27: GenerateResult::answer_start -- the decoded length of the reply up to and
// including its first </think> (the skip-special decode drops the tag, or shows it
// for the Qwen thinking templates since P4 B35: either way the prefix's length is the
// byte offset where the answer begins; the per-token decode makes the prefix's text a
// byte prefix of the whole reply's). npos: none.
size_t Engine::reply_answer_start(std::span<const int32_t> generated) const {
    if (think_close_id_ < 0) return std::string::npos;
    for (size_t k = 0; k < generated.size(); ++k)
        if (generated[k] == think_close_id_)
            return tok_.decode(generated.first(k + 1), /*skip_special=*/true,
                               /*keep_special=*/std::span<const int32_t>(tool_call_ids_, 2)).size();
    return std::string::npos;
}

// deepseek4 (docs/deepseek4/72 Phase L): the decode loop kept the special
// tokens, so `res.text` is the raw completion minus the EOS the loop never
// pushes.  Parse it by the model's own format (parse_deepseek4_completion: the
// port of the official parser) into content / reasoning_content / tool_calls.
// A completion the parser rejects — cut off by max_tokens, aborted by the
// client or a stop sequence, or malformed — keeps its text and only has the
// reasoning split off at </think>, so nothing is ever silently dropped.
static void ds4_finish_completion(const Tokenizer& tok, GenerateResult& res, bool thinking) {
    if (res.text.empty()) return;
    std::string raw = res.text;
    if (res.finish_reason == "stop") raw += std::string(tok.token_str(tok.eos_token_id()));
    DeepSeek4Completion pc = parse_deepseek4_completion(raw, thinking);
    if (pc.error.empty()) {
        res.text              = std::move(pc.content);
        res.reasoning_content = std::move(pc.reasoning_content);
        if (pc.tool_calls_json != "[]") res.tool_calls_json = std::move(pc.tool_calls_json);
        return;
    }
    if (res.finish_reason == "stop")
        std::fprintf(stderr, "[ds4-chat] completion did not parse (%s); returned as text\n",
                     pc.error.c_str());
    static const std::string kClose = "</think>";
    if (thinking) {
        const size_t p = res.text.find(kClose);
        if (p != std::string::npos) {
            res.reasoning_content = res.text.substr(0, p);
            res.text.erase(0, p + kClose.size());
        } else {   // cut off inside the reasoning: all of it is reasoning
            res.reasoning_content = std::move(res.text);
            res.text.clear();
        }
    }
    // A completion cut inside a tool-call block (max_tokens, or a client abort)
    // must not hand the half-written DSML markup to the client as prose: keep
    // the prose before the block, drop the block, and let finish_reason
    // ("length" / "abort") say the output was cut.  Seen in the Phase M soak.
    static const std::string kToolsOpen = "<\xef\xbd\x9c" "DSML" "\xef\xbd\x9c" "tool_calls";
    if (const size_t t = res.text.find(kToolsOpen); t != std::string::npos) {
        res.text.erase(t);
        while (!res.text.empty() && (res.text.back() == '\n' || res.text.back() == ' ')) res.text.pop_back();
        std::fprintf(stderr, "[ds4-chat] completion cut inside a tool call (finish %s); the partial call was dropped\n",
                     res.finish_reason.c_str());
    }
}

// P4 B4 / B6b: /health's lanes block, from the loaded arch (MiMo-V2.6 and DeepSeek-V4.1 at --parallel > 1); "" elsewhere
std::string Engine::serving_status_json() const {
    if (ds41_) return ds41_serving_status_json();
    if (mimo26_) return mimo26_serving_status_json();
    if (q4e_ && q4e_->serve) return q4e_->serve->status_json();   // P4 B8: Flash-Next's lanes
    if (q35m_ && q35m_->serve) return q35m_->serve->status_json(); // P4 B10: the crown split's lanes
    if (q27_ && q27_->serve) return q27_->serve->status_json();    // P4 B18: the 27B split's lanes
    if (dense_lanes_ && dense_lanes_->serve) return dense_lanes_->serve->status_json();
    if (xg4_ && xg4_->serve) return xg4_->serve->status_json();    // xing4's lanes
    if (inkling2_ && inkling2_->serve) return inkling2_serve_status(*inkling2_);   // Inkling 2: the per-card batch loops
    return {};
}

// P4 B33 (engine.hpp): the lanes first (their pipes drop what has not started), then the crown model's layer-boundary stop for
// --parallel 1. A gate-based generation (--parallel 1) counts as one step: the gate runs one generation's device work at a time.
uint32_t Engine::abort_all() {
    if (stopping_.exchange(true)) return 0;
    uint32_t held = 0;
    bool lanes = false;
    for (LanesServe* s : {q4e_ ? q4e_->serve.get() : nullptr, q35m_ ? q35m_->serve.get() : nullptr, q27_ ? q27_->serve.get() : nullptr,
                          dense_lanes_ ? dense_lanes_->serve.get() : nullptr})
        if (s) { held += s->abort_all(); lanes = true; }
    if (qwen35moe_split_) qwen35moe_split_model_.request_abort();
    if (!lanes && gate_.inflight.load(std::memory_order_relaxed) > 0) held += 1;
    return held;
}

// P4 B8 (docs/qwen4exp/P4_B8_LANES.md): Flash-Next at --parallel N > 1 on two cards. generate()'s front half as it is at
// --parallel 1 (the prompt's ids, the context refusal, the sampler's seed, the snapshot boundary), then the request runs on a
// lane through the shared lanes module instead of the gate + time-slicing.
GenerateResult Engine::q4e_generate_lanes(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token,
                                          uint32_t cache_prefix_len, uint32_t shared_prefix_len,
                                          std::vector<QvisPendingImage>* imgs) {
    GenerateResult res;
    const auto ids = encode_served(tok_, prompt);
    res.prompt_tokens = uint32_t(ids.size());
    const uint32_t budget = opts_.max_ctx - 8;
    if (ids.size() >= budget) { res.finish_reason = "context_length_exceeded"; return res; }
    if (ids.empty()) { res.finish_reason = "length"; return res; }
    LanesRequest rq;
    rq.ids = &ids;
    if (!t_guard_tools.empty() && !(std::getenv("IE_TOOL_GUARD") && *std::getenv("IE_TOOL_GUARD") == '0')) {   // every tool call valid
        std::string gerr;
        rq.guard = ToolGuard::make_xml(t_guard_tools, gerr);
        if (!gerr.empty()) std::fprintf(stderr, "[lanes] tool-call guard off for this request: %s\n", gerr.c_str());
        if (rq.guard && !t_guard_choice.empty()) {
            rq.guard = rq.guard->with_choice(t_guard_choice, gerr);
            if (!rq.guard) { res.finish_reason = "error: " + gerr; return res; }
        }
        rq.guard_think = t_guard_think;
    }
    // 2026-10-23: the request's images (q35m_generate_lanes' rule): encoded now on this thread (the tower, under qvis_mu_),
    // staged on the lane in its serial turn (Q4eLanesModel::prefix_prepare); the request stays out of the prompt cache
    LanesVision vis;
    if (imgs && !imgs->empty()) {
        std::vector<uint64_t> hash;
        const auto t0 = std::chrono::steady_clock::now();
        if (auto e = qvis_encode(ids, *imgs, vis.rows, vis.spans, hash, vis.pos3, vis.delta); !e.empty()) {
            res.finish_reason = "error: " + e;
            return res;
        }
        rq.vision = &vis;
        shared_prefix_len = 0;   // (no shared prefix; the cache cut stays: --parallel 1 prefills an image prompt in the same two
                                 // pieces, so the bytes are its bytes -- the snapshot itself is skipped for an image request)
        std::fprintf(stderr, "[vision] lanes: %zu image span(s), %zu prompt rows, decode rope delta %d (encoded in %.0f ms)\n",
                     vis.spans.size(), vis.pos3.size() / 3, vis.delta,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    rq.sp.temperature = sp.temperature; rq.sp.top_k = sp.top_k; rq.sp.top_p = sp.top_p; rq.sp.min_p = sp.min_p;
    rq.sp.presence_penalty = sp.presence_penalty; rq.sp.frequency_penalty = sp.frequency_penalty;
    rq.sp.repeat_penalty = sp.repeat_penalty; rq.sp.repeat_window = sp.repeat_window;
    rq.sp.max_tokens = sp.max_tokens; rq.sp.ignore_eos = sp.ignore_eos;
    rq.rng = sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    rq.snap_at = cache_prefix_len > 0 ? std::min<uint32_t>(cache_prefix_len, uint32_t(ids.size())) : uint32_t(ids.size());
    rq.share_at = shared_prefix_boundary(shared_prefix_len, rq.snap_at, prompt_cache_on_);   // P4 B15 (--parallel 1's rule)
    // (--parallel 1 caps the reply at max_ctx - 8 - prompt; a lane caps it at its own capacity the same way)
    rq.think_close = think_close_id_;   // P4 B27
    if (rq.sp.max_tokens == 0) { res.finish_reason = "length"; return res; }   // --parallel 1: zero steps
    const LanesResult lr = q4e_->serve->run(rq, on_token);
    res.text = lr.text;
    res.answer_start = lr.answer_start;
    res.finish_reason = lr.finish_reason;
    res.cached_tokens = lr.cached_tokens;
    res.lane = lr.lane; res.lane_ctx = lr.lane_ctx;
    res.completion_tokens = lr.completion_tokens;
    res.prefill_ms = lr.prefill_ms;
    res.decode_ms = lr.decode_ms;
    res.cache_source = lr.cache_source;
    return res;
}

uint32_t Engine::prompt_cache_slots() const {
    if (mimo26_) return mimo26_prompt_cache_slots();
    if (ds41_) return ds41_prompt_cache_slots();
    if (inkling2_ && inkling2_->serve) return prompt_cache_on_ ? inkling2_serve_slots(*inkling2_) : 0u;   // one per slot
    // P4 B45 (3): the two Qwen splits keep many conversations in their FleetPrefixCache (the crown's lanes cache: the load
    // line's "up to N entries", q35m_lanes_init's set_limits; the 27B's shared-prefix cache: 12, IE_PROMPT_CACHE_MAX_ENTRIES),
    // so they report that limit -- Dream skips its end-of-turn verifier at 1 ("this engine keeps one conversation cached ...
    // would evict this one"). The other arches: the live conversation's prefix (1) when the cache is on, 0 when off.
    // 2026-10-28 (P1): the dense fleet class keeps its conversations in the same FleetPrefixCache (12 entries by default).
    return prompt_cache_slots_rule(prompt_cache_on_, qwen35moe_split_ || qwen35_split_ || tp_, fleet_cache_.config().max_entries);
}

std::string Engine::vision_status_json() const {
    bool ready = false; std::string reason; long tokens = -1;
    switch (arch_) {
        case ModelArch::kMimo26:   // not ready at --parallel > 1 either: the lanes refuse images (mimo26_chat, the same rule)
            if (mimo26_) {
                reason = mimo26_vision_refusal(mimo26_->vis_ready, mimo26_->vis_error, uint32_t(mimo26_->serve.lanes.size()));
                ready = reason.empty(); tokens = long(mimo26_->image_tokens);
            }
            else reason = "model not loaded";
            break;
        case ModelArch::kDeepSeek41:
            if (ds41_) { ready = ds41_->vis_ready; reason = ready ? "" : ds41_->vis_error; tokens = long(kDs41VisMaxTok); }
            else reason = "model not loaded";
            break;
        case ModelArch::kDeepSeek4:   // not ready at --parallel > 1 either: Engine::chat refuses images there (the same rule)
            reason = ds4_vision_refusal(ds4_vis_ != nullptr, opts_.parallel);
            ready = reason.empty();
            break;
        case ModelArch::kQwen4Exp: {   // 2026-10-23: on the request lanes too, when the tower was placed at the load (Engine::chat: the same rule)
            const bool lanes_images = q4e_ && q4e_->serve && qvis_tower_ && qvis_tower_->gpu_resident();
            reason = q4e_vision_refusal(opts_.parallel, lanes_images);
            if (reason.empty() && q4e_ && q4e_->serve)
                reason = "";   // (ready: images on all request lanes)
            else if (!reason.empty() && q4e_ && q4e_->serve)
                reason = "images refused on the request lanes: no mmproj was found at the load (--mmproj <mmproj-F16.gguf>, IE_MMPROJ, or mmproj*.gguf beside the model)";
            ready = reason.empty();
            break;
        }
        case ModelArch::kQwen35Dense:   // P4 B45: the 27B's split with an mmproj at --parallel 1, or on its lanes (Engine::chat: the same rule)
            reason = q27_vision_refusal(qwen35_split_, !qvis_mmproj_.empty() /* resolved at load */, opts_.parallel,
                                        q27_ && q27_->serve, qvis_tower_ && qvis_tower_->gpu_resident());
            ready = reason.empty();
            break;
        case ModelArch::kQwen35Moe:   // P4 B45 step 2: the crown's two-card split with an mmproj at --parallel 1 (Engine::chat: the same rule)
            reason = q35m_vision_refusal(qwen35moe_split_, !qvis_mmproj_.empty() /* resolved at load */, opts_.parallel,
                                         q35m_ && q35m_->serve, qvis_tower_ && qvis_tower_->gpu_resident());
            ready = reason.empty();
            break;
        case ModelArch::kHy4Flash:
            if (hy4f_) { ready = hy4f_->vis_ready; reason = ready ? "" : hy4f_->vis_error; tokens = long(hy4f_->image_tokens); }
            else reason = "model not loaded";
            break;
        case ModelArch::kInkling2:
            if (inkling2_) {
                ready = inkling2_vision_ready(*inkling2_);
                reason = ready ? "" : "the vision tower was not loaded (IE_INKLING2_VISION=0, or its load failed: see the load log)";
                tokens = long(inkling2_->vis_max_tokens);
            } else reason = "model not loaded";
            break;
        case ModelArch::kLing32:
            reason = "Ling-3.2-air is served text-only in this version (the vision tower is not loaded)";
            break;
        case ModelArch::kRaon1:
            reason = "Raon-1 mini is a text-only model";
            break;
        default:
            reason = "this architecture has no vision input";
    }
    nlohmann::json j{{"ready", ready}, {"reason", reason}};
    if (tokens >= 0) j["image_tokens"] = tokens;
    return j.dump();
}

std::string Engine::reasoning_effort_error(std::string_view effort) const {
    if (arch_ == ModelArch::kDeepSeek41 || arch_ == ModelArch::kMimo26 || arch_ == ModelArch::kHy4Flash || arch_ == ModelArch::kXing4 || arch_ == ModelArch::kInkling2 || arch_ == ModelArch::kLing32) return ie::arch_reasoning_effort_error(arch_, {}, effort);   // no GGUF template
    const auto* ct=gguf_.find_kv("tokenizer.chat_template");
    return ie::arch_reasoning_effort_error(arch_,
        ct && ct->type==GgufValueType::kString?ct->as_string():std::string_view{},effort);
}

std::string Engine::gguf_string(std::string_view key) const {
    if (arch_ == ModelArch::kDeepSeek41 || arch_ == ModelArch::kMimo26 || arch_ == ModelArch::kHy4Flash || arch_ == ModelArch::kXing4 || arch_ == ModelArch::kInkling2 || arch_ == ModelArch::kLing32) return {};   // no GGUF
    const auto* ct = gguf_.find_kv(key);
    return ct && ct->type == GgufValueType::kString ? std::string(ct->as_string()) : std::string();
}

GenerateResult Engine::chat(std::span<const ChatTurn> turns,
                            const SamplingParams& sp,
                            const TokenCallback& on_token,
                            bool enable_thinking,
                            std::string_view tools_json,
                            std::string_view reasoning_effort) {
    if(auto error=reasoning_effort_error(reasoning_effort);!error.empty()) {
        GenerateResult r;r.finish_reason="error: "+error;return r;
    }
    struct GuardTls {   // the request's tools for the Qwen family's lanes guard (q4e / q35m_generate_lanes), this call only
        GuardTls(std::string_view t, std::string_view c, bool th) { t_guard_tools = t; t_guard_choice = c; t_guard_think = th; }
        ~GuardTls() { t_guard_tools = {}; t_guard_choice = {}; t_guard_think = false; }
    } guard_tls(sp.tool_guard ? tools_json : std::string_view(), sp.tool_choice, enable_thinking);
    // the conversation's text: a tool it names may be called though not in `tools` (a harness listing its tools in the prompt)
    std::string guard_text;
    if (!tools_json.empty() && sp.tool_guard) for (const auto& t : turns) { guard_text += t.content; guard_text += '\n'; }
    const ToolGuardPrompt guard_prompt(std::move(guard_text));
    if (arch_ == ModelArch::kDeepSeek41) return ds41_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kMimo26) return mimo26_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kHy4Flash) return hy4flash_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kXing4) return xing4_chat(turns, sp, on_token, enable_thinking, tools_json);
    if (arch_ == ModelArch::kLaguna) return laguna_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kInkling) return inkling_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kInkling2) return inkling2_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kLing32) return ling32_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    if (arch_ == ModelArch::kRaon1) return raon1_chat(turns, sp, on_token, enable_thinking, tools_json, reasoning_effort);
    // known_bugs 45 (2026-11-05): the request's own text never carries a control token. Every renderer below records the
    // request's byte ranges as it renders (PromptPiece, tokenizer.hpp) and hands them to t_chat_guard, held for this thread
    // until chat() returns; every encode on the way to the forward (encode_served) keeps a spelling inside them text.
    ChatGuardScope guard_scope;
    // Vision guard: only the Qwen3.8 ChatML branch below (Flash-Next; P4 B45: the
    // 27B two-card split) consumes turn images; every other arch must refuse rather
    // than silently drop. Each refusal helper is the one /props "vision" reports.
    qvis_pending_.clear();
    ds4_pending_imgs_.clear();
    bool has_images = false;
    for (const auto& t : turns) has_images |= !t.images.empty();
    if (has_images && arch_ == ModelArch::kDeepSeek4) {
        if (const std::string why = ds4_vision_refusal(ds4_vis_ != nullptr, opts_.parallel); !why.empty()) {
            GenerateResult res;
            res.finish_reason = "error: " + why;
            return res;
        }
    } else if (has_images && arch_ == ModelArch::kQwen35Dense) {
        if (const std::string why = q27_vision_refusal(qwen35_split_, !qvis_mmproj_.empty(), opts_.parallel, q27_ && q27_->serve,
                                                       qvis_tower_ && qvis_tower_->gpu_resident());
            !why.empty()) {
            GenerateResult res;
            res.finish_reason = "error: " + why;
            return res;
        }
    } else if (has_images && arch_ == ModelArch::kQwen35Moe) {   // step 2: the crown split
        if (const std::string why = q35m_vision_refusal(qwen35moe_split_, !qvis_mmproj_.empty(), opts_.parallel, q35m_ && q35m_->serve,
                                                        qvis_tower_ && qvis_tower_->gpu_resident());
            !why.empty()) {
            GenerateResult res;
            res.finish_reason = "error: " + why;
            return res;
        }
    } else if (has_images && arch_ != ModelArch::kQwen4Exp) {
        GenerateResult res;
        res.finish_reason = "error: this model has no vision support";
        return res;
    }
    // Per-request image staging lives in engine members that are written
    // BEFORE the generation gate; with --parallel > 1 two requests could
    // clobber each other's images. Refuse plainly instead of racing. The 27B
    // and crown splits' request lanes (2026-10-21) keep each request's images
    // in the request (lane_imgs below) and stage them on its lane.
    // 2026-10-23: Flash-Next's lanes too (Q4eLanesModel::prefix_prepare), when the tower was placed at the load
    const bool q4e_lane_images = has_images && arch_ == ModelArch::kQwen4Exp && q4e_ && q4e_->serve && qvis_tower_ &&
                                 qvis_tower_->gpu_resident();
    const bool q27_lane_images = (has_images && ((arch_ == ModelArch::kQwen35Dense && q27_ && q27_->serve) ||
                                                  (arch_ == ModelArch::kQwen35Moe && q35m_ && q35m_->serve))) || q4e_lane_images;
    std::vector<QvisPendingImage> lane_imgs;
    if (const std::string why = has_images && !q27_lane_images ? q4e_vision_refusal(opts_.parallel) : std::string(); !why.empty()) {
        GenerateResult res;
        res.finish_reason = "error: " + why;
        return res;
    }
    if (arch_ == ModelArch::kGlm5Next) {
        std::string error;
        std::vector<std::pair<size_t, size_t>> glm5_content;
        const std::string prompt=build_glm5_prompt(turns,enable_thinking,tools_json,error,reasoning_effort,&glm5_content);
        if(!error.empty()) { GenerateResult r;r.finish_reason="error: "+error;return r; }
        t_chat_guard=std::move(glm5_content);   // known_bugs 45: the renderer's own ranges (history calls, tool results, schemas); never a refusal
        // the prompt cache's copy goes at the stable conversation boundary (the render without its generation suffix)
        uint32_t cache_prefix_len=0;
        if(prompt_cache_on_)
            if(const auto stable=glm5_stable_prefix(prompt,enable_thinking);!stable.empty())
                cache_prefix_len=uint32_t(encode_served(tok_,stable).size());
        auto r=generate(prompt,sp,on_token,cache_prefix_len);
        auto parsed=parse_glm5_completion(r.text,enable_thinking,tools_json);
        r.text=std::move(parsed.content);r.reasoning_content=std::move(parsed.reasoning);
        r.tool_calls_json=std::move(parsed.tool_calls);
        if(!r.tool_calls_json.empty() && r.finish_reason=="stop")r.finish_reason="tool_calls";
        return r;
    }
    // Wave-1 template-family dispatch. dcfg_.template_family is read from the
    // GGUF chat_template (model_config.cpp). For every CURRENT model this is
    // byte-identical to the old `arch_==kLlama3` branch: today no current GGUF
    // resolves to kMistral/kDeepSeek, llama-3 GGUFs resolve to kLlama3 (or kAuto,
    // which falls back to arch_==kLlama3), and crown/qwen3/qwen3moe are
    // kAuto+non-llama → ChatML. Only NEW model families (Mistral [INST],
    // DeepSeek-R1-Distill sentinels) take the new branches.
    if (arch_ == ModelArch::kDeepSeek4) {
        // DeepSeek-V4-Flash. This is NOT the R1-Distill path: the model ships no
        // jinja template and build_deepseek4_prompt() is the port of the official
        // encoding_dsv4.py (thinking convention, reasoning-effort preamble, DSML
        // tools block, <tool_result> merging) — see tokenizer.cpp for the exact
        // ported/deferred split. Checked BEFORE the template-family dispatch so a
        // GGUF carrying the Unsloth substitute template can never route here.
        for (const auto& t : turns) {
            if (t.role != "system" && t.role != "user" &&
                t.role != "assistant" && t.role != "tool") {
                GenerateResult res;
                res.finish_reason = "error: role '" + t.role +
                                    "' is not supported on the deepseek4 path";
                return res;
            }
        }
        // Vision-Exp: decode each image now (official resize/pad; its geometry
        // sets the block size) and prepend one placeholder token per image to
        // the turn text; generate() expands the placeholders into blocks.
        std::span<const ChatTurn> ds4_turns = turns;
        std::vector<ChatTurn> ds4_vis_turns;
        std::string ph;   // the image placeholder spelling (the renderer keeps it the template's, known_bugs 45)
        if (has_images) {
            ds4_vis_turns.assign(turns.begin(), turns.end());
            ph = std::string(tok_.token_str(kDs4ImagePlaceholderId));
            for (auto& t : ds4_vis_turns) {
                for (const auto& bytes : t.images) {
                    Ds4PendingImage im;
                    if (auto e = ds4_load_image_mem(bytes.data(), bytes.size(), im.px, im.H, im.W, im.geom);
                        !e.empty()) {
                        GenerateResult res;
                        res.finish_reason = "error: " + e;
                        return res;
                    }
                    ds4_pending_imgs_.push_back(std::move(im));
                }
                // The parser marks where each image sat among the text parts;
                // honour that (the reference does). Markers missing or
                // mismatched (a caller that built ChatTurn by hand): prepend.
                size_t markers = 0;
                for (size_t p = t.content.find(kChatImageMarker); p != std::string::npos;
                     p = t.content.find(kChatImageMarker, p + kChatImageMarker.size())) ++markers;
                if (markers == t.images.size()) {
                    for (size_t p = t.content.find(kChatImageMarker); p != std::string::npos;
                         p = t.content.find(kChatImageMarker, p + ph.size()))
                        t.content.replace(p, kChatImageMarker.size(), ph);
                } else {
                    for (size_t p = t.content.find(kChatImageMarker); p != std::string::npos;
                         p = t.content.find(kChatImageMarker)) t.content.erase(p, kChatImageMarker.size());
                    std::string runs;
                    for (size_t i = 0; i < t.images.size(); ++i) runs += ph;
                    t.content = runs + t.content;
                }
            }
            ds4_turns = ds4_vis_turns;
        }
        DeepSeek4ChatOptions opt;
        opt.thinking   = enable_thinking;
        opt.tools_json = tools_json;
        if(!reasoning_effort.empty())opt.reasoning_effort=reasoning_effort;
        opt.image_placeholder = ph;
        //
        // Stable conversation boundary = the same render WITHOUT the trailing
        // generation prompt. That is the prefix the NEXT turn shares, so the
        // snapshot is taken there and the few-token gen-prompt suffix is
        // re-prefilled fresh each turn. Without this the cache would only ever
        // reuse an EXACT full repeat — which no chat client ever sends. Mirrors
        // the chatml / harmony / gemma paths.
        std::vector<std::pair<size_t, size_t>> ds4_content;   // known_bugs 45: the renderer's own ranges (tool history, schemas included)
        const std::string full_ds4 = build_deepseek4_prompt(ds4_turns, /*add_generation_prompt=*/true, opt, &ds4_content);
        t_chat_guard = std::move(ds4_content);
        uint32_t cache_prefix_len = 0;
        if (prompt_cache_on_ && !has_images) {   // vision requests never touch the cache
            const std::string stable =
                build_deepseek4_prompt(ds4_turns, /*add_generation_prompt=*/false, opt);
            cache_prefix_len = uint32_t(encode_served(tok_, stable).size());
        }
        GenerateResult res = generate(full_ds4, sp, on_token, cache_prefix_len);
        ds4_finish_completion(tok_, res, enable_thinking);
        return res;
    }
    using TF = DenseConfig::TemplateFamily;
    const TF tf = is_dense_arch(arch_) ? dcfg_.template_family : TF::kAuto;
    if (tf == TF::kMistral) {
        // Mistral [INST] (+ [SYSTEM_PROMPT] for Devstral/v3+). Tools are not
        // rendered into the Mistral template (v1). BOS (<s>) added by encode().
        if (!tools_json.empty()) {
            GenerateResult res;
            res.finish_reason = "error: tool calling not supported on the Mistral path (v1)";
            return res;
        }
        std::vector<std::pair<size_t, size_t>> mi_content;   // known_bugs 45: the renderer's own ranges
        const std::string full_mi = build_mistral_prompt(turns, /*add_generation_prompt=*/true, dcfg_.mistral_sysprompt != 0, &mi_content);
        t_chat_guard = std::move(mi_content);
        return generate(full_mi, sp, on_token);
    }
    if (tf == TF::kDeepSeek) {
        // DeepSeek-R1-Distill sentinel template (reasoning; emits <think>). Tools
        // are not rendered (v1). BOS (<｜begin▁of▁sentence｜>) added by encode().
        if (!tools_json.empty()) {
            GenerateResult res;
            res.finish_reason = "error: tool calling not supported on the DeepSeek path (v1)";
            return res;
        }
        std::vector<std::pair<size_t, size_t>> ds_content;   // known_bugs 45: the renderer's own ranges
        const std::string full_ds = build_deepseek_prompt(turns, /*add_generation_prompt=*/true, enable_thinking, &ds_content);
        t_chat_guard = std::move(ds_content);
        return generate(full_ds, sp, on_token);
    }
    if (tf == TF::kGranite) {
        // Granite-3.x <|start_of_role|> turns. Tools not rendered (v1).
        if (!tools_json.empty()) {
            GenerateResult res;
            res.finish_reason = "error: tool calling not supported on the Granite path (v1)";
            return res;
        }
        std::vector<std::pair<size_t, size_t>> gr_content;   // known_bugs 45: the renderer's own ranges
        const std::string full_gr = build_granite_prompt(turns, /*add_generation_prompt=*/true, &gr_content);
        t_chat_guard = std::move(gr_content);
        return generate(full_gr, sp, on_token);
    }
    if (arch_ == ModelArch::kGemma4) {
        // Gemma 4 <|turn>{role}\n…<turn|> turns. Tools not rendered (v1). BOS by encode().
        if (!tools_json.empty()) {
            GenerateResult res;
            res.finish_reason = "error: tool calling not supported on the Gemma path (v1)";
            return res;
        }
        std::vector<std::pair<size_t, size_t>> gemma_content;   // known_bugs 45: the renderer's own ranges
        const std::string full = build_gemma_prompt(turns, /*add_generation_prompt=*/true, &gemma_content);
        t_chat_guard = std::move(gemma_content);
        // Stable conversation boundary = the same render WITHOUT the trailing
        // generation prompt. That's the prefix the NEXT turn shares, so the VRAM-
        // guarded snapshot is taken there (the gen-prompt suffix is a few tokens,
        // re-prefilled fresh each turn). Mirrors the chatml/harmony paths.
        uint32_t cache_prefix_len = 0;
        if (prompt_cache_on_) {
            const std::string stable = build_gemma_prompt(turns, /*add_generation_prompt=*/false);
            cache_prefix_len = uint32_t(encode_served(tok_, stable).size());
        }
        return generate(full, sp, on_token, cache_prefix_len);
    }
    if (arch_ == ModelArch::kGptOss) {
        // gpt-oss OpenAI Harmony. Tools render as the developer-message
        // `namespace functions { … }` block; the model's commentary tool call is
        // translated back to a canonical <tool_call> in generate(). No BOS (encode
        // prepends none for this GGUF). enable_thinking maps to the reasoning effort.
        const std::string_view effort = !reasoning_effort.empty()?reasoning_effort:
            enable_thinking ? "high" : "low";
        std::vector<std::pair<size_t, size_t>> harmony_content;   // known_bugs 45: the renderer's own ranges (tool history, schemas included)
        const std::string full = build_harmony_prompt(turns, /*add_generation_prompt=*/true,
                                                      effort, tools_json, &harmony_content);
        t_chat_guard = std::move(harmony_content);
        // Stable boundary (no trailing assistant/analysis header) so the prompt cache
        // snapshots the shared prefix the next turn reuses — mirrors the chatml path.
        uint32_t cache_prefix_len = 0;
        if (prompt_cache_on_) {
            const std::string stable = build_harmony_prompt(turns, /*add_generation_prompt=*/false,
                                                            effort, tools_json);
            cache_prefix_len = uint32_t(encode_served(tok_, stable).size());
        }
        return generate(full, sp, on_token, cache_prefix_len);
    }
    const bool want_llama3 =
        (tf == TF::kLlama3) || (tf == TF::kAuto && arch_ == ModelArch::kLlama3);
    if (want_llama3) {
        // v1: tools are not rendered into the llama template. enable_thinking is
        // ignored (no <think> convention). BOS is prepended by encode().
        if (!tools_json.empty()) {
            GenerateResult res;
            res.finish_reason = "error: tool calling not supported on the llama path (v1)";
            return res;
        }
        std::vector<std::pair<size_t, size_t>> l3_content;   // known_bugs 45: the renderer's own ranges
        const std::string full_l3 = build_llama3_prompt(turns, /*add_generation_prompt=*/true, &l3_content);
        t_chat_guard = std::move(l3_content);
        return generate(full_l3, sp, on_token);
    }
    // Inject the <think> block ONLY for reasoning models whose CHAT TEMPLATE uses
    // it. Qwen3-Coder HAS <think> tokens in vocab (151667/151668) but is a
    // non-reasoning Instruct model — its template never emits <think>, and
    // injecting the empty-think convention makes it free-continue ("Human:"). Gate
    // on the template string, not token presence.
    const auto* ct = gguf_.find_kv("tokenizer.chat_template");
    const bool model_has_think = ct && ct->type == GgufValueType::kString &&
                                 ct->as_string().find("<think>") != std::string_view::npos;
    // Qwen3.8-style template surface (gate on the template string, same philosophy
    // as model_has_think — Qwen3.6-and-earlier templates have neither feature):
    //  1. reasoning_effort: default xhigh injects a sentence at the top of the
    //     system block when thinking is on; medium injects nothing; the template
    //     aliases "high"→"xhigh". Override: IE_REASONING_EFFORT=xhigh|medium|low.
    //  2. developer role: folded into system (3.6 templates raise on it).
    std::string_view effort_preamble;
    if (ct && ct->type == GgufValueType::kString && enable_thinking &&
        ct->as_string().find("reasoning_effort") != std::string_view::npos) {
        const std::string eff = [&]{
            const char* e = std::getenv("IE_REASONING_EFFORT");
            std::string v = !reasoning_effort.empty()?std::string(reasoning_effort):(e ? e : "xhigh");
            return v == "high" ? std::string("xhigh") : v;
        }();
        if (eff == "xhigh")
            effort_preamble = "Reasoning effort is set to xhigh. Please think carefully "
                              "through the task, validate key assumptions, consider plausible "
                              "alternatives, and prioritize correctness, consistency, and "
                              "clarity in the final answer.";
        else if (eff == "low")
            effort_preamble = "Reasoning effort is set to low. Keep your thinking brief and "
                              "focused, moving directly to the conclusion without unnecessary "
                              "elaboration.";
        // medium (or unknown): no injection, matching the vendor template.
    }
    // P4 B27: the model's own tool convention, read from the template (tokenizer.hpp
    // ChatmlXmlTools): a template teaching <function=NAME> gets its XML tools block
    // and history form, and its completion is parsed back below. IE_QWEN_TOOLS_JSON=1
    // keeps the Qwen3 JSON preamble (the A/B). No tools: nothing changes.
    ChatmlXmlTools xml_tools = (ct && ct->type == GgufValueType::kString)
        ? chatml_xml_tools_from_template(ct->as_string()) : ChatmlXmlTools{};
    if (const char* v = std::getenv("IE_QWEN_TOOLS_JSON"); v && *v == '1') xml_tools.enabled = false;
    if (!tools_json.empty()) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "[chat] tools: %s\n", xml_tools.enabled
                ? "the template's <function= XML form (IE_QWEN_TOOLS_JSON=1 = the Qwen3 JSON preamble)"
                : "the Qwen3 JSON preamble");
        }
    }
    std::span<const ChatTurn> render_turns = turns;
    // Vision (qwen4exp, docs/qwen4/16_vision_port.md §4; P4 B45: the 27B split, the
    // same vocabulary ids and template run): decode each image NOW (its merged
    // grid sets the pad-run length), stash pixels for generate()'s encode, and
    // rewrite the turn's content with the sentinel run the tokenizer maps to ids
    // 248053 / 248056×N / 248054.
    std::vector<ChatTurn> vis_turns;
    if (has_images) {
        vis_turns.assign(turns.begin(), turns.end());
        for (auto& t : vis_turns) {
            std::string runs;
            for (const auto& bytes : t.images) {
                QvisPendingImage im;
                if (auto e = qwen4_load_image_mem(bytes.data(), bytes.size(),
                                                  im.px, im.H, im.W); !e.empty()) {
                    GenerateResult res;
                    res.finish_reason = "error: " + e;
                    return res;
                }
                const uint32_t nm = (im.H / 32) * (im.W / 32);
                runs += "<|vision_start|>";
                for (uint32_t i = 0; i < nm; ++i) runs += "<|image_pad|>";
                runs += "<|vision_end|>";
                (q27_lane_images ? lane_imgs : qvis_pending_).push_back(std::move(im));
            }
            for (size_t p = t.content.find(kChatImageMarker); p != std::string::npos;
                 p = t.content.find(kChatImageMarker)) t.content.erase(p, kChatImageMarker.size());
            if (!runs.empty()) t.content = runs + t.content;
        }
        render_turns = vis_turns;
    }
    std::vector<ChatTurn> folded;   // only materialized if a developer turn exists
    if (ct && ct->type == GgufValueType::kString &&
        ct->as_string().find("developer") != std::string_view::npos) {
        for (size_t ti = 0; ti < render_turns.size(); ++ti) {
            if (render_turns[ti].role == "developer") {
                folded.assign(render_turns.begin(), render_turns.end());
                for (auto& t : folded) if (t.role == "developer") t.role = "system";
                render_turns = folded;
                break;
            }
        }
    }
    // known_bugs 45: the ChatML renderer records the request's ranges as it renders (contents, reasoning, tool-call names /
    // parameter names / values, the tool schemas; a turn's vision sentinel run stays the template's), so this family takes
    // them exactly and never refuses a request. The stable and shared-prefix renders below are byte prefixes of `full`:
    // encode_served clips the same ranges to them.
    std::vector<std::pair<size_t, size_t>> chatml_content;
    const std::string full = build_chatml_prompt(render_turns, /*add_generation_prompt=*/true,
                                                 enable_thinking, tools_json, model_has_think,
                                                 effort_preamble, xml_tools, &chatml_content);
    t_chat_guard = std::move(chatml_content);
    // Stable conversation boundary = the same render WITHOUT the generation prompt /
    // think suffix. That's the prefix the NEXT turn shares, so the prompt cache snapshots
    // there (the gen-prompt/think suffix is re-prefilled fresh each turn — a few tokens).
    uint32_t cache_prefix_len = 0;
    if (prompt_cache_on_) {
        const std::string stable = build_chatml_prompt(render_turns, /*add_generation_prompt=*/false,
                                                       enable_thinking, tools_json, model_has_think,
                                                       effort_preamble, xml_tools);
        cache_prefix_len = uint32_t(encode_served(tok_, stable).size());
    }
    // P4 B15: the SHARED prefix = the leading system turn(s) + the tools block (rendered alone, no generation prompt): what
    // every conversation with the same system prompt and tools shares. Used only when its tokens are a strict prefix of this
    // prompt's and it is long enough to be worth a snapshot (IE_SHARED_PREFIX_MIN, default 1024 tokens); IE_SHARED_PREFIX=0 off.
    uint32_t shared_prefix_len = 0;
    if (prompt_cache_on_ && !has_images && shared_prefix_enabled(std::getenv("IE_SHARED_PREFIX"))) {
        size_t n_sys = 0;
        while (n_sys < render_turns.size() && render_turns[n_sys].role == "system") ++n_sys;
        if (n_sys > 0 || !tools_json.empty()) {
            const std::string sys = build_chatml_prompt(render_turns.subspan(0, n_sys), /*add_generation_prompt=*/false,
                                                        enable_thinking, tools_json, model_has_think, effort_preamble,
                                                        xml_tools);
            const auto sys_ids = encode_served(tok_, sys);
            const auto full_ids = encode_served(tok_, full);
            shared_prefix_len = shared_prefix_accept(sys_ids, full_ids, shared_prefix_min(std::getenv("IE_SHARED_PREFIX_MIN")));
        }
    }
    // Reply snapshots can only hit when the history render of an assistant turn
    // (<|im_start|>assistant\n + content) equals the generation prompt + reply:
    // true for plain ChatML (non-thinking models such as Qwen3-Coder), false for
    // thinking-capable templates, whose generation prompt adds a <think> block
    // (empty when thinking is off) that history never carries.
    // P4 B36 (B): the prompt ends with a user query (not a tool result), so cache_prefix_len is that query's end -- the depth the
    // conversation's next query still shares after the template re-renders the turns between (the crown's lanes keep it)
    const bool query_last = !render_turns.empty() && render_turns.back().role == "user";
    GenerateResult r = q4e_lane_images
        ? q4e_generate_lanes(full, sp, on_token, cache_prefix_len, 0, &lane_imgs)   // (2026-10-23: Flash-Next's lanes; --parallel 1's cut, no cache)
        : q27_lane_images
        ? q35m_generate_lanes(full, sp, on_token, cache_prefix_len, /*reply_cache=*/false, 0, false, &lane_imgs)
        : generate(full, sp, on_token, cache_prefix_len, /*reply_cache=*/!model_has_think, shared_prefix_len, query_last);
    // P4 B27 / B28: the XML tool calls; P4 B35: then, thinking on with a Qwen thinking template, the reasoning split off
    finish_chatml_reply(r, tools_json, xml_tools.enabled, model_has_think && enable_thinking, chatml_think_ && enable_thinking);
    return r;
}

// P4 B27: the XML tool calls (JSON blocks and the salvageable hybrids too) become
// structured tool_calls here; the server then hands them out as such (stream and
// not). With thinking on the reasoning is still part of r.text here, so only the
// text generated after the model's </think> is parsed: a block the model merely
// quotes while thinking is never a call, and a reply that never closed its
// reasoning holds none. Blocks examined and rejected (quoted, unknown function, cut
// off) leave "[]": the verdict is authoritative, the server's JSON parser does not
// run on this text.
void finish_chatml_reply(GenerateResult& r, std::string_view tools_json, bool xml_tools, bool think_open, bool think_split) {
    if (xml_tools && !tools_json.empty() && r.text.find("<tool_call>") != std::string::npos) {
        const size_t start = think_open ? r.answer_start : 0;
        // P4 B28: no </think> was generated (the model skipped the tag) but the reply
        // ended on its own: the complete call(s) that END it are accepted
        // (parse_chatml_xml_tail_calls); a length-capped reply stays text.
        const bool tail = start == std::string::npos && r.finish_reason == "stop";
        ChatmlToolCalls pc = tail ? parse_chatml_xml_tail_calls(r.text, tools_json)
                                  : parse_chatml_xml_tool_calls(r.text, tools_json, start);
        size_t n_calls = 0;
        if (!pc.tool_calls_json.empty()) {
            const nlohmann::json c = nlohmann::json::parse(pc.tool_calls_json, nullptr, /*allow_exceptions=*/false);
            if (c.is_array()) n_calls = c.size();
        }
        std::fprintf(stderr, "[chat] xml tools: answer_start %s of %zu bytes, finish %s, %s: %zu call(s)\n",
                     start == std::string::npos ? "none" : std::to_string(start).c_str(), r.text.size(),
                     r.finish_reason.c_str(), tail ? "tail scan" : start == std::string::npos ? "no scan" : "answer scan",
                     n_calls);
        if (!pc.tool_calls_json.empty()) {
            r.text = std::move(pc.content);
            r.tool_calls_json = std::move(pc.tool_calls_json);
        } else {
            r.tool_calls_json = "[]";
        }
    }
    // P4 B35: the reasoning -- the text before the model's first </think>, which the decode shows for these templates
    // -- goes to reasoning_content and r.text keeps the answer. After the calls are taken out: a block quoted while
    // reasoning stays in the reasoning, and the text before B28's tail calls (no </think>) is reasoning too.
    if (think_split) {
        ChatmlThinkSplit s = split_chatml_think(r.text);
        r.reasoning_content = std::move(s.reasoning);
        r.text = std::move(s.content);
    }
}

}  // namespace ie
