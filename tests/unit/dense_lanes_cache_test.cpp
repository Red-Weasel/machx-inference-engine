// tests/unit/dense_lanes_cache_test.cpp -- host-only (no GPU, no SYCL): the dense lanes with the shared prompt cache.
// The real LanesServe, CardPipe and dense_lanes.hpp rules run over a fake model whose hooks mirror DenseLanesModel
// (src/engine/engine.cpp). A lane's fake KV is the ids it has run and its "logits" hash them, so a reply is right only when
// the lane holds exactly its own sequence. The fake cache snapshots the SELECTED lane, like FleetPrefixCache::insert, and
// evicts the least recently used entry. It does not test the adapter, FleetPrefixCache or any kernel. No ie_core.
#undef NDEBUG
#include "ie/dense_lanes.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
using Ids = std::vector<int32_t>;
constexpr uint32_t kChunk = 5;

uint64_t hash_of(const Ids& s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int32_t v : s) h = (h ^ uint32_t(v)) * 0x100000001B3ull;
    return h;
}
int32_t id_of(uint64_t h, uint64_t seed) { return int32_t(10 + ((h ^ (seed * 0x9E3779B97F4A7C15ull)) >> 11) % 990); }
std::string text_of(std::span<const int32_t> ids) {
    std::string s;
    for (int32_t id : ids) s += std::to_string(id) + ",";
    return s;
}
// what a cold chat on its own answers
std::string cold(Ids seq, uint32_t n, uint64_t rng) {
    Ids out;
    for (uint32_t k = 0; k < n; ++k) { out.push_back(id_of(hash_of(seq), rng + k)); seq.push_back(out.back()); }
    return text_of(out);
}

struct Cache {
    struct Ep { Ids key, kv; uint64_t tick; };
    std::vector<Ep> eps;
    size_t max_entries = 12;
    bool refuse = false;
    uint64_t tick = 0;
    std::atomic<uint32_t> evictions{0};
    const Ep* find(const Ids& ids) const {
        const Ep* best = nullptr;
        for (const Ep& e : eps)
            if (e.key.size() <= ids.size() && std::equal(e.key.begin(), e.key.end(), ids.begin()) && (!best || e.key.size() > best->key.size())) best = &e;
        return best;
    }
    bool has(const Ids& key) const { return std::any_of(eps.begin(), eps.end(), [&](const Ep& e) { return e.key == key; }); }
};

struct Fake final : ie::LanesModel {
    std::vector<Ids> kv, kept;
    std::vector<uint32_t> cap;
    Cache cache;
    uint32_t sel = 0;
    std::atomic<uint32_t> bad{0}, finishes{0}, groups{0};
    std::atomic<int> running{0};
    std::atomic<bool> watch{false}, evicted_while_watched{false};
    std::mutex ev_mu;
    std::vector<std::pair<uint32_t, uint32_t>> events;   // the pipe's steps in order: (lane, rows)
    ie::CardPipe pipe;

    explicit Fake(std::vector<uint32_t> caps)
        : kv(caps.size()), kept(caps.size()), cap(caps),
          pipe(uint32_t(caps.size()), kChunk, 1, 1,
               [this](uint32_t, const ie::Glm5LanePipe::Step& x) { return timed([&] { note(x.lane, x.T); return step(x.lane, x.ids, x.T, x.pos0); }); },
               [this](uint32_t, std::span<const ie::Glm5LanePipe::Step> xs, float*) {
                   ++groups;
                   return timed([&] {
                       for (const auto& x : xs) { note(x.lane, 1); if (auto e = step(x.lane, x.ids, 1, x.pos0); !e.empty()) return e; }
                       return std::string();
                   });
               }, 16, 16) {}
    void note(uint32_t lane, uint32_t rows) { std::lock_guard<std::mutex> g(ev_mu); events.emplace_back(lane, rows); }
    template <class F> std::string timed(F f) {
        ++running;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::string e = f();
        --running;
        return e;
    }
    std::string step(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) {
        sel = lane;
        if (kv[lane].size() != pos0) { ++bad; return "the lane holds " + std::to_string(kv[lane].size()) + ", step at " + std::to_string(pos0); }
        kv[lane].insert(kv[lane].end(), ids, ids + T);
        return {};
    }
    void turn() { if (running) ++bad; }   // a serial turn's work: no pipe step may run beside it
    void insert(const Ids& key) {
        turn();
        if (cache.refuse) return;
        if (kv[sel] != key) ++bad;        // a snapshot that is not its key's state would reach other chats
        for (auto& e : cache.eps) if (e.key == key) { e.tick = ++cache.tick; return; }
        while (cache.eps.size() >= cache.max_entries) {
            auto v = std::min_element(cache.eps.begin(), cache.eps.end(), [](const auto& a, const auto& b) { return a.tick < b.tick; });
            std::fill(v->kv.begin(), v->kv.end(), -1);
            cache.eps.erase(v);
            ++cache.evictions;
            if (watch) evicted_while_watched = true;
        }
        cache.eps.push_back({key, kv[sel], ++cache.tick});
    }

    const char* tag() const override { return "fake dense lanes"; }
    uint32_t n_lanes() const override { return uint32_t(kv.size()); }
    uint32_t lane_cap(uint32_t lane) const override { return cap[lane]; }
    uint32_t own_match(uint32_t, std::span<const int32_t>) const override { return 0; }
    bool occupied(uint32_t) const override { return false; }
    uint32_t last_end(uint32_t) const override { return 0; }
    std::string prefix_prepare(uint32_t lane, const ie::LanesRequest& rq, uint32_t& reused, std::string& source) override {
        turn();
        source.clear();
        sel = lane;
        kv[lane].clear();
        reused = 0;
        if (const auto* e = cache.find(*rq.ids)) {
            reused = ie::dense_cache_serves(uint32_t(e->key.size()), uint32_t(rq.ids->size()));
            kv[lane].assign(e->kv.begin(), e->kv.begin() + reused);
            for (auto& x : cache.eps) if (&x == e) x.tick = ++cache.tick;
        }
        return {};
    }
    uint32_t cache_peek(const ie::LanesRequest& rq) const override {
        const auto* e = cache.find(*rq.ids);
        return e ? ie::dense_cache_serves(uint32_t(e->key.size()), uint32_t(rq.ids->size())) : 0u;
    }
    ie::LanesPlan plan(const ie::LanesRequest& rq, uint32_t reused) override {
        return ie::dense_lane_plan(uint32_t(rq.ids->size()), reused, rq.snap_at, true, kChunk);
    }
    std::string prefill_serial(uint32_t lane, const ie::LanesRequest& rq, std::span<const ie::LanesChunk> chunks,
                               const std::function<bool()>& stop, size_t& done) override {
        turn();
        done = 0;
        for (const auto& [p0, n] : chunks) {
            if (done > 0 && stop && stop()) break;
            if (auto e = step(lane, rq.ids->data() + p0, n, p0); !e.empty()) return e;
            ++done;
        }
        return {};
    }
    std::string prompt_end(uint32_t lane, const ie::LanesRequest& rq, uint32_t Tp, uint32_t reused, bool was_kept) override {
        turn();
        sel = lane;
        bool ran = false;
        const std::string e = ie::dense_lane_prompt_end(
            uint32_t(rq.ids->size()), Tp, reused, rq.snap_at, true, kChunk, [&] { return uint32_t(kv[sel].size()); },
            [&](uint32_t n) { insert(Ids(rq.ids->begin(), rq.ids->begin() + n)); },
            [&](uint32_t p0, uint32_t n) { return step(lane, rq.ids->data() + p0, n, p0); }, ran);
        if (!e.empty()) return e;
        if (ran || !was_kept) keep_logits(lane);
        return {};
    }
    std::string finish(uint32_t lane, const ie::LanesRequest& rq, std::span<const int32_t> out, const std::string&, uint32_t pos) override {
        turn();
        ++finishes;
        sel = lane;
        const std::string e = ie::dense_lane_finish(*rq.ids, out, pos, [&] { return uint32_t(kv[sel].size()); },
                                                    [&](int32_t id, uint32_t p) { return step(lane, &id, 1, p); }, [&](const Ids& full) { insert(full); });
        if (!e.empty()) ++bad;
        return e;
    }
    std::string reset_lane(uint32_t lane) override { const std::string e = pipe.reset_lane(lane); kv[lane].clear(); return e; }
    int32_t sample(uint32_t lane, bool first, const ie::LanesSampling&, std::span<const int32_t>, uint64_t seed, std::string&) override {
        return id_of(hash_of(first ? kept[lane] : kv[lane]), seed);
    }
    void keep_logits(uint32_t lane) override { kept[lane] = kv[lane]; }
    bool is_stop(int32_t) const override { return false; }
    std::string detok(std::span<const int32_t> out) const override { return text_of(out); }
    bool rows() const override { return true; }
    std::string pipe_start(DoneFn d) override { return pipe.start(std::move(d)); }
    std::string pipe_start_rows(DoneFn d, RowsDoneFn rd) override { return pipe.start(std::move(d), std::move(rd)); }
    std::string pipe_submit(uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0) override { return pipe.submit(lane, ids, T, pos0); }
    uint32_t abort() override { return pipe.cancel(); }
    std::string pipe_pause() override { return pipe.pause(); }
    std::string pipe_resume() override { return pipe.resume(); }
    bool pipe_paused() const override { return pipe.paused(); }
    std::string pipe_stop() override { return pipe.stop(); }
    std::string pipe_error() const override { return pipe.error(); }
    uint32_t pipe_max_rows() const override { return pipe.max_rows(); }
};

Ids conv(uint32_t n, int32_t base) {
    Ids p(n);
    for (uint32_t i = 0; i < n; ++i) p[i] = base + int32_t(i % 89);
    return p;
}
Ids plus(Ids p, std::initializer_list<int32_t> more) { p.insert(p.end(), more); return p; }

struct Req {
    Ids ids;
    uint32_t n, snap;
    uint64_t rng;
    bool reply = false;
    ie::LanesResult res;
    std::function<bool(std::string_view)> on;
    void run(ie::LanesServe& s) {
        ie::LanesRequest rq;
        rq.ids = &ids; rq.sp.max_tokens = n; rq.rng = rng; rq.snap_at = snap; rq.reply_cache = reply;
        res = s.run(rq, [this](std::string_view t) { return !on || on(t); });
    }
    bool right() const { return res.finish_reason == "length" && res.text == cold(ids, n, rng); }
};
void all(std::vector<Req*> rs, ie::LanesServe& s) {
    std::vector<std::thread> th;
    for (Req* r : rs) th.emplace_back([r, &s] { r->run(s); });
    for (auto& t : th) t.join();
}

void test_rules() {
    check(ie::dense_cache_serves(0, 10) == 0 && ie::dense_cache_serves(9, 10) == 9 && ie::dense_cache_serves(10, 10) == 9 &&
          ie::dense_cache_serves(0, 1) == 0 && ie::dense_cache_serves(1, 1) == 0 && ie::dense_cache_serves(5, 0) == 0, "serves: at least one row is left to run");
    struct R { std::string err, log; bool ran; };
    auto end = [](uint32_t T, uint32_t Tp, uint32_t reused, uint32_t snap, bool on, uint32_t held) {
        R r{{}, {}, false};
        r.err = ie::dense_lane_prompt_end(T, Tp, reused, snap, on, 5, [&] { return held; }, [&](uint32_t n) { r.log += "i" + std::to_string(n) + " "; },
                                          [&](uint32_t p, uint32_t n) { r.log += "r" + std::to_string(p) + "+" + std::to_string(n) + " "; return std::string(); }, r.ran);
        return r;
    };
    R r = end(30, 23, 0, 23, true, 23);
    check(r.err.empty() && r.log == "i23 r23+5 r28+2 " && r.ran, "prompt end: the insert comes first, then the tail");
    r = end(30, 30, 0, 30, true, 30);
    check(r.err.empty() && r.log == "i30 " && !r.ran, "prompt end: a whole-prompt snapshot has no tail");
    r = end(30, 30, 23, 23, true, 30);
    check(r.err.empty() && r.log.empty() && !r.ran, "prompt end: a restored boundary is not inserted again");
    r = end(30, 30, 0, 23, false, 30);
    check(r.err.empty() && r.log.empty(), "prompt end: nothing is inserted with the cache off");
    check(!end(30, 23, 0, 23, true, 22).err.empty() && end(30, 23, 0, 23, true, 22).log.empty() &&
          !end(30, 23, 0, 23, true, 24).err.empty() && end(30, 23, 0, 23, true, 24).log.empty(), "prompt end: the wrong lane length inserts nothing");
    check(!end(30, 30, 0, 23, true, 30).err.empty() && end(30, 30, 0, 23, true, 30).log.empty(), "prompt end: another plan inserts nothing");

    auto fin = [](uint32_t pos, uint32_t held, bool moves) {
        R x{{}, {}, false};
        const Ids p{1, 2, 3}, out{8, 9};
        x.err = ie::dense_lane_finish(p, out, pos, [&] { return held; },
                                      [&](int32_t id, uint32_t at) { x.log += "r" + std::to_string(id) + "@" + std::to_string(at) + " "; held += moves; return std::string(); },
                                      [&](const Ids& full) { x.log += "i" + text_of(full); });
        return x;
    };
    check(fin(4, 4, true).err.empty() && fin(4, 4, true).log == "r9@4 i1,2,3,8,9,", "finish (length): the last id runs, then the insert");
    check(fin(5, 5, true).err.empty() && fin(5, 5, true).log == "i1,2,3,8,9,", "finish (stop): every id has run already");
    check(!fin(4, 5, true).err.empty() && fin(4, 5, true).log.empty() && !fin(5, 4, true).err.empty() && fin(5, 4, true).log.empty(),
          "finish: the wrong lane length runs and inserts nothing");
    check(!fin(3, 3, true).err.empty() && fin(3, 3, true).log.empty(), "finish: a reply that is two ids behind inserts nothing");
    check(!fin(4, 4, false).err.empty() && fin(4, 4, false).log == "r9@4 ", "finish: a last step that did not advance inserts nothing");
}

void test_shared() {
    Fake m({400, 120, 120, 120});
    ie::LanesServe s(m, {});
    const Ids base = conv(43, 1000);
    Req first{plus(base, {3, 4}), 8, 43, 1, false, {}, {}};
    first.run(s);
    check(first.right() && first.res.cached_tokens == 0 && m.cache.has(base), "a cold prompt is answered right and saved at its boundary");
    Req a{plus(base, {3, 4}), 30, 43, 2, false, {}, {}}, b{plus(base, {5, 6, 7}), 30, 43, 3, false, {}, {}},
        c{plus(base, {8}), 30, 43, 4, false, {}, {}}, d{conv(37, 5000), 30, 35, 5, false, {}, {}};
    all({&a, &b, &c, &d}, s);
    check(a.right() && b.right() && c.right() && d.right(), "four at once (three share a saved prompt): every reply == a cold chat's");
    check(a.res.cached_tokens == 43 && b.res.cached_tokens == 43 && c.res.cached_tokens == 43 && d.res.cached_tokens == 0, "the three sharers restored 43 tokens, the other none");
    check(m.groups > 0, "some steps served several lanes (" + std::to_string(m.groups.load()) + ")");

    const Ids whole = conv(21, 7000);
    Req x{whole, 6, 21, 6, false, {}, {}}, y{whole, 6, 21, 6, false, {}, {}};
    x.run(s); y.run(s);
    check(x.right() && y.right() && y.res.cached_tokens == 20, "an exact repeat restores all but its last token");

    Req t1{conv(24, 8000), 9, 22, 7, true, {}, {}};
    t1.run(s);
    Ids next = t1.ids;
    for (uint32_t k = 0; k < 9; ++k) next.push_back(id_of(hash_of(next), 7 + k));
    const uint32_t depth = uint32_t(next.size());
    check(t1.right() && m.finishes == 1 && m.cache.has(next), "a finished reply is saved, its last id included");
    Req t2{plus(next, {11, 12, 13}), 9, depth + 1, 8, false, {}, {}};
    t2.run(s);
    check(t2.right() && t2.res.cached_tokens == depth, "the next turn restores the prompt and the reply");

    Req p{conv(50, 9000), 12, 48, 9, false, {}, {}}, q{conv(50, 9000), 12, 48, 10, false, {}, {}}, r{conv(50, 9000), 12, 48, 11, false, {}, {}};
    all({&p, &q, &r}, s);
    check(p.right() && q.right() && r.right(), "three equal new prompts at once: every reply is right");
    check(m.bad == 0, "no wrong position, no wrong snapshot, no cache work beside a step");
    s.shutdown();
}

void test_evict() {
    Fake m({400, 400});   // (a smaller lane would cut the 200-token reply)
    m.cache.max_entries = 1;
    ie::LanesServe s(m, {});
    const Ids base = conv(33, 1000);
    Req warm{plus(base, {3}), 2, 33, 1, false, {}, {}};
    warm.run(s);
    Req a{plus(base, {4, 5}), 200, 33, 2, false, {}, {}}, b{conv(29, 4000), 4, 27, 3, false, {}, {}};
    std::thread other;
    a.on = [&](std::string_view t) {
        if (!t.empty() && !other.joinable()) { m.watch = true; other = std::thread([&] { b.run(s); m.watch = false; }); }
        return true;
    };
    a.run(s);
    if (other.joinable()) other.join();
    check(a.res.cached_tokens == 33 && m.evicted_while_watched && !m.cache.has(base), "the running chat's saved prompt was evicted (and overwritten) during its reply");
    check(a.right() && b.right(), "its reply and the other chat's are still right");
    Req again{plus(base, {4, 5}), 12, 33, 2, false, {}, {}};
    again.run(s);
    check(again.right() && again.res.cached_tokens == 0, "the evicted prompt is read again in full, with the right reply");
    m.cache.refuse = true;
    Req c{conv(31, 6000), 10, 29, 5, true, {}, {}};
    c.run(s);
    check(c.right() && !m.cache.has(Ids(c.ids.begin(), c.ids.begin() + 29)), "a refused insert does not change the reply");
    check(m.bad == 0, "no wrong position, no wrong snapshot, no cache work beside a step");
    s.shutdown();
}

void test_cancel() {
    Fake m({400, 200, 200});
    ie::LanesServe s(m, {});
    const Ids base = conv(33, 1000);
    Req warm{plus(base, {3}), 2, 33, 1, false, {}, {}};
    warm.run(s);
    const size_t before = m.cache.eps.size();
    Req a{plus(base, {4}), 60, 33, 2, false, {}, {}}, b{plus(base, {5}), 60, 33, 3, true, {}, {}};
    int pieces = 0;
    b.on = [&](std::string_view t) { return t.empty() || ++pieces < 3; };
    all({&a, &b}, s);
    check(b.res.finish_reason == "abort" && m.finishes == 0 && m.cache.eps.size() == before, "cancelled in its reply: nothing is saved");
    check(a.right(), "the other chat's reply is right");

    // cancelled while its prompt runs beside a decoding chat: the long prompt goes through the pipe, 5 rows a step
    Req live{plus(base, {6}), 150, 33, 4, false, {}, {}}, gone{conv(150, 6000), 20, 148, 5, true, {}, {}};
    std::thread other;
    std::atomic<int> probes{0};
    gone.on = [&](std::string_view t) { return !t.empty() || ++probes < 3; };
    live.on = [&](std::string_view t) {
        if (!t.empty() && !other.joinable()) other = std::thread([&] { gone.run(s); });
        return true;
    };
    live.run(s);
    if (other.joinable()) other.join();
    const Ids head(gone.ids.begin(), gone.ids.begin() + 10);
    const bool saved = std::any_of(m.cache.eps.begin(), m.cache.eps.end(), [&](const auto& e) { return e.key.size() >= 10 && std::equal(head.begin(), head.end(), e.key.begin()); });
    check(gone.res.finish_reason == "abort" && gone.res.completion_tokens == 0 && !saved, "cancelled in its prompt: nothing of it is saved");
    check(live.right(), "the decoding chat's reply is right");

    Req b2{b.ids, 20, 33, 3, false, {}, {}}, g2{gone.ids, 20, 148, 5, false, {}, {}}, l2{live.ids, 20, 33, 4, false, {}, {}};
    all({&b2, &g2, &l2}, s);
    check(b2.right() && g2.right() && l2.right() && g2.res.cached_tokens == 0, "the cancelled prompts and their lanes give the right replies afterwards");
    check(m.bad == 0, "no wrong position, no wrong snapshot, no cache work beside a step");
    s.shutdown();
}

// A long prompt (`rows` tokens) beside a live chat: the live chat's steps between the prompt's pieces, smallest and largest
struct Beside { bool right = false; uint32_t gaps = 0, lo = 0, hi = 0, pieces = 0; std::string live_end; };
Beside beside(const char* quota, uint32_t rows, uint32_t live_n, int cancel_live_after = -1) {
    Fake m({900, 900});
    ie::LanesServe s(m, ie::dense_lanes_options(quota));
    Req live{conv(12, 1000), live_n, 12, 1, false, {}, {}}, big{conv(rows, 5000), 6, rows, 2, false, {}, {}};
    std::thread other;
    int seen = 0;
    live.on = [&](std::string_view t) {
        if (t.empty()) return true;
        if (!other.joinable()) other = std::thread([&] { big.run(s); });
        return cancel_live_after < 0 || ++seen < cancel_live_after;
    };
    live.run(s);
    if (other.joinable()) other.join();
    Beside b;
    b.live_end = live.res.finish_reason;
    b.right = big.right() && (cancel_live_after >= 0 ? b.live_end == "abort" : live.right()) && m.bad == 0;
    const uint32_t lane = big.res.lane;
    uint32_t steps = 0;
    bool first = true;
    for (const auto& [l, r] : m.events) {
        if (l != lane) { ++steps; continue; }
        if (r == 1) break;   // the prompt is in: its reply's steps (every prompt here is whole pieces of 5)
        ++b.pieces;
        if (!first) { b.lo = b.gaps ? std::min(b.lo, steps) : steps; b.hi = std::max(b.hi, steps); ++b.gaps; }
        first = false; steps = 0;
    }
    s.shutdown();
    return b;
}
std::string show(const Beside& b) {
    return std::to_string(b.lo) + "-" + std::to_string(b.hi) + " steps over " + std::to_string(b.gaps) + " gaps";
}

void test_quota() {
    const auto o = ie::dense_lanes_options(nullptr);
    check(o.decode_quota == 32 && o.short_rows == 0 && !o.short_first && o.mix_chunk == 0 && !o.recut, "options: quota 32, long above two pieces, the pieces' cuts unchanged");
    check(ie::dense_lanes_options("0").decode_quota == 0 && ie::dense_lanes_options("-3").decode_quota == 0 && ie::dense_lanes_options("x").decode_quota == 0 &&
          ie::dense_lanes_options("").decode_quota == 32 && ie::dense_lanes_options("8").decode_quota == 8, "options: IE_DENSE_DECODE_QUOTA");
    const Beside off = beside("0", 60, 300), on = beside("8", 60, 300), dflt = beside(nullptr, 60, 600);
    check(off.right && off.gaps >= 8 && off.hi <= 3, "no quota (the control): the live chat gets few steps between pieces: " + show(off));
    check(on.right && on.gaps == off.gaps && on.pieces == off.pieces && on.lo >= 8 && on.hi <= 12, "quota 8: it gets at least 8 between all pieces, same pieces: " + show(on));
    check(dflt.right && dflt.gaps == off.gaps && dflt.lo >= 32, "the default: at least 32: " + show(dflt));
    const Beside sh = beside("8", 10, 100);
    check(sh.right && sh.gaps == 1 && sh.hi <= 3, "a prompt of two pieces is not held: " + show(sh));
    const Beside ends = beside("8", 200, 40), gone = beside("8", 200, 600, 25);
    check(ends.right && ends.pieces == 40 && ends.lo == 0, "the live chat ends first: the held prompt goes on and is right (" + show(ends) + ")");
    check(gone.right && gone.pieces == 40 && gone.lo == 0, "the live chat is cancelled: the held prompt goes on and is right (" + show(gone) + ")");
}
}  // namespace

int main() {
    test_rules();
    test_shared();
    test_evict();
    test_cancel();
    test_quota();
    std::printf("dense_lanes_cache_test: %s\n", g_fail ? "FAILED" : "PASS");
    return g_fail ? 1 : 0;
}
