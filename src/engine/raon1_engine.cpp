// SPDX-License-Identifier: Apache-2.0
// src/engine/raon1_engine.cpp -- Raon-1 mini (GGUF general.architecture "raon1") in the engine: load, the chat template,
// generate, parse. Text only. The runtime is Raon1Gpu (one card, include/ie/raon1_gpu.hpp); the tokenizer is the GGUF's
// ("raon": NFC + its split); the template is rendered natively (raon1_render_chat follows the GGUF's block for block);
// tool calls are Qwen's XML form, parsed by parse_chatml_xml_tool_calls.
//
// Prefix reuse: 18 of the 25 layers are recurrent, and v0 keeps no snapshot: a request whose prompt extends the tokens
// the model has read continues from there, any other request starts over.
#include "ie/raon1_engine.hpp"

#include "ie/deepseek41_generate.hpp"   // Ds41Generator::sample (the host sampler the other own-runtime models use)
#include "nlohmann/json.hpp"

#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <deque>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ie {

namespace {
using ojson = nlohmann::ordered_json;

size_t utf8_complete(std::string_view s) {
    if (s.empty()) return 0;
    size_t i = s.size(), cont = 0;
    while (i > 0 && cont < 3 && (uint8_t(s[i - 1]) & 0xC0u) == 0x80u) { --i; ++cont; }
    if (i == 0) return 0;
    const uint8_t lead = uint8_t(s[i - 1]);
    const size_t need = (lead & 0x80u) == 0 ? 1 : (lead & 0xE0u) == 0xC0u ? 2 : (lead & 0xF0u) == 0xE0u ? 3 : (lead & 0xF8u) == 0xF0u ? 4 : 1;
    return (cont + 1 >= need) ? i - 1 + need : i - 1;
}

// Jinja's `tojson` in transformers (json.dumps, ensure_ascii=False, separators ", " and ": ").
std::string py_dumps(const ojson& j) {
    if (j.is_object()) {
        std::string o = "{"; bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) { if (!first) o += ", "; first = false; o += ojson(it.key()).dump(-1, ' ', false) + ": " + py_dumps(it.value()); }
        return o + "}";
    }
    if (j.is_array()) {
        std::string o = "["; bool first = true;
        for (const auto& v : j) { if (!first) o += ", "; first = false; o += py_dumps(v); }
        return o + "]";
    }
    return j.dump(-1, ' ', false);
}

// Python's str.strip() / lstrip('\n') / strip('\n') on the template's strings.
std::string_view trim(std::string_view s) {
    auto ws = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v'; };
    while (!s.empty() && ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && ws(s.back())) s.remove_suffix(1);
    return s;
}
std::string_view lstrip_nl(std::string_view s) { while (!s.empty() && s.front() == '\n') s.remove_prefix(1); return s; }
std::string_view strip_nl(std::string_view s) { s = lstrip_nl(s); while (!s.empty() && s.back() == '\n') s.remove_suffix(1); return s; }

constexpr std::string_view kToolsHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr std::string_view kToolsTail =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

// Continue the live sequence or start over, read the prompt, sample. r.text is the raw completion.
GenerateResult raon1_run(Raon1Bundle& b, const std::vector<int32_t>& ids, float alpha, const SamplingParams& sp, const TokenCallback& on_token) {
    GenerateResult r;
    const uint32_t cap = b.ctx, n = uint32_t(ids.size());
    r.prompt_tokens = n;
    if (ids.empty()) { r.finish_reason = "error: empty prompt"; return r; }
    if (n >= cap) { r.finish_reason = "context_length_exceeded"; return r; }
    const uint32_t room = cap - n;
    const uint32_t max_new = sp.max_tokens == 0 ? room : std::min(sp.max_tokens, room);
    // the lane: the one whose tokens are the longest strict prefix of this prompt, else the least recently used one
    uint32_t lane = 0;
    {
        size_t best = 0;
        bool found = false;
        for (uint32_t i = 0; i < b.lives.size(); ++i) {
            const auto& lv = b.lives[i];
            if (b.reuse && !lv.empty() && lv.size() < n && lv.size() > best && std::equal(lv.begin(), lv.end(), ids.begin())) { lane = i; best = lv.size(); found = true; }
        }
        if (!found) for (uint32_t i = 1; i < b.used.size(); ++i) if (b.used[i] < b.used[lane]) lane = i;
    }
    b.model.select_lane(lane);
    b.used[lane] = ++b.clock;
    auto& live = b.lives[lane];
    auto fail = [&](const std::string& what) { live.clear(); b.model.reset(); r.finish_reason = "error: raon1 " + what; return r; };

    const auto t_pf = std::chrono::steady_clock::now();
    uint32_t start = 0;
    if (b.reuse && !live.empty() && live.size() < n && live.size() == b.model.pos() &&
        std::equal(live.begin(), live.end(), ids.begin())) { start = uint32_t(live.size()); r.cache_source = "live"; }
    else { b.model.reset(); live.clear(); r.cache_source = "none"; }
    r.cached_tokens = start;

    std::vector<float> logits;
    constexpr uint32_t kPiece = 256;   // tokens per call (the MLA score scratch is piece x heads x ctx floats; the liveness probe runs between pieces)
    for (uint32_t at = start; at < n;) {
        const uint32_t m = std::min(kPiece, n - at);
        if (auto e = b.model.forward(ids.data() + at, m, alpha, at + m == n ? &logits : nullptr); !e.empty()) return fail("prefill: " + e);
        live.insert(live.end(), ids.begin() + at, ids.begin() + at + m);
        at += m;
        if (at < n && on_token && !on_token(std::string_view{})) { r.finish_reason = "abort"; return r; }
    }
    r.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf).count();

    Ds41SampleParams p; p.temperature = sp.temperature; p.top_k = sp.top_k; p.top_p = sp.top_p; p.min_p = sp.min_p;
    p.repeat_penalty = sp.repeat_penalty; p.repeat_window = sp.repeat_window;
    p.seed = sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rng = p.seed;
    std::vector<int32_t> recent(ids.end() - std::min<size_t>(ids.size(), 512), ids.end());
    std::string pending;
    const auto t_dec = std::chrono::steady_clock::now();
    r.finish_reason = "length";
    auto finite = [&]() { for (float v : logits) if (!std::isfinite(v)) return false; return true; };
    if (!finite()) return fail("non-finite logits at position " + std::to_string(n - 1));
    int32_t id = Ds41Generator::sample(logits, recent, p, rng);
    for (uint32_t k = 0;;) {
        if (!sp.ignore_eos && std::find(b.eos.begin(), b.eos.end(), id) != b.eos.end()) { r.finish_reason = "stop"; break; }
        ++r.completion_tokens;
        recent.push_back(id);
        if (recent.size() > 512) recent.erase(recent.begin());
        pending += b.tok.decode(std::vector<int32_t>{id});
        if (const size_t done = utf8_complete(pending)) {
            const std::string piece = pending.substr(0, done);
            pending.erase(0, done);
            r.text += piece;
            if (on_token && !on_token(piece)) { r.finish_reason = "abort"; break; }
        }
        if (++k == max_new) break;
        if (auto e = b.model.forward(&id, 1, alpha, &logits); !e.empty()) return fail("decode: " + e);
        live.push_back(id);
        if (!finite()) return fail("non-finite logits at position " + std::to_string(live.size() - 1));
        id = Ds41Generator::sample(logits, recent, p, rng);
    }
    if (!pending.empty()) { r.text += pending; if (on_token) on_token(pending); }
    r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count();
    std::fprintf(stderr, "[raon1] lane %u: prompt %u tokens (%u reused, %s), read %u in %.0f ms (%.1f tok/s); %u new in %.0f ms (%.1f tok/s), %s\n",
                 lane, n, start, r.cache_source.c_str(), n - start, r.prefill_ms, r.prefill_ms > 0 ? (n - start) * 1000.0 / r.prefill_ms : 0.0,
                 r.completion_tokens, r.decode_ms, r.decode_ms > 0 ? r.completion_tokens * 1000.0 / r.decode_ms : 0.0, r.finish_reason.c_str());
    return r;
}
}  // namespace

// ---- request lanes, phase 3: concurrent requests decode together -----------------------------------------------------
// One slot per lane. A request thread takes a free lane (the one whose tokens are the longest prefix of its prompt, else the
// least recently used), reads its prompt one piece at a time under the model lock (decode steps of the others run between the
// pieces), samples its first token, enrolls, then drains the tokens the stepper posts and streams them on its own thread.
// The stepper runs one step at a time for the enrolled slots that share the effort alpha of the longest-waiting one
// (Raon1Gpu::forward_lanes; one slot alone takes the one-token path with its graphs), samples each row with its request's
// parameters and posts the picks.
struct Raon1Sched {
    struct Slot {
        bool used = false, running = false, want_stop = false, finished = false, ignore_eos = false;
        int32_t pending = 0;              // the token to read next (already emitted)
        float alpha = 0;
        Ds41SampleParams p{};
        uint64_t rng = 0, since = 0;      // the sampler state; the step count when it last ran (fairness between alphas)
        uint32_t made = 0, budget = 0;
        std::vector<int32_t> recent;
        std::deque<int32_t> outbox;
        std::string finish_reason;
    };
    Raon1Bundle* b = nullptr;
    std::mutex mu;                        // the model and the slots
    std::condition_variable cv;
    std::vector<Slot> slots;
    std::thread th;
    bool shutdown = false;
    uint64_t steps = 0;
    // Turns: std::mutex is not fair, and the stepper locks again right after each step, so a request's admission and prompt
    // pieces waited until every lane had finished (measured: one request decoded alone for 127 steps, then the rest joined).
    // A request section counts itself in `waiting` until it holds the lock; the stepper, seeing one waiting, lets one section
    // through (`passes` moves) before its next step: prompt pieces and decode steps take turns. A section stops counting as
    // soon as it holds the lock (before any wait for a free slot), so the stepper never waits on a thread that waits on it.
    std::atomic<int> waiting{0};
    uint64_t passes = 0;
    // The readers' side: a slot's outbox / finished / finish_reason and `shutdown` are written holding mu and then omu (that
    // order), and the request threads wait for their tokens on ocv holding only omu -- so a reader no longer needs mu (which
    // the stepper holds through each step) and tokens reach the client every step, not in bursts.
    std::mutex omu;
    std::condition_variable ocv;
    struct Turn {
        Raon1Sched& S;
        std::unique_lock<std::mutex> lk;
        explicit Turn(Raon1Sched& s) : S(s), lk((++s.waiting, s.mu)) { --S.waiting; S.cv.notify_all(); }   // the stepper re-checks `waiting`
        ~Turn() { ++S.passes; lk.unlock(); S.cv.notify_all(); }
    };
    ~Raon1Sched() {
        { std::lock_guard<std::mutex> lk(mu); std::lock_guard<std::mutex> lo(omu); shutdown = true; }
        cv.notify_all(); ocv.notify_all();
        if (th.joinable()) th.join();
    }
    // IE_RAON_STEP_TIMES=1: per batch size, the step's time, the host sampling time and the gap since the previous step (prompts
    // read between steps), printed when the stepper goes idle.
    struct Times { uint64_t n = 0; double fwd = 0, smp = 0, gap = 0; };
    void loop() {
        std::vector<float> lg, row;
        static const bool times_on = [] { const char* v = std::getenv("IE_RAON_STEP_TIMES"); return v && *v == '1'; }();
        using clk = std::chrono::steady_clock;
        std::vector<Times> tm(17);
        clk::time_point last_end{};
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            if (times_on) {
                bool busy = false;
                for (const auto& s : slots) busy = busy || (s.running && !s.finished);
                if (!busy) {
                    for (size_t k = 1; k < tm.size(); ++k)
                        if (tm[k].n) std::fprintf(stderr, "[raon1] steps of %zu row(s): %llu, step %.2f ms, sampling %.2f ms, gap before %.2f ms (avg)\n", k,
                                                  (unsigned long long)tm[k].n, tm[k].fwd / tm[k].n, tm[k].smp / tm[k].n, tm[k].gap / tm[k].n);
                    tm.assign(17, Times{}); last_end = {};
                }
            }
            cv.wait(lk, [&] {
                if (shutdown) return true;
                for (const auto& s : slots) if (s.running && !s.finished) return true;
                return false;
            });
            if (shutdown) return;
            static const bool turns_on = [] { const char* v = std::getenv("IE_RAON_SCHED_TURNS"); return !(v && *v == '0'); }();
            if (turns_on && waiting.load() > 0) {   // a request section is waiting for the lock: one goes first (IE_RAON_SCHED_TURNS=0: off)
                const uint64_t p0 = passes;
                cv.wait(lk, [&] { return passes != p0 || waiting.load() == 0 || shutdown; });
                if (shutdown) return;
            }
            int lead = -1;   // the running slot that waited longest sets this step's alpha
            bool stopped = false;
            for (int i = 0; i < int(slots.size()); ++i) {
                auto& s = slots[i];
                if (!s.running || s.finished) continue;
                if (s.want_stop) { { std::lock_guard<std::mutex> lo(omu); s.finished = true; s.finish_reason = "abort"; } stopped = true; continue; }
                if (lead < 0 || s.since < slots[lead].since) lead = i;
            }
            if (stopped) ocv.notify_all();
            if (lead < 0) { lk.unlock(); cv.notify_all(); continue; }
            const float alpha = slots[lead].alpha;
            std::vector<int32_t> ids;
            std::vector<uint32_t> lanes;
            for (uint32_t i = 0; i < slots.size() && lanes.size() < 16; ++i) {
                auto& s = slots[i];
                if (s.running && !s.finished && s.alpha == alpha) { ids.push_back(s.pending); lanes.push_back(i); }
            }
            const uint32_t B = uint32_t(lanes.size());
            std::string e;
            const auto t0 = clk::now();
            if (B == 1) { b->model.select_lane(lanes[0]); e = b->model.forward(&ids[0], 1, alpha, &lg); }
            else e = b->model.forward_lanes(ids.data(), lanes.data(), B, alpha, &lg);
            ++steps;
            const auto t1 = clk::now();
            const size_t V = b->cfg.vocab;
            std::unique_lock<std::mutex> lo(omu);
            for (uint32_t r = 0; r < B; ++r) {
                auto& s = slots[lanes[r]];
                s.since = steps;
                if (!e.empty()) { s.finished = true; s.finish_reason = "error: raon1 decode: " + e; b->lives[lanes[r]].clear(); continue; }
                b->lives[lanes[r]].push_back(s.pending);
                row.assign(lg.begin() + size_t(r) * V, lg.begin() + size_t(r + 1) * V);
                bool fin = true;
                for (float v : row) if (!std::isfinite(v)) { fin = false; break; }
                if (!fin) { s.finished = true; s.finish_reason = "error: raon1 non-finite logits"; continue; }
                const int32_t id = Ds41Generator::sample(row, s.recent, s.p, s.rng);
                if (!s.ignore_eos && std::find(b->eos.begin(), b->eos.end(), id) != b->eos.end()) { s.finished = true; s.finish_reason = "stop"; continue; }
                s.recent.push_back(id);
                if (s.recent.size() > 512) s.recent.erase(s.recent.begin());
                s.outbox.push_back(id);
                if (++s.made >= s.budget) { s.finished = true; s.finish_reason = "length"; continue; }
                s.pending = id;
            }
            lo.unlock();
            ocv.notify_all();
            if (times_on) {
                const auto t2 = clk::now();
                auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
                auto& w = tm[B];
                ++w.n; w.fwd += ms(t1 - t0); w.smp += ms(t2 - t1); if (last_end != clk::time_point{}) w.gap += ms(t0 - last_end);
                last_end = t2;
            }
            lk.unlock();
            cv.notify_all();
        }
    }
};

namespace {
GenerateResult raon1_run_lanes(Raon1Bundle& b, const std::vector<int32_t>& ids, float alpha, const SamplingParams& sp, const TokenCallback& on_token) {
    GenerateResult r;
    Raon1Sched& S = *b.sched;
    const uint32_t cap = b.ctx, n = uint32_t(ids.size());
    r.prompt_tokens = n;
    if (ids.empty()) { r.finish_reason = "error: empty prompt"; return r; }
    if (n >= cap) { r.finish_reason = "context_length_exceeded"; return r; }
    const uint32_t room = cap - n;
    const uint32_t max_new = sp.max_tokens == 0 ? room : std::min(sp.max_tokens, room);
    uint32_t lane = 0, start = 0;
    {   // a free lane: the longest prefix of this prompt, else the least recently used
        Raon1Sched::Turn turn(S);
        auto& lk = turn.lk;
        S.cv.wait(lk, [&] { for (const auto& s : S.slots) if (!s.used) return true; return S.shutdown; });
        if (S.shutdown) { r.finish_reason = "abort"; return r; }
        int best = -1; size_t bl = 0; int lru = -1;
        for (uint32_t i = 0; i < S.slots.size(); ++i) {
            if (S.slots[i].used) continue;
            const auto& lv = b.lives[i];
            if (b.reuse && !lv.empty() && lv.size() < n && lv.size() > bl && std::equal(lv.begin(), lv.end(), ids.begin())) { best = int(i); bl = lv.size(); }
            if (lru < 0 || b.used[i] < b.used[uint32_t(lru)]) lru = int(i);
        }
        lane = uint32_t(best >= 0 ? best : lru);
        S.slots[lane] = Raon1Sched::Slot{};
        S.slots[lane].used = true;
        b.used[lane] = ++b.clock;
        b.model.select_lane(lane);
        auto& live = b.lives[lane];
        if (b.reuse && !live.empty() && live.size() < n && live.size() == b.model.pos() && std::equal(live.begin(), live.end(), ids.begin())) {
            start = uint32_t(live.size()); r.cache_source = "live";
        } else { b.model.reset(); live.clear(); r.cache_source = "none"; }
    }
    auto release = [&] {
        { Raon1Sched::Turn turn(S); S.slots[lane] = Raon1Sched::Slot{}; }   // a turn too: a plain lock waited for the other lanes to finish
    };
    r.cached_tokens = start;
    const auto t_pf = std::chrono::steady_clock::now();
    std::vector<float> logits;
    constexpr uint32_t kPiece = 256;
    for (uint32_t at = start; at < n;) {
        const uint32_t m = std::min(kPiece, n - at);
        std::string e;
        {
            Raon1Sched::Turn turn(S);
            b.model.select_lane(lane);
            e = b.model.forward(ids.data() + at, m, alpha, at + m == n ? &logits : nullptr);
            if (e.empty()) b.lives[lane].insert(b.lives[lane].end(), ids.begin() + at, ids.begin() + at + m);
            else { b.lives[lane].clear(); b.model.reset(); }
        }
        if (!e.empty()) { release(); r.finish_reason = "error: raon1 prefill: " + e; return r; }
        at += m;
        if (at < n && on_token && !on_token(std::string_view{})) { release(); r.finish_reason = "abort"; return r; }
    }
    r.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf).count();
    Ds41SampleParams p; p.temperature = sp.temperature; p.top_k = sp.top_k; p.top_p = sp.top_p; p.min_p = sp.min_p;
    p.repeat_penalty = sp.repeat_penalty; p.repeat_window = sp.repeat_window;
    p.seed = sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rng = p.seed;
    std::vector<int32_t> recent(ids.end() - std::min<size_t>(ids.size(), 512), ids.end());
    for (float v : logits) if (!std::isfinite(v)) { release(); r.finish_reason = "error: raon1 non-finite logits"; return r; }
    const auto t_dec = std::chrono::steady_clock::now();
    std::string pending_text;
    auto emit = [&](int32_t id) -> bool {   // false: the client stopped
        ++r.completion_tokens;
        pending_text += b.tok.decode(std::vector<int32_t>{id});
        if (const size_t done = utf8_complete(pending_text)) {
            const std::string piece = pending_text.substr(0, done);
            pending_text.erase(0, done);
            r.text += piece;
            if (on_token && !on_token(piece)) return false;
        }
        return true;
    };
    int32_t id = Ds41Generator::sample(logits, recent, p, rng);
    r.finish_reason = "length";
    bool go = true;
    if (!sp.ignore_eos && std::find(b.eos.begin(), b.eos.end(), id) != b.eos.end()) { r.finish_reason = "stop"; go = false; }
    else {
        recent.push_back(id);
        if (recent.size() > 512) recent.erase(recent.begin());
        if (!emit(id)) { r.finish_reason = "abort"; go = false; }
        else if (max_new <= 1) go = false;
    }
    // IE_RAON_STEP_TIMES=1: where the time between the prompt and the first batched token goes
    const auto t_go0 = std::chrono::steady_clock::now();
    auto t_go1 = t_go0, t_first = t_go0;
    if (go) {
        {
            Raon1Sched::Turn turn(S);
            t_go1 = std::chrono::steady_clock::now();
            auto& s = S.slots[lane];
            s.pending = id; s.alpha = alpha; s.p = p; s.rng = rng; s.recent = recent; s.made = 1; s.budget = max_new;
            s.since = S.steps; s.running = true;
            s.ignore_eos = sp.ignore_eos;
        }
        S.cv.notify_all();
        for (;;) {
            std::vector<int32_t> got;
            bool fin = false;
            std::string why;
            {
                std::unique_lock<std::mutex> lk(S.omu);
                auto& s = S.slots[lane];
                S.ocv.wait(lk, [&] { return !s.outbox.empty() || s.finished || S.shutdown; });
                if (t_first == t_go0 && !s.outbox.empty()) t_first = std::chrono::steady_clock::now();
                got.assign(s.outbox.begin(), s.outbox.end()); s.outbox.clear();
                fin = s.finished || S.shutdown; why = S.shutdown ? std::string("abort") : s.finish_reason;
            }
            bool stop = false;
            for (int32_t t : got) if (!emit(t)) { stop = true; break; }
            if (stop) {
                { Raon1Sched::Turn turn(S); S.slots[lane].want_stop = true; }
                std::unique_lock<std::mutex> lk(S.omu);
                S.ocv.wait(lk, [&] { return S.slots[lane].finished || S.shutdown; });
                r.finish_reason = "abort";
                break;
            }
            if (fin) { r.finish_reason = why; break; }
        }
    }
    if (!pending_text.empty()) { r.text += pending_text; if (on_token) on_token(pending_text); }
    r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count();
    std::fprintf(stderr, "[raon1] lane %u (stepped together): prompt %u tokens (%u reused, %s), read %u in %.0f ms; %u new in %.0f ms (%.1f tok/s), %s\n",
                 lane, n, start, r.cache_source.c_str(), n - start, r.prefill_ms, r.completion_tokens, r.decode_ms,
                 r.decode_ms > 0 ? r.completion_tokens * 1000.0 / r.decode_ms : 0.0, r.finish_reason.c_str());
    if (const char* v = std::getenv("IE_RAON_STEP_TIMES"); v && *v == '1') {
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "[raon1] lane %u start: first token %.1f ms, waiting to go live %.1f ms, then first batched token %.1f ms\n", lane,
                     ms(t_go0 - t_dec), ms(t_go1 - t_go0), t_first == t_go0 ? -1.0 : ms(t_first - t_go1));
    }
    release();
    return r;
}
}  // namespace

float raon1_effort_alpha(const Raon1Config& c, std::string_view effort) {
    if (c.effort_alpha.empty()) return 0.0f;
    if (effort.empty()) return c.effort_default >= 0 ? c.effort_alpha[size_t(c.effort_default)] : 0.0f;
    for (size_t i = 0; i < c.effort_names.size(); ++i) if (c.effort_names[i] == effort) return c.effort_alpha[i];
    return c.effort_default >= 0 ? c.effort_alpha[size_t(c.effort_default)] : 0.0f;   // unknown: refused before (reasoning_effort_error)
}

std::string raon1_render_chat(std::span<const ChatTurn> turns, std::string_view tools_json, bool thinking, std::string& err,
                              std::vector<std::pair<size_t, size_t>>* content_out) {
    if (turns.empty()) { err = "raon1: no messages"; return {}; }
    ojson tools = ojson::array();
    if (!tools_json.empty()) {
        tools = ojson::parse(tools_json, nullptr, false);
        if (tools.is_discarded() || !tools.is_array()) { err = "raon1: tools must be a JSON array"; return {}; }
    }
    for (const auto& t : turns) if (!t.images.empty()) { err = "Raon-1 mini supports text content only"; return {}; }
    PromptPiece p;
    if (!tools.empty()) {
        p.add_text("<|im_start|>system\n");
        p.add_text(kToolsHead);
        for (const auto& t : tools) { p.add_text("\n"); p.add_content(py_dumps(t)); }
        p.add_text(kToolsTail);
        if (turns[0].role == "system") { const auto c = trim(turns[0].content); if (!c.empty()) { p.add_text("\n\n"); p.add_content(c); } }
        p.add_text("<|im_end|>\n");
    } else if (turns[0].role == "system") {
        p.add_text("<|im_start|>system\n"); p.add_content(trim(turns[0].content)); p.add_text("<|im_end|>\n");
    }
    for (size_t i = 0; i < turns.size(); ++i) {
        const ChatTurn& m = turns[i];
        if (m.role == "system") {
            if (i > 0) { p.add_text("<|im_start|>system\n"); p.add_content(trim(m.content)); p.add_text("<|im_end|>\n"); }
        } else if (m.role == "user") {
            p.add_text("<|im_start|>user\n"); p.add_content(trim(m.content)); p.add_text("<|im_end|>\n");
        } else if (m.role == "assistant") {
            std::string content(trim(m.content_without_tool_calls.value_or(m.content)));
            std::string reasoning;
            if (m.reasoning_content) reasoning = *m.reasoning_content;
            else if (content.rfind("<think>", 0) == 0 && content.find("</think>") != std::string::npos) {
                const size_t e0 = content.find("</think>");
                reasoning = std::string(strip_nl(std::string_view(content).substr(7, e0 - 7)));
                content = std::string(lstrip_nl(std::string_view(content).substr(e0 + 8)));
            }
            p.add_text("<|im_start|>assistant\n");
            if (!trim(reasoning).empty()) { p.add_text("<think>\n"); p.add_content(trim(reasoning)); p.add_text("\n</think>\n\n"); }
            else p.add_text("<think></think>\n\n");
            p.add_content(content);
            if (!m.tool_calls_json.empty()) {
                const ojson calls = ojson::parse(m.tool_calls_json, nullptr, false);
                if (calls.is_discarded() || !calls.is_array()) { err = "raon1: an assistant turn's tool_calls is not a JSON array"; return {}; }
                bool first = true;
                for (const auto& c : calls) {
                    const ojson& f = c.contains("function") ? c["function"] : c;
                    if (!f.contains("name") || !f["name"].is_string()) { err = "raon1: a tool call has no name"; return {}; }
                    p.add_text(first ? (trim(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=") : "\n<tool_call>\n<function=");
                    first = false;
                    p.add_content(f["name"].get_ref<const std::string&>());
                    p.add_text(">\n");
                    ojson args = f.contains("arguments") ? f["arguments"] : ojson::object();
                    if (args.is_string()) { args = ojson::parse(args.get<std::string>(), nullptr, false); if (args.is_discarded()) args = ojson::object(); }
                    if (args.is_object())
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            p.add_text("<parameter="); p.add_content(it.key()); p.add_text(">\n");
                            if (it.value().is_string()) p.add_content(it.value().get_ref<const std::string&>()); else p.add_content(py_dumps(it.value()));
                            p.add_text("\n</parameter>\n");
                        }
                    p.add_text("</function>\n</tool_call>");
                }
            }
            p.add_text("<|im_end|>\n");
        } else if (m.role == "tool") {
            if (i > 0 && turns[i - 1].role != "tool") p.add_text("<|im_start|>user");
            p.add_text("\n<tool_response>\n"); p.add_content(trim(m.content)); p.add_text("\n</tool_response>");
            if (i + 1 == turns.size() || turns[i + 1].role != "tool") p.add_text("<|im_end|>\n");
        } else { err = "raon1: unexpected message role " + m.role; return {}; }
    }
    p.add_text(thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>\n\n");
    if (content_out) *content_out = std::move(p.content);
    return std::move(p.text);
}

std::string Raon1Pipe::load(DeviceAllocator& a0, DeviceAllocator* a1, const GgufReader& g, const Raon1Config& c, uint32_t max_ctx,
                            uint32_t split) {
    if (!a1) return s0_.load(a0, g, c, max_ctx);
    if (split == 0 || split >= c.n_layer) return "raon1: the split layer must be in 1.." + std::to_string(c.n_layer - 1);
    if (auto e = s0_.load(a0, g, c, max_ctx, split, 0); !e.empty()) return "raon1 card 0 (layers 0.." + std::to_string(split - 1) + "): " + e;
    s1_ = std::make_unique<Raon1Gpu>();
    if (auto e = s1_->load(*a1, g, c, max_ctx, c.n_layer - split, split); !e.empty())
        return "raon1 card 1 (layers " + std::to_string(split) + ".." + std::to_string(c.n_layer - 1) + "): " + e;
    return {};
}

uint32_t Raon1Pipe::add_lanes(uint32_t n) {
    uint32_t got = s0_.add_lanes(n);
    if (s1_) got = std::min(got, s1_->add_lanes(got));   // (lanes past the smaller count stay unused on the first card)
    return got;
}

std::string Raon1Pipe::forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits) {
    if (!s1_) return s0_.forward(ids, T, alpha, logits);
    if (auto e = s0_.forward(ids, T, alpha, nullptr, nullptr, nullptr, nullptr, &x_); !e.empty()) return e;
    return s1_->forward(ids, T, alpha, logits, nullptr, nullptr, x_.data(), nullptr);
}

std::string Raon1Pipe::forward_lanes(const int32_t* ids, const uint32_t* lanes, uint32_t B, float alpha, std::vector<float>* logits) {
    if (!s1_) return s0_.forward_lanes(ids, lanes, B, alpha, logits);
    if (auto e = s0_.forward_lanes(ids, lanes, B, alpha, nullptr, nullptr, nullptr, &x_); !e.empty()) return e;
    return s1_->forward_lanes(ids, lanes, B, alpha, logits, nullptr, x_.data(), nullptr);
}

std::string Engine::raon1_load() {
    auto b = std::make_unique<Raon1Bundle>();
    if (auto e = raon1_config_from_gguf(gguf_, b->cfg); !e.empty()) return e;
    if (auto e = raon1_check_tensors(gguf_, b->cfg); !e.empty()) return e;
    const uint32_t want_lanes = opts_.parallel == kLanesAuto ? 1u : std::max(1u, opts_.parallel);
    if (opts_.parallel == kLanesAuto) opts_.parallel = 1;   // (as before; requests take turns, each lane keeps its conversation)
    // a layer split over two cards only when asked for twice: IE_RAON_SPLIT=<first layer on the second card> and --gpus 2
    uint32_t split = 0;
    if (const char* v = std::getenv("IE_RAON_SPLIT"); v && *v) {
        char* end = nullptr;
        const unsigned long s = std::strtoul(v, &end, 10);
        if (*end || s == 0 || s >= b->cfg.n_layer) return "raon1: IE_RAON_SPLIT must be a layer in 1.." + std::to_string(b->cfg.n_layer - 1);
        if (opts_.n_gpus == 2) split = uint32_t(s);
        else std::fprintf(stderr, "[raon1] IE_RAON_SPLIT is ignored without --gpus 2: one card\n");
    } else if (opts_.n_gpus > 1) std::fprintf(stderr, "[raon1] one card (--gpus %u without IE_RAON_SPLIT): the first one is used\n", opts_.n_gpus);
    opts_.n_gpus = split ? 2 : 1;
    if (auto e = b->alloc.init(); !e.empty()) return "raon1: " + e;
    if (split) {
        b->alloc2 = std::make_unique<DeviceAllocator>();
        if (auto e = b->alloc2->init("B70", 1); !e.empty()) return "raon1 second card: " + e;
    }
    if (auto e = b->tok.load_from_gguf(gguf_); !e.empty()) return "raon1 tokenizer: " + e;
    b->ctx = std::min<uint32_t>(opts_.max_ctx ? opts_.max_ctx : 32768u, b->cfg.ctx);
    if (auto e = b->model.load(b->alloc, b->alloc2.get(), gguf_, b->cfg, b->ctx, split); !e.empty()) return e;
    b->reuse = opts_.prompt_cache;
    b->eos = {b->tok.eos_token_id()};
    if (want_lanes > 1) {
        const uint32_t got = b->model.add_lanes(want_lanes);
        b->lives.resize(got); b->used.assign(got, 0);
        std::fprintf(stderr, "[raon1] %u request lane%s (asked %u; each keeps its conversation's state, requests take turns)\n",
                     got, got == 1 ? "" : "s", want_lanes);
    }
    if (split) std::fprintf(stderr, "[raon1] layer split: layers 0..%u on the first card, %u..%u and the head on the second\n",
                            split - 1, split, b->cfg.n_layer - 1);
    std::fprintf(stderr, "[raon1] ready: Raon-1 mini (text only) on %s, %.1f GiB, ctx %u, prompt reuse %s (the live sequence)\n",
                 split ? "two cards" : "one card", double(b->model.device_bytes()) / double(1ull << 30), b->ctx, b->reuse ? "on" : "off");
    arch_ = ModelArch::kRaon1;
    raon1_ = std::move(b);
    if (raon1_->lives.size() > 1) {   // several lanes: concurrent requests decode together (Raon1Sched)
        auto sc = std::make_shared<Raon1Sched>();
        sc->b = raon1_.get();
        sc->slots.resize(raon1_->lives.size());
        raon1_->sched = sc;
        sc->th = std::thread([p = sc.get()] { p->loop(); });
        std::fprintf(stderr, "[raon1] concurrent requests decode together on %zu lanes\n", raon1_->lives.size());
    }
    return {};
}

GenerateResult Engine::raon1_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token) {
    const auto ids = raon1_->tok.encode(prompt, /*allow_special=*/true);
    if (raon1_->sched) return raon1_run_lanes(*raon1_, ids, raon1_effort_alpha(raon1_->cfg, {}), sp, on_token);
    std::lock_guard<std::mutex> lk(raon1_mu_);
    return raon1_run(*raon1_, ids, raon1_effort_alpha(raon1_->cfg, {}), sp, on_token);
}

GenerateResult Engine::raon1_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                  bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort) {
    std::unique_lock<std::mutex> lk(raon1_mu_, std::defer_lock);
    if (!raon1_->sched) lk.lock();   // one lane: one request at a time; lanes: the scheduler orders the model's use
    GenerateResult r;
    std::string err;
    std::vector<std::pair<size_t, size_t>> content;
    const std::string prompt = raon1_render_chat(turns, tools_json, enable_thinking, err, &content);
    if (!err.empty()) { r.finish_reason = "error: " + err; return r; }
    const auto ids = raon1_->tok.encode(prompt, /*allow_special=*/true, content);   // a spelling in the request's text stays text
    r = raon1_->sched ? raon1_run_lanes(*raon1_, ids, raon1_effort_alpha(raon1_->cfg, reasoning_effort), sp, on_token)
                      : raon1_run(*raon1_, ids, raon1_effort_alpha(raon1_->cfg, reasoning_effort), sp, on_token);
    if (r.finish_reason == "stop" || r.finish_reason == "length") {
        // thinking: the prompt opened <think>; the reasoning runs to the model's </think>, the answer follows
        std::string_view text = r.text;
        size_t answer = 0;
        if (enable_thinking) {
            const size_t e0 = text.find("</think>");
            answer = e0 == std::string_view::npos ? std::string_view::npos : e0 + 8;
            r.reasoning_content = std::string(trim(text.substr(0, e0)));
        }
        if (!tools_json.empty() && answer != std::string_view::npos) {
            const auto tc = parse_chatml_xml_tool_calls(text, tools_json, answer);
            r.text = std::string(trim(tc.content.substr(std::min(answer, tc.content.size()))));
            r.tool_calls_json = tc.tool_calls_json.empty() ? "[]" : tc.tool_calls_json;
        } else {
            r.text = answer == std::string_view::npos ? std::string() : std::string(trim(text.substr(answer)));
            r.tool_calls_json = "[]";
        }
        if (r.tool_calls_json != "[]" && r.finish_reason == "stop") r.finish_reason = "tool_calls";
    }
    return r;
}

}  // namespace ie
