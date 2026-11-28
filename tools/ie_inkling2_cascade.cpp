// ie-inkling2-cascade (2026-11-28): confidence-gated depth for a variable-loop Inkling, as a two-instance cascade.
//
// The same checkpoint is loaded twice: FAST at `--fast-passes` (default 1) on card 0 and FULL at `--full-passes`
// (default 3) on card 1. Every token is first predicted by FAST; when FAST's top probability is at least `--th`, its
// token is emitted and FULL is not asked. Otherwise FULL first reads the tokens it has not seen yet as ONE multi-row
// forward (so its state is exactly the full model's over the emitted text) and its own pick is emitted.
// The run prints, per prompt: plain FULL generation (the reference), then the cascade: speed, the share of tokens
// FAST decided, and where the cascade's text first leaves the reference's.
//
//   ie-inkling2-cascade --model <dir> --prompts <file, one prompt per line, \n escapes> [--generate N] [--th 0.8]
//                       [--fast-passes 1] [--full-passes 3]
//
// Greedy only. A measurement tool: no chat template, no sampling, no images.
#include "ie/inkling2.hpp"
#include "ie/tokenizer.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
// the top token and its softmax probability
std::pair<int32_t, double> top_prob(const std::vector<float>& lg) {
    size_t b = 0; for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[b]) b = i;
    double z = 0; for (float v : lg) z += std::exp(double(v) - double(lg[b]));
    return {int32_t(b), 1.0 / z};
}
std::string unescape(const std::string& s) {
    std::string o; for (size_t i = 0; i < s.size(); ++i) { if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { o += '\n'; ++i; } else o += s[i]; } return o;
}
}

int main(int argc, char** argv) {
    std::string model, prompts; uint32_t n_gen = 250, fast_p = 1, full_p = 3, min_batch = 1; double th = 0.8; bool in_model = false, lossless = false; uint32_t max_pending = 32; uint32_t card = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i]; auto nx = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model = nx(); else if (a == "--prompts") prompts = nx(); else if (a == "--generate") n_gen = uint32_t(std::stoul(nx()));
        else if (a == "--th") th = std::stod(nx()); else if (a == "--min-batch") min_batch = std::max(1u, uint32_t(std::stoul(nx()))); else if (a == "--in-model") in_model = true; else if (a == "--lossless") lossless = true; else if (a == "--card") card = uint32_t(std::stoul(nx())); else if (a == "--max-pending") max_pending = uint32_t(std::stoul(nx())); else if (a == "--fast-passes") fast_p = uint32_t(std::stoul(nx())); else if (a == "--full-passes") full_p = uint32_t(std::stoul(nx()));
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || prompts.empty()) { std::fprintf(stderr, "usage: ie-inkling2-cascade --model <dir> --prompts <file> [--generate N] [--th 0.8] [--fast-passes 1] [--full-passes 3]\n"); return 2; }
    ie::Tokenizer tok;
    if (auto e = tok.load_from_hf_json(model + "/tokenizer.json", model + "/tokenizer_config.json"); !e.empty()) { std::fprintf(stderr, "tokenizer: %s\n", e.c_str()); return 1; }
    std::vector<sycl::device> arcs;
    for (const auto& pl : sycl::platform::get_platforms()) {
        if (pl.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& d : pl.get_devices(sycl::info::device_type::gpu))
            if (d.get_info<sycl::info::device::name>().find("Arc") != std::string::npos) arcs.push_back(d);
    }
    if (in_model) {   // ONE copy on card 0: Inkling2Model::gated_step (pass 1 decides; the later passes are filled in batches)
        if (card >= arcs.size()) { std::fprintf(stderr, "no Arc card %u\n", card); return 1; }
        sycl::queue q(arcs[card], sycl::property::queue::in_order{});
        ie::Inkling2Model M; ie::Inkling2LoadOptions lo; lo.passes = full_p;
        if (auto e = M.load(model, q, lo); !e.empty()) { std::fprintf(stderr, "load: %s\n", e.c_str()); return 1; }
        std::printf("IN-MODEL gated depth: one copy at %u passes on card 0, threshold %.2f, %u tokens per prompt, greedy\n", full_p, th, n_gen);
        ie::Inkling2RunOptions ro; ro.record_routes = false; ie::Inkling2Result r;
        auto fwd = [&](const std::vector<int32_t>& v) { if (auto e = M.forward(v, ro, r); !e.empty()) { std::fprintf(stderr, "forward: %s\n", e.c_str()); std::exit(1); } };
        { const std::vector<int32_t> w = tok.encode("Warm up the kernels with a short sentence.", false); fwd(w); std::vector<float> lg; bool d;
          for (int i = 0; i < 6; ++i) { if (auto e = M.gated_step(w[0], i % 2 ? 2.0 : 0.0, lg, &d); !e.empty()) { std::fprintf(stderr, "gated: %s\n", e.c_str()); return 1; } } M.reset_state(); }
        std::ifstream pf(prompts); std::string line; uint32_t pi = 0; double sr = 0, sg = 0; uint64_t st = 0, sf = 0, ss = 0;
        while (std::getline(pf, line)) {
            if (line.empty()) continue;
            const std::vector<int32_t> ids = tok.encode(unescape(line), false);
            M.reset_state(); fwd(ids);
            std::vector<int32_t> ref; auto t0 = std::chrono::steady_clock::now();
            for (uint32_t k = 0; k < n_gen; ++k) { const int32_t id = top_prob(r.last_logits).first; ref.push_back(id); if (k + 1 < n_gen) fwd({id}); }
            const double ref_ms = ms_since(t0);
            M.reset_state(); fwd(ids);
            std::vector<int32_t> out; std::vector<float> lg = r.last_logits; uint32_t n_fast = 0, n_deep = 0; bool deep = false;
            t0 = std::chrono::steady_clock::now();
            uint32_t n_roll = 0, n_gone = 0;
            if (!lossless) {
            for (uint32_t k = 0; k < n_gen; ++k) {
                const int32_t id = top_prob(lg).first; out.push_back(id);
                if (k + 1 < n_gen) { if (auto e = M.gated_step(id, th, lg, &deep); !e.empty()) { std::fprintf(stderr, "gated: %s\n", e.c_str()); return 1; } (deep ? n_deep : n_fast)++; }
            }
            } else {   // every token is confirmed by a fill before it counts; the last one is confirmed by a forced fill
                size_t confirmed = 0;                                      // out[0 .. confirmed) can no longer change
                while (confirmed < n_gen) {
                    const int32_t id = top_prob(lg).first; out.push_back(id);
                    uint32_t rb = 0; bool chk = false;
                    if (auto e = M.gated_step_verified(id, th, max_pending, out.size() >= n_gen, lg, &rb, &chk); !e.empty()) { std::fprintf(stderr, "gated: %s\n", e.c_str()); return 1; }
                    (chk ? n_deep : n_fast)++;
                    if (rb) { out.resize(out.size() - rb); ++n_roll; n_gone += rb; }
                    if (chk) confirmed = out.size();
                }
                out.resize(n_gen);
            }
            const double g_ms = ms_since(t0);
            uint32_t same = 0; while (same < n_gen && out[same] == ref[same]) ++same;
            ++pi;
            std::printf("prompt %u: reference %.1f tok/s | gated %.1f tok/s (x%.2f): %.1f %% of steps stopped after pass 1, %u fills | identical to the reference for the first %u of %u tokens%s\n",
                        pi, 1000.0 * n_gen / ref_ms, 1000.0 * n_gen / g_ms, ref_ms / g_ms, 100.0 * n_fast / std::max(1u, n_fast + n_deep), n_deep, same, n_gen, same == n_gen ? " (all)" : "");
            if (lossless) std::printf("   lossless: %u roll-backs took back %u tokens\n", n_roll, n_gone);
            if (same < n_gen) {
                const uint32_t a = same > 12 ? same - 12 : 0, b = std::min(n_gen, same + 12);
                std::printf("   reference: ...%s\n   gated    : ...%s\n", tok.decode(std::vector<int32_t>(ref.begin() + a, ref.begin() + b)).c_str(), tok.decode(std::vector<int32_t>(out.begin() + a, out.begin() + b)).c_str());
            }
            sr += ref_ms; sg += g_ms; st += n_gen; sf += n_fast; ss += same;
        }
        if (st) std::printf("ALL: reference %.1f tok/s, gated %.1f tok/s (x%.2f); %.1f %% of steps stopped after pass 1; %.1f %% of the tokens come before the first difference\n",
                            1000.0 * st / sr, 1000.0 * st / sg, sr / sg, 100.0 * sf / st, 100.0 * ss / st);
        return 0;
    }
    if (arcs.size() < 2) { std::fprintf(stderr, "the cascade needs two Arc cards (found %zu)\n", arcs.size()); return 1; }
    sycl::queue qa(arcs[0], sycl::property::queue::in_order{}), qb(arcs[1], sycl::property::queue::in_order{});
    ie::Inkling2Model A, B; std::string ea, eb;
    {
        ie::Inkling2LoadOptions la, lb; la.passes = fast_p; lb.passes = full_p;
        std::thread t([&] { eb = B.load(model, qb, lb); });
        ea = A.load(model, qa, la); t.join();
    }
    if (!ea.empty() || !eb.empty()) { std::fprintf(stderr, "load: %s %s\n", ea.c_str(), eb.c_str()); return 1; }
    std::printf("FAST = %u pass(es) on card 0, FULL = %u passes on card 1, threshold %.2f, %u tokens per prompt, greedy\n", fast_p, full_p, th, n_gen);
    ie::Inkling2RunOptions ro; ro.record_routes = false;
    ie::Inkling2Result ra, rb;
    auto fwd = [&](ie::Inkling2Model& m, const std::vector<int32_t>& v, ie::Inkling2Result& r) { if (auto e = m.forward(v, ro, r); !e.empty()) { std::fprintf(stderr, "forward: %s\n", e.c_str()); std::exit(1); } };

    { const std::vector<int32_t> w = tok.encode("Warm up the kernels with a short sentence.", false); fwd(A, w, ra); fwd(B, w, rb); for (int i = 0; i < 4; ++i) { fwd(A, {w[0]}, ra); fwd(B, {w[0]}, rb); } fwd(B, {w[0], w[1], w[2]}, rb); }
    std::ifstream pf(prompts); std::string line; uint32_t pi = 0;
    double sum_ref_ms = 0, sum_cas_ms = 0; uint64_t sum_tok = 0, sum_fast = 0, sum_same = 0, sum_cmp = 0;
    while (std::getline(pf, line)) {
        if (line.empty()) continue;
        const std::vector<int32_t> ids = tok.encode(unescape(line), false);
        // ---- the reference: FULL alone, one token at a time
        B.reset_state(); fwd(B, ids, rb);
        std::vector<int32_t> ref; ref.reserve(n_gen);
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < n_gen; ++k) { const int32_t id = top_prob(rb.last_logits).first; ref.push_back(id); if (k + 1 < n_gen) fwd(B, {id}, rb); }
        const double ref_ms = ms_since(t0);
        // ---- the cascade: FULL reads the emitted tokens in the BACKGROUND on its own card, as they come
        A.reset_state(); B.reset_state();
        { std::thread t([&] { fwd(B, ids, rb); }); fwd(A, ids, ra); t.join(); }
        std::vector<int32_t> out; out.reserve(n_gen); uint32_t n_fast = 0, n_full = 0; double full_ms = 0;
        std::mutex mu; std::condition_variable cv; size_t done = 0; bool stop = false; uint32_t n_fwd = 0; bool waiting = false;   // FULL has read out[0 .. done)
        std::thread worker([&] {
            for (;;) {
                std::vector<int32_t> take;
                { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return stop || (out.size() > done && (waiting || out.size() - done >= min_batch)); }); if (stop && out.size() <= done) return; take.assign(out.begin() + done, out.end()); }
                ie::Inkling2Result r; fwd(B, take, r);
                { std::lock_guard<std::mutex> lk(mu); rb.last_logits.swap(r.last_logits); done += take.size(); ++n_fwd; }
                cv.notify_all();
            }
        });
        t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < n_gen; ++k) {
            const auto [ia, pa] = top_prob(ra.last_logits);
            int32_t id = ia;
            if (pa >= th) ++n_fast;
            else {
                const auto tf = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> lk(mu); waiting = true; cv.notify_all(); cv.wait(lk, [&] { return done == out.size(); }); waiting = false;   // FULL has read everything emitted
                id = top_prob(rb.last_logits).first; ++n_full; full_ms += ms_since(tf);
            }
            { std::lock_guard<std::mutex> lk(mu); out.push_back(id); }
            cv.notify_all();
            if (k + 1 < n_gen) fwd(A, {id}, ra);
        }
        const double cas_ms = ms_since(t0);
        { std::lock_guard<std::mutex> lk(mu); stop = true; } cv.notify_all(); worker.join();
        uint32_t same = 0; while (same < n_gen && out[same] == ref[same]) ++same;
        ++pi;
        std::printf("prompt %u: reference %.1f tok/s | cascade %.1f tok/s (x%.2f): FAST decided %.1f %% of tokens, FULL asked %u times (%.1f ms wait each; it read the text in %u forwards) | identical to the reference for the first %u of %u tokens%s\n",
                    pi, 1000.0 * n_gen / ref_ms, 1000.0 * n_gen / cas_ms, ref_ms / cas_ms, 100.0 * n_fast / n_gen, n_full, n_full ? full_ms / n_full : 0.0, n_fwd, same, n_gen, same == n_gen ? " (all)" : "");
        if (same < n_gen) {
            const uint32_t a = same > 12 ? same - 12 : 0, b = std::min(n_gen, same + 12);
            std::printf("   reference: ...%s\n   cascade  : ...%s\n", tok.decode(std::vector<int32_t>(ref.begin() + a, ref.begin() + b)).c_str(),
                        tok.decode(std::vector<int32_t>(out.begin() + a, out.begin() + b)).c_str());
        }
        sum_ref_ms += ref_ms; sum_cas_ms += cas_ms; sum_tok += n_gen; sum_fast += n_fast; sum_same += same; sum_cmp += n_gen;
    }
    if (sum_tok)
        std::printf("ALL: reference %.1f tok/s, cascade %.1f tok/s (x%.2f); FAST decided %.1f %% of tokens; %.1f %% of the tokens come before the first difference\n",
                    1000.0 * sum_tok / sum_ref_ms, 1000.0 * sum_tok / sum_cas_ms, sum_ref_ms / sum_cas_ms, 100.0 * sum_fast / sum_tok, 100.0 * sum_same / sum_cmp);
    return 0;
}
