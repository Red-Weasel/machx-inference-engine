// tools/raon1_run.cpp -- ie-raon1-run: Raon-1 mini on one device (include/ie/raon1_gpu.hpp), v0.
//
// usage: ie-raon1-run MODEL.gguf (--prompt TEXT | --prompt-file F | --ids 1,2,3) [--gen N] [--effort ALPHA] [--ctx N] [--layers N]
//                     [--out DIR] [--cpu-device]
//   The prompt runs in one call; --gen N greedy tokens follow, one call each. --out DIR writes the prompt call's
//   l_out.f32 [layers][T][hc][hidden], experts.i32 and (all layers) logits.f32: the files ie-raon1-ref writes.
//   --layers N runs the first N layers only (no head). --cpu-device runs on the SYCL CPU device instead of a GPU (a
//   check of the kernels' results, with the GPUs hidden; needs the layers' weights in host memory as "device" memory).
#include "ie/allocator.hpp"
#include "ie/gguf.hpp"
#include "ie/kernel_profiler.hpp"
#include "ie/raon1.hpp"
#include "ie/raon1_gpu.hpp"
#include "ie/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace {
bool write_file(const std::string& path, const void* p, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(p, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: ie-raon1-run MODEL.gguf (--prompt TEXT | --prompt-file F | --ids 1,2,3) [--gen N] [--effort A] [--ctx N] [--layers N] [--out DIR] [--cpu-device] [--warmup] [--ignore-eos] [--stepwise] [--logits-only] [--kprof N] [--kprof-prompt] [--piece N]\n");
        return 2;
    }
    std::string prompt, ids_s, out_dir;
    bool have_prompt = false, cpu = false, warm = false, no_eos = false, stepwise = false, logits_only = false;
    float effort = 0.0f;
    uint32_t gen = 0, ctx = 4096, layers = 0, kprof = 0, piece = 0;
    bool kprof_prompt = false;
    bool lane_check = false;
    bool lanes_batch_check = false;   // two lanes stepped together (forward_lanes) vs each alone
    uint32_t lanes_bench = 0;         // B lanes read the prompt, then 3 warm-up + 64 timed batched greedy steps
    uint32_t split_check = 0;         // --split-check S: the loaded layers again as two stages [0, S) and [S, n); streams must match
    bool split_card = false;          // --split-card: the second stage on the second card (ordinal 1), as ie serve's split
    bool lanes_kprof = false;         // with --lanes-bench: device time per kernel over the 64 steps (IE_QUEUE_PROFILING=1)     // two request lanes interleaved vs one lane straight: the final call's streams bit for bit   // device time per kernel over the prompt (needs IE_QUEUE_PROFILING=1; the prompt's wall time is slower)
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--prompt") { prompt = next(); have_prompt = true; }
        else if (a == "--prompt-file") {   // a long prompt: the file's bytes as they are
            FILE* f = std::fopen(next().c_str(), "rb");
            if (!f) { std::fprintf(stderr, "cannot open the prompt file\n"); return 2; }
            prompt.clear();
            char buf[65536];
            for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) prompt.append(buf, n);
            std::fclose(f);
            have_prompt = true;
        }
        else if (a == "--ids") ids_s = next();
        else if (a == "--ids-file") {   // the same comma-separated list, from a file (long prompts exceed one argument's limit)
            std::ifstream f(next());
            std::stringstream ss; ss << f.rdbuf(); ids_s = ss.str();
            while (!ids_s.empty() && (ids_s.back() == '\n' || ids_s.back() == ' ')) ids_s.pop_back();
        }
        else if (a == "--gen") gen = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--effort") effort = std::strtof(next().c_str(), nullptr);
        else if (a == "--ctx") ctx = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--layers") layers = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--out") out_dir = next();
        else if (a == "--cpu-device") cpu = true;
        else if (a == "--warmup") warm = true;
        else if (a == "--ignore-eos") no_eos = true;
        else if (a == "--stepwise") stepwise = true;
        else if (a == "--logits-only") logits_only = true;
        else if (a == "--piece") piece = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--kprof") kprof = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--kprof-prompt") kprof_prompt = true;
        else if (a == "--lane-check") lane_check = true;
        else if (a == "--lanes-batch-check") lanes_batch_check = true;
        else if (a == "--lanes-bench") lanes_bench = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--lanes-kprof") lanes_kprof = true;
        else if (a == "--split-check") split_check = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--split-card") split_card = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    ie::GgufReader g;
    if (auto e = g.open(argv[1]); !e.empty()) { std::fprintf(stderr, "open: %s\n", e.c_str()); return 1; }
    ie::Raon1Config c;
    if (auto e = ie::raon1_config_from_gguf(g, c); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    if (auto e = ie::raon1_check_tensors(g, c); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    ie::Tokenizer tok;
    if (auto e = tok.load_from_gguf(g); !e.empty()) { std::fprintf(stderr, "tokenizer: %s\n", e.c_str()); return 1; }
    std::vector<int32_t> ids;
    if (have_prompt) ids = tok.encode(prompt, true);
    else for (size_t p = 0; p < ids_s.size();) {
        const size_t q = ids_s.find(',', p);
        ids.push_back(int32_t(std::strtol(ids_s.substr(p, q - p).c_str(), nullptr, 10)));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (ids.empty()) { std::fprintf(stderr, "no tokens\n"); return 2; }

    ie::DeviceAllocator alloc;
    if (cpu) {
        sycl::device d{sycl::cpu_selector_v};
        if (auto e = alloc.init_with(sycl::context(d), d); !e.empty()) { std::fprintf(stderr, "device: %s\n", e.c_str()); return 1; }
    } else if (auto e = alloc.init(); !e.empty()) { std::fprintf(stderr, "device: %s\n", e.c_str()); return 1; }
    std::printf("device: %s\n", alloc.device().get_info<sycl::info::device::name>().c_str());
    std::fflush(stdout);

    ie::Raon1Gpu m;
    double t0 = now_s();
    if (auto e = m.load(alloc, g, c, ctx, layers); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    std::printf("loaded in %.1f s, %.2f GiB on the device\n", now_s() - t0, double(m.device_bytes()) / double(1ull << 30));
    std::printf("tokens (%zu):", ids.size());
    for (auto id : ids) std::printf(" %d", id);
    std::printf("\n");
    std::fflush(stdout);

    if (split_check) {   // the same layers as two stages on this device: prompt, one-token steps and a 2-lane step, bit for bit
        const uint32_t n = m.layer_count(), S = split_check;
        if (S >= n) { std::fprintf(stderr, "split-check: S must be below the %u loaded layers\n", n); return 2; }
        ie::DeviceAllocator alloc2;   // (declared before the stages: it outlives them)
        if (split_card) {
            if (auto e = alloc2.init("B70", 1); !e.empty()) { std::fprintf(stderr, "second card: %s\n", e.c_str()); return 1; }
            std::printf("split-check: stage 1 on the second card\n");
        }
        ie::Raon1Gpu b0, b1;
        if (auto e = b0.load(alloc, g, c, ctx, S, 0); !e.empty()) { std::fprintf(stderr, "stage 0: %s\n", e.c_str()); return 1; }
        if (auto e = b1.load(split_card ? alloc2 : alloc, g, c, ctx, n - S, S); !e.empty()) { std::fprintf(stderr, "stage 1: %s\n", e.c_str()); return 1; }
        const bool head = n == c.n_layer;
        int bad = 0;
        auto cmp = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
            size_t d = 0;
            if (a.size() != b.size()) d = std::max(a.size(), b.size());
            else for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
            std::printf("split-check: %-28s %zu values, differing %zu\n", what, a.size(), d);
            bad += d != 0 || a.empty();
        };
        std::vector<float> xa, x0, xb, la, lb;
        auto step = [&](const char* what, const int32_t* tk, uint32_t T) -> bool {
            std::string e = m.forward(tk, T, effort, head ? &la : nullptr, nullptr, nullptr, nullptr, &xa);
            if (e.empty()) e = b0.forward(tk, T, effort, nullptr, nullptr, nullptr, nullptr, &x0);
            if (e.empty()) e = b1.forward(tk, T, effort, head ? &lb : nullptr, nullptr, nullptr, x0.data(), &xb);
            if (!e.empty()) { std::fprintf(stderr, "split-check %s: %s\n", what, e.c_str()); return false; }
            cmp(what, xa, xb);
            if (head) cmp("  logits", la, lb);
            return true;
        };
        // the CPU device has no matrix hardware for the multi-token kernels: there the prompt goes one token a call
        auto prompt = [&](const char* what) -> bool {
            if (!cpu) return step(what, ids.data(), uint32_t(ids.size()));
            for (size_t t = 0; t < ids.size(); ++t) if (!step(what, &ids[t], 1)) return false;
            return true;
        };
        if (!prompt("prompt streams")) return 1;
        for (int i = 0; i < 3; ++i) {
            const int32_t tk = ids[size_t(i) % ids.size()];
            if (!step("one-token step streams", &tk, 1)) return 1;
        }
        // lanes: lane 1 reads the prompt on all three, then one batched step over lanes {0, 1}
        for (ie::Raon1Gpu* x : {&m, &b0, &b1}) if (x->add_lanes(2) < 2) { std::fprintf(stderr, "split-check: no room for 2 lanes\n"); return 1; }
        for (ie::Raon1Gpu* x : {&m, &b0, &b1}) x->select_lane(1);
        if (!prompt("lane 1 prompt streams")) return 1;
        for (ie::Raon1Gpu* x : {&m, &b0, &b1}) x->select_lane(0);
        {
            const int32_t tk2[2] = {ids[0], ids.back()};
            const uint32_t ln2[2] = {0, 1};
            std::string e = m.forward_lanes(tk2, ln2, 2, effort, head ? &la : nullptr, nullptr, nullptr, &xa);
            if (e.empty()) e = b0.forward_lanes(tk2, ln2, 2, effort, nullptr, nullptr, nullptr, &x0);
            if (e.empty()) e = b1.forward_lanes(tk2, ln2, 2, effort, head ? &lb : nullptr, nullptr, x0.data(), &xb);
            if (!e.empty()) { std::fprintf(stderr, "split-check lanes: %s\n", e.c_str()); return 1; }
            cmp("2-lane step streams", xa, xb);
            if (head) cmp("  logits", la, lb);
        }
        std::printf(bad ? "split-check: FAIL (%d)\n" : "split-check: PASS\n", bad);
        return bad ? 1 : 0;
    }

    if (lanes_bench) {
        const uint32_t Bn = lanes_bench;
        if (m.add_lanes(Bn) < Bn) { std::fprintf(stderr, "lanes-bench: only %u lanes fit\n", m.lane_count()); return 1; }
        std::vector<int32_t> next(Bn);
        std::vector<uint32_t> ln(Bn);
        std::vector<float> lg;
        for (uint32_t b = 0; b < Bn; ++b) {   // every lane reads the prompt (in pieces of 256)
            m.select_lane(b); m.reset(); ln[b] = b;
            for (size_t at = 0; at < ids.size(); at += 256) {
                const uint32_t m2 = uint32_t(std::min<size_t>(256, ids.size() - at));
                if (auto e = m.forward(ids.data() + at, m2, effort, at + m2 == ids.size() ? &lg : nullptr); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
            }
            next[b] = int32_t(std::max_element(lg.begin(), lg.end()) - lg.begin()) ;
            if (b > 0) next[b] = int32_t((uint32_t(next[b]) + b * 7919u) % c.vocab);   // different continuations per lane
        }
        m.select_lane(0);
        double t0b = 0;
        std::string first;
        ie::KernelProfiler lprof;
        for (int s2 = 0; s2 < 3 + 64; ++s2) {
            if (s2 == 3) { t0b = now_s(); if (lanes_kprof) { ie::g_profiler = &lprof; lprof.begin_step(); } }
            if (auto e = m.forward_lanes(next.data(), ln.data(), Bn, effort, &lg); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
            for (uint32_t b = 0; b < Bn; ++b) {
                const float* row = lg.data() + size_t(b) * c.vocab;
                next[b] = int32_t(std::max_element(row, row + c.vocab) - row);
                if (b == 0) first += tok.decode(std::vector<int32_t>{next[0]});
            }
        }
        const double sec = now_s() - t0b;
        if (lanes_kprof) {
            auto st = lprof.harvest();
            ie::g_profiler = nullptr;
            std::sort(st.begin(), st.end(), [](const auto& a2, const auto& b2) { return a2.total_ns > b2.total_ns; });
            double dev = 0; uint64_t calls = 0;
            for (const auto& x : st) { dev += x.total_ms(); calls += x.calls; }
            std::printf("lanes-kprof: %u lanes, 64 steps: wall %.2f ms a step, device busy %.2f ms a step, %.0f kernels a step\n", Bn, sec / 64 * 1e3, dev / 64, double(calls) / 64);
            for (size_t i = 0; i < st.size(); ++i)
                std::printf("  %-28s %8.1f %10.3f %10.1f %7.1f%%\n", st[i].name.c_str(), double(st[i].calls) / 64, st[i].total_ms() / 64, st[i].avg_ms() * 1e3, 100.0 * st[i].total_ms() / dev);
        }
        std::printf("lanes-bench: %u lanes x 64 steps at ~%zu tokens: %.1f tok/s in all, %.1f tok/s a lane (%.2f ms a step)\n",
                    Bn, ids.size(), 64.0 * Bn / sec, 64.0 / sec, sec / 64 * 1e3);
        std::printf("lanes-bench: lane 0 continues: %s\n", first.substr(0, 160).c_str());
        return 0;
    }
    if (lanes_batch_check) {
        // A = the prompt, B = it reversed, h = half. Alone: lane 0 reads A[0..h] one at a time (outputs of A[h]), then A[h+1];
        // the same for B. Together: lane 0 reads A[0..h-1], lane 1 B[0..h-1], then two batched steps {A[h], B[h]} and
        // {A[h+1], B[h+1]}. Compares each row's outputs (logits with the head, else the last layer's streams: IE_RAON_FUSED_DUMP=1).
        const size_t T = ids.size(), h = T / 2;
        if (T < 4) { std::fprintf(stderr, "lanes-batch-check: need 4+ tokens\n"); return 1; }
        const std::vector<int32_t> B(ids.rbegin(), ids.rend());
        auto run1 = [&](const std::vector<int32_t>& v, size_t from, size_t to, bool out, std::vector<float>& lg, std::vector<float>& lo) -> std::string {
            for (size_t t = from; t < to; ++t) {
                const bool fin = out && t + 1 == to;
                if (auto e = m.forward(&v[t], 1, effort, fin ? &lg : nullptr, fin ? &lo : nullptr); !e.empty()) return e;
            }
            return {};
        };
        std::vector<float> rA[2][2], rB[2][2], tg, to, bg[2], bo[2];   // [step][logits | streams]
        auto die = [](const std::string& e) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; };
        if (auto e = run1(ids, 0, h + 1, true, rA[0][0], rA[0][1]); !e.empty()) return die(e);
        if (auto e = run1(ids, h + 1, h + 2, true, rA[1][0], rA[1][1]); !e.empty()) return die(e);
        m.reset();
        if (auto e = run1(B, 0, h + 1, true, rB[0][0], rB[0][1]); !e.empty()) return die(e);
        if (auto e = run1(B, h + 1, h + 2, true, rB[1][0], rB[1][1]); !e.empty()) return die(e);
        m.reset();
        if (m.add_lanes(2) < 2) { std::fprintf(stderr, "lanes-batch-check: only one lane fits\n"); return 1; }
        if (auto e = run1(ids, 0, h, false, tg, to); !e.empty()) return die(e);
        m.select_lane(1); m.reset();
        if (auto e = run1(B, 0, h, false, tg, to); !e.empty()) return die(e);
        m.select_lane(0);
        const uint32_t ln[2] = {0, 1};
        bool ok = true;
        for (int st = 0; st < 2; ++st) {
            const int32_t two[2] = {ids[h + st], B[h + st]};
            if (auto e = m.forward_lanes(two, ln, 2, effort, &bg[st], &bo[st]); !e.empty()) return die(e);
            for (int row = 0; row < 2; ++row) {
                const auto& ref = row == 0 ? rA[st] : rB[st];
                // logits: [2][vocab]; streams: [n_run][2][hc][H] vs [n_run][1][hc][H] -- the last layer's slot
                const size_t V = ref[0].size(), per = ref[1].size() / std::max<size_t>(1, (ref[1].empty() ? 1 : 1));
                double num = 0, den = 0; size_t diff = 0, nval = 0;
                if (V) {
                    for (size_t i = 0; i < V; ++i) { const double d = double(bg[st][row * V + i]) - ref[0][i]; num += d * d; den += double(ref[0][i]) * ref[0][i]; diff += bg[st][row * V + i] != ref[0][i]; }
                    nval = V;
                    // what a reader sees: the same top token? KL(alone || batched) of the softmax
                    const float* gb = bg[st].data() + row * V; const float* rf = ref[0].data();
                    size_t ar = 0, ab = 0; double mr = rf[0], mb = gb[0];
                    for (size_t i = 1; i < V; ++i) { if (rf[i] > mr) { mr = rf[i]; ar = i; } if (gb[i] > mb) { mb = gb[i]; ab = i; } }
                    double zr = 0, zb = 0;
                    for (size_t i = 0; i < V; ++i) { zr += std::exp(rf[i] - mr); zb += std::exp(gb[i] - mb); }
                    double kl = 0;
                    for (size_t i = 0; i < V; ++i) {
                        const double lr = rf[i] - mr - std::log(zr), lb = gb[i] - mb - std::log(zb);
                        kl += std::exp(lr) * (lr - lb);
                    }
                    std::printf("lanes-batch-check: step %d row %d: top-1 %s (%zu / %zu), KL %.2e, p(top) %.3f / %.3f\n", st, row,
                                ar == ab ? "same" : "DIFFERENT", ar, ab, kl, 1.0 / zr, 1.0 / zb);
                } else {
                    const size_t L = layers ? layers : c.n_layer, unit = ref[1].size() / L;   // one row's [hc][H]
                    const float* rr = ref[1].data() + (L - 1) * unit;
                    const float* gg = bo[st].data() + ((L - 1) * 2 + row) * unit;
                    for (size_t i = 0; i < unit; ++i) { const double d = double(gg[i]) - rr[i]; num += d * d; den += double(rr[i]) * rr[i]; diff += gg[i] != rr[i]; }
                    nval = unit;
                }
                (void)per;
                const double rel = den > 0 ? std::sqrt(num / den) : 0;
                std::printf("lanes-batch-check: step %d row %d (%s): %zu of %zu differ, rel %.2e\n", st, row, row ? "B" : "A", diff, nval, rel);
                ok = ok && rel < 5e-2 && std::isfinite(rel);
            }
        }
        std::printf("lanes-batch-check: %s\n", ok ? "OK" : "FAILED");
        return ok ? 0 : 1;
    }
    if (lane_check) {
        // A = the prompt, B = the prompt reversed. Straight: A one token at a time on lane 0. Interleaved: lane 0 reads A's first
        // half, lane 1 reads B's first half, lane 0 reads the rest of A. The last call's outputs (logits with the head, else the
        // final streams: run with IE_RAON_FUSED_DUMP=1 to keep the fused kernels and graphs) must be equal bit for bit.
        const size_t T = ids.size(), h = T / 2;
        const std::vector<int32_t> B(ids.rbegin(), ids.rend());
        // outputs only from the very last call of a run (asking for per-layer outputs changes that step's path: unfused)
        auto last = [&](const std::vector<int32_t>& v, size_t from, size_t to, std::vector<float>& lg, std::vector<float>& lo, bool out = true) -> std::string {
            for (size_t t = from; t < to; ++t) {
                const bool fin = out && t + 1 == to;
                if (auto e = m.forward(&v[t], 1, effort, fin ? &lg : nullptr, fin ? &lo : nullptr); !e.empty()) return e;
            }
            return {};
        };
        std::vector<float> lg0, lo0, lg1, lo1, tmpg, tmpo;
        if (auto e = last(ids, 0, T, lg0, lo0); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        m.reset();
        const uint32_t got = m.add_lanes(2);
        if (got < 2) { std::fprintf(stderr, "lane-check: only %u lane(s) fit\n", got); return 1; }
        if (auto e = last(ids, 0, h, tmpg, tmpo, false); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        m.select_lane(1); m.reset();
        if (auto e = last(B, 0, h, tmpg, tmpo, false); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        m.select_lane(0);
        if (m.pos() != h) { std::fprintf(stderr, "lane-check: lane 0 at %u, expected %zu\n", m.pos(), h); return 1; }
        if (auto e = last(ids, h, T, lg1, lo1); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        size_t dl = 0, ds = 0;
        for (size_t i = 0; i < std::min(lg0.size(), lg1.size()); ++i) dl += lg0[i] != lg1[i];
        for (size_t i = 0; i < std::min(lo0.size(), lo1.size()); ++i) ds += std::memcmp(&lo0[i], &lo1[i], 4) != 0;
        std::printf("lane-check: %zu tokens (switch at %zu): logits %zu of %zu differ, streams %zu of %zu differ\n", T, h, dl, lg0.size(), ds, lo0.size());
        const bool ok = dl == 0 && ds == 0 && lg0.size() == lg1.size() && lo0.size() == lo1.size() && (lg0.size() + lo0.size()) > 0;
        std::printf("lane-check: %s\n", ok ? "OK (bit for bit)" : "FAILED");
        return ok ? 0 : 1;
    }
    const bool dumps = !out_dir.empty() && !logits_only;   // per-layer dumps (they turn the mHC fusion off)
    std::vector<float> logits, lout;
    std::vector<int32_t> ex;
    if (warm) {   // the kernels' first launch compiles them: a short forward first, then back to position 0
        const std::vector<int32_t> w(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 16));
        if (auto e = m.forward(w.data(), uint32_t(w.size()), effort, nullptr); !e.empty()) { std::fprintf(stderr, "warmup: %s\n", e.c_str()); return 1; }
        if (auto e = m.forward(w.data(), 1, effort, nullptr); !e.empty()) { std::fprintf(stderr, "warmup: %s\n", e.c_str()); return 1; }
        m.reset();
    }
    ie::KernelProfiler pprof;
    if (kprof_prompt) { ie::g_profiler = &pprof; pprof.begin_step(); }
    t0 = now_s();
    if (stepwise) {   // the prompt one token per call (the decode path), the dumps assembled as one call's
        const size_t T = ids.size(), per = size_t(c.hc) * c.hidden;
        const uint32_t L = layers ? std::min(layers, c.n_layer) : c.n_layer;
        if (dumps) { lout.assign(size_t(L) * T * per, 0.0f); ex.assign(size_t(L) * T * c.top_k, -1); }
        std::vector<float> lo1;
        std::vector<int32_t> ex1;
        for (size_t t = 0; t < T; ++t) {
            if (auto e = m.forward(&ids[t], 1, effort, t + 1 == T ? &logits : nullptr, dumps ? &lo1 : nullptr, dumps ? &ex1 : nullptr);
                !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
            if (dumps)
                for (uint32_t l = 0; l < L; ++l) {
                    std::copy_n(lo1.begin() + l * per, per, lout.begin() + (size_t(l) * T + t) * per);
                    std::copy_n(ex1.begin() + size_t(l) * c.top_k, c.top_k, ex.begin() + (size_t(l) * T + t) * c.top_k);
                }
        }
    } else if (piece && piece < ids.size()) {   // the prompt in pieces of `piece` tokens (as the server reads it); no dumps
        for (size_t at = 0; at < ids.size(); at += piece) {
            const uint32_t m2 = uint32_t(std::min<size_t>(piece, ids.size() - at));
            if (auto e = m.forward(ids.data() + at, m2, effort, at + m2 == ids.size() ? &logits : nullptr); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        }
    } else if (auto e = m.forward(ids.data(), uint32_t(ids.size()), effort, &logits, dumps ? &lout : nullptr, dumps ? &ex : nullptr);
        !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    { const double s = now_s() - t0; std::printf("prompt: %.2f s (%.1f tok/s)\n", s, double(ids.size()) / s); }
    if (kprof_prompt) {
        auto st = pprof.harvest();
        ie::g_profiler = nullptr;
        std::sort(st.begin(), st.end(), [](const auto& a, const auto& b) { return a.total_ns > b.total_ns; });
        double dev = 0;
        uint64_t calls = 0;
        for (const auto& x : st) { dev += x.total_ms(); calls += x.calls; }
        std::printf("kprof-prompt: %zu tokens, device busy %.1f ms (%.1f tok/s if nothing else), %llu kernels\n", ids.size(), dev,
                    double(ids.size()) / (dev / 1e3), (unsigned long long)calls);
        std::printf("  %-28s %8s %10s %10s %8s\n", "kernel", "calls", "ms", "us/call", "%");
        for (const auto& x : st)
            std::printf("  %-28s %8u %10.1f %10.1f %7.1f%%\n", x.name.c_str(), unsigned(x.calls), x.total_ms(), x.avg_ms() * 1e3, 100.0 * x.total_ms() / dev);
        std::fflush(stdout);
    }
    if (!out_dir.empty()) {
        bool ok = !dumps || (write_file(out_dir + "/l_out.f32", lout.data(), lout.size() * 4) && write_file(out_dir + "/experts.i32", ex.data(), ex.size() * 4));
        if (!logits.empty()) ok = ok && write_file(out_dir + "/logits.f32", logits.data(), logits.size() * 4);
        if (!ok) { std::fprintf(stderr, "cannot write to %s\n", out_dir.c_str()); return 1; }
    }
    if (logits.empty()) { std::printf("(no head: %u layers)\n", layers); return 0; }
    std::vector<uint32_t> top(c.vocab);
    for (uint32_t i = 0; i < c.vocab; ++i) top[i] = i;
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    std::printf("top 5:");
    for (int kk = 0; kk < 5; ++kk) std::printf(" %u (%.3f)", top[kk], double(logits[top[kk]]));
    std::printf("\n");
    std::string text;
    int32_t next = int32_t(top[0]);
    t0 = now_s();
    uint32_t made = 0;
    for (uint32_t i = 0; i < gen; ++i) {
        text += tok.decode(std::vector<int32_t>{next});
        ++made;
        if (!no_eos && next == int32_t(tok.eos_token_id())) break;
        if (auto e = m.forward(&next, 1, effort, &logits); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (kprof) {   // device time per kernel over kprof decode steps (needs IE_QUEUE_PROFILING=1)
        ie::KernelProfiler prof;
        ie::g_profiler = &prof;
        prof.begin_step();
        int32_t tk = next;
        const double k0 = now_s();
        for (uint32_t i = 0; i < kprof; ++i) {
            if (auto e = m.forward(&tk, 1, effort, &logits); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
            tk = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        const double wall = (now_s() - k0) * 1e3 / kprof;
        auto st = prof.harvest();
        ie::g_profiler = nullptr;
        std::sort(st.begin(), st.end(), [](const auto& a, const auto& b) { return a.total_ns > b.total_ns; });
        double dev = 0;
        uint32_t calls = 0;
        for (const auto& x : st) { dev += x.total_ms(); calls += x.calls; }
        std::printf("kprof: %u decode steps, wall %.2f ms a step, device busy %.2f ms a step, %.0f kernels a step\n", kprof, wall, dev / kprof, double(calls) / kprof);
        std::printf("  %-28s %8s %10s %10s %8s\n", "kernel", "calls/st", "ms/step", "us/call", "%");
        for (const auto& x : st)
            std::printf("  %-28s %8.1f %10.3f %10.1f %7.1f%%\n", x.name.c_str(), double(x.calls) / kprof, x.total_ms() / kprof, x.avg_ms() * 1e3, 100.0 * x.total_ms() / dev);
    }
    if (gen) std::printf("generated %u tokens (%.2f tok/s): %s\n", made, double(made) / (now_s() - t0), text.c_str());
    return 0;
}
