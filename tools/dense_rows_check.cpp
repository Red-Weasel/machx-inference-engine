// tools/dense_rows_check.cpp -- DenseModelTP::forward_rows (several lanes, one shared step) against one forward() a lane,
// bit for bit, on one card. Loads the model as `ie serve` does with IE_DENSE_LANES=1 (load, ensure_workspace, init_lanes).
// Each lane reads its own prompt (different lengths, 256-token chunks). single = each lane's steps alone (greedy). Then, for
// every group size 2..N, the lanes are read again and the SAME tokens go through forward_rows (lanes in reverse order); every
// row's logits must equal single's bits. single2 repeats single as the control. --count (with IE_QUEUE_PROFILING=1) also prints
// the kernel launches of one single step and one shared step. Random token ids: this checks equality, not answer quality.
// usage: ie-dense-rows-check --gguf F [--lanes 4] [--prompt 300] [--steps 16] [--ctx 2048] [--count]
#include "ie/allocator.hpp"
#include "ie/dense_tp.hpp"
#include "ie/gguf.hpp"
#include "ie/kernel_profiler.hpp"
#include "ie/model_config.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Logits = std::vector<sycl::half>;
constexpr uint32_t CHUNK = 256;

void need(const std::string& e, const char* what) { if (!e.empty()) throw std::runtime_error(std::string(what) + ": " + e); }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int32_t best(const Logits& l) { return int32_t(std::max_element(l.begin(), l.end(), [](sycl::half a, sycl::half b) { return float(a) < float(b); }) - l.begin()); }
bool finite(const Logits& l) { return std::all_of(l.begin(), l.end(), [](sycl::half x) { return sycl::isfinite(float(x)); }); }

struct Run {
    ie::DenseModelTP& m;
    uint32_t n, prompt, steps, V;
    sycl::queue& q;
    uint32_t len(uint32_t lane) const { return prompt + 17 * lane; }
    Logits read(uint32_t lane) {   // the lane's whole prompt; its last logits
        std::vector<int32_t> ids(len(lane));
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = int32_t((uint64_t(i + 1) * 7919 + uint64_t(lane) * 104729) % std::min(V, 20000u));
        Logits l(V);
        need(m.select_lane(lane), "select_lane");
        m.kv_cache(0).reset();
        for (uint32_t p = 0; p < ids.size(); p += CHUNK)
            need(m.forward(&ids[p], std::min<uint32_t>(CHUNK, uint32_t(ids.size()) - p), p, false, l.data()), "read");
        return l;
    }
    // tok[lane][s] is the input of step s, out[lane][s] its logits; tok is filled (greedy) when `pick`
    double single(std::vector<std::vector<int32_t>>& tok, std::vector<std::vector<Logits>>& out, bool pick) {
        double ms = 0;
        for (uint32_t lane = 0; lane < n; ++lane) {
            const Logits l = read(lane);
            if (!finite(l)) throw std::runtime_error("the prompt's logits are not finite");
            if (pick) tok[lane].assign(1, best(l));
            else if (tok[lane][0] != best(l)) throw std::runtime_error("a repeated read gives another first token (lane " + std::to_string(lane) + ")");
            out[lane].assign(steps, Logits(V));
            for (uint32_t s = 0; s < steps; ++s) {
                const double t = now_ms();
                need(m.forward(&tok[lane][s], 1, len(lane) + s, false, out[lane][s].data()), "single step");
                ms += now_ms() - t;
                if (!finite(out[lane][s])) throw std::runtime_error("a step's logits are not finite");
                if (pick) tok[lane].push_back(best(out[lane][s]));
            }
        }
        return ms / steps / n;
    }
};

uint64_t launches(ie::KernelProfiler& p, uint64_t& rows_attn) {
    uint64_t n = 0;
    for (const auto& k : p.harvest()) { n += k.calls; if (k.name.find("rows") != std::string::npos) rows_attn += k.calls; }
    return n;
}

int run(int argc, char** argv) {
    std::string gguf;
    uint32_t n = 4, prompt = 300, steps = 16, ctx = 2048;
    bool count = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool v = i + 1 < argc;
        if      (a == "--gguf"   && v) gguf   = argv[++i];
        else if (a == "--lanes"  && v) n      = uint32_t(std::atoi(argv[++i]));
        else if (a == "--prompt" && v) prompt = uint32_t(std::atoi(argv[++i]));
        else if (a == "--steps"  && v) steps  = uint32_t(std::atoi(argv[++i]));
        else if (a == "--ctx"    && v) ctx    = uint32_t(std::atoi(argv[++i]));
        else if (a == "--count")       count  = true;
        else { std::fprintf(stderr, "unknown or incomplete option: %s\n", a.c_str()); return 2; }
    }
    if (gguf.empty() || n < 2 || n > ie::DenseModelTP::kRowsMax || prompt < 2 || steps < 1 || steps > 256 || ctx > 65536 ||
        uint64_t(prompt) + 17ull * n + steps + 8 > ctx) {
        std::fprintf(stderr, "usage: %s --gguf F [--lanes 2..16] [--prompt N] [--steps 1..256] [--ctx N] [--count]; everything must fit --ctx\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ie::GgufReader g;
    need(g.open(gguf), "gguf");
    if (!ie::is_dense_arch(ie::detect_arch(g))) throw std::runtime_error("not a dense model");
    ie::DenseConfig cfg;
    need(ie::read_dense_config_auto(g, cfg), "config");
    ie::DeviceFleet fleet;
    ie::DenseModelTP m;   // after the fleet: it goes first
    need(fleet.init(1), "fleet");
    need(m.load(fleet, g, cfg, ctx), "load");
    need(m.ensure_workspace(CHUNK), "workspace");
    need(m.init_lanes(n, ctx, uint64_t(1) << 30), "init_lanes");
    std::printf("loaded: %u layers, vocab %u, %u lanes at ctx %u, shared step: %s\n", cfg.n_layers, cfg.vocab, m.n_lanes(), ctx, m.rows_batched() ? "one launch" : "NO");
    auto& q = fleet.dev(0).queue();
    struct Wait { sycl::queue& q; ~Wait() { try { q.wait(); } catch (...) {} } } wait{q};   // before anything is freed, on every path
    if (!m.rows_batched()) { std::printf("[FAIL] the shared step is off for this file (a Q4_K file needs IE_DENSE_Q4K_C32=1)\nROWS CHECK FAILED\n"); return 1; }
    const uint32_t V = cfg.vocab;
    sycl::half* dev = sycl::malloc_device<sycl::half>(uint64_t(n) * V, q);
    if (!dev) throw std::runtime_error("logits buffer");
    struct Free { sycl::half* p; sycl::queue& q; ~Free() { try { q.wait(); } catch (...) {} sycl::free(p, q); } } fr{dev, q};

    Run r{m, n, prompt, steps, V, q};
    std::vector<std::vector<int32_t>> tok(n);
    std::vector<std::vector<Logits>> want(n), again(n);
    const double single_ms = r.single(tok, want, true);
    int bad = 0;
    // every step's logits must differ from the step before and between lanes, or equality would prove nothing
    bool varied = true;
    for (uint32_t l = 0; l < n; ++l) {
        for (uint32_t s = 1; s < steps; ++s) varied &= std::memcmp(want[l][s].data(), want[l][s - 1].data(), V * 2) != 0;
        if (l) varied &= std::memcmp(want[l][0].data(), want[l - 1][0].data(), V * 2) != 0;
    }
    std::printf("[%s] the single steps' logits differ between steps and lanes\n", varied ? " ok " : "FAIL");
    bad += !varied;

    Logits got(uint64_t(n) * V);
    for (uint32_t G = 2; G <= n; ++G) {
        for (uint32_t l = 0; l < G; ++l) (void)r.read(l);
        uint64_t diff_rows = 0, diff_vals = 0, diff_best = 0;
        float worst = 0.f;
        double ms = 0;
        for (uint32_t s = 0; s < steps; ++s) {
            uint32_t lanes[ie::DenseModelTP::kRowsMax], pos[ie::DenseModelTP::kRowsMax];
            int32_t ids[ie::DenseModelTP::kRowsMax];
            for (uint32_t i = 0; i < G; ++i) { lanes[i] = G - 1 - i; ids[i] = tok[lanes[i]][s]; pos[i] = r.len(lanes[i]) + s; }
            const double t = now_ms();
            need(m.forward_rows(lanes, ids, pos, G, dev), "forward_rows");
            ms += now_ms() - t;
            q.memcpy(got.data(), dev, uint64_t(G) * V * sizeof(sycl::half)).wait();
            for (uint32_t i = 0; i < G; ++i) {
                const sycl::half* a = got.data() + uint64_t(i) * V;
                const Logits& b = want[lanes[i]][s];
                if (std::memcmp(a, b.data(), uint64_t(V) * sizeof(sycl::half)) == 0) continue;
                ++diff_rows;
                for (uint32_t v = 0; v < V; ++v)
                    if (std::memcmp(&a[v], &b[v], sizeof(sycl::half))) { ++diff_vals; worst = std::max(worst, std::fabs(float(a[v]) - float(b[v]))); }
                diff_best += best(Logits(a, a + V)) != best(b);
            }
        }
        const bool ok = diff_rows == 0;
        bad += !ok;
        std::printf("[%s] G=%u: %llu of %u rows differ (%llu values, largest difference %.4f, %llu other best tokens) | shared step %.2f ms, one single step %.2f ms\n",
                    ok ? " ok " : "FAIL", G, (unsigned long long)diff_rows, G * steps, (unsigned long long)diff_vals, worst,
                    (unsigned long long)diff_best, ms / steps, single_ms);
    }
    (void)r.single(tok, again, false);
    bool same = true;
    for (uint32_t l = 0; l < n; ++l) for (uint32_t s = 0; s < steps; ++s) same &= std::memcmp(want[l][s].data(), again[l][s].data(), V * 2) == 0;
    std::printf("[%s] the control: the repeated single steps equal the first\n", same ? " ok " : "FAIL");
    bad += !same;
    // a repeated lane must be refused, and change nothing
    {
        const uint32_t at = m.lane_ctx(0) ? r.len(0) + steps : 0, two[] = {0, 0}, pos[] = {at, at};
        const int32_t ids[] = {1, 1};
        const std::string e = m.forward_rows(two, ids, pos, 2, dev);
        const bool ok = e.find("is also row") != std::string::npos;
        std::printf("[%s] a repeated lane is refused: %s\n", ok ? " ok " : "FAIL", e.c_str());
        bad += !ok;
    }
    if (count) {
        for (uint32_t l = 0; l < n; ++l) (void)r.read(l);
        uint64_t ra = 0, rb = 0;
        ie::KernelProfiler p1, p2;
        uint32_t lanes[ie::DenseModelTP::kRowsMax], pos[ie::DenseModelTP::kRowsMax];
        int32_t ids[ie::DenseModelTP::kRowsMax];
        for (uint32_t i = 0; i < n; ++i) { lanes[i] = i; ids[i] = tok[i][0]; pos[i] = r.len(i); }
        need(m.select_lane(0), "select_lane");
        Logits l(V);
        ie::g_profiler = &p1;
        const std::string e1 = m.forward(&ids[0], 1, pos[0], false, l.data());
        q.wait();
        ie::g_profiler = nullptr;
        need(e1, "counted single step");
        (void)r.read(0);
        ie::g_profiler = &p2;
        const std::string e2 = m.forward_rows(lanes, ids, pos, n, dev);
        q.wait();
        ie::g_profiler = nullptr;
        need(e2, "counted shared step");
        const uint64_t a = launches(p1, ra), b = launches(p2, rb);
        const bool ok = a > 0 && b > 0 && rb > 0 && ra == 0 && b < 2 * a;   // one step's launches, not one step a lane
        std::printf("[%s] launches: one single step %llu (%llu *rows* kernels), one shared step of %u lanes %llu (%llu *rows* kernels)\n",
                    ok ? " ok " : "FAIL", (unsigned long long)a, (unsigned long long)ra, n, (unsigned long long)b, (unsigned long long)rb);
        bad += !ok;
    }
    std::printf(bad ? "ROWS CHECK FAILED\n" : "ROWS CHECK PASSED\n");
    return bad ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { ie::g_profiler = nullptr; std::printf("[FAIL] %s\nROWS CHECK FAILED\n", e.what()); return 1; }
}
