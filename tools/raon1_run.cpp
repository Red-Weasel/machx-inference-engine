// tools/raon1_run.cpp -- ie-raon1-run: Raon-1 mini on one device (include/ie/raon1_gpu.hpp), v0.
//
// usage: ie-raon1-run MODEL.gguf (--prompt TEXT | --ids 1,2,3) [--gen N] [--effort ALPHA] [--ctx N] [--layers N]
//                     [--out DIR] [--cpu-device]
//   The prompt runs in one call; --gen N greedy tokens follow, one call each. --out DIR writes the prompt call's
//   l_out.f32 [layers][T][hc][hidden], experts.i32 and (all layers) logits.f32: the files ie-raon1-ref writes.
//   --layers N runs the first N layers only (no head). --cpu-device runs on the SYCL CPU device instead of a GPU (a
//   check of the kernels' results, with the GPUs hidden; needs the layers' weights in host memory as "device" memory).
#include "ie/allocator.hpp"
#include "ie/gguf.hpp"
#include "ie/raon1.hpp"
#include "ie/raon1_gpu.hpp"
#include "ie/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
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
        std::fprintf(stderr, "usage: ie-raon1-run MODEL.gguf (--prompt TEXT | --ids 1,2,3) [--gen N] [--effort A] [--ctx N] [--layers N] [--out DIR] [--cpu-device]\n");
        return 2;
    }
    std::string prompt, ids_s, out_dir;
    bool have_prompt = false, cpu = false;
    float effort = 0.0f;
    uint32_t gen = 0, ctx = 4096, layers = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--prompt") { prompt = next(); have_prompt = true; }
        else if (a == "--ids") ids_s = next();
        else if (a == "--gen") gen = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--effort") effort = std::strtof(next().c_str(), nullptr);
        else if (a == "--ctx") ctx = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--layers") layers = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--out") out_dir = next();
        else if (a == "--cpu-device") cpu = true;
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

    std::vector<float> logits, lout;
    std::vector<int32_t> ex;
    t0 = now_s();
    if (auto e = m.forward(ids.data(), uint32_t(ids.size()), effort, &logits, out_dir.empty() ? nullptr : &lout, out_dir.empty() ? nullptr : &ex);
        !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    std::printf("prompt: %.2f s\n", now_s() - t0);
    if (!out_dir.empty()) {
        bool ok = write_file(out_dir + "/l_out.f32", lout.data(), lout.size() * 4) && write_file(out_dir + "/experts.i32", ex.data(), ex.size() * 4);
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
    for (uint32_t i = 0; i < gen; ++i) {
        text += tok.decode(std::vector<int32_t>{next});
        if (next == int32_t(tok.eos_token_id())) break;
        if (auto e = m.forward(&next, 1, effort, &logits); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (gen) std::printf("generated (%.2f tok/s): %s\n", double(gen) / (now_s() - t0), text.c_str());
    return 0;
}
