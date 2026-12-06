// tools/raon1_ref.cpp -- ie-raon1-ref: Raon-1 mini's host reference forward pass (include/ie/raon1_ref.hpp) on one prompt.
// No GPU: everything runs on the host, float32, from the mmapped GGUF (only the experts a token picks are read).
//
// usage: ie-raon1-ref MODEL.gguf (--prompt TEXT | --ids 1,2,3) [--effort ALPHA] [--threads N] [--out DIR]
//   --prompt is tokenised with the model's tokenizer, specials on (no BOS: the model adds none).
//   --out DIR writes l_out.f32 [n_layer][T][hc][hidden], result_norm.f32 [T][hidden], logits.f32 [vocab] (last token),
//   experts.i32 [n_layer][T][top_k], ids.txt and the taps; prints the top 10 logits.
//   --ggml-cpu-rounding / --experts FILE (int32 [n_layer][T][top_k]): see Raon1RefOptions.
#include "ie/gguf.hpp"
#include "ie/raon1.hpp"
#include "ie/raon1_ref.hpp"
#include "ie/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
bool write_file(const std::string& path, const void* p, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(p, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: ie-raon1-ref MODEL.gguf (--prompt TEXT | --ids 1,2,3) [--effort ALPHA] [--threads N] [--out DIR] [--ggml-cpu-rounding] [--experts FILE] [--layer-inputs DIR]\n"); return 2; }
    std::string prompt, ids_s, out_dir;
    bool have_prompt = false;
    float effort = 0.0f;
    unsigned threads = 0;
    bool ggml_round = false;
    std::string experts_file, inputs_dir;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--prompt") { prompt = next(); have_prompt = true; }
        else if (a == "--ids") ids_s = next();
        else if (a == "--effort") effort = std::strtof(next().c_str(), nullptr);
        else if (a == "--threads") threads = unsigned(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--out") out_dir = next();
        else if (a == "--ggml-cpu-rounding") ggml_round = true;
        else if (a == "--experts") experts_file = next();
        else if (a == "--layer-inputs") inputs_dir = next();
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
    if (have_prompt) ids = tok.encode(prompt, /*allow_special=*/true);
    else {
        for (size_t p = 0; p < ids_s.size();) {
            const size_t q = ids_s.find(',', p);
            ids.push_back(int32_t(std::strtol(ids_s.substr(p, q - p).c_str(), nullptr, 10)));
            if (q == std::string::npos) break;
            p = q + 1;
        }
    }
    std::printf("tokens (%zu):", ids.size());
    for (auto id : ids) std::printf(" %d", id);
    std::printf("\neffort alpha %g%s\n", double(effort), ggml_round ? ", ggml CPU rounding" : "");
    std::fflush(stdout);

    const auto t0 = std::chrono::steady_clock::now();
    ie::Raon1RefDump d;
    std::vector<int32_t> forced;
    if (!experts_file.empty()) {   // int32 [n_layer][T][top_k]
        FILE* f = std::fopen(experts_file.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", experts_file.c_str()); return 1; }
        forced.resize(size_t(c.n_layer) * ids.size() * c.top_k);
        const size_t n = std::fread(forced.data(), 4, forced.size(), f);
        std::fclose(f);
        if (n != forced.size()) { std::fprintf(stderr, "%s: %zu of %zu experts\n", experts_file.c_str(), n, forced.size()); return 1; }
    }
    std::vector<float> layer_in;
    if (!inputs_dir.empty()) {   // DIR/l_out-L.f32, [T][hc][hidden] each (llama.cpp's callback dumps)
        const size_t per = ids.size() * c.hc * c.hidden;
        layer_in.resize(per * c.n_layer);
        for (uint32_t L = 0; L < c.n_layer; ++L) {
            const std::string fn = inputs_dir + "/l_out-" + std::to_string(L) + ".f32";
            FILE* f = std::fopen(fn.c_str(), "rb");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", fn.c_str()); return 1; }
            const size_t n = std::fread(layer_in.data() + per * L, 4, per, f);
            std::fclose(f);
            if (n != per) { std::fprintf(stderr, "%s: %zu of %zu floats\n", fn.c_str(), n, per); return 1; }
        }
    }
    ie::Raon1RefOptions opt;
    opt.layer_inputs = layer_in.empty() ? nullptr : &layer_in;
    opt.effort_alpha = effort; opt.threads = threads; opt.ggml_cpu_rounding = ggml_round;
    opt.force_experts = forced.empty() ? nullptr : &forced;
    if (auto e = ie::raon1_ref_forward(g, c, ids, opt, d); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("forward: %.1f s (%.2f s per token)\n", s, s / double(ids.size()));

    std::vector<uint32_t> top(c.vocab);
    for (uint32_t i = 0; i < c.vocab; ++i) top[i] = i;
    std::partial_sort(top.begin(), top.begin() + 10, top.end(), [&](uint32_t a, uint32_t b) { return d.logits[a] > d.logits[b]; });
    std::printf("top 10 next tokens:\n");
    for (int k = 0; k < 10; ++k) {
        const std::string piece = tok.decode(std::vector<int32_t>{int32_t(top[k])});
        std::printf("  %7u %10.4f  \"%s\"\n", top[k], double(d.logits[top[k]]), piece.c_str());
    }
    if (!out_dir.empty()) {
        bool ok = write_file(out_dir + "/l_out.f32", d.l_out.data(), d.l_out.size() * 4) &&
                  write_file(out_dir + "/result_norm.f32", d.result_norm.data(), d.result_norm.size() * 4) &&
                  write_file(out_dir + "/logits.f32", d.logits.data(), d.logits.size() * 4) &&
                  write_file(out_dir + "/experts.i32", d.experts.data(), d.experts.size() * 4);
        std::string idt;
        for (size_t i = 0; i < ids.size(); ++i) idt += (i ? "," : "") + std::to_string(ids[i]);
        idt += "\n";
        ok = ok && write_file(out_dir + "/ids.txt", idt.data(), idt.size());
        for (const auto& [k, v] : d.taps) ok = ok && write_file(out_dir + "/" + k + ".f32", v.data(), v.size() * 4);
        if (!ok) { std::fprintf(stderr, "cannot write to %s\n", out_dir.c_str()); return 1; }
        std::printf("wrote %s\n", out_dir.c_str());
    }
    return 0;
}
