// SPDX-License-Identifier: Apache-2.0
// ie-ling32-run: Ling-3.2-air (a directory of FP8 safetensors) on the GPU, text only, greedy.
//
//   ie-ling32-run --model <dir> (--prompt "..." [--raw] [--system "..."] [--think] | --prompt-file F | --ids 1,2,3)
//                 [--max-new N] [--dump-prefix P] [--gpus 1|2] [--ctx N] [--chunk T] [--vram-gb G] [--tokenize-only]
//
// --prompt is rendered as the chat template does (thinking off unless --think); --raw feeds the plain tokens.
// --dump-prefix P writes, for the LAST prompt position, raw little-endian files: P.resid.f32 [42,2560] (the residual
// stream after each layer), P.after_attn.f32 [42,2560], P.final_norm.f32 [2560], P.logits.f32 [vocab],
// P.moe_ids.i32 [42,8] (-1 in the dense layers), P.moe_weights.f32 [42,8], and P.prompt_ids.txt / P.gen_ids.txt.
// Compare with the CPU reference: scripts/ling/compare_dump.py.
#include "ie/ling32.hpp"
#include "ie/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
bool write_raw(const std::string& path, const std::vector<T>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return false; }
    std::fwrite(v.data(), sizeof(T), v.size(), f);
    std::fclose(f);
    return true;
}

bool write_ids(const std::string& path, const std::vector<int32_t>& v) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", v[i]);
    std::fprintf(f, "\n");
    std::fclose(f);
    return true;
}

void print_ids(const char* tag, const std::vector<int32_t>& v) {
    std::printf("%s [", tag);
    for (size_t i = 0; i < v.size(); ++i) std::printf("%s%d", i ? ", " : "", v[i]);
    std::printf("]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, prompt, system, ids_arg, dump_prefix, prompt_file;
    bool        raw = false, think = false, have_prompt = false, tok_only = false;
    int         max_new = 32;
    ie::Ling32Model::Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--prompt") { prompt = next(); have_prompt = true; }
        else if (a == "--prompt-file") { prompt_file = next(); have_prompt = true; }
        else if (a == "--system") system = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--raw") raw = true;
        else if (a == "--think") think = true;
        else if (a == "--tokenize-only") tok_only = true;
        else if (a == "--max-new") max_new = std::atoi(next());
        else if (a == "--dump-prefix") dump_prefix = next();
        else if (a == "--gpus") opt.gpus = std::atoi(next());
        else if (a == "--ctx") opt.ctx = std::atoi(next());
        else if (a == "--chunk") opt.chunk = std::atoi(next());
        else if (a == "--vram-gb") opt.vram_gb = std::atof(next());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || (!have_prompt && ids_arg.empty())) {
        std::fprintf(stderr, "usage: ie-ling32-run --model <dir> (--prompt \"...\" [--raw] | --prompt-file F | --ids 1,2,3) "
                             "[--max-new N] [--dump-prefix P] [--gpus 1|2] [--ctx N] [--chunk T] [--vram-gb G]\n");
        return 2;
    }

    ie::Tokenizer tok;
    if (auto e = tok.load_from_hf_json(model + "/tokenizer.json", model + "/tokenizer_config.json"); !e.empty()) {
        std::fprintf(stderr, "tokenizer: %s\n", e.c_str());
        return 1;
    }

    std::vector<int32_t> ids;
    if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg);
        std::string       item;
        while (std::getline(ss, item, ',')) if (!item.empty()) ids.push_back(std::atoi(item.c_str()));
    } else {
        if (!prompt_file.empty()) {
            std::ifstream f(prompt_file, std::ios::binary);
            if (!f) { std::fprintf(stderr, "cannot open %s\n", prompt_file.c_str()); return 1; }
            std::stringstream ss;
            ss << f.rdbuf();
            prompt = ss.str();
        }
        if (raw) {
            ids = tok.encode(prompt, /*allow_special=*/true);
        } else {
            // the template's own specials are control tokens; a spelling inside the user's text stays text
            const std::string head = ie::ling32_render_prompt(system, "", think);
            const size_t      cut  = head.find("<role>HUMAN</role>") + std::strlen("<role>HUMAN</role>");
            auto a = tok.encode(head.substr(0, cut), true);
            auto b = tok.encode(prompt, false);
            auto c = tok.encode(head.substr(cut), true);
            ids = a;
            ids.insert(ids.end(), b.begin(), b.end());
            ids.insert(ids.end(), c.begin(), c.end());
        }
    }
    print_ids("prompt ids   :", ids);
    if (tok_only) return 0;
    if (ids.empty()) { std::fprintf(stderr, "empty prompt\n"); return 1; }
    if (opt.ctx < int(ids.size()) + max_new) opt.ctx = int(ids.size()) + max_new;

    ie::Ling32Model m;
    if (auto e = m.load(model, opt); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    const auto& cfg = m.config();

    ie::Ling32Dump     dump;
    std::vector<float> logits;
    const double       t0 = now_s();
    if (auto e = m.eval(ids.data(), int(ids.size()), &logits, dump_prefix.empty() ? nullptr : &dump); !e.empty()) {
        std::fprintf(stderr, "%s\n", e.c_str());
        return 1;
    }
    const double t_prompt = now_s() - t0;
    m.prof_print();
    const auto   s_prompt = m.stats();

    std::vector<int> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::partial_sort(order.begin(), order.begin() + 10, order.end(), [&](int a, int b) { return logits[size_t(a)] > logits[size_t(b)]; });
    std::printf("top-10 next tokens at the last prompt position:\n");
    for (int i = 0; i < 10; ++i)
        std::printf("   %7d  %10.4f  '%s'\n", order[size_t(i)], logits[size_t(order[size_t(i)])],
                    tok.decode(std::vector<int32_t>{order[size_t(i)]}).c_str());

    std::vector<int32_t> gen;
    int32_t              nxt = order[0];
    const double         t1 = now_s();
    int                  steps = 0;
    for (int n = 0; n < max_new; ++n) {
        gen.push_back(nxt);
        if (std::find(cfg.stop_ids.begin(), cfg.stop_ids.end(), nxt) != cfg.stop_ids.end() || n == max_new - 1) break;
        int32_t nn = 0;
        if (auto e = m.eval_greedy(&nxt, 1, nn); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        nxt = nn;
        ++steps;
    }
    const double t_dec = now_s() - t1;
    m.prof_print();
    const auto&  s_all = m.stats();

    print_ids("generated ids:", gen);
    std::printf("generated text: %s\n", tok.decode(gen).c_str());
    std::printf("prompt  : %zu tokens in %.2f s = %.1f tok/s (expert slot hits %llu, misses %llu, upload %.2f s, route wait %.2f s)\n",
                ids.size(), t_prompt, double(ids.size()) / t_prompt, (unsigned long long)s_prompt.expert_hits,
                (unsigned long long)s_prompt.expert_misses, s_prompt.upload_s, s_prompt.route_s);
    if (steps)
        std::printf("decode  : %d tokens in %.2f s = %.2f tok/s (expert slot hits %llu, misses %llu, upload %.2f s, route wait %.2f s)\n",
                    steps, t_dec, double(steps) / t_dec, (unsigned long long)(s_all.expert_hits - s_prompt.expert_hits),
                    (unsigned long long)(s_all.expert_misses - s_prompt.expert_misses), s_all.upload_s - s_prompt.upload_s,
                    s_all.route_s - s_prompt.route_s);

    if (!dump_prefix.empty()) {
        bool ok = write_raw(dump_prefix + ".resid.f32", dump.resid) && write_raw(dump_prefix + ".after_attn.f32", dump.after_attn) &&
                  write_raw(dump_prefix + ".final_norm.f32", dump.final_norm) && write_raw(dump_prefix + ".logits.f32", dump.logits) &&
                  write_raw(dump_prefix + ".moe_ids.i32", dump.moe_ids) && write_raw(dump_prefix + ".moe_weights.f32", dump.moe_weights) &&
                  write_ids(dump_prefix + ".prompt_ids.txt", ids) && write_ids(dump_prefix + ".gen_ids.txt", gen);
        if (!ok) return 1;
        std::printf("dump written: %s.*\n", dump_prefix.c_str());
    }
    return 0;
}
