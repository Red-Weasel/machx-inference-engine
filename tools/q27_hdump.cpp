// ie-q27-hdump (2026-11-29): the 27B's final hidden rows (before the output norm) over documents, for training and
// measuring the draft head offline. The serving model (two cards, tensor parallel by default) reads each document in
// chunks; every position's hidden row goes to <out>.hid (fp16, H a row) and its token to <out>.tok (int32);
// <out>.idx holds one uint32 per document: its token count.
//
//   ie-q27-hdump --gguf <file> --docs <file> --out <prefix> [--max-doc 1024] [--chunk 256] [--tp 1]
//
// --docs: documents separated by a line holding only the byte 0x1e; special tokens in the text are encoded as such.
#include "ie/allocator.hpp"
#include "ie/gguf.hpp"
#include "ie/model_config.hpp"
#include "ie/qwen35_split.hpp"
#include "ie/tokenizer.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string gguf, docs, out; uint32_t max_doc = 1024, chunk = 256; bool tp = true;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--gguf") gguf = v; else if (a == "--docs") docs = v; else if (a == "--out") out = v;
        else if (a == "--max-doc") max_doc = uint32_t(std::stoul(v)); else if (a == "--chunk") chunk = uint32_t(std::stoul(v));
        else if (a == "--tp") tp = v == "1";
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (gguf.empty() || docs.empty() || out.empty() || chunk < 1 || max_doc < 2) {
        std::fprintf(stderr, "usage: ie-q27-hdump --gguf <file> --docs <file> --out <prefix> [--max-doc N] [--chunk N] [--tp 0|1]\n"); return 2;
    }
    ie::GgufReader g;
    if (auto m = g.open(gguf); !m.empty()) { std::fprintf(stderr, "gguf: %s\n", m.c_str()); return 1; }
    ie::Qwen35Config qcfg;
    if (auto m = ie::read_qwen35_config(g, qcfg); !m.empty()) { std::fprintf(stderr, "config: %s\n", m.c_str()); return 1; }
    ie::Tokenizer tok;
    if (auto m = tok.load_from_gguf(g); !m.empty()) { std::fprintf(stderr, "tokenizer: %s\n", m.c_str()); return 1; }
    std::vector<std::vector<int32_t>> seqs;
    {
        std::ifstream f(docs, std::ios::binary);
        if (!f) { std::fprintf(stderr, "docs: cannot open %s\n", docs.c_str()); return 1; }
        std::string line, cur;
        auto flush = [&] {
            if (cur.empty()) return;
            auto ids = tok.encode(cur, /*allow_special=*/true);
            if (ids.size() > max_doc) ids.resize(max_doc);
            if (ids.size() >= 8) seqs.push_back(std::move(ids));
            cur.clear();
        };
        while (std::getline(f, line)) {
            if (line == "\x1e") flush(); else { cur += line; cur += '\n'; }
        }
        flush();
    }
    if (seqs.empty()) { std::fprintf(stderr, "no documents\n"); return 1; }
    const uint32_t H = qcfg.dense.hidden, V = qcfg.dense.vocab;

    ie::DeviceFleet fleet;
    if (auto m = fleet.init(2, "B70", /*enable_p2p_transfers=*/tp, /*shared_ctx=*/tp); !m.empty()) { std::fprintf(stderr, "fleet: %s\n", m.c_str()); return 1; }
    if (fleet.size() != 2) { std::fprintf(stderr, "ie-q27-hdump needs two GPUs\n"); return 1; }
    ie::LayerPlan plan = ie::LayerPlan::contiguous(qcfg.n_transformer_layers(), 2);
    ie::Qwen35SplitModel model;
    model.set_tensor_parallel(tp);
    if (auto m = model.load(fleet, plan, g, qcfg, max_doc + 64, /*int8_kv=*/false); !m.empty()) { std::fprintf(stderr, "model: %s\n", m.c_str()); return 1; }
    auto& ha = fleet.dev(plan.head_dev);
    auto* d_hid = static_cast<sycl::half*>(ha.malloc(uint64_t(chunk) * H * sizeof(sycl::half)));
    if (!d_hid) { std::fprintf(stderr, "hidden buffer alloc failed\n"); return 1; }
    std::vector<sycl::half> row(V), hid(uint64_t(chunk) * H);
    std::FILE* fh = std::fopen((out + ".hid").c_str(), "wb");
    std::FILE* ft = std::fopen((out + ".tok").c_str(), "wb");
    std::FILE* fi = std::fopen((out + ".idx").c_str(), "wb");
    if (!fh || !ft || !fi) { std::fprintf(stderr, "cannot open the output files\n"); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total = 0;
    for (size_t d = 0; d < seqs.size(); ++d) {
        const auto& ids = seqs[d];
        const uint32_t n_all = uint32_t(ids.size());
        for (uint32_t pos = 0; pos < n_all; pos += chunk) {
            const uint32_t n = std::min(chunk, n_all - pos);
            if (auto m = model.forward(ids.data() + pos, n, pos, /*reset_kv=*/pos == 0, row.data(), nullptr, d_hid, nullptr); !m.empty()) {
                std::fprintf(stderr, "forward doc %zu at %u: %s\n", d, pos, m.c_str()); return 1;
            }
            ha.d2h(hid.data(), d_hid, uint64_t(n) * H * sizeof(sycl::half));
            if (std::fwrite(hid.data(), sizeof(sycl::half), uint64_t(n) * H, fh) != uint64_t(n) * H) { std::fprintf(stderr, "write failed\n"); return 1; }
        }
        std::fwrite(ids.data(), sizeof(int32_t), n_all, ft);
        std::fwrite(&n_all, sizeof(uint32_t), 1, fi);
        total += n_all;
        if ((d + 1) % 50 == 0) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "%zu / %zu documents, %llu tokens, %.0f tok/s\n", d + 1, seqs.size(), (unsigned long long)total, double(total) / s);
        }
    }
    std::fclose(fh); std::fclose(ft); std::fclose(fi);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("RESULT %zu documents, %llu tokens, hidden %u, %.0f tok/s\n", seqs.size(), (unsigned long long)total, H, double(total) / s);
    return 0;
}
