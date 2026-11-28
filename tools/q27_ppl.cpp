// ie-q27-ppl (2026-11-28): perplexity and KL of a Qwen3.6/3.8-27B GGUF on the SERVING path -- Qwen35SplitModel on two
// cards, the layer split or tensor parallel -- so files of every packing the split model reads (Q8_0, Q6_K, Q5_K, Q4_K
// and the mixed "dynamic" files) are measured with the kernels that serve them. ie-perplexity runs the one-card dense
// model, which reads Q4_K / Q6_K / F16 only and cannot hold Q8_0 on one card.
//
//   ie-q27-ppl --gguf <file> --text <file> [--max-tokens 2000] [--tp 1] [--ref-out F] [--ref-in F]
//
// Streaming T = 1 like ie-perplexity: token i in, NLL of token i + 1. --ref-out saves, per position, the 64 most likely
// next tokens and their log-probabilities; --ref-in compares this file with such a reference: KL(reference || this)
// over the reference's 64 tokens plus one bucket for the rest, and how often the two agree on the top token.
#include "ie/allocator.hpp"
#include "ie/gguf.hpp"
#include "ie/model_config.hpp"
#include "ie/qwen35_split.hpp"
#include "ie/tokenizer.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string gguf, text, ref_out, ref_in; uint32_t max_tok = 2000; bool tp = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i]; auto nx = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--gguf") gguf = nx(); else if (a == "--text") text = nx(); else if (a == "--max-tokens") max_tok = uint32_t(std::stoul(nx()));
        else if (a == "--tp") tp = nx() != "0"; else if (a == "--ref-out") ref_out = nx(); else if (a == "--ref-in") ref_in = nx();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (gguf.empty() || text.empty()) { std::fprintf(stderr, "usage: ie-q27-ppl --gguf <file> --text <file> [--max-tokens N] [--tp 0|1] [--ref-out F] [--ref-in F]\n"); return 2; }
    ie::GgufReader g;
    if (auto m = g.open(gguf); !m.empty()) { std::fprintf(stderr, "gguf: %s\n", m.c_str()); return 1; }
    ie::Qwen35Config qcfg;
    if (auto m = ie::read_qwen35_config(g, qcfg); !m.empty()) { std::fprintf(stderr, "config: %s\n", m.c_str()); return 1; }
    ie::Tokenizer tok;
    if (auto m = tok.load_from_gguf(g); !m.empty()) { std::fprintf(stderr, "tokenizer: %s\n", m.c_str()); return 1; }
    std::string corpus; { std::ifstream f(text); std::stringstream ss; ss << f.rdbuf(); corpus = ss.str(); }
    auto ids = tok.encode(corpus, /*allow_special=*/false);
    if (tok.add_bos_token() && tok.bos_token_id() >= 0 && (ids.empty() || ids.front() != tok.bos_token_id())) ids.insert(ids.begin(), tok.bos_token_id());
    if (ids.size() > max_tok) ids.resize(max_tok);
    if (ids.size() < 16) { std::fprintf(stderr, "the text is too short\n"); return 1; }

    ie::DeviceFleet fleet;
    if (auto m = fleet.init(2, "B70", /*enable_p2p_transfers=*/tp, /*shared_ctx=*/tp); !m.empty()) { std::fprintf(stderr, "fleet: %s\n", m.c_str()); return 1; }
    if (tp && (!fleet.p2p() || !fleet.shared_ctx())) { std::fprintf(stderr, "tensor parallel needs peer access between the cards\n"); return 1; }
    ie::LayerPlan plan = ie::LayerPlan::contiguous(qcfg.n_transformer_layers(), 2);
    if (tp) { plan.head_dev = 0; plan.embed_dev = 0; }
    ie::Qwen35SplitModel model;
    model.set_tensor_parallel(tp);
    if (auto m = model.load(fleet, plan, g, qcfg, uint32_t(ids.size()) + 64, /*int8_kv=*/false); !m.empty()) { std::fprintf(stderr, "model: %s\n", m.c_str()); return 1; }
    const uint32_t V = qcfg.dense.vocab; constexpr uint32_t K = 64;
    std::vector<sycl::half> lg(V); std::vector<double> lp(V);
    std::vector<int32_t> r_ids; std::vector<float> r_lp;                    // the reference's top-K per position
    if (!ref_in.empty()) {
        std::ifstream f(ref_in, std::ios::binary); uint32_t n = 0, k = 0; f.read(reinterpret_cast<char*>(&n), 4); f.read(reinterpret_cast<char*>(&k), 4);
        if (!f || k != K || n + 1 != ids.size()) { std::fprintf(stderr, "the reference does not match this text (%u positions of %u tokens there, %zu tokens here)\n", n, k, ids.size()); return 1; }
        r_ids.resize(size_t(n) * K); r_lp.resize(size_t(n) * K);
        f.read(reinterpret_cast<char*>(r_ids.data()), r_ids.size() * 4); f.read(reinterpret_cast<char*>(r_lp.data()), r_lp.size() * 4);
    }
    std::vector<int32_t> o_ids; std::vector<float> o_lp;
    double nll = 0, kl = 0; uint64_t n = 0, top_same = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        const int32_t t = ids[i];
        if (auto m = model.forward(&t, 1, uint32_t(i), /*reset_kv=*/i == 0, lg.data()); !m.empty()) { std::fprintf(stderr, "forward at %zu: %s\n", i, m.c_str()); return 1; }
        double mx = -1e30; for (uint32_t v = 0; v < V; ++v) { lp[v] = double(float(lg[v])); mx = std::max(mx, lp[v]); }
        double z = 0; for (uint32_t v = 0; v < V; ++v) z += std::exp(lp[v] - mx);
        const double lz = mx + std::log(z);
        nll += lz - lp[ids[i + 1]]; ++n;
        if (!ref_out.empty()) {
            std::vector<uint32_t> idx(V); std::iota(idx.begin(), idx.end(), 0u);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](uint32_t a, uint32_t b) { return lp[a] > lp[b]; });
            for (uint32_t k = 0; k < K; ++k) { o_ids.push_back(int32_t(idx[k])); o_lp.push_back(float(lp[idx[k]] - lz)); }
        }
        if (!r_ids.empty()) {
            const int32_t* ri = r_ids.data() + i * K; const float* rl = r_lp.data() + i * K;
            double pm = 0, qm = 0, d = 0;
            for (uint32_t k = 0; k < K; ++k) { const double p = std::exp(double(rl[k])), lq = lp[ri[k]] - lz; pm += p; qm += std::exp(lq); d += p * (double(rl[k]) - lq); }
            const double pr = std::max(1e-12, 1.0 - pm), qr = std::max(1e-12, 1.0 - qm);
            kl += d + pr * std::log(pr / qr);
            uint32_t b = 0; for (uint32_t v = 1; v < V; ++v) if (lp[v] > lp[b]) b = v;
            top_same += int32_t(b) == ri[0];
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ref_out.empty()) {
        std::ofstream f(ref_out, std::ios::binary); const uint32_t nn = uint32_t(n), k = K; f.write(reinterpret_cast<const char*>(&nn), 4); f.write(reinterpret_cast<const char*>(&k), 4);
        f.write(reinterpret_cast<const char*>(o_ids.data()), o_ids.size() * 4); f.write(reinterpret_cast<const char*>(o_lp.data()), o_lp.size() * 4);
    }
    std::printf("RESULT %s: %llu tokens, %s, perplexity %.4f (NLL %.5f), %.1f tok/s", gguf.substr(gguf.find_last_of('/') + 1).c_str(), (unsigned long long)n,
                tp ? "tensor parallel" : "layer split", std::exp(nll / double(n)), nll / double(n), double(n) / s);
    if (!r_ids.empty()) std::printf(", KL from the reference %.5f nats, same top token %.2f %%", kl / double(n), 100.0 * double(top_same) / double(n));
    std::printf("\n");
    return 0;
}
