// ie-q27-ppl (2026-11-28): perplexity and KL of a Qwen3.6/3.8-27B GGUF on the SERVING path -- Qwen35SplitModel on two
// cards, the layer split or tensor parallel -- so files of every packing the split model reads (Q8_0, Q6_K, Q5_K, Q4_K
// and the mixed "dynamic" files) are measured with the kernels that serve them. ie-perplexity runs the one-card dense
// model, which reads Q4_K / Q6_K / F16 only and cannot hold Q8_0 on one card.
//
//   ie-q27-ppl --gguf <file> --text <file> [--max-tokens 2000] [--tp 1] [--ref-out F] [--ref-in F]
//
// Streaming T = 1 like ie-perplexity: token i in, NLL of token i + 1. --ref-out saves, per position, the 64 most likely
// next tokens, their log-probabilities and the full-logit tail log mass; --ref-in compares this file with such a reference: KL(reference || this)
// over the reference's 64 tokens plus one bucket for the rest, and how often the two agree on the top token.
// References require identical evaluated tokens and ordered vocabulary, not identical model weights/quantization.
// Legacy references must be regenerated; all reference checks run before any GPU initialization.
#include "ie/allocator.hpp"
#include "ie/gguf.hpp"
#include "ie/model_config.hpp"
#include "ie/qwen35_split.hpp"
#include "ie/q27_ppl_reference.hpp"
#include "ie/tokenizer.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) try {
    std::string gguf, text, ref_out, ref_in; uint32_t max_tok = 2000; bool tp = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&] {
            if (i + 1 >= argc || !*argv[i + 1] || std::string_view(argv[i + 1]).starts_with("--"))
                throw std::invalid_argument("missing value for " + a);
            return std::string(argv[++i]);
        };
        if (a == "--gguf") gguf = nx(); else if (a == "--text") text = nx(); else if (a == "--max-tokens") {
            const auto value = nx();
            const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), max_tok);
            if (ec != std::errc() || end != value.data() + value.size() || max_tok < 16 ||
                max_tok > std::numeric_limits<uint32_t>::max() - 64)
                throw std::invalid_argument("--max-tokens must be an integer in [16, 4294967231]");
        }
        else if (a == "--tp") {
            const auto value = nx();
            if (value != "0" && value != "1") throw std::invalid_argument("--tp must be 0 or 1");
            tp = value == "1";
        } else if (a == "--ref-out") ref_out = nx(); else if (a == "--ref-in") ref_in = nx();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (gguf.empty() || text.empty()) { std::fprintf(stderr, "usage: ie-q27-ppl --gguf <file> --text <file> [--max-tokens N] [--tp 0|1] [--ref-out F] [--ref-in F]\n"); return 2; }
    ie::GgufReader g;
    if (auto m = g.open(gguf); !m.empty()) { std::fprintf(stderr, "gguf: %s\n", m.c_str()); return 1; }
    ie::Qwen35Config qcfg;
    if (auto m = ie::read_qwen35_config(g, qcfg); !m.empty()) { std::fprintf(stderr, "config: %s\n", m.c_str()); return 1; }
    ie::Tokenizer tok;
    if (auto m = tok.load_from_gguf(g); !m.empty()) { std::fprintf(stderr, "tokenizer: %s\n", m.c_str()); return 1; }
    std::string corpus; {
        std::ifstream f(text, std::ios::binary);
        if (!f) { std::fprintf(stderr, "text: cannot open %s\n", text.c_str()); return 1; }
        std::ostringstream ss; ss << f.rdbuf();
        if (f.bad() || ss.bad()) { std::fprintf(stderr, "text: read failed for %s\n", text.c_str()); return 1; }
        corpus = ss.str();
    }
    auto ids = tok.encode(corpus, /*allow_special=*/false);
    if (tok.add_bos_token() && tok.bos_token_id() >= 0 && (ids.empty() || ids.front() != tok.bos_token_id())) ids.insert(ids.begin(), tok.bos_token_id());
    if (ids.size() > max_tok) ids.resize(max_tok);
    if (ids.size() < 16) { std::fprintf(stderr, "the text is too short\n"); return 1; }

    const uint32_t V = qcfg.dense.vocab; constexpr uint32_t K = ie::q27_ppl::top_k;
    if (V < K || V > uint32_t(INT32_MAX) || tok.vocab_size() != V) {
        std::fprintf(stderr, "model/tokenizer vocabulary mismatch or too small for top-%u\n", K); return 1;
    }
    for (int32_t id : ids) if (id < 0 || uint32_t(id) >= V) {
        std::fprintf(stderr, "encoded token ID outside model vocabulary\n"); return 1;
    }
    const ie::q27_ppl::Identity identity{
        uint32_t(ids.size() - 1), V, ie::q27_ppl::token_fingerprint(ids),
        ie::q27_ppl::vocabulary_fingerprint(V, [&](uint32_t id) { return tok.token_str(int32_t(id)); })};
    ie::q27_ppl::Reference reference, output;
    if (!ref_in.empty()) {
        std::ifstream f(ref_in, std::ios::binary);
        if (!f) { std::fprintf(stderr, "reference: cannot open %s\n", ref_in.c_str()); return 1; }
        if (auto m = ie::q27_ppl::read_reference(f, identity, reference); !m.empty()) {
            std::fprintf(stderr, "reference %s: %s\n", ref_in.c_str(), m.c_str()); return 1;
        }
    }

    ie::DeviceFleet fleet;
    if (auto m = fleet.init(2, "B70", /*enable_p2p_transfers=*/tp, /*shared_ctx=*/tp); !m.empty()) { std::fprintf(stderr, "fleet: %s\n", m.c_str()); return 1; }
    if (tp && (!fleet.p2p() || !fleet.shared_ctx())) { std::fprintf(stderr, "tensor parallel needs peer access between the cards\n"); return 1; }
    if (fleet.size() != 2) { std::fprintf(stderr, "ie-q27-ppl needs two GPUs\n"); return 1; }
    // Same placement as Engine::load: embed on card 0, head on card 1, for both modes.
    ie::LayerPlan plan = ie::LayerPlan::contiguous(qcfg.n_transformer_layers(), 2);
    ie::Qwen35SplitModel model;
    model.set_tensor_parallel(tp);
    if (auto m = model.load(fleet, plan, g, qcfg, uint32_t(ids.size()) + 64, /*int8_kv=*/false); !m.empty()) { std::fprintf(stderr, "model: %s\n", m.c_str()); return 1; }
    std::vector<sycl::half> lg(V); std::vector<double> lp(V);
    const auto& r_ids = reference.ids; const auto& r_lp = reference.logprobs;
    auto& o_ids = output.ids; auto& o_lp = output.logprobs;
    double nll = 0, kl = 0; uint64_t n = 0, top_same = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        const int32_t t = ids[i];
        if (auto m = model.forward(&t, 1, uint32_t(i), /*reset_kv=*/i == 0, lg.data()); !m.empty()) { std::fprintf(stderr, "forward at %zu: %s\n", i, m.c_str()); return 1; }
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0; v < V; ++v) {
            lp[v] = double(float(lg[v]));
            if (!std::isfinite(lp[v])) { std::fprintf(stderr, "non-finite logit at position %zu, token %u\n", i, v); return 1; }
            mx = std::max(mx, lp[v]);
        }
        double z = 0; for (uint32_t v = 0; v < V; ++v) z += std::exp(lp[v] - mx);
        const double lz = mx + std::log(z);
        nll += lz - lp[ids[i + 1]]; ++n;
        if (!ref_out.empty()) {
            std::vector<uint32_t> idx(V); std::iota(idx.begin(), idx.end(), 0u);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](uint32_t a, uint32_t b) {
                return ie::q27_ppl::logit_precedes(lp, a, b);
            });
            for (uint32_t k = 0; k < K; ++k) { o_ids.push_back(int32_t(idx[k])); o_lp.push_back(float(lp[idx[k]] - lz)); }
            output.tail_logprobs.push_back(ie::q27_ppl::tail_logprob(lp,
                std::span<const int32_t, K>(o_ids.data() + i * K, K), lz));
        }
        if (!r_ids.empty()) {
            const int32_t* ri = r_ids.data() + i * K; const float* rl = r_lp.data() + i * K;
            // Reuse the output tail when both modes select the same bucket.
            const bool same_bucket = !ref_out.empty() && std::is_permutation(ri, ri + K, o_ids.data() + i * K);
            const double tail = same_bucket ? output.tail_logprobs.back() :
                ie::q27_ppl::tail_logprob(lp, std::span<const int32_t, K>(ri, K), lz);
            kl += ie::q27_ppl::grouped_kl(std::span<const int32_t, K>(ri, K),
                std::span<const float, K>(rl, K), reference.tail_logprobs[i], lp, lz, tail);
            uint32_t b = 0; for (uint32_t v = 1; v < V; ++v) if (lp[v] > lp[b]) b = v;
            top_same += int32_t(b) == ri[0];
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ref_out.empty()) {
        if (auto m = ie::q27_ppl::write_reference_atomic(ref_out, identity, output); !m.empty()) {
            std::fprintf(stderr, "reference output %s: %s\n", ref_out.c_str(), m.c_str()); return 1;
        }
    }
    std::printf("RESULT %s: %llu tokens, %s, perplexity %.4f (NLL %.5f), %.1f tok/s", gguf.substr(gguf.find_last_of('/') + 1).c_str(), (unsigned long long)n,
                tp ? "tensor parallel" : "layer split", std::exp(nll / double(n)), nll / double(n), double(n) / s);
    if (!r_ids.empty()) std::printf(", KL from the reference %.5f nats, same top token %.2f %%", kl / double(n), 100.0 * double(top_same) / double(n));
    std::printf("\n");
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) { std::fprintf(stderr, "RESULT output failed\n"); return 1; }
    return 0;
} catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "arguments: %s\n", e.what()); return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ie-q27-ppl: %s\n", e.what()); return 1;
}
