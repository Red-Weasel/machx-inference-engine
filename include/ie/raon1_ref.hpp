// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini: a plain float32 forward pass on the host, the numerical reference for the GPU path. It follows llama.cpp's
// src/models/raon1-mini.cpp graph (the unfused branches) op for op: mHC pre / post mixes, RDA (gated delta rule with a
// separate write gate) and MLA (absorbed, no RoPE) attention, SiTU FFNs, the sigmoid router, effort steering, the mean of
// the streams before the final norm. Weights are dequantized row by row from the GGUF with the ggml-exact host decoders
// (dequant_ref.hpp); only the experts a token picks are read. Slow (seconds per token); for short prompts only.
#pragma once

#include "ie/raon1.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ie {

class GgufReader;

struct Raon1RefDump {
    uint32_t           n_tokens = 0;
    std::vector<float> l_out;        // [n_layer][n_tokens][hc][hidden]: the streams after each layer (llama.cpp "l_out-L")
    std::vector<float> result_norm;  // [n_tokens][hidden]: the normed mean of the streams ("result_norm")
    std::vector<float> logits;       // [vocab]: the last token's ("result_output", last row)
    std::vector<int32_t> experts;    // [n_layer][n_tokens][top_k]: the chosen experts (-1 in dense layers)
    // [n_tokens][...] under llama.cpp's callback names: attn_norm-L, hc_attn_out-L ([T][hc][hidden]), ffn_norm-L
    std::map<std::string, std::vector<float>> taps;
};

struct Raon1RefOptions {
    float    effort_alpha = 0.0f;   // the steering scale (0 = none; llama.cpp's server uses the effort's alpha, "high" = 0.05 here)
    unsigned threads = 0;           // 0 = hardware concurrency
    // Round every matrix input as ggml's CPU backend does before its dot products (Q8_K for K-quant weights, Q8_0 with an
    // fp16 scale for Q8_0 / Q5_0, bf16 for BF16) and MLA's k and v to fp16 (the f16 cache its flash attention reads; q stays
    // f32), to compare with llama.cpp's CPU numbers closely. Off: everything is float32 (the reference proper).
    bool     ggml_cpu_rounding = false;
    // [n_layer][n_tokens][top_k] experts to use instead of the router's choice (-1 entries in dense layers are ignored),
    // e.g. llama.cpp's, to compare past a near-tie in the routing. The weights still come from this pass's router.
    const std::vector<int32_t>* force_experts = nullptr;
    // [n_layer][n_tokens][hc][hidden] streams (e.g. llama.cpp's l_out-L): layer L >= 1 and the head start from entry L - 1
    // (the head from the last) instead of this pass's own, so each layer's difference is that layer's alone.
    const std::vector<float>* layer_inputs = nullptr;
};

// One prompt from an empty state. Empty on success.
std::string raon1_ref_forward(const GgufReader& g, const Raon1Config& c, const std::vector<int32_t>& ids, const Raon1RefOptions& opt,
                              Raon1RefDump& out);

}  // namespace ie
