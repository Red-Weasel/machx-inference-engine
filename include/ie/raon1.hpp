// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini (GGUF general.architecture "raon1"; KRAFTON, Apache-2.0): 25 layers, hidden 2560, 40 heads.
//   * 18 RDA layers (head_count_kv 0): a recurrent linear attention with a 128x128 state per head, separate q / k / v
//     short convolutions (width 4), a low-rank forget gate (ssm_f_a -> ssm_f_b, bounded below by kda.gate_lower_bound),
//     a beta and a write gate (ssm_rda) per head, a gated RMS-normed output (ssm_g, ssm_norm);
//   * 7 MLA layers (head_count_kv 1): q and kv latents (ranks 576 / 512, RMS-normed with the latent epsilon), keys of
//     128 + 64 dims WITHOUT RoPE, attention over the 512-wide latent, a sigmoid output gate (attn_gate);
//   * layer 0 a dense SwiGLU-style FFN, layers 1..24 MoE (128 experts, 6 used, sigmoid router with a selection bias,
//     one shared expert), the SiTU activation (situ_beta, situ_linear_beta);
//   * 4-stream hyper-connections (mHC) around attention and FFN in every layer (hc_*_fn / base / scale);
//   * optional reasoning-effort steering: a vector per steered MoE layer scaled by the chosen effort's alpha.
// Reference: llama.cpp src/models/raon1-mini.cpp (upstream #32176). This header holds the settings and the load-time
// checks only; nothing here touches a GPU.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ie {

class GgufReader;

struct Raon1Config {
    uint32_t n_layer = 0, hidden = 0, n_head = 0, vocab = 0, ctx = 0;
    uint32_t ffn = 0;                                  // the dense layers' FFN width
    uint32_t n_expert = 0, top_k = 0, expert_ffn = 0, n_shared = 0, first_dense = 0, gating = 0;
    float    expert_scale = 1.0f;
    bool     expert_norm = false;
    float    eps = 0.0f, latent_eps = 0.0f;
    uint32_t kda_dim = 0, conv_k = 0, f_rank = 0;       // RDA: head size, conv width, forget-gate rank
    float    kda_lower_bound = -INFINITY;               // kda.gate_lower_bound (no bound when absent, as llama.cpp)
    uint32_t q_rank = 0, kv_rank = 0, key_mla = 0, value_mla = 0, rope_dims = 0;   // MLA (rope_dims: unrotated)
    uint32_t key_len = 0, value_len = 0;                // attention.key_length / value_length (the absorbed MLA)
    uint32_t hc = 0;                                    // hyper-connection streams
    float    hc_eps = 0.0f, hc_magnitude = 0.0f;
    float    situ_beta = 0.0f, situ_linear_beta = 0.0f;
    std::vector<uint8_t> is_mla;                        // [n_layer]: head_count_kv == 1
    // reasoning effort (empty = no steering)
    std::vector<std::string> effort_names;
    std::vector<float>       effort_alpha;
    std::vector<uint32_t>    effort_layers;
    int32_t                  effort_default = -1;       // index into effort_names, -1 = none given

    uint32_t d_inner() const { return kda_dim * n_head; }        // RDA q / k / v width
    uint32_t hc_mix() const { return 2 * hc + (hc - 1) * (hc - 1); }   // selector width per mHC site
    bool     is_moe(uint32_t L) const { return L >= first_dense; }
    bool     steered(uint32_t L) const;
};

// The header's settings -> cfg, with llama.cpp's checks (load_arch_hparams). Empty on success.
std::string raon1_config_from_gguf(const GgufReader& g, Raon1Config& cfg);

// Every tensor the model needs, by name and shape (GGUF order, first dimension fastest), and no other tensor; vectors,
// norms, biases, the convolutions and the mHC base / scale must be F32 (the forward pass reads them as such). The
// matrices may have any type here: which types the kernels take is checked where they are loaded. Empty on success.
std::string raon1_check_tensors(const GgufReader& g, const Raon1Config& cfg);

}  // namespace ie
