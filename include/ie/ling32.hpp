// SPDX-License-Identifier: Apache-2.0
// Ling-3.2-air (config.json model_type "bailing_moe_v3_vl", text tower "bailing_hybrid"): 42 layers, hidden 2560,
// 35 KDA (kernel delta attention, a recurrent linear attention with a per-head 128x128 state) layers and 7 MLA
// layers (L = 5, 11, .., 41; RoPE on 64 of 192 q/k dims, head-wise sigmoid output gate), dense SwiGLU in layers 0-1,
// MoE (512 experts, top-8 of the top-4 of 8 groups, sigmoid + bias router, one shared expert) in layers 2..41.
// The directory holds FP8 e4m3 weights with a float32 scale per 128x128 block: W[n,k] = e4m3(w8[n,k]) * s[n/128,k/128].
//
// Storage (text only; the vision tower and the MTP layer 42 are not loaded):
//   * every non-expert matrix is dequantised on the host to fp16 and resident on a card (BF16 vectors and the
//     small BF16 matrices -- router, beta, MLA gate -- as fp32); the embedding table stays on the host (mmap);
//   * the KDA projections (q, k, v, f, g, o: the bulk of the dense bytes) stay FP8 codes + block scales on the card,
//     decoded in the kernel like the experts (a lane reads 4 consecutive codes as one word);
//   * the experts are read at load into pinned host memory, one contiguous record each (Options::pin_experts);
//     without it: the 20,480 experts stay in the mmapped shards as FP8; each MoE layer has a slot cache on its card (a slot =
//     one expert's FP8 codes + its three scale grids, 5.9 MB), filled on a miss, evicted LRU; the expert kernels
//     decode e4m3 and apply the block scales in fp32 (exactly the dequantised weights, no fp16 rounding);
//   * with two cards the layers are split in two halves (one hand-over of the hidden state per chunk).
// Activations and all state (KDA states, conv tails, MLA keys / values) are fp32.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ie {

struct Ling32Config {
    uint32_t n_layer = 42, hidden = 2560, n_head = 32, vocab = 157184;
    uint32_t inter = 6144, moe_inter = 768, shared_inter = 768, first_dense = 2;
    uint32_t n_expert = 512, top_k = 8, n_group = 8, topk_group = 4;
    uint32_t kv_rank = 512, nope = 128, rope = 64, v_dim = 128;   // MLA
    uint32_t kda_dim = 128, conv_k = 4, layer_group = 6;          // KDA; MLA iff (L + 1) % layer_group == 0
    float    eps = 1e-6f, rope_theta = 6e6f, routed_scale = 2.5f, kda_lower_bound = -5.0f;
    std::vector<float> expert_limit, shared_limit;                // per layer; 0 = no clamp
    std::vector<int32_t> stop_ids{156892, 156895};

    bool is_mla(uint32_t L) const { return (L + 1) % layer_group == 0; }
    bool is_moe(uint32_t L) const { return L >= first_dense; }
};

// config.json text -> cfg. Empty on success.
std::string ling32_parse_config(const std::string& json_text, Ling32Config& cfg);

// Group-limited top-k routing of one token (host): logits [n_expert] -> ids [top_k] (descending biased score),
// weights [top_k] = sigmoid(logit) / sum * routed_scale (the UNBIASED scores, normalised).
void ling32_route(const Ling32Config& cfg, const float* logits, const float* bias, int32_t* ids, float* weights);

// The chat prompt of chat_template.jinja for a plain conversation (no tools): `system` may be empty.
std::string ling32_render_prompt(const std::string& system, const std::string& user, bool thinking);

struct Ling32Dump {
    std::vector<float>   resid;       // [n_layer, hidden]: the residual stream after each layer, last position
    std::vector<float>   final_norm;  // [hidden]
    std::vector<float>   logits;      // [vocab]
    std::vector<int32_t> moe_ids;     // [n_layer, top_k]; -1 in the dense layers
    std::vector<float>   moe_weights; // [n_layer, top_k]
    // optional sub-block taps at the last position (for bisecting): after attention / after FFN is resid itself
    std::vector<float>   after_attn;  // [n_layer, hidden]
};

struct Ling32Stats {
    uint64_t expert_hits = 0, expert_misses = 0;
    double   upload_s = 0, route_s = 0;
    double   pin_s = 0;            // the load's read of the experts into pinned host memory
    uint64_t pin_bytes = 0;        // 0: the experts are served from the mmapped shards
    uint64_t dense_bytes[2] = {0, 0}, slot_bytes[2] = {0, 0}, other_bytes[2] = {0, 0};
    uint32_t slots_per_layer[2] = {0, 0};
};

class Ling32Model {
public:
    struct Options {
        int    gpus     = 1;       // 1 or 2 (layer split)
        int    ctx      = 4096;    // MLA key/value cache positions
        int    chunk    = 32;      // tokens per forward chunk (T)
        // tokens per forward group: eval runs a group's chunks layer by layer and a layer's routed experts once for the
        // whole group (an expert uploaded at most once per layer per group); the hidden rows are [group, hidden] fp32
        int    group    = 16384;
        double vram_gb  = 30.0;    // per-card budget (GiB) for weights + slots + state
        bool   verbose  = true;
        // every expert as one contiguous record in pinned host memory (host USM, 126 GB), read at load: a slot miss
        // is one queued copy at the PCIe rate. Falls back to the mmapped shards when the host has not that much
        // memory available (+ 30 GB). IE_LING32_PIN=0/1 overrides.
        bool   pin_experts = true;
    };

    Ling32Model();
    ~Ling32Model();
    Ling32Model(const Ling32Model&) = delete;
    Ling32Model& operator=(const Ling32Model&) = delete;

    std::string load(const std::string& dir, const Options& opt);
    const Ling32Config& config() const;
    void reset();                  // a new conversation: zero KDA states + conv tails, forget the MLA cache
    int  n_past() const;
    // The KDA layers are recurrent: the model can only return to a position whose state was kept. snapshot() keeps
    // the state at n_past() (one snapshot, 73 MB on the cards; reset() drops it). rewind(pos): true when pos is
    // n_past() (nothing to do), 0 (reset) or snapshot_pos() (restored; the snapshot stays).
    void snapshot();
    int  snapshot_pos() const;     // -1: none
    bool rewind(int pos);

    // Feeds n tokens after the current position. logits (optional): the last token's [vocab]. dump (optional):
    // taps at the last token. Empty string on success.
    std::string eval(const int32_t* ids, int n, std::vector<float>* logits, Ling32Dump* dump = nullptr);
    // Same, but returns only the argmax of the last token's logits (computed on the card).
    std::string eval_greedy(const int32_t* ids, int n, int32_t& next);

    const Ling32Stats& stats() const;
    void prof_print();             // IE_LING32_PROF=1: the per-phase wall time since the last call (stderr)

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ie
