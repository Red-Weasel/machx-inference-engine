// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini: the GGUF header's settings and the tensor check (include/ie/raon1.hpp). Host only.
#include "ie/raon1.hpp"

#include "ie/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace ie {

namespace {

std::string fmt(const char* f, auto... a) {
    char b[512];
    std::snprintf(b, sizeof b, f, a...);
    return b;
}

bool is_int(GgufValueType t) {
    using T = GgufValueType;
    return t == T::kU8 || t == T::kI8 || t == T::kU16 || t == T::kI16 || t == T::kU32 || t == T::kI32 || t == T::kU64 || t == T::kI64;
}

// One whole number in [0, 2^32): an integer key, never a float or a string.
std::string get_u32(const GgufReader& g, const std::string& key, uint32_t& out, bool required = true) {
    const KvRef* kv = g.find_kv(key);
    if (!kv) return required ? "missing key " + key : std::string();
    if (!is_int(kv->type)) return key + " is not an integer";
    const int64_t v = kv->as_int();
    if (v < 0 || v > int64_t(UINT32_MAX)) return fmt("%s = %lld is out of range", key.c_str(), (long long)v);
    out = uint32_t(v);
    return {};
}

std::string get_f32(const GgufReader& g, const std::string& key, float& out, bool required = true) {
    const KvRef* kv = g.find_kv(key);
    if (!kv) return required ? "missing key " + key : std::string();
    if (kv->type != GgufValueType::kF32 && kv->type != GgufValueType::kF64) return key + " is not a float";
    out = float(kv->as_float());
    if (!std::isfinite(out)) return key + " is not finite";
    return {};
}

// An integer array as uint32 values (each element in range).
std::string get_u32_array(const GgufReader& g, const std::string& key, std::vector<uint32_t>& out) {
    const KvRef* kv = g.find_kv(key);
    if (!kv) return "missing key " + key;
    if (kv->type != GgufValueType::kArray || !is_int(kv->inner_type)) return key + " is not an integer array";
    out.clear();
    for (uint64_t i = 0; i < kv->n_array; ++i) {
        int64_t v = 0;
        switch (kv->inner_type) {
            case GgufValueType::kI32: v = kv->as_pod_array<int32_t>()[i]; break;
            case GgufValueType::kU32: v = kv->as_pod_array<uint32_t>()[i]; break;
            case GgufValueType::kI64: v = kv->as_pod_array<int64_t>()[i]; break;
            case GgufValueType::kU64: v = int64_t(kv->as_pod_array<uint64_t>()[i]); break;
            case GgufValueType::kI16: v = kv->as_pod_array<int16_t>()[i]; break;
            case GgufValueType::kU16: v = kv->as_pod_array<uint16_t>()[i]; break;
            case GgufValueType::kI8:  v = kv->as_pod_array<int8_t>()[i]; break;
            default:                  v = kv->as_pod_array<uint8_t>()[i]; break;
        }
        if (v < 0 || v > int64_t(UINT32_MAX)) return fmt("%s[%llu] = %lld is out of range", key.c_str(), (unsigned long long)i, (long long)v);
        out.push_back(uint32_t(v));
    }
    return {};
}

}  // namespace

bool Raon1Config::steered(uint32_t L) const {
    return std::find(effort_layers.begin(), effort_layers.end(), L) != effort_layers.end();
}

std::string raon1_config_from_gguf(const GgufReader& g, Raon1Config& c) {
    c = Raon1Config{};
    const KvRef* arch = g.find_kv("general.architecture");
    if (!arch || arch->as_string() != "raon1") return "raon1: general.architecture is not \"raon1\"";
    const std::string p = "raon1.";
    std::string e;
    auto u = [&](const char* k, uint32_t& v, bool req = true) { if (e.empty()) e = get_u32(g, p + k, v, req); };
    auto f = [&](const char* k, float& v, bool req = true) { if (e.empty()) e = get_f32(g, p + k, v, req); };
    u("block_count", c.n_layer); u("embedding_length", c.hidden); u("attention.head_count", c.n_head);
    u("context_length", c.ctx); u("feed_forward_length", c.ffn);
    u("expert_count", c.n_expert); u("expert_used_count", c.top_k); u("expert_feed_forward_length", c.expert_ffn);
    u("expert_shared_count", c.n_shared); u("leading_dense_block_count", c.first_dense); u("expert_gating_func", c.gating);
    f("expert_weights_scale", c.expert_scale);
    f("attention.layer_norm_rms_epsilon", c.eps); f("attention.latent_norm_rms_epsilon", c.latent_eps);
    u("kda.head_dim", c.kda_dim); u("ssm.conv_kernel", c.conv_k); u("ssm.time_step_rank", c.f_rank);
    f("kda.gate_lower_bound", c.kda_lower_bound, false);
    u("attention.q_lora_rank", c.q_rank); u("attention.kv_lora_rank", c.kv_rank);
    u("attention.key_length_mla", c.key_mla); u("attention.value_length_mla", c.value_mla); u("rope.dimension_count", c.rope_dims);
    u("attention.key_length", c.key_len); u("attention.value_length", c.value_len);
    u("hyper_connection.count", c.hc); f("hyper_connection.epsilon", c.hc_eps); f("hyper_connection.magnitude", c.hc_magnitude);
    f("activation.situ_beta", c.situ_beta); f("activation.situ_linear_beta", c.situ_linear_beta);
    if (!e.empty()) return "raon1: " + e;
    if (const KvRef* kv = g.find_kv(p + "expert_weights_norm")) {
        if (kv->type != GgufValueType::kBool) return "raon1: expert_weights_norm is not a bool";
        c.expert_norm = kv->as_bool();
    } else return "raon1: missing key raon1.expert_weights_norm";
    // the vocabulary: vocab_size when present, else the token list (as llama.cpp)
    if (g.find_kv(p + "vocab_size")) { if (auto e2 = get_u32(g, p + "vocab_size", c.vocab); !e2.empty()) return "raon1: " + e2; }
    else if (const KvRef* t = g.find_kv("tokenizer.ggml.tokens"); t && t->type == GgufValueType::kArray) c.vocab = uint32_t(t->n_array);
    else return "raon1: no vocab_size and no tokenizer.ggml.tokens";

    if (c.n_layer == 0 || c.hidden == 0 || c.n_head == 0 || c.vocab == 0) return "raon1: block_count, embedding_length, head_count or the vocabulary is 0";
    std::vector<uint32_t> kvh;
    if (auto e2 = get_u32_array(g, p + "attention.head_count_kv", kvh); !e2.empty()) return "raon1: " + e2;
    if (kvh.size() != c.n_layer) return fmt("raon1: attention.head_count_kv has %zu entries for %u layers", kvh.size(), c.n_layer);
    c.is_mla.assign(c.n_layer, 0);
    uint32_t n_rda = 0;
    for (uint32_t L = 0; L < c.n_layer; ++L) {
        if (kvh[L] > 1) return fmt("raon1: MLA layers must have one KV head, layer %u has %u", L, kvh[L]);
        c.is_mla[L] = kvh[L] == 1;
        n_rda += kvh[L] == 0;
    }
    if (n_rda == 0 || n_rda == c.n_layer) return fmt("raon1: needs both RDA and MLA layers, got %u RDA of %u layers", n_rda, c.n_layer);

    // the checks llama.cpp's load_arch_hparams makes
    if (c.hc < 2 || c.hc > 8) return fmt("raon1: hyper_connection.count %u is not in [2, 8]", c.hc);
    if (c.conv_k != 4) return fmt("raon1: ssm.conv_kernel %u is not 4", c.conv_k);
    if (c.f_rank == 0) return "raon1: ssm.time_step_rank is 0";
    if (c.q_rank == 0 || c.kv_rank == 0) return "raon1: q_lora_rank or kv_lora_rank is 0";
    if (c.value_len != c.kv_rank) return fmt("raon1: the MLA value length %u is not kv_lora_rank %u", c.value_len, c.kv_rank);
    if (c.key_mla <= c.rope_dims) return fmt("raon1: the MLA key length %u is not larger than the RoPE dimension %u", c.key_mla, c.rope_dims);
    if (!(c.latent_eps > 0) || !(c.hc_eps > 0)) return "raon1: a normalization epsilon is not positive";
    if (!(c.hc_magnitude > 0)) return "raon1: hyper_connection.magnitude is not positive";
    if (!(c.situ_beta > 0) || !(c.situ_linear_beta > 0)) return "raon1: a SiTU beta is not positive";
    if (c.first_dense > c.n_layer) return fmt("raon1: leading_dense_block_count %u is larger than block_count %u", c.first_dense, c.n_layer);
    if (c.kda_dim != 16 && c.kda_dim != 32 && c.kda_dim != 64 && c.kda_dim != 128) return fmt("raon1: unsupported RDA head dimension %u (16, 32, 64 or 128)", c.kda_dim);
    // and the ones the forward pass needs that llama.cpp leaves to its graph
    if (c.top_k == 0 || c.top_k > c.n_expert) return fmt("raon1: expert_used_count %u is not in [1, expert_count %u]", c.top_k, c.n_expert);
    if (c.gating != 2) return fmt("raon1: expert_gating_func %u is not 2 (sigmoid)", c.gating);
    if (c.key_len != c.kv_rank + c.rope_dims) return fmt("raon1: attention.key_length %u is not kv_lora_rank + rope dims (%u)", c.key_len, c.kv_rank + c.rope_dims);

    // reasoning effort (optional): alphas, names (default low / medium / high), the steered layers, the default
    if (const KvRef* a = g.find_kv(p + "reasoning_effort.alpha")) {
        if (a->type != GgufValueType::kArray || a->inner_type != GgufValueType::kF32) return "raon1: reasoning_effort.alpha is not a float array";
        const auto al = a->as_pod_array<float>();
        c.effort_alpha.assign(al.begin(), al.end());
        if (const KvRef* n = g.find_kv(p + "reasoning_effort.names")) {
            if (n->type != GgufValueType::kArray || n->inner_type != GgufValueType::kString) return "raon1: reasoning_effort.names is not a string array";
            for (auto s : n->as_string_array()) c.effort_names.emplace_back(s);
        } else c.effort_names = {"low", "medium", "high"};
        if (auto e2 = get_u32_array(g, p + "reasoning_effort.layers", c.effort_layers); !e2.empty()) return "raon1: " + e2;
        if (c.effort_alpha.empty() || c.effort_alpha.size() > 8 || c.effort_names.size() != c.effort_alpha.size() || c.effort_layers.empty())
            return "raon1: reasoning_effort needs 1 to 8 named alphas and the steered layers";
        for (size_t i = 0; i < c.effort_alpha.size(); ++i) {
            if (!std::isfinite(c.effort_alpha[i]) || c.effort_alpha[i] < 0) return fmt("raon1: reasoning_effort alpha %g", double(c.effort_alpha[i]));
            if (c.effort_names[i].empty() || c.effort_names[i].size() >= 16) return "raon1: reasoning_effort name '" + c.effort_names[i] + "'";
        }
        if (const KvRef* d = g.find_kv(p + "reasoning_effort.default")) {
            const auto it = std::find(c.effort_names.begin(), c.effort_names.end(), std::string(d->as_string()));
            if (it == c.effort_names.end()) return "raon1: reasoning_effort default '" + std::string(d->as_string()) + "' is not an effort";
            c.effort_default = int32_t(it - c.effort_names.begin());
        }
        for (uint32_t L : c.effort_layers)
            if (L < c.first_dense || L >= c.n_layer) return fmt("raon1: reasoning_effort layer %u is not a MoE layer", L);
    }
    return {};
}

std::string raon1_check_tensors(const GgufReader& g, const Raon1Config& c) {
    struct Want { std::string name; std::vector<uint64_t> shape; bool f32; };
    std::vector<Want> want;
    auto add = [&](std::string n, std::vector<uint64_t> s, bool f32 = false) { want.push_back({std::move(n), std::move(s), f32}); };
    const uint64_t H = c.hidden, nh = c.n_head, di = c.d_inner(), hm = c.hc_mix();
    add("token_embd.weight", {H, c.vocab});
    add("output_norm.weight", {H}, true);
    add("output.weight", {H, c.vocab});
    for (uint32_t L = 0; L < c.n_layer; ++L) {
        const std::string b = "blk." + std::to_string(L) + ".";
        add(b + "attn_norm.weight", {H}, true);
        add(b + "ffn_norm.weight", {H}, true);
        for (const char* s : {"attn", "ffn"}) {
            add(b + "hc_" + s + "_fn.weight", {c.hc * H, hm});
            add(b + "hc_" + s + "_base.weight", {hm}, true);
            add(b + "hc_" + s + "_scale.weight", {4}, true);
        }
        if (!c.is_mla[L]) {
            for (const char* s : {"q", "k", "v"}) add(b + "ssm_conv1d_" + s + ".weight", {c.conv_k, 1, di}, true);
            for (const char* s : {"q", "k", "v"}) add(b + "attn_" + s + ".weight", {H, di});
            add(b + "ssm_f_a.weight", {H, c.f_rank});
            add(b + "ssm_f_b.weight", {c.f_rank, di});
            add(b + "ssm_beta.weight", {H, nh});
            add(b + "ssm_rda.weight", {H, nh});
            add(b + "ssm_a", {nh}, true);
            add(b + "ssm_dt.bias", {di}, true);
            add(b + "ssm_g.weight", {H, di});
            add(b + "ssm_norm.weight", {c.kda_dim}, true);
            add(b + "attn_output.weight", {di, H});
        } else {
            const uint64_t nope = c.key_mla - c.rope_dims;
            add(b + "attn_q_a_norm.weight", {c.q_rank}, true);
            add(b + "attn_kv_a_norm.weight", {c.kv_rank}, true);
            add(b + "attn_q_a.weight", {H, c.q_rank});
            add(b + "attn_q_b.weight", {c.q_rank, nh * c.key_mla});
            add(b + "attn_kv_a_mqa.weight", {H, uint64_t(c.kv_rank) + c.rope_dims});
            add(b + "attn_k_b.weight", {nope, c.kv_rank, nh});
            add(b + "attn_v_b.weight", {c.kv_rank, c.value_mla, nh});
            add(b + "attn_gate.weight", {H, nh * c.value_mla});
            add(b + "attn_output.weight", {nh * c.value_mla, H});
        }
        if (!c.is_moe(L)) {
            add(b + "ffn_gate.weight", {H, c.ffn});
            add(b + "ffn_down.weight", {c.ffn, H});
            add(b + "ffn_up.weight", {H, c.ffn});
        } else {
            const uint64_t E = c.n_expert, F = c.expert_ffn;
            add(b + "ffn_gate_inp.weight", {H, E});
            add(b + "exp_probs_b.bias", {E}, true);
            add(b + "ffn_gate_exps.weight", {H, F, E});
            add(b + "ffn_down_exps.weight", {F, H, E});
            add(b + "ffn_up_exps.weight", {H, F, E});
            if (c.n_shared) {
                add(b + "ffn_gate_shexp.weight", {H, F * c.n_shared});
                add(b + "ffn_down_shexp.weight", {F * c.n_shared, H});
                add(b + "ffn_up_shexp.weight", {H, F * c.n_shared});
            }
            if (c.steered(L)) add(b + "ffn_effort_steer.weight", {H}, true);
        }
    }
    for (const auto& w : want) {
        const GgufTensorInfo* t = g.find_tensor(w.name);
        if (!t) return "raon1: missing tensor " + w.name;
        // trailing 1s do not count (GGUF writes a 3-D convolution as 4 dims when ggml did)
        uint32_t nd = t->n_dims;
        while (nd > w.shape.size() && t->shape[nd - 1] == 1) --nd;
        bool ok = nd == w.shape.size();
        for (uint32_t i = 0; ok && i < nd; ++i) ok = t->shape[i] == w.shape[i];
        if (!ok) {
            std::string got, exp;
            for (uint32_t i = 0; i < t->n_dims; ++i) got += (i ? "," : "") + std::to_string(t->shape[i]);
            for (size_t i = 0; i < w.shape.size(); ++i) exp += (i ? "," : "") + std::to_string(w.shape[i]);
            return "raon1: tensor " + w.name + " has shape {" + got + "}, expected {" + exp + "}";
        }
        if (w.f32 && t->dtype != DType::kF32) return "raon1: tensor " + w.name + " is " + std::string(type_name(t->dtype)) + ", expected F32";
    }
    if (g.n_tensors() != want.size()) {
        for (const auto& t : g.tensors())
            if (std::none_of(want.begin(), want.end(), [&](const Want& w) { return w.name == t.name; }))
                return "raon1: unexpected tensor " + std::string(t.name);
        return fmt("raon1: %llu tensors, expected %zu (a name appears twice)", (unsigned long long)g.n_tensors(), want.size());
    }
    return {};
}

}  // namespace ie
