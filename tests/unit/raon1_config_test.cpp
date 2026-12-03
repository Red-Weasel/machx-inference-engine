// tests/unit/raon1_config_test.cpp -- Raon-1 mini's settings and tensor check (include/ie/raon1.hpp). Host only.
//
// 1. A tiny raon1 file written here (3 layers: RDA + dense FFN, MLA + MoE, RDA + MoE with effort steering; every tensor
//    F32 zeros, the shapes written out by hand, not taken from the code under test) must pass, and each of 14 broken
//    copies (a missing, extra, reshaped or F16 tensor; a bad setting) must fail with its own message.
// 2. The real Raon-1 mini GGUF (argv[1] or IE_RAON_GGUF), if given: the settings llama.cpp prints for it, all 736 tensors
//    and the bytes per type. Exit 77 when the real file is not given and part 1 passed.
#include "ie/gguf.hpp"
#include "ie/gguf_writer.hpp"
#include "ie/raon1.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++fails; std::printf("  [FAIL] %s\n", what.c_str()); }
}

struct Spec { std::string name; std::vector<uint64_t> shape; ie::DType dt = ie::DType::kF32; };

// The tiny model: H 8, 2 heads, RDA head 16 (inner 32), forget rank 4, 2 mHC streams (mix 5), MLA q rank 4, kv rank 6,
// key 5 (3 + 2 unrotated), value 3; vocab 10, dense FFN 12, 4 experts (2 used) of width 4, one shared.
std::vector<Spec> tiny_tensors() {
    std::vector<Spec> t = {{"token_embd.weight", {8, 10}}, {"output_norm.weight", {8}}, {"output.weight", {8, 10}}};
    for (int L = 0; L < 3; ++L) {
        const std::string b = "blk." + std::to_string(L) + ".";
        t.push_back({b + "attn_norm.weight", {8}});
        t.push_back({b + "ffn_norm.weight", {8}});
        for (const char* s : {"attn", "ffn"}) {
            t.push_back({b + "hc_" + s + "_fn.weight", {16, 5}});
            t.push_back({b + "hc_" + s + "_base.weight", {5}});
            t.push_back({b + "hc_" + s + "_scale.weight", {4}});
        }
        if (L != 1) {   // RDA
            for (const char* s : {"q", "k", "v"}) t.push_back({b + "ssm_conv1d_" + s + ".weight", {4, 1, 32, 1}});
            for (const char* s : {"q", "k", "v"}) t.push_back({b + "attn_" + s + ".weight", {8, 32}});
            t.push_back({b + "ssm_f_a.weight", {8, 4}});
            t.push_back({b + "ssm_f_b.weight", {4, 32}});
            t.push_back({b + "ssm_beta.weight", {8, 2}});
            t.push_back({b + "ssm_rda.weight", {8, 2}});
            t.push_back({b + "ssm_a", {2}});
            t.push_back({b + "ssm_dt.bias", {32}});
            t.push_back({b + "ssm_g.weight", {8, 32}});
            t.push_back({b + "ssm_norm.weight", {16}});
            t.push_back({b + "attn_output.weight", {32, 8}});
        } else {        // MLA
            t.push_back({b + "attn_q_a_norm.weight", {4}});
            t.push_back({b + "attn_kv_a_norm.weight", {6}});
            t.push_back({b + "attn_q_a.weight", {8, 4}});
            t.push_back({b + "attn_q_b.weight", {4, 10}});
            t.push_back({b + "attn_kv_a_mqa.weight", {8, 8}});
            t.push_back({b + "attn_k_b.weight", {3, 6, 2}});
            t.push_back({b + "attn_v_b.weight", {6, 3, 2}});
            t.push_back({b + "attn_gate.weight", {8, 6}});
            t.push_back({b + "attn_output.weight", {6, 8}});
        }
        if (L == 0) {
            t.push_back({b + "ffn_gate.weight", {8, 12}});
            t.push_back({b + "ffn_down.weight", {12, 8}});
            t.push_back({b + "ffn_up.weight", {8, 12}});
        } else {
            t.push_back({b + "ffn_gate_inp.weight", {8, 4}});
            t.push_back({b + "exp_probs_b.bias", {4}});
            t.push_back({b + "ffn_gate_exps.weight", {8, 4, 4}});
            t.push_back({b + "ffn_down_exps.weight", {4, 8, 4}});
            t.push_back({b + "ffn_up_exps.weight", {8, 4, 4}});
            t.push_back({b + "ffn_gate_shexp.weight", {8, 4}});
            t.push_back({b + "ffn_down_shexp.weight", {4, 8}});
            t.push_back({b + "ffn_up_shexp.weight", {8, 4}});
            if (L == 2) t.push_back({b + "ffn_effort_steer.weight", {8}});
        }
    }
    return t;
}

struct Tiny {
    std::map<std::string, std::function<void(ie::GgufWriter&)>> kv;   // key -> writer; erase or replace to break one
    std::vector<Spec> tensors = tiny_tensors();
    Tiny() {
        auto u = [&](const char* k, uint32_t v) { kv[k] = [=](ie::GgufWriter& w) { w.kv_u32(k, v); }; };
        auto f = [&](const char* k, float v) { kv[k] = [=](ie::GgufWriter& w) { w.kv_f32(k, v); }; };
        kv["general.architecture"] = [](ie::GgufWriter& w) { w.kv_string("general.architecture", "raon1"); };
        u("raon1.block_count", 3); u("raon1.context_length", 64); u("raon1.embedding_length", 8); u("raon1.feed_forward_length", 12);
        u("raon1.attention.head_count", 2); f("raon1.attention.layer_norm_rms_epsilon", 1e-5f);
        u("raon1.expert_count", 4); u("raon1.expert_used_count", 2); u("raon1.expert_gating_func", 2);
        u("raon1.attention.key_length", 8); u("raon1.attention.value_length", 6); u("raon1.vocab_size", 10);
        kv["raon1.attention.head_count_kv"] = [](ie::GgufWriter& w) { w.kv_i32_array("raon1.attention.head_count_kv", {0, 1, 0}); };
        u("raon1.ssm.conv_kernel", 4); u("raon1.ssm.time_step_rank", 4); u("raon1.kda.head_dim", 16); f("raon1.kda.gate_lower_bound", -5.0f);
        u("raon1.attention.q_lora_rank", 4); u("raon1.attention.kv_lora_rank", 6); u("raon1.rope.dimension_count", 2);
        u("raon1.attention.key_length_mla", 5); u("raon1.attention.value_length_mla", 3); f("raon1.attention.latent_norm_rms_epsilon", 1e-6f);
        u("raon1.expert_feed_forward_length", 4); u("raon1.expert_shared_count", 1); u("raon1.leading_dense_block_count", 1);
        f("raon1.expert_weights_scale", 1.0f);
        kv["raon1.expert_weights_norm"] = [](ie::GgufWriter& w) { w.kv_bool("raon1.expert_weights_norm", true); };
        f("raon1.activation.situ_beta", 4.0f); f("raon1.activation.situ_linear_beta", 25.0f);
        u("raon1.hyper_connection.count", 2); f("raon1.hyper_connection.epsilon", 1e-5f); f("raon1.hyper_connection.magnitude", 2.0f);
        kv["raon1.reasoning_effort.layers"] = [](ie::GgufWriter& w) { w.kv_i32_array("raon1.reasoning_effort.layers", {2}); };
        kv["raon1.reasoning_effort.names"] = [](ie::GgufWriter& w) { w.kv_string_array("raon1.reasoning_effort.names", {"low", "high"}); };
        kv["raon1.reasoning_effort.alpha"] = [](ie::GgufWriter& w) { w.kv_f32_array("raon1.reasoning_effort.alpha", {0.3f, 0.0f}); };
        kv["raon1.reasoning_effort.default"] = [](ie::GgufWriter& w) { w.kv_string("raon1.reasoning_effort.default", "high"); };
    }
    // Write, open, parse, check: "" when both pass, else the first error.
    std::string run(const std::string& path, ie::Raon1Config* out = nullptr) const {
        ie::GgufWriter w;
        for (const auto& [k, fn] : kv) fn(w);
        std::vector<std::vector<uint8_t>> bufs;
        for (const auto& s : tensors) {
            uint64_t n = 1; for (auto d : s.shape) n *= d;
            bufs.emplace_back(n * (s.dt == ie::DType::kF16 ? 2 : 4), 0);
            w.tensor(s.name, s.dt, s.shape, bufs.back().data(), bufs.back().size());
        }
        if (auto e = w.write(path); !e.empty()) return "write: " + e;
        ie::GgufReader g;
        if (auto e = g.open(path); !e.empty()) return "open: " + e;
        ie::Raon1Config c;
        if (auto e = ie::raon1_config_from_gguf(g, c); !e.empty()) return e;
        if (out) *out = c;
        return ie::raon1_check_tensors(g, c);
    }
};

void tiny_cases(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    {
        ie::Raon1Config c;
        const std::string e = Tiny().run(path, &c);
        expect(e.empty(), "the tiny model fails: " + e);
        expect(c.n_layer == 3 && c.is_mla == std::vector<uint8_t>{0, 1, 0} && c.d_inner() == 32 && c.hc_mix() == 5, "tiny settings");
        expect(c.effort_default == 1 && c.steered(2) && !c.steered(1) && c.kda_lower_bound == -5.0f, "tiny effort / lower bound");
    }
    struct Case { const char* what; std::function<void(Tiny&)> brk; const char* want; };
    const Case cases[] = {
        {"a tensor missing", [](Tiny& t) { std::erase_if(t.tensors, [](const Spec& s) { return s.name == "blk.1.attn_k_b.weight"; }); }, "missing tensor blk.1.attn_k_b.weight"},
        {"an extra tensor", [](Tiny& t) { t.tensors.push_back({"blk.0.attn_gate.weight", {8, 6}}); }, "unexpected tensor blk.0.attn_gate.weight"},
        {"a wrong shape", [](Tiny& t) { for (auto& s : t.tensors) if (s.name == "blk.2.ffn_down_exps.weight") s.shape = {8, 4, 4}; }, "blk.2.ffn_down_exps.weight has shape"},
        {"a 1 too many in the middle", [](Tiny& t) { for (auto& s : t.tensors) if (s.name == "blk.0.ssm_beta.weight") s.shape = {8, 1, 2}; }, "blk.0.ssm_beta.weight has shape"},
        {"an F16 norm", [](Tiny& t) { for (auto& s : t.tensors) if (s.name == "blk.1.attn_kv_a_norm.weight") s.dt = ie::DType::kF16; }, "expected F32"},
        {"a missing steering vector", [](Tiny& t) { std::erase_if(t.tensors, [](const Spec& s) { return s.name == "blk.2.ffn_effort_steer.weight"; }); }, "missing tensor blk.2.ffn_effort_steer.weight"},
        {"only RDA layers", [](Tiny& t) { t.kv["raon1.attention.head_count_kv"] = [](ie::GgufWriter& w) { w.kv_i32_array("raon1.attention.head_count_kv", {0, 0, 0}); }; }, "needs both RDA and MLA"},
        {"two KV heads", [](Tiny& t) { t.kv["raon1.attention.head_count_kv"] = [](ie::GgufWriter& w) { w.kv_i32_array("raon1.attention.head_count_kv", {0, 2, 0}); }; }, "must have one KV head"},
        {"9 mHC streams", [](Tiny& t) { t.kv["raon1.hyper_connection.count"] = [](ie::GgufWriter& w) { w.kv_u32("raon1.hyper_connection.count", 9); }; }, "is not in [2, 8]"},
        {"value length != kv rank", [](Tiny& t) { t.kv["raon1.attention.value_length"] = [](ie::GgufWriter& w) { w.kv_u32("raon1.attention.value_length", 5); }; }, "is not kv_lora_rank"},
        {"steering a dense layer", [](Tiny& t) { t.kv["raon1.reasoning_effort.layers"] = [](ie::GgufWriter& w) { w.kv_i32_array("raon1.reasoning_effort.layers", {0}); }; }, "is not a MoE layer"},
        {"an unknown default effort", [](Tiny& t) { t.kv["raon1.reasoning_effort.default"] = [](ie::GgufWriter& w) { w.kv_string("raon1.reasoning_effort.default", "max"); }; }, "is not an effort"},
        {"a missing setting", [](Tiny& t) { t.kv.erase("raon1.activation.situ_beta"); }, "missing key raon1.activation.situ_beta"},
        {"another architecture", [](Tiny& t) { t.kv["general.architecture"] = [](ie::GgufWriter& w) { w.kv_string("general.architecture", "kimi-linear"); }; }, "is not \"raon1\""},
    };
    int n = 0;
    for (const auto& c : cases) {
        Tiny t;
        c.brk(t);
        const std::string e = t.run(path);
        expect(e.find(c.want) != std::string::npos, std::string(c.what) + ": got \"" + e + "\", want \"" + c.want + "\"");
        ++n;
    }
    std::printf("tiny model: valid + %d broken copies checked\n", n);
    ::unlink(path.c_str());
}

void real_file(const char* path) {
    ie::GgufReader g;
    if (auto e = g.open(path); !e.empty()) { expect(false, std::string("cannot open ") + path + ": " + e); return; }
    ie::Raon1Config c;
    const std::string e = ie::raon1_config_from_gguf(g, c);
    expect(e.empty(), "settings: " + e);
    if (!e.empty()) return;
    // the header's values (gguf-py's gguf_dump.py on raon-1-mini-Q4_K_M.gguf, 2026-12-02)
    std::vector<uint32_t> mla;
    for (uint32_t L = 0; L < c.n_layer; ++L) if (c.is_mla[L]) mla.push_back(L);
    expect(c.n_layer == 25 && c.hidden == 2560 && c.n_head == 40 && c.vocab == 259840 && c.ffn == 12032, "sizes");
    expect(c.n_expert == 128 && c.top_k == 6 && c.expert_ffn == 1088 && c.n_shared == 1 && c.first_dense == 1 && c.expert_norm, "experts");
    expect(c.kda_dim == 128 && c.conv_k == 4 && c.f_rank == 128 && c.kda_lower_bound == -5.0f && c.d_inner() == 5120, "RDA");
    expect(c.q_rank == 576 && c.kv_rank == 512 && c.key_mla == 192 && c.value_mla == 128 && c.rope_dims == 64, "MLA");
    expect(c.hc == 4 && c.hc_mix() == 17 && c.hc_magnitude == 2.0f && c.situ_beta == 4.0f && c.situ_linear_beta == 25.0f, "mHC / SiTU");
    expect(mla.size() == 7, "7 MLA layers");
    expect(c.effort_names.size() == 5 && c.effort_layers == std::vector<uint32_t>{12, 14, 16, 18, 20} && c.effort_default == 2, "effort");
    const std::string t = ie::raon1_check_tensors(g, c);
    expect(t.empty(), "tensors: " + t);
    std::map<std::string, std::pair<int, double>> by;
    for (const auto& ti : g.tensors()) { auto& b = by[std::string(ie::type_name(ti.dtype))]; ++b.first; b.second += double(ti.nbytes); }
    std::printf("real file: %llu tensors, MLA layers:", (unsigned long long)g.n_tensors());
    for (auto L : mla) std::printf(" %u", L);
    std::printf("\n");
    for (const auto& [k, v] : by) std::printf("  %-5s %4d tensors %8.3f GiB\n", k.c_str(), v.first, v.second / (1u << 30));
}

}  // namespace

int main(int argc, char** argv) {
    const char* tmp = std::getenv("TMPDIR");
    char dir[256];
    std::snprintf(dir, sizeof dir, "%s/raon1_config_test.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!::mkdtemp(dir)) { std::printf("mkdtemp failed\n"); return 1; }
    tiny_cases(dir);
    ::rmdir(dir);
    const char* path = argc > 1 ? argv[1] : std::getenv("IE_RAON_GGUF");
    if (path && *path) real_file(path);
    std::printf("raon1_config_test: %s (%d failures%s)\n", fails ? "FAILED" : "OK", fails, path && *path ? "" : "; real file SKIPPED");
    return fails ? 1 : (path && *path ? 0 : 77);
}
