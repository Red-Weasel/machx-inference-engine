// SPDX-License-Identifier: Apache-2.0
// src/engine/raon1_engine.cpp -- Raon-1 mini (GGUF general.architecture "raon1") in the engine: load, the chat template,
// generate, parse. Text only. The runtime is Raon1Gpu (one card, include/ie/raon1_gpu.hpp); the tokenizer is the GGUF's
// ("raon": NFC + its split); the template is rendered natively (raon1_render_chat follows the GGUF's block for block);
// tool calls are Qwen's XML form, parsed by parse_chatml_xml_tool_calls.
//
// Prefix reuse: 18 of the 25 layers are recurrent, and v0 keeps no snapshot: a request whose prompt extends the tokens
// the model has read continues from there, any other request starts over.
#include "ie/raon1_engine.hpp"

#include "ie/deepseek41_generate.hpp"   // Ds41Generator::sample (the host sampler the other own-runtime models use)
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace ie {

namespace {
using ojson = nlohmann::ordered_json;

size_t utf8_complete(std::string_view s) {
    if (s.empty()) return 0;
    size_t i = s.size(), cont = 0;
    while (i > 0 && cont < 3 && (uint8_t(s[i - 1]) & 0xC0u) == 0x80u) { --i; ++cont; }
    if (i == 0) return 0;
    const uint8_t lead = uint8_t(s[i - 1]);
    const size_t need = (lead & 0x80u) == 0 ? 1 : (lead & 0xE0u) == 0xC0u ? 2 : (lead & 0xF0u) == 0xE0u ? 3 : (lead & 0xF8u) == 0xF0u ? 4 : 1;
    return (cont + 1 >= need) ? i - 1 + need : i - 1;
}

// Jinja's `tojson` in transformers (json.dumps, ensure_ascii=False, separators ", " and ": ").
std::string py_dumps(const ojson& j) {
    if (j.is_object()) {
        std::string o = "{"; bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) { if (!first) o += ", "; first = false; o += ojson(it.key()).dump(-1, ' ', false) + ": " + py_dumps(it.value()); }
        return o + "}";
    }
    if (j.is_array()) {
        std::string o = "["; bool first = true;
        for (const auto& v : j) { if (!first) o += ", "; first = false; o += py_dumps(v); }
        return o + "]";
    }
    return j.dump(-1, ' ', false);
}

// Python's str.strip() / lstrip('\n') / strip('\n') on the template's strings.
std::string_view trim(std::string_view s) {
    auto ws = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v'; };
    while (!s.empty() && ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && ws(s.back())) s.remove_suffix(1);
    return s;
}
std::string_view lstrip_nl(std::string_view s) { while (!s.empty() && s.front() == '\n') s.remove_prefix(1); return s; }
std::string_view strip_nl(std::string_view s) { s = lstrip_nl(s); while (!s.empty() && s.back() == '\n') s.remove_suffix(1); return s; }

constexpr std::string_view kToolsHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr std::string_view kToolsTail =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

// Continue the live sequence or start over, read the prompt, sample. r.text is the raw completion.
GenerateResult raon1_run(Raon1Bundle& b, const std::vector<int32_t>& ids, float alpha, const SamplingParams& sp, const TokenCallback& on_token) {
    GenerateResult r;
    const uint32_t cap = b.ctx, n = uint32_t(ids.size());
    r.prompt_tokens = n;
    if (ids.empty()) { r.finish_reason = "error: empty prompt"; return r; }
    if (n >= cap) { r.finish_reason = "context_length_exceeded"; return r; }
    const uint32_t room = cap - n;
    const uint32_t max_new = sp.max_tokens == 0 ? room : std::min(sp.max_tokens, room);
    // the lane: the one whose tokens are the longest strict prefix of this prompt, else the least recently used one
    uint32_t lane = 0;
    {
        size_t best = 0;
        bool found = false;
        for (uint32_t i = 0; i < b.lives.size(); ++i) {
            const auto& lv = b.lives[i];
            if (b.reuse && !lv.empty() && lv.size() < n && lv.size() > best && std::equal(lv.begin(), lv.end(), ids.begin())) { lane = i; best = lv.size(); found = true; }
        }
        if (!found) for (uint32_t i = 1; i < b.used.size(); ++i) if (b.used[i] < b.used[lane]) lane = i;
    }
    b.model.select_lane(lane);
    b.used[lane] = ++b.clock;
    auto& live = b.lives[lane];
    auto fail = [&](const std::string& what) { live.clear(); b.model.reset(); r.finish_reason = "error: raon1 " + what; return r; };

    const auto t_pf = std::chrono::steady_clock::now();
    uint32_t start = 0;
    if (b.reuse && !live.empty() && live.size() < n && live.size() == b.model.pos() &&
        std::equal(live.begin(), live.end(), ids.begin())) { start = uint32_t(live.size()); r.cache_source = "live"; }
    else { b.model.reset(); live.clear(); r.cache_source = "none"; }
    r.cached_tokens = start;

    std::vector<float> logits;
    constexpr uint32_t kPiece = 256;   // tokens per call (the MLA score scratch is piece x heads x ctx floats; the liveness probe runs between pieces)
    for (uint32_t at = start; at < n;) {
        const uint32_t m = std::min(kPiece, n - at);
        if (auto e = b.model.forward(ids.data() + at, m, alpha, at + m == n ? &logits : nullptr); !e.empty()) return fail("prefill: " + e);
        live.insert(live.end(), ids.begin() + at, ids.begin() + at + m);
        at += m;
        if (at < n && on_token && !on_token(std::string_view{})) { r.finish_reason = "abort"; return r; }
    }
    r.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf).count();

    Ds41SampleParams p; p.temperature = sp.temperature; p.top_k = sp.top_k; p.top_p = sp.top_p; p.min_p = sp.min_p;
    p.repeat_penalty = sp.repeat_penalty; p.repeat_window = sp.repeat_window;
    p.seed = sp.seed ? sp.seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rng = p.seed;
    std::vector<int32_t> recent(ids.end() - std::min<size_t>(ids.size(), 512), ids.end());
    std::string pending;
    const auto t_dec = std::chrono::steady_clock::now();
    r.finish_reason = "length";
    auto finite = [&]() { for (float v : logits) if (!std::isfinite(v)) return false; return true; };
    if (!finite()) return fail("non-finite logits at position " + std::to_string(n - 1));
    int32_t id = Ds41Generator::sample(logits, recent, p, rng);
    for (uint32_t k = 0;;) {
        if (!sp.ignore_eos && std::find(b.eos.begin(), b.eos.end(), id) != b.eos.end()) { r.finish_reason = "stop"; break; }
        ++r.completion_tokens;
        recent.push_back(id);
        if (recent.size() > 512) recent.erase(recent.begin());
        pending += b.tok.decode(std::vector<int32_t>{id});
        if (const size_t done = utf8_complete(pending)) {
            const std::string piece = pending.substr(0, done);
            pending.erase(0, done);
            r.text += piece;
            if (on_token && !on_token(piece)) { r.finish_reason = "abort"; break; }
        }
        if (++k == max_new) break;
        if (auto e = b.model.forward(&id, 1, alpha, &logits); !e.empty()) return fail("decode: " + e);
        live.push_back(id);
        if (!finite()) return fail("non-finite logits at position " + std::to_string(live.size() - 1));
        id = Ds41Generator::sample(logits, recent, p, rng);
    }
    if (!pending.empty()) { r.text += pending; if (on_token) on_token(pending); }
    r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count();
    std::fprintf(stderr, "[raon1] lane %u: prompt %u tokens (%u reused, %s), read %u in %.0f ms (%.1f tok/s); %u new in %.0f ms (%.1f tok/s), %s\n",
                 lane, n, start, r.cache_source.c_str(), n - start, r.prefill_ms, r.prefill_ms > 0 ? (n - start) * 1000.0 / r.prefill_ms : 0.0,
                 r.completion_tokens, r.decode_ms, r.decode_ms > 0 ? r.completion_tokens * 1000.0 / r.decode_ms : 0.0, r.finish_reason.c_str());
    return r;
}
}  // namespace

float raon1_effort_alpha(const Raon1Config& c, std::string_view effort) {
    if (c.effort_alpha.empty()) return 0.0f;
    if (effort.empty()) return c.effort_default >= 0 ? c.effort_alpha[size_t(c.effort_default)] : 0.0f;
    for (size_t i = 0; i < c.effort_names.size(); ++i) if (c.effort_names[i] == effort) return c.effort_alpha[i];
    return c.effort_default >= 0 ? c.effort_alpha[size_t(c.effort_default)] : 0.0f;   // unknown: refused before (reasoning_effort_error)
}

std::string raon1_render_chat(std::span<const ChatTurn> turns, std::string_view tools_json, bool thinking, std::string& err,
                              std::vector<std::pair<size_t, size_t>>* content_out) {
    if (turns.empty()) { err = "raon1: no messages"; return {}; }
    ojson tools = ojson::array();
    if (!tools_json.empty()) {
        tools = ojson::parse(tools_json, nullptr, false);
        if (tools.is_discarded() || !tools.is_array()) { err = "raon1: tools must be a JSON array"; return {}; }
    }
    for (const auto& t : turns) if (!t.images.empty()) { err = "Raon-1 mini supports text content only"; return {}; }
    PromptPiece p;
    if (!tools.empty()) {
        p.add_text("<|im_start|>system\n");
        p.add_text(kToolsHead);
        for (const auto& t : tools) { p.add_text("\n"); p.add_content(py_dumps(t)); }
        p.add_text(kToolsTail);
        if (turns[0].role == "system") { const auto c = trim(turns[0].content); if (!c.empty()) { p.add_text("\n\n"); p.add_content(c); } }
        p.add_text("<|im_end|>\n");
    } else if (turns[0].role == "system") {
        p.add_text("<|im_start|>system\n"); p.add_content(trim(turns[0].content)); p.add_text("<|im_end|>\n");
    }
    for (size_t i = 0; i < turns.size(); ++i) {
        const ChatTurn& m = turns[i];
        if (m.role == "system") {
            if (i > 0) { p.add_text("<|im_start|>system\n"); p.add_content(trim(m.content)); p.add_text("<|im_end|>\n"); }
        } else if (m.role == "user") {
            p.add_text("<|im_start|>user\n"); p.add_content(trim(m.content)); p.add_text("<|im_end|>\n");
        } else if (m.role == "assistant") {
            std::string content(trim(m.content_without_tool_calls.value_or(m.content)));
            std::string reasoning;
            if (m.reasoning_content) reasoning = *m.reasoning_content;
            else if (content.rfind("<think>", 0) == 0 && content.find("</think>") != std::string::npos) {
                const size_t e0 = content.find("</think>");
                reasoning = std::string(strip_nl(std::string_view(content).substr(7, e0 - 7)));
                content = std::string(lstrip_nl(std::string_view(content).substr(e0 + 8)));
            }
            p.add_text("<|im_start|>assistant\n");
            if (!trim(reasoning).empty()) { p.add_text("<think>\n"); p.add_content(trim(reasoning)); p.add_text("\n</think>\n\n"); }
            else p.add_text("<think></think>\n\n");
            p.add_content(content);
            if (!m.tool_calls_json.empty()) {
                const ojson calls = ojson::parse(m.tool_calls_json, nullptr, false);
                if (calls.is_discarded() || !calls.is_array()) { err = "raon1: an assistant turn's tool_calls is not a JSON array"; return {}; }
                bool first = true;
                for (const auto& c : calls) {
                    const ojson& f = c.contains("function") ? c["function"] : c;
                    if (!f.contains("name") || !f["name"].is_string()) { err = "raon1: a tool call has no name"; return {}; }
                    p.add_text(first ? (trim(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=") : "\n<tool_call>\n<function=");
                    first = false;
                    p.add_content(f["name"].get_ref<const std::string&>());
                    p.add_text(">\n");
                    ojson args = f.contains("arguments") ? f["arguments"] : ojson::object();
                    if (args.is_string()) { args = ojson::parse(args.get<std::string>(), nullptr, false); if (args.is_discarded()) args = ojson::object(); }
                    if (args.is_object())
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            p.add_text("<parameter="); p.add_content(it.key()); p.add_text(">\n");
                            if (it.value().is_string()) p.add_content(it.value().get_ref<const std::string&>()); else p.add_content(py_dumps(it.value()));
                            p.add_text("\n</parameter>\n");
                        }
                    p.add_text("</function>\n</tool_call>");
                }
            }
            p.add_text("<|im_end|>\n");
        } else if (m.role == "tool") {
            if (i > 0 && turns[i - 1].role != "tool") p.add_text("<|im_start|>user");
            p.add_text("\n<tool_response>\n"); p.add_content(trim(m.content)); p.add_text("\n</tool_response>");
            if (i + 1 == turns.size() || turns[i + 1].role != "tool") p.add_text("<|im_end|>\n");
        } else { err = "raon1: unexpected message role " + m.role; return {}; }
    }
    p.add_text(thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>\n\n");
    if (content_out) *content_out = std::move(p.content);
    return std::move(p.text);
}

std::string Engine::raon1_load() {
    auto b = std::make_unique<Raon1Bundle>();
    if (auto e = raon1_config_from_gguf(gguf_, b->cfg); !e.empty()) return e;
    if (auto e = raon1_check_tensors(gguf_, b->cfg); !e.empty()) return e;
    const uint32_t want_lanes = opts_.parallel == kLanesAuto ? 1u : std::max(1u, opts_.parallel);
    if (opts_.parallel == kLanesAuto) opts_.parallel = 1;   // (as before; requests take turns, each lane keeps its conversation)
    if (opts_.n_gpus > 1) std::fprintf(stderr, "[raon1] one card in this version (--gpus %u): the first one is used\n", opts_.n_gpus);
    opts_.n_gpus = 1;
    if (auto e = b->alloc.init(); !e.empty()) return "raon1: " + e;
    if (auto e = b->tok.load_from_gguf(gguf_); !e.empty()) return "raon1 tokenizer: " + e;
    b->ctx = std::min<uint32_t>(opts_.max_ctx ? opts_.max_ctx : 32768u, b->cfg.ctx);
    if (auto e = b->model.load(b->alloc, gguf_, b->cfg, b->ctx); !e.empty()) return e;
    b->reuse = opts_.prompt_cache;
    b->eos = {b->tok.eos_token_id()};
    if (want_lanes > 1) {
        const uint32_t got = b->model.add_lanes(want_lanes);
        b->lives.resize(got); b->used.assign(got, 0);
        std::fprintf(stderr, "[raon1] %u request lane%s (asked %u; each keeps its conversation's state, requests take turns)\n",
                     got, got == 1 ? "" : "s", want_lanes);
    }
    std::fprintf(stderr, "[raon1] ready: Raon-1 mini (text only) on one card, %.1f GiB, ctx %u, prompt reuse %s (the live sequence)\n",
                 double(b->model.device_bytes()) / double(1ull << 30), b->ctx, b->reuse ? "on" : "off");
    arch_ = ModelArch::kRaon1;
    raon1_ = std::move(b);
    return {};
}

GenerateResult Engine::raon1_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token) {
    std::lock_guard<std::mutex> lk(raon1_mu_);
    return raon1_run(*raon1_, raon1_->tok.encode(prompt, /*allow_special=*/true), raon1_effort_alpha(raon1_->cfg, {}), sp, on_token);
}

GenerateResult Engine::raon1_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                  bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort) {
    std::lock_guard<std::mutex> lk(raon1_mu_);
    GenerateResult r;
    std::string err;
    std::vector<std::pair<size_t, size_t>> content;
    const std::string prompt = raon1_render_chat(turns, tools_json, enable_thinking, err, &content);
    if (!err.empty()) { r.finish_reason = "error: " + err; return r; }
    const auto ids = raon1_->tok.encode(prompt, /*allow_special=*/true, content);   // a spelling in the request's text stays text
    r = raon1_run(*raon1_, ids, raon1_effort_alpha(raon1_->cfg, reasoning_effort), sp, on_token);
    if (r.finish_reason == "stop" || r.finish_reason == "length") {
        // thinking: the prompt opened <think>; the reasoning runs to the model's </think>, the answer follows
        std::string_view text = r.text;
        size_t answer = 0;
        if (enable_thinking) {
            const size_t e0 = text.find("</think>");
            answer = e0 == std::string_view::npos ? std::string_view::npos : e0 + 8;
            r.reasoning_content = std::string(trim(text.substr(0, e0)));
        }
        if (!tools_json.empty() && answer != std::string_view::npos) {
            const auto tc = parse_chatml_xml_tool_calls(text, tools_json, answer);
            r.text = std::string(trim(tc.content.substr(std::min(answer, tc.content.size()))));
            r.tool_calls_json = tc.tool_calls_json.empty() ? "[]" : tc.tool_calls_json;
        } else {
            r.text = answer == std::string_view::npos ? std::string() : std::string(trim(text.substr(answer)));
            r.tool_calls_json = "[]";
        }
        if (r.tool_calls_json != "[]" && r.finish_reason == "stop") r.finish_reason = "tool_calls";
    }
    return r;
}

}  // namespace ie
