// SPDX-License-Identifier: Apache-2.0
// src/engine/ling32_engine.cpp -- Ling-3.2-air (config.json model_type "bailing_moe_v3_vl") in the engine: directory
// detection, load, the chat template, generate, parse. Text only (the vision tower is not loaded). The runtime is
// Ling32Model (src/model/ling32.cpp, one card or two); the tokenizer is the directory's tokenizer.json; the template is
// chat_template.jinja rendered natively (ling32_render_chat mirrors it block for block); the reply is parsed by GLM's
// parser after the line breaks between the tool-call tags are removed (Ling writes GLM's tags, one per line).
//
// Prefix reuse: 35 of the 42 layers are recurrent (KDA), so the model cannot rewind to an arbitrary position. It can
// continue from where it is, return to one snapshot, or start over. The snapshot is taken one token before the end of
// every prompt, so the next request either extends the whole live sequence (thinking off: the reply re-renders to the
// tokens the model wrote), or restarts from the previous prompt's end (the reply is re-read), or is re-read in full.
#include "ie/ling32_engine.hpp"

#include "ie/deepseek41_generate.hpp"   // Ds41Generator::sample (the host sampler the other directory runtimes use)
#include "ie/glm5_server.hpp"           // parse_glm5_completion
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace ie {

namespace {
using ojson = nlohmann::ordered_json;

size_t ling32_utf8_complete(std::string_view s) {
    if (s.empty()) return 0;
    size_t i = s.size(), cont = 0;
    while (i > 0 && cont < 3 && (uint8_t(s[i - 1]) & 0xC0u) == 0x80u) { --i; ++cont; }
    if (i == 0) return 0;
    const uint8_t lead = uint8_t(s[i - 1]);
    const size_t need = (lead & 0x80u) == 0 ? 1 : (lead & 0xE0u) == 0xC0u ? 2 : (lead & 0xF0u) == 0xE0u ? 3 : (lead & 0xF8u) == 0xF0u ? 4 : 1;
    return (cont + 1 >= need) ? i - 1 + need : i - 1;
}

// Jinja's `tojson` (Python json.dumps, ensure_ascii=False, default separators ", " and ": ").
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

std::string_view lstrip_nl(std::string_view s) { while (!s.empty() && s.front() == '\n') s.remove_prefix(1); return s; }
std::string_view rstrip_nl(std::string_view s) { while (!s.empty() && s.back() == '\n') s.remove_suffix(1); return s; }
std::string_view strip_ws(std::string_view s) {
    while (!s.empty() && std::isspace(uint8_t(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(uint8_t(s.back()))) s.remove_suffix(1);
    return s;
}

constexpr std::string_view kToolsHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
constexpr std::string_view kToolsTail =
    "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n"
    "If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n"
    "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";

// Prefill (continuing the live sequence or restarting from the snapshot) + sampling loop. r.text is the raw completion
// (reasoning, content and tool-call markup as the model wrote them); the chat route parses it.
GenerateResult ling32_run(Ling32Bundle& b, const std::vector<int32_t>& ids, const SamplingParams& sp, const TokenCallback& on_token) {
    GenerateResult r;
    const uint32_t cap = b.ctx, n = uint32_t(ids.size());
    r.prompt_tokens = n;
    if (ids.empty()) { r.finish_reason = "error: empty prompt"; return r; }
    if (n >= cap) { r.finish_reason = "context_length_exceeded"; return r; }
    const uint32_t room = cap - n;
    const uint32_t max_new = sp.max_tokens == 0 ? room : std::min(sp.max_tokens, room);
    auto fail = [&](const std::string& what) { b.live.clear(); b.model.reset(); r.finish_reason = "error: ling32 " + what; return r; };

    const auto t_pf = std::chrono::steady_clock::now();
    uint32_t L = 0;
    if (b.reuse) while (L < b.live.size() && L + 1 < n && b.live[L] == ids[L]) ++L;   // at least one row to read
    const int snap = b.model.snapshot_pos();
    uint32_t start = 0;
    if (L > 0 && L == b.live.size() && int(L) == b.model.n_past()) { start = L; r.cache_source = "live"; }
    else if (snap > 0 && L >= uint32_t(snap) && b.model.rewind(snap)) { start = uint32_t(snap); r.cache_source = "checkpoint"; }
    else { b.model.reset(); r.cache_source = "none"; }
    b.live.resize(start);
    r.cached_tokens = start;

    // the prompt but its last token in pieces (the liveness probe runs between them), the snapshot, then the last token
    std::vector<float> logits;
    const uint32_t kPiece = std::max<uint32_t>(1, b.group);   // one model group per call (its chunks run layer by layer)
    for (uint32_t at = start; at + 1 < n;) {
        const uint32_t left = n - 1 - at, pieces = (left + kPiece - 1) / kPiece;
        const uint32_t m = (left + pieces - 1) / pieces;   // equal pieces: a short last chunk would refill the slots for few tokens
        if (auto e = b.model.eval(ids.data() + at, int(m), nullptr); !e.empty()) return fail("prefill: " + e);
        b.live.insert(b.live.end(), ids.begin() + at, ids.begin() + at + m);
        at += m;
        if (on_token && !on_token(std::string_view{})) { r.finish_reason = "abort"; return r; }   // the client went away mid-prompt
    }
    if (n > 1 && b.model.snapshot_pos() != int(n - 1)) b.model.snapshot();
    if (auto e = b.model.eval(ids.data() + n - 1, 1, &logits); !e.empty()) return fail("prefill: " + e);
    b.live.push_back(ids[n - 1]);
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
        if (const size_t done = ling32_utf8_complete(pending)) {
            const std::string piece = pending.substr(0, done);
            pending.erase(0, done);
            r.text += piece;
            if (on_token && !on_token(piece)) { r.finish_reason = "abort"; break; }
        }
        if (++k == max_new) break;
        if (auto e = b.model.eval(&id, 1, &logits); !e.empty()) return fail("decode: " + e);
        b.live.push_back(id);
        if (!finite()) return fail("non-finite logits at position " + std::to_string(b.live.size() - 1));
        id = Ds41Generator::sample(logits, recent, p, rng);
    }
    if (!pending.empty()) { r.text += pending; if (on_token) on_token(pending); }
    r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count();
    std::fprintf(stderr, "[ling32] prompt %u tokens (%u reused, %s), read %u in %.0f ms (%.1f tok/s); %u new in %.0f ms (%.1f tok/s), %s\n",
                 n, start, r.cache_source.c_str(), n - start, r.prefill_ms, r.prefill_ms > 0 ? (n - start) * 1000.0 / r.prefill_ms : 0.0,
                 r.completion_tokens, r.decode_ms, r.decode_ms > 0 ? r.completion_tokens * 1000.0 / r.decode_ms : 0.0, r.finish_reason.c_str());
    return r;
}
}  // namespace

std::string ling32_render_chat(std::span<const ChatTurn> turns, std::string_view tools_json, bool thinking, std::string& err,
                               std::vector<std::pair<size_t, size_t>>* content_out) {
    if (turns.empty()) { err = "ling32: no messages"; return {}; }
    ojson tools = ojson::array();
    if (!tools_json.empty()) {
        tools = ojson::parse(tools_json, nullptr, false);
        if (tools.is_discarded() || !tools.is_array()) { err = "ling32: tools must be a JSON array"; return {}; }
    }
    const bool has_tools = !tools.empty();
    PromptPiece p;
    p.add_text("<role>SYSTEM</role>");
    bool has_instr = false;
    if (turns[0].role == "system") {
        const std::string& sys = turns[0].content;
        has_instr = sys.find("detailed thinking on") != std::string::npos || sys.find("detailed thinking off") != std::string::npos;
        p.add_content(sys);
        if ((has_tools || !has_instr) && !sys.empty() && sys.back() != '\n') p.add_text("\n");
    }
    if (has_tools) {
        p.add_text(kToolsHead);
        for (const auto& t : tools) { p.add_text("\n"); p.add_content(py_dumps(t)); }
        p.add_text(kToolsTail);
    }
    if (!has_instr) p.add_text(thinking ? "detailed thinking on" : "detailed thinking off");
    p.add_text("<|role_end|>");
    for (size_t i = 0; i < turns.size(); ++i) {
        const ChatTurn& m = turns[i];
        if (m.role == "user") { p.add_text("<role>HUMAN</role>"); p.add_content(m.content); p.add_text("<|role_end|>"); }
        else if (m.role == "system") {
            if (i > 0) { p.add_text("<role>SYSTEM</role>"); p.add_content(m.content); p.add_text("<|role_end|>"); }
        } else if (m.role == "assistant") {
            std::string content = m.content_without_tool_calls.value_or(m.content), reasoning = m.reasoning_content.value_or("");
            if (reasoning.empty()) {
                if (const size_t e0 = content.find("</think>"); e0 != std::string::npos) {
                    std::string_view head = rstrip_nl(std::string_view(content).substr(0, e0));
                    if (const size_t o = head.rfind("<think>"); o != std::string_view::npos) head = head.substr(o + 7);
                    reasoning = std::string(lstrip_nl(head));
                    content = std::string(lstrip_nl(std::string_view(content).substr(content.rfind("</think>") + 8)));
                }
            }
            p.add_text("<role>ASSISTANT</role>\n<think>");
            if (!reasoning.empty()) { p.add_content(rstrip_nl(lstrip_nl(reasoning))); p.add_text("</think>"); p.add_content(lstrip_nl(content)); }
            else { p.add_text("</think>"); p.add_content(content); }
            if (!m.tool_calls_json.empty()) {
                const ojson calls = ojson::parse(m.tool_calls_json, nullptr, false);
                if (calls.is_discarded() || !calls.is_array()) { err = "ling32: an assistant turn's tool_calls is not a JSON array"; return {}; }
                bool first = true;
                for (const auto& c : calls) {
                    const ojson& f = c.contains("function") ? c["function"] : c;
                    if (!f.contains("name") || !f["name"].is_string()) { err = "ling32: a tool call has no name"; return {}; }
                    if (!first || !content.empty()) p.add_text("\n");
                    first = false;
                    p.add_text("<tool_call>"); p.add_content(f["name"].get_ref<const std::string&>());
                    ojson args = f.contains("arguments") ? f["arguments"] : ojson::object();
                    if (args.is_string()) { args = ojson::parse(args.get<std::string>(), nullptr, false); if (args.is_discarded()) args = ojson::object(); }
                    if (args.is_object())
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            p.add_text("\n<arg_key>"); p.add_content(it.key()); p.add_text("</arg_key>\n<arg_value>");
                            if (it.value().is_string()) p.add_content(it.value().get_ref<const std::string&>()); else p.add_content(py_dumps(it.value()));
                            p.add_text("</arg_value>");
                        }
                    p.add_text("\n</tool_call>");
                }
            }
            p.add_text("<|role_end|>");
        } else if (m.role == "tool") {
            if (i == 0 || turns[i - 1].role != "tool") p.add_text("<role>OBSERVATION</role>");
            p.add_text("\n<tool_response>\n"); p.add_content(m.content); p.add_text("\n</tool_response>");
            if (i + 1 == turns.size() || turns[i + 1].role != "tool") p.add_text("<|role_end|>");
        } else { p.add_text("<role>"); p.add_content(m.role); p.add_text("</role>"); p.add_content(m.content); p.add_text("<|role_end|>"); }
    }
    p.add_text(thinking ? "<role>ASSISTANT</role>\n<think>" : "<role>ASSISTANT</role>\n<think></think>");
    if (content_out) *content_out = std::move(p.content);
    return std::move(p.text);
}

std::string ling32_compact_tool_calls(std::string_view s) {
    static constexpr std::string_view kOpen = "<tool_call>", kClose = "</tool_call>", kKo = "<arg_key>", kKc = "</arg_key>", kVo = "<arg_value>", kVc = "</arg_value>";
    std::string out;
    size_t at = 0;
    for (;;) {
        const size_t o = s.find(kOpen, at);
        if (o == std::string_view::npos) break;
        const size_t c = s.find(kClose, o + kOpen.size());
        if (c == std::string_view::npos) break;                      // an open block (cut off): left as written
        out += s.substr(at, o - at);
        const std::string_view body = s.substr(o + kOpen.size(), c - o - kOpen.size());
        size_t k = body.find(kKo);
        out += kOpen; out += strip_ws(body.substr(0, k));
        while (k != std::string_view::npos) {
            const size_t ke = body.find(kKc, k), vo = ke == std::string_view::npos ? ke : body.find(kVo, ke);
            const size_t ve = vo == std::string_view::npos ? vo : body.find(kVc, vo);
            if (ve == std::string_view::npos) { out += body.substr(k); break; }   // a malformed pair: as written
            out += body.substr(k, ke + kKc.size() - k);
            out += body.substr(vo, ve + kVc.size() - vo);
            k = body.find(kKo, ve + kVc.size());
        }
        out += kClose;
        at = c + kClose.size();
    }
    out += s.substr(at);
    return out;
}

bool Engine::ling32_dir(const std::string& path) {
    std::ifstream f(path + "/config.json");
    if (!f) return false;
    const auto j = nlohmann::json::parse(f, nullptr, false);
    return !j.is_discarded() && j.is_object() && j.value("model_type", "") == "bailing_moe_v3_vl";
}

std::string Engine::ling32_load(const std::string& dir) {
    auto b = std::make_unique<Ling32Bundle>();
    if (auto e = b->tok.load_from_hf_json(dir + "/tokenizer.json", dir + "/tokenizer_config.json"); !e.empty()) return "ling32 tokenizer: " + e;
    if (opts_.parallel == kLanesAuto) opts_.parallel = 1;
    else if (opts_.parallel > 1)
        std::fprintf(stderr, "[ling32] one request lane in this version; requests take turns (--parallel %u)\n", opts_.parallel);
    Ling32Model::Options o;
    o.gpus = int(std::min<uint32_t>(opts_.n_gpus ? opts_.n_gpus : 2u, 2u));
    o.ctx = int(opts_.max_ctx ? opts_.max_ctx : 32768u);
    // the prompt in long chunks: past the slot count a chunk's experts run in waves by expert, each uploaded once per layer
    o.chunk = int(opts_.prefill_chunk_set ? std::max<uint32_t>(1, std::min<uint32_t>(opts_.prefill_chunk, 1024)) : 1024u);   // Ling32Model takes at most 1024
    if (auto e = b->model.load(dir, o); !e.empty()) return e;
    opts_.n_gpus = uint32_t(o.gpus);
    b->ctx = uint32_t(o.ctx);
    b->chunk = uint32_t(o.chunk);
    b->group = uint32_t(std::max(o.chunk, o.group));
    b->reuse = opts_.prompt_cache;
    b->eos = b->model.config().stop_ids;
    std::fprintf(stderr, "[ling32] ready: Ling-3.2-air (text only) on %d card(s), ctx %u, prompt chunk %u, prompt reuse %s (the live sequence or the last prompt's end)\n",
                 o.gpus, b->ctx, b->chunk, b->reuse ? "on" : "off");
    arch_ = ModelArch::kLing32;
    ling32_ = std::move(b);
    return {};
}

GenerateResult Engine::ling32_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token) {
    std::lock_guard<std::mutex> lk(ling32_mu_);
    return ling32_run(*ling32_, ling32_->tok.encode(prompt, /*allow_special=*/true), sp, on_token);
}

GenerateResult Engine::ling32_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                   bool enable_thinking, std::string_view tools_json, std::string_view /*reasoning_effort*/) {
    std::lock_guard<std::mutex> lk(ling32_mu_);
    GenerateResult r;
    for (const auto& t : turns) if (!t.images.empty()) { r.finish_reason = "error: Ling-3.2-air is served text-only in this version (no images)"; return r; }
    std::string err;
    std::vector<std::pair<size_t, size_t>> content;
    const std::string prompt = ling32_render_chat(turns, tools_json, enable_thinking, err, &content);
    if (!err.empty()) { r.finish_reason = "error: " + err; return r; }
    const auto ids = ling32_->tok.encode(prompt, /*allow_special=*/true, content);   // a spelling in the request's text stays text
    r = ling32_run(*ling32_, ids, sp, on_token);
    if (r.finish_reason == "stop" || r.finish_reason == "length") {
        auto pc = parse_glm5_completion(ling32_compact_tool_calls(r.text), enable_thinking, tools_json);
        r.reasoning_content = std::string(strip_ws(pc.reasoning));
        r.text = std::string(strip_ws(pc.content));
        r.tool_calls_json = pc.tool_calls.empty() ? "[]" : std::move(pc.tool_calls);
        if (r.tool_calls_json != "[]" && r.finish_reason == "stop") r.finish_reason = "tool_calls";
    }
    return r;
}

}  // namespace ie
