// tests/tool_guard_test.cpp -- ToolGuard (tagged + DSML) on hand-written replies (g++ -std=c++20 -Iinclude -I<nlohmann> tests/tool_guard_test.cpp src/engine/tool_guard.cpp)
#include "ie/tool_guard.hpp"
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <fstream>
using ie::ToolGuard;
static int bad = 0;
static void check(const ToolGuard& g, bool think, const char* text, bool want_ok, bool want_stop, const char* what) {
    auto s = g.start(think);
    const bool ok = g.feed(s, text);
    const bool stop = ok && g.may_stop(s);
    const bool pass = ok == want_ok && (!ok || stop == want_stop);
    if (!pass) ++bad;
    std::printf("%s %-46s ok=%d stop=%d\n", pass ? "PASS" : "FAIL", what, ok, stop);
}
// Compare the production filter with exhaustive feed() at every byte boundary. The
// vocabulary exceeds both old shortlists (48/256); valid tail logits must survive too.
static void filter_cases(const ToolGuard& base, const std::string& reply, uint32_t& modes) {
    for (const char* choice : {"auto", "none", "required", "fn:now"}) {
        std::string err;
        auto g = base.with_choice(choice, err);
        std::vector<std::string> pieces(320, "ordinary text");
        pieces.insert(pieces.end(), {"", "<", "</think>", "</think>ordinary", "<tool_call>bogus", "STOP"});
        const int32_t stop_id = int32_t(pieces.size() - 1);
        for (size_t i = 0; i < reply.size(); ++i) pieces.push_back(reply.substr(i));
        pieces.push_back("</think>" + reply);
        for (bool think : {false, true}) {
            ie::LaneGuard lane;
            lane.g = g.get(); lane.st = g->start(think); lane.pieces = &pieces;
            lane.stop = [=](int32_t id) { return id == stop_id; };
            const std::string text = (think ? "reasoning</think>" : "") + reply;
            bool pass = true;
            for (size_t n = 0;; ++n) {
                modes |= uint32_t(1) << uint8_t(lane.st.mode);
                std::vector<float> logits(pieces.size());
                for (size_t i = 0; i < logits.size(); ++i) logits[i] = 10.f - float(i) / 1000.f;
                const auto before = logits;
                const auto state = lane.st;
                lane.apply(logits);
                for (size_t i = 0; i < logits.size(); ++i) {
                    auto trial = state;
                    const bool valid = int32_t(i) == stop_id ? g->may_stop(state) : g->feed(trial, pieces[i]);
                    pass &= valid ? logits[i] == before[i] : logits[i] <= -1e30f;
                }
                pass &= lane.st.mode == state.mode && lane.st.buf == state.buf && lane.st.calls == state.calls &&
                        lane.st.tool == state.tool && lane.st.param == state.param && lane.st.used == state.used &&
                        lane.st.ws == state.ws && lane.st.keys == state.keys;
                if (n == text.size()) break;
                auto next = state;
                if (!g->feed(next, std::string_view(text).substr(n, 1))) break;
                lane.st = std::move(next);
            }
            if (!pass) ++bad;
            std::printf("%s exhaustive filter choice=%s think=%d\n", pass ? "PASS" : "FAIL", choice, think);
        }
    }
}

// The retained suffix must be equivalent even when a token closes a value and
// continues into another parameter/call. An uncompressed state is the oracle.
static void long_string_cases(const ToolGuard& g, const std::string& opening, const std::string& close,
                              const std::string& finish) {
    bool pass = true;
    for (size_t n = 0; n < close.size(); ++n) {
        auto compact = g.start(false);
        const std::string value = std::string(8192, 'x') + "<not-a-close>" + close.substr(0, n);
        pass &= g.feed(compact, opening + value);
        pass &= compact.buf.size() < close.size();
        auto full = compact;
        full.buf = value;
        std::vector<std::string> pieces = {"text", "<", ">", "\n", "", close, close.substr(n),
            close.substr(n) + finish, close.substr(n) + "<invalid>", "</not-a-close>", "STOP"};
        for (size_t i = 0; i < pieces.size(); ++i) {
            auto a = compact, b = full;
            pass &= g.feed(a, pieces[i]) == g.feed(b, pieces[i]);
        }
        ie::LaneGuard lane;
        lane.g = &g; lane.st = compact; lane.pieces = &pieces;
        lane.stop = [&](int32_t id) { return size_t(id) + 1 == pieces.size(); };
        std::vector<float> logits(pieces.size(), 1.f);
        lane.apply(logits);
        for (size_t i = 0; i < pieces.size(); ++i) {
            auto trial = full;
            const bool ok = i + 1 == pieces.size() ? g.may_stop(full) : g.feed(trial, pieces[i]);
            pass &= ok ? logits[i] == 1.f : logits[i] <= -1e30f;
        }
    }
    if (!pass) ++bad;
    std::printf("%s bounded string suffix: %s\n", pass ? "PASS" : "FAIL", close.c_str());
}

static void long_typed_cases(const ToolGuard& g, const std::string& opening, const std::string& close,
                             const std::string& value) {
    ie::LaneGuard lane;
    lane.g = &g; lane.st = g.start(false);
    bool pass = g.feed(lane.st, opening + value);
    std::vector<std::string> pieces = {"x", "0", "<", "\n", close, close + "bad", "<bad", "STOP"};
    lane.pieces = &pieces;
    lane.stop = [](int32_t id) { return id == 7; };
    for (size_t n = 0; n < close.size(); ++n) {
        auto saved = lane.st;
        if (!g.feed(lane.st, std::string_view(close).substr(0, n))) { lane.st = saved; continue; }
        pieces.push_back(close.substr(n));
        std::vector<float> logits(pieces.size(), 1.f);
        lane.apply(logits);
        for (size_t i = 0; i < pieces.size(); ++i) {
            auto trial = lane.st;
            const bool ok = i == 7 ? g.may_stop(lane.st) : g.feed(trial, pieces[i]);
            pass &= ok ? logits[i] == 1.f : logits[i] <= -1e30f;
        }
        pieces.pop_back();
        lane.st = saved;
    }
    if (!pass) ++bad;
    std::printf("%s reusable typed-value trial: %s\n", pass ? "PASS" : "FAIL", close.c_str());
}

static void half_mask_cases(const ToolGuard& base) {
    const float inf = std::numeric_limits<float>::infinity();
    std::string err;
    auto required = base.with_choice("required", err);
    ie::LaneGuard lane;
    lane.g = required.get(); lane.st = required->start(false);
    std::vector<std::string> pieces = {"<tool_call>", "ordinary", "<tool_call>", "<tool_call>", "<tool_call>"};
    lane.pieces = &pieces;
    // Highest valid token was already excluded; a legitimate minimum-half logit
    // must beat rejected high logits, without clipping any surviving value.
    std::vector<_Float16> row = {_Float16(-inf), _Float16(12.f), _Float16(-65504.f),
                                _Float16(std::nanf("")), _Float16(inf)};
    bool pass = ie::lanes_filter_half(row, lane) && float(row[2]) == -65504.f;
    for (size_t i : {0u, 1u, 3u, 4u}) pass &= float(row[i]) == -inf;
    row[2] = _Float16(-inf);
    pass &= !ie::lanes_filter_half(row, lane);
    // Preserve the mask from before sampling_penalties clamped it to -65504.
    std::vector<_Float16> before(pieces.size(), _Float16(-inf));
    row.assign(pieces.size(), _Float16(-65504.f));
    pass &= !ie::lanes_filter_half(row, lane, std::span<const _Float16>(before));
    row.clear();
    pass &= !ie::lanes_filter_half(row, lane);
    // Full vocabulary survives unchanged, so top_k = 0, 1, 40, 1024, or >1024
    // cannot truncate the valid set or alter the mass used by top-p.
    pieces.assign(4096, "<tool_call>");
    row.assign(pieces.size(), _Float16(-61024.f));
    pieces[0] = "bad"; row[0] = _Float16(10.f);
    pass &= ie::lanes_filter_half(row, lane) && float(row[0]) == -inf;
    for (size_t i = 1; i < row.size(); ++i) pass &= float(row[i]) == -61024.f;
    if (!pass) ++bad;
    std::printf("%s half adapter: clipping, existing masks, nonfinite, empty, and full valid tail\n", pass ? "PASS" : "FAIL");
}

// Optional CPU-only timing using a decoded tokenizer vocabulary supplied as a
// length-prefixed binary string array (uint32 count, then uint32 size + bytes). Setup and file IO are excluded; each row simulates one
// complete host half adapter invocation at the Qwen vocabulary size.
static int bench(const char* path) {
    std::ifstream in(path, std::ios::binary);
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    std::vector<std::string> pieces(count);
    for (auto& piece : pieces) {
        uint32_t size = 0;
        in.read(reinterpret_cast<char*>(&size), sizeof(size));
        piece.resize(size);
        in.read(piece.data(), size);
    }
    if (!in || pieces.empty()) return 1;
    std::string err;
    auto g = ToolGuard::make_xml(R"([{"name":"write_file","parameters":{"properties":{"content":{"type":"string"}},"required":["content"]}}])", err);
    ie::LaneGuard lane;
    lane.g = g.get(); lane.pieces = &pieces;
    constexpr int reps = 30;
    std::vector<_Float16> row(pieces.size()), original(pieces.size());
    for (size_t i = 0; i < original.size(); ++i) original[i] = _Float16(float(int(i % 127) - 63) / 8.f);
    for (size_t bytes : {size_t(0), size_t(8192), size_t(65536)}) {
        lane.st = g->start(false);
        if (!g->feed(lane.st, "<tool_call>\n<function=write_file>\n<parameter=content>\n" + std::string(bytes, 'x'))) return 1;
        for (const char* suffix : {"", "</param"}) {
            auto saved = lane.st;
            if (!g->feed(lane.st, suffix)) return 1;
            std::vector<double> times;
            for (int r = 0; r < reps; ++r) {
                row = original;
                const auto t0 = std::chrono::steady_clock::now();
                if (!ie::lanes_filter_half(row, lane)) return 1;
                times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(times.begin(), times.end());
            std::printf("CPU guard vocab=%zu string_bytes=%zu suffix='%s' state_bytes=%zu reps=%d p50=%.3fms p95=%.3fms\n",
                        pieces.size(), bytes, suffix, lane.st.buf.size(), reps, times[reps/2], times[reps*95/100]);
            lane.st = std::move(saved);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--bench") return bench(argv[2]);
    const char* tools = R"([{"type":"function","function":{"name":"run_bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}},
      {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"mode":{"type":"string","enum":["text","hex"]},"opts":{"type":"object"},"fast":{"type":"boolean"},"scale":{"type":"number"}},"required":["path"]}}},
      {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])";
    std::string err;
    auto g = ToolGuard::make(tools, ToolGuard::xing4_tags(), err);
    if (!g) { std::printf("make failed: %s\n", err.c_str()); return 1; }
    const ToolGuard& G = *g;
    check(G, false, "Sure.<tool_call>run_bash<param_key>command</param_key><param_value>ls -la</param_value></tool_call>", true, true, "valid call");
    check(G, true, "think <tool_call>bogus</think>ok", true, true, "tags inside reasoning ignored");
    check(G, false, "<tool_call> run_bash<param_key>command</param_key><param_value>x</param_value><param_key>timeout</param_key><param_value>30</param_value></tool_call>", true, true, "two keys, int, word-start space");
    check(G, false, "<tool_call>run_bsh", false, false, "unknown tool name");
    check(G, false, "<tool_call>run_bash<param_key>cmd</param_key>", false, false, "unknown key");
    check(G, false, "<tool_call>run_bash<param_key>timeout</param_key><param_value>30</param_value></tool_call>", false, false, "close without required key");
    check(G, false, "<tool_call>run_bash<param_key>command</param_key><param_value>a</param_value><param_key>command</param_key>", false, false, "repeated key");
    check(G, false, "<tool_call>run_bash<param_key>command</param_key><param_value>a</param_value><param_key>timeout</param_key><param_value>3x", false, false, "non-integer");
    check(G, false, "<tool_call>run_bash<param_key>command</param_key><param_value>a</param_value><param_key>timeout</param_key><param_value>-</param_value>", false, false, "bare minus");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a.c</param_value><param_key>mode</param_key><param_value>hex</param_value></tool_call>", true, true, "enum ok");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a.c</param_value><param_key>mode</param_key><param_value>bin", false, false, "enum wrong");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value><param_key>opts</param_key><param_value>{\"a\": [1, 2]}</param_value></tool_call>", true, true, "json object");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value><param_key>opts</param_key><param_value>{\"a\": </param_value>", false, false, "broken json at close");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value><param_key>fast</param_key><param_value>tru", true, false, "bool prefix, mid-call: no stop");
    check(G, false, "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value><param_key>scale</param_key><param_value>1.5e-3</param_value></tool_call>", true, true, "number");
    check(G, false, "<tool_call>now</tool_call>", true, true, "no-parameter tool");
    check(G, false, "<tool_call>run_bash<param_key>command</param_key><param_value>echo </param_value></tool_call><tool_call>now</tool_call>", true, true, "two calls");
    check(G, false, "<tool_call>run_bash<param_key>command</param_key><param_value>x</param_value></tool_cal", true, false, "half-written close");
    auto g2 = ToolGuard::make(tools, ToolGuard::glm_tags(), err);
    check(*g2, false, "<tool_call>run_bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>", true, true, "GLM spelling");
    // DeepSeek-V4.1 DSML
    auto d = ToolGuard::make_dsml(tools, err);
    const ToolGuard& D = *d;
    const std::string O = "\n\n<\uFF5CDSML\uFF5C calls>\n", I = "<\uFF5CDSML\uFF5C invoke name=\"", P = "<\uFF5CDSML\uFF5C parameter name=\"",
                      PC = "</\uFF5CDSML\uFF5C parameter>\n", IC = "</\uFF5CDSML\uFF5C invoke>\n", CC = "</\uFF5CDSML\uFF5C calls>";
    auto chk = [&](bool think, const std::string& t, bool ok, bool stop, const char* what) { check(D, think, t.c_str(), ok, stop, what); };
    chk(false, "Running it." + O + I + "run_bash\">\n" + P + "command\" string=\"true\">ls -la" + PC + IC + CC, true, true, "DSML valid call");
    chk(true, "plan</think>ok" + O + I + "run_bash\">\n" + P + "command\" string=\"true\">x" + PC + P + "timeout\" string=\"false\">30" + PC + IC + CC, true, true, "DSML int after reasoning");
    chk(false, "no blank line\n<\uFF5CDSML\uFF5C", false, false, "DSML without the blank line");
    chk(false, O + I + "run_bsh", false, false, "DSML unknown tool");
    chk(false, O + I + "run_bash\">\n" + P + "timeout\" string=\"true\">", false, false, "DSML int flagged as string");
    chk(false, O + I + "run_bash\">\n" + P + "timeout\" string=\"false\">30" + PC + IC, false, false, "DSML missing required");
    chk(false, O + I + "read_file\">\n" + P + "path\" string=\"true\">a" + PC + P + "opts\" string=\"false\">{\"a\": " + PC, false, false, "DSML broken JSON");
    chk(false, O + I + "now\">\n" + "\n" + IC + I + "now\">\n" + IC + CC, true, true, "DSML two zero-arg calls (blank line)");
    chk(false, O + I + "now\">\n" + IC + CC + "trailing", false, false, "DSML text after the block");
    chk(false, O + I + "run_bash\">\n" + P + "command\" string=\"true\">x" + PC, true, false, "DSML mid-call: no stop");
    // tool_choice
    auto gn = g->with_choice("none", err); auto gr = g->with_choice("required", err); auto gf = g->with_choice("fn:read_file", err);
    check(*gn, false, "Plain answer.", true, true, "choice none: text ok");
    check(*gn, false, "<tool_call>now</tool_call>", false, false, "choice none: no call");
    check(*gr, false, "Sure, let me", false, false, "choice required: text first refused");
    check(*gr, false, "", true, false, "choice required: no stop before a call");
    check(*gr, true, "think</think> <tool_call>now</tool_call>", true, true, "choice required: call after reasoning");
    check(*gf, false, "<tool_call>run_bash", false, false, "choice fn: other tool refused");
    check(*gf, false, "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value></tool_call>", true, true, "choice fn: named tool");
    check(*gf, false, "<tool_call>\n\n\n", false, false, "name: no whitespace loop");
    check(*gr, false, "\n\n\n\n", false, false, "choice required: no whitespace loop");
    auto dr = d->with_choice("required", err);
    check(*dr, true, ("x</think>" + O + I + "now\">\n" + IC + CC).c_str(), true, true, "DSML required: block at once");
    check(*dr, false, "Let me check", false, false, "DSML required: text refused");
    // Qwen XML (Flash-Next, Qwen3.8, MiMo)
    auto x = ToolGuard::make_xml(tools, err);
    check(*x, false, "Checking.\n<tool_call>\n<function=run_bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>", true, true, "XML valid call");
    check(*x, true, "hm</think>\n\n<tool_call>\n<function=run_bash>\n<parameter=command>\nx\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>", true, true, "XML int value");
    check(*x, false, "<tool_call>\n<function=run_bsh", false, false, "XML unknown tool");
    check(*x, false, "<tool_call>\n<function=run_bash>\n<parameter=timeout>\nthirty", false, false, "XML int gets text");
    check(*x, false, "<tool_call>\n<function=run_bash>\n<parameter=timeout>\n30\n</parameter>\n</function>", false, false, "XML missing required");
    check(*x, false, "<tool_call>\n<function=run_bash>\n<parameter=command>\nx\n</parameter>\n<parameter=command>", false, false, "XML repeated key");
    check(*x, false, "<tool_call>\n<function=run_bash>\n<parameter=command>\nx", true, false, "XML mid-call: no stop");
    check(*x, false, "<tool_call>\n\n\n\n", false, false, "XML whitespace loop");
    check(*x, false, "<tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>", true, true, "XML two zero-arg calls");
    // Dream's lazy tools: a request offering tool_call lets a call name any tool
    const char* dream = R"([{"type":"function","function":{"name":"tool_call","parameters":{"type":"object","properties":{"name":{"type":"string"},"arguments":{"type":"object"}},"required":["name"]}}},
                           {"type":"function","function":{"name":"task","parameters":{"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]}}}])";
    auto od = ToolGuard::make_dsml(dream, err); auto ox = ToolGuard::make_xml(dream, err); auto ot = ToolGuard::make(dream, ToolGuard::xing4_tags(), err);
    check(*od, false, (O + I + "run_bash\">\n" + P + "command\" string=\"true\">ls" + PC + IC + CC).c_str(), true, true, "open DSML: unlisted tool runs");
    check(*od, false, (O + I + "run_bash\">\n" + P + "timeout\" string=\"false\">{\"a\": " + PC).c_str(), false, false, "open DSML: JSON still checked");
    check(*od, false, (O + I + "run_bash\">\n" + P + "c\" string=\"true\">x" + PC + P + "c\" string=\"").c_str(), false, false, "open DSML: no key twice");
    check(*od, false, (O + I + "run bash").c_str(), false, false, "open DSML: name is an identifier");
    check(*od, false, (O + I + "task\">\n" + IC).c_str(), false, false, "open DSML: listed tool keeps its schema");
    check(*ox, false, "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", true, true, "open XML: unlisted tool runs");
    check(*ot, false, "<tool_call>web_search<param_key>q</param_key><param_value>x</param_value></tool_call>", true, true, "open tagged: unlisted tool runs");
    check(*g, false, "<tool_call>web_searchx", false, false, "strict without the dispatcher");
    // any harness: a tool named in the conversation (no dispatcher) may be called; a made-up one may not
    {
        ie::ToolGuardPrompt pr("You can also call web_fetch with a url to read a page.");
        auto pt = ToolGuard::make(tools, ToolGuard::xing4_tags(), err);
        auto pd = ToolGuard::make_dsml(tools, err);
        auto px = ToolGuard::make_xml(tools, err);
        check(*pt, false, "<tool_call>web_fetch<param_key>url</param_key><param_value>x</param_value></tool_call>", true, true, "prompt name: tagged call");
        check(*pt, false, "<tool_call>zzz_fake<", false, false, "prompt name: made-up name refused");
        check(*pd, false, (O + I + "web_fetch\">\n" + P + "url\" string=\"true\">x" + PC + IC + CC).c_str(), true, true, "prompt name: DSML call");
        check(*px, false, "<tool_call>\n<function=web_fetch>\n<parameter=url>\nx\n</parameter>\n</function>\n</tool_call>", true, true, "prompt name: XML call");
        check(*px, false, "<tool_call>\n<function=web_fetc>", false, false, "prompt name: a prefix only is refused");
        check(*pt, false, "<tool_call>run_bash<param_key>timeout_x", false, false, "prompt name: listed tools keep their schema");
    }
    check(*g, false, "<tool_call>web_fetch<", false, false, "no prompt: unlisted refused");
    long_string_cases(*g, "<tool_call>run_bash<param_key>command</param_key><param_value>", "</param_value>", "</tool_call>");
    long_string_cases(*g2, "<tool_call>run_bash<arg_key>command</arg_key><arg_value>", "</arg_value>", "</tool_call>");
    long_string_cases(*d, O + I + "run_bash\">\n" + P + "command\" string=\"true\">", PC, IC + CC);
    long_string_cases(*x, "<tool_call>\n<function=run_bash>\n<parameter=command>\n", "</parameter>", "\n</function>\n</tool_call>");
    const std::string json_value = "{\"content\":\"" + std::string(8192, 'x') + "\"}";
    long_typed_cases(*g, "<tool_call>read_file<param_key>opts</param_key><param_value>", "</param_value>", json_value);
    long_typed_cases(*d, O + I + "read_file\">\n" + P + "opts\" string=\"false\">", PC, json_value);
    long_typed_cases(*x, "<tool_call>\n<function=read_file>\n<parameter=opts>\n", "</parameter>", json_value);
    half_mask_cases(*g);
    uint32_t modes = 0;
    const std::string tagged = "<tool_call>read_file<param_key>path</param_key><param_value>a</param_value>"
                               "<param_key>fast</param_key><param_value>true</param_value></tool_call>";
    filter_cases(*g, tagged, modes);
    filter_cases(*g2, "<tool_call>run_bash<arg_key>command</arg_key><arg_value>x</arg_value></tool_call>", modes);
    filter_cases(*d, O + I + "read_file\">\n" + P + "path\" string=\"true\">a" + PC + IC + CC, modes);
    filter_cases(*x, "<tool_call>\n<function=run_bash>\n<parameter=command>\nx\n</parameter>\n</function>\n</tool_call>", modes);
    const uint32_t all_modes = (uint32_t(1) << (uint8_t(ToolGuard::Mode::kXAfterFn) + 1)) - 1;
    if (modes != all_modes) { ++bad; std::printf("FAIL filter mode coverage: %x expected %x\n", modes, all_modes); }
    // Common text has no parser work; partial tags and required free text do.
    auto free = g->start(false);
    bool shortcut = g->text_trigger(free) != 0 && gr->text_trigger(free) == 0;
    g->feed(free, "<tool_cal");
    shortcut &= g->text_trigger(free) == 0;
    if (!shortcut) { ++bad; std::puts("FAIL free-text shortcut boundaries"); }
    // A smaller pieces table must not leave unknown ids eligible, nor promote a prior mask.
    std::vector<std::string> tiny = {"text"};
    ie::LaneGuard lane;
    lane.g = g.get(); lane.st = g->start(false); lane.pieces = &tiny;
    std::vector<float> lg = {1.f, 2.f, -3e30f};
    lane.apply(lg);
    if (lg[0] != 1.f || lg[1] > -1e30f || lg[2] != -3e30f) { ++bad; std::puts("FAIL missing pieces mask"); }
    std::printf("%s (%d failed)\n", bad ? "FAILED" : "ALL PASS", bad);
    return bad ? 1 : 0;
}
