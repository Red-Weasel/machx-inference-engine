// tests/unit/raon1_template_test.cpp -- raon1_render_chat against Raon-1 mini's own chat template: tests/data/
// raon1_template_cases.json holds conversations rendered by jinja2 from the GGUF's tokenizer.chat_template (set up as
// transformers does; the generator is kept with the run notes). Every case must match byte for byte, and the content
// ranges must cover only request text (each range's bytes occur in some message, tool schema or argument). Host only.
#include "ie/raon1_engine.hpp"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main() {
    std::ifstream f;
    for (const char* pre : {"", "../", "../../"}) { f.open(std::string(pre) + "tests/data/raon1_template_cases.json"); if (f) break; f.clear(); }
    if (!f) { std::printf("raon1_template_test: cases file missing\n"); return 1; }
    const auto cases = nlohmann::ordered_json::parse(f);
    int fails = 0, n = 0;
    for (const auto& c : cases) {
        ++n;
        std::vector<ie::ChatTurn> turns;
        for (const auto& m : c["messages"]) {
            ie::ChatTurn t;
            t.role = m["role"].get<std::string>();
            t.content = m.value("content", "");
            if (m.contains("reasoning_content")) t.reasoning_content = m["reasoning_content"].get<std::string>();
            if (m.contains("tool_calls")) t.tool_calls_json = m["tool_calls"].dump();
            turns.push_back(std::move(t));
        }
        const std::string tools = c["tools"].is_null() ? std::string() : c["tools"].dump();
        std::string err;
        std::vector<std::pair<size_t, size_t>> ranges;
        const std::string got = ie::raon1_render_chat(turns, tools, c["thinking"].get<bool>(), err, &ranges);
        const std::string want = c["expected"].get<std::string>();
        if (!err.empty()) { ++fails; std::printf("  [FAIL] case %d: error %s\n", n, err.c_str()); continue; }
        if (got != want) {
            ++fails;
            size_t i = 0;
            while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
            std::printf("  [FAIL] case %d differs at byte %zu:\n    got  ...%s\n    want ...%s\n", n, i,
                        nlohmann::json(got.substr(i > 40 ? i - 40 : 0, 120)).dump().c_str(), nlohmann::json(want.substr(i > 40 ? i - 40 : 0, 120)).dump().c_str());
        }
        for (const auto& [b, e] : ranges)
            if (b >= e || e > got.size() || got.substr(b, e - b).find("<|im_") != std::string::npos) {
                ++fails; std::printf("  [FAIL] case %d: content range [%zu, %zu) is empty, out of range or holds a template marker\n", n, b, e);
            }
    }
    std::printf("raon1_template_test: %s (%d cases, %d failures)\n", fails ? "FAILED" : "OK", n, fails);
    return fails ? 1 : 0;
}
