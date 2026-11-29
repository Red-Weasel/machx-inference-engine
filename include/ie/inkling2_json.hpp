// include/ie/inkling2_json.hpp -- Inkling 2's tool-call body, checked character by character (2026-11-29).
// The body of <|content_invoke_tool_json|> ... <|end_message|> must be {"name": <string>, "args" | "arguments": <object>}
// (either key optional, each at most once, no other key at depth 1); everything below depth 1 is any valid JSON. step()
// takes the next character and says whether the text so far is still a prefix of such a body; complete() says the object
// is closed. `only`: when not empty, the one tool name the "name" string may spell (tool_choice naming a function).
// Used by the engine's Ink2Guard (src/engine/inkling2_engine.cpp); tests/unit/inkling2_json_test.cpp.
#pragma once
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>

namespace ie {

struct Ink2Json {
    enum : uint8_t { kValue, kArrFirst, kObjFirst, kObjKey, kColon, kAfter, kDone, kStr, kNum, kLit };
    uint8_t st = kValue, depth = 0, kind[12] = {};   // kind: 1 object, 2 array
    bool is_key = false, esc = false, track = false;
    uint8_t uni = 0, num = 0, lit_i = 0, d1key = 0;  // d1key: the depth-1 key whose value is being read (1 name, 2 args)
    const char* lit = nullptr;
    bool has_name = false, has_args = false;
    std::string cur, name;                          // cur: the depth-1 key, or the name's value, being written
    static bool ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
    static bool prefix_of(std::string_view p, std::string_view full) { return p.size() <= full.size() && full.compare(0, p.size(), p) == 0; }
    bool complete() const { return st == kDone; }
    bool value_done() {                             // a value ended at the current depth
        if (depth == 0) { st = kDone; return true; }
        if (depth == 1) { if (d1key == 2) has_args = true; d1key = 0; }
        st = kAfter;
        return true;
    }
    bool pop(uint8_t k) {
        if (!depth || kind[depth - 1] != k) return false;
        --depth;
        return value_done();
    }
    bool step(char c, std::string_view only) {
        switch (st) {
        case kDone: return ws(c);
        case kArrFirst:
            if (ws(c)) return true;
            if (c == ']') return pop(2);
            st = kValue; [[fallthrough]];
        case kValue:
            if (ws(c)) return true;
            if (c == '{') {
                if (depth == 1 && d1key == 1) return false;                 // the name is a string
                if (depth >= 12) return false;
                kind[depth++] = 1; st = kObjFirst; return true;
            }
            if (depth == 0) return false;                                   // the body is an object
            if (depth == 1 && d1key == 2) return false;                     // the arguments are an object
            if (c == '"') { st = kStr; is_key = false; esc = false; uni = 0; track = depth == 1 && d1key == 1; cur.clear(); return true; }
            if (depth == 1 && d1key == 1) return false;
            if (c == '[') { if (depth >= 12) return false; kind[depth++] = 2; st = kArrFirst; return true; }
            if (c == '-') { st = kNum; num = 0; return true; }
            if (c == '0') { st = kNum; num = 1; return true; }
            if (c >= '1' && c <= '9') { st = kNum; num = 2; return true; }
            if (c == 't') { st = kLit; lit = "true"; lit_i = 1; return true; }
            if (c == 'f') { st = kLit; lit = "false"; lit_i = 1; return true; }
            if (c == 'n') { st = kLit; lit = "null"; lit_i = 1; return true; }
            return false;
        case kObjFirst:
            if (ws(c)) return true;
            if (c == '}') return pop(1);
            [[fallthrough]];
        case kObjKey:
            if (ws(c)) return true;
            if (c != '"') return false;
            st = kStr; is_key = true; esc = false; uni = 0; track = depth == 1; cur.clear();
            return true;
        case kColon:
            if (ws(c)) return true;
            if (c != ':') return false;
            st = kValue; return true;
        case kStr:
            if (uni) { if (!std::isxdigit(uint8_t(c))) return false; --uni; return true; }
            if (esc) {
                esc = false;
                if (c == 'u') { uni = 4; if (track) return false; return true; }   // (a tracked key / name is spelled plainly)
                if (std::string_view("\"\\/bfnrt").find(c) == std::string_view::npos) return false;
                if (track) return false;
                return true;
            }
            if (c == '\\') { esc = true; return true; }
            if (uint8_t(c) < 0x20) return false;
            if (c == '"') {
                if (is_key) {
                    if (depth == 1) {
                        if (cur == "name") { if (has_name) return false; d1key = 1; }
                        else if (cur == "args" || cur == "arguments") { if (has_args) return false; d1key = 2; }
                        else return false;
                    }
                    st = kColon; track = false;
                    return true;
                }
                if (track) {                                               // the name's value
                    if (cur.empty() || (!only.empty() && cur != only)) return false;
                    name = cur; has_name = true; track = false;
                }
                return value_done();
            }
            if (track) {
                cur += c;
                if (is_key) return prefix_of(cur, "name") || prefix_of(cur, "args") || prefix_of(cur, "arguments");
                return only.empty() || prefix_of(cur, only);
            }
            return true;
        case kNum: {
            const bool dig = c >= '0' && c <= '9';
            switch (num) {
            case 0: if (c == '0') { num = 1; return true; } if (dig) { num = 2; return true; } return false;
            case 1: if (c == '.') { num = 3; return true; } if (c == 'e' || c == 'E') { num = 5; return true; } break;
            case 2: if (dig) return true; if (c == '.') { num = 3; return true; } if (c == 'e' || c == 'E') { num = 5; return true; } break;
            case 3: if (dig) { num = 4; return true; } return false;
            case 4: if (dig) return true; if (c == 'e' || c == 'E') { num = 5; return true; } break;
            case 5: if (c == '+' || c == '-') { num = 6; return true; } if (dig) { num = 7; return true; } return false;
            case 6: if (dig) { num = 7; return true; } return false;
            case 7: if (dig) return true; break;
            }
            if (!(ws(c) || c == ',' || c == '}' || c == ']')) return false;   // the number ended: this character follows it
            value_done();
            return step(c, only);
        }
        case kLit:
            if (c != lit[lit_i]) return false;
            if (!lit[++lit_i]) return value_done();
            return true;
        case kAfter:
            if (ws(c)) return true;
            if (!depth) return false;
            if (c == ',') { st = kind[depth - 1] == 1 ? kObjKey : kValue; return true; }
            if (c == '}') return pop(1);
            if (c == ']') return pop(2);
            return false;
        }
        return false;
    }
};


}  // namespace ie
