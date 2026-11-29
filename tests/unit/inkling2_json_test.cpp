// tests/unit/inkling2_json_test.cpp -- Ink2Json (include/ie/inkling2_json.hpp): the prefix rule of Inkling 2's tool-call body.
// Host only. Every valid body must be accepted character by character and end complete; every prefix of it must be
// accepted and (but for the whole) not complete; each invalid body must be refused at some character or end incomplete.
#include "ie/inkling2_json.hpp"

#include <cstdio>
#include <string>
#include <vector>

using ie::Ink2Json;

static int fails = 0;
static bool feed(Ink2Json& j, std::string_view s, std::string_view only = {}) {
    for (char c : s) if (!j.step(c, only)) return false;
    return true;
}
static void expect(bool ok, const char* what, const std::string& body) {
    if (!ok) { ++fails; std::printf("[FAIL] %s: %s\n", what, body.c_str()); }
}

int main() {
    const std::vector<std::string> good = {
        R"({"name":"read_file","args":{"path":"/etc/hostname"}})",
        R"({ "name" : "get_weather" , "arguments" : { "city" : "Chicago", "unit": "f" } } )",
        R"({"args":{}})",
        R"({"name":"x"})",
        R"({})",
        R"({"name":"t","args":{"a":[1,-2.5e+3,0,0.25,true,false,null,{"b":[]}],"s":"q\"uo\\te é \n","e":1E5}})",
        "{\n  \"name\": \"multi\",\n  \"args\": {\n    \"text\": \"line\"\n  }\n}\n",
        R"({"args":{"name":"inner key named name is fine","args":{"args":1}},"name":"after"})",
    };
    for (const auto& b : good) {
        Ink2Json j;
        expect(feed(j, b) && j.complete(), "a valid body refused", b);
        for (size_t n = 0; n < b.size(); ++n) {
            Ink2Json p;
            const bool ok = feed(p, std::string_view(b).substr(0, n));
            expect(ok, "a prefix of a valid body refused", b.substr(0, n));
            // (a body followed only by whitespace is complete before its end)
            if (ok && p.complete()) {
                bool rest_ws = true;
                for (size_t k = n; k < b.size(); ++k) rest_ws = rest_ws && Ink2Json::ws(b[k]);
                expect(rest_ws, "a strict prefix reported complete", b.substr(0, n));
            }
        }
    }
    const std::vector<std::string> bad = {
        R"(["name"])", R"("name")", R"(42)", R"(null)",                   // the body is an object
        R"({"name":42})", R"({"name":{"a":1}})", R"({"name":""})",         // the name is a non-empty string
        R"({"args":"{}"})", R"({"args":[1]})", R"({"args":null})",         // the arguments are an object
        R"({"tool":"x"})", R"({"name":"a","name":"b"})", R"({"args":{},"arguments":{}})",   // keys: name / args, once
        R"({"name":"a",})", R"({"args":{"a":1,}})", R"({"args":{"a":[1,]}})",   // trailing commas
        R"({"args":{"a":01}})", R"({"args":{"a":1.}})", R"({"args":{"a":-}})", R"({"args":{"a":1e}})",   // numbers
        R"({"args":{"a":tru}})", R"({"args":{"a":nul}})", R"({"args":{a:1}})", R"({"args":{"a" 1}})",
        "{\"args\":{\"a\":\"line\nbreak\"}}", R"({"args":{"a":"bad \x escape"}})", R"({"args":{"a":"\u12G4"}})",
        R"({"name":"a"}})", R"({"name":"a"} x)", R"({"name":"a")", R"({"args":{"a":"open)",
    };
    for (const auto& b : bad) {
        Ink2Json j;
        expect(!(feed(j, b) && j.complete()), "an invalid body accepted", b);
    }
    {   // tool_choice naming a function: only that name
        Ink2Json a, b2, c;
        expect(feed(a, R"({"name":"get_weather","args":{}})", "get_weather") && a.complete(), "the named tool refused", "get_weather");
        expect(!feed(b2, R"({"name":"read_file")", "get_weather"), "another tool accepted under a named choice", "read_file");
        expect(!feed(c, R"({"name":"get_weath")", "get_weather"), "a cut name accepted under a named choice", "get_weath");
    }
    std::printf(fails ? "INKLING2 JSON TEST: %d FAILED\n" : "INKLING2 JSON TEST: PASS\n", fails);
    return fails ? 1 : 0;
}
