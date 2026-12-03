// tests/unit/tokenizer_raon_golden_test.cpp -- the "raon" pre-tokenizer (Raon-1 mini) and its NFC step.
//
// 1. unicode_nfc against Python's unicodedata.normalize("NFC") (Unicode 16.0.0, the version of llama.cpp's tables) on fixed
//    cases: composition, singletons, reordering by combining class, composition exclusions, blocked pairs, Hangul both
//    ways; and llama.cpp's handling of bytes that are not UTF-8 (each becomes U+FFFD). IE_RAON_NFC_CASES=<file> adds a
//    case file (one "input-hex expected-hex" line each, codepoints joined by '.'), as the exhaustive check writes it.
// 2. Encoding: tests/data/raon_pretok_lines.txt tokenised by llama.cpp's llama-tokenize (the Raon-1 mini support upstream
//    merged as #32176; CPU build, vocab only, specials parsed) -> tests/data/raon_pretok_ids.txt, one comma-separated line
//    per input line (the lines decode \n \r \t \\). Needs the Raon-1 mini GGUF (argv[1] or IE_RAON_GGUF), else that
//    part skips; exit 77 when it skips.
// Not checked here: HF tokenizers' own ids (llama.cpp's are the reference until a tokenizer.json is compared).
#include "ie/gguf.hpp"
#include "ie/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::string unescape(const std::string& s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[i + 1];
            if (c == 'n') { o += '\n'; ++i; continue; }
            if (c == 'r') { o += '\r'; ++i; continue; }
            if (c == 't') { o += '\t'; ++i; continue; }
            if (c == '\\') { o += '\\'; ++i; continue; }
        }
        o += s[i];
    }
    return o;
}
std::vector<std::string> read_lines(const char* rel) {
    std::ifstream f;
    for (const char* pre : {"", "../", "../../"}) { f.open(std::string(pre) + rel); if (f) break; f.clear(); }
    std::vector<std::string> out; std::string line;
    if (!f) return out;
    while (std::getline(f, line)) out.push_back(line);
    return out;
}
std::string join(const std::vector<int32_t>& ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) { if (i) s += ','; s += std::to_string(ids[i]); }
    return s;
}
std::string hex(const std::string& s) {
    std::string o; char b[4];
    for (unsigned char c : s) { std::snprintf(b, sizeof b, "%02x", c); o += b; }
    return o;
}
std::string utf8(uint32_t cp) {
    std::string o;
    if (cp < 0x80) o += char(cp);
    else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
    else { o += char(0xF0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 0x3F)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
    return o;
}
std::string cps(const std::string& dotted) {   // "41.30a" -> UTF-8
    std::string o; std::stringstream ss(dotted); std::string part;
    while (std::getline(ss, part, '.')) o += utf8(uint32_t(std::stoul(part, nullptr, 16)));
    return o;
}

int check_nfc() {
    struct Case { const char* in; const char* want; };
    static const Case kCases[] = {
        {"é", "é"},
        {"Å", "Å"},                                   // singleton
        {"q̣̇", "q̣̇"},                     // reordered by class, no composite
        {"각", "각"},                       // Hangul L V T
        {"क़", "क़"},                             // composition exclusion stays decomposed
        {"ẛ̣", "ẛ̣"},
        {"à̖̀", "à̖̀"},         // the second grave is blocked
        {"̈́", "̈́"},                             // two-codepoint singleton
        {"각", "각"},                             // Hangul LV + T
        {"가́ᆨ", "가́ᆨ"},     // T blocked by a mark
        {"Ǻ", "Ǻ"},
        {"Ą̊", "Ą̊"},
        {"Việt", "Việt"},
        {"plain ASCII text\n", "plain ASCII text\n"},
        {"\xff", "\xef\xbf\xbd"},                               // not UTF-8: U+FFFD per byte, as llama.cpp
        {"a\xc3", "a\xef\xbf\xbd"},                             // truncated
        {"\xc0\xaf", "\xef\xbf\xbd\xef\xbf\xbd"},               // overlong
        {"\xf4\x90\x80\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"},   // past U+10FFFF
    };
    int fails = 0;
    for (const auto& c : kCases) {
        const std::string got = ie::unicode_nfc(c.in);
        if (got != c.want) { ++fails; std::printf("  [FAIL] nfc(%s) = %s, want %s\n", hex(c.in).c_str(), hex(got).c_str(), hex(c.want).c_str()); }
    }
    size_t extra = 0;
    if (const char* p = std::getenv("IE_RAON_NFC_CASES"); p && *p) {
        std::ifstream f(p);
        if (!f) { std::printf("  [FAIL] cannot open IE_RAON_NFC_CASES=%s\n", p); return fails + 1; }
        std::string in, want;
        while (f >> in >> want) {
            ++extra;
            const std::string a = cps(in), b = cps(want), got = ie::unicode_nfc(a);
            if (got != b && ++fails <= 20) std::printf("  [FAIL] nfc(%s) = %s, want %s\n", in.c_str(), hex(got).c_str(), hex(b).c_str());
        }
    }
    std::printf("nfc: %zu fixed + %zu file cases, %d mismatches\n", sizeof(kCases) / sizeof(kCases[0]), extra, fails);
    return fails;
}
}  // namespace

int main(int argc, char** argv) {
    int fails = check_nfc();
    const char* path = argc > 1 ? argv[1] : std::getenv("IE_RAON_GGUF");
    if (!path || !*path) {
        std::printf("tokenizer_raon_golden_test: encoding SKIPPED (no Raon-1 mini GGUF; pass the path or set IE_RAON_GGUF)\n");
        return fails ? 1 : 77;
    }
    ie::GgufReader g;
    if (auto e = g.open(path); !e.empty()) { std::printf("tokenizer_raon_golden_test: SKIP (cannot open %s: %s)\n", path, e.c_str()); return fails ? 1 : 77; }
    ie::Tokenizer tok;
    if (auto e = tok.load_from_gguf(g); !e.empty()) { std::printf("tokenizer: %s\n", e.c_str()); return 1; }
    const auto lines = read_lines("tests/data/raon_pretok_lines.txt");
    const auto want = read_lines("tests/data/raon_pretok_ids.txt");
    if (lines.empty() || want.size() != lines.size()) { std::printf("corpus / ids missing or mismatched (%zu lines, %zu id lines)\n", lines.size(), want.size()); return 1; }
    if (!tok.pre_warning().empty()) { std::printf("  [FAIL] the loader still warns about the pre-tokenizer: %s\n", std::string(tok.pre_warning()).c_str()); ++fails; }
    int enc_fails = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string got = join(tok.encode(unescape(lines[i]), /*allow_special=*/true));
        if (got != want[i]) { ++enc_fails; std::printf("  [FAIL] line %zu: %s\n         got  %s\n         want %s\n", i + 1, lines[i].substr(0, 70).c_str(), got.substr(0, 160).c_str(), want[i].substr(0, 160).c_str()); }
    }
    fails += enc_fails;
    std::printf("tokenizer_raon_golden_test: %s (%zu lines, %d encoding mismatches)\n", fails ? "FAILED" : "OK", lines.size(), enc_fails);
    return fails ? 1 : 0;
}
