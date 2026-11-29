// Host-only: c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iinclude
// tests/unit/q27_ppl_reference_test.cpp -o /tmp/q27_ppl_reference_test
#include "ie/q27_ppl_reference.hpp"

#include <cstdio>
#include <fstream>
#include <filesystem>
#include <csignal>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>

using namespace ie::q27_ppl;
namespace {
int failures = 0, checks = 0;
void check(bool ok, std::string_view name) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %.*s\n", int(name.size()), name.data()); }
}
void put(std::string& bytes, size_t offset, uint64_t v, unsigned count = 4) {
    for (unsigned i = 0; i < count; ++i) bytes.at(offset + i) = char(uint8_t(v >> (8 * i)));
}
struct FlushFailure : std::stringbuf { int sync() override { return -1; } };
}

int main() {
    // Exactly representable fp16 values: ties at both top-1 and the top-K cutoff.
    const std::vector<double> tied_logits{1, 1, 2, 0, 2, 1};
    std::vector<uint32_t> ranked{5, 4, 3, 2, 1, 0};
    std::partial_sort(ranked.begin(), ranked.begin() + 4, ranked.end(), [&](uint32_t a, uint32_t b) {
        return logit_precedes(tied_logits, a, b);
    });
    check(std::vector<uint32_t>(ranked.begin(), ranked.begin() + 4) == std::vector<uint32_t>({2, 4, 0, 1}),
          "reference ranks descending logits then ascending IDs, including cutoff ties");
    uint32_t best = 0;
    for (uint32_t v = 1; v < tied_logits.size(); ++v) if (tied_logits[v] > tied_logits[best]) best = v;
    check(ranked.front() == best, "self-reference top-1 matches candidate argmax with fp16 ties");
    std::vector<int32_t> tokens{1, 2, 3};
    std::vector<std::string> vocab(128);
    for (size_t i = 0; i < vocab.size(); ++i) vocab[i] = "token" + std::to_string(i);
    const auto vf = [&] { return vocabulary_fingerprint(uint32_t(vocab.size()), [&](uint32_t i) { return vocab[i]; }); };
    Identity id{2, 128, token_fingerprint(tokens), vf()};
    Reference ref;
    for (unsigned row = 0; row < id.positions; ++row) for (uint32_t k = 0; k < top_k; ++k) {
        ref.ids.push_back(int32_t(k)); ref.logprobs.push_back(float(-4.5 - k * .01));
    }
    double top_mass = 0;
    for (uint32_t k = 0; k < top_k; ++k) top_mass += std::exp(double(ref.logprobs[k]));
    ref.tail_logprobs.assign(id.positions, std::log1p(-top_mass));
    std::ostringstream out(std::ios::binary);
    check(write_reference(out, id, ref).empty(), "valid reference writes");
    const auto bytes = out.str();
    check(bytes.size() == header_bytes + id.positions * (top_k * 8 + 8), "canonical payload size");
    check(bytes.substr(0, 8) == magic && uint8_t(bytes[8]) == 2 && uint8_t(bytes[12]) == 64,
          "versioned little-endian header");
    auto read = [&](const std::string& data, const Identity& expected, Reference& result) {
        std::istringstream in(data, std::ios::binary);
        return read_reference(in, expected, result);
    };
    Reference roundtrip;
    check(read(bytes, id, roundtrip).empty() && roundtrip.ids == ref.ids && roundtrip.logprobs == ref.logprobs &&
          roundtrip.tail_logprobs == ref.tail_logprobs,
          "valid roundtrip (no model/quant/placement identity restriction)");
    auto rejects = [&](const std::string& data, std::string_view name, const Identity& expected) {
        Reference result = ref;
        check(!read(data, expected, result).empty() && result.ids.empty() && result.logprobs.empty() &&
              result.tail_logprobs.empty(), name);
    };
    for (size_t size : {size_t(0), size_t(7), size_t(8), size_t(35), size_t(36), bytes.size() - 1})
        rejects(bytes.substr(0, size), "reject truncated header/payload", id);
    rejects(bytes + 'x', "reject trailing payload", id);
    rejects(std::string(8, '\0'), "reject legacy reference", id);
    auto changed = bytes; changed[7] = '9'; rejects(changed, "reject unknown version", id);
    changed = bytes.substr(0, header_bytes + ref.ids.size() * 8); changed[7] = '2';
    rejects(changed, "reject v2 shape without explicit tail", id);
    changed[7] = '3'; rejects(changed, "reject old payload relabeled as v3", id);
    for (size_t offset : {size_t(8), size_t(12), size_t(16)}) {
        changed = bytes; put(changed, offset, UINT32_MAX);
        rejects(changed, "reject malicious dimensions before allocation", id);
    }
    Identity wrong = id; ++wrong.positions; rejects(bytes, "reject position count mismatch", wrong);
    wrong = id; ++wrong.vocab; rejects(bytes, "reject vocabulary size mismatch", wrong);
    tokens[2] = 4; wrong = id; wrong.tokens = token_fingerprint(tokens);
    check(wrong.tokens != id.tokens, "fingerprint includes final target token");
    rejects(bytes, "reject equal-length different token stream", wrong);
    tokens = {0, 1, 2, 3};
    check(token_fingerprint(tokens) != id.tokens, "fingerprint includes added BOS");
    std::swap(vocab[0], vocab[1]); wrong = id; wrong.vocabulary = vf();
    check(wrong.vocabulary != id.vocabulary, "vocabulary fingerprint preserves ID ordering");
    rejects(bytes, "reject same-sized different vocabulary", wrong);
    auto delim_hash = [](std::vector<std::string> v) {
        return vocabulary_fingerprint(uint32_t(v.size()), [&](uint32_t i) { return v[i]; });
    };
    check(delim_hash({"ab", "c"}) != delim_hash({"a", "bc"}), "vocabulary has unambiguous string boundaries");
    check(delim_hash({std::string("a\0b", 3)}) != delim_hash({"a"}), "vocabulary includes embedded NUL");
    for (uint32_t value : {uint32_t(-1), id.vocab, UINT32_MAX}) {
        changed = bytes; put(changed, header_bytes, value);
        rejects(changed, "reject negative/out-of-range token IDs", id);
    }
    changed = bytes; put(changed, header_bytes + 4, 0);
    rejects(changed, "reject duplicate token IDs within row", id);
    const size_t probs = header_bytes + ref.ids.size() * 4;
    for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(), 0.1f}) {
        changed = bytes; put(changed, probs, std::bit_cast<uint32_t>(value));
        rejects(changed, "reject NaN/Inf/positive logprobs", id);
    }
    changed = bytes; put(changed, probs + 4, std::bit_cast<uint32_t>(-4.0f));
    rejects(changed, "reject unsorted top-K (invalid top-token agreement)", id);
    changed = bytes;
    for (size_t k = 0; k < top_k; ++k) put(changed, probs + 4 * k, std::bit_cast<uint32_t>(-1.0f));
    rejects(changed, "reject probability mass over one", id);
    const size_t tails = probs + ref.logprobs.size() * 4;
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(), 0.1}) {
        changed = bytes; put(changed, tails, std::bit_cast<uint64_t>(value), 8);
        rejects(changed, "reject invalid nonempty tail log mass", id);
    }
    changed = bytes; put(changed, tails, std::bit_cast<uint64_t>(-1000.0), 8);
    rejects(changed, "reject incomplete total probability mass", id);
    changed = bytes; put(changed, header_bytes + top_k * 4, UINT32_MAX);
    rejects(changed, "validate final row, not only first", id);
    Reference invalid = ref; invalid.ids.pop_back();
    std::ostringstream empty;
    check(!write_reference(empty, id, invalid).empty() && empty.str().empty(), "invalid output rejected before writing");
    FlushFailure broken; std::ostream fail(&broken);
    check(!write_reference(fail, id, ref).empty(), "report delayed flush failure");
    std::ofstream full("/dev/full", std::ios::binary);
    check(full.is_open() && !write_reference(full, id, ref).empty(), "report real device write failure");

    // Exercise the same tail and KL helpers as the evaluator, with independently
    // known two-bucket distributions. No subtraction of almost-equal masses.
    const auto log_z = [](const std::vector<double>& logits) {
        const double mx = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (double x : logits) sum += std::exp(x - mx);
        return mx + std::log(sum);
    };
    std::array<int32_t, top_k> selected;
    for (uint32_t k = 0; k < top_k; ++k) selected[k] = int32_t(k);
    const auto make_reference = [&](const std::vector<double>& logits) {
        Reference r;
        const double z = log_z(logits);
        r.ids.assign(selected.begin(), selected.end());
        for (int32_t k : selected) r.logprobs.push_back(float(logits[k] - z));
        r.tail_logprobs.push_back(tail_logprob(logits, selected, z));
        return r;
    };
    const auto divergence = [&](const Reference& r, const std::vector<double>& logits) {
        const double z = log_z(logits);
        return grouped_kl(std::span<const int32_t, top_k>(r.ids.data(), top_k),
                          std::span<const float, top_k>(r.logprobs.data(), top_k), r.tail_logprobs[0],
                          logits, z, tail_logprob(logits, std::span<const int32_t, top_k>(r.ids.data(), top_k), z));
    };
    std::vector<double> baseline(128, -1), candidate(128, -1000);
    std::fill_n(baseline.begin(), top_k, 0);
    std::fill_n(candidate.begin(), top_k, 0);
    const Reference moderate = make_reference(baseline);
    check(std::abs(tail_logprob(candidate, selected, log_z(candidate)) + 1000) < 1e-12,
          "candidate tail log mass survives probability underflow");
    const double p_tail = 1 / (1 + std::exp(1.0)), p_top = 1 - p_tail;
    const double expected_kl = p_top * std::log(p_top) + p_tail * (std::log(p_tail) + 1000);
    check(std::abs(divergence(moderate, candidate) - expected_kl) < 1e-6,
          "grouped KL includes full tiny-candidate-tail divergence without floor");
    check(std::abs(divergence(moderate, baseline)) < 1e-6, "identical baseline has near-zero grouped KL");

    // Only the first top token carries appreciable mass. Preserve the baseline
    // tail explicitly even though its top-64 probabilities round to mass one.
    std::vector<double> sharp(128, -99);
    sharp[0] = 0;
    std::fill(sharp.begin() + top_k, sharp.end(), -100);
    const Reference sharp_ref = make_reference(sharp);
    Identity sharp_id{1, 128, 11, 22};
    std::ostringstream sharp_out(std::ios::binary);
    check(write_reference(sharp_out, sharp_id, sharp_ref).empty(), "sharp baseline reference writes");
    Reference sharp_roundtrip;
    check(read(sharp_out.str(), sharp_id, sharp_roundtrip).empty() &&
          sharp_roundtrip.tail_logprobs == sharp_ref.tail_logprobs, "tiny baseline tail survives serialization exactly");
    candidate = sharp;
    std::fill(candidate.begin() + top_k, candidate.end(), -1000);
    const double sharp_expected = 64 * std::exp(-100.0) * 900;
    check(std::abs(divergence(sharp_roundtrip, candidate) / sharp_expected - 1) < 1e-12,
          "tiny baseline tail contributes even when rounded top mass is one");
    check(std::abs(divergence(sharp_roundtrip, sharp)) < 1e-12, "identical sharp reference has near-zero KL");
    const Reference underflow_ref = make_reference(candidate);
    std::ostringstream underflow_out(std::ios::binary);
    Reference underflow_roundtrip;
    check(write_reference(underflow_out, sharp_id, underflow_ref).empty() &&
          read(underflow_out.str(), sharp_id, underflow_roundtrip).empty() &&
          underflow_roundtrip.tail_logprobs[0] < -900 &&
          underflow_roundtrip.tail_logprobs == underflow_ref.tail_logprobs,
          "baseline tail below double probability range remains finite in reference");

    // Excluded IDs need not be a contiguous prefix or in ID order. Put the
    // largest included logit last to exercise online accumulator rescaling.
    std::vector<double> scattered(128, -1100);
    for (uint32_t k = 0; k < top_k; ++k) { selected[k] = int32_t(126 - 2 * k); scattered[selected[k]] = 0; }
    scattered.back() = -1000;
    check(std::abs(tail_logprob(scattered, selected, log_z(scattered)) - (-1000 - std::log(64.0))) < 1e-12,
          "tail excludes actual unsorted IDs and rescales for a later maximum");
    for (uint32_t k = 0; k < top_k; ++k) selected[k] = int32_t(k);
    std::vector<double> full_vocab(top_k, 0);
    Reference no_tail = make_reference(full_vocab);
    Identity no_tail_id{1, top_k, 33, 44};
    std::ostringstream no_tail_out(std::ios::binary);
    Reference no_tail_roundtrip;
    check(no_tail.tail_logprobs[0] == -std::numeric_limits<double>::infinity() &&
          write_reference(no_tail_out, no_tail_id, no_tail).empty() &&
          read(no_tail_out.str(), no_tail_id, no_tail_roundtrip).empty(), "vocabulary equal to top-K has serializable zero tail mass");
    check(std::isfinite(divergence(no_tail_roundtrip, full_vocab)) &&
          std::abs(divergence(no_tail_roundtrip, full_vocab)) < 1e-6, "zero tails contribute zero, never NaN");
    no_tail.tail_logprobs[0] = -1000;
    check(!validate(no_tail_id, no_tail).empty(), "reject nonzero tail when top-K covers vocabulary");
    Reference missing_tail = ref; missing_tail.tail_logprobs.pop_back();
    check(!validate(id, missing_tail).empty(), "reject missing final tail entry");

    namespace fs = std::filesystem;
    char directory[] = "/tmp/q27-ppl-reference-XXXXXX";
    if (!::mkdtemp(directory)) { std::perror("mkdtemp"); return 1; }
    const fs::path root(directory), destination = root / "reference";
    const auto contents = [](const fs::path& path) {
        std::ifstream f(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    const auto temporary = [&]() -> fs::path {
        for (const auto& entry : fs::directory_iterator(root))
            if (entry.path().filename().string().starts_with("reference.tmp.")) return entry.path();
        return {};
    };
    check(write_reference_atomic(destination.string(), id, ref).empty() && contents(destination) == bytes,
          "atomic creation publishes complete reference");
    { std::ofstream f(destination); f << "previous reference"; }
    const auto original = contents(destination);
    { std::ofstream f(root / "reference.tmp"); f << "unrelated"; }
    check(!write_reference_atomic(destination.string(), id, invalid).empty() && contents(destination) == original && temporary().empty(),
          "invalid write preserves previous reference and cleans only owned temporary");
    check(!detail::atomic_write(destination.string(), [](std::ostream& f) {
        f << "partial"; f.flush(); return std::string("injected failure");
    }).empty() && contents(destination) == original && temporary().empty(), "partial writer failure preserves previous reference");
    try {
        detail::atomic_write(destination.string(), [](std::ostream& f) -> std::string {
            f << "partial"; f.flush(); throw std::runtime_error("injected exception");
        });
        check(false, "writer exception propagated");
    } catch (const std::runtime_error&) {
        check(contents(destination) == original && temporary().empty(), "exception cleans temporary and preserves previous reference");
    }
    const pid_t interrupted = ::fork();
    if (interrupted == 0) {
        detail::atomic_write(destination.string(), [](std::ostream& f) -> std::string {
            f << "partial"; f.flush(); ::_exit(17);
        });
        ::_exit(18);
    }
    int status = 0;
    check(interrupted > 0 && ::waitpid(interrupted, &status, 0) == interrupted && WIFEXITED(status) && WEXITSTATUS(status) == 17 &&
          contents(destination) == original, "abrupt process exit preserves previous reference");
    const auto orphan = temporary();
    check(!orphan.empty() && contents(orphan) == "partial", "abrupt exit only leaves its unique temporary");
    if (!orphan.empty()) fs::remove(orphan);
    const pid_t limited = ::fork();
    if (limited == 0) {
        ::signal(SIGXFSZ, SIG_IGN);
        struct rlimit limit{32, 32};
        if (::setrlimit(RLIMIT_FSIZE, &limit) != 0) ::_exit(2);
        ::_exit(write_reference_atomic(destination.string(), id, ref).empty() ? 3 : 0);
    }
    check(limited > 0 && ::waitpid(limited, &status, 0) == limited && WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
          contents(destination) == original && temporary().empty(), "real partial file write failure preserves old reference");
    check(write_reference_atomic(destination.string(), id, ref).empty() && contents(destination) == bytes && temporary().empty(),
          "successful atomic replacement publishes exact reference and removes temporary name");
    fs::create_symlink(destination, root / "symlink");
    fs::create_symlink(root / "missing", root / "dangling");
    fs::create_directory(root / "directory");
    check(::mkfifo((root / "fifo").c_str(), 0600) == 0, "create FIFO fixture");
    for (const auto* name : {"symlink", "dangling", "directory", "fifo"}) {
        const auto type = fs::symlink_status(root / name).type();
        check(!write_reference_atomic((root / name).string(), id, ref).empty() &&
              fs::symlink_status(root / name).type() == type && contents(destination) == bytes,
              "reject nonregular destination without following, unlinking or blocking");
    }
    check(!write_reference_atomic("/dev/full", id, ref).empty() && fs::is_character_file("/dev/full"),
          "reject device destination without replacing it");
    check(!detail::atomic_write(destination.string(), [&](std::ostream& f) {
        const auto owned = temporary();
        fs::rename(owned, root / "moved-owned-temp");
        { std::ofstream replacement(owned); replacement << "unrelated replacement"; }
        f << "candidate"; return std::string();
    }).empty() && contents(temporary()) == "unrelated replacement" && contents(destination) == bytes,
          "replaced temporary is neither published nor unlinked");
    fs::remove(temporary());
    check(!detail::atomic_write(destination.string(), [&](std::ostream& f) {
        fs::rename(destination, root / "saved-reference");
        fs::create_symlink(root / "reference.tmp", destination);
        f << "candidate"; return std::string();
    }).empty() && fs::is_symlink(destination) && contents(root / "saved-reference") == bytes && temporary().empty(),
          "destination replaced during write is preserved and publication refused");
    check(contents(root / "reference.tmp") == "unrelated", "unrelated sibling never unlinked or overwritten");
    fs::remove_all(root); // Only this test's exclusively created fixture directory.
    std::printf("q27_ppl_reference: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
