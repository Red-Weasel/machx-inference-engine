// Host-only reference format for ie-q27-ppl. All integers and IEEE float bits
// are little-endian. Fingerprints are FNV-1a-64 (identity checks, not signatures).
// Model weights, quantization and placement deliberately do not enter identity:
// comparisons require the same evaluated token stream and ordered vocabulary.
// V3 appends one float64 tail log mass per position after IDs and float32 top-K
// logprobs. Legacy n/K-only and V2 (no explicit tail) files must be regenerated.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace ie::q27_ppl {
inline constexpr uint32_t top_k = 64;
inline constexpr std::string_view magic = "Q27REF03";
inline constexpr uint64_t header_bytes = 36;

// Input logits have already been checked finite. Match the candidate argmax's
// lowest-ID choice on ties, including ties at the reference top-K cutoff.
inline bool logit_precedes(std::span<const double> logits, uint32_t a, uint32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
}

struct Fingerprint {
    uint64_t value = 14695981039346656037ull;
    void byte(uint8_t v) { value = (value ^ v) * 1099511628211ull; }
    void integer(uint64_t v) { for (unsigned i = 0; i < 8; ++i) byte(uint8_t(v >> (8 * i))); }
    void text(std::string_view s) { integer(s.size()); for (unsigned char c : s) byte(c); }
};

inline uint64_t token_fingerprint(std::span<const int32_t> ids) {
    Fingerprint h;
    h.text("q27-evaluated-tokens-v2"); h.integer(ids.size());
    for (int32_t id : ids) h.integer(uint32_t(id));
    return h.value;
}

// Token strings are length-delimited and hashed in token-ID order, including
// specials. The stream fingerprint already captures BOS and tokenizer choices.
template<class TokenString>
uint64_t vocabulary_fingerprint(uint32_t size, TokenString token) {
    Fingerprint h;
    h.text("q27-ordered-vocabulary-v2"); h.integer(size);
    for (uint32_t i = 0; i < size; ++i) h.text(token(i));
    return h.value;
}

struct Identity {
    uint32_t positions = 0, vocab = 0;
    uint64_t tokens = 0, vocabulary = 0;
};
struct Reference {
    std::vector<int32_t> ids;
    std::vector<float> logprobs;
    // One float64 log mass per position, computed from all baseline tail logits.
    // Subtracting the rounded top-K mass from one loses sharp-distribution tails.
    std::vector<double> tail_logprobs;
};

// Finite logits, their full-vocabulary log normalizer, and exactly top_k unique
// in-range excluded IDs. One extra vocabulary sweep, O(top_k) scratch, no dense
// mask or per-token ID lookup. Online rescaling preserves even exp(-1000) tails.
inline double tail_logprob(std::span<const double> logits,
                           std::span<const int32_t, top_k> excluded, double log_z) {
    if (logits.size() == top_k) return -std::numeric_limits<double>::infinity();
    std::array<int32_t, top_k> sorted;
    std::copy(excluded.begin(), excluded.end(), sorted.begin());
    std::sort(sorted.begin(), sorted.end());
    double mx = -std::numeric_limits<double>::infinity(), sum = 0;
    size_t next = 0;
    for (size_t v = 0; v < logits.size(); ++v) {
        if (next < top_k && v == size_t(sorted[next])) { ++next; continue; }
        const double x = logits[v];
        if (x > mx) { sum = sum * std::exp(mx - x) + 1; mx = x; }
        else sum += std::exp(x - mx);
    }
    return std::min(0.0, (mx - log_z) + std::log(sum));
}

// KL for the existing top-K plus one tail bucket grouping. The validated inputs
// have finite tails unless the vocabulary is exactly top_k; then both tails are
// zero mass and contribute zero rather than subtracting infinities.
inline double grouped_kl(std::span<const int32_t, top_k> ids,
                         std::span<const float, top_k> ref_logprobs, double ref_tail,
                         std::span<const double> logits, double log_z, double candidate_tail) {
    double d = 0;
    for (size_t k = 0; k < top_k; ++k)
        d += std::exp(double(ref_logprobs[k])) * (double(ref_logprobs[k]) - (logits[ids[k]] - log_z));
    if (std::isfinite(ref_tail))
        d += std::exp(ref_tail) * (ref_tail - candidate_tail);
    return d;
}

inline void write_integer(std::ostream& out, uint64_t v, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.put(char(uint8_t(v >> (8 * i))));
}
inline uint64_t read_integer(std::istream& in, unsigned bytes) {
    uint64_t v = 0;
    for (unsigned i = 0; i < bytes; ++i) v |= uint64_t(uint8_t(in.get())) << (8 * i);
    return v;
}

inline std::string validate(const Identity& id, const Reference& ref) {
    if (!id.positions || id.vocab < top_k || id.vocab > uint32_t(INT32_MAX)) return "invalid reference dimensions";
    const uint64_t entries = uint64_t(id.positions) * top_k;
    if (ref.ids.size() != entries || ref.logprobs.size() != entries || ref.tail_logprobs.size() != id.positions)
        return "incomplete reference payload";
    for (uint32_t pos = 0; pos < id.positions; ++pos) {
        const size_t offset = size_t(pos) * top_k;
        std::array<int32_t, top_k> sorted;
        double mass = 0;
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t token = ref.ids[offset + k];
            const float lp = ref.logprobs[offset + k];
            if (token < 0 || uint32_t(token) >= id.vocab) return "reference token ID out of range at position " + std::to_string(pos);
            if (!std::isfinite(lp) || lp > 0) return "reference logprob must be finite and nonpositive at position " + std::to_string(pos);
            if (k && lp > ref.logprobs[offset + k - 1]) return "reference top-K logprobs are not descending at position " + std::to_string(pos);
            mass += std::exp(double(lp)); sorted[k] = token;
        }
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            return "duplicate reference token ID at position " + std::to_string(pos);
        const double tail = ref.tail_logprobs[pos];
        if ((id.vocab == top_k && tail != -std::numeric_limits<double>::infinity()) ||
            (id.vocab > top_k && (!std::isfinite(tail) || tail > 0)))
            return "invalid reference tail logprob at position " + std::to_string(pos);
        // Allow float serialization rounding, but require a complete distribution.
        if (std::abs(mass + std::exp(tail) - 1.0) > 1e-6)
            return "reference probability mass does not sum to one at position " + std::to_string(pos);
    }
    return {};
}

inline std::string read_reference(std::istream& in, const Identity& expected, Reference& out) {
    out = {};
    char tag[8]{};
    in.read(tag, sizeof(tag));
    if (!in) return "truncated reference header; regenerate with --ref-out";
    if (std::string_view(tag, sizeof(tag)) != magic)
        return "unsupported or legacy reference format; regenerate with --ref-out";
    const uint32_t n = uint32_t(read_integer(in, 4)), k = uint32_t(read_integer(in, 4));
    const uint32_t vocab = uint32_t(read_integer(in, 4));
    const uint64_t tokens = read_integer(in, 8), vocabulary = read_integer(in, 8);
    if (!in) return "truncated reference header";
    if (n != expected.positions || k != top_k || vocab != expected.vocab)
        return "reference dimensions do not match evaluated tokens/vocabulary";
    if (tokens != expected.tokens) return "reference token-stream fingerprint mismatch";
    if (vocabulary != expected.vocabulary) return "reference vocabulary fingerprint mismatch";
    // Check exact length before allocating. Counts come from the current run,
    // never from an unchecked file; reject trailing data as well as truncation.
    const uint64_t entries = uint64_t(n) * top_k, bytes = header_bytes + entries * 8 + uint64_t(n) * 8;
    in.seekg(0, std::ios::end);
    const auto end = in.tellg();
    if (!in || end < 0 || uint64_t(end) != bytes) return "reference payload is truncated or has trailing data";
    if (entries > std::numeric_limits<size_t>::max() / sizeof(float)) return "reference is too large";
    in.seekg(std::streamoff(header_bytes), std::ios::beg);
    Reference candidate;
    candidate.ids.resize(size_t(entries)); candidate.logprobs.resize(size_t(entries));
    candidate.tail_logprobs.resize(n);
    for (auto& v : candidate.ids) v = std::bit_cast<int32_t>(uint32_t(read_integer(in, 4)));
    for (auto& v : candidate.logprobs) v = std::bit_cast<float>(uint32_t(read_integer(in, 4)));
    for (auto& v : candidate.tail_logprobs) v = std::bit_cast<double>(read_integer(in, 8));
    if (!in || in.peek() != std::char_traits<char>::eof() || in.bad()) return "reference payload read failed";
    if (auto error = validate(expected, candidate); !error.empty()) return error;
    out = std::move(candidate);
    return {};
}

inline std::string write_reference(std::ostream& out, const Identity& id, const Reference& ref) {
    if (auto error = validate(id, ref); !error.empty()) return error;
    out.write(magic.data(), magic.size());
    write_integer(out, id.positions, 4); write_integer(out, top_k, 4); write_integer(out, id.vocab, 4);
    write_integer(out, id.tokens, 8); write_integer(out, id.vocabulary, 8);
    for (int32_t v : ref.ids) write_integer(out, uint32_t(v), 4);
    for (float v : ref.logprobs) write_integer(out, std::bit_cast<uint32_t>(v), 4);
    for (double v : ref.tail_logprobs) write_integer(out, std::bit_cast<uint64_t>(v), 8);
    out.flush();
    return out ? std::string() : "reference output write/flush failed";
}

namespace detail {
// Keep the exclusively created descriptor open: reopening a temporary by name
// could follow an unrelated replacement. Cleanup only removes our own inode.
struct Temporary {
    std::string path;
    int fd = -1;
    struct stat identity{};
    bool identified = false;
    bool owns_path() const {
        struct stat current{};
        return identified && ::lstat(path.c_str(), &current) == 0 &&
               current.st_dev == identity.st_dev && current.st_ino == identity.st_ino;
    }
    ~Temporary() {
        if (fd >= 0) ::close(fd);
        if (owns_path()) ::unlink(path.c_str());
    }
};

class DescriptorBuffer : public std::streambuf {
    int fd_;
    std::array<char, 16384> bytes_{};
    bool failed_ = false;
public:
    explicit DescriptorBuffer(int fd) : fd_(fd) { setp(bytes_.data(), bytes_.data() + bytes_.size()); }
    int sync() override {
        if (failed_) return -1;
        const char* p = pbase();
        while (p < pptr()) {
            const ssize_t n = ::write(fd_, p, size_t(pptr() - p));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { failed_ = true; return -1; }
            p += n;
        }
        setp(bytes_.data(), bytes_.data() + bytes_.size());
        return 0;
    }
    int_type overflow(int_type c) override {
        if (sync() != 0) return traits_type::eof();
        if (!traits_type::eq_int_type(c, traits_type::eof())) { *pptr() = traits_type::to_char_type(c); pbump(1); }
        return traits_type::not_eof(c);
    }
};

// The callback boundary also permits host tests to inject partial-write failures
// and abrupt process exits. Only rename publishes bytes; no destination is opened
// for writing. SIGKILL may leave this uniquely named temporary, never a torn ref.
template<class Writer>
std::string atomic_write(const std::string& path, Writer writer) {
    struct stat before{};
    const bool existed = ::lstat(path.c_str(), &before) == 0;
    if ((!existed && errno != ENOENT) || (existed && !S_ISREG(before.st_mode)))
        return "reference destination must be absent or a regular file (no symlinks/devices/FIFOs/directories)";
    Temporary temp;
    temp.path = path + ".tmp.XXXXXX";
    temp.fd = ::mkstemp(temp.path.data());
    if (temp.fd < 0) return "cannot create sibling reference temporary";
    if (::fstat(temp.fd, &temp.identity) != 0) return "cannot identify reference temporary";
    temp.identified = true;
    DescriptorBuffer buffer(temp.fd);
    std::ostream out(&buffer);
    if (auto error = writer(out); !error.empty()) return error;
    out.flush();
    if (!out) return "reference temporary write/flush failed";
    if (::fsync(temp.fd) != 0) return "reference temporary sync failed";
    const int close_result = ::close(temp.fd);
    temp.fd = -1; // close must not be retried on Linux, including EINTR.
    if (close_result != 0) return "reference temporary close failed";
    if (!temp.owns_path()) return "reference temporary was replaced; refusing to publish";
    struct stat now{};
    const bool exists_now = ::lstat(path.c_str(), &now) == 0;
    if ((!exists_now && errno != ENOENT) || exists_now != existed ||
        (exists_now && (!S_ISREG(now.st_mode) || now.st_dev != before.st_dev || now.st_ino != before.st_ino)))
        return "reference destination changed while writing; refusing to replace it";
    if (::rename(temp.path.c_str(), path.c_str()) != 0) return "reference atomic rename failed";
    temp.identified = false;
    return {};
}
} // namespace detail

inline std::string write_reference_atomic(const std::string& path, const Identity& id, const Reference& ref) {
    return detail::atomic_write(path, [&](std::ostream& out) { return write_reference(out, id, ref); });
}
} // namespace ie::q27_ppl
