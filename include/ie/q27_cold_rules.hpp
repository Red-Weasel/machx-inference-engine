// CPU-only admission rules for the two-card Qwen27 lane victim slot.
#pragma once
#include <algorithm>
#include <charconv>
#include <cerrno>
#include <initializer_list>
#include <sys/stat.h>
#include <cstdint>
#include <cstring>
#include <span>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace ie::q27cold {
// Never let a failure in submit (which might already have enqueued work) or
// async delivery bypass the lifetime fence. The backup fence MUST establish
// quiescence or fail-stop; it may not return/throw with DMA still possible.
template<class Issue, class Fence, class Backup, class Deliver>
bool finish_batch(Issue issue, Fence fence, Backup backup, Deliver deliver) {
    static_assert(noexcept(backup()), "backup fence may not unwind through the owners");
    bool ok = true;
    try { issue(); } catch (...) { ok = false; }
    try { fence(); } catch (...) { ok = false; backup(); }
    try { return deliver() && ok; } catch (...) { return false; }
}
// A failed first reset must not skip the second shard; a failed second reset
// must not let a successful first reset authorize prefill.
template<class Reset>
bool reset_both(Reset reset) {
    bool clean=true;
    for (uint32_t i=0; i<2; ++i) {
        try { if (!reset(i)) clean=false; } catch (...) { clean=false; }
    }
    return clean;
}
constexpr uint64_t chunk_bytes = 8ull << 20;
constexpr uint64_t cap = 4ull << 30, floor = 24ull << 30;
constexpr bool room(uint64_t available, uint64_t charge) {
    return charge && charge <= cap && available >= floor && charge <= available - floor;
}
// A hybrid endpoint cannot be truncated: the full recurrent state belongs to
// this depth, and at least one prompt token must remain for logits.
constexpr bool prefer(uint32_t cold, uint32_t hot, size_t prompt) {
    return cold > hot && cold < prompt;
}
inline bool prefix(const void* key, uint32_t n, std::span<const int32_t> ids) {
    return n && n <= ids.size() && std::memcmp(key,ids.data(),size_t(n)*sizeof(int32_t))==0;
}
// Deserialize K, then V. Each packed row is one (layer, KV head) slice;
// untouched context beyond the restored depth must keep its destination stride.
template<class Elem, class Copy>
void unpack_planes(Elem* k, Elem* v, uint64_t rows, uint32_t ctx, uint32_t width, uint32_t depth, Copy copy) {
    for (auto* plane : {k,v}) for (uint64_t r=0; r<rows; ++r)
        copy(plane+r*ctx*width, size_t(depth)*width*sizeof(Elem));
}
// Zero means invalid or too large (all layout factors must be positive).
constexpr uint64_t product(std::initializer_list<uint64_t> dims) {
    uint64_t n = 1;
    for (auto d : dims) { if (!d || n > cap / d) return 0; n *= d; }
    return n;
}
inline bool number(std::string_view s, uint64_t& n) {
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
inline const char* check_limit(uint64_t current, std::string_view value, uint64_t charge) {
    if (value == "max") return nullptr;
    uint64_t limit;
    if (!number(value, limit)) return "cg_probe";
    if (current > limit || !room(limit-current, charge)) return "cg_floor";
    return nullptr;
}
inline bool scalar(const std::string& path, std::string& s) {
    std::ifstream f(path); std::string extra;
    return bool(f >> s) && !(f >> extra) && f.eof() && !f.bad();
}
// Support the standard full cgroup2 mount only. Never equate a missing or
// unparsable limit/current with unlimited. A v1 memory controller is unsupported.
namespace detail {
inline constexpr char cgroup_mount[] = "/sys/fs/cgroup";
inline const char* admission_from(uint64_t charge, const std::string& proc, const std::string& base) {
    std::ifstream mem(proc + "/meminfo"); std::string line, s, unit, extra;
    uint64_t kb = 0;
    while (std::getline(mem,line)) if (line.starts_with("MemAvailable:")) {
        std::istringstream row(line.substr(13));
        if (!(row >> s >> unit) || unit != "kB" || row >> extra || !number(s,kb)) return "mem_probe";
        break;
    }
    if (!kb || kb > UINT64_MAX / 1024) return "mem_probe";
    if (!room(kb * 1024, charge)) return "mem_floor";
    std::ifstream mounts(proc + "/self/mountinfo"); bool mounted = false;
    while (std::getline(mounts,line)) {
        std::istringstream row(line); std::string a,b,c,root,point;
        if (!(row >> a >> b >> c >> root >> point)) return "cg_probe";
        if (point == cgroup_mount) {
            if (mounted || root != "/" || line.find(" - cgroup2 ") == std::string::npos) return "cg_probe";
            mounted = true;
        } else if (point.starts_with(std::string_view("/sys/fs/cgroup/"))) return "cg_probe";
    }
    if (!mounted || !mounts.eof()) return "cg_probe";
    std::ifstream groups(proc + "/self/cgroup"); std::string path;
    while (std::getline(groups,line)) {
        auto i = line.find(':'), j = line.find(':',i + 1);
        if (i == line.npos || j == line.npos) return "cg_probe";
        if (line.starts_with("0::")) { if (!path.empty()) return "cg_probe"; path = line.substr(3); }
        else if (("," + line.substr(i+1,j-i-1) + ",").find(",memory,") != line.npos) return "cg_probe";
    }
    if (!groups.eof() || !path.starts_with('/') || path.find("//") != path.npos ||
        (path + "/").find("/../") != path.npos || (path + "/").find("/./") != path.npos) return "cg_probe";
    // A real hierarchy root has no memory.max; require a visible memory controller.
    // Refuse a namespace root with memory limits but hidden ancestors.
    std::ifstream ctl(base + "/cgroup.controllers"); bool memory = false;
    while (ctl >> s) memory |= s == "memory";
    struct stat st{};
    if (!ctl.eof() || !memory || ::stat((base + "/memory.max").c_str(),&st)==0 || errno!=ENOENT) return "cg_probe";
    while (path != "/") {
        uint64_t current;
        if (!scalar(base+path+"/memory.current",s) || !number(s,current)) return "cg_probe";
        for (auto name : {"/memory.max", "/memory.high"}) {
            if (!scalar(base+path+name,s)) return "cg_probe";
            if (const char* why=check_limit(current,s,charge)) return why;
        }
        path.resize(std::max<size_t>(1,path.rfind('/')));
    }
    return nullptr;
}
} // namespace detail
inline const char* admission(uint64_t charge) {
    return detail::admission_from(charge, "/proc", detail::cgroup_mount);
}
} // namespace ie::q27cold
