// Host-only: the byte gate that decides whether two long 27B TP snapshots can coexist.
#include "ie/fleet_cache_budget.hpp"
#include "ie/q27_cold_rules.hpp"
#include "ie/snapshot_copy_fence.hpp"
#include <sys/wait.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>

using ie::fleet_card_fit;
using enum ie::FleetCardFit;
constexpr uint64_t a = 1601208320, b = 1509392384;
static_assert(fleet_card_fit(0, a, 3060000000) == Fits);
static_assert(fleet_card_fit(0, b, 3060000000) == Fits);
static_assert(fleet_card_fit(a, b, 3060000000) == Evict);
static_assert(fleet_card_fit(b, a, 3060000000) == Evict);
static_assert(fleet_card_fit(a, b, 3250000000) == Fits);
static_assert(fleet_card_fit(a, b, a + b) == Fits);
static_assert(fleet_card_fit(a, b, a + b - 1) == Evict);
static_assert(fleet_card_fit(a, b, b - 1) == Oversize);  // eviction cannot make it fit
constexpr auto count_only = ie::fleet_byte_limit(0, false);
constexpr auto exhausted = ie::fleet_byte_limit(0, true);
static_assert(!count_only && fleet_card_fit(a, b, count_only) == Fits);
static_assert(exhausted && fleet_card_fit(0, 1, exhausted) == Oversize);
constexpr auto initial_b = ie::fleet_byte_limit(b, false);  // positive initial config is bounded
static_assert(!ie::fleet_shrunk_limit(count_only, b));
static_assert(ie::fleet_shrunk_limit(initial_b, 1) == b - 1);
static_assert(ie::fleet_shrunk_limit(initial_b, b) == exhausted);
static_assert(ie::fleet_shrunk_limit(initial_b, b + 1) == exhausted);
static_assert(ie::fleet_shrunk_limit(exhausted, 0) == exhausted);
namespace cold = ie::q27cold;
constexpr uint64_t charged_a = 2*a + 46523*4 + 8192 + (128ull<<20); // both shards, key, pages, transfer allowance
static_assert(cold::room(cold::floor+charged_a, charged_a));
static_assert(!cold::room(cold::floor+charged_a-1, charged_a));
static_assert(cold::room(UINT64_MAX, cold::cap));
static_assert(!cold::room(UINT64_MAX, cold::cap+1));
static_assert(!cold::room(0, charged_a));
static_assert(!cold::product({UINT32_MAX, UINT32_MAX, 4}));
static_assert(!cold::product({2,0,4096}));
static_assert(cold::product({2,1ull<<31}) == cold::cap);
static_assert(cold::prefer(46523, 1024, 46524));
static_assert(!cold::prefer(46523, 46523, 46524)); // hot wins ties
static_assert(!cold::prefer(46523, 1024, 46523));  // no residual token for logits
static_assert(!cold::prefer(46523, 1024, 46522));  // cannot truncate recurrence
// Simulated backend: submission can throw after enqueue, and the async handler
// can report an error only at delivery, even though the queue wait succeeded.
static bool transfer_guards() {
    for (unsigned fault=0; fault<16; ++fault) {
        bool pending=false, drained=false, delivered=false, async_bad=false;
        const bool publish=cold::finish_batch([&] {
            pending=true;
            if (fault&1) throw 1;
        }, [&] {
            if (fault&2) throw 2; // first fence cannot establish quiescence
            pending=false;
        }, [&]() noexcept { drained=true; pending=false; }, [&] {
            delivered=!pending;
            if (fault&8) throw 3; // error delivery itself also fails closed
            async_bad=(fault&4)!=0;
            return !async_bad;
        });
        if (pending || !delivered || drained!=bool(fault&2) || publish!=(fault==0)) return false;
    }
    return true;
}
// Exercise the production probe against ordinary files, not the host's cgroup.
static bool admission_fixtures() {
    namespace fs = std::filesystem;
    char dir[] = "/tmp/q27-admission-XXXXXX";
    if (!::mkdtemp(dir)) { std::perror("mkdtemp"); return false; }
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    const auto proc = cleanup.path / "proc", base = cleanup.path / "cgroup";
    const auto parent = base / "parent", leaf = parent / "leaf";
    fs::create_directories(proc / "self");
    fs::create_directories(leaf);
    auto write = [](const fs::path& path, const std::string& value) {
        std::ofstream f;
        f.exceptions(std::ios::failbit | std::ios::badbit);
        f.open(path); f << value << '\n'; f.close();
    };
    auto expect = [&](const char* label, const char* wanted) {
        const char* got = cold::detail::admission_from(charged_a, proc.string(), base.string());
        if (got == wanted || (got && wanted && std::strcmp(got, wanted) == 0)) return true;
        std::cerr << label << ": expected " << (wanted ? wanted : "admit")
                  << ", got " << (got ? got : "admit") << '\n';
        return false;
    };
    const auto mounts = proc / "self/mountinfo", group = proc / "self/cgroup";
    write(proc / "meminfo", "MemAvailable: 67108864 kB");
    write(group, "0::/");
    write(base / "cgroup.controllers", "cpu memory");
    write(mounts, "1 0 0:1 / /sys/fs/other rw - cgroup2 cgroup rw");
    if (!expect("nonstandard mount", "cg_probe")) return false;
    write(mounts, "1 0 0:1 /parent /sys/fs/cgroup rw - cgroup2 cgroup rw");
    if (!expect("mount hides ancestors", "cg_probe")) return false;
    write(mounts, "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw");
    if (!expect("unlimited root", nullptr)) return false;

    write(group, "0::/parent/leaf");
    for (const auto& node : {leaf, parent}) {
        write(node / "memory.max", "max");
        write(node / "memory.high", "max");
    }
    write(leaf / "memory.current", "1");
    write(parent / "memory.current", "37");
    const auto boundary = 37 + charged_a + cold::floor;
    write(parent / "memory.max", std::to_string(boundary - 1));
    if (!expect("finite parent max", "cg_floor")) return false;
    write(parent / "memory.max", "max");
    write(parent / "memory.high", std::to_string(boundary));
    if (!expect("parent high at boundary", nullptr)) return false;
    write(parent / "memory.high", std::to_string(boundary - 1));
    if (!expect("parent high one byte short", "cg_floor")) return false;

    fs::remove(parent / "memory.high");
    if (!expect("missing parent high", "cg_probe")) return false;
    // A directory cannot supply scalar bytes, even if the test runs as root.
    fs::create_directory(parent / "memory.high");
    return expect("unreadable parent high", "cg_probe");
}
int main() {
    if (!admission_fixtures() || !transfer_guards()) return 1;
    // Normal path needs no extra fence. On an exceptional submit the guard
    // must establish queue quiescence before the caller can retire the slot.
    struct FakeQueue {
        bool fail=false; int waits=0;
        void wait() { ++waits; if (fail) throw 8; }
    } q;
    { ie::SnapshotCopyFence guard(q); }
    if (q.waits) return 1;
    try { ie::SnapshotCopyFence guard(q); throw 7; } catch (int e) { if (e!=7 || q.waits!=1) return 1; }
    const pid_t child=fork();
    if (child<0) return 1;
    if (child==0) {
        q.fail=true;
        try { ie::SnapshotCopyFence guard(q); throw 7; } catch (...) { _exit(99); }
    }
    int status=0;
    if (waitpid(child,&status,0)!=child || !WIFEXITED(status) || WEXITSTATUS(status)!=EXIT_FAILURE) return 1;
    for (unsigned faults=0; faults<4; ++faults) {
        unsigned tried=0;
        const bool prefill=cold::reset_both([&](unsigned shard) {
            tried |= 1u<<shard;
            if (shard==0 && (faults&1)) throw 1;
            return shard!=1 || !(faults&2);
        });
        if (tried!=3 || prefill!=(faults==0)) return 1;
    }
    const int32_t key[]{7,9}, good[]{7,9,1}, bad[]{7,8,1};
    if (!cold::prefix(key,2,good) || cold::prefix(key,2,bad) || cold::prefix(key,0,good) ||
        cold::prefix(key,2,std::span(good).first(1))) return 1;
    // Exact-key identity is useful for refresh, but never restores an entire prompt.
    if (!cold::prefix(key,2,key) || cold::prefer(2,0,std::size(key))) return 1;
    // Two planes, two rows, destination ctx=3 vs packed depth=2. Guard the
    // unused position in each row and check plane order with distinct bytes.
    uint16_t k[6]{}, v[6]{}, packed[]{1,2,3,4,5,6,7,8}; size_t off=0;
    cold::unpack_planes(k,v,2,3,1,2,[&](void* dst,size_t n) {
        std::memcpy(dst,reinterpret_cast<const uint8_t*>(packed)+off,n); off+=n;
    });
    const uint16_t want_k[]{1,2,0,3,4,0}, want_v[]{5,6,0,7,8,0};
    if (off!=sizeof(packed) || std::memcmp(k,want_k,sizeof(k)) || std::memcmp(v,want_v,sizeof(v))) return 1;
    // A max ancestor is not a version of zero. Refuse malformed/overflowing
    // controls rather than ignoring them, and reject subtraction underflow.
    using cold::check_limit;
    return check_limit(7,"max",charged_a) ||
           check_limit(7,std::to_string(7+cold::floor+charged_a),charged_a) ||
           !check_limit(7,std::to_string(6+cold::floor+charged_a),charged_a) ||
           !check_limit(7,"6",charged_a) || !check_limit(7,"",charged_a) ||
           !check_limit(7,"max!",charged_a) || !check_limit(7,"-1",charged_a) ||
           !check_limit(7,"18446744073709551616",charged_a);
}
