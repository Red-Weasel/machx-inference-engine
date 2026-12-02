// tests/unit/dense_lane_kv_test.cpp -- the real KvCache copies the dense lanes' prompt cache relies on: lane ->
// snapshot -> a lane of another size. Every value is checked. It opens a CPU device only, never a GPU.
#include "ie/allocator.hpp"
#include "ie/kv_cache.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const char* what) { std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what); fails += !ok; }

int main() {
    sycl::device dev;
    try { dev = sycl::device(sycl::cpu_selector_v); }
    catch (const sycl::exception&) { std::printf("dense_lane_kv_test: no CPU device, skipped\n"); return 77; }
    if (!dev.is_cpu()) return 1;
    ie::DeviceAllocator a;
    if (auto e = a.init_with(sycl::context(dev), dev); !e.empty()) { std::printf("%s\n", e.c_str()); return 1; }
    sycl::queue& q = a.queue();
    constexpr uint32_t L = 3, H = 2, D = 8;
    const auto cfg = [](uint32_t ctx) { return ie::KvCacheConfig{L, H, ctx, D, false}; };
    const auto at = [](uint32_t l, uint32_t h, uint32_t p, uint32_t d, uint32_t ctx) { return ((uint64_t(l) * H + h) * ctx + p) * D + d; };
    const auto val = [](uint32_t l, uint32_t h, uint32_t p, uint32_t d, bool v) { return sycl::half(float((((l * H + h) * 40 + p) * D + d) % 1021 + (v ? 1024 : 1))); };
    const auto fill = [&](ie::KvCache& c, bool pattern) {
        const uint32_t ctx = c.config().max_ctx;
        std::vector<sycl::half> k(uint64_t(L) * H * ctx * D, sycl::half(-1.0f)), v(k);
        if (pattern)
            for (uint32_t l = 0; l < L; ++l) for (uint32_t h = 0; h < H; ++h) for (uint32_t p = 0; p < ctx; ++p) for (uint32_t d = 0; d < D; ++d) {
                k[at(l, h, p, d, ctx)] = val(l, h, p, d, false);
                v[at(l, h, p, d, ctx)] = val(l, h, p, d, true);
            }
        q.memcpy(c.k_ptr(), k.data(), k.size() * sizeof(sycl::half)).wait();
        q.memcpy(c.v_ptr(), v.data(), v.size() * sizeof(sycl::half)).wait();
    };
    // the first n positions hold the pattern, the rest is untouched (-1)
    const auto holds = [&](ie::KvCache& c, uint32_t n) {
        const uint32_t ctx = c.config().max_ctx;
        std::vector<sycl::half> k(uint64_t(L) * H * ctx * D), v(k.size());
        q.memcpy(k.data(), c.k_ptr(), k.size() * sizeof(sycl::half)).wait();
        q.memcpy(v.data(), c.v_ptr(), v.size() * sizeof(sycl::half)).wait();
        for (uint32_t l = 0; l < L; ++l) {
            if (c.length(l) != n) return false;
            for (uint32_t h = 0; h < H; ++h) for (uint32_t p = 0; p < ctx; ++p) for (uint32_t d = 0; d < D; ++d) {
                const uint64_t i = at(l, h, p, d, ctx);
                if (k[i] != (p < n ? val(l, h, p, d, false) : sycl::half(-1.0f)) || v[i] != (p < n ? val(l, h, p, d, true) : sycl::half(-1.0f))) return false;
            }
        }
        return true;
    };
    ie::KvCache big, small, snap;
    if (!big.init(a, cfg(40)).empty() || !small.init(a, cfg(24)).empty() || !snap.init(a, cfg(20)).empty()) { std::printf("init failed\n"); return 1; }
    fill(big, true); fill(small, false); fill(snap, false);
    check(snap.copy_prefix_from(q, big, 20).empty() && holds(snap, 20), "big lane -> a 20-position snapshot");
    check(small.copy_prefix_from(q, snap, 19).empty() && holds(small, 19), "snapshot -> a smaller lane, 19 positions (an exact repeat), the rest untouched");
    fill(snap, false); fill(big, false);
    snap.free_storage();
    check(holds(small, 19), "the lane keeps its copy after the snapshot is overwritten and freed and the first lane is reused");
    ie::KvCache deep;
    if (!deep.init(a, cfg(30)).empty()) { std::printf("init failed\n"); return 1; }
    fill(deep, true);
    check(!small.copy_prefix_from(q, deep, 25).empty() && holds(small, 19), "a prefix longer than the lane is refused and changes nothing");
    check(!small.copy_prefix_from(q, deep, 31).empty() && holds(small, 19), "a prefix longer than its source is refused and changes nothing");
    q.wait();
    std::printf("dense_lane_kv_test: %s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
