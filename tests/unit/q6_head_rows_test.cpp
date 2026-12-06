// gemv_q6_soa_q8_v2_rows (T rows, one launch) against gemv_q6_soa_q8_v2 (one row at a time), bit for bit, on random weights
// and rows. Guards around the output, the launch count by kernel name, and a check that the test can see the adding order:
// gemv_q6_soa_q8_batched, which adds in another order, must differ from v2 somewhere. argv[1] = repeats (default 2).
#include "ie/kernel_profiler.hpp"
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& what) { ok ? ++g_pass : ++g_fail; std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what.c_str()); }
constexpr uint32_t GUARD = 512, T_MAX = 16;
constexpr float MARK = -777.f;

template <typename E>
E* dev(sycl::queue& q, const std::vector<E>& h) {
    E* p = sycl::malloc_device<E>(h.size(), q);
    q.memcpy(p, h.data(), h.size() * sizeof(E)).wait();
    return p;
}

uint64_t run(sycl::queue& q, uint32_t N, uint32_t K, int repeats) {   // returns how often batched differs from v2
    std::mt19937 r(N * 31 + K);
    std::vector<uint8_t> lo(uint64_t(N) * K / 2), hi(uint64_t(N) * K / 4);
    std::vector<int8_t> sc(uint64_t(N) * K / 16);
    std::vector<uint16_t> d(uint64_t(N) * K / 256);
    for (auto& v : lo) v = uint8_t(r());
    for (auto& v : hi) v = uint8_t(r());
    for (auto& v : sc) v = int8_t(int(r() % 127) - 63);
    std::uniform_real_distribution<float> dd(2e-5f, 2e-4f);
    for (auto& v : d) v = sycl::bit_cast<uint16_t>(sycl::half(dd(r)));
    std::normal_distribution<float> xd(0.f, 1.f);
    std::vector<sycl::half> x(uint64_t(T_MAX) * K);
    for (auto& v : x) v = sycl::half(xd(r));
    auto *dlo = dev(q, lo), *dhi = dev(q, hi);
    auto* dsc = dev(q, sc);
    auto* dd6 = dev(q, d);
    auto* dx = dev(q, x);
    const uint64_t blocks = K / 32;
    auto* q8 = sycl::malloc_device<ie::block_q8_1x>(T_MAX * blocks, q);
    ie::quantize_q8_1(q, dx, q8, T_MAX * K).wait();
    const uint64_t total = uint64_t(T_MAX) * N + 2 * GUARD;
    auto* buf = sycl::malloc_device<sycl::half>(total, q);
    auto* y = buf + GUARD;
    std::vector<sycl::half> h(total);
    const auto clear = [&] { q.fill(buf, sycl::half(MARK), total).wait(); };
    const auto read = [&] { q.memcpy(h.data(), buf, total * sizeof(sycl::half)).wait(); };
    clear();
    for (uint32_t t = 0; t < T_MAX; ++t) ie::gemv_q6_soa_q8_v2(q, q8 + t * blocks, dlo, dhi, dsc, dd6, y + uint64_t(t) * N, K, N).wait();
    read();
    const std::vector<sycl::half> want(h.begin() + GUARD, h.end() - GUARD);
    bool varied = true;   // rows differ, so using the wrong row would show
    for (uint32_t t = 1; t < T_MAX; ++t) varied &= std::memcmp(&want[0], &want[uint64_t(t) * N], N * sizeof(sycl::half)) != 0;
    for (uint32_t T : {1u, 2u, 3u, 4u, 8u, 9u, 15u, 16u}) {
        bool same = true, guards = true, once = true;
        for (int k = 0; k < repeats; ++k) {
            clear();
            ie::KernelProfiler prof;
            ie::g_profiler = &prof;
            ie::gemv_q6_soa_q8_v2_rows(q, q8, dlo, dhi, dsc, dd6, y, K, N, T).wait();
            ie::g_profiler = nullptr;
            uint32_t mine = 0, other = 0;
            for (const auto& s : prof.harvest()) (s.name == "gemv_q6_soa_v2_rows" ? mine : other) += s.calls;
            once &= mine == 1 && other == 0;
            read();
            same &= std::memcmp(&h[GUARD], want.data(), uint64_t(T) * N * sizeof(sycl::half)) == 0;
            for (uint64_t i = 0; i < total; ++i)
                if (i < GUARD || i >= GUARD + uint64_t(T) * N) guards &= float(h[i]) == MARK;
        }
        check(same && guards && once && varied, "N=" + std::to_string(N) + " K=" + std::to_string(K) + " T=" + std::to_string(T) +
              (same ? "" : " differs from v2") + (guards ? "" : " wrote outside its rows") + (once ? "" : " not one launch") + (varied ? "" : " equal rows"));
    }
    clear();
    ie::gemv_q6_soa_q8_batched(q, q8, dlo, dhi, dsc, dd6, y, K, N, T_MAX).wait();
    read();
    uint64_t diff = 0;
    for (uint64_t i = 0; i < want.size(); ++i) diff += std::memcmp(&h[GUARD + i], &want[i], sizeof(sycl::half)) != 0;
    q.wait();
    for (void* p : {(void*)dlo, (void*)dhi, (void*)dsc, (void*)dd6, (void*)dx, (void*)q8, (void*)buf}) sycl::free(p, q);
    return diff;
}
}  // namespace

int main(int argc, char** argv) {
    const int repeats = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2;
    sycl::queue q{sycl::default_selector_v, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    std::printf("device: %s, x%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), repeats);
    uint64_t diff = 0;
    for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{{4096, 4096}, {1000, 4096}, {2048, 2560}, {33, 256}}) diff += run(q, N, K, repeats);
    check(diff > 0, "the test can see the adding order: batched differs from v2 in " + std::to_string(diff) + " values");
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail || !g_pass ? 1 : 0;
}
