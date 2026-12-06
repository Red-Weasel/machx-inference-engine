// tests/unit/raon1_down_dpas_test.cpp -- raon1_down_soa_f16d_tiles (src/model/raon1_gpu.cpp; f16 DPAS, the GPU only) against a
// host reference: random Q8_0 / Q5_0 banks (5 experts, K = 1088, N = 96), reordered with raon1_down_soa_reorder, and 29 f16 rows
// grouped into jobs (a full 16-row job, a 1-row job, an expert split 9 + ..., output rows offset by 2, 16 rows of slack after the
// last row). Reference per output: sum over blocks of dequant_ref's weights x the f16 row, in double; within f16 rounding.
#include "ie/dequant_ref.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/raon1_gpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    if (!q.get_device().is_gpu()) { std::printf("raon1_down_dpas_test: SKIP (needs the GPU: joint_matrix)\n"); return 77; }
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr uint32_t E = 5, K = 1088, N = 96, NB = K / 32, OFF = 2;
    const std::vector<std::pair<uint32_t, uint32_t>> groups = {{3, 16}, {0, 1}, {4, 12}};   // (expert, rows), expert-major
    std::vector<int32_t> jobs, rowslot;
    uint32_t P = 0;
    for (auto [ex, cnt] : groups) {
        for (uint32_t i = 0; i < cnt; i += 9) {   // jobs of up to 9 rows here: an 8-row group plus a 1-row group
            const uint32_t m = std::min<uint32_t>(9, cnt - i);
            jobs.insert(jobs.end(), {int32_t(P + i), int32_t(m), int32_t(ex), int32_t(P + i + OFF)});
        }
        for (uint32_t i = 0; i < cnt; ++i) rowslot.push_back(int32_t(ex));
        P += cnt;
    }
    jobs.insert(jobs.end(), {0, 16, 1, int32_t(P + OFF)});   // and one full 16-row job (rows 0..15, expert 1) after the rest
    const uint32_t J = uint32_t(jobs.size() / 4), YR = P + OFF + 16;
    std::mt19937 rng(20261203);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<sycl::half> x(size_t(P + 16) * K);
    for (auto& v : x) v = sycl::half(U(rng) * 2.0f);
    int fails = 0;
    for (ie::DType dt : {ie::DType::kQ8_0, ie::DType::kQ5_0}) {
        const uint32_t bb = dt == ie::DType::kQ8_0 ? 34 : 22;
        const uint64_t slot = uint64_t(N) * NB * bb;
        std::vector<uint8_t> bank(E * slot);
        for (auto& b : bank) b = uint8_t(rng());
        for (uint64_t blk = 0; blk < uint64_t(E) * N * NB; ++blk) {
            const uint16_t d = ie::fp32_to_fp16(0.001f + 0.02f * std::fabs(U(rng)));
            std::memcpy(&bank[blk * bb], &d, 2);
        }
        auto* d_bank = sycl::malloc_device<uint8_t>(bank.size(), q);
        auto* d_x = sycl::malloc_device<sycl::half>(x.size(), q);
        auto* d_jobs = sycl::malloc_device<int32_t>(jobs.size(), q);
        auto* d_y = sycl::malloc_device<sycl::half>(size_t(YR + 1) * N, q);   // + a guard row
        q.memcpy(d_bank, bank.data(), bank.size());
        q.memcpy(d_x, x.data(), x.size() * 2);
        q.memcpy(d_jobs, jobs.data(), jobs.size() * 4);
        q.memset(d_y, 0xFF, size_t(YR + 1) * N * 2);
        if (!ie::raon1_down_soa_reorder(q, dt, d_bank, slot, K, N, E) ||
            !ie::raon1_down_soa_f16d_tiles(q, dt, d_x, d_bank, slot, d_jobs, d_y, K, N, J)) { std::printf("refused\n"); return 1; }
        std::vector<uint16_t> y(size_t(YR + 1) * N);
        q.memcpy(y.data(), d_y, y.size() * 2).wait();
        double worst = 0;
        uint32_t bad = 0, written = 0, untouched = 0;
        std::vector<char> want(size_t(YR + 1), 0);
        for (uint32_t jj = 0; jj < J; ++jj) {
            const uint32_t r0 = uint32_t(jobs[4 * jj]), m = uint32_t(jobs[4 * jj + 1]), ex = uint32_t(jobs[4 * jj + 2]), o0 = uint32_t(jobs[4 * jj + 3]);
            for (uint32_t t = 0; t < m; ++t) {
                want[o0 + t] = 1;
                for (uint32_t n = 0; n < N; ++n) {
                    double ref = 0;
                    for (uint32_t b = 0; b < NB; ++b) {
                        float w[32];
                        const uint8_t* blk = &bank[ex * slot + (uint64_t(n) * NB + b) * bb];
                        if (dt == ie::DType::kQ8_0) ie::ref::dequant_q8_0(reinterpret_cast<const ie::block_q8_0*>(blk), w);
                        else ie::ref::dequant_q5_0(reinterpret_cast<const ie::block_q5_0*>(blk), w);
                        for (int i = 0; i < 32; ++i) ref += double(w[i]) * double(float(x[size_t(r0 + t) * K + b * 32 + i]));
                    }
                    const uint16_t raw = y[size_t(o0 + t) * N + n];
                    sycl::half hv; std::memcpy(&hv, &raw, 2);
                    const double err = std::fabs(double(float(hv)) - ref) / std::max(1.0, std::fabs(ref));
                    worst = std::max(worst, err); ++written;
                    if (err > 2e-3 && ++bad <= 4) std::printf("  [FAIL] %s job %u row %u col %u: %.5f vs %.5f\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0", jj, t, n, double(float(hv)), ref);
                }
            }
        }
        for (uint32_t r = 0; r <= YR; ++r) if (!want[r]) for (uint32_t n = 0; n < N; ++n) untouched += y[size_t(r) * N + n] == 0xFFFF;
        uint32_t expect_untouched = 0;
        for (uint32_t r = 0; r <= YR; ++r) expect_untouched += want[r] ? 0 : N;
        std::printf("%s: %u outputs, worst relative error %.2e, %u bad; %u of %u unwritten cells untouched\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0",
                    written, worst, bad, untouched, expect_untouched);
        fails += (bad != 0) + (untouched != expect_untouched);
        for (void* ptr : {static_cast<void*>(d_bank), static_cast<void*>(d_x), static_cast<void*>(d_jobs), static_cast<void*>(d_y)}) sycl::free(ptr, q);
    }
    std::printf("raon1_down_dpas_test: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
