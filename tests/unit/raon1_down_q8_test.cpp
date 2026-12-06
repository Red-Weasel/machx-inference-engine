// tests/unit/raon1_down_q8_test.cpp -- raon1_down_q8_grouped (src/model/raon1_gpu.cpp) against a host reference.
// Random Q8_0 and Q5_0 banks (8 experts, K = 1088, N = 96) and 6 random f16 rows; the rows are quantized on the device
// with quantize_q8_1 (as the runtime does) and read back, so the reference uses the same int8 activations: per output, the
// sum over blocks of dequant_ref's weights times d * q in double. The kernel must match within f16 rounding, every pick
// reading its own row, its own expert and writing its own cell. Runs on whatever SYCL device the selector gives (the CPU
// device with the GPUs hidden, in the portable build; the GPU build skips there).
#include "ie/dequant_ref.hpp"
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/raon1_gpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int run();

int main() {
    try { return run(); }
    catch (const sycl::exception& e) {
        // the GPU build's kernels are compiled for the B70: on the CPU device (GPUs hidden) they cannot run -- a skip there,
        // a failure on a GPU
        sycl::queue q{sycl::default_selector_v};
        if (!q.get_device().is_gpu()) { std::printf("raon1_down_q8_test: SKIP (this build's kernels do not run on %s)\n", q.get_device().get_info<sycl::info::device::name>().c_str()); return 77; }
        std::printf("raon1_down_q8_test: FAILED (%s)\n", e.what());
        return 1;
    }
}

static int run() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr uint32_t E = 8, K = 1088, N = 96, P = 6, NB = K / 32;
    std::mt19937 rng(20261202);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    int fails = 0;
    for (ie::DType dt : {ie::DType::kQ8_0, ie::DType::kQ5_0}) {
        const uint32_t bb = dt == ie::DType::kQ8_0 ? 34 : 22;
        const uint64_t slot = uint64_t(N) * NB * bb;
        std::vector<uint8_t> bank(E * slot);
        for (auto& b : bank) b = uint8_t(rng());
        for (uint64_t blk = 0; blk < uint64_t(E) * N * NB; ++blk) {   // sane fp16 scales
            const uint16_t d = ie::fp32_to_fp16(0.001f + 0.02f * std::fabs(U(rng)));
            std::memcpy(&bank[blk * bb], &d, 2);
        }
        std::vector<sycl::half> h(size_t(P) * K);
        for (auto& v : h) v = sycl::half(U(rng) * 3.0f);
        const int32_t jobs[P * 3] = {0, 5, 2, 0, 1, 0, 0, 7, 5, 0, 1, 1, 0, 3, 4, 0, 0, 3};   // {row, slot, cell}
        auto* d_bank = sycl::malloc_device<uint8_t>(bank.size(), q);
        auto* d_h = sycl::malloc_device<sycl::half>(h.size(), q);
        auto* d_q8 = sycl::malloc_device<uint8_t>(size_t(P) * NB * sizeof(ie::block_q8_1x), q);
        auto* d_jobs = sycl::malloc_device<int32_t>(P * 3, q);
        auto* d_y = sycl::malloc_device<sycl::half>(size_t(P) * N, q);
        q.memcpy(d_bank, bank.data(), bank.size());
        q.memcpy(d_h, h.data(), h.size() * 2);
        q.memcpy(d_jobs, jobs, sizeof(jobs));
        q.memset(d_y, 0, size_t(P) * N * 2);
        ie::quantize_q8_1(q, d_h, d_q8, P * K);
        if (!ie::raon1_down_q8_grouped(q, dt, d_q8, d_bank, slot, d_jobs, d_y, N, K, N, P)) { std::printf("refused\n"); return 1; }
        // the same bank reordered (separate quants / scales) through raon1_down_soa_grouped, and slot 3 decoded to f16
        auto* d_bank2 = sycl::malloc_device<uint8_t>(bank.size(), q);
        auto* d_y2 = sycl::malloc_device<sycl::half>(size_t(P) * N, q);
        auto* d_kn = sycl::malloc_device<sycl::half>(size_t(K) * N, q);
        q.memcpy(d_bank2, bank.data(), bank.size());
        q.memset(d_y2, 0, size_t(P) * N * 2);
        if (!ie::raon1_down_soa_reorder(q, dt, d_bank2, slot, K, N, E) ||
            !ie::raon1_down_soa_grouped(q, dt, d_q8, d_bank2, slot, d_jobs, d_y2, N, K, N, P) ||
            !ie::raon1_down_soa_to_kn(q, dt, d_bank2 + 3 * slot, d_kn, K, N)) { std::printf("refused (soa)\n"); return 1; }
        std::vector<ie::block_q8_1x> xq(size_t(P) * NB);
        std::vector<sycl::half> y(size_t(P) * N), y2(size_t(P) * N), kn(size_t(K) * N);
        q.memcpy(xq.data(), d_q8, xq.size() * sizeof(ie::block_q8_1x));
        q.memcpy(y2.data(), d_y2, y2.size() * 2);
        q.memcpy(kn.data(), d_kn, kn.size() * 2);
        q.memcpy(y.data(), d_y, y.size() * 2).wait();
        {   // the f16 decode of the reordered slot 3 = dequant_ref of the original blocks, element for element
            uint32_t bad = 0;
            for (uint32_t n = 0; n < N; ++n)
                for (uint32_t b = 0; b < NB; ++b) {
                    float w[32];
                    const uint8_t* blk = &bank[3 * slot + (uint64_t(n) * NB + b) * bb];
                    if (dt == ie::DType::kQ8_0) ie::ref::dequant_q8_0(reinterpret_cast<const ie::block_q8_0*>(blk), w);
                    else ie::ref::dequant_q5_0(reinterpret_cast<const ie::block_q5_0*>(blk), w);
                    for (int i = 0; i < 32; ++i)
                        if (float(kn[size_t(b * 32 + i) * N + n]) != float(sycl::half(w[i])) && ++bad <= 3)
                            std::printf("  [FAIL] %s f16 decode col %u elem %u: %g vs %g\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0", n, b * 32 + i, float(kn[size_t(b * 32 + i) * N + n]), w[i]);
                }
            fails += bad ? 1 : 0;
        }
        double worst = 0, worst2 = 0;
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t e = uint32_t(jobs[3 * p + 1]), cell = uint32_t(jobs[3 * p + 2]);
            for (uint32_t n = 0; n < N; ++n) {
                double ref = 0;
                for (uint32_t b = 0; b < NB; ++b) {
                    float w[32];
                    const uint8_t* blk = &bank[e * slot + (uint64_t(n) * NB + b) * bb];
                    if (dt == ie::DType::kQ8_0) ie::ref::dequant_q8_0(reinterpret_cast<const ie::block_q8_0*>(blk), w);
                    else ie::ref::dequant_q5_0(reinterpret_cast<const ie::block_q5_0*>(blk), w);
                    const ie::block_q8_1x& xb = xq[size_t(p) * NB + b];
                    for (int i = 0; i < 32; ++i) ref += double(w[i]) * double(xb.d) * double(xb.qs[i]);
                }
                const double got = double(float(y[size_t(cell) * N + n]));
                const double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                worst = std::max(worst, err);
                if (err > 2e-3 && ++fails <= 5) std::printf("  [FAIL] %s pick %u col %u: got %.5f want %.5f\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0", p, n, got, ref);
                const double got2 = double(float(y2[size_t(cell) * N + n]));
                const double err2 = std::fabs(got2 - ref) / std::max(1.0, std::fabs(ref));
                worst2 = std::max(worst2, err2);
                if (err2 > 2e-3 && ++fails <= 10) std::printf("  [FAIL] %s soa pick %u col %u: got %.5f want %.5f\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0", p, n, got2, ref);
            }
        }
        std::printf("%s: worst relative error %.2e (soa %.2e) over %u picks x %u columns\n", dt == ie::DType::kQ8_0 ? "Q8_0" : "Q5_0", worst, worst2, P, N);
        for (void* ptr : {static_cast<void*>(d_bank), static_cast<void*>(d_h), static_cast<void*>(d_q8), static_cast<void*>(d_jobs), static_cast<void*>(d_y),
                          static_cast<void*>(d_bank2), static_cast<void*>(d_y2), static_cast<void*>(d_kn)}) sycl::free(ptr, q);
    }
    std::printf("raon1_down_q8_test: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
