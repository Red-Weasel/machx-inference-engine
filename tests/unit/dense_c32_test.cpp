// tests/unit/dense_c32_test.cpp -- the dense models' c32 weights (src/model/dense_dispatch.hpp): Q4_K (IE_DENSE_Q4K_C32=1) and
// Q6_K. A c32 weight has no AoS blocks (p is null), so a branch that tests the type before kq_lo reads a null pointer: on the
// CPU device that crashes the test instead of faulting a GPU.
//   gemv_q (fp16 in), gemv_q_i8 (with and without the ready Q8_1 row), gemv_q_T for T = 1, 2, 5, 16, 20, against a double
//   reference over the quantized activation (gemv_kq_c32_test's limit), the scratch growing from a small shape to a large one;
//   on a GPU also T = 64 (the fp16 expansion and the XMX GEMM).
// CPU device: ONEAPI_DEVICE_SELECTOR=opencl:cpu SYCL_PROGRAM_COMPILE_OPTIONS=-w (built with -DIE_DP4A_PORTABLE=1).
#include "model/dense_dispatch.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace ie;

namespace {
int g_fail = 0, g_ok = 0;

DenseQuantPtr make(sycl::queue& q, DType dt, std::mt19937& r, uint32_t K, uint32_t N, std::vector<void*>& own, std::vector<float>& ref) {
    std::uniform_int_distribution<int> byte(0, 255), sc(-64, 63);
    std::uniform_real_distribution<float> d(0.0005f, 0.004f);
    const uint64_t nb = uint64_t(N) * (K / 256);
    ref.assign(uint64_t(N) * K, 0.f);
    DenseQuantPtr W;
    auto up = [&](const void* p, uint64_t bytes) { void* x = sycl::malloc_device(bytes, q); q.memcpy(x, p, bytes).wait(); own.push_back(x); return x; };
    W.dt = dt;
    if (dt == DType::kQ4_K) {
        std::vector<block_q4_K> b(nb);
        for (auto& x : b) {
            for (auto& v : x.qs) v = uint8_t(byte(r));
            for (auto& v : x.scales) v = uint8_t(byte(r));
            x.d = fp32_to_fp16(d(r)); x.dmin = fp32_to_fp16(d(r));
        }
        ref::dequant_q4_K_buffer(b.data(), ref.size(), ref.data());
        std::vector<uint8_t> lo(uint64_t(N) * K / 2);
        std::vector<uint16_t> sm(uint64_t(N) * K / 32);
        std::vector<uint32_t> dm(uint64_t(N) * K / 256);
        repack_q4_K_to_c32(b.data(), K, N, lo.data(), sm.data(), dm.data());
        W.kq_lo = up(lo.data(), lo.size()); W.kq_sc = up(sm.data(), sm.size() * 2); W.kq_d = up(dm.data(), dm.size() * 4);
    } else {
        std::vector<block_q6_K> b(nb);
        for (auto& x : b) {
            for (auto& v : x.ql) v = uint8_t(byte(r));
            for (auto& v : x.qh) v = uint8_t(byte(r));
            for (auto& v : x.scales) v = int8_t(sc(r));
            x.d = fp32_to_fp16(d(r));
        }
        ref::dequant_q6_K_buffer(b.data(), ref.size(), ref.data());
        std::vector<uint8_t> lo(uint64_t(N) * K / 2), hi(uint64_t(N) * K / 4);
        std::vector<int8_t> s(uint64_t(N) * K / 16);
        std::vector<uint16_t> dd(uint64_t(N) * K / 256);
        repack_q6_K_to_c32(b.data(), K, N, lo.data(), hi.data(), s.data(), dd.data());
        W.kq_lo = up(lo.data(), lo.size()); W.kq_hi = up(hi.data(), hi.size()); W.kq_sc = up(s.data(), s.size()); W.kq_d = up(dd.data(), dd.size() * 2);
    }
    return W;   // p stays null, as after upload_q4k_c32 / upload_q6k_c32
}

void run(sycl::queue& q, DType dt, uint32_t K, uint32_t N, uint32_t seed) {
    const char* tn = dt == DType::kQ4_K ? "Q4_K" : "Q6_K";
    std::mt19937 r(seed);
    std::vector<void*> own;
    std::vector<float> ref;
    const DenseQuantPtr W = make(q, dt, r, K, N, own, ref);
    const uint32_t TM = 64;
    std::uniform_real_distribution<float> xf(-1.f, 1.f);
    std::vector<sycl::half> x(uint64_t(TM) * K);
    for (auto& v : x) v = sycl::half(xf(r));
    auto* dx = sycl::malloc_device<sycl::half>(x.size(), q); own.push_back(dx);
    void* xq = sycl::malloc_device(uint64_t(TM) * (K / 32) * sizeof(block_q8_1x), q); own.push_back(xq);
    auto* y = sycl::malloc_device<sycl::half>(uint64_t(TM + 8) * N, q); own.push_back(y);
    q.memcpy(dx, x.data(), x.size() * 2).wait();
    quantize_q8_1(q, dx, xq, TM * K).wait();
    std::vector<block_q8_1x> hq(uint64_t(TM) * (K / 32));
    q.memcpy(hq.data(), xq, hq.size() * sizeof(block_q8_1x)).wait();
    // quantized = the reference uses the Q8_1 activation; else (the prefill GEMM) the fp16 one, with a wider limit (fp16 weights)
    auto check = [&](const char* what, uint32_t T, bool quantized, auto&& f) {
        std::vector<sycl::half> h(uint64_t(T) * N);
        q.memset(y, 0xFF, uint64_t(T) * N * 2).wait();
        f();
        q.wait();
        q.memcpy(h.data(), y, h.size() * 2).wait();
        std::vector<double> want(h.size());
        double mean = 0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t n = 0; n < N; ++n) {
                double a = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const block_q8_1x& b = hq[uint64_t(t) * (K / 32) + k / 32];
                    a += double(ref[uint64_t(n) * K + k]) * (quantized ? double(b.d) * double(b.qs[k % 32]) : double(float(x[uint64_t(t) * K + k])));
                }
                want[uint64_t(t) * N + n] = a;
                mean += std::fabs(a) / double(want.size());
            }
        uint64_t bad = 0;
        for (size_t i = 0; i < h.size(); ++i)
            bad += !(std::fabs(double(float(h[i])) - want[i]) <= std::fabs(want[i]) / (quantized ? 1024.0 : 512.0) + (quantized ? 2e-3 : 5e-3) * mean);
        if (bad) { ++g_fail; std::printf("[FAIL] %s [%u,%u] %s T=%u: %llu of %zu off the reference\n", tn, K, N, what, T, (unsigned long long)bad, h.size()); }
        else     { ++g_ok;   std::printf("[ ok ] %s [%u,%u] %s T=%u\n", tn, K, N, what, T); }
    };
    check("gemv_q", 1, true, [&] { dense::gemv_q(q, dx, W, y, K, N); });
    check("gemv_q_i8 (ready row)", 1, true, [&] { dense::gemv_q_i8(q, dx, xq, W, y, K, N); });
    check("gemv_q_i8 (no row)", 1, true, [&] { dense::gemv_q_i8(q, dx, nullptr, W, y, K, N); });
    for (uint32_t T : {1u, 2u, 5u, 16u, 20u})
        check("gemv_q_T", T, true, [&] { dense::gemv_q_T(q, dx, W, y, K, N, T); });
    if (q.get_device().is_gpu() && N % 64 == 0)
        check("gemv_q_T (prefill GEMM)", 64, false, [&] { dense::gemv_q_T(q, dx, W, y, K, N, 64); });
    for (void* p : own) sycl::free(p, q);
}
}  // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    unsetenv("IE_DENSE_Q4K_C32");   // before the first q4k_c32_enabled(), which keeps its answer
    if (dense::q4k_c32_enabled()) { ++g_fail; std::printf("[FAIL] Q4_K c32 is on without IE_DENSE_Q4K_C32=1\n"); }
    else                          { ++g_ok;   std::printf("[ ok ] Q4_K c32 is off without IE_DENSE_Q4K_C32=1\n"); }
    uint32_t seed = 1;
    for (DType dt : {DType::kQ4_K, DType::kQ6_K})
        for (auto [K, N] : {std::pair<uint32_t, uint32_t>{512u, 67u}, {1024u, 128u}, {4096u, 192u}})   // the scratch grows each time
            run(q, dt, K, N, seed++);
    std::printf("%s: %d ok, %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_ok, g_fail);
    return g_fail ? 1 : 0;
}
