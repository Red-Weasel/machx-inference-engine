// gemv_q4_K_q8_grouped_dual: the K = 2560 compile-time form (fixed = 1) must equal the runtime form (fixed = 0) bit for bit,
// and both must match a double-precision CPU reference of Q4_K x Q8 within f16 output rounding. Cases: gate before up and
// up before gate (a non-zero gate offset, padded slot stride), N = 1000 (a partial last work-group), repeated slots and rows;
// K = 512 with fixed = 1 must take the runtime form. Runs on the default device (the CPU with GPUs hidden, or a GPU).
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"

namespace {
constexpr uint32_t BB = 144;

float h2f(uint16_t h) { return float(sycl::bit_cast<sycl::half>(h)); }
uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }

// Q4_K column dot (llama.cpp layout) against a Q8 activation row, in double; also returns sum |w x| for the tolerance.
double ref_dot(const uint8_t* col, uint32_t nbc, const std::vector<ie::block_q8_1x>& xr, double& mag) {
    double acc = 0; mag = 0;
    for (uint32_t b = 0; b < nbc; ++b) {
        const uint8_t* blk = col + size_t(b) * BB;
        uint16_t dh, mh; std::memcpy(&dh, blk, 2); std::memcpy(&mh, blk + 2, 2);
        const uint8_t* sc = blk + 4; const uint8_t* qs = blk + 16;
        for (int j = 0; j < 8; ++j) {
            int s, m;
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
            for (int l = 0; l < 32; ++l) {
                const int q = (j & 1) ? (qs[(j / 2) * 32 + l] >> 4) : (qs[(j / 2) * 32 + l] & 0xF);
                const double w = double(h2f(dh)) * s * q - double(h2f(mh)) * m;
                const uint32_t k = b * 256 + uint32_t(j) * 32 + uint32_t(l);
                const double x = double(xr[k / 32].d) * xr[k / 32].qs[k % 32];
                acc += w * x; mag += std::fabs(w * x);
            }
        }
    }
    return acc;
}

int check(sycl::queue& q, uint32_t K, uint32_t N, bool up_first) {
    const uint32_t nbc = K / 256, q8b = K / 32, E = 5, R = 3, P = 8;
    const uint64_t mat = uint64_t(N) * nbc * BB, slot_bytes = 2 * mat + 3 * BB;
    const uint64_t gate_off = up_first ? mat : 0, up_off = up_first ? 0 : mat;
    std::mt19937 rng(99u + K + N + up_first);
    std::vector<uint8_t> hw(E * slot_bytes);
    for (auto& v : hw) v = uint8_t(rng());
    for (uint32_t e = 0; e < E; ++e)
        for (uint64_t off : {gate_off, up_off})
            for (uint64_t c = 0; c < uint64_t(N) * nbc; ++c) {
                uint8_t* blk = hw.data() + e * slot_bytes + off + c * BB;
                const uint16_t d = f2h(0.001f + 0.01f * float(rng() % 1000) / 1000.f), m = f2h(0.0005f + 0.005f * float(rng() % 1000) / 1000.f);
                std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &m, 2);
            }
    std::vector<ie::block_q8_1x> hx(size_t(R) * q8b);
    for (auto& b : hx) { b.d = 0.01f + 0.04f * float(rng() % 1000) / 1000.f; int s = 0; for (auto& v : b.qs) { v = int8_t(int(rng() % 255) - 127); s += v; } b.s = b.d * s; }
    std::vector<int32_t> hj(P * 3);
    for (uint32_t p = 0; p < P; ++p) { hj[3 * p] = int32_t(rng() % R); hj[3 * p + 1] = int32_t(rng() % E); hj[3 * p + 2] = int32_t(p); }
    hj[3 * 7 + 1] = hj[3 * 0 + 1]; hj[3 * 7] = hj[0];   // one repeated (row, slot) pick

    auto* dw = sycl::malloc_device<uint8_t>(hw.size(), q);
    auto* dx = sycl::malloc_device<ie::block_q8_1x>(hx.size(), q);
    auto* dj = sycl::malloc_device<int32_t>(hj.size(), q);
    const size_t no = size_t(P) * N;
    auto* g0 = sycl::malloc_device<sycl::half>(no, q); auto* u0 = sycl::malloc_device<sycl::half>(no, q);
    auto* g1 = sycl::malloc_device<sycl::half>(no, q); auto* u1 = sycl::malloc_device<sycl::half>(no, q);
    q.memcpy(dw, hw.data(), hw.size()); q.memcpy(dx, hx.data(), hx.size() * sizeof(hx[0])); q.memcpy(dj, hj.data(), hj.size() * 4);
    for (auto* o : {g0, u0, g1, u1}) q.fill(o, sycl::half(-7.f), no);
    q.wait();
    ie::gemv_q4_K_q8_grouped_dual(q, dx, dw, slot_bytes, gate_off, up_off, dj, g0, u0, K, N, P, {}, 0).wait();
    ie::gemv_q4_K_q8_grouped_dual(q, dx, dw, slot_bytes, gate_off, up_off, dj, g1, u1, K, N, P, {}, 1).wait();
    std::vector<uint16_t> a(no), b(no), c(no), d(no);
    q.memcpy(a.data(), g0, no * 2); q.memcpy(b.data(), u0, no * 2); q.memcpy(c.data(), g1, no * 2); q.memcpy(d.data(), u1, no * 2); q.wait();
    size_t dif = 0, far = 0; double worst = 0;
    for (size_t i = 0; i < no; ++i) dif += (a[i] != c[i]) + (b[i] != d[i]);
    for (uint32_t p = 0; p < P; ++p) {
        const std::vector<ie::block_q8_1x> xr(hx.begin() + size_t(hj[3 * p]) * q8b, hx.begin() + size_t(hj[3 * p] + 1) * q8b);
        for (int m = 0; m < 2; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                const uint8_t* col = hw.data() + size_t(hj[3 * p + 1]) * slot_bytes + (m ? up_off : gate_off) + size_t(n) * nbc * BB;
                double mag; const double r = ref_dot(col, nbc, xr, mag);
                const double got = h2f((m ? b : a)[size_t(p) * N + n]);
                const double err = std::fabs(got - r), tol = 2e-3 * std::fabs(r) + 1e-4 * mag + 1e-6;
                worst = std::max(worst, err / tol);
                far += err > tol;
            }
    }
    for (void* v : {(void*)dw, (void*)dx, (void*)dj, (void*)g0, (void*)u0, (void*)g1, (void*)u1}) sycl::free(v, q);
    std::printf("K %u N %u %s: fixed vs runtime differing %zu of %zu; outside the reference tolerance %zu (worst %.2f of tol)\n",
                K, N, up_first ? "up first" : "gate first", dif, 2 * no, far, worst);
    return dif || far ? 1 : 0;
}
}  // namespace

int main() {
    sycl::queue q{sycl::default_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int bad = 0;
    bad += check(q, 2560, 1000, false);
    bad += check(q, 2560, 1000, true);
    bad += check(q, 2560, 1088, false);
    bad += check(q, 512, 200, true);
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
