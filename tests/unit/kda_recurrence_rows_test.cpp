// kda_recurrence_rows (B rows, row b's state through a device pointer table) must equal kda_recurrence run on each row alone
// (B = 1, T = 1, that row's slices and state) bit for bit: outputs and updated states, over three dependent steps, for row
// counts 1 / 3 / 8 / 16 and head counts 1 / 5 / 40. Runs on the default device (the CPU with GPUs hidden, or a GPU).
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ie/ops.hpp"

static int check(sycl::queue& q, uint32_t B, uint32_t H) {
    constexpr uint32_t D = 128;
    const size_t nr = size_t(B) * H * D, ns = size_t(H) * D * D;
    std::mt19937 rng(1234u + B * 77u + H);
    std::uniform_real_distribution<float> U(-1.f, 1.f), G(-2.f, 0.f), Bt(0.f, 1.f);
    auto* dq = sycl::malloc_device<float>(nr, q); auto* dk = sycl::malloc_device<float>(nr, q);
    auto* dv = sycl::malloc_device<float>(nr, q); auto* dg = sycl::malloc_device<float>(nr, q);
    auto* db = sycl::malloc_device<float>(size_t(B) * H, q);
    auto* ya = sycl::malloc_device<float>(nr, q); auto* yb = sycl::malloc_device<float>(nr, q);
    std::vector<float*> sa(B), sb(B);
    for (uint32_t b = 0; b < B; ++b) { sa[b] = sycl::malloc_device<float>(ns, q); sb[b] = sycl::malloc_device<float>(ns, q); }
    auto* tab = sycl::malloc_device<float*>(B, q);
    q.memcpy(tab, sb.data(), B * sizeof(float*)).wait();
    for (uint32_t b = 0; b < B; ++b) {   // the same random starting state in both copies
        std::vector<float> h(ns); for (auto& x : h) x = 0.1f * U(rng);
        q.memcpy(sa[b], h.data(), ns * 4).wait(); q.memcpy(sb[b], h.data(), ns * 4).wait();
    }
    int bad = 0;
    for (int step = 0; step < 3 && !bad; ++step) {
        std::vector<float> hq(nr), hk(nr), hv(nr), hg(nr), hb(size_t(B) * H);
        for (auto& x : hq) x = U(rng); for (auto& x : hk) x = U(rng); for (auto& x : hv) x = U(rng);
        for (auto& x : hg) x = G(rng); for (auto& x : hb) x = Bt(rng);
        q.memcpy(dq, hq.data(), nr * 4); q.memcpy(dk, hk.data(), nr * 4); q.memcpy(dv, hv.data(), nr * 4);
        q.memcpy(dg, hg.data(), nr * 4); q.memcpy(db, hb.data(), hb.size() * 4); q.wait();
        for (uint32_t b = 0; b < B; ++b) {
            const size_t o = size_t(b) * H * D;
            ie::kda_recurrence(q, dq + o, dk + o, dv + o, dg + o, db + size_t(b) * H, sa[b], ya + o, 1, 1, H, D, D);
        }
        ie::kda_recurrence_rows(q, dq, dk, dv, dg, db, tab, yb, B, H);
        q.wait();
        std::vector<float> a(nr), c(nr);
        q.memcpy(a.data(), ya, nr * 4).wait(); q.memcpy(c.data(), yb, nr * 4).wait();
        if (std::memcmp(a.data(), c.data(), nr * 4)) { std::fprintf(stderr, "FAIL out B%u H%u step %d\n", B, H, step); bad = 1; }
        for (uint32_t b = 0; b < B && !bad; ++b) {
            std::vector<float> x(ns), z(ns);
            q.memcpy(x.data(), sa[b], ns * 4).wait(); q.memcpy(z.data(), sb[b], ns * 4).wait();
            if (std::memcmp(x.data(), z.data(), ns * 4)) { std::fprintf(stderr, "FAIL state row %u B%u H%u step %d\n", b, B, H, step); bad = 1; }
        }
    }
    if (!bad) std::printf("EXACT B%u H%u (3 steps, outputs and states)\n", B, H);
    for (auto* p : {dq, dk, dv, dg, db, ya, yb}) sycl::free(p, q);
    for (uint32_t b = 0; b < B; ++b) { sycl::free(sa[b], q); sycl::free(sb[b], q); }
    sycl::free(tab, q);
    return bad;
}

int main() {
    sycl::queue q;
    std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int bad = 0;
    for (uint32_t B : {1u, 3u, 8u, 16u}) for (uint32_t H : {1u, 5u, 40u}) bad |= check(q, B, H);
    {   // empty calls keep the dependency
        auto* m = sycl::malloc_device<int>(1, q); auto f = q.fill(m, 42, 1);
        auto e = ie::kda_recurrence_rows(q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 40, {f});
        int got = 0; q.submit([&](sycl::handler& h) { h.depends_on(e); h.memcpy(&got, m, 4); }).wait_and_throw(); sycl::free(m, q);
        if (got != 42) { std::fprintf(stderr, "FAIL empty call dependency\n"); bad = 1; }
    }
    std::puts(bad ? "FAILED" : "ALL EXACT");
    return bad;
}
