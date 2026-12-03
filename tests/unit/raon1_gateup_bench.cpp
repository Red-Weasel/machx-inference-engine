// raon1_gateup_bench: device time of Raon-1 mini's expert gate+up (gemv_q4_K_q8_grouped_dual) at real sizes, against two
// floors over the same bytes: "pattern" (the kernel's grid, lane lattice and loads, no arithmetic) and "stream" (each work-
// group streams a slot's gate or up matrix with coalesced 16-byte loads). 128 experts, gate / up 1088 x 2560 Q4_K, random
// routing of R rows x 6 distinct experts; P = 6 R picks. Timing only: the bytes are random. Prints GB/s of the pick bytes.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/dp4a.hpp"
#include <cstring>

namespace {
constexpr uint32_t E = 128, N = 1088, K = 2560, NBC = K / 256, BB = 144, TOPK = 6;
constexpr uint64_t MAT = uint64_t(N) * NBC * BB;   // one matrix of one expert, bytes

double ms(const sycl::event& e) {
    return 1e-6 * double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                         e.get_profiling_info<sycl::info::event_profiling::command_start>());
}

sycl::event pattern(sycl::queue& q, const uint8_t* bank, uint64_t up_off, const int32_t* jobs, sycl::half* g, sycl::half* u, uint32_t P) {
    constexpr int SG = 16, NPW = 32, WG = NPW * SG;
    const uint32_t n_wgs = (N + NPW - 1) / NPW;
    return q.parallel_for(sycl::nd_range<1>(size_t(P) * 2 * n_wgs * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const uint32_t lid = uint32_t(it.get_local_id(0)), gid = uint32_t(it.get_group(0));
        const uint32_t p = gid / (2 * n_wgs), rem = gid % (2 * n_wgs);
        const bool is_up = rem >= n_wgs;
        const uint32_t n = (is_up ? rem - n_wgs : rem) * NPW + lid / SG, lane = lid % SG;
        if (n >= N) return;
        const uint8_t* W = bank + uint64_t(jobs[p * 3 + 1]) * MAT + (is_up ? up_off : 0) + uint64_t(n) * NBC * BB;
        const int sub = int(lane) >> 1, qs_off = (sub >> 1) * 32 + (int(lane) & 1) * 16;
        uint32_t acc = 0;
        for (uint32_t b = 0; b < NBC; ++b) {
            const auto hdr = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(W + b * BB);
            const auto qv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(W + b * BB + 16 + qs_off);
            acc ^= hdr[0] ^ hdr[1] ^ qv[0] ^ qv[1] ^ qv[2] ^ qv[3];
        }
        acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::bit_xor<uint32_t>());
        if (lane == 0) (is_up ? u : g)[size_t(p) * N + n] = sycl::bit_cast<sycl::half>(uint16_t(acc));
    });
}

sycl::event stream(sycl::queue& q, const uint8_t* bank, uint64_t up_off, const int32_t* jobs, uint32_t* sink, uint32_t P) {
    constexpr int WG = 512, CH = 64;                     // 64 work-groups a matrix, each a contiguous 1/64 of it
    const uint64_t words = MAT / 16, per = (words + CH - 1) / CH;
    return q.parallel_for(sycl::nd_range<1>(size_t(P) * 2 * CH * WG, WG), [=](sycl::nd_item<1> it) {
        const uint32_t gid = uint32_t(it.get_group(0)), lid = uint32_t(it.get_local_id(0));
        const uint32_t p = gid / (2 * CH), rem = gid % (2 * CH), mat = rem / CH, ch = rem % CH;
        const auto* W = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(bank + uint64_t(jobs[p * 3 + 1]) * MAT + (mat ? up_off : 0));
        const uint64_t w0 = ch * per, w1 = std::min<uint64_t>(words, w0 + per);
        uint32_t acc = 0;
        for (uint64_t w = w0 + lid; w < w1; w += WG) { const auto v = W[w]; acc ^= v[0] ^ v[1] ^ v[2] ^ v[3]; }
        if (acc == 0x9e3779b9u) sink[0] = acc;           // keeps the loads
    });
}

inline float h2f(uint16_t h) { return float(sycl::bit_cast<sycl::half>(h)); }
// gemv_q4_K_q8_grouped_dual's per-column maths, unchanged order of the sums (so bit-identical outputs), with knobs:
// SLM: stage the pick's activation row in local memory (the kernel's way) or read it from global; UNR: blocks loaded
// before their maths; NPW: columns (sub-groups) a work-group.
template <bool SLM, int UNR, int NPW>
sycl::event variant(sycl::queue& q, const ie::block_q8_1x* X8, const uint8_t* bank, uint64_t up_off, const int32_t* jobs,
                    sycl::half* g, sycl::half* u, uint32_t P) {
    constexpr int SG = 16, WG = NPW * SG;
    constexpr uint32_t q8_blocks = K / 32;
    const uint32_t n_wgs = (N + NPW - 1) / NPW;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> q8s(SLM ? q8_blocks * 8 : 1, h);
        sycl::local_accessor<float, 1> q8d(SLM ? q8_blocks : 1, h);
        h.parallel_for(sycl::nd_range<1>(size_t(P) * 2 * n_wgs * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t lid = uint32_t(it.get_local_id(0)), gid = uint32_t(it.get_group(0));
            const uint32_t p = gid / (2 * n_wgs), rem = gid % (2 * n_wgs);
            const bool is_up = rem >= n_wgs;
            const uint32_t wgid = is_up ? rem - n_wgs : rem, sg_id = lid / SG, lane = lid % SG;
            const uint32_t vt = uint32_t(jobs[p * 3 + 0]), slot = uint32_t(jobs[p * 3 + 1]);
            const ie::block_q8_1x* xrow = X8 + uint64_t(vt) * q8_blocks;
            if constexpr (SLM) {
                for (uint32_t i = lid; i < q8_blocks * 8; i += WG) q8s[i] = reinterpret_cast<const uint32_t*>(xrow[i / 8].qs)[i % 8];
                for (uint32_t i = lid; i < q8_blocks; i += WG) q8d[i] = xrow[i].d;
                sycl::group_barrier(it.get_group());
            }
            const uint32_t n = wgid * NPW + sg_id;
            if (n >= N) return;
            const int sub = int(lane) >> 1, half = int(lane) & 1, gg = sub >> 1, hi_nib = sub & 1;
            const int qs_off = gg * 32 + half * 16, out_off = gg * 64 + hi_nib * 32 + half * 16, sh = hi_nib ? 4 : 0;
            const uint8_t* col = bank + uint64_t(slot) * MAT + (is_up ? up_off : 0) + uint64_t(n) * NBC * BB;
            float acc = 0.f;
            for (uint32_t b0 = 0; b0 < NBC; b0 += UNR) {
                sycl::vec<uint32_t, 4> hdr[UNR], qv[UNR];
#pragma unroll
                for (int k = 0; k < UNR; ++k) if (b0 + k < NBC) {
                    hdr[k] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(col + (b0 + k) * BB);
                    qv[k] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(col + (b0 + k) * BB + 16 + qs_off);
                }
#pragma unroll
                for (int k = 0; k < UNR; ++k) if (b0 + k < NBC) {
                    const uint32_t b = b0 + k;
                    const auto hsc = [&](int j) { return uint8_t(hdr[k][1 + (j >> 2)] >> ((j & 3) * 8)); };
                    uint8_t s_raw, m_raw;
                    if (sub < 4) { s_raw = hsc(sub) & 0x3F; m_raw = hsc(sub + 4) & 0x3F; }
                    else { s_raw = (hsc(sub + 4) & 0x0F) | ((hsc(sub - 4) >> 6) << 4); m_raw = (hsc(sub + 4) >> 4) | ((hsc(sub) >> 6) << 4); }
                    const float d4 = h2f(uint16_t(hdr[k][0] & 0xFFFFu)) * float(s_raw);
                    const float dm4 = h2f(uint16_t(hdr[k][0] >> 16)) * float(m_raw);
                    const uint32_t q8_base = b * 256 + uint32_t(out_off), q8_blk = q8_base / 32, q8_word = (q8_base % 32) / 4;
                    int32_t idot = 0, isum = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t nib = (qv[k][w] >> sh) & 0x0F0F0F0Fu;
                        const int32_t q8w = SLM ? int32_t(q8s[q8_blk * 8 + q8_word + w])
                                                : reinterpret_cast<const int32_t*>(xrow[q8_blk].qs)[q8_word + w];
                        idot = ie::dp4a_us(nib, q8w, idot);
                        isum = ie::dp4a_us(0x01010101u, q8w, isum);
                    }
                    const float d8 = SLM ? q8d[q8_blk] : xrow[q8_blk].d;
                    acc += d4 * d8 * float(idot) - dm4 * d8 * float(isum);
                }
            }
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) (is_up ? u : g)[uint64_t(p) * N + n] = sycl::half(acc);
        });
    });
}
// "slm u1 w32" with the shapes passed at runtime (n_, nbc, mat as kernel arguments), as the real kernel takes them: tells
// whether the copy's edge over the kernel comes from compile-time shapes.
sycl::event variant_rt(sycl::queue& q, const ie::block_q8_1x* X8, const uint8_t* bank, uint64_t mat, uint64_t up_off,
                       const int32_t* jobs, sycl::half* g, sycl::half* u, uint32_t k_, uint32_t n_, uint32_t P) {
    constexpr int SG = 16, NPW = 32, WG = NPW * SG;
    const uint32_t q8_blocks = k_ / 32, nbc = k_ / 256;
    const uint32_t n_wgs = (n_ + NPW - 1) / NPW;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> q8s(q8_blocks * 8, h);
        sycl::local_accessor<float, 1> q8d(q8_blocks, h);
        h.parallel_for(sycl::nd_range<1>(size_t(P) * 2 * n_wgs * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t lid = uint32_t(it.get_local_id(0)), gid = uint32_t(it.get_group(0));
            const uint32_t p = gid / (2 * n_wgs), rem = gid % (2 * n_wgs);
            const bool is_up = rem >= n_wgs;
            const uint32_t wgid = is_up ? rem - n_wgs : rem, sg_id = lid / SG, lane = lid % SG;
            const uint32_t vt = uint32_t(jobs[p * 3 + 0]), slot = uint32_t(jobs[p * 3 + 1]);
            const ie::block_q8_1x* xrow = X8 + uint64_t(vt) * q8_blocks;
            for (uint32_t i = lid; i < q8_blocks * 8; i += WG) q8s[i] = reinterpret_cast<const uint32_t*>(xrow[i / 8].qs)[i % 8];
            for (uint32_t i = lid; i < q8_blocks; i += WG) q8d[i] = xrow[i].d;
            sycl::group_barrier(it.get_group());
            const uint32_t n = wgid * NPW + sg_id;
            if (n >= n_) return;
            const int sub = int(lane) >> 1, half = int(lane) & 1, gg = sub >> 1, hi_nib = sub & 1;
            const int qs_off = gg * 32 + half * 16, out_off = gg * 64 + hi_nib * 32 + half * 16, sh = hi_nib ? 4 : 0;
            const uint8_t* col = bank + uint64_t(slot) * mat + (is_up ? up_off : 0) + uint64_t(n) * nbc * BB;
            float acc = 0.f;
            for (uint32_t b = 0; b < nbc; ++b) {
                const auto hdr = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(col + b * BB);
                const auto qv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(col + b * BB + 16 + qs_off);
                const auto hsc = [&](int j) { return uint8_t(hdr[1 + (j >> 2)] >> ((j & 3) * 8)); };
                uint8_t s_raw, m_raw;
                if (sub < 4) { s_raw = hsc(sub) & 0x3F; m_raw = hsc(sub + 4) & 0x3F; }
                else { s_raw = (hsc(sub + 4) & 0x0F) | ((hsc(sub - 4) >> 6) << 4); m_raw = (hsc(sub + 4) >> 4) | ((hsc(sub) >> 6) << 4); }
                const float d4 = h2f(uint16_t(hdr[0] & 0xFFFFu)) * float(s_raw);
                const float dm4 = h2f(uint16_t(hdr[0] >> 16)) * float(m_raw);
                const uint32_t q8_base = b * 256 + uint32_t(out_off), q8_blk = q8_base / 32, q8_word = (q8_base % 32) / 4;
                int32_t idot = 0, isum = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t nib = (qv[w] >> sh) & 0x0F0F0F0Fu;
                    const int32_t q8w = int32_t(q8s[q8_blk * 8 + q8_word + w]);
                    idot = ie::dp4a_us(nib, q8w, idot);
                    isum = ie::dp4a_us(0x01010101u, q8w, isum);
                }
                const float d8 = q8d[q8_blk];
                acc += d4 * d8 * float(idot) - dm4 * d8 * float(isum);
            }
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) (is_up ? u : g)[uint64_t(p) * n_ + n] = sycl::half(acc);
        });
    });
}

}  // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::enable_profiling{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const uint64_t up_off = uint64_t(E) * MAT, bytes = 2 * up_off;   // gate bank, then the up bank (one allocation)
    auto* bank = sycl::malloc_device<uint8_t>(bytes, q);
    auto* x = sycl::malloc_device<ie::block_q8_1x>(size_t(16) * (K / 32), q);
    auto* jobs = sycl::malloc_device<int32_t>(16 * TOPK * 3, q);
    auto* g = sycl::malloc_device<sycl::half>(size_t(16) * TOPK * N, q);
    auto* u = sycl::malloc_device<sycl::half>(size_t(16) * TOPK * N, q);
    auto* sink = sycl::malloc_device<uint32_t>(1, q);
    if (!bank || !x || !jobs || !g || !u || !sink) { std::printf("allocation failed\n"); return 1; }
    q.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) {   // random-looking bytes; f16 scales kept small and finite
        uint32_t h = uint32_t(i[0]) * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        reinterpret_cast<uint32_t*>(bank)[i] = h;
    }).wait();
    q.parallel_for(sycl::range<1>(size_t(E) * 2 * N * NBC), [=](sycl::id<1> i) {
        uint16_t* hp = reinterpret_cast<uint16_t*>(bank + uint64_t(i[0]) * BB);
        hp[0] = 0x2000; hp[1] = 0x1c00;   // d, dmin
    }).wait();
    {
        std::vector<ie::block_q8_1x> hx(size_t(16) * (K / 32));
        std::mt19937 r(7);
        for (auto& b : hx) { b.d = 0.01f; b.s = 0; for (auto& v : b.qs) v = int8_t(int(r() % 255) - 127); }
        q.memcpy(x, hx.data(), hx.size() * sizeof(hx[0])).wait();
    }
    for (uint32_t R : {1u, 4u, 8u}) {
        const uint32_t P = R * TOPK;
        std::vector<int32_t> hj(size_t(P) * 3);
        std::mt19937 r(11 + R);
        std::vector<int> ex(E); for (uint32_t i = 0; i < E; ++i) ex[i] = int(i);
        std::vector<char> seen(E, 0); uint32_t distinct = 0;
        for (uint32_t row = 0; row < R; ++row) {
            std::shuffle(ex.begin(), ex.end(), r);
            for (uint32_t k = 0; k < TOPK; ++k) {
                const uint32_t p = row * TOPK + k;
                hj[3 * p] = int32_t(row); hj[3 * p + 1] = ex[k]; hj[3 * p + 2] = int32_t(p);
                if (!seen[ex[k]]) { seen[ex[k]] = 1; ++distinct; }
            }
        }
        q.memcpy(jobs, hj.data(), hj.size() * 4).wait();
        const double gb = double(P) * 2 * MAT / 1e9, gbu = double(distinct) * 2 * MAT / 1e9;
        auto run = [&](const char* name, auto f) {
            for (int i = 0; i < 10; ++i) f().wait();
            std::vector<double> t;
            for (int i = 0; i < 30; ++i) { auto e = f(); e.wait(); t.push_back(ms(e)); }
            std::sort(t.begin(), t.end());
            const double m = t[t.size() / 2];
            std::printf("R %u (P %u, %u distinct experts): %-8s median %8.1f us  %6.0f GB/s of pick bytes (%.1f MB)  %6.0f GB/s of distinct\n",
                        R, P, distinct, name, m * 1e3, gb / (m * 1e-3), gb * 1e3, gbu / (m * 1e-3));
        };
        run("kernel", [&] { return ie::gemv_q4_K_q8_grouped_dual(q, x, bank, MAT, 0, up_off, jobs, g, u, K, N, P); });
        std::vector<uint16_t> rg(size_t(P) * N), ru(size_t(P) * N), tg(rg.size()), tu(ru.size());
        q.memcpy(rg.data(), g, rg.size() * 2).wait(); q.memcpy(ru.data(), u, ru.size() * 2).wait();
        auto var = [&](const char* name, auto f) {
            q.fill(g, sycl::half(-7.f), rg.size()).wait(); q.fill(u, sycl::half(-7.f), ru.size()).wait();
            f().wait();
            q.memcpy(tg.data(), g, tg.size() * 2).wait(); q.memcpy(tu.data(), u, tu.size() * 2).wait();
            size_t dif = 0; for (size_t i = 0; i < rg.size(); ++i) dif += (rg[i] != tg[i]) + (ru[i] != tu[i]);
            std::printf("R %u: %-14s outputs differing from the kernel: %zu of %zu\n", R, name, dif, 2 * rg.size());
            run(name, f);
        };
        var("slm u1 w32", [&] { return variant<true, 1, 32>(q, x, bank, up_off, jobs, g, u, P); });
        var("gmem u1 w32", [&] { return variant<false, 1, 32>(q, x, bank, up_off, jobs, g, u, P); });
        volatile uint32_t k_rt = K, n_rt = N; volatile uint64_t mat_rt = MAT;   // opaque to the host compiler too
        var("slm u1 w32 rt", [&] { return variant_rt(q, x, bank, mat_rt, up_off, jobs, g, u, k_rt, n_rt, P); });
        run("kernel again", [&] { return ie::gemv_q4_K_q8_grouped_dual(q, x, bank, MAT, 0, up_off, jobs, g, u, K, N, P); });
        var("kernel fixed", [&] { return ie::gemv_q4_K_q8_grouped_dual(q, x, bank, MAT, 0, up_off, jobs, g, u, K, N, P, {}, 1); });
        var("slm u1 w32 again", [&] { return variant<true, 1, 32>(q, x, bank, up_off, jobs, g, u, P); });
        var("slm u1 w32 rt again", [&] { return variant_rt(q, x, bank, mat_rt, up_off, jobs, g, u, k_rt, n_rt, P); });
        var("kernel fixed again", [&] { return ie::gemv_q4_K_q8_grouped_dual(q, x, bank, MAT, 0, up_off, jobs, g, u, K, N, P, {}, 1); });
        run("pattern", [&] { return pattern(q, bank, up_off, jobs, g, u, P); });
        run("stream", [&] { return stream(q, bank, up_off, jobs, sink, P); });
    }
    for (void* p : {(void*)bank, (void*)x, (void*)jobs, (void*)g, (void*)u, (void*)sink}) sycl::free(p, q);
    return 0;
}
